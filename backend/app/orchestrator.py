"""Campaign Orchestrator — runs the 3 specialist agents into ONE unified plan."""

from __future__ import annotations

import json
import uuid
from functools import lru_cache
from typing import Any

import pandas as pd

from backend.app.agents.campaign_auditor import run_campaign_auditor
from backend.app.agents.influencer_intel import InfluencerIntelAgent
from backend.app.agents.trend_scout import run_trend_scout
from backend.app.config import (
    MODELS_DIR,
    POSTS_PARQUET_PATH,
    RATE_CARDS_PATH,
    VALIDATION_REPORT_PATH,
)
from backend.app.engine.conflict_resolver import resolve_conflicts
from backend.app.engine.optimizer import explain_creator_status, optimize_budget
from backend.app.schemas import (
    CampaignIntent,
    PlanPayload,
    ReviseResponse,
    TrendSignal,
)
from backend.app.services.formatting import format_indian_int, format_inr
from backend.app.services.llm import GeminiClient


class CampaignOrchestrator:
    """Loads anonymized data + trained models once and executes end-to-end planning."""

    def __init__(self) -> None:
        self.posts_df = pd.read_csv(POSTS_PARQUET_PATH, parse_dates=["publish_time", "trending_date"])
        self.rate_cards = pd.read_csv(RATE_CARDS_PATH)
        self.intel = InfluencerIntelAgent()
        self.llm = GeminiClient()

        with open(MODELS_DIR / "model_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        # Default "today" = start of held-out test window (strictly pre-test planning!)
        self.default_as_of = pd.Timestamp(meta["split"]["test_start"])
        self._trend_cache: dict[str, dict[str, TrendSignal]] = {}
        self._pred_cache: dict[str, dict[str, Any]] = {}

    def _resolve_as_of(self, as_of_date: str | None) -> pd.Timestamp:
        if as_of_date:
            return pd.Timestamp(as_of_date)
        return self.default_as_of

    def _get_trends(self, as_of: pd.Timestamp) -> dict[str, TrendSignal]:
        key = as_of.isoformat()
        if key not in self._trend_cache:
            self._trend_cache[key] = run_trend_scout(self.posts_df, as_of)
        return self._trend_cache[key]

    def _get_predictions(
        self,
        as_of: pd.Timestamp,
        prediction_overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        key = as_of.isoformat()
        if not prediction_overrides:
            if key not in self._pred_cache:
                eligible = sorted(
                    set(self.rate_cards["creator_id"]).intersection(
                        set(self.posts_df[self.posts_df["publish_time"] < as_of]["creator_id"])
                    )
                )
                self._pred_cache[key] = self.intel.predict(self.posts_df, as_of, eligible_creators=eligible)
            return self._pred_cache[key]
        eligible = sorted(
            set(self.rate_cards["creator_id"]).intersection(
                set(self.posts_df[self.posts_df["publish_time"] < as_of]["creator_id"])
            )
        )
        return self.intel.predict(
            self.posts_df,
            as_of,
            eligible_creators=eligible,
            prediction_overrides=prediction_overrides,
        )

    def build_plan_from_intent(
        self,
        intent: CampaignIntent,
        as_of_date: str | None = None,
        prediction_overrides: dict[str, float] | None = None,
    ) -> tuple[PlanPayload, dict[str, Any]]:
        as_of = self._resolve_as_of(as_of_date)

        # 1. Trend Scout (strictly < as_of)
        trends = self._get_trends(as_of)

        # 2. Influencer Intel (trained LightGBM p10/p50/p90 + CQR)
        predictions = self._get_predictions(as_of, prediction_overrides=prediction_overrides)

        # 3. Campaign Auditor (non-accusatory checks + TF-IDF brand fit)
        audits = run_campaign_auditor(self.posts_df, as_of, intent)

        # 4. Conflict Resolver (settles 3-agent disagreements deterministically)
        resolutions = resolve_conflicts(predictions, audits, trends, intent)

        # 5. Greedy Budget Optimizer (practical max-creator cap)
        totals, allocations, watchlist, tradeoffs = optimize_budget(
            intent, predictions, audits, trends, resolutions, self.rate_cards
        )

        # Pick top relevant trends to surface (target categories first, then highest abs growth)
        target_set = {c.lower() for c in intent.target_categories}
        sorted_trends = sorted(
            trends.values(),
            key=lambda t: (t.category.lower() in target_set, t.recent_posts_30d >= 5, abs(t.growth_pct)),
            reverse=True,
        )[:6]

        plan = PlanPayload(
            plan_id=f"plan_{uuid.uuid4().hex[:8]}",
            as_of_date=as_of.strftime("%Y-%m-%d"),
            intent=intent,
            totals=totals,
            allocations=allocations,
            watchlist=watchlist,
            top_trends=sorted_trends,
            tradeoffs=tradeoffs,
            executive_summary="",
            grounding_status="deterministic_template",
            llm_mode=self.llm.mode,
        )

        # 6. Grounded narrative (strict allow-list check against PlanPayload JSON)
        summary, g_status, blocked = self.llm.narrate_plan(plan)
        plan.executive_summary = summary
        plan.grounding_status = g_status
        plan.ungrounded_numbers_blocked = blocked

        debug_bundle = {
            "predictions": predictions,
            "audits": audits,
            "resolutions": resolutions,
            "trends": trends,
        }
        return plan, debug_bundle

    def create_plan(self, goal: str, as_of_date: str | None = None) -> PlanPayload:
        intent = self.llm.parse_campaign_goal(goal)
        plan, _ = self.build_plan_from_intent(intent, as_of_date=as_of_date)
        return plan

    def revise_plan(
        self,
        current_intent: CampaignIntent,
        message: str,
        as_of_date: str | None = None,
    ) -> ReviseResponse:
        # Snapshot previous plan totals for concrete delta reporting
        prev_plan, prev_dbg = self.build_plan_from_intent(current_intent, as_of_date=as_of_date)
        action, new_intent, target_cid = self.llm.parse_revision(message, current_intent)

        if action == "explain_creator" and target_cid:
            qa = explain_creator_status(
                target_cid,
                prev_plan.allocations,
                prev_dbg["predictions"],
                prev_dbg["audits"],
                prev_dbg["resolutions"],
                prev_dbg["trends"],
                self.rate_cards,
                current_intent,
            )
            return ReviseResponse(
                action_taken="explain_creator",
                explanation=qa["answer"],
                creator_qa=qa,
                delta_summary=None,
                plan=prev_plan,
            )

        new_plan, _ = self.build_plan_from_intent(new_intent, as_of_date=as_of_date)
        prev_ids = {a.creator_id for a in prev_plan.allocations}
        new_ids = {a.creator_id for a in new_plan.allocations}

        delta = {
            "budget_delta_inr": new_plan.totals.budget_inr_simulated - prev_plan.totals.budget_inr_simulated,
            "spend_delta_inr": new_plan.totals.total_spend_inr_simulated - prev_plan.totals.total_spend_inr_simulated,
            "expected_p50_views_delta": new_plan.totals.expected_p50_views - prev_plan.totals.expected_p50_views,
            "creators_added": sorted(new_ids - prev_ids),
            "creators_removed": sorted(prev_ids - new_ids),
        }

        if action == "update_budget":
            explanation = (
                f"Updated simulated budget from {format_inr(prev_plan.totals.budget_inr_simulated)} "
                f"to {format_inr(new_plan.totals.budget_inr_simulated)}. "
                f"New allocation spends {format_inr(new_plan.totals.total_spend_inr_simulated)} across "
                f"{new_plan.totals.creators_selected} creators ({new_plan.totals.total_posts_booked} posts), "
                f"expected {format_indian_int(new_plan.totals.expected_p50_views)} views "
                f"({format_indian_int(delta['expected_p50_views_delta'], signed=True)} vs previous plan)."
            )
        elif action == "exclude_creator" and target_cid:
            explanation = f"Removed {target_cid} and re-optimized remaining {format_inr(new_plan.totals.budget_inr_simulated)} budget across {new_plan.totals.creators_selected} creators."
        elif action == "include_creator" and target_cid:
            explanation = f"Added {target_cid} override and re-optimized budget across {new_plan.totals.creators_selected} creators."
        elif action == "allow_flagged":
            explanation = "Enabled trial-post override (max 1 post) for audit-flagged creators and re-optimized."
        elif action == "strict_audit":
            explanation = "Restricted plan strictly to clean-audit creators and re-optimized."
        else:
            explanation = f"Applied '{action.replace('_', ' ')}' and re-computed plan deterministically ({new_plan.totals.creators_selected} creators, {format_inr(new_plan.totals.total_spend_inr_simulated)})."

        return ReviseResponse(
            action_taken=action,
            explanation=explanation,
            creator_qa=None,
            delta_summary=delta,
            plan=new_plan,
        )

    def get_validation_report(self) -> dict[str, Any]:
        with open(VALIDATION_REPORT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)


@lru_cache(maxsize=1)
def get_orchestrator() -> CampaignOrchestrator:
    return CampaignOrchestrator()
