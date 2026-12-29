"""FastAPI entrypoint for Spend It Right (Day 2 backend + Day 3 static UI host)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import ARTIFACTS_DIR, PROJECT_ROOT
from backend.app.orchestrator import get_orchestrator
from backend.app.schemas import (
    ClarificationResponse,
    PlanPayload,
    PlanRequest,
    ReviseRequest,
    ReviseResponse,
)

app = FastAPI(
    title="Spend It Right — EnCode AI-Native Creator Campaign Co-Pilot",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    orch = get_orchestrator()
    return {
        "status": "ok",
        "as_of_date": orch.default_as_of.strftime("%Y-%m-%d"),
        "creators_loaded": int(orch.rate_cards["creator_id"].nunique()),
        "llm_mode": orch.llm.mode,
    }


@app.get("/api/validation")
def validation() -> dict[str, Any]:
    orch = get_orchestrator()
    report = orch.get_validation_report()
    day2_bt_path = ARTIFACTS_DIR / "day2_backtest.json"
    if day2_bt_path.exists():
        with open(day2_bt_path, "r", encoding="utf-8") as f:
            report["day2_capped_optimizer_backtest"] = json.load(f)
    fee_path = ARTIFACTS_DIR / "fee_sensitivity_backtest.json"
    if fee_path.exists():
        with open(fee_path, "r", encoding="utf-8") as f:
            report["fee_sensitivity_backtest"] = json.load(f)
    return report


@app.post("/api/plan", response_model=PlanPayload | ClarificationResponse)
def create_plan(req: PlanRequest) -> PlanPayload | ClarificationResponse:
    try:
        orch = get_orchestrator()
        clarification = orch.llm.check_brief_ambiguity(req.goal)
        if clarification:
            return ClarificationResponse(**clarification)
        return orch.create_plan(req.goal, as_of_date=req.as_of_date)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/decision-memo")
def decision_memo(plan: PlanPayload) -> Response:
    """Download a clean Markdown decision memo for an approved campaign plan."""
    t = plan.totals
    allocations = "\n".join(
        (
            f"- **{a.creator_id}** — {a.posts_booked} post(s), "
            f"₹{a.total_spend_inr_simulated:,} simulated spend, "
            f"p10–p50–p90 views: {a.expected_p10_views:,} / "
            f"{a.expected_p50_views:,} / {a.expected_p90_views:,}"
        )
        for a in plan.allocations
    )
    risks = "\n".join(
        f"- {risk}" for risk in plan.tradeoffs.what_could_prove_it_wrong
    ) or "- No additional plan risks recorded."
    watchlist = "\n".join(
        f"- **{w.creator_id}** — {w.reason_held}" for w in plan.watchlist
    ) or "- No creators held on watchlist."

    markdown = (
        "# Spend It Right — Decision Memo\n\n"
        f"**Plan ID:** {plan.plan_id}  \n"
        f"**Planning cutoff:** {plan.as_of_date}  \n"
        f"**Approved brief:** {plan.intent.raw_goal}\n\n"
        "## Allocation\n\n"
        f"- **Simulated budget:** ₹{t.budget_inr_simulated:,}\n"
        f"- **Allocated spend:** ₹{t.total_spend_inr_simulated:,}\n"
        f"- **Unspent:** ₹{t.unspent_inr_simulated:,}\n"
        f"- **Creators / posts:** {t.creators_selected} / {t.total_posts_booked}\n"
        f"- **Forecast:** p10 {t.expected_p10_views:,} / p50 {t.expected_p50_views:,} / "
        f"p90 {t.expected_p90_views:,} views\n"
        f"- **Simulated CPM:** ₹{t.expected_cpm_inr_simulated:.2f} per 1,000 p50 views\n\n"
        f"{allocations or '- No creators allocated.'}\n\n"
        "## Risks\n\n"
        f"{risks}\n\n"
        "## Watchlist\n\n"
        f"{watchlist}\n\n"
        "## Disclosure\n\n"
        "This memo includes simulated campaign budgets and creator fees. "
        "Real historical YouTube India Trending posts and outcomes are used for the model, "
        "but the fees and campaign brief are simulated and not commercial offers.\n"
    )
    filename = f"spend-it-right-{plan.plan_id}.md"
    return Response(
        content=markdown,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/revise", response_model=ReviseResponse)
def revise_plan(req: ReviseRequest) -> ReviseResponse:
    try:
        return get_orchestrator().revise_plan(
            req.current_intent,
            req.message,
            as_of_date=req.as_of_date,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# Mount Day 3 static UI automatically once frontend/index.html exists
FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"
if (FRONTEND_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
