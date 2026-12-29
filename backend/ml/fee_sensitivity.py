"""Three-row fee-sensitivity backtest for the capped 3-agent plan.

Compares the 3-agent plan against a top-followed reach proxy under:
- ₹350,000 mega-creator fee ceiling
- ₹700,000 mega-creator fee ceiling
- uncapped CPM-proportional pricing
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import ARTIFACTS_DIR, DEFAULT_BUDGET_INR
from backend.app.orchestrator import get_orchestrator
from backend.app.schemas import CampaignIntent


def _fee_for(row: pd.Series, ceiling: int | None) -> int:
    if ceiling is None:
        return int(round(float(row["pre_test_median_views"]) * 50.0 / 1000.0))
    return min(int(row["fee_per_post_inr"]), ceiling)


def run_sensitivity(budget_inr: int = DEFAULT_BUDGET_INR) -> dict:
    orch = get_orchestrator()
    as_of = orch.default_as_of
    test_df = orch.posts_df[orch.posts_df["publish_time"] >= as_of]
    rc = orch.rate_cards.set_index("creator_id")

    intent = CampaignIntent(
        raw_goal=f"Balanced brand awareness campaign across India with ₹{budget_inr:,}",
        budget_inr=budget_inr,
        product="consumer product launch",
        audience="Indian digital audience",
        primary_objective="balanced",
        target_categories=[],
        keywords=[],
        max_creators=8,
    )
    plan, _ = orch.build_plan_from_intent(intent, as_of_date=as_of.isoformat())

    realized: dict[str, list[tuple[int, int]]] = {}
    for cid, group in test_df.sort_values("publish_time").groupby("creator_id"):
        realized[str(cid)] = [
            (int(row.views), int(row.engagement))
            for row in group.itertuples(index=False)
        ]

    rows = []
    scenarios = [
        ("₹3,50,000 fee ceiling", 350_000),
        ("₹7,00,000 fee ceiling", 700_000),
        ("Uncapped CPM-proportional", None),
    ]

    for label, ceiling in scenarios:
        plan_views = 0
        plan_spend = 0
        plan_engagement = 0
        for allocation in plan.allocations:
            base_row = rc.loc[allocation.creator_id] if allocation.creator_id in rc.index else None
            if base_row is None:
                continue
            fee = _fee_for(base_row, ceiling)
            taken = realized.get(allocation.creator_id, [])[: allocation.posts_booked]
            plan_spend += fee * len(taken)
            plan_views += sum(post[0] for post in taken)
            plan_engagement += sum(post[1] for post in taken)

        remaining = budget_inr
        proxy_views = 0
        proxy_spend = 0
        proxy_engagement = 0
        proxy_count = 0
        candidates = []
        for cid, row in rc.iterrows():
            if cid not in realized:
                continue
            candidates.append((cid, row))
        candidates.sort(
            key=lambda item: float(item[1]["pre_test_median_views"]),
            reverse=True,
        )
        for cid, row in candidates:
            if proxy_count >= 8:
                break
            fee = _fee_for(row, ceiling)
            if fee <= remaining:
                post = realized[str(cid)][0]
                proxy_spend += fee
                proxy_views += post[0]
                proxy_engagement += post[1]
                remaining -= fee
                proxy_count += 1

        plan_cpm = plan_spend / (plan_views / 1000.0) if plan_views else 0.0
        proxy_cpm = proxy_spend / (proxy_views / 1000.0) if proxy_views else 0.0
        rows.append({
            "scenario": label,
            "three_agent_spend_inr": plan_spend,
            "three_agent_realized_views": plan_views,
            "three_agent_realized_engagement": plan_engagement,
            "three_agent_realized_cpm": round(plan_cpm, 2),
            "top_followed_proxy_spend_inr": proxy_spend,
            "top_followed_proxy_realized_views": proxy_views,
            "top_followed_proxy_realized_engagement": proxy_engagement,
            "top_followed_proxy_realized_cpm": round(proxy_cpm, 2),
            "views_delta": plan_views - proxy_views,
            "cpm_delta": round(plan_cpm - proxy_cpm, 2),
        })

    result = {
        "as_of_date": as_of.strftime("%Y-%m-%d"),
        "budget_inr_simulated": budget_inr,
        "pricing_note": (
            "The first two rows cap simulated mega-creator fees. The uncapped row "
            "uses pre-test median views at ₹50 CPM, proportional and uncapped."
        ),
        "rows": rows,
    }

    out_path = ARTIFACTS_DIR / "fee_sensitivity_backtest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("FEE-SENSITIVITY BACKTEST")
    for row in rows:
        print(
            f"{row['scenario']}: 3-agent views={row['three_agent_realized_views']:,}, "
            f"proxy={row['top_followed_proxy_realized_views']:,}, "
            f"views delta={row['views_delta']:+,}"
        )
    print(f"Saved: {out_path}")
    return result


if __name__ == "__main__":
    run_sensitivity()
