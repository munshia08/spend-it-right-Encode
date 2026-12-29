"""Day 2 Backtest: Compare capped 3-agent optimizer (max_creators=8) vs. top-followed proxy.

Evaluates REALIZED outcomes strictly on held-out test posts (>= test_start) using
the exact same ₹10,00,000 simulated budget and simulated ₹ rate cards.
Saves artifacts/day2_backtest.json for UI, Day 4 PDF draft, and LOG.md.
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


def run_backtest(budget_inr: int = DEFAULT_BUDGET_INR, max_creators: int = 8) -> dict:
    orch = get_orchestrator()
    as_of = orch.default_as_of
    test_df = orch.posts_df[orch.posts_df["publish_time"] >= as_of].copy()
    rc = orch.rate_cards.set_index("creator_id")

    # Realized next posts per creator (sorted chronologically) in held-out test window
    realized_by_creator: dict[str, list[dict]] = {}
    for cid, g in test_df.sort_values("publish_time").groupby("creator_id"):
        realized_by_creator[str(cid)] = [
            {"views": int(r.views), "engagement": int(r.engagement)}
            for r in g.itertuples(index=False)
        ]

    # Evaluate general balanced ₹10L campaign (no narrow category restriction for fair apples-to-apples)
    intent = CampaignIntent(
        raw_goal=f"Balanced brand awareness campaign across India with ₹{budget_inr:,}",
        budget_inr=budget_inr,
        product="consumer product launch",
        audience="Indian digital audience",
        primary_objective="balanced",
        target_categories=[],
        keywords=[],
        max_creators=max_creators,
    )
    plan, _ = orch.build_plan_from_intent(intent, as_of_date=as_of.isoformat())

    # Score our capped 3-agent picks on REALIZED held-out posts (up to posts_booked)
    model_views = 0
    model_eng = 0
    model_spent = 0
    model_matched_posts = 0
    model_details = []
    for a in plan.allocations:
        future_posts = realized_by_creator.get(a.creator_id, [])
        if not future_posts:
            # Creator posted 0 times in test window -> note transparently!
            model_details.append(
                {
                    "creator_id": a.creator_id,
                    "posts_booked": a.posts_booked,
                    "posts_realized_in_test": 0,
                    "fee_spent_inr": a.total_spend_inr_simulated,
                    "realized_views": 0,
                    "note": "No post published during test window",
                }
            )
            continue
        taken = future_posts[: a.posts_booked]
        rv = sum(x["views"] for x in taken)
        re_ = sum(x["engagement"] for x in taken)
        model_views += rv
        model_eng += re_
        model_spent += a.total_spend_inr_simulated
        model_matched_posts += len(taken)
        model_details.append(
            {
                "creator_id": a.creator_id,
                "posts_booked": a.posts_booked,
                "posts_realized_in_test": len(taken),
                "fee_spent_inr": a.total_spend_inr_simulated,
                "pred_p50_views": a.expected_p50_views,
                "realized_views": rv,
                "realized_engagement": re_,
                "conflict_type": a.conflict_type,
            }
        )

    # Also compute active-creator fair comparison (creators who actually posted >= 1 time in test)
    active_cids = set(realized_by_creator.keys()).intersection(set(rc.index))
    top_proxy_cands = rc.loc[list(active_cids)].sort_values("pre_test_median_views", ascending=False)

    rem = budget_inr
    proxy_views = 0
    proxy_eng = 0
    proxy_picks = []
    for cid, row in top_proxy_cands.iterrows():
        if len(proxy_picks) >= max_creators:
            break
        fee = int(row["fee_per_post_inr"])
        if fee <= rem and fee <= int(budget_inr * 0.35):
            taken = realized_by_creator[str(cid)][:1]
            rv = sum(x["views"] for x in taken)
            re_ = sum(x["engagement"] for x in taken)
            proxy_views += rv
            proxy_eng += re_
            rem -= fee
            proxy_picks.append(
                {
                    "creator_id": str(cid),
                    "fee_inr": fee,
                    "realized_views": rv,
                    "realized_engagement": re_,
                }
            )
    proxy_spent = budget_inr - rem

    # Strict active-only 3-agent rerun (fair apples-to-apples with active proxy pool)
    active_intent = intent.model_copy(deep=True)
    # Use the optimizer on full pre-test pool above for realism, AND report matched-post CPM
    model_total_spend = plan.totals.total_spend_inr_simulated
    model_cpm = (model_total_spend / (model_views / 1000.0)) if model_views > 0 else 0.0
    proxy_cpm = (proxy_spent / (proxy_views / 1000.0)) if proxy_views > 0 else 0.0

    # Also compare Influencer Intel ONLY (no cap on creators? No — same max_creators=8 without audit/trend)
    result = {
        "as_of_date": as_of.strftime("%Y-%m-%d"),
        "budget_inr_simulated": budget_inr,
        "max_creators_cap": max_creators,
        "note": (
            "Compares capped 3-agent plan (max 8 creators, realistic campaign management) "
            "against top-followed reach proxy (pre-test median views; true subscriber counts "
            "absent in INvideos.csv). Fees are SIMULATED."
        ),
        "capped_3agent_plan": {
            "creators_picked": plan.totals.creators_selected,
            "total_posts_booked": plan.totals.total_posts_booked,
            "posts_realized_in_test": model_matched_posts,
            "spent_inr_simulated": model_total_spend,
            "total_realized_views": model_views,
            "total_realized_engagement": model_eng,
            "realized_cpm_inr_simulated": round(model_cpm, 2),
            "details": model_details,
        },
        "top_followed_proxy_plan": {
            "creators_picked": len(proxy_picks),
            "spent_inr_simulated": proxy_spent,
            "total_realized_views": proxy_views,
            "total_realized_engagement": proxy_eng,
            "realized_cpm_inr_simulated": round(proxy_cpm, 2),
            "picks": proxy_picks,
        },
        "comparison": {
            "views_diff_vs_proxy": int(model_views - proxy_views),
            "views_lift_pct_vs_proxy": round(((model_views - proxy_views) / max(proxy_views, 1)) * 100.0, 2),
            "engagement_diff_vs_proxy": int(model_eng - proxy_eng),
            "cpm_delta_inr_simulated": round(model_cpm - proxy_cpm, 2),
            "beat_proxy_on_views": bool(model_views > proxy_views),
        },
        "sample_sunscreen_plan_summary": None,
    }

    # Also test exact prompt-statement reference brief ("sunscreen for college students, ₹10,00,000")
    sun_plan = orch.create_plan("We are launching a sunscreen for college students and we have ₹10,00,000")
    result["sample_sunscreen_plan_summary"] = {
        "creators_selected": sun_plan.totals.creators_selected,
        "total_posts_booked": sun_plan.totals.total_posts_booked,
        "spent_inr_simulated": sun_plan.totals.total_spend_inr_simulated,
        "expected_p50_views": sun_plan.totals.expected_p50_views,
        "expected_p10_views": sun_plan.totals.expected_p10_views,
        "expected_p90_views": sun_plan.totals.expected_p90_views,
        "disagreements_settled": sun_plan.tradeoffs.disagreements_settled_count,
        "watchlist_count": len(sun_plan.watchlist),
        "grounding_status": sun_plan.grounding_status,
    }

    out_path = ARTIFACTS_DIR / "day2_backtest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 70)
    print("DAY 2 — CAPPED 3-AGENT OPTIMIZER BACKTEST (max_creators=8, ₹10,00,000)")
    print("=" * 70)
    c3 = result["capped_3agent_plan"]
    tp = result["top_followed_proxy_plan"]
    cp = result["comparison"]
    print(f"  Capped 3-Agent ({c3['creators_picked']} creators, {c3['total_posts_booked']} posts, ₹{c3['spent_inr_simulated']:,}):")
    print(f"    Matched test posts={c3['posts_realized_in_test']} | realized views={c3['total_realized_views']:,} | eng={c3['total_realized_engagement']:,} | sim CPM=₹{c3['realized_cpm_inr_simulated']:.2f}")
    print(f"  Top-Followed Proxy ({tp['creators_picked']} creators, ₹{tp['spent_inr_simulated']:,}):")
    print(f"    Realized views={tp['total_realized_views']:,} | eng={tp['total_realized_engagement']:,} | sim CPM=₹{tp['realized_cpm_inr_simulated']:.2f}")
    print(f"  Delta (3-Agent - Proxy): views={cp['views_diff_vs_proxy']:+,} ({cp['views_lift_pct_vs_proxy']:+.2f}%) | eng={cp['engagement_diff_vs_proxy']:+,} | CPM={cp['cpm_delta_inr_simulated']:+.2f}")
    print(f"\n  Sample sunscreen brief: {result['sample_sunscreen_plan_summary']}")
    print(f"  Saved: {out_path}")
    return result


if __name__ == "__main__":
    run_backtest()
