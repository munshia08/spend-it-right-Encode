"""Deterministic Greedy Budget Optimizer with practical max-creator cap.

Guarantees:
- Zero LLM-invented numbers: every ₹ spend, view range, CPM, and tradeoff is computed here.
- Practical `max_creators` cap (default 8) prevents unrealistic 47-creator splits.
- Diminishing returns on repeated posts from the same creator (1.0x, 0.88x, 0.78x).
- Explicitly reports: why picked, what was given up (runner-ups), and what could prove it wrong.
"""

from __future__ import annotations

import pandas as pd

from backend.app.schemas import (
    AuditAssessment,
    CampaignIntent,
    ConflictResolution,
    CreatorAllocation,
    ExcludedCreatorNote,
    InfluencerPrediction,
    PlanTotals,
    TradeoffSummary,
    TrendSignal,
    WatchlistItem,
)

from backend.app.services.formatting import format_indian_int, format_inr

DIMINISHING_MULTIPLIERS = (1.0, 0.88, 0.78)
MAX_BUDGET_SHARE_PER_CREATOR = 0.35
MIN_REPEAT_EFFICIENCY_FRAC = 0.65
MIN_FILLER_P50_VIEWS = 50_000


def _budget_post_cap(budget_inr: int, max_creators: int) -> int:
    """Keep total posts practical for budget size (e.g., ₹6L -> ~8–9 posts, ₹10L -> ~13–14)."""
    scaled = max(1, int(round(budget_inr / 75_000)))
    return min(16, max(min(max_creators, 6), scaled))


def _objective_multiplier(intent: CampaignIntent, audit: AuditAssessment) -> float:
    er_bonus = min(1.35, max(0.85, 0.85 + audit.median_engagement_rate_pct / 8.0))
    if intent.primary_objective == "engagement":
        return er_bonus ** 1.3
    if intent.primary_objective == "reach":
        return 1.0
    return er_bonus ** 0.5


def optimize_budget(
    intent: CampaignIntent,
    predictions: dict[str, InfluencerPrediction],
    audits: dict[str, AuditAssessment],
    trends: dict[str, TrendSignal],
    resolutions: dict[str, ConflictResolution],
    rate_cards: pd.DataFrame,
) -> tuple[PlanTotals, list[CreatorAllocation], list[WatchlistItem], TradeoffSummary]:
    rc = rate_cards.set_index("creator_id")
    budget = int(intent.budget_inr)
    share_frac = 0.60 if budget <= 700_000 else MAX_BUDGET_SHARE_PER_CREATOR
    max_share_inr = int(budget * share_frac)
    # If manager sets small max_creators (e.g. 2 or 3) or budget is small, relax share cap gracefully
    effective_share_inr = max(max_share_inr, int(budget / max(intent.max_creators, 1)) + 1)
    max_total_posts = _budget_post_cap(budget, intent.max_creators)

    # Track post allocations per creator
    posts_booked: dict[str, int] = {}
    remaining = budget
    total_booked_posts = 0
    best_first_ratio = 0.0

    # Build eligible pool and watchlist
    eligible_ids: list[str] = []
    watchlist: list[WatchlistItem] = []

    for cid, res in resolutions.items():
        if cid not in rc.index:
            continue
        fee = int(rc.loc[cid, "fee_per_post_inr"])
        pred = predictions[cid]
        audit = audits[cid]
        trend = trends.get(pred.primary_category)

        if res.resolution_action in ("eligible_full", "eligible_capped_trial") and res.max_posts > 0:
            eligible_ids.append(cid)
        elif res.resolution_action == "watchlist_hold":
            watchlist.append(
                WatchlistItem(
                    creator_id=cid,
                    primary_category=pred.primary_category,
                    fee_per_post_inr_simulated=fee,
                    pred_p50_views=pred.pred_p50_views,
                    trend_status=trend.status if trend else "stable",
                    trend_growth_pct=trend.growth_pct if trend else 0.0,
                    brand_fit_score=audit.brand_fit_score,
                    conflict_type=res.conflict_type,
                    reason_held=res.explanation,
                    audit_flags=audit.flags,
                )
            )

    # Prioritize rising-trend + high-value items on watchlist (top 5 shown)
    watchlist.sort(key=lambda w: (w.trend_status == "rising", w.brand_fit_score, w.pred_p50_views), reverse=True)
    watchlist = watchlist[:5]

    # Seed forced creators first if affordable
    for cid in intent.forced_creators:
        if cid in eligible_ids and cid in rc.index and len(posts_booked) < intent.max_creators:
            fee = int(rc.loc[cid, "fee_per_post_inr"])
            if fee <= remaining:
                posts_booked[cid] = 1
                remaining -= fee
                total_booked_posts += 1

    # Greedy marginal-value-per-rupee loop with practical post cap & value floor
    while remaining >= 15_000 and total_booked_posts < max_total_posts:
        best_cid = None
        best_ratio = 0.0

        for cid in eligible_ids:
            already = posts_booked.get(cid, 0)
            res = resolutions[cid]
            pred = predictions[cid]
            if already >= res.max_posts:
                continue
            if already == 0 and len(posts_booked) >= intent.max_creators:
                continue

            fee = int(rc.loc[cid, "fee_per_post_inr"])
            if fee > remaining:
                continue
            if (already + 1) * fee > effective_share_inr and len(eligible_ids) > 2:
                continue

            # Value floor: avoid flooding smaller budgets with low-reach filler posts
            if pred.pred_p50_views < MIN_FILLER_P50_VIEWS and len(posts_booked) >= 2:
                continue

            dim = DIMINISHING_MULTIPLIERS[min(already, len(DIMINISHING_MULTIPLIERS) - 1)]
            obj_mult = _objective_multiplier(intent, audits[cid])
            marg_value = res.risk_adjusted_views_per_post * dim * obj_mult
            ratio = marg_value / max(fee, 1)

            # Skip low-value repeat posts if they drop sharply below the plan's best pick efficiency
            if already >= 1 and best_first_ratio > 0 and ratio < MIN_REPEAT_EFFICIENCY_FRAC * best_first_ratio:
                continue

            if ratio > best_ratio:
                best_ratio = ratio
                best_cid = cid

        if best_cid is None:
            break
        if posts_booked.get(best_cid, 0) == 0 and best_ratio > best_first_ratio:
            best_first_ratio = best_ratio
        fee = int(rc.loc[best_cid, "fee_per_post_inr"])
        posts_booked[best_cid] = posts_booked.get(best_cid, 0) + 1
        remaining -= fee
        total_booked_posts += 1

    # Build CreatorAllocation objects sorted by spend descending
    allocations: list[CreatorAllocation] = []
    tot_p10 = 0
    tot_p50 = 0
    tot_p90 = 0
    tot_posts = 0

    for cid, n_posts in posts_booked.items():
        pred = predictions[cid]
        audit = audits[cid]
        res = resolutions[cid]
        trend = trends.get(pred.primary_category)
        fee = int(rc.loc[cid, "fee_per_post_inr"])
        tier = str(rc.loc[cid, "tier_simulated"])
        spend = fee * n_posts

        # Sum diminishing expected returns across booked posts
        post_mult = sum(DIMINISHING_MULTIPLIERS[min(k, len(DIMINISHING_MULTIPLIERS) - 1)] for k in range(n_posts))
        exp_p10 = int(round(pred.pred_p10_views * post_mult))
        exp_p50 = int(round(pred.pred_p50_views * post_mult))
        exp_p90 = int(round(pred.pred_p90_views * post_mult))

        tot_p10 += exp_p10
        tot_p50 += exp_p50
        tot_p90 += exp_p90
        tot_posts += n_posts

        trend_st = trend.status if trend else "stable"
        trend_gr = trend.growth_pct if trend else 0.0
        why_picked = (
            f"Booked {n_posts} post(s) at simulated {format_inr(fee)}/post: expected {format_indian_int(exp_p50)} views "
            f"(80% range {format_indian_int(exp_p10)}–{format_indian_int(exp_p90)}), {pred.vs_usual_pct:+.1f}% vs usual, "
            f"brand fit {audit.brand_fit_score:.2f}, {pred.primary_category} {trend_st} ({trend_gr:+.1f}%)."
        )

        allocations.append(
            CreatorAllocation(
                creator_id=cid,
                primary_category=pred.primary_category,
                tier_simulated=tier,
                posts_booked=n_posts,
                fee_per_post_inr_simulated=fee,
                total_spend_inr_simulated=spend,
                budget_share_pct=round((spend / max(budget, 1)) * 100.0, 1),
                is_simulated_fee=True,
                expected_p10_views=exp_p10,
                expected_p50_views=exp_p50,
                expected_p90_views=exp_p90,
                vs_usual_pct=pred.vs_usual_pct,
                interval_width_ratio=pred.interval_width_ratio,
                confidence_label=pred.confidence_label,
                trend_status=trend_st,
                trend_growth_pct=trend_gr,
                trust_status=audit.trust_status,
                brand_fit_score=audit.brand_fit_score,
                conflict_type=res.conflict_type,
                resolution_note=res.explanation,
                why_picked=why_picked,
                drivers=pred.drivers,
                audit_flags=audit.flags,
            )
        )

    allocations.sort(key=lambda a: a.total_spend_inr_simulated, reverse=True)
    total_spend = budget - remaining
    cpm = (total_spend / (tot_p50 / 1000.0)) if tot_p50 > 0 else 0.0

    totals = PlanTotals(
        budget_inr_simulated=budget,
        total_spend_inr_simulated=total_spend,
        unspent_inr_simulated=remaining,
        utilization_pct=round((total_spend / max(budget, 1)) * 100.0, 1),
        creators_selected=len(allocations),
        total_posts_booked=tot_posts,
        expected_p10_views=tot_p10,
        expected_p50_views=tot_p50,
        expected_p90_views=tot_p90,
        expected_cpm_inr_simulated=round(cpm, 2),
    )

    # What was given up: top runner-ups NOT selected
    runner_ups: list[ExcludedCreatorNote] = []
    ranked_unselected = [
        cid for cid in eligible_ids if cid not in posts_booked and cid in rc.index
    ]
    ranked_unselected.sort(
        key=lambda cid: resolutions[cid].risk_adjusted_views_per_post / max(int(rc.loc[cid, "fee_per_post_inr"]), 1),
        reverse=True,
    )
    for cid in ranked_unselected[:4]:
        pred = predictions[cid]
        audit = audits[cid]
        res = resolutions[cid]
        fee = int(rc.loc[cid, "fee_per_post_inr"])
        if len(posts_booked) >= intent.max_creators:
            reason = f"Hit practical cap of {intent.max_creators} creators; slightly lower risk-adjusted value per ₹ than booked picks."
        elif total_booked_posts >= max_total_posts:
            reason = f"Reached practical post cap ({max_total_posts} posts for {format_inr(budget)}) to avoid low-impact fragmentation."
        elif fee > remaining:
            reason = f"Fee (simulated {format_inr(fee)}) exceeded remaining unspent budget ({format_inr(remaining)})."
        else:
            reason = f"Outranked on risk-adjusted expected views per ₹ ({res.conflict_type})."
        runner_ups.append(
            ExcludedCreatorNote(
                creator_id=cid,
                primary_category=pred.primary_category,
                fee_per_post_inr_simulated=fee,
                pred_p50_views=pred.pred_p50_views,
                brand_fit_score=audit.brand_fit_score,
                trust_status=audit.trust_status,
                reason_not_picked=reason,
            )
        )

    # Also compute disagreement highlights across selected + watchlist creators
    disagreement_highlights: list[str] = []
    for w in watchlist[:3]:
        disagreement_highlights.append(f"{w.creator_id}: {w.reason_held}")
    for a in allocations:
        if a.conflict_type != "aligned" and len(disagreement_highlights) < 5:
            disagreement_highlights.append(f"{a.creator_id}: {a.resolution_note}")

    disagreements_count = sum(
        1 for cid, r in resolutions.items() if r.conflict_type in ("rising_trend_plus_audit_flag", "high_upside_wide_interval", "strong_creator_cooling_trend", "audit_flag_check")
    )

    # What could prove the plan wrong (falsifiers — honest & concrete)
    falsifiers: list[str] = []
    wide_picks = [a for a in allocations if a.confidence_label == "low" or a.interval_width_ratio >= 8.0]
    if wide_picks:
        falsifiers.append(
            f"{len(wide_picks)} picked creator(s) have low confidence / wide 80% forecast ranges (e.g., {wide_picks[0].creator_id}: {wide_picks[0].interval_width_ratio:.1f}x p90/p10)."
        )
    cooling_picks = [a for a in allocations if a.trend_status == "cooling"]
    if cooling_picks:
        falsifiers.append(
            f"{len(cooling_picks)} picked creator(s) sit in a cooling category; faster-than-expected drop could push outcomes toward p10 ({tot_p10:,} views)."
        )
    flagged_picks = [a for a in allocations if a.trust_status == "check_required"]
    if flagged_picks:
        falsifiers.append(
            f"{len(flagged_picks)} booked creator(s) carry unresolved audit checks — audience quality should be confirmed before contract sign-off."
        )
    falsifiers.append(
        "Model was trained on YouTube India Trending snapshots (survivorship bias & variable snapshot window); non-trending sponsored posts can deliver lower reach."
    )
    falsifiers.append(
        "All ₹ creator fees are simulated; real negotiated rates could shift cost-efficiency rankings."
    )

    tradeoffs = TradeoffSummary(
        what_was_given_up=runner_ups,
        what_could_prove_it_wrong=falsifiers,
        disagreements_settled_count=disagreements_count,
        disagreement_highlights=disagreement_highlights,
    )

    return totals, allocations, watchlist, tradeoffs


def explain_creator_status(
    creator_id: str,
    allocations: list[CreatorAllocation],
    predictions: dict[str, InfluencerPrediction],
    audits: dict[str, AuditAssessment],
    resolutions: dict[str, ConflictResolution],
    trends: dict[str, TrendSignal],
    rate_cards: pd.DataFrame,
    intent: CampaignIntent,
) -> dict:
    """Deterministic explanation for follow-ups like 'Why not Creator_012?'"""
    cid = creator_id.strip()
    if cid not in predictions:
        return {
            "creator_id": cid,
            "found": False,
            "answer": f"{cid} has no post history strictly before the planning cutoff date.",
        }

    rc = rate_cards.set_index("creator_id")
    fee = int(rc.loc[cid, "fee_per_post_inr"]) if cid in rc.index else 0
    pred = predictions[cid]
    audit = audits[cid]
    res = resolutions[cid]
    trend = trends.get(pred.primary_category)
    booked = next((a for a in allocations if a.creator_id == cid), None)

    if booked:
        answer = (
            f"{cid} IS in the plan with {booked.posts_booked} post(s) (simulated {format_inr(booked.total_spend_inr_simulated)}, "
            f"{booked.budget_share_pct:.1f}% of budget). Expected {format_indian_int(booked.expected_p50_views)} views "
            f"(80% range {format_indian_int(booked.expected_p10_views)}–{format_indian_int(booked.expected_p90_views)}). {res.explanation}"
        )
    else:
        answer = (
            f"{cid} was NOT booked in this {format_inr(intent.budget_inr)} plan. "
            f"Simulated fee: {format_inr(fee)}/post | Forecast: {format_indian_int(pred.pred_p50_views)} views "
            f"(80% range {format_indian_int(pred.pred_p10_views)}–{format_indian_int(pred.pred_p90_views)}, {pred.vs_usual_pct:+.1f}% vs usual) | "
            f"Brand fit: {audit.brand_fit_score:.2f} | Trend: {trend.status if trend else 'stable'} "
            f"({trend.growth_pct if trend else 0.0:+.1f}%) | Audit: {audit.trust_status}. "
            f"Decision ({res.conflict_type.replace('_', ' ')}): {res.explanation}"
        )
        if audit.flags:
            answer += " Checks noted: " + " ".join(audit.flags)

    return {
        "creator_id": cid,
        "found": True,
        "in_plan": booked is not None,
        "fee_per_post_inr_simulated": fee,
        "pred_p50_views": pred.pred_p50_views,
        "pred_p10_views": pred.pred_p10_views,
        "pred_p90_views": pred.pred_p90_views,
        "brand_fit_score": audit.brand_fit_score,
        "trust_status": audit.trust_status,
        "audit_flags": audit.flags,
        "conflict_type": res.conflict_type,
        "answer": answer,
    }
