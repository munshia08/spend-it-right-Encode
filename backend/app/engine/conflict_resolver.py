"""Conflict Resolver — deterministically settles disagreements among the 3 agents.

Every conflict produces an explicit `conflict_type`, `resolution_action`,
`max_posts`, `score_multiplier`, and plain-English explanation grounded in exact numbers.
"""

from __future__ import annotations

from backend.app.schemas import (
    AuditAssessment,
    CampaignIntent,
    ConflictResolution,
    InfluencerPrediction,
    TrendSignal,
)

LOW_BRAND_FIT_THRESHOLD = 0.22
WIDE_INTERVAL_RATIO = 8.0


def resolve_conflicts(
    predictions: dict[str, InfluencerPrediction],
    audits: dict[str, AuditAssessment],
    trends: dict[str, TrendSignal],
    intent: CampaignIntent,
) -> dict[str, ConflictResolution]:
    """Settle 3-agent signals into one deterministic eligibility & scoring decision per creator."""
    excluded_set = {c.strip() for c in intent.excluded_creators}
    forced_set = {c.strip() for c in intent.forced_creators}
    resolutions: dict[str, ConflictResolution] = {}

    for cid, pred in predictions.items():
        audit = audits.get(cid)
        if audit is None:
            continue
        trend = trends.get(pred.primary_category)
        trend_status = trend.status if trend else "stable"
        trend_growth = trend.growth_pct if trend else 0.0

        # Base downside-aware expected views per post
        base_risk_views = 0.75 * pred.pred_p50_views + 0.25 * pred.pred_p10_views

        # 1) Explicit manager overrides take top precedence
        if cid in excluded_set:
            resolutions[cid] = ConflictResolution(
                creator_id=cid,
                conflict_type="manually_excluded",
                resolution_action="excluded",
                max_posts=0,
                score_multiplier=0.0,
                risk_adjusted_views_per_post=0,
                explanation=f"Excluded per manager instruction.",
            )
            continue

        if cid in forced_set:
            resolutions[cid] = ConflictResolution(
                creator_id=cid,
                conflict_type="manually_forced",
                resolution_action="eligible_capped_trial" if audit.trust_status == "check_required" else "eligible_full",
                max_posts=1 if audit.trust_status == "check_required" else 2,
                score_multiplier=1.0,
                risk_adjusted_views_per_post=int(round(base_risk_views)),
                explanation=f"Included per manager override ({'capped at 1 test post due to audit check' if audit.trust_status == 'check_required' else 'up to 2 posts'}).",
            )
            continue

        # 2) Hard avoid-keyword hit
        if audit.avoid_keyword_hit:
            resolutions[cid] = ConflictResolution(
                creator_id=cid,
                conflict_type="avoid_keyword_excluded",
                resolution_action="excluded",
                max_posts=0,
                score_multiplier=0.0,
                risk_adjusted_views_per_post=0,
                explanation=f"Held out because recent content matched an avoid keyword in the brief.",
            )
            continue

        # 3) Low brand fit (even if metrics are clean and views are high)
        if audit.brand_fit_score < LOW_BRAND_FIT_THRESHOLD and not audit.category_match:
            resolutions[cid] = ConflictResolution(
                creator_id=cid,
                conflict_type="low_brand_fit",
                resolution_action="excluded",
                max_posts=0,
                score_multiplier=0.0,
                risk_adjusted_views_per_post=0,
                explanation=(
                    f"Strong metrics ({pred.pred_p50_views:,} expected views) but low brand fit "
                    f"({audit.brand_fit_score:.2f}) in {pred.primary_category} vs. campaign goal."
                ),
            )
            continue

        # 4) Disagreement: Rising trend + Audit flag -> hold on watchlist (or cap at 1 test post if manager allows)
        if trend_status == "rising" and audit.trust_status == "check_required":
            action = "eligible_capped_trial" if intent.allow_flagged_creators else "watchlist_hold"
            mult = 0.72
            risk_views = 0.55 * pred.pred_p50_views + 0.45 * pred.pred_p10_views
            resolutions[cid] = ConflictResolution(
                creator_id=cid,
                conflict_type="rising_trend_plus_audit_flag",
                resolution_action=action,
                max_posts=1 if action == "eligible_capped_trial" else 0,
                score_multiplier=mult,
                risk_adjusted_views_per_post=int(round(risk_views * mult)),
                explanation=(
                    f"Agents disagree: Trend Scout sees {pred.primary_category} rising ({trend_growth:+.1f}%), "
                    f"while Campaign Auditor flagged {len(audit.flags)} item(s) worth checking. "
                    + (
                        "Capped at 1 trial post per manager override."
                        if action == "eligible_capped_trial"
                        else "Held on watchlist pending verification rather than auto-allocating full spend."
                    )
                ),
            )
            continue

        # 5) General audit flag (stable/cooling trend + check required)
        if audit.trust_status == "check_required":
            action = "eligible_capped_trial" if intent.allow_flagged_creators else "watchlist_hold"
            mult = 0.75
            risk_views = 0.55 * pred.pred_p50_views + 0.45 * pred.pred_p10_views
            resolutions[cid] = ConflictResolution(
                creator_id=cid,
                conflict_type="audit_flag_check",
                resolution_action=action,
                max_posts=1 if action == "eligible_capped_trial" else 0,
                score_multiplier=mult,
                risk_adjusted_views_per_post=int(round(risk_views * mult)),
                explanation=(
                    f"Campaign Auditor flagged {len(audit.flags)} item(s) worth checking before booking "
                    + ("(capped at 1 test post)." if action == "eligible_capped_trial" else "(placed on watchlist).")
                ),
            )
            continue

        # 6) Disagreement: High upside + wide [p10, p90] uncertainty interval -> risk-adjusted trial spend
        if pred.interval_width_ratio >= WIDE_INTERVAL_RATIO or pred.prior_post_count < 5:
            risk_views = 0.50 * pred.pred_p50_views + 0.50 * pred.pred_p10_views
            mult = 1.05 if trend_status == "rising" else (0.85 if trend_status == "cooling" else 1.0)
            resolutions[cid] = ConflictResolution(
                creator_id=cid,
                conflict_type="high_upside_wide_interval",
                resolution_action="eligible_capped_trial",
                max_posts=1,
                score_multiplier=mult,
                risk_adjusted_views_per_post=int(round(risk_views * mult)),
                explanation=(
                    f"Wide 80% forecast range ({pred.interval_width_ratio:.1f}x p90/p10, {pred.prior_post_count} prior posts) "
                    f"— blended toward downside p10 and capped at 1 trial post."
                ),
            )
            continue

        # 7) Disagreement: Strong creator + cooling category trend -> damp multiplier
        if trend_status == "cooling":
            mult = 0.85
            resolutions[cid] = ConflictResolution(
                creator_id=cid,
                conflict_type="strong_creator_cooling_trend",
                resolution_action="eligible_full",
                max_posts=2,
                score_multiplier=mult,
                risk_adjusted_views_per_post=int(round(base_risk_views * mult)),
                explanation=(
                    f"Creator metrics are clean, but {pred.primary_category} is cooling ({trend_growth:+.1f}%) "
                    f"— applied a {mult:.2f}x damping multiplier."
                ),
            )
            continue

        # 8) Aligned across all 3 agents
        mult = 1.10 if trend_status == "rising" else 1.00
        # Slight fit boost rewards creators closely aligned with campaign brief
        fit_mult = 0.70 + 0.60 * audit.brand_fit_score
        total_mult = mult * fit_mult
        resolutions[cid] = ConflictResolution(
            creator_id=cid,
            conflict_type="aligned",
            resolution_action="eligible_full",
            max_posts=2,
            score_multiplier=round(total_mult, 3),
            risk_adjusted_views_per_post=int(round(base_risk_views * total_mult)),
            explanation=(
                f"All 3 agents aligned: clean audit, brand fit {audit.brand_fit_score:.2f}, "
                f"{pred.primary_category} {trend_status} ({trend_growth:+.1f}%)."
            ),
        )
    return resolutions
