"""Pydantic v2 schemas for Spend It Right backend API and agent contracts."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class CampaignIntent(BaseModel):
    raw_goal: str
    budget_inr: int = Field(default=1_000_000, ge=15_000, le=50_000_000)
    product: str = "General consumer campaign"
    audience: str = "General Indian youth & digital audience"
    primary_objective: Literal["reach", "engagement", "balanced"] = "balanced"
    target_categories: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    avoid_keywords: list[str] = Field(default_factory=list)
    max_creators: int = Field(default=8, ge=1, le=20)
    allow_flagged_creators: bool = False
    excluded_creators: list[str] = Field(default_factory=list)
    forced_creators: list[str] = Field(default_factory=list)
    is_simulated_brief: bool = True


class TrendSignal(BaseModel):
    category: str
    status: Literal["rising", "stable", "cooling"]
    recent_posts_30d: int
    prior_posts_60d: int
    recent_median_views: int
    prior_median_views: int
    growth_pct: float
    weekly_slope_log: float
    summary: str


class InfluencerPrediction(BaseModel):
    creator_id: str
    primary_category: str
    prior_post_count: int
    usual_median_views: int
    pred_p10_views: int
    pred_p50_views: int
    pred_p90_views: int
    vs_usual_pct: float
    interval_width_ratio: float
    confidence_label: Literal["high", "moderate", "low"]
    drivers: list[str]


class AuditAssessment(BaseModel):
    creator_id: str
    trust_status: Literal["clean", "check_required"]
    flags: list[str]
    brand_fit_score: float = Field(ge=0.0, le=1.0)
    category_match: bool
    avoid_keyword_hit: bool
    max_view_spike_ratio: float
    median_engagement_rate_pct: float
    summary: str


class ConflictResolution(BaseModel):
    creator_id: str
    conflict_type: Literal[
        "aligned",
        "rising_trend_plus_audit_flag",
        "high_upside_wide_interval",
        "strong_creator_cooling_trend",
        "audit_flag_check",
        "low_brand_fit",
        "avoid_keyword_excluded",
        "manually_excluded",
        "manually_forced",
    ]
    resolution_action: Literal["eligible_full", "eligible_capped_trial", "watchlist_hold", "excluded"]
    max_posts: int = Field(ge=0, le=3)
    score_multiplier: float
    risk_adjusted_views_per_post: int
    explanation: str


class CreatorAllocation(BaseModel):
    creator_id: str
    primary_category: str
    tier_simulated: str
    posts_booked: int
    fee_per_post_inr_simulated: int
    total_spend_inr_simulated: int
    budget_share_pct: float
    is_simulated_fee: bool = True
    expected_p10_views: int
    expected_p50_views: int
    expected_p90_views: int
    vs_usual_pct: float
    interval_width_ratio: float
    confidence_label: Literal["high", "moderate", "low"]
    trend_status: Literal["rising", "stable", "cooling"]
    trend_growth_pct: float
    trust_status: Literal["clean", "check_required"]
    brand_fit_score: float
    conflict_type: str
    resolution_note: str
    why_picked: str
    drivers: list[str]
    audit_flags: list[str]


class WatchlistItem(BaseModel):
    creator_id: str
    primary_category: str
    fee_per_post_inr_simulated: int
    pred_p50_views: int
    trend_status: Literal["rising", "stable", "cooling"]
    trend_growth_pct: float
    brand_fit_score: float
    conflict_type: str
    reason_held: str
    audit_flags: list[str]


class ExcludedCreatorNote(BaseModel):
    creator_id: str
    primary_category: str
    fee_per_post_inr_simulated: int
    pred_p50_views: int
    brand_fit_score: float
    trust_status: Literal["clean", "check_required"]
    reason_not_picked: str


class TradeoffSummary(BaseModel):
    what_was_given_up: list[ExcludedCreatorNote]
    what_could_prove_it_wrong: list[str]
    disagreements_settled_count: int
    disagreement_highlights: list[str]


class PlanTotals(BaseModel):
    budget_inr_simulated: int
    total_spend_inr_simulated: int
    unspent_inr_simulated: int
    utilization_pct: float
    creators_selected: int
    total_posts_booked: int
    expected_p10_views: int
    expected_p50_views: int
    expected_p90_views: int
    expected_cpm_inr_simulated: float


class PlanPayload(BaseModel):
    plan_id: str
    as_of_date: str
    is_simulated_brief: bool = True
    is_simulated_pricing: bool = True
    simulated_label: str = "Simulated campaign brief and ₹ creator fees (real historical post outcomes)"
    intent: CampaignIntent
    totals: PlanTotals
    allocations: list[CreatorAllocation]
    watchlist: list[WatchlistItem]
    top_trends: list[TrendSignal]
    tradeoffs: TradeoffSummary
    executive_summary: str
    grounding_status: Literal["grounded_llm", "deterministic_template", "fallback_ungrounded_number_blocked"]
    llm_mode: str
    ungrounded_numbers_blocked: list[str] = Field(default_factory=list)


class PlanRequest(BaseModel):
    goal: str = Field(..., min_length=5, max_length=1000)
    as_of_date: str | None = None


class ClarificationResponse(BaseModel):
    needs_clarification: Literal[True] = True
    question: str
    missing_aspects: list[str]
    options: list[str]
    original_goal: str


class ReviseRequest(BaseModel):
    current_intent: CampaignIntent
    message: str = Field(..., min_length=2, max_length=600)
    as_of_date: str | None = None


class ReviseResponse(BaseModel):
    action_taken: str
    explanation: str
    creator_qa: dict[str, Any] | None = None
    delta_summary: dict[str, Any] | None = None
    plan: PlanPayload
