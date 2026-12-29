"""Trend Scout Agent — leak-free category/topic momentum strictly before as_of_date.

Computes for every category using ONLY posts with publish_time < as_of_date:
- Recent 30-day vs. prior 60-day median views (sample-size smoothed growth %)
- OLS weekly slope of median log1p(views) over the trailing 12 weeks
- Deterministic label: "rising", "stable", or "cooling"
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.app.schemas import TrendSignal


def run_trend_scout(
    posts_df: pd.DataFrame,
    as_of_date: pd.Timestamp,
    recent_days: int = 30,
    prior_days: int = 60,
    lookback_weeks: int = 12,
) -> dict[str, TrendSignal]:
    """Return mapping category_name -> TrendSignal using strictly past posts."""
    hist = posts_df[posts_df["publish_time"] < as_of_date].copy()
    if hist.empty:
        return {}

    recent_start = as_of_date - pd.Timedelta(days=recent_days)
    prior_start = recent_start - pd.Timedelta(days=prior_days)
    slope_start = as_of_date - pd.Timedelta(weeks=lookback_weeks)

    global_med = float(hist["views"].median()) if not hist.empty else 100_000.0
    signals: dict[str, TrendSignal] = {}

    for cat, g in hist.groupby("category_name"):
        recent = g[(g["publish_time"] >= recent_start) & (g["publish_time"] < as_of_date)]
        prior = g[(g["publish_time"] >= prior_start) & (g["publish_time"] < recent_start)]

        r_cnt = int(len(recent))
        p_cnt = int(len(prior))
        r_med_raw = float(recent["views"].median()) if r_cnt > 0 else global_med
        p_med_raw = float(prior["views"].median()) if p_cnt > 0 else global_med

        # Empirical-Bayes smoothing toward prior/global baseline for small categories
        shrink = 5.0
        r_med_sm = (r_cnt * r_med_raw + shrink * p_med_raw) / (r_cnt + shrink)
        p_med_sm = (p_cnt * p_med_raw + shrink * global_med) / (p_cnt + shrink)
        growth_pct = ((r_med_sm - p_med_sm) / max(p_med_sm, 1.0)) * 100.0

        # Weekly OLS slope on median log1p(views) across trailing 12 weeks
        sw = g[g["publish_time"] >= slope_start].copy()
        if len(sw) >= 6:
            sw["week_idx"] = ((sw["publish_time"] - slope_start) / pd.Timedelta(weeks=1)).astype(int)
            weekly = sw.groupby("week_idx")["views"].median().apply(np.log1p)
            if len(weekly) >= 3:
                x = weekly.index.to_numpy(dtype=np.float64)
                y = weekly.to_numpy(dtype=np.float64)
                slope = float(np.polyfit(x, y, 1)[0])
            else:
                slope = 0.0
        else:
            slope = 0.0

        # Deterministic label
        if r_cnt < 3 and p_cnt < 3:
            status = "stable"
        elif growth_pct >= 10.0 or (growth_pct >= 5.0 and slope >= 0.03):
            status = "rising"
        elif growth_pct <= -10.0 or (growth_pct <= -5.0 and slope <= -0.03):
            status = "cooling"
        else:
            status = "stable"

        summary = (
            f"{cat} is {status}: {growth_pct:+.1f}% vs prior 60d "
            f"({r_cnt} recent posts, slope {slope:+.3f} log-views/wk)."
        )
        signals[str(cat)] = TrendSignal(
            category=str(cat),
            status=status,
            recent_posts_30d=r_cnt,
            prior_posts_60d=p_cnt,
            recent_median_views=int(round(r_med_raw)),
            prior_median_views=int(round(p_med_raw)),
            growth_pct=round(float(growth_pct), 1),
            weekly_slope_log=round(float(slope), 4),
            summary=summary,
        )
    return signals
