"""Generate reproducible SIMULATED ₹ rate cards per anonymized creator.

IMPORTANT:
- Prices are SIMULATED (labeled `is_simulated = True`).
- Derived strictly from pre-test creator history (posts strictly before `test_start`)
  so pricing NEVER leaks held-out test outcomes.
- Includes realistic market jitter (~±25%) so cost-per-view varies across creators,
  mirroring real creator pricing inefficiencies.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import (
    CALIB_FRACTION,
    POSTS_PARQUET_PATH,
    RATE_CARDS_PATH,
    SEED,
    TRAIN_FRACTION,
)


def compute_temporal_cutoffs(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    df_sorted = df.sort_values("publish_time").reset_index(drop=True)
    n = len(df_sorted)
    train_end_idx = int(n * TRAIN_FRACTION)
    calib_end_idx = int(n * (TRAIN_FRACTION + CALIB_FRACTION))
    calib_start = pd.Timestamp(df_sorted.loc[train_end_idx, "publish_time"])
    test_start = pd.Timestamp(df_sorted.loc[calib_end_idx, "publish_time"])
    return calib_start, test_start


def round_inr(val: float) -> int:
    """Round simulated fee cleanly to nearest ₹5,000 (minimum ₹15,000)."""
    return int(max(15_000, round(val / 5_000.0) * 5_000))


def run() -> None:
    df = pd.read_csv(POSTS_PARQUET_PATH, parse_dates=["publish_time", "trending_date"])
    _, test_start = compute_temporal_cutoffs(df)

    # Strictly pre-test data for simulated pricing so no test leakage enters rate cards
    pre_test = df[df["publish_time"] < test_start].copy()
    global_median_views = float(pre_test["views"].median())

    rng = np.random.default_rng(SEED)
    rows = []
    for creator_id in sorted(df["creator_id"].unique()):
        c_pre = pre_test[pre_test["creator_id"] == creator_id]
        if len(c_pre) > 0:
            est_views = float(c_pre["views"].median())
            est_eng_rate = float(c_pre["engagement_rate"].median())
            pre_posts = int(len(c_pre))
        else:
            est_views = global_median_views
            est_eng_rate = float(pre_test["engagement_rate"].median())
            pre_posts = 0

        # Tiered simulated CPM (₹ per 1,000 views) — reflects real Indian creator market
        if est_views >= 1_500_000:
            base_cpm = 210.0
            tier = "Mega"
        elif est_views >= 500_000:
            base_cpm = 185.0
            tier = "Macro"
        elif est_views >= 150_000:
            base_cpm = 155.0
            tier = "Mid"
        else:
            base_cpm = 125.0
            tier = "Micro"

        # Add reproducible market noise (±25%) + small cap so ₹10L backs multiple creators
        jitter = float(rng.uniform(0.75, 1.25))
        eng_premium = float(np.clip(1.0 + (est_eng_rate - 0.03) * 2.5, 0.90, 1.30))
        raw_fee = (est_views / 1000.0) * base_cpm * jitter * eng_premium
        # Keep fees within realistic single-post campaign band: ₹15k to ₹3.5L
        fee_inr = round_inr(float(np.clip(raw_fee, 15_000, 350_000)))

        rows.append(
            {
                "creator_id": creator_id,
                "tier_simulated": tier,
                "fee_per_post_inr": fee_inr,
                "implied_cpm_inr": round(fee_inr / max(est_views / 1000.0, 1.0), 1),
                "pre_test_posts": pre_posts,
                "pre_test_median_views": round(est_views, 1),
                "is_simulated": True,
                "pricing_basis": f"Simulated from pre-{test_start.strftime('%Y-%m-%d')} median views + tier CPM + seeded jitter",
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RATE_CARDS_PATH, index=False)
    print(
        f"Generated {len(out_df)} SIMULATED ₹ rate cards "
        f"(min ₹{out_df['fee_per_post_inr'].min():,}, "
        f"median ₹{out_df['fee_per_post_inr'].median():,.0f}, "
        f"max ₹{out_df['fee_per_post_inr'].max():,})."
    )
    print(f"Pricing cutoff (strictly pre-test): < {test_start}")
    print(f"Saved: {RATE_CARDS_PATH}")


if __name__ == "__main__":
    run()
