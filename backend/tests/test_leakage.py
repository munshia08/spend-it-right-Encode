"""Verify causal pre-post features cannot leak future or same-post outcome metrics."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.features import FEATURE_COLS, build_causal_features


def test_no_post_hoc_columns_in_features() -> None:
    forbidden = {"views", "likes", "dislikes", "comment_count", "engagement", "engagement_rate", "trending_date", "hours_to_snapshot", "target_log_views"}
    assert forbidden.isdisjoint(set(FEATURE_COLS)), f"Leakage columns in FEATURE_COLS: {forbidden & set(FEATURE_COLS)}"


def test_future_perturbation_does_not_change_past_features() -> None:
    base = pd.DataFrame(
        [
            {
                "post_id": "Post_00001",
                "creator_id": "Creator_001",
                "publish_time": "2018-01-01 10:00:00",
                "category_id": 24,
                "category_name": "Entertainment",
                "hours_to_snapshot": 24.0,
                "title": "First video",
                "tags": "tag1, tag2",
                "description": "hello",
                "views": 10000,
                "likes": 500,
                "comment_count": 50,
                "engagement": 550,
                "engagement_rate": 0.055,
            },
            {
                "post_id": "Post_00002",
                "creator_id": "Creator_001",
                "publish_time": "2018-01-05 10:00:00",
                "category_id": 24,
                "category_name": "Entertainment",
                "hours_to_snapshot": 24.0,
                "title": "Second video",
                "tags": "tag1",
                "description": "world",
                "views": 20000,
                "likes": 1000,
                "comment_count": 100,
                "engagement": 1100,
                "engagement_rate": 0.055,
            },
            {
                "post_id": "Post_00003",
                "creator_id": "Creator_001",
                "publish_time": "2018-01-10 10:00:00",
                "category_id": 24,
                "category_name": "Entertainment",
                "hours_to_snapshot": 24.0,
                "title": "Third video",
                "tags": "tag1",
                "description": "test",
                "views": 30000,
                "likes": 1500,
                "comment_count": 150,
                "engagement": 1650,
                "engagement_rate": 0.055,
            },
        ]
    )
    perturbed = base.copy()
    perturbed.loc[2, "views"] = 999_999_999
    perturbed.loc[2, "likes"] = 50_000_000
    perturbed.loc[2, "engagement"] = 50_000_000

    f1 = build_causal_features(base)
    f2 = build_causal_features(perturbed)

    # Rows 0 and 1 features MUST be identical even when row 2 explodes, and row 2's own features MUST NOT see row 2's outcome!
    for idx in [0, 1, 2]:
        np.testing.assert_allclose(
            f1.loc[idx, FEATURE_COLS].to_numpy(dtype=np.float64),
            f2.loc[idx, FEATURE_COLS].to_numpy(dtype=np.float64),
            equal_nan=True,
        )
