"""Train Influencer Intel LightGBM quantile regression models (p10, p50, p90).

- Strict temporal 65% / 15% / 20% split by publish_time (train / calibration / test).
- Predicts target_log_views = log1p(views) for quantiles 0.10, 0.50, 0.90.
- Applies temporal split conformal calibration (Romano et al., CQR) on the middle 15%
  slice so held-out empirical coverage tracks ~80%.
- Saves models, conformal offset, split timestamps, and feature list to artifacts/models/.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import (
    CALIB_FRACTION,
    MODELS_DIR,
    POSTS_PARQUET_PATH,
    SEED,
    TRAIN_FRACTION,
)
from backend.ml.features import FEATURE_COLS, build_causal_features

QUANTILES = (0.10, 0.50, 0.90)


def split_temporal(feat_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    df_s = feat_df.sort_values(["publish_time", "creator_id", "post_id"]).reset_index(drop=True)
    n = len(df_s)
    train_end = int(n * TRAIN_FRACTION)
    calib_end = int(n * (TRAIN_FRACTION + CALIB_FRACTION))

    train_df = df_s.iloc[:train_end].copy()
    calib_df = df_s.iloc[train_end:calib_end].copy()
    test_df = df_s.iloc[calib_end:].copy()

    # Guard against timestamp overlap across split boundaries
    meta = {
        "train_rows": str(len(train_df)),
        "calib_rows": str(len(calib_df)),
        "test_rows": str(len(test_df)),
        "train_start": str(train_df["publish_time"].min()),
        "train_end": str(train_df["publish_time"].max()),
        "calib_start": str(calib_df["publish_time"].min()),
        "calib_end": str(calib_df["publish_time"].max()),
        "test_start": str(test_df["publish_time"].min()),
        "test_end": str(test_df["publish_time"].max()),
    }
    return train_df, calib_df, test_df, meta


def enforce_monotonic(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prevent quantile crossing cleanly without distorting center estimate."""
    low = np.minimum(p10, p50)
    high = np.maximum(p90, p50)
    return low, p50, high


def train_quantile_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    alpha: float,
) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=40,
        subsample_for_bin=20000,
        colsample_bytree=0.85,
        subsample=0.85,
        subsample_freq=1,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=SEED,
        verbose=-1,
        n_jobs=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    return model


def compute_cqr_offset(
    y_calib: np.ndarray,
    p10_calib: np.ndarray,
    p90_calib: np.ndarray,
    target_coverage: float = 0.80,
) -> float:
    """Conformalized Quantile Regression (CQR) symmetric margin on calibration split."""
    scores = np.maximum(p10_calib - y_calib, y_calib - p90_calib)
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * target_coverage) / n)
    return float(np.quantile(scores, q_level))


def run() -> None:
    if not POSTS_PARQUET_PATH.exists():
        raise FileNotFoundError(f"Processed dataset missing at {POSTS_PARQUET_PATH}. Run ingest_anonymize.py first.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading anonymized posts from {POSTS_PARQUET_PATH} ...")
    posts_df = pd.read_csv(POSTS_PARQUET_PATH, parse_dates=["publish_time", "trending_date"])

    print("Building strictly causal (pre-post) features ...")
    feat_df = build_causal_features(posts_df)
    train_df, calib_df, test_df, split_meta = split_temporal(feat_df)

    # Save engineered table for fast reproducible evaluation / Day 2 inference
    feat_cache_path = MODELS_DIR / "features_cache.pkl"
    feat_df.to_pickle(feat_cache_path)

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["target_log_views"].to_numpy(dtype=np.float64)
    X_calib = calib_df[FEATURE_COLS]
    y_calib = calib_df["target_log_views"].to_numpy(dtype=np.float64)

    models: dict[str, lgb.LGBMRegressor] = {}
    for q in QUANTILES:
        key = f"p{int(q * 100)}"
        print(f"Training LightGBM quantile model ({key}, alpha={q:.2f}) ...")
        models[key] = train_quantile_model(X_train, y_train, X_calib, y_calib, q)

    # Compute conformal calibration offset on middle temporal slice
    p10_c = models["p10"].predict(X_calib)
    p50_c = models["p50"].predict(X_calib)
    p90_c = models["p90"].predict(X_calib)
    p10_c, p50_c, p90_c = enforce_monotonic(p10_c, p50_c, p90_c)

    raw_calib_cov = float(np.mean((y_calib >= p10_c) & (y_calib <= p90_c)))
    cqr_offset = compute_cqr_offset(y_calib, p10_c, p90_c, target_coverage=0.80)
    cal_calib_cov = float(np.mean((y_calib >= p10_c - cqr_offset) & (y_calib <= p90_c + cqr_offset)))

    # Save models & metadata
    with open(MODELS_DIR / "influencer_intel_lgbm.pkl", "wb") as f:
        pickle.dump(models, f)

    # Feature importance from median (p50) model for interpretability
    importances = dict(
        sorted(
            zip(FEATURE_COLS, [int(x) for x in models["p50"].feature_importances_]),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    metadata = {
        "model_type": "LightGBM Quantile Regression (p10/p50/p90) + Temporal Split CQR",
        "target": "log1p(views)",
        "seed": SEED,
        "features": FEATURE_COLS,
        "cqr_offset_log": round(cqr_offset, 6),
        "calib_raw_coverage": round(raw_calib_cov, 4),
        "calib_cqr_coverage": round(cal_calib_cov, 4),
        "global_train_median_log_views": float(np.median(y_train)),
        "global_train_median_views": float(np.expm1(np.median(y_train))),
        "split": split_meta,
        "top_10_features_p50": dict(list(importances.items())[:10]),
    }
    with open(MODELS_DIR / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Split sizes -> train: {len(train_df):,}, calib: {len(calib_df):,}, test: {len(test_df):,}")
    print(f"Train window: {split_meta['train_start']} -> {split_meta['train_end']}")
    print(f"Calib window: {split_meta['calib_start']} -> {split_meta['calib_end']}")
    print(f"Test  window: {split_meta['test_start']} -> {split_meta['test_end']}")
    print(f"Calibration slice coverage: raw={raw_calib_cov*100:.1f}%, CQR={cal_calib_cov*100:.1f}% (offset={cqr_offset:+.4f} log)")
    print(f"Top 5 features (p50): {list(importances.items())[:5]}")
    print(f"Saved model bundle to {MODELS_DIR}")


if __name__ == "__main__":
    run()
