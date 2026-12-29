"""Run, print, and save ALL 4 mandatory validation checks for Spend It Right.

Checks executed on strictly held-out later posts (temporal test split):
1. Test on later posts (MAE, RMSE, sMAPE, Spearman + honest failure slices & leakage caveats)
2. Compare with two baselines:
   - Baseline A: Creator's own recent average (trailing <=5 prior posts)
   - Baseline B: Gemini LLM asked to guess from same pre-post info
                 (live API when GEMINI_API_KEY is set; clearly labeled offline fallback otherwise)
3. Check 80% confidence interval calibration (raw LightGBM vs. temporal CQR + by history bucket)
4. ₹10,00,000 budget backtest on later posts vs. top-followed creators proxy
   (uses labeled simulated ₹ rate cards; notes subscriber count absence transparently)
"""

from __future__ import annotations

import json
import hashlib
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import (
    DEFAULT_BUDGET_INR,
    MODELS_DIR,
    RATE_CARDS_PATH,
    SEED,
    VALIDATION_REPORT_PATH,
)
from backend.app.services.llm import GeminiClient
from backend.ml.features import FEATURE_COLS
from backend.ml.train import enforce_monotonic, split_temporal


def regression_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict[str, float]:
    y_true = np.expm1(y_true_log)
    y_pred = np.clip(np.expm1(y_pred_log), 0.0, None)

    mae_log = float(np.mean(np.abs(y_true_log - y_pred_log)))
    rmse_log = float(np.sqrt(np.mean((y_true_log - y_pred_log) ** 2)))
    mae_views = float(np.mean(np.abs(y_true - y_pred)))
    smape = float(np.mean(2.0 * np.abs(y_true - y_pred) / np.maximum(y_true + y_pred, 1.0)) * 100.0)
    corr = float(spearmanr(y_true, y_pred).statistic)
    if np.isnan(corr):
        corr = 0.0
    return {
        "mae_log": round(mae_log, 4),
        "rmse_log": round(rmse_log, 4),
        "mae_views": round(mae_views, 0),
        "smape_pct": round(smape, 2),
        "spearman_r": round(corr, 4),
    }


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff)))


def run_budget_backtest(
    test_df: pd.DataFrame,
    rate_cards: pd.DataFrame,
    pre_test_df: pd.DataFrame,
    budget_inr: int = DEFAULT_BUDGET_INR,
    max_share_per_creator: float = 0.25,
) -> dict[str, Any]:
    """Compare realized test-period outcomes for ₹10,00,000 budget:
    - Our Influencer Intel picks (highest expected risk-adjusted views per ₹)
    - Top-followed proxy baseline (highest pre-test median views; true subscriber count unavailable)
    """
    rc = rate_cards.set_index("creator_id")

    # Aggregate each creator's FIRST held-out test post (simulates booking 1 upcoming campaign post)
    # Wait: use up to 2 held-out posts per creator? Keeping 1 next-post per creator makes comparison clean & fair.
    next_posts = (
        test_df.sort_values("publish_time")
        .groupby("creator_id", as_index=False)
        .first()
    )
    next_posts = next_posts[next_posts["creator_id"].isin(rc.index)].copy()
    next_posts["fee_inr"] = next_posts["creator_id"].map(rc["fee_per_post_inr"])
    next_posts["pre_test_median_views"] = next_posts["creator_id"].map(rc["pre_test_median_views"])
    next_posts["tier_simulated"] = next_posts["creator_id"].map(rc["tier_simulated"])

    # Slight downside-aware score using trained quantile interval (0.75 * p50 + 0.25 * p10)
    next_posts["pred_views_risk_adj"] = (
        0.75 * np.expm1(next_posts["pred_p50"]) + 0.25 * np.expm1(next_posts["pred_p10_cqr"])
    )
    next_posts["value_per_inr_model"] = next_posts["pred_views_risk_adj"] / next_posts["fee_inr"]

    cap_inr = budget_inr * max_share_per_creator

    def greedy_pick(candidates: pd.DataFrame, score_col: str) -> dict[str, Any]:
        remaining = budget_inr
        picks = []
        for row in candidates.sort_values(score_col, ascending=False).itertuples(index=False):
            fee = int(row.fee_inr)
            if fee <= remaining and fee <= cap_inr:
                picks.append(
                    {
                        "creator_id": row.creator_id,
                        "tier_simulated": row.tier_simulated,
                        "fee_inr_simulated": fee,
                        "pred_p50_views": int(round(np.expm1(row.pred_p50))),
                        "pred_p10_views": int(round(np.expm1(row.pred_p10_cqr))),
                        "pred_p90_views": int(round(np.expm1(row.pred_p90_cqr))),
                        "realized_views": int(row.views),
                        "realized_engagement": int(row.engagement),
                    }
                )
                remaining -= fee
        spent = budget_inr - remaining
        tot_views = sum(p["realized_views"] for p in picks)
        tot_eng = sum(p["realized_engagement"] for p in picks)
        cpm = (spent / (tot_views / 1000.0)) if tot_views > 0 else 0.0
        return {
            "creators_picked": len(picks),
            "budget_inr_simulated": budget_inr,
            "spent_inr_simulated": spent,
            "unspent_inr_simulated": remaining,
            "total_realized_views": tot_views,
            "total_realized_engagement": tot_eng,
            "realized_cpm_inr_simulated": round(cpm, 2),
            "picks": picks,
        }

    # Also evaluate most-followed proxy WITHOUT per-creator cap? Using same cap ensures apples-to-apples budget rules.
    model_plan = greedy_pick(next_posts, "value_per_inr_model")
    top_proxy_plan = greedy_pick(next_posts, "pre_test_median_views")

    views_diff = model_plan["total_realized_views"] - top_proxy_plan["total_realized_views"]
    views_lift_pct = (
        (views_diff / top_proxy_plan["total_realized_views"]) * 100.0
        if top_proxy_plan["total_realized_views"] > 0
        else 0.0
    )
    eng_diff = model_plan["total_realized_engagement"] - top_proxy_plan["total_realized_engagement"]
    eng_lift_pct = (
        (eng_diff / top_proxy_plan["total_realized_engagement"]) * 100.0
        if top_proxy_plan["total_realized_engagement"] > 0
        else 0.0
    )

    return {
        "note": (
            "1-post-per-creator forward backtest on each creator's first held-out test post. "
            "Prices are SIMULATED (is_simulated=true). Because INvideos.csv lacks true subscriber "
            "counts, the comparison baseline ranks by pre-test median views (reach proxy)."
        ),
        "eligible_creators_in_test": int(len(next_posts)),
        "max_budget_share_per_creator": max_share_per_creator,
        "influencer_intel_plan": model_plan,
        "top_followed_proxy_plan": top_proxy_plan,
        "comparison": {
            "views_diff_vs_baseline": int(views_diff),
            "views_lift_pct_vs_baseline": round(views_lift_pct, 2),
            "engagement_diff_vs_baseline": int(eng_diff),
            "engagement_lift_pct_vs_baseline": round(eng_lift_pct, 2),
            "cpm_delta_inr_simulated": round(
                model_plan["realized_cpm_inr_simulated"] - top_proxy_plan["realized_cpm_inr_simulated"], 2
            ),
            "model_beat_baseline_on_views": bool(views_diff > 0),
        },
    }


def run() -> None:
    with open(MODELS_DIR / "influencer_intel_lgbm.pkl", "rb") as f:
        models = pickle.load(f)
    with open(MODELS_DIR / "model_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    feat_df = pd.read_pickle(MODELS_DIR / "features_cache.pkl")
    rate_cards = pd.read_csv(RATE_CARDS_PATH)
    train_df, calib_df, test_df, split_meta = split_temporal(feat_df)
    pre_test_df = pd.concat([train_df, calib_df], ignore_index=True)

    cqr_offset = float(meta["cqr_offset_log"])
    global_train_med_log = float(meta["global_train_median_log_views"])
    global_train_med_views = float(meta["global_train_median_views"])

    X_test = test_df[FEATURE_COLS]
    y_test = test_df["target_log_views"].to_numpy(dtype=np.float64)

    # LightGBM raw + conformal-calibrated predictions
    p10_raw = models["p10"].predict(X_test)
    p50 = models["p50"].predict(X_test)
    p90_raw = models["p90"].predict(X_test)
    p10_raw, p50, p90_raw = enforce_monotonic(p10_raw, p50, p90_raw)

    p10_cqr = np.clip(p10_raw - cqr_offset, 0.0, None)
    p90_cqr = p90_raw + cqr_offset

    test_df = test_df.copy()
    test_df["pred_p10_raw"] = p10_raw
    test_df["pred_p50"] = p50
    test_df["pred_p90_raw"] = p90_raw
    test_df["pred_p10_cqr"] = p10_cqr
    test_df["pred_p90_cqr"] = p90_cqr
    test_df["abs_err_log"] = np.abs(y_test - p50)

    # CHECK 1: Temporal split performance + honest failure analysis
    lgbm_metrics = regression_metrics(y_test, p50)

    # History buckets (cold-start vs established)
    def bucket_label(n: float) -> str:
        if n == 0:
            return "0_cold_start"
        if n < 5:
            return "1_to_4_prior"
        if n < 15:
            return "5_to_14_prior"
        return "15_plus_prior"

    test_df["history_bucket"] = test_df["prior_post_count"].apply(bucket_label)
    bucket_metrics = {}
    for b in ["0_cold_start", "1_to_4_prior", "5_to_14_prior", "15_plus_prior"]:
        sub = test_df[test_df["history_bucket"] == b]
        if len(sub) == 0:
            continue
        m = regression_metrics(sub["target_log_views"].to_numpy(), sub["pred_p50"].to_numpy())
        cov_raw = float(np.mean((sub["target_log_views"] >= sub["pred_p10_raw"]) & (sub["target_log_views"] <= sub["pred_p90_raw"])))
        cov_cqr = float(np.mean((sub["target_log_views"] >= sub["pred_p10_cqr"]) & (sub["target_log_views"] <= sub["pred_p90_cqr"])))
        bucket_metrics[b] = {
            "n": int(len(sub)),
            **m,
            "raw_80_coverage_pct": round(cov_raw * 100.0, 2),
            "cqr_80_coverage_pct": round(cov_cqr * 100.0, 2),
        }

    # Worst categories honestly reported
    cat_errors = []
    for cat, sub in test_df.groupby("category_name"):
        if len(sub) >= 20:
            cat_errors.append(
                {
                    "category": cat,
                    "n": int(len(sub)),
                    "mae_log": round(float(sub["abs_err_log"].mean()), 4),
                }
            )
    cat_errors.sort(key=lambda x: x["mae_log"], reverse=True)

    # Worst 5 individual post misses (anonymized)
    worst_posts = [
        {
            "post_id": r.post_id,
            "creator_id": r.creator_id,
            "category": r.category_name,
            "prior_posts": int(r.prior_post_count),
            "actual_views": int(r.views),
            "pred_p50_views": int(round(np.expm1(r.pred_p50))),
            "abs_err_log": round(float(r.abs_err_log), 3),
        }
        for r in test_df.sort_values("abs_err_log", ascending=False).head(5).itertuples(index=False)
    ]

    # CHECK 2: Two simple baselines
    # Baseline A: Creator's own recent average (trailing <= 5 prior posts; global train median for cold-start)
    base_a_log = test_df["prior_log_views_mean_5"].fillna(global_train_med_log).to_numpy(dtype=np.float64)
    baseline_a_metrics = regression_metrics(y_test, base_a_log)

    # Baseline B: Gemini LLM (or clearly labeled deterministic offline fallback) on fixed stratified sample
    llm = GeminiClient()
    sample_n = min(40, len(test_df))
    llm_sample = test_df.sample(n=sample_n, random_state=SEED).copy()
    llm_preds_log = []
    modes_seen = set()
    cache_path = VALIDATION_REPORT_PATH.parent / "baseline_b_cache.json"
    cache: dict[str, Any] = {}
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)

    for idx, row in enumerate(llm_sample.itertuples(index=False), start=1):
        ctx = {
            "creator_id": row.creator_id,
            "category": row.category_name,
            "prior_post_count": int(row.prior_post_count),
            "prior_all_avg_views": None if np.isnan(row.prior_log_views_mean_all) else int(round(np.expm1(row.prior_log_views_mean_all))),
            "prior_last5_avg_views": None if np.isnan(row.prior_log_views_mean_5) else int(round(np.expm1(row.prior_log_views_mean_5))),
            "last_post_views": None if np.isnan(row.prior_log_views_last1) else int(round(np.expm1(row.prior_log_views_last1))),
            "category_30d_avg_views": None if np.isnan(row.cat_prior_log_views_mean_30d) else int(round(np.expm1(row.cat_prior_log_views_mean_30d))),
            "title": row.title,
        }
        cache_key = hashlib.sha256(
            json.dumps(ctx, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

        cached = cache.get(cache_key)
        cached_mode = str(cached.get("mode", "")) if cached else ""
        if (
            cached
            and llm.is_live
            and cached_mode not in ("offline_fallback_no_api_key", "")
            and isinstance(cached.get("predicted_views"), (int, float))
        ):
            pred_v = float(cached["predicted_views"])
            mode_used = str(cached.get("mode", "cached_live_groq"))
            print(f"[{idx}/{sample_n}] Cached Baseline B post {row.post_id} — no live API call")
        else:
            pred_v, mode_used = llm.estimate_post_views(ctx, global_train_med_views)
            cache[cache_key] = {
                "post_id": row.post_id,
                "predicted_views": pred_v,
                "mode": mode_used,
                "context": ctx,
            }
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cache, f, indent=2, ensure_ascii=False)
            print(f"[{idx}/{sample_n}] Live Baseline B post {row.post_id} — paced at ~6.5s")
            if idx < sample_n and llm.is_live:
                time.sleep(6.5)
        modes_seen.add(mode_used)
        llm_preds_log.append(np.log1p(pred_v))

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)

    llm_preds_log_arr = np.array(llm_preds_log, dtype=np.float64)
    llm_y_true = llm_sample["target_log_views"].to_numpy(dtype=np.float64)
    llm_p50_sub = llm_sample["pred_p50"].to_numpy(dtype=np.float64)
    llm_base_a_sub = llm_sample["prior_log_views_mean_5"].fillna(global_train_med_log).to_numpy(dtype=np.float64)

    baseline_b_metrics = {
        "sample_n": sample_n,
        "mode": sorted(modes_seen)[0] if len(modes_seen) == 1 else ",".join(sorted(modes_seen)),
        "note": (
            "Live Gemini API baseline." if llm.is_live
            else "GEMINI_API_KEY not set — ran deterministic offline fallback heuristic on exact same pre-post context. Add GEMINI_API_KEY to .env and re-run evaluate.py for live Gemini baseline."
        ),
        "baseline_b": regression_metrics(llm_y_true, llm_preds_log_arr),
        "model_on_same_sample": regression_metrics(llm_y_true, llm_p50_sub),
        "baseline_a_on_same_sample": regression_metrics(llm_y_true, llm_base_a_sub),
    }

    # CHECK 3: 80% interval calibration
    raw_cov = float(np.mean((y_test >= p10_raw) & (y_test <= p90_raw)))
    cqr_cov = float(np.mean((y_test >= p10_cqr) & (y_test <= p90_cqr)))
    raw_width_log = float(np.mean(p90_raw - p10_raw))
    cqr_width_log = float(np.mean(p90_cqr - p10_cqr))
    raw_mult_ratio = float(np.median(np.expm1(p90_raw) / np.maximum(np.expm1(p10_raw), 1.0)))
    cqr_mult_ratio = float(np.median(np.expm1(p90_cqr) / np.maximum(np.expm1(p10_cqr), 1.0)))

    calibration = {
        "target_coverage_pct": 80.0,
        "raw_lgbm": {
            "coverage_pct": round(raw_cov * 100.0, 2),
            "avg_width_log": round(raw_width_log, 4),
            "median_p90_over_p10_ratio": round(raw_mult_ratio, 2),
            "pinball_p10": round(pinball_loss(y_test, p10_raw, 0.10), 4),
            "pinball_p50": round(pinball_loss(y_test, p50, 0.50), 4),
            "pinball_p90": round(pinball_loss(y_test, p90_raw, 0.90), 4),
        },
        "temporal_cqr_calibrated": {
            "cqr_offset_log": round(cqr_offset, 4),
            "coverage_pct": round(cqr_cov * 100.0, 2),
            "avg_width_log": round(cqr_width_log, 4),
            "median_p90_over_p10_ratio": round(cqr_mult_ratio, 2),
            "pinball_p10": round(pinball_loss(y_test, p10_cqr, 0.10), 4),
            "pinball_p50": round(pinball_loss(y_test, p50, 0.50), 4),
            "pinball_p90": round(pinball_loss(y_test, p90_cqr, 0.90), 4),
        },
        "by_history_bucket": bucket_metrics,
    }

    # CHECK 4: ₹10,00,000 budget backtest
    backtest = run_budget_backtest(test_df, rate_cards, pre_test_df, budget_inr=DEFAULT_BUDGET_INR)

    # Assemble full report
    report = {
        "model": meta["model_type"],
        "dataset": "INvideos.csv (YouTube India Trending, anonymized)",
        "split": split_meta,
        "leakage_and_snapshot_disclosures": [
            "All ML features use strictly prior posts (publish_time < current post timestamp).",
            "views/likes/comment_count are recorded at each video's latest trending_date snapshot, not a fixed post-publish horizon.",
            f"Test set median hours_to_snapshot = {round(float(test_df['hours_to_snapshot'].median()), 1)} h.",
            "INvideos.csv lacks true subscriber/follower counts; Check 4 compares against pre-test median views (reach proxy).",
            "All ₹ fees in Check 4 are SIMULATED (is_simulated=true).",
            "Trending survivorship bias: dataset only includes videos that reached YouTube India Trending.",
        ],
        "check_1_temporal_split": {
            "influencer_intel_lgbm": lgbm_metrics,
            "by_history_bucket": bucket_metrics,
            "worst_categories_by_mae_log": cat_errors[:5],
            "worst_5_misses": worst_posts,
        },
        "check_2_baselines": {
            "full_test_n": int(len(test_df)),
            "influencer_intel_lgbm": lgbm_metrics,
            "baseline_a_creator_recent_avg_5": baseline_a_metrics,
            "delta_vs_baseline_a": {
                "mae_log": round(lgbm_metrics["mae_log"] - baseline_a_metrics["mae_log"], 4),
                "rmse_log": round(lgbm_metrics["rmse_log"] - baseline_a_metrics["rmse_log"], 4),
                "smape_pct": round(lgbm_metrics["smape_pct"] - baseline_a_metrics["smape_pct"], 2),
                "spearman_r": round(lgbm_metrics["spearman_r"] - baseline_a_metrics["spearman_r"], 4),
            },
            "baseline_b_llm": baseline_b_metrics,
        },
        "check_3_interval_calibration": calibration,
        "check_4_budget_backtest_10L": backtest,
    }

    VALIDATION_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(VALIDATION_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Pretty stdout summary
    print("\n" + "=" * 72)
    print("SPEND IT RIGHT — DAY 1 VALIDATION REPORT (4 REQUIRED CHECKS)")
    print("=" * 72)
    print(f"Split: train={split_meta['train_rows']} | calib={split_meta['calib_rows']} | test={split_meta['test_rows']}")
    print(f"Test window: {split_meta['test_start']} -> {split_meta['test_end']}")

    print("\n[CHECK 1] Test on Later Posts (Influencer Intel LightGBM p50)")
    print(f"  MAE(log): {lgbm_metrics['mae_log']:.4f} | RMSE(log): {lgbm_metrics['rmse_log']:.4f} | sMAPE: {lgbm_metrics['smape_pct']:.2f}% | Spearman: {lgbm_metrics['spearman_r']:.4f}")
    print(f"  MAE(views): {lgbm_metrics['mae_views']:,.0f}")
    print("  By creator history bucket:")
    for b, bm in bucket_metrics.items():
        print(f"    {b:14s} (n={bm['n']:4d}): MAE(log)={bm['mae_log']:.4f}, sMAPE={bm['smape_pct']:.1f}%, raw_cov={bm['raw_80_coverage_pct']:.1f}%, cqr_cov={bm['cqr_80_coverage_pct']:.1f}%")
    print("  Worst 3 categories (honest failures):")
    for ce in cat_errors[:3]:
        print(f"    {ce['category']:22s} (n={ce['n']:4d}): MAE(log)={ce['mae_log']:.4f}")

    print("\n[CHECK 2] Compare Against Two Simple Baselines")
    print(f"  Full test (n={len(test_df):,}):")
    print(f"    LightGBM p50      : MAE(log)={lgbm_metrics['mae_log']:.4f} | RMSE(log)={lgbm_metrics['rmse_log']:.4f} | sMAPE={lgbm_metrics['smape_pct']:.2f}% | Spearman={lgbm_metrics['spearman_r']:.4f}")
    print(f"    Baseline A (Avg5) : MAE(log)={baseline_a_metrics['mae_log']:.4f} | RMSE(log)={baseline_a_metrics['rmse_log']:.4f} | sMAPE={baseline_a_metrics['smape_pct']:.2f}% | Spearman={baseline_a_metrics['spearman_r']:.4f}")
    print(f"    Delta (Model - A) : MAE(log)={report['check_2_baselines']['delta_vs_baseline_a']['mae_log']:+.4f} | Spearman={report['check_2_baselines']['delta_vs_baseline_a']['spearman_r']:+.4f}")
    print(f"  LLM Baseline B sample (n={sample_n}, mode={baseline_b_metrics['mode']}):")
    bm_b = baseline_b_metrics["baseline_b"]
    bm_m = baseline_b_metrics["model_on_same_sample"]
    print(f"    LightGBM p50      : MAE(log)={bm_m['mae_log']:.4f} | sMAPE={bm_m['smape_pct']:.2f}% | Spearman={bm_m['spearman_r']:.4f}")
    print(f"    Baseline B (LLM)  : MAE(log)={bm_b['mae_log']:.4f} | sMAPE={bm_b['smape_pct']:.2f}% | Spearman={bm_b['spearman_r']:.4f}")

    print("\n[CHECK 3] 80% Confidence Interval Calibration")
    print(f"  Raw LightGBM [p10, p90] : coverage={calibration['raw_lgbm']['coverage_pct']:.2f}% | median p90/p10={calibration['raw_lgbm']['median_p90_over_p10_ratio']:.2f}x")
    print(f"  Temporal CQR [p10, p90] : coverage={calibration['temporal_cqr_calibrated']['coverage_pct']:.2f}% | median p90/p10={calibration['temporal_cqr_calibrated']['median_p90_over_p10_ratio']:.2f}x (offset={cqr_offset:+.4f})")

    print("\n[CHECK 4] ₹10,00,000 Budget Backtest (SIMULATED ₹ fees, reach proxy baseline)")
    mi = backtest["influencer_intel_plan"]
    tp = backtest["top_followed_proxy_plan"]
    cmp = backtest["comparison"]
    print(f"  Influencer Intel picks ({mi['creators_picked']:2d} creators, ₹{mi['spent_inr_simulated']:,}): views={mi['total_realized_views']:,} | eng={mi['total_realized_engagement']:,} | sim CPM=₹{mi['realized_cpm_inr_simulated']:.2f}")
    print(f"  Top-followed proxy     ({tp['creators_picked']:2d} creators, ₹{tp['spent_inr_simulated']:,}): views={tp['total_realized_views']:,} | eng={tp['total_realized_engagement']:,} | sim CPM=₹{tp['realized_cpm_inr_simulated']:.2f}")
    print(f"  Delta (Model - Proxy)  : views={cmp['views_diff_vs_baseline']:+,} ({cmp['views_lift_pct_vs_baseline']:+.2f}%) | eng={cmp['engagement_diff_vs_baseline']:+,} ({cmp['engagement_lift_pct_vs_baseline']:+.2f}%)")
    print(f"\nSaved full validation report to {VALIDATION_REPORT_PATH}")


if __name__ == "__main__":
    run()
