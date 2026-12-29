"""Influencer Intel Agent — inference wrapper around trained LightGBM quantile bundle.

Strictly causal: computes features for each creator's hypothetical next post as of
`as_of_date` using ONLY posts with publish_time < as_of_date.
Supports `prediction_overrides` for automated model-to-plan coupling verification.
"""

from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pandas as pd

from backend.app.config import MODELS_DIR
from backend.app.schemas import InfluencerPrediction
from backend.ml.features import FEATURE_COLS, TUTORIAL_KEYWORDS, URGENT_KEYWORDS
from backend.ml.train import enforce_monotonic


class InfluencerIntelAgent:
    """Serves calibrated [p10, p50, p90] forecasts from Day 1 LightGBM models."""

    def __init__(self) -> None:
        with open(MODELS_DIR / "influencer_intel_lgbm.pkl", "rb") as f:
            self.models = pickle.load(f)
        with open(MODELS_DIR / "model_meta.json", "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.cqr_offset = float(self.meta["cqr_offset_log"])
        self.global_median_views = float(self.meta["global_train_median_views"])

    def _build_next_post_rows(
        self,
        posts_df: pd.DataFrame,
        as_of_date: pd.Timestamp,
        eligible_creators: list[str] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        hist = posts_df[posts_df["publish_time"] < as_of_date].copy()
        hist = hist.sort_values(["publish_time", "creator_id", "post_id"])

        sec_30d = 30
        recent_30 = hist[hist["publish_time"] >= as_of_date - pd.Timedelta(days=sec_30d)]
        recent_90 = hist[hist["publish_time"] >= as_of_date - pd.Timedelta(days=90)]

        # Precompute strictly prior category stats as of `as_of_date`
        cat_30_mean = recent_30.groupby("category_id")["views"].apply(lambda s: float(np.mean(np.log1p(s)))).to_dict()
        cat_30_cnt = recent_30.groupby("category_id")["post_id"].count().to_dict()
        cat_90_mean = recent_90.groupby("category_id")["views"].apply(lambda s: float(np.mean(np.log1p(s)))).to_dict()

        creators = sorted(hist["creator_id"].unique()) if eligible_creators is None else eligible_creators
        meta_rows: list[dict[str, Any]] = []
        feat_rows: list[dict[str, float]] = []

        for cid in creators:
            c = hist[hist["creator_id"] == cid]
            if c.empty:
                continue

            lv = np.log1p(c["views"].to_numpy(dtype=np.float64))
            views_arr = c["views"].to_numpy(dtype=np.float64)
            er = c["engagement_rate"].to_numpy(dtype=np.float64)
            lr = np.where(views_arr > 0, c["likes"].to_numpy(dtype=np.float64) / views_arr, 0.0)
            cr = np.where(views_arr > 0, c["comment_count"].to_numpy(dtype=np.float64) / views_arr, 0.0)

            n_prior = len(c)
            last_5_lv = lv[-5:]
            lv_all_mean = float(np.mean(lv))
            lv_all_med = float(np.median(lv))
            lv_5_mean = float(np.mean(last_5_lv))
            lv_5_med = float(np.median(last_5_lv))
            lv_5_std = float(np.std(last_5_lv)) if len(last_5_lv) >= 2 else np.nan
            lv_last1 = float(lv[-1])
            lv_trend_5 = float(lv_5_mean - lv_all_mean)

            last_ts = pd.Timestamp(c["publish_time"].iloc[-1])
            days_gap = float(max(0.0, (as_of_date - last_ts) / pd.Timedelta(days=1)))
            posts_30d = float((c["publish_time"] >= as_of_date - pd.Timedelta(days=30)).sum())

            primary_cat_id = int(c["category_id"].mode().iloc[0])
            primary_cat_name = str(c["category_name"].mode().iloc[0])
            cc = c[c["category_id"] == primary_cat_id]
            cc_mean = float(np.mean(np.log1p(cc["views"].to_numpy(dtype=np.float64)))) if not cc.empty else np.nan
            cc_count = float(len(cc))

            c30_m = float(cat_30_mean.get(primary_cat_id, np.nan))
            c90_m = float(cat_90_mean.get(primary_cat_id, np.nan))
            cat_mom = float(c30_m - c90_m) if (not np.isnan(c30_m) and not np.isnan(c90_m)) else 0.0

            # Median publish-time metadata representing creator's typical next upload
            titles = c["title"].fillna("").astype(str)
            tags = c["tags"].fillna("").astype(str)
            descs = c["description"].fillna("").astype(str)

            title_len = float(np.median([len(t) for t in titles]))
            title_wc = float(np.median([len(t.split()) for t in titles]))
            title_upper = float(
                np.median(
                    [
                        sum(1 for ch in t if ch.isupper()) / max(sum(1 for ch in t if ch.isalpha()), 1)
                        for t in titles
                    ]
                )
            )
            title_digits = float(np.mean([any(ch.isdigit() for ch in t) for t in titles]))
            title_excl = float(np.mean([("!" in t or "?" in t) for t in titles]))
            title_tut = float(np.mean([any(kw in t.lower() for kw in TUTORIAL_KEYWORDS) for t in titles]))
            title_promo = float(np.mean([any(kw in t.lower() for kw in URGENT_KEYWORDS) for t in titles]))
            tag_cnt = float(np.median([len([x for x in tg.split(",") if x.strip()]) for tg in tags]))
            desc_len = float(np.median([len(ds) for ds in descs]))
            desc_hash = float(np.mean(["#" in ds for ds in descs]))

            usual_med_views = float(np.median(views_arr))
            meta_rows.append(
                {
                    "creator_id": cid,
                    "primary_category": primary_cat_name,
                    "prior_post_count": n_prior,
                    "usual_median_views": usual_med_views,
                    "days_since_last_post": days_gap,
                    "lv_trend_5": lv_trend_5,
                    "posts_30d": posts_30d,
                }
            )
            feat_rows.append(
                {
                    "prior_post_count": float(n_prior),
                    "prior_log_views_mean_all": lv_all_mean,
                    "prior_log_views_median_all": lv_all_med,
                    "prior_log_views_mean_5": lv_5_mean,
                    "prior_log_views_median_5": lv_5_med,
                    "prior_log_views_std_5": lv_5_std,
                    "prior_log_views_last1": lv_last1,
                    "prior_log_views_trend_5": lv_trend_5,
                    "prior_eng_rate_mean_5": float(np.mean(er[-5:])),
                    "prior_like_ratio_mean_5": float(np.mean(lr[-5:])),
                    "prior_comment_ratio_mean_5": float(np.mean(cr[-5:])),
                    "days_since_last_post": days_gap,
                    "prior_posts_last_30d": posts_30d,
                    "cat_prior_log_views_mean_30d": c30_m,
                    "cat_prior_momentum_30v90": cat_mom,
                    "cat_prior_count_30d": float(cat_30_cnt.get(primary_cat_id, 0)),
                    "creator_cat_prior_log_views_mean": cc_mean,
                    "creator_cat_prior_count": cc_count,
                    "category_id": float(primary_cat_id),
                    "publish_hour": float(c["publish_time"].dt.hour.median()),
                    "publish_dayofweek": float(c["publish_time"].dt.day_of_week.median()),
                    "is_weekend": float((c["publish_time"].dt.day_of_week >= 5).mean() >= 0.5),
                    "title_len": title_len,
                    "title_word_count": title_wc,
                    "title_upper_ratio": title_upper,
                    "title_has_digits": title_digits,
                    "title_has_exclamation": title_excl,
                    "title_has_tutorial_kw": title_tut,
                    "title_has_promo_kw": title_promo,
                    "tag_count": tag_cnt,
                    "desc_len": desc_len,
                    "desc_has_hashtags": desc_hash,
                }
            )

        return pd.DataFrame(meta_rows), pd.DataFrame(feat_rows, columns=FEATURE_COLS)

    def predict(
        self,
        posts_df: pd.DataFrame,
        as_of_date: pd.Timestamp,
        eligible_creators: list[str] | None = None,
        prediction_overrides: dict[str, float] | None = None,
    ) -> dict[str, InfluencerPrediction]:
        meta_df, X = self._build_next_post_rows(posts_df, as_of_date, eligible_creators)
        if meta_df.empty:
            return {}

        p10_raw = self.models["p10"].predict(X)
        p50 = self.models["p50"].predict(X)
        p90_raw = self.models["p90"].predict(X)
        p10_raw, p50, p90_raw = enforce_monotonic(p10_raw, p50, p90_raw)

        p10_cqr = np.clip(p10_raw - self.cqr_offset, 0.0, None)
        p90_cqr = p90_raw + self.cqr_offset

        preds: dict[str, InfluencerPrediction] = {}
        for i, row in enumerate(meta_df.itertuples(index=False)):
            cid = str(row.creator_id)
            v10 = float(np.expm1(p10_cqr[i]))
            v50 = float(np.expm1(p50[i]))
            v90 = float(np.expm1(p90_cqr[i]))

            # Optional multiplier override (used in coupling test & sensitivity checks)
            if prediction_overrides and cid in prediction_overrides:
                mult = float(prediction_overrides[cid])
                v10 *= mult
                v50 *= mult
                v90 *= mult

            usual = float(max(row.usual_median_views, 1.0))
            vs_usual_pct = ((v50 - usual) / usual) * 100.0
            width_ratio = v90 / max(v10, 1.0)

            n_prior = int(row.prior_post_count)
            if n_prior < 5 or width_ratio >= 8.0:
                conf = "low"
            elif n_prior < 12 or width_ratio >= 5.5:
                conf = "moderate"
            else:
                conf = "high"

            drivers = [
                f"{n_prior} prior posts before {as_of_date.strftime('%Y-%m-%d')}",
                f"Recent 5-post pace {row.lv_trend_5:+.2f} log-views vs creator history",
            ]
            if row.days_since_last_post <= 7:
                drivers.append(f"Active recently ({row.days_since_last_post:.0f}d since last post)")
            else:
                drivers.append(f"Posted {row.days_since_last_post:.0f}d before cutoff")

            preds[cid] = InfluencerPrediction(
                creator_id=cid,
                primary_category=str(row.primary_category),
                prior_post_count=n_prior,
                usual_median_views=int(round(usual)),
                pred_p10_views=int(round(max(1.0, v10))),
                pred_p50_views=int(round(max(1.0, v50))),
                pred_p90_views=int(round(max(1.0, v90))),
                vs_usual_pct=round(vs_usual_pct, 1),
                interval_width_ratio=round(width_ratio, 2),
                confidence_label=conf,
                drivers=drivers,
            )
        return preds
