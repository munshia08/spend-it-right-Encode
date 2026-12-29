"""Strictly causal (pre-post) feature engineering for Influencer Intel.

ZERO LEAKAGE CONTRACT:
For every post at row i (sorted by publish_time, creator_id, post_id):
- All creator history features use ONLY that creator's posts strictly BEFORE index i.
- All category/topic momentum features use ONLY posts strictly BEFORE index i.
- All same-row features are publish-time metadata only (no views, likes, dislikes,
  comment_count, trending_date, hours_to_snapshot).
"""

from __future__ import annotations

from collections import defaultdict, deque
import numpy as np
import pandas as pd

TUTORIAL_KEYWORDS = ("how to", "tutorial", "tips", "review", "guide", "routine", "hack", "diy")
URGENT_KEYWORDS = ("official", "trailer", "teaser", "promo", "live", "exclusive", "new", "episode", "full")

FEATURE_COLS = [
    # Creator trailing history (strictly prior posts)
    "prior_post_count",
    "prior_log_views_mean_all",
    "prior_log_views_median_all",
    "prior_log_views_mean_5",
    "prior_log_views_median_5",
    "prior_log_views_std_5",
    "prior_log_views_last1",
    "prior_log_views_trend_5",
    "prior_eng_rate_mean_5",
    "prior_like_ratio_mean_5",
    "prior_comment_ratio_mean_5",
    "days_since_last_post",
    "prior_posts_last_30d",
    # Category/topic momentum (strictly prior posts)
    "cat_prior_log_views_mean_30d",
    "cat_prior_momentum_30v90",
    "cat_prior_count_30d",
    "creator_cat_prior_log_views_mean",
    "creator_cat_prior_count",
    # Publish-time metadata only
    "category_id",
    "publish_hour",
    "publish_dayofweek",
    "is_weekend",
    "title_len",
    "title_word_count",
    "title_upper_ratio",
    "title_has_digits",
    "title_has_exclamation",
    "title_has_tutorial_kw",
    "title_has_promo_kw",
    "tag_count",
    "desc_len",
    "desc_has_hashtags",
]


def _safe_text_stats(title: str, tags: str, desc: str) -> dict[str, float]:
    t = title if isinstance(title, str) else ""
    tg = tags if isinstance(tags, str) else ""
    ds = desc if isinstance(desc, str) else ""
    t_lower = t.lower()
    letters = [ch for ch in t if ch.isalpha()]
    upper_ratio = sum(1 for ch in letters if ch.isupper()) / max(len(letters), 1)
    tag_items = [x.strip() for x in tg.split(",") if x.strip()]
    return {
        "title_len": float(len(t)),
        "title_word_count": float(len(t.split())),
        "title_upper_ratio": float(upper_ratio),
        "title_has_digits": float(any(ch.isdigit() for ch in t)),
        "title_has_exclamation": float("!" in t or "?" in t),
        "title_has_tutorial_kw": float(any(kw in t_lower for kw in TUTORIAL_KEYWORDS)),
        "title_has_promo_kw": float(any(kw in t_lower for kw in URGENT_KEYWORDS)),
        "tag_count": float(len(tag_items)),
        "desc_len": float(len(ds)),
        "desc_has_hashtags": float("#" in ds),
    }


def build_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-post features in chronological order."""
    work = df.copy()
    work["publish_time"] = pd.to_datetime(work["publish_time"])
    work = work.sort_values(["publish_time", "creator_id", "post_id"]).reset_index(drop=True)

    log_views_arr = np.log1p(work["views"].to_numpy(dtype=np.float64))
    eng_rate_arr = work["engagement_rate"].to_numpy(dtype=np.float64)
    like_ratio_arr = np.where(
        work["views"].to_numpy(dtype=np.float64) > 0,
        work["likes"].to_numpy(dtype=np.float64) / work["views"].to_numpy(dtype=np.float64),
        0.0,
    )
    comment_ratio_arr = np.where(
        work["views"].to_numpy(dtype=np.float64) > 0,
        work["comment_count"].to_numpy(dtype=np.float64) / work["views"].to_numpy(dtype=np.float64),
        0.0,
    )

    # State stores populated STRICTLY AFTER reading features for the current row
    creator_lv: dict[str, list[float]] = defaultdict(list)
    creator_er: dict[str, list[float]] = defaultdict(list)
    creator_lr: dict[str, list[float]] = defaultdict(list)
    creator_cr: dict[str, list[float]] = defaultdict(list)
    creator_ts: dict[str, deque[float]] = defaultdict(deque)  # unix seconds
    creator_cat_lv: dict[tuple[str, int], list[float]] = defaultdict(list)

    # Rolling 30-day and 90-day category queues: deque of (unix_sec, log_views)
    cat_30d: dict[int, deque[tuple[float, float]]] = defaultdict(deque)
    cat_90d: dict[int, deque[tuple[float, float]]] = defaultdict(deque)
    cat_30d_sum: dict[int, float] = defaultdict(float)
    cat_90d_sum: dict[int, float] = defaultdict(float)

    sec_30d = 30.0 * 86400.0
    sec_90d = 90.0 * 86400.0

    # Batch-insert same-timestamp posts cleanly? Sort is deterministic; for exact strict
    # causality with zero same-timestamp bleed, flush history after timestamp advances.
    # For single-post per creator per timestamp, row-by-row updates work; timestamp buffering
    # guarantees even simultaneous posts cannot see each other.
    pub_sec_arr = (
        (work["publish_time"] - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)
    ).to_numpy(dtype=np.float64)
    cat_arr = work["category_id"].to_numpy(dtype=np.int64)
    creator_arr = work["creator_id"].to_numpy()
    title_arr = work["title"].to_numpy()
    tags_arr = work["tags"].to_numpy()
    desc_arr = work["description"].to_numpy()

    rows_out: list[dict[str, float]] = []
    pending_updates: list[int] = []
    prev_ts: float | None = None

    def flush_pending() -> None:
        nonlocal pending_updates
        for idx in pending_updates:
            c = creator_arr[idx]
            cat = int(cat_arr[idx])
            ts = pub_sec_arr[idx]
            lv = float(log_views_arr[idx])

            creator_lv[c].append(lv)
            creator_er[c].append(float(eng_rate_arr[idx]))
            creator_lr[c].append(float(like_ratio_arr[idx]))
            creator_cr[c].append(float(comment_ratio_arr[idx]))
            creator_ts[c].append(ts)
            creator_cat_lv[(c, cat)].append(lv)

            cat_30d[cat].append((ts, lv))
            cat_30d_sum[cat] += lv
            cat_90d[cat].append((ts, lv))
            cat_90d_sum[cat] += lv
        pending_updates = []

    for i in range(len(work)):
        ts = float(pub_sec_arr[i])
        if prev_ts is not None and ts > prev_ts:
            flush_pending()
        prev_ts = ts

        c = creator_arr[i]
        cat = int(cat_arr[i])

        # Evict expired entries strictly older than 30d / 90d from category queues
        q30 = cat_30d[cat]
        while q30 and (ts - q30[0][0]) > sec_30d:
            _, old_lv = q30.popleft()
            cat_30d_sum[cat] -= old_lv

        q90 = cat_90d[cat]
        while q90 and (ts - q90[0][0]) > sec_90d:
            _, old_lv = q90.popleft()
            cat_90d_sum[cat] -= old_lv

        # Creator trailing stats (NaN when cold-start so LightGBM & baselines see exact history)
        h_lv = creator_lv[c]
        n_prior = len(h_lv)
        if n_prior > 0:
            lv_all_mean = float(np.mean(h_lv))
            lv_all_med = float(np.median(h_lv))
            w_lv = h_lv[-5:]
            lv_5_mean = float(np.mean(w_lv))
            lv_5_med = float(np.median(w_lv))
            lv_5_std = float(np.std(w_lv)) if len(w_lv) >= 2 else np.nan
            lv_last1 = float(h_lv[-1])
            lv_trend_5 = float(lv_5_mean - lv_all_mean)
            er_5_mean = float(np.mean(creator_er[c][-5:]))
            lr_5_mean = float(np.mean(creator_lr[c][-5:]))
            cr_5_mean = float(np.mean(creator_cr[c][-5:]))

            c_times = creator_ts[c]
            days_gap = float(max(0.0, (ts - c_times[-1]) / 86400.0))
            while c_times and (ts - c_times[0]) > sec_30d:
                c_times.popleft()
            posts_30d = float(len(c_times))
        else:
            lv_all_mean = lv_all_med = lv_5_mean = lv_5_med = lv_5_std = np.nan
            lv_last1 = lv_trend_5 = er_5_mean = lr_5_mean = cr_5_mean = np.nan
            days_gap = np.nan
            posts_30d = 0.0

        # Creator × Category prior average
        cc_hist = creator_cat_lv.get((c, cat), [])
        cc_mean = float(np.mean(cc_hist)) if cc_hist else np.nan
        cc_count = float(len(cc_hist))

        # Category momentum
        n30 = len(q30)
        n90 = len(q90)
        c30_mean = float(cat_30d_sum[cat] / n30) if n30 > 0 else np.nan
        c90_mean = float(cat_90d_sum[cat] / n90) if n90 > 0 else np.nan
        cat_mom = float(c30_mean - c90_mean) if (n30 > 0 and n90 > 0) else 0.0

        pub_dt = work.loc[i, "publish_time"]
        text_feats = _safe_text_stats(title_arr[i], tags_arr[i], desc_arr[i])

        rows_out.append(
            {
                "prior_post_count": float(n_prior),
                "prior_log_views_mean_all": lv_all_mean,
                "prior_log_views_median_all": lv_all_med,
                "prior_log_views_mean_5": lv_5_mean,
                "prior_log_views_median_5": lv_5_med,
                "prior_log_views_std_5": lv_5_std,
                "prior_log_views_last1": lv_last1,
                "prior_log_views_trend_5": lv_trend_5,
                "prior_eng_rate_mean_5": er_5_mean,
                "prior_like_ratio_mean_5": lr_5_mean,
                "prior_comment_ratio_mean_5": cr_5_mean,
                "days_since_last_post": days_gap,
                "prior_posts_last_30d": posts_30d,
                "cat_prior_log_views_mean_30d": c30_mean,
                "cat_prior_momentum_30v90": cat_mom,
                "cat_prior_count_30d": float(n30),
                "creator_cat_prior_log_views_mean": cc_mean,
                "creator_cat_prior_count": cc_count,
                "category_id": float(cat),
                "publish_hour": float(pub_dt.hour),
                "publish_dayofweek": float(pub_dt.day_of_week),
                "is_weekend": float(pub_dt.day_of_week >= 5),
                **text_feats,
            }
        )
        pending_updates.append(i)

    # Concatenate features + identifiers + target (target used only for training/eval)
    feat_df = pd.DataFrame(rows_out, columns=FEATURE_COLS)
    result = pd.concat(
        [
            work[
                [
                    "post_id",
                    "creator_id",
                    "publish_time",
                    "category_name",
                    "hours_to_snapshot",
                    "views",
                    "likes",
                    "comment_count",
                    "engagement",
                    "engagement_rate",
                    "title",
                ]
            ].reset_index(drop=True),
            feat_df,
        ],
        axis=1,
    )
    result["target_log_views"] = np.log1p(result["views"].to_numpy(dtype=np.float64))
    return result
