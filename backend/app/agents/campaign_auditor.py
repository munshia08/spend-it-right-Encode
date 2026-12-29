"""Campaign Auditor Agent — non-accusatory anomaly checks + TF-IDF brand fit.

Guardrails:
- Uses ONLY posts with publish_time < as_of_date.
- Every flag is phrased neutrally as "worth checking before booking" — NEVER an
  accusation of fraud, fake followers, or bots.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.app.schemas import AuditAssessment, CampaignIntent


def _mad_z(val: float, series: np.ndarray) -> float:
    if len(series) < 5:
        return 0.0
    med = float(np.median(series))
    mad = float(np.median(np.abs(series - med)))
    if mad <= 1e-9:
        return 0.0
    return 0.6745 * (val - med) / mad


def run_campaign_auditor(
    posts_df: pd.DataFrame,
    as_of_date: pd.Timestamp,
    intent: CampaignIntent,
) -> dict[str, AuditAssessment]:
    hist = posts_df[posts_df["publish_time"] < as_of_date].copy()
    if hist.empty:
        return {}

    hist = hist.sort_values(["publish_time", "creator_id", "post_id"])

    # Category peer baselines strictly before as_of_date
    cat_er_arr: dict[str, np.ndarray] = {}
    cat_cl_arr: dict[str, np.ndarray] = {}
    for cat, g in hist.groupby("category_name"):
        cat_er_arr[str(cat)] = g["engagement_rate"].to_numpy(dtype=np.float64)
        likes_safe = np.maximum(g["likes"].to_numpy(dtype=np.float64), 1.0)
        cat_cl_arr[str(cat)] = g["comment_count"].to_numpy(dtype=np.float64) / likes_safe

    # Aggregate creator corpus for TF-IDF brand-fit similarity
    creator_ids = sorted(hist["creator_id"].unique())
    creator_texts: list[str] = []
    creator_meta: dict[str, dict] = {}
    for cid in creator_ids:
        c = hist[hist["creator_id"] == cid]
        text_blob = " ".join(
            [
                " ".join(c["category_name"].dropna().astype(str).tolist()[:15]),
                " ".join(c["title"].fillna("").astype(str).tolist()[-20:]),
                " ".join(c["tags"].fillna("").astype(str).tolist()[-20:]),
            ]
        )
        creator_texts.append(text_blob)
        creator_meta[cid] = {
            "df": c,
            "primary_category": str(c["category_name"].mode().iloc[0]),
            "text_lower": text_blob.lower(),
        }

    # Build query string from parsed campaign intent
    query_parts = [intent.product, intent.audience, " ".join(intent.keywords), " ".join(intent.target_categories)]
    query_text = " ".join(p for p in query_parts if p).strip() or intent.raw_goal

    tfidf_sims = np.zeros(len(creator_ids), dtype=np.float64)
    try:
        vec = TfidfVectorizer(max_features=3000, stop_words="english", ngram_range=(1, 2))
        mat = vec.fit_transform(creator_texts + [query_text])
        sims = cosine_similarity(mat[-1], mat[:-1]).ravel()
        # Normalize nicely into [0, 1] relative to max similarity when nonzero
        max_sim = float(np.max(sims)) if len(sims) else 0.0
        if max_sim > 0:
            tfidf_sims = np.clip(sims / max(max_sim, 0.25), 0.0, 1.0)
    except ValueError:
        tfidf_sims = np.full(len(creator_ids), 0.3, dtype=np.float64)

    target_cats_lower = {c.lower() for c in intent.target_categories}
    avoid_lower = [k.lower().strip() for k in intent.avoid_keywords if k.strip()]
    kw_lower = [k.lower().strip() for k in intent.keywords if k.strip()]

    assessments: dict[str, AuditAssessment] = {}
    for idx, cid in enumerate(creator_ids):
        c = creator_meta[cid]["df"]
        pcat = creator_meta[cid]["primary_category"]
        t_low = creator_meta[cid]["text_lower"]
        n_posts = len(c)
        views = c["views"].to_numpy(dtype=np.float64)
        er = c["engagement_rate"].to_numpy(dtype=np.float64)
        likes_safe = np.maximum(c["likes"].to_numpy(dtype=np.float64), 1.0)
        comment_like = c["comment_count"].to_numpy(dtype=np.float64) / likes_safe

        flags: list[str] = []

        # 1) Sudden view spike check (robust ratio vs creator's own median)
        med_v = float(np.median(views))
        max_spike_ratio = float(np.max(views) / max(med_v, 1.0)) if n_posts >= 3 else 1.0
        recent_3 = views[-3:]
        recent_spike = float(np.max(recent_3) / max(med_v, 1.0)) if n_posts >= 4 else 1.0
        if n_posts >= 4 and (recent_spike >= 4.5 or max_spike_ratio >= 8.0):
            flags.append(
                f"Large view spike ({max_spike_ratio:.1f}x creator median) — worth checking whether a single viral post skews reach."
            )

        # 2) Engagement-to-view outlier vs. category peers (MAD z-score)
        med_er = float(np.median(er))
        er_z = _mad_z(med_er, cat_er_arr.get(pcat, np.array([])))
        if er_z >= 3.5:
            flags.append(
                f"Engagement rate ({med_er*100:.2f}%) is unusually high vs {pcat} peers — check audience quality before booking."
            )
        elif med_er < 0.002 and med_v >= 150_000:
            flags.append(
                f"Engagement rate ({med_er*100:.2f}%) is unusually low for reach — worth checking active viewer attention."
            )

        # 3) Comment-to-like imbalance vs. category peers
        med_cl = float(np.median(comment_like))
        cl_z = _mad_z(med_cl, cat_cl_arr.get(pcat, np.array([])))
        if cl_z >= 4.5 and n_posts >= 5:
            flags.append(
                f"Comment-to-like ratio ({med_cl:.2f}) differs noticeably from {pcat} peers — worth skimming comment context."
            )

        # 4) Thin history before cutoff
        if n_posts < 5:
            flags.append(
                f"Limited history ({n_posts} posts before cutoff) — treat forecast range as directional and consider a small test."
            )

        # 5) Disabled feedback signals
        if "comments_disabled" in c.columns and float(c["comments_disabled"].mean()) >= 0.5:
            flags.append("Comments are disabled on most recent posts — worth verifying alternative engagement signals.")

        # Brand fit calculation (category match + TF-IDF + keyword hits)
        cat_match = (pcat.lower() in target_cats_lower) if target_cats_lower else True
        if not cat_match and target_cats_lower:
            # Partial credit if creator posted at least once in a target category
            cat_match = any(str(x).lower() in target_cats_lower for x in c["category_name"].unique())

        kw_hits = sum(1 for kw in kw_lower if kw in t_low)
        kw_bonus = min(0.25, 0.08 * kw_hits)
        cat_bonus = 0.25 if (target_cats_lower and pcat.lower() in target_cats_lower) else (0.10 if (target_cats_lower and cat_match) else 0.0)
        base_fit = float(tfidf_sims[idx]) * 0.55 + cat_bonus + kw_bonus
        if not target_cats_lower:
            base_fit = max(base_fit, 0.35 + 0.45 * float(tfidf_sims[idx]))
        brand_fit = float(np.clip(base_fit, 0.0, 1.0))

        avoid_hit = any(av in t_low for av in avoid_lower) if avoid_lower else False
        trust_status = "check_required" if flags else "clean"

        if trust_status == "check_required":
            summary = f"{len(flags)} item(s) worth checking before booking; brand fit {brand_fit:.2f}."
        else:
            summary = f"Metrics look consistent with {pcat} peers; brand fit {brand_fit:.2f}."

        assessments[cid] = AuditAssessment(
            creator_id=cid,
            trust_status=trust_status,
            flags=flags,
            brand_fit_score=round(brand_fit, 3),
            category_match=bool(cat_match),
            avoid_keyword_hit=bool(avoid_hit),
            max_view_spike_ratio=round(max_spike_ratio, 2),
            median_engagement_rate_pct=round(med_er * 100.0, 2),
            summary=summary,
        )
    return assessments
