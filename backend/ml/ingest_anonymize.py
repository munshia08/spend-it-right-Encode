"""Ingest public INvideos.csv, deduplicate per video, and anonymize all creator PII.

Outputs (committed-safe, zero raw creator names):
- data/processed/posts_anonymized.csv
- data/processed/creators_summary.csv

Private mapping (NEVER committed, listed in .gitignore):
- data/private_map.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running as a script from repo root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import (
    CREATORS_SUMMARY_PATH,
    POSTS_PARQUET_PATH,
    PRIVATE_MAP_PATH,
    PROCESSED_DATA_DIR,
    RAW_INVIDEOS_PATH,
    SEED,
    YOUTUBE_CATEGORY_MAP,
)

MIN_VIDEOS_PER_CREATOR = 5

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_.\-]+")
WS_RE = re.compile(r"\s+")


def scrub_text(text: str, creator_pattern: re.Pattern[str] | None) -> str:
    """Remove URLs, @mentions, and exact raw channel name from public text fields."""
    if not isinstance(text, str):
        return ""
    cleaned = URL_RE.sub("", text)
    cleaned = MENTION_RE.sub("@creator", cleaned)
    if creator_pattern is not None:
        cleaned = creator_pattern.sub("[CREATOR]", cleaned)
    cleaned = cleaned.replace("\\n", " ").replace("\n", " ").replace('"', "")
    cleaned = WS_RE.sub(" ", cleaned).strip()
    return cleaned


def anonymize_label(raw_value: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{raw_value}".encode("utf-8")).hexdigest()


def run() -> None:
    if not RAW_INVIDEOS_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {RAW_INVIDEOS_PATH}. "
            "Download INvideos.csv first (see data/DATA_CARD.md)."
        )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading raw dataset from {RAW_INVIDEOS_PATH} ...")
    df = pd.read_csv(RAW_INVIDEOS_PATH, encoding="utf-8", encoding_errors="replace")
    raw_rows = len(df)

    # Drop removed/errored videos and missing core fields
    df = df[df["video_error_or_removed"].astype(str).str.lower() != "true"].copy()
    df["trending_dt"] = pd.to_datetime(df["trending_date"], format="%y.%d.%m", errors="coerce")
    df["publish_dt"] = pd.to_datetime(df["publish_time"], errors="coerce", utc=True).dt.tz_convert(None)
    df = df.dropna(subset=["video_id", "channel_title", "trending_dt", "publish_dt"])

    # Clean numeric columns
    for col in ["views", "likes", "dislikes", "comment_count", "category_id"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0).astype("int64")

    # Deduplicate: keep LATEST trending snapshot per video_id as realized outcome
    df = df.sort_values(["video_id", "trending_dt", "views"]).drop_duplicates(
        subset=["video_id"], keep="last"
    )
    # Remove zero-view anomalies and posts published long before dataset window (> 60d before snapshot)
    df["hours_to_snapshot"] = (
        (df["trending_dt"] + pd.Timedelta(hours=23, minutes=59)) - df["publish_dt"]
    ).dt.total_seconds() / 3600.0
    df = df[(df["views"] > 0) & (df["hours_to_snapshot"] >= 0) & (df["hours_to_snapshot"] <= 24 * 60)].copy()

    # Filter to creators with at least MIN_VIDEOS_PER_CREATOR unique videos
    counts = df["channel_title"].value_counts()
    keep_channels = counts[counts >= MIN_VIDEOS_PER_CREATOR].index
    df = df[df["channel_title"].isin(keep_channels)].copy()

    # Build deterministic pseudonym mapping (sorted by salted hash so ID order reveals nothing)
    unique_channels = sorted(
        df["channel_title"].unique(),
        key=lambda name: anonymize_label(str(name), f"encode-seed-{SEED}"),
    )
    channel_to_anon = {name: f"Creator_{i + 1:03d}" for i, name in enumerate(unique_channels)}

    # Compile scrub patterns per channel (only for names >= 4 chars to avoid mangling short words)
    channel_patterns: dict[str, re.Pattern[str] | None] = {}
    for ch in unique_channels:
        raw_str = str(ch).strip()
        if len(raw_str) >= 4:
            channel_patterns[ch] = re.compile(re.escape(raw_str), re.IGNORECASE)
        else:
            channel_patterns[ch] = None

    df["creator_id"] = df["channel_title"].map(channel_to_anon)

    # Sort chronologically for deterministic Post IDs
    df = df.sort_values(["publish_dt", "creator_id", "video_id"]).reset_index(drop=True)
    df["post_id"] = [f"Post_{i + 1:05d}" for i in range(len(df))]

    # Scrub text fields so raw creator names / @mentions / URLs never enter processed CSV
    titles_clean = []
    tags_clean = []
    descs_clean = []
    for row in df.itertuples(index=False):
        pat = channel_patterns.get(row.channel_title)
        titles_clean.append(scrub_text(row.title, pat)[:200])
        raw_tags = "" if str(row.tags) == "[none]" else str(row.tags)
        tags_clean.append(scrub_text(raw_tags.replace("|", ", "), pat)[:300])
        descs_clean.append(scrub_text(row.description, pat)[:400])

    df["title"] = titles_clean
    df["tags"] = tags_clean
    df["description"] = descs_clean
    df["category_name"] = df["category_id"].map(YOUTUBE_CATEGORY_MAP).fillna("Other")
    df["engagement"] = df["likes"] + df["comment_count"]
    df["engagement_rate"] = np.where(df["views"] > 0, df["engagement"] / df["views"], 0.0)
    df["comments_disabled"] = df["comments_disabled"].astype(str).str.lower() == "true"
    df["ratings_disabled"] = df["ratings_disabled"].astype(str).str.lower() == "true"

    out_cols = [
        "post_id",
        "creator_id",
        "publish_dt",
        "trending_dt",
        "hours_to_snapshot",
        "category_id",
        "category_name",
        "title",
        "tags",
        "description",
        "views",
        "likes",
        "dislikes",
        "comment_count",
        "engagement",
        "engagement_rate",
        "comments_disabled",
        "ratings_disabled",
    ]
    out_df = df[out_cols].rename(columns={"publish_dt": "publish_time", "trending_dt": "trending_date"})
    out_df.to_csv(POSTS_PARQUET_PATH, index=False)

    # Save anonymized creator summary (no raw names)
    creator_summary = (
        out_df.groupby("creator_id", as_index=False)
        .agg(
            post_count=("post_id", "count"),
            first_post=("publish_time", "min"),
            last_post=("publish_time", "max"),
            median_views=("views", "median"),
            mean_views=("views", "mean"),
            median_engagement_rate=("engagement_rate", "median"),
            primary_category=("category_name", lambda s: s.mode().iloc[0] if not s.empty else "Other"),
        )
        .sort_values("creator_id")
    )
    creator_summary.to_csv(CREATORS_SUMMARY_PATH, index=False)

    # Save private reverse mapping (gitignored)
    with open(PRIVATE_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "note": "PRIVATE - NEVER COMMIT OR SHARE. Raw creator names mapped to anonymized IDs.",
                "seed": SEED,
                "count": len(channel_to_anon),
                "creator_to_raw": {anon: raw for raw, anon in channel_to_anon.items()},
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f"Ingested {raw_rows:,} raw rows -> {len(out_df):,} unique anonymized posts "
        f"across {out_df['creator_id'].nunique():,} creators."
    )
    print(f"Date range: {out_df['publish_time'].min()} -> {out_df['publish_time'].max()}")
    print(f"Median hours_to_snapshot: {out_df['hours_to_snapshot'].median():.1f} h")
    print(f"Saved: {POSTS_PARQUET_PATH}")
    print(f"Saved: {CREATORS_SUMMARY_PATH}")
    print(f"Saved (gitignored): {PRIVATE_MAP_PATH}")


if __name__ == "__main__":
    run()
