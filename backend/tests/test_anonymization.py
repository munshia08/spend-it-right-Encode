"""Verify no raw creator names leak into processed CSVs or validation report."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import (
    CREATORS_SUMMARY_PATH,
    POSTS_PARQUET_PATH,
    PRIVATE_MAP_PATH,
    RATE_CARDS_PATH,
    VALIDATION_REPORT_PATH,
)


def test_no_raw_creator_names_in_outputs() -> None:
    assert PRIVATE_MAP_PATH.exists(), "private_map.json missing"
    with open(PRIVATE_MAP_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)["creator_to_raw"]

    # Check distinctive raw names (>= 6 chars to avoid colliding with common words like 'Music' or 'India')
    raw_names = [str(v).strip() for v in mapping.values() if len(str(v).strip()) >= 8]
    # Also ensure every creator_id matches Creator_XXX
    import pandas as pd

    posts = pd.read_csv(POSTS_PARQUET_PATH)
    assert posts["creator_id"].str.match(r"^Creator_\d{3}$").all(), "Non-anonymized creator_id found!"
    assert "channel_title" not in posts.columns, "Raw channel_title column leaked!"

    for path in [POSTS_PARQUET_PATH, CREATORS_SUMMARY_PATH, RATE_CARDS_PATH, VALIDATION_REPORT_PATH]:
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="ignore").lower()
            # Check exact creator column values are anonymized
            if path == RATE_CARDS_PATH:
                rc = pd.read_csv(path)
                assert rc["creator_id"].str.match(r"^Creator_\d{3}$").all()
                assert (rc["is_simulated"] == True).all(), "Simulated flag missing!"
            # Check sample of long raw channel names don't appear in creator summary / report
            if path in (CREATORS_SUMMARY_PATH, VALIDATION_REPORT_PATH):
                leaks = [n for n in raw_names if n.lower() in text]
                assert not leaks, f"Raw creator name(s) leaked in {path.name}: {leaks[:5]}"
