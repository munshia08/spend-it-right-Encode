# DATA_CARD.md — Public Dataset Documentation

> **Project:** EnCode (UDGAM '27 × Live2.ai) — *Spend It Right*  
> **Created:** 2026-12-29

---

## 1. Source & License
- **Dataset:** YouTube Trending Video Statistics — India (`INvideos.csv`)
- **Original Source:** Kaggle — *Trending YouTube Video Statistics* (collected via the public YouTube Data API v3; widely shared for research/educational analysis).
- **Direct Mirror Downloaded:** `https://raw.githubusercontent.com/MayurDeshmukh10/youtube_analysis/master/INvideos.csv`
- **Access & Privacy:** Contains only public YouTube channels and public video metrics. We **do not** contact any creator, and **all creator names/channel titles are anonymized** before storage, modeling, API serving, UI rendering, and reporting.
- **License Note:** Public dataset mirror; Kaggle original published as CC0: Public Domain.

## 2. Raw vs. Processed Scope
- **Raw file:** `data/raw/INvideos.csv` (gitignored, 57 MB, 37,352 rows, 16,307 unique videos, 1,422 unique channels after excluding errored/removed entries).
- **Deduplication:** A video can appear across multiple `trending_date` snapshots (`YY.DD.MM` format — parsed strictly with `%y.%d.%m`). We keep **one row per unique `video_id`**, taking the **latest trending snapshot** as the realized outcome.
- **Creator Filter:** Keep channels with **>= 5 unique videos** (retains ~690 creators and ~14,860 posts, preserving both cold-start `< 10` videos and established creators for honest failure analysis).
- **Anonymization (`backend/ml/ingest_anonymize.py`):**
  - `channel_title` → deterministic pseudonym `Creator_001` … `Creator_NNN` (sorted by hash seed).
  - Raw mapping stored **only** in `data/private_map.json` (gitignored — **never committed**).
  - `video_id` → pseudonym `Post_00001` … `Post_NNNNN`.
  - `thumbnail_link` dropped.
  - `@mentions`, URLs, and exact raw channel-name strings scrubbed from `title`, `tags`, and `description`.
- **Category Mapping:** Standard public YouTube Data API v3 category IDs for India (`YOUTUBE_CATEGORY_MAP` in `backend/app/config.py`).

## 3. Fields Used & Explicit Post-Hoc / Leakage Disclosure

| Field | Known Before Publish? | Used as ML Feature? | Notes / Caveats |
|---|---|---|---|
| `publish_time` | Yes | Yes (hour, day-of-week, gaps, temporal split) | Exact UTC publish timestamp. |
| `category_id` / `category_name` | Yes | Yes | Chosen by creator before upload. |
| `title`, `tags`, `description` | Yes | Yes (lengths, counts, keyword flags, brand fit) | Scrubbed of `@mentions`, URLs, and creator names. |
| `views` | **NO (post-hoc)** | **Target only** (or strictly from **prior** posts) | Recorded at the latest `trending_date` snapshot, **not** a fixed horizon like 7 days post-publish. |
| `likes`, `dislikes`, `comment_count` | **NO (post-hoc)** | Prior posts only (and audit/backtest outcomes) | Same snapshot caveat as `views`. |
| `comments_disabled`, `ratings_disabled` | Potentially publish-time | Audit signal only (excluded from ML prediction features to stay conservative) | Could be toggled after upload. |
| `trending_date` | **NO (post-hoc)** | **Never** used as a feature | Used solely to pick the latest snapshot during deduplication and compute `hours_to_snapshot` for honest diagnostics. |
| **`subscriber_count` / `follower_count`** | **NOT PRESENT in CSV** | N/A | `INvideos.csv` has **no follower/subscriber column**. For Check 4 ("most-followed creators" baseline), we explicitly use **pre-test cumulative/median views** as a documented **reach proxy**. |

### Key Honest Limitations
1. **Trending survivorship bias:** Every video in this dataset reached India's trending tab, so outcomes skew higher than typical non-trending uploads. A model trained here predicts *relative performance among trending-caliber posts*, not random small-channel uploads.
2. **Variable snapshot horizon:** Because `views` are recorded at the latest `trending_date` rather than a fixed `t + 7d` window, older posts or longer-trending posts accumulate more views. We log median `hours_to_snapshot` in validation diagnostics.
3. **No real subscriber counts:** True follower counts are absent; Check 4 compares against a **pre-test reach proxy** (highest pre-test average views) and labels it honestly.
4. **Simulated pricing:** All ₹ creator fees (`rate_cards_simulated.csv`) and brand briefs are **simulated** and labeled `is_simulated: true` everywhere.
5. **Older snapshot (2017–2018):** We treat the temporal cutoff (`as_of_date`) as "today" and plan strictly forward onto held-out later posts, per the problem statement guidance (*"Your prototype can treat a past date as today and plan from there"*).
