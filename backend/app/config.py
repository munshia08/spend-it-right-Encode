"""Central configuration for Spend It Right (Day 1–4 MVP)."""

from pathlib import Path
import os

from dotenv import load_dotenv

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PRIVATE_MAP_PATH = DATA_DIR / "private_map.json"  # gitignored!
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
VALIDATION_REPORT_PATH = ARTIFACTS_DIR / "validation_report.json"

load_dotenv(PROJECT_ROOT / ".env")

# Reproducibility
SEED = 42

# Dataset files
RAW_INVIDEOS_PATH = RAW_DATA_DIR / "INvideos.csv"
POSTS_PARQUET_PATH = PROCESSED_DATA_DIR / "posts_anonymized.csv"
RATE_CARDS_PATH = PROCESSED_DATA_DIR / "rate_cards_simulated.csv"
CREATORS_SUMMARY_PATH = PROCESSED_DATA_DIR / "creators_summary.csv"

# YouTube standard category IDs (public YouTube Data API v3 mapping for IN region)
YOUTUBE_CATEGORY_MAP = {
    1: "Film & Animation",
    2: "Autos & Vehicles",
    10: "Music",
    15: "Pets & Animals",
    17: "Sports",
    18: "Short Movies",
    19: "Travel & Events",
    20: "Gaming",
    22: "People & Blogs",
    23: "Comedy",
    24: "Entertainment",
    25: "News & Politics",
    26: "Howto & Style",
    27: "Education",
    28: "Science & Technology",
    29: "Nonprofits & Activism",
    30: "Movies",
    43: "Shows",
}

# Modeling / validation defaults
TRAIN_FRACTION = 0.65       # Older 65% of posts -> train
CALIB_FRACTION = 0.15       # Middle 15% -> conformal calibration
TEST_FRACTION = 0.20        # Newest 20% -> strictly held-out test / backtest
DEFAULT_BUDGET_INR = 1_000_000  # ₹10,00,000 reference budget from problem statement

# LLM provider config (supports Groq/OpenAI-compatible OR Gemini, with deterministic offline fallback)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip().lower()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").strip().rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

BASELINE_B_CACHE_PATH = ARTIFACTS_DIR / "baseline_b_cache.json"
FEE_SENSITIVITY_PATH = ARTIFACTS_DIR / "fee_sensitivity.json"
