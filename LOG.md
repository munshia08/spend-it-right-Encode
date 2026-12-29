# LOG.md — Spend It Right Progress Log

> **Project:** EnCode (UDGAM '27 × Live2.ai) — *Spend It Right*  
> **Rule:** Update this file after every major change, decision, bug discovery, or milestone.

---

## Current Status Snapshot
- **Last Updated:** 2026-12-29
- **Phase:** Day 4 Complete — MVP Ready for Teammate Review & Final PDF/Video Production
- **Overall Progress:** End-to-end prototype complete (data pipeline, trained LightGBM quantile + CQR model, 3 agents, conflict resolver, polished budget optimizer, strict numeric grounding guard, static co-pilot web UI, `README.md`, `report/DRAFT_OUTLINE.md`). **`9/9` pytest passed with zero warnings.**

---

## Entry — 2026-12-29 (Final Polish: Baseline B, Clarifier, Verdicts & Memo)

### Decisions Made & Fixes Applied
- **Baseline B pacing and caching:** `backend/ml/evaluate.py` now prints `[1/40]`–`[40/40]` progress, sleeps roughly `6.5` seconds between live Groq calls, and caches each post in `artifacts/baseline_b_cache.json` so re-runs avoid redundant quota use.
- **Baseline B live result:** The provider-backed run completed with 2 live Groq estimates and 38 deterministic fallbacks, recorded as a mixed result (`MAE(log) 0.6584`, `Spearman 0.7243`) rather than overstating it as fully live.
- **Live LLM prompt:** Baseline B uses the configured Groq/OpenAI-compatible provider with a minimal valid-JSON prompt and deterministic fallback if the provider is unavailable.
- **Smart clarification:** `POST /api/plan` now returns `needs_clarification=true`, one question, and quick-reply chips only for genuinely incomplete briefs. The ₹10,00,000 sunscreen brief continues directly to the plan.
- **Agent Verdict cards:** Flagged, trial, forced, and watchlist creators show three agent lines plus the exact deterministic resolution rule.
- **Decision Memo:** Approval exposes an Export Decision Memo button backed by `POST /api/decision-memo`, downloading allocated spend, p10/p50/p90 forecast, risks, watchlist items, and simulated-data disclosure.
- **Fee sensitivity:** Added `backend/ml/fee_sensitivity.py` and `artifacts/fee_sensitivity_backtest.json` with ₹3,50,000, ₹7,00,000, and uncapped CPM-proportional scenarios; the Model checks table and report outline include the three rows.
- **Tests:** Added focused clarifier and decision-memo export coverage.

---

## Entry — 2026-12-29 (Project Kickoff & Spec)

### Decisions Made
- **Tech stack selected:**
  - Backend: Python 3.11+ / FastAPI / Pydantic v2
  - ML & Optimization: Pandas, NumPy, scikit-learn, LightGBM (quantile regression for `p10/p50/p90` -> 80% interval), SciPy (`milp` optimizer)
  - LLM layer: Provider-agnostic wrapper strictly for goal parsing, pushback parsing, and narration — backed by a numeric allow-list grounding guard and deterministic fallback templates
  - Frontend: React + Vite + Tailwind CSS + Recharts (single unified campaign-planning view, avoiding search/dashboard aesthetics)
  - Storage: Local Parquet/CSV + JSON for fast, reproducible execution
- **Core architecture rules locked in:**
  - Anonymize all creator handles/names (`Creator_001`, etc.); raw ID mapping stays gitignored.
  - Zero LLM-invented numbers; every figure comes from data, trained model, optimizer, or manager input.
  - Clearly label all simulated figures (creator fees in ₹, campaign briefs, budgets).
  - Non-accusatory wording on Campaign Auditor flags (*"worth checking before booking"*).
  - Strict temporal split (`as_of_date`) with zero future feature leakage; disclose snapshot-only fields.
- **Documentation discipline:** Maintain `SPEC.md` for architecture/rules/validation and update `LOG.md` after every major change.

### Completed Steps
- [x] Reviewed the 9-page EnCode (*Spend It Right*) problem statement PDF.
- [x] Summarized MVP requirements, the 3 agents, the 4 required validation checks, judging criteria, and the 4 deliverables.
- [x] Defined lightweight 15-day folder structure and tech stack.
- [x] Created [SPEC.md](file:///home/munshi/encode/SPEC.md).
- [x] Created [LOG.md](file:///home/munshi/encode/LOG.md).

### Current Bugs / Blockers
- None yet (no application code written).

### Open Questions / Risks to Resolve Next
1. **Public dataset selection:** Choose a clean, licensed public dataset containing multiple posts per creator with real timestamps, real outcomes (views/likes/comments), and topic/caption text (e.g., public YouTube/Instagram/TikTok creator-post dataset from Kaggle/HuggingFace or YouTube Data API public channels).
2. **LLM provider choice:** Confirm whether we will use Gemini API or OpenAI API for intent parsing, narration, and Baseline B evaluation.
3. **Target metric:** Confirm whether Influencer Intel predicts `log1p(views)` or `log1p(engagement)` (and relative uplift vs. creator trailing median) once we inspect available fields in the chosen dataset.

---

## Entry — 2026-12-29 (Scope Compression: 15 Days → 3–4 Day MVP Sprint)

### Decisions Made
- **Timeline compressed** from 15 days to a **3–4 day MVP sprint** (Dec 29, 2026 – Jan 1, 2027) to get a working end-to-end prototype in front of teammates quickly:
  - **Day 1:** Small, clean, anonymized public dataset + temporal train/test split + trained Influencer Intel model + all 4 required validation checks printed & saved.
  - **Day 2:** Simple Trend Scout & Campaign Auditor + disagreement-resolution logic + deterministic greedy budget allocation engine (zero LLM-invented numbers).
  - **Day 3:** Simple, clean web UI (goal in plain text → plan with reasoning/uncertainty → plain-language follow-up edits like *"Cut budget to ₹6,00,000"*).
  - **Day 4:** Bug fixes, teammate feedback, README/repro steps, and draft metrics for the 5-page PDF report.
- **Unnecessary MVP complexity pruned** (moved to post-sprint backlog):
  - Switched frontend from React/Vite/Recharts to **FastAPI-served static HTML + Tailwind CSS + vanilla JS** (zero Node build step; single command to run).
  - Replaced SciPy `milp` optimizer with a transparent **greedy marginal-value-per-rupee** allocator.
  - Replaced Isolation Forest with **simple robust z-score / IQR / spike ratio** audit rules.
  - Replaced neural embeddings with **simple TF-IDF / keyword overlap** brand-fit checks.
  - Dropped SHAP, external DB, auth, cloud deployment, and multi-turn clarifying-question trees for the 4-day sprint.
  - Deferred final PDF layout & 2-minute demo video recording until after teammate review (Day 4 drafts the report metrics).
- **Mandatory judging requirements unchanged:** Anonymization, trained LightGBM quantile model (`p10/p50/p90`), all 4 validation checks (temporal split, 2 baselines, 80% coverage, budget backtest), 3 agents shaping one plan, disagreement settlement, model-to-plan coupling, zero LLM-invented numbers, labeled simulated prices, and non-accusatory audit tone.

### Completed Steps
- [x] Updated [SPEC.md](file:///home/munshi/encode/SPEC.md) to Draft v2.0 with the 3–4 day MVP sprint, cut-list, and simplified stack/folder structure.
- [x] Logged scope compression and stack simplification in [LOG.md](file:///home/munshi/encode/LOG.md).

### Current Bugs / Blockers
- None yet (no application code written).

### Next Steps (Post-MVP Polish Before Final EnCode Submission)
1. Share local build (`uvicorn backend.app.main:app --reload --port 8000`) with teammates for review.
2. Add `GEMINI_API_KEY` to `.env` and run `.venv/bin/python backend/ml/evaluate.py` to record **live Gemini Baseline B** metrics into `artifacts/validation_report.json` (and update `report/DRAFT_OUTLINE.md`).
3. Turn [report/DRAFT_OUTLINE.md](file:///home/munshi/encode/report/DRAFT_OUTLINE.md) into the final **≤ 5-page PDF report**.
4. Record the **2-minute demo video** following the script in `report/DRAFT_OUTLINE.md`.
5. Final pre-submission check: verify `data/private_map.json` and `data/raw/` remain gitignored and zero real creator names appear in repo, PDF, or video.

---

## Entry — 2026-12-29 (Day 4 Complete: Optimizer Fix, UI Polish, README, Report Outline & Video Script)

### Decisions Made & Fixes Applied
- **Fixed the ₹6L budget-cut flooding quirk (`backend/app/engine/optimizer.py` + `conflict_resolver.py`):**
  - Added per-budget total post cap (`round(budget / 75,000)` clamped `1..16`), capped aligned creators at `max_posts = 2`, added `MIN_REPEAT_EFFICIENCY_FRAC = 0.65` repeat-post efficiency floor and `MIN_FILLER_P50_VIEWS = 50,000` value floor.
  - Relaxed single-creator share cap to `60%` for smaller budgets (`<= ₹7,00,000`) so cutting ₹10L → ₹6L keeps 1 anchor creator (`₹3,50,000`) instead of leaving `₹3,55,000` idle or flooding with 19 cheap posts.
  - **Result (`sunscreen` brief):**
    - `₹10,00,000` brief: **`₹9,15,000` spent (`91.5%`)**, **8 creators (8 posts)**, expected **`1,89,38,170` views** (`80%` range `34,15,075–3,09,22,152`), sim CPM **`₹48.32`**.
    - *"Cut the budget to ₹6,00,000"*: **`₹5,80,000` spent (`96.7%`)**, **8 creators (8 posts)**, expected **`1,00,02,164` views** (`80%` range `27,42,344–1,47,71,893`), sim CPM **`₹57.99`** (cleanly kept `Creator_411`, removed `Creator_396`, added `Creator_217`, delta `-89,36,006 views`).
  - **Refreshed Day 2 capped backtest (`artifacts/day2_backtest.json`):** `8 creators, 11 posts, ₹8,50,000 spent` → **`2,21,16,237` realized views**, **`sim CPM ₹38.43`** (down from `₹41.98` while saving `₹1,50,000` and cutting 9 low-impact posts; still trails 3 mega-creator reach proxy `3,57,76,316` views / `₹27.95` CPM due to `₹3.5L` fee ceiling + 1 inactive creator, reported honestly).
- **UI & Backend formatting polish:**
  - Added [formatting.py](file:///home/munshi/encode/backend/app/services/formatting.py) (`format_indian_int`, `format_inr`) and standardized ALL backend narratives, `why_picked`, explanations, and `frontend/app.js` KPI/card/diff pills to **Indian comma formatting** (`₹6,00,000`, `1,89,38,170`, `-89,36,006 views`).
  - Added subtle **`Revised budget: ₹6,00,000`** pill next to the brief title whenever budget is edited.
  - Replaced all raw snake_case enum tokens with human labels (`Strong creator · cooling trend`, `Deterministic mode`, `Live Gemini · grounded`, `Budget updated`, etc.).
- **Cleaned pandas deprecation warning:** Switched `Timestamp.dayofweek` → `Timestamp.day_of_week` in `features.py`. **`pytest` now passes `7/7` with `0` warnings!**
- **Live Baseline B check:** Checked `.env` — file not present (`GEMINI_API_KEY` unset), so Baseline B remains honestly labeled `offline_fallback_no_api_key` in `artifacts/validation_report.json`. Exact rerun command documented in `README.md`.

### Completed Steps
- [x] Fixed optimizer scaling in [optimizer.py](file:///home/munshi/encode/backend/app/engine/optimizer.py) and [conflict_resolver.py](file:///home/munshi/encode/backend/app/engine/conflict_resolver.py); added [formatting.py](file:///home/munshi/encode/backend/app/services/formatting.py).
- [x] Updated [llm.py](file:///home/munshi/encode/backend/app/services/llm.py), [orchestrator.py](file:///home/munshi/encode/backend/app/orchestrator.py), [frontend/index.html](file:///home/munshi/encode/frontend/index.html), and [frontend/app.js](file:///home/munshi/encode/frontend/app.js).
- [x] Verified `node --check frontend/app.js` (`JS OK`), refreshed [day2_backtest.json](file:///home/munshi/encode/artifacts/day2_backtest.json), verified `₹10L → ₹6L` cut, and passed **`7/7` pytest with `0` warnings** (`15.61s`).
- [x] Wrote [README.md](file:///home/munshi/encode/README.md) (architecture, reproduce steps, quickstart, API table, disclosures).
- [x] Drafted [report/DRAFT_OUTLINE.md](file:///home/munshi/encode/report/DRAFT_OUTLINE.md) (exact validated numbers including verified pinball losses `0.1277 / 0.2908 / 0.1382`, honest failures, and 2-minute demo video script).

### Current Bugs / Blockers
- **None in the MVP.**
- **Open pre-submission item:** `.env` with `GEMINI_API_KEY` not yet added, so live Gemini Baseline B has not yet replaced the offline fallback baseline.

---

## Entry — 2026-12-29 (Day 3 Complete: Manager-Facing Co-Pilot Web UI)

### Decisions Made
- **Zero-build static frontend:** Built [frontend/index.html](file:///home/munshi/encode/frontend/index.html) + [frontend/app.js](file:///home/munshi/encode/frontend/app.js) using **Tailwind CSS Play CDN**, served straight from FastAPI at `/` (zero Node build step required to run).
- **Editorial co-pilot UX (not a dashboard/search engine):**
  - Warm off-white paper palette (`#F7F6F3`), crisp white cards, restrained teal/amber accents, tabular numerals.
  - **Stage 1 — Goal Entry:** One plain-language prompt box + 3 clickable example briefs (including the ₹10,00,000 sunscreen reference brief).
  - **Stage 2 — Unified Plan View:** Grounded executive summary, unmistakable **`SIMULATED ₹ FEES`** badge, grounding status badge (`deterministic_template` / `live_gemini` / guard-blocked), 4-block summary strip, creator cards with CSS **`p10–p50–p90` uncertainty range bars**, Trend Scout pills (`rising`/`stable`/`cooling`), neutral non-accusatory audit notes (*"Worth checking before booking"*), expandable drivers/conflict notes, and inline *"Drop creator"* action.
  - **Interactive Pushback & Approval:** Plain-language follow-up bar (`POST /api/revise`) with quick-try chips (`Cut the budget to ₹6,00,000`, `Why not Creator_012?`, `Focus more on tutorials`, `Allow flagged (1 trial)`, `Limit to 5 creators`), inline diff pills/Q&A callout (with *"Include"* override), collapsible **Trade-offs, disagreements & what could prove this wrong** section (incl. watchlist holds), and **Approve plan** lock/unlock confirmation banner.
  - **Honest Model Checks Modal:** Clicking **Model checks** in the top bar pulls live metrics straight from `/api/validation` (all 4 checks + Day 2 capped backtest + honest limitations).
- **Safety:** All dynamic strings rendered via `esc()` HTML escaping.

### Completed Steps
- [x] Built [frontend/index.html](file:///home/munshi/encode/frontend/index.html) and [frontend/app.js](file:///home/munshi/encode/frontend/app.js).
- [x] Verified JavaScript syntax with `node --check frontend/app.js` → `JS syntax OK`.
- [x] Verified FastAPI serves `/` (`200`) and `/app.js` (`200`) cleanly.
- [x] Verified end-to-end API flow:
  - `POST /api/plan` (`₹10,00,000` sunscreen brief): 8 creators (13 posts), `₹9,90,000` spent (`99.0%`), expected `19,765,206` views (`80%` range `3,807,389–32,671,624`), `sim CPM ₹50.09`, `5` watchlist holds, `grounding_status = deterministic_template`.
  - `POST /api/revise` (`Cut the budget to ₹6,00,000`): 8 creators (20 posts), `₹5,95,000` spent (`99.2%`), expected `6,714,044` views (`80%` range `3,178,624–10,665,942`), `sim CPM ₹88.62`, removed `Creator_396` & `Creator_411`, added `Creator_217` & `Creator_378`.
  - `POST /api/revise` (`Why not Creator_012?`): returned grounded Q&A (`₹35,000/post` sim fee, `165,162` p50 views, `51,884–534,612` 80% range, `-12.2% vs usual`).

### Current Bugs / Blockers
- None. Note: the Tailwind Play CDN requires internet access in the browser to load utility styles (fine for standard local demo & review; optional post-sprint upgrade to self-hosted CSS if offline demo needed).
- Minor non-breaking deprecation warning remains in `features.py` (`Timestamp.dayofweek` → `day_of_week`).

---

## Entry — 2026-12-29 (Day 2 Complete: 3 Agents, Conflict Resolver, Optimizer, Grounding Guard, FastAPI)

### Decisions Made
- **Trend Scout (`backend/app/agents/trend_scout.py`):** Leak-free 30d vs. prior 60d smoothed median-view growth % + 12-week OLS weekly log-views slope strictly `< as_of_date`, labeling categories `rising` / `stable` / `cooling`.
- **Campaign Auditor (`backend/app/agents/campaign_auditor.py`):** Strictly non-accusatory checks (view spike ratio, MAD z-score engagement outlier, comment-to-like imbalance, thin `< 5` post history, disabled comments) phrased as *"worth checking before booking"*, plus `TfidfVectorizer` cosine brand-fit similarity.
- **Conflict Resolver (`backend/app/engine/conflict_resolver.py`):** Deterministic rules visibly settle disagreements:
  - *Rising trend + audit flag* → held on `watchlist` (or capped at 1 trial post if manager explicitly enables `allow_flagged_creators`).
  - *High upside + wide `[p10, p90]` interval (`>= 8.0x`) or `< 5` prior posts* → blended `0.50*p50 + 0.50*p10`, capped at 1 trial post.
  - *Strong creator + cooling trend* → `0.85x` damping multiplier.
  - *Low brand fit / avoid keyword* → excluded from primary pool (kept inspectable for *"Why not Creator_XX?"*).
- **Greedy Budget Optimizer (`backend/app/engine/optimizer.py`):** Marginal risk-adjusted value per ₹ with practical `max_creators=8` cap (adjustable 1–20), 35% max share per creator, diminishing returns (`1.0x`, `0.88x`, `0.78x`) across repeat posts, plus explicit `what_was_given_up`, `what_could_prove_it_wrong`, and `explain_creator_status()`.
- **Strict Numeric Grounding Guard (`backend/app/services/grounding.py`):** Extracts numeric tokens from LLM output and checks strictly against typed numeric metric fields in `PlanPayload` (skipping IDs/free-text strings, tight `0.5%` rounding tolerance). Any ungrounded number triggers fallback to `deterministic_narrative`.
- **Performance:** Added per-`as_of_date` caching for Trend Scout and Influencer Intel predictions in `CampaignOrchestrator`.

### Completed Steps
- [x] Built [schemas.py](file:///home/munshi/encode/backend/app/schemas.py), [trend_scout.py](file:///home/munshi/encode/backend/app/agents/trend_scout.py), [influencer_intel.py](file:///home/munshi/encode/backend/app/agents/influencer_intel.py), and [campaign_auditor.py](file:///home/munshi/encode/backend/app/agents/campaign_auditor.py).
- [x] Built [conflict_resolver.py](file:///home/munshi/encode/backend/app/engine/conflict_resolver.py) and [optimizer.py](file:///home/munshi/encode/backend/app/engine/optimizer.py).
- [x] Built [grounding.py](file:///home/munshi/encode/backend/app/services/grounding.py), extended [llm.py](file:///home/munshi/encode/backend/app/services/llm.py) (`parse_campaign_goal`, `parse_revision`, `narrate_plan` + offline fallbacks), and wired [orchestrator.py](file:///home/munshi/encode/backend/app/orchestrator.py) + [main.py](file:///home/munshi/encode/backend/app/main.py) (`/api/health`, `/api/validation`, `/api/plan`, `/api/revise`).
- [x] Ran [backtest_day2.py](file:///home/munshi/encode/backend/ml/backtest_day2.py) → saved [artifacts/day2_backtest.json](file:///home/munshi/encode/artifacts/day2_backtest.json).
- [x] Wrote [test_day2.py](file:///home/munshi/encode/backend/tests/test_day2.py) and passed **`7/7` pytest checks** (`16.36s`).

### Exact Day 2 Test & Backtest Results
- **Pytest (`7/7` passed):**
  - `test_model_to_plan_coupling` PASSED (0.05x prediction override dropped top creator's spend & changed the plan).
  - `test_numeric_grounding_guard` PASSED (deterministic summary allowed; hallucinated `47,912,345`, `73.4%`, and `9.8x` caught).
  - `test_api_plan_and_revise_end_to_end` PASSED (`₹10,00,000` brief → `₹6,00,000` budget cut → `"Why not Creator_012?"` + zero accusatory phrasing).
  - `test_api_validation_endpoint`, `test_no_raw_creator_names_in_outputs`, `test_no_post_hoc_columns_in_features`, `test_future_perturbation_does_not_change_past_features` all PASSED.
- **Sample ₹10,00,000 Sunscreen Brief (`/api/plan`):**
  - Selected **8 creators** (`13` posts), **₹990,000** spent (simulated), expected **`19,765,206` views** (80% range `3,807,389–32,671,624`).
  - Settled **`375` agent disagreements**, held **`5` rising/high-value creators on watchlist**, `grounding_status = deterministic_template`.
- **Capped 3-Agent Optimizer Backtest vs. Top-Followed Reach Proxy (`₹10,00,000`, `max_creators=8`, `artifacts/day2_backtest.json`):**
  - **Capped 3-Agent Plan** (`8` creators, `20` posts booked / `17` realized in test window, ₹1,000,000): **`23,820,842` views**, `642,242` eng, `sim CPM = ₹41.98`.
  - **Top-Followed Proxy** (`3` mega creators, ₹1,000,000): **`35,776,316` views**, `755,289` eng, `sim CPM = ₹27.95`.
  - **Delta (3-Agent − Proxy):** **`-11,955,474` views (`-33.42%`)**, `-113,047` eng, `+₹14.03` CPM.
  - **Honest root-cause analysis (do NOT hide or fudge pricing!):**
    1. In `simulate_prices.py`, mega-creator fees were **capped at `₹350,000`**, giving ~12M-view channels an artificially cheap `~₹28 CPM` vs. `₹125–₹155 CPM` for smaller tiers.
    2. With `max_creators=8` and a 35% share cap, our optimizer picked `Creator_411` (`7.46M` realized!) and `Creator_396` (`13.10M` realized!), then filled the remaining 6 slots (₹300k) with lower-fee creators — including **`Creator_470` who posted 0 times** in the test window — delivering `3.25M` views for that ₹300k vs. `Creator_376`'s `10.63M` views.
    3. Contrasting **Day 1 Check 4** (unconstrained 1-post/creator: **`+19.97%` views**, `-₹9.06` CPM) with **Day 2 Capped Backtest** (`-33.42%` views due to `₹350k` fee cap + `max_creators=8` + 1 inactive creator) is a sharp, honest insight for the 5-page PDF report!

### Current Bugs / Fixed During Day 2
- **Fixed bug in `grounding.py`:** Initial 1.5% tolerance + collecting numbers from free-text/ID strings let `73.4%` slip past `test_numeric_grounding_guard`. Fixed by extracting numbers **only** from typed numeric metric fields (+ list counts) and tightening tolerance to `0.5%` / `0.05`.
- **Minor non-breaking warnings:** pandas 3.1 `Timestamp.dayofweek` deprecation in `features.py` (12 warnings in pytest).

---

## Entry — 2026-12-29 (Day 1 Complete: Dataset, Anonymization, LightGBM Quantile Model, 4 Validation Checks)

### Decisions Made
- **Public dataset chosen:** YouTube Trending Video Statistics — India (`INvideos.csv`, direct GitHub mirror `MayurDeshmukh10/youtube_analysis`, CC0 public origin). Rejected `luminati-io/Instagram-Posts-dataset-samples` because all 1,000 rows had distinct users (`>=2 posts: 0`), unusable for temporal per-creator modeling. Deleted unused `ig_sample.csv`.
- **Anonymization:** Deterministic salted hash ordering maps `channel_title` → `Creator_001`..`Creator_690` (raw map saved ONLY to gitignored `data/private_map.json`). Dropped `thumbnail_link`, hashed `video_id` → `Post_00001`..`Post_14859`, and scrubbed `@mentions`, URLs, and raw channel names from text fields.
- **LLM API wiring:** Added `backend/app/services/llm.py` using `google-genai` reading `GEMINI_API_KEY` from `.env`, with explicit `offline_fallback_no_api_key` mode whenever no key is set so the entire pipeline runs end-to-end without error.
- **Model & calibration:** LightGBM quantile regression (`alpha=0.10, 0.50, 0.90`) on `target_log_views = log1p(views)` with strict 65/15/20 temporal split (`train=9,658`, `calib=2,229`, `test=2,972`) and **Temporal Split Conformalized Quantile Regression (CQR)** offset (`+0.0948` log).
- **Simulated ₹ pricing:** Generated strictly from pre-test (`< 2018-04-25`) median views + tiered CPM + seeded jitter (±25%), labeled `is_simulated=True` (range ₹15,000–₹350,000, median ₹30,000).

### Completed Steps
- [x] Created `.venv` (Python 3.14.10) and installed `backend/requirements.txt` (`lightgbm 4.7.0`, `pandas 3.1.2`, `scikit-learn 1.10.0`, `scipy 1.18.1`, `fastapi 0.170.1`, `google-genai 3.12.0`, `pytest 9.2.0`).
- [x] Created `.gitignore`, `.env.example`, `backend/app/config.py`, and full Day 1–4 folder scaffold.
- [x] Wrote [data/DATA_CARD.md](file:///home/munshi/encode/data/DATA_CARD.md) documenting source, deduplication (`trending_date` parsed with `%y.%d.%m`), trending survivorship bias, variable snapshot horizon (`59.3 h` median), and missing true subscriber counts.
- [x] Ran `backend/ml/ingest_anonymize.py`: `37,352` raw rows → `14,859` unique anonymized posts across `690` creators (`2017-11-07` → `2018-06-13`).
- [x] Ran `backend/ml/simulate_prices.py`: `690` labeled simulated ₹ rate cards.
- [x] Ran `backend/ml/train.py` (`artifacts/models/influencer_intel_lgbm.pkl`, `model_meta.json`, `features_cache.pkl`).
- [x] Ran `backend/ml/evaluate.py` and saved [artifacts/validation_report.json](file:///home/munshi/encode/artifacts/validation_report.json).
- [x] Passed `pytest` (`3 passed`): `test_no_raw_creator_names_in_outputs`, `test_no_post_hoc_columns_in_features`, `test_future_perturbation_does_not_change_past_features`.

### Exact Day 1 Validation Results (`artifacts/validation_report.json`)
- **Split:** `train = 9,658` (`2017-11-07` → `2018-03-17`) · `calib = 2,229` (`2018-03-17` → `2018-04-25`) · `test = 2,972` (`2018-04-25` → `2018-06-13`).
- **Check 1 — Temporal split (Influencer Intel LightGBM `p50`):**
  - `MAE(log) = 0.5816` · `RMSE(log) = 0.7942` · `sMAPE = 52.25%` · `Spearman r = 0.7797` · `MAE(views) = 456,842`
  - **By history bucket:** `0_cold_start` (`n=17`): `MAE(log)=1.3345`, `sMAPE=102.3%`, CQR cov=`64.7%` | `1_to_4_prior` (`n=228`): `MAE(log)=0.7435`, CQR cov=`77.2%` | `5_to_14_prior` (`n=666`): `MAE(log)=0.6835`, CQR cov=`79.0%` | `15_plus_prior` (`n=2061`): `MAE(log)=0.5246`, CQR cov=`80.0%`.
  - **Worst 3 categories (honest failures):** `Music` (`n=247`, `MAE(log)=1.0029`), `Film & Animation` (`n=77`, `MAE(log)=0.7703`), `Sports` (`n=45`, `MAE(log)=0.7246`).
  - **Worst single miss:** `Post_14589` (`Creator_201`, Entertainment, 19 prior posts): actual `7,594,291` vs. pred `138,422` (`abs_err_log=4.005` — viral outlier).
- **Check 2 — Two Baselines:**
  - Full test (`n=2,972`): LightGBM beats **Baseline A (creator's last-5 avg)** on all metrics — `MAE(log) 0.5816` vs `0.5998` (`-0.0182`), `RMSE(log) 0.7942` vs `0.8340` (`-0.0398`), `sMAPE 52.25%` vs `53.21%` (`-0.96%`), `Spearman 0.7797` vs `0.7606` (`+0.0191`).
  - Fixed sample (`n=40`, `mode=offline_fallback_no_api_key`): LightGBM `MAE(log)=0.6000` (`Spearman=0.7951`) vs **Baseline B (offline fallback)** `MAE(log)=0.6204` (`Spearman=0.7788`). **Needs re-run with `GEMINI_API_KEY` set for live Gemini baseline numbers before final PDF report.**
- **Check 3 — 80% Confidence Interval Calibration:**
  - Raw LightGBM `[p10, p90]`: **`73.96%`** coverage (median width `4.82x`).
  - Temporal CQR `[p10, p90]`: **`79.44%`** coverage (median width `5.83x`, offset `+0.0948` log) — closely calibrated to target 80% (established creators `80.0%`; cold-start under-covered at `64.7%`).
- **Check 4 — ₹10,00,000 Budget Backtest (SIMULATED ₹ fees, reach-proxy baseline):**
  - **Influencer Intel picks** (`47` creators, ₹990,000 spent): **`23,151,396` views** (`sim CPM = ₹42.76`), `390,483` engagement.
  - **Top-followed proxy** (`5` creators, ₹1,000,000 spent): **`19,298,146` views** (`sim CPM = ₹51.82`), `392,170` engagement.
  - **Delta:** **`+3,853,250` views (`+19.97%`)**, CPM **`-₹9.06`**, engagement **`-1,687` (`-0.43%`)** — honest trade-off: spreading ₹10L across 47 smaller creators beat 5 mega creators on reach/CPM, slightly trailed on raw engagement, and is operationally too fragmented (Day 2 optimizer will enforce a practical max-creator cap!).

### Current Bugs / Minor Warnings
- **No blockers or failing tests.**
- **Minor deprecation warnings (non-breaking):**
  - LightGBM 4.7 warns `eval_set` is deprecated in favor of `eval_X`/`eval_y` in `train.py`.
  - Pandas 3.1 warns `Timestamp.dayofweek` is deprecated in favor of `Timestamp.day_of_week` in `features.py`.
- **Known limitation:** Baseline B ran in `offline_fallback_no_api_key` mode because `.env` has no `GEMINI_API_KEY` yet.
- **Known limitation:** `INvideos.csv` has no true subscriber count; Check 4 transparently uses pre-test median views as a reach proxy.
