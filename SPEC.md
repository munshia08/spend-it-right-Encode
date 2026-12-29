# SPEC.md — Spend It Right (EnCode · UDGAM '27 × Live2.ai)

> **Status:** Draft v2.0 (Compressed 3–4 Day MVP Sprint)  
> **Created:** 2026-12-29  
> **Updated:** 2026-12-29 (Compressed from 15-day plan to 4-day MVP sprint for teammate review)  
> **MVP Target:** Day 4 (2027-01-01) · Final EnCode Submission Deadline: 15 days from release (2027-01-13)  
> **Problem Statement:** `6b2c02fe29abf_encode_problem_statement_spend_it_right_final.pdf`

---

## 1. Product Goal & Core Question

> *"What would planning a creator campaign look like if a brand could simply say what it wants, and AI worked out who to back, how much to spend, and what to expect?"*

We are building an **AI-native campaign planning co-pilot** that converts a plain-language goal and budget (reference example: **₹10,00,000**) into an actionable, explainable, and revisable creator spending plan.

### What "AI-Native" Means Here
1. Starts from the manager's goal in plain language — **no search forms or filter walls**.
2. Infers what matters for the brand and asks clarifying questions **only when the answer would materially change the plan**.
3. Learns from real post data and **states how confident it is** (80% prediction interval).
4. Recommends a concrete decision with reasons, trade-offs, and falsifiers — and **adapts when the manager pushes back** (e.g., *"Why not this creator?"* or *"Cut the budget to ₹6,00,000"*).

### Explicit Non-Goals (What to Avoid)
- Not a creator search engine or generic analytics dashboard.
- Not a chatbot wrapper with no trained ML model behind its recommendations.
- Not an accurate notebook model with no usable UI for a non-technical manager.

### Explicitly Cut from the 3–4 Day MVP (Post-Sprint Backlog)
To hit a working end-to-end prototype for teammate review in 3–4 days, the following are **excluded** for now:
- **No SHAP / heavy explainability libraries** (use simple feature values / delta vs. creator average instead).
- **No Isolation Forest / deep anomaly models** (use transparent robust z-score, IQR, and ratio spike rules).
- **No embedding vector DB / neural topic models** (use simple TF-IDF / keyword overlap for brand fit).
- **No ILP/MILP solver (`scipy.optimize.milp`)** (use a deterministic greedy marginal-value-per-rupee allocator with spend/post caps).
- **No complex frontend build or charting library** (no React/Recharts overhead unless requested post-sprint; use FastAPI-served static HTML + Tailwind CSS + vanilla JS with clean CSS uncertainty range bars).
- **No external database, auth, user accounts, or multi-session persistence** (local CSV/Parquet + JSON only).
- **No cloud deployment** during the 4-day sprint (must run cleanly locally in one command for teammate review).
- **No multi-turn clarifying-question tree** (go straight from goal → first plan, plus direct follow-up edits like budget cuts or creator queries).
- **No final PDF design or video recording** inside Days 1–4 (Day 4 outputs draft metrics for the report; polish PDF & 2-min video after teammate review).

---

## 2. MVP Requirements

1. **Goal understanding:** Accept 1–2 sentences + budget (e.g., *"We are launching a sunscreen for college students and we have ₹10 lakh"*) and extract structured campaign intent (`audience`, `product/category`, `primary_objective`, `target_topics`, `avoid_criteria`, `budget_inr`).
2. **Trained prediction model:** Predict creator next-post performance (relative to their usual baseline + absolute views/engagement) with an **80% low–high range** using a model trained on **real public posts with real results**.
3. **One unified plan:** Output who to back, post count / ₹ spend per creator, expected measurable results (point + 80% range), and budget utilization.
4. **Decision transparency:** Show:
   - *Why* each creator was chosen (grounded in all 3 agents).
   - *What was given up* (runner-up / opportunity cost vs. alternative allocation).
   - *What could prove the plan wrong* (assumptions, wide intervals, audit flags, trend risk).
5. **Interactive pushback & revision:** Support natural-language follow-ups such as *"Why not Creator_07?"*, *"Cut the budget to ₹6,00,000"*, *"Swap out anyone flagged for unusual activity"*, or *"Focus more on tutorials"* — recomputing deterministically via the optimizer and agents, never hallucinating numbers.
6. **Model-to-plan coupling (mandatory):** If **Influencer Intel** predictions change, the recommended plan **must** visibly change.

---

## 3. System Architecture

```mermaid
flowchart LR
    U["Brand Manager\n(Plain-language goal\n+ pushback)"] --> API["FastAPI Backend\n/api/plan, /api/revise"]
    API --> GP["Goal Parser & Narrator\n(LLM — NO invented numbers)"]
    GP --> ORCH["Campaign Orchestrator\n(Deterministic Python)"]

    subgraph Agents["3 Specialist Agents (Backend Only)"]
        TS["Trend Scout\nTopic growth forecast"]
        II["Influencer Intel\nTrained LightGBM quantile\nmodel (p10 / p50 / p90)"]
        CA["Campaign Auditor\nAnomaly checks +\nbrand-fit classifier"]
    end

    ORCH --> TS
    ORCH --> II
    ORCH --> CA

    TS --> RES["Conflict Resolver &\nBudget Optimizer"]
    II --> RES
    CA --> RES

    RES --> VER["Numeric Grounding\nValidator"]
    VER --> GP
    GP --> VER2["Post-LLM Number Check\n(Strict allow-list)"]
    VER2 --> UI["Web UI (Single Plan View:\nDecision, Ranges, Audit Notes,\nTrade-offs, Pushback Bar)"]
```

### Key Architectural Principle
**LLMs parse and explain. Python + ML models compute.**  
All scores, forecasts, intervals, spend splits, totals, and comparisons originate exclusively from stored data, trained models, the deterministic optimizer, or the manager's explicit input.

---

## 4. The 3 Specialist Agents

The manager sees **one cohesive recommendation**, never three disconnected reports. Under the hood:

### 4.1 Trend Scout *(Simple, Day 2)*
- **Question:** Which topics/content formats are likely to grow in the coming weeks (relative to our reference `as_of_date`)?
- **Approach (simple, interpretable, leak-free):**
  - Aggregate post counts and median engagement by topic/format over recent vs. prior time buckets strictly before `as_of_date`.
  - Compute simple momentum (% change / linear slope) with minimum-post-count smoothing.
  - Label each topic: `rising`, `steady`, or `cooling` with exact numeric growth rate and post count.

### 4.2 Influencer Intel *(Core Trained ML Agent, Day 1)*
- **Question:** How are a creator's next posts likely to perform, compared with their usual posts?
- **Approach:**
  - **Target:** Next-post performance (`log1p(views)` or `log1p(engagement)` — finalized on Day 1 once the dataset fields are checked) plus derived uplift % vs. creator's trailing median.
  - **Model:** LightGBM Regressor (`objective="quantile"`) trained for **p10, p50, and p90** to produce an **80% prediction interval** (plus simple split conformal offset on a temporal validation slice only if raw coverage drifts far from 80%).
  - **Features (strictly pre-post):** Trailing creator stats (rolling mean/median/std of views, likes, comments, engagement rate, post count, cadence), gap since last post, historical topic performance, publish-time metadata (caption/title length, tags, topic), and Trend Scout topic momentum at `t`.
  - **Output per creator:** `expected_p50`, `interval_p10`, `interval_p90`, `vs_usual_pct`, `interval_width_ratio`, and 2–3 plain numeric drivers (derived directly from feature deltas vs. creator baseline).

### 4.3 Campaign Auditor *(Simple, Day 2)*
- **Question:** Can the creator's numbers be trusted, and do they suit the brand?
- **Approach (simple, non-accusatory):**
  - **Unusual-pattern checks:** Simple robust rules on data strictly before `as_of_date`: extreme engagement-to-view ratio outlier, sudden view/like spike (robust z-score / IQR), comment-to-like imbalance, extreme posting burst, or thin post history (`n < k` posts).
  - **Brand-fit check:** Simple TF-IDF cosine similarity (or keyword/topic overlap) between creator's historical captions/tags and the parsed campaign goal + `avoid_criteria` exclusion check.
  - **Tone constraint:** Flags are phrased strictly as *"worth checking before booking"* (e.g., *"Unusual engagement spike on 2 recent posts — verify audience before finalizing"*), **never** as fraud accusations.

### 4.4 Settling Agent Disagreements
When agents disagree, the **Conflict Resolver** applies deterministic, inspectable rules and surfaces the rationale in plain English:

| Conflict Pattern | Example | Resolution Rule | Manager-Facing Explanation |
|---|---|---|---|
| **Hot trend + Audit flag** | Trend Scout: `rising` (+42%), Campaign Auditor: `check_required` | **Do not auto-allocate full share.** Cap spend (e.g., max 1 test post) or hold in *"Watchlist / Needs Verification"* until manager overrides. | Explain both signals plainly; note upside vs. why it's held/capped and offer an explicit one-click/plain-text override. |
| **Strong creator + Cooling trend** | Influencer Intel: `+28% vs usual`, Trend Scout: `cooling` (-18%) | Apply a trend damping multiplier to expected value / optimizer weight; keep only if cost-efficient against peers. | Note creator's reliability vs. shrinking topic tailwind. |
| **High predicted upside + Wide interval** | Influencer Intel p50 high, `p90/p10` very wide (e.g., few posts) | Risk-adjusted scoring (penalize downside using `p10`–`p50` blend, e.g., `score = w * p50 + (1-w) * p10`). Recommend smaller trial spend (1–2 posts). | Explicitly state low certainty and why (e.g., only `N` similar posts in history). |
| **High trust + Low brand fit** | Clean metrics, strong views, poor topic match | Exclude from primary plan; surface only when manager asks *"Why not Creator_XX?"*. | Show exact brand-fit gap and what stronger alternative took the budget. |

### 4.5 Budget Optimizer *(Simple Deterministic Allocator, Day 2)*
- **Deterministic allocation:** Given total budget `B` (default ₹10,00,000), simulated creator rate cards, max-posts-per-creator cap, and risk-adjusted score from the Conflict Resolver:
  - Allocate via a **greedy marginal-value-per-rupee** loop respecting budget `B`, audit caps (e.g., max 1 test post for flagged creators), and a simple diversification cap (e.g., max 35% of budget per creator).
  - Record **next-best excluded creators** and **delta vs. most-followed baseline plan** so trade-offs are always concrete.

---

## 5. Hard Rules & Guardrails

| Rule | Enforcement Mechanism |
|---|---|
| **1. Public data only & cited** | Document exact dataset name, source URL, license, collection window, and row counts in `data/DATA_CARD.md`, `README.md`, and the 5-page PDF report. Do not scrape private accounts or contact creators. |
| **2. Anonymize all creator names** | Build a deterministic ingestion script that replaces raw handles/names/IDs with pseudonyms (`Creator_001`, `Creator_002`, ...) and stores the mapping **outside git** (`.gitignore`'d `data/private_map.json`). Never display, log, commit, or put real creator names in UI, API responses, repo, video, or PDF. Strip `@mentions` from captions shown in UI. |
| **3. Zero LLM-invented numbers** | Every numeric output rendered to the user comes from a typed JSON `PlanPayload` produced by Python/ML. The LLM only receives pre-computed numbers inside structured context and writes narrative using placeholders or strict fact grounding. A **post-generation regex/AST number guard** verifies every number in LLM text exists in `PlanPayload` (with rounding tolerance) — if any ungrounded number appears, fall back to a deterministic template summary. |
| **4. Label simulated figures explicitly** | Simulated creator fees (₹), brand briefs, and campaign budgets carry `is_simulated: true` in API payloads and display a persistent, unmistakable badge (`Simulated fee`, `Simulated campaign brief`) in the UI, charts, report, and demo video. |
| **5. Non-accusatory audit flags** | Prompt templates, rule labels, and UI copy strictly forbid accusing creators of buying bots/fraud. Use phrasing like *"Unusual pattern — check before booking"*. |
| **6. Honest temporal framing** | Set an explicit `as_of_date` (past date treated as "today") for historical replay and plan strictly from posts strictly earlier than `as_of_date`. Disclose any snapshot-only columns (e.g., follower counts captured after publish time). |
| **7. Reproducibility** | Fixed random seeds (`SEED = 42`), pinned `requirements.txt`, one-command pipeline to preprocess -> train -> validate -> start app. |

---

## 6. Exact Validation Checklist (4 Mandatory Checks)

All 4 checks run automatically via `backend/ml/evaluate.py` and write honest metrics + failure slices to `artifacts/validation_report.json` and markdown tables for the PDF report.

- [x] **Check 1 — Test on Later Posts (Temporal Split, Zero Leakage)** *(Day 1 executed: `n=2,972`, `MAE(log)=0.5816`, `Spearman=0.7797`; cold-start & Music/Film/Sports failures logged in `validation_report.json`)*
  - Train on older posts (`timestamp < split_date`), calibrate on optional middle window, test on strictly newer posts (`timestamp >= split_date`).
  - Verify **no future features leak** (all rolling creator stats, topic trends, and anomaly baselines computed strictly from posts `< post_timestamp`).
  - Explicitly document any dataset field recorded *after* posting (e.g., current snapshot `follower_count`, post-hoc total views).
  - Report: `MAE`, `RMSE`, `MAPE` / `sMAPE`, `Spearman rank correlation`, and `R²` (both in log scale and original scale where appropriate).
  - Report **failure analysis**: worst-error creators/topics, cold-start creators (`< 5` prior posts), sudden viral outliers.

- [x] **Check 2 — Compare Against Two Simple Baselines** *(Day 1 executed: beats Baseline A Avg5 on all metrics; Baseline B ran in `offline_fallback_no_api_key` mode — re-run with `GEMINI_API_KEY` when available)*
  - **Baseline A:** Creator's own recent average (same trailing window prior to each test post).
  - **Baseline B:** An LLM prompted to estimate performance using the **exact same pre-post information** (on a fixed, documented stratified subset if API cost/rate limits require, clearly reporting `N` and seed).
  - Report side-by-side table (`MAE`, `RMSE`, `sMAPE`, `Spearman`) + delta vs. both baselines + honest note on where baselines tie or beat our model.

- [x] **Check 3 — Check Confidence (80% Interval Calibration)** *(Day 1 executed: raw `73.96%` → temporal CQR `79.44%`)*
  - Generate `[p10, p90]` prediction intervals on the held-out later posts.
  - Compute **empirical coverage**: fraction of real test post outcomes falling inside `[p10, p90]`. Target: **~80%** (report exact %, plus average interval width / sharpness and pinball loss).
  - Break down coverage by creator history bucket (cold-start vs. established) to show honestly where calibration drifts.
  - If raw LightGBM quantile coverage deviates significantly from 80%, apply **temporal split conformal calibration** and report *before vs. after* honestly.

- [x] **Check 4 — Test the Plan (Budget Backtest)** *(Day 1 executed: ₹10L backtest `+19.97%` views, `-₹9.06` CPM, `-0.43%` eng vs. reach proxy; Day 2 adds max-creator practicality cap + 3-agent ablation)*
  - On the held-out later posts (`>= as_of_date`), run our end-to-end planner for the reference budget (e.g., **₹10,00,000**) using labeled **simulated prices**.
  - Compare **realized outcomes** on those later posts of:
    1. **Our System's Picks** (full 3-agent plan)
    2. **Most-Followed Creators Baseline** (same budget, same assumed prices)
  - Optionally include an ablation (*Influencer Intel only* vs. *full 3 agents*) to prove every agent visibly shapes the plan.
  - Report total realized views/engagement, cost per 1,000 views (simulated ₹ CPM), # creators funded, upside/downside comparison, and exact cases where our plan underperformed.

- [x] **Bonus Sanity Check — Model-to-Plan Coupling Test** *(Day 2 passed: `test_model_to_plan_coupling` in `backend/tests/test_day2.py`)*
  - Automated test confirming that perturbing Influencer Intel predictions changes the optimizer's selected creators / spend allocation.

---

## 7. Tech Stack & Folder Structure

### Chosen Tech Stack (Minimal, 3–4 Day Sprint Friendly)
- **Backend:** Python 3.11+, **FastAPI**, **Pydantic v2**, **Uvicorn**
- **ML & Optimization:** **Pandas**, **NumPy**, **scikit-learn** (TF-IDF + metrics), **LightGBM** (quantile regression `p10/p50/p90`), pure-Python greedy budget allocator
- **LLM Layer:** Provider-agnostic wrapper (`backend/app/services/llm.py`) using Gemini API or OpenAI API — strictly for goal parsing, follow-up edit parsing, and grounded narration, with a **deterministic fallback** so it works even offline or without an API key
- **Frontend:** Lightweight **static HTML + Tailwind CSS + vanilla JS** served directly by FastAPI (zero Node build step, one command to run, clean CSS p10–p90 uncertainty bars, simulated badges, conflict notes, and plain-language follow-up box)
- **Validation & Artifacts:** Printed to stdout **and** saved to `artifacts/validation_report.json` + summary markdown table
- **Storage:** Local CSV/Parquet + JSON (no external DB)

### Folder Structure
```text
/home/munshi/encode/
├── SPEC.md                          # Architecture, rules, 4-day sprint, validation checklist
├── LOG.md                           # Running progress log (updated every major change)
├── README.md                        # Setup, system design, one-command repro steps
├── .env.example                     # API keys (LLM_API_KEY, LLM_PROVIDER)
├── .gitignore                       # Ignores .env, data/private_map.json, raw large files
├── data/
│   ├── DATA_CARD.md                 # Dataset source, license, fields, leakage notes
│   ├── raw/                         # Local raw public dataset (gitignored if large)
│   └── processed/                   # Anonymized posts + simulated ₹ rate cards
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py                  # FastAPI app + serves frontend/ static UI
│   │   ├── schemas.py               # Pydantic schemas (CampaignIntent, PlanPayload, etc.)
│   │   ├── config.py                # Seed, paths, simulated pricing constants, as_of_date
│   │   ├── routes.py                # /api/plan, /api/revise, /api/validation, /api/health
│   │   ├── agents/
│   │   │   ├── trend_scout.py       # Simple topic momentum forecast
│   │   │   ├── influencer_intel.py  # Trained LightGBM p10/p50/p90 inference
│   │   │   └── campaign_auditor.py  # Robust z-score/spike checks + TF-IDF brand fit
│   │   ├── engine/
│   │   │   ├── conflict_resolver.py # Deterministic 3-agent disagreement settlement
│   │   │   └── optimizer.py         # Greedy ₹ budget allocator + runner-ups
│   │   └── services/
│   │       ├── llm.py               # Goal/edit parser + narrator + offline fallback
│   │       └── grounding.py         # Post-LLM numeric allow-list validator
│   ├── ml/
│   │   ├── ingest_anonymize.py      # Load public data + anonymize creator names
│   │   ├── simulate_prices.py       # Reproducible simulated ₹ rate cards
│   │   ├── features.py              # Strictly pre-post causal features
│   │   ├── train.py                 # Train LightGBM p10/p50/p90 (+ conformal offset if needed)
│   │   └── evaluate.py              # Run, print, and save all 4 required validation checks
│   └── tests/
│       ├── test_anonymization.py    # No raw creator handles leak
│       ├── test_grounding.py        # Catches invented LLM numbers
│       ├── test_leakage.py          # Pre-post feature check
│       └── test_coupling.py         # Changing model output changes recommended plan
├── frontend/
│   ├── index.html                   # Single-page AI-native planner UI
│   └── app.js                       # Goal → plan → uncertainty bars → follow-up edits
└── artifacts/
    ├── models/                      # Saved LightGBM models + calibrator
    └── validation_report.json       # Metrics & failure notes from all 4 checks
```

---

## 8. Deliverables & 3–4 Day MVP Sprint Plan

### Final Required Deliverables (EnCode Submission)
1. **GitHub Repository** — Documented code, system design, and reproducible steps.
2. **Live Prototype** — Working web UI from plain-language goal to approved plan (notebook/CLI alone is insufficient).
3. **PDF Report (≤ 5 pages)** — Data, model, all 4 test results (with honest limits), and system design.
4. **Demo Video (2 minutes)** — One continuous story from unclear goal to confident, approved plan.

### 3–4 Day MVP Sprint Schedule (Dec 29, 2026 – Jan 1, 2027)
| Day | Date | Strictly Scoped Goal | Exit Criteria |
|---|---|---|---|
| **Day 1** | Dec 29 | Small, clean, **anonymized** public dataset + `DATA_CARD.md` + simulated ₹ rate cards + temporal train/test split + **trained Influencer Intel LightGBM quantile model** (`p10/p50/p90`) + **all 4 required validation checks** printed & saved. | `artifacts/models/` exists, `validation_report.json` printed & saved (incl. baselines, coverage, budget backtest, honest failures), leakage & anonymization tests pass. |
| **Day 2** | Dec 30 | Simple **Trend Scout** & **Campaign Auditor** modules + deterministic **disagreement-resolution logic** + greedy **budget allocation engine** + FastAPI `/api/plan` & `/api/revise` + LLM wrapper with **no invented numbers** (grounding guard + offline fallback). | API turns a plain-text goal into a complete, grounded plan JSON; follow-up edits recompute plan; coupling & grounding tests pass. |
| **Day 3** | Dec 31 | Simple, clean **web UI** (`frontend/index.html` + `app.js`): plain-text goal input → single unified plan with reasoning, `p10–p90` range bars, simulated badges, conflict/audit notes, trade-offs → plain-language follow-up edits (e.g., *"Cut budget to ₹6,00,000"*, *"Why not Creator_XX?"*) → approve state. | End-to-end usable by a non-technical manager from goal to approved plan in one command. |
| **Day 4** | Jan 1 | Bug fixes, teammate review & feedback pass, clean `README.md` with exact reproduce steps, and **draft metrics/tables** ready for the 5-page PDF report. | Ready for teammate review; PDF report metrics drafted; post-sprint polish backlog logged (final PDF layout + 2-min demo video before Jan 13 deadline). |
