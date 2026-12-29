# Spend It Right — AI-Native Creator Campaign Co-Pilot

> **EnCode (UDGAM '27 × Live2.ai)**  
> Turn a plain-language campaign goal and budget (e.g., *"We are launching a sunscreen for college students and we have ₹10,00,000"*) into a grounded, explainable, and revisable creator spending plan — backed by a trained LightGBM quantile model and three specialist agents.

---

## Key Guardrails & Disclosures
- **Anonymized public creators only:** Built from public **YouTube Trending Video Statistics — India (`INvideos.csv`)** (CC0 public origin, GitHub mirror cited in [data/DATA_CARD.md](data/DATA_CARD.md)). All raw channel names are replaced deterministically with `Creator_001`–`Creator_690` and `@mentions`/URLs are scrubbed. The private reverse map (`data/private_map.json`) is **gitignored** and never committed or displayed.
- **Simulated ₹ fees & briefs:** All creator rate cards (`rate_cards_simulated.csv`), campaign briefs, and budgets are **simulated** and explicitly labeled **`SIMULATED ₹ FEES`** in the API, UI, and report. Real posts and real view/engagement outcomes power the model and backtests.
- **Zero LLM-invented numbers:** Python + ML models compute every number. Gemini (`google-genai`) only parses goals/pushback and drafts explanations, guarded by a strict numeric allow-list validator (`backend/app/services/grounding.py`). Whenever `GEMINI_API_KEY` is unset (or if any ungrounded number appears), the app cleanly uses **Deterministic mode**.
- **Non-accusatory audit tone:** Campaign Auditor flags are phrased neutrally as *"worth checking before booking"*, never as fraud or bot accusations.
- **Honest temporal framing:** All planning uses a past cutoff (`as_of_date = 2018-04-25`) with strictly prior posts (`publish_time < as_of_date`). Snapshot-horizon caveats and missing true subscriber counts are disclosed explicitly in [data/DATA_CARD.md](data/DATA_CARD.md).

---

## Architecture

```mermaid
flowchart LR
    U["Brand Manager\n(Plain-language goal\n+ pushback)"] --> API["FastAPI Backend\n/api/plan · /api/revise"]
    API --> LLM["Gemini Wrapper\n(or Deterministic mode)"]
    LLM --> ORCH["Campaign Orchestrator\n(Python)"]

    subgraph Agents["3 Specialist Agents (Backend Only)"]
        TS["Trend Scout\n30d vs 60d momentum\n+ weekly OLS slope"]
        II["Influencer Intel\nLightGBM quantile\np10 / p50 / p90 + CQR"]
        CA["Campaign Auditor\nRobust anomaly checks\n+ TF-IDF brand fit"]
    end

    ORCH --> TS
    ORCH --> II
    ORCH --> CA
    TS --> RES["Conflict Resolver &\nGreedy Budget Optimizer"]
    II --> RES
    CA --> RES
    RES --> GUARD["Numeric Allow-List\nGrounding Guard"]
    GUARD --> UI["Static Web Co-Pilot UI\n(HTML + Tailwind CDN + JS)"]
```

---

## Quickstart — Launch the Web Co-Pilot

```bash
# 1. Create venv & install dependencies (Python 3.11+)
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt

# 2. Optional: enable live Gemini API (otherwise runs in Deterministic mode)
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your_key>

# 3. Launch FastAPI + static Web UI
.venv/bin/uvicorn backend.app.main:app --reload --port 8000
```

Open **http://127.0.0.1:8000** in your browser.  
Click **Model checks** in the top bar to inspect all 4 required validation checks live from `artifacts/validation_report.json`.
The UI also asks for one clarification only when the brief lacks product/category, audience, or objective. Specific briefs jump directly to a plan.

---

## Reproduce From Scratch (Days 1–3)

> Note: `data/raw/` is gitignored. Place the public `INvideos.csv` mirror at `data/raw/INvideos.csv`:
> ```bash
> mkdir -p data/raw
> curl -L -o data/raw/INvideos.csv \
>   "https://raw.githubusercontent.com/MayurDeshmukh10/youtube_analysis/master/INvideos.csv"
> ```

```bash
# 1. Ingest, deduplicate (%y.%d.%m), and anonymize all creators
.venv/bin/python backend/ml/ingest_anonymize.py

# 2. Generate reproducible simulated ₹ rate cards (strictly pre-test)
.venv/bin/python backend/ml/simulate_prices.py

# 3. Train Influencer Intel LightGBM quantile models (p10/p50/p90) + Temporal Split CQR
.venv/bin/python backend/ml/train.py

# 4. Run all 4 required validation checks & save artifacts/validation_report.json
#    (Set GEMINI_API_KEY in .env first to run live Gemini Baseline B!)
.venv/bin/python backend/ml/evaluate.py

# 5. Run Day 2 capped 3-agent optimizer backtest (max_creators=8)
.venv/bin/python backend/ml/backtest_day2.py

# 6. Run fee-sensitivity backtest (₹350k, ₹700k, uncapped proportional)
.venv/bin/python backend/ml/fee_sensitivity.py

# 7. Run automated verification suite (anonymization, leakage, coupling, grounding, clarifier, memo, API)
.venv/bin/pytest -v backend/tests/
```

---

## API Endpoints
| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Status, `as_of_date`, creator count, and active LLM mode |
| `GET` | `/api/validation` | Full Day 1 4-check report + Day 2 capped optimizer backtest |
| `POST` | `/api/plan` | Plain-language goal (`{"goal": "..."}`) → unified grounded `PlanPayload` |
| `POST` | `/api/revise` | Plain-language follow-up (`"Cut the budget to ₹6,00,000"`, `"Why not Creator_012?"`) |
| `GET` | `/` | Manager-facing static co-pilot web UI |

---

## Validation Snapshot (Held-Out Later Posts, `n = 2,972`)
- **Check 1 (Temporal split, `2018-04-25 → 2018-06-13`):** `MAE(log) = 0.5816`, `RMSE(log) = 0.7942`, `sMAPE = 52.25%`, `Spearman r = 0.7797`.
- **Check 2 (Baselines):** Beats creator's last-5 average on every metric (`MAE(log) 0.5816` vs `0.5998`, `Spearman 0.7797` vs `0.7606`). Baseline B (`n = 40`) is live Groq/OpenAI-compatible when the provider responds; the latest run mixed 2 live estimates with 38 deterministic fallbacks and is saved honestly in `validation_report.json`.
- **Check 3 (80% interval calibration):** Raw LightGBM `73.96%` → **Temporal CQR `79.44%`** (`15+` prior posts hit `80.0%`; cold-start `0` posts lags at `64.7%`).
- **Check 4 (₹10,00,000 backtest, SIMULATED fees, reach proxy):**
  - *Day 1 uncapped (1 post/creator):* Model `+19.97%` views (`2,31,51,396` vs `1,92,98,146`), CPM `₹42.76` vs `₹51.82`.
  - *Day 2 capped (`max_creators = 8`, `11` posts, `₹8,50,000` spent):* `2,21,16,237` views (`CPM ₹38.43`) vs 3 mega-creator reach proxy (`3,57,76,316` views, `CPM ₹27.95`) — honest note: `₹3,50,000` mega-fee ceiling + 1 inactive creator caused the gap.
- **Fee sensitivity:** A separate three-row backtest compares the capped 3-agent plan with the top-followed proxy at ₹3,50,000, ₹7,00,000, and uncapped CPM-proportional pricing.
- **Clarifier & memo:** The API asks one short clarification for genuinely incomplete briefs, while specific briefs run directly. Approved plans can export an exact Markdown decision memo.

Full draft tables and 2-minute demo script are in [report/DRAFT_OUTLINE.md](report/DRAFT_OUTLINE.md). Project history is tracked in [LOG.md](LOG.md).

---

## Project Layout
```text
├── SPEC.md                 # Architecture, rules, validation checklist
├── LOG.md                  # Running progress log (Days 1–4)
├── data/
│   ├── DATA_CARD.md        # Source, anonymization, leakage & snapshot notes
│   └── processed/          # Anonymized posts & simulated ₹ rate cards
├── backend/
│   ├── requirements.txt
│   ├── app/                # FastAPI, schemas, 3 agents, resolver, optimizer, grounding, Groq/Gemini
│   ├── ml/                 # ingest_anonymize, simulate_prices, features, train, evaluate, backtest_day2
│   └── tests/              # 9 pytest checks (0 warnings)
├── frontend/               # Zero-build static co-pilot UI (index.html + app.js)
├── artifacts/              # Saved LightGBM models, validation_report.json, day2_backtest.json
└── report/DRAFT_OUTLINE.md # Exact numbers & 2-min demo script for final PDF & video
```
