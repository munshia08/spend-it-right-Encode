# Draft Report Outline (≤ 5 Pages) & 2-Minute Demo Script

> **Project:** Spend It Right — EnCode (UDGAM '27 × Live2.ai)  
> **Source of truth:** All numbers below are copied verbatim from [artifacts/validation_report.json](../artifacts/validation_report.json), [artifacts/day2_backtest.json](../artifacts/day2_backtest.json), [artifacts/fee_sensitivity_backtest.json](../artifacts/fee_sensitivity_backtest.json), and verified API runs on **2026-12-29**.  
> **Reminder before finalizing PDF:** Baseline B uses the live Groq/OpenAI-compatible provider when configured; the evaluator caches each post and paces live calls for the free-tier rate limit. Keep all creator IDs strictly anonymized (`Creator_XXX`) and all ₹ fees labeled **SIMULATED**.

---

## Page-by-Page Plan for the 5-Page PDF Report

### Page 1 — Problem, AI-Native Approach & System Design
- **Core question:** Turn 1–2 sentences + budget (e.g., *"We are launching a sunscreen for college students and we have ₹10,00,000"*) into a spending plan a manager can question, change, and approve.
- **Why not a dashboard/chatbot:** No search forms, filter walls, or ungrounded LLM guesses. **LLMs parse and explain; Python + trained ML compute.**
- **Architecture figure:** Embed the Mermaid diagram from `README.md` showing: Plain-language goal → 3 specialist agents (`Trend Scout`, `Influencer Intel`, `Campaign Auditor`) → `Conflict Resolver` → `Greedy Budget Optimizer` → `Strict Numeric Allow-List Guard` → Unified single-page web UI.
- **Hard guardrails box:**
  1. Anonymized creator IDs (`Creator_001`–`Creator_690`); `private_map.json` gitignored.
  2. Zero LLM-invented numbers (regex allow-list strictly checks typed numeric fields; 0.5% tolerance; catches invented figures like `4,79,12,345`, `73.4%`, `9.8x`).
  3. All ₹ creator fees and briefs explicitly labeled `SIMULATED`.
  4. Non-accusatory audit tone (*"worth checking before booking"*).

### Page 2 — Data, Anonymization, Leakage Controls & Simulated Pricing
- **Dataset:** YouTube Trending Video Statistics — India (`INvideos.csv`, CC0 public origin, mirror cited in `data/DATA_CARD.md`).
- **Cleaning & Deduplication:**
  - `37,352` raw rows → parsed `trending_date` strictly with `%y.%d.%m` → kept latest snapshot per `video_id`, dropped removed/errored videos & creators with `< 5` videos.
  - Final processed corpus: **`14,859` unique anonymized posts** across **`690` creators** (`2017-11-07` → `2018-06-13`).
- **Temporal split (zero overlap):**
  - Train (65%): **`9,658` posts** (`2017-11-07 06:01` → `2018-03-17 08:05`)
  - Calibration (15%): **`2,229` posts** (`2018-03-17 08:06` → `2018-04-25 00:41`)
  - Held-out Test (20%): **`2,972` posts** (`2018-04-25 02:38` → `2018-06-13 18:05`)
  - Planning cutoff (`as_of_date`): **`2018-04-25`**
- **Causal feature contract (verified by `test_leakage.py`):**
  - Strictly prior creator stats (rolling mean/median/std/last-1/trend/engagement/cadence), prior 30d/90d category momentum, and publish-time metadata only (no `trending_date`, `dislikes`, same-post `likes`/`comment_count`, or `hours_to_snapshot`).
  - Timestamp-buffered updates prevent even simultaneous posts from seeing each other.
- **Simulated ₹ Rate Cards (`is_simulated = True`):**
  - Derived strictly from pre-test (`< 2018-04-25`) median views + tiered CPM (`₹125–₹210`) + seeded jitter (`±25%`), clamped to **`₹15,000–₹3,50,000`** (median **`₹30,000`**).
- **Honest post-hoc & data disclosures:**
  - *Trending survivorship bias:* Only videos that reached YouTube India Trending are included.
  - *Variable snapshot horizon:* Median `hours_to_snapshot = 59.3 h` (not a fixed `t + 7d` window).
  - *Missing subscriber counts:* `INvideos.csv` has no follower/subscriber column; Check 4 transparently uses **pre-test median views** as a reach proxy.

### Page 3 — The 3 Agents, Disagreement Settlement & Budget Engine
- **Trend Scout:** Leak-free 30d vs prior 60d empirical-Bayes smoothed median-view growth % + 12-week OLS weekly slope → `rising` / `stable` / `cooling`.
- **Influencer Intel (Trained ML):** LightGBM quantile regression (`alpha = 0.10, 0.50, 0.90`) on `log1p(views)` + **Temporal Split Conformalized Quantile Regression (CQR)** offset **`+0.0948` log**. Top 5 `p50` features: `prior_log_views_std_5`, `days_since_last_post`, `title_len`, `prior_log_views_last1`, `cat_prior_log_views_mean_30d`.
- **Campaign Auditor (Non-accusatory):** Robust view spike ratio, MAD z-score engagement outlier, comment-to-like imbalance, thin `< 5` post history, disabled comments + `TfidfVectorizer` cosine brand-fit score.
- **Conflict Resolver Table:**

| Conflict Type | Rule Applied | Example Outcome |
|---|---|---|
| Rising trend + Audit flag | Hold on `watchlist` (or 1-post trial if manager overrides) | Prevents blind spend on hot-but-unverified creator |
| High upside + Wide `[p10, p90]` (`≥ 8.0x`) or `< 5` posts | Risk-blend `0.50·p50 + 0.50·p10`, cap at 1 trial post | Limits downside exposure automatically |
| Strong creator + Cooling trend | `0.85×` score damping | Keeps only if still cost-efficient |
| Low brand fit / Avoid keyword | Excluded from primary pool | Shown when manager asks *"Why not Creator_XX?"* |

- **Optimizer (post-Day 4 polish):** Greedy marginal-value-per-₹ with `max_creators = 8`, per-budget total-post cap (`round(budget / 75,000)` → `13` posts at ₹10L, `8` posts at ₹6L), `max_posts = 2` per aligned creator, diminishing returns (`1.0× / 0.88× / 0.78×`), repeat-post efficiency floor (`65%`), and micro-filler floor (`50,000` p50 views).
- **Model-to-plan coupling proof:** `test_model_to_plan_coupling` perturbs top creator prediction by `0.05×` → spend drops & allocation changes immediately.

### Page 4 — Validation Results (All 4 Required Checks — Reported Honestly)

#### Check 1 & Check 2 — Temporal Split & Two Baselines
| Model / Baseline | Eval Slice | MAE (log) ↓ | RMSE (log) ↓ | sMAPE ↓ | Spearman r ↑ |
|---|---|---:|---:|---:|---:|
| **Influencer Intel (LightGBM p50)** | Full test (`n = 2,972`) | **0.5816** | **0.7942** | **52.25%** | **0.7797** |
| **Baseline A: Creator last-5 avg** | Full test (`n = 2,972`) | 0.5998 | 0.8340 | 53.21% | 0.7606 |
| *Delta (Model − Baseline A)* | Full test | **-0.0182** | **-0.0398** | **-0.96 pp** | **+0.0191** |
| **Influencer Intel (LightGBM p50)** | LLM sample (`n = 40`) | **0.6000** | — | **55.67%** | **0.7951** |
| **Baseline B: Mixed live/fallback*** | LLM sample (`n = 40`) | 0.6584 | — | 58.94% | 0.7243 |

*\*Note: The live Groq run completed with 2 live estimates and 38 deterministic fallback estimates due provider/rate-limit response limits. `artifacts/baseline_b_cache.json` preserves per-post results for re-runs.*

#### Check 3 — 80% Confidence Interval Calibration
| Method | Empirical Coverage (Target 80%) | Median `p90 / p10` Width | Pinball `p10` / `p50` / `p90` |
|---|---:|---:|---|
| Raw LightGBM `[p10, p90]` | 73.96% | 4.82× | 0.1302 / 0.2908 / 0.1385 |
| **Temporal CQR `[p10, p90]`** *(offset `+0.0948`)* | **79.44%** | 5.83× | **0.1277 / 0.2908 / 0.1382** |

**Coverage & error by creator history bucket (CQR):**
| History Bucket | Posts (`n`) | MAE (log) | sMAPE | Raw Cov | CQR Cov |
|---|---:|---:|---:|---:|---:|
| `0_cold_start` (0 prior posts) | 17 | **1.3345** | **102.28%** | 58.82% | **64.71%** |
| `1_to_4_prior` | 228 | 0.7435 | 66.16% | 73.68% | 77.19% |
| `5_to_14_prior` | 666 | 0.6835 | 60.51% | 74.62% | 78.98% |
| `15_plus_prior` | 2,061 | **0.5246** | **47.63%** | 73.90% | **79.96%** |

#### Check 4 — ₹10,00,000 Budget Backtest *(SIMULATED ₹ fees · Reach Proxy Baseline)*
| Scenario | Strategy | Creators (Posts) | Sim Spend | Realized Views | Realized Eng | Sim CPM |
|---|---|---|---:|---:|---:|---:|
| **Day 1 Uncapped** *(1 post/creator, 25% cap)* | Influencer Intel | 47 (47) | ₹9,90,000 | **2,31,51,396** *(+19.97%)* | 3,90,483 *(-0.43%)* | **₹42.76** |
| **Day 1 Uncapped** | Top-followed proxy | 5 (5) | ₹10,00,000 | 1,92,98,146 | 3,92,170 | ₹51.82 |
| **Day 2 Capped** *(`max_creators=8`, post cap)* | 3-Agent Optimizer | 8 (11 booked / 9 realized) | ₹8,50,000 | 2,21,16,237 *(-38.18%)* | 6,21,094 | ₹38.43 |
| **Day 2 Capped** | Top-followed proxy | 3 (3) | ₹10,00,000 | **3,57,76,316** | **7,55,289** | **₹27.95** |

#### Fee-sensitivity table
| Mega-creator fee scenario | Capped 3-agent realized views | Top-followed proxy realized views | 3-agent minus proxy |
|---|---:|---:|---:|
| ₹3,50,000 ceiling | 2,21,16,237 | 3,57,76,316 | -1,36,60,079 |
| ₹7,00,000 ceiling | 2,21,16,237 | 3,57,76,316 | -1,36,60,079 |
| Uncapped CPM-proportional (₹50 CPM) | 2,21,16,237 | 1,62,26,909 | +58,89,328 |

### Page 5 — Honest Failures, Limits & Product Walkthrough
- **Where the model fails honestly:**
  1. **Cold-start creators (`0` prior posts, `n = 17`):** `MAE(log) = 1.3345`, CQR coverage only `64.7%` (vs `80.0%` for `15+` prior posts).
  2. **Hit-driven categories:** Worst MAE(log) — **Music (`1.0029`, `n=247`)**, **Film & Animation (`0.7703`, `n=77`)**, **Sports (`0.7246`, `n=45`)**.
  3. **Extreme viral outliers:** Worst single miss was `Post_14589` (`Creator_201`, Entertainment, 19 prior posts) — actual **`75,94,291`** vs predicted **`1,38,422`** (`abs_err_log = 4.005`).
  4. **Why Day 2 capped backtest trailed the 3 mega-creator proxy (`-38.18%` views):** Our `₹3,50,000` simulated fee ceiling made ~12M-view channels artificially cheap (`~₹28 CPM` vs `₹125–₹155` for mid/micro tiers), and 2 booked posts fell on a creator who did not upload during the test window (vs `17` matched posts before capping). **Notice Day 4's value floor cut 9 low-impact posts and improved the 3-agent CPM from `₹41.98` to `₹38.43` while saving `₹1,50,000`.**
- **Interactive Co-Pilot Revision Demo Numbers (Sunscreen Brief):**
  - Initial `₹10,00,000` brief → **`₹9,15,000` spent (`91.5%`)**, **8 creators (8 posts)**, expected **`1,89,38,170` views** (`80%` range `34,15,075–3,09,22,152`), sim CPM **`₹48.32`**.
  - *"Cut the budget to ₹6,00,000"* → **`₹5,80,000` spent (`96.7%`)**, **8 creators (8 posts)**, expected **`1,00,02,164` views** (`80%` range `27,42,344–1,47,71,893`), sim CPM **`₹57.99`** (cleanly dropped `Creator_396`, kept anchor `Creator_411`, added `Creator_217`).
- **What we would build next (Post-MVP):** True subscriber & fixed-horizon (`t + 7d`) data collection, live market rate-card calibration (no ₹3.5L ceiling), activity/upload-probability feature in the optimizer, self-hosted CSS for offline demos, and full live Gemini Baseline B run.

---

## 2-Minute Demo Video Script (One Continuous Manager Story)

> **Tone:** Calm, practical, honest. Screen-record `http://127.0.0.1:8000` at 1080p. Point out `SIMULATED ₹ FEES` naturally once.

- **[0:00–0:20] The Goal (No forms, no filters)**
  - Show the clean landing screen.
  - *"Instead of filtering spreadsheets of creators, a brand manager starts with one sentence."*
  - Click the chip: **"We are launching a sunscreen for college students and we have ₹10,00,000."**
- **[0:20–0:50] One Unified Plan + Uncertainty**
  - Plan renders: `₹9,15,000` spent across 8 anonymized creators (8 posts), expected **`1.89 Cr` views** (`80%` range `34.1L–3.09 Cr`).
  - Point to the **`Deterministic mode`** / **`SIMULATED ₹ FEES`** badges: *"Every number comes from our trained LightGBM quantile model and optimizer — never invented by an LLM. Fees are clearly simulated."*
  - Scroll over 2 creator cards showing **`p10–p50–p90` range bars**, `↑ rising` / `↓ cooling` Trend Scout pills, and conflict resolution labels (`Strong creator · cooling trend`).
- **[0:50–1:15] Settling Disagreements (The 3 Agents)**
  - Scroll to **Trade-offs, disagreements & what could prove this wrong**.
  - Point to the **`5` watchlist holds**: *"375 disagreements were settled deterministically — e.g., when a creator is riding a rising topic but Campaign Auditor spots something worth checking before booking, we hold spend instead of accusing or auto-booking."*
  - Briefly highlight *"What was given up"* and *"What could prove this wrong"*.
- **[1:15–1:40] Pushback & Revision**
  - Click **"Why not Creator_012?"** → show instant grounded Q&A card with exact fee, forecast range, brand fit, and audit status.
  - Click **"Cut the budget to ₹6,00,000"** → show **`Revised budget: ₹6,00,000`** pill next to the title, clean delta pills (`-₹3,35,000`, `-89,36,006 views`, `Removed: Creator_396`, `Added: Creator_217`), still **8 focused posts (`96.7%` utilized)** — no low-impact flooding.
- **[1:40–2:00] Honest Checks & Approval**
  - Open **Model checks** modal briefly: *"We beat the creator's last-5 average, calibrated our 80% interval to 79.4%, and report honestly where cold-start, Music, and our capped ₹3.5L-fee backtest fall short."*
  - Close modal → click **Approve plan** → end cleanly on the locked confirmation banner.
