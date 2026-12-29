/* Spend It Right — Static Manager-Facing Co-Pilot UI
 * Served directly by FastAPI at `/`. Zero build step, zero invented numbers.
 */

(() => {
  const state = {
    currentPlan: null,
    initialBudgetINR: null,
    approved: false,
    approvedAt: null,
    llmMode: 'offline_fallback_no_api_key',
    validationCache: null,
  };

  // DOM refs
  const els = {
    homeBtn: document.getElementById('home-btn'),
    asOfPill: document.getElementById('as-of-pill'),
    errorBanner: document.getElementById('error-banner'),
    goalView: document.getElementById('goal-view'),
    goalForm: document.getElementById('goal-form'),
    goalInput: document.getElementById('goal-input'),
    goalSubmitBtn: document.getElementById('goal-submit-btn'),
    loadingView: document.getElementById('loading-view'),
    loadingText: document.getElementById('loading-text'),
    planView: document.getElementById('plan-view'),
    editGoalBtn: document.getElementById('edit-goal-btn'),
    briefHeading: document.getElementById('brief-heading'),
    revisedBudgetPill: document.getElementById('revised-budget-pill'),
    briefMeta: document.getElementById('brief-meta'),
    approveBtn: document.getElementById('approve-btn'),
    approvedBanner: document.getElementById('approved-banner'),
    approvedDetail: document.getElementById('approved-detail'),
    unlockBtn: document.getElementById('unlock-btn'),
    exportMemoBtn: document.getElementById('export-memo-btn'),
    clarifierCard: document.getElementById('clarifier-card'),
    clarifierQuestion: document.getElementById('clarifier-question'),
    clarifierOptions: document.getElementById('clarifier-options'),
    groundingBadge: document.getElementById('grounding-badge'),
    executiveSummary: document.getElementById('executive-summary'),
    summaryStrip: document.getElementById('summary-strip'),
    pushbackCard: document.getElementById('pushback-card'),
    reviseForm: document.getElementById('revise-form'),
    reviseInput: document.getElementById('revise-input'),
    reviseBtn: document.getElementById('revise-btn'),
    revisionCallout: document.getElementById('revision-callout'),
    creatorCountNote: document.getElementById('creator-count-note'),
    allocationsList: document.getElementById('allocations-list'),
    tradeoffsSubtitle: document.getElementById('tradeoffs-subtitle'),
    tradeoffsBody: document.getElementById('tradeoffs-body'),
    openValidationBtn: document.getElementById('open-validation-btn'),
    closeValidationBtn: document.getElementById('close-validation-btn'),
    validationModal: document.getElementById('validation-modal'),
    validationContent: document.getElementById('validation-content'),
  };

  // Safe HTML escaping
  function esc(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function fmtINR(num) {
    const n = Math.round(Number(num) || 0);
    return '₹' + n.toLocaleString('en-IN');
  }

  function fmtNum(num) {
    const n = Math.round(Number(num) || 0);
    return n.toLocaleString('en-IN');
  }

  function fmtCompactViews(num) {
    const n = Number(num) || 0;
    if (n >= 10_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
    if (n >= 1_000) return `${(n / 1_000).toFixed(0)}k`;
    return String(Math.round(n));
  }

  function showError(msg) {
    els.errorBanner.textContent = msg;
    els.errorBanner.classList.remove('hidden');
  }

  function clearError() {
    els.errorBanner.classList.add('hidden');
    els.errorBanner.textContent = '';
  }

  function setView(view) {
    els.goalView.classList.toggle('hidden', view !== 'goal');
    els.loadingView.classList.toggle('hidden', view !== 'loading');
    els.planView.classList.toggle('hidden', view !== 'plan');
  }

  function groundingLabel(status, llmMode) {
    if (status === 'grounded_llm') return { text: 'Live Gemini · grounded', cls: 'border-emerald-200 bg-emerald-50 text-emerald-800' };
    if (status === 'fallback_ungrounded_number_blocked') return { text: 'Guard blocked invented number', cls: 'border-amber-300 bg-amber-50 text-amber-900' };
    const modeTag = llmMode === 'gemini_live' ? 'Live Gemini · template fallback' : 'Deterministic mode';
    return { text: modeTag, cls: 'border-teal-200 bg-teal-50 text-teal-800' };
  }

  const CONFLICT_LABELS = {
    aligned: '3 agents aligned',
    strong_creator_cooling_trend: 'Strong creator · cooling trend',
    rising_trend_plus_audit_flag: 'Rising trend · check needed',
    high_upside_wide_interval: 'High upside · wide range',
    audit_flag_check: 'Audit check needed',
    low_brand_fit: 'Low brand fit',
    avoid_keyword_excluded: 'Excluded by brief',
    manually_excluded: 'Dropped by manager',
    manually_forced: 'Manager override',
  };

  const ACTION_LABELS = {
    update_budget: 'Budget updated',
    explain_creator: 'Creator check',
    exclude_creator: 'Creator dropped',
    include_creator: 'Creator added',
    allow_flagged: 'Trial override enabled',
    strict_audit: 'Clean audit only',
    refocus_topics: 'Topic focus updated',
    update_max_creators: 'Creator cap updated',
    update_objective: 'Objective updated',
    refine_keywords: 'Keywords updated',
    no_change: 'No change needed',
  };

  function prettyConflict(key) {
    return CONFLICT_LABELS[key] || String(key || '').replaceAll('_', ' ');
  }

  function prettyAction(key) {
    return ACTION_LABELS[key] || String(key || '').replaceAll('_', ' ');
  }

  function trendBadge(status, growthPct) {
    const sign = growthPct >= 0 ? '+' : '';
    if (status === 'rising') {
      return `<span class="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-800">↑ rising (${sign}${Number(growthPct).toFixed(1)}%)</span>`;
    }
    if (status === 'cooling') {
      return `<span class="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-800">↓ cooling (${sign}${Number(growthPct).toFixed(1)}%)</span>`;
    }
    return `<span class="inline-flex items-center gap-1 rounded-full bg-stone-100 px-2 py-0.5 text-[11px] font-medium text-stone-700">→ stable (${sign}${Number(growthPct).toFixed(1)}%)</span>`;
  }

  function confidenceBadge(label) {
    if (label === 'high') return `<span class="rounded-full bg-stone-100 px-2 py-0.5 text-[10px] font-medium text-stone-700">High confidence</span>`;
    if (label === 'moderate') return `<span class="rounded-full bg-stone-100 px-2 py-0.5 text-[10px] font-medium text-stone-600">Moderate confidence</span>`;
    return `<span class="rounded-full bg-amber-50 px-2 py-0.5 text-[10px] font-medium text-amber-800">Low confidence (wide range)</span>`;
  }

  function verdictVerdictBlock(a) {
    if (a.trust_status !== 'check_required'
      && a.conflict_type !== 'high_upside_wide_interval'
      && a.conflict_type !== 'manually_forced') return '';

    const trendLine = a.trend_status === 'rising'
      ? `rising ${a.trend_growth_pct >= 0 ? '+' : ''}${a.trend_growth_pct.toFixed(1)}%`
      : `${a.trend_status} ${a.trend_growth_pct >= 0 ? '+' : ''}${a.trend_growth_pct.toFixed(1)}%`;
    const intelLine = `${fmtNum(a.expected_p50_views)} p50 views · ${a.interval_width_ratio.toFixed(1)}x range`;
    const auditLine = a.trust_status === 'check_required'
      ? 'Audit check: worth checking before booking'
      : 'Audit: no check required';
    return `
      <div class="mt-3 rounded-xl border border-amber-200 bg-amber-50/55 px-3.5 py-2.5 text-xs">
        <div class="font-semibold text-amber-950">Agent Verdict</div>
        <div class="mt-1 text-stone-700">Trend Scout: ${esc(trendLine)}</div>
        <div class="text-stone-700">Influencer Intel: ${esc(intelLine)}</div>
        <div class="text-stone-700">Campaign Auditor: ${esc(auditLine)}</div>
        <div class="mt-1.5 border-t border-amber-200 pt-1.5 font-medium text-amber-950">
          Settled rule: ${esc(a.resolution_note)}
        </div>
      </div>
    `;
  }

  function setLockedUI(isApproved) {
    state.approved = isApproved;
    els.approvedBanner.classList.toggle('hidden', !isApproved);
    els.approveBtn.classList.toggle('hidden', isApproved);
    els.reviseInput.disabled = isApproved;
    els.reviseBtn.disabled = isApproved;
    document.querySelectorAll('.revise-chip, .action-inline-btn').forEach((btn) => {
      btn.disabled = isApproved;
      btn.classList.toggle('opacity-50', isApproved);
      btn.classList.toggle('pointer-events-none', isApproved);
    });
    if (isApproved && state.currentPlan) {
      const t = state.currentPlan.totals;
      const ts = state.approvedAt || new Date().toLocaleString('en-IN');
      els.approvedDetail.textContent =
        `${t.creators_selected} creators (${t.total_posts_booked} posts) · ${fmtINR(t.total_spend_inr_simulated)} simulated spend · expected ${fmtNum(t.expected_p50_views)} views (80% range ${fmtNum(t.expected_p10_views)}–${fmtNum(t.expected_p90_views)}) · approved at ${ts}.`;
    }
  }

  function renderPlan(plan) {
    state.currentPlan = plan;
    const t = plan.totals;

    // Brief heading + revised budget pill
    els.briefHeading.textContent = plan.intent.raw_goal;
    if (state.initialBudgetINR && plan.intent.budget_inr !== state.initialBudgetINR) {
      els.revisedBudgetPill.textContent = `Revised budget: ${fmtINR(plan.intent.budget_inr)}`;
      els.revisedBudgetPill.classList.remove('hidden');
    } else {
      els.revisedBudgetPill.classList.add('hidden');
      els.revisedBudgetPill.textContent = '';
    }
    const cats = (plan.intent.target_categories || []).join(', ') || 'All categories';
    els.briefMeta.textContent =
      `Parsed brief (simulated): ${plan.intent.product} · Audience: ${plan.intent.audience} · Objective: ${plan.intent.primary_objective} · Focus: ${cats} · Max creators: ${plan.intent.max_creators} · Cutoff: ${plan.as_of_date}`;

    // Grounding badge
    const g = groundingLabel(plan.grounding_status, plan.llm_mode);
    els.groundingBadge.textContent = g.text;
    els.groundingBadge.className = `rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${g.cls}`;

    // Executive summary
    els.executiveSummary.textContent = plan.executive_summary;

    // Summary KPI strip
    els.summaryStrip.innerHTML = `
      <div>
        <div class="text-[11px] font-medium text-muted">Total spend (simulated)</div>
        <div class="tabular-nums mt-0.5 text-lg font-semibold text-ink">${fmtINR(t.total_spend_inr_simulated)}</div>
        <div class="tabular-nums text-[11px] text-muted">${t.utilization_pct.toFixed(1)}% of ${fmtINR(t.budget_inr_simulated)} · ${fmtINR(t.unspent_inr_simulated)} left</div>
      </div>
      <div>
        <div class="text-[11px] font-medium text-muted">Expected views (p50)</div>
        <div class="tabular-nums mt-0.5 text-lg font-semibold text-ink">${fmtNum(t.expected_p50_views)}</div>
        <div class="tabular-nums text-[11px] text-muted">80% range: ${fmtNum(t.expected_p10_views)}–${fmtNum(t.expected_p90_views)}</div>
      </div>
      <div>
        <div class="text-[11px] font-medium text-muted">Creators &amp; posts</div>
        <div class="tabular-nums mt-0.5 text-lg font-semibold text-ink">${t.creators_selected} creators</div>
        <div class="tabular-nums text-[11px] text-muted">${t.total_posts_booked} post(s) · cap ${plan.intent.max_creators}</div>
      </div>
      <div>
        <div class="text-[11px] font-medium text-muted">Simulated CPM</div>
        <div class="tabular-nums mt-0.5 text-lg font-semibold text-ink">₹${Number(t.expected_cpm_inr_simulated).toFixed(2)}</div>
        <div class="text-[11px] text-muted">per 1,000 p50 views</div>
      </div>
    `;

    // Creator Cards
    const allocs = plan.allocations || [];
    els.creatorCountNote.textContent = `${allocs.length} booked · anonymized IDs`;
    const maxP90 = Math.max(1, ...allocs.map((a) => Number(a.expected_p90_views) || 1));

    els.allocationsList.innerHTML = allocs.map((a) => {
      const p10Pct = Math.max(0, Math.min(100, (a.expected_p10_views / maxP90) * 100));
      const p50Pct = Math.max(0, Math.min(100, (a.expected_p50_views / maxP90) * 100));
      const p90Pct = Math.max(p10Pct + 2, Math.min(100, (a.expected_p90_views / maxP90) * 100));
      const widthPct = Math.max(2, p90Pct - p10Pct);

      const auditBlock = a.audit_flags && a.audit_flags.length > 0
        ? `<div class="mt-3 rounded-xl border border-amber-200 bg-amber-50/75 px-3.5 py-2.5 text-xs text-amber-900">
             <span class="font-semibold">Worth checking before booking:</span>
             ${a.audit_flags.map((f) => `<span class="block mt-0.5">• ${esc(f)}</span>`).join('')}
           </div>`
        : '';

      const conflictNote = a.conflict_type !== 'aligned'
        ? `<span class="rounded-full border border-stone-200 bg-stone-50 px-2 py-0.5 text-[10px] font-medium text-stone-700">${esc(prettyConflict(a.conflict_type))}</span>`
        : `<span class="rounded-full border border-emerald-200 bg-emerald-50/60 px-2 py-0.5 text-[10px] font-medium text-emerald-800">3 agents aligned</span>`;

      const vsSign = a.vs_usual_pct >= 0 ? '+' : '';

      return `
        <article class="rounded-2xl border border-line bg-white p-5 shadow-sm transition hover:border-stone-300">
          <div class="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div class="flex flex-wrap items-center gap-2">
                <h4 class="text-[15px] font-semibold text-ink">${esc(a.creator_id)}</h4>
                <span class="text-xs text-muted">${esc(a.primary_category)} · ${esc(a.tier_simulated)} (sim)</span>
                ${trendBadge(a.trend_status, a.trend_growth_pct)}
                ${conflictNote}
              </div>
              <p class="mt-1.5 text-[13px] leading-relaxed text-stone-700">${esc(a.why_picked)}</p>
            </div>
            <div class="shrink-0 text-right">
              <div class="tabular-nums text-base font-semibold text-ink">${fmtINR(a.total_spend_inr_simulated)}</div>
              <div class="tabular-nums text-[11px] text-muted">${a.posts_booked} post(s) · ${a.budget_share_pct.toFixed(1)}% · sim fee</div>
            </div>
          </div>

          <!-- p10 - p50 - p90 Uncertainty Range Bar -->
          <div class="mt-4">
            <div class="mb-1 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span class="text-muted">80% forecast range: <span class="tabular-nums font-medium text-ink">${fmtNum(a.expected_p10_views)}</span> → <span class="tabular-nums font-semibold text-tealbrand">${fmtNum(a.expected_p50_views)} p50</span> → <span class="tabular-nums font-medium text-ink">${fmtNum(a.expected_p90_views)}</span> <span class="text-muted">(${vsSign}${a.vs_usual_pct.toFixed(1)}% vs usual)</span></span>
              ${confidenceBadge(a.confidence_label)}
            </div>
            <div class="relative h-2.5 w-full rounded-full bg-stone-100">
              <div
                class="absolute top-0 h-2.5 rounded-full bg-tealbrand/25 border border-tealbrand/40"
                style="left: ${p10Pct.toFixed(2)}%; width: ${widthPct.toFixed(2)}%;"
                title="80% prediction interval: ${fmtNum(a.expected_p10_views)} to ${fmtNum(a.expected_p90_views)} views"
              ></div>
              <div
                class="absolute -top-0.5 h-3.5 w-1 -translate-x-1/2 rounded-full bg-tealbrand"
                style="left: ${p50Pct.toFixed(2)}%;"
                title="Expected p50: ${fmtNum(a.expected_p50_views)} views"
              ></div>
            </div>
          </div>

          ${auditBlock}
          ${verdictVerdictBlock(a)}

          <div class="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-stone-100 pt-2.5 text-[11px]">
            <details class="text-muted">
              <summary class="cursor-pointer font-medium text-stone-600 hover:text-ink">Model drivers &amp; conflict note</summary>
              <div class="mt-2 space-y-1 pl-2 text-xs text-stone-600">
                <p><span class="font-medium text-ink">Resolution:</span> ${esc(a.resolution_note)}</p>
                <p><span class="font-medium text-ink">Brand fit:</span> ${a.brand_fit_score.toFixed(2)} · <span class="font-medium text-ink">Interval width:</span> ${a.interval_width_ratio.toFixed(1)}x (p90/p10)</p>
                <ul class="list-disc pl-4">
                  ${(a.drivers || []).map((d) => `<li>${esc(d)}</li>`).join('')}
                </ul>
              </div>
            </details>
            <button
              type="button"
              data-drop="${esc(a.creator_id)}"
              class="action-inline-btn rounded-lg border border-line px-2.5 py-1 text-[11px] font-medium text-muted transition hover:border-stone-400 hover:text-ink"
            >
              Drop creator
            </button>
          </div>
        </article>
      `;
    }).join('');

    // Wire Drop buttons
    els.allocationsList.querySelectorAll('[data-drop]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cid = btn.getAttribute('data-drop');
        runRevision(`Drop ${cid}`);
      });
    });

    // Trade-offs, Disagreements & Watchlist
    const tf = plan.tradeoffs;
    const wl = plan.watchlist || [];
    els.tradeoffsSubtitle.textContent =
      `${tf.disagreements_settled_count} agent disagreements settled · ${wl.length} watchlist hold(s) · ${(tf.what_was_given_up || []).length} runner-ups · ${(tf.what_could_prove_it_wrong || []).length} key risks`;

    const watchlistHtml = wl.length
      ? `<div>
           <h4 class="mb-2 text-xs font-semibold uppercase tracking-wider text-muted">Held on watchlist (agent disagreements)</h4>
           <div class="space-y-2">
             ${wl.map((w) => `
               <div class="rounded-xl border border-amber-200/80 bg-amber-50/45 px-4 py-3 text-xs">
                 <div class="flex flex-wrap items-center justify-between gap-2">
                   <div class="flex flex-wrap items-center gap-2">
                     <span class="font-semibold text-ink">${esc(w.creator_id)}</span>
                     <span class="text-muted">${esc(w.primary_category)} · sim ${fmtINR(w.fee_per_post_inr_simulated)} · p50 ${fmtNum(w.pred_p50_views)}</span>
                     ${trendBadge(w.trend_status, w.trend_growth_pct)}
                   </div>
                   <div class="flex gap-1.5">
                     <button type="button" data-why="${esc(w.creator_id)}" class="action-inline-btn rounded-lg border border-amber-300 bg-white px-2.5 py-1 text-[11px] font-medium text-amber-900 hover:bg-amber-50">Why held?</button>
                     <button type="button" data-include="${esc(w.creator_id)}" class="action-inline-btn rounded-lg border border-line bg-white px-2.5 py-1 text-[11px] font-medium text-ink hover:bg-stone-50">Override (1 trial)</button>
                   </div>
                 </div>
                 <p class="mt-1.5 text-stone-700">${esc(w.reason_held)}</p>
                 <div class="mt-2 rounded-lg border border-amber-200 bg-white/70 px-3 py-2">
                   <div class="font-semibold text-amber-950">Agent Verdict</div>
                   <div class="mt-0.5">Trend Scout: ${esc(w.trend_status)} (${w.trend_growth_pct >= 0 ? '+' : ''}${w.trend_growth_pct.toFixed(1)}%)</div>
                   <div>Influencer Intel: ${fmtNum(w.pred_p50_views)} p50 views · sim fee ${fmtINR(w.fee_per_post_inr_simulated)}</div>
                   <div>Campaign Auditor: worth checking before booking</div>
                   <div class="mt-1 border-t border-amber-200 pt-1 font-medium text-amber-950">Settled rule: ${esc(w.reason_held)}</div>
                 </div>
               </div>
             `).join('')}
           </div>
         </div>`
      : '';

    const runnerUpsHtml = `
      <div>
        <h4 class="mb-2 text-xs font-semibold uppercase tracking-wider text-muted">What was given up (top runner-ups)</h4>
        <div class="grid gap-2 sm:grid-cols-2">
          ${(tf.what_was_given_up || []).map((r) => `
            <div class="rounded-xl border border-stone-200 bg-stone-50/70 px-3.5 py-2.5 text-xs">
              <div class="flex items-center justify-between">
                <span class="font-semibold text-ink">${esc(r.creator_id)}</span>
                <span class="tabular-nums text-muted">sim ${fmtINR(r.fee_per_post_inr_simulated)}</span>
              </div>
              <div class="mt-0.5 text-muted">${esc(r.primary_category)} · p50 ${fmtNum(r.pred_p50_views)} · fit ${r.brand_fit_score.toFixed(2)}</div>
              <p class="mt-1 text-stone-700">${esc(r.reason_not_picked)}</p>
            </div>
          `).join('')}
        </div>
      </div>
    `;

    const falsifiersHtml = `
      <div>
        <h4 class="mb-2 text-xs font-semibold uppercase tracking-wider text-muted">What could prove this plan wrong</h4>
        <ul class="space-y-1.5 text-xs text-stone-700">
          ${(tf.what_could_prove_it_wrong || []).map((f) => `<li class="flex gap-2"><span class="text-amber-700">•</span><span>${esc(f)}</span></li>`).join('')}
        </ul>
      </div>
    `;

    const trendsHtml = (plan.top_trends || []).length
      ? `<div>
           <h4 class="mb-2 text-xs font-semibold uppercase tracking-wider text-muted">Category momentum (Trend Scout · strictly before ${esc(plan.as_of_date)})</h4>
           <div class="flex flex-wrap gap-2">
             ${plan.top_trends.map((tr) => `
               <div class="rounded-xl border border-line bg-stone-50 px-3 py-1.5 text-[11px]">
                 <span class="font-medium text-ink">${esc(tr.category)}</span>
                 <span class="ml-1.5">${trendBadge(tr.status, tr.growth_pct)}</span>
               </div>
             `).join('')}
           </div>
         </div>`
      : '';

    els.tradeoffsBody.innerHTML = `${watchlistHtml}${runnerUpsHtml}${falsifiersHtml}${trendsHtml}`;

    els.tradeoffsBody.querySelectorAll('[data-why]').forEach((btn) => {
      btn.addEventListener('click', () => runRevision(`Why not ${btn.getAttribute('data-why')}?`));
    });
    els.tradeoffsBody.querySelectorAll('[data-include]').forEach((btn) => {
      btn.addEventListener('click', () => runRevision(`Include ${btn.getAttribute('data-include')}`));
    });

    setLockedUI(state.approved);
    setView('plan');
  }

  function renderRevisionCallout(resp) {
    els.revisionCallout.classList.remove('hidden');
    if (resp.creator_qa) {
      const qa = resp.creator_qa;
      const actionBtn = (!qa.in_plan && qa.found)
        ? `<button type="button" id="qa-include-btn" class="action-inline-btn mt-2 rounded-lg border border-teal-300 bg-white px-3 py-1 text-xs font-medium text-teal-900 hover:bg-teal-50">Include ${esc(qa.creator_id)} in plan</button>`
        : '';
      els.revisionCallout.innerHTML = `
        <div class="text-xs font-semibold uppercase tracking-wider text-teal-800 mb-1">Creator check · ${esc(qa.creator_id)}</div>
        <p class="leading-relaxed">${esc(resp.explanation)}</p>
        ${actionBtn}
      `;
      const incBtn = document.getElementById('qa-include-btn');
      if (incBtn) {
        incBtn.addEventListener('click', () => runRevision(`Include ${qa.creator_id}`));
      }
      return;
    }

    const d = resp.delta_summary;
    let deltaPills = '';
    if (d) {
      const bSign = d.budget_delta_inr >= 0 ? '+' : '-';
      const sSign = d.spend_delta_inr >= 0 ? '+' : '-';
      const vSign = d.expected_p50_views_delta >= 0 ? '+' : '-';
      const bits = [];
      if (d.budget_delta_inr !== 0) bits.push(`Budget ${bSign}${fmtINR(Math.abs(d.budget_delta_inr))}`);
      if (d.spend_delta_inr !== 0) bits.push(`Spend ${sSign}${fmtINR(Math.abs(d.spend_delta_inr))}`);
      if (d.expected_p50_views_delta !== 0) bits.push(`p50 ${vSign}${fmtNum(Math.abs(d.expected_p50_views_delta))} views`);
      if (d.creators_added && d.creators_added.length) bits.push(`Added: ${d.creators_added.join(', ')}`);
      if (d.creators_removed && d.creators_removed.length) bits.push(`Removed: ${d.creators_removed.join(', ')}`);
      if (bits.length) {
        deltaPills = `<div class="mt-2 flex flex-wrap gap-1.5">${bits.map((b) => `<span class="rounded-full border border-teal-200 bg-white px-2.5 py-0.5 text-[11px] font-medium text-teal-900 tabular-nums">${esc(b)}</span>`).join('')}</div>`;
      }
    }
    els.revisionCallout.innerHTML = `
      <div class="text-xs font-semibold uppercase tracking-wider text-teal-800 mb-1">Updated · ${esc(prettyAction(resp.action_taken))}</div>
      <p class="leading-relaxed">${esc(resp.explanation)}</p>
      ${deltaPills}
    `;
  }

  async function generatePlan(goalText) {
    const goal = goalText.trim();
    if (!goal) return;
    clearError();
    state.approved = false;
    state.approvedAt = null;
    els.revisionCallout.classList.add('hidden');
    els.loadingText.textContent = 'Consulting Trend Scout, Influencer Intel, and Campaign Auditor…';
    setView('loading');
    els.goalSubmitBtn.disabled = true;

    try {
      const res = await fetch('/api/plan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server returned ${res.status}`);
      }
      const plan = await res.json();
      if (plan.needs_clarification) {
        setView('goal');
        els.clarifierCard.classList.remove('hidden');
        els.clarifierQuestion.textContent = plan.question;
        els.clarifierOptions.innerHTML = (plan.options || []).map((option) => `
          <button type="button" class="clarifier-option rounded-full border border-amber-300 bg-white px-3 py-1.5 text-xs font-medium text-amber-950 transition hover:bg-amber-100">
            ${esc(option)}
          </button>
        `).join('');
        els.clarifierOptions.querySelectorAll('.clarifier-option').forEach((btn) => {
          btn.addEventListener('click', () => {
            els.goalInput.value = btn.textContent.trim();
            els.clarifierCard.classList.add('hidden');
            generatePlan(btn.textContent.trim());
          });
        });
        return;
      }
      els.clarifierCard.classList.add('hidden');
      state.initialBudgetINR = plan.intent.budget_inr;
      renderPlan(plan);
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      setView('goal');
      showError(`Could not generate plan: ${err.message}`);
    } finally {
      els.goalSubmitBtn.disabled = false;
    }
  }

  async function runRevision(messageText) {
    if (!state.currentPlan || state.approved) return;
    const msg = messageText.trim();
    if (!msg) return;
    clearError();
    els.reviseBtn.disabled = true;
    els.reviseBtn.textContent = 'Updating…';

    try {
      const res = await fetch('/api/revise', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          current_intent: state.currentPlan.intent,
          message: msg,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server returned ${res.status}`);
      }
      const resp = await res.json();
      renderPlan(resp.plan);
      renderRevisionCallout(resp);
      els.reviseInput.value = '';
    } catch (err) {
      showError(`Could not update plan: ${err.message}`);
    } finally {
      els.reviseBtn.disabled = state.approved;
      els.reviseBtn.textContent = 'Update';
    }
  }

  async function loadHealth() {
    try {
      const res = await fetch('/api/health');
      if (!res.ok) return;
      const h = await res.json();
      state.llmMode = h.llm_mode || state.llmMode;
      els.asOfPill.textContent = `Cutoff: ${h.as_of_date} · ${h.creators_loaded} creators`;
      els.asOfPill.classList.remove('hidden');
    } catch (_) {
      // Ignore quietly during initial render
    }
  }

  async function openValidationModal() {
    els.validationModal.classList.remove('hidden');
    els.validationModal.classList.add('flex');
    if (state.validationCache) return;

    try {
      const res = await fetch('/api/validation');
      const v = await res.json();
      state.validationCache = v;
      const c1 = v.check_1_temporal_split.influencer_intel_lgbm;
      const c2a = v.check_2_baselines.baseline_a_creator_recent_avg_5;
      const c2b = v.check_2_baselines.baseline_b_llm;
      const c3r = v.check_3_interval_calibration.raw_lgbm;
      const c3c = v.check_3_interval_calibration.temporal_cqr_calibrated;
      const c4m = v.check_4_budget_backtest_10L.influencer_intel_plan;
      const c4p = v.check_4_budget_backtest_10L.top_followed_proxy_plan;
      const d2 = v.day2_capped_optimizer_backtest;
      const feeRows = v.fee_sensitivity_backtest?.rows || [];

      els.validationContent.innerHTML = `
        <div class="rounded-xl border border-stone-200 bg-stone-50 p-3.5">
          <div class="font-semibold text-ink mb-1">1. Temporal split (held-out newer posts, n=${fmtNum(v.check_2_baselines.full_test_n)})</div>
          <p>MAE(log): <b>${c1.mae_log}</b> · RMSE(log): <b>${c1.rmse_log}</b> · sMAPE: <b>${c1.smape_pct}%</b> · Spearman r: <b>${c1.spearman_r}</b></p>
          <p class="mt-1 text-muted">Honest failures: Music MAE(log)=1.0029; cold-start (0 prior posts, n=17) MAE(log)=1.3345.</p>
        </div>
        <div class="rounded-xl border border-stone-200 bg-stone-50 p-3.5">
          <div class="font-semibold text-ink mb-1">2. Two baselines</div>
          <p><b>Baseline A (creator recent-5 avg):</b> MAE(log) <b>${c2a.mae_log}</b> · Spearman <b>${c2a.spearman_r}</b> (model beats on all metrics).</p>
          <p class="mt-1"><b>Baseline B (n=${c2b.sample_n}, ${esc(c2b.mode)}):</b> MAE(log) <b>${c2b.baseline_b.mae_log}</b> vs model <b>${c2b.model_on_same_sample.mae_log}</b>.</p>
        </div>
        <div class="rounded-xl border border-stone-200 bg-stone-50 p-3.5">
          <div class="font-semibold text-ink mb-1">3. 80% confidence interval calibration</div>
          <p>Raw LightGBM [p10, p90]: <b>${c3r.coverage_pct}%</b> coverage (${c3r.median_p90_over_p10_ratio}x width).</p>
          <p class="mt-0.5">Temporal CQR calibrated: <b>${c3c.coverage_pct}%</b> coverage (${c3c.median_p90_over_p10_ratio}x width).</p>
        </div>
        <div class="rounded-xl border border-stone-200 bg-stone-50 p-3.5">
          <div class="font-semibold text-ink mb-1">4. ₹10,00,000 backtests (SIMULATED fees · reach proxy)</div>
          <p><b>Day 1 uncapped (1 post/creator):</b> Model (${c4m.creators_picked} creators) <b>${fmtNum(c4m.total_realized_views)}</b> views (CPM ₹${c4m.realized_cpm_inr_simulated}) vs proxy (${c4p.creators_picked} creators) <b>${fmtNum(c4p.total_realized_views)}</b> views (CPM ₹${c4p.realized_cpm_inr_simulated}).</p>
          ${d2 ? `<p class="mt-1"><b>Day 2 capped (max 8 creators):</b> 3-Agent <b>${fmtNum(d2.capped_3agent_plan.total_realized_views)}</b> views (CPM ₹${d2.capped_3agent_plan.realized_cpm_inr_simulated}) vs proxy <b>${fmtNum(d2.top_followed_proxy_plan.total_realized_views)}</b> views (CPM ₹${d2.top_followed_proxy_plan.realized_cpm_inr_simulated}) — honest note: ₹350k mega-fee cap + 1 inactive creator caused the gap.</p>` : ''}
          ${feeRows.length ? `
            <div class="mt-3 overflow-x-auto">
              <div class="mb-1.5 font-semibold text-ink">Fee-sensitivity backtest</div>
              <table class="w-full min-w-[620px] border-collapse text-left text-[11px]">
                <thead>
                  <tr class="border-b border-stone-300 text-muted">
                    <th class="py-1 pr-3">Pricing scenario</th>
                    <th class="py-1 pr-3">Capped 3-agent</th>
                    <th class="py-1 pr-3">Top-followed proxy</th>
                    <th class="py-1">Views delta</th>
                  </tr>
                </thead>
                <tbody>
                  ${feeRows.map((r) => `
                    <tr class="border-b border-stone-200">
                      <td class="py-2 pr-3 font-medium text-ink">${esc(r.scenario)}</td>
                      <td class="py-2 pr-3 tabular-nums">${fmtNum(r.three_agent_realized_views)} views · ₹${fmtNum(r.three_agent_spend_inr)} · CPM ₹${r.three_agent_realized_cpm}</td>
                      <td class="py-2 pr-3 tabular-nums">${fmtNum(r.top_followed_proxy_realized_views)} views · ₹${fmtNum(r.top_followed_proxy_spend_inr)} · CPM ₹${r.top_followed_proxy_realized_cpm}</td>
                      <td class="py-2 tabular-nums ${r.views_delta >= 0 ? 'text-emerald-800' : 'text-amber-800'}">${r.views_delta >= 0 ? '+' : ''}${fmtNum(r.views_delta)}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          ` : ''}
        </div>
        <div class="text-[11px] text-muted">
          Disclosures: YouTube India Trending snapshot survivorship bias · no true subscriber counts in CSV (reach proxy used) · median hours_to_snapshot 59.3h.
        </div>
      `;
    } catch (err) {
      els.validationContent.innerHTML = `<p class="text-rose-700">Failed to load validation report: ${esc(err.message)}</p>`;
    }
  }

  // Event listeners
  els.goalForm.addEventListener('submit', (e) => {
    e.preventDefault();
    generatePlan(els.goalInput.value);
  });

  document.querySelectorAll('[data-brief]').forEach((chip) => {
    chip.addEventListener('click', () => {
      const brief = chip.getAttribute('data-brief');
      els.goalInput.value = brief;
      generatePlan(brief);
    });
  });

  els.reviseForm.addEventListener('submit', (e) => {
    e.preventDefault();
    runRevision(els.reviseInput.value);
  });

  document.querySelectorAll('.revise-chip').forEach((chip) => {
    chip.addEventListener('click', () => {
      const msg = chip.getAttribute('data-revise');
      runRevision(msg);
    });
  });

  els.approveBtn.addEventListener('click', () => {
    if (!state.currentPlan) return;
    state.approvedAt = new Date().toLocaleString('en-IN');
    setLockedUI(true);
  });

  els.exportMemoBtn.addEventListener('click', async () => {
    if (!state.currentPlan) return;
    try {
      const res = await fetch('/api/decision-memo', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(state.currentPlan),
      });
      if (!res.ok) throw new Error(`Server returned ${res.status}`);
      const blob = await res.blob();
      const disposition = res.headers.get('Content-Disposition') || '';
      const match = disposition.match(/filename="([^"]+)"/);
      const filename = match ? match[1] : `spend-it-right-${state.currentPlan.plan_id}.md`;
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      showError(`Could not export decision memo: ${err.message}`);
    }
  });

  els.unlockBtn.addEventListener('click', () => {
    setLockedUI(false);
  });

  els.editGoalBtn.addEventListener('click', () => {
    clearError();
    state.approved = false;
    setView('goal');
  });

  els.homeBtn.addEventListener('click', () => {
    clearError();
    if (state.currentPlan) {
      setView('plan');
    } else {
      setView('goal');
    }
  });

  els.openValidationBtn.addEventListener('click', openValidationModal);
  els.closeValidationBtn.addEventListener('click', () => {
    els.validationModal.classList.add('hidden');
    els.validationModal.classList.remove('flex');
  });
  els.validationModal.addEventListener('click', (e) => {
    if (e.target === els.validationModal) {
      els.validationModal.classList.add('hidden');
      els.validationModal.classList.remove('flex');
    }
  });

  loadHealth();
})();
