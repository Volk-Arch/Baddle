let insightsCache = null;
let insightsCacheTs = 0;

async function loadInsights(force = false) {
  // 60s cache — cheap dict lookup в-backend, но avoid hammering on tab refresh.
  const now = Date.now();
  if (!force && insightsCache && (now - insightsCacheTs) < 60_000) {
    return insightsCache;
  }
  try {
    const r = await fetch('/api/calibration/insights');
    insightsCache = await r.json();
    insightsCacheTs = now;
  } catch (e) {
    console.error(e);
  }
  return insightsCache;
}

function renderCategoryHint(category) {
  const hintEl = document.getElementById('task-category-hint');
  if (!hintEl) return;
  if (!category || !insightsCache) {
    hintEl.hidden = true;
    return;
  }
  const entry = (insightsCache.categories || []).find(c => c.category === category);
  if (!entry || !entry.count) {
    hintEl.hidden = true;
    return;
  }
  const parts = [];
  if (entry.ratio_mean) {
    const r = entry.ratio_mean.toFixed(2);
    parts.push(`обычно ×${r} от оценки (n=${entry.count})`);
  }
  if (entry.contours) {
    const c = entry.contours;
    const dom = Object.entries(c).sort((a, b) => b[1] - a[1])[0];
    if (dom && dom[1] > 0.4) parts.push(`${dom[0]}-heavy`);
  }
  if (parts.length === 0) {
    hintEl.hidden = true;
    return;
  }
  hintEl.textContent = '◊ ' + parts.join(' · ');
  hintEl.hidden = false;
}

const taskCategorySelect = document.getElementById('task-category');
if (taskCategorySelect) {
  taskCategorySelect.addEventListener('change', async (e) => {
    await loadInsights();
    renderCategoryHint(e.target.value);
  });
}

// ── 4F chip в substrate-strip ───────────────────────────────────────────

let _last4FTotals = { fight: 0, flight: 0, freeze: 0 };

function render4FChip(data) {
  const chip = document.getElementById('chip-4f');
  if (!chip) return;
  const totals = (data && data.fourf && data.fourf.totals) || null;
  if (!totals) {
    chip.hidden = true;
    return;
  }
  const sum = (totals.fight || 0) + (totals.flight || 0) + (totals.freeze || 0);
  if (sum === 0) {
    chip.hidden = true;
    return;
  }
  const parts = [];
  if (totals.fight) parts.push(`${totals.fight}f`);
  if (totals.flight) parts.push(`${totals.flight}fl`);
  if (totals.freeze) parts.push(`${totals.freeze}fr`);
  chip.textContent = '4F: ' + parts.join('·');
  chip.hidden = false;
  // Pulse animation (Chunk 8f) — any label incremented since last view fires.
  const grew = (
    (totals.fight  || 0) > (_last4FTotals.fight  || 0) ||
    (totals.flight || 0) > (_last4FTotals.flight || 0) ||
    (totals.freeze || 0) > (_last4FTotals.freeze || 0)
  );
  if (grew) {
    chip.classList.remove('pulsing');
    // Force reflow so re-adding the class restarts the animation.
    void chip.offsetWidth;
    chip.classList.add('pulsing');
    setTimeout(() => chip.classList.remove('pulsing'), 1600);
  }
  _last4FTotals = { ...totals };
}

async function refresh4FChip() {
  const data = await loadInsights();
  render4FChip(data);
}

// Hook the chip к insights modal (click → open).
const chip4f = document.getElementById('chip-4f');
if (chip4f) {
  chip4f.addEventListener('click', () => openInsightsModal());
}

// ── Insights modal — substrate's full learned-stats surface ─────────────

async function openInsightsModal() {
  const modal = document.getElementById('insights-modal');
  if (!modal) return;
  modal.hidden = false;
  const body = document.getElementById('insights-body');
  if (body) body.innerHTML = '<div class="muted" style="padding:12px">Загружаем…</div>';
  const data = await loadInsights(true);
  if (body) body.innerHTML = renderInsightsBody(data);
}

function renderInsightsBody(data) {
  if (!data) return '<div class="muted">не загрузилось</div>';
  const cats = data.categories || [];
  const four = data.fourf || {};
  const totals = four.totals || {};
  const recent = four.recent || [];
  const narrative = data.narrative || [];

  let html = '';

  // Substrate's narrative section — companion voice от 4F journal entries
  // (process/introspection.maybe_reflect_on_4f_patterns).
  if (narrative.length > 0) {
    html += '<h3 class="insights-section-h">Substrate замечает</h3>';
    html += '<div class="narrative-stack">';
    narrative.forEach((n, i) => {
      const ts = n.created_at ? new Date(n.created_at).toLocaleString() : '';
      const opacity = 1.0 - (i * 0.15);  // older entries fade
      const cls = i === 0 ? 'narrative-entry narrative-fresh' : 'narrative-entry';
      const counts = n.counts || {};
      const breakdown = ['fight', 'flight', 'freeze']
        .filter(k => counts[k])
        .map(k => `${k}×${counts[k]}`).join(' · ');
      html += `<div class="${cls}" style="opacity:${opacity}">
        <div class="narrative-text">${escapeHtml(n.text)}</div>
        <div class="narrative-meta muted">${ts}${breakdown ? ' · ' + breakdown : ''}</div>
      </div>`;
    });
    html += '</div>';
  } else if ((totals.fight || 0) + (totals.flight || 0) + (totals.freeze || 0) >= 5) {
    html += '<h3 class="insights-section-h">Substrate замечает</h3>';
    html += '<p class="muted narrative-pending">Substrate накопил паттерны но ещё не оформил мысль. Подожди до следующего тика — журнал пишется когда LLM свободен.</p>';
  }

  // Substrate's day-journal — «дни не вышли» (process/introspection.maybe_reflect_on_day).
  // Reuses narrative-* CSS. Each entry = substrate's own diary of a low day.
  const dayNarr = data.day_narrative || [];
  if (dayNarr.length > 0) {
    html += '<h3 class="insights-section-h">Дни не вышли</h3>';
    html += '<div class="narrative-stack">';
    dayNarr.forEach((d, i) => {
      const ts = d.date || (d.created_at ? new Date(d.created_at).toLocaleDateString() : '');
      const opacity = 1.0 - (i * 0.12);
      const cls = i === 0 ? 'narrative-entry narrative-fresh' : 'narrative-entry';
      const stateRu = NAMED_STATE_RU[d.named_state] || d.named_state || '';
      const metaBits = [];
      if (stateRu) metaBits.push(stateRu);
      if (d.completed_count !== undefined && d.completed_count !== null) {
        metaBits.push(d.completed_count > 0 ? `закрыто ${d.completed_count}` : 'ничего не закрыто');
      }
      const meta = metaBits.join(' · ');
      html += `<div class="${cls}" style="opacity:${opacity}">
        <div class="narrative-text">${escapeHtml(d.text)}</div>
        <div class="narrative-meta muted">${ts}${meta ? ' · ' + meta : ''}</div>
      </div>`;
    });
    html += '</div>';
  }

  // Substrate readiness strip — «am I ready для this category right now?»
  // Sorted by readiness desc, shows top 8.
  const readyCats = cats.filter(c => c.readiness !== undefined && c.readiness !== null);
  if (readyCats.length > 0) {
    const sorted = readyCats.slice().sort((a, b) => b.readiness - a.readiness).slice(0, 8);
    html += '<h3 class="insights-section-h">Готовность сейчас</h3>';
    html += '<p class="muted" style="font-size:11px;margin:2px 0 6px">substrate\'s chem state ↔ category fit. Зелёное = «готов», красное = «не сейчас».</p>';
    html += '<div class="readiness-strip">';
    sorted.forEach(c => {
      const r = c.readiness;
      const pct = Math.round(r * 100);
      // Color from red→yellow→green by readiness value.
      const hue = Math.round(r * 120);  // 0=red, 120=green
      const cls = r > 0.5 ? 'readiness-hi' : r > 0.25 ? 'readiness-mid' : 'readiness-lo';
      const obsTxt = c.readiness_obs_count ? ` <span class="muted">(n=${c.readiness_obs_count})</span>` : '';
      html += `<span class="chip readiness-chip ${cls}" style="border-color:hsl(${hue}, 60%, 45%);color:hsl(${hue}, 70%, 70%)" title="${pct}% readiness · prior formula + observed kernels">${escapeHtml(c.category)} ${pct}%${obsTxt}</span>`;
    });
    html += '</div>';
  }

  // Per-category table (без overrun column — отдельный heatmap below).
  html += '<h3 class="insights-section-h">По категориям</h3>';
  if (cats.length === 0) {
    html += '<p class="muted">Substrate ещё не накопил данных. Закрой несколько задач — он начнёт замечать паттерны.</p>';
  } else {
    html += '<table class="insights-table"><thead><tr><th>категория</th><th>n</th><th>ratio</th><th>контуры</th></tr></thead><tbody>';
    cats.forEach(c => {
      const ratio = c.ratio_mean
        ? `<span title="mean log-ratio ${c.stdev_log ? '± ' + c.stdev_log.toFixed(2) : ''}">×${c.ratio_mean.toFixed(2)}</span>`
        : '—';
      let contoursTxt = '—';
      if (c.contours) {
        contoursTxt = Object.entries(c.contours)
          .filter(([, v]) => v > 0)
          .map(([k, v]) => `${k} ${v.toFixed(2)}`)
          .join(' · ');
      }
      // Skip cats без any output-side data (only readiness — already в strip above).
      if ((c.count || 0) === 0 && !c.contours && !c.overrun_by_bucket) return;
      html += `<tr>
        <td>${escapeHtml(c.category)}</td>
        <td>${c.count || 0}</td>
        <td>${ratio}</td>
        <td><span class="muted" style="font-size:11px">${contoursTxt}</span></td>
      </tr>`;
    });
    html += '</tbody></table>';
  }

  // Overrun heatmap (Chunk 8b) — cat × bucket grid с color intensity.
  const overrunCats = cats.filter(c => c.overrun_by_bucket);
  if (overrunCats.length > 0) {
    html += '<h3 class="insights-section-h">Overrun по нагрузке</h3>';
    html += '<p class="muted" style="font-size:11px;margin:2px 0 8px">Под какой нагрузкой задачи этой категории выходят за оценку. Зелёный = редко, красный = часто.</p>';
    html += '<table class="overrun-heatmap"><thead><tr><th></th><th>green</th><th>yellow</th><th>red</th></tr></thead><tbody>';
    overrunCats.forEach(c => {
      html += `<tr><td class="heatmap-cat">${escapeHtml(c.category)}</td>`;
      ['green', 'yellow', 'red'].forEach(bucket => {
        const rate = (c.overrun_by_bucket || {})[bucket];
        if (rate === undefined) {
          html += '<td class="heatmap-cell heatmap-empty">—</td>';
        } else {
          const pct = Math.round(rate * 100);
          // Color от green к red по rate.
          const r = Math.round(34 + (248 - 34) * rate);
          const g = Math.round(197 - (197 - 113) * rate);
          const b = Math.round(94 - (94 - 113) * rate);
          const bg = `rgba(${r}, ${g}, ${b}, ${0.15 + rate * 0.4})`;
          html += `<td class="heatmap-cell" style="background:${bg}" title="${bucket} pressure: ${pct}% overrun">${pct}%</td>`;
        }
      });
      html += '</tr>';
    });
    html += '</tbody></table>';
  }

  // 4F section.
  html += '<h3 class="insights-section-h">4F паттерны</h3>';
  const sum = (totals.fight || 0) + (totals.flight || 0) + (totals.freeze || 0);
  if (sum === 0) {
    html += '<p class="muted">Substrate не зафиксировал stress-паттернов. Fight/flight/freeze срабатывает только когда overload или burnout proximity ≥ 0.4 или sync_regime PROTECT/REST.</p>';
  } else {
    html += '<div class="fourf-totals">';
    html += `<span class="chip">fight ${totals.fight || 0} <span class="muted">(push through)</span></span> `;
    html += `<span class="chip">flight ${totals.flight || 0} <span class="muted">(abandon)</span></span> `;
    html += `<span class="chip">freeze ${totals.freeze || 0} <span class="muted">(touch без progress)</span></span>`;
    html += '</div>';
    if (recent.length > 0) {
      // Timeline section с sort toggle (Chunk 8c).
      html += '<div class="fourf-timeline-header">';
      html += `<h4 class="muted">Timeline (${recent.length})</h4>`;
      html += '<div class="fourf-sort-toggle">';
      html += `<button class="chip ${insightsSortMode === 'tick' ? 'primary' : ''}" data-sort="tick">по времени</button>`;
      html += `<button class="chip ${insightsSortMode === 'similar' ? 'primary' : ''}" data-sort="similar" title="отсортировать по похожести phase signature на текущее состояние">по похожести</button>`;
      html += '</div></div>';
      html += renderFourFTimeline(recent, four.current_phases || []);
    }
  }
  return html;
}

let insightsSortMode = 'tick';

function renderFourFTimeline(entries, currentPhases) {
  let sorted = entries.slice();
  if (insightsSortMode === 'similar' && currentPhases.length > 0) {
    sorted = sorted.map(e => {
      const sim = circularSimilarity(e.phase_signature || [], currentPhases);
      return Object.assign({}, e, { _sim: sim });
    }).sort((a, b) => b._sim - a._sim);
  } else {
    sorted.sort((a, b) => b.tick - a.tick);
  }
  let html = '<ul class="fourf-recent">';
  sorted.forEach(r => {
    const emoji = r.label === 'fight' ? '✊' : r.label === 'flight' ? '🏃' : '🧊';
    const simTag = r._sim !== undefined
      ? ` <span class="muted">(sim ${r._sim.toFixed(2)})</span>` : '';
    html += `<li><span class="fourf-emoji">${emoji}</span> <strong>${r.label}</strong>${simTag} · tick ${r.tick} · ${r.sync_regime} · health ${r.pattern_health.toFixed(2)}</li>`;
  });
  html += '</ul>';
  return html;
}

// Circular similarity (JS port of core.phase_memory.circular_similarity).
// Pure 1 − mean(|cos(Δθ) - 1|) / 2 sort of metric. For our purpose: cosine
// of phase difference, averaged across components. Returns ∈ [-1, 1] но
// clamped к [0, 1] для UI display friendliness.
function circularSimilarity(a, b) {
  if (!a || !b || a.length === 0 || b.length === 0) return 0;
  const n = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - b[i];
    sum += Math.cos(da);
  }
  const avg = sum / n;
  return Math.max(0, (avg + 1) / 2);  // map [-1, 1] → [0, 1]
}

// Sort toggle clicks — re-render insights с new sort mode.
document.addEventListener('click', (e) => {
  const btn = e.target.closest('.fourf-sort-toggle button[data-sort]');
  if (!btn) return;
  const newMode = btn.getAttribute('data-sort');
  if (newMode === insightsSortMode) return;
  insightsSortMode = newMode;
  // Re-render с cached data (no extra fetch).
  const body = document.getElementById('insights-body');
  if (body && insightsCache) body.innerHTML = renderInsightsBody(insightsCache);
});

const insightsClose = document.getElementById('insights-close');
if (insightsClose) {
  insightsClose.addEventListener('click', () => {
    const m = document.getElementById('insights-modal');
    if (m) m.hidden = true;
  });
}

const insightsBtn = document.getElementById('tasks-insights-btn');
if (insightsBtn) {
  insightsBtn.addEventListener('click', openInsightsModal);
}

// ── Tasks timeline modal (Chunk 9) — daily activity view ────────────────

let timelineCurrentDays = 7;

async function openTimelineModal() {
  const modal = document.getElementById('timeline-modal');
  if (!modal) return;
  modal.hidden = false;
  await loadTimeline();
}

async function loadTimeline() {
  const body = document.getElementById('timeline-body');
  if (body) body.innerHTML = '<div class="muted" style="padding:12px">Загружаем…</div>';
  try {
    // Parallel fetch: tasks timeline + substrate chem trends + event history.
    const [taskR, trendR, eventsR] = await Promise.all([
      fetch(`/api/tasks/timeline?days=${timelineCurrentDays}`),
      fetch(`/api/substrate/daily-trends?days=${timelineCurrentDays}`),
      fetch(`/api/events/history?days=${timelineCurrentDays}`),
    ]);
    const data = await taskR.json();
    const trends = await trendR.json();
    const events = await eventsR.json();
    if (body) body.innerHTML = renderTimelineBody(data, trends, events);
  } catch (e) {
    if (body) body.innerHTML = '<div class="muted">не загрузилось</div>';
    console.error(e);
  }
  // Update active toggle button.
  document.querySelectorAll('.timeline-range-toggle button').forEach(b => {
    b.classList.toggle(
      'primary',
      parseInt(b.getAttribute('data-timeline-days'), 10) === timelineCurrentDays,
    );
  });
}

function formatDayLabel(dateStr) {
  const d = new Date(dateStr + 'T00:00:00');
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const diff = Math.round((today - d) / 86400000);
  if (diff === 0) return 'сегодня';
  if (diff === 1) return 'вчера';
  if (diff < 7) return `${diff} дн назад · ${d.toLocaleDateString('ru', {weekday: 'short'})}`;
  return d.toLocaleDateString('ru', {weekday: 'short', day: 'numeric', month: 'short'});
}

function renderTimelineBody(data, trendsData, eventsData) {
  const days = (data && data.days) || [];
  if (days.length === 0) return '<div class="muted">пусто</div>';

  // Event-history summaries keyed by date (substrate's wave events +
  // interventions per day — event_compressor cold tier).
  const eventsByDate = {};
  ((eventsData && eventsData.entries) || []).forEach(e => {
    eventsByDate[e.date] = e;
  });

  // Aggregate top-of-modal summary across все loaded days.
  let weekCompleted = 0, weekAbandoned = 0, weekMinutes = 0;
  const weekByCat = {};
  days.forEach(d => {
    weekCompleted += d.totals.completed_count || 0;
    weekAbandoned += d.totals.abandoned_count || 0;
    weekMinutes += d.totals.total_minutes || 0;
    Object.entries(d.totals.by_category || {}).forEach(([cat, info]) => {
      const acc = weekByCat[cat] = weekByCat[cat] || {count: 0, minutes: 0};
      acc.count += info.count || 0;
      acc.minutes += info.minutes || 0;
    });
  });
  const weekHours = (weekMinutes / 60).toFixed(1);

  let html = '';
  html += '<div class="timeline-week-summary">';
  html += `<span class="chip">✓ ${weekCompleted} <span class="muted">done</span></span> `;
  html += `<span class="chip">✕ ${weekAbandoned} <span class="muted">abandoned</span></span> `;
  html += `<span class="chip">${weekHours}h <span class="muted">tracked</span></span>`;
  html += '</div>';

  // Per-category aggregation strip — substrate's per-cat time spend over
  // the window. Sorted by minutes desc, capped at top 8 cats.
  const sortedCats = Object.entries(weekByCat)
    .filter(([, info]) => info.count > 0)
    .sort((a, b) => b[1].minutes - a[1].minutes)
    .slice(0, 8);
  if (sortedCats.length > 0) {
    html += '<div class="timeline-week-cats">';
    sortedCats.forEach(([cat, info]) => {
      const label = cat === '_none' ? '—' : escapeHtml(cat);
      const min = Math.round(info.minutes || 0);
      const minTxt = min > 0 ? ` <span class="muted">${min}м</span>` : '';
      html += `<span class="chip timeline-cat-chip">${label} ${info.count}${minTxt}</span>`;
    });
    html += '</div>';
  }

  // Sparkline trend — minutes per day, oldest left → newest right.
  // SVG inline: width auto-scales к container.
  html += renderTimelineSparkline(days);

  // Substrate chem trends (Chunk 12) — multi-line sparkline of DA / 5HT /
  // energy / valence mean over days.
  if (trendsData && trendsData.entries && trendsData.entries.length > 0) {
    html += renderChemTrends(trendsData.entries, days);
  }

  days.forEach(d => {
    const t = d.totals;
    const ev = eventsByDate[d.date];
    const hasTaskActivity = (
      t.completed_count + t.abandoned_count + t.deferred_count
      + t.touched_count + t.in_progress_count
    ) > 0;
    const hasEventActivity = ev && (
      (ev.events_total || 0) + (ev.interventions_total || 0)
    ) > 0;
    html += `<section class="timeline-day" data-date="${d.date}">`;
    html += `<header class="timeline-day-header">`;
    html += `<h3>${formatDayLabel(d.date)}</h3>`;
    html += `<span class="muted timeline-day-date">${d.date}</span>`;
    html += `</header>`;

    if (!hasTaskActivity && !hasEventActivity) {
      html += '<div class="timeline-empty muted">— ничего не отмечено</div>';
    } else if (!hasTaskActivity) {
      // Substrate experienced things даже без user task activity.
      html += renderSubstrateEventRow(ev);
    } else {
      // Day totals strip.
      const parts = [];
      if (t.completed_count) parts.push(`✓ ${t.completed_count}`);
      if (t.abandoned_count) parts.push(`✕ ${t.abandoned_count}`);
      if (t.deferred_count) parts.push(`⏸ ${t.deferred_count}`);
      if (t.touched_count) parts.push(`↩ ${t.touched_count}`);
      if (t.in_progress_count) parts.push(`▶ ${t.in_progress_count}`);
      if (t.total_minutes) parts.push(`${Math.round(t.total_minutes)}м tracked`);
      html += `<div class="timeline-day-totals">${parts.join(' · ')}</div>`;

      // Category breakdown chips.
      const cats = Object.entries(t.by_category || {}).sort((a, b) => b[1].count - a[1].count);
      if (cats.length > 0) {
        html += '<div class="timeline-day-cats">';
        cats.forEach(([cat, info]) => {
          const min = Math.round(info.minutes || 0);
          html += `<span class="chip timeline-cat-chip">${cat === '_none' ? '—' : escapeHtml(cat)} <span class="muted">${info.count}${min ? ' · ' + min + 'м' : ''}</span></span>`;
        });
        html += '</div>';
      }

      // Event list.
      html += '<ul class="timeline-events">';
      d.events.forEach(e => {
        const icon = {
          completed: '✓', abandoned: '✕', deferred: '⏸',
          touched: '↩', in_progress: '▶',
        }[e.kind] || '·';
        const tsStr = e.ts ? new Date(e.ts).toLocaleTimeString('ru', {hour: '2-digit', minute: '2-digit'}) : '';
        const catTag = e.category ? ` <span class="muted">[${escapeHtml(e.category)}]</span>` : '';
        const mins = e.minutes ? ` <span class="muted">${e.minutes}м</span>` : '';
        const reason = e.abandon_reason ? ` <span class="muted">— ${escapeHtml(e.abandon_reason)}</span>` : '';
        const baseHint = (e.base_minutes && e.minutes && e.kind === 'completed')
          ? ` <span class="muted timeline-ratio">(оценка ${e.base_minutes}м)</span>` : '';
        html += `<li class="timeline-event timeline-${e.kind}">
          <span class="timeline-icon">${icon}</span>
          <span class="timeline-time muted">${tsStr}</span>
          <span class="timeline-text">${escapeHtml(e.text)}</span>${catTag}${mins}${baseHint}${reason}
        </li>`;
      });
      html += '</ul>';

      // Substrate event row — what substrate experienced that day.
      if (hasEventActivity) {
        html += renderSubstrateEventRow(ev);
      }
    }
    html += '</section>';
  });
  return html;
}

// Substrate event summary row — what substrate experienced that day
// (event_compressor cold tier: wave events + interventions + notable).
function renderSubstrateEventRow(ev) {
  if (!ev) return '';
  let html = '<div class="timeline-substrate-row">';
  const parts = [];
  // Event kinds (recall / focus / dissonance).
  const byKind = ev.events_by_kind || {};
  Object.entries(byKind).sort((a, b) => b[1] - a[1]).forEach(([k, n]) => {
    parts.push(`${k} ${n}`);
  });
  if (ev.coherence_mean != null) {
    parts.push(`coh ${ev.coherence_mean.toFixed(2)}`);
  }
  // Intervention reasons.
  const byReason = ev.interventions_by_reason || {};
  Object.entries(byReason).sort((a, b) => b[1] - a[1]).forEach(([r, n]) => {
    parts.push(`${r} ${n}`);
  });
  html += `<div class="timeline-substrate-label muted">◊ substrate: ${parts.join(' · ') || '—'}</div>`;
  // Notable moments — substrate's high-salience events kept verbatim.
  const notable = (ev.notable || []).filter(n => (n.text || '').trim() || n.kind.startsWith('intervention:'));
  if (notable.length > 0) {
    html += '<ul class="timeline-notable">';
    notable.slice(0, 3).forEach(n => {
      const txt = (n.text || '').trim();
      const label = n.kind.startsWith('intervention:')
        ? n.kind.replace('intervention:', '⚡ ')
        : `◊ ${escapeHtml(txt)}`;
      html += `<li class="muted">${label}</li>`;
    });
    html += '</ul>';
  }
  html += '</div>';
  return html;
}

function renderChemTrends(entries, taskDays) {
  // entries are newest-first. Build map by date for alignment с taskDays.
  const byDate = {};
  entries.forEach(e => { byDate[e.date] = e; });
  // Use taskDays order (today→past, reverse к oldest→newest для charts).
  const ordered = taskDays.slice().reverse();
  const n = ordered.length;
  if (n === 0) return '';

  // 4 series: DA (chem[0]) · 5HT (chem[1]) · energy · valence shifted к [0,1].
  const da = ordered.map(d => {
    const e = byDate[d.date];
    return e ? (e.chem_means || [0,0,0,0,0])[0] : null;
  });
  const sht = ordered.map(d => {
    const e = byDate[d.date];
    return e ? (e.chem_means || [0,0,0,0,0])[1] : null;
  });
  const energy = ordered.map(d => {
    const e = byDate[d.date];
    return e ? e.energy_mean : null;
  });
  const valence = ordered.map(d => {
    const e = byDate[d.date];
    // valence ∈ [-1, 1] → map к [0, 1] для same scale.
    return e ? (e.valence_mean + 1) / 2 : null;
  });

  const w = 280, h = 60, pad = 4;
  const stepX = n > 1 ? (w - 2 * pad) / (n - 1) : 0;
  const yScale = v => h - pad - v * (h - 2 * pad);

  function polyline(values, color, label) {
    const pts = [];
    values.forEach((v, i) => {
      if (v === null || v === undefined) return;
      pts.push(`${pad + i * stepX},${yScale(v)}`);
    });
    if (pts.length < 2) return '';
    return `<polyline points="${pts.join(' ')}" fill="none" stroke="${color}" stroke-width="1.4" stroke-linejoin="round" opacity="0.85"><title>${label}</title></polyline>`;
  }

  let svgInner = '';
  svgInner += polyline(da,      '#fbbf24', 'DA (драйв)');
  svgInner += polyline(sht,     '#a78bfa', '5HT (уверенность)');
  svgInner += polyline(energy,  '#34d399', 'energy');
  svgInner += polyline(valence, '#22d3ee', 'valence (нормализовано)');

  // Pretty legend.
  let legend = '<div class="chem-trends-legend">';
  legend += '<span class="chem-leg" style="color:#fbbf24">— DA</span>';
  legend += '<span class="chem-leg" style="color:#a78bfa">— 5HT</span>';
  legend += '<span class="chem-leg" style="color:#34d399">— energy</span>';
  legend += '<span class="chem-leg" style="color:#22d3ee">— valence</span>';
  legend += '</div>';

  let html = '<div class="chem-trends-wrap">';
  html += '<div class="chem-trends-label muted">substrate trends · chem axes / energy / valence per day</div>';
  html += `<svg class="chem-trends-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">`;
  // Mid line at 0.5 для reference.
  html += `<line x1="0" x2="${w}" y1="${yScale(0.5)}" y2="${yScale(0.5)}" stroke="rgba(255,255,255,0.08)" stroke-dasharray="2,3" stroke-width="0.5"/>`;
  html += svgInner;
  html += '</svg>';
  html += legend;
  html += '</div>';
  return html;
}

function renderTimelineSparkline(days) {
  // Reverse to oldest→newest (server gives newest-first).
  const ordered = days.slice().reverse();
  const n = ordered.length;
  if (n === 0) return '';
  const minutes = ordered.map(d => d.totals.total_minutes || 0);
  const completes = ordered.map(d => d.totals.completed_count || 0);
  const max = Math.max(1, ...minutes);
  // SVG: 100% width via preserveAspectRatio.
  const w = 280, h = 48, pad = 4;
  const stepX = n > 1 ? (w - 2 * pad) / (n - 1) : 0;
  const yScale = (v) => h - pad - ((v / max) * (h - 2 * pad));
  // Build polyline points + circle markers + bars (minutes shown как line,
  // dots где completed_count > 0).
  const points = minutes.map((m, i) => `${pad + i * stepX},${yScale(m)}`).join(' ');
  const dots = ordered.map((d, i) => {
    if ((d.totals.completed_count || 0) === 0) return '';
    const m = minutes[i];
    const r = Math.min(3.5, 1.5 + Math.sqrt(d.totals.completed_count));
    const label = formatDayLabel(d.date);
    const minTxt = Math.round(m);
    return `<circle cx="${pad + i * stepX}" cy="${yScale(m)}" r="${r.toFixed(1)}" fill="#22d3ee" opacity="0.85"><title>${label}: ${d.totals.completed_count}✓ · ${minTxt}м</title></circle>`;
  }).join('');
  // Today indicator: pulse halo on rightmost dot.
  const todayHalo = ordered.length > 0 && minutes[n - 1] > 0
    ? `<circle cx="${pad + (n - 1) * stepX}" cy="${yScale(minutes[n - 1])}" r="6" fill="none" stroke="#22d3ee" stroke-width="1" opacity="0.4"/>`
    : '';
  // X-axis labels — first, middle, last day.
  const firstLabel = formatDayLabel(ordered[0].date).split(' ')[0];
  const lastLabel = formatDayLabel(ordered[n - 1].date).split(' ')[0];
  let html = '<div class="timeline-sparkline-wrap">';
  html += `<svg class="timeline-sparkline" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">`;
  html += `<polyline points="${points}" fill="none" stroke="#22d3ee" stroke-width="1.5" stroke-linejoin="round" opacity="0.7"/>`;
  html += dots;
  html += todayHalo;
  html += '</svg>';
  html += `<div class="timeline-sparkline-axis muted"><span>${firstLabel}</span><span>минуты/день · ${Math.round(max)}м max</span><span>${lastLabel}</span></div>`;
  html += '</div>';
  return html;
}

document.addEventListener('click', (e) => {
  const btn = e.target.closest('.timeline-range-toggle button[data-timeline-days]');
  if (!btn) return;
  const days = parseInt(btn.getAttribute('data-timeline-days'), 10);
  if (!days || days === timelineCurrentDays) return;
  timelineCurrentDays = days;
  // Reset state search on range change.
  const sel = document.getElementById('timeline-state-search');
  if (sel) sel.value = '';
  const resEl = document.getElementById('timeline-search-result');
  if (resEl) resEl.textContent = '';
  loadTimeline();
});

// Search-by-state — highlight days matching а named_state filter (Chunk —
// closes H. Daily summary «search by state»).
async function applyStateSearch(state) {
  const resEl = document.getElementById('timeline-search-result');
  const sections = document.querySelectorAll('#timeline-body .timeline-day');
  if (!state) {
    sections.forEach(s => s.classList.remove('timeline-day-match', 'timeline-day-dim'));
    if (resEl) resEl.textContent = '';
    return;
  }
  try {
    const r = await fetch(`/api/substrate/search-days?named_state=${encodeURIComponent(state)}&days=${timelineCurrentDays}`);
    const d = await r.json();
    const matchDates = new Set((d.matches || []).map(m => m.date));
    sections.forEach(s => {
      const date = s.getAttribute('data-date');
      if (matchDates.has(date)) {
        s.classList.add('timeline-day-match');
        s.classList.remove('timeline-day-dim');
      } else {
        s.classList.add('timeline-day-dim');
        s.classList.remove('timeline-day-match');
      }
    });
    if (resEl) {
      resEl.textContent = matchDates.size
        ? `найдено ${matchDates.size} из ${d.scanned}`
        : `нет дней в «${state}» (сканировано ${d.scanned})`;
    }
  } catch (e) {
    console.error(e);
  }
}

const timelineStateSearch = document.getElementById('timeline-state-search');
if (timelineStateSearch) {
  timelineStateSearch.addEventListener('change', (e) => {
    applyStateSearch(e.target.value);
  });
}

const timelineBtn = document.getElementById('tasks-timeline-btn');
if (timelineBtn) {
  timelineBtn.addEventListener('click', openTimelineModal);
}

// ── Day planning modal (Chunk 11) — 3-block task distribution ───────────

async function openDayplanModal() {
  const modal = document.getElementById('dayplan-modal');
  if (!modal) return;
  modal.hidden = false;
  const body = document.getElementById('dayplan-body');
  if (body) body.innerHTML = '<div class="muted" style="padding:12px">Загружаем…</div>';
  try {
    const r = await fetch('/api/tasks/day-planning');
    const data = await r.json();
    if (body) body.innerHTML = renderDayplanBody(data);
  } catch (e) {
    if (body) body.innerHTML = '<div class="muted">не загрузилось</div>';
    console.error(e);
  }
}

function renderDayplanBody(data) {
  if (!data || !data.blocks) return '<div class="muted">пусто</div>';
  const total = data.total_selected || 0;
  let html = '';

  // Header summary.
  html += '<div class="dayplan-summary">';
  html += `<span class="chip">${total} task${total === 1 ? '' : 's'} на день</span> `;
  html += `<span class="muted">substrate распределяет по доминирующему contour'у</span>`;
  html += '</div>';

  // Current pressure quick read.
  const p = data.pressure || {};
  const peak = Math.max(p.phys || 0, p.affect || 0, p.cogload || 0);
  const bucket = peak < 0.4 ? 'green' : peak < 0.7 ? 'yellow' : 'red';
  html += `<div class="muted" style="font-size:11px;margin:4px 0 12px">capacity: ${bucket} · sync_regime: ${data.sync_regime}</div>`;

  // Block columns.
  html += '<div class="dayplan-grid">';
  (data.blocks || []).forEach(block => {
    const accentClass = `dayplan-block-${block.preferred_contour}`;
    const hours = `${block.hour_range[0]}–${block.hour_range[1]}`;
    html += `<section class="dayplan-block ${accentClass}">`;
    html += `<header class="dayplan-block-header">`;
    html += `<h3>${block.label_ru}</h3>`;
    html += `<span class="muted">${hours} · ${block.preferred_contour}</span>`;
    html += `</header>`;
    if (block.tasks.length === 0) {
      html += '<div class="dayplan-empty muted">— ничего</div>';
    } else {
      html += '<ul class="dayplan-tasks">';
      block.tasks.forEach(t => {
        const cat = t.category ? ` <span class="muted">[${escapeHtml(t.category)}]</span>` : '';
        const min = t.effective_minutes_est
          ? ` <span class="chip task-eff" style="font-size:10px">~${t.effective_minutes_est}м</span>`
          : (t.base_minutes ? ` <span class="muted">${t.base_minutes}м</span>` : '');
        html += `<li class="dayplan-task">
          <span class="dayplan-task-text">${escapeHtml(t.text)}</span>${cat}${min}
        </li>`;
      });
      html += '</ul>';
    }
    html += '</section>';
  });
  html += '</div>';
  return html;
}

const dayplanBtn = document.getElementById('tasks-dayplan-btn');
if (dayplanBtn) {
  dayplanBtn.addEventListener('click', openDayplanModal);
}

const dayplanClose = document.getElementById('dayplan-close');
if (dayplanClose) {
  dayplanClose.addEventListener('click', () => {
    const m = document.getElementById('dayplan-modal');
    if (m) m.hidden = true;
  });
}

const timelineClose = document.getElementById('timeline-close');
if (timelineClose) {
  timelineClose.addEventListener('click', () => {
    const m = document.getElementById('timeline-modal');
    if (m) m.hidden = true;
  });
}

// ── Распределение — three pieces of one whole (rhythm × load × completion) ──
async function openDistributionModal() {
  const modal = document.getElementById('distribution-modal');
  if (!modal) return;
  modal.hidden = false;
  const body = document.getElementById('dist-body');
  if (body) body.innerHTML = '<div class="muted" style="padding:12px">Считаю…</div>';
  try {
    const d = await (await fetch('/api/tasks/distribution')).json();
    const q = document.getElementById('dist-quality');
    if (q) q.textContent = `качество ${Math.round((d.quality || 0) * 100)}%`;
    if (body) body.innerHTML = renderDistribution(d);
  } catch (e) {
    if (body) body.innerHTML = '<div class="muted">не загрузилось</div>';
    console.error(e);
  }
}

function _distRhythm(rhythm) {
  if (!rhythm.length) return '<div class="muted">нет задач с оценкой минут</div>';
  const W = 560, H = 150, pad = 22, n = rhythm.length;
  const stepX = n > 1 ? (W - 2 * pad) / (n - 1) : 0;
  const maxMin = Math.max(60, ...rhythm.map(r => r.planned_minutes));
  const driveY = v => (H - pad) - v * (H - 2 * pad);
  let bars = '', labels = '';
  rhythm.forEach((r, i) => {
    const cx = pad + i * stepX;
    const bh = (r.planned_minutes / maxMin) * (H - 2 * pad);
    if (bh > 0) bars += `<rect x="${cx - 8}" y="${H - pad - bh}" width="16" height="${bh}" rx="3" fill="rgba(129,140,248,0.32)"><title>${r.weekday} ${r.date.slice(5)}: ${r.planned_minutes} мин</title></rect>`;
    if (n <= 12 || i % 2 === 0) labels += `<text x="${cx}" y="${H - 5}" text-anchor="middle" font-size="9" fill="var(--text-faint)">${r.weekday}</text>`;
  });
  const pts = rhythm.map((r, i) => `${pad + i * stepX},${driveY(r.drive)}`).join(' ');
  return `<svg viewBox="0 0 ${W} ${H}" class="dist-svg" preserveAspectRatio="xMidYMid meet">
      ${bars}<polyline points="${pts}" fill="none" stroke="#fbbf24" stroke-width="2" stroke-linejoin="round"/>${labels}
    </svg>
    <div class="dist-legend"><span style="color:#fbbf24">— драйв (ритм)</span><span style="color:#818cf8">▮ нагрузка задач</span></div>`;
}

function _distContours(c) {
  const names = { phys: 'тело', affect: 'эмоции', cogload: 'голова' };
  const rows = Object.keys(names).filter(k => c[k]).map(k => {
    const v = c[k];
    const over = v.load > v.capacity;
    return `<div class="dist-crow">
      <span class="dist-clabel">${names[k]}</span>
      <div class="dist-cbar"><i style="width:${Math.min(100, v.load * 100).toFixed(0)}%;background:${over ? 'var(--accent-warm)' : 'var(--accent)'}"></i><span class="dist-ccap" style="left:${Math.min(100, v.capacity * 100).toFixed(0)}%" title="ёмкость"></span></div>
      <span class="dist-cval">${v.load.toFixed(2)} / ${v.capacity.toFixed(2)}</span>
    </div>`;
  }).join('');
  return `<div class="dist-contours">${rows}</div>`;
}

function _distCompletion(comp) {
  if (!comp.length) return '<div class="muted">нет данных</div>';
  const W = 560, H = 120, pad = 22, n = comp.length;
  const stepX = (W - 2 * pad) / n;
  const maxC = Math.max(1, ...comp.map(d => d.completed + d.abandoned));
  let bars = '';
  comp.forEach((d, i) => {
    const x = pad + i * stepX + stepX * 0.2, bw = stepX * 0.6;
    const ch = (d.completed / maxC) * (H - 2 * pad);
    const ah = (d.abandoned / maxC) * (H - 2 * pad);
    if (ch > 0) bars += `<rect x="${x}" y="${H - pad - ch}" width="${bw}" height="${ch}" rx="2" fill="#34d399"><title>${d.weekday}: ${d.completed} сделано</title></rect>`;
    if (ah > 0) bars += `<rect x="${x}" y="${H - pad - ch - ah}" width="${bw}" height="${ah}" rx="2" fill="#f87171"><title>${d.abandoned} брошено</title></rect>`;
    bars += `<text x="${x + bw / 2}" y="${H - 5}" text-anchor="middle" font-size="9" fill="var(--text-faint)">${d.weekday}</text>`;
  });
  return `<svg viewBox="0 0 ${W} ${H}" class="dist-svg" preserveAspectRatio="xMidYMid meet">${bars}</svg>
    <div class="dist-legend"><span style="color:#34d399">▮ сделано</span><span style="color:#f87171">▮ брошено</span></div>`;
}

function _distAdherence(adh) {
  const habits = (adh && adh.habits) || [];
  const cons = (adh && adh.constraints) || [];
  if (!habits.length && !cons.length) return '<div class="muted">нет привычек и ограничений</div>';
  let html = '';
  habits.forEach(h => {
    const tr = h.this_week > h.prev_week ? '↑' : h.this_week < h.prev_week ? '↓' : '→';
    html += `<div class="dist-arow">
      <span class="dist-aname">♻ ${escapeHtml(h.text)}${h.schedule ? ` <span class="muted">${escapeHtml(h.schedule)}</span>` : ''}</span>
      <span class="dist-aval">${h.this_week}<span class="muted"> / ${h.prev_week} пред. ${tr}</span></span>
    </div>`;
  });
  cons.forEach(c => {
    const ok = c.violations_week === 0;
    html += `<div class="dist-arow">
      <span class="dist-aname">⛔ ${escapeHtml(c.text)}</span>
      <span class="dist-aval" style="color:${ok ? '#34d399' : '#f87171'}">${ok ? 'соблюдено' : c.violations_week + ' нарушений'}</span>
    </div>`;
  });
  return `<div class="dist-adherence">${html}</div>`;
}

function renderDistribution(d) {
  return `<div class="dist-section">
      <div class="dist-title">Ритм × нагрузка <span class="muted">— задачи ложатся на твою кривую драйва</span></div>
      ${_distRhythm(d.rhythm || [])}
    </div>
    <div class="dist-section">
      <div class="dist-title">Контуры <span class="muted">— нагрузка задач против ёмкости</span></div>
      ${_distContours(d.contours || {})}
    </div>
    <div class="dist-section">
      <div class="dist-title">Выполнение <span class="muted">— задачи за последнюю неделю</span></div>
      ${_distCompletion(d.completion || [])}
    </div>
    <div class="dist-section">
      <div class="dist-title">Следование <span class="muted">— привычки и ограничения за неделю</span></div>
      ${_distAdherence(d.adherence)}
    </div>`;
}

const distributionBtn = document.getElementById('tasks-distribution-btn');
if (distributionBtn) distributionBtn.addEventListener('click', openDistributionModal);

// Refresh 4F chip alongside the substrate-strip refresh cycle (loadGoalsTasks
// already fires on tab switch + action; we hook here for proactive refresh).
const _origLoadGoalsTasks = loadGoalsTasks;
loadGoalsTasks = async function() {
  await _origLoadGoalsTasks();
  refresh4FChip();
  // Refresh category hint so list updates reflect newly absorbed calibration.
  const sel = document.getElementById('task-category');
  if (sel && sel.value) {
    await loadInsights(true);
    renderCategoryHint(sel.value);
  }
};

// Morning briefing (Phase 3f) — regime-driven task selection.
