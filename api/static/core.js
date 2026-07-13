const CHEM_NAMES = ['gain', 'hyst', 'aperture', 'plasticity', 'damping'];
const AUX_NAMES = ['valence', 'agency', 'burnout'];
const STATE_COLORS = {
  flow: '#22d3ee',
  focus: '#3b82f6',
  stable: '#71717a',
  explore: '#a78bfa',
  overload: '#ef4444',
  apathy: '#52525b',
  burnout: '#7f1d1d',
  insight: '#fbbf24',
};

// Per-named_state emoji для substrate-strip (Assistant chunk B). 8 states
// match core.projections.NAMED_STATES.
// Geometric-shape glyphs (BMP Unicode) instead of newer emoji — render
// reliably across all systems including Windows default fonts. Newer
// emoji (🪨 🌫 🥀) showed as ▢ squares on some setups.
const STATE_EMOJI = {
  flow:     '~',    // wave
  stable:   '■',    // solid block
  focus:    '◉',    // bullseye
  explore:  '✱',    // asterisk
  overload: '!',    // alert
  apathy:   '·',    // middle dot
  burnout:  '×',    // cross
  insight:  '◇',    // outlined diamond
};

// Human RU labels for substrate's categorical facets — used in the
// change-window (#strip-changes) и в strip headline. Rules-based, no LLM.
const NAMED_STATE_RU = {
  flow: 'поток', stable: 'ровно', focus: 'фокус', explore: 'поиск',
  overload: 'перегрузка', apathy: 'апатия', burnout: 'выгорание', insight: 'озарение',
};
const REGIME_RU = {
  FLOW: 'поток', REST: 'отдых', PROTECT: 'защита', CONFESS: 'раскрытие',
};
const ZONE_RU = {
  rest: 'покой', light: 'лёгкая', active: 'активная', intense: 'интенсив',
};

// Live «о чём думает substrate» status (Assistant chunks B + wave-UI-fix).
// Surfaces both **event-driven** state и **continuous** wave signal (fix
// для wave UI discretization paradigm leak, см. memory
// `project_wave_discretized_ui_20260515`). Option 3: chat-thread =
// discrete artifacts, strip-meta + avatar = continuous channel.
//
// Cascade (most recent within window wins):
//   - think_iteration SSE → «◊ сходится... N ит.» (LLM convergence)
//   - think_complete SSE  → «◊ сошёлся» (flash)
//   - wave_event recall   → «◊ резонанс: «text»» (cortical recall path)
//   - spontaneous SSE     → «◊ в резонансе: «text»» (z-score outlier)
//   - fall-back: regime-honest tone · live cortical coherence value
const _threadActivity = {
  lastThinkIteration: 0,
  lastIterCount: 0,
  lastThinkComplete: 0,
  lastSpontaneous: 0,
  lastSpontaneousText: '',
  lastWaveRecall: 0,
  lastWaveRecallText: '',
};

// ── Change-window (#strip-changes) ──────────────────────────────────
// Substrate's recent *transitions* + significant *swings*, detected
// client-side by diffing successive state polls. Rules-based, no LLM.
// Categorical facets (named_state / sync_regime / activity_zone) fire on
// any change; energy / capacity fire on band-crossing — so raw-value
// noise is filtered, only meaningful moves surface. Replaces the strip's
// scattered chip-numbers с «что и куда поменялось» (Igor pt #8).
const _changeLog = [];     // newest-first {ts, text, tone}
const _changeWatch = {};   // facet → last categorical/band value
const _CHANGE_LOG_CAP = 12;
const _STRESS_STATES = new Set(['overload', 'burnout', 'apathy']);
const _CALM_STATES = new Set(['flow', 'stable', 'insight']);

function _energyBand(e) {
  if (typeof e !== 'number') return null;
  if (e < 0.3) return 'устал';
  if (e < 0.6) return 'низко';
  if (e < 0.85) return 'норма';
  return 'свежо';
}
function _capacityBand(cap) {
  // worst-contour-wins.
  if (!cap || typeof cap !== 'object') return null;
  let worst = 0;
  for (const k of ['phys', 'affect', 'cogload']) {
    const v = +cap[k];
    if (Number.isFinite(v) && v > worst) worst = v;
  }
  if (worst >= 0.75) return 'перегруз';
  if (worst >= 0.5) return 'на пределе';
  return 'норма';
}
function _pushChange(text, tone) {
  _changeLog.unshift({ ts: Date.now(), text, tone: tone || '' });
  if (_changeLog.length > _CHANGE_LOG_CAP) _changeLog.length = _CHANGE_LOG_CAP;
}

// Diff this state against the last seen; emit human RU change lines.
// First call only seeds the baseline (no spurious changes on load).
function _detectChanges(s) {
  if (!s) return;
  const w = _changeWatch;

  const ns = s.named_state;
  if (ns && w.named_state && w.named_state !== ns) {
    const tone = _STRESS_STATES.has(ns) ? 'bad' : _CALM_STATES.has(ns) ? 'good' : '';
    _pushChange(`${NAMED_STATE_RU[w.named_state] || w.named_state} → ${NAMED_STATE_RU[ns] || ns}`, tone);
  }
  if (ns) w.named_state = ns;

  const rg = s.sync_regime;
  if (rg && w.sync_regime && w.sync_regime !== rg) {
    const tone = rg === 'PROTECT' ? 'bad' : rg === 'FLOW' ? 'good' : '';
    _pushChange(`режим: ${REGIME_RU[w.sync_regime] || w.sync_regime} → ${REGIME_RU[rg] || rg}`, tone);
  }
  if (rg) w.sync_regime = rg;

  const az = s.activity_zone;
  if (az && w.activity_zone && w.activity_zone !== az) {
    const tone = az === 'intense' ? 'bad' : az === 'rest' ? 'good' : '';
    _pushChange(`нагрузка: ${ZONE_RU[w.activity_zone] || w.activity_zone} → ${ZONE_RU[az] || az}`, tone);
  }
  if (az) w.activity_zone = az;

  const al = s.autonomous_life || {};
  const eb = _energyBand(al.energy);
  if (eb && w.energy_band && w.energy_band !== eb) {
    const order = ['устал', 'низко', 'норма', 'свежо'];
    const tone = order.indexOf(eb) < order.indexOf(w.energy_band) ? 'bad' : 'good';
    _pushChange(`энергия: ${w.energy_band} → ${eb}`, tone);
  }
  if (eb) w.energy_band = eb;

  const cb = _capacityBand(s.capacity_pressure);
  if (cb && w.capacity_band && w.capacity_band !== cb) {
    const order = ['норма', 'на пределе', 'перегруз'];
    const tone = order.indexOf(cb) > order.indexOf(w.capacity_band) ? 'bad' : 'good';
    _pushChange(`ёмкость: ${w.capacity_band} → ${cb}`, tone);
  }
  if (cb) w.capacity_band = cb;
}

function _relTime(ts) {
  const ds = Math.max(0, (Date.now() - ts) / 1000);
  if (ds < 45) return 'только что';
  if (ds < 3600) return `${Math.round(ds / 60)} мин назад`;
  return `${Math.round(ds / 3600)} ч назад`;
}

// Header «движение» + «прогноз» — two quiet lines (was a chip pile → «свалка»):
//   движение = last change + what drives balance (the now / recent),
//   прогноз  = where capacity heads (the predictive forecast) on its OWN line,
//             shown only when a contour climbs toward the limit.
// Segments appear only when relevant; color only where urgent. Subordinate to the
// state pill + listening above (living-organism vocab, not a metrics pile).
function _renderMotionLine(s) {
  const el = document.getElementById('header-motion');
  if (!el) return;

  // ── прогноз (predictive) — its own line, shown only when heading to overload.
  // Общий стиль шапки (Igor): без ◊-иконки, без жёлтого/красного — серый, как
  // строка «режим»; срочность несут слова («ускоряется») и сам факт появления.
  const fcEl = document.getElementById('header-forecast');
  let fcHtml = '';
  const f = s && s.capacity_forecast;
  if (f && f.contour) {
    const RU = {phys: 'тело', affect: 'настрой', cogload: 'когнагрузка'};
    const n = f.samples_to_overload;
    const mins = (n != null) ? Math.max(1, Math.round(n)) : null;
    fcHtml =
      `<span class="motion-seg">к пределу ${escapeHtml(RU[f.contour] || f.contour)}` +
      `${mins != null ? ` ~${mins}м` : ''}${f.accelerating ? ' · ускоряется' : ''}</span>`;
  }
  if (fcEl && fcEl._lastHtml !== fcHtml) {
    fcEl._lastHtml = fcHtml;
    fcEl.innerHTML = fcHtml;
    fcEl.toggleAttribute('hidden', !fcHtml);   // collapse the line when empty
  }

  // ── движение — last change + what drives balance.
  const parts = [];
  // 1) последняя смена — latest transition (state / regime / energy / capacity).
  if (_changeLog.length) {
    const c = _changeLog[0];
    parts.push(
      `<span class="motion-seg motion-${c.tone || 'neutral'}">` +
        `${escapeHtml(c.text)}` +
        `<span class="motion-time">${escapeHtml(_relTime(c.ts))}</span>` +
      `</span>`,
    );
  }
  // «ведёт DA↓ …» attribution убран (полировка A, Igor) — слишком техничная
  // строка для лица существа; смена состояний несёт сигнал сама.

  // «всё ровно» only when nothing is moving AND nothing is forecast (else the
  // forecast line carries the signal and this line stays empty/collapsed).
  const html = parts.length
    ? parts.join('<span class="motion-dot">·</span>')
    : (fcHtml ? '' : '<span class="motion-empty">всё ровно</span>');
  // Churn guard (Igor «постоянно мигает»): rebuild only when content changes
  // (incl. relative-time tick) so the line never flickers on every poll.
  if (el._lastHtml === html) return;
  el._lastHtml = html;
  el.innerHTML = html;
  el.toggleAttribute('hidden', !html);          // collapse when empty (forecast-only)
}

function updateThreadStatus(s) {
  if (!s) return;
  const nameEl  = document.getElementById('strip-state-name');
  const metaEl  = document.getElementById('strip-meta');
  if (!nameEl || !metaEl) return;

  const named = s.named_state || '—';
  // Chip-style named_state — color per state (эмодзи-значок убран, Igor pt #2).
  nameEl.textContent = NAMED_STATE_RU[named] || named;
  nameEl.style.color = '';  // clear inline — CSS class drives now
  const STATES = ['flow','stable','focus','explore','overload','apathy','burnout','insight'];
  nameEl.classList.add('chip-named');
  for (const st of STATES) nameEl.classList.remove(`state-${st}`);
  if (STATES.includes(named)) nameEl.classList.add(`state-${named}`);

  // Strip-meta — substrate's voice / posture only. coh band lives в
  // chip-coherence (Row 3 chip), не duplicated here.
  const now = Date.now();
  let meta = '';
  let cls = '';
  if (now - _threadActivity.lastThinkIteration < 2500) {
    const n = _threadActivity.lastIterCount;
    meta = n > 0 ? `converging... ${n} iter` : 'converging...';
    cls = 'is-converging';
  } else if (now - _threadActivity.lastThinkComplete < 3500) {
    meta = 'converged';
    cls = 'is-complete';
  } else {
    // recall / spontaneous НЕ строкой статуса — теперь на мысли-мотыльке у жука
    // (светящийся мотылёк → наведи курсор → текст вспомненного), полировка C.
    meta = 'listening';
  }
  metaEl.textContent = meta;
  metaEl.className = 'strip-meta' + (cls ? ' ' + cls : '');

  // Motion line — last change + what drives balance + where capacity heads,
  // folded into ONE quiet telemetry row (was 3 stacked chips). Full metrics
  // live in the Metrics tab; here it's the substrate's «becoming» glance.
  _detectChanges(s);
  _renderMotionLine(s);
}
let currentTab = 'assistant';
// Breath pacer (coherence breathing OUT) — when on, the avatar breathes at ~6/min
// and locks enlarged; you breathe with the ring. Polar (if connected) measures the
// resulting HRV-coherence rise. Read by drawAvatar + the breath-pacer button.
let _breathPacer = false;
// Tool-search — when ON, free-text chat auto-detects a thinking mode and confirms
// via the banner before running; when OFF, modes are launched only manually from
// the режимы dropdown. Persisted; default OFF (no surprise research cycles).
let _toolSearchOn = (() => { try { return localStorage.getItem('toolSearch') === '1'; } catch (e) { return false; } })();
let goalsCache = [];

// «Метрики» collapses the old Wave / Зеркало / Metrics / Журнал tabs into ONE
// dashboard — selecting it reveals all four sections at once. currentTab stays
// 'metrics'; the per-section live hooks (phase render, cortical poll) now gate
// on 'metrics' too.
const TAB_GROUPS = { metrics: ['metrics', 'wave', 'phase', 'journal'] };
function selectTab(name) {
  currentTab = name;
  const shown = TAB_GROUPS[name] || [name];
  document.querySelectorAll('.tab').forEach(t =>
    t.classList.toggle('active', t.dataset.tab === name)
  );
  document.querySelectorAll('.tab-content').forEach(c => {
    c.toggleAttribute('hidden', !shown.includes(c.dataset.tab));
  });
  if (name === 'goals') { loadGoalsTasks(); loadBriefing(); loadIdeaPool(); }
  if (name === 'metrics') { loadMetrics(); loadWave(); loadPhase(); }
  // Active-task runner — chat mini-panel needs refresh on Assistant tab.
  if (name === 'assistant' && typeof loadActiveTask === 'function') loadActiveTask();
}

// «Действия» — переключатель занятий: в один момент субстрат занят ОДНИМ делом
// (вождение · досягание · радио · …). selectAct только переключает DOM — панельные
// поллеры (voxel.js, radio.js, drive-поллеры interaction.js) сами гейтятся
// ВИДИМОСТЬЮ своей панели, поэтому смена действия глушит чужие потоки без хуков.
let currentAct = (() => { try { return localStorage.getItem('baddleAct') || 'drive'; } catch (e) { return 'drive'; } })();
function selectAct(name) {
  currentAct = name;
  try { localStorage.setItem('baddleAct', name); } catch (e) {}
  document.querySelectorAll('#act-bar .act-btn').forEach(b => b.classList.toggle('active', b.dataset.act === name));
  document.querySelectorAll('.act-panel').forEach(p => p.toggleAttribute('hidden', p.dataset.act !== name));
  // the shared EYE (preview) serves both вождение and зрение — both look; reach/radio hide it
  const eye = document.getElementById('eye-shared');
  if (eye) eye.toggleAttribute('hidden', !(name === 'drive' || name === 'vision'));
}
document.querySelectorAll('#act-bar .act-btn').forEach(b => b.addEventListener('click', () => selectAct(b.dataset.act)));
if (currentAct !== 'drive') selectAct(currentAct);   // восстановить последнее занятие

async function refreshState() {
  try {
    const [stateR, trajR, seR] = await Promise.all([
      fetch('/api/state'),
      fetch('/api/trajectory?limit=100'),
      fetch('/api/sync-error'),
    ]);
    renderState(await stateR.json());
    renderTrajectory((await trajR.json()).trajectory || []);
    renderSyncError(await seR.json());
    if (currentTab === 'goals') await loadGoalsTasks();
  } catch (e) { console.error(e); }
}

function renderSyncError(se) {
  if (!se) return;
  const elF = document.getElementById('sync-F');
  const elBal = document.getElementById('sync-balance');
  if (elF) elF.textContent = typeof se.F === 'number' ? se.F.toFixed(3) : '—';
  if (elBal) elBal.textContent = typeof se.balance === 'number' ? se.balance.toFixed(3) : '—';
}

function escapeHtml(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c =>
    ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

// Rolling-mean smoothing — substrate's adaptive phase noise (33dd68d)
// adds anti-stuck jitter on coherence; raw signal looks jagged. Smooth
// UI-side с window=5 EMA-like для readable trajectory.
function _smoothSeries(vals, window = 5) {
  if (!Array.isArray(vals) || vals.length <= window) return vals;
  const out = vals.slice();
  for (let i = 0; i < vals.length; i++) {
    const start = Math.max(0, i - Math.floor(window / 2));
    const end = Math.min(vals.length, i + Math.ceil(window / 2) + 1);
    let sum = 0, n = 0;
    for (let j = start; j < end; j++) {
      if (typeof vals[j] === 'number') { sum += vals[j]; n++; }
    }
    out[i] = n > 0 ? sum / n : vals[i];
  }
  return out;
}

function renderTrajectory(traj) {
  if (!traj.length) return;
  const W = 400, H = 120;
  const xs = traj.map((_, i) => (i / Math.max(1, traj.length - 1)) * W);
  const series = {
    balance: _smoothSeries(traj.map(p => Math.max(0, Math.min(1.5, p.balance / 1.5)))),
    coherence: _smoothSeries(traj.map(p => p.coherence)),
    valence: _smoothSeries(traj.map(p => p.valence)),
  };
  function toPoints(values) {
    return values.map((v, i) => `${xs[i].toFixed(1)},${(H - v * H).toFixed(1)}`).join(' ');
  }
  const tb = document.getElementById('traj-balance');
  const tc = document.getElementById('traj-coherence');
  const tv = document.getElementById('traj-valence');
  if (tb) tb.setAttribute('points', toPoints(series.balance));
  if (tc) tc.setAttribute('points', toPoints(series.coherence));
  if (tv) tv.setAttribute('points', toPoints(series.valence));

  // Phase R+D sparklines в Wave tab
  renderPhaseSparks(traj);
  // Header sparkline — valence trend (compact view)
  renderHeaderSpark(traj);
}

function renderPhaseSparks(traj) {
  const rLine = document.getElementById('phase-R-spark');
  const dLine = document.getElementById('phase-D-spark');
  if (!rLine && !dLine) return;
  const recent = traj.slice(-60);
  const W = 100, H = 24;
  function mkPoints(getter) {
    return recent.map((p, i) => {
      const x = (i / Math.max(1, recent.length - 1)) * W;
      const v = getter(p);
      const y = H - Math.max(0, Math.min(1, v)) * (H - 4) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
  }
  if (rLine) rLine.setAttribute('points', mkPoints(p => p.coherence ?? 0));
  if (dLine) dLine.setAttribute('points', mkPoints(p => p.distinctness ?? 0));
}

function renderHeaderSpark(traj) {
  const line = document.getElementById('hdr-spark-line');
  if (!line || !traj.length) return;
  const W = 120, H = 24;
  const recent = traj.slice(-40);  // last 40 ticks
  const points = recent.map((p, i) => {
    const x = (i / Math.max(1, recent.length - 1)) * W;
    const v = Math.max(0, Math.min(1, p.valence));
    const y = H - v * (H - 4) - 2;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  line.setAttribute('points', points);
}

function renderBar(name, val, posterior, klass) {
  const fillWidth = Math.max(0, Math.min(1, val)) * 100;
  const postStr = posterior
    ? `μ=${posterior.mean.toFixed(2)} σ²=${posterior.variance.toFixed(3)} n=${posterior.evidence}`
    : '';
  return `
    <div class="bar">
      <span class="bar-label">${name}</span>
      <div class="bar-track"><div class="bar-fill ${klass}" style="width:${fillWidth}%"></div></div>
      <span class="bar-value">${val.toFixed(2)}</span>
      <span class="bar-posterior">${postStr}</span>
    </div>`;
}

// V1-style resonator cone (ported from v1/static/js/cone_live.js, Igor) —
// gradient fill + state color + glow apex. Общий для Wave «Resonator field»
// и Metrics «Resonator quality». БЕЗ CSS filter (screenshot-rasterizer-safe):
// glow = translucent halo circles, не drop-shadow.
