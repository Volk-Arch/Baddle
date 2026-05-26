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
  // worst-contour-wins, matches pressureColor thresholds.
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
    _pushChange(`состояние: ${NAMED_STATE_RU[w.named_state] || w.named_state} → ${NAMED_STATE_RU[ns] || ns}`, tone);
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
  const fcEl = document.getElementById('header-forecast');
  let fcHtml = '';
  const f = s && s.capacity_forecast;
  if (f && f.contour) {
    const RU = {phys: 'тело', affect: 'настрой', cogload: 'когнагрузка'};
    const n = f.samples_to_overload;
    const mins = (n != null) ? Math.max(1, Math.round(n)) : null;
    const tone = (f.accelerating || (mins != null && mins <= 5)) ? 'bad' : 'warn';
    fcHtml =
      `<span class="motion-seg motion-${tone}">◊ к пределу ${escapeHtml(RU[f.contour] || f.contour)}` +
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
        `<span class="motion-arrow">→</span>${escapeHtml(c.text)}` +
        `<span class="motion-time">${escapeHtml(_relTime(c.ts))}</span>` +
      `</span>`,
    );
  }
  // 2) что ведёт баланс — attribution, only out of the corridor (else quiet).
  const ab = s && (s.attribution || {}).balance;
  if (ab && ab.dominant_axis && ab.band !== 'норма') {
    const arrow = (+ab.dominant_value >= 0.5) ? '↑' : '↓';
    const tone = ab.band === 'спад' ? 'bad' : 'warn';
    parts.push(
      `<span class="motion-seg motion-${tone}">ведёт ${escapeHtml(ab.dominant_axis)}${arrow}` +
      ` <span class="motion-sub">${escapeHtml(ab.band)}</span></span>`,
    );
  }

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
  } else if (now - _threadActivity.lastWaveRecall < 5000
             && _threadActivity.lastWaveRecallText) {
    const snippet = _threadActivity.lastWaveRecallText.slice(0, 70);
    meta = `resonance: «${snippet}»`;
    cls = 'is-resonance';
  } else if (now - _threadActivity.lastSpontaneous < 6000
             && _threadActivity.lastSpontaneousText) {
    const snippet = _threadActivity.lastSpontaneousText.slice(0, 70);
    meta = `recall: «${snippet}»`;
    cls = 'is-resonance';
  } else {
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

function selectTab(name) {
  currentTab = name;
  document.querySelectorAll('.tab').forEach(t =>
    t.classList.toggle('active', t.dataset.tab === name)
  );
  document.querySelectorAll('.tab-content').forEach(c => {
    if (c.dataset.tab === name) c.removeAttribute('hidden');
    else c.setAttribute('hidden', '');
  });
  if (name === 'goals') { loadGoalsTasks(); loadBriefing(); loadIdeaPool(); }
  if (name === 'wave') loadWave();
  if (name === 'phase') loadPhase();
  if (name === 'metrics') loadMetrics();
  // Active-task runner — chat mini-panel needs refresh on Assistant tab.
  if (name === 'assistant' && typeof loadActiveTask === 'function') loadActiveTask();
}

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
  const elPe = document.getElementById('sync-pe-mean');
  const elBal = document.getElementById('sync-balance');
  const elLine = document.getElementById('sync-pe-line');
  if (elF) elF.textContent = typeof se.F === 'number' ? se.F.toFixed(3) : '—';
  if (elPe) elPe.textContent = typeof se.pe_mean === 'number' ? se.pe_mean.toFixed(3) : '—';
  if (elBal) elBal.textContent = typeof se.balance === 'number' ? se.balance.toFixed(3) : '—';
  if (!elLine) return;
  const peRaw = se.pe_recent || [];
  if (!peRaw.length) { elLine.setAttribute('points', ''); return; }
  const pe = _smoothSeries(peRaw, 5);  // ditto for PE — substrate adaptive noise
  const W = 200, H = 40;
  const maxPe = Math.max(0.001, ...pe);
  const points = pe.map((v, i) => {
    const x = (i / Math.max(1, pe.length - 1)) * W;
    const y = H - (v / maxPe) * (H - 4) - 2;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  elLine.setAttribute('points', points);
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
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
const _NS_SVG = 'http://www.w3.org/2000/svg';
function _coneEl(tag, attrs) {
  const e = document.createElementNS(_NS_SVG, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
}
// opts: aperture 0..1 (раствор) · length 0..1 · valence -1..1 (наклон apex) ·
// state (named_state → цвет) · gamma 0.3..2 (сила свечения). SVG viewBox 0 0 200 200.
function _drawResonatorCone(svg, opts) {
  if (!svg) return;
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const aperture = Math.max(0, Math.min(1, opts.aperture != null ? opts.aperture : 0.5));
  const lengthF = Math.max(0, Math.min(1, opts.length != null ? opts.length : 0.7));
  const valence = Math.max(-1, Math.min(1, opts.valence || 0));
  const gamma = Math.max(0.3, Math.min(2, opts.gamma != null ? opts.gamma : 1));
  const color = STATE_COLORS[opts.state] || '#3b82f6';
  const size = 200, cx = size / 2;
  const apexX = cx + valence * size * 0.10;
  const apexY = size * 0.20;
  const halfRad = (8 + aperture * 44) * Math.PI / 180;   // 8°..52°
  const len = size * 0.84 * (0.45 + lengthF * 0.45);
  const baseY = apexY + len;
  const spread = len * Math.tan(halfRad);
  const uid = svg.id || 'cone';

  const defs = _coneEl('defs', {});
  const grad = _coneEl('linearGradient', { id: `${uid}-grad`, x1: '0.5', y1: '0', x2: '0.5', y2: '1', gradientUnits: 'objectBoundingBox' });
  grad.appendChild(_coneEl('stop', { offset: '0%', 'stop-color': color, 'stop-opacity': '0.85' }));
  grad.appendChild(_coneEl('stop', { offset: '55%', 'stop-color': color, 'stop-opacity': '0.22' }));
  grad.appendChild(_coneEl('stop', { offset: '100%', 'stop-color': color, 'stop-opacity': '0.04' }));
  defs.appendChild(grad);
  const rg = _coneEl('radialGradient', { id: `${uid}-aura`, cx: '50%', cy: '50%', r: '50%' });
  rg.appendChild(_coneEl('stop', { offset: '0%', 'stop-color': color, 'stop-opacity': (0.30 * gamma).toFixed(2) }));
  rg.appendChild(_coneEl('stop', { offset: '100%', 'stop-color': color, 'stop-opacity': '0' }));
  defs.appendChild(rg);
  svg.appendChild(defs);

  const auraR = 26 + gamma * 16;
  svg.appendChild(_coneEl('circle', { cx: apexX.toFixed(1), cy: apexY.toFixed(1), r: auraR.toFixed(1), fill: `url(#${uid}-aura)` }));
  svg.appendChild(_coneEl('path', {
    d: `M${apexX.toFixed(1)},${apexY.toFixed(1)} L${(cx - spread).toFixed(1)},${baseY.toFixed(1)} L${(cx + spread).toFixed(1)},${baseY.toFixed(1)} Z`,
    fill: `url(#${uid}-grad)`, stroke: color, 'stroke-width': '1.6', 'stroke-linejoin': 'round',
  }));
  const dotR = 2.5 + gamma * 1.6;
  svg.appendChild(_coneEl('circle', { cx: apexX.toFixed(1), cy: apexY.toFixed(1), r: (dotR * 2.4).toFixed(1), fill: color, opacity: '0.18' }));
  svg.appendChild(_coneEl('circle', { cx: apexX.toFixed(1), cy: apexY.toFixed(1), r: dotR.toFixed(1), fill: color }));
}

function renderCone(s) {
  const svg = document.getElementById('cone-svg');
  const aperture = (s.chem && typeof s.chem[2] === 'number') ? s.chem[2] : 0.5;
  const valence0 = (s.aux && typeof s.aux[0] === 'number') ? s.aux[0] : 0.5;
  if (svg) {
    _drawResonatorCone(svg, {
      aperture,
      length: 0.45 + (typeof s.coherence_R === 'number' ? s.coherence_R : 0.5) * 0.5,
      valence: valence0 * 2 - 1,
      state: s.named_state,
      gamma: Math.max(0.4, Math.min(2, s.balance || 1)),
    });
  }
  const label = document.getElementById('cone-label');
  if (label) {
    label.textContent =
      `${s.named_state} · aperture ${aperture.toFixed(2)} · valence ${valence0.toFixed(2)}`;
  }
  const meta = document.getElementById('cone-meta');
  if (meta) meta.textContent = `balance ${(s.balance || 0).toFixed(2)}`;
}

// ── W coupling heatmap ──────────────────────────────────────────────

const W_LABELS = [
  'gain', 'hyst', 'aper', 'plast', 'damp',
  'val', 'agen', 'burn',
  'br-c', 'hr-c', 'tp-c', 'br-s', 'hr-s', 'tp-s',
];

async function loadCouplings() {
  try {
    const r = await fetch('/api/couplings');
    const d = await r.json();
    renderWHeatmap(d.w || []);
  } catch (e) { console.error(e); }
}

// Persist previous W snapshot so we can highlight cells that changed since
// last poll — Hebbian deltas are tiny per tick, invisible without delta viz.
let _prevW = null;

function renderWHeatmap(W) {
  const cells = document.getElementById('w-cells');
  const labels = document.getElementById('w-labels');
  if (!cells || !W.length) return;
  const N = W.length;
  const M = 240;
  const offset = 30;
  const cellSize = M / N;
  let maxAbs = 0.001;
  for (const row of W) for (const v of row) {
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  }
  // Compute change magnitudes vs previous snapshot — gold overlay rect on
  // top-K changed cells. Hebbian update lr~1e-5 produces |Δ|~1e-5 per tick;
  // 1-2s between polls → ~5e-5 / cell at most. Scale relative threshold.
  let maxDelta = 0;
  const deltas = [];
  if (_prevW && _prevW.length === N) {
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const dv = Math.abs((W[i][j] || 0) - (_prevW[i]?.[j] || 0));
        deltas.push({i, j, d: dv});
        if (dv > maxDelta) maxDelta = dv;
      }
    }
  }
  let cellsHtml = '';
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const v = W[i][j];
      const ratio = Math.max(-1, Math.min(1, v / maxAbs));
      let color;
      if (Math.abs(ratio) < 0.05) {
        color = '#1a1f30';
      } else if (ratio > 0) {
        const a = Math.abs(ratio);
        color = `rgba(52, 211, 153, ${a.toFixed(2)})`;
      } else {
        const a = Math.abs(ratio);
        color = `rgba(248, 113, 113, ${a.toFixed(2)})`;
      }
      const x = offset + j * cellSize;
      const y = offset + i * cellSize;
      cellsHtml += `<rect class="w-cell" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${cellSize.toFixed(2)}" height="${cellSize.toFixed(2)}" fill="${color}"><title>${W_LABELS[i]}↔${W_LABELS[j]}: ${v.toFixed(3)}</title></rect>`;
    }
  }
  // Top-5 most-changed cells — gold pulse overlay (visible Hebbian update)
  if (maxDelta > 0) {
    deltas.sort((a, b) => b.d - a.d);
    for (let k = 0; k < Math.min(5, deltas.length); k++) {
      const d = deltas[k];
      if (d.d < maxDelta * 0.3) break;
      const x = offset + d.j * cellSize;
      const y = offset + d.i * cellSize;
      const strength = Math.min(1, d.d / maxDelta);
      cellsHtml += `<rect class="w-cell-pulse" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${cellSize.toFixed(2)}" height="${cellSize.toFixed(2)}" fill="none" stroke="#fbbf24" stroke-width="0.8" opacity="${strength.toFixed(2)}"><title>Δ ${d.d.toFixed(5)}</title></rect>`;
    }
  }
  cells.innerHTML = cellsHtml;
  // Snapshot for next delta compute
  _prevW = W.map(row => row.slice());

  if (labels) {
    let labelsHtml = '';
    for (let i = 0; i < N; i++) {
      const cx = offset + i * cellSize + cellSize / 2;
      const cy = offset + i * cellSize + cellSize / 2;
      labelsHtml += `<text x="${(offset - 4).toFixed(1)}" y="${(cy + 3).toFixed(1)}" fill="#71717a" font-size="7" text-anchor="end">${W_LABELS[i]}</text>`;
      labelsHtml += `<text x="${cx.toFixed(1)}" y="${(offset - 4).toFixed(1)}" fill="#71717a" font-size="7" text-anchor="middle">${W_LABELS[i]}</text>`;
    }
    labels.innerHTML = labelsHtml;
  }
}

// ── Neurochem radar pentagon ────────────────────────────────────────

const CHEM_AXIS_NAMES_RADAR = ['DA', '5HT', 'NE', 'ACh', 'GABA'];

function renderNeurochemRadar(s) {
  const userPoly = document.getElementById('radar-user');
  if (!userPoly) return;
  const frame = document.getElementById('radar-frame');
  const mid = document.getElementById('radar-mid');
  const inner = document.getElementById('radar-inner');
  const priorPoly = document.getElementById('radar-prior');
  const labels = document.getElementById('radar-labels');

  const R = 90;  // outer radius
  const N = 5;
  function polyAt(values) {
    return values.map((v, i) => {
      const angle = -Math.PI / 2 + (2 * Math.PI / N) * i;
      const r = v * R;
      const x = Math.cos(angle) * r;
      const y = Math.sin(angle) * r;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
  }

  // Reference frames at 1.0, 0.5, 0.25
  frame.setAttribute('points', polyAt([1, 1, 1, 1, 1]));
  mid.setAttribute('points', polyAt([0.5, 0.5, 0.5, 0.5, 0.5]));
  inner.setAttribute('points', polyAt([0.25, 0.25, 0.25, 0.25, 0.25]));

  const user = (s.chem || []).slice(0, 5);
  userPoly.setAttribute('points', polyAt(user));

  // Posterior means from s.posteriors
  const post = s.posteriors || {};
  const priorVals = [
    post.gain?.mean ?? 0.5,
    post.hyst?.mean ?? 0.5,
    post.aperture?.mean ?? 0.5,
    post.plasticity?.mean ?? 0.5,
    post.damping?.mean ?? 0.5,
  ];
  priorPoly.setAttribute('points', polyAt(priorVals));

  // Labels at outer corners
  if (labels) {
    labels.innerHTML = CHEM_AXIS_NAMES_RADAR.map((name, i) => {
      const angle = -Math.PI / 2 + (2 * Math.PI / N) * i;
      const x = Math.cos(angle) * (R + 14);
      const y = Math.sin(angle) * (R + 14);
      return `<text x="${x.toFixed(1)}" y="${(y + 3).toFixed(1)}" fill="#a1a1aa" font-size="10" text-anchor="middle" font-weight="500">${name}</text>`;
    }).join('');
  }
}

// Personality radar — 6 bipolar scales. Each axis reads from
// `s.radar_scales[ax.key]` (single read path; runtime.state_snapshot
// composes the dict from precision_scales + direct projections). Missing
// key → placeholder render with `note`.
// См. memory/project_personality_radar_axes_20260515. Labels are
// personality-style; clinical terms forbidden in UI per
// feedback_adhd_modeling + precision_map docstring «direction shift, not
// diagnosis».
const PERSONALITY_AXES = [
  { key: 'truth_source',
    label: 'A · Концептуалист ↔ Сенсорик',
    left:  { text: 'Концептуалист', sub: 'priors доминируют' },
    right: { text: 'Сенсорик', sub: 'сигналы доминируют' } },
  { key: 'tpn_dmn',
    label: 'B · Поглощённость ↔ Свободный поиск',
    left:  { text: 'Поглощённость задачей', sub: 'TPN bias' },
    right: { text: 'Свободный поиск', sub: 'DMN bias' },
    note: 'нужен metric DMN-dwell + task-hold' },
  { key: 'engagement',
    label: 'C · Активность ↔ Покой',
    left:  { text: 'Активность', sub: 'Σ precision high' },
    right: { text: 'Покой', sub: 'precision flat' } },
  { key: 'agency',
    label: 'D · Своя ось ↔ Внешняя',
    left:  { text: 'Свои приоритеты', sub: 'self-driven' },
    right: { text: 'Внешняя ось', sub: 'other-driven' },
    note: 'wire pending' },
  { key: 'focus',
    label: 'E · Фокус ↔ Многомерность',
    left:  { text: 'Фокус', sub: 'узкий конус (Q high)' },
    right: { text: 'Многомерность', sub: 'широкий спектр (Q low)' } },
  { key: 'tempo',
    label: 'F · Стабильный темп ↔ Спайки',
    left:  { text: 'Стабильный темп', sub: 'tonic' },
    right: { text: 'Спайки', sub: 'phasic' },
    note: 'HRV frequency_regime — derive bipolar' },
];

function renderPersonalityRadar(s) {
  const root = document.getElementById('personality-scales');
  if (!root) return;
  const scales = s.radar_scales || {};
  root.innerHTML = PERSONALITY_AXES.map((ax) => {
    return renderPersonalityAxis(ax, scales[ax.key] || null);
  }).join('');
}

function renderPersonalityAxis(ax, live) {
  if (!live) {
    return `
      <div class="personality-axis pending">
        <div class="axis-header">
          <span class="axis-label">${ax.label}</span>
          <span class="axis-note muted">${escapeHtml(ax.note || 'TBD')}</span>
        </div>
        <div class="axis-bar">
          <span class="pole left muted">${ax.left.text}</span>
          <div class="bar-track"><div class="bar-center"></div></div>
          <span class="pole right muted">${ax.right.text}</span>
        </div>
      </div>`;
  }
  const position = typeof live.position === 'number' ? live.position : 0;
  // position [-1, +1] → marker offset [0, 100]%
  const markerLeftPct = ((position + 1) / 2) * 100;
  const dominantSide = live.dominant_side || 'balanced';
  const advice = live.advice || '';
  // Trait/state split: optional faded backdrop marker at trait_position
  // (slow personality baseline) — state dot orbits around it. Only
  // present for A/D/E per memory project_personality_radar_axes.
  let traitMarker = '';
  if (typeof live.trait_position === 'number') {
    const traitLeftPct = ((live.trait_position + 1) / 2) * 100;
    traitMarker = `<div class="bar-trait-marker" style="left:${traitLeftPct.toFixed(1)}%" title="Личная база (trait): ${live.trait_position.toFixed(2)}"></div>`;
  }
  return `
    <div class="personality-axis live" title="${escapeHtml(advice)}">
      <div class="axis-header">
        <span class="axis-label">${ax.label}</span>
        <span class="axis-position ${dominantSide}">${position.toFixed(2)}</span>
      </div>
      <div class="axis-bar">
        <span class="pole left ${dominantSide === 'left' ? 'active' : ''}">
          ${ax.left.text}<span class="pole-sub muted">${ax.left.sub}</span>
        </span>
        <div class="bar-track">
          <div class="bar-center"></div>
          ${traitMarker}
          <div class="bar-marker ${live.balanced ? 'balanced' : ''}" style="left:${markerLeftPct.toFixed(1)}%"></div>
        </div>
        <span class="pole right ${dominantSide === 'right' ? 'active' : ''}">
          ${ax.right.text}<span class="pole-sub muted">${ax.right.sub}</span>
        </span>
      </div>
    </div>`;
}

const CHIP_TOOLTIPS = {
  named_state: {
    flow: 'flow — DA·NE high, 5HT·GABA low — sustained engagement',
    focus: 'focus — moderate-high activation, narrowed attention',
    stable: 'stable — baseline, no strong direction',
    explore: 'explore — high plasticity, low hyst, learning mode',
    overload: 'overload — too much activation, capacity exceeded',
    apathy: 'apathy — low activation, low arousal',
    burnout: 'burnout — depleted DA, high 5HT/GABA',
    insight: 'insight — pump/scout consolidation moment',
  },
  activity_zone: {
    rest: 'rest — chem sum < 1.8 (parasympathetic baseline)',
    light: 'light — chem sum 1.8-2.5 (normal awake)',
    active: 'active — chem sum 2.5-3.2 (engaged work)',
    intense: 'intense — chem sum > 3.2 (sustained high arousal)',
  },
  origin: {
    user_input: 'user_input — last update от chat message',
    sensor: 'sensor — last update от sensor reading',
    hrv: 'hrv — last update от HRV stream',
    autonomous: 'autonomous — last update от scout/pump/collapse',
    feedback: 'feedback — last update от user accept/reject',
    decay: 'decay — no input for >60s, drifting',
    init: 'init — system just started',
  },
  dominant_loop: {
    R1_Flow: 'R1_Flow — active productive flow',
    R2_Stress: 'R2_Stress — aroused / reactive (overload, short_wave)',
    B1_Homeostasis: 'B1_Homeostasis — the default stable attractor',
    B3_Recovery: 'B3_Recovery — winding down (rest, burnout)',
  },
};

function chipTooltip(category, value) {
  const tt = CHIP_TOOLTIPS[category];
  if (!tt) return value;
  return tt[value] || `${category}: ${value}`;
}

const REGIME_DECOR = {
  FLOW: { icon: '🌊', label: 'FLOW', tip: 'пассивный резонанс — substrate усиливает волну' },
  REST: { icon: '💤', label: 'REST', tip: 'низкая активация обоих контуров' },
  PROTECT: { icon: '🛡', label: 'PROTECT', tip: 'counter-wave — substrate инвертирует хаос' },
  CONFESS: { icon: '🙏', label: 'CONFESS', tip: 'substrate тормозит, фаза к юзеру' },
};

// Capacity pressure → color: low (green) → amber → red (high). Phase 3e.
function pressureColor(p) {
  const v = Math.max(0, Math.min(1, p || 0));
  if (v < 0.4) return '#34d399';   // green — headroom
  if (v < 0.7) return '#fbbf24';   // amber — filling up
  return '#f87171';                // red — pressured
}

function renderChips(s) {
  const cur = s.curiosity || {};
  const curScore = typeof cur.score === 'number' ? `${Math.round(cur.score * 100)}%` : '—';
  const curMeta = `idle ${Math.round(cur.idle_seconds || 0)}s · ${cur.explore_count || 0} explored`;

  // Regime chip — decorated с icon + label + className
  const regime = s.sync_regime || 'FLOW';
  const regEl = document.getElementById('chip-sync-regime');
  if (regEl) {
    const dec = REGIME_DECOR[regime] || REGIME_DECOR.FLOW;
    regEl.textContent = `${dec.icon} ${dec.label}`;
    regEl.title = dec.tip;
    regEl.classList.remove('regime-flow', 'regime-rest', 'regime-protect', 'regime-confess');
    regEl.classList.add(`regime-${regime.toLowerCase()}`);
  }

  // Pattern health — render as percentage с цветом по value
  const phEl = document.getElementById('chip-pattern-health');
  if (phEl) {
    const ph = typeof s.pattern_health === 'number' ? s.pattern_health : 1.0;
    phEl.textContent = `${Math.round(ph * 100)}%`;
    phEl.title = `pattern_health = ${ph.toFixed(3)} · Hebbian lr scaled by this`;
  }

  // Outcome success_rate
  const srEl = document.getElementById('chip-success-rate');
  if (srEl && s.outcome) {
    const sr = s.outcome.success_rate || 0;
    const total = (s.outcome.completed || 0) + (s.outcome.missed || 0);
    srEl.textContent = total > 0 ? `${Math.round(sr * 100)}%` : '—';
    srEl.title = `${s.outcome.completed || 0} done · ${s.outcome.missed || 0} missed · ${s.outcome.active || 0} active`;
  }

  // Capacity pressure dots — phys / affect / cogload (Phase 3e)
  const cap = s.capacity_pressure || {};
  for (const contour of ['phys', 'affect', 'cogload']) {
    const dot = document.querySelector(
      `#chip-capacity .cap-dot[data-contour="${contour}"]`,
    );
    if (!dot) continue;
    const p = typeof cap[contour] === 'number' ? cap[contour] : 0;
    dot.style.background = pressureColor(p);
    dot.title = `${contour}: ${Math.round(p * 100)}% pressure`;
  }

  const chips = [
    ['chip-named-state', 'named_state', s.named_state],
    ['chip-activity-zone', 'activity_zone', s.activity_zone],
    ['chip-origin', 'origin', s.origin],
    ['chip-horizon', 'horizon', s.horizon],
    ['chip-curiosity', 'curiosity', curScore, curMeta],
    ['chip-dominant-loop', 'dominant_loop', s.dominant_loop],
  ];
  for (const [id, category, value, tooltipExtra] of chips) {
    const el = document.getElementById(id);
    if (!el || value === undefined) continue;
    el.textContent = value;
    el.title = tooltipExtra || chipTooltip(category, value);
  }
}

// Sync the avatar-legend swatches to the avatar's LIVE colors (named_state hue /
// valence drive core·ring·halo·heart; cortical dots are E cyan / I coral) so the
// legend matches what's actually on screen. Cheap; called per poll.
function _syncLegendColors() {
  const legend = document.querySelector('.avatar-legend');
  if (!legend) return;
  const keys = legend.querySelectorAll('.al-key');
  if (keys.length < 5) return;
  const sc = id => { const el = document.getElementById(id); return (el && el.style.color) || ''; };
  const heartEl = document.getElementById('avatar-heart');
  const dotEl = document.querySelector('#avatar-cortical-dots circle');
  const cols = [
    sc('avatar-core'),                                   // ядро
    sc('avatar-breath-ring'),                            // кольцо
    heartEl ? (heartEl.getAttribute('fill') || '') : '', // сердце
    sc('avatar-halo'),                                   // гало
    dotEl ? (dotEl.getAttribute('fill') || '') : '',     // точки
  ];
  keys.forEach((k, i) => { if (cols[i]) k.style.color = cols[i]; });
}

function renderState(s) {
  // Phase-space trajectory accumulation — every state poll feeds projection
  // (cheap no-op when basis not yet fetched / no chem field).
  try { _phasePushPoint(s); } catch (e) { /* trajectory non-critical */ }

  // Substrate's «sense of time» — decoded от 3 timewaves (v1 parity).
  // named_state + balance — moved к substrate-strip ниже, header label
  // shows только clock + tick (no duplication).
  const clk = s.clock ? `${s.clock.clock_str} ${s.clock.day_str} · ` : '';
  document.getElementById('state-label').textContent =
    `${clk}tick ${s.tick}`;

  updateAvatarTargets(s);
  renderChips(s);
  updateThreadStatus(s);
  _syncLegendColors();
  renderGoalsCapacityStrip(s);
  renderMetricsTree(s);
  renderInfluence(s);
  renderWaveQuality(s);
  renderSpectrum(s);
  renderFragility(s);
  renderInputTone(s);
  renderIdentity(s);
  renderInputSurprise(s);

  // Audio — substrate's chem axes modulate filter/master, recent events
  // trigger pings. Cortical bank updates separately в loadCortical*.
  if (window.__baddleAudio && window.__baddleAudio.running) {
    window.__baddleAudio.updateState(s);
    window.__baddleAudio.pushEvents(s.recent_events || []);
  }

  const hrvFlag = s.hrv_sim_enabled ? `· HRV ${s.hrv_buffer}` : '';
  // #counts больше нет в UI (метрики переехали в Metrics tree) — guard.
  const countsEl = document.getElementById('counts');
  if (countsEl) countsEl.textContent =
    `graph: ${s.graph_nodes} · phase mem: ${s.phase_memory} · dispatched: ${s.dispatcher_signals.committed_total} · cw active: ${s.counter_wave_active} ${hrvFlag}`;

  const hrvBtn = document.getElementById('hrv-sim-btn');
  if (hrvBtn) {
    hrvBtn.textContent = s.hrv_sim_enabled ? '■ HRV sim' : '▶ HRV sim';
    hrvBtn.classList.toggle('active', s.hrv_sim_enabled);
  }

  renderCone(s);
  renderNeurochemRadar(s);
  renderPersonalityRadar(s);

  const chem = document.getElementById('chem-bars');
  if (chem) chem.innerHTML = CHEM_NAMES.map((n, i) => renderBar(n, s.chem[i], s.posteriors[n], '')).join('');

  const aux = document.getElementById('aux-bars');
  if (aux) aux.innerHTML = AUX_NAMES.map((n, i) => renderBar(n, s.aux[i], s.posteriors[n], 'aux')).join('');

  const evtList = document.getElementById('events-list');
  if (evtList) {
    evtList.innerHTML = '';
    for (const e of (s.recent_events || []).slice().reverse()) {
      const li = document.createElement('li');
      li.className = `event event-${e.kind}`;
      li.innerHTML = `<span>${e.kind}</span><span>t=${e.ts.toFixed(1)} · coh=${e.coherence.toFixed(2)}</span>`;
      evtList.appendChild(li);
    }
    if (!s.recent_events || !s.recent_events.length) {
      evtList.innerHTML = '<li style="color:#52525b; padding:8px">(no events yet)</li>';
    }
  }
}

async function tick(n) {
  try {
    const r = await fetch('/api/tick', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({n}),
    });
    renderState(await r.json());
    const [trajR, seR] = await Promise.all([
      fetch('/api/trajectory?limit=200'),
      fetch('/api/sync-error'),
    ]);
    const traj = (await trajR.json()).trajectory || [];
    renderTrajectory(traj);
    renderSyncError(await seR.json());
    // Refresh per-tab content
    if (currentTab === 'wave') loadWave();
    if (currentTab === 'metrics') loadMetrics();
  } catch (e) { console.error(e); }
}

// Wave-only mode toggle — persistent via localStorage. When on,
// /api/chat skips LLM, response = resonance items как substrate's
// «голос». Pure wave dialog — substrate quotes its own memory.
let waveOnlyMode = localStorage.getItem('baddle_wave_only') === '1';

function syncWaveOnlyButton() {
  const btn = document.getElementById('wave-only-toggle');
  if (!btn) return;
  btn.classList.toggle('is-on', waveOnlyMode);
  btn.title = waveOnlyMode
    ? 'Волновой режим: substrate отвечает резонансом, без LLM'
    : 'LLM режим — кликни чтобы переключиться в волновой';
}

function toggleWaveOnly() {
  waveOnlyMode = !waveOnlyMode;
  localStorage.setItem('baddle_wave_only', waveOnlyMode ? '1' : '0');
  syncWaveOnlyButton();
  // Sync server-side flag — gates ALL LLM activity (chat + autonomic
  // background triggers like DMN scout / REM emotional / G4 wave probe).
  fetch('/api/wave-mode', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({enabled: waveOnlyMode}),
  }).catch(e => console.error('wave-mode sync failed', e));
}

async function sendChat(text, opts) {
  opts = opts || {};
  setResponsePending(text);
  // User-side ripple — wave going INTO substrate (cyan)
  try { triggerAvatarChatRipple('in'); } catch (e) {}
  try {
    const body = {text, wave_only: waveOnlyMode};
    if (opts.preferChat) body.prefer_chat = true;
    try { const _cad = _consumeCadence(); if (_cad) body.cadence = _cad; } catch (e) {}
    const r = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    // Substrate-side ripple — fire on ANY response (success OR error),
    // substrate has processed and replied. Color same gold к visually
    // distinguish от incoming cyan.
    try { triggerAvatarChatRipple('out'); } catch (e) {}
    if (d.error) {
      renderResponse('⚠ ' + d.error, null);
      return;
    }
    renderResponse(d.response, d.response_id, !!d.wave_only, d.wave_resonance_items || []);
    // Convergence ack — strip-meta «◊ сошёлся» fires already via the
    // think_complete SSE; no need for separate UI element. Same для
    // intent (task/observation → workspace draft bubble appears в the
    // thread via workspace_draft SSE → loadChatThread refresh).
    // Trigger memory ghost if resonance fired — visual «substrate recalled»
    if (d.wave_resonance && d.wave_resonance.length > 0) {
      const firstLine = d.wave_resonance[0]
        .replace(/^\s*[•·\-]\s*/, '')
        .trim()
        .slice(0, 40);
      triggerMemoryGhost(firstLine || 'отозвалось');
    }
    // Substrate's own voice — formant synth, same function as the cochlear
    // path it hears through (symmetric one-function-for-text-and-audio).
    // Skip empty / wave-only replies. Mute via audio-toggle or the
    // audio-ch-voices mixer slider; respects both.
    try {
      if (d.response && !d.wave_only) playSubstrateVoice(d.response);
    } catch (e) {}
    if (d.state) renderState(d.state);
  } catch (e) {
    renderResponse('⚠ ' + e.message, null);
  }
}

function setResponsePending(userText) {
  // Pending ack — slot above chat-thread says «◊ baddle думает на...»
  // while server processes. Chat reply lands в the thread as a bubble
  // when /api/chat returns (renderResponse → loadChatThread).
  const slot = document.getElementById('response-meta-slot');
  if (slot) slot.textContent = `◊ baddle думает на «${(userText||'').slice(0, 40)}»...`;
}

function renderResponse(text, nodeId, waveOnly, items) {
  // Chat reply persisted на server (baddle_response / wave_response
  // graph node) → /api/chat-history picks it up. Refresh the thread
  // и clear the pending slot. The reply itself renders as a bubble.
  const slot = document.getElementById('response-meta-slot');
  if (slot) slot.textContent = '';
  if (typeof loadChatThread === 'function') loadChatThread();
}

// Substrate's own voice — POST text → /api/voice/say returns WAV, play it.
// Cached blob URL per text so repeats don't re-synthesise (matches the
// PhoneticTextAdapter cache on the server side). Volume from the voices
// mixer slider; globally muted when audio-toggle says off.
const _voiceCache = new Map();
const _voiceCacheMax = 64;
async function playSubstrateVoice(text) {
  const audioBtn = document.getElementById('audio-toggle');
  if (audioBtn && audioBtn.getAttribute('aria-pressed') === 'false') return;
  const voicesSlider = document.getElementById('audio-ch-voices');
  const gain = voicesSlider ? (+voicesSlider.value / 100) : 0.85;
  if (gain <= 0) return;
  let url = _voiceCache.get(text);
  if (!url) {
    const r = await fetch('/api/voice/say', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text}),
    });
    if (!r.ok) return;
    const blob = await r.blob();
    url = URL.createObjectURL(blob);
    if (_voiceCache.size >= _voiceCacheMax) {
      const oldest = _voiceCache.keys().next().value;
      const oldUrl = _voiceCache.get(oldest);
      try { URL.revokeObjectURL(oldUrl); } catch (e) {}
      _voiceCache.delete(oldest);
    }
    _voiceCache.set(text, url);
  }
  const a = new Audio(url);
  a.volume = Math.max(0, Math.min(1, gain));
  a.play().catch(() => {});  // autoplay restrictions — silently ignore
}

async function submitFeedbackInline(nodeId, rating, actionsEl) {
  try {
    await fetch('/api/chat/feedback', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({node_id: nodeId, rating}),
    });
    actionsEl.querySelectorAll('button').forEach(b => b.disabled = true);
    const mark = document.createElement('span');
    mark.className = 'muted';
    mark.textContent = rating === 'positive' ? ' ✓ thanks' : ' ✓ noted';
    actionsEl.appendChild(mark);
    refreshState();
  } catch (e) { console.error(e); }
}

// ── Substrate avatar (living organism animation) ────────────────────

const STATE_HUE = {
  flow:    195,  // cyan-teal
  focus:   200,  // blue
  stable:  170,  // teal
  explore: 270,  // violet
  overload: 15,  // red-orange
  apathy:  220,  // grey-blue
  burnout: 0,    // red
  insight: 50,   // yellow-amber
};

const avatarAnim = {
  // Target state (updated from state poll + cortical snapshot)
  targetChem: [0.5, 0.5, 0.5, 0.5, 0.5],
  targetAux: [0.5, 0.5, 0.0],
  targetBody: [0, 0, 0],
  targetNamedState: 'stable',
  targetBalance: 1.0,
  targetCorticalPhases: [],
  targetCorticalActivation: [],
  targetCorticalIsE: [],
  // Current interpolated state
  curChem: [0.5, 0.5, 0.5, 0.5, 0.5],
  curAux: [0.5, 0.5, 0.0],
  curBody: [0, 0, 0],
  curBalance: 1.0,
  curCoherence: 0.0,
  curCapacityPressure: {phys: 0, affect: 0, cogload: 0},
  lastFullState: null,
  curCorticalPhases: [],
  curCorticalActivation: [],
  // Bloom state (focus/coherence)
  bloomActive: false,
  bloomStartT: 0,
  // Memory ghost state (recall events) — separate visual
  ghostActive: false,
  ghostStartT: 0,
  ghostLabel: '',
  // Animation start ref
  startT: performance.now(),
  // SVG dot pool — created once at first phases arrival, mutated thereafter.
  // Critical для RAF perf — innerHTML на 60Hz × 64 dots dominated cost.
  dotPool: [],
  // Last seen events для bloom trigger
  lastEventIds: new Set(),
};

function updateAvatarTargets(s) {
  if (!s) return;
  avatarAnim.targetChem = (s.chem || avatarAnim.targetChem).slice();
  avatarAnim.targetAux = (s.aux || avatarAnim.targetAux).slice();
  avatarAnim.targetBody = (s.body || avatarAnim.targetBody).slice();
  avatarAnim.targetNamedState = s.named_state || avatarAnim.targetNamedState;
  avatarAnim.targetBalance = typeof s.balance === 'number' ? s.balance : avatarAnim.targetBalance;
  if (typeof s.coherence_R === 'number') avatarAnim.curCoherence = s.coherence_R;
  if (s.capacity_pressure) avatarAnim.curCapacityPressure = s.capacity_pressure;
  // Living bio-rhythm — the avatar beats/breathes at the substrate's chem-modulated
  // rate (aroused → faster). EXPRESSED rate only (tick ≠ heartbeat).
  if (s.bio) {
    if (typeof s.bio.hr_hz === 'number') avatarAnim.hrHz = s.bio.hr_hz;
    if (typeof s.bio.breath_hz === 'number') avatarAnim.breathHz = s.bio.breath_hz;
  }
  // Snapshot for modal
  avatarAnim.lastFullState = s;
  // Recall trigger — scan recent_events for new recall kind
  const ev = (s.recent_events || []).slice(-5);
  for (const e of ev) {
    const id = `${e.ts}|${e.kind}`;
    if (avatarAnim.lastEventIds.has(id)) continue;
    avatarAnim.lastEventIds.add(id);
    if (avatarAnim.lastEventIds.size > 200) {
      avatarAnim.lastEventIds = new Set(Array.from(avatarAnim.lastEventIds).slice(-100));
    }
    if (e.kind === 'focus') {
      triggerAvatarBloom();
    } else if (e.kind === 'recall') {
      const label = (e.text || '').slice(0, 40);
      triggerMemoryGhost(label || 'воспоминание');
      // Surface the recall in the listening line (strip-meta), not as avatar text.
      _threadActivity.lastSpontaneous = Date.now();
      _threadActivity.lastSpontaneousText = label || 'воспоминание';
    }
  }
}

function triggerMemoryGhost(label) {
  avatarAnim.ghostActive = true;
  avatarAnim.ghostStartT = performance.now();
  avatarAnim.ghostLabel = label;
}

function updateAvatarCortical(c) {
  if (!c || !c.phases) return;
  avatarAnim.targetCorticalPhases = c.phases;
  avatarAnim.targetCorticalActivation = c.activation || [];
  avatarAnim.targetCorticalIsE = c.is_excitatory || [];
}

function triggerAvatarBloom() {
  avatarAnim.bloomActive = true;
  avatarAnim.bloomStartT = performance.now();
}

function triggerAvatarChatRipple(direction = 'in') {
  // 'in' = user → substrate (cyan), 'out' = substrate → user (gold)
  avatarAnim.chatRippleActive = true;
  avatarAnim.chatRippleStartT = performance.now();
  avatarAnim.chatRippleColor = direction === 'out' ? '#fcd34d' : '#7dd3fc';
}

function startAvatarAnimation() {
  function frame(t) {
    const elapsed = (t - avatarAnim.startT) / 1000;
    interpAvatar(0.08);
    drawAvatar(elapsed);
    try { drawVoiceSpectrum(); } catch (e) { /* non-critical */ }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function interpAvatar(rate) {
  // Smooth approach к targets
  for (let i = 0; i < avatarAnim.curChem.length; i++) {
    if (avatarAnim.targetChem[i] !== undefined) {
      avatarAnim.curChem[i] += (avatarAnim.targetChem[i] - avatarAnim.curChem[i]) * rate;
    }
  }
  for (let i = 0; i < avatarAnim.curAux.length; i++) {
    if (avatarAnim.targetAux[i] !== undefined) {
      avatarAnim.curAux[i] += (avatarAnim.targetAux[i] - avatarAnim.curAux[i]) * rate;
    }
  }
  for (let i = 0; i < avatarAnim.curBody.length; i++) {
    if (avatarAnim.targetBody[i] !== undefined) {
      const diff = ((avatarAnim.targetBody[i] - avatarAnim.curBody[i]) + Math.PI * 3) % (2 * Math.PI) - Math.PI;
      avatarAnim.curBody[i] += diff * rate;
    }
  }
  avatarAnim.curBalance += (avatarAnim.targetBalance - avatarAnim.curBalance) * rate;

  // Cortical phases: smooth phase interpolation (handle wraparound)
  const tp = avatarAnim.targetCorticalPhases;
  if (tp.length > 0) {
    if (avatarAnim.curCorticalPhases.length !== tp.length) {
      avatarAnim.curCorticalPhases = tp.slice();
      avatarAnim.curCorticalActivation = (avatarAnim.targetCorticalActivation || []).slice();
    } else {
      for (let i = 0; i < tp.length; i++) {
        const diff = ((tp[i] - avatarAnim.curCorticalPhases[i]) + Math.PI * 3) % (2 * Math.PI) - Math.PI;
        avatarAnim.curCorticalPhases[i] = (avatarAnim.curCorticalPhases[i] + diff * rate) % (2 * Math.PI);
        if (avatarAnim.curCorticalPhases[i] < 0) avatarAnim.curCorticalPhases[i] += 2 * Math.PI;
        if (avatarAnim.targetCorticalActivation[i] !== undefined) {
          avatarAnim.curCorticalActivation[i] += (avatarAnim.targetCorticalActivation[i] - avatarAnim.curCorticalActivation[i]) * rate;
        }
      }
    }
  }
}

function drawAvatar(elapsed) {
  // Skip render когда Assistant tab hidden — avatar SVG не painted but
  // attribute mutations still cost style invalidation. ~60Hz × 64 dots
  // dominated frame budget on other tabs.
  if (currentTab !== 'assistant') return;
  const svg = document.getElementById('substrate-avatar');
  if (!svg) return;
  const halo = document.getElementById('avatar-halo');
  const core = document.getElementById('avatar-core');
  const breathRing = document.getElementById('avatar-breath-ring');
  const heart = document.getElementById('avatar-heart');
  const bloom = document.getElementById('avatar-bloom');
  const dotsG = document.getElementById('avatar-cortical-dots');
  const caption = document.getElementById('avatar-caption');
  if (!halo || !core || !heart || !dotsG) return;

  const chem = avatarAnim.curChem;
  const aux = avatarAnim.curAux;
  const body = avatarAnim.curBody;
  const balance = avatarAnim.curBalance;
  const named = avatarAnim.targetNamedState;

  // Color = HSL from named_state hue + valence saturation + balance lightness
  const hue = STATE_HUE[named] !== undefined ? STATE_HUE[named] : 200;
  const valence = aux[0] || 0.5;
  const sat = 40 + valence * 50;  // [40, 90]
  const lightness = 38 + Math.min(1.2, Math.max(0.3, balance)) * 12;  // ~[42, 56]
  const color = `hsl(${hue}, ${sat.toFixed(0)}%, ${lightness.toFixed(0)}%)`;

  // Living bio-rhythm — beat + breath advance at the substrate's chem-modulated
  // rate (avatarAnim.hrHz / breathHz from s.bio). Accumulate phase per frame so a
  // rate change never jumps (only future increments change). Anchored on the real
  // body phase (body[0] breath · body[1] hr).
  const _dtBio = Math.max(0, elapsed - (avatarAnim._lastBioElapsed ?? elapsed));
  avatarAnim._lastBioElapsed = elapsed;
  // Breath pacer overrides the rate to the coherence-breathing rhythm (~6/min);
  // otherwise the living chem-modulated rate.
  const breathFreq = _breathPacer ? 0.1 : (avatarAnim.breathHz || 0.18);
  const hrFreq = avatarAnim.hrHz || 1.0;
  avatarAnim.breathPhaseAcc = (avatarAnim.breathPhaseAcc || 0) + breathFreq * _dtBio * 2 * Math.PI;
  avatarAnim.hrPhaseAcc = (avatarAnim.hrPhaseAcc || 0) + hrFreq * _dtBio * 2 * Math.PI;
  const breathPhase = body[0] + avatarAnim.breathPhaseAcc;
  const breathPulse = 1 + 0.18 * Math.sin(breathPhase);
  const haloR = 105 + breathPulse * 8;
  halo.setAttribute('r', haloR.toFixed(1));
  halo.style.color = color;
  halo.setAttribute('opacity', (0.45 + 0.25 * Math.sin(breathPhase * 0.5)).toFixed(2));

  // Breath ring — the visible «breathing line»: a DEEP, clear expand/contract
  // (deeper during the pacer). breathOsc ∈ [−1,1]; inhale = wider + brighter.
  const breathOsc = Math.sin(breathPhase);
  const breathAmp = _breathPacer ? 17 : 12;          // radius swing ~24px / ~34px paced
  breathRing.setAttribute('r', (60 + breathOsc * breathAmp).toFixed(1));
  breathRing.style.color = color;
  const dampen = chem[4] || 0.5;
  const breathGlow = 0.42 + (0.5 + 0.5 * breathOsc) * (0.35 + (1 - dampen) * 0.18);
  breathRing.setAttribute('opacity', Math.min(0.95, breathGlow).toFixed(2));

  // Core — pulse with hr phase (body[1]) at the living heart rate.
  const hrPhase = body[1] + avatarAnim.hrPhaseAcc;
  const hrPulse = 1 + 0.14 * Math.sin(hrPhase);
  const coreR = 38 + hrPulse * 6;
  core.setAttribute('r', coreR.toFixed(1));
  core.style.color = color;

  // Heart — pulsing core dot, bigger & brighter on hr peak (chunk B+
  // tuning — substrate's «пульсирующее сердце» as primary affordance)
  const heartPulse = 8 + 5 * Math.abs(Math.sin(hrPhase));
  heart.setAttribute('r', heartPulse.toFixed(1));
  // Valence colors heart — high valence yellow, low red-orange
  const heartColor = valence > 0.5
    ? `hsl(${50 + (valence - 0.5) * 40}, 90%, 60%)`
    : `hsl(${20 - (0.5 - valence) * 20}, 80%, 55%)`;
  heart.setAttribute('fill', heartColor);

  // Cortical dots ring — pooled, mutate attributes only (no innerHTML
  // churn at 60Hz RAF rate)
  const phases = avatarAnim.curCorticalPhases;
  const acts = avatarAnim.curCorticalActivation;
  const ise = avatarAnim.targetCorticalIsE;
  if (phases.length > 0) {
    const radius = 90;
    while (avatarAnim.dotPool.length < phases.length) {
      const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      dotsG.appendChild(c);
      avatarAnim.dotPool.push(c);
    }
    for (let i = 0; i < phases.length; i++) {
      const a = phases[i];
      const x = Math.cos(a) * radius;
      const y = Math.sin(a) * radius;
      const act = Math.max(0, Math.min(1, acts[i] || 0));
      const r = act * 2.4 + 0.6;
      const dotColor = ise[i] ? '#22d3ee' : '#fb7185';
      const op = (0.15 + act * 0.85).toFixed(2);
      const dot = avatarAnim.dotPool[i];
      dot.setAttribute('cx', x.toFixed(1));
      dot.setAttribute('cy', y.toFixed(1));
      dot.setAttribute('r', r.toFixed(2));
      dot.setAttribute('fill', dotColor);
      dot.setAttribute('opacity', op);
    }
  }

  // Typing-rate ring — body[2] phase oscillation, visible пропорционально
  // recent typing activity. Continuously animated; intensity gated by
  // _phaseVelocity-style EMA of typing rate (proxied via body[2] motion).
  const typingRing = document.getElementById('avatar-typing-ring');
  if (typingRing) {
    const typingPhase = body[2] + elapsed * 0.8 * 2 * Math.PI;
    const typingPulse = 1 + 0.18 * Math.sin(typingPhase);
    // Visible only когда body[2] phase actually advancing (substrate has
    // recent typing). Use sin(2·phase) к get a positive proxy of «motion».
    const typingMotion = Math.abs(Math.sin(body[2] * 2));
    // Higher floor + stronger gain — readable at small avatar size
    const opacity = 0.35 + typingMotion * 0.55;
    typingRing.setAttribute('r', (78 + typingPulse * 8).toFixed(1));
    typingRing.setAttribute('opacity', opacity.toFixed(2));
    typingRing.setAttribute('stroke-width', '2.2');
  }

  // Chat ripple — fires from sendChat / chat response. Cyan ring
  // expanding outward, fading. Substrate's «I heard you» wave.
  const chatRipple = document.getElementById('avatar-chat-ripple');
  if (chatRipple && avatarAnim.chatRippleActive) {
    const dt = (performance.now() - avatarAnim.chatRippleStartT) / 1000;
    const dur = 1.3;
    if (dt > dur) {
      avatarAnim.chatRippleActive = false;
      chatRipple.setAttribute('opacity', '0');
      chatRipple.setAttribute('r', '0');
    } else {
      const phase = dt / dur;
      // ViewBox is -130..+130 — cap max radius к stay visible at any avatar size
      const rippleR = 40 + phase * 80;       // 40 → 120 max (within viewBox)
      const rippleOp = (1 - phase) * 0.85;   // brighter to read at small sizes
      chatRipple.setAttribute('r', rippleR.toFixed(1));
      chatRipple.setAttribute('opacity', rippleOp.toFixed(2));
      // Stroke also scales for visibility at small avatar
      chatRipple.setAttribute('stroke-width', (3.5 - phase * 1.5).toFixed(1));
      // Direction-encoded color: cyan для user→substrate, gold для substrate→user
      chatRipple.setAttribute('stroke', avatarAnim.chatRippleColor || '#7dd3fc');
    }
  }

  // Bloom animation (focus) — gold ring expand outward
  if (avatarAnim.bloomActive && bloom) {
    const dt = (performance.now() - avatarAnim.bloomStartT) / 1000;
    if (dt > 1.5) {
      avatarAnim.bloomActive = false;
      bloom.setAttribute('opacity', '0');
      bloom.setAttribute('r', '0');
    } else {
      const phase = dt / 1.5;
      const bloomR = 50 + phase * 80;
      const bloomOp = (1 - phase) * 0.65;
      bloom.setAttribute('r', bloomR.toFixed(1));
      bloom.setAttribute('opacity', bloomOp.toFixed(2));
    }
  }

  // Memory ghost (recall) — violet dashed ring contracts inward + label
  const ghost = document.getElementById('avatar-memory-ghost');
  const ghostLabelEl = document.getElementById('avatar-memory-label');
  if (avatarAnim.ghostActive && ghost) {
    const dt = (performance.now() - avatarAnim.ghostStartT) / 1000;
    const dur = 2.2;
    if (dt > dur) {
      avatarAnim.ghostActive = false;
      ghost.setAttribute('opacity', '0');
      ghost.setAttribute('r', '0');
      if (ghostLabelEl) ghostLabelEl.setAttribute('opacity', '0');
    } else {
      const phase = dt / dur;
      // Ring CONTRACTS — past pattern surfacing inward
      const ghostR = 140 - phase * 90;  // 140 → 50
      const ghostOp = phase < 0.15 ? (phase / 0.15) * 0.7 : (1 - (phase - 0.15) / 0.85) * 0.7;
      ghost.setAttribute('r', ghostR.toFixed(1));
      ghost.setAttribute('opacity', ghostOp.toFixed(2));
      // Recall text lives in the listening line now (strip-meta), not floating
      // on the avatar — keep only the subtle violet ring blip here.
      if (ghostLabelEl) ghostLabelEl.setAttribute('opacity', '0');
    }
  }

}

// Band classifiers — colored pill ranges.
function _bandBalance(b) {
  if (b == null) return 'is-mid';
  if (b < 0.3) return 'is-depleted';
  if (b < 0.5) return 'is-low';
  if (b <= 1.5) return 'is-good';
  if (b <= 2.0) return 'is-high';
  return 'is-depleted';  // overactive — red
}
function _bandValence(v) {
  // v is centered (-0.5..+0.5)
  if (v == null) return 'is-mid';
  if (v < -0.2) return 'is-depleted';
  if (v < -0.05) return 'is-low';
  if (v <= 0.05) return 'is-mid';
  if (v <= 0.25) return 'is-good';
  return 'is-high';
}
function _bandCoherence(c) {
  if (c == null) return 'is-mid';
  if (c < 0.3) return 'is-depleted';   // scattered
  if (c < 0.5) return 'is-low';
  if (c < 0.75) return 'is-good';
  return 'is-high';                     // locked
}
function _renderStripStateChip(elId, label, value, bandClass) {
  const el = document.getElementById(elId);
  if (!el) return;
  // value can be number OR pre-formatted string (e.g. «>99» clipped)
  const txt = typeof value === 'number' ? value.toFixed(2) : String(value);
  el.textContent = `${label} ${txt}`;
  el.className = 'chip chip-state ' + bandClass;
}

function _capacityDotClass(v) {
  if (typeof v !== 'number') return '';
  if (v >= 0.75) return 'is-block';   // red — overload
  if (v >= 0.5)  return 'is-warn';    // yellow
  return 'is-ok';                      // green
}
function _renderCapacityDots(pressure) {
  const root = document.getElementById('chip-capacity');
  if (!root || !pressure) return;
  for (const cap of ['phys', 'affect', 'cogload']) {
    const dot = root.querySelector(`.cap-dot[data-cap="${cap}"]`);
    if (!dot) continue;
    const v = +pressure[cap] || 0;
    dot.className = 'cap-dot ' + _capacityDotClass(v);
    dot.setAttribute('title',
      `${cap} ${v.toFixed(2)} — ${v >= 0.75 ? 'overload' : v >= 0.5 ? 'depleted' : 'ok'}`);
  }
}

// ── Thinking stream ─────────────────────────────────────────────────

let _streamLastSig = '';

function _streamItemSig(it) {
  return `${(it.wall_ts || it.ts || 0).toFixed(0)}|${it.kind}|${(it.text || '').slice(0, 40)}`;
}

async function loadThinkingStream() {
  try {
    const r = await fetch('/api/thinking-stream');
    const d = await r.json();
    const items = d.stream || [];
    renderThinkingStream(items);
  } catch (e) { console.error(e); }
}

function renderThinkingStream(items) {
  const list = document.getElementById('thinking-stream');
  if (!list) return;
  if (!items.length) {
    if (_streamLastSig !== '__empty__') {
      list.innerHTML = '<li class="muted" style="padding:8px">substrate тихо настраивается…</li>';
      _streamLastSig = '__empty__';
    }
    return;
  }
  // Deduplicate by signature, cap к 40 items
  const seen = new Set();
  const filtered = [];
  for (const it of items) {
    const sig = _streamItemSig(it);
    if (seen.has(sig)) continue;
    seen.add(sig);
    filtered.push(it);
    if (filtered.length >= 40) break;
  }
  // Composite signature — only re-render when content actually changed.
  // Prevents flicker / DOM thrash on poll cycles where data is identical.
  const composite = filtered.map(_streamItemSig).join(';');
  if (composite === _streamLastSig) return;
  _streamLastSig = composite;
  list.innerHTML = filtered.map(it => {
    const ts = formatWallClockTs(it.wall_ts || it.ts);
    return `<li class="think-item think-${it.kind}">
      <span class="think-icon">${it.icon || '•'}</span>
      <span class="think-text">${escapeHtml(it.text || '')}</span>
      <span class="think-ts muted">${ts}</span>
    </li>`;
  }).join('');
}

function formatWallClockTs(epochSec) {
  if (typeof epochSec !== 'number' || !isFinite(epochSec) || epochSec <= 0) return '';
  const d = new Date(epochSec * 1000);
  const now = new Date();
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  // Same day → HH:MM. Earlier → DD.MM HH:MM.
  if (d.toDateString() === now.toDateString()) return `${hh}:${mm}`;
  const dd = String(d.getDate()).padStart(2, '0');
  const mo = String(d.getMonth() + 1).padStart(2, '0');
  return `${dd}.${mo} ${hh}:${mm}`;
}

function formatRelativeTs(ts) {
  // Substrate's loop ts — return as seconds with sec precision
  if (typeof ts !== 'number') return '';
  if (ts < 60) return `${ts.toFixed(1)}s`;
  if (ts < 3600) return `${(ts/60).toFixed(1)}m`;
  return `${(ts/3600).toFixed(1)}h`;
}

// ── Wave tab ─────────────────────────────────────────────────────────

const BODY_PHASE_NAMES = ['breath', 'hr', 'typing'];
const BODY_PHASE_COLORS = ['#22d3ee', '#f87171', '#a78bfa'];

async function loadWave() {
  try {
    const [stateR, cR, mtR, conR] = await Promise.all([
      fetch('/api/state'),
      fetch('/api/couplings'),
      fetch('/api/memory/timeline?limit=80'),
      fetch('/api/memory/constellation'),
    ]);
    const stateD = await stateR.json();
    renderCone(stateD);
    renderPhaseCoherence(stateD);
    const cD = await cR.json();
    renderWHeatmap(cD.w || []);
    const mtD = await mtR.json();
    lastMemoryTimeline = mtD.entries || [];
    renderMemoryTimeline();
    const conD = await conR.json();
    renderConstellation(conD.points || []);
    loadCorticalCircle();
  } catch (e) { console.error(e); }
}

// ── Memory constellation — 2D PCA projection of text-bound phase memory ──
// Substrate's semantic landscape. Каждая точка = одна snapshot. Color от
// source (book/user/sentence/etc), radius от weight (reinforcement count),
// hover показывает text.
function renderConstellation(points) {
  const g = document.getElementById('constellation-points');
  const meta = document.getElementById('memory-constellation-meta');
  const hover = document.getElementById('constellation-hover');
  if (!g) return;
  if (meta) meta.textContent = `${points.length} entries · PCA 2D · hover для текста`;
  if (!points.length) {
    g.innerHTML = '<text x="0" y="0" text-anchor="middle" fill="#52525b" font-size="8">пусто — накорми книгой 📖</text>';
    return;
  }
  // Source → color. Distinct sources get sequentially assigned palette
  // entries — guarantees no collisions when ≤ palette.length sources.
  const knownColors = {
    'book': '#fbbf24',
    'user_message': '#6db3f2',
    'baddle_response': '#a78bfa',
    'stream': '#22d3ee',
    'sentence': '#c4b5fd',
    'snippet': '#fde047',
  };
  const palette = ['#34d399', '#f472b6', '#fb923c', '#facc15', '#ef4444', '#10b981', '#06b6d4', '#8b5cf6', '#eab308', '#f97316'];
  const sourceMap = {};
  let paletteIdx = 0;
  const srcColor = (src) => {
    if (knownColors[src]) return knownColors[src];
    if (!src) return '#71717a';
    if (sourceMap[src]) return sourceMap[src];
    const color = palette[paletteIdx % palette.length];
    sourceMap[src] = color;
    paletteIdx++;
    return color;
  };
  const scaledR = (w) => 1.2 + Math.log(Math.max(1, w)) * 1.5;
  const html = points.map((p, i) => {
    const r = scaledR(p.weight);
    const color = srcColor(p.source);
    // Scale [-1,1] coords к viewport ±100 (with small inset)
    const x = (p.x * 95).toFixed(1);
    const y = (p.y * 95).toFixed(1);
    const text = escapeHtml(p.text);
    return `<circle cx="${x}" cy="${y}" r="${r.toFixed(1)}" fill="${color}" opacity="0.7"
              data-text="${text}" data-source="${escapeHtml(p.source)}" data-weight="${p.weight}"/>`;
  }).join('');
  g.innerHTML = html;
  // Wire hover handlers — HTML overlay div below SVG
  g.querySelectorAll('circle').forEach(c => {
    c.addEventListener('mouseenter', () => {
      if (hover) {
        const t = c.dataset.text;
        const s = c.dataset.source;
        const w = c.dataset.weight;
        hover.textContent = `«${t}» · ${s} · ×${w}`;
        hover.classList.add('active');
      }
      c.setAttribute('opacity', '1');
      c.setAttribute('stroke', '#fff');
      c.setAttribute('stroke-width', '0.5');
    });
    c.addEventListener('mouseleave', () => {
      if (hover) {
        hover.textContent = 'наведи на точку';
        hover.classList.remove('active');
      }
      c.setAttribute('opacity', '0.7');
      c.setAttribute('stroke', 'none');
    });
  });
}

let lastMemoryTimeline = [];
let memoryFilter = 'all';

function renderMemoryTimeline() {
  const list = document.getElementById('memory-timeline-list');
  const meta = document.getElementById('memory-timeline-meta');
  if (!list) return;
  let entries = lastMemoryTimeline;
  if (memoryFilter !== 'all') {
    entries = entries.filter(e => e.kind === memoryFilter || e.source === memoryFilter);
  }
  if (meta) {
    meta.textContent = `${entries.length} of ${lastMemoryTimeline.length} · newest first`;
  }
  list.innerHTML = '';
  if (!entries.length) {
    const li = document.createElement('li');
    li.className = 'muted';
    li.style.padding = '8px';
    li.textContent = 'no text-bound memory yet';
    list.appendChild(li);
    return;
  }
  for (const e of entries.slice(0, 80)) {
    const li = document.createElement('li');
    li.className = 'memory-row';
    const age = e.age_seconds;
    const ageStr = age < 60 ? `${Math.round(age)}s` :
                    age < 3600 ? `~${Math.round(age / 60)}m` :
                    age < 86400 ? `~${Math.round(age / 3600)}h` :
                    `~${Math.round(age / 86400)}d`;
    const srcCls = e.source === 'user_input' ? 'mem-src-user' :
                    e.source === 'stream' ? 'mem-src-stream' :
                    e.source === 'book' || e.source === 'pushkin' ? 'mem-src-book' : '';
    const w = e.weight || 1;
    const wCls = w >= 5 ? 'memory-weight-strong' :
                 w >= 2 ? 'memory-weight-mid' : 'memory-weight-weak';
    li.innerHTML = `
      <span class="memory-age">${ageStr}</span>
      <span class="memory-weight ${wCls}" title="усиление через повторы">×${w.toFixed(0)}</span>
      <span class="memory-kind">${escapeHtml(e.kind || '?')}</span>
      <span class="memory-text">${escapeHtml(e.text)}</span>
      <span class="memory-source ${srcCls}">${escapeHtml(e.source || '')}</span>
    `;
    list.appendChild(li);
  }
}

function escapeHtml(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c =>
    ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function feedBookText() {
  const textEl = document.getElementById('book-text');
  const sourceEl = document.getElementById('book-source');
  const statusEl = document.getElementById('book-status');
  const text = (textEl?.value || '').trim();
  if (!text) { statusEl.textContent = '⚠ empty text'; return; }
  const source = (sourceEl?.value || '').trim() || 'book';
  statusEl.textContent = 'ingesting...';
  try {
    const r = await fetch('/api/book/feed', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, source}),
    });
    const d = await r.json();
    if (d.ok) {
      statusEl.textContent = `✓ ${d.count} фрагментов из «${d.source}»`;
      textEl.value = '';
      await refreshState();
    } else {
      statusEl.textContent = '⚠ ' + (d.error || 'failed');
    }
  } catch (e) {
    statusEl.textContent = '⚠ ' + e.message;
  }
}

function renderPhaseCoherence(s) {
  const dots = document.getElementById('phase-dots');
  const meanEl = document.getElementById('phase-mean');
  const Rlabel = document.getElementById('phase-R-label');
  const legend = document.getElementById('phase-legend');
  if (!dots) return;
  dots.innerHTML = '';
  const body = s.body || [];
  let sumX = 0, sumY = 0;
  for (let i = 0; i < body.length; i++) {
    const phi = body[i];
    const x = 90 * Math.cos(phi);
    const y = 90 * Math.sin(phi);
    const color = BODY_PHASE_COLORS[i] || '#fbbf24';
    dots.innerHTML += `<circle class="phase-dot" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="6" fill="${color}" opacity="0.85"/>`;
    sumX += Math.cos(phi);
    sumY += Math.sin(phi);
  }
  const n = Math.max(1, body.length);
  const meanX = (sumX / n) * 90;
  const meanY = (sumY / n) * 90;
  // Prefer backend-computed R + D (more accurate, includes timewaves если used).
  // Fallback к local sin/cos computation on body alone.
  const R = (typeof s.coherence_R === 'number')
    ? s.coherence_R
    : Math.sqrt((sumX / n) ** 2 + (sumY / n) ** 2);
  const D = (typeof s.distinctness === 'number') ? s.distinctness : 0;
  meanEl.setAttribute('cx', meanX.toFixed(1));
  meanEl.setAttribute('cy', meanY.toFixed(1));
  Rlabel.textContent = `R=${R.toFixed(2)}`;
  document.getElementById('coh-meta').textContent =
    `R=${R.toFixed(2)} · D=${D.toFixed(2)}`;
  // Phase metric tiles
  const Rval = document.getElementById('phase-R-value');
  const Dval = document.getElementById('phase-D-value');
  if (Rval) Rval.textContent = R.toFixed(3);
  if (Dval) Dval.textContent = D.toFixed(3);
  // Legend
  legend.innerHTML = BODY_PHASE_NAMES.map((n, i) =>
    `<span class="legend-item"><span class="dot" style="background:${BODY_PHASE_COLORS[i]}"></span>${n}</span>`
  ).join('');
  // Cortical resonator (N=64) panel
  renderCortical(s.cortical || {});
}

function renderCortical(c) {
  const mode = document.getElementById('cortical-mode');
  const active = document.getElementById('cortical-active');
  const coh = document.getElementById('cortical-coh');
  const actCoh = document.getElementById('cortical-active-coh');
  if (!mode) return;
  const modeLabel = c.subtractive
    ? '⊖ subtractive (Koenig-Robert 2024)'
    : '⊕ additive (V1)';
  mode.textContent = modeLabel;
  const n = c.n_units || 64;
  if (active) active.textContent = `${c.active_units || 0} / ${n}`;
  if (coh) coh.textContent = typeof c.coherence === 'number' ? c.coherence.toFixed(3) : '—';
  if (actCoh) actCoh.textContent = typeof c.active_coherence === 'number' ? c.active_coherence.toFixed(3) : '—';
}

async function loadCorticalCircle() {
  try {
    const r = await fetch('/api/cortical/snapshot');
    const d = await r.json();
    renderCorticalCircle(d);
    updateAvatarCortical(d);
    if (window.__baddleAudio && window.__baddleAudio.running) {
      window.__baddleAudio.updateCortical(d);
    }
  } catch (e) { console.error(e); }
}

async function loadCorticalForAvatar() {
  // Lightweight: fetch cortical only for avatar (when not on Wave tab).
  try {
    const r = await fetch('/api/cortical/snapshot');
    const d = await r.json();
    updateAvatarCortical(d);
    if (window.__baddleAudio && window.__baddleAudio.running) {
      window.__baddleAudio.updateCortical(d);
    }
  } catch (e) { console.error(e); }
}

// Cortical histogram — 12 bins × 30°. E (cyan) bars stack on top of I (coral)
// per bin, height = unit count weighted by activation. Coherent substrate
// → spike in one bin; диффузный → flat. Differs от avatar's ring vis.
const HIST_BINS = 12;
const _histBarPool = [];

function _ensureHistBarPool(parent, n) {
  while (_histBarPool.length < n) {
    const wrap = {
      e: document.createElementNS('http://www.w3.org/2000/svg', 'rect'),
      i: document.createElementNS('http://www.w3.org/2000/svg', 'rect'),
    };
    wrap.e.setAttribute('fill', '#22d3ee');
    wrap.i.setAttribute('fill', '#fb7185');
    parent.appendChild(wrap.i);
    parent.appendChild(wrap.e);
    _histBarPool.push(wrap);
  }
}

function renderCorticalCircle(d) {
  // Histogram replaces the old dot circle — function name kept чтобы существующие
  // callers продолжали работать без переименования.
  const barsG = document.getElementById('cortical-hist-bars');
  const labelsG = document.getElementById('cortical-hist-labels');
  if (!barsG) return;
  const phases = d.phases || [];
  const activation = d.activation || [];
  const is_e = d.is_excitatory || [];
  _ensureHistBarPool(barsG, HIST_BINS);

  // Bin counts (E + I separately, weighted by activation)
  const eBins = new Array(HIST_BINS).fill(0);
  const iBins = new Array(HIST_BINS).fill(0);
  let sumX = 0, sumY = 0, nActive = 0;
  for (let k = 0; k < phases.length; k++) {
    const a = ((phases[k] % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
    const bin = Math.min(HIST_BINS - 1, Math.floor(a / (2 * Math.PI) * HIST_BINS));
    const act = Math.max(0, Math.min(1, activation[k] || 0));
    if (is_e[k]) eBins[bin] += act;
    else iBins[bin] += act;
    if (act > 0.3) {
      sumX += Math.cos(a) * act;
      sumY += Math.sin(a) * act;
      nActive += act;
    }
  }

  // Render bars — viewBox 240×90, leave 12px top + 12px bottom padding
  const W = 240, H = 90, pad = 12;
  const barW = W / HIST_BINS;
  let maxBin = 0.001;
  for (let b = 0; b < HIST_BINS; b++) {
    const tot = eBins[b] + iBins[b];
    if (tot > maxBin) maxBin = tot;
  }
  const scale = (H - pad * 2) / maxBin;
  for (let b = 0; b < HIST_BINS; b++) {
    const x = b * barW + 1;
    const iH = iBins[b] * scale;
    const eH = eBins[b] * scale;
    const bar = _histBarPool[b];
    // I (coral) sits on baseline; E (cyan) stacks on top of I
    bar.i.setAttribute('x', x.toFixed(2));
    bar.i.setAttribute('width', (barW - 2).toFixed(2));
    bar.i.setAttribute('y', (H - pad - iH).toFixed(2));
    bar.i.setAttribute('height', iH.toFixed(2));
    bar.i.setAttribute('opacity', '0.75');
    bar.e.setAttribute('x', x.toFixed(2));
    bar.e.setAttribute('width', (barW - 2).toFixed(2));
    bar.e.setAttribute('y', (H - pad - iH - eH).toFixed(2));
    bar.e.setAttribute('height', eH.toFixed(2));
    bar.e.setAttribute('opacity', '0.85');
  }
  // Phase angle labels at 0/90/180/270 (показывают где фазовые точки)
  if (labelsG && !labelsG.children.length) {
    const labels = [
      {x: barW / 2, txt: '0'},
      {x: HIST_BINS / 4 * barW, txt: 'π/2'},
      {x: HIST_BINS / 2 * barW, txt: 'π'},
      {x: 3 * HIST_BINS / 4 * barW, txt: '3π/2'},
    ];
    labelsG.innerHTML = labels.map(l =>
      `<text x="${l.x.toFixed(1)}" y="${H - 2}" text-anchor="middle" fill="#52525b" font-size="7">${l.txt}</text>`
    ).join('');
  }
  // Mean phase indicator — visualized via highlight на bin closest to mean
  // direction. Re-render бar's top with gold tinge when coherent.
  if (nActive > 0 && maxBin > 0) {
    const meanAngle = Math.atan2(sumY, sumX);
    const ma = ((meanAngle + 2 * Math.PI) % (2 * Math.PI));
    const meanBin = Math.min(HIST_BINS - 1, Math.floor(ma / (2 * Math.PI) * HIST_BINS));
    for (let b = 0; b < HIST_BINS; b++) {
      const wrap = _histBarPool[b];
      if (b === meanBin) {
        wrap.e.setAttribute('stroke', '#fbbf24');
        wrap.e.setAttribute('stroke-width', '1');
      } else {
        wrap.e.setAttribute('stroke', 'none');
      }
    }
  }
}

// ── Metrics tab ──────────────────────────────────────────────────────

async function loadMetrics() {
  try {
    const [mR, trajR, phR, stateR] = await Promise.all([
      fetch('/api/metrics'),
      fetch('/api/trajectory?limit=200'),
      fetch('/api/posteriors/history'),
      fetch('/api/state'),
    ]);
    const m = await mR.json();
    const traj = (await trajR.json()).trajectory || [];
    const ph = await phR.json();
    const state = await stateR.json();
    renderMetrics(m, traj);
    renderPosteriorTrail(ph);
    renderCompanionMetrics(state);
  } catch (e) { console.error(e); }
}

function renderCompanionMetrics(s) {
  // Cognition load (S1/S2 bars)
  const cog = s.cognition || {};
  const s1Load = cog.system1_load || 0;
  const s2Load = cog.system2_load || 0;
  const s2Cap = cog.system2_capacity || 7;
  const s2Pressure = typeof cog.system2_pressure === 'number' ? cog.system2_pressure : 0;
  const winSec = cog.window_seconds || 60;
  const _txt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  const _bar = (id, pct) => { const el = document.getElementById(id); if (el) el.style.width = `${Math.min(100, pct)}%`; };
  _txt('s1-load', `${s1Load} событий / ${winSec}s`);
  _txt('s2-load', `${s2Load} / ${s2Cap} cap (${winSec}s)`);
  _bar('s1-bar', Math.min(100, s1Load * 5)); // 20 events ≈ 100%
  _bar('s2-bar', s2Pressure * 100);
  _txt('s2-pressure', `pressure ${(s2Pressure * 100).toFixed(0)}%${s2Pressure >= 0.85 ? ' · saturated' : ''}`);
  const kindRow = (kinds) => Object.entries(kinds || {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5)
    .map(([k, v]) => `${escapeHtml(k)}:${v}`)
    .join(' · ') || '—';
  _txt('s1-kinds', kindRow(cog.system1_kinds));
  _txt('s2-kinds', kindRow(cog.system2_kinds));

  // Resonator quality (Q + aperture + health)
  const q = typeof s.q_factor === 'number' ? s.q_factor : 0;
  const ap = typeof s.aperture_radians === 'number' ? s.aperture_radians : Math.PI / 4;
  const ph = typeof s.pattern_health === 'number' ? s.pattern_health : 1;
  _txt('metric-q-factor', q.toFixed(3));
  _txt('metric-aperture', `${(ap * 180 / Math.PI).toFixed(0)}°`);
  _txt('metric-pattern-health', `${Math.round(ph * 100)}%`);
  // Aperture cone — V1-style (Igor): раствор от aperture, свечение от
  // q_factor, длина от pattern_health, цвет от named_state.
  _drawResonatorCone(document.getElementById('aperture-cone'), {
    aperture: Math.max(0, Math.min(1, ap / (Math.PI / 2))),
    length: 0.45 + ph * 0.5,
    valence: 0,
    state: s.named_state,
    gamma: Math.max(0.4, Math.min(2, 0.5 + q * 1.5)),
  });

  // Stuck observation
  const stEl = document.getElementById('stuck-content');
  if (stEl) {
    const o = s.stuck_observation;
    if (!o) {
      stEl.innerHTML = '<span class="muted">substrate ещё разгоняется (warm-up)</span>';
    } else {
      const reason = o.consecutive_stuck > 0
        ? `<span class="stuck-reason">building ${o.consecutive_stuck}</span>`
        : '<span class="stuck-reason" style="background:rgba(52,211,153,0.12);color:#34d399">clear</span>';
      stEl.innerHTML = `
        ${reason}
        <div style="margin-top:6px">
          state traj: <strong>${(o.state_traj_norm || 0).toFixed(3)}</strong> ·
          event rate: <strong>${(o.event_rate || 0).toFixed(3)}</strong>/tick ·
          post var avg: <strong>${(o.posterior_var_avg || 0).toFixed(3)}</strong>
        </div>
        <div class="muted" style="font-size:11px;margin-top:4px">
          balance ${(o.balance || 1).toFixed(2)} · valence ${(o.valence || 0.5).toFixed(2)} ·
          coherence ${(o.coherence || 0).toFixed(2)}
        </div>`;
    }
  }

  // Outcome panel
  const outEl = document.getElementById('outcome-content');
  if (outEl) {
    const o = s.outcome || {};
    const total = (o.completed || 0) + (o.missed || 0);
    if (total === 0) {
      outEl.innerHTML = '<span class="muted">пока нет завершённых целей</span>';
    } else {
      const rate = (o.success_rate || 0) * 100;
      outEl.innerHTML = `
        <div class="outcome-rate">${rate.toFixed(0)}%</div>
        <div class="outcome-counts">
          ✓ ${o.completed || 0} done · ✕ ${o.missed || 0} missed · ${o.active || 0} active
        </div>`;
    }
  }

  // Biological antenna
  const antList = document.getElementById('antenna-list');
  if (antList) {
    const items = (s.antenna && s.antenna.recent) || [];
    if (!items.length) {
      antList.innerHTML = '<li class="muted" style="padding:8px;font-size:12px">накапливаю данные · нужен ~1ч производственного use для первого emit</li>';
    } else {
      antList.innerHTML = items.map(it => {
        const ts = formatWallClockTs((it.ts || 0));
        return `<li class="antenna-item">
          <span class="antenna-icon">👁</span>
          <span class="antenna-text">${escapeHtml(it.text || '')}</span>
          <span class="antenna-ts">${ts}</span>
        </li>`;
      }).join('');
    }
  }
}

function renderPosteriorTrail(ph) {
  const grid = document.getElementById('posteriors-trail-grid');
  if (!grid) return;
  const axes = ph.axes || {};
  const names = Object.keys(axes);
  if (!names.length) {
    grid.innerHTML = '<div class="muted" style="padding:8px;font-size:12px">substrate ещё не накопил историю posteriors — подожди несколько тиков</div>';
    return;
  }
  // Cold-start: history endpoint returns prior values without evidence —
  // flat polylines look like «не работает». Show explicit message instead.
  const totalEvidence = names.reduce((acc, n) => {
    const evs = (axes[n] || {}).evidences || [];
    return acc + (evs.length ? Math.max(...evs) : 0);
  }, 0);
  if (totalEvidence === 0) {
    grid.innerHTML = '<div class="muted" style="padding:8px;font-size:12px">' +
      'posteriors на prior — substrate ещё не получил evidence (HRV / chat / sensors). ' +
      'Trail заполнится по мере накопления.</div>';
    return;
  }
  const W = 200, H = 60;
  const cards = [];
  for (const axis of names) {
    const data = axes[axis] || {};
    const variances = data.variances || [];
    const means = data.means || [];
    const evidences = data.evidences || [];
    const lastEv = evidences.length ? evidences[evidences.length - 1] : 0;
    const lastVar = variances.length ? variances[variances.length - 1] : 0;
    const lastMean = means.length ? means[means.length - 1] : 0.5;

    // Variance scale — normalize к [0, max_observed] for visible shape
    const maxVar = Math.max(0.001, ...variances);
    const varPoints = variances.map((v, i) => {
      const x = variances.length > 1 ? (i / (variances.length - 1)) * W : 0;
      const y = H - (v / maxVar) * (H - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');

    // Mean drift overlay — normalized [0, 1] к chart height
    const meanPoints = means.map((mn, i) => {
      const x = means.length > 1 ? (i / (means.length - 1)) * W : 0;
      const y = H - mn * (H - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');

    cards.push(`
      <div class="post-trail-card">
        <div class="post-trail-header">
          <span class="post-trail-name">${escapeHtml(axis)}</span>
          <span class="post-trail-meta">μ=${lastMean.toFixed(2)} · σ²=${lastVar.toFixed(3)} · n=${lastEv}</span>
        </div>
        <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" class="post-trail-svg">
          <polyline points="${varPoints}" fill="none" stroke="#22d3ee" stroke-width="1.4" opacity="0.85"/>
          <polyline points="${meanPoints}" fill="none" stroke="#fbbf24" stroke-width="1" opacity="0.5" stroke-dasharray="2,2"/>
        </svg>
      </div>
    `);
  }
  grid.innerHTML = cards.join('');
}

function renderMetrics(m, traj) {
  // Sync error tiles
  const se = m.sync_error || {};
  const elF = document.getElementById('sync-F');
  const elPe = document.getElementById('sync-pe-mean');
  const elBal = document.getElementById('sync-balance');
  const elTick = document.getElementById('metrics-tick');
  if (elF) elF.textContent = typeof se.F === 'number' ? se.F.toFixed(3) : '—';
  if (elPe) elPe.textContent = typeof se.pe_mean === 'number' ? se.pe_mean.toFixed(3) : '—';
  if (elBal) elBal.textContent = typeof se.balance === 'number' ? se.balance.toFixed(3) : '—';
  if (elTick) elTick.textContent = m.tick_count;

  // EMA fast/slow/delta tiles
  const fastEl = document.getElementById('sync-pe-fast');
  const slowEl = document.getElementById('sync-pe-slow');
  const deltaEl = document.getElementById('sync-pe-delta');
  const deltaHint = document.getElementById('sync-pe-delta-hint');
  const fast = typeof se.pe_ema_fast === 'number' ? se.pe_ema_fast : 0;
  const slow = typeof se.pe_ema_slow === 'number' ? se.pe_ema_slow : 0;
  const delta = typeof se.pe_ema_delta === 'number' ? se.pe_ema_delta : (fast - slow);
  if (fastEl) fastEl.textContent = fast.toFixed(3);
  if (slowEl) slowEl.textContent = slow.toFixed(3);
  if (deltaEl) {
    deltaEl.textContent = (delta >= 0 ? '+' : '') + delta.toFixed(3);
    deltaEl.style.color = delta < -0.001 ? '#34d399' : delta > 0.001 ? '#f87171' : '';
  }
  if (deltaHint) {
    deltaHint.textContent = Math.abs(delta) < 0.001
      ? 'ровно — устойчивое состояние'
      : delta < 0 ? '↓ recently improving' : '↑ recently degrading';
  }

  // V1 dashboard: memory size + last consolidation surface
  const elMem = document.getElementById('metrics-memory');
  if (elMem) elMem.textContent = typeof m.phase_memory_size === 'number' ? m.phase_memory_size : '—';
  const elLC = document.getElementById('metrics-last-collapse');
  const elLCMeta = document.getElementById('metrics-last-collapse-meta');
  if (elLC) {
    if (m.last_collapse && typeof m.last_collapse.age_seconds === 'number') {
      const age = m.last_collapse.age_seconds;
      const ageStr = age < 60 ? `${Math.round(age)}s` :
                      age < 3600 ? `~${Math.round(age / 60)}m` :
                      age < 86400 ? `~${Math.round(age / 3600)}h` :
                      `~${Math.round(age / 86400)}d`;
      elLC.textContent = `${ageStr} ago`;
      if (elLCMeta) {
        const s = m.last_collapse.summary || {};
        elLCMeta.textContent = s.new_synth_count != null
          ? `${s.new_synth_count} synth · thr=${(s.threshold || 0).toFixed(2)}`
          : '';
      }
    } else {
      elLC.textContent = 'never';
      if (elLCMeta) elLCMeta.textContent = '— run Collapse to consolidate';
    }
  }

  // F trend chart
  const fLine = document.getElementById('F-trend-line');
  if (fLine && traj.length) {
    const W = 400, H = 80;
    const Fvals = traj.map(p => p.F).filter(v => typeof v === 'number');
    if (Fvals.length) {
      const minF = Math.min(...Fvals);
      const maxF = Math.max(...Fvals);
      const range = Math.max(0.001, maxF - minF);
      const points = Fvals.map((v, i) => {
        const x = (i / Math.max(1, Fvals.length - 1)) * W;
        const y = H - ((v - minF) / range) * (H - 8) - 4;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(' ');
      fLine.setAttribute('points', points);
    }
  }

  // PE sparkline
  const peLine = document.getElementById('sync-pe-line');
  const pe = se.pe_recent || [];
  if (peLine && pe.length) {
    const W = 400, H = 44;
    const maxPe = Math.max(0.001, ...pe);
    const points = pe.map((v, i) => {
      const x = (i / Math.max(1, pe.length - 1)) * W;
      const y = H - (v / maxPe) * (H - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    peLine.setAttribute('points', points);
  }

  // Posteriors detail
  renderPosteriorsDetail(m.posteriors || {});

  // Goal stats
  renderStatTiles('goal-stats-content', formatGoalStats(m.goals || {}));

  // Interventions + dispatcher
  const intv = m.interventions_by_kind || {};
  const disp = m.dispatcher_stats || {};
  const rows = [
    ...Object.entries(intv).map(([k, v]) => [`intervention: ${k}`, v]),
    ['dispatcher committed', disp.committed_total || 0],
    ...Object.entries(disp.by_kind || {}).map(([k, v]) => [`  ${k}`, v]),
    ['graph nodes (live)', m.graph_size],
  ];
  renderStatTiles('intv-stats-content', rows);
}

function renderPosteriorsDetail(posteriors) {
  const root = document.getElementById('posteriors-detail');
  if (!root) return;
  root.innerHTML = '';
  for (const [name, p] of Object.entries(posteriors)) {
    const row = document.createElement('div');
    row.className = 'post-row';
    const ciW = (p.ci_upper - p.ci_lower) * 100;
    const ciL = p.ci_lower * 100;
    const meanPos = p.mean * 100;
    const priorPos = p.prior_mean * 100;
    row.innerHTML = `
      <span class="post-name">${name}</span>
      <div class="post-bar">
        <div class="post-bar-ci" style="left:${ciL.toFixed(1)}%; width:${ciW.toFixed(1)}%"></div>
        <div class="post-bar-prior" style="left:${priorPos.toFixed(1)}%"></div>
        <div class="post-bar-mean" style="left:${meanPos.toFixed(1)}%"></div>
      </div>
      <span class="post-numbers">μ=${p.mean.toFixed(2)} σ=${p.sigma.toFixed(2)}</span>
      <span class="post-evidence ${p.is_confident ? 'confident' : ''}">n=${p.evidence_count}</span>`;
    root.appendChild(row);
  }
}

function formatGoalStats(g) {
  const rows = [['Total', g.total || 0]];
  for (const [k, v] of Object.entries(g.by_status || {})) {
    rows.push([`  ${k}`, v]);
  }
  for (const [k, v] of Object.entries(g.by_kind || {})) {
    rows.push([`kind: ${k}`, v]);
  }
  rows.push(['Completion rate', (g.completion_rate || 0).toFixed(2)]);
  return rows;
}

function renderStatTiles(elId, rows) {
  const root = document.getElementById(elId);
  if (!root) return;
  root.innerHTML = rows.map(([label, value]) =>
    `<div class="stat-tile"><span class="stat-label">${escapeHtml(label)}</span><span class="stat-value">${value}</span></div>`
  ).join('');
}

// ── Goals (predictive form lands in Phase 2) ─────────────────────────

// ── Metrics tree (DOMAINS registry made visible) ──────────────────────
//
// Per docs/paradigm.md § Unifying principle: state_snapshot из 16 domains
// (process/state_snapshot.py). Tree mirrors that registry — each domain
// = collapsible block, fields = leaf rows. Live values updated на каждом
// state poll. UI structure built once on init; updates touch only value
// text (no re-render perf hit).

// Each field can specify `range: {ok: [lo, hi]}` — value inside = green, outside = warn.
// Multi-axis fmts like `pressure` apply ranges per-component.
const DOMAINS_TREE = [
  // ── САМОЧУВСТВИЕ — substrate's own energy / mood / profile. Chunk 1 убрал
  //    эти чипы с главной → канонично живут здесь (dotted keys → autonomous_life). ──
  {id: 'wellbeing', label: 'Самочувствие', hint: 'энергия · настроение · профиль', open: true, fields: [
    {key: 'autonomous_life.energy', ru: 'энергия', fmt: 'fix2', range: {ok: [0.3, 1.0]}, spark: true},
    {key: 'autonomous_life.valence', ru: 'настроение', fmt: 'fix2', range: {ok: [-0.2, 1.0]}, spark: true},
    {key: 'autonomous_life.profile', ru: 'профиль (DA×5HT)', fmt: 'label_ru'},
    {key: 'autonomous_life.russell', ru: 'эмоция (Russell)', fmt: 'label_ru'},
  ]},
  // ── VITALS — glance-level «is substrate healthy?» (open by default) ──
  {id: 'vitals', label: 'Здоровье', hint: 'substrate health at a glance', open: true, fields: [
    {key: 'named_state', ru: 'состояние', fmt: 'str'},
    {key: 'named_state_proximities', ru: 'смесь состояний', fmt: 'histogram'},
    {key: 'sync_regime', ru: 'режим', fmt: 'str'},
    {key: 'dominant_loop', ru: 'ведущий контур', fmt: 'str'},
    {key: 'loop_activations', ru: 'активация контуров', fmt: 'histogram'},
    {key: 'balance', ru: 'баланс', fmt: 'fix3', range: {ok: [0.5, 1.5]}, spark: true},
    {key: 'coherence_R', ru: 'когерентность', fmt: 'fix3', range: {ok: [0.4, 1.0]}, spark: true},
    {key: 'pattern_health', ru: 'здоровье паттернов', fmt: 'fix3', range: {ok: [0.4, 1.0]}, spark: true},
    {key: 'q_factor', ru: 'Q-фактор', fmt: 'fix3', range: {ok: [0.2, 1.0]}, spark: true},
    {key: 'capacity_pressure', ru: 'ёмкость', fmt: 'pressure', range: {ok: [0.0, 0.4], warnHigh: 0.7}},
  ]},
  // ── STATE — what substrate looks like right now (open by default) ──
  {id: 'state', label: 'Профиль тела', hint: 'chem profile + activity + cortical', open: true, fields: [
    {key: 'chem', ru: 'нейрохимия', fmt: 'vec', labels: ['gain', 'hyst', 'aper', 'plast', 'damp']},
    {key: 'activity_zone', ru: 'зона нагрузки', fmt: 'str'},
    {key: 'frequency_regime', ru: 'ритм (HRV)', fmt: 'str'},
    {key: 'cortical', ru: 'кортекс', fmt: 'cortical'},
    {key: 'clock', ru: 'часы', fmt: 'clock'},
  ]},
  // ── ACTIVITY — what's happening (open by default) ──
  {id: 'activity', label: 'Что происходит', hint: 'recent events + curiosity + antenna', open: true, fields: [
    {key: 'recent_events', ru: 'события', fmt: 'count'},
    {key: 'recent_interventions', ru: 'вмешательства', fmt: 'count'},
    {key: 'curiosity', ru: 'любопытство', fmt: 'curiosity'},
    {key: 'antenna', ru: 'антенна', fmt: 'antenna'},
  ]},
  // ── PERSONALITY — own widget, count only here ──
  {id: 'personality', label: 'Personality radar', hint: '6 bipolar axes (own widget)', fields: [
    {key: 'radar_scales', fmt: 'count'},
  ]},
  // ── POSTERIORS — kernel-bank-derived (collapsed) ──
  {id: 'posteriors', label: 'Posteriors', hint: 'kernel banks · 4F · syndromes · scales', fields: [
    {key: 'posteriors', fmt: 'count'},
    {key: 'four_f_response', fmt: 'obj'},
    {key: 'syndrome_proximities', fmt: 'obj'},
    {key: 'balance_scales', fmt: 'count'},
  ]},
  // ── HRV STATE — heart-rhythm derived (collapsed) ──
  {id: 'hrv', label: 'HRV state', hint: 'frequency regime · bands · surprise', fields: [
    {key: 'frequency_proximities', fmt: 'obj'},
    {key: 'hrv_bands', fmt: 'obj'},
    {key: 'hrv_surprise', fmt: 'fix3'},
  ]},
  // ── LEARNING · MOTION — substrate's adaptation footprint (collapsed) ──
  {id: 'learning', label: 'Learning · motion', hint: 'coupling shifts · chem trajectory · recent thoughts', fields: [
    {key: 'coupling_top_shifts', fmt: 'shifts'},
    {key: 'chem_trajectory_bbox', fmt: 'bbox'},
    {key: 'recent_thoughts', fmt: 'thoughts'},
    {key: 'recent_recall_resonance', fmt: 'resonance'},
  ]},
  // ── MEMORY / SUBSYSTEMS — store + buffer counts (collapsed) ──
  {id: 'memory', label: 'Memory · subsystems', hint: 'graph · phase memory · dispatcher · counters', fields: [
    {key: 'graph_nodes', fmt: 'int'},
    {key: 'phase_memory', fmt: 'int'},
    {key: 'phase_memory_stats', fmt: 'memstats'},
    {key: 'dispatcher_signals', fmt: 'obj'},
    {key: 'counter_wave_active', fmt: 'int'},
    {key: 'hrv_buffer', fmt: 'int'},
    {key: 'hrv_sim_enabled', fmt: 'bool'},
  ]},
  // ── RAW — vectors + meta (collapsed) ──
  {id: 'raw', label: 'Raw', hint: 'aux/body vectors · outcome · policy · cognition · clock', fields: [
    {key: 'aux', fmt: 'vec', labels: ['val', 'agen', 'burn']},
    {key: 'body', fmt: 'vec'},
    {key: 'horizon_state', fmt: 'str'},
    {key: 'origin', fmt: 'str'},
    {key: 'outcome', fmt: 'obj'},
    {key: 'policy', fmt: 'obj'},
    {key: 'cognition', fmt: 'obj'},
    {key: 'activity_zone_rich', fmt: 'obj'},
    {key: 'tick', fmt: 'int'},
    {key: 'ts', fmt: 'fix1'},
  ]},
];

function _mtreeFormat(val, fmt, labels) {
  if (val === null || val === undefined) return '—';
  switch (fmt) {
    case 'int':  return String(Math.round(val));
    case 'fix1': return Number(val).toFixed(1);
    case 'fix2': return Number(val).toFixed(2);
    case 'fix3': return Number(val).toFixed(3);
    case 'str':  return String(val);
    case 'bool': return val ? 'true' : 'false';
    case 'label_ru':
      // profile / russell objects → their Russian label + a hint detail.
      if (!val || typeof val !== 'object') return '—';
      if (val.profile_label_ru) return `${val.profile_label_ru} · ${val.da_band}DA·${val._5ht_band}5HT`;
      if (val.label_ru) return `${val.label_ru} · V${(+val.valence).toFixed(2)} A${(+val.arousal).toFixed(2)}`;
      return '—';
    case 'shifts': {
      // coupling_top_shifts — list of {pair, delta, direction}.
      if (!Array.isArray(val) || val.length === 0) return '— (no learning yet)';
      return val.slice(0, 3).map(s => {
        const arrow = s.delta > 0 ? '↑' : '↓';
        return `${s.pair} ${arrow}${Math.abs(s.delta).toFixed(3)}`;
      }).join(' · ');
    }
    case 'bbox': {
      // chem_trajectory_bbox — {span_peak, path_length, net_displacement}.
      if (!val || typeof val !== 'object') return '—';
      return `peak ${(+val.span_peak).toFixed(2)} · path ${(+val.path_length).toFixed(2)} · net ${(+val.net_displacement).toFixed(2)}`;
    }
    case 'memstats': {
      if (!val || typeof val !== 'object') return '—';
      const srcs = Object.entries(val.by_source || {})
        .sort((a, b) => b[1] - a[1]).slice(0, 3)
        .map(([s, n]) => `${s}:${n}`).join(' ');
      return `${val.total} total · ${srcs || '—'}`;
    }
    case 'thoughts': {
      // recent_thoughts — list of {type, text}.
      if (!Array.isArray(val) || val.length === 0) return '— (тихо)';
      const last = val[0];
      return `${val.length} · last: ${last.type} «${(last.text || '').slice(0, 30)}»`;
    }
    case 'resonance': {
      // recent_recall_resonance — list of {text, similarity}.
      if (!Array.isArray(val) || val.length === 0) return '— (нет резонанса)';
      return val.slice(0, 2).map(r =>
        `${(r.similarity).toFixed(2)} «${(r.text || '').slice(0, 24)}»`
      ).join(' · ');
    }
    case 'count': {
      if (Array.isArray(val)) return `${val.length} items`;
      if (val && typeof val === 'object') return `${Object.keys(val).length} keys`;
      return String(val);
    }
    case 'vec': {
      if (!Array.isArray(val)) return String(val);
      const items = val.map((v, i) => {
        const num = (typeof v === 'number') ? v.toFixed(2) : String(v);
        return labels && labels[i] ? `${labels[i]}:${num}` : num;
      });
      return `[${items.join(' ')}]`;
    }
    case 'obj': {
      if (val === null) return '∅';
      if (Array.isArray(val)) return `[${val.length}]`;
      if (typeof val !== 'object') return String(val);
      const entries = Object.entries(val).slice(0, 8).map(([k, v]) => {
        let vs;
        if (typeof v === 'number') vs = v.toFixed(2);
        else if (typeof v === 'object') vs = Array.isArray(v) ? `[${v.length}]` : '{…}';
        else vs = String(v);
        return `${k}:${vs}`;
      });
      const more = Object.keys(val).length > 8 ? ` +${Object.keys(val).length - 8}` : '';
      return entries.join(' · ') + more;
    }
    case 'objNullable':
      return val === null || val === undefined ? '∅' : _mtreeFormat(val, 'obj');
    case 'pressure': {
      // capacity_pressure { phys, affect, cogload } — compact glanceable.
      if (!val || typeof val !== 'object') return '—';
      return ['phys', 'affect', 'cogload'].map(k =>
        `${k}:${(+val[k] || 0).toFixed(2)}`
      ).join(' · ');
    }
    case 'cortical': {
      if (!val || typeof val !== 'object') return '—';
      const coh = (+val.coherence || 0).toFixed(2);
      const ac = (+val.active_coherence || 0).toFixed(2);
      return `coh:${coh} · active_coh:${ac} · units:${val.active_units}/${val.n_units}`;
    }
    case 'curiosity': {
      if (!val || typeof val !== 'object') return '—';
      const explore = val.should_explore ? '◉ explore' : '○ idle';
      const score = (+val.score || 0).toFixed(2);
      const idle = Math.round(+val.idle_seconds || 0);
      return `score:${score} · idle:${idle}s · ${explore} · n:${val.explore_count || 0}`;
    }
    case 'antenna': {
      if (!val || typeof val !== 'object') return '—';
      const recent = val.recent || [];
      const last = recent[0];
      const tail = last ? ` · last: ${last.kind}` : '';
      return `buf:${val.buffer_size} · obs:${recent.length}${tail}`;
    }
    case 'clock': {
      if (val === null || val === undefined) return '—';
      if (typeof val === 'string') return val;
      if (typeof val === 'object') {
        return Object.entries(val).map(([k, v]) => `${k}:${v}`).join(' · ');
      }
      return String(val);
    }
    case 'histogram': {
      // Distribution renderer — proximity dict {label: ∈ [0, 1]} → inline
      // unicode bars + percent. Argmax highlighted [BRACKETS].
      // Used для `named_state_proximities` к visualise substrate's «state
      // mix» (Igor's «не одно состояние а histogram»).
      if (!val || typeof val !== 'object') return '—';
      const NS_ORDER = [
        'flow', 'stable', 'focus', 'explore',
        'overload', 'apathy', 'burnout', 'insight',
      ];
      const SHORT = {
        // Named states (8)
        flow: 'fl', stable: 'st', focus: 'fo', explore: 'ex',
        overload: 'ov', apathy: 'ap', burnout: 'bu', insight: 'in',
        // Loop engine (V1 port — 4 loops)
        R1_Flow: 'R1', R2_Stress: 'R2',
        B1_Homeostasis: 'B1', B3_Recovery: 'B3',
      };
      // Block-elements bars (▁..█) showed как squares в Windows default
      // fonts. Use clean ASCII percent format instead — argmax highlighted
      // с [BRACKETS]. Substrate's «mix» readable at glance везде.
      const entries = Object.keys(val);
      const order = NS_ORDER.every(k => k in val) ? NS_ORDER : entries;
      let max_k = order[0];
      let max_v = -1;
      for (const k of order) {
        const v = +val[k];
        if (Number.isFinite(v) && v > max_v) { max_v = v; max_k = k; }
      }
      return order.map(k => {
        const v = +val[k] || 0;
        const pct = Math.round(v * 100);
        const label = SHORT[k] || k.slice(0, 2);
        const tag = k === max_k ? `[${label.toUpperCase()}]` : label;
        return `${tag}:${String(pct).padStart(2)}`;
      }).join(' ');
    }
    default: return String(val);
  }
}


function _mtreeRangeClass(val, field) {
  // Returns 'is-ok' | 'is-warn' | 'is-bad' | '' для glance-level coloring.
  if (val === null || val === undefined) return '';
  if (!field.range) return '';
  const r = field.range;
  // Multi-component (pressure): worst-axis-wins.
  if (field.fmt === 'pressure') {
    if (typeof val !== 'object') return '';
    let worst = 'is-ok';
    for (const k of Object.keys(val)) {
      const v = +val[k];
      if (!Number.isFinite(v)) continue;
      if (r.warnHigh && v >= r.warnHigh) return 'is-bad';
      if (r.ok && (v < r.ok[0] || v > r.ok[1])) worst = 'is-warn';
    }
    return worst;
  }
  // Scalar: ok-range → green, outside → yellow.
  const v = +val;
  if (!Number.isFinite(v)) return '';
  if (r.ok && v >= r.ok[0] && v <= r.ok[1]) return 'is-ok';
  if (r.warnHigh && v >= r.warnHigh) return 'is-bad';
  return 'is-warn';
}

// Map field key → field-config (for class lookup during render).
const _MTREE_FIELD_CONFIG = (() => {
  const m = {};
  for (const d of DOMAINS_TREE) {
    for (const f of d.fields) {
      m[`${d.id}::${f.key}`] = f;
    }
  }
  return m;
})();


// Rolling history per metric — for «spread over period» indicator
// («разброс» per Igor's UI cleanup request). Last N polls; std appended
// inline на numeric vitals → «0.52 ±0.03» = «substrate stable» / «±0.20» =
// «volatile». Only tracked for fields that opt in via `spread: true`.
const _MTREE_HISTORY = new Map();  // key → number[]
const _MTREE_HISTORY_LEN = 40;     // ~40 polls @ 1Hz window (sparkline + spread)

// Push one value к а metric's rolling buffer. Single source — both spread
// (std) and sparkline (Chunk C, pt #8) read the same buffer. Returns buffer
// or null for non-numeric.
function _pushHistory(key, val) {
  if (typeof val !== 'number' || !Number.isFinite(val)) return null;
  let buf = _MTREE_HISTORY.get(key);
  if (!buf) {
    buf = [];
    _MTREE_HISTORY.set(key, buf);
  }
  buf.push(val);
  if (buf.length > _MTREE_HISTORY_LEN) buf.shift();
  return buf;
}

function _spreadStd(buf) {
  if (!buf || buf.length < 3) return null;
  const mean = buf.reduce((a, b) => a + b, 0) / buf.length;
  const variance = buf.reduce((a, b) => a + (b - mean) ** 2, 0) / buf.length;
  return Math.sqrt(variance);
}

// Render а tiny sparkline + min/max bounds into а spark leaf cell (pt #8
// «не plain числа, min/max/dynamics»). buf = number[] rolling history.
function _updateSparkline(el, buf) {
  const line = el.querySelector('.mtree-spark-line');
  const bounds = el.querySelector('.mtree-bounds');
  if (!line || !buf || buf.length < 2) return;
  const min = Math.min(...buf);
  const max = Math.max(...buf);
  const range = (max - min) || 1;
  const w = 60, h = 16, pad = 1;
  const stepX = (w - 2 * pad) / (buf.length - 1);
  const pts = buf.map((v, i) => {
    const x = pad + i * stepX;
    const y = h - pad - ((v - min) / range) * (h - 2 * pad);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  line.setAttribute('points', pts);
  if (bounds) {
    const dec = (max < 10) ? 2 : 0;
    bounds.textContent = `${min.toFixed(dec)}–${max.toFixed(dec)}`;
  }
}

function _mtreeBuildOnce() {
  // Build DOM structure once; subsequent updates fill values only.
  const root = document.getElementById('metrics-tree');
  if (!root || root.childNodes.length) return; // already built
  for (const domain of DOMAINS_TREE) {
    const det = document.createElement('details');
    det.className = 'mtree-domain';
    det.dataset.domain = domain.id;
    if (domain.open) det.open = true;
    const summary = document.createElement('summary');
    summary.innerHTML = `${domain.label} <span class="mtree-hint">${escapeHtml(domain.hint)}</span>`;
    det.appendChild(summary);
    const grid = document.createElement('div');
    grid.className = 'mtree-fields';
    for (const f of domain.fields) {
      const key = document.createElement('div');
      key.className = 'mtree-key';
      key.textContent = f.ru || f.key;
      key.title = f.key;  // raw key on hover — devs keep the canonical name
      const val = document.createElement('div');
      const isObj = f.fmt === 'obj' || f.fmt === 'objNullable';
      val.className = 'mtree-val' + (isObj ? ' is-obj' : '') + (f.spark ? ' has-spark' : '');
      val.dataset.field = f.key;
      val.dataset.fmt = f.fmt;
      val.dataset.domain = domain.id;
      if (f.labels) val.dataset.labels = f.labels.join(',');
      if (f.spark) {
        // Spark leaf (pt #8) — value text + inline sparkline + min/max bounds.
        val.innerHTML =
          '<span class="mtree-num">—</span>' +
          '<svg class="mtree-spark" viewBox="0 0 60 16" preserveAspectRatio="none">' +
          '<polyline class="mtree-spark-line" fill="none" stroke="currentColor" stroke-width="1"/>' +
          '</svg>' +
          '<span class="mtree-bounds muted"></span>';
      } else {
        val.textContent = '—';
      }
      grid.appendChild(key);
      grid.appendChild(val);
    }
    det.appendChild(grid);
    root.appendChild(det);
  }
}

function renderMetricsTree(s) {
  const root = document.getElementById('metrics-tree');
  if (!root || !s) return;
  _mtreeBuildOnce();
  // Walk all value slots, fill from snapshot + apply range coloring + spread.
  root.querySelectorAll('.mtree-val').forEach(el => {
    const key = el.dataset.field;
    const fmt = el.dataset.fmt;
    const domain = el.dataset.domain;
    const labels = el.dataset.labels ? el.dataset.labels.split(',') : null;
    // Dotted keys (e.g. «autonomous_life.energy») resolve into nested state.
    const raw = key.indexOf('.') >= 0
      ? key.split('.').reduce((o, k) => (o == null ? o : o[k]), s)
      : s[key];
    let next = _mtreeFormat(raw, fmt, labels);
    const cfg = _MTREE_FIELD_CONFIG[`${domain}::${key}`];
    // Push numeric history once — both spread + sparkline read it.
    const buf = (cfg && (cfg.spread || cfg.spark))
      ? _pushHistory(`${domain}::${key}`, raw) : null;
    // Spread indicator — rolling std appended inline.
    if (cfg && cfg.spread) {
      const std = _spreadStd(buf);
      if (std !== null) next += ` ±${std.toFixed(3)}`;
    }
    if (cfg && cfg.spark) {
      // Spark leaf — value text in .mtree-num, sparkline + bounds rendered.
      const numEl = el.querySelector('.mtree-num');
      if (numEl && numEl.textContent !== next) numEl.textContent = next;
      if (buf) _updateSparkline(el, buf);
    } else {
      if (el.textContent !== next) el.textContent = next;
    }
    // Apply range-based glance class (strip prior, re-apply current).
    if (cfg) {
      el.classList.remove('is-ok', 'is-warn', 'is-bad');
      const cls = _mtreeRangeClass(raw, cfg);
      if (cls) el.classList.add(cls);
    }
  });
}

// ── Влияние · «что на что влияет» (Igor pt #8 — driver-строки) ─────────────
// Derived causality, paradigm-clean: все строки из реальных формул, без
// магических чисел. chem[i] ↔ нейромедиатор (RGK spec, core/projections.py):
//   chem[0]=DA(gain) · chem[1]=5HT(hyst) · chem[2]=NE(aperture) ·
//   chem[3]=ACh(plast) · chem[4]=GABA(damping).
// «Кто вносит вклад» (balance log-decomposition + named_state binding factor)
// считается в Python — core/projections.balance_contributions / named_state_binding,
// surfaced как s.attribution. JS только рисует — формула живёт в одном месте.

// Доминирующий контур ёмкости + его настоящий драйвер. NB: energy НЕ входит
// в capacity напрямую (модулирует baseline chem) — не фейкаем эту связь.
function _capacityDriver(cap) {
  if (!cap || typeof cap !== 'object') return '';
  const e = [
    ['тело (burnout/HRV)', cap.phys],
    ['аффект (valence↓)', cap.affect],
    ['LLM-нагрузка', cap.cogload],
  ].filter(x => typeof x[1] === 'number');
  if (!e.length) return '';
  e.sort((a, b) => b[1] - a[1]);
  const [why, val] = e[0];
  return val < 0.3 ? 'свободно' : `${why} ${val.toFixed(2)}`;
}

// Выученные chem-couplings → человеческие направленные связи. value>0
// усиливает, <0 тормозит (core/couplings.py). delta = Hebbian-сдвиг от baseline.
const _COUPLING_RU = {
  da_ne:      ['дофамин', 'норадреналин'],
  da_5ht:     ['дофамин', 'серотонин'],
  da_valence: ['дофамин', 'настроение'],
  burnout_da: ['выгорание', 'дофамин'],
};

function renderInfluence(s) {
  const el = document.getElementById('influence-content');
  if (!el || !s) return;
  const chem = s.chem || [];
  const hasChem = Array.isArray(chem) && chem.length >= 5;
  const bal = hasChem ? (chem[0] * chem[2] * chem[3]) / Math.max(chem[1] * chem[4], 0.01) : null;
  const ns = s.named_state || '—';
  const cap = s.capacity_pressure || {};
  // «Кто вносит вклад» — derived in Python (s.attribution), see core/projections.
  const ab = (s.attribution || {}).balance || {};
  const an = (s.attribution || {}).named_state || {};

  // balance driver: log-symmetric band; out-of-corridor names the «guilty» axis.
  const balBand = ab.band || (bal == null ? '' : bal < 0.5 ? 'спад' : bal > 1.5 ? 'перегрев' : 'норма');
  let balDriver = 'в коридоре';
  if (ab.dominant_axis && balBand !== 'норма') {
    const arrow = (+ab.dominant_value >= 0.5) ? '↑' : '↓';
    balDriver = `${ab.dominant_axis}${arrow} ${(+ab.dominant_value).toFixed(2)}`;
  }
  // named_state driver: the binding constraint = its smallest fuzzy factor.
  const stateDriver = an.axis
    ? `${an.axis} ${(+an.factor).toFixed(2)} · хочет ${an.want}`
    : '—';

  const _now = (metric, driver) =>
    `<div class="infl-row"><span class="infl-metric">${metric}</span>` +
    `<span class="infl-arrow">←</span>` +
    `<span class="infl-driver">${escapeHtml(driver || '—')}</span></div>`;
  const nowRows =
    (bal != null ? _now(`баланс ${bal > 99 ? '>99' : bal.toFixed(2)} <span class="muted">(${balBand})</span>`, balDriver) : '') +
    _now(`состояние ${escapeHtml(NAMED_STATE_RU[ns] || ns)}`, stateDriver) +
    _now('ёмкость', _capacityDriver(cap));

  const cpl = (s.autonomous_life || {}).couplings || {};
  const cplRows = Object.keys(_COUPLING_RU).filter(k => cpl[k]).map(k => {
    const [a, b] = _COUPLING_RU[k];
    const v = +cpl[k].value;
    const d = +cpl[k].delta;
    const amp = v >= 0;
    const learned = Math.abs(d) >= 0.001
      ? ` <span class="muted">· выучено ${d >= 0 ? '+' : ''}${d.toFixed(3)}</span>` : '';
    return `<div class="infl-cpl infl-cpl-${amp ? 'amp' : 'sup'}">` +
      `<span class="infl-cpl-pair">${escapeHtml(a)} ${amp ? '→' : '⊣'} ${escapeHtml(b)}</span>` +
      `<span class="infl-cpl-val">${v >= 0 ? '+' : ''}${v.toFixed(2)} ${amp ? 'усиливает' : 'тормозит'}</span>${learned}</div>`;
  }).join('');

  el.innerHTML =
    `<div class="infl-block"><div class="infl-head">Сейчас — что гонит метрики</div>${nowRows}</div>` +
    `<div class="infl-block"><div class="infl-head">Выученные связи — что на что влияет</div>` +
    `${cplRows || '<div class="muted">couplings ещё не surfaced</div>'}</div>`;
}

// ── Качество волны (Igor pt #6) — перенесено из Metrics tree в Wave tab.
// distinctness / aperture / spectral FFT + PLV (phase-locking ритмов).
function renderWaveQuality(s) {
  const el = document.getElementById('wave-quality-content');
  if (!el || !s) return;
  const f3 = v => typeof v === 'number' ? v.toFixed(3) : '—';
  const ap = typeof s.aperture_radians === 'number'
    ? `${(s.aperture_radians * 180 / Math.PI).toFixed(0)}°`
    : '—';
  const apSub = typeof s.aperture_radians === 'number' ? `${s.aperture_radians.toFixed(2)} rad` : 'NE-driven cone';
  const sc = s.spectral_cortical || {};
  const plv = (s.spectral_body || {}).plv || {};
  const bio = s.bio || {};
  const auto = bio.autonomic || {};
  const f0 = v => typeof v === 'number' ? v.toFixed(0) : '—';
  // Entrainment readout — your real pulse + HRV coherence (Polar), next to baddle's.
  const ps = (typeof _polarStatus !== 'undefined' && _polarStatus) ? _polarStatus : {};
  const polarLine = (ps.connected && ps.hr != null)
    ? `<div class="wq-plv-row"><span>твой пульс (Polar)</span><span>${Math.round(ps.hr)} уд/мин${ps.coherence != null ? ` · когерентность ${(+ps.coherence).toFixed(2)}` : ''}</span></div>`
    : '';
  el.innerHTML =
    `<div class="metric-row">
      <div class="metric-tile"><div class="metric-label">Distinctness</div>
        <div class="metric-value">${f3(s.distinctness)}</div>
        <div class="metric-sub muted">резкость паттерна</div></div>
      <div class="metric-tile"><div class="metric-label">Aperture</div>
        <div class="metric-value">${ap}</div>
        <div class="metric-sub muted">${apSub}</div></div>
      <div class="metric-tile"><div class="metric-label">Cortical peak</div>
        <div class="metric-value">${sc.peak_freq ?? '—'}</div>
        <div class="metric-sub muted">uniformity ${f3(sc.uniformity)}</div></div>
    </div>
    <div class="wq-plv">
      <div class="wq-plv-head muted">Биологическое время — живой ритм (быстрее при возбуждении)</div>
      <div class="wq-plv-row"><span>сердце</span><span>${f0(bio.hr_bpm)} уд/мин</span></div>
      <div class="wq-plv-row"><span>дыхание</span><span>${f0(bio.breath_per_min)} /мин</span></div>
      <div class="wq-plv-row"><span>ВНС · симп ↔ парасимп</span><span>${escapeHtml(auto.tone_ru || '—')}</span></div>
      ${polarLine}
    </div>
    <div class="wq-plv">
      <div class="wq-plv-head muted">Phase-locking (PLV) — связность ритмов</div>
      <div class="wq-plv-row"><span>дыхание ↔ кортекс</span><span>${f3(plv.breath_cortical)}</span></div>
      <div class="wq-plv-row"><span>дыхание ↔ сердце</span><span>${f3(plv.breath_hr)}</span></div>
      <div class="wq-plv-row"><span>сердце ↔ кортекс</span><span>${f3(plv.hr_cortical)}</span></div>
    </div>`;
}

// ── Resonance analyzer — human (RR) ↔ baddle (body + cortical) spectrum ──
// One log-frequency canvas (0.02–2.5 Hz): baddle's whole fast spectrum (breath /
// heart / cortical «thinking») + the human's RR spectrum overlaid in the bio
// band. Marked maxima = the rhythms; resonance = peak alignment where they meet.
let _resonanceWired = false;
let _resonanceTestOn = false;

function _postHrvSim(extra) {
  const b = document.getElementById('rt-breath');
  const p = document.getElementById('rt-pulse');
  if (!b || !p) return;
  const body = Object.assign({
    breath_hz: parseFloat(b.value),
    baseline_rr_ms: 60000 / parseFloat(p.value),
  }, extra || {});
  fetch('/api/hrv-sim', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).catch(() => {});
}

function _wireResonanceTest() {
  const btn = document.getElementById('resonance-test-btn');
  const breath = document.getElementById('rt-breath');
  const pulse = document.getElementById('rt-pulse');
  if (!btn || !breath || !pulse) return false;
  btn.addEventListener('click', () => {
    _resonanceTestOn = !_resonanceTestOn;
    _postHrvSim({ action: _resonanceTestOn ? 'start' : 'stop' });
    btn.textContent = _resonanceTestOn ? '⏸ остановить тест-ритм' : '▶ запустить тест-ритм';
    btn.classList.toggle('active', _resonanceTestOn);
  });
  const onSlide = () => {
    document.getElementById('rt-breath-val').textContent = (+breath.value).toFixed(2);
    document.getElementById('rt-pulse-val').textContent = Math.round(+pulse.value);
    if (_resonanceTestOn) _postHrvSim();
  };
  breath.addEventListener('input', onSlide);
  pulse.addEventListener('input', onSlide);
  return true;
}

// Analyzer interaction — drag to zoom into a frequency window (cuts the loud
// timewave «grid» tones + renormalizes so the chosen band fills the height),
// drag inside a zoomed view to pan it, double-click to reset to the full 6 decades.
let _lastSpec = null;        // last sp payload (redraw on interaction)
let _specSel = null;         // {lo, hi} freq window (Hz), or null = full
let _specDrag = null;        // active drag: {mode:'brush'|'pan', x0, x1, sel0}
let _specView = null;        // {logmin, logmax, padL, plotW} — for px↔freq in handlers
let _specCanvasWired = false;
const _SPEC_FMIN = 1e-6, _SPEC_FMAX = 2.5;

function _wireSpectrumCanvas() {
  const canvas = document.getElementById('resonance-canvas');
  if (!canvas) return false;
  const evX = e => {
    const r = canvas.getBoundingClientRect();
    return (e.clientX - r.left) / r.width * canvas.width;
  };
  canvas.style.cursor = 'crosshair';
  canvas.addEventListener('mousedown', e => {
    _specDrag = _specSel
      ? { mode: 'pan', x0: evX(e), sel0: { ..._specSel } }
      : { mode: 'brush', x0: evX(e), x1: evX(e) };
    e.preventDefault();
  });
  window.addEventListener('mousemove', e => {
    if (!_specDrag || !_specView) return;
    const x = evX(e);
    if (_specDrag.mode === 'brush') {
      _specDrag.x1 = x;
    } else {
      const span = Math.log10(_specDrag.sel0.hi) - Math.log10(_specDrag.sel0.lo);
      let dlog = -(x - _specDrag.x0) / _specView.plotW * span;
      let nlo = Math.log10(_specDrag.sel0.lo) + dlog;
      let nhi = Math.log10(_specDrag.sel0.hi) + dlog;
      const LM = Math.log10(_SPEC_FMIN), LX = Math.log10(_SPEC_FMAX);
      if (nlo < LM) { nhi += LM - nlo; nlo = LM; }
      if (nhi > LX) { nlo -= nhi - LX; nhi = LX; }
      _specSel = { lo: Math.pow(10, nlo), hi: Math.pow(10, nhi) };
    }
    _drawSpectrum();
  });
  window.addEventListener('mouseup', () => {
    if (_specDrag && _specDrag.mode === 'brush' && _specView) {
      const a = Math.min(_specDrag.x0, _specDrag.x1), b = Math.max(_specDrag.x0, _specDrag.x1);
      if (b - a > 6) {
        const fx = px => Math.pow(10, _specView.logmin
          + Math.max(0, Math.min(1, (px - _specView.padL) / _specView.plotW))
          * (_specView.logmax - _specView.logmin));
        const lo = fx(a), hi = fx(b);
        if (hi > lo) _specSel = { lo, hi };
      }
    }
    _specDrag = null;
    _drawSpectrum();
  });
  canvas.addEventListener('dblclick', () => { _specSel = null; _drawSpectrum(); });
  return true;
}

function renderSpectrum(s) {
  if (!_resonanceWired) _resonanceWired = _wireResonanceTest();
  if (!_specCanvasWired) _specCanvasWired = _wireSpectrumCanvas();
  if (s && s.spectrum) _lastSpec = s.spectrum;
  _drawSpectrum();
}

function _drawSpectrum() {
  const sp = _lastSpec;
  const canvas = document.getElementById('resonance-canvas');
  if (!canvas || !sp) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const padL = 6, padR = 6, padT = 12, padB = 20;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const grid = sp.grid || [];
  const N = grid.length;
  if (N < 2) return;
  const vlo = _specSel ? _specSel.lo : grid[0];
  const vhi = _specSel ? _specSel.hi : grid[N - 1];
  const logmin = Math.log10(vlo), logmax = Math.log10(vhi);
  _specView = { logmin, logmax, padL, plotW };
  const xAt = f => padL + (Math.log10(f) - logmin) / (logmax - logmin) * plotW;
  const yAt = p => padT + (1 - Math.max(0, Math.min(1, p))) * plotH;
  const inView = f => f >= vlo && f <= vhi;
  // index sub-range within the window (+1 each side for line continuity)
  let i0 = 0, i1 = N - 1;
  while (i0 < N - 1 && grid[i0] < vlo) i0++;
  while (i1 > 0 && grid[i1] > vhi) i1--;
  i0 = Math.max(0, i0 - 1); i1 = Math.min(N - 1, i1 + 1);
  const winMax = power => {
    let m = 0;
    for (let i = i0; i <= i1; i++) m = Math.max(m, power[i] || 0);
    return m || 1;
  };

  // Bio/resonance zone (≥0.05 Hz) — where the human overlaps baddle.
  const bioX = Math.max(padL, Math.min(padL + plotW, xAt(0.05)));
  ctx.fillStyle = 'rgba(245,158,11,0.04)';
  ctx.fillRect(bioX, padT, (padL + plotW) - bioX, plotH);

  // freq grid lines + ticks (filtered to the view; endpoints when zoomed)
  ctx.strokeStyle = '#1a1f30'; ctx.lineWidth = 0.5;
  ctx.fillStyle = '#52525b'; ctx.font = '9px ui-monospace, monospace'; ctx.textAlign = 'center';
  const fmt = t => t < 0.001 ? t.toExponential(0) : (t < 1 ? String(t) : String(t));
  let nTicks = 0;
  for (const t of [1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 1, 2.5]) {
    if (!inView(t)) continue;
    const x = xAt(t); nTicks++;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
    ctx.fillText(fmt(t), x, H - 7);
  }
  if (_specSel && nTicks < 3) {  // narrow window — label the edges
    ctx.fillText(vlo.toPrecision(2), xAt(vlo) + 12, H - 7);
    ctx.fillText(vhi.toPrecision(2), xAt(vhi) - 12, H - 7);
  }
  ctx.fillStyle = '#71717a'; ctx.textAlign = 'right';
  ctx.fillText('Гц', W - padR, H - 7);

  const trace = (power, fill, stroke, lw) => {
    if (!power || power.length !== N) return;
    const m = winMax(power);
    const py = i => yAt((power[i] || 0) / m);
    if (fill) {
      ctx.beginPath(); ctx.moveTo(xAt(grid[i0]), yAt(0));
      for (let i = i0; i <= i1; i++) ctx.lineTo(xAt(grid[i]), py(i));
      ctx.lineTo(xAt(grid[i1]), yAt(0)); ctx.closePath();
      ctx.fillStyle = fill; ctx.fill();
    }
    ctx.beginPath();
    for (let i = i0; i <= i1; i++) {
      const x = xAt(grid[i]), y = py(i);
      if (i === i0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke();
  };
  trace((sp.baddle || {}).power, 'rgba(34,211,238,0.10)', '#22d3ee', 1.4);
  const humanSig = sp.human && sp.human.has_signal;
  if (humanSig) trace(sp.human.power, null, '#f59e0b', 1.6);

  // peak markers — only those inside the view
  const peakLine = (f, color) => {
    if (!f || !inView(f)) return;
    const x = xAt(f);
    ctx.strokeStyle = color; ctx.globalAlpha = 0.45; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = 1;
  };
  const peakLabel = (f, color, text, y, showFreq = true) => {
    if (!f || !inView(f)) return;
    const x = xAt(f), right = x > W - 78;
    ctx.fillStyle = color; ctx.font = '9px ui-monospace, monospace';
    ctx.textAlign = right ? 'right' : 'left';
    const txt = showFreq ? `${text} ${f.toFixed(2)}` : text;
    ctx.fillText(txt, right ? x - 3 : x + 3, y);
  };
  const bpk = (sp.baddle || {}).peaks || {};
  const hpk = (sp.human || {}).peaks || {};
  const TW = '#5eead4', MOOD = '#f472b6';
  peakLine(bpk.infradian, TW); peakLabel(bpk.infradian, TW, 'недельный', padT + 9, false);
  peakLine(bpk.circadian, TW); peakLabel(bpk.circadian, TW, 'суточный', padT + 21, false);
  peakLine(bpk.ultradian, TW); peakLabel(bpk.ultradian, TW, '90-мин', padT + 9, false);
  peakLine(bpk.mood, MOOD); peakLabel(bpk.mood, MOOD, 'настроение', padT + 21, false);
  peakLine(bpk.thinking, '#a78bfa'); peakLabel(bpk.thinking, '#a78bfa', 'мышление', padT + 9);
  peakLine(bpk.breath, '#22d3ee'); peakLabel(bpk.breath, '#22d3ee', 'дых', padT + 21);
  peakLine(bpk.heart, '#22d3ee'); peakLabel(bpk.heart, '#22d3ee', 'сердце', padT + 33);
  if (humanSig) {
    peakLine(hpk.breath, '#f59e0b'); peakLabel(hpk.breath, '#f59e0b', 'ты·дых', padT + plotH - 14);
    peakLine(hpk.heart, '#f59e0b'); peakLabel(hpk.heart, '#f59e0b', 'ты·сердце', padT + plotH - 3);
  }

  // brush rectangle (during a drag-select)
  if (_specDrag && _specDrag.mode === 'brush') {
    const a = Math.min(_specDrag.x0, _specDrag.x1), b = Math.max(_specDrag.x0, _specDrag.x1);
    ctx.fillStyle = 'rgba(148,163,184,0.18)';
    ctx.fillRect(a, padT, b - a, plotH);
    ctx.strokeStyle = 'rgba(148,163,184,0.6)'; ctx.lineWidth = 0.75;
    ctx.strokeRect(a, padT, b - a, plotH);
  }
  // hint
  ctx.fillStyle = '#52525b'; ctx.font = '9px ui-monospace, monospace'; ctx.textAlign = 'left';
  ctx.fillText(_specSel ? '2× клик — весь спектр · тащи — сдвиг' : 'выдели мышью — зум', padL + 2, padT + 9);

  // readout — resonance number + per-channel alignment
  const r = sp.resonance || {};
  const ro = document.getElementById('resonance-readout');
  if (ro) {
    const pct = Math.round((r.value || 0) * 100);
    const col = r.value > 0.66 ? '#34d399' : r.value > 0.33 ? '#f59e0b' : '#f87171';
    const lead = r.lead ? ` · ведёт ${r.lead}` : '';
    const f2 = v => typeof v === 'number' ? v.toFixed(2) : '—';
    ro.innerHTML =
      `<div class="wq-plv-row"><span>Резонанс</span><span style="color:${col}">${humanSig ? pct + '% · ' + escapeHtml(r.band || '') + lead : 'нет сигнала человека — запусти тест ниже'}</span></div>
       <div class="wq-plv-row"><span>дыхание · совпадение</span><span>${humanSig ? f2(r.breath) : '—'}</span></div>
       <div class="wq-plv-row"><span>сердце · совпадение</span><span>${humanSig ? f2(r.heart) : '—'}</span></div>`;
  }
}

// Live-typing tone — the cortical field's response to your in-progress text
// pre-tunes the felt cone (engagement = converge, openness = diverge). Fades a
// few seconds after you stop typing (server stamps ts; goes quiet on send).
function renderInputTone(s) {
  const el = document.getElementById('input-tone');
  if (!el) return;
  const t = s && s.cortical_tone;
  const fresh = t && t.ts && (Date.now() / 1000 - t.ts) < 4.0;
  if (!fresh) { el.hidden = true; el.textContent = ''; return; }
  if (t.effect === 'engagement') {
    el.textContent = '◊ тема складывается · вовлечённость ▲';
    el.style.color = '#34d399';
  } else if (t.effect === 'openness') {
    el.textContent = '◊ новое · открытость ▲';
    el.style.color = '#60a5fa';
  } else {
    el.hidden = true; el.textContent = ''; return;
  }
  el.hidden = false;
}

// Identity recognition — «whose hand is this?» (stylometry + typing cadence).
// Shows only when the hand reads as unfamiliar (a different person typing).
function renderIdentity(s) {
  const el = document.getElementById('identity-chip');
  if (!el) return;
  const id = s && s.identity;
  if (!id) { el.hidden = true; el.textContent = ''; return; }
  if (id.switched) {                          // recognised a DIFFERENT known hand
    el.textContent = '◊ узнаю — это снова знакомая рука';
    el.style.color = '#34d399';
    el.hidden = false;
    return;
  }
  if (id.familiar === false) {                 // far from every known hand
    const pct = Math.round((id.unfamiliarity || 0) * 100);
    el.textContent = `◊ не узнаю почерк (${pct}%) · это точно ты?`;
    el.style.color = '#f59e0b';
    el.hidden = false;
    return;
  }
  el.hidden = true; el.textContent = '';       // it's you — quiet
}

// State-conditional surprise — your committed message landed under the substrate's
// PRECISION (Q): it predicts the next input from a sharp «current thread» + a broad
// «weather», weighted by how focused it is. So it only SPEAKS when it was focused
// (had a sharp prediction) — did you confirm the thread (in sync) or jump (jolt)?
// Open / cold = quiet (no committed prediction to confirm or violate). Fires on a
// NEW committed message (ts change), shown briefly, then fades.
let _lastSurpriseTs = 0;
let _surpriseHideTimer = null;
function renderInputSurprise(s) {
  const el = document.getElementById('surprise-chip');
  if (!el) return;
  const su = s && s.input_surprise;
  if (!su || !su.ts || su.ts === _lastSurpriseTs) return;  // only react to a new message
  const first = (_lastSurpriseTs === 0);
  _lastSurpriseTs = su.ts;
  if (first) return;                                        // don't flash a stale one on load
  const focus = su.focus || 0;
  const jolt = su.surprise || 0;
  let txt = '', col = '';
  if (focus >= 0.25 && jolt > 0.45) {                       // focused + a jump → rattled
    txt = `◊ был сосредоточен — резкая смена темы встряхнула (${Math.round(jolt * 100)}%)`;
    col = '#f59e0b';
  } else if (focus >= 0.25 && jolt < 0.2) {                 // focused + on-thread → in sync
    txt = '◊ мы в одной нити · я тебя предугадал';
    col = '#34d399';
  } else { el.hidden = true; el.textContent = ''; return; } // open / cold / middling → quiet
  el.textContent = txt;
  el.style.color = col;
  el.hidden = false;
  if (_surpriseHideTimer) clearTimeout(_surpriseHideTimer);
  _surpriseHideTimer = setTimeout(() => { el.hidden = true; el.textContent = ''; }, 6000);
}

// Fragility index — critical-slowing-down readout (observe-only). The «how
// brittle right now» third observable beside balance + phase trajectory.
function renderFragility(s) {
  const el = document.getElementById('fragility-content');
  if (!el) return;
  const fr = s && s.fragility;
  if (!fr) {
    el.innerHTML = '<div class="muted" style="font-size:12px">копится история… нужно несколько минут хим-траектории для оценки восстановления</div>';
    return;
  }
  const idx = fr.index || 0;
  const col = idx > 0.6 ? '#f87171' : idx > 0.3 ? '#f59e0b' : '#34d399';
  const axes = (fr.rising_axes || []);
  const axesTxt = axes.length ? axes.join(' · ') : '—';
  const order = ['gain', 'hyst', 'aperture', 'plasticity', 'damping'];
  const pa = fr.per_axis || {};
  let rows = '';
  for (const k of order) {
    const a = pa[k]; if (!a) continue;
    const rec = (a.recovery != null && a.recovery > 0) ? ` · возврат ${(+a.recovery).toFixed(1)}` : '';
    rows += `<div class="wq-plv-row"><span>${escapeHtml(a.ru)}${a.rising ? ' ↑' : ''}</span>` +
      `<span style="color:${a.rising ? '#f59e0b' : '#71717a'}">AC ${(a.autocorr || 0).toFixed(2)}${rec}</span></div>`;
  }
  el.innerHTML =
    `<div class="metric-row">
       <div class="metric-tile"><div class="metric-label">Индекс</div>
         <div class="metric-value" style="color:${col}">${Math.round(idx * 100)}%</div>
         <div class="metric-sub muted">${escapeHtml(fr.band || '')}</div></div>
       <div class="metric-tile"><div class="metric-label">Замедляются</div>
         <div class="metric-value" style="font-size:15px">${fr.n_rising || 0} / 5</div>
         <div class="metric-sub muted">${escapeHtml(axesTxt)}</div></div>
     </div>
     <div class="wq-plv">
       <div class="wq-plv-head muted">Восстановление по осям (AC = лаг-1 автокорреляция · возврат = тиков назад в коридор; ↑ = медленнее)</div>
       ${rows}
     </div>
     <div class="muted" style="font-size:11px;margin-top:6px">вероятностный ранний сигнал, не прогноз срыва · сигнал = согласованный рост по нескольким осям</div>`;
}

// Voice audio-spectrum — live FFT off the mic AnalyserNode (browser-only). The
// audio modality of the resonance idea: a log-frequency analyzer of the human
// voice (20 Hz – 20 kHz). One-sided for now (baddle emits no audio yet) — becomes
// a two-way resonance once baddle learns to speak. Drawn from the avatar rAF loop.
let _voiceFreqBuf = null;

function drawVoiceSpectrum() {
  const canvas = document.getElementById('voice-spectrum-canvas');
  if (!canvas || canvas.offsetParent === null) return;   // hidden tab → skip
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const padL = 6, padR = 6, padT = 8, padB = 16;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const an = (typeof micState !== 'undefined' && micState) ? micState.analyser : null;
  const nyq = (an && an.context) ? an.context.sampleRate / 2 : 22050;
  const fmin = 20, fmax = Math.min(20000, nyq);
  const lmin = Math.log10(fmin), lmax = Math.log10(fmax);
  const xAt = f => padL + (Math.log10(f) - lmin) / (lmax - lmin) * plotW;
  const yAt = v => padT + (1 - Math.max(0, Math.min(1, v))) * plotH;

  ctx.strokeStyle = '#1a1f30'; ctx.lineWidth = 0.5;
  ctx.fillStyle = '#52525b'; ctx.font = '9px ui-monospace, monospace'; ctx.textAlign = 'center';
  for (const t of [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]) {
    if (t < fmin || t > fmax) continue;
    const x = xAt(t);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
    ctx.fillText(t >= 1000 ? (t / 1000) + 'k' : String(t), x, H - 4);
  }
  ctx.fillStyle = '#71717a'; ctx.textAlign = 'right';
  ctx.fillText('Гц', W - padR, H - 4);

  if (!an) {
    ctx.fillStyle = '#71717a'; ctx.textAlign = 'center';
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillText('включи микрофон 🎤 — baddle услышит твой голос', W / 2, H / 2);
    return;
  }
  const n = an.frequencyBinCount;
  if (!_voiceFreqBuf || _voiceFreqBuf.length !== n) _voiceFreqBuf = new Uint8Array(n);
  an.getByteFrequencyData(_voiceFreqBuf);
  const binHz = nyq / n;
  const cols = plotW | 0;
  const pts = new Array(cols + 1);
  let peakV = 0, peakF = 0;
  for (let px = 0; px <= cols; px++) {
    const f = Math.pow(10, lmin + (px / cols) * (lmax - lmin));
    const bin = Math.min(n - 1, Math.max(0, Math.round(f / binHz)));
    const v = _voiceFreqBuf[bin] / 255;
    pts[px] = v;
    if (v > peakV) { peakV = v; peakF = f; }
  }
  ctx.beginPath(); ctx.moveTo(padL, yAt(0));
  for (let px = 0; px <= cols; px++) ctx.lineTo(padL + px, yAt(pts[px]));
  ctx.lineTo(padL + cols, yAt(0)); ctx.closePath();
  ctx.fillStyle = 'rgba(245,158,11,0.12)'; ctx.fill();
  ctx.beginPath();
  for (let px = 0; px <= cols; px++) {
    const y = yAt(pts[px]);
    if (px === 0) ctx.moveTo(padL, y); else ctx.lineTo(padL + px, y);
  }
  ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 1.3; ctx.stroke();
  if (peakV > 0.25 && peakF > 0) {
    const x = xAt(peakF), right = x > W - 80;
    ctx.strokeStyle = '#f59e0b'; ctx.globalAlpha = 0.5; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    ctx.fillStyle = '#f59e0b'; ctx.textAlign = right ? 'right' : 'left';
    const lbl = peakF >= 1000 ? (peakF / 1000).toFixed(1) + 'k Гц' : Math.round(peakF) + ' Гц';
    ctx.fillText('пик ' + lbl, right ? x - 3 : x + 3, padT + 10);
  }
}

function renderGoalsCapacityStrip(s) {
  // Goals tab — aggregate task-acceptance verdict от per-contour
  // capacity_pressure (phys / affect / cogload). Reads `s.capacity_pressure`
  // (projection — set by `process.state_snapshot._capacity`).
  const verdictEl = document.getElementById('goals-capacity-verdict');
  const detailEl = document.getElementById('goals-capacity-detail');
  if (!verdictEl || !detailEl || !s) return;
  const cap = s.capacity_pressure || {};
  const phys = +cap.phys || 0;
  const affect = +cap.affect || 0;
  const cogload = +cap.cogload || 0;
  const peak = Math.max(phys, affect, cogload);
  let verdict, cls;
  if (peak >= 0.75) {
    verdict = '🔴 BLOCK · overload';
    cls = 'is-block';
  } else if (peak >= 0.5) {
    verdict = '🟡 CAUTION · one contour depleted';
    cls = 'is-caution';
  } else {
    verdict = '🟢 ACCEPT · capacity ok';
    cls = 'is-accept';
  }
  verdictEl.textContent = verdict;
  verdictEl.className = 'capacity-verdict ' + cls;
  detailEl.textContent =
    `phys ${phys.toFixed(2)} · affect ${affect.toFixed(2)} · cogload ${cogload.toFixed(2)}`;
}

async function loadGoalsTasks() {
  try {
    const goalsR = await fetch('/api/goals');
    const goals = (await goalsR.json()).goals || [];
    goalsCache = goals;
    renderGoals(goals);
  } catch (e) { console.error(e); }
  loadTasks();
  loadTasksToday();
  loadActiveTask();
  loadChangelog();
  loadOwnWeek();
}

// ── Tasks (V1 goal/task port — Chunk 7 UI) ────────────────────────────────

let tasksCache = [];

async function loadTasks() {
  try {
    const r = await fetch('/api/tasks?origin=user');
    const tasks = (await r.json()).tasks || [];
    tasksCache = tasks;
    renderTasks(tasks);
    const metaEl = document.getElementById('tasks-meta');
    if (metaEl) {
      const live = tasks.filter(t => !['done', 'abandoned'].includes(t.status));
      const touched = tasks.filter(t => t.touched_today);
      metaEl.textContent = `${live.length} live · ${touched.length} touched today`;
    }
  } catch (e) { console.error(e); }
}

async function loadTasksToday() {
  const listEl = document.getElementById('tasks-today-list');
  if (!listEl) return;
  try {
    const r = await fetch('/api/tasks/select-for-day');
    const d = await r.json();
    const tasks = d.tasks || [];
    if (tasks.length === 0) {
      listEl.textContent = '— (capacity полна или нет live tasks)';
      listEl.classList.add('muted');
    } else {
      listEl.classList.remove('muted');
      listEl.innerHTML = tasks.map(t => {
        const cat = t.category ? ` <span class="muted">[${t.category}]</span>` : '';
        return `<span class="chip" data-task-today="${t.id}">${escapeHtml(t.text)}${cat}</span>`;
      }).join(' ');
    }
  } catch (e) { console.error(e); }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

function renderTasks(tasks) {
  const list = document.getElementById('tasks-list');
  if (!list) return;
  // Newest-first; sort already done by API but keep visual stable.
  const live = tasks.filter(t => !['done', 'abandoned'].includes(t.status));
  const recent_done = tasks
    .filter(t => ['done', 'abandoned'].includes(t.status))
    .slice(0, 5);
  const items = [...live, ...recent_done];
  if (items.length === 0) {
    list.innerHTML = '<li class="muted">— нет задач</li>';
    return;
  }
  list.innerHTML = items.map(t => renderTaskItem(t)).join('');
  list.querySelectorAll('[data-task-action]').forEach(btn => {
    btn.addEventListener('click', handleTaskAction);
  });
  list.querySelectorAll('[data-plan-edit]').forEach(btn => {
    btn.addEventListener('click', () => openPlanEdit(parseInt(btn.dataset.planEdit, 10)));
  });
}

function renderTaskItem(t) {
  const statusBadge = `<span class="task-status task-status-${t.status}">${t.status}</span>`;
  const cat = t.category
    ? ` <span class="muted">[${escapeHtml(t.category)}]</span>` : '';
  const dl = t.deadline_ts
    ? ` <span class="muted">⏰ ${new Date(t.deadline_ts * 1000).toLocaleDateString()}</span>`
    : '';
  const touched = t.touched_today
    ? ' <span class="chip" title="touched сегодня (switched-away)">↩</span>' : '';
  // Calibration chip (Chunk 7c) — substrate's «~N мин» when ratio known.
  let est = '';
  if (t.effective_minutes_est && t.category_ratio_mean) {
    const r = t.category_ratio_mean.toFixed(2);
    const n = t.category_ratio_count;
    est = ` <span class="chip task-eff" title="substrate ожидает (×${r} калибровка от ${n} задач)">~${t.effective_minutes_est} мин</span>`;
  } else if (t.base_minutes) {
    est = ` <span class="muted">${t.base_minutes} мин</span>`;
  }
  // Category readiness chip — substrate's «готов сейчас» для cat (paradigm
  // decision #4). Shown only when readiness data available.
  let readyTag = '';
  if (t.category_readiness !== undefined && t.category_readiness !== null) {
    const r = t.category_readiness;
    const pct = Math.round(r * 100);
    const hue = Math.round(r * 120);
    readyTag = ` <span class="chip task-readiness" style="color:hsl(${hue}, 70%, 65%);border-color:hsl(${hue}, 55%, 40%)" title="substrate готовность ${pct}% (fuzzy formula + observations)">${pct}%</span>`;
  }
  // Historical 4F tag (Chunk 8e) — substrate помнит похожее состояние.
  let histTag = '';
  if (t.historical_4f) {
    const lbl = t.historical_4f.label;
    const sim = t.historical_4f.similarity;
    const emoji = lbl === 'fight' ? '✊' : lbl === 'flight' ? '🏃' : '🧊';
    histTag = ` <span class="chip task-historical-4f task-h4f-${lbl}" title="substrate помнит ${lbl} в похожем состоянии (sim ${sim})">${emoji}</span>`;
  }
  // Weekend-OK flag — task may be scheduled on weekends.
  const weekendTag = t.weekend_ok
    ? ` <span class="chip" style="font-size:11px" title="можно на выходных">вых</span>` : '';
  // Baddle-suggested task (assertiveness action over the user's world).
  let baddleTag = '';
  if (t.suggested_by === 'baddle') {
    baddleTag = ` <span class="chip" style="color:#22d3ee;border-color:#1a4a55" title="baddle предложил это сам (из твоего состояния)">◊ baddle</span>`;
  }
  let actions = '';
  if (!['done', 'abandoned'].includes(t.status)) {
    if (t.status === 'in_progress') {
      actions += `<button class="btn-positive" data-task-action="complete" data-id="${t.id}" title="завершить">✓</button>`;
      actions += `<button data-task-action="touch" data-id="${t.id}" title="отложить с touched_today">↩</button>`;
      actions += `<button data-task-action="stop" data-id="${t.id}" title="стоп без флага">■</button>`;
    } else {
      actions += `<button data-task-action="start" data-id="${t.id}" title="начать">▶</button>`;
      actions += `<button class="btn-positive" data-task-action="complete" data-id="${t.id}" title="отметить done">✓</button>`;
      actions += `<button data-task-action="defer" data-id="${t.id}" title="отложить">⏸</button>`;
      actions += `<button class="btn-danger" data-task-action="abandon" data-id="${t.id}" title="отказаться">✕</button>`;
    }
  }
  // Multi-day plan rows (baddle split a big task across days по ритму).
  let planRows = '';
  const plan = t.day_plan;
  if (plan && plan.sessions && plan.sessions.length) {
    const adj = plan.user_adjusted ? ' · правлено' : '';
    const head = (plan.fits
      ? `◊ раскидано на ${plan.days} дн`
      : `◊ ${plan.days} дн · ⚠ к сроку не успеть даже так`) + adj
      + ` <button class="icon-btn" data-plan-edit="${t.id}" title="редактировать план" style="font-size:11px;padding:0 4px">✏</button>`;
    const rows = plan.sessions.map(s => {
      const isWknd = (s.label || '').indexOf('выходной') === 0;
      const col = isWknd ? '#c98a8a' : 'var(--text, #ccc)';
      const blocks = (s.blocks && s.blocks.length)
        ? s.blocks.join(' ☕ ') + 'м'
        : `${s.minutes}м`;
      return `<div style="display:flex;gap:8px;justify-content:space-between;color:${col}">`
        + `<span>${s.date.slice(5)} ${s.weekday}</span>`
        + `<span title="блоки фокуса ≤90м, ☕ = перерыв 20м">${blocks}</span>`
        + `<span class="muted">${escapeHtml(s.label || '')}</span></div>`;
    }).join('');
    planRows = `<div class="task-dayplan" style="margin-top:4px;padding-left:8px;`
      + `border-left:2px solid #2a3550;font-size:12px">`
      + `<div class="muted" style="margin-bottom:2px">${head}</div>${rows}</div>`;
  }
  const cls = `task-item task-${t.status}` + (t.touched_today ? ' task-touched' : '');
  return `<li class="${cls}">
    ${statusBadge}
    <span class="task-text">${escapeHtml(t.text)}</span>${cat}${est}${readyTag}${histTag}${dl}${touched}${weekendTag}${baddleTag}
    <span class="task-actions">${actions}</span>
    ${planRows}
  </li>`;
}

async function handleTaskAction(ev) {
  const btn = ev.currentTarget;
  const action = btn.getAttribute('data-task-action');
  const id = btn.getAttribute('data-id');
  if (!action || !id) return;
  const url = `/api/tasks/${id}/${action}`;
  try {
    const r = await fetch(url, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({}),
    });
    await r.json();
  } catch (e) { console.error(e); }
  loadGoalsTasks();
}

const taskAddForm = document.getElementById('task-add-form');
if (taskAddForm) {
  taskAddForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const inp = document.getElementById('task-input');
    const text = (inp?.value || '').trim();
    if (!text) return;
    const body = {text};
    const cat = document.getElementById('task-category')?.value;
    if (cat) body.category = cat;
    const minutes = document.getElementById('task-minutes')?.value;
    if (minutes) body.base_minutes = parseInt(minutes, 10);
    const compl = document.getElementById('task-complexity')?.value;
    if (compl !== undefined && compl !== '') body.complexity = parseFloat(compl);
    const vEl = document.getElementById('task-v');
    const uEl = document.getElementById('task-u');
    const iEl = document.getElementById('task-interest');
    // Send Power inputs only if at least one slider touched (data-touched attr).
    // Simpler heuristic: always send them since they have default values.
    if (vEl) body.v = parseFloat(vEl.value);
    if (uEl) body.u = parseFloat(uEl.value);
    if (iEl) body.interest = parseFloat(iEl.value);
    const wkEl = document.getElementById('task-weekend-ok');
    if (wkEl && wkEl.checked) body.weekend_ok = true;
    try {
      const r = await fetch('/api/tasks', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body),
      });
      const d = await r.json();
      if (d.ok) {
        inp.value = '';
        const minEl = document.getElementById('task-minutes');
        if (minEl) minEl.value = '';
        if (wkEl) wkEl.checked = false;
        loadGoalsTasks();
      }
    } catch (e) { console.error(e); }
  });
}

const tasksTodayRefresh = document.getElementById('tasks-today-refresh');
if (tasksTodayRefresh) {
  tasksTodayRefresh.addEventListener('click', loadTasksToday);
}

// ── Portfolio (план недели) — все задачи по дням, бюджет по ритму ──────────
async function openPortfolio() {
  const modal = document.getElementById('portfolio-modal');
  if (!modal) return;
  modal.hidden = false;
  const body = document.getElementById('portfolio-body');
  const meta = document.getElementById('portfolio-meta');
  if (body) body.innerHTML = '<div class="muted" style="padding:8px">Считаю…</div>';
  try {
    const p = await (await fetch('/api/tasks/portfolio')).json();
    if (meta) {
      meta.textContent = `${p.task_count} задач · ${p.concentrate_reason}`
        + (p.weekend_override ? ' · выходные включены (дедлайн)' : '');
    }
    if (body) body.innerHTML = renderPortfolio(p);
  } catch (e) {
    if (body) body.innerHTML = '<div class="muted">не загрузилось</div>';
    console.error(e);
  }
}

function renderPortfolio(p) {
  const sched = p.schedule || [];
  if (!sched.length) {
    return '<div class="muted" style="padding:8px">Нет задач с оценкой минут для планирования.</div>';
  }
  let html = '';
  for (const d of sched) {
    const isWknd = (d.label || '').indexOf('выходной') === 0;
    const dayCol = isWknd ? '#c98a8a' : 'var(--accent, #22d3ee)';
    const items = d.items.map(it => {
      const blocks = (it.blocks && it.blocks.length)
        ? it.blocks.join(' ☕ ') + 'м'
        : `${it.minutes}м`;
      return `<div style="display:flex;justify-content:space-between;gap:8px;padding-left:10px">`
        + `<span>${escapeHtml(it.text)}</span>`
        + `<span class="muted" title="блоки ≤90м, ☕ = перерыв 20м">${blocks}</span></div>`;
    }).join('');
    html += `<div style="margin-bottom:8px"><div style="color:${dayCol};font-weight:600">`
      + `${d.date.slice(5)} ${d.weekday} · ${(d.total / 60).toFixed(1)}ч `
      + `<span class="muted" style="font-weight:400">${escapeHtml(d.label || '')}</span></div>${items}</div>`;
  }
  if (p.at_risk && p.at_risk.length) {
    const risks = p.at_risk.map(a =>
      `<li>${escapeHtml(a.text)} — остаётся ${a.remaining}м к сроку</li>`).join('');
    html += `<div style="margin-top:8px;color:#c98a8a"><b>⚠ Не успеть к сроку:</b>`
      + `<ul style="margin:4px 0">${risks}</ul></div>`;
  }
  return html;
}

const tasksPortfolioBtn = document.getElementById('tasks-portfolio-btn');
if (tasksPortfolioBtn) tasksPortfolioBtn.addEventListener('click', openPortfolio);

// ── Plan editing (#1) — adjust / remove / move day-plan sessions ───────────
let _planEditTaskId = null;

function openPlanEdit(taskId) {
  const t = (tasksCache || []).find(x => x.id === taskId);
  const modal = document.getElementById('plan-edit-modal');
  if (!t || !modal) return;
  _planEditTaskId = taskId;
  const title = document.getElementById('plan-edit-title');
  if (title) title.textContent = t.text;
  const rows = (t.day_plan && t.day_plan.sessions)
    ? t.day_plan.sessions.map(s => ({ date: s.date, minutes: s.minutes })) : [];
  _renderPlanEditRows(rows);
  modal.hidden = false;
}

function _renderPlanEditRows(rows) {
  const c = document.getElementById('plan-edit-rows');
  if (!c) return;
  c.innerHTML = rows.map((r, i) =>
    `<div style="display:flex;gap:6px;align-items:center;margin-bottom:4px">`
    + `<input type="date" value="${r.date}" data-pe-date="${i}">`
    + `<input type="number" min="0" step="5" value="${r.minutes}" style="width:70px" data-pe-min="${i}">`
    + `<span class="muted">м</span>`
    + `<button type="button" class="icon-btn" data-pe-remove="${i}" title="убрать день">✕</button></div>`
  ).join('') || '<div class="muted">нет сессий — добавь день</div>';
  c.querySelectorAll('[data-pe-remove]').forEach(b => b.addEventListener('click', () => {
    const cur = _collectPlanEditRows();
    cur.splice(parseInt(b.dataset.peRemove, 10), 1);
    _renderPlanEditRows(cur);
  }));
}

function _collectPlanEditRows() {
  const c = document.getElementById('plan-edit-rows');
  if (!c) return [];
  const dates = [...c.querySelectorAll('[data-pe-date]')];
  const mins = [...c.querySelectorAll('[data-pe-min]')];
  return dates.map((d, i) => ({ date: d.value, minutes: parseInt(mins[i].value || '0', 10) }));
}

async function _savePlanEdit() {
  if (_planEditTaskId == null) return;
  const sessions = _collectPlanEditRows().filter(r => r.date && r.minutes > 0);
  try {
    await fetch(`/api/tasks/${_planEditTaskId}/plan`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'set', sessions }),
    });
    document.getElementById('plan-edit-modal').hidden = true;
    loadGoalsTasks();
  } catch (e) { console.error(e); }
}

async function _replanPlanEdit() {
  if (_planEditTaskId == null) return;
  try {
    await fetch(`/api/tasks/${_planEditTaskId}/plan`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'replan' }),
    });
    const r = await (await fetch('/api/tasks?origin=user')).json();
    const t = (r.tasks || []).find(x => x.id === _planEditTaskId);
    const rows = (t && t.day_plan && t.day_plan.sessions)
      ? t.day_plan.sessions.map(s => ({ date: s.date, minutes: s.minutes })) : [];
    _renderPlanEditRows(rows);
  } catch (e) { console.error(e); }
}

document.getElementById('plan-edit-save')?.addEventListener('click', _savePlanEdit);
document.getElementById('plan-edit-replan')?.addEventListener('click', _replanPlanEdit);
document.getElementById('plan-edit-add')?.addEventListener('click', () => {
  const cur = _collectPlanEditRows();
  const last = cur.length ? cur[cur.length - 1].date : new Date().toISOString().slice(0, 10);
  cur.push({ date: last, minutes: 60 });
  _renderPlanEditRows(cur);
});

// ── Task runner (V1 killer feature) — «что делаю сейчас» + live timer ────

let _activeTask = null;        // {id, text, ...} or null
let _activeElapsed = 0;        // server elapsed_seconds at last fetch
let _activeFetchedAt = 0;      // performance.now() at last fetch (ms)

function _fmtTimer(totalSec) {
  const s = Math.max(0, Math.floor(totalSec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const pad = n => String(n).padStart(2, '0');
  return `${pad(h)}:${pad(m)}:${pad(sec)}`;
}

async function loadActiveTask() {
  try {
    const r = await fetch('/api/tasks/active');
    const d = await r.json();
    if (d.task) {
      _activeTask = d.task;
      _activeElapsed = d.elapsed_seconds || 0;
      _activeFetchedAt = performance.now();
    } else {
      _activeTask = null;
    }
    _renderActiveTask();
  } catch (e) { console.error(e); }
}

function _currentElapsed() {
  if (!_activeTask) return 0;
  return _activeElapsed + (performance.now() - _activeFetchedAt) / 1000;
}

function _toggleHidden(id, hide) {
  const el = document.getElementById(id);
  if (el) el.hidden = !!hide;
}

// Chat mini-runner start flow — ▶ play раскрывает инлайн-инпут.
function _chatOpenStart() {
  const input = document.getElementById('chat-active-input');
  if (!input) return;
  _toggleHidden('chat-active-play', true);
  _toggleHidden('chat-active-name', true);
  input.hidden = false;
  input.focus();
}

function _renderActiveTask() {
  const bar = document.getElementById('activity-bar');
  const nameEl = document.getElementById('activity-name');
  const timerEl = document.getElementById('activity-timer');
  const startBtn = document.getElementById('activity-start-btn');
  const nextBtn = document.getElementById('activity-next-btn');
  const finishBtn = document.getElementById('activity-finish-btn');
  const helpBtn = document.getElementById('activity-help-btn');
  const stopBtn = document.getElementById('activity-stop-btn');
  const startInput = document.getElementById('activity-start-input');
  const chatPanel = document.getElementById('chat-active-task');

  const active = !!_activeTask;
  if (bar) bar.classList.toggle('activity-idle', !active);
  if (bar) bar.classList.toggle('activity-running', active);
  // Active-mode buttons.
  if (nextBtn) nextBtn.hidden = !active;
  if (finishBtn) finishBtn.hidden = !active;
  if (helpBtn) helpBtn.hidden = !active;
  if (stopBtn) stopBtn.hidden = !active;
  // Start button: hidden during active (use Следующая instead), unless input open.
  if (startBtn) startBtn.hidden = active || (startInput && !startInput.hidden);

  if (active) {
    if (nameEl) nameEl.textContent = _activeTask.text || '—';
  } else {
    if (nameEl && (!startInput || startInput.hidden)) nameEl.textContent = 'Нет активной задачи';
  }
  // chat mini-runner (Assistant) — всегда видим (V1-style): idle → ▶ play
  // (+ инлайн-инпут); active → name + timer + ⏸ pause / ⏭ next / ⏹ stop.
  if (chatPanel) {
    const cInput = document.getElementById('chat-active-input');
    const inputOpen = !!(cInput && !cInput.hidden);
    const cName = document.getElementById('chat-active-name');
    _toggleHidden('chat-active-play', active || inputOpen);
    _toggleHidden('chat-active-timer', !active);
    _toggleHidden('chat-active-pause', !active);
    _toggleHidden('chat-active-next', !active);
    _toggleHidden('chat-active-stop', !active);
    if (cName) {
      cName.hidden = inputOpen;
      if (active) cName.textContent = _activeTask.text || '—';
      else if (!inputOpen) cName.textContent = 'Нет активной задачи';
    }
  }
  // Timer tick immediate.
  _tickActiveTimer();
}

function _tickActiveTimer() {
  const timerEl = document.getElementById('activity-timer');
  const chatTimer = document.getElementById('chat-active-timer');
  const t = _activeTask ? _fmtTimer(_currentElapsed()) : '00:00:00';
  if (timerEl) timerEl.textContent = t;
  if (chatTimer) chatTimer.textContent = t;
}

// 1Hz live timer — only repaints text, no network.
setInterval(() => { if (_activeTask) _tickActiveTimer(); }, 1000);

// Start flow — reveal input, Enter creates+starts via activity router.
function _openStartInput() {
  const input = document.getElementById('activity-start-input');
  const startBtn = document.getElementById('activity-start-btn');
  const nameEl = document.getElementById('activity-name');
  if (!input) return;
  input.hidden = false;
  if (startBtn) startBtn.hidden = true;
  if (nameEl) nameEl.textContent = '';
  input.focus();
}

async function _activityStart(text) {
  const t = (text || '').trim();
  if (!t) return;
  // Route through activity (intent=start → create/fuzzy-match + start).
  try {
    await fetch('/api/activity', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: t, intent: 'start'}),
    });
  } catch (e) { console.error(e); }
  const input = document.getElementById('activity-start-input');
  if (input) { input.value = ''; input.hidden = true; }
  const cInput = document.getElementById('chat-active-input');
  if (cInput) { cInput.value = ''; cInput.hidden = true; }
  await loadActiveTask();
  loadTasks();
}

async function _activityFinish() {
  if (!_activeTask) return;
  try {
    await fetch(`/api/tasks/${_activeTask.id}/complete`, {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}',
    });
  } catch (e) { console.error(e); }
  await loadActiveTask();
  loadGoalsTasks();
}

async function _activityStop() {
  if (!_activeTask) return;
  try {
    // touch = pause with touched_today flag (V1 «switch» semantic).
    await fetch(`/api/tasks/${_activeTask.id}/touch`, {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}',
    });
  } catch (e) { console.error(e); }
  await loadActiveTask();
  loadGoalsTasks();
}

async function _activityNext() {
  // Finish current, then open start input for the next.
  await _activityFinish();
  _openStartInput();
}

function _activityHelp() {
  if (!_activeTask) return;
  // Jump to Assistant tab + prefill chat with task context.
  const tab = document.querySelector('.tab[data-tab="assistant"]');
  if (tab) tab.click();
  const chatInput = document.getElementById('chat-input');
  if (chatInput) {
    chatInput.value = `Помоги с задачей: «${_activeTask.text}». `;
    chatInput.focus();
  }
}

// Wire activity-bar buttons.
(() => {
  const startBtn = document.getElementById('activity-start-btn');
  const startInput = document.getElementById('activity-start-input');
  const nextBtn = document.getElementById('activity-next-btn');
  const finishBtn = document.getElementById('activity-finish-btn');
  const stopBtn = document.getElementById('activity-stop-btn');
  const helpBtn = document.getElementById('activity-help-btn');
  if (startBtn) startBtn.addEventListener('click', _openStartInput);
  if (startInput) {
    startInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); _activityStart(startInput.value); }
      else if (e.key === 'Escape') { startInput.hidden = true; _renderActiveTask(); }
    });
  }
  if (nextBtn) nextBtn.addEventListener('click', _activityNext);
  if (finishBtn) finishBtn.addEventListener('click', _activityFinish);
  if (stopBtn) stopBtn.addEventListener('click', _activityStop);
  if (helpBtn) helpBtn.addEventListener('click', _activityHelp);
  // chat mini-runner buttons (V1-style): ▶ play→start · ⏸ pause→touch ·
  // ⏭ next→finish+next · ⏹ stop→complete (done).
  const cPlay = document.getElementById('chat-active-play');
  const cInput = document.getElementById('chat-active-input');
  const cPause = document.getElementById('chat-active-pause');
  const cNext = document.getElementById('chat-active-next');
  const cStop = document.getElementById('chat-active-stop');
  if (cPlay) cPlay.addEventListener('click', _chatOpenStart);
  if (cInput) cInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); const v = cInput.value; cInput.value = ''; cInput.hidden = true; _activityStart(v); }
    else if (e.key === 'Escape') { cInput.value = ''; cInput.hidden = true; _renderActiveTask(); }
  });
  if (cPause) cPause.addEventListener('click', _activityStop);
  if (cNext) cNext.addEventListener('click', _activityNext);
  if (cStop) cStop.addEventListener('click', _activityFinish);
})();

// Quick activity input — substrate detects intent (делаю/закончил/пауза)
// и сам fuzzy-matches OR creates task. Single field, no Power inputs.
const activityQuickForm = document.getElementById('activity-quick-form');
if (activityQuickForm) {
  activityQuickForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const inp = document.getElementById('activity-quick-input');
    const status = document.getElementById('activity-quick-status');
    const text = (inp?.value || '').trim();
    if (!text) return;
    inp.disabled = true;
    try {
      const r = await fetch('/api/activity', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text}),
      });
      const d = await r.json();
      if (d.ok) {
        inp.value = '';
        const verb = ({
          start: d.created ? '+ начал' : '▶ продолжил',
          pause: '⏸ пауза',
          done: '✓ закрыл',
        })[d.action] || d.action;
        if (status) {
          status.textContent = `${verb}: ${d.task_text}`;
          setTimeout(() => { if (status) status.textContent = ''; }, 3500);
        }
        loadGoalsTasks();
      } else if (status) {
        status.textContent = `не вышло: ${d.error || d.action}`;
        setTimeout(() => { if (status) status.textContent = ''; }, 3500);
      }
    } catch (err) {
      console.error(err);
    } finally {
      inp.disabled = false;
    }
  });
}

// ── Calibration insights (Chunk 7d/7e/7f) ──────────────────────────────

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
async function loadBriefing() {
  try {
    const r = await fetch('/api/briefing/morning');
    renderBriefing(await r.json());
  } catch (e) { console.error(e); }
}

function renderBriefing(d) {
  const txt = document.getElementById('briefing-text');
  const regimeEl = document.getElementById('briefing-regime');
  if (!txt) return;
  txt.textContent = (d && d.text) || '—';
  txt.classList.toggle('muted', !d || !d.text);
  if (regimeEl) {
    regimeEl.textContent = d
      ? `${d.regime}${d.skip ? ' · отдых' : ''}` : '—';
  }
}

// Tool catalog (Phase 3f) — utility tools only (search_memory / schedule
// _reminder). Mode-tools (11 thinking modes) live в #modes-list with
// the form-driven entry point. Click chip → prefill keyword-prefix +
// focus chat input. intent_router still auto-routes on free-form text.
async function loadTools() {
  try {
    const r = await fetch('/api/tools');
    const tools = ((await r.json()).tools || []).filter(t => !t.mode_id);
    const list = document.getElementById('tools-list');
    if (!list) return;
    list.innerHTML = tools.map(t => {
      const trigger = (t.keywords && t.keywords[0]) || t.label.toLowerCase();
      return `<li class="tool-chip" data-trigger="${escapeHtml(trigger)}"
                  title="${escapeHtml(t.description)}">${escapeHtml(t.label)}</li>`;
    }).join('');
    list.querySelectorAll('.tool-chip').forEach(el => {
      el.addEventListener('click', () => {
        const input = document.getElementById('chat-input');
        if (!input) return;
        const trigger = el.getAttribute('data-trigger') || '';
        input.value = (trigger ? trigger + ' ' : '');
        input.focus();
      });
    });
  } catch (e) { console.error(e); }
}

// ── V1-port thinking modes — chips + dynamic form + auto-detect banner ──

let _modesCache = null;  // {id: mode_descriptor} lookup

async function loadModes() {
  try {
    const r = await fetch('/api/modes');
    const modes = (await r.json()).modes || [];
    _modesCache = Object.fromEntries(modes.map(m => [m.id, m]));
    const list = document.getElementById('modes-list');
    if (!list) return;
    list.innerHTML = modes.map(m => {
      return `<li class="tool-chip mode-chip" data-mode="${escapeHtml(m.id)}"
                  title="${escapeHtml(m.description)}">${escapeHtml(m.label)}</li>`;
    }).join('');
    list.querySelectorAll('.mode-chip').forEach(el => {
      el.addEventListener('click', () => {
        const dd = document.getElementById('modes-dropdown');
        if (dd) dd.hidden = true;  // close dropdown, open the form modal
        openModeForm(el.getAttribute('data-mode'), {});
      });
    });
  } catch (e) { console.error('loadModes', e); }
}

// ── Modes modal — V1-style всплывашка (Igor pt #10) ────────────────────

function openModesModal() {
  const modal = document.getElementById('modes-modal');
  if (!modal) return;
  modal.removeAttribute('hidden');
  // Reset к chip list state — form hidden when modal first opens
  const form = document.getElementById('mode-form');
  if (form) form.hidden = true;
}

function closeModesModal() {
  const modal = document.getElementById('modes-modal');
  if (modal) modal.setAttribute('hidden', '');
}

function openModeForm(modeId, prefilledArgs) {
  const mode = _modesCache && _modesCache[modeId];
  if (!mode) return;
  // Ensure modal open — form lives inside modes-modal now (was в
  // collapsible details panel pre-2026-05-18 V1-style modal redesign).
  openModesModal();
  const form = document.getElementById('mode-form');
  const title = document.getElementById('mode-form-title');
  const intro = document.getElementById('mode-form-intro');
  const fields = document.getElementById('mode-form-fields');
  const status = document.getElementById('mode-form-status');
  if (!form || !title || !intro || !fields || !status) return;
  title.textContent = mode.label;
  intro.textContent = mode.intro || mode.description || '';
  status.textContent = '';
  status.className = 'muted mode-form-status';
  // Build fields per args_schema
  fields.innerHTML = (mode.args_schema || []).map(spec => {
    const reqMark = spec.required ? ' <span class="req">*</span>' : '';
    const id = `mf-${mode.id}-${spec.name}`;
    let inputHtml = '';
    const prefill = prefilledArgs && prefilledArgs[spec.name];
    if (spec.type === 'textarea' || spec.type === 'list') {
      const val = Array.isArray(prefill) ? prefill.join('\n') : (prefill || '');
      const ph = spec.type === 'list'
        ? (spec.placeholder + ' (по одному в строке)') : spec.placeholder;
      inputHtml = `<textarea id="${id}" data-name="${escapeHtml(spec.name)}"
                            data-type="${spec.type}"
                            placeholder="${escapeHtml(ph || '')}">${escapeHtml(val)}</textarea>`;
    } else if (spec.type === 'number') {
      const val = (prefill != null) ? prefill : (spec.default != null ? spec.default : '');
      const min = spec.min_value != null ? ` min="${spec.min_value}"` : '';
      const max = spec.max_value != null ? ` max="${spec.max_value}"` : '';
      inputHtml = `<input type="number" id="${id}" data-name="${escapeHtml(spec.name)}"
                          data-type="number" value="${escapeHtml(String(val))}"
                          placeholder="${escapeHtml(spec.placeholder || '')}"${min}${max}>`;
    } else {
      const val = prefill || '';
      inputHtml = `<input type="text" id="${id}" data-name="${escapeHtml(spec.name)}"
                          data-type="${spec.type}" value="${escapeHtml(val)}"
                          placeholder="${escapeHtml(spec.placeholder || '')}">`;
    }
    return `<div class="mode-form-field">
              <label for="${id}">${escapeHtml(spec.label)}${reqMark}</label>
              ${inputHtml}
            </div>`;
  }).join('');
  form.hidden = false;
  form.dataset.modeId = mode.id;
  // Focus first field
  const firstInput = fields.querySelector('input, textarea');
  if (firstInput) firstInput.focus();
}

function closeModeForm() {
  const form = document.getElementById('mode-form');
  if (form) {
    form.hidden = true;
    form.dataset.modeId = '';
  }
}

function collectModeArgs(modeId) {
  const mode = _modesCache && _modesCache[modeId];
  if (!mode) return {};
  const args = {};
  const fields = document.querySelectorAll('#mode-form-fields [data-name]');
  fields.forEach(el => {
    const name = el.getAttribute('data-name');
    const type = el.getAttribute('data-type');
    const raw = (el.value || '').trim();
    if (!raw) return;
    if (type === 'list') {
      const items = raw.split('\n').map(s => s.trim()).filter(Boolean);
      if (items.length) args[name] = items;
    } else if (type === 'number') {
      const v = parseFloat(raw);
      if (Number.isFinite(v)) args[name] = v;
    } else {
      args[name] = raw;
    }
  });
  return args;
}

async function submitModeForm() {
  const form = document.getElementById('mode-form');
  const status = document.getElementById('mode-form-status');
  if (!form || !status) return;
  const modeId = form.dataset.modeId;
  if (!modeId) return;
  const args = collectModeArgs(modeId);
  // Client-side validation — required fields filled, list fields meet
  // min_items. Mirrors server's missing_required_fields() check; gives
  // immediate feedback before burning an LLM call.
  const mode = _modesCache && _modesCache[modeId];
  if (mode) {
    const missing = [];
    for (const spec of (mode.args_schema || [])) {
      if (!spec.required) continue;
      const v = args[spec.name];
      if (v == null || (typeof v === 'string' && !v.trim())) {
        missing.push(spec.label);
        continue;
      }
      if (Array.isArray(v)) {
        const minItems = spec.min_items || 1;
        const nonEmpty = v.filter(x => x && String(x).trim());
        if (nonEmpty.length < minItems) {
          missing.push(`${spec.label} (≥${minItems})`);
        }
      }
    }
    if (missing.length > 0) {
      status.textContent = `⚠ заполни: ${missing.join(', ')}`;
      status.className = 'muted mode-form-status is-error';
      return;
    }
  }
  status.textContent = '◊ substrate converges...';
  status.className = 'muted mode-form-status is-running';
  try {
    const r = await fetch('/api/think', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({mode_id: modeId, args, max_iter: 50}),
    });
    const j = await r.json();
    if (!r.ok || j.error) {
      status.textContent = '⚠ ' + (j.error || `${r.status} ${r.statusText}`);
      status.className = 'muted mode-form-status is-error';
      return;
    }
    status.textContent = `◊ ${_modesCache[modeId].label} · ${j.iterations} iter · ${j.stop_reason}`;
    status.className = 'muted mode-form-status';
    appendThinkResultToChat(modeId, j);  // instant feedback
    closeModeForm();
    closeModesModal();  // return user к chat after successful fire
    // Refresh chat-thread от server side (canonical baddle_response node
    // created by /api/think persistence) — replaces the instant DOM bubble.
    try { loadChatThread(); } catch (e) {}
  } catch (e) {
    status.textContent = '⚠ ' + (e && e.message || String(e));
    status.className = 'muted mode-form-status is-error';
  }
}

function appendThinkResultToChat(modeId, result) {
  const thread = document.getElementById('chat-thread');
  if (!thread) return;
  const mode = _modesCache && _modesCache[modeId];
  const label = (mode && mode.label) || modeId;
  const header = `◊ ${label} · ${result.iterations} iter · stop:${result.stop_reason} · conf:${result.avg_confidence}`;
  const div = document.createElement('div');
  div.className = 'chat-msg chat-msg-baddle';
  div.innerHTML = `<div class="chat-msg-header">${escapeHtml(header)}</div>
                   <div class="chat-msg-body">${escapeHtml(result.final_text || '')}</div>`;
  thread.appendChild(div);
  thread.scrollTop = thread.scrollHeight;
}

// Form action wiring
document.addEventListener('DOMContentLoaded', () => {
  const submitBtn = document.getElementById('mode-form-submit');
  const cancelBtn = document.getElementById('mode-form-cancel');
  const closeBtn = document.getElementById('mode-form-close');
  if (submitBtn) submitBtn.addEventListener('click', submitModeForm);
  if (cancelBtn) cancelBtn.addEventListener('click', () => {
    closeModeForm();
    closeModesModal();  // cancel goes ALL the way out
  });
  if (closeBtn) closeBtn.addEventListener('click', closeModeForm);  // back к chip list
  // Modal open/close wiring
  const trigger = document.getElementById('modes-trigger');
  const modalClose = document.getElementById('modes-modal-close');
  // Modes dropdown (Igor pt #10) — кнопка раскрывает меню режимов (V1-style),
  // выбор режима → форма в modes-modal (см. loadModes click handler).
  const modesDropdown = document.getElementById('modes-dropdown');
  if (trigger && modesDropdown) {
    trigger.addEventListener('click', (e) => {
      e.stopPropagation();
      modesDropdown.hidden = !modesDropdown.hidden;
    });
    document.addEventListener('click', (e) => {
      if (!modesDropdown.hidden && !modesDropdown.contains(e.target) && e.target !== trigger) {
        modesDropdown.hidden = true;
      }
    });
  }
  if (modalClose) modalClose.addEventListener('click', closeModesModal);
  // Click backdrop к close
  const modalBackdrop = document.querySelector('#modes-modal .modal-backdrop');
  if (modalBackdrop) modalBackdrop.addEventListener('click', closeModesModal);
  // Auto-detection banner wiring — buttons created в HTML, just bind handlers
  const confirmBtn = document.getElementById('mode-detect-confirm');
  const editBtn = document.getElementById('mode-detect-edit');
  const banCancelBtn = document.getElementById('mode-detect-cancel');
  if (confirmBtn) confirmBtn.addEventListener('click', confirmDetectedMode);
  if (editBtn) editBtn.addEventListener('click', editDetectedMode);
  if (banCancelBtn) banCancelBtn.addEventListener('click', cancelDetectedMode);
});

// ── Auto-detection banner state ─────────────────────────────────────────

let _pendingDetect = null;  // {text, mode_id, args, args_schema, label, intro}

function showDetectBanner(intent) {
  const banner = document.getElementById('mode-detect-banner');
  const modeEl = document.getElementById('mode-detect-mode');
  const argsEl = document.getElementById('mode-detect-args');
  const confirmBtn = document.getElementById('mode-detect-confirm');
  const editBtn = document.getElementById('mode-detect-edit');
  if (!banner || !modeEl || !argsEl) return;
  _pendingDetect = intent;
  modeEl.textContent = intent.label || intent.mode_id;
  // Compact args preview
  const argParts = [];
  for (const k of Object.keys(intent.args || {})) {
    const v = intent.args[k];
    if (Array.isArray(v)) argParts.push(`${k}=[${v.length}]`);
    else if (typeof v === 'string' && v) argParts.push(`${k}: ${v.slice(0, 40)}${v.length > 40 ? '...' : ''}`);
  }
  // Ask-when-uncertain — surface missing required fields (substrate
  // refuses к fire с insufficient input; user fills via form).
  const missing = intent.missing_required || [];
  if (missing.length > 0) {
    argsEl.textContent = `· не хватает: ${missing.join(', ')}`;
    if (confirmBtn) {
      confirmBtn.textContent = 'Заполнить';
      confirmBtn.dataset.needsFill = '1';
    }
    if (editBtn) editBtn.hidden = true;  // form is the only path
  } else {
    argsEl.textContent = argParts.length ? '· ' + argParts.join(' · ') : '';
    if (confirmBtn) {
      confirmBtn.textContent = 'Запустить';
      confirmBtn.dataset.needsFill = '0';
    }
    if (editBtn) editBtn.hidden = false;
  }
  banner.hidden = false;
}

function hideDetectBanner() {
  const banner = document.getElementById('mode-detect-banner');
  if (banner) banner.hidden = true;
  _pendingDetect = null;
}

async function confirmDetectedMode() {
  if (!_pendingDetect) return;
  // Ask-when-uncertain — если required fields missing, hijack confirm
  // к open the form instead of firing с garbage args.
  const confirmBtn = document.getElementById('mode-detect-confirm');
  if (confirmBtn && confirmBtn.dataset.needsFill === '1') {
    editDetectedMode();
    return;
  }
  const {mode_id, args} = _pendingDetect;
  hideDetectBanner();
  // Fire /api/think directly with extracted args
  const status = document.getElementById('mode-form-status');
  try {
    const r = await fetch('/api/think', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({mode_id, args, max_iter: 50}),
    });
    const j = await r.json();
    if (r.ok && !j.error) {
      appendThinkResultToChat(mode_id, j);
      try { loadChatThread(); } catch (e) {}
    } else if (status) {
      status.textContent = '⚠ ' + (j.error || r.statusText);
      status.className = 'muted mode-form-status is-error';
    }
  } catch (e) { console.error('confirmDetectedMode', e); }
}

function editDetectedMode() {
  if (!_pendingDetect) return;
  const {mode_id, args} = _pendingDetect;
  hideDetectBanner();
  openModeForm(mode_id, args);
}

function cancelDetectedMode() {
  if (!_pendingDetect) return;
  const text = _pendingDetect.text;
  hideDetectBanner();
  // Fire plain chat — pass prefer_chat to skip server-side mode auto-route
  sendChat(text, {preferChat: true});
}

// Called BEFORE sendChat в chat-form submit. Returns true if banner shown
// (and submit should defer); false if no detect (proceed normal sendChat).
async function maybeShowModeDetectBanner(text) {
  try {
    const r = await fetch('/api/intent', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text}),
    });
    const j = await r.json();
    if (j && j.mode_id) {
      showDetectBanner({...j, text});
      return true;
    }
  } catch (e) { /* fall through к plain chat */ }
  return false;
}

function renderGoals(goals) {
  const meta = document.getElementById('goals-meta');
  const histList = document.getElementById('goals-history-list');
  const histMeta = document.getElementById('goals-history-meta');
  const histDetails = document.getElementById('goals-history');
  const _closedAt = (g) => {
    const raw = g.done_ts || g.missed_ts;
    if (!raw) return 0;
    return typeof raw === 'string' ? Date.parse(raw) : raw * 1000;
  };
  // Substrate's own goals render in their own lane (renderSelfGoals) — keep
  // them out of the user's 3 sections + history.
  renderSelfGoals(goals.filter(g => g.origin === 'substrate'));
  const userGoals = goals.filter(g => g.origin !== 'substrate');
  const active = userGoals.filter(g => g.status === 'active');
  const history = userGoals
    .filter(g => g.status === 'done' || g.status === 'missed')
    .sort((a, b) => _closedAt(b) - _closedAt(a));

  // Split active by kind → 3 lists. Missing kind = oneshot (back-compat).
  const _kindOf = g => g.kind || 'oneshot';
  const sections = {
    oneshot: {el: document.getElementById('goals-list'), empty: '(нет активных целей)'},
    recurring: {el: document.getElementById('recurring-list'), empty: '(нет привычек)'},
    constraint: {el: document.getElementById('constraint-list'), empty: '(нет ограничений)'},
  };
  for (const [kind, sec] of Object.entries(sections)) {
    if (!sec.el) continue;
    const items = active.filter(g => _kindOf(g) === kind);
    sec.el.innerHTML = '';
    if (!items.length) {
      sec.el.innerHTML = `<li class="muted" style="padding:6px">${sec.empty}</li>`;
    } else {
      for (const g of items) sec.el.appendChild(_renderGoalRow(g, true));
    }
  }
  if (meta) meta.textContent = active.length ? `(${active.length} active)` : '';

  // Wire all action buttons across the 3 lists.
  document.querySelectorAll('#goals-panel [data-goal-action]').forEach(btn => {
    btn.addEventListener('click', () => handleGoalAction(
      btn.dataset.goalAction, parseInt(btn.dataset.id, 10),
    ));
  });

  if (histDetails) {
    if (!history.length) {
      histDetails.setAttribute('hidden', '');
    } else {
      histDetails.removeAttribute('hidden');
      if (histMeta) histMeta.textContent = `(${history.length})`;
      histList.innerHTML = '';
      for (const g of history.slice(0, 50)) {
        histList.appendChild(_renderGoalRow(g, false));
      }
    }
  }
}

function _renderGoalRow(g, withActions) {
  const li = document.createElement('li');
  li.className = `goal-item goal-${g.status}`;
  const belief = g.belief || {mean: 0.5};
  const pct = Math.round(belief.mean * 100);
  const barColor = belief.mean > 0.5 ? 'var(--accent)' : 'var(--danger, #e57)';
  const closedRaw = g.done_ts || g.missed_ts;
  let closedStr = '';
  if (closedRaw) {
    const ms = typeof closedRaw === 'string' ? Date.parse(closedRaw) : closedRaw * 1000;
    if (isFinite(ms)) closedStr = `· ${new Date(ms).toLocaleString()}`;
  } else if (g.deadline_ts) {
    closedStr = `· deadline ${new Date(g.deadline_ts * 1000).toLocaleString()}`;
  }
  const statusIcon = g.status === 'done' ? '✓' : g.status === 'missed' ? '✕' : '◯';
  // Capacity verdict badge — active goals only (g.capacity from API)
  let capBadge = '';
  if (g.capacity) {
    capBadge = g.capacity.ok
      ? '<span class="cap-badge cap-ok" title="ёмкости хватает">∋ ok</span>'
      : `<span class="cap-badge cap-block" title="перегруз по контуру ${g.capacity.blocking_contour}">⚠ ${g.capacity.blocking_contour}</span>`;
  }
  // Cognitive strain warning — substrate-aware pre-start signal
  // (V1 task_state_match.py port, 2026-05-15). Surfaces когда task ×
  // state mismatch severity above threshold.
  let strainBadge = '';
  if (g.capacity && g.capacity.strain && g.capacity.strain.warn) {
    const s = g.capacity.strain;
    const reasonsText = (s.reasons || []).join('; ');
    strainBadge = `<span class="cap-badge strain-warn" title="${escapeHtml(reasonsText)}">⚡ strain ${s.severity.toFixed(2)}</span>`;
  }
  // Compact meta — status tag · prediction · capacity · deadline. α/β
  // Bayesian internals dropped (low-signal noise; live в belief.alpha
  // tooltip on prediction%).
  const beliefTooltip = `α=${(belief.alpha||0).toFixed(0)}/β=${(belief.beta||0).toFixed(0)}`;
  const metaLine = [
    `<span class="status-tag ${g.status}">${statusIcon} ${g.status}</span>`,
    `<span title="${beliefTooltip}">${pct}%</span>`,
    capBadge,
    strainBadge,
    closedStr,
  ].filter(Boolean).join(' · ');
  // Power cost bar — 3 contour tracks (phys / affect / cogload), Phase 3e
  const cost = g.cost || {phys: 0, affect: 0, cogload: 0};
  const contourBar = `<div class="contour-bar">${
    ['phys', 'affect', 'cogload'].map(c =>
      `<div class="contour-track" title="${c} cost ${Math.round((cost[c]||0)*100)}%">` +
      `<div class="contour-fill contour-${c}" style="width:${Math.round((cost[c]||0)*100)}%"></div>` +
      `</div>`
    ).join('')
  }</div>`;
  const kind = g.kind || 'oneshot';
  // Kind-specific count badge appended к meta line.
  let kindBadge = '';
  if (kind === 'recurring') {
    const n = g.instance_count || 0;
    const sched = g.schedule ? ` · ${escapeHtml(g.schedule)}` : '';
    kindBadge = `<span class="goal-kind-badge kind-recurring" title="выполнено раз">♻ ${n}${sched}</span>`;
  } else if (kind === 'constraint') {
    const n = g.violation_count || 0;
    const pol = g.polarity === 'prefer' ? 'придерж.' : 'избегать';
    kindBadge = `<span class="goal-kind-badge kind-constraint" title="нарушений: ${n} · ${pol}">⛔ ${n}</span>`;
  }
  const fullMeta = kindBadge ? `${metaLine} · ${kindBadge}` : metaLine;
  const actions = [];
  if (withActions && g.status === 'active') {
    if (kind === 'recurring') {
      actions.push(`<button class="btn-positive" data-goal-action="instance" data-id="${g.id}" title="отметить выполнение">✓ выполнил</button>`);
      actions.push(`<button class="btn-danger" data-goal-action="miss" data-id="${g.id}" title="забросить привычку">✕</button>`);
    } else if (kind === 'constraint') {
      actions.push(`<button class="btn-danger" data-goal-action="violation" data-id="${g.id}" title="отметить нарушение">нарушил</button>`);
      actions.push(`<button data-goal-action="miss" data-id="${g.id}" title="снять ограничение">✕</button>`);
    } else {
      actions.push(`<button class="btn-positive" data-goal-action="complete" data-id="${g.id}">✓</button>`);
      actions.push(`<button class="btn-danger" data-goal-action="miss" data-id="${g.id}">✕</button>`);
    }
  }
  // Constraints don't carry meaningful Power cost — skip contour bar.
  const showContour = kind !== 'constraint';
  li.innerHTML = `
    <div class="gt-text">
      <span class="gt-title">${escapeHtml(g.text)}</span>
      <div class="goal-bar" style="background:linear-gradient(to right, ${barColor} ${pct}%, var(--surface-2, #222) ${pct}%);height:3px;border-radius:2px;margin-top:3px"></div>
      ${showContour ? contourBar : ''}
      <span class="gt-meta">${fullMeta}</span>
    </div>
    <div class="gt-actions">${actions.join('')}</div>`;
  return li;
}

// ── Substrate's own goals — «Цели baddle» lane ────────────────────────────
// Substrate sets + resolves these itself (process/self_goals). Not user-
// actionable: no buttons, no capacity badge. Reuses .goal-item styling.

const SELF_GOAL_KIND_RU = {
  recovery: { emoji: '🩹', label: 'восстановление' },
  arc: { emoji: '🌿', label: 'рост' },
};
const SELF_GOAL_ATTRIB_RU = {
  neglect: 'давно не общались',
  depletion: 'нет сил',
  low_valence: 'тяжёлый период',
};

function renderSelfGoals(selfGoals) {
  const list = document.getElementById('self-goals-list');
  const meta = document.getElementById('self-goals-meta');
  if (!list) return;
  const active = selfGoals.filter(g => g.status === 'active');
  const _closedMs = g => {
    const raw = g.done_ts || g.missed_ts;
    if (!raw) return 0;
    return typeof raw === 'string' ? Date.parse(raw) : raw * 1000;
  };
  const resolved = selfGoals
    .filter(g => g.status === 'done' || g.status === 'missed')
    .sort((a, b) => _closedMs(b) - _closedMs(a))
    .slice(0, 3);
  list.innerHTML = '';
  if (!active.length && !resolved.length) {
    list.innerHTML = '<li class="muted" style="padding:6px">baddle пока не ставил себе целей</li>';
  } else {
    for (const g of active) list.appendChild(_renderSelfGoalRow(g, false));
    for (const g of resolved) list.appendChild(_renderSelfGoalRow(g, true));
  }
  if (meta) meta.textContent = active.length ? `(${active.length})` : '';
}

function _renderSelfGoalRow(g, faded) {
  const li = document.createElement('li');
  li.className = `goal-item goal-${g.status}`;
  if (faded) li.style.opacity = '0.5';
  const k = SELF_GOAL_KIND_RU[g.self_goal_kind] || { emoji: '◊', label: g.self_goal_kind || '' };
  const belief = g.belief || { mean: 0.5 };
  const pct = Math.round(belief.mean * 100);
  const barColor = belief.mean > 0.5 ? 'var(--accent)' : 'var(--danger, #e57)';
  const statusIcon = g.status === 'done' ? '✓' : g.status === 'missed' ? '✕' : '◯';
  const metaBits = [`${k.emoji} ${k.label}`];
  const attrib = g.attribution ? (SELF_GOAL_ATTRIB_RU[g.attribution] || g.attribution) : '';
  if (attrib) metaBits.push(attrib);
  if (g.status === 'active') {
    metaBits.push(`вера ${pct}%`);
  } else {
    metaBits.push(g.status === 'done' ? 'справился' : 'не вышло');
  }
  const showBar = g.status === 'active';
  li.innerHTML = `
    <div class="gt-text">
      <span class="gt-title">${statusIcon} ${escapeHtml(g.text)}</span>
      ${showBar ? `<div class="goal-bar" style="background:linear-gradient(to right, ${barColor} ${pct}%, var(--surface-2, #222) ${pct}%);height:3px;border-radius:2px;margin-top:3px"></div>` : ''}
      <span class="gt-meta">${metaBits.join(' · ')}</span>
    </div>`;
  return li;
}

// ── Change-log — baddle's lived life (read-only; /api/goals/changelog) ──────
async function loadChangelog() {
  try {
    const r = await fetch('/api/goals/changelog?limit=30');
    renderChangelog((await r.json()).entries || []);
  } catch (e) { /* quiet — the change-log is non-critical */ }
}

function _clRel(ts) {
  if (!ts) return '';
  const s = Math.max(0, (Date.now() - ts * 1000) / 1000);
  if (s < 60) return 'только что';
  if (s < 3600) return `${Math.floor(s / 60)} мин назад`;
  if (s < 86400) return `${Math.floor(s / 3600)} ч назад`;
  return `${Math.floor(s / 86400)} дн назад`;
}

function renderChangelog(entries) {
  const list = document.getElementById('changelog-list');
  const meta = document.getElementById('changelog-meta');
  if (!list) return;
  list.innerHTML = '';
  if (!entries.length) {
    list.innerHTML = '<li class="muted" style="padding:6px">baddle ещё ничего не делал</li>';
    if (meta) meta.textContent = '';
    return;
  }
  for (const e of entries) {
    const li = document.createElement('li');
    li.style.cssText = 'display:flex;gap:6px;align-items:baseline;padding:3px 4px';
    li.innerHTML =
      `<span style="color:#22d3ee">${escapeHtml(e.icon || '◊')}</span>`
      + `<span style="flex:1">${escapeHtml(e.text || '')}</span>`
      + `<span class="muted" style="font-size:11px;white-space:nowrap">${escapeHtml(_clRel(e.ts))}</span>`;
    list.appendChild(li);
  }
  if (meta) meta.textContent = `(${entries.length})`;
}

// ── Substrate's own week — multi-day inner trajectory + lived-life overlay
const OWNWEEK_LIFE = {
  self_goal_set: '🎯 цель',
  self_goal_resolved: '✓ закрыл',
  mood_recovery: '💚 восстановление',
  plan_proposed: '📋 план',
  user_action: '→ действие',
  briefing: '🌅 briefing',
  rephrase: '↻ переосмыслил',
};

async function loadOwnWeek() {
  try {
    const [tr, ev] = await Promise.all([
      fetch('/api/substrate/daily-trends?days=7'),
      fetch('/api/events/history?days=7'),
    ]);
    renderOwnWeek((await tr.json()).entries || [], (await ev.json()).entries || []);
  } catch (e) { /* quiet — non-critical */ }
}

function renderOwnWeek(entries, eventDays) {
  const body = document.getElementById('ownweek-body');
  const meta = document.getElementById('ownweek-meta');
  if (!body) return;
  if (!entries.length) {
    body.innerHTML = '<div class="muted" style="padding:6px">baddle ещё не прожил ни дня</div>';
    if (meta) meta.textContent = '';
    return;
  }
  // Per-day lived-life counts (event_compressor cold tier) keyed by date.
  const lifeByDate = {};
  (eventDays || []).forEach(d => { lifeByDate[d.date] = d.events_by_kind || {}; });
  // Trajectory sparkline (reuse the timeline chart — entries carry their own
  // dates, so pass them as the ordering list too).
  let html = renderChemTrends(entries, entries);
  html += '<ul style="list-style:none;padding:0;margin:6px 0 0">';
  for (const e of entries) {
    const en = Math.round((e.energy_mean ?? 0) * 100);
    const val = (e.valence_mean ?? 0).toFixed(2);
    const done = e.completed_count || 0;
    html += `<li style="display:flex;gap:10px;align-items:baseline;padding:2px 4px;font-size:12px">`
      + `<span class="muted" style="min-width:96px">${escapeHtml(formatDayLabel(e.date))}</span>`
      + `<span style="color:#34d399">⚡ ${en}%</span>`
      + `<span style="color:#22d3ee">☻ ${val}</span>`
      + `<span class="muted">✓ ${done}</span></li>`;
    // Lived-life overlay — what baddle did that day (its goals/recovery/etc.).
    const byKind = lifeByDate[e.date] || {};
    const parts = [];
    for (const [k, label] of Object.entries(OWNWEEK_LIFE)) {
      const n = byKind[k] || 0;
      if (n > 0) parts.push(label + (n > 1 ? ' ' + n : ''));
    }
    if (parts.length) {
      html += `<li style="padding:0 4px 5px 106px;font-size:11px;color:#22d3ee;opacity:0.8">`
        + `${escapeHtml(parts.join(' · '))}</li>`;
    }
  }
  html += '</ul>';
  body.innerHTML = html;
  if (meta) meta.textContent = `(${entries.length}д)`;
}

async function handleGoalAction(action, id) {
  try {
    let url;
    if (action === 'complete') url = `/api/goals/${id}/complete`;
    else if (action === 'miss') url = `/api/goals/${id}/miss`;
    else if (action === 'instance') url = `/api/goals/${id}/instance`;
    else if (action === 'violation') url = `/api/goals/${id}/violation`;
    else return;
    await fetch(url, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({}),
    });
    await loadGoalsTasks();
    await refreshState();  // substrate delta applied — reflect in chips
  } catch (e) { console.error(e); }
}

// ── Workspace drafts (Phase 3d) — substrate suggestions awaiting review ──

async function loadDrafts() {
  try {
    const r = await fetch('/api/workspace/pending');
    renderDrafts((await r.json()).drafts || []);
  } catch (e) { console.error(e); }
}

function renderDrafts(drafts) {
  const panel = document.getElementById('drafts-panel');
  const list = document.getElementById('drafts-list');
  const meta = document.getElementById('drafts-meta');
  if (!panel || !list) return;
  if (!drafts.length) {
    panel.setAttribute('hidden', '');
    list.innerHTML = '';
    return;
  }
  panel.removeAttribute('hidden');
  if (meta) meta.textContent = `(${drafts.length}) — подтверди или отклони`;
  list.innerHTML = '';
  for (const d of drafts) {
    const li = document.createElement('li');
    li.className = 'draft-item';
    const reason = d.reason
      ? `<span class="draft-reason">${escapeHtml(d.reason)}</span>` : '';
    li.innerHTML = `
      <div class="draft-text">
        <span class="draft-title">${escapeHtml(d.text || '')}</span>
        ${reason}
      </div>
      <div class="draft-actions">
        <button class="btn-positive" data-draft-action="commit" data-id="${d.id}" title="Подтвердить — добавить в граф">✓</button>
        <button class="btn-danger" data-draft-action="discard" data-id="${d.id}" title="Отклонить">✕</button>
      </div>`;
    list.appendChild(li);
  }
  list.querySelectorAll('[data-draft-action]').forEach(btn => {
    btn.addEventListener('click', () => handleDraftAction(
      btn.dataset.draftAction, parseInt(btn.dataset.id, 10),
    ));
  });
}

async function handleDraftAction(action, id) {
  try {
    let url;
    if (action === 'commit') url = '/api/workspace/commit';
    else if (action === 'discard') url = '/api/workspace/discard';
    else return;
    await fetch(url, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({draft_id: id}),
    });
    await loadDrafts();
  } catch (e) { console.error(e); }
}

async function submitFeedback(nodeId, rating, upBtn, downBtn) {
  try {
    const r = await fetch('/api/chat/feedback', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({node_id: nodeId, rating}),
    });
    const d = await r.json();
    if (d.ok) {
      upBtn.classList.toggle('active-positive', rating === 'positive');
      downBtn.classList.toggle('active-negative', rating === 'negative');
      upBtn.classList.toggle('active-negative', false);
      downBtn.classList.toggle('active-positive', false);
      await refreshState();
    }
  } catch (e) { console.error(e); }
}

// Settings
function _ensureSelectHasOption(sel, value) {
  if (!sel || !value) return;
  const exists = Array.from(sel.options).some(o => o.value === value);
  if (!exists) {
    const opt = document.createElement('option');
    opt.value = value; opt.textContent = value;
    sel.appendChild(opt);
  }
  sel.value = value;
}

async function loadConfig() {
  try {
    const r = await fetch('/api/config');
    const d = await r.json();
    document.getElementById('cfg-url').value = d.api_url || '';
    _ensureSelectHasOption(document.getElementById('cfg-model-select'), d.model || '');
    _ensureSelectHasOption(document.getElementById('cfg-embed-select'), d.embedding_model || '');
    document.getElementById('cfg-status').textContent = d.api_key_set ? '(key set)' : '(no key)';
    const mtEl = document.getElementById('cfg-max-tokens');
    if (mtEl && d.max_tokens != null) mtEl.value = d.max_tokens;
    const aEl = document.getElementById('cfg-assertiveness');
    if (aEl && d.assertiveness !== undefined && d.assertiveness !== null) {
      aEl.value = d.assertiveness;
      const v = document.getElementById('cfg-assertiveness-val');
      if (v) v.textContent = parseFloat(d.assertiveness).toFixed(2);
    }
    return d;
  } catch (e) { console.error(e); return null; }
}

// Assertiveness slider — POST on change (character knob; voice volume).
const _cfgAssertiveness = document.getElementById('cfg-assertiveness');
if (_cfgAssertiveness) {
  const _aVal = document.getElementById('cfg-assertiveness-val');
  _cfgAssertiveness.addEventListener('input', () => {
    if (_aVal) _aVal.textContent = parseFloat(_cfgAssertiveness.value).toFixed(2);
  });
  _cfgAssertiveness.addEventListener('change', async () => {
    try {
      await fetch('/api/config', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({assertiveness: parseFloat(_cfgAssertiveness.value)}),
      });
    } catch (e) { console.error(e); }
  });
}

async function loadLlmModels() {
  const url = document.getElementById('cfg-url').value.trim();
  const key = document.getElementById('cfg-key').value.trim();
  const status = document.getElementById('cfg-load-llm-status');
  const sel = document.getElementById('cfg-model-select');
  if (!url) { status.textContent = '⚠ URL required'; return; }
  status.textContent = 'loading...';
  try {
    const r = await fetch('/api/llm/models', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({api_url: url, api_key: key}),
    });
    const d = await r.json();
    if (!d.ok) { status.textContent = '⚠ ' + (d.error || 'failed'); return; }
    const prev = sel.value;
    sel.innerHTML = '<option value="">— pick —</option>';
    for (const m of d.models) {
      const opt = document.createElement('option');
      opt.value = m; opt.textContent = m;
      sel.appendChild(opt);
    }
    if (prev && d.models.includes(prev)) sel.value = prev;
    status.textContent = `✓ ${d.models.length} models`;
  } catch (e) {
    status.textContent = '⚠ ' + e.message;
  }
}

async function loadEmbedPresets() {
  const status = document.getElementById('cfg-load-embed-status');
  const sel = document.getElementById('cfg-embed-select');
  status.textContent = 'loading...';
  try {
    const r = await fetch('/api/embedding/models');
    const d = await r.json();
    const prev = sel.value;
    sel.innerHTML = '<option value="">— pick —</option>';
    for (const m of d.models) {
      const opt = document.createElement('option');
      opt.value = m; opt.textContent = m;
      sel.appendChild(opt);
    }
    if (prev && d.models.includes(prev)) sel.value = prev;
    status.textContent = `✓ ${d.models.length} presets`;
  } catch (e) {
    status.textContent = '⚠ ' + e.message;
  }
}

async function refreshLlmStatus() {
  const pill = document.getElementById('llm-status');
  if (!pill) return;
  try {
    const r = await fetch('/api/config');
    const d = await r.json();
    const hasUrl = !!d.api_url;
    const dot = pill.querySelector('.status-dot');
    const txt = pill.querySelector('.status-text');
    pill.classList.remove('status-ok', 'status-warn', 'status-err', 'status-unknown');
    if (hasUrl && d.api_key_set) {
      pill.classList.add('status-ok');
      txt.textContent = 'LLM ready';
    } else if (hasUrl) {
      pill.classList.add('status-warn');
      txt.textContent = 'LLM no key';
    } else {
      pill.classList.add('status-err');
      txt.textContent = 'LLM —';
    }
  } catch (e) {
    pill.classList.add('status-err');
  }
}

// ── Persistence (save/load substrate + graph) ────────────────────────────

function _formatAge(seconds) {
  if (seconds == null) return null;
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return s + 'с';
  if (s < 3600) return Math.round(s / 60) + 'м';
  if (s < 86400) return Math.round(s / 3600) + 'ч';
  return Math.round(s / 86400) + 'д';
}

async function refreshSaveStatus() {
  const btn = document.getElementById('save-soul');
  const status = document.getElementById('save-status');
  if (!btn || !status) return;
  try {
    const r = await fetch('/api/persistence');
    const d = await r.json();
    btn.classList.remove('is-saving', 'is-saved', 'is-error', 'is-dirty');
    if (d.last_error) {
      btn.classList.add('is-error');
      status.textContent = '⚠';
      btn.title = 'Ошибка: ' + d.last_error;
      return;
    }
    const ageStr = _formatAge(d.last_save_age_seconds);
    if (ageStr) {
      btn.classList.add('is-saved');
      status.textContent = ageStr;
      btn.title = `Сохранено ${ageStr} назад → ${d.path}`;
    } else if (d.exists) {
      status.textContent = '↻';
      btn.title = `Файл существует, не сохранялся в этой сессии → ${d.path}`;
    } else {
      status.textContent = '—';
      btn.title = `Не сохранено → ${d.path}`;
    }
  } catch (e) {
    btn.classList.add('is-error');
    status.textContent = '⚠';
  }
}

async function saveSoul() {
  const btn = document.getElementById('save-soul');
  const status = document.getElementById('save-status');
  if (!btn || !status) return;
  btn.classList.remove('is-saved', 'is-error', 'is-dirty');
  btn.classList.add('is-saving');
  status.textContent = '…';
  try {
    const r = await fetch('/api/save', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: '{}',
    });
    const d = await r.json();
    btn.classList.remove('is-saving');
    if (d.ok) {
      btn.classList.add('is-saved');
      const kb = Math.round((d.bytes || 0) / 1024);
      status.textContent = `✓ ${kb}кб`;
      btn.title = `Сохранено: ${d.path} (${kb} КБ)`;
      // Refresh shortly to switch from "✓" к "Ns ago" relative format
      setTimeout(refreshSaveStatus, 2500);
    } else {
      btn.classList.add('is-error');
      status.textContent = '⚠';
      btn.title = 'Ошибка: ' + (d.error || 'unknown');
    }
  } catch (e) {
    btn.classList.remove('is-saving');
    btn.classList.add('is-error');
    status.textContent = '⚠';
    btn.title = 'Ошибка: ' + e.message;
  }
}

async function saveConfig() {
  const data = {
    api_url: document.getElementById('cfg-url').value.trim(),
    model: document.getElementById('cfg-model-select').value,
    embedding_model: document.getElementById('cfg-embed-select').value,
  };
  const mt = parseInt(document.getElementById('cfg-max-tokens').value, 10);
  if (!isNaN(mt)) data.max_tokens = mt;
  const key = document.getElementById('cfg-key').value.trim();
  if (key) data.api_key = key;
  try {
    const r = await fetch('/api/config', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(data),
    });
    const d = await r.json();
    document.getElementById('cfg-status').textContent = d.api_key_set ? '✓ saved (key set)' : '✓ saved';
    document.getElementById('cfg-key').value = '';
  } catch (e) {
    document.getElementById('cfg-status').textContent = '⚠ ' + e.message;
  }
}

document.getElementById('chat-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const input = document.getElementById('chat-input');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  // Tool-search (toggle in the режимы dropdown). ON → auto-detect a thinking mode
  // and confirm via the banner before firing (Запустить → /api/think · Изменить →
  // prefilled form · Просто чат → plain). OFF → modes only launched manually from
  // the dropdown. Either way /api/chat carries prefer_chat, so the SERVER never
  // surprise-runs a cycle («на привет целое исследование») — detection is the
  // frontend's job, gated by the toggle.
  if (_toolSearchOn) {
    const detected = await maybeShowModeDetectBanner(text);
    if (detected) return;
  }
  sendChat(text, { preferChat: true });
});

// Tool-search toggle (in the режимы dropdown) — reflect + persist the choice.
(function initToolSearchToggle() {
  const t = document.getElementById('toolsearch-toggle');
  if (!t) return;
  t.checked = _toolSearchOn;
  t.addEventListener('change', () => {
    _toolSearchOn = t.checked;
    try { localStorage.setItem('toolSearch', _toolSearchOn ? '1' : '0'); } catch (e) {}
  });
})();

// Manual controls removed (auto-tick runs continuously; sensor input via
// real BLE/sensor pipeline; scout/pump/collapse autonomous через DMN +
// circadian triggers). Existing endpoints stay для tests / dev.

// Settings — теперь вкладка (Igor pt #1), не модалка. loadConfig() запускается
// при открытии вкладки (см. selectTab). 👁 engineer-toggle убран: инструментарий
// (sparkline/LLM/counts/audio/mic/wave) всегда виден в Settings tab.

// ── Wave cluster viz ───────────────────────────────────────────────────
// User probe text → /api/resonant → radial cluster: probe at center,
// items orbital by (1 - similarity). Angle от content hash for stable
// per-item position. Edges encode similarity strength. Color от source.

const _WAVE_CLUSTER_COLORS = {
  phase_memory: '#1abc9c',
  graph:        '#f1c40f',
  timewaves:    '#9b59b6',
};

function _waveClusterHashAngle(s) {
  let h = 0;
  const str = String(s || '');
  for (let i = 0; i < str.length; i++) {
    h = ((h << 5) - h) + str.charCodeAt(i);
    h |= 0;
  }
  return (Math.abs(h) % 10000) / 10000 * 2 * Math.PI;
}

let _wcSimRAF = null;       // ongoing simulation handle
let _wcNodes = [];          // simulation nodes (positions, velocities, item)
let _wcProbe = '';
let _wcCanvasMetrics = null;

async function runWaveCluster() {
  const probe = (document.getElementById('wave-cluster-probe').value || '').trim();
  const status = document.getElementById('wave-cluster-status');
  if (!probe) {
    status.textContent = 'нужен текст';
    return;
  }
  status.textContent = 'substrate резонирует…';
  let items = [];
  try {
    const r = await fetch(`/api/resonant?q=${encodeURIComponent(probe)}&top_k=18&min_similarity=0.3`);
    const d = await r.json();
    items = d.items || [];
  } catch (e) {
    status.textContent = 'ошибка запроса';
    return;
  }
  _wcProbe = probe;

  // Stop previous simulation
  if (_wcSimRAF !== null) { cancelAnimationFrame(_wcSimRAF); _wcSimRAF = null; }

  if (items.length === 0) {
    _wcNodes = [];
    _renderWaveClusterFrame(items, true);
    status.textContent = `«${probe}» — substrate ещё ничем не резонирует на это`;
    return;
  }

  const canvas = document.getElementById('wave-cluster-canvas');
  const W = canvas.width, H = canvas.height;
  const cx = W / 2, cy = H / 2;
  const Rmax = Math.min(W, H) * 0.42;
  const Rmin = 60;  // closest distance к probe — keep some breathing room
  const N = items.length;

  // Rank-based initial layout — guarantees unique radius per item, even
  // когда similarities are tightly clustered (e.g., all near 1.0).
  // Top-similarity item closest (rank 0); worst farthest (rank N-1).
  _wcNodes = items.map((it, i) => {
    const rank = i;  // items already ranked by similarity
    const targetR = Rmin + (rank / Math.max(1, N - 1)) * (Rmax - Rmin);
    const seed = (it.id !== undefined ? it.id : (it.text || '')) + '|' + i;
    const initAngle = _waveClusterHashAngle(seed);
    return {
      x: cx + targetR * Math.cos(initAngle),
      y: cy + targetR * Math.sin(initAngle),
      vx: 0, vy: 0,
      targetR,
      angleSeed: initAngle,
      item: it,
      sim: Math.max(0, Math.min(1, it.similarity || 0)),
    };
  });

  _wcCanvasMetrics = { cx, cy, W, H, Rmax, Rmin };

  // Force-directed simulation loop. Each frame:
  //   spring(к probe) — pulls toward targetR on a rank-stable radius
  //   coulomb(между items) — pushes items apart so labels don't overlap
  //   damping — settles motion within ~3 sec
  let frame = 0;
  const maxFrames = 240;  // ~4 sec @ 60fps — should settle well before then
  function simStep() {
    if (frame >= maxFrames) {
      _wcSimRAF = null;  // freeze
      _renderWaveClusterFrame(items, false);
      // Final status (sim finished naturally — not interrupted)
      const strong = items.filter(it => (it.similarity||0) > 0.7).length;
      const statusEl = document.getElementById('wave-cluster-status');
      if (statusEl && _wcProbe) {
        statusEl.textContent = `${items.length} resonant items · ${strong} strong · settled`;
      }
      return;
    }
    // Forces
    for (const n of _wcNodes) {
      // Spring toward target radius from probe (kept on its rank ring)
      const dx = n.x - cx, dy = n.y - cy;
      const r = Math.sqrt(dx * dx + dy * dy) || 1e-6;
      const radialDelta = n.targetR - r;
      const ux = dx / r, uy = dy / r;
      // Pull/push along radial axis (k_radial)
      const kRadial = 0.04;
      n.vx += -ux * radialDelta * -kRadial;
      n.vy += -uy * radialDelta * -kRadial;
      // Coulomb repulsion от other items
      for (const m of _wcNodes) {
        if (m === n) continue;
        const ddx = n.x - m.x, ddy = n.y - m.y;
        const d2 = ddx * ddx + ddy * ddy + 1e-3;
        const d = Math.sqrt(d2);
        const repel = 1800 / d2;  // tuned к spread ~50px between items
        n.vx += (ddx / d) * repel;
        n.vy += (ddy / d) * repel;
      }
    }
    // Damping + integrate
    for (const n of _wcNodes) {
      n.vx *= 0.82;
      n.vy *= 0.82;
      n.x += n.vx * 0.16;
      n.y += n.vy * 0.16;
      // Keep within canvas + min-distance к probe
      const dx = n.x - cx, dy = n.y - cy;
      const r = Math.sqrt(dx * dx + dy * dy);
      if (r < Rmin * 0.6) {
        const a = Math.atan2(dy, dx);
        n.x = cx + Rmin * 0.6 * Math.cos(a);
        n.y = cy + Rmin * 0.6 * Math.sin(a);
        n.vx *= 0.3; n.vy *= 0.3;
      }
      // Bounds
      n.x = Math.max(20, Math.min(W - 20, n.x));
      n.y = Math.max(20, Math.min(H - 20, n.y));
    }
    _renderWaveClusterFrame(items, false);
    frame++;
    _wcSimRAF = requestAnimationFrame(simStep);
  }
  _wcSimRAF = requestAnimationFrame(simStep);
  // Initial status — final set deterministically by simStep on finish.
  status.textContent = `${items.length} resonant items · ${items.filter(it => (it.similarity||0) > 0.7).length} strong · settling…`;
}

function _renderWaveClusterFrame(items, isEmpty) {
  const canvas = document.getElementById('wave-cluster-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const cx = W / 2, cy = H / 2;
  ctx.clearRect(0, 0, W, H);

  // Background — concentric guides
  ctx.strokeStyle = '#1a1f30';
  ctx.lineWidth = 0.5;
  for (const frac of [0.15, 0.28, 0.42]) {
    ctx.beginPath();
    ctx.arc(cx, cy, Math.min(W, H) * frac, 0, 2 * Math.PI);
    ctx.stroke();
  }

  if (isEmpty) {
    ctx.fillStyle = '#cfe2ff';
    ctx.font = '14px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(_wcProbe, cx, cy);
    return;
  }

  // Edges first (under dots)
  for (const n of _wcNodes) {
    const alpha = n.sim * 0.65 + 0.08;
    ctx.strokeStyle = `rgba(99, 160, 245, ${alpha})`;
    ctx.lineWidth = n.sim * 2.2 + 0.4;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(n.x, n.y);
    ctx.stroke();
  }

  // Items as colored dots с labels
  for (const n of _wcNodes) {
    const color = _WAVE_CLUSTER_COLORS[n.item.source] || '#9ab';
    const dotR = 5 + n.sim * 10;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(n.x, n.y, dotR, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 0.6;
    ctx.stroke();
    // Text snippet under dot
    const text = (n.item.text || n.item.kind || '').toString().slice(0, 36);
    ctx.fillStyle = '#cfe2ff';
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(text, n.x, n.y + dotR + 13);
    // Similarity % above dot
    ctx.fillStyle = color;
    ctx.font = '10px ui-monospace, monospace';
    ctx.fillText((n.sim * 100).toFixed(0) + '%', n.x, n.y - dotR - 4);
  }

  // Probe in center on top
  ctx.fillStyle = '#fff';
  ctx.beginPath();
  ctx.arc(cx, cy, 10, 0, 2 * Math.PI);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.5)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, 18, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.fillStyle = '#fff';
  ctx.font = 'bold 14px ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(_wcProbe, cx, cy + 36);
}

// Wire UI
const _wcGoBtn = document.getElementById('wave-cluster-go');
if (_wcGoBtn) _wcGoBtn.addEventListener('click', runWaveCluster);
const _wcInput = document.getElementById('wave-cluster-probe');
if (_wcInput) _wcInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') runWaveCluster();
});

// Узлы можно таскать (Igor #5). Map screen→canvas coords, grab nearest node.
(() => {
  const cv = document.getElementById('wave-cluster-canvas');
  if (!cv) return;
  let drag = null;
  const pos = (e) => {
    const r = cv.getBoundingClientRect();
    return { x: (e.clientX - r.left) * (cv.width / r.width),
             y: (e.clientY - r.top) * (cv.height / r.height) };
  };
  cv.addEventListener('mousedown', (e) => {
    const p = pos(e);
    let best = null, bestD = 1e9;
    for (const n of _wcNodes) {
      const d = Math.hypot(n.x - p.x, n.y - p.y);
      if (d < bestD) { bestD = d; best = n; }
    }
    if (best && bestD < 28) { drag = best; cv.style.cursor = 'grabbing'; }
  });
  window.addEventListener('mousemove', (e) => {
    if (!drag) return;
    const p = pos(e);
    drag.x = p.x; drag.y = p.y; drag.vx = 0; drag.vy = 0;
    if (_wcSimRAF === null) _renderWaveClusterFrame([], false);  // re-render если sim застыл
  });
  window.addEventListener('mouseup', () => {
    if (drag) { drag = null; cv.style.cursor = 'grab'; }
  });
})();

// ── Probe-set validation diagnostic ────────────────────────────────────
// Runs canonical probes against /api/validate_resonance, renders table:
// probe · hits · top-1 sim · top-K snippets. Substrate's «coverage» в
// semantic space visible at glance.

async function runProbeValidation() {
  const status = document.getElementById('probe-validate-status');
  const wrap = document.getElementById('probe-validate-results');
  status.textContent = 'Substrate отвечает на 8 probes...';
  wrap.style.display = 'block';
  wrap.innerHTML = '<div class="muted" style="padding:8px">Querying…</div>';
  try {
    const r = await fetch('/api/validate_resonance?top_k=5&min_similarity=0.3');
    const d = await r.json();
    const overall = d.overall || {};
    const probes = d.probes || [];
    const empty = overall.empty_probes || 0;
    const summary = `${overall.total_hits || 0} hits across ${overall.probe_count || 0} probes · ${empty} empty · phase_memory: ${overall.phase_memory_size || 0} · graph: ${overall.graph_node_count || 0}`;
    status.textContent = summary;
    const rows = probes.map(p => {
      const top = p.items && p.items[0];
      const topSim = top ? (top.similarity * 100).toFixed(0) + '%' : '—';
      const topText = top ? _escapeHtml((top.text || '').slice(0, 80)) : '<span class="muted">пусто</span>';
      const concept = _escapeHtml(p.concept || '');
      const itemList = (p.items || []).slice(0, 5).map(it => {
        const sim = (it.similarity * 100).toFixed(0);
        const txt = _escapeHtml((it.text || '').slice(0, 60));
        const src = _escapeHtml(it.source || '');
        return `<div style="padding:2px 0;font-size:10px"><span style="color:#63a0f5">${sim}%</span> <span class="muted">${src}</span> ${txt}</div>`;
      }).join('') || '<div class="muted" style="font-size:10px;padding:2px 0">нет hits</div>';
      return `<div style="padding:8px 4px;border-bottom:1px solid #1f2630">
        <div style="display:flex;gap:10px;align-items:center;font-size:12px;margin-bottom:4px">
          <strong style="color:#cfe2ff;min-width:80px">${_escapeHtml(p.probe)}</strong>
          <span class="muted" style="font-size:10px">${concept}</span>
          <span style="margin-left:auto;color:#63a0f5">${topSim}</span>
          <span class="muted" style="font-size:10px">${p.count} hits · ${p.above_70}@70%+</span>
        </div>
        <div style="padding-left:14px">${itemList}</div>
      </div>`;
    }).join('');
    wrap.innerHTML = rows || '<div class="muted" style="padding:8px">нет результатов</div>';
  } catch (e) {
    status.textContent = 'ошибка';
    wrap.innerHTML = '<div class="muted" style="padding:8px">request failed</div>';
  }
}

const _probeBtn = document.getElementById('probe-validate-btn');
if (_probeBtn) _probeBtn.addEventListener('click', runProbeValidation);

// ── Wave-search surface ────────────────────────────────────────────────
// Click any substrate chip (sync_regime / named_state / activity_zone /
// dominant_loop) → modal showing artifacts resonant с current state.
// Uses existing /api/resonant endpoint (probe = current phase signature
// when no `q` provided). «Дай мне всё что я был в этом mood».

async function openWaveSearch() {
  const modal = document.getElementById('wave-search-modal');
  if (!modal) return;
  modal.removeAttribute('hidden');
  const stateLabel = document.getElementById('wave-search-state-label');
  const body = document.getElementById('wave-search-body');
  body.innerHTML = '<div class="muted" style="padding:12px">Substrate ищет резонанс…</div>';
  // Show current state context — helps user understand «what mood we're querying»
  try {
    const s = await fetch('/api/state').then(r => r.json());
    const parts = [];
    if (s.named_state) parts.push(s.named_state);
    if (s.sync_regime) parts.push(s.sync_regime);
    if (s.activity_zone) parts.push(s.activity_zone);
    if (s.dominant_loop) parts.push(s.dominant_loop);
    stateLabel.textContent = parts.join(' · ');
  } catch (e) { stateLabel.textContent = ''; }
  // Fetch resonant items — lower min_similarity so cold-start substrate
  // surfaces something even при empty memory
  try {
    const r = await fetch('/api/resonant?top_k=15&min_similarity=0.4');
    const d = await r.json();
    _renderWaveSearchItems(d.items || []);
  } catch (e) {
    body.innerHTML = '<div class="muted" style="padding:12px">Ошибка запроса</div>';
  }
}

function closeWaveSearch() {
  const modal = document.getElementById('wave-search-modal');
  if (modal) modal.setAttribute('hidden', '');
}

function _renderWaveSearchItems(items) {
  const body = document.getElementById('wave-search-body');
  if (!items || items.length === 0) {
    body.innerHTML = '<div class="muted" style="padding:12px">'
      + 'Пока тихо — substrate ещё не накопил резонирующих фрагментов '
      + 'в этом state. Попиши, скорми книгу — back в этом mood увидишь след.'
      + '</div>';
    return;
  }
  const rows = items.map(it => {
    const sim = ((it.similarity || 0) * 100).toFixed(0);
    const kind = it.kind || '';
    const source = it.source || '';
    const text = (it.text || it.content || '').toString().slice(0, 280);
    const ageDays = it.age_seconds ? (it.age_seconds / 86400).toFixed(1) + 'd' : '';
    return `<div style="padding:10px 4px;border-bottom:1px solid #1f2630">
      <div style="display:flex;gap:10px;align-items:center;margin-bottom:6px;font-size:11px">
        <span style="color:#63a0f5;font-weight:600">${sim}%</span>
        ${kind ? `<span class="muted">${kind}</span>` : ''}
        ${source ? `<span class="muted">·  ${source}</span>` : ''}
        ${ageDays ? `<span class="muted">·  ${ageDays}</span>` : ''}
      </div>
      <div style="font-size:13px;line-height:1.4;color:#cfe2ff">${_escapeHtml(text) || '<span class="muted">(нет текста)</span>'}</div>
    </div>`;
  }).join('');
  body.innerHTML = rows;
}

function _escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// Wire chip + close click handlers
['chip-sync-regime', 'chip-named-state', 'chip-activity-zone', 'chip-dominant-loop'].forEach(id => {
  const el = document.getElementById(id);
  if (el) {
    el.style.cursor = 'pointer';
    el.title = (el.title ? el.title + ' · ' : '') + 'клик: резонансный поиск';
    el.addEventListener('click', openWaveSearch);
  }
});
const _wsCloseBtn = document.getElementById('wave-search-close');
if (_wsCloseBtn) _wsCloseBtn.addEventListener('click', closeWaveSearch);
const _wsBackdrop = document.querySelector('#wave-search-modal .modal-backdrop');
if (_wsBackdrop) _wsBackdrop.addEventListener('click', closeWaveSearch);

const saveSoulBtn = document.getElementById('save-soul');
if (saveSoulBtn) saveSoulBtn.addEventListener('click', saveSoul);

// ── Audio toggle + volume ────────────────────────────────────────────────

async function toggleAudio() {
  const audio = window.__baddleAudio;
  const btn = document.getElementById('audio-toggle');
  const icon = document.getElementById('audio-icon');
  if (!audio || !btn) return;
  if (!audio.isAvailable()) {
    btn.title = 'Web Audio не поддерживается в этом браузере';
    return;
  }
  if (audio.running) {
    await audio.stop();
    icon.textContent = '🔇';
    btn.classList.remove('is-on');
    btn.title = 'Услышать substrate';
  } else {
    await audio.start();
    icon.textContent = '🔊';
    btn.classList.add('is-on');
    btn.title = 'Substrate звучит — клик чтобы заглушить';
    // Real-time echo больше не auto-wires — пользователь выбирает 🔁 или 🪞.
    // Kick off immediately — don't wait for next poll cycle
    try {
      const cr = await (await fetch('/api/cortical/snapshot')).json();
      audio.updateCortical(cr);
      const st = await (await fetch('/api/state')).json();
      audio.updateState(st);
    } catch (e) { /* polls will catch up */ }
  }
}

const audioBtn = document.getElementById('audio-toggle');
if (audioBtn) audioBtn.addEventListener('click', toggleAudio);

const audioVol = document.getElementById('audio-volume');
if (audioVol) {
  audioVol.addEventListener('input', (e) => {
    const v = +e.target.value / 100;
    if (window.__baddleAudio) window.__baddleAudio.setVolume(v);
  });
}

// Mixer popover: per-channel gains (voices / events / breath)
function _bindMixerChannel(id, channel) {
  const el = document.getElementById(id);
  if (!el) return;
  el.addEventListener('input', (e) => {
    const v = +e.target.value / 100;
    if (window.__baddleAudio) window.__baddleAudio.setChannelVolume(channel, v);
  });
}
_bindMixerChannel('audio-ch-voices', 'voices');
_bindMixerChannel('audio-ch-events', 'events');
_bindMixerChannel('audio-ch-breath', 'breath');

// Audio mixer toggle removed — sliders теперь live inline в Settings
// modal под секцией «Аудио каналы». `_bindMixerChannel` calls above
// still bind the same input ids; visibility handled by modal open/close.

// ── Microphone input → cortical audio slot [11, 19) ──────────────────────
//
// getUserMedia → AnalyserNode → downsample к ~512 samples → POST
// /api/sensor/audio каждые 600ms. Substrate hears prosody (energy +
// spectral features) через AudioPhaseAdapter. No raw audio stored —
// just 8 phase values по 6 features + 2 cross-terms.

const micState = {
  stream: null, ctx: null, analyser: null, source: null,
  timerId: null, vuId: null, running: false,
  voiceMemoryCounter: 0,  // store phase snapshot каждые N POST cycles
};

async function startMic() {
  const btn = document.getElementById('mic-toggle');
  const icon = document.getElementById('mic-icon');
  btn.classList.remove('is-error');
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('getUserMedia не поддерживается');
    }
    micState.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true },
    });
    const Ctor = window.AudioContext || window.webkitAudioContext;
    micState.ctx = new Ctor();
    micState.source = micState.ctx.createMediaStreamSource(micState.stream);
    micState.analyser = micState.ctx.createAnalyser();
    // 4096 samples ≈ 90ms at 44.1k — enough для 2+ cycles at 80 Hz F0.
    // Bigger window required для autocorrelation pitch detection на low
    // male voices (was 1024 = 23ms, missed everything below ~250 Hz).
    micState.analyser.fftSize = 4096;
    micState.source.connect(micState.analyser);
    // Analyser only. Mic feeds substrate via /api/sensor/audio POST loop;
    // playback paths: 🔁 (loopback diagnostic), 🪞 (wave-echo P1 replay),
    // both использовать stored audio clips, не real-time pass-through.

    const buffer = new Float32Array(micState.analyser.fftSize);
    const vuEl = document.getElementById('mic-vu');
    if (vuEl) vuEl.removeAttribute('hidden');
    let inFlight = false;
    // VU meter — fast RMS read at 12Hz keeps indicator responsive
    micState.vuId = setInterval(() => {
      micState.analyser.getFloatTimeDomainData(buffer);
      let sumSq = 0;
      for (let i = 0; i < buffer.length; i++) sumSq += buffer[i] * buffer[i];
      const rms = Math.sqrt(sumSq / buffer.length);
      const dbPct = Math.max(0, Math.min(100, (Math.log10(rms + 1e-6) + 3) * 50));
      if (vuEl) vuEl.style.setProperty('--vu', dbPct.toFixed(1) + '%');
    }, 80);
    // WebSocket — continuous mic stream. Replaces 600ms POST loop с persistent
    // connection. ~10Hz sample push (every 100ms) → substrate hears spectral
    // evolution real-time, не chunked-and-aggregated snapshots.
    try {
      const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      micState.ws = new WebSocket(`${wsProto}//${location.host}/ws/audio`);
      micState.ws.binaryType = 'arraybuffer';
      micState.ws.onclose = () => { micState.ws = null; };
    } catch (e) {
      console.warn('WS audio init failed', e);
      micState.ws = null;
    }
    let sendCount = 0;
    micState.timerId = setInterval(() => {
      if (!micState.ws || micState.ws.readyState !== 1) return;
      micState.analyser.getFloatTimeDomainData(buffer);
      // Downsample by 2 — same as old POST path (256 floats per chunk)
      const sampled = new Float32Array(buffer.length / 2);
      for (let i = 0; i < sampled.length; i++) sampled[i] = buffer[i * 2];
      try {
        micState.ws.send(sampled.buffer);
        sendCount++;
        // Flash button каждые 10 sends (~1s at 10Hz) for visible signal
        if (sendCount % 10 === 0) {
          btn.classList.add('is-sending');
          setTimeout(() => btn.classList.remove('is-sending'), 180);
        }
      } catch (e) { /* skip frame */ }
    }, 100);
    micState.running = true;
    icon.textContent = '🎤';
    btn.classList.add('is-on');
    btn.title = 'Substrate слышит микрофон — клик чтобы выключить';
  } catch (e) {
    btn.classList.add('is-error');
    icon.textContent = '🚫';
    btn.title = 'Ошибка: ' + e.message;
    console.error('mic start failed', e);
  }
}

function stopMic() {
  const btn = document.getElementById('mic-toggle');
  const icon = document.getElementById('mic-icon');
  const vuEl = document.getElementById('mic-vu');
  if (micState.timerId) { clearInterval(micState.timerId); micState.timerId = null; }
  if (micState.vuId) { clearInterval(micState.vuId); micState.vuId = null; }
  if (micState.ws) {
    try { micState.ws.close(); } catch (e) {}
    micState.ws = null;
  }
  if (micState.stream) {
    micState.stream.getTracks().forEach(t => t.stop());
    micState.stream = null;
  }
  if (micState.ctx) { micState.ctx.close(); micState.ctx = null; }
  micState.source = micState.analyser = null;
  micState.running = false;
  icon.textContent = '🎙';
  btn.classList.remove('is-on');
  btn.title = 'Передать звук микрофона substrate';
  if (vuEl) {
    vuEl.setAttribute('hidden', '');
    vuEl.style.setProperty('--vu', '0%');
  }
}

async function toggleMic() {
  if (micState.running) stopMic();
  else await startMic();
}

const micBtn = document.getElementById('mic-toggle');
if (micBtn) micBtn.addEventListener('click', toggleMic);

// ── SSE event bus — substrate pushes events instead of UI polling ─────
// Backend emits: wave_event (focus/dissonance/recall), intervention
// (counter_wave/novelty), spontaneous (z-score memory emission). Frontend
// subscribers handle each kind via eventBus.on(kind, fn). Auto-reconnects
// через browser EventSource retry hint от server.

const eventBus = {
  handlers: new Map(),
  source: null,
  on(kind, fn) {
    if (!this.handlers.has(kind)) this.handlers.set(kind, []);
    this.handlers.get(kind).push(fn);
  },
  _dispatch(evt) {
    const handlers = this.handlers.get(evt.kind) || [];
    for (const fn of handlers) {
      try { fn(evt); } catch (e) { console.error('event handler', e); }
    }
  },
  connect() {
    if (this.source) return;
    try {
      this.source = new EventSource('/api/stream/events');
      this.source.onmessage = (e) => {
        try {
          const evt = JSON.parse(e.data);
          this._dispatch(evt);
        } catch (err) { console.warn('SSE parse fail', err); }
      };
    } catch (e) {
      console.warn('EventSource init failed', e);
    }
  },
};
eventBus.connect();

const memoryClearBtn = document.getElementById('memory-clear');
if (memoryClearBtn) {
  memoryClearBtn.addEventListener('click', async () => {
    if (!confirm('Очистить phase memory? Substrate начнёт слушать с чистого листа.')) return;
    const r = await fetch('/api/memory/clear', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
    });
    const d = await r.json();
    if (d.ok) {
      // Surface the clear ack briefly в the pending slot — thread auto-
      // refreshes via state poll и shows the empty timeline.
      const slot = document.getElementById('response-meta-slot');
      if (slot) slot.textContent = `🗑 очищено ${d.cleared}`;
      if (typeof loadChatThread === 'function') loadChatThread();
    }
  });
}

const waveOnlyBtn = document.getElementById('wave-only-toggle');
if (waveOnlyBtn) {
  waveOnlyBtn.addEventListener('click', toggleWaveOnly);
  syncWaveOnlyButton();
  // Sync server-side flag к localStorage state on load — substrate's
  // autonomic LLM follows toggle even if user не click again
  fetch('/api/wave-mode', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({enabled: waveOnlyMode}),
  }).catch(() => {});
}

// Autonomous spontaneous emission — substrate surfaces matching memory
// fragment когда current state resonates. Now event-driven (SSE push
// от tick loop), не polling. Text shown visually; substrate molchит audibly.
let _lastSpontaneousAt = 0;
let _lastUserActivityAt = 0;

function _markUserActivity() { _lastUserActivityAt = Date.now(); }

const _chatForm = document.getElementById('chat-form');
if (_chatForm) _chatForm.addEventListener('submit', _markUserActivity);
const _chatInput = document.getElementById('chat-input');
if (_chatInput) _chatInput.addEventListener('input', _markUserActivity);

// Continuous input — the substrate «feels» the uncommitted buffer LIVE (cortical
// text slot via the char encoder), transient (no memory until send). Debounced;
// recomputed from the full current value so backspace self-corrects.
let _liveInputTimer = null;
function _sendLiveInput() {
  _liveInputTimer = null;
  if (!_chatInput) return;
  fetch('/api/input/live', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ buffer: _chatInput.value || '' }),
  }).catch(() => {});
}
if (_chatInput) _chatInput.addEventListener('input', () => {
  if (_liveInputTimer) clearTimeout(_liveInputTimer);
  _liveInputTimer = setTimeout(_sendLiveInput, 250);
});

// Typing cadence — inter-keystroke rhythm, the strongest identity signal.
// Privacy: we send SUMMARY STATS (mean/std/n), never the keystrokes. Folds into
// the substrate's identity channel («whose hand is this?»), consumed on send.
let _keyStamps = [];
if (_chatInput) _chatInput.addEventListener('keydown', () => {
  _keyStamps.push(performance.now());
  if (_keyStamps.length > 200) _keyStamps.shift();
});
function _consumeCadence() {
  if (_keyStamps.length < 3) { _keyStamps = []; return null; }
  const iv = [];
  for (let i = 1; i < _keyStamps.length; i++) {
    const d = _keyStamps[i] - _keyStamps[i - 1];
    if (d > 0 && d < 3000) iv.push(d);   // drop >3s pauses (not rhythm)
  }
  _keyStamps = [];
  if (iv.length < 2) return null;
  const mean = iv.reduce((a, b) => a + b, 0) / iv.length;
  const varc = iv.reduce((a, b) => a + (b - mean) * (b - mean), 0) / iv.length;
  return { mean: Math.round(mean), std: Math.round(Math.sqrt(varc)), n: iv.length };
}

// Spontaneous recall surface — substrate's z-score-outlier voice now
// lands в chat-thread as a kind=spontaneous bubble (via eventBus →
// loadChatThread refresh + /api/emissions feed). The strip-meta flashes
// «◊ в резонансе: «...»» from the eventBus hook в the substrate-strip
// block, so no separate panel needed here. Activity-gate retained so
// the strip-meta doesn't flash при the user mid-typing.
eventBus.on('spontaneous', (em) => {
  if (!em || !em.text) return;
  if (!waveOnlyMode) return;
  if (Date.now() - _lastUserActivityAt < 4000) return;
  if (Date.now() - _lastSpontaneousAt < 4000) return;
  _lastSpontaneousAt = Date.now();
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    closeWaveSearch();
  }
});
document.getElementById('cfg-save').addEventListener('click', async () => {
  await saveConfig();
  await refreshLlmStatus();
});

const loadLlmBtn = document.getElementById('cfg-load-llm');
if (loadLlmBtn) loadLlmBtn.addEventListener('click', loadLlmModels);

const loadEmbedBtn = document.getElementById('cfg-load-embed');
if (loadEmbedBtn) loadEmbedBtn.addEventListener('click', loadEmbedPresets);

const bookFeedBtn = document.getElementById('book-feed-btn');
if (bookFeedBtn) bookFeedBtn.addEventListener('click', feedBookText);

// File upload — пользователь выбирает .txt, содержимое заливается в textarea
// (можно отредактировать перед feed), source label auto-fills от filename
// без расширения. Большие файлы grow textarea height for visibility.
const bookFileBtn = document.getElementById('book-file-btn');
const bookFileInput = document.getElementById('book-file');
if (bookFileBtn && bookFileInput) {
  bookFileBtn.addEventListener('click', () => bookFileInput.click());
  bookFileInput.addEventListener('change', async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const statusEl = document.getElementById('book-status');
    const textEl = document.getElementById('book-text');
    const sourceEl = document.getElementById('book-source');
    if (statusEl) statusEl.textContent = `↓ читаю ${file.name}...`;
    try {
      const content = await file.text();
      if (textEl) textEl.value = content;
      // Source label = filename без расширения, если поле пустое
      if (sourceEl && !sourceEl.value.trim()) {
        const base = file.name.replace(/\.[^/.]+$/, '').trim();
        if (base) sourceEl.value = base;
      }
      const kb = (file.size / 1024).toFixed(1);
      const chars = content.length;
      if (statusEl) statusEl.textContent = `✓ ${file.name} (${kb} KB · ${chars} chars). Жми «Прогнать через волновую».`;
    } catch (err) {
      if (statusEl) statusEl.textContent = '⚠ ' + (err && err.message || String(err));
    } finally {
      // Reset input so re-loading the same file fires change again
      bookFileInput.value = '';
    }
  });
}

// Background auto-tick lives на server (run.py starts daemon thread).
// UI просто polls /api/state каждые N ms к refresh display.

// Tab nav wiring
document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => selectTab(btn.dataset.tab));
});

// Avatar → Metrics tab. The strip shows только живое (avatar + изменения +
// listening); full breakdown / dynamics live в Metrics. Click avatar to dive.
const _avatarEl = document.getElementById('substrate-avatar');
if (_avatarEl) {
  _avatarEl.style.cursor = 'pointer';
  _avatarEl.setAttribute('title', 'все метрики + динамика → Metrics');
  _avatarEl.addEventListener('click', () => selectTab('metrics'));
}

// Settings popups (Igor pt #2) — V1-style: launcher-кнопки открывают
// per-topic модалки. loadConfig/refreshLlmStatus при открытии LLM-попапа.
document.querySelectorAll('[data-settings-open]').forEach(btn => {
  btn.addEventListener('click', () => {
    const id = btn.getAttribute('data-settings-open');
    const m = document.getElementById(id);
    if (!m) return;
    m.removeAttribute('hidden');
    if (id === 'settings-llm-modal') {
      loadConfig();
      if (typeof refreshLlmStatus === 'function') refreshLlmStatus();
    }
  });
});
document.querySelectorAll('[data-settings-close]').forEach(el => {
  el.addEventListener('click', () => {
    const m = el.closest('.modal');
    if (m) m.setAttribute('hidden', '');
  });
});

// Generic modal open (Igor #1/#2) — кнопки Идея / Загрузить в Assistant.
document.querySelectorAll('[data-open-modal]').forEach(btn => {
  btn.addEventListener('click', () => {
    const id = btn.getAttribute('data-open-modal');
    const m = document.getElementById(id);
    if (!m) return;
    m.removeAttribute('hidden');
    if (id === 'idea-modal' && typeof loadIdeaPool === 'function') loadIdeaPool();
  });
});

// Analogy (камертон) — substrate conveys a concept via the user's OWN
// well-known nodes (phase-portrait resonance). Degrades to forks-only offline.
let _analogyRephrase = false;

function openAnalogyModal({rephrase = false, target = '', contextLabel = ''} = {}) {
  const modal = document.getElementById('analogy-modal');
  if (!modal) return;
  _analogyRephrase = rephrase;
  const input = document.getElementById('analogy-input');
  const anchor = document.getElementById('analogy-anchor');
  const ctx = document.getElementById('analogy-context');
  const statusEl = document.getElementById('analogy-status');
  const explEl = document.getElementById('analogy-explanation');
  const forksEl = document.getElementById('analogy-forks');
  if (input) { input.value = target || ''; input.toggleAttribute('hidden', !!rephrase); }
  if (anchor) anchor.value = '';
  if (statusEl) statusEl.textContent = '';
  if (explEl) explEl.textContent = '';
  if (forksEl) forksEl.innerHTML = '';
  if (ctx) {
    if (contextLabel) { ctx.textContent = contextLabel; ctx.removeAttribute('hidden'); }
    else { ctx.textContent = ''; ctx.setAttribute('hidden', ''); }
  }
  modal.removeAttribute('hidden');
  if (rephrase && anchor) anchor.focus();
  else if (input) input.focus();
}

async function submitAnalogy() {
  const input = document.getElementById('analogy-input');
  const anchorEl = document.getElementById('analogy-anchor');
  const statusEl = document.getElementById('analogy-status');
  const explEl = document.getElementById('analogy-explanation');
  const forksEl = document.getElementById('analogy-forks');
  const target = (input?.value || '').trim();
  const anchor = (anchorEl?.value || '').trim();
  if (!target) return;
  statusEl.textContent = 'настраиваю камертон...';
  explEl.textContent = '';
  forksEl.innerHTML = '';
  try {
    const r = await fetch('/api/analogy', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({target, anchor, lang: 'ru', rephrase: _analogyRephrase}),
    });
    const d = await r.json();
    if (!d.ok) { statusEl.textContent = '⚠ ' + (d.error || 'failed'); return; }
    const forks = d.forks || [];
    if (!forks.length) {
      statusEl.textContent = anchor
        ? `◊ в теме «${anchor}» substrate пока не знает достаточно — попробуй другую опору или оставь пусто`
        : '◊ substrate пока не знает достаточно твоего мира, чтобы это связать';
      return;
    }
    if (d.explanation) {
      statusEl.textContent = '';
      explEl.textContent = d.explanation;
    } else if (d.reason === 'llm_offline') {
      statusEl.textContent = '◊ LLM офлайн — вот что срезонировало из твоего:';
    } else {
      statusEl.textContent = '';
    }
    for (const f of forks) {
      const li = document.createElement('li');
      const pct = Math.round((f.resonance || 0) * 100);
      const fam = Math.round((f.familiarity || 0) * 100);
      li.innerHTML = `<div>${escapeHtml(f.text)}</div>` +
        `<div class="muted" style="font-size:11px">камертон · резонанс ${pct}% · знаком ${fam}%</div>`;
      forksEl.appendChild(li);
    }
  } catch (e) {
    statusEl.textContent = '⚠ ' + e.message;
  }
}
const analogyForm = document.getElementById('analogy-form');
if (analogyForm) {
  analogyForm.addEventListener('submit', (e) => { e.preventDefault(); submitAnalogy(); });
}
// Toolbar «🎚 Аналогия» — standalone mode (target = the concept you type).
const analogyToolbarBtn = document.querySelector('[data-open-modal="analogy-modal"]');
if (analogyToolbarBtn) {
  analogyToolbarBtn.addEventListener('click', () => openAnalogyModal({rephrase: false}));
}
// Per-reply «объясни иначе» in chat — delegation (bubbles rebuilt via innerHTML).
// Re-explains the reply via known nodes; empty anchor = auto, typed = manual domain.
const chatThreadEl = document.getElementById('chat-thread');
if (chatThreadEl) {
  chatThreadEl.addEventListener('click', (e) => {
    const btn = e.target.closest('.bubble-analogy');
    if (!btn) return;
    const bubble = btn.closest('.thread-bubble');
    const textEl = bubble && bubble.querySelector('.bubble-text');
    const reply = textEl ? textEl.textContent.trim() : '';
    if (!reply) return;
    openAnalogyModal({
      rephrase: true,
      target: reply,
      contextLabel: 'Перефразирую ответ — оставь опору пустой (подберу сам) или впиши свою тему',
    });
  });
  // Card-as-branch-point — «↳ продолжить» on a card → inline reply that
  // threads a chat turn FROM that node (a branched_from edge in the graph).
  chatThreadEl.addEventListener('click', (e) => {
    const btn = e.target.closest('.bubble-branch');
    if (!btn) return;
    const nodeId = parseInt(btn.getAttribute('data-node-id'), 10);
    if (isNaN(nodeId)) return;
    const bubble = btn.closest('.thread-bubble');
    if (!bubble || bubble.querySelector('.branch-input')) return;  // already open
    _showBranchInput(bubble, nodeId);
  });
  // «◊ срезонировало» — toggle the card's resonant neighbourhood panel.
  chatThreadEl.addEventListener('click', (e) => {
    const btn = e.target.closest('.bubble-resonance');
    if (!btn) return;
    const nodeId = parseInt(btn.getAttribute('data-node-id'), 10);
    if (isNaN(nodeId)) return;
    const bubble = btn.closest('.thread-bubble');
    if (!bubble) return;
    const existing = bubble.querySelector('.card-resonance');
    if (existing) { existing.remove(); return; }   // toggle off
    _showCardResonance(bubble, nodeId);
  });
  // «↳» on a resonant item → continue (branch) FROM that resonant node.
  chatThreadEl.addEventListener('click', (e) => {
    const cont = e.target.closest('.reson-continue');
    if (!cont) return;
    const rnid = parseInt(cont.getAttribute('data-node-id'), 10);
    if (isNaN(rnid)) return;
    const row = cont.closest('.reson-row');
    if (row && !row.querySelector('.branch-input')) _showBranchInput(row, rnid);
  });
  // 🧵 → open the thread view (the «отдельный чат» / ветвь графа).
  chatThreadEl.addEventListener('click', (e) => {
    const btn = e.target.closest('.bubble-thread');
    if (!btn) return;
    const nid = parseInt(btn.getAttribute('data-node-id'), 10);
    if (!isNaN(nid)) _openThreadView(nid);
  });
}

async function _openThreadView(nodeId) {
  const modal = document.getElementById('thread-modal');
  const body = document.getElementById('thread-body');
  const meta = document.getElementById('thread-meta-label');
  if (!modal || !body) return;
  body.innerHTML = '<div class="muted" style="font-size:12px">загружаю тред…</div>';
  modal.removeAttribute('hidden');
  try {
    const r = await fetch('/api/card/thread', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({node_id: nodeId}),
    });
    const d = await r.json();
    if (!d.ok) { body.innerHTML = `<div class="muted">⚠ ${escapeHtml(d.error || 'failed')}</div>`; return; }
    const nodes = d.nodes || [];
    if (meta) meta.textContent = `${nodes.length} узлов · ветвь от #${d.root_id}`;
    if (!nodes.length) { body.innerHTML = '<div class="muted">тред пуст</div>'; return; }
    body.innerHTML = nodes.map(n => {
      const pad = 6 + (n.depth || 0) * 16;
      const color = n.role === 'user' ? 'var(--accent-2,#22d3ee)'
        : (n.role === 'baddle' ? '#fde047' : 'var(--text-muted,#a1a1aa)');
      const label = n.role === 'user' ? 'ты' : (n.role === 'baddle' ? '◊ baddle' : '◊');
      const focal = (n.id === d.focal_id) ? 'box-shadow:0 0 0 1px rgba(34,211,238,0.55);' : '';
      return `<div style="margin:4px 0 4px ${pad}px;padding:5px 8px;border-left:2px solid ${color};background:var(--bg-elev-1);border-radius:6px;${focal}">` +
        `<div style="font-size:10px;color:${color}">${label}</div>` +
        `<div style="font-size:12px;white-space:pre-wrap">${escapeHtml(n.text)}</div>` +
        `</div>`;
    }).join('');
  } catch (e) {
    body.innerHTML = `<div class="muted">⚠ ${escapeHtml(e.message)}</div>`;
  }
}

async function _showCardResonance(bubble, nodeId) {
  const panel = document.createElement('div');
  panel.className = 'card-resonance';
  panel.style.cssText = 'margin-top:6px;padding:6px 8px;border-left:2px solid var(--border-strong,#3f3f46);background:var(--bg-elev-1);border-radius:6px';
  panel.innerHTML = '<div class="muted" style="font-size:11px">◊ что срезонировало…</div>';
  bubble.appendChild(panel);
  try {
    const r = await fetch('/api/card/resonance', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({node_id: nodeId, top_k: 5}),
    });
    const d = await r.json();
    if (!d.ok) {
      panel.innerHTML = `<div class="muted" style="font-size:11px">⚠ ${escapeHtml(d.error || 'failed')}</div>`;
      return;
    }
    const items = d.items || [];
    if (!items.length) {
      panel.innerHTML = '<div class="muted" style="font-size:11px">◊ пока ничего не срезонировало</div>';
      return;
    }
    panel.innerHTML = '<div class="muted" style="font-size:11px;margin-bottom:4px">◊ срезонировало — продолжить отсюда:</div>';
    for (const it of items) {
      const row = document.createElement('div');
      row.className = 'reson-row';
      row.style.cssText = 'display:flex;gap:6px;align-items:flex-start;margin-top:4px';
      const pct = Math.round((it.similarity || 0) * 100);
      row.innerHTML =
        `<button type="button" class="reson-continue" data-node-id="${it.node_id}" title="продолжить отсюда" style="background:none;border:none;color:#60a5fa;cursor:pointer;font-size:12px;padding:0;line-height:1.4">↳</button>` +
        `<span style="flex:1;font-size:12px">${escapeHtml(it.text.slice(0, 140))} <span class="muted" style="font-size:10px">· ${pct}%</span></span>`;
      panel.appendChild(row);
    }
  } catch (e) {
    panel.innerHTML = `<div class="muted" style="font-size:11px">⚠ ${escapeHtml(e.message)}</div>`;
  }
}

function _showBranchInput(bubble, nodeId) {
  const ui = document.createElement('div');
  ui.className = 'branch-input';
  ui.style.cssText = 'margin-top:6px;display:flex;gap:6px;align-items:flex-start';
  ui.style.flexWrap = 'wrap';
  ui.innerHTML =
    '<textarea rows="2" placeholder="продолжить отсюда — что спросить / углубить?" ' +
    'style="flex:1 1 100%;background:var(--bg-elev-1);color:var(--text);border:1px solid var(--border);' +
    'border-radius:6px;padding:5px;font-size:12px;font-family:inherit;resize:vertical;box-sizing:border-box"></textarea>' +
    '<select class="branch-mode" title="режим продолжения" ' +
    'style="flex:1 1 auto;background:var(--bg-elev-1);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px;font-size:11px">' +
    '<option value="">↩ ответ (чат)</option>' +
    '<option value="horizon">↓ углубить</option>' +
    '<option value="tournament">⊕ альтернативы</option>' +
    '<option value="dispute">⚔ оспорить</option>' +
    '</select>' +
    '<button type="button" class="branch-send" title="ветвь от этой карточки (Ctrl/Cmd+Enter)" ' +
    'style="background:var(--accent,#2563eb);color:#fff;border:none;border-radius:6px;padding:5px 10px;font-size:12px;cursor:pointer">↳</button>';
  bubble.appendChild(ui);
  const ta = ui.querySelector('textarea');
  const send = ui.querySelector('.branch-send');
  ta.focus();
  const submit = async () => {
    const text = (ta.value || '').trim();
    if (text.length < 2) { ta.focus(); return; }
    const mode = (ui.querySelector('.branch-mode') || {}).value || undefined;
    send.disabled = true; send.textContent = '…';
    try {
      const r = await fetch('/api/card/branch', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({node_id: nodeId, text, mode}),
      });
      const d = await r.json();
      if (d.ok) {
        ui.remove();                                   // unblocks the 30s refresh
        if (typeof loadChatThread === 'function') await loadChatThread();
      } else {
        send.disabled = false; send.textContent = '↳';
        ta.style.borderColor = '#f87171';
      }
    } catch (e) {
      send.disabled = false; send.textContent = '↳';
      ta.style.borderColor = '#f87171';
    }
  };
  send.addEventListener('click', submit);
  ta.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); submit(); }
  });
}

// Memory timeline filter buttons (V1 dashboard parity)
document.querySelectorAll('[data-memory-filter]').forEach(btn => {
  btn.addEventListener('click', () => {
    memoryFilter = btn.dataset.memoryFilter;
    document.querySelectorAll('[data-memory-filter]').forEach(b =>
      b.classList.toggle('active', b.dataset.memoryFilter === memoryFilter)
    );
    renderMemoryTimeline();
  });
});

// Morning briefing refresh (Phase 3g)
const briefingRefresh = document.getElementById('briefing-refresh');
if (briefingRefresh) briefingRefresh.addEventListener('click', loadBriefing);

// Goal add form — predictive primitive (text + optional deadline)
const goalAddForm = document.getElementById('goal-add-form');
if (goalAddForm) {
  goalAddForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('goal-input');
    const text = input.value.trim();
    if (!text) return;
    const deadlineRaw = document.getElementById('goal-deadline')?.value;
    const body = {text};
    if (deadlineRaw) {
      const ts = Math.floor(new Date(deadlineRaw).getTime() / 1000);
      if (!isNaN(ts)) body.deadline_ts = ts;
    }
    // Power vector (Phase 3e) — V/U/interest sliders
    const vEl = document.getElementById('goal-v');
    const uEl = document.getElementById('goal-u');
    const iEl = document.getElementById('goal-interest');
    if (vEl) body.v = parseFloat(vEl.value);
    if (uEl) body.u = parseFloat(uEl.value);
    if (iEl) body.interest = parseFloat(iEl.value);
    const cat = document.getElementById('goal-category')?.value;
    if (cat) body.category = cat;
    const r = await fetch('/api/goals', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (d.ok) {
      input.value = '';
      const dl = document.getElementById('goal-deadline');
      if (dl) dl.value = '';
      await loadGoalsTasks();
    }
  });
}

// Recurring (привычка) add form.
const recurringAddForm = document.getElementById('recurring-add-form');
if (recurringAddForm) {
  recurringAddForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('recurring-input');
    const text = (input?.value || '').trim();
    if (!text) return;
    const body = {text, kind: 'recurring'};
    const cat = document.getElementById('recurring-category')?.value;
    if (cat) body.category = cat;
    const sched = document.getElementById('recurring-schedule')?.value.trim();
    if (sched) body.schedule = sched;
    const r = await fetch('/api/goals', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    if ((await r.json()).ok) {
      input.value = '';
      const sc = document.getElementById('recurring-schedule');
      if (sc) sc.value = '';
      await loadGoalsTasks();
    }
  });
}

// Constraint (ограничение) add form.
const constraintAddForm = document.getElementById('constraint-add-form');
if (constraintAddForm) {
  constraintAddForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('constraint-input');
    const text = (input?.value || '').trim();
    if (!text) return;
    const body = {text, kind: 'constraint'};
    const cat = document.getElementById('constraint-category')?.value;
    if (cat) body.category = cat;
    const pol = document.getElementById('constraint-polarity')?.value;
    if (pol) body.polarity = pol;
    const r = await fetch('/api/goals', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    if ((await r.json()).ok) {
      input.value = '';
      await loadGoalsTasks();
    }
  });
}

// Idea cultivation (candidate J) — drop a raw idea, baddle develops it via
// hybrid_think; result lands as a workspace draft for review.
const ideaForm = document.getElementById('idea-form');
if (ideaForm) {
  ideaForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('idea-input');
    const status = document.getElementById('idea-status');
    const text = (input?.value || '').trim();
    if (!text) return;
    if (status) status.textContent = '…развиваю — substrate думает (поток в Drafts)';
    input.disabled = true;
    try {
      const r = await fetch('/api/idea', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text}),
      });
      const d = await r.json();
      if (d.error) {
        if (status) status.textContent = `ошибка: ${d.error}`;
      } else {
        input.value = '';
        const preview = (d.final_text || '').slice(0, 140);
        if (status) {
          status.textContent = d.draft_id !== null
            ? `развёрнуто (${d.iterations} итераций · ${d.stop_reason}) → черновик #${d.draft_id} в Assistant`
            : `не сошлось (${d.iterations} итераций · ${d.stop_reason}) — substrate тих, попробуй позже`;
        }
        await loadIdeaPool();
        if (typeof loadDrafts === 'function') await loadDrafts();
      }
    } catch (err) {
      if (status) status.textContent = `ошибка: ${err.message || err}`;
    } finally {
      input.disabled = false;
    }
  });
}

async function loadIdeaPool() {
  const list = document.getElementById('ideas-list');
  if (!list) return;
  try {
    const r = await fetch('/api/idea/pool');
    const d = await r.json();
    const ideas = d.ideas || [];
    if (!ideas.length) {
      list.innerHTML = '<li class="muted" style="font-size:12px">пока пусто — брось идею выше</li>';
      return;
    }
    list.innerHTML = ideas.slice().reverse().map((it) => {
      const tag = it.pending ? '⏳ pending' : (it.draft_id !== null && it.draft_id !== undefined ? `→ draft #${it.draft_id}` : '— cultivation failed');
      return `<li class="idea-row"><span class="idea-text">${escapeHtml(it.text || '')}</span>` +
             `<span class="muted idea-tag">${tag}</span></li>`;
    }).join('');
  } catch (e) { /* idle */ }
}

// § Emission feed — substrate's outward voice (proactive surface).
// Client-side last-seen cursor (localStorage) marks read; «new» badge on
// items whose ts > cursor. Front page of Assistant tab per roadmap.
const EMISSIONS_LS_KEY = 'baddle_emissions_last_seen';
// kind=chat dropped — chat replies render как role=baddle bubbles в the
// thread (canonical surface), not as emissions.
const EMISSION_KIND_META = {
  antenna:      {emoji: '👁',  label: 'antenna',     hint: 'long-period observation'},
  briefing:     {emoji: '🌅', label: 'briefing',    hint: 'утренний / вечерний'},
  analogy_probe:{emoji: '🎚', label: 'камертон',    hint: 'тянется к тебе через знакомое'},
  life:         {emoji: '◊',  label: 'жизнь',       hint: 'своя цель · план · действие'},
  spontaneous:  {emoji: '✨', label: 'spontaneous', hint: 'z-score outlier recall'},
  scout:        {emoji: '🧭', label: 'scout',       hint: 'adjacent thought'},
  pump:         {emoji: '💧', label: 'pump',        hint: 'iterative elaboration'},
  collapse:     {emoji: '🔮', label: 'collapse',    hint: 'consolidation synthesis'},
  rem:          {emoji: '💤', label: 'REM',         hint: 'nightly creative pump'},
  idea:         {emoji: '🌱', label: 'idea',        hint: 'pool seed'},
  draft:        {emoji: '📋', label: 'draft',       hint: 'pending review'},
};

function _emissionsLastSeen() {
  try {
    const v = localStorage.getItem(EMISSIONS_LS_KEY);
    return v ? parseFloat(v) : 0;
  } catch (e) { return 0; }
}

function _emissionsMarkSeen(ts) {
  try { localStorage.setItem(EMISSIONS_LS_KEY, String(ts)); }
  catch (e) {}
}

function _formatEmissionAge(ts) {
  const now = Date.now() / 1000;
  const age = Math.max(0, now - ts);
  if (age < 60) return `${Math.floor(age)}с`;
  if (age < 3600) return `${Math.floor(age / 60)}м`;
  if (age < 86400) return `${Math.floor(age / 3600)}ч`;
  return `${Math.floor(age / 86400)}д`;
}

// Recall log — substrate's узнавания (past text re-surfaces when current
// cortical phase pattern matches stored signature). Feeds от `wave_event`
// SSE с event_kind='recall'. Capped к last RECALL_MAX. Init loads any
// recent recalls already in state.recent_events buffer.
const _recallHistory = [];
const _RECALL_MAX = 50;

function _pushRecall(e) {
  if (!e || !e.text) return;
  _recallHistory.unshift({
    ts: e.loop_ts || (Date.now() / 1000),
    text: String(e.text),
    source: String(e.source || ''),
    coherence: e.coherence,
    similarity: e.similarity,
    isFresh: true,
  });
  if (_recallHistory.length > _RECALL_MAX) _recallHistory.length = _RECALL_MAX;
  renderRecallList();
  // Drop is-fresh after fade window so it doesn't accumulate.
  setTimeout(() => {
    for (const r of _recallHistory) r.isFresh = false;
  }, 4000);
}

function renderRecallList() {
  const list = document.getElementById('recall-list');
  const meta = document.getElementById('recall-meta');
  if (!list) return;
  if (!_recallHistory.length) {
    list.innerHTML = '<li class="muted" style="font-size:12px;padding:6px 0">пока тишина — substrate не узнал ничего</li>';
    if (meta) meta.textContent = 'past text re-surfaces при phase-match — узнавания, не мысли';
    return;
  }
  if (meta) meta.textContent = `${_recallHistory.length} узнаваний`;
  list.innerHTML = _recallHistory.map(r => {
    const age = _formatEmissionAge(r.ts);
    const src = r.source || '';
    let sourceTag, sourceCls;
    if (src === 'user_message') {
      sourceTag = '🧍 ты'; sourceCls = 'is-user';
    } else if (src.startsWith('baddle') || src.startsWith('wave')) {
      sourceTag = '◊ baddle'; sourceCls = 'is-baddle';
    } else {
      sourceTag = src || '·'; sourceCls = '';
    }
    const simStr = (r.similarity != null && !isNaN(r.similarity))
      ? Number(r.similarity).toFixed(2) : '';
    const rowCls = ['recall-row'];
    if (r.isFresh) rowCls.push('is-fresh');
    return `<li class="${rowCls.join(' ')}">
      <span class="recall-time">${age}</span>
      <span class="recall-source ${sourceCls}">${sourceTag}</span>
      <span class="recall-text" title="coh ${r.coherence != null ? Number(r.coherence).toFixed(2) : '?'}">«${escapeHtml(r.text)}»</span>
      <span class="recall-sim">${simStr}</span>
    </li>`;
  }).join('');
}

async function loadRecallHistory() {
  // Init pass — pick up recalls already в state.recent_events buffer.
  // Subsequent recalls added live via eventBus wave_event hook.
  try {
    const r = await fetch('/api/state');
    const d = await r.json();
    const recent = d.recent_events || [];
    const recalls = recent.filter(e => e.kind === 'recall' && e.text);
    // recent_events is oldest-first; newest goes to top of recall log.
    recalls.reverse();
    _recallHistory.length = 0;
    for (const e of recalls.slice(0, _RECALL_MAX)) {
      _recallHistory.push({
        ts: e.ts || (Date.now() / 1000),
        text: e.text || '',
        source: e.source || '',
        coherence: e.coherence,
        similarity: e.similarity,
        isFresh: false,
      });
    }
    renderRecallList();
  } catch (e) { /* idle */ }
}

async function loadChatThread() {
  // Chat-thread bubble layout (Assistant chunk A). Merges /api/chat-history
  // (user + baddle turns) с /api/emissions (non-chat autonomous emissions)
  // в one timeline sorted by ts ascending. Long convergence answers fit
  // naturally в bubbles; emissions interspersed at their actual ts (не в
  // parallel digest).
  const thread = document.getElementById('chat-thread');
  const metaEl = document.getElementById('thread-meta');
  if (!thread) return;
  // Don't clobber an open branch reply / resonance panel (innerHTML rebuild
  // would wipe it). The periodic + event-driven refreshes resume once closed.
  if (thread.querySelector('.branch-input') || thread.querySelector('.card-resonance')) return;
  try {
    const [histR, emR, edgesR] = await Promise.all([
      fetch('/api/chat-history?limit=50'),
      fetch('/api/emissions?limit=50'),
      fetch('/api/threads/edges'),
    ]);
    const hist = await histR.json();
    const em = await emR.json();
    // Thread structure → per-card child-count + has-parent for the 🧵 chip.
    const edgesData = await edgesR.json().catch(() => ({edges: []}));
    const _childCount = {};
    const _hasParent = {};
    for (const pair of (edgesData.edges || [])) {
      _childCount[pair[0]] = (_childCount[pair[0]] || 0) + 1;
      _hasParent[pair[1]] = true;
    }
    const messages = hist.messages || [];
    // kind=chat emissions are baddle_response/wave_response nodes —
    // already в chat-history as role=baddle. Dedup by dropping them
    // here (chat-history is the canonical surface для chat turns).
    const emissions = (em.emissions || []).filter(e => e.kind !== 'chat');

    // Normalize ts to epoch seconds. /api/chat-history returns ISO string
    // (graph node created_at); /api/emissions returns float epoch. Merge
    // needs one scale.
    const _tsEpoch = (t) => {
      if (typeof t === 'number') return t;
      if (!t) return 0;
      const ms = Date.parse(String(t));
      return isNaN(ms) ? 0 : ms / 1000;
    };

    const items = [];
    for (const m of messages) {
      items.push({
        role: m.role === 'user' ? 'user' : 'baddle',
        text: m.text || '',
        ts: _tsEpoch(m.ts),
        id: (m.id != null ? m.id : null),       // graph node id → branchable
      });
    }
    for (const e of emissions) {
      items.push({
        role: 'emission',
        kind: e.kind,
        text: e.text || '',
        ts: _tsEpoch(e.ts),
        id: (e.ref_id != null ? e.ref_id : null), // graph-node emissions branchable
      });
    }
    items.sort((a, b) => a.ts - b.ts);

    if (!items.length) {
      thread.innerHTML = '<div class="thread-empty">◊ ритм только настраивается. напиши что-то — substrate подхватит твою волну</div>';
      if (metaEl) metaEl.textContent = '';
      return;
    }

    // Preserve scroll position if user scrolled up; stick to bottom otherwise.
    const atBottom = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 60
                     || thread.scrollHeight <= thread.clientHeight;

    const lastSeen = _emissionsLastSeen();
    let newEmissionCount = 0;

    thread.innerHTML = items.map(it => {
      const cls = ['thread-bubble', `role-${it.role}`];
      let metaLabel = '';
      if (it.role === 'user') {
        metaLabel = 'ты';
      } else if (it.role === 'baddle') {
        metaLabel = '◊ baddle';
      } else {
        const km = EMISSION_KIND_META[it.kind] || {emoji: '·', label: it.kind, hint: ''};
        metaLabel = `${km.emoji} ${km.label}`;
        if (it.ts > lastSeen) { cls.push('is-new'); newEmissionCount++; }
      }
      const age = _formatEmissionAge(it.ts);
      // Per-reply «объясни иначе» — substrate re-explains via the user's own
      // known nodes (tuning fork). Delegated click handler below.
      const analogyBtn = it.role === 'baddle'
        ? `<button class="bubble-analogy" type="button" title="объясни иначе — через то, что я уже знаю" style="float:right;background:none;border:none;cursor:pointer;opacity:0.5;font-size:13px;padding:0 0 0 6px;line-height:1">🎚</button>`
        : '';
      // Card-as-branch-point — reply FROM this card → a branch in the graph.
      // Branchable when the bubble carries a graph node id (baddle turns +
      // graph-node emissions: scout/pump/collapse/idea).
      const branchBtn = (it.id != null && it.role !== 'user')
        ? `<button class="bubble-branch" type="button" data-node-id="${it.id}" title="продолжить отсюда — ответ ветвится от этой карточки" style="float:right;background:none;border:none;cursor:pointer;opacity:0.5;font-size:12px;padding:0 0 0 6px;line-height:1">↳</button>`
        : '';
      // «◊ срезонировало» — the card's resonant neighbourhood as continuation
      // offers (без reply → куда продолжить). Same branchable bubbles.
      const resonanceBtn = (it.id != null && it.role !== 'user')
        ? `<button class="bubble-resonance" type="button" data-node-id="${it.id}" title="что срезонировало — куда продолжить" style="float:right;background:none;border:none;cursor:pointer;opacity:0.5;font-size:12px;padding:0 0 0 6px;line-height:1">◊</button>`
        : '';
      // 🧵 — this card is part of a thread (has continuations or a parent).
      // Click → the thread view (the «отдельный чат» / «↑ к родителю»).
      const _tn = (it.id != null) ? (_childCount[it.id] || 0) : 0;
      const _inThread = (it.id != null) && (_tn > 0 || _hasParent[it.id]);
      const threadBtn = _inThread
        ? `<button class="bubble-thread" type="button" data-node-id="${it.id}" title="открыть тред — ветвь графа" style="float:right;background:none;border:none;cursor:pointer;opacity:0.6;font-size:11px;padding:0 0 0 6px;line-height:1">🧵${_tn > 0 ? _tn : ''}</button>`
        : '';
      // Compact header row (meta + age inline) над text — bubble takes
      // ~2 lines minimum для short messages вместо 3.
      return `<div class="${cls.join(' ')}">
        <span class="bubble-meta">${escapeHtml(metaLabel)}</span><span class="bubble-age">${age}</span>${analogyBtn}${branchBtn}${resonanceBtn}${threadBtn}<span class="bubble-text">${escapeHtml(it.text)}</span>
      </div>`;
    }).join('');

    if (metaEl) {
      metaEl.textContent = `${items.length} в timeline`;
    }
    // Restore visible unread counter (Igor's «раньше был счетчик
    // непрочитанных»). Badge in section header — bright when > 0.
    const badge = document.getElementById('unread-badge');
    if (badge) {
      if (newEmissionCount > 0) {
        badge.textContent = String(newEmissionCount);
        badge.removeAttribute('hidden');
      } else {
        badge.setAttribute('hidden', '');
      }
    }

    if (atBottom) {
      thread.scrollTop = thread.scrollHeight;
    }
  } catch (e) { /* idle */ }
}

const emissionsMarkSeenBtn = document.getElementById('emissions-mark-seen');
if (emissionsMarkSeenBtn) {
  emissionsMarkSeenBtn.addEventListener('click', () => {
    _emissionsMarkSeen(Date.now() / 1000);
    loadChatThread();
  });
}

loadThinkingStream();
loadDrafts();
loadIdeaPool();
loadChatThread();
loadRecallHistory();
loadTools();   // tool chips под input на Assistant tab
loadModes();   // V1-port thinking modes — explicit chips + form (chunk 2)
// Periodically refresh chat-thread (every 30s) — surfaces new turns +
// autonomous emissions without a hard reload. Event-driven refresh hooks
// below catch faster paths.
setInterval(loadChatThread, 30000);
refreshState();
refreshLlmStatus();
refreshSaveStatus();
loadCorticalForAvatar();
startAvatarAnimation();
// Task runner — initial active-task load + 10s safety poll (resyncs server
// elapsed; the 1Hz timer extrapolates between polls).
loadActiveTask();
setInterval(loadActiveTask, 10000);

// Poll save status every 15s — shows «saved Nm ago» drifting up;
// background auto-save thread refreshes it каждые 5 минут.
setInterval(refreshSaveStatus, 15000);

// Poll state every 1s while background tick runs on server.
// Reflects continuous substrate evolution without manual ticks.
setInterval(() => {
  refreshState();
}, 1000);

// Thinking stream — primarily event-driven (SSE events trigger immediate
// refresh). Slow safety poll каждые 8s catches edge cases (initial load,
// missed events, reconnect race).
setInterval(() => {
  loadThinkingStream();
}, 8000);

// Refresh thinking stream on substrate events — appears in UI within tick
// of firing вместо ждать poll cycle.
eventBus.on('wave_event', () => loadThinkingStream());
eventBus.on('intervention', () => loadThinkingStream());
eventBus.on('spontaneous', () => loadThinkingStream());

// Chat-thread refresh on emission-firing events — thread picks up new
// autonomous voice within a tick (без ждать 30s poll). Each handler also
// keeps its own subsystem refresh (loadThinkingStream / loadDrafts) so
// chunk A is purely additive.
eventBus.on('spontaneous', () => loadChatThread());
eventBus.on('biological_antenna', () => loadChatThread());
eventBus.on('think_complete', () => loadChatThread());
eventBus.on('idea_cultivated', () => loadChatThread());

// Substrate-strip live status (Assistant chunk B). Three event sources
// drive «о чём думает» — think_iteration (convergence в процессе),
// think_complete (сошёлся), spontaneous (резонанс). Each updates the
// shared _threadActivity timeline; updateThreadStatus reads the most
// recent активity within its window и emits the line.
eventBus.on('think_iteration', (e) => {
  _threadActivity.lastThinkIteration = Date.now();
  _threadActivity.lastIterCount = (e && (e.iteration ?? e.iter ?? 0)) || 0;
});
eventBus.on('think_complete', () => {
  _threadActivity.lastThinkComplete = Date.now();
});
eventBus.on('spontaneous', (em) => {
  _threadActivity.lastSpontaneous = Date.now();
  _threadActivity.lastSpontaneousText = (em && em.text) ? String(em.text) : '';
});
// Wave-recall — cortical resonator's recall event (coherence-driven,
// distinct mechanism от spontaneous z-score path). Surfaces twice:
//   - strip-meta flash «◊ резонанс: «text»» (5s) — moment-of-recognition
//   - recall-panel collapsed log — durable scrollable history of
//     узнаваний since session start
// Both = recognition events, NOT generated thoughts (which live в chat-
// thread). См. `project_wave_discretized_ui_20260515` option 3.
eventBus.on('wave_event', (e) => {
  if (e && e.event_kind === 'recall' && e.text) {
    _threadActivity.lastWaveRecall = Date.now();
    _threadActivity.lastWaveRecallText = String(e.text);
    _pushRecall(e);
  }
});

// Workspace drafts — substrate stages an observation as a user-approvable
// draft. Event-driven (workspace_draft SSE); slow safety poll catches the
// initial-load race + missed events.
eventBus.on('workspace_draft', () => { loadDrafts(); loadChatThread(); });
setInterval(() => { loadDrafts(); }, 20000);

// Poll cortical activation circle every 400ms when Wave tab visible.
// 64 dots × phase × activation — substrate sculpting visible live.
setInterval(() => {
  if (typeof currentTab === 'string' && currentTab === 'wave') {
    loadCorticalCircle();
  } else {
    // Lightweight avatar-only update for other tabs
    loadCorticalForAvatar();
  }
}, 400);

// ── Typing-rate sensor ─────────────────────────────────────────────────
// Keystrokes feed body[2] phase oscillator via POST /api/sensor/keystroke.
// Buffer events client-side, flush ~500ms — backend stays cheap, no per-
// stroke HTTP. Password inputs excluded (chars carry pattern info).
const _keystrokeBuf = [];
let _keystrokeFlushTimer = null;

function _flushKeystrokes() {
  _keystrokeFlushTimer = null;
  if (_keystrokeBuf.length === 0) return;
  const events = _keystrokeBuf.splice(0);
  fetch('/api/sensor/keystroke', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({events}),
  }).catch(() => {});  // silent — sensor pipeline tolerates loss
}

document.addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.altKey || e.metaKey || e.repeat) return;
  const target = e.target;
  if (target && target.type === 'password') return;
  const k = e.key;
  if (!k || k.length !== 1) return;  // skip Shift/Tab/Arrow/Escape/...
  _keystrokeBuf.push({char: k});
  if (_keystrokeFlushTimer === null) {
    _keystrokeFlushTimer = setTimeout(_flushKeystrokes, 500);
  }
});

// ── Phase-space visualization ──────────────────────────────────────────
// Substrate's chem trajectory (5D) projected к 2D via fixed PCA basis
// derived от named-state semantic peaks. 5 layers Canvas-rendered:
//   1. Gradient streamlines (faint — drift direction sample grid)
//   2. Named-state region overlay (translucent colored blobs at anchors)
//   3. Kernel inhibition wells (red circles at projected kernel centres)
//   4. Trajectory faded tail (last ~200 points, accumulated client-side)
//   5. Current position bright dot

const _PHASE_STATE_COLORS = {
  flow:     '#2ecc71',
  stable:   '#3498db',
  focus:    '#9b59b6',
  explore:  '#1abc9c',
  overload: '#e74c3c',
  apathy:   '#7f8c8d',
  burnout:  '#e67e22',
  insight:  '#f1c40f',
};
const _PHASE_TRAJ_MAX = 200;
// Layer visibility toggles — user controls overload via checkboxes.
// Default: heatmap off (subtle but can clash с regions), everything else on.
const _phaseToggles = {
  heatmap:   false,  // 15×15 region topology grid
  gradient:  true,   // streamline arrows
  regions:   true,   // colored anchor blobs
  kernels:   true,   // inhibition wells
  trajectory: true,  // tail
  current:   true,   // pulsing dot + ring
  zoom:      true,   // adaptive extents — zoom to substrate's trajectory
                     // bounds (default ON: substrate's actual motion
                     // visible. OFF: full chem-space cube extents — semantic
                     // anchors stay at canvas edges, substrate clusters в center)
};
let _phaseData = null;             // last /api/phase_space response
let _phaseTrajectory = [];         // [[x, y, state_name], ...] от state polls
let _phaseRefreshTimer = null;
let _phaseRenderRAF = null;
let _phaseLatestProximities = {};  // {name: 0-1} от latest /api/state
let _phaseLatestCoherence = 0.5;   // body+timewaves coherence — pulse freq
let _phaseLastXY = null;           // previous projected point — velocity calc
let _phaseVelocity = 0;            // EMA of motion magnitude per frame
let _phaseReplayMode = false;      // slider > 0 → show historical window
let _phaseReplayPoints = [];       // [[ts, x, y], ...] от /api/phase_space/history
let _phaseReplayOffsetSec = 0;     // seconds back от now
let _phaseReplayMaxSec = 1800;     // initial fallback; backend reports actual
                                   // capacity via /api/phase_space/history

function _phaseHexAlpha(a) {
  // Clamp [0, 1] → 2-hex-digit alpha component
  const v = Math.round(Math.max(0, Math.min(1, a)) * 255);
  return v.toString(16).padStart(2, '0');
}

async function loadPhase() {
  try {
    const r = await fetch('/api/phase_space');
    _phaseData = await r.json();
    _renderPhaseLegend();
    _wirePhaseReplaySlider();
    _wirePhaseToggles();
    if (_phaseRefreshTimer === null) {
      _phaseRefreshTimer = setInterval(_phaseSlowRefresh, 1000);
    }
    if (_phaseRenderRAF === null) {
      _phaseRenderRAF = requestAnimationFrame(_phaseRenderLoop);
    }
  } catch (e) { console.error('phase load', e); }
}

function _wirePhaseToggles() {
  const root = document.getElementById('phase-toggles');
  if (!root || root._wired) return;
  root._wired = true;
  const labels = {
    heatmap:    'heatmap',
    gradient:   'gradient',
    regions:    'regions',
    kernels:    'wells',
    trajectory: 'trail',
    current:    'now',
    zoom:       'zoom',
  };
  root.innerHTML = '';
  for (const key of Object.keys(_phaseToggles)) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = labels[key];
    btn.dataset.toggle = key;
    btn.style.cssText = 'padding:4px 10px;border-radius:14px;border:1px solid #2a3340;'
      + 'background:transparent;color:#9aa6b8;cursor:pointer;font-size:11px';
    const apply = () => {
      const on = _phaseToggles[key];
      btn.style.background = on ? 'rgba(99,160,245,0.18)' : 'transparent';
      btn.style.color = on ? '#cfe2ff' : '#9aa6b8';
      btn.style.borderColor = on ? '#3a6fb0' : '#2a3340';
    };
    btn.addEventListener('click', () => {
      _phaseToggles[key] = !_phaseToggles[key];
      apply();
    });
    apply();
    root.appendChild(btn);
  }
}

function _wirePhaseReplaySlider() {
  const slider = document.getElementById('phase-replay-slider');
  const label = document.getElementById('phase-replay-label');
  if (!slider || slider._wired) return;  // idempotent
  slider._wired = true;
  slider.addEventListener('input', async () => {
    const v = Number(slider.value);  // 0-100
    // Map slider к exponential scale: 0 = live, 100 = full buffer capacity
    // (capacity reported by backend, not hardcoded here).
    const offsetSec = Math.round(_phaseReplayMaxSec * Math.pow(v / 100, 1.8));
    _phaseReplayOffsetSec = offsetSec;
    _phaseReplayMode = v > 0;
    if (label) {
      if (v === 0) label.textContent = 'live';
      else if (offsetSec < 60) label.textContent = `-${offsetSec}s`;
      else if (offsetSec < 3600) label.textContent = `-${Math.floor(offsetSec / 60)}m ${offsetSec % 60}s`;
      else label.textContent = `-${(offsetSec / 60).toFixed(1)}m`;
    }
    await _phaseFetchReplay();
  });
}

async function _phaseFetchReplay() {
  if (!_phaseReplayMode) return;
  try {
    // Show last 60s window ending at offset
    const r = await fetch(`/api/phase_space/history?seconds=60&end_offset=${_phaseReplayOffsetSec}`);
    const d = await r.json();
    _phaseReplayPoints = d.points || [];
    if (typeof d.capacity_seconds === 'number' && d.capacity_seconds > 0) {
      _phaseReplayMaxSec = d.capacity_seconds;
    }
  } catch (e) { /* transient */ }
}

async function _phaseSlowRefresh() {
  if (currentTab !== 'phase') return;  // pause when tab hidden
  try {
    const r = await fetch('/api/phase_space');
    _phaseData = await r.json();
  } catch (e) { /* transient */ }
  // Replay window also stale если scrubbed — refetch (buffer might've
  // grown с new ticks shifting visible points)
  if (_phaseReplayMode) await _phaseFetchReplay();
}

function _phaseRenderLoop() {
  if (currentTab === 'phase' && _phaseData) {
    _renderPhase();
  }
  _phaseRenderRAF = requestAnimationFrame(_phaseRenderLoop);
}

function _phasePushPoint(s) {
  // Project current chem (5D) → 2D using cached basis. Skip if basis not
  // loaded yet или state missing chem.
  if (!_phaseData || !s || !Array.isArray(s.chem) || s.chem.length < 5) return;
  const basis = _phaseData.basis;
  let x = 0, y = 0;
  for (let i = 0; i < 5; i++) {
    x += s.chem[i] * basis[i][0];
    y += s.chem[i] * basis[i][1];
  }
  const state = s.named_state || _phaseData.current_label || 'explore';
  _phaseTrajectory.push([x, y, state]);
  if (_phaseTrajectory.length > _PHASE_TRAJ_MAX) _phaseTrajectory.shift();
  // Update current marker + label от freshest chem
  _phaseData.current = [x, y];
  _phaseData.current_label = state;
  // Region-glow input: latest proximities (8-way fuzzy distribution)
  _phaseLatestProximities = s.named_state_proximities || {};
  // Coherence drives pulse frequency — substrate's «breathing» tied к
  // body+timewaves rhythm sync (1 = fully locked, 0 = scattered).
  if (typeof s.coherence_R === 'number') _phaseLatestCoherence = s.coherence_R;
  // Velocity EMA — distance frame-over-frame, drives glow ring expansion
  if (_phaseLastXY) {
    const dx = x - _phaseLastXY[0];
    const dy = y - _phaseLastXY[1];
    const d = Math.sqrt(dx * dx + dy * dy);
    _phaseVelocity = _phaseVelocity * 0.7 + d * 0.3;
  }
  _phaseLastXY = [x, y];
}

function _renderPhase() {
  const canvas = document.getElementById('phase-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  // World → screen transform (pad 30px, y-flip).
  // Zoom mode: substrate's typical chem stays around baseline 0.5 → 12%
  // canvas span — looks static в default cube extents. Compute adaptive
  // extents от recent trajectory bounding box (+ а little padding for
  // breathing room) when zoom toggle ON. Anchors may go off-canvas —
  // that's the trade for visible substrate motion.
  let ext = _phaseData.extents;
  if (_phaseToggles.zoom && _phaseTrajectory.length >= 4) {
    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    // Also include current and anchor positions для context (anchors
    // visible как edge markers even at zoom).
    const pool = _phaseTrajectory.slice(-200).map(p => [p[0], p[1]]);
    if (_phaseData.current) pool.push(_phaseData.current);
    for (const [x, y] of pool) {
      if (x < xMin) xMin = x; if (x > xMax) xMax = x;
      if (y < yMin) yMin = y; if (y > yMax) yMax = y;
    }
    // Pad extents 25% each side for breathing room
    const xPad = Math.max(0.05, (xMax - xMin) * 0.25);
    const yPad = Math.max(0.05, (yMax - yMin) * 0.25);
    ext = {
      x: [xMin - xPad, xMax + xPad],
      y: [yMin - yPad, yMax + yPad],
    };
  }
  const pad = 30;
  const xSpan = ext.x[1] - ext.x[0];
  const ySpan = ext.y[1] - ext.y[0];
  const sx = (W - 2 * pad) / xSpan;
  const sy = (H - 2 * pad) / ySpan;
  const tx = (x) => pad + (x - ext.x[0]) * sx;
  const ty = (y) => H - pad - (y - ext.y[0]) * sy;

  // 0. Heatmap layer — region_topology grid colored by argmax named_state.
  // Optional (default off, toggle к see substrate's chem-space «topology»).
  if (_phaseToggles.heatmap && _phaseData.region_topology) {
    const topo = _phaseData.region_topology;
    const n = Math.round(Math.sqrt(topo.length));
    if (n > 1) {
      // Cell size в screen pixels — slightly oversized к avoid gaps
      const cellW = (W - 2 * pad) / (n - 1) + 1;
      const cellH = (H - 2 * pad) / (n - 1) + 1;
      for (const [gx, gy, state] of topo) {
        const color = _PHASE_STATE_COLORS[state] || '#666';
        ctx.fillStyle = color + '22';  // 13% alpha — subtle wash
        ctx.fillRect(tx(gx) - cellW / 2, ty(gy) - cellH / 2, cellW, cellH);
      }
    }
  }

  // 1. Gradient streamlines — faint arrows showing drift direction
  if (_phaseToggles.gradient) {
  ctx.strokeStyle = 'rgba(120, 160, 200, 0.22)';
  ctx.lineWidth = 1;
  const arrowScale = 12;  // pixel arrow length factor
  for (const [x, y, dx, dy] of _phaseData.gradient_field) {
    const x1 = tx(x), y1 = ty(y);
    const mag = Math.sqrt(dx * dx + dy * dy);
    if (mag < 1e-6) continue;
    const norm = arrowScale / mag;
    const x2 = x1 + dx * norm;
    const y2 = y1 - dy * norm;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    // arrowhead
    const ang = Math.atan2(y2 - y1, x2 - x1);
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - 4 * Math.cos(ang - 0.4), y2 - 4 * Math.sin(ang - 0.4));
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - 4 * Math.cos(ang + 0.4), y2 - 4 * Math.sin(ang + 0.4));
    ctx.stroke();
  }
  }  // gradient toggle

  // 2. Named-state region overlay — proximity-modulated blobs.
  // Normalize alpha к top proximity so substrate's strongest mood-fit
  // region GLOWS clearly even при tight overall spread.
  if (_phaseToggles.regions) {
  const proxValues = Object.values(_phaseLatestProximities);
  const topProx = proxValues.length ? Math.max(...proxValues) : 1;
  const currentLabel = _phaseData.current_label || null;
  for (const [name, xy] of Object.entries(_phaseData.anchors)) {
    const x = tx(xy[0]), y = ty(xy[1]);
    const color = _PHASE_STATE_COLORS[name] || '#888';
    const prox = _phaseLatestProximities[name] || 0;
    const norm = topProx > 0 ? prox / topProx : 0;  // ∈ [0, 1]
    const coreAlpha = 0.10 + Math.pow(norm, 1.5) * 0.80;
    const radius = 45 + Math.pow(norm, 1.2) * 35;
    const grad = ctx.createRadialGradient(x, y, 0, x, y, radius);
    grad.addColorStop(0, color + _phaseHexAlpha(coreAlpha));
    grad.addColorStop(1, color + '00');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fill();
    // Current-label highlight — explicit ring outline so the labeled
    // state is unambiguous даже когда proximity glow distributes evenly
    // (smoothed named_state argmax may differ от brightest visual blob).
    if (name === currentLabel) {
      ctx.strokeStyle = color + 'dd';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(x, y, radius * 0.85, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // Label brightness tracks normalized proximity too
    const labelAlpha = 0.45 + norm * 0.55;
    ctx.fillStyle = color + _phaseHexAlpha(labelAlpha);
    ctx.font = name === currentLabel
      ? 'bold 12px ui-monospace, monospace'
      : '11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(name, x, y + 4);
  }
  }  // regions toggle

  // 3. Kernel inhibition wells — per-axis projected centres
  if (_phaseToggles.kernels) {
  for (const k of _phaseData.kernels) {
    const projected = k.projected_centres;
    const weights = k.weights;
    for (let i = 0; i < projected.length; i++) {
      const [cx, cy] = projected[i];
      const w = weights[i] || 0;
      const x = tx(cx), y = ty(cy);
      const radius = 6 + w * 14;
      ctx.fillStyle = `rgba(231, 76, 60, ${Math.min(0.6, w * 0.6 + 0.1)})`;
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  }  // kernels toggle

  // 4. Trajectory tail — live mode = client deque с per-segment state
  // colors; replay mode = historical points from backend buffer (no state
  // info, render as white fade). Line width scales с recent velocity.
  if (_phaseToggles.trajectory) {
  if (_phaseReplayMode && _phaseReplayPoints.length >= 2) {
    ctx.lineWidth = 1.5;
    ctx.lineCap = 'round';
    const n = _phaseReplayPoints.length;
    for (let i = 1; i < n; i++) {
      const x0 = _phaseReplayPoints[i - 1][1];
      const y0 = _phaseReplayPoints[i - 1][2];
      const x1 = _phaseReplayPoints[i][1];
      const y1 = _phaseReplayPoints[i][2];
      const alpha = (i / n) * 0.85 + 0.05;
      // Replay tail — golden tint к distinguish от live
      ctx.strokeStyle = '#ffd166' + _phaseHexAlpha(alpha);
      ctx.beginPath();
      ctx.moveTo(tx(x0), ty(y0));
      ctx.lineTo(tx(x1), ty(y1));
      ctx.stroke();
    }
  } else if (!_phaseReplayMode && _phaseTrajectory.length >= 2) {
    ctx.lineWidth = 1.5 + Math.min(_phaseVelocity * 40, 3);
    ctx.lineCap = 'round';
    const n = _phaseTrajectory.length;
    for (let i = 1; i < n; i++) {
      const [x0, y0, s0] = _phaseTrajectory[i - 1];
      const [x1, y1] = _phaseTrajectory[i];
      const alpha = (i / n) * 0.75 + 0.05;
      const color = _PHASE_STATE_COLORS[s0] || '#ffffff';
      ctx.strokeStyle = color + _phaseHexAlpha(alpha);
      ctx.beginPath();
      ctx.moveTo(tx(x0), ty(y0));
      ctx.lineTo(tx(x1), ty(y1));
      ctx.stroke();
    }
  }
  }  // trajectory toggle

  // 5. Current substrate position — pulsing dot + velocity-driven glow ring.
  // Replay mode → dot pinned к end of historical window (where substrate
  // was at that point in past); live mode → freshest projected chem.
  if (_phaseToggles.current) {
  let cur = _phaseData.current;
  if (_phaseReplayMode && _phaseReplayPoints.length > 0) {
    const last = _phaseReplayPoints[_phaseReplayPoints.length - 1];
    cur = [last[1], last[2]];
  }
  if (cur) {
    const [cx, cy] = cur;
    const x = tx(cx), y = ty(cy);
    // Pulse — sine oscillation, frequency tied к coherence (substrate's
    // body+timewave rhythm sync). Locked rhythm → faster, calmer breath;
    // scattered → slower, deeper sweep.
    const tSec = (typeof performance !== 'undefined') ? performance.now() / 1000 : Date.now() / 1000;
    const pulseFreq = 1.2 + _phaseLatestCoherence * 1.5;  // 1.2-2.7 Hz
    const pulse = 1 + 0.25 * Math.sin(tSec * 2 * Math.PI * pulseFreq * 0.3);
    const baseR = 5;
    ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
    ctx.beginPath();
    ctx.arc(x, y, baseR * pulse, 0, 2 * Math.PI);
    ctx.fill();
    // Velocity glow ring — live mode only (no real velocity для replay)
    if (!_phaseReplayMode) {
      const glowR = 10 + Math.min(_phaseVelocity * 300, 25);
      const glowAlpha = 0.25 + Math.min(_phaseVelocity * 15, 0.45);
      ctx.strokeStyle = `rgba(255, 255, 255, ${glowAlpha})`;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(x, y, glowR, 0, 2 * Math.PI);
      ctx.stroke();
    }
    // Label — live state name, or time-back marker в replay
    const labelText = _phaseReplayMode
      ? ` -${_phaseReplayOffsetSec}s`
      : (_phaseData.current_label ? ' ' + _phaseData.current_label : '');
    if (labelText) {
      ctx.fillStyle = _phaseReplayMode ? '#ffd166' : '#fff';
      ctx.font = '12px ui-monospace, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(labelText, x + 12, y + 4);
    }
  }
  }  // current toggle
}

function _renderPhaseLegend() {
  const el = document.getElementById('phase-legend');
  if (!el || !_phaseData) return;
  const labels = Object.keys(_phaseData.anchors).map(name => {
    const color = _PHASE_STATE_COLORS[name] || '#888';
    return `<span style="display:inline-flex;align-items:center;gap:6px;margin-right:12px;font-size:11px">` +
           `<span style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${color}"></span>` +
           `${name}</span>`;
  });
  el.innerHTML = labels.join('') +
    '<div class="muted" style="margin-top:8px;font-size:11px">' +
    'projection basis fixed от named-state semantic peaks · trajectory accumulates client-side от /api/state' +
    '</div>';
}

// ── Polar H10 — connect / disconnect + live status (Settings · «Тело»).
// Real HR/HRV → the same sensor stream the simulator feeds → Path A (body breath/
// hr phase) + Path B (chem). Connect runs server-side (bleak); we poll status.
// `_polarStatus` is read by the Wave-tab bio readout (твой пульс · когерентность).
let _polarStatus = { connected: false };
(function initPolar() {
  const connectBtn = document.getElementById('polar-connect');
  const disconnectBtn = document.getElementById('polar-disconnect');
  const statusEl = document.getElementById('polar-status');
  if (!connectBtn || !disconnectBtn || !statusEl) return;

  async function refreshStatus() {
    try {
      const r = await fetch('/api/sensor/polar/status');
      const s = await r.json();
      _polarStatus = s;
      const on = !!s.connected;
      disconnectBtn.toggleAttribute('hidden', !on);
      connectBtn.toggleAttribute('hidden', on);
      if (on) {
        const bits = ['подключён'];
        if (s.battery != null) bits.push(`батарея ${s.battery}%`);
        if (s.hr != null) bits.push(`${Math.round(s.hr)} уд/мин`);
        if (s.coherence != null) bits.push(`когерентность ${(+s.coherence).toFixed(2)}`);
        statusEl.textContent = bits.join(' · ');
        statusEl.style.color = '#34d399';
      } else {
        statusEl.textContent = connectBtn._connecting ? 'подключение… (скан до 10с)' : 'не подключён';
        statusEl.style.color = '';
      }
    } catch (e) { /* server offline — leave as is */ }
  }

  connectBtn.addEventListener('click', async () => {
    connectBtn._connecting = true;
    statusEl.textContent = 'подключение… (скан до 10с)';
    try { await fetch('/api/sensor/polar/connect', { method: 'POST' }); } catch (e) {}
    setTimeout(() => { connectBtn._connecting = false; refreshStatus(); }, 11000);
  });
  disconnectBtn.addEventListener('click', async () => {
    try { await fetch('/api/sensor/polar/disconnect', { method: 'POST' }); } catch (e) {}
    setTimeout(refreshStatus, 600);
  });

  refreshStatus();
  setInterval(refreshStatus, 4000);
})();

// ── Breath pacer toggle («Дышать вместе») — coherence breathing OUT. The avatar
// breathes at ~6/min (drawAvatar reads _breathPacer) and locks enlarged so the
// ring is a clear cue you breathe with; with Polar on, the Wave-tab readout shows
// HRV-coherence rising as you sync. Click again to exit.
(function initBreathPacer() {
  const btn = document.getElementById('breath-pacer-btn');
  const avatar = document.getElementById('substrate-avatar');
  if (!btn || !avatar) return;
  btn.addEventListener('click', () => {
    _breathPacer = !_breathPacer;
    avatar.classList.toggle('paced', _breathPacer);
    btn.classList.toggle('is-active', _breathPacer);
    btn.textContent = _breathPacer ? '● дышим вместе' : 'Дышать вместе';
  });
})();
