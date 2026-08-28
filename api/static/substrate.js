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
  const valence0 = (s.aux && typeof s.aux[0] === 'number') ? s.aux[0] : 0;
  if (svg) {
    _drawResonatorCone(svg, {
      aperture,
      length: 0.45 + (typeof s.coherence_R === 'number' ? s.coherence_R : 0.5) * 0.5,
      valence: valence0,                 // aux[0] IS valence ∈ [-1,1] (no remap)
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

// ── Russell circumplex — real-time emotion (valence × arousal) ──────
// Live dot in the 2D affect space the substrate already models: valence (aux[0],
// horizontal) × arousal (NE/chem[2], vertical). Coloured by named_state, with a
// fading trail = the «motion of feeling». Charged reading/chat visibly moves it
// (fire → aroused-negative, joy → aroused-positive) — the «прожитое» payoff.
let _russellTrail = [];
// Draw the valence×arousal dot + fading trail into ONE container `g`, using its
// own `trail` buffer. Single render path / single formula — both the Wave panel
// (#russell-dynamic, 1/s from the poll) and the beetle hero (#russell-dynamic-hero,
// ~10/s from the smoothed avatarAnim) call this. No second source of truth
// (prod-integration landmine #1). Returns the derived {vx, a01, color} for
// labelling, or null when the container is absent.
function drawRussellInto(g, aux0, ne, named, trail) {
  if (!g) return null;
  const v0 = (typeof aux0 === 'number') ? aux0 : 0;
  const ne0 = (typeof ne === 'number') ? ne : 0.5;
  const vx = Math.max(-1, Math.min(1, v0));                  // valence −1..1 (aux[0] already)
  const a01 = Math.max(0, Math.min(1, (ne0 - 0.05) / 1.40)); // arousal 0..1 (chem clip)
  const ay = Math.max(-1, Math.min(1, a01 * 2 - 1));         // arousal −1..1
  const R = 80, cx = 100, cy = 100;
  let px = vx, py = ay;
  const m = Math.hypot(px, py);                              // clamp inside the circle
  if (m > 0.96) { px = px / m * 0.96; py = py / m * 0.96; }
  const x = cx + px * R, y = cy - py * R;                    // arousal points up
  const color = STATE_COLORS[named] || '#3b82f6';
  trail.push([x, y]);
  if (trail.length > 14) trail.shift();
  while (g.firstChild) g.removeChild(g.firstChild);
  trail.forEach(([tx, ty], i) => {
    const op = (i + 1) / trail.length;
    g.appendChild(_coneEl('circle', {
      cx: tx.toFixed(1), cy: ty.toFixed(1), r: (1.4 + op * 1.8).toFixed(1),
      fill: color, opacity: (op * 0.45).toFixed(2),
    }));
  });
  g.appendChild(_coneEl('circle', { cx: x.toFixed(1), cy: y.toFixed(1), r: '13', fill: color, opacity: '0.18' }));
  g.appendChild(_coneEl('circle', { cx: x.toFixed(1), cy: y.toFixed(1), r: '5.5', fill: color, stroke: '#fafafa', 'stroke-width': '1' }));
  return { vx, a01, color };
}

function renderRussell(s) {
  const r = drawRussellInto(
    document.getElementById('russell-dynamic'),
    (s.aux && s.aux[0]), (s.chem && s.chem[2]), s.named_state, _russellTrail,
  );
  if (!r) return;
  const label = document.getElementById('russell-label');
  if (label) {
    const ay = r.a01 * 2 - 1;
    const vn = r.vx > 0.15 ? 'приятно' : r.vx < -0.15 ? 'неприятно' : 'нейтрально';
    const an = ay > 0.15 ? 'возбуждён' : ay < -0.15 ? 'спокоен' : 'ровно';
    const nm = NAMED_STATE_RU[s.named_state] || s.named_state || '—';
    const aux0 = (s.aux && typeof s.aux[0] === 'number') ? s.aux[0] : 0;
    label.textContent = `${nm} · ${vn}, ${an}  (v ${aux0.toFixed(2)} · a ${r.a01.toFixed(2)})`;
  }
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

// Substrate state — 8 named_state fuzzy memberships (proximities) as
// horizontal bars. Replaces the 6-axis personality radar — each radar axis
// was another projection of the same chem state; the proximity vector IS
// substrate's «mix», directly. Igor 2026-05-27: «самое полезное это named
// state». Sugeno-style fuzzy membership per anchor; argmax = named_state
// label (header). Reads `s.named_state_proximities` (sum to 1).
const NAMED_STATE_DECOR = [
  { key: 'flow',     label: 'flow',     tip: 'DA·NE high, 5HT·GABA low — sustained engagement' },
  { key: 'focus',    label: 'focus',    tip: 'moderate-high activation, narrowed attention' },
  { key: 'stable',   label: 'stable',   tip: 'baseline, no strong direction' },
  { key: 'explore',  label: 'explore',  tip: 'high plasticity, low hyst, learning mode' },
  { key: 'insight',  label: 'insight',  tip: 'pump/scout consolidation moment' },
  { key: 'overload', label: 'overload', tip: 'too much activation, capacity exceeded' },
  { key: 'apathy',   label: 'apathy',   tip: 'low activation, low arousal' },
  { key: 'burnout',  label: 'burnout',  tip: 'depleted DA, high 5HT/GABA' },
];

function renderSubstrateProximities(s) {
  const root = document.getElementById('personality-scales');
  if (!root) return;
  const prox = s.named_state_proximities || {};
  const dominant = s.named_state || '';
  root.innerHTML = NAMED_STATE_DECOR.map((a) => {
    const v = typeof prox[a.key] === 'number' ? prox[a.key] : 0;
    const pct = Math.max(0, Math.min(100, v * 100));
    const isDominant = a.key === dominant;
    return `
      <div class="prox-row ${isDominant ? 'dominant' : ''}" title="${escapeHtml(a.tip)}">
        <span class="prox-label">${a.label}</span>
        <div class="prox-bar"><div class="prox-fill" style="width:${pct.toFixed(1)}%"></div></div>
        <span class="prox-value">${(v * 100).toFixed(0)}%</span>
      </div>`;
  }).join('');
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

// ── Sky theme by the substrate's decoded time-of-day (circadian timewave) ──
// dawn warm-gold · day bright-cool · dusk amber · night indigo. Drives the body
// background glow, the celestial body's tint (moon↔sun) and its slow drift across
// the hero. Hung on s.clock (decoded from the 3 timewaves), Igor's «временная волна».
const _SKY = {
  dawn:  { glow: 'rgba(251,191,36,0.10)',  core: '#3a3320', edge: '#14110a', drop: 'rgba(251,191,36,0.42)' },
  day:   { glow: 'rgba(125,211,252,0.07)', core: '#4a4632', edge: '#1a1810', drop: 'rgba(251,191,36,0.55)' },
  dusk:  { glow: 'rgba(251,146,60,0.12)',  core: '#3a2a2e', edge: '#140e12', drop: 'rgba(251,146,60,0.46)' },
  night: { glow: 'rgba(99,102,241,0.10)',  core: '#23233a', edge: '#07070f', drop: 'rgba(129,140,248,0.40)' },
};
function _skyPeriod(h) { if (h >= 6 && h < 11) return 'dawn'; if (h >= 11 && h < 17) return 'day'; if (h >= 17 && h < 21) return 'dusk'; return 'night'; }
function applySky(clock) {
  const cs = (clock && clock.clock_str) ? clock.clock_str : '12:00';
  const parts = cs.split(':');
  const hourF = (parseInt(parts[0], 10) || 12) + (parseInt(parts[1], 10) || 0) / 60;
  const sk = _SKY[_skyPeriod(hourF)];
  document.body.style.setProperty('--sky-glow', sk.glow);
  const emo = document.querySelector('.beetle-emo');
  if (emo && !emo.matches(':hover')) {
    emo.style.filter = `drop-shadow(0 0 15px ${sk.drop})`;
    emo.style.left = (4 + (hourF / 24) * 88).toFixed(1) + '%';   // full-width drift (4–92%, passes UNDER the text)
  }
  const g = document.getElementById('moonGrad');
  if (g) { const st = g.querySelectorAll('stop'); if (st[0]) st[0].setAttribute('stop-color', sk.core); if (st[2]) st[2].setAttribute('stop-color', sk.edge); }
}

// Подсветка живого named_state на луне — ТОТ ЖЕ источник, что метрики
// (s.named_state): активный якорь горит цветом состояния и виден без hover,
// остальные — статичная разметка. Закрывает «по наведению показывает не то»:
// имя состояния читается с луны напрямую, а не угадывается по соседству точки.
function _highlightMoonState(s) {
  const g = document.querySelector('.beetle-emo .emo-anchors');
  if (!g) return;
  const cur = s.named_state || '';
  g.querySelectorAll('text').forEach(t => {
    const on = t.getAttribute('data-s') === cur;
    t.classList.toggle('active', on);
    t.style.fill = on ? (STATE_COLORS[cur] || '#c7c7cf') : '';
  });
}

function renderState(s) {
  // Хвост 5D→2D — клиентская проекция chem из обычного поллинга (no-op,
  // пока basis не загружен открытием вкладки «Зеркало»/Метрики).
  try { _phasePushPoint(s); } catch (e) { /* trajectory non-critical */ }
  try { applySky(s.clock); } catch (e) { /* sky non-critical */ }
  try { _highlightMoonState(s); } catch (e) { /* moon label non-critical */ }

  // Substrate's «sense of time» — decoded от 3 timewaves (v1 parity).
  // named_state + balance — moved к substrate-strip ниже, header label
  // shows только clock + tick (no duplication).
  const clk = s.clock ? `${s.clock.clock_str} ${s.clock.day_str} · ` : '';
  // Felt-duration beside the objective clock — the substrate's subjective time
  // (pacemaker-accumulator on episodic marks). Shown only when the recent stretch
  // felt notably dilated/compressed; «ровно» stays silent (no clutter).
  const ft = s.felt_time;
  const felt = (ft && ft.label && ft.label !== 'ровно')
    ? `${ft.label} ×${ft.ratio} · ` : '';
  // Visible: clock (+ felt-time when dilated). Tick number → hover title (Igor:
  // «убрать число тиков, по наведению на время»).
  const _sl = document.getElementById('state-label');
  _sl.textContent = `${clk}${felt}`.replace(/\s*·\s*$/, '') || '—';
  _sl.title = `tick ${s.tick}`;

  updateAvatarTargets(s);
  updateThreadStatus(s);
  _syncLegendColors();
  renderGoalsCapacityStrip(s);
  renderInfluence(s);
  renderWaveQuality(s);
  renderSpectrum(s);
  renderFragility(s);
  renderMaturation(s);
  renderIdentity(s);
  renderInputSurprise(s);
  renderFocus(s);
  renderInnerVoice(s);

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
    `graph: ${s.graph_nodes} · phase mem: ${s.phase_memory} ${hrvFlag}`;

  const hrvBtn = document.getElementById('hrv-sim-btn');
  if (hrvBtn) {
    hrvBtn.textContent = s.hrv_sim_enabled ? '■ HRV sim' : '▶ HRV sim';
    hrvBtn.classList.toggle('active', s.hrv_sim_enabled);
  }

  renderCone(s);
  renderRussell(s);
  // Live wave graphs that were only drawn on tab-open (Igor: «графики волн не
  // двигаются») — phase-coherence + the resonator-quality cone now redraw each poll.
  try { if (typeof renderPhaseCoherence === 'function') renderPhaseCoherence(s); } catch (e) {}
  try {
    const _apCone = document.getElementById('aperture-cone');
    if (_apCone) {
      const _ap = (typeof s.aperture_radians === 'number') ? s.aperture_radians : Math.PI / 4;
      const _ph = (typeof s.pattern_health === 'number') ? s.pattern_health : 1;
      // ⊙ острота ОТНОСИТЕЛЬНО своей (08-11); абсолютный q_factor остаётся в метрике
      const _q = (typeof s.q_cone === 'number') ? s.q_cone
               : ((typeof s.q_factor === 'number') ? s.q_factor : 0);
      _drawResonatorCone(_apCone, {
        aperture: Math.max(0, Math.min(1, _ap / (Math.PI / 2))),
        length: 0.45 + _ph * 0.5, valence: 0, state: s.named_state,
        gamma: Math.max(0.4, Math.min(2, 0.5 + _q * 1.5)),
      });
      const _t = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };
      _t('metric-q-factor', _q.toFixed(3));
      _t('metric-aperture', `${(_ap * 180 / Math.PI).toFixed(0)}°`);
      _t('metric-pattern-health', `${Math.round(_ph * 100)}%`);
    }
  } catch (e) {}
  renderNeurochemRadar(s);
  renderSubstrateProximities(s);

  const chem = document.getElementById('chem-bars');
  if (chem) chem.innerHTML = CHEM_NAMES.map((n, i) => renderBar(n, s.chem[i], s.posteriors[n], '')).join('');

  const aux = document.getElementById('aux-bars');
  if (aux) aux.innerHTML = AUX_NAMES.map((n, i) => renderBar(n, s.aux[i], s.posteriors[n], 'aux')).join('');

  // Surfaced living signals (were computed but hidden): world-model size + identity signature.
  const _beliefs = document.getElementById('substrate-beliefs');
  if (_beliefs) _beliefs.textContent = (s.belief_core && typeof s.belief_core.nodes === 'number')
    ? s.belief_core.nodes : '—';
  const _selfSig = document.getElementById('substrate-self-sig');
  if (_selfSig) _selfSig.textContent = Array.isArray(s.self_signature)
    ? s.self_signature.map(v => v.toFixed(2)).join('  ·  ') : '—';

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

