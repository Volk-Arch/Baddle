async function loadMetrics() {
  try {
    const [mR, trajR, stateR] = await Promise.all([
      fetch('/api/metrics'),
      fetch('/api/trajectory?limit=200'),
      fetch('/api/state'),
    ]);
    const m = await mR.json();
    const traj = (await trajR.json()).trajectory || [];
    const state = await stateR.json();
    renderMetrics(m, traj);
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

  // Prediction-loop panel — 3 RPE sources → NE → hub-волна
  renderPredictionLoop(s.prediction_loop);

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

}

let _lastTriggerTs = null;
function renderPredictionLoop(pl) {
  if (!pl) return;
  const _txt = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
  _txt('pl-hub-amp', (pl.hub_amplitude ?? 0).toFixed(3));
  _txt('pl-hub-state', pl.hub_active ? 'active — hub-волна давит' : 'silent');
  // Last trigger card — pulse animation when a NEW trigger fires.
  const t = pl.last_trigger;
  if (t) {
    const sourceLabel = {
      dialog: 'dialog — не угадал ответ user',
      task: 'task — outcome ≠ expected',
    }[t.source] || t.source;
    _txt('pl-trigger-source', sourceLabel);
    _txt('pl-trigger-meta', `magnitude ${(t.magnitude || 0).toFixed(4)} · NE → ${(t.ne_after || 0).toFixed(3)}${t.ts !== null ? ` · @ ${t.ts.toFixed(1)}s` : ''}`);
    // Pulse animation only on new trigger event (ts changed since last render).
    if (t.ts !== null && t.ts !== _lastTriggerTs) {
      const panel = document.getElementById('prediction-loop-panel');
      if (panel) {
        panel.classList.add('is-hub-firing');
        setTimeout(() => panel.classList.remove('is-hub-firing'), 2400);
      }
      _lastTriggerTs = t.ts;
    }
  } else {
    _txt('pl-trigger-source', '—');
    _txt('pl-trigger-meta', 'пока никто не предсказывал мимо');
  }
}

function renderMetrics(m, traj) {
  // Sync error tiles
  const se = m.sync_error || {};
  const elF = document.getElementById('sync-F');
  const elBal = document.getElementById('sync-balance');
  const elTick = document.getElementById('metrics-tick');
  if (elF) elF.textContent = typeof se.F === 'number' ? se.F.toFixed(3) : '—';
  if (elBal) elBal.textContent = typeof se.balance === 'number' ? se.balance.toFixed(3) : '—';
  if (elTick) elTick.textContent = m.tick_count;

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

  // Goal stats
  renderStatTiles('goal-stats-content', formatGoalStats(m.goals || {}));

  // Interventions
  const intv = m.interventions_by_kind || {};
  const rows = [
    ...Object.entries(intv).map(([k, v]) => [`intervention: ${k}`, v]),
    ['graph nodes (live)', m.graph_size],
  ];
  renderStatTiles('intv-stats-content', rows);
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

// Выученные chem-couplings — surface emergent от substrate's actual matrix,
// не curated 4-pair list. `coupling_top_shifts` от backend returns top-5
// most-Hebbian-shifted pairs from biology_init baseline. Substrate's
// «выученные связи» = whichever pairs Hebbian actually moved.
// Axis name → Russian label for display.
const _AXIS_RU = {
  gain:        'дофамин',
  hyst:        'серотонин',
  aperture:    'норадреналин',
  plasticity:  'ацетилхолин',
  damping:     'ГАМК',
  valence:     'настроение',
  agency:      'агентность',
  burnout:     'выгорание',
  // body phase slots (cos channels 0-2, sin channels 3-5)
  body0:       'дыхание',
  body1:       'пульс',
  body2:       'печатание',
  body3:       'дыхание~',  // sin counterpart
  body4:       'пульс~',
  body5:       'печатание~',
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

  // Emergent surface — top-5 actually-shifted couplings from substrate's
  // matrix. Pair labels parsed «axis→axis» format. Direction from current
  // value sign (amp/sup). Delta shows Hebbian learning magnitude.
  const shifts = s.coupling_top_shifts || [];
  const cplRows = shifts.map(item => {
    const [aRaw, bRaw] = String(item.pair || '').split('→');
    const a = _AXIS_RU[aRaw] || aRaw || '?';
    const b = _AXIS_RU[bRaw] || bRaw || '?';
    const v = +item.value;
    const d = +item.delta;
    const amp = v >= 0;
    const learnedStr = Math.abs(d) >= 0.001
      ? ` <span class="muted">· выучено ${d >= 0 ? '+' : ''}${d.toFixed(3)}</span>` : '';
    return `<div class="infl-cpl infl-cpl-${amp ? 'amp' : 'sup'}">` +
      `<span class="infl-cpl-pair">${escapeHtml(a)} ${amp ? '→' : '⊣'} ${escapeHtml(b)}</span>` +
      `<span class="infl-cpl-val">${v >= 0 ? '+' : ''}${v.toFixed(2)} ${amp ? 'усиливает' : 'тормозит'}</span>${learnedStr}</div>`;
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
  const cohSc = s.spectral_coherence || {};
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
      <div class="metric-tile"><div class="metric-label">Coherence ритм</div>
        <div class="metric-value">${typeof cohSc.peak === 'number' && cohSc.peak > 0 ? cohSc.peak.toFixed(2) + ' Гц' : '—'}</div>
        <div class="metric-sub muted">эмерджентный ритм обработки (≈гамма)</div></div>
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
  // CSS-px координаты: рисуем в CSS-пикселях (DPR-трансформ в _drawSpectrum),
  // так что и мышь меряем в них же — раньше скейл clientX→canvas.width
  // рассинхронился бы с DPR-бэкстором.
  const evX = e => {
    const r = canvas.getBoundingClientRect();
    return e.clientX - r.left;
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
  // Канвас под РЕАЛЬНЫЙ размер панели × DPR (Igor: «надписей не видно»):
  // раньше внутренние 900×170 ужимались CSS'ом до ширины панели — 9px-шрифт
  // превращался в ~5-6px мыла. Теперь рисуем в CSS-пикселях на чётком
  // бэксторе; высота 260 — подписям и пикам есть где дышать.
  const rect = canvas.getBoundingClientRect();
  const DPR = window.devicePixelRatio || 1;
  const W = Math.max(320, rect.width || 560), H = 260;
  if (canvas.width !== Math.round(W * DPR) || canvas.height !== Math.round(H * DPR)) {
    canvas.width = Math.round(W * DPR);
    canvas.height = Math.round(H * DPR);
    canvas.style.height = H + 'px';
  }
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const padL = 8, padR = 8, padT = 18, padB = 26;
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
  ctx.fillStyle = '#71717a'; ctx.font = '12px ui-monospace, monospace'; ctx.textAlign = 'center';
  const fmt = t => t < 0.001 ? t.toExponential(0) : (t < 1 ? String(t) : String(t));
  let nTicks = 0;
  for (const t of [1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 1, 2.5]) {
    if (!inView(t)) continue;
    const x = xAt(t); nTicks++;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + plotH); ctx.stroke();
    ctx.fillText(fmt(t), x, H - 9);
  }
  if (_specSel && nTicks < 3) {  // narrow window — label the edges
    ctx.fillText(vlo.toPrecision(2), xAt(vlo) + 16, H - 9);
    ctx.fillText(vhi.toPrecision(2), xAt(vhi) - 16, H - 9);
  }
  ctx.fillStyle = '#8b8b93'; ctx.textAlign = 'right';
  ctx.fillText('Гц', W - padR, H - 9);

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
    const x = xAt(f), right = x > W - 96;
    ctx.fillStyle = color; ctx.font = '11.5px ui-monospace, monospace';
    ctx.textAlign = right ? 'right' : 'left';
    const txt = showFreq ? `${text} ${f.toFixed(2)}` : text;
    ctx.fillText(txt, right ? x - 4 : x + 4, y);
  };
  const bpk = (sp.baddle || {}).peaks || {};
  const hpk = (sp.human || {}).peaks || {};
  const TW = '#5eead4', MOOD = '#f472b6';
  peakLine(bpk.infradian, TW); peakLabel(bpk.infradian, TW, 'недельный', padT + 13, false);
  peakLine(bpk.circadian, TW); peakLabel(bpk.circadian, TW, 'суточный', padT + 29, false);
  peakLine(bpk.ultradian, TW); peakLabel(bpk.ultradian, TW, '90-мин', padT + 13, false);
  peakLine(bpk.mood, MOOD); peakLabel(bpk.mood, MOOD, 'настроение', padT + 29, false);
  peakLine(bpk.thinking, '#a78bfa'); peakLabel(bpk.thinking, '#a78bfa', 'мышление', padT + 13);
  peakLine(bpk.breath, '#22d3ee'); peakLabel(bpk.breath, '#22d3ee', 'дых', padT + 45);
  peakLine(bpk.heart, '#22d3ee'); peakLabel(bpk.heart, '#22d3ee', 'сердце', padT + 61);
  if (humanSig) {
    peakLine(hpk.breath, '#f59e0b'); peakLabel(hpk.breath, '#f59e0b', 'ты·дых', padT + plotH - 20);
    peakLine(hpk.heart, '#f59e0b'); peakLabel(hpk.heart, '#f59e0b', 'ты·сердце', padT + plotH - 5);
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
  ctx.fillStyle = '#52525b'; ctx.font = '11px ui-monospace, monospace'; ctx.textAlign = 'left';
  ctx.fillText(_specSel ? '2× клик — весь спектр · тащи — сдвиг' : 'выдели мышью — зум', padL + 2, 13);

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
    el.textContent = 'тема складывается · вовлечённость ▲';
    el.style.color = '#34d399';
  } else if (t.effect === 'openness') {
    el.textContent = 'новое · открытость ▲';
    el.style.color = '#60a5fa';
  } else {
    el.hidden = true; el.textContent = ''; return;
  }
  el.hidden = false;
}

// Focus + thinking-form — the object of attention now (drive winner / interlocutor) and
// a SIGNIFICANT thinking-form (по кругу / расфокус), made visible on the band, not only
// the heart-popover. Quiet on a diffuse focus + neutral form.
function renderFocus(s) {
  const el = document.getElementById('focus-chip');
  if (!el) return;
  const c = s && s.consciousness;
  const att = c && c.attention;
  const form = c && c.form;
  const sigForm = (form === 'по кругу' || form === 'расфокус') ? form : null;
  const parts = [];
  if (att) parts.push('внимание: ' + att);
  if (sigForm) parts.push(sigForm);
  // Sensory relay — what the input gate is doing now. Shown only when it's actively DIMMING
  // (drowsing in the circadian night, or the eye riding its own predictable flow while driving /
  // on a static scene) — «на чём внимание» at the INPUT, beside the concept-level focus above.
  const r = s && s.relay;
  if (r) {
    if (r.wake < 0.5) parts.push('сенсорика дремлет');
    else if (r.visual <= 0.6) parts.push('глаз на потоке');
  }
  if (!parts.length) { el.hidden = true; el.textContent = ''; return; }
  el.textContent = parts.join(' · ');
  el.style.color = sigForm ? '#f59e0b' : '#a78bfa';   // amber when the form is off, violet otherwise
  el.hidden = false;
}

// Inner voice — the substrate's stream of self-talk про current_focus (one object, not
// everything at once). Italic line under the hero; quiet in dialogue / on a cold substrate.
function renderInnerVoice(s) {
  const el = document.getElementById('inner-voice');
  if (!el) return;
  const iv = s && s.inner_voice;
  const ft = document.getElementById('iv-focus');
  const tx = document.getElementById('iv-text');
  // ХОД МЫСЛЕЙ (Igor 2026-07-17) — the trail of recently settled thoughts («придумал» ИТОГ), newest last.
  const stream = document.getElementById('iv-stream');
  const thoughts = (s && s.cortical && s.cortical.thoughts) || [];
  if (stream) {
    stream.innerHTML = thoughts.slice(-4).map(t => {
      const c = (t.itog || []).slice(0, 3).map(x => String(x).slice(0, 34)).join(' · ');
      return c ? `<div class="iv-thought">→ придумал: ${c}</div>` : '';
    }).filter(Boolean).join('');
  }
  const hasStream = !!(stream && thoughts.length);
  if (!iv || !iv.text) {                                    // no current voice — but show the trail if any
    if (hasStream) { el.style.opacity = '1'; if (tx) tx.textContent = ''; if (ft) ft.textContent = '‹ ход мыслей ›'; return; }
    el.style.opacity = '0'; return;                          // fade out, keep the space
  }
  if (ft) ft.textContent = iv.focus ? '‹ ' + iv.focus + ' ›' : '‹ внутри ›';
  if (tx) tx.textContent = iv.text;
  el.style.opacity = '1';
  if (window.audioCh) window.audioCh.speakInner(iv.text);   // voice it if the inner channel is on
}

// Identity recognition — «whose hand is this?» (stylometry + typing cadence).
// Shows only when the hand reads as unfamiliar (a different person typing).
function renderIdentity(s) {
  const el = document.getElementById('identity-chip');
  if (!el) return;
  const id = s && s.identity;
  if (!id) { el.hidden = true; el.textContent = ''; return; }
  if (id.switched) {                          // recognised a DIFFERENT known hand
    el.textContent = 'узнаю — это снова знакомая рука';
    el.style.color = '#34d399';
    el.hidden = false;
    return;
  }
  if (id.familiar === false) {                 // far from every known hand
    const pct = Math.round((id.unfamiliarity || 0) * 100);
    el.textContent = `не узнаю почерк (${pct}%) · это точно ты?`;
    el.style.color = '#f59e0b';
    el.hidden = false;
    return;
  }
  el.hidden = true; el.textContent = '';       // it's you — quiet
}

// State-conditional surprise — your committed message landed under the substrate's
// PRECISION (Q): it predicts the next input from a sharp «current thread» + a broad
// «weather», weighted by how focused it is. The verdict is SERVER-derived from the
// substrate's OWN running (surprise, focus) distribution (mean±kσ bars,
// core/appraisal.surprise_verdict) — no fixed thresholds here: «предугадал» /
// «встряхнуло» are outliers of its own life. Open / cold / bootstrapping = quiet.
// Fires on a NEW committed message (ts change), shown briefly, then fades.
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
  const jolt = su.surprise || 0;
  let txt = '', col = '';
  if (su.verdict === 'jolt') {                              // an own-σ outlier jump
    txt = `резкая смена темы встряхнула (${Math.round(jolt * 100)}%)`;
    col = '#f59e0b';
  } else if (su.verdict === 'in_sync') {                    // unusually predictable for its life
    txt = 'мы в одной нити · я тебя предугадал';
    col = '#34d399';
  } else { el.hidden = true; el.textContent = ''; return; } // no verdict → quiet
  el.textContent = txt;
  el.style.color = col;
  el.hidden = false;
  if (_surpriseHideTimer) clearTimeout(_surpriseHideTimer);
  _surpriseHideTimer = setTimeout(() => { el.hidden = true; el.textContent = ''; }, 6000);
}

// Maturation — «вес смещается к S1», read across every sense that has a teacher.
// The project's central claim, in one place: the substrate taking over from the
// instruments that carried it. Each curve is produced by the organ that owns it.
function renderMaturation(s) {
  const el = document.getElementById('maturation-content');
  if (!el) return;
  const m = s && s.maturation;
  if (!m || (!m.hearing && !m.vision && !m.dialogue)) {
    el.innerHTML = '<div class="muted" style="font-size:12px">' +
      'ещё не с чего взрослеть — поговори, покажи буквы, скажи что-нибудь в микрофон</div>';
    return;
  }
  const tiles = [];
  const h = m.hearing;
  if (h) {
    // teacher_share falls as words ground — so the SUBSTRATE's share is its complement.
    const own = Math.round((1 - (h.teacher_share ?? 1)) * 100);
    const col = own > 60 ? '#34d399' : own > 25 ? '#f59e0b' : '#71717a';
    tiles.push(
      `<div class="metric-tile"><div class="metric-label">Слух — слышу сам</div>
         <div class="metric-value" style="color:${col}">${own}%</div>
         <div class="metric-sub muted">${h.vocabulary || 0} слов · vosk нёс ${h.teacher_calls || 0}, сам ${h.own_calls || 0}</div></div>`);
  }
  const v = m.vision;
  if (v) {
    // teacher_w: 1 = still leaning on being told, → 0 as it recognises on its own.
    const own = Math.round((1 - (v.read_teacher_w ?? 1)) * 100);
    const col = own > 60 ? '#34d399' : own > 25 ? '#f59e0b' : '#71717a';
    tiles.push(
      `<div class="metric-tile"><div class="metric-label">Зрение — читаю сам</div>
         <div class="metric-value" style="color:${col}">${own}%</div>
         <div class="metric-sub muted">${v.letters || 0} букв · ${v.forms || 0} форм</div></div>`);
  }
  const d = m.dialogue;
  if (d) {
    const pct = Math.round((d.mean ?? 0) * 100);
    const col = pct > 50 ? '#34d399' : pct > 20 ? '#f59e0b' : '#71717a';
    tiles.push(
      `<div class="metric-tile"><div class="metric-label">Диалог — своё содержание</div>
         <div class="metric-value" style="color:${col}">${pct}%</div>
         <div class="metric-sub muted">этот ход ${Math.round((d.weight ?? 0) * 100)}% · ${d.turns || 0} реплик</div></div>`);
  }
  el.innerHTML = `<div class="metric-row">${tiles.join('')}</div>`;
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

