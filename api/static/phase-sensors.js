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
  if (currentTab === 'metrics' && _phaseData) {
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
