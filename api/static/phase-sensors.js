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

// ── Vision — drop an image anywhere to feed the substrate's eye ──────────
// FileReader → <img> → canvas downscale к 64×64 grayscale (luminance) → POST
// /api/sensor/image. The Gabor retina reads it on the next tick: motion vs the
// previous frame = surprise, a felt-bound visual episode laid. Drag-and-drop so
// no panel/markup is needed (autonomous, like the keystroke listener above).
function _feedImageFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const img = new Image();
  img.onload = () => {
    const N = 64;
    const cv = document.createElement('canvas');
    cv.width = N; cv.height = N;
    const ctx = cv.getContext('2d');
    ctx.drawImage(img, 0, 0, N, N);
    const px = ctx.getImageData(0, 0, N, N).data;  // RGBA, row-major
    const gray = [];
    for (let r = 0; r < N; r++) {
      const row = [];
      for (let c = 0; c < N; c++) {
        const i = (r * N + c) * 4;
        row.push(0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2]);  // ITU-R luminance
      }
      gray.push(row);
    }
    fetch('/api/sensor/image', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image: gray}),
    }).then((r) => r.json()).then((d) => console.log('👁 fed image:', d)).catch(() => {});
    URL.revokeObjectURL(img.src);
  };
  img.src = URL.createObjectURL(file);
}

document.addEventListener('dragover', (e) => {
  if (e.dataTransfer && Array.from(e.dataTransfer.items || []).some((it) => it.type.startsWith('image/'))) {
    e.preventDefault();  // allow the drop only for images — don't hijack other drag UX
  }
});
document.addEventListener('drop', (e) => {
  const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
  if (f && f.type.startsWith('image/')) { e.preventDefault(); _feedImageFile(f); }
});

// ── «Как ты двигаешься» — 5D chem → 2D, ПЕРЕСОБРАНА 2026-06-11 (Igor:
// «слишком много напихано и работало некорректно» — починить, не удалять).
// Было 6 слоёв (heatmap/градиент/регионы/kernels/хвост/точка) + тогглы +
// replay-слайдер + адаптивный зум, который на пустой траектории давал
// вырожденные extents («не отображается без зума»). Стало 3 слоя: якоря
// состояний (цвет+имя) · хвост траектории · текущая точка. Extents
// ФИКСИРОВАННЫЕ (весь chem-куб — география стабильна). Бэкстор = размер
// панели × DPR (чёткий текст, как у спектра). Сервер дёргается один раз
// на вкладку (basis/якоря неизменны); точка проецируется КЛИЕНТСКИ из
// обычного /api/state поллинга: проекция = chem @ basis (голый matmul).
let _phaseBasis = null, _phaseExtents = null, _phaseAnchors = null;
let _phaseTrail = [];          // [[x, y], ...] — последние ~200 точек
let _phaseCurLabel = '';

async function loadPhase() {
  try {
    const r = await fetch('/api/phase_space');
    const d = await r.json();
    _phaseBasis = d.basis; _phaseExtents = d.extents; _phaseAnchors = d.anchors;
    _phaseCurLabel = d.current_label || '';
    if (d.current && !_phaseTrail.length) _phaseTrail.push(d.current.slice());
    _renderPhase();
  } catch (e) { console.error('phase load', e); }
}

function _phasePushPoint(s) {
  if (!_phaseBasis || !s || !s.chem || s.chem.length < 5) return;
  let x = 0, y = 0;
  for (let i = 0; i < 5; i++) { x += s.chem[i] * _phaseBasis[i][0]; y += s.chem[i] * _phaseBasis[i][1]; }
  const last = _phaseTrail[_phaseTrail.length - 1];
  if (!last || Math.hypot(x - last[0], y - last[1]) > 1e-4) {
    _phaseTrail.push([x, y]);
    if (_phaseTrail.length > 200) _phaseTrail.shift();
  }
  _phaseCurLabel = s.named_state || _phaseCurLabel;
  _renderPhase();
}

function _renderPhase() {
  const canvas = document.getElementById('phase-canvas');
  if (!canvas || !_phaseExtents || canvas.closest('[hidden]')) return;
  const ctx = canvas.getContext('2d');
  const rect = canvas.getBoundingClientRect();
  const DPR = window.devicePixelRatio || 1;
  const W = Math.max(300, rect.width || 520), H = 340;
  if (canvas.width !== Math.round(W * DPR) || canvas.height !== Math.round(H * DPR)) {
    canvas.width = Math.round(W * DPR); canvas.height = Math.round(H * DPR);
    canvas.style.height = H + 'px';
  }
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const pad = 26;
  const ex = _phaseExtents.x, ey = _phaseExtents.y;
  const tx = x => pad + (x - ex[0]) / (ex[1] - ex[0] || 1) * (W - pad * 2);
  const ty = y => H - pad - (y - ey[0]) / (ey[1] - ey[0] || 1) * (H - pad * 2);
  const colors = (typeof STATE_COLORS !== 'undefined') ? STATE_COLORS : {};
  const ru = (typeof NAMED_STATE_RU !== 'undefined') ? NAMED_STATE_RU : {};
  // 1. Якоря состояний — цветное пятно + имя.
  for (const [name, xy] of Object.entries(_phaseAnchors || {})) {
    const ax = tx(xy[0]), ay = ty(xy[1]);
    const col = colors[name] || '#52525b';
    const g = ctx.createRadialGradient(ax, ay, 0, ax, ay, 34);
    g.addColorStop(0, col + '2e'); g.addColorStop(1, col + '00');
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(ax, ay, 34, 0, 6.28); ctx.fill();
    ctx.fillStyle = (name === _phaseCurLabel) ? col : '#71717a';
    ctx.font = (name === _phaseCurLabel ? '600 ' : '') + '12px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(ru[name] || name, ax, ay - 8);
  }
  // 2. Хвост траектории — затухающий.
  for (let i = 1; i < _phaseTrail.length; i++) {
    const a = _phaseTrail[i - 1], b = _phaseTrail[i];
    ctx.strokeStyle = `rgba(228,228,231,${(i / _phaseTrail.length * 0.35).toFixed(3)})`;
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(tx(a[0]), ty(a[1])); ctx.lineTo(tx(b[0]), ty(b[1])); ctx.stroke();
  }
  // 3. Текущая точка.
  const cur = _phaseTrail[_phaseTrail.length - 1];
  if (cur) {
    const cx = tx(cur[0]), cy = ty(cur[1]);
    const col = colors[_phaseCurLabel] || '#e4e4e7';
    ctx.fillStyle = col + '30'; ctx.beginPath(); ctx.arc(cx, cy, 11, 0, 6.28); ctx.fill();
    ctx.fillStyle = col; ctx.strokeStyle = '#fafafa'; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(cx, cy, 4.5, 0, 6.28); ctx.fill(); ctx.stroke();
  }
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
