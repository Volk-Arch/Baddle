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

// «Как ты двигаешься» (5D→2D phase-space canvas) DELETED 2026-06-11 (Igor:
// «не всегда отображается без зума, можно убрать и пересмотреть») — вместе с
// /api/phase_space роутами и core/phase_space.py. Живая траектория — точка
// Рассела на герое; mix состояний — шкалы proximities в «Зеркале».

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
