// Досягание (воксельное поле) — действие во вкладке «Действия» (act-bar). Хост: /api/voxel/*
// (process/voxel_field.VoxelRun). Поллеры живут только при ВИДИМОЙ панели (выбрано это
// действие + вкладка открыта + страница на виду) и работающем глазе — иначе ничего не тянут.
(() => {
  const $ = id => document.getElementById(id);
  const box = $('vox-panel');
  if (!box) return;
  let running = false;
  const seen = () => box.offsetParent !== null && document.visibilityState === 'visible';

  const poll = (id, url, period) => {
    const img = $(id);
    const tick = () => {
      if (!seen() || !running) { setTimeout(tick, 900); return; }
      const next = new Image();
      next.onload = () => { img.src = next.src; setTimeout(tick, period); };
      next.onerror = () => setTimeout(tick, 700);
      next.src = url + '?t=' + Date.now();
    };
    tick();
  };
  poll('vox-frame', '/api/voxel/frame.jpg', 240);
  poll('vox-depth', '/api/voxel/depth.jpg', 240);
  poll('vox-field', '/api/voxel/field.jpg', 420);

  const post = (url, body) => fetch(url, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {})
  }).then(r => r.json());

  $('vox-toggle').onclick = () => post(running ? '/api/voxel/stop' : '/api/voxel/start');
  $('vox-calib').onclick = () => {
    if (confirm('Перекалибровка: держи шахматную доску 9×6 перед камерой и двигай её между щелчками (~20 поз, около минуты). Начать?'))
      post('/api/voxel/calibrate');
  };
  $('vox-frame').onclick = e => {
    const r = e.target.getBoundingClientRect();
    if (r.width > 4 && running)
      post('/api/voxel/goal', {fx: (e.clientX - r.left) / r.width,
                               fy: (e.clientY - r.top) / r.height});
  };

  const stat = async () => {
    if (!seen()) { setTimeout(stat, 1300); return; }
    try {
      const s = await (await fetch('/api/voxel/state')).json();
      running = !!s.running;
      $('vox-toggle').textContent = running ? 'выключить глаз' : 'включить глаз';
      $('vox-status').textContent = s.error ? ('⚠ ' + s.error)
        : running ? `${s.volume || ''} · кадр ${s.frames}` : 'выключен';
      $('vox-scene').textContent = (running && s.scene) ? s.scene : '';
      $('vox-focus').innerHTML = (s.valid === undefined || !running) ? '' :
        `валидная глубина <b>${Math.round((s.valid || 0) * 100)}%</b> · шум <b>${s.noise_mm == null ? '—' : s.noise_mm + ' мм'}</b>`;
      const r = s.reach;
      if (r) {
        const verdict = r.note ? `<span style="color:#f87171">${r.note}</span>`
          : r.tau == null ? '<span style="color:#f87171">из старта не достаётся</span>'
          : (r.worst >= 300 ? '<span style="color:#f87171">только сквозь стену — прохода нет</span>'
             : (r.worst > 1.5 ? '<span style="color:#fbbf24">путь есть — частью сквозь невидимое</span>'
                              : '<span style="color:#34d399">путь чистый — щель есть</span>'));
        $('vox-reach').innerHTML = (r.note || r.tau == null) ? verdict
          : `τ <b>${r.tau}</b> мм · flow <b>${r.flow}</b><br>${verdict}`;
      } else {
        $('vox-reach').innerHTML = running ? '<span class="muted">кликни цель на кадре</span>' : '';
      }
      const c = s.calib || {};
      const log = $('vox-calib-log');
      const txt = (c.lines || []).join('\n');
      log.style.display = (c.running || txt) ? 'block' : 'none';
      log.textContent = txt;
    } catch (e) { $('vox-status').textContent = '…'; }
    setTimeout(stat, 900);
  };
  stat();
})();
