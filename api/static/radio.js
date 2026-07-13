// Радио — действие во вкладке «Действия» (act-bar): загрузка файлов + запуск сейчас + автономная
// станция ⭐ (субстрат включит её сам, когда заскучает один). Хост: /api/sensor/radio*
// (api/routes/sensors.py). Поллер живёт только при ВИДИМОЙ панели — иначе ничего не тянет.
(() => {
  const $ = id => document.getElementById(id);
  const box = $('radio-panel');
  if (!box) return;
  const seen = () => box.offsetParent !== null && document.visibilityState === 'visible';

  const post = (body) => fetch('/api/sensor/radio', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {})
  }).then(r => r.json());

  let state = {files: [], running: false, playing: null, station: null};

  const render = () => {
    $('radio-status').textContent = state.running
      ? ('▶ играет: ' + (state.playing || '—'))
      : (state.station ? ('станция ⭐ ' + state.station + ' — включит сам, когда один')
                       : 'молчит');
    const list = $('radio-list');
    if (!state.files.length) {
      list.innerHTML = '<span class="muted" style="font-size:12px;">пока пусто — добавь файл</span>';
      return;
    }
    list.innerHTML = '';
    state.files.forEach(name => {
      const on = name === state.playing, star = name === state.station;
      const row = document.createElement('div');
      row.style.cssText = 'display:flex;gap:8px;align-items:center;padding:5px 8px;border-radius:7px;border:1px solid '
        + (on ? '#2f6b46;background:#14261a;' : '#23242b;background:#0c0d10;');
      const play = document.createElement('button');
      play.className = 'drive-btn';
      play.style.cssText = 'padding:3px 10px;min-width:0;';
      play.textContent = on ? '⏸' : '▶';
      play.title = on ? 'стоп' : 'слушать сейчас';
      play.onclick = () => (on ? post({action: 'stop'}) : post({action: 'play', name})).then(apply);
      const lb = document.createElement('span');
      lb.textContent = name;
      lb.style.cssText = 'flex:1;font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;';
      const st = document.createElement('button');
      st.className = 'drive-btn';
      st.style.cssText = 'padding:3px 10px;min-width:0;' + (star ? 'color:#f5c542;' : '');
      st.textContent = star ? '⭐' : '☆';
      st.title = star ? 'убрать из автономных станций'
                      : 'сделать станцией — субстрат включит сам, когда заскучает один';
      st.onclick = () => post({action: 'station', name: star ? '' : name}).then(apply);
      row.append(play, lb, st);
      list.appendChild(row);
    });
  };

  const apply = (s) => { if (s && s.ok !== false) { state = s; render(); } };
  const refresh = () => fetch('/api/sensor/radio').then(r => r.json()).then(apply).catch(() => {});

  $('radio-stop').onclick = () => post({action: 'stop'}).then(apply);
  $('radio-add').onclick = () => $('radio-file-input').click();
  $('radio-file-input').onchange = e => {
    const f = e.target.files[0];
    if (!f) return;
    const fd = new FormData(); fd.append('file', f);
    $('radio-status').textContent = 'загрузка…';
    fetch('/api/sensor/radio/upload', {method: 'POST', body: fd})
      .then(r => r.json())
      .then(s => { if (s.ok === false) $('radio-status').textContent = '⚠ ' + (s.error || 'ошибка'); else apply(s); })
      .catch(() => { $('radio-status').textContent = '⚠ ошибка загрузки'; });
    e.target.value = '';
  };

  const tick = () => {                                   // keep «играет сейчас» fresh while visible
    if (seen()) refresh();
    setTimeout(tick, seen() ? 2000 : 1500);
  };
  tick();
})();
