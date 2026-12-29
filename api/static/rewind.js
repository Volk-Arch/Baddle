// This viewer never sends actions. Scrubbing only changes the external camera frame.
const rewindPanel = (() => {
  const panel = document.getElementById('rewind');
  const record = document.getElementById('rw-record');
  const offline = record && JSON.parse(record.textContent);
  const el = name => document.getElementById('rw-' + name);
  const range = el('range');
  const canvas = el('ticks');
  const cameras = panel.querySelectorAll('[data-view]');
  const zones = {home:'Дом', garage:'Гараж', park:'Парк', street:'Улица', library:'Библиотека', terminal:'Компьютер',
                 track:'Автодром', school:'Школа', workshop:'Мастерская', lab:'Лаборатория', bench:'Сервисный стол'};
  let displayed = 0;
  let camera = 0, first = 0, last = 0, at = 0, dt = 0.1;
  let live = true, playing = false, running = false, point = null, events = [];
  let generation = 0, imageKey = '', requestId = 0;
  let backwards = false, clipEnd = 0;
  let audioContext, listening = null;
  let service = offline?.service, inspecting = 0, focusedMove = null, assembling = false;
  let serviceRequest = 0;
  const catalog = {1:['RAM','#67dec3'],2:['SSD','#7baff8'],3:['COOL','#ffba75'],4:['CELL','#c59df8']};
  const partName = code => offline?.single ? '№ ' + code : (catalog[code] || ['№ ' + code])[0];
  const dist = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1]);
  const home = m => dist(m.target,service.starts[m.code].xy) <= 10;
  function pathAt(seq) {
    // Cancel a completed return. Only the observed endpoints are evidence.
    const path = [];
    for (const m of service.moves) {
      if (m.confirmed > seq) continue;
      const i = path.findLastIndex(p => p.code === m.code);
      if (i >= 0 && dist(path[i].origin, m.target) <= 10) path.splice(i,1);
      else path.push(m);
    }
    return path.reverse();
  }
  function top() {
    camera = 1;
    cameras.forEach(c => c.setAttribute('aria-pressed', String(Number(c.dataset.view) === camera)));
    clear();
  }
  function pick(m) {
    focusedMove = m;
    inspecting = m.code;
    top();
    seek(m.confirmed);
    renderParts(displayed);
  }
  function largest() {
    let best = [], seq = first;
    for (const m of service.moves) {
      const path = pathAt(m.confirmed);
      if (path.length > best.length) {best = path; seq = m.confirmed;}
    }
    if (best.length) {
      const end = service.moves.find(m=>m.confirmed>seq)?.before ?? service.last;
      let most = -1;
      for (let i=seq; i<=end; i++) {
        const tags=service.tags[i];
        if (!tags) continue;
        const visible=Object.keys(tags).length;
        if (visible>most) {most=visible;seq=i;}
        if (most===Object.keys(service.starts).length) break;
      }
    }
    return {best,seq};
  }
  function drawParts(seq, tags) {
    const layer = el('parts');
    layer.hidden = camera !== 1 || !tags;
    const ctx = layer.getContext('2d');
    ctx.clearRect(0,0,800,450);
    if (layer.hidden) return;
    for (const [id,p] of Object.entries(tags)) {
      const selected = inspecting === Number(id);
      if (!selected && inspecting) continue;
      ctx.lineWidth = selected ? 3 : 1.8;
      ctx.strokeStyle = selected ? '#ffd58a' : '#8af1d9';
      ctx.beginPath(); ctx.arc(...p,34,0,Math.PI*2); ctx.stroke();
    }
    const m = focusedMove;
    if (!m) return;
    const from = assembling ? m.target : m.origin, to = assembling ? m.origin : m.target;
    // A visual comparison, not a claim about the unobserved path.
    for (const [p,label,color] of [[from,'ОТКУДА','#f5cf8a'],[to,'КУДА','#a8ffe8']]) {
      ctx.fillStyle = '#111524e8'; ctx.fillRect(p[0]-37,p[1]-69,74,21);
      ctx.fillStyle = color; ctx.font = 'bold 12px system-ui'; ctx.textAlign = 'center';
      ctx.fillText(label,p[0],p[1]-54);
      ctx.lineWidth = 2;ctx.strokeStyle = color;ctx.setLineDash([6,4]);
      ctx.strokeRect(p[0]-48,p[1]-41,96,82);ctx.setLineDash([]);
    }
  }
  function renderParts(seq) {
    el('service').hidden = !service || !Object.keys(service.starts).length;
    if (el('service').hidden) {el('parts').hidden = true;return;}
    const tags = service.tags[seq];
    drawParts(seq,tags);
    const inv = el('inventory');
    inv.replaceChildren();
    for (const [key,reference] of Object.entries(service.starts)) {
      const code = Number(key), observed = tags?.[key];
      const b = document.createElement('button'), state = document.createElement('small');
      b.textContent = partName(code);
      b.style.setProperty('--ink',catalog[key]?.[1] || '#96c9de');
      b.setAttribute('aria-pressed',String(code===inspecting));
      state.textContent = !observed ? 'Нет в кадре' : seq < reference.frame ? 'Нет образца' :
        dist(observed,reference.xy)<=10 ? 'На исходном месте' : 'Смещена';
      b.append(state);
      b.onclick = () => {
        inspecting = inspecting === code ? 0 : code;
        focusedMove = null;
        top();seek(seq);renderParts(seq);
      };
      inv.append(b);
    }
    const list = el('moves');
    list.replaceChildren();
    const choices = assembling ? largest().best : service.moves;
    const relevant = choices.filter(m => assembling || !inspecting || m.code===inspecting);
    relevant.forEach((m,i) => {
      const b = document.createElement('button');
      b.textContent = (assembling ? (i+1)+' · ' : (m.confirmed*dt).toFixed(1)+' с · ') +
        partName(m.code) + (assembling ? '' : home(m) ? ' ↩' : ' ↗');
      b.dataset.current = String(focusedMove === m || (!focusedMove && seq>=m.before && seq<=m.confirmed));
      b.onclick = () => pick(m);
      list.append(b);
    });
    el('restore').setAttribute('aria-pressed',String(assembling));
    el('proof').hidden = !focusedMove;
    el('fragment').textContent = assembling ? 'Повтор в обратную сторону' : 'Показать эпизод';
    let message = assembling ? 'Обратный порядок от кадра с максимальной разборкой. Выберите шаг, чтобы увидеть исходное место.' :
      'Выберите метку в верхней камере или модуль. ↗ смещение, ↩ возврат. Учитываются три устойчивых наблюдения подряд.';
    if (!relevant.length) message = 'Пока нет подтверждённых перемещений для этого выбора.';
    if (focusedMove) {
      const m = focusedMove;
      message = partName(m.code) + ' · кадры ' + m.before + ' → ' + m.after + ' · ' + m.missing +
        ' без видимой метки. Показаны две наблюдавшиеся позиции.' + (assembling ? ' Для сборки верните модуль на место «Куда».' : '');
    }
    el('evidence').textContent = message;
  }
  async function refreshService() {
    const request = ++serviceRequest;
    try {
      const reply = await (await fetch('/api/sim/rewind/assembly', {cache:'no-store'})).json();
      if (request !== serviceRequest) return;
      service = reply.service;
      if (focusedMove) focusedMove = service?.moves.find(m=>m.confirmed===focusedMove.confirmed && m.code===inspecting);
      renderParts(displayed);
    } catch { /* Live viewer can retry on the next frame. */ }
  }
  el('open').onclick = () => {
    inspecting = 0; focusedMove = null; assembling = false;
    top();seek(largest().seq);renderParts(at);
  };
  el('restore').onclick = () => {
    inspecting = 0; focusedMove = null; assembling = !assembling;
    top();
    if (assembling) seek(largest().seq);
    else seek(at);
    renderParts(at);
  };
  el('before').onclick = () => seek(focusedMove.before);
  el('after').onclick = () => seek(focusedMove.confirmed);
  el('fragment').onclick = () => {
    stopAudio();
    playing = true; backwards = assembling;
    clipEnd = backwards ? Math.max(first,focusedMove.before-4) : Math.min(last,focusedMove.confirmed+5);
    show(backwards ? focusedMove.confirmed+5 : focusedMove.before-4);
  };

  function timeline() {
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#ffc77b';
    for (const frame of events) {
      const px = (frame - first) / Math.max(1, last - first) * (canvas.width - 4);
      ctx.fillRect(px, 1, 4, 10);
    }
    el('clear').hidden = !point;
    el('details').textContent = point
      ? 'Изменений в точке за время записи: ' + events.length + ' · стрелки листают изменения'
      : 'Нажмите на изображение, чтобы увидеть историю участка.' + (offline ? '' : ' Камеры хранят последние 60 с мира.');
  }

  async function history() {
    const id = ++requestId;
    if (!point) return;
    if (offline) {
      const x = Math.min(offline.width - 1, Math.floor(point.x * offline.width));
      const y = Math.min(offline.height - 1, Math.floor(point.y * offline.height));
      events = [];
      offline.frames.forEach((frame, i) => {
        if (frame.telemetry?.region === point.region && frame.changes[camera].includes(y * offline.width + x))
          events.push(first + i);
      });
      timeline();
      return;
    }
    try {
      const r = await fetch('/api/sim/rewind/' + camera + '/history?seq=' + point.seq + '&x=' + point.x + '&y=' + point.y);
      if (!r.ok || id !== requestId) return;
      const data = await r.json();
      if (id !== requestId) return;
      events = data.changes;
      timeline();
    } catch { /* Next state poll retries while live. */ }
  }

  function clear() {
    requestId++;
    point = null;
    events = [];
    el('marker').hidden = true;
    timeline();
  }

  async function bodyAt(key, seq) {
    const text = el('body');
    let sample = offline && offline.frames[seq - first].telemetry;
    if (!offline) {
      try {
        const response = await fetch('/api/sim/rewind/body/' + seq, {cache: 'no-store'});
        if (response.ok) sample = (await response.json()).telemetry;
      } catch { /* The requested frame may have expired. */ }
    }
    if (imageKey !== key) return;
    const fovea = el('fovea');
    const ray = offline?.eye && camera === 1 && sample?.fovea_xy;
    fovea.hidden = !ray || !ray.every(v => v >= 0 && v <= 1);
    if (!fovea.hidden) {
      fovea.style.left = 100 * ray[0] + '%';
      fovea.style.top = 100 * ray[1] + '%';
    }
    if (!sample?.body) { text.textContent = ''; return; }
    el('map').style.display = sample.pose ? '' : 'none';
    if (sample.pose) {
      const [x,,z] = sample.pose;
      el('pin').setAttribute('transform', 'translate(' + x + ' ' + z + ') rotate(' + (-sample.yaw*180/Math.PI) + ')');
      const minutes = Math.floor(sample.hour * 60);
      const clock = [Math.floor(minutes/60), minutes%60].map(v => String(v).padStart(2,'0')).join('∶');
      el('zone').textContent = (zones[sample.zone] || sample.zone) + (sample.in_car ? ' · в авто' : '') + '   ' + clock;
      if (point && point.region != null && sample.region !== point.region) clear();
      if (point) point.region = sample.region;
    }
    const pct = v => Math.round(100 * v) + '%';
    const b = sample.body, m = sample.motors || {}, f = sample.force;
    const reading = key => {
      const signal = (m[key] || 0).toFixed(f ? 3 : 2);
      return f ? signal + ' → ' + f[key].toFixed(3) : signal;
    };
    const hasCommands = Object.keys(m).length > 0;
    const command = hasCommands
      ? 'Тяга ' + reading('drive') + '  ·  поворот ' + reading('turn') +
        '  ·  взгляд ' + reading('pan') + ' / ' + reading('tilt')
      : 'Исходное наблюдение';
    const route = sample.pose ? 'Пройдено ' + sample.route.toFixed(1) + ' м  ·  на машине ' +
      sample.distance.toFixed(1) + ' м  ·  столкновений ' + sample.hits + '\n' : '';
    const supply = f ? 'Сигнал → усилие  ·  средняя мощность ' + (100 * sample.power).toFixed(2) +
      '%  ·  мин. запас ' + pct(Math.min(...Object.values(sample.reserve))) + '\n' : '';
    text.textContent = route + supply + command + '\nХод ' + b.speed.toFixed(2) + ' м/с  ·  удар ' + pct(b.bump);
    if (sample.exercise) {
      const {phase, port, sign} = sample.exercise;
      const stages = {baseline: 'Сам · до занятия', released: 'Сам · после занятия',
        wake: 'Сам · после сна', rest: 'Возврат в покой', sleep: 'Сон', probe: 'Проверочный показ'};
      const names = {drive: 'ход', turn: 'поворот', pan: 'голова по горизонтали', tilt: 'наклон головы',
        slide: 'правая рука вбок', lift: 'подъём правой руки', reach: 'вынос правой руки', grip: 'правая кисть',
        left_slide: 'левая рука вбок', left_lift: 'подъём левой руки', left_reach: 'вынос левой руки', left_grip: 'левая кисть'};
      const stage = stages[phase] || phase.replace('guided-', 'Оператор · показ ');
      text.textContent = stage + (port ? ' · ' + names[port] + (sign > 0 ? ' +' : ' −') : '') + '\n' + text.textContent;
      if (sample.exercise.wheel) text.textContent = 'Кисти удерживает стенд · ' + text.textContent;
    }
    if (sample.recognized != null) {
      const stage = sample.recognized ? 'Сетчатка и узнавание' : 'Сетчатка';
      const angles = sample.gaze?.map(a => (a * 180 / Math.PI).toFixed(1) + '°').join(' / ');
      const gaze = angles ? '  ·  глаз в голове ' + angles : '';
      text.textContent += '\n' + stage + gaze + '  ·  команда № ' + sample.command_id;
    }
    if (sample.ignitions != null) {
      text.textContent += '\nЗажиганий ' + sample.ignitions + '  ·  в текущей цепочке активны ' +
        sample.active + '  ·  завершённых цепочек ' + sample.episodes;
    }
    const hands = document.createElement('div');
    hands.className = 'rw-hands';
    const dual = 'left_touch' in b;
    function hand(prefix, label) {
      const card = document.createElement('div'), title = document.createElement('b');
      const touch = b[prefix+'touch'], held = sample[prefix+'held'];
      const signal = joint => reading(prefix+joint);
      title.textContent = label + (Number.isInteger(held) && held >= 0 ? ' · держит предмет' : '');
      card.classList.toggle('contact', touch > 0);
      card.append(title, 'Сжатие ' + pct(b[prefix+'grip']) + '  ·  касание ' + pct(touch));
      if (hasCommands) {
        const gap = f ? '\n' : '  ·  ';
        card.append('\nВбок ' + signal('slide') + gap + 'Вверх ' + signal('lift') +
          '\nВперёд ' + signal('reach') + gap + 'Сжать ' + signal('grip'));
      }
      hands.append(card);
    }
    hand('', dual ? 'Правая рука' : 'Рука');
    if (dual) hand('left_', 'Левая рука');
    text.append(hands);
  }

  // Sound is opt-in. Use one sample clock for the selected clip so irregular
  // exposures cannot drift away from the camera images over a long replay.
  function stopAudio() {
    if (!listening) return;
    const job = listening;
    listening = null;
    job.abort.abort();
    if (job.source) {
      job.source.onended = null;
      job.source.stop();
      job.source.disconnect();
    }
    el('audio').textContent = 'Со звуком';
    el('audio').setAttribute('aria-pressed','false');
  }

  el('audio').onclick = async () => {
    if (listening) return seek(at);
    const start = live && at === last ? first : at, end = last;
    const job = listening = {abort: new AbortController()};
    playing = true; backwards = false; clipEnd = 0;
    el('audio').textContent = 'Загрузка…';
    el('audio').setAttribute('aria-pressed','true');
    show(start);
    try {
      audioContext ??= new AudioContext();
      await audioContext.resume();
      if (listening !== job) return;
      let audioRate, pcm, audioChannels;
      if (offline) {
        audioRate = offline.audioRate;
        const frames = offline.frames.slice(start - first);
        pcm = frames.map(f => f.pcm);
        audioChannels = frames.map(f => f.audioChannels ?? 1);
      } else {
        const response = await fetch('/api/sim/rewind/audio/' + start + '/' + end,
                                     {cache:'no-store', signal:job.abort.signal});
        if (!response.ok) throw Error();
        ({audioRate, pcm, audioChannels} = await response.json());
      }
      if (listening !== job) return;
      const blocks = pcm.map(data => data ? atob(data) : '');
      audioChannels ??= blocks.map(() => 1);
      const offsets = [0];
      // Offsets count simultaneous samples, even if both ears were recorded.
      blocks.forEach((block, i) => {
        const channels = audioChannels[i];
        if (![1, 2].includes(channels) || block.length % (2 * channels)) throw Error();
        offsets.push(offsets.at(-1) + (block.length / (2 * channels) || Math.round(dt * audioRate)));
      });
      const channels = audioChannels.includes(2) ? 2 : 1;
      const buffer = audioContext.createBuffer(channels, offsets.at(-1), audioRate);
      const output = Array.from({length: channels}, (_, c) => buffer.getChannelData(c));
      blocks.forEach((block, i) => {
        const stride = 2 * audioChannels[i];
        for (let c = 0; c < channels; c++) {
          const firstByte = audioChannels[i] === 1 ? 0 : 2*c;
          for (let p = firstByte, t = offsets[i]; p < block.length; p += stride, t++) {
            const word = block.charCodeAt(p) | (block.charCodeAt(p + 1) << 8);
            output[c][t] = (word >= 32768 ? word - 65536 : word) / 32768;
          }
        }
      });
      const source = job.source = audioContext.createBufferSource();
      source.buffer = buffer;
      source.connect(audioContext.destination);
      source.onended = () => { if (job === listening) seek(end); };
      el('audio').textContent = 'Пауза звука';
      let i = 0;
      const t0 = audioContext.currentTime;
      source.start(t0);
      function followAudio() {
        if (job !== listening) return;
        if (!offline && !driveTabActive()) return seek(at);
        const sample = (audioContext.currentTime - t0) * audioRate;
        while (i + 1 < blocks.length && offsets[i + 1] <= sample) i++;
        if (at !== start + i) show(start + i);
        requestAnimationFrame(followAudio);
      }
      followAudio();
    } catch {
      if (job !== listening) return;
      seek(at);
      el('audio').textContent = 'Звук недоступен';
    }
  };

  function show(frame, follow = false) {
    if (!last) return;
    live = follow;
    at = Math.max(first, Math.min(last, frame));
    range.value = at;
    el('live').setAttribute('aria-pressed', String(live));
    el('live').textContent = running ? 'Сейчас' : 'В конец';
    el('play').textContent = playing ? 'Пауза' : 'Повтор';
    el('reverse').setAttribute('aria-pressed',String(playing && backwards));
    const key = generation + '-' + camera + '-' + at;
    if (key === imageKey) return;
    imageKey = key;
    const img = new Image();
    img.onload = () => {
      if (key !== imageKey) return;
      displayed = at;
      el('img').src = img.src;
      el('time').textContent = (at * dt).toFixed(1) + ' с  ·  № ' + at;
      bodyAt(key, at);
      renderParts(at);
    };
    img.onerror = () => { if (key === imageKey) imageKey = ''; };
    img.src = offline ? 'data:image/jpeg;base64,' + offline.frames[at-first].views[camera]
                      : '/api/sim/rewind/' + camera + '/' + at + '.jpg?g=' + generation;
  }

  function seek(frame, follow = false) {
    stopAudio();
    playing = false;
    clipEnd = 0;
    show(frame, follow);
  }

  function skip(dir) {
    if (!point) return seek(at + dir);
    const indices = dir > 0 ? events : [...events].reverse();
    const frame = indices.find(n => (n - at) * dir > 0);
    seek(frame ?? (dir > 0 ? last : first));
  }
  cameras.forEach(b => b.onclick = () => {
    camera = Number(b.dataset.view);
    cameras.forEach(c => c.setAttribute('aria-pressed', String(c === b)));
    clear();
    show(at, live);
  });
  el('live').onclick = () => seek(last, true);
  el('prev').onclick = () => skip(-1);
  el('next').onclick = () => skip(1);
  el('clear').onclick = clear;
  el('play').onclick = () => {
    if (listening) return seek(at);
    backwards = false; clipEnd = 0;
    playing = !playing;
    show(playing && at === last ? first : at);
  };
  el('reverse').onclick = () => {
    stopAudio();
    if (playing && backwards) return seek(at);
    playing = true; backwards = true; clipEnd = 0;
    show(at === first ? last : at);
  };
  setInterval(() => {
    if (!playing || listening || (!offline && !driveTabActive())) return;
    if (backwards) return at<=(clipEnd || first) ? seek(at) : show(at-1);
    if (clipEnd && at>=clipEnd) seek(at);
    else if (at >= last) seek(last, true);
    else show(at + 1);
  }, offline ? offline.dt * 1000 : 100);
  range.oninput = () => seek(Number(range.value));
  el('img').onclick = e => {
    if (displayed < first) return;
    const rect = e.target.getBoundingClientRect();
    if (camera === 1 && service?.tags[displayed]) {
      const p = [(e.clientX-rect.left)*800/rect.width,(e.clientY-rect.top)*450/rect.height];
      const selected = Object.entries(service.tags[displayed]).find(([,xy]) => dist(xy,p) < 34);
      if (selected) {
        clear();
        inspecting = Number(selected[0]); assembling = false; focusedMove = null;
        seek(displayed);renderParts(displayed);
        return;
      }
    }
    point = {x: (e.clientX - rect.left) / rect.width, y: (e.clientY - rect.top) / rect.height, seq: displayed,
             region: offline ? offline.frames[displayed - first].telemetry?.region : undefined};
    const mark = el('marker');
    mark.style.left = (point.x * 100) + '%';
    mark.style.top = (point.y * 100) + '%';
    mark.hidden = false;
    seek(displayed);
    bodyAt(imageKey, displayed);
    history();
  };

  function reset() {
    stopAudio();
    generation++;
    serviceRequest++; service = null; inspecting = 0; focusedMove = null; assembling = false;
    el('service').hidden = el('parts').hidden = true;
    displayed = last = at = 0;
    el('zone').textContent = el('body').textContent = '';
    live = true;
    playing = false;
    panel.hidden = true;
    imageKey = '';
    el('img').removeAttribute('src');
    clear();
  }
  function update(s) {
    if (s.mode !== 'room' || !s.range[1]) {
      if (!panel.hidden) reset();
      return;
    }
    if (s.range[1] < last) reset();
    const fresh = last !== s.range[1];
    [first, last] = s.range;
    if (listening && at < first) seek(first);
    el('audio').hidden = !(offline ? offline.audioRate : s.has_audio);
    if (point && point.seq < first) clear();
    dt = s.dt;
    running = s.running;
    panel.hidden = false;
    range.min = first;
    range.max = last;
    show(live ? last : at, live);
    if (!offline && fresh && (service || s.stats?.region === 'bench')) refreshService();
    if (fresh && point) history();
    timeline();
  }
  if (offline) {
    el('save').remove();
    if (offline.eye) cameras[1].textContent = 'Глаз Baddle';
    if (offline.single) {
      el('compare').style.display='none';
      panel.querySelector('.rw-switch').style.display='none';
      el('zone').textContent='Видео  /  01';
      el('img').alt='Локальная видеозапись';
    }
    if (offline.caption) {el('caption').hidden = false; el('caption').textContent = offline.caption;}
    if (service || offline.single) top();
    update({mode: 'room', range: [offline.first, offline.first + offline.frames.length - 1],
            dt: offline.dt, running: false, stats: {}});
    seek(first);
  }
  return {reset, update};
})();
