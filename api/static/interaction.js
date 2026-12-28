const saveSoulBtn = document.getElementById('save-soul');
if (saveSoulBtn) saveSoulBtn.addEventListener('click', saveSoul);

// ── Audio toggle + volume ────────────────────────────────────────────────

async function toggleAudio() {
  const btn = document.getElementById('audio-toggle');
  const icon = document.getElementById('audio-icon');
  if (!btn) return;
  // The toggle controls the SUBSTRATE'S VOICE (playCortexAudio reads the is-on class).
  // PERSISTED (Igor: «не говорит, хотя в настройках включено» — the on-state silently reset
  // on every page reload/restart).
  if (btn.classList.contains('is-on')) {
    btn.classList.remove('is-on');
    if (icon) icon.textContent = '🔇';
    btn.title = 'Включить голос substrate';
  } else {
    btn.classList.add('is-on');
    if (icon) icon.textContent = '🔊';
    btn.title = 'Substrate говорит на каждый ответ';
  }
  try { localStorage.setItem('baddle_voice_on', btn.classList.contains('is-on') ? '1' : '0'); } catch (e) {}
}

const audioBtn = document.getElementById('audio-toggle');
if (audioBtn) {
  audioBtn.addEventListener('click', toggleAudio);
  // Restore the persisted voice state on load (default: off).
  try {
    if (localStorage.getItem('baddle_voice_on') === '1' && !audioBtn.classList.contains('is-on')) {
      audioBtn.classList.add('is-on');
      const icon = document.getElementById('audio-icon');
      if (icon) icon.textContent = '🔊';
      audioBtn.title = 'Substrate говорит на каждый ответ';
    }
  } catch (e) {}
}

// audio-volume slider value is read live by playCortexAudio — no binding needed here.

// ── Глаз — вид на то, что видит субстрат (POV хоста) ─────────────────────

// Признак пары — единственное место, где о нём говорят пользователю. Молчать нельзя: одноглазый
// вход отключает дальность и сведение, ничем этого не показывая.
function showPairState(paired) {
  const el = document.getElementById('cam-pair');
  if (!el) return;
  el.textContent = paired ? '👀 пара — дальность и сведение живы'
                          : '⊗ ОДИН ГЛАЗ — дальности и сведения НЕТ';
  el.style.color = paired ? '#7fb89a' : '#d08a6a';
}

// ── SERVER drive — the world↔substrate loop lives in the SERVER process (world/sources);
// the browser is a VIEWER: poll /api/sim/drive/state ~2Гц, draw the POV jpeg.
// No frames cross HTTP in the control loop — the audit measured that transport stole ~390ms
// of every 503ms browser-driven frame. Водит всегда субстрат.
const srvState = { on: false, pollId: null, say: '' };
// The drive VIEW is a viewer's cost: 30fps POV + state polling. Pull frames ONLY while the
// user is actually looking at the «Действия» tab (and the page is visible) — off-tab it idles, so a
// server-side session (esp. the substrate's own autonomous ride) never floods the browser in the
// background. Igor 2026-07-12: the tab «захлёбывалось» because it streamed a ride nobody opened.
function driveTabActive() {
  return (typeof currentTab !== 'undefined' && currentTab === 'drive' && document.visibilityState === 'visible');
}
async function startServerDrive(opts) {
  opts = opts || {};
  // ⊗⊗ ГОРОД И «2 ГЛАЗА» СНЯТЫ С РУЧЕК. Второй глаз — не настройка: вход глаза ЕСТЬ пара, и
  //    галочка, гасящая правый кадр, есть выключатель у ОРГАНА — она молча убивала дальность
  //    и сведение. Город же был настройкой МИРА, а не режимом субстрата.
  const status = document.getElementById('cam-status');
  try {
    const r = await fetch('/api/sim/drive/start', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(Object.assign({ restart: true }, (opts.body || {}))),
    });
    const j = await r.json();
    if (j.ok) rewindPanel.reset(j.mode);
    // ⊙ ПРИЧИНА ОТКАЗА ПОКАЗЫВАЕТСЯ. Запись без пары сервер отвергает и присылает текст — молча
    //   ничего не запустить значило бы повторить тот самый класс, ради которого отказ и заведён.
    if (!j.ok) throw new Error(j.error || 'сервер не стартовал');
  } catch (e) {
    if (status) status.textContent = 'не запустился: ' + e.message;
    return;
  }
  attachServerDriveView();
}

// The VIEW half, separate from the start: a session begun elsewhere (API, a probe, an earlier tab)
// keeps running server-side — the tab must ATTACH to it, not sit «пусто» until the button spawns a
// new one (Igor hit exactly that: a live CARLA session, an empty tab).
function attachServerDriveView() {
  if (srvState.on) return;
  srvState.on = true;
  // POV = JPEG frames pulled by FETCH → blob → objectURL. Why not <img src> directly: the browser gives
  // image loads LOW priority and starves them when the connection pool is saturated (the app's SSE +
  // pollers hold the 6 HTTP/1.1 sockets), so an <img src=frame.jpg> just hangs — even a static asset
  // does. fetch() is high-priority and gets through; the blob loads into the <img> instantly (in-memory,
  // no socket). A chained loop self-paces to the encode rate with no overlap.
  const strm = document.getElementById('drive-stream');
  if (strm) {
    strm.style.display = 'block';
    (async () => {
      while (srvState.on) {
        if (!driveTabActive()) { await new Promise((res) => setTimeout(res, 400)); continue; }  // off-tab → don't pull
        try {
          const r = await fetch('/api/sim/drive/frame.jpg?t=' + Date.now());
          if (r.ok) {
            const url = URL.createObjectURL(await r.blob());
            const old = strm.src; strm.src = url;
            if (old && old.startsWith('blob:')) URL.revokeObjectURL(old);
          }
        } catch (e) { /* keep trying */ }
        await new Promise((res) => setTimeout(res, 33));    // ~30fps: the HOST paints waves + encodes on its own
        //                                                     cores; the route hands ready bytes from shm, so a
        //                                                     fetch costs the server microseconds, not PIL time
      }
      if (strm.src && strm.src.startsWith('blob:')) { URL.revokeObjectURL(strm.src); strm.src = ''; }
    })();
  }
  // the poll carries ONLY the source's state at a comfortable 2Hz (the picture comes over its own stream).
  // ⊗⊗ `status` НЕ БЫЛО В ЭТОЙ ОБЛАСТИ ВИДИМОСТИ, И `catch` ЭТО ГЛОТАЛ. Опрос живёт в
  //    `attachServerDriveView`, а элемент состояния брался в `startServerDrive` — на каждом тике
  //    тело падало `ReferenceError`, глушитель молчал, и подпись навсегда застывала на «запускаю…».
  //    Прогон при этом шёл исправно, поэтому со стороны выглядело как «просто не обновляется».
  const status = document.getElementById('cam-status');
  srvState.pollId = setInterval(async () => {
    if (!driveTabActive()) return;                         // off-tab → skip the state poll too
    try {
      const res = await (await fetch('/api/sim/drive/state')).json();
      if (!res.ok) return;
      // ⊙ ПАРА ПОКАЗЫВАЕТСЯ ПРИ СЕРВЕРНОМ ИСТОЧНИКЕ — у симулятора, записи и стереокамеры,
      //   то есть ровно у тех источников, ради которых контракт и заводился.
      if (res.paired !== undefined && res.paired !== null) showPairState(!!res.paired);
      let extra = '';
      rewindPanel.update(res);
      const tttPanel = document.getElementById('ttt-panel');
      if (res.mode === 'ttt') {
        const s = res.stats || {};
        extra = ` · побед X:${s.win || 0} · O:${s.lose || 0} · ничьих:${s.draw || 0} · ходов:${s.legal || 0}` + (s.last ? ' · ' + s.last : '');
        if (tttPanel) {
          tttPanel.hidden = false;
          const cells = res.cells || [];
          tttPanel.querySelectorAll('.ttt-cell').forEach((btn) => {
            const c = cells[Number(btn.dataset.cell)] || 0;
            btn.textContent = c === 1 ? '✕' : (c === 2 ? '◯' : '');
            btn.disabled = !res.human || c !== 0 || res.turn !== 2;
          });
          const info = document.getElementById('ttt-info');
          if (info) info.textContent = res.human ? (res.turn === 2 ? 'Твой ход (◯): кликни свободную клетку' : 'Ход Baddle (✕) — смотрит глазом…') : 'Авто-игра: Baddle (✕) против бота (◯)';
        }
      } else {
        if (tttPanel) tttPanel.hidden = true;
        if (res.mode === 'dot' && res.stats) {
          extra = ` · ${res.stats.phase || ''} · приездов: ${res.stats.arrivals || 0} · ударов: ${res.stats.blows || 0}`;
        } else if (res.mode === 'room') {
          const s = res.stats;
          extra = ' · ' + (s.body_s || 0).toFixed(1) + ' с мира';
          if (s.wall_hz) {
            extra += ' · физика ' + s.wall_hz + ' Гц';
            if (s.target_hz && s.wall_hz < s.target_hz) extra += ' из ' + s.target_hz;
          }
          if (res.pace === 'lockstep') extra += ' · пошагово';
          if (s.interval_s) extra += ' · между кадрами ' + s.interval_s.toFixed(1) + ' с';
          if (s.pending != null) {
            extra += ' · в очереди ' + s.pending + ' · зрительных проходов ' + s.recognitions + ' · команд ' + s.commands;
            if (s.ignitions != null) extra += ' · зажиганий ' + s.ignitions + ' · цепочек ' + s.episodes;
          }
          extra += ' · касаний руки ' + (s.touches || 0) + ' · коррекций MM ' + (s.updates || 0);
          const p = res.stats.prediction;
          if (p) extra += ' · ошибка ' + p.error.toFixed(3) + ' при изменении ' + p.observed.toFixed(3);
          extra += ' · ' + (res.web ? 'Википедия доступна' : 'офлайн');
        }
      }
      if (status) status.textContent = (res.mode === 'room' ? 'Baddle World' : (srvState.say || '🏎 субстрат едет')) + extra +
        (res.error ? ' · ошибка: ' + res.error : (res.running ? '' : ' · завершён'));
    } catch (e) { /* keep polling */ }
  }, 500);
}
async function stopServerDrive() {
  if (srvState.pollId) { clearInterval(srvState.pollId); srvState.pollId = null; }
  srvState.on = false;
  try {
    const r = await fetch('/api/sim/drive/stop', { method: 'POST' });
    rewindPanel.update(await r.json());
  } catch (e) { /* already down */ }
  const status = document.getElementById('cam-status'); if (status) status.textContent = 'остановлено';
  const strm = document.getElementById('drive-stream'); if (strm) { strm.style.display = 'none'; }   // the fetch loop exits on srvState.on=false + revokes its blob
}

// AUTO-ATTACH: a session the USER started elsewhere (API, a probe, an earlier tab) keeps running
// server-side — the tab hooks its view up on sight instead of sitting empty. Gated to the «Действия»
// tab being open (no background polling).
setInterval(async () => {
  if (srvState.on || !driveTabActive()) return;
  try {
    const res = await (await fetch('/api/sim/drive/state')).json();
    if (res && res.ok && res.running) attachServerDriveView();
    else if (res && res.mode === 'room') rewindPanel.update(res);
  } catch (e) { /* server quiet */ }
}, 3000);

// ⊙⊙ ИСТОЧНИК ВЫБИРАЕТСЯ ОДНОЙ СТРОКОЙ КНОПОК, И КАЖДАЯ НАЗВАНА ПО ИСТОЧНИКУ, А НЕ ПО ДЕЙСТВИЮ.
//    Прежде «поехать» скрывало выбор мира (это был MetaDrive), рядом стояли «CARLA» галочкой и
//    «запись» кнопкой, а камера с видео жили в ДРУГОЙ вкладке — то есть один и тот же вход был
//    разложен по четырём разным местам в двух формах. Вход один; это способы его подать.
const SOURCES = {
  'src-room':      { body: { source: 'world' },                        say: 'Baddle World' },
  'src-ttt':       { body: { source: 'ttt', human: false },            say: 'крестики-нолики (авто)' },
  'src-ttt-human': { body: { source: 'ttt', human: true },             say: 'игра с Baddle (ты — ◯)' },
  'src-dot':       { body: { source: 'dot' },                          say: 'точка (рука)' },
  'src-camera':    { body: { source: 'camera' },                       say: 'живая стереопара' },
  'src-carla':     { body: {},                                         say: 'CARLA' },
};
document.querySelectorAll('.ttt-cell').forEach((btn) => {
  btn.addEventListener('click', async () => {
    try {
      await fetch('/api/sim/ttt/move', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cell: Number(btn.dataset.cell) }),
      });
    } catch (e) {}
  });
});
const tttResetBtn = document.getElementById('ttt-reset');
if (tttResetBtn) {
  tttResetBtn.addEventListener('click', async () => {
    try {
      await fetch('/api/sim/ttt/move', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reset: true }),
      });
    } catch (e) {}
  });
}
Object.keys(SOURCES).forEach((id) => {
  const b = document.getElementById(id);
  if (!b) return;
  b.addEventListener('click', () => startSource(id));
});
const srcStopBtn = document.getElementById('src-stop');
if (srcStopBtn) srcStopBtn.addEventListener('click', () => { stopServerDrive(); });

async function startSource(id, fork = false) {
  const src = SOURCES[id];
  if (!src) return;
  if (srvState.on) await stopServerDrive();
  const status = document.getElementById('cam-status');
  if (status) status.textContent = src.say + ' — запускаю…';
  Object.keys(SOURCES).forEach(k => {
    const b = document.getElementById(k);
    if (b) b.classList.toggle('primary', k === id);
  });
  srvState.say = src.say;                       // подпись состояния — имя ИСТОЧНИКА, не действия
  const body = id === 'src-room' ? {
    ...src.body,
    spawn: document.getElementById('world-site').value,
    pace: document.getElementById('world-pace').value,
    fork,
  } : src.body;
  await startServerDrive({ body, say: src.say });
}

(() => {
  const field = key => document.getElementById('world-' + key);
  const status = field('result'), list = field('list');
  let busy = false;
  const request = async (path, body) => {
    const response = await fetch('/api/sim/world/' + path, body ? {
      method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)
    } : {cache:'no-store'});
    const data = await response.json();
    if (!data.ok) throw new Error(data.error);
    return data;
  };
  async function perform(task) {
    if (busy) return;
    busy = true;
    field('fork').disabled = field('save').disabled = true;
    try {
      await task();
      const { names } = await request('branches');
      list.replaceChildren(...names.map(name => new Option(
        name.replace(/^(....)(..)(..)-(..)(..)(..)-(.{4}).*/, '$3.$2.$1  $4:$5:$6 · $7'), name)));
      if (!names.length) list.add(new Option('Нет сохранений', ''));
    } catch (e) {
      status.textContent = e.message;
    } finally {
      field('fork').disabled = !list.value;
      field('save').disabled = busy = false;
    }
  }
  field('branches').ontoggle = () => { if (field('branches').open) perform(async () => {}); };
  field('save').onclick = () => perform(async () => {
    status.textContent = 'Сохраняю город и память…';
    await request('branches', {});
    status.textContent = 'Точка сохранена.';
  });
  field('fork').onclick = () => perform(async () => {
    const name = list.value;
    status.textContent = 'Сохраняю текущую жизнь и загружаю выбранную…';
    await stopServerDrive();
    const { backup } = await request('restore', {name});
    status.textContent = 'Текущая жизнь сохранена в ' + backup + '.';
    field('site').value = 'continue';
    await startSource('src-room', true);
  });
})();


// ── SSE event bus — the substrate pushes events (thought); subscribers handle
// each kind via eventBus.on(kind, fn). Auto-reconnects через browser EventSource retry hint от server.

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
      // Surface the clear ack briefly в the pending slot.
      const slot = document.getElementById('response-meta-slot');
      if (slot) slot.textContent = '🗑 память очищена';
      if (typeof loadChatThread === 'function') loadChatThread();
    }
  });
}


const loadLlmBtn = document.getElementById('cfg-load-llm');
if (loadLlmBtn) loadLlmBtn.addEventListener('click', loadLlmModels);

// ── Книга — текст в волновую (/api/book/feed) ─────────────────────────────

async function feedBookText() {
  const textEl = document.getElementById('book-text');
  const sourceEl = document.getElementById('book-source');
  const statusEl = document.getElementById('book-status');
  const text = (textEl?.value || '').trim();
  if (!text) { statusEl.textContent = '⚠ empty text'; return; }
  const source = (sourceEl?.value || '').trim() || 'book';
  statusEl.textContent = 'читаю…';
  try {
    const r = await fetch('/api/book/feed', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, source}),
    });
    const d = await r.json();
    if (d.ok) {
      statusEl.textContent = `✓ готово — «${source}»`;
      textEl.value = '';
    } else {
      statusEl.textContent = '⚠ ' + (d.error || 'failed');
    }
  } catch (e) {
    statusEl.textContent = '⚠ ' + e.message;
  }
}

const bookFeedBtn = document.getElementById('book-feed-btn');
if (bookFeedBtn) bookFeedBtn.addEventListener('click', feedBookText);

// fb2 (FictionBook XML) → plain paragraphs: text of <p> inside <body> (skips
// <description> metadata + <binary> images). Namespace-agnostic via localName.
function fb2ToParagraphs(xmlStr) {
  let doc;
  try { doc = new DOMParser().parseFromString(xmlStr, 'application/xml'); }
  catch (e) { return null; }
  if (!doc || doc.getElementsByTagName('parsererror').length) return null;
  const paras = [];
  for (const el of doc.getElementsByTagName('*')) {
    if (el.localName !== 'body') continue;
    for (const p of el.getElementsByTagName('*')) {
      if (p.localName !== 'p') continue;
      const t = (p.textContent || '').replace(/\s+/g, ' ').trim();
      if (t.length >= 3) paras.push(t);
    }
  }
  return paras;
}

// Markdown → paragraphs (.md books). Light strip: drop fence markers (keep the
// equations inside), peel heading / list / quote markers, inline code, link URLs —
// the substrate ingests the PROSE, not the markup.
function mdToParagraphs(raw) {
  return raw
    .replace(/^```.*$/gm, '')                    // code-fence markers (content kept)
    .split(/\n\s*\n/)
    .map(b => b
      .replace(/^#{1,6}\s+/gm, '')               // headings
      .replace(/^>\s?/gm, '')                    // blockquotes
      .replace(/^\s*[-*+]\s+/gm, '')             // bullets
      .replace(/^\s*\d+\.\s+/gm, '')             // ordered lists
      // ⊗⊗ У СТРОКИ ТАБЛИЦЫ И У `**` НЕТ МАРКЕРА НАЧАЛА СТРОКИ, поэтому правила выше их не
      //    касались, и разметка доезжала до памяти дословно: субстрат вспоминал «| | Память
      //    (3 органа) | гиппокамп · неокортекс · кора |» как собственное знание о себе.
      //    Таблица не выбрасывается — она несёт настоящее; строка становится прозой.
      .replace(/^[ \t]*\|[ \t|:-]*\|[ \t]*$/gm, '')                   // строка-разделитель
      .replace(/^[ \t]*\|(.+)\|[ \t]*$/gm,                            // строка таблицы
        (_m, row) => row.split('|').map(c => c.trim()).filter(Boolean).join(' — '))
      .replace(/`([^`]+)`/g, '$1')               // inline code
      .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')   // links → text
      .replace(/\*\*([^*]+)\*\*/g, '$1')         // bold
      .replace(/(?<![\wа-яА-Я])__([^_]+)__(?![\wа-яА-Я])/g, '$1')     // bold via underscores
      .replace(/\s+/g, ' ').trim())
    .filter(p => p.length >= 3);
}

// Load a book file → parse → LIVE it through the wave straight away, in batches —
// no textarea middleman. .fb2 = FictionBook XML; .md = its prose (mdToParagraphs); .txt = paragraphs
// split on blank lines. source label = the typed label, else the filename (stem). Progress shown in #book-status.
async function feedBookFile(file) {
  const statusEl = document.getElementById('book-status');
  const sourceEl = document.getElementById('book-source');
  const stem = file.name.replace(/\.[^/.]+$/, '').trim() || 'book';
  const source = (sourceEl?.value || '').trim() || stem;
  if (statusEl) statusEl.textContent = `↓ читаю ${file.name}…`;
  let paras;
  try {
    const raw = await file.text();
    if (/\.fb2$/i.test(file.name) || raw.trimStart().startsWith('<?xml')) {
      paras = fb2ToParagraphs(raw);
      if (!paras) { if (statusEl) statusEl.textContent = '⚠ не удалось разобрать fb2'; return; }
    } else if (/\.md$/i.test(file.name)) {
      paras = mdToParagraphs(raw);
    } else {
      paras = raw.split(/\n\s*\n/).map(p => p.replace(/\s+/g, ' ').trim())
                 .filter(p => p.length >= 3);
    }
  } catch (e) {
    if (statusEl) statusEl.textContent = '⚠ ' + (e && e.message || String(e));
    return;
  }
  if (!paras.length) { if (statusEl) statusEl.textContent = '⚠ пусто'; return; }
  const BATCH = 15;  // paragraphs per call — ingest is heavy (appraisal per fragment)
  for (let i = 0; i < paras.length; i += BATCH) {
    const chunk = paras.slice(i, i + BATCH).join('\n\n');
    if (statusEl) statusEl.textContent = `читаю «${source}»…`;
    try {
      const r = await fetch('/api/book/feed', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text: chunk, source, max_sentences: 400}),
      });
      const d = await r.json();
      if (!d.ok) { if (statusEl) statusEl.textContent = '⚠ ' + (d.error || 'failed'); return; }
    } catch (e) {
      if (statusEl) statusEl.textContent = '⚠ ' + (e && e.message || String(e));
      return;
    }
  }
  if (statusEl) statusEl.textContent = `✓ готово — «${source}»`;
}

const bookFileBtn = document.getElementById('book-file-btn');
const bookFileInput = document.getElementById('book-file');
if (bookFileBtn && bookFileInput) {
  bookFileBtn.addEventListener('click', () => bookFileInput.click());
  bookFileInput.addEventListener('change', async (e) => {
    for (const file of Array.from(e.target.files || [])) await feedBookFile(file);   // по очереди, книга за книгой
    bookFileInput.value = '';  // reset so the same files can be re-loaded
  });
}

// Tab nav wiring
document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => selectTab(btn.dataset.tab));
});

// Tool flyout [+] — one popover left of send. The buttons keep their own handlers
// (data-open-modal); this only toggles the popover's visibility.
(() => {
  const btn = document.getElementById('tool-flyout-btn');
  const fly = document.getElementById('tool-flyout');
  if (!btn || !fly) return;
  const close = () => { fly.setAttribute('hidden', ''); btn.classList.remove('open'); };
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    const willOpen = fly.hasAttribute('hidden');
    fly.toggleAttribute('hidden', !willOpen);
    btn.classList.toggle('open', willOpen);
  });
  // Close after picking a modal.
  fly.querySelectorAll('[data-open-modal]').forEach((b) => b.addEventListener('click', close));
  // Close on outside click.
  document.addEventListener('click', (e) => {
    if (fly.hasAttribute('hidden')) return;
    if (fly.contains(e.target) || e.target === btn) return;
    close();
  });
})();


// Settings popups (Igor pt #2) — V1-style: launcher-кнопки открывают
// per-topic модалки. loadConfig/refreshLlmStatus при открытии LLM-попапа.
document.querySelectorAll('[data-settings-open]').forEach(btn => {
  btn.addEventListener('click', () => {
    const id = btn.getAttribute('data-settings-open');
    const m = document.getElementById(id);
    if (!m) return;
    m.removeAttribute('hidden');
    if (id === 'settings-state-modal' && typeof refreshSaveStatus === 'function') {
      refreshSaveStatus();   // populate the session list fresh on open
    }
    if (id === 'settings-llm-modal') {
      // Auto-populate the model dropdown from the live server so the user can actually
      // pick one (Igor п3/п4) — it was empty until «Load» was clicked, so save would
      // send an empty model.
      Promise.resolve(loadConfig()).then(() => {
        if (typeof loadLlmModels === 'function') loadLlmModels();
      });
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

// Generic modal open (Igor #1/#2) — кнопка «Загрузить» в Assistant.
document.querySelectorAll('[data-open-modal]').forEach(btn => {
  btn.addEventListener('click', () => {
    const id = btn.getAttribute('data-open-modal');
    const m = document.getElementById(id);
    if (!m) return;
    m.removeAttribute('hidden');
  });
});
