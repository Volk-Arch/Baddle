const saveSoulBtn = document.getElementById('save-soul');
if (saveSoulBtn) saveSoulBtn.addEventListener('click', saveSoul);

// ── Audio toggle + volume ────────────────────────────────────────────────

async function toggleAudio() {
  const btn = document.getElementById('audio-toggle');
  const icon = document.getElementById('audio-icon');
  if (!btn) return;
  // The toggle controls the SUBSTRATE'S VOICE (playSubstrateVoice reads the is-on class).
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

// audio-volume slider value is read live by playSubstrateVoice — no binding needed here.

// ── Microphone input → the ear ───────────────────────────────────────────
//
// getUserMedia → ScriptProcessor → every 4096-sample block goes over the
// /ws/audio WebSocket at 22050 Hz; the substrate hears the continuous stream.

const micState = {
  stream: null, ctx: null, analyser: null, source: null,
  proc: null, vuId: null, running: false,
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
    // 22050 so the continuous capture is already at the cochlear rate (no resample
    // seams). Falls back to the device rate if the browser ignores the hint.
    try { micState.ctx = new Ctor({ sampleRate: 22050 }); }
    catch (e) { micState.ctx = new Ctor(); }
    micState.source = micState.ctx.createMediaStreamSource(micState.stream);
    micState.analyser = micState.ctx.createAnalyser();
    // 4096 samples ≈ 90ms at 44.1k — enough для 2+ cycles at 80 Hz F0.
    micState.analyser.fftSize = 4096;
    micState.source.connect(micState.analyser);
    // Analyser only (the VU meter) — the mic feeds the substrate over the WebSocket below.

    const buffer = new Float32Array(micState.analyser.fftSize);
    const vuEl = document.getElementById('mic-vu');
    if (vuEl) vuEl.removeAttribute('hidden');
    // VU meter — fast RMS read at 12Hz keeps indicator responsive
    micState.vuId = setInterval(() => {
      micState.analyser.getFloatTimeDomainData(buffer);
      let sumSq = 0;
      for (let i = 0; i < buffer.length; i++) sumSq += buffer[i] * buffer[i];
      const rms = Math.sqrt(sumSq / buffer.length);
      const dbPct = Math.max(0, Math.min(100, (Math.log10(rms + 1e-6) + 3) * 50));
      if (vuEl) vuEl.style.setProperty('--vu', dbPct.toFixed(1) + '%');
    }, 80);
    // WebSocket — continuous mic stream: ~5 blocks/s → substrate hears spectral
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
    // Continuous capture — ScriptProcessor delivers EVERY sample in order, no gaps
    // (the analyser was 100 ms snapshots — кусочки that hurt vosk + the voice portrait).
    // NOT echo-gated: baddle HEARS its own voice (biological — the brain hears itself,
    // its inner voice); the BACKEND recognises self (efference copy + voice portrait)
    // and doesn't react to it, rather than muting the ear.
    let sendCount = 0;
    micState.proc = micState.ctx.createScriptProcessor(4096, 1, 1);
    micState.proc.onaudioprocess = (ev) => {
      if (!micState.ws || micState.ws.readyState !== 1) return;
      const data = ev.inputBuffer.getChannelData(0);   // 4096 @ 22050, contiguous
      try {
        micState.ws.send(new Float32Array(data).buffer);
        sendCount++;
        if (sendCount % 5 === 0) {                      // ~1 s at ~5 blocks/s
          btn.classList.add('is-sending');
          setTimeout(() => btn.classList.remove('is-sending'), 180);
        }
      } catch (e) { /* skip frame */ }
    };
    micState.source.connect(micState.proc);
    micState.proc.connect(micState.ctx.destination);    // keep the node alive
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
  if (micState.proc) {
    try { micState.proc.disconnect(); } catch (e) {}
    micState.proc.onaudioprocess = null; micState.proc = null;
  }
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

// MOTOR gauges — the server-drive viewer's renderer: wheel angle, throttle/brake bar, speed.
// `wheel` is the held wheel ANGLE (not the raw force command), `speed` null hides the bar.
function _updateMotorGauges(wheel, throttle) {
  const cm = document.getElementById('cam-motor'); if (cm) cm.style.display = 'block';
  const ms = document.getElementById('mot-steer'); if (ms) ms.style.left = 'calc(' + (50 + Math.max(-1, Math.min(1, wheel)) * 46) + '% - 1.5px)';
  const stx = document.getElementById('mot-steer-txt'); if (stx) stx.textContent = Math.abs(wheel) < 0.05 ? 'прямо' : (wheel < 0 ? 'влево ' : 'вправо ') + Math.abs(wheel).toFixed(2);
  // centre-split like the wheel (Igor: одной полосой сложно следить): right of centre = газ (blue),
  // left of centre = тормоз (red); the bar grows OUT from the middle in the pedal's direction.
  const mt = document.getElementById('mot-throttle');
  if (mt) {
    const half = Math.min(50, Math.abs(throttle) * 50);
    mt.style.width = half + '%';
    mt.style.left = throttle < 0 ? (50 - half) + '%' : '50%';
    mt.style.background = throttle < 0 ? '#e07a7a' : '#85B7EB';
  }
  const ttx = document.getElementById('mot-throttle-txt'); if (ttx) ttx.textContent = throttle < -0.02 ? 'тормоз ' + Math.abs(throttle).toFixed(2) : throttle > 0.02 ? 'газ ' + throttle.toFixed(2) : '—';
}

// ── SERVER drive — the world↔substrate loop lives in the SERVER process (process/drive_runner);
// the browser is a VIEWER: poll /api/sim/drive/state ~2Гц, draw the POV jpeg, feed the gauges.
// No frames cross HTTP in the control loop — the audit measured that transport stole ~390ms
// of every 503ms browser-driven frame. Водит всегда субстрат.
const srvState = { on: false, pollId: null, say: '' };
// The drive VIEW is a viewer's cost: 30fps POV + field + state polling. Pull frames ONLY while the
// user is actually looking at the «Действия» tab (and the page is visible) — off-tab it idles, so a
// server-side session (esp. the substrate's own autonomous ride) never floods the browser in the
// background. Igor 2026-07-12: the tab «захлёбывалось» because it streamed a ride nobody opened.
function driveTabActive() {
  // ⊗ ЗДЕСЬ СТОЯЛО ИМЯ СНЕСЁННОГО АКТА. Вождение и зрение сведены в один акт «глаз», и гейт,
  //   сравнивавший с `'drive'`, стал ложным ВСЕГДА: прогон шёл, кадр отдавался (200, 136 КБ), а
  //   тянущая петля не запускалась ни разу — картинки «что видит» не было при исправном тракте.
  return (typeof currentTab !== 'undefined' && currentTab === 'drive'
          && (typeof currentAct === 'undefined' || currentAct === 'eye')     // на чужом действии не тянем
          && document.visibilityState === 'visible');
}
// Связанные данные — data-bar показывает ОДИН вид за раз в своей панели; клик по активному чипу
// закрывает. Выбор переживает перезагрузку. activeView[bar] = текущий вид; поллер поля гейтится им.
const activeView = {};
function _setView(bar, name) {
  const key = bar.dataset.bar;
  activeView[key] = name || '';
  try { localStorage.setItem('baddleView_' + key, activeView[key]); } catch (e) {}
  bar.querySelectorAll('.data-chip').forEach(c => c.classList.toggle('active', c.dataset.view === activeView[key]));
  const panel = bar.closest('.act-panel');
  if (panel) panel.querySelectorAll('.data-view').forEach(v => v.toggleAttribute('hidden', v.dataset.view !== activeView[key]));
}
document.querySelectorAll('.data-bar').forEach((bar) => {
  bar.querySelectorAll('.data-chip').forEach(c =>
    c.addEventListener('click', () => _setView(bar, activeView[bar.dataset.bar] === c.dataset.view ? '' : c.dataset.view)));
  let v = ''; try { v = localStorage.getItem('baddleView_' + bar.dataset.bar) || ''; } catch (e) {}
  activeView[bar.dataset.bar] = v;
  if (v) _setView(bar, v);
});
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
  // ПОЛЕ — «о чём думает»: сопряжённый глаза рисует стоячее поле (~0.3 с) — тянем раз в секунду, только пока вид открыт.
  const fld = document.getElementById('cam-field');
  if (fld) {
    (async () => {
      while (srvState.on) {
        const rv = document.querySelector('.data-view[data-view="recall"]');
        if (!driveTabActive() || !rv || rv.hasAttribute('hidden')) { await new Promise((res) => setTimeout(res, 600)); continue; }
        try {
          const r = await fetch('/api/sim/drive/field.jpg?t=' + Date.now());
          if (r.ok) {
            const url = URL.createObjectURL(await r.blob());
            const old = fld.src; fld.src = url;
            if (old && old.startsWith('blob:')) URL.revokeObjectURL(old);
          }
        } catch (e) { /* keep trying */ }
        await new Promise((res) => setTimeout(res, 900));
      }
      if (fld.src && fld.src.startsWith('blob:')) { URL.revokeObjectURL(fld.src); fld.src = ''; }
    })();
  }
  // the poll carries ONLY the gauges at a comfortable 2Hz (the picture comes over its own stream).
  // ⊗⊗ `status` НЕ БЫЛО В ЭТОЙ ОБЛАСТИ ВИДИМОСТИ, И `catch` ЭТО ГЛОТАЛ. Опрос живёт в
  //    `attachServerDriveView`, а элемент состояния брался в `startServerDrive` — на каждом тике
  //    тело падало `ReferenceError`, глушитель молчал, и подпись навсегда застывала на «запускаю…».
  //    Прогон при этом шёл исправно, поэтому со стороны выглядело как «просто не обновляется».
  const status = document.getElementById('cam-status');
  srvState.pollId = setInterval(async () => {
    if (!driveTabActive()) return;                         // off-tab → skip the gauge poll too
    try {
      const res = await (await fetch('/api/sim/drive/state')).json();
      if (!res.ok) return;
      // ⊙ ПАРА ПОКАЗЫВАЕТСЯ ПРИ СЕРВЕРНОМ ИСТОЧНИКЕ — у симулятора, записи и стереокамеры,
      //   то есть ровно у тех источников, ради которых контракт и заводился.
      if (res.paired !== undefined && res.paired !== null) showPairState(!!res.paired);
      if (status) status.textContent = (srvState.say || '🏎 субстрат едет') + ' · ' +
        (res.world_fps ? 'мир ' + Math.round(res.world_fps) + 'fps · решения ' : '') +
        (res.wall_hz || 0) + ' Гц · тик ' + Math.round(res.proc_ms || 0) + 'ms' +
        (res.error ? ' · ошибка: ' + res.error : (res.running ? '' : ' · завершён'));
      if (res.motor) _updateMotorGauges(res.motor.steer, res.motor.throttle);
    } catch (e) { /* keep polling */ }
  }, 500);
}
async function stopServerDrive() {
  if (srvState.pollId) { clearInterval(srvState.pollId); srvState.pollId = null; }
  srvState.on = false;
  try { await fetch('/api/sim/drive/stop', { method: 'POST' }); } catch (e) { /* already down */ }
  const status = document.getElementById('cam-status'); if (status) status.textContent = 'остановлено';
  const cm = document.getElementById('cam-motor'); if (cm) cm.style.display = 'none';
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
  } catch (e) { /* server quiet */ }
}, 3000);

// ⊙⊙ ИСТОЧНИК ВЫБИРАЕТСЯ ОДНОЙ СТРОКОЙ КНОПОК, И КАЖДАЯ НАЗВАНА ПО ИСТОЧНИКУ, А НЕ ПО ДЕЙСТВИЮ.
//    Прежде «поехать» скрывало выбор мира (это был MetaDrive), рядом стояли «CARLA» галочкой и
//    «запись» кнопкой, а камера с видео жили в ДРУГОЙ вкладке — то есть один и тот же вход был
//    разложен по четырём разным местам в двух формах. Вход один; это способы его подать.
const SOURCES = {
  'src-camera':    { body: { source: 'camera' },                      say: 'живая стереопара' },
  'src-carla':     { body: {},                                         say: 'CARLA' },
  'src-record':    { body: { source: 'record' },                      say: 'запись' },
};
Object.keys(SOURCES).forEach((id) => {
  const b = document.getElementById(id);
  if (!b) return;
  b.addEventListener('click', () => startSource(id));
});
const srcStopBtn = document.getElementById('src-stop');
if (srcStopBtn) srcStopBtn.addEventListener('click', () => { stopServerDrive(); });

async function startSource(id) {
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
  await startServerDrive({ body: src.body, say: src.say });
}


// ── Push-to-talk — speak WORDS to baddle (vosk transcribes → grounded reply) ──
//
// The mic button (🎙) feeds the substrate raw audio (timbre/resonance, continuous).
// This (🗣) is a SPOKEN TURN: hold, say a phrase, release → the whole utterance goes
// to /api/voice/listen, which decodes the words (vosk, the word-teacher), reads the
// speaker's voice-identity, and replies through the SAME grounded path typed text
// takes — then the reply is spoken back (Piper). Captures raw PCM via Web Audio so
// the backend gets a clean utterance (not the downsampled resonance stream).
const talkState = { ctx: null, stream: null, node: null, src: null, chunks: [], recording: false };

async function startTalk() {
  if (talkState.recording) return;
  const btn = document.getElementById('talk-toggle');
  try {
    talkState.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true },
    });
    const Ctor = window.AudioContext || window.webkitAudioContext;
    talkState.ctx = new Ctor();
    talkState.src = talkState.ctx.createMediaStreamSource(talkState.stream);
    talkState.node = talkState.ctx.createScriptProcessor(4096, 1, 1);
    talkState.chunks = [];
    talkState.node.onaudioprocess = (e) => {
      talkState.chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    };
    talkState.src.connect(talkState.node);
    talkState.node.connect(talkState.ctx.destination);
    talkState.recording = true;
    if (btn) { btn.classList.add('is-recording'); btn.title = 'Слушаю… отпусти, когда скажешь'; }
  } catch (e) {
    if (btn) { btn.classList.add('is-error'); btn.title = 'Ошибка микрофона: ' + e.message; }
    console.error('talk start failed', e);
  }
}

async function stopTalk() {
  if (!talkState.recording) return;
  talkState.recording = false;
  const btn = document.getElementById('talk-toggle');
  const sr = talkState.ctx ? talkState.ctx.sampleRate : 48000;
  try { talkState.node && talkState.node.disconnect(); } catch (e) {}
  try { talkState.src && talkState.src.disconnect(); } catch (e) {}
  try { talkState.stream && talkState.stream.getTracks().forEach(t => t.stop()); } catch (e) {}
  try { talkState.ctx && talkState.ctx.close(); } catch (e) {}
  if (btn) { btn.classList.remove('is-recording'); btn.title = 'Говорить с baddle — нажми и держи, скажи фразу, отпусти'; }
  // Assemble the captured PCM.
  const len = talkState.chunks.reduce((a, c) => a + c.length, 0);
  if (len < sr * 0.25) { talkState.chunks = []; return; }   // too short — a click, not speech
  const buf = new Float32Array(len);
  let off = 0;
  for (const c of talkState.chunks) { buf.set(c, off); off += c.length; }
  talkState.chunks = [];
  if (btn) btn.classList.add('is-thinking');
  try {
    const r = await fetch('/api/voice/listen', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ waveform: Array.from(buf), sr }),
    });
    const d = await r.json();
    if (d && d.reply) {
      if (typeof loadChatThread === 'function') loadChatThread();
      if (typeof playSubstrateVoice === 'function') playSubstrateVoice(d.reply);
    }
  } catch (e) {
    console.error('talk send failed', e);
  } finally {
    if (btn) btn.classList.remove('is-thinking');
  }
}

const talkBtn = document.getElementById('talk-toggle');
if (talkBtn) {
  // Press-and-hold (mouse + touch). Release anywhere ends the turn.
  talkBtn.addEventListener('mousedown', (e) => { e.preventDefault(); startTalk(); });
  document.addEventListener('mouseup', () => { if (talkState.recording) stopTalk(); });
  talkBtn.addEventListener('touchstart', (e) => { e.preventDefault(); startTalk(); }, { passive: false });
  talkBtn.addEventListener('touchend', (e) => { e.preventDefault(); stopTalk(); }, { passive: false });
}

// ── SSE event bus — the substrate pushes events (thought, listen_reply, chunk_named,
// heard_familiar_sound, voice_identity, …); subscribers handle each kind via
// eventBus.on(kind, fn). Auto-reconnects через browser EventSource retry hint от server.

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
      if (slot) slot.textContent = `🗑 очищено ${d.cleared}`;
      if (typeof loadChatThread === 'function') loadChatThread();
    }
  });
}

// Услышанное без слов — знакомый звук (process/sound_memory) и чей голос (core/voice_identity) —
// одной строкой под лентой, там же, где «baddle думает…».
function _sayHeard(label) {
  const slot = document.getElementById('response-meta-slot');
  if (slot) slot.textContent = label;
}
eventBus.on('heard_familiar_sound', (evt) => {
  const sim = (evt && typeof evt.similarity === 'number') ? Math.round(evt.similarity * 100) : null;
  _sayHeard(sim != null ? `🔊 знакомый звук · ${sim}%` : '🔊 знакомый звук');
});
eventBus.on('voice_identity', (evt) => {
  if (!evt) return;
  const prox = typeof evt.proximity === 'number' ? Math.round(evt.proximity * 100) : null;
  if (evt.familiar) _sayHeard(prox != null ? `🎙 свой голос · ${prox}%` : '🎙 свой голос');
  else if (evt.stranger) _sayHeard('🎙 незнакомый голос');
});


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

// Markdown → paragraphs for self-ingest. Light strip: drop fence markers (keep the
// equations inside), peel heading / list / quote markers, inline code, link URLs —
// the substrate ingests the PROSE of its own physics, not the markup.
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
// no textarea middleman. .fb2 = FictionBook XML; .txt = paragraphs split on blank
// lines. source label = the filename (stem). Progress shown in #book-status.
async function feedBookFile(file, opts = {}) {
  const statusEl = document.getElementById('book-status');
  const sourceEl = document.getElementById('book-source');
  const stem = file.name.replace(/\.[^/.]+$/, '').trim() || 'book';
  const source = opts.sourcePrefix ? opts.sourcePrefix + stem
    : ((sourceEl?.value || '').trim() || stem);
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
  let total = 0;
  for (let i = 0; i < paras.length; i += BATCH) {
    const chunk = paras.slice(i, i + BATCH).join('\n\n');
    const pct = Math.round((i / paras.length) * 100);
    if (statusEl) statusEl.textContent = `проживаю «${source}» — ${pct}% (+${total} фр.)…`;
    try {
      const r = await fetch('/api/book/feed', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text: chunk, source, max_sentences: 400}),
      });
      const d = await r.json();
      if (d.ok) total += d.count || 0;
      else { if (statusEl) statusEl.textContent = '⚠ ' + (d.error || 'failed'); return; }
    } catch (e) {
      if (statusEl) statusEl.textContent = '⚠ ' + (e && e.message || String(e));
      return;
    }
  }
  if (statusEl) statusEl.textContent = `✓ прожито ${total} фрагментов из «${source}»`;
  await refreshState();
}

const bookFileBtn = document.getElementById('book-file-btn');
const bookFileInput = document.getElementById('book-file');
if (bookFileBtn && bookFileInput) {
  bookFileBtn.addEventListener('click', () => bookFileInput.click());
  bookFileInput.addEventListener('change', async (e) => {
    const file = e.target.files && e.target.files[0];
    if (file) await feedBookFile(file);
    bookFileInput.value = '';  // reset so the same file can be re-loaded
  });
}

// Self-ingest — feed the substrate its OWN physics docs (.md); the source is prefixed `self:`.
const selfIngestBtn = document.getElementById('self-ingest-btn');
const selfIngestInput = document.getElementById('self-ingest-file');
if (selfIngestBtn && selfIngestInput) {
  selfIngestBtn.addEventListener('click', () => selfIngestInput.click());
  selfIngestInput.addEventListener('change', async (e) => {
    const files = Array.from(e.target.files || []);
    const statusEl = document.getElementById('book-status');
    for (let i = 0; i < files.length; i++) {
      if (statusEl) statusEl.textContent = `🧠 self-ingest ${i + 1}/${files.length}: ${files[i].name}…`;
      await feedBookFile(files[i], {sourcePrefix: 'self:'});
    }
    if (statusEl && files.length) statusEl.textContent = `✓ self-ingest: ${files.length} док(ов) прожито как self_physics`;
    selfIngestInput.value = '';  // reset so the same files can be re-loaded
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
