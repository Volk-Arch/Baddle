const saveSoulBtn = document.getElementById('save-soul');
if (saveSoulBtn) saveSoulBtn.addEventListener('click', saveSoul);

// ── Audio toggle + volume ────────────────────────────────────────────────

async function toggleAudio() {
  const btn = document.getElementById('audio-toggle');
  const icon = document.getElementById('audio-icon');
  if (!btn) return;
  // The toggle now controls SUBSTRATE'S VOICE (formant synth playback via
  // playSubstrateVoice). The legacy __baddleAudio ambient/mixer is gone —
  // user wanted only the voice. is-on class is the source of truth that
  // playSubstrateVoice reads. PERSISTED (Igor: «не говорит, хотя в настройках
  // включено» — the on-state silently reset on every page reload/restart).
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

// audio-volume slider value is read live by playSubstrateVoice — no binding
// needed here. The legacy mixer (audio-ch-voices/events/breath) was removed
// from the UI; ambient/event sounds are gone, only the substrate's own
// voice (via /api/voice/say) remains.

// Audio mixer toggle removed — sliders теперь live inline в Settings
// modal под секцией «Аудио каналы». `_bindMixerChannel` calls above
// still bind the same input ids; visibility handled by modal open/close.

// ── Microphone input → cortical audio slot [11, 19) ──────────────────────
//
// getUserMedia → AnalyserNode → downsample к ~512 samples → POST
// /api/sensor/audio каждые 600ms. Substrate hears prosody (energy +
// spectral features) через AudioPhaseAdapter. No raw audio stored —
// just 8 phase values по 6 features + 2 cross-terms.

const micState = {
  stream: null, ctx: null, analyser: null, source: null,
  proc: null, vuId: null, running: false,
  voiceMemoryCounter: 0,  // store phase snapshot каждые N POST cycles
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
    // Bigger window required для autocorrelation pitch detection на low
    // male voices (was 1024 = 23ms, missed everything below ~250 Hz).
    micState.analyser.fftSize = 4096;
    micState.source.connect(micState.analyser);
    // Analyser only. Mic feeds substrate via /api/sensor/audio POST loop;
    // playback paths: 🔁 (loopback diagnostic), 🪞 (wave-echo P1 replay),
    // both использовать stored audio clips, не real-time pass-through.

    const buffer = new Float32Array(micState.analyser.fftSize);
    const vuEl = document.getElementById('mic-vu');
    if (vuEl) vuEl.removeAttribute('hidden');
    let inFlight = false;
    // VU meter — fast RMS read at 12Hz keeps indicator responsive
    micState.vuId = setInterval(() => {
      micState.analyser.getFloatTimeDomainData(buffer);
      let sumSq = 0;
      for (let i = 0; i < buffer.length; i++) sumSq += buffer[i] * buffer[i];
      const rms = Math.sqrt(sumSq / buffer.length);
      const dbPct = Math.max(0, Math.min(100, (Math.log10(rms + 1e-6) + 3) * 50));
      if (vuEl) vuEl.style.setProperty('--vu', dbPct.toFixed(1) + '%');
    }, 80);
    // WebSocket — continuous mic stream. Replaces 600ms POST loop с persistent
    // connection. ~10Hz sample push (every 100ms) → substrate hears spectral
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

// ── «Глаз субстрата» popup — streaming vision: object outline + hierarchy ──
//
// 👁 opens a floating window: live camera with the SEGMENTED object outlined
// (the substrate draws what it separated by motion), the scene>object>parts
// hierarchy live, and room for visual thinking. getUserMedia → 128×96 → POST
// /api/sensor/video каждые ~180ms; the bbox + tree come back per frame.

const camState = { stream: null, video: null, loopId: null, running: false, inFlight: false, bbox: null, sim: null, simRAF: null };
const CAM_ROLE_COL = {
  container: ['#163a30', '#5DCAA5'], centre: ['#15314f', '#85B7EB'], periphery: ['#2a2a30', '#b4b2a9'],
};

function renderHierarchy(tree, spatial, describe) {
  const host = document.getElementById('cam-hierarchy');
  if (!host) return;
  host.innerHTML = '';
  function node(d, lvl) {
    const wrap = document.createElement('div');
    wrap.style.cssText = 'margin-left:' + (lvl ? 14 : 0) + 'px;' +
      (lvl ? 'border-left:1px solid #33343c;padding-left:10px;' : '');
    const row = document.createElement('div');
    row.style.cssText = 'display:flex;align-items:center;gap:7px;padding:3px 0;';
    const col = CAM_ROLE_COL[d.role] || CAM_ROLE_COL.periphery;
    const label = d.kind === 'scene' ? 'сцена'
      : d.kind === 'object' ? ((d.label || ('объект #' + d.id)) + (d.tracked ? ' · трекается' : ''))
      : ('часть #' + d.id);
    const star = (d.star != null) ? ('star ' + d.star) : '';
    row.innerHTML = '<span style="color:#e6e6ea;">' + label + '</span>' +
      '<span style="font-size:11px;padding:1px 7px;border-radius:9px;background:' + col[0] +
      ';color:' + col[1] + ';">' + d.role + '</span>' +
      '<span style="font-size:11px;color:#74747c;">' + star + '</span>';
    wrap.appendChild(row);
    (d.children || []).forEach((k) => wrap.appendChild(node(k, lvl + 1)));
    return wrap;
  }
  host.appendChild(node(tree, 0));
  // «что где» — the scene's spatial layout, read from the grid field (SpatialMap.relation): shown when
  // ≥2 recognised objects share the scene, so the panel carries the LAYOUT, not just the parts tree.
  if (spatial && spatial.length) {
    const sp = document.createElement('div');
    sp.style.cssText = 'margin-top:8px;padding-top:7px;border-top:1px solid #33343c;font-size:12px;color:#9a9aa2;line-height:1.5;';
    sp.innerHTML = '<span style="color:#74747c;">где что:</span> ' + spatial.map(function (r) {
      const p = [r.horiz, r.vert, r.depth].filter(function (x) { return x && x !== '—'; }).join(' ');
      return '<span style="color:#c8c8d0;">' + r.b + '</span> ' + p + ' <span style="color:#74747c;">от</span> <span style="color:#c8c8d0;">' + r.a + '</span>';
    }).join('; ');
    host.appendChild(sp);
  }
  // «какое оно» — the foveal object's SPOKEN facets (colour/surface), + click-to-teach. The camera
  // click already focuses the object (POST /api/sensor/video `focus`); «научить» grounds the words.
  const dHost = document.createElement('div');
  dHost.style.cssText = 'margin-top:8px;padding-top:7px;border-top:1px solid #33343c;font-size:12px;line-height:1.6;';
  const dParts = (describe && Object.keys(describe).length)
    ? Object.entries(describe).map(function (e) { return '<span style="color:#74747c;">' + e[0] + ':</span> <span style="color:#c8c8d0;">' + e[1] + '</span>'; }).join(', ')
    : '<span style="color:#5a5a62;">свойства пока не выучены</span>';
  dHost.innerHTML = '<span style="color:#74747c;">какое оно:</span> ' + dParts + ' ';
  const tb = document.createElement('button');
  tb.textContent = 'научить';
  tb.style.cssText = 'margin-left:6px;font-size:11px;padding:1px 8px;border-radius:8px;border:1px solid #33343c;background:#15314f;color:#85B7EB;cursor:pointer;';
  tb.onclick = function () {
    const category = (prompt('что это? (Enter — пропустить)') || '').trim();
    const colour = (prompt('какого цвета?') || '').trim();
    const texture = (prompt('какая поверхность? (пушистое / гладкое …)') || '').trim();
    if (!category && !colour && !texture) return;
    fetch('/api/vision/teach', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ category: category, colour: colour, texture: texture }) })
      .then(function (r) { return r.json(); })
      .then(function (j) { if (j && j.ok) { tb.textContent = 'запомнил ✓'; setTimeout(function () { tb.textContent = 'научить'; }, 1500); } })
      .catch(function () {});
  };
  dHost.appendChild(tb);
  host.appendChild(dHost);
}

function _pluralObraz(n) {
  const a = n % 10, b = n % 100;
  if (a === 1 && b !== 11) return 'образ';
  if (a >= 2 && a <= 4 && (b < 10 || b >= 20)) return 'образа';
  return 'образов';
}

function renderThumbs(thumbs) {
  const box = document.getElementById('cam-recall');         // the right 16:9 image («о чём думает»)
  const metaBox = document.getElementById('cam-recall-meta'); // text + checkbox, below the previews
  if (!box || !metaBox) return;
  const current = thumbs && thumbs.find((t) => t.in_view);
  if (!current) {
    box.innerHTML = '<span style="font-size:12px;color:#5a5a62;">пока пусто</span>';
    metaBox.innerHTML = '<span style="font-size:12px;color:#5a5a62;">субстрат запомнит, что увидит</span>';
    return;
  }
  const remembered = thumbs.length;
  const hasRecon = !!current.recon;
  // HONEST default — the wave image the substrate actually holds (blurry, as memory is). The crisp
  // camera frame is an opt-in OVERLAY (a clarity hack, explicitly marked) — live sight is sharp, recall
  // is not. Toggle state persists in camState so the ~1Hz re-render doesn't reset it.
  const showCrisp = camState.crispOverlay || !hasRecon;
  box.innerHTML = '';
  box.style.border = '1px solid ' + (showCrisp ? '#caa24a' : '#2a6e4d');
  const img = document.createElement('img');
  img.src = showCrisp ? current.img : current.recon;
  img.style.cssText = 'width:100%;height:100%;object-fit:contain;';
  box.appendChild(img);
  metaBox.innerHTML = '';
  const title = document.createElement('div');
  title.textContent = camState.label ? ('образ: ' + camState.label) : ('образ объекта #' + current.id);
  title.style.cssText = 'font-size:13px;color:#dfe2ea;';
  const sub = document.createElement('div');
  sub.style.cssText = 'font-size:11px;margin-top:3px;color:' + (showCrisp ? '#caa24a' : '#7fb89a') + ';';
  sub.textContent = showCrisp ? 'точный кадр · наложение (хак для ясности)'
                              : 'волновой образ — как держит субстрат';
  const cnt = document.createElement('div');
  cnt.style.cssText = 'font-size:11px;color:#74747c;margin-top:3px;';
  cnt.textContent = 'в памяти ' + remembered + ' ' + _pluralObraz(remembered);
  metaBox.appendChild(title); metaBox.appendChild(sub); metaBox.appendChild(cnt);
  if (hasRecon) {
    const lbl = document.createElement('label');
    lbl.style.cssText = 'display:flex;align-items:center;gap:6px;font-size:11px;color:#9a9aa2;margin-top:7px;cursor:pointer;';
    const cb = document.createElement('input');
    cb.type = 'checkbox'; cb.checked = !!camState.crispOverlay;
    cb.addEventListener('change', () => { camState.crispOverlay = cb.checked; renderThumbs(thumbs); });
    lbl.appendChild(cb); lbl.appendChild(document.createTextNode('наложить точный кадр'));
    metaBox.appendChild(lbl);
  }
}

function renderSceneRecall(dataUrl) {                          // «о чём думает» = the whole SCENE the gaze built
  const box = document.getElementById('cam-recall');          // from saccades (a mosaic of fixation recons),
  const metaBox = document.getElementById('cam-recall-meta'); // not a single foveated object
  if (!box) return;
  box.innerHTML = '';
  box.style.border = '1px solid #2a6e4d';
  const img = document.createElement('img');
  img.src = dataUrl;
  img.style.cssText = 'width:100%;height:100%;object-fit:contain;';
  box.appendChild(img);
  if (metaBox) {
    metaBox.innerHTML = '<div style="font-size:13px;color:#dfe2ea;">сцена — где взгляд побывал</div>'
      + '<div style="font-size:11px;color:#7fb89a;margin-top:3px;">мозаика из саккад (волновой recall, L⊕ab)</div>';
  }
}

// MT motion-coherence layer — grey map where bright = neighbourhood moving together (a motion-defined
// form: text-in-flicker, invisible on a still frame), dark = incoherent noise. Only paints while its
// view is visible (offsetParent). The reading arc's входной слой, made watchable.
function renderCoherence(mc) {
  const cv = document.getElementById('coher-canvas');
  if (!cv || cv.offsetParent === null || !mc || !mc.cells) return;
  const { w, h, cells } = mc;
  const ctx = cv.getContext('2d');
  const img = ctx.createImageData(w, h);
  for (let i = 0; i < cells.length; i++) {
    const v = cells[i];                                  // 0..255 coherence
    img.data[i * 4] = v; img.data[i * 4 + 1] = v; img.data[i * 4 + 2] = Math.min(255, v + 20); img.data[i * 4 + 3] = 255;
  }
  const off = document.createElement('canvas'); off.width = w; off.height = h;
  off.getContext('2d').putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(off, 0, 0, cv.width, cv.height);
  const meta = document.getElementById('coher-meta');
  if (meta) meta.textContent = mc.present ? 'MT · форма в движении есть' : 'MT · согласованного движения нет';
}

// READING — the directional read-map (letters bright) with the fovea sweeping them in reading order.
// The scan is a left→right, top→bottom path of fixations, each sized to its row (a letter). A pulsing
// «current» fovea walks the path so the eye's sweep is watchable. The line below shows one slot per
// fixation grouped by row — placeholder glyphs until the letter-teacher lands (recognition is the next
// chunk); the POSITIONS + reading order are real now.
let _readPulse = 0;
function renderReading(rd) {
  const cv = document.getElementById('reading-canvas');
  if (!cv || cv.offsetParent === null || !rd || !rd.cells) return;
  const { w, h, cells, scan } = rd;
  const ctx = cv.getContext('2d');
  const off = document.createElement('canvas'); off.width = w; off.height = h;
  const img = off.getContext('2d').createImageData(w, h);
  for (let i = 0; i < cells.length; i++) {
    const v = cells[i];
    img.data[i * 4] = v; img.data[i * 4 + 1] = v; img.data[i * 4 + 2] = Math.min(255, v + 15); img.data[i * 4 + 3] = 255;
  }
  off.getContext('2d').putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.drawImage(off, 0, 0, cv.width, cv.height);
  // the fovea path — a circle per fixation, the «current» one (walking the sweep) brighter
  const cur = scan && scan.length ? (_readPulse++ % scan.length) : -1;
  (scan || []).forEach((f, k) => {
    const x = f.x * cv.width, y = f.y * cv.height, r = Math.max(4, f.r * cv.width);
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.strokeStyle = k === cur ? '#46e08a' : 'rgba(80,180,120,0.4)';
    ctx.lineWidth = k === cur ? 2.5 : 1;
    ctx.stroke();
  });
  const meta = document.getElementById('reading-meta');
  if (meta) meta.textContent = scan && scan.length ? ('веду по буквам · ' + scan.length + ' фиксаций') : 'ищу строки…';
  const line = document.getElementById('reading-line');
  if (line && scan) {                                    // the recognised glyphs (rd.line), «□» where unsure,
    const glyphs = (rd.line || '').split('');            // grouped into the scan's rows — reading order
    let s = '', lastRow = scan.length ? scan[0].row : 0;
    scan.forEach((f, k) => { if (f.row !== lastRow) { s += '\n'; lastRow = f.row; } s += (glyphs[k] || '□') + ' '; });
    line.textContent = s.trim() || '—';
  }
  const tw = document.getElementById('reading-teacher');
  if (tw && typeof rd.teacher_w === 'number') tw.textContent = 'учитель ' + Math.round(rd.teacher_w * 100) + '%';
}
// teach the reading eye a named line — grounds the current sweep's glyphs; the teacher decays as it learns
(() => {
  const btn = document.getElementById('reading-teach-btn');
  const inp = document.getElementById('reading-teach-input');
  if (!btn || !inp) return;
  const teach = async () => {
    const t = inp.value.trim();
    if (!t) return;
    try {
      const r = await (await fetch('/api/vision/teach_reading', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: t }),
      })).json();
      const meta = document.getElementById('reading-teacher');
      if (meta) meta.textContent = r.ok ? ('выучил ' + r.fed + ' · учитель ' + Math.round((r.teacher_w == null ? 1 : r.teacher_w) * 100) + '%')
                                        : ('⚠ ' + (r.error || 'нет потока'));
      if (r.ok) inp.value = '';
    } catch (e) { /* offline */ }
  };
  btn.addEventListener('click', teach);
  inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') teach(); });
  // read aloud — the eye sounds what it recognised, in the substrate's own formant voice (sight → speech)
  const alpha = document.getElementById('reading-alphabet-btn');
  if (alpha) alpha.addEventListener('click', async () => {
    const meta = document.getElementById('reading-teacher');
    if (meta) meta.textContent = 'учу алфавит с карточек…';
    try {
      const r = await (await fetch('/api/vision/learn_alphabet', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })).json();
      if (meta) meta.textContent = r.ok ? ('выучил ' + r.learned + ' глифов (' + r.upper + '↑ ' + (r.lower || 0) + '↓ ' + (r.digits || 0) + '#) · учитель ' + Math.round((r.teacher_w == null ? 1 : r.teacher_w) * 100) + '%')
                                        : ('⚠ ' + (r.error || 'нет колоды'));
    } catch (e) { if (meta) meta.textContent = '⚠ не вышло'; }
  });
  const aloud = document.getElementById('reading-aloud-btn');
  if (aloud) aloud.addEventListener('click', async () => {
    try {
      const r = await fetch('/api/vision/read_aloud', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      if (!r.ok) { const j = await r.json().catch(() => ({})); const m = document.getElementById('reading-teacher'); if (m) m.textContent = '⚠ ' + (j.error || 'нечего читать'); return; }
      const said = r.headers.get('X-Baddle-Read') || '';
      const url = URL.createObjectURL(await r.blob());
      const a = new Audio(url); a.onended = () => URL.revokeObjectURL(url); a.play().catch(() => {});
      const m = document.getElementById('reading-teacher'); if (m && said) m.textContent = 'читает вслух: ' + said;
    } catch (e) { /* offline */ }
  });
})();

// НАПИШИ СЛОВО — write with the mouse, the substrate reads the WORD WHOLE (its own address, not its
// letters) and sounds it in its own voice. When the wave does not settle it says so and ASKS — the
// same «рождение вопроса» the object organ does, on the reading floor; the answer teaches the word.
(() => {
  const cv = document.getElementById('wordread-canvas');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const said = document.getElementById('wordread-said');
  const status = document.getElementById('wordread-status');
  const teachIn = document.getElementById('wordread-teach');
  let lastImage = null;                    // what was last shown (drawing or file) — teaching re-uses it

  const clear = () => {
    ctx.fillStyle = '#f4f4f0'; ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.lineWidth = 7; ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.strokeStyle = '#141414';
  };
  clear();
  let drawing = false;
  const pos = (e) => {
    const r = cv.getBoundingClientRect();
    return [(e.clientX - r.left) * cv.width / r.width, (e.clientY - r.top) * cv.height / r.height];
  };
  cv.addEventListener('pointerdown', (e) => {
    drawing = true; cv.setPointerCapture(e.pointerId);
    const [x, y] = pos(e); ctx.beginPath(); ctx.moveTo(x, y);
  });
  cv.addEventListener('pointermove', (e) => {
    if (!drawing) return;
    const [x, y] = pos(e); ctx.lineTo(x, y); ctx.stroke();
  });
  cv.addEventListener('pointerup', () => { drawing = false; });
  cv.addEventListener('pointerleave', () => { drawing = false; });
  const clr = document.getElementById('wordread-clear');
  if (clr) clr.addEventListener('click', () => { clear(); if (said) said.textContent = ''; lastImage = null; });

  const sound = async (text) => {                       // sight → the substrate's own formant voice
    try {
      const r = await fetch('/api/vision/read_aloud', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text })
      });
      if (!r.ok) return;
      const url = URL.createObjectURL(await r.blob());
      const a = new Audio(url); a.onended = () => URL.revokeObjectURL(url); a.play().catch(() => {});
    } catch (e) { /* offline */ }
  };

  const show = async (image_b64) => {
    lastImage = image_b64;
    if (status) status.textContent = 'смотрю…';
    try {
      const r = await (await fetch('/api/vision/read_word', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ image_b64 })
      })).json();
      if (!r.ok) { if (status) status.textContent = '⚠ ' + (r.error || 'не вышло'); return; }
      if (said) said.textContent = r.reply || '';
      if (status) status.textContent = (r.n_words ? r.n_words + ' слов' : '')
        + (r.n_unknown ? ' · не узнал ' + r.n_unknown : '')
        + (r.sentences && r.sentences.length ? ' · предложений ' + r.sentences.length : '');
      if (r.known && r.text) { sound(r.text); if (teachIn) teachIn.value = ''; }
      else if (r.asking && teachIn) teachIn.focus();     // it asked — the answer goes right here
    } catch (e) { if (status) status.textContent = '⚠ офлайн'; }
  };

  const btn = document.getElementById('wordread-btn');
  if (btn) btn.addEventListener('click', () => show(cv.toDataURL('image/png')));

  const fbtn = document.getElementById('wordread-file-btn');
  const finp = document.getElementById('wordread-file');
  if (fbtn && finp) {
    fbtn.addEventListener('click', () => finp.click());
    finp.addEventListener('change', () => {
      const f = finp.files && finp.files[0];
      if (!f) return;
      const rd = new FileReader();
      rd.onload = () => {                                // draw it onto the canvas too, so it is visible
        const im = new Image();
        im.onload = () => {
          clear();
          const s = Math.min(cv.width / im.width, cv.height / im.height);
          ctx.drawImage(im, (cv.width - im.width * s) / 2, (cv.height - im.height * s) / 2,
                        im.width * s, im.height * s);
          show(cv.toDataURL('image/png'));
        };
        im.src = String(rd.result);
      };
      rd.readAsDataURL(f);
      finp.value = '';
    });
  }

  const teach = async () => {
    const name = (teachIn && teachIn.value || '').trim();
    if (!name) return;
    if (status) status.textContent = 'запоминаю…';
    try {
      const body = lastImage ? { name, image_b64: lastImage } : { name };
      const r = await (await fetch('/api/vision/teach_word', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
      })).json();
      if (said) said.textContent = r.ok ? (r.reply || '') : ('⚠ ' + (r.error || 'не вышло'));
      if (status) status.textContent = r.ok && r.reads_back ? ('читает назад: ' + r.reads_back) : '';
      if (r.ok) { if (teachIn) teachIn.value = ''; if (r.reads_back) sound(r.reads_back); }
    } catch (e) { if (status) status.textContent = '⚠ офлайн'; }
  };
  // 💭 ПОДУМАТЬ — what was read goes in through the same door a book does, so it stops being a
  // string and becomes something lived. Only what it actually recognised: «?» is not a thought.
  const think = document.getElementById('wordread-think-btn');
  if (think) think.addEventListener('click', async () => {
    if (status) status.textContent = 'обдумываю…';
    try {
      const r = await (await fetch('/api/vision/think_read', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}'
      })).json();
      if (said) said.textContent = r.ok ? (r.reply || '') : ('⚠ ' + (r.error || 'не вышло'));
      if (status) status.textContent = '';
    } catch (e) { if (status) status.textContent = '⚠ офлайн'; }
  });
  // 👆 ВЕСТИ ПАЛЬЦЕМ — the teacher points at each word in order and names it. The path itself teaches
  // WHICH WAY the text runs, which is why the clicks must be in reading order and not sorted here.
  let pointing = false, pts = [];
  const pbtn = document.getElementById('wordread-point-btn');
  if (pbtn) pbtn.addEventListener('click', async () => {
    if (!pointing) {
      pointing = true; pts = [];
      pbtn.textContent = '👆 веду… (клик по слову)';
      if (said) said.textContent = 'Показывай: кликай по словам ПО ПОРЯДКУ и называй каждое.';
      return;
    }
    pointing = false; pbtn.textContent = '👆 вести пальцем';
    if (!pts.length || !lastImage) { if (said) said.textContent = 'Ничего не показал.'; return; }
    if (status) status.textContent = 'учусь у тебя…';
    try {
      const r = await (await fetch('/api/vision/teach_pointing', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_b64: lastImage, points: pts })
      })).json();
      if (said) said.textContent = r.ok ? (r.reply || '') : ('⚠ ' + (r.error || 'не вышло'));
      if (status && r.ok) status.textContent = 'направление ' + (r.direction || []).map(v => v.toFixed(2)).join(', ');
    } catch (e) { if (status) status.textContent = '⚠ офлайн'; }
    pts = [];
  });
  cv.addEventListener('click', (e) => {                 // a touch on a word, while leading
    if (!pointing) return;
    const r = cv.getBoundingClientRect();
    const x = (e.clientX - r.left) * cv.width / r.width;
    const y = (e.clientY - r.top) * cv.height / r.height;
    const name = (prompt('Что здесь написано?') || '').trim();
    if (!name) return;
    pts.push({ x, y, name });
    if (status) status.textContent = 'показано слов: ' + pts.length + ' (нажми «веду…», когда закончишь)';
  });

  const tbtn = document.getElementById('wordread-teach-btn');
  if (tbtn) tbtn.addEventListener('click', teach);
  if (teachIn) teachIn.addEventListener('keydown', (e) => { if (e.key === 'Enter') teach(); });
})();

// РИСОВАНИЕ — the hand reproduces a held wave as a pen trajectory (the motor twin of reading aloud).
// POST /api/vision/draw returns the trajectory (page coords, pen-up breaks) + what the eye reads its own
// ink back as; here we WATCH the pen lay it stroke by stroke, then show the sight→hand→sight closure.
(() => {
  const btn = document.getElementById('draw-btn');
  const seen = document.getElementById('draw-seen-btn');
  const inp = document.getElementById('draw-letter');
  const cv = document.getElementById('draw-canvas');
  if (!btn || !cv) return;
  const status = document.getElementById('draw-status');
  const lineEl = document.getElementById('draw-line');
  let anim = null;

  function animate(traj, fhw, done, colors, lineW) {
    if (anim) { cancelAnimationFrame(anim); anim = null; }
    const ctx = cv.getContext('2d');
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (!traj || !traj.length) { if (done) done(); return; }
    const fw = (fhw && fhw[1]) || 256, fh = (fhw && fhw[0]) || 144;
    const sx = cv.width / fw, sy = cv.height / fh;
    // paint mode sends a frame-space band width (line_w) so the shading rows fill; else a thin pen line
    ctx.lineWidth = lineW ? Math.max(2.4, lineW * sx * 1.5) : 2.4;
    ctx.lineCap = lineW ? 'butt' : 'round'; ctx.lineJoin = 'round';
    const defColor = '#e6e9f2';
    let i = 0;
    const speed = Math.max(1, Math.round(traj.length / 150));   // ~2.5s to draw, whatever the point count
    function step() {
      for (let k = 0; k < speed && i < traj.length; k++, i++) {
        const p = traj[i];
        if (p[2] && i > 0 && traj[i - 1][2]) {                  // pen-down segment (skip across a lift)
          ctx.strokeStyle = (colors && colors[i]) ? ('rgb(' + colors[i][0] + ',' + colors[i][1] + ',' + colors[i][2] + ')') : defColor;
          ctx.beginPath(); ctx.moveTo(traj[i - 1][0] * sx, traj[i - 1][1] * sy); ctx.lineTo(p[0] * sx, p[1] * sy); ctx.stroke();
        }
      }
      if (i < traj.length) { anim = requestAnimationFrame(step); }
      else { anim = null; if (done) done(); }
    }
    step();
  }

  function runDraw(body) {
    if (status) status.textContent = 'рисую…';
    if (lineEl) lineEl.textContent = '';
    fetch('/api/vision/draw', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
      .then(r => r.json()).then(d => {
        if (!d.ok) { if (status) status.textContent = '⚠ ' + (d.error || 'не вышло'); return; }
        if (status) status.textContent = d.strokes + ' штрих.' + (d.from_memory ? ' · из памяти' : (d.is_image ? (d.paint ? ' · рисую красками' : (d.colors ? ' · перерисовка в цвете' : ' · перерисовка')) : (d.saw ? (' · держит «' + d.saw + '»') : '')));
        animate(d.traj, d.frame_hw, () => {
          if (!lineEl) return;
          if (d.is_image) { lineEl.textContent = d.paint ? 'рука закрасила поля цвета — солнце, гора, земля, а фон оставила бумагой' : (d.colors ? 'перерисовал по контурам, в цвете — тон каждого штриха взят там, где вёл' : 'перерисовал по контурам — перо ведёт по краям, буквы ни при чём'); return; }
          const src = d.from_memory ? ('из памяти «' + (d.saw || '') + '» → ') : (d.saw ? ('увидел «' + d.saw + '» → ') : '');
          lineEl.textContent = src + 'глаз читает свою руку как «' + (d.read_back || '□') + '»';
        }, d.colors, d.line_w);
      }).catch(() => { if (status) status.textContent = '⚠ офлайн'; });
  }

  btn.addEventListener('click', () => {
    const t = (inp && inp.value.trim()) || '';
    if (!t) { if (status) status.textContent = 'впиши букву или слово'; if (inp) inp.focus(); return; }
    runDraw({ text: t });
  });
  if (seen) seen.addEventListener('click', () => runDraw({}));
  // pick any image file → downscale to the substrate's coarse view → redraw it in colour
  const fileBtn = document.getElementById('draw-file-btn');
  const fileInp = document.getElementById('draw-file-input');
  if (fileBtn && fileInp) {
    fileBtn.addEventListener('click', () => fileInp.click());
    fileInp.addEventListener('change', () => {
      const f = fileInp.files && fileInp.files[0];
      if (!f) return;
      if (status) status.textContent = 'смотрю картинку…';
      const img = new Image();
      img.onload = () => {
        const max = 480, s = Math.min(1, max / Math.max(img.width, img.height));
        const c = document.createElement('canvas');
        c.width = Math.max(1, Math.round(img.width * s)); c.height = Math.max(1, Math.round(img.height * s));
        c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
        runDraw({ image_b64: c.toDataURL('image/jpeg', 0.9) });
        fileInp.value = '';
      };
      img.onerror = () => { if (status) status.textContent = '⚠ не смог прочитать файл'; };
      img.src = URL.createObjectURL(f);
    });
  }
  // teach a NAMED shape/object from a file — the substrate learns how it looks (draw-from-memory + naming)
  const teachName = document.getElementById('draw-teach-name');
  const teachBtn = document.getElementById('draw-teach-btn');
  const teachFile = document.getElementById('draw-teach-file');
  if (teachBtn && teachFile) {
    teachBtn.addEventListener('click', () => {
      const nm = (teachName && teachName.value.trim()) || '';
      if (!nm) { if (status) status.textContent = 'впиши имя фигуры, потом покажи картинку'; if (teachName) teachName.focus(); return; }
      teachFile.click();
    });
    teachFile.addEventListener('change', () => {
      const f = teachFile.files && teachFile.files[0];
      const nm = (teachName && teachName.value.trim()) || '';
      if (!f || !nm) return;
      const img = new Image();
      img.onload = () => {
        const max = 300, s = Math.min(1, max / Math.max(img.width, img.height));
        const c = document.createElement('canvas');
        c.width = Math.max(1, Math.round(img.width * s)); c.height = Math.max(1, Math.round(img.height * s));
        c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
        fetch('/api/vision/teach_form', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: nm, image_b64: c.toDataURL('image/jpeg', 0.9) }) })
          .then(r => r.json()).then(d => { if (status) status.textContent = d.ok ? ('запомнил, как выглядит «' + nm + '» — теперь скажи «нарисуй ' + nm + '»') : ('⚠ ' + (d.error || 'не вышло')); })
          .catch(() => { if (status) status.textContent = '⚠ офлайн'; });
        teachFile.value = '';
      };
      img.src = URL.createObjectURL(f);
    });
  }
  const alpha = document.getElementById('draw-alphabet-btn');
  if (alpha) alpha.addEventListener('click', async () => {
    if (status) status.textContent = 'учу алфавит с карточек (~45с)…';
    alpha.disabled = true;
    try {
      const r = await (await fetch('/api/vision/learn_alphabet', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' })).json();
      if (status) status.textContent = r.ok ? ('выучил ' + r.learned + ' форм — теперь можно писать из памяти')
                                            : ('⚠ ' + (r.error || 'нет колоды'));
    } catch (e) { if (status) status.textContent = '⚠ не вышло'; }
    alpha.disabled = false;
  });
  if (inp) inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') btn.click(); });

  // Render a drawing the substrate produced on its OWN (a chat command «напиши X», or the autonomous
  // «хочу записать, что на уме» self-goal) — the same hand, arriving via an SSE 'drawing' event instead
  // of the button. On a chat trigger we bring the drawing panel forward (the user asked to see it); an
  // autonomous doodle renders quietly where it can be found.
  window.renderIncomingDrawing = function (d) {
    if (!d || !d.traj) return;
    if (d.trigger === 'chat') { try { if (window.selectTab) selectTab('drive'); } catch (e) {} try { if (window.selectAct) selectAct('draw'); } catch (e) {} }
    const label = d.label ? ('«' + d.label + '»') : '';
    if (status) status.textContent = (d.act === 'write' ? '✍ пишу ' : '✎ рисую ') + label + (d.from_memory ? ' · из памяти' : '');
    animate(d.traj, d.frame_hw, () => {
      if (lineEl) lineEl.textContent = (d.act === 'write' ? 'рука написала ' : 'рука нарисовала ') + label + (d.read_back ? (' → читает назад «' + d.read_back + '»') : '');
    }, d.colors);
  };
})();

function drawPreview() {
  const prev = document.getElementById('cam-preview');
  const video = camState.video;
  if (!prev || !video || !(video.videoWidth || video.width)) return;   // <video> or a <canvas> (sim)
  const ctx = prev.getContext('2d');
  ctx.drawImage(video, 0, 0, prev.width, prev.height);
  // mirror a plain copy into the small chat peek + reveal it — so you can talk to the substrate about
  // what it sees while it drives, without opening the full «Вождение» tab
  const peek = document.getElementById('cam-peek');
  if (peek) peek.getContext('2d').drawImage(video, 0, 0, peek.width, peek.height);
  const peekWrap = document.getElementById('chat-vision-peek');
  if (peekWrap && peekWrap.hasAttribute('hidden')) peekWrap.removeAttribute('hidden');
  const dep = camState.depth;
  if (dep && dep.cells) {                                    // DEPTH heatmap (stereo) — near = warm, far = cool, faint
    const dw = prev.width / dep.w, dh = prev.height / dep.h;
    for (let i = 0; i < dep.cells.length; i++) {
      const v = dep.cells[i] / 255;                          // 0 far → 1 near
      ctx.fillStyle = 'rgba(' + ((230 * v) | 0) + ',' + ((70 * (1 - v)) | 0) + ',' + ((230 * (1 - v)) | 0) + ',0.20)';
      const cx = i % dep.w, cy = (i / dep.w) | 0;
      ctx.fillRect(cx * dw, cy * dh, dw + 0.6, dh + 0.6);
    }
  }
  const m = camState.mask;
  if (m && m.cells) {                                        // peripheral MOVEMENT — seen, drawn dim (not focus)
    const cw = prev.width / m.w, ch = prev.height / m.h;
    ctx.fillStyle = 'rgba(150,152,160,0.09)';
    for (let i = 0; i < m.cells.length; i++) {
      if (!m.cells[i]) continue;
      const cx = i % m.w, cy = (i / m.w) | 0;
      ctx.fillRect(cx * cw, cy * ch, cw + 0.6, ch + 0.6);
    }
    ctx.strokeStyle = '#8a8c95'; ctx.lineWidth = 1.5; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let i = 0; i < m.cells.length; i++) {
      const v = m.cells[i]; if (!v) continue;
      const cx = i % m.w, cy = (i / m.w) | 0, x = cx * cw, y = cy * ch;
      const up = cy > 0 ? m.cells[i - m.w] : 0, dn = cy < m.h - 1 ? m.cells[i + m.w] : 0;
      const lf = cx > 0 ? m.cells[i - 1] : 0, rt = cx < m.w - 1 ? m.cells[i + 1] : 0;
      if (up !== v) { ctx.moveTo(x, y); ctx.lineTo(x + cw, y); }
      if (dn !== v) { ctx.moveTo(x, y + ch); ctx.lineTo(x + cw, y + ch); }
      if (lf !== v) { ctx.moveTo(x, y); ctx.lineTo(x, y + ch); }
      if (rt !== v) { ctx.moveTo(x + cw, y); ctx.lineTo(x + cw, y + ch); }
    }
    ctx.stroke();
  }
  const fov = camState.fovea;
  if (fov) {                                                 // the FOVEA — a round, bright high-acuity focus
    const r = fov.r * Math.min(prev.width, prev.height);
    const X = fov.cx * prev.width, Y = fov.cy * prev.height;
    ctx.beginPath(); ctx.arc(X, Y, r, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(70,224,138,0.10)'; ctx.fill();
    ctx.strokeStyle = '#46e08a'; ctx.lineWidth = 2.5; ctx.stroke();
  } else if (camState.bbox) {
    const [x, y, w, h] = camState.bbox;
    ctx.strokeStyle = '#46e08a'; ctx.lineWidth = 2;
    ctx.strokeRect(x * prev.width, y * prev.height, w * prev.width, h * prev.height);
  }
  if (camState.bbox) {                                       // label at the object's top
    const [x, y] = camState.bbox;
    ctx.fillStyle = '#46e08a'; ctx.font = '12px sans-serif';
    const ly = y * prev.height - 4;
    ctx.fillText(camState.label || 'объект', x * prev.width + 3, ly > 11 ? ly : 12);
  }
}

function _runStreamLoop() {
  if (typeof srvState !== 'undefined' && srvState.on) stopServerDrive();   // one source: local stream replaces the server loop
  const cap = document.getElementById('cam-capture');
  const W = 256, H = 144;                                  // 16:9 capture — acuity/latency balance (160×90 was too coarse, 320×180 too heavy)
  cap.width = W; cap.height = H;
  const cctx = cap.getContext('2d', { willReadFrequently: true });
  const status = document.getElementById('cam-status');
  camState.loopId = setInterval(async () => {
    const video = camState.video;
    if (!camState.running || !video || !(video.videoWidth || video.width)) return;   // <video> or sim <canvas>
    drawPreview();                                          // live frame (camera or video file) + outline
    if (camState.inFlight) return;
    cctx.drawImage(video, 0, 0, W, H);
    const data = cctx.getImageData(0, 0, W, H).data;
    const pixels = new Array(W * H * 3);
    for (let i = 0, j = 0; i < data.length; i += 4) {
      pixels[j++] = data[i]; pixels[j++] = data[i + 1]; pixels[j++] = data[i + 2];
    }
    const sim = camState.sim;
    camState.inFlight = true;
    const focus = camState.pendingFocus; camState.pendingFocus = null;   // a click → focus once, backend then follows
    // CRASH delivery — read the LATCHED hits (sim latches ranRed/hitOncoming, which live one ~16ms physics
    // step, until we actually send a frame), so the toll reaches the substrate 100%, not the ~2% lottery of
    // sampling the instantaneous flags (audit 2026-07-02). Impact speed comes from the latch (speed AT hit).
    const hitLatch = sim ? (sim.state.hitLatch || 0) : 0;
    const crashKinds = sim ? (hitLatch | (sim.state.offroad ? 1 : 0)) : 0;   // 1 off-road · 2 red · 4 oncoming
    const simCrashed = !!crashKinds;
    const simCrashSpeed = simCrashed ? Math.max(sim.state.hitLatchSpeed || 0, sim.state.speed) : 0;
    if (sim) { sim.state.hitLatch = 0; sim.state.hitLatchSpeed = 0; }
    // dt — REAL seconds since the previous SENT frame (the server has no clock for our cadence: features
    // like looming/zoom/gaze-trend are per-interval diffs, and the interval varies with server load).
    const nowTs = performance.now();
    const frameDt = camState._lastSentTs ? Math.min(2.0, (nowTs - camState._lastSentTs) / 1000) : 0.18;
    camState._lastSentTs = nowTs;
    try {
      const r = await fetch('/api/sensor/video', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pixels, width: W, height: H, channels: 3, dt: +frameDt.toFixed(3), focus: focus || undefined, crashed: simCrashed || undefined, crash_speed: simCrashed ? simCrashSpeed : undefined, crash_kinds: simCrashed ? crashKinds : undefined, skip_recall: (camState.showRecall === false) || undefined }),
      });
      const res = await r.json();
      if (res.ok) {
        camState.bbox = res.object_bbox || null;
        camState.mask = res.object_mask || null;
        camState.fovea = res.object_fovea || null;       // the round high-acuity focus (saliency gaze)
        camState.depth = res.depth || null;              // stereo depth heatmap (near warm / far cool)
        if (res.motion_coherence) renderCoherence(res.motion_coherence);   // MT согласованность движения
        if (res.reading) renderReading(res.reading);                       // саккадное чтение — фовеа по буквам
        if (camState.motorMode && camState.sim && res.motor) {   // MOTOR — the substrate takes the wheel
          camState.sim.state.autopilot = true;
          camState.sim.state.extSteer = res.motor.steer;
          camState.sim.state.extThrottle = res.motor.throttle;
        }
        if (res.motor) {                                       // MOTOR gauges — руль (влево/вправо) + газ/тормоз
          // The STEER gauge shows the WHEEL ANGLE the car actually holds (sim physics), NOT the substrate's raw
          // FORCE command (res.motor.steer). Under force-control the two DIVERGE — force can push left while the
          // wheels are still turned right (a counter-steer to settle), so a force-fed gauge read «влево» while the
          // car turned right (Igor: «отображение поворота рассинхронено»). The wheel angle matches view/heading.
          const s = (camState.sim && typeof camState.sim.state.wheel === 'number') ? camState.sim.state.wheel : res.motor.steer;
          _updateMotorGauges(s, res.motor.throttle, camState.sim ? (camState.sim.state.speed || 0) : null);
        }
        camState.label = (res.hierarchy && res.hierarchy.children && res.hierarchy.children[0]
          && res.hierarchy.children[0].label) || null;
        camState._hierTick = (camState._hierTick || 0) + 1;   // throttle → the tree doesn't jump every frame
        const _hierEl = document.getElementById('cam-hierarchy');
        if (res.hierarchy && camState._hierTick % 5 === 0 && _hierEl && _hierEl.offsetParent !== null)
          renderHierarchy(res.hierarchy, res.spatial, res.describe);
        if (camState.showRecall === false) { /* «строить образ» off — leave the «выключено» placeholder, no swap */ }
        else if (res.scene_recall) renderSceneRecall(res.scene_recall);   // «о чём думает» = whole scene (mosaic
        else if (res.memory_thumbs) renderThumbs(res.memory_thumbs);      // from saccades) ▸ fallback: one object
        const predEl = document.getElementById('cam-predict');   // active inference — «воображаю дальше: X»
        if (predEl) predEl.innerHTML = res.predicted_next        // empty until view-transitions are learned
          ? '<span style="color:#6f6f78;">воображаю дальше:</span> <span style="color:#85B7EB;">' + res.predicted_next + '</span>'
          : '';
        if (status) {
          const nObj = (res.object_mask && res.object_mask.n) || 0;     // movers in THIS frame
          status.textContent = (camState.source || '') + 'объектов: ' + nObj +
            (res.object_new ? ' · новый!' : '') + (res.looming > 0.5 ? ' · приближается' : '') +
            (res.nearness > 3 ? ' · близко впереди!' : '');
        }
      }
    } catch (e) {
      if (status) status.textContent = 'ошибка: ' + e.message;
    } finally {
      camState.inFlight = false;
    }
  }, 180);
}

async function startCamera() {
  const status = document.getElementById('cam-status');
  const btn = document.getElementById('cam-toggle');
  stopDaydream();                                          // a live frame stream replaces the daydream
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('getUserMedia не поддерживается');
    camState.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360 } });
    const video = camState.video = document.getElementById('cam-video');
    video.srcObject = camState.stream; video.removeAttribute('src'); video.loop = false;
    await video.play().catch(() => {});
    camState.running = true; camState.source = '';
    if (btn) btn.textContent = 'выключить камеру';
    if (status) status.textContent = 'камера активна';
    _runStreamLoop();
  } catch (e) {
    if (status) status.textContent = 'нет доступа: ' + e.message;
  }
}

async function startVideoFile(file) {
  if (camState.running) stopCamera();
  stopDaydream();                                          // a real frame stream replaces the daydream
  const status = document.getElementById('cam-status');
  const video = camState.video = document.getElementById('cam-video');
  video.srcObject = null;
  if (camState._url) URL.revokeObjectURL(camState._url);
  camState._url = URL.createObjectURL(file);
  video.src = camState._url; video.loop = true; video.muted = true;
  await video.play().catch(() => {});
  camState.running = true; camState.source = '🎞 ';
  if (status) status.textContent = 'видео: ' + file.name;
  _runStreamLoop();
}

// MOTOR gauges — one renderer for both loops (browser stream + server-drive viewer): wheel angle,
// throttle/brake bar, speed. `wheel` is the held wheel ANGLE (not the raw force command — see the
// stream-loop comment), `speed` null hides the bar.
function _updateMotorGauges(wheel, throttle, speed) {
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
  const msp = document.getElementById('mot-speed'); if (msp) msp.style.width = (speed == null ? 0 : Math.min(100, speed * 90)) + '%';
  const sptx = document.getElementById('mot-speed-txt'); if (sptx) sptx.textContent = speed == null ? '—' : Math.round(speed * 100) + ' км/ч';
}

// Live drive telemetry under the map: lap clock (running) / last / best, and the per-lap incident tallies
// (collisions + red-light runs, reset each lap in sim.step). mm:ss.ss, or ss.ssс under a minute.
function _fmtLap(sec) {
  if (!sec || sec <= 0) return '—';
  const m = Math.floor(sec / 60), s = sec - m * 60;
  return m ? m + ':' + s.toFixed(2).padStart(5, '0') : s.toFixed(2) + 'с';
}
function _updateDriveTelemetry(s) {
  const set = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };
  set('tele-lap', _fmtLap(s.lapClock));
  set('tele-last', _fmtLap(s.lastLapTime));
  set('tele-best', _fmtLap(s.bestLapTime));
  const tally = (id, n) => { const e = document.getElementById(id); if (e) { e.textContent = n || 0; e.classList.toggle('hot', (n || 0) > 0); } };
  tally('tele-crashes', s.lapCrashes);   // this lap so far
  tally('tele-reds', s.lapReds);
}

// ── SERVER drive — the world↔substrate loop lives in the SERVER process (process/drive_runner);
// the browser is a VIEWER: poll /api/sim/drive/state ~4Гц, draw the POV png + fovea ring, feed the
// gauges + lap telemetry, and reuse the local sim's drawMap for the track dot (same Sochi outline).
// No frames cross HTTP in the control loop — the audit measured that transport stole ~390ms of every
// 503ms browser-driven frame. sim_drive.js stays only as the MAP renderer + the track editor's
// curvature maths — the substrate is always the driver (no human keys). `opts.trackPts` = a drawn
// track (canvas points) → curvature samples for the server + the map outline; else the built-in circuit.
const srvState = { on: false, pollId: null, fovea: null, mapSim: null };
// The drive VIEW is a viewer's cost: 30fps POV + field + state polling. Pull frames ONLY while the
// user is actually looking at the «Действия» tab (and the page is visible) — off-tab it idles, so a
// server-side session (esp. the substrate's own autonomous ride) never floods the browser in the
// background. Igor 2026-07-12: the tab «захлёбывалось» because it streamed a ride nobody opened.
function driveTabActive() {
  return (typeof currentTab !== 'undefined' && currentTab === 'drive'
          && (typeof currentAct === 'undefined' || currentAct === 'drive')   // на чужом действии не тянем
          && document.visibilityState === 'visible');
}
// Связанные данные — каждый data-bar (вождение · зрение) показывает ОДИН вид за раз в своей панели;
// клик по активному чипу закрывает. Выбор переживает перезагрузку. activeView[bar] = текущий вид;
// поллеры поля/чтения гейтятся им. Один механизм для обоих баров (per-panel).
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
// helpers the drive loop uses to know which drive-view is open + open the field on «поехать»
function selectDriveView(name) {
  const bar = document.querySelector('.data-bar[data-bar="drive"]');
  if (bar) _setView(bar, name);
}
Object.defineProperty(window, 'driveView', { get: () => activeView.drive || '' });
async function startServerDrive(opts) {
  opts = opts || {};
  if (camState.running) stopCamera();                      // both would feed the SAME VideoStream
  stopDaydream();
  const city = !!(document.getElementById('sim-city') || {}).checked;    // город: 90° повороты + перекрёстки + пешеходы
  const eyes = !!(document.getElementById('sim-eyes') || {}).checked;    // глубина с двух глаз (диспаратность), не из мира
  const status = document.getElementById('cam-status');
  if (!srvState.mapSim && typeof createDriveSim === 'function') srvState.mapSim = createDriveSim(4, 2);   // map + curv maths
  if (srvState.mapSim && srvState.mapSim.setCity) srvState.mapSim.setCity(city);   // город → boxy map outline
  // a drawn track → curvature samples (reuse the sim's own setTrack maths) + the map outline; the
  // server's DriveWorld drives these curvatures, the map shows the same drawn ring.
  let track = null;
  const lights = opts.lights || null;
  if (opts.trackPts && opts.trackPts.length >= 4 && srvState.mapSim) {
    srvState.mapSim.setTrack(opts.trackPts);
    const N = 120; track = [];
    for (let i = 0; i < N; i++) track.push(srvState.mapSim.curvAt((i / N) * 52));
  } else if (srvState.mapSim && srvState.mapSim.setTrack) {
    srvState.mapSim.setTrack(null);                        // reset the map to the built-in circuit
  }
  const carla = !!(document.getElementById('sim-carla') || {}).checked;  // мир = CARLA за тем же кольцом
  try {
    const r = await fetch('/api/sim/drive/start', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ realtime: true, city, eyes, restart: true, track: track || undefined,
                             lights: lights || undefined,
                             engine: carla ? 'carla10' : undefined }),  // UE5 (0.10) — тело города
    });
    if (!(await r.json()).ok) throw new Error('сервер не стартовал');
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
  const btn = document.getElementById('srv-drive-btn'); if (btn) btn.textContent = '⏹ остановить';
  if (!driveView) selectDriveView('field');                  // едет → открой «как понимает», если вид не выбран
  // the track map needs the local twin-sim renderer; a tab that ATTACHES (auto-start / другая вкладка /
  // API) never ran the START path that builds it, so the map sat blank. Build it here too (built-in
  // circuit — the attaching tab doesn't know the drawn track, но кольцо + точка честны).
  if (!srvState.mapSim && typeof createDriveSim === 'function') {
    srvState.mapSim = createDriveSim(4, 2);
    if (srvState.mapSim.setTrack) srvState.mapSim.setTrack(null);
  }
  // POV = JPEG frames pulled by FETCH → blob → objectURL (fovea baked in). Why not <img src> directly: the
  // browser gives image loads LOW priority and starves them when the connection pool is saturated (the app's
  // SSE + thinking-stream + pollers hold the 6 HTTP/1.1 sockets), so an <img src=frame.jpg> just hangs — even
  // a static asset does. fetch() is high-priority and gets through; the blob loads into the <img> instantly
  // (in-memory, no socket). A chained loop self-paces to the encode rate (~10fps) with no overlap.
  const prev = document.getElementById('cam-preview'); if (prev) prev.style.display = 'none';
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
  // the ISOMETRIC FIELD map — the substrate's spatial understanding — chained like the POV but slower
  // (the server renders it, time-gated to ~5.5fps; 404 while the first field is still cooking).
  const fieldImg = document.getElementById('drive-field');
  if (fieldImg) {
    (async () => {
      while (srvState.on) {
        if (!driveTabActive() || driveView !== 'field') { await new Promise((res) => setTimeout(res, 400)); continue; }  // вид скрыт → не тянем
        try {
          const r = await fetch('/api/sim/drive/field.jpg?t=' + Date.now());
          if (r.ok) {
            const url = URL.createObjectURL(await r.blob());
            const old = fieldImg.src; fieldImg.src = url;
            if (old && old.startsWith('blob:')) URL.revokeObjectURL(old);
          }
        } catch (e) { /* keep trying */ }
        await new Promise((res) => setTimeout(res, 180));
      }
      if (fieldImg.src && fieldImg.src.startsWith('blob:')) { URL.revokeObjectURL(fieldImg.src); fieldImg.src = ''; }
    })();
  }
  // the poll now carries ONLY gauges/map/telemetry (pov=0 → light) at a comfortable 4Hz.
  srvState.pollId = setInterval(async () => {
    if (!driveTabActive()) return;                         // off-tab → skip the gauge/map poll too
    try {
      const res = await (await fetch('/api/sim/drive/state?pov=0')).json();
      if (!res.ok) return;
      if (status) status.textContent = '🏎 субстрат едет · ' +
        (res.world_fps ? 'мир ' + Math.round(res.world_fps) + 'fps · решения ' : '') +
        (res.wall_hz || 0) + ' Гц · тик ' + Math.round(res.proc_ms || 0) + 'ms' +
        (res.error ? ' · ошибка: ' + res.error : (res.running ? '' : ' · завершён'));
      const t = res.telemetry || {};
      if (res.motor) _updateMotorGauges(typeof t.wheel === 'number' ? t.wheel : res.motor.steer, res.motor.throttle, t.speed);
      _updateDriveTelemetry(t);
      if (srvState.mapSim && typeof t.frac === 'number') {   // ride the local map renderer: same outline+dot
        srvState.mapSim.state.s = t.frac * 52;               // TRACK_LEN of the twin sim
        srvState.mapSim.state.crash = t.offroad ? 0.3 : 0;
        const mc = document.getElementById('drive-map');
        if (mc) srvState.mapSim.drawMap(mc.getContext('2d'), mc.width, mc.height);
      }
    } catch (e) { /* keep polling */ }
  }, 500);
}
async function stopServerDrive() {
  if (srvState.pollId) { clearInterval(srvState.pollId); srvState.pollId = null; }
  srvState.on = false;
  try { await fetch('/api/sim/drive/stop', { method: 'POST' }); } catch (e) { /* already down */ }
  const btn = document.getElementById('srv-drive-btn'); if (btn) btn.textContent = '🏎 поехать';
  const status = document.getElementById('cam-status'); if (status) status.textContent = 'остановлено';
  const cm = document.getElementById('cam-motor'); if (cm) cm.style.display = 'none';
  const strm = document.getElementById('drive-stream'); if (strm) { strm.style.display = 'none'; }   // the fetch loop exits on srvState.on=false + revokes its blob
  const prev = document.getElementById('cam-preview');
  if (prev) { prev.style.display = ''; try { prev.getContext('2d').clearRect(0, 0, prev.width, prev.height); } catch (e) { /* ignore */ } }
}

// AUTO-ATTACH: a session the USER started elsewhere (API, a probe, an earlier tab) keeps running
// server-side — the tab hooks its view up on sight instead of sitting empty. Gated to the «Действия»
// tab being open (no background polling), and it SKIPS the substrate's own autonomous ride (`res.
// autonomous`): that private joyride shouldn't seize the browser at 30fps behind an unrelated panel.
setInterval(async () => {
  if (srvState.on || !driveTabActive()) return;
  try {
    const res = await (await fetch('/api/sim/drive/state?pov=0')).json();
    if (res && res.ok && res.running && !res.autonomous) attachServerDriveView();
  } catch (e) { /* server quiet */ }
}, 3000);

// CHAT PEEK of the substrate's OWN ride — «уехал кататься» surfaces on the chat page at a GENTLE ~3fps
// into the small peek canvas, so you can see it drove off and ask what it sees, WITHOUT the 30fps flood
// the «Действия» tab now avoids. Only on the assistant tab + visible, and only when a webcam isn't
// already using the peek (drawPreview owns it then). The light state probe wakes to ~3fps frames only
// while an autonomous ride actually runs; «во весь экран» opts into the full view (below).
(() => {
  const peekWrap = document.getElementById('chat-vision-peek');
  const peek = document.getElementById('cam-peek');
  const meta = document.getElementById('cam-peek-meta');
  if (!peekWrap || !peek) return;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  let mine = false;                                          // is the peek showing OUR ride-frame now?
  const chatIdle = () => (typeof currentTab !== 'undefined' && currentTab === 'assistant'
                          && document.visibilityState === 'visible'
                          && !(typeof camState !== 'undefined' && camState.running));
  (async () => {
    while (true) {
      if (!chatIdle()) {                                     // off-chat / webcam owns the peek → yield
        if (mine) { peekWrap.setAttribute('hidden', ''); mine = false; }
        await sleep(1500); continue;
      }
      let riding = false;
      try {
        const st = await (await fetch('/api/sim/drive/state?pov=0')).json();
        if (st && st.ok && st.running && st.autonomous) {    // ONLY the private ride (a user drive lives on the tab)
          const r = await fetch('/api/sim/drive/frame.jpg?t=' + Date.now());
          if (r.ok) {
            const bmp = await createImageBitmap(await r.blob());
            peek.getContext('2d').drawImage(bmp, 0, 0, peek.width, peek.height);
            if (bmp.close) bmp.close();
            if (peekWrap.hasAttribute('hidden')) peekWrap.removeAttribute('hidden');
            if (meta) meta.textContent = 'уехал кататься сам — спроси, что видит';
            mine = true; riding = true;
          }
        }
      } catch (e) { /* server quiet */ }
      if (!riding && mine) { peekWrap.setAttribute('hidden', ''); mine = false; }
      await sleep(riding ? 320 : 2600);                      // ~3fps riding · slow probe otherwise
    }
  })();
})();

function stopCamera() {
  camState.running = false; camState.bbox = null; camState.source = '';
  const peekWrap = document.getElementById('chat-vision-peek');
  if (peekWrap) peekWrap.setAttribute('hidden', '');           // hide the chat peek when the stream stops
  if (camState.simRAF) { cancelAnimationFrame(camState.simRAF); camState.simRAF = null; }
  if (camState.sim) {                                       // stop the drive simulator + its key handlers
    document.removeEventListener('keydown', camState.sim.key);
    document.removeEventListener('keyup', camState.sim.key);
    camState.sim = null; camState.video = null;
  }
  if (camState.loopId) { clearInterval(camState.loopId); camState.loopId = null; }
  if (camState.stream) { camState.stream.getTracks().forEach((t) => t.stop()); camState.stream = null; }
  const video = document.getElementById('cam-video');
  if (video) { try { video.pause(); } catch (e) { /* ignore */ } video.removeAttribute('src'); video.srcObject = null; video.loop = false; }
  if (camState._url) { URL.revokeObjectURL(camState._url); camState._url = null; }
  const btn = document.getElementById('cam-toggle');
  if (btn) btn.textContent = 'включить камеру';
  const status = document.getElementById('cam-status');
  if (status) status.textContent = 'выключена';
  const prev = document.getElementById('cam-preview');    // idle → clear «что видит» (no live input)
  if (prev) { try { prev.getContext('2d').clearRect(0, 0, prev.width, prev.height); } catch (e) { /* ignore */ } }
  camState.mask = null; camState.fovea = null; camState.bbox = null; camState.depth = null;
  const _cm = document.getElementById('cam-motor'); if (_cm) _cm.style.display = 'none';   // hide the motor gauges
  const pred = document.getElementById('cam-predict');    // clear «воображаю дальше» (no live stream)
  if (pred) pred.innerHTML = '';
  const vm = document.getElementById('vision-modal');     // back to idle → resume the daydream
  if (vm && !vm.hasAttribute('hidden')) startDaydream();
}

function startDaydream() {                                  // idle visual daydream (#1) — held образы surface, drift, fade
  stopDaydream();
  const box = document.getElementById('cam-recall');
  const meta = document.getElementById('cam-recall-meta');
  if (!box || !meta) return;
  const tick = async () => {
    if (camState.running) { stopDaydream(); return; }       // a live frame took over — no daydream
    try {
      const res = await (await fetch('/api/sensor/daydream')).json();
      if (res.ok && res.recon) {
        box.innerHTML = ''; box.style.border = '1px solid #2a3a4a';
        const img = document.createElement('img');
        img.src = res.recon;
        img.style.cssText = 'width:100%;height:100%;object-fit:contain;opacity:' + res.fade +
          ';filter:blur(' + ((1 - res.fade) * 1.6).toFixed(1) + 'px);';   // older memory → fainter + vaguer
        box.appendChild(img);
        meta.innerHTML = '<div style="font-size:13px;color:#bfc6d6;">грёза · образ #' + res.id + '</div>' +
          '<div style="font-size:11px;margin-top:3px;color:#7a8aa0;">всплыло из памяти · ' +
          Math.round(res.fade * 100) + '% ясности</div>' +
          '<div style="font-size:11px;color:#74747c;margin-top:3px;">в памяти ' + res.n + ' ' + _pluralObraz(res.n) + '</div>';
      } else {
        box.innerHTML = '<span style="font-size:12px;color:#5a5a62;">пока нечего вспоминать</span>';
        meta.innerHTML = '<span style="font-size:12px;color:#5a5a62;">субстрат ещё ничего не видел</span>';
      }
    } catch (e) { /* idle */ }
  };
  tick();
  camState.daydreamId = setInterval(tick, 2600);
}
function stopDaydream() {
  if (camState.daydreamId) { clearInterval(camState.daydreamId); camState.daydreamId = null; }
}

function openVision() {                                      // the 👁 button opens «Действия» → зрение (камера/видео)
  if (typeof selectTab === 'function') selectTab('drive');
  if (typeof selectAct === 'function') selectAct('vision');
  if (!camState.running) startDaydream();                   // idle → the substrate daydreams its held образы
}
function closeVision() {                                     // kept for callers; there is no modal to hide now
  stopDaydream();
  stopCamera();
}

const peekOpenBtn = document.getElementById('cam-peek-open');
if (peekOpenBtn) peekOpenBtn.addEventListener('click', async () => {
  if (typeof selectTab === 'function') selectTab('drive');
  if (typeof selectAct === 'function') selectAct('drive');
  // «во весь экран» = explicit opt-in to watch the ride full-rate on the tab. The auto-attach SKIPS the
  // private ride, so attach it by hand here (a user-started drive the tab attaches on its own anyway).
  try {
    if (typeof srvState !== 'undefined' && !srvState.on) {
      const s = await (await fetch('/api/sim/drive/state?pov=0')).json();
      if (s && s.ok && s.running && typeof attachServerDriveView === 'function') attachServerDriveView();
    }
  } catch (e) { /* server quiet */ }
});
const camToggleBtn = document.getElementById('cam-toggle');
if (camToggleBtn) camToggleBtn.addEventListener('click', () => { camState.running ? stopCamera() : startCamera(); });
const srvDriveBtn = document.getElementById('srv-drive-btn');
if (srvDriveBtn) srvDriveBtn.addEventListener('click', () => { srvState.on ? stopServerDrive() : startServerDrive(); });
// depth is the world's own geometry now, fed on every frame — no stereo toggle (the rendered pair was noise).
const simRecallCb = document.getElementById('sim-recall');   // «о чём думает» mosaic is costly — off by default now
if (simRecallCb) camState.showRecall = simRecallCb.checked;  // honour the checkbox on LOAD (change fires only on toggle)
if (simRecallCb) simRecallCb.addEventListener('change', () => {
  camState.showRecall = simRecallCb.checked;
  const box = document.getElementById('cam-recall');
  if (box && !simRecallCb.checked) box.innerHTML = '<span style="font-size:12px;color:#5a5a62;">выключено — быстрее</span>';
});
// иерархия и «о чём думает» — виды data-bar (selectDriveView); рендер иерархии гейтится видимостью
const videoFileBtn = document.getElementById('video-file-btn');
const videoFileInput = document.getElementById('video-file-input');
if (videoFileBtn && videoFileInput) {
  videoFileBtn.addEventListener('click', () => videoFileInput.click());
  videoFileInput.addEventListener('change', (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) startVideoFile(f);
    e.target.value = '';
  });
}
const camPreviewEl = document.getElementById('cam-preview');
if (camPreviewEl) {
  camPreviewEl.style.cursor = 'crosshair';
  camPreviewEl.addEventListener('click', (e) => {           // a SACCADE — «посмотри сюда»: the gaze jumps to
    const status = document.getElementById('cam-status');   // the click and holds ~8 frames, then saliency resumes
    if (!status) return;
    const rect = camPreviewEl.getBoundingClientRect();
    camState.pendingFocus = [(e.clientX - rect.left) / rect.width, (e.clientY - rect.top) / rect.height];
    status.textContent = '✦ перевёл взгляд сюда';
  });
}

// ── Track editor — draw a top-down outline, the substrate drives the track you drew ──
(function () {
  const ed = document.getElementById('track-editor');
  if (!ed) return;
  const ectx = ed.getContext('2d');
  let pts = [], drawing = false, lights = [], lightMode = false;   // lights: [{frac 0..1, color}]
  function lightXY(L) { const i = Math.min(pts.length - 1, Math.floor(L.frac * pts.length)); return pts[i]; }   // where a light sits on the path
  function redraw() {
    ectx.clearRect(0, 0, ed.width, ed.height);
    if (!pts.length) { ectx.fillStyle = '#5a5a62'; ectx.font = '12px sans-serif'; ectx.fillText('зажми и веди — нарисуй трассу', 14, ed.height / 2); return; }
    ectx.strokeStyle = '#46e08a'; ectx.lineWidth = 3; ectx.lineJoin = 'round'; ectx.lineCap = 'round';
    ectx.beginPath();
    pts.forEach((p, i) => i ? ectx.lineTo(p[0], p[1]) : ectx.moveTo(p[0], p[1]));
    if (pts.length > 8 && Math.hypot(pts[0][0] - pts[pts.length - 1][0], pts[0][1] - pts[pts.length - 1][1]) < 10) ectx.closePath();  // closed loop
    ectx.stroke();
    ectx.fillStyle = '#85B7EB'; ectx.beginPath(); ectx.arc(pts[0][0], pts[0][1], 4, 0, 7); ectx.fill();  // start
    lights.forEach((L) => { const xy = lightXY(L); if (!xy) return; ectx.fillStyle = L.color === 'red' ? '#ee2f2f' : '#33e047'; ectx.beginPath(); ectx.arc(xy[0], xy[1], 6, 0, 7); ectx.fill(); ectx.strokeStyle = '#0a0a0c'; ectx.lineWidth = 1.5; ectx.stroke(); });
  }
  function pos(e) { const r = ed.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  ed.addEventListener('pointerdown', (e) => {
    const p = pos(e);
    if (lightMode) {                                // place / cycle a traffic light on the nearest track point
      if (pts.length < 4) return;
      let hit = -1; lights.forEach((L, i) => { const xy = lightXY(L); if (xy && Math.hypot(xy[0] - p[0], xy[1] - p[1]) < 12) hit = i; });
      if (hit >= 0) { if (lights[hit].color === 'red') lights[hit].color = 'green'; else lights.splice(hit, 1); }  // red → green → gone
      else { let bi = 0, bd = 1e9; pts.forEach((q, i) => { const d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < bd) { bd = d; bi = i; } }); lights.push({ frac: bi / pts.length, color: 'red' }); }
      redraw(); return;
    }
    drawing = true; pts = [pos(e)]; lights = []; redraw(); ed.setPointerCapture(e.pointerId);   // a new stroke clears old lights
  });
  ed.addEventListener('pointermove', (e) => { if (!drawing) return; const p = pos(e); if (!pts.length || Math.hypot(p[0] - pts[pts.length - 1][0], p[1] - pts[pts.length - 1][1]) > 4) { pts.push(p); redraw(); } });
  window.addEventListener('pointerup', () => { drawing = false; });
  function alignTrack(p) {                        // «выравнивание» like a photo editor: smooth the shaky hand-drawn
    if (p.length < 4) return p;                   // stroke AND close the loop (a track is a circuit), then re-smooth the join
    const smooth = (arr, win, wrap) => arr.map((_, i) => {
      let x = 0, y = 0, c = 0;
      for (let k = -win; k <= win; k++) { const j = wrap ? (i + k + arr.length) % arr.length : i + k; if (j >= 0 && j < arr.length) { x += arr[j][0]; y += arr[j][1]; c++; } }
      return [x / c, y / c];
    });
    let sm = smooth(p, 2, false);                  // GENTLE — tame the hand-jitter, keep the actual corners (Igor: «повороты урежутся»)
    const last = sm[sm.length - 1], first = sm[0];
    const n = Math.max(2, Math.round(Math.hypot(first[0] - last[0], first[1] - last[1]) / 6));
    for (let i = 1; i < n; i++) { const t = i / n; sm.push([last[0] + (first[0] - last[0]) * t, last[1] + (first[1] - last[1]) * t]); }
    sm.push(first.slice());                         // explicitly CLOSE the loop (start = end)
    return smooth(sm, 2, true);                     // gentle wrap-smooth so the closing join is seamless
  }
  function applyTrack(points) {
    if (!points || points.length < 4) { const s = document.getElementById('cam-status'); if (s) s.textContent = 'нарисуй трассу — зажми и веди по полю'; return; }
    const aligned = alignTrack(points);
    pts = aligned; redraw();                        // show the ALIGNED (smoothed + closed) track back to the user
    // the SUBSTRATE drives the drawn track on the server — startServerDrive sends the curvature + your lights
    startServerDrive({ trackPts: aligned, lights: lights.map((L) => ({ frac: L.frac, color: L.color })) });
    const st = document.getElementById('cam-status'); if (st) st.textContent = 'поехали по твоей трассе ✓';
  }
  const cl = document.getElementById('track-clear'); if (cl) cl.addEventListener('click', () => { pts = []; lights = []; redraw(); });
  const ap = document.getElementById('track-apply'); if (ap) ap.addEventListener('click', () => applyTrack(pts));
  const df = document.getElementById('track-default'); if (df) df.addEventListener('click', () => { pts = []; lights = []; redraw(); if (srvState.on) startServerDrive(); });   // back to the built-in circuit
  const lt = document.getElementById('track-light'); if (lt) lt.addEventListener('click', () => { lightMode = !lightMode; lt.classList.toggle('primary', lightMode); lt.textContent = lightMode ? '💡 режим светофора ✓' : '💡 ставить светофор'; const s = document.getElementById('cam-status'); if (s && lightMode) s.textContent = 'клик по трассе ставит светофор (клик по нему: цвет / убрать)'; });
  function savedTracks() { try { return JSON.parse(localStorage.getItem('baddle_tracks') || '{}'); } catch (e) { return {}; } }
  function renderSaved() {
    const host = document.getElementById('track-saved'); if (!host) return; host.innerHTML = '';
    const t = savedTracks();
    Object.keys(t).forEach((name) => {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'drive-btn'; b.style.fontSize = '12px'; b.textContent = '▸ ' + name;
      b.addEventListener('click', () => { const d = t[name]; pts = Array.isArray(d) ? d : (d.pts || []); lights = Array.isArray(d) ? [] : (d.lights || []); redraw(); applyTrack(pts); });
      host.appendChild(b);
    });
  }
  const sv = document.getElementById('track-save'); if (sv) sv.addEventListener('click', () => {
    if (pts.length < 4) return;
    const name = prompt('Название трассы:', 'моя трасса'); if (!name) return;
    const t = savedTracks(); t[name] = { pts, lights }; localStorage.setItem('baddle_tracks', JSON.stringify(t)); renderSaved();
  });
  redraw(); renderSaved();
})();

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
  talkState.chunks = (() => { const all = talkState.chunks; return all; })();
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
      _markUserActivity();
      if (typeof loadChatThread === 'function') loadChatThread();
      if (typeof playSubstrateVoice === 'function') playSubstrateVoice(d.reply);
    } else if (d && d.heard === '') {
      // Heard a voice but not the words — surface the honest «звук без слов».
      try { triggerMemoryGhost('🗣 звук без слов'); } catch (e) {}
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

// ── SSE event bus — substrate pushes events instead of UI polling ─────
// Backend emits: wave_event (focus/dissonance/recall), intervention
// (novelty/converge), spontaneous (z-score memory emission). Frontend
// subscribers handle each kind via eventBus.on(kind, fn). Auto-reconnects
// через browser EventSource retry hint от server.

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
// the substrate's hand, arriving on its own — a chat «напиши X» or an autonomous «хочу записать» self-goal
eventBus.on('drawing', (e) => { if (window.renderIncomingDrawing) window.renderIncomingDrawing(e); });

// ⚡ prediction errors — WHERE the substrate was surprised (речь / зрение / моторика), how big, by what.
// The oddball P300-analog, live: a rare/unexpected input spikes; a predicted stream stays quiet.
const _peIcon = { 'речь': '💬', 'зрение': '👁', 'моторика': '🏎', 'причинность': '🔗' };
const _peColor = { 'речь': '#7db3ff', 'зрение': '#8ad6a0', 'моторика': '#e6a15c', 'причинность': '#c79be6' };
function _peRow(e, count) {
  const mag = Math.max(0, Math.min(1, +e.magnitude || 0));
  const col = _peColor[e.source] || '#9aa';
  const barW = Math.round(6 + mag * 90);
  return '<span style="width:18px;text-align:center;">' + (_peIcon[e.source] || '⚡') + '</span>'
    + '<span style="width:74px;color:' + col + ';font-size:11px;">' + escapeHtml(e.source || '?') + '</span>'
    + '<span style="flex:0 0 100px;height:8px;background:#17181c;border-radius:4px;overflow:hidden;">'
    + '<span style="display:block;height:100%;width:' + barW + 'px;background:' + col + ';"></span></span>'
    + '<span style="width:40px;color:#9aa;font-size:11px;">' + mag.toFixed(2) + '</span>'
    + '<span style="flex:1;color:#cfd2da;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">'
    + escapeHtml(e.trigger || '') + (e.verdict ? ' <span style="color:#e0863a;">· ' + escapeHtml(e.verdict) + '</span>' : '')
    + (count > 1 ? ' <span style="color:#6b6f7a;">×' + count + '</span>' : '') + '</span>';
}
eventBus.on('prediction_error', (e) => {
  const ul = document.getElementById('pred-error-stream');
  if (!ul) return;
  const empty = document.getElementById('pred-error-empty');
  if (empty) empty.style.display = 'none';
  const key = (e.source || '') + '|' + (e.trigger || '');
  const top = ul.firstChild;
  if (top && top._peKey === key) {                       // collapse a repeated jolt (a crashing ride, …) into one row
    top._peCount = (top._peCount || 1) + 1;
    top._peMax = Math.max(top._peMax || 0, +e.magnitude || 0);
    top.innerHTML = _peRow({ ...e, magnitude: top._peMax }, top._peCount);
    return;
  }
  const li = document.createElement('li');
  li.style.cssText = 'display:flex;align-items:center;gap:8px;padding:3px 0;border-bottom:1px solid #1c1d22;';
  li._peKey = key; li._peCount = 1; li._peMax = +e.magnitude || 0;
  li.innerHTML = _peRow(e, 1);
  ul.insertBefore(li, ul.firstChild);
  while (ul.children.length > 30) ul.removeChild(ul.lastChild);
});

const memoryClearBtn = document.getElementById('memory-clear');
if (memoryClearBtn) {
  memoryClearBtn.addEventListener('click', async () => {
    if (!confirm('Очистить phase memory? Substrate начнёт слушать с чистого листа.')) return;
    const r = await fetch('/api/memory/clear', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
    });
    const d = await r.json();
    if (d.ok) {
      // Surface the clear ack briefly в the pending slot — thread auto-
      // refreshes via state poll и shows the empty timeline.
      const slot = document.getElementById('response-meta-slot');
      if (slot) slot.textContent = `🗑 очищено ${d.cleared}`;
      if (typeof loadChatThread === 'function') loadChatThread();
    }
  });
}

const waveOnlyBtn = document.getElementById('wave-only-toggle');
if (waveOnlyBtn) {
  waveOnlyBtn.addEventListener('click', toggleWaveOnly);
  syncWaveOnlyButton();
  // Sync server-side flag к localStorage state on load — substrate's
  // autonomic LLM follows toggle even if user не click again
  fetch('/api/wave-mode', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({enabled: waveOnlyMode}),
  }).catch(() => {});
}

// Autonomous spontaneous emission — substrate surfaces matching memory
// fragment когда current state resonates. Now event-driven (SSE push
// от tick loop), не polling. Text shown visually; substrate molchит audibly.
let _lastSpontaneousAt = 0;
let _lastUserActivityAt = 0;

function _markUserActivity() { _lastUserActivityAt = Date.now(); }

const _chatForm = document.getElementById('chat-form');
if (_chatForm) _chatForm.addEventListener('submit', _markUserActivity);
const _chatInput = document.getElementById('chat-input');
if (_chatInput) _chatInput.addEventListener('input', _markUserActivity);

// Continuous input — the substrate «feels» the uncommitted buffer LIVE (cortical
// text slot via the char encoder), transient (no memory until send). Debounced;
// recomputed from the full current value so backspace self-corrects.
let _liveInputTimer = null;
function _sendLiveInput() {
  _liveInputTimer = null;
  if (!_chatInput) return;
  fetch('/api/input/live', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ buffer: _chatInput.value || '' }),
  }).catch(() => {});
}
if (_chatInput) _chatInput.addEventListener('input', () => {
  if (_liveInputTimer) clearTimeout(_liveInputTimer);
  _liveInputTimer = setTimeout(_sendLiveInput, 250);
});

// Typing cadence — inter-keystroke rhythm, the strongest identity signal.
// Privacy: we send SUMMARY STATS (mean/std/n), never the keystrokes. Folds into
// the substrate's identity channel («whose hand is this?»), consumed on send.
let _keyStamps = [];
if (_chatInput) _chatInput.addEventListener('keydown', () => {
  _keyStamps.push(performance.now());
  if (_keyStamps.length > 200) _keyStamps.shift();
});
function _consumeCadence() {
  if (_keyStamps.length < 3) { _keyStamps = []; return null; }
  const iv = [];
  for (let i = 1; i < _keyStamps.length; i++) {
    const d = _keyStamps[i] - _keyStamps[i - 1];
    if (d > 0 && d < 3000) iv.push(d);   // drop >3s pauses (not rhythm)
  }
  _keyStamps = [];
  if (iv.length < 2) return null;
  const mean = iv.reduce((a, b) => a + b, 0) / iv.length;
  const varc = iv.reduce((a, b) => a + (b - mean) * (b - mean), 0) / iv.length;
  return { mean: Math.round(mean), std: Math.round(Math.sqrt(varc)), n: iv.length };
}

// Spontaneous recall surface — substrate's z-score-outlier voice now
// lands в chat-thread as a kind=spontaneous bubble (via eventBus →
// loadChatThread refresh + /api/emissions feed). The strip-meta flashes
// «◊ в резонансе: «...»» from the eventBus hook в the substrate-strip
// block, so no separate panel needed here. Activity-gate retained so
// the strip-meta doesn't flash при the user mid-typing.
eventBus.on('spontaneous', (em) => {
  if (!em || !em.text) return;
  if (!waveOnlyMode) return;
  if (Date.now() - _lastUserActivityAt < 4000) return;
  if (Date.now() - _lastSpontaneousAt < 4000) return;
  _lastSpontaneousAt = Date.now();
});

// Heard a familiar sound — the substrate recognised an acoustic pattern it had
// stored before (Runtime._match_heard_sound, the strict outlier gate). Surface
// it like a recall: an avatar memory-ghost + the listening line.
eventBus.on('heard_familiar_sound', (evt) => {
  const sim = (evt && typeof evt.similarity === 'number')
    ? Math.round(evt.similarity * 100) : null;
  const label = sim != null ? `🔊 знакомый звук · ${sim}%` : '🔊 знакомый звук';
  try { triggerMemoryGhost(label); } catch (e) { /* avatar not ready */ }
  try {
    _threadActivity.lastSpontaneous = Date.now();
    _threadActivity.lastSpontaneousText = 'звучит знакомо…';
  } catch (e) { /* thread strip not ready */ }
});

// Recognised the SPEAKER by voice — «whose voice is this?» (core/voice_identity).
// свой = the habitual person's voice, чужой = a stranger. Surface like a familiar
// sound: an avatar ghost + a listening line. Only fires on свой/чужой (not warm-up).
eventBus.on('voice_identity', (evt) => {
  if (!evt) return;
  const prox = typeof evt.proximity === 'number' ? Math.round(evt.proximity * 100) : null;
  let label, line;
  if (evt.familiar) {
    label = prox != null ? `🎙 свой голос · ${prox}%` : '🎙 свой голос';
    line = 'узнаю твой голос…';
  } else if (evt.stranger) {
    label = '🎙 незнакомый голос';
    line = 'чей-то чужой голос…';
  } else { return; }
  try { triggerMemoryGhost(label); } catch (e) { /* avatar not ready */ }
  try {
    _threadActivity.lastSpontaneous = Date.now();
    _threadActivity.lastSpontaneousText = line;
  } catch (e) { /* thread strip not ready */ }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    closeWaveSearch();
  }
});
document.getElementById('cfg-save').addEventListener('click', async () => {
  await saveConfig();
  await refreshLlmStatus();
});

const loadLlmBtn = document.getElementById('cfg-load-llm');
if (loadLlmBtn) loadLlmBtn.addEventListener('click', loadLlmModels);

const loadEmbedBtn = document.getElementById('cfg-load-embed');
if (loadEmbedBtn) loadEmbedBtn.addEventListener('click', loadEmbedPresets);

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
      .replace(/`([^`]+)`/g, '$1')               // inline code
      .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')   // links → text
      .replace(/\s+/g, ' ').trim())
    .filter(p => p.length >= 3);
}

// Load a book file → parse → LIVE it through the wave straight away, in batches —
// no textarea middleman. .fb2 = FictionBook XML; .txt = paragraphs split on blank
// lines. source label = the filename (stem). Progress shown in #book-status.
async function feedBookFile(file, opts = {}) {
  const nodeType = opts.nodeType || 'book_text';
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
        body: JSON.stringify({text: chunk, source, max_sentences: 400, node_type: nodeType}),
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

// Self-ingest — feed the substrate its OWN physics docs (.md) as `self_physics`:
// excluded from analogy tuning-forks (no physics→physics bridging), still in RAG.
const selfIngestBtn = document.getElementById('self-ingest-btn');
const selfIngestInput = document.getElementById('self-ingest-file');
if (selfIngestBtn && selfIngestInput) {
  selfIngestBtn.addEventListener('click', () => selfIngestInput.click());
  selfIngestInput.addEventListener('change', async (e) => {
    const files = Array.from(e.target.files || []);
    const statusEl = document.getElementById('book-status');
    for (let i = 0; i < files.length; i++) {
      if (statusEl) statusEl.textContent = `🧠 self-ingest ${i + 1}/${files.length}: ${files[i].name}…`;
      await feedBookFile(files[i], {nodeType: 'self_physics', sourcePrefix: 'self:'});
    }
    if (statusEl && files.length) statusEl.textContent = `✓ self-ingest: ${files.length} док(ов) прожито как self_physics`;
    selfIngestInput.value = '';  // reset so the same files can be re-loaded
  });
}

// Background auto-tick lives на server (run.py starts daemon thread).
// UI просто polls /api/state каждые N ms к refresh display.

// Tab nav wiring
document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => selectTab(btn.dataset.tab));
});

// Tool flyout [+] — collapses the old input-actions row into one popover left
// of send (chunk 4). The buttons keep their own handlers (by id / data-open-
// modal); this only toggles the popover's visibility.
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
  // Close after picking a modal / breath action (modes-trigger keeps its own dropdown).
  fly.querySelectorAll('[data-open-modal], #breath-pacer-btn').forEach((b) =>
    b.addEventListener('click', close));
  // Close on outside click.
  document.addEventListener('click', (e) => {
    if (fly.hasAttribute('hidden')) return;
    if (fly.contains(e.target) || e.target === btn) return;
    close();
  });
})();

// Avatar → Metrics tab. The strip shows только живое (avatar + изменения +
// listening); full breakdown / dynamics live в Metrics. Click avatar to dive.
const _avatarEl = document.getElementById('substrate-avatar');
if (_avatarEl) {
  _avatarEl.style.cursor = 'pointer';
  _avatarEl.setAttribute('title', 'все метрики + динамика → Metrics');
  _avatarEl.addEventListener('click', () => selectTab('metrics'));
}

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
      // Auto-populate the model + embedder dropdowns from the live server so the
      // user can actually pick one (Igor п3/п4) — they were empty until «Load»
      // was clicked, so save would send an empty model.
      Promise.resolve(loadConfig()).then(() => {
        if (typeof loadLlmModels === 'function') loadLlmModels();
        if (typeof loadEmbedPresets === 'function') loadEmbedPresets();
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

// Generic modal open (Igor #1/#2) — кнопки Идея / Загрузить в Assistant.
document.querySelectorAll('[data-open-modal]').forEach(btn => {
  btn.addEventListener('click', () => {
    const id = btn.getAttribute('data-open-modal');
    const m = document.getElementById(id);
    if (!m) return;
    m.removeAttribute('hidden');
    if (id === 'idea-modal' && typeof loadIdeaPool === 'function') loadIdeaPool();
  });
});

// Analogy (камертон) — substrate conveys a concept via the user's OWN
// well-known nodes (phase-portrait resonance). Degrades to forks-only offline.
