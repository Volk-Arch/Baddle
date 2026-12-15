async function sendChat(text) {
  setResponsePending(text);
  try {
    const r = await fetch('/api/chat', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text}) });
    const d = await r.json();
    if (d.error) { renderResponse('⚠ ' + d.error); return; }
    renderResponse();
    try {
      const mode = d.speech_mode || 'llm';
      if (mode === 'phonemes') playCortexAudio('/api/voice/phoneme_thought');
      else if (mode === 'wave') playCortexAudio('/api/voice/wave_audio');
      else if (d.response) playSubstrateVoice(d.response);
    } catch (e) {}
  } catch (e) {
    renderResponse('⚠ ' + e.message);
  }
}

async function playCortexAudio(endpoint, opts) {
  opts = opts || {};
  const audioBtn = document.getElementById('audio-toggle');
  if (!opts.force && audioBtn && !audioBtn.classList.contains('is-on')) return;
  if (opts.skipIfBusy && substrateVoiceBusy()) return;
  const volSlider = document.getElementById('audio-volume');
  const gain = volSlider ? (+volSlider.value / 100) : 0.8;
  if (gain <= 0) return;
  const slot = document.getElementById('response-meta-slot');
  if (opts.force && slot) slot.textContent = endpoint.includes('wave') ? '〰 снимаю звук с живой 10D волны H(t)…' : '🗣 разворачиваю 10D кристалл MC_ph в фонемы…';
  if (opts.skipIfBusy) _voicePending = true;
  try {
    const r = await fetch(endpoint, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}' });
    if (!r.ok) {
      if (opts.force && slot) slot.textContent = '⚠ в 10D кристалле пока нет активной волны для озвучки (сначала скажи что-нибудь или загрузи текст)';
      return;
    }
    const ph = r.headers.get('X-Phonemes');
    if (opts.force && slot) slot.textContent = ph ? `фонемы из MC_ph: /${ph}/` : '〰 звучит живая 10D волна H(t) (обратная кохлея)';
    const url = URL.createObjectURL(await r.blob());
    const a = new Audio(url);
    a.volume = Math.max(0, Math.min(1, gain));
    const done = () => { try { URL.revokeObjectURL(url); } catch (e) {} if (_voiceAudio === a) _voiceAudio = null; };
    a.onended = done; a.onerror = done;
    _voiceAudio = a;
    a.play().catch(() => {});
  } finally {
    if (opts.skipIfBusy) _voicePending = false;
  }
}

function setResponsePending(userText) {
  const slot = document.getElementById('response-meta-slot');
  if (slot) slot.textContent = `baddle думает на «${(userText || '').slice(0, 40)}»...`;
}

// Ответ уже в ленте (`/api/chat-history`): слот ожидания пустеет, а ошибка остаётся в нём — её видно пользователю.
function renderResponse(error) {
  const slot = document.getElementById('response-meta-slot');
  if (slot) slot.textContent = error || '';
  if (typeof loadChatThread === 'function') loadChatThread();
}

// Голос субстрата: текст → /api/voice/say → WAV, голос нейтрален; кэша нет.
let _voiceAudio = null;
let _voicePending = false;
function substrateVoiceBusy() { return !!(_voiceAudio || _voicePending); }
async function playSubstrateVoice(text, opts) {
  opts = opts || {};
  const audioBtn = document.getElementById('audio-toggle');
  if (audioBtn && !audioBtn.classList.contains('is-on')) return;
  if (opts.skipIfBusy && substrateVoiceBusy()) return;
  const volSlider = document.getElementById('audio-volume');
  const gain = volSlider ? (+volSlider.value / 100) : 0.7;
  if (gain <= 0) return;
  if (opts.skipIfBusy) _voicePending = true;
  try {
    const r = await fetch('/api/voice/say', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text}) });
    if (!r.ok) return;
    const url = URL.createObjectURL(await r.blob());
    const a = new Audio(url);
    a.volume = Math.max(0, Math.min(1, gain));
    const done = () => { try { URL.revokeObjectURL(url); } catch (e) {} if (_voiceAudio === a) _voiceAudio = null; };
    a.onended = done; a.onerror = done;
    _voiceAudio = a;
    a.play().catch(() => {});
  } finally {
    if (opts.skipIfBusy) _voicePending = false;
  }
}
