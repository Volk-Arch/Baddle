async function sendChat(text) {
  setResponsePending(text);
  try {
    const r = await fetch('/api/chat', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text}) });
    const d = await r.json();
    if (d.error) { renderResponse('⚠ ' + d.error); return; }
    renderResponse();
    try { if (d.response) playSubstrateVoice(d.response); } catch (e) {}
  } catch (e) {
    renderResponse('⚠ ' + e.message);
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
