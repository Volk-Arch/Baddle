async function tick(n) {
  try {
    const r = await fetch('/api/tick', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({n}) });
    renderState(await r.json());
    const traj = (await (await fetch('/api/trajectory?limit=200')).json()).trajectory || [];
    renderTrajectory(traj);
  } catch (e) { console.error(e); }
}

async function sendChat(text) {
  setResponsePending(text);
  try {
    const r = await fetch('/api/chat', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text}) });
    const d = await r.json();
    if (d.error) { renderResponse('⚠ ' + d.error); return; }
    renderResponse(d.response);
    try { if (d.response) playSubstrateVoice(d.response); } catch (e) {}
    if (d.state) renderState(d.state);
  } catch (e) {
    renderResponse('⚠ ' + e.message);
  }
}

function setResponsePending(userText) {
  const slot = document.getElementById('response-meta-slot');
  if (slot) slot.textContent = `baddle думает на «${(userText || '').slice(0, 40)}»...`;
}

function renderResponse() {
  const slot = document.getElementById('response-meta-slot');
  if (slot) slot.textContent = '';
  if (typeof loadChatThread === 'function') loadChatThread();
}

// Голос субстрата: текст → /api/voice/say → WAV. Просодия живая (высота и темп из состояния), кэша нет.
let _voiceAudio = null;
let _voicePending = false;
let _voiceEndedAt = 0;
function substrateVoiceBusy() { return !!(_voiceAudio || _voicePending); }
const _VOICE_ECHO_TAIL_MS = 600;
function substrateVoiceSpeaking() { return substrateVoiceBusy() || (Date.now() - _voiceEndedAt < _VOICE_ECHO_TAIL_MS); }
window.substrateVoiceSpeaking = substrateVoiceSpeaking;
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
    const done = () => { try { URL.revokeObjectURL(url); } catch (e) {} if (_voiceAudio === a) _voiceAudio = null; _voiceEndedAt = Date.now(); };
    a.onended = done; a.onerror = done;
    _voiceAudio = a;
    a.play().catch(() => {});
  } finally {
    if (opts.skipIfBusy) _voicePending = false;
  }
}
