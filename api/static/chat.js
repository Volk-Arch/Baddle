async function sendChat(text) {
  setResponsePending(text);
  try {
    const r = await fetch('/api/chat', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text}) });
    const d = await r.json();
    if (d.error) { renderResponse('⚠ ' + d.error); return; }
    renderResponse();
    if (d.audio) playCortexAudio(null, { audio: d.audio });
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
  const body = endpoint === '/api/voice/body';
  if (opts.force && slot) slot.textContent = body ? 'Снимаю звук с голосовых контактов…' : endpoint.includes('wave') ? '〰 снимаю звук с живой 10D волны H(t)…' : '🗣 разворачиваю 10D кристалл MC_ph в фонемы…';
  if (opts.skipIfBusy) _voicePending = true;
  try {
    let url;
    if (opts.audio) {
      url = 'data:audio/wav;base64,' + opts.audio;
    } else {
      const r = await fetch(endpoint, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}' });
      if (!r.ok) {
        if (opts.force && slot) slot.textContent = '⚠ в кристалле пока нет активной волны для озвучки';
        return;
      }
      const ph = r.headers.get('X-Phonemes');
      if (opts.force && slot) slot.textContent = body ? 'Голосовые контакты за последнюю секунду' : ph ? `фонемы из MC_ph: /${ph}/` : '〰 звучит живая волна H(t)';
      url = URL.createObjectURL(await r.blob());
    }
    const a = new Audio(url);
    a.volume = Math.max(0, Math.min(1, gain));
    const done = () => { if (!opts.audio) URL.revokeObjectURL(url); if (_voiceAudio === a) _voiceAudio = null; };
    a.onended = done; a.onerror = done;
    _voiceAudio = a;
    a.play().catch(done);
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

let _voiceAudio = null;
let _voicePending = false;
function substrateVoiceBusy() { return !!(_voiceAudio || _voicePending); }
