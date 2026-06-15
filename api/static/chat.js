async function tick(n) {
  try {
    const r = await fetch('/api/tick', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({n}),
    });
    renderState(await r.json());
    const [trajR, seR] = await Promise.all([
      fetch('/api/trajectory?limit=200'),
      fetch('/api/sync-error'),
    ]);
    const traj = (await trajR.json()).trajectory || [];
    renderTrajectory(traj);
    renderSyncError(await seR.json());
    // Refresh per-tab content
    if (currentTab === 'metrics') { loadMetrics(); loadWave(); }
  } catch (e) { console.error(e); }
}

// Wave-only mode toggle — persistent via localStorage. When on,
// /api/chat skips LLM, response = resonance items как substrate's
// «голос». Pure wave dialog — substrate quotes its own memory.
let waveOnlyMode = localStorage.getItem('baddle_wave_only') === '1';

function syncWaveOnlyButton() {
  const btn = document.getElementById('wave-only-toggle');
  if (!btn) return;
  btn.classList.toggle('is-on', waveOnlyMode);
  btn.title = waveOnlyMode
    ? 'Волновой режим: substrate отвечает резонансом, без LLM'
    : 'LLM режим — кликни чтобы переключиться в волновой';
}

function toggleWaveOnly() {
  waveOnlyMode = !waveOnlyMode;
  localStorage.setItem('baddle_wave_only', waveOnlyMode ? '1' : '0');
  syncWaveOnlyButton();
  // Sync server-side flag — gates ALL LLM activity (chat + autonomic
  // background triggers like DMN scout / REM emotional / G4 wave probe).
  fetch('/api/wave-mode', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({enabled: waveOnlyMode}),
  }).catch(e => console.error('wave-mode sync failed', e));
}

async function sendChat(text, opts) {
  opts = opts || {};
  setResponsePending(text);
  // User-side ripple — wave going INTO substrate (cyan)
  try { triggerAvatarChatRipple('in'); } catch (e) {}
  try {
    const body = {text, wave_only: waveOnlyMode};
    if (opts.preferChat) body.prefer_chat = true;
    try { const _cad = _consumeCadence(); if (_cad) body.cadence = _cad; } catch (e) {}
    const r = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    // Substrate-side ripple — fire on ANY response (success OR error),
    // substrate has processed and replied. Color same gold к visually
    // distinguish от incoming cyan.
    try { triggerAvatarChatRipple('out'); } catch (e) {}
    if (d.error) {
      renderResponse('⚠ ' + d.error, null);
      return;
    }
    renderResponse(d.response, d.response_id, !!d.wave_only, d.wave_resonance_items || []);
    // Convergence ack — strip-meta «◊ сошёлся» fires already via the
    // think_complete SSE; no need for separate UI element. Same для
    // intent (task/observation → workspace draft bubble appears в the
    // thread via workspace_draft SSE → loadChatThread refresh).
    // Trigger memory ghost if resonance fired — visual «substrate recalled»
    if (d.wave_resonance && d.wave_resonance.length > 0) {
      const firstLine = d.wave_resonance[0]
        .replace(/^\s*[•·\-]\s*/, '')
        .trim()
        .slice(0, 40);
      triggerMemoryGhost(firstLine || 'отозвалось');
    }
    // Substrate's own voice — formant synth, same function as the cochlear
    // path it hears through (symmetric one-function-for-text-and-audio).
    // Skip empty / wave-only replies. Mute via audio-toggle or the
    // audio-ch-voices mixer slider; respects both.
    try {
      if (d.response && !d.wave_only) playSubstrateVoice(d.response);
    } catch (e) {}
    if (d.state) renderState(d.state);
  } catch (e) {
    renderResponse('⚠ ' + e.message, null);
  }
}

function setResponsePending(userText) {
  // Pending ack — slot above chat-thread says «◊ baddle думает на...»
  // while server processes. Chat reply lands в the thread as a bubble
  // when /api/chat returns (renderResponse → loadChatThread).
  const slot = document.getElementById('response-meta-slot');
  if (slot) slot.textContent = `baddle думает на «${(userText||'').slice(0, 40)}»...`;
}

function renderResponse(text, nodeId, waveOnly, items) {
  // Chat reply persisted на server (baddle_response / wave_response
  // graph node) → /api/chat-history picks it up. Refresh the thread
  // и clear the pending slot. The reply itself renders as a bubble.
  const slot = document.getElementById('response-meta-slot');
  if (slot) slot.textContent = '';
  if (typeof loadChatThread === 'function') loadChatThread();
}

// Substrate's own voice — POST text → /api/voice/say returns WAV, play it.
// NO text-keyed cache: prosody is LIVE (substrate_voice_params shapes f0/tempo
// per utterance) and the engine is the chosen voice (Piper ruslan/irina, or the
// formant fallback). Volume from the master audio-volume slider; globally muted
// when audio-toggle isn't is-on.
//   opts.skipIfBusy — autonomous voices (inner voice / thoughts) must not pile
//   up: skip if something is already speaking. Chat replies omit it (always play).
let _voiceAudio = null;     // currently-playing Audio, or null when idle
let _voicePending = false;  // a /api/voice/say fetch is in flight (guards the await gap)
let _voiceEndedAt = 0;      // wall-clock of the last playback end (echo-gate tail)
function substrateVoiceBusy() { return !!(_voiceAudio || _voicePending); }
// Echo gate — true while baddle SPEAKS plus a short tail for room reverb. The mic
// loop checks this and stops feeding audio so baddle never hears its OWN voice
// (self-resonance / self-transcription / mistaking itself for a stranger). Tail
// covers the decay after the Audio element ends.
const _VOICE_ECHO_TAIL_MS = 600;
function substrateVoiceSpeaking() {
  return substrateVoiceBusy() || (Date.now() - _voiceEndedAt < _VOICE_ECHO_TAIL_MS);
}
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
    const r = await fetch('/api/voice/say', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text}),
    });
    if (!r.ok) return;
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = new Audio(url);
    a.volume = Math.max(0, Math.min(1, gain));
    const done = () => { try { URL.revokeObjectURL(url); } catch (e) {} if (_voiceAudio === a) _voiceAudio = null; _voiceEndedAt = Date.now(); };
    a.onended = done; a.onerror = done;
    _voiceAudio = a;
    a.play().catch(() => {});  // autoplay restrictions — silently ignore
  } finally {
    if (opts.skipIfBusy) _voicePending = false;
  }
}

// ── Substrate avatar (living organism animation) ────────────────────

