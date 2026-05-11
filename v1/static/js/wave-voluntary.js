// ── Wave voluntary polling — proactive «companion говорит» в чат ────
//
// Wave proxy roles 1/4/5 — REACTIVE voluntary (response к explicit query).
// This module — PROACTIVE voluntary: wave injects messages без user trigger
// когда z>3σ recall fires. UI polls /wave/voluntary каждые 30s, prepends
// new entries as inline chat messages с distinctive marker «🌊».
//
// Architectural difference от alerts:
//   alerts.js     — workspace alerts tray (system-generated feel)
//   this module   — companion's voice in chat stream (intimate inline feel)
//
// Same emission source (generator) — different UI surface.

let _waveVoluntaryPolling = false;
let _waveVoluntaryLastTick = 0;
const WAVE_VOLUNTARY_INTERVAL_MS = 30000;  // 30 sec — matches idle loop cadence

async function waveVoluntaryPoll() {
  if (!_waveVoluntaryPolling) return;
  try {
    const r = await fetch('/wave/voluntary?since_tick=' + _waveVoluntaryLastTick + '&z_threshold=3.0');
    const d = await r.json();
    if (d.messages && d.messages.length > 0) {
      d.messages.forEach(msg => {
        if (msg.tick > _waveVoluntaryLastTick) {
          _waveVoluntaryLastTick = msg.tick;
        }
        // Inject as inline chat message via existing flow
        if (typeof assistAddMsg === 'function') {
          assistAddMsg('assistant', msg.text, {
            mode:        'wave_voluntary',
            wave_voluntary: true,
            tick:        msg.tick,
            kind:        msg.kind,
            coherence:   msg.coherence,
          }, /*persist=*/false);
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
        }
      });
    }
    if (d.session_tick && d.session_tick > _waveVoluntaryLastTick) {
      _waveVoluntaryLastTick = d.session_tick;
    }
  } catch (e) {
    console.debug('waveVoluntaryPoll failed', e);
  }
}

function waveVoluntaryStart() {
  if (_waveVoluntaryPolling) return;
  _waveVoluntaryPolling = true;
  // Initial fetch sets baseline tick — don't backflood старыми emissions
  fetch('/wave/voluntary?since_tick=999999999').then(r => r.json()).then(d => {
    _waveVoluntaryLastTick = d.session_tick || 0;
  }).catch(() => {});
  setInterval(waveVoluntaryPoll, WAVE_VOLUNTARY_INTERVAL_MS);
  console.log('[wave_voluntary] polling started, interval', WAVE_VOLUNTARY_INTERVAL_MS, 'ms');
}

function waveVoluntaryStop() {
  _waveVoluntaryPolling = false;
}

// Auto-start when assistant.js bootstrap runs (deferred к after page load)
window.addEventListener('load', () => {
  // Give core scripts time to initialize (alerts polling, etc.)
  setTimeout(() => {
    if (typeof assistAddMsg === 'function') {
      waveVoluntaryStart();
    }
  }, 2000);
});
