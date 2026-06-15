/**
 * Audio channels — which of the substrate's voices are spoken aloud, and by which
 * engine. Engine + per-channel toggles mirror /api/config (voice, speak_inner_voice,
 * speak_thoughts); the hero audio popup and the Settings controls both drive this
 * one object, so they stay in sync. Playback reuses playSubstrateVoice (chat.js) —
 * gated by the master audio-toggle + volume, so muting the master mutes every channel.
 *
 * Channels:
 *   chat     — substrate replies (always; the existing master audio-toggle governs it)
 *   inner    — the inner voice (DMN monologue про current_focus)        [opt-in]
 *   thoughts — the emission feed (scout / life / pump / briefing / …)     [opt-in]
 * Autonomous channels use skipIfBusy so they never pile up into a cacophony.
 */
const audioCh = {
  voice: 'ruslan',
  inner: false,
  thoughts: false,
  available: ['formant', 'ruslan', 'irina'],
  _lastInner: '',
  _lastThoughtTs: Date.now() / 1000,   // skip whatever's already in the feed on load

  async load() {
    try {
      const d = await (await fetch('/api/config')).json();
      this.voice = d.voice || 'ruslan';
      this.inner = !!d.speak_inner_voice;
      this.thoughts = !!d.speak_thoughts;
      if (Array.isArray(d.voices_available)) this.available = d.voices_available;
      this.syncUI();
    } catch (e) { /* config unreachable — keep defaults */ }
  },

  // Apply a change locally, reflect it in every control, persist to the backend.
  async set(patch) {
    Object.assign(this, patch);
    this.syncUI();
    const body = {};
    if ('voice' in patch) body.voice = patch.voice;
    if ('inner' in patch) body.speak_inner_voice = patch.inner;
    if ('thoughts' in patch) body.speak_thoughts = patch.thoughts;
    try {
      await fetch('/api/config', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body),
      });
    } catch (e) { /* offline — UI already updated optimistically */ }
  },

  // Reflect state into BOTH the hero popup and the Settings controls.
  syncUI() {
    document.querySelectorAll('[data-voice-pick]').forEach(b => {
      const v = b.getAttribute('data-voice-pick');
      b.classList.toggle('is-active', v === this.voice);
      b.disabled = (v !== 'formant' && !this.available.includes(v));
    });
    const sel = document.getElementById('cfg-voice');
    if (sel) sel.value = this.voice;
    [['ch-inner', 'inner'], ['ch-thoughts', 'thoughts'],
     ['cfg-speak-inner', 'inner'], ['cfg-speak-thoughts', 'thoughts']].forEach(([id, k]) => {
      const el = document.getElementById(id);
      if (el) el.checked = this[k];
    });
  },

  // Hook: called by renderInnerVoice on each state poll. Speaks a NEW inner line.
  speakInner(text) {
    if (!this.inner || !text || text === this._lastInner) return;
    this._lastInner = text;
    if (typeof playSubstrateVoice === 'function') playSubstrateVoice(text, {skipIfBusy: true});
  },

  // Hook: called by loadChatThread with the current emission items. Speaks the
  // newest one past the cursor (skip-if-busy keeps a burst from flooding).
  speakThoughts(emissions) {
    if (!this.thoughts || !Array.isArray(emissions)) return;
    let newest = null;
    for (const e of emissions) {
      const ts = +e.ts || 0;
      if (ts > this._lastThoughtTs && e.text && (!newest || ts > newest.ts)) {
        newest = {ts, text: String(e.text)};
      }
    }
    if (newest) {
      this._lastThoughtTs = newest.ts;
      if (typeof playSubstrateVoice === 'function') playSubstrateVoice(newest.text, {skipIfBusy: true});
    }
  },
};
window.audioCh = audioCh;

// Hero audio popup (small button by Presence) + Settings checkboxes — all routed
// through audioCh.set so every surface stays in sync.
// Mirror the canonical master toggle (audio-toggle) + volume (audio-volume) into
// the hero popup. The hero controls are REMOTES — they drive those canonical
// elements (which playSubstrateVoice + interaction.js own); this reflects state back.
function _syncMaster() {
  const m = document.getElementById('audio-toggle');
  const v = document.getElementById('audio-volume');
  const hm = document.getElementById('audio-cur-master');
  const hv = document.getElementById('audio-cur-volume');
  const on = m ? m.classList.contains('is-on') : true;
  if (hm) { hm.textContent = on ? '🔊' : '🔇'; hm.classList.toggle('is-off', !on); }
  if (hv && v) hv.value = v.value;
}

// The brand-hover popup (#brand-pop) opens on hover over the baddle title and holds
// the quick settings + metrics. Hover-open with a close delay so moving the mouse
// from the title into the popup (or between its controls) doesn't dismiss it.
function _setupBrandPop() {
  const brand = document.querySelector('.beetle-brand');
  const pop = document.getElementById('brand-pop');
  if (!brand || !pop) return;
  let t = null;
  const show = () => { if (t) { clearTimeout(t); t = null; } pop.hidden = false; _syncMaster(); };
  const hideSoon = () => { if (t) clearTimeout(t); t = setTimeout(() => { pop.hidden = true; }, 350); };
  brand.addEventListener('mouseenter', show);
  brand.addEventListener('mouseleave', hideSoon);
  pop.addEventListener('mouseenter', show);
  pop.addEventListener('mouseleave', hideSoon);
}

function _setupAudioChannels() {
  // Voice picker (brand-pop buttons) — set the engine through audioCh.
  document.querySelectorAll('[data-voice-pick]').forEach(b =>
    b.addEventListener('click', () => audioCh.set({voice: b.getAttribute('data-voice-pick')})));
  const ci = document.getElementById('ch-inner');
  if (ci) ci.addEventListener('change', () => audioCh.set({inner: ci.checked}));
  const ct = document.getElementById('ch-thoughts');
  if (ct) ct.addEventListener('change', () => audioCh.set({thoughts: ct.checked}));
  // Master on/off + volume — proxy the canonical audio-toggle / audio-volume so the
  // existing toggle/persist logic (interaction.js) stays the single source.
  const hm = document.getElementById('audio-cur-master');
  if (hm) hm.addEventListener('click', () => {
    const m = document.getElementById('audio-toggle'); if (m) m.click(); _syncMaster();
  });
  const hv = document.getElementById('audio-cur-volume');
  if (hv) hv.addEventListener('input', () => {
    const v = document.getElementById('audio-volume'); if (v) v.value = hv.value;
  });
  // Settings «Аудио каналы» modal mirrors the same toggles.
  const si = document.getElementById('cfg-speak-inner');
  if (si) si.addEventListener('change', () => audioCh.set({inner: si.checked}));
  const st = document.getElementById('cfg-speak-thoughts');
  if (st) st.addEventListener('change', () => audioCh.set({thoughts: st.checked}));
  _syncMaster();
  _setupBrandPop();
}

document.addEventListener('DOMContentLoaded', () => { audioCh.load(); _setupAudioChannels(); });
