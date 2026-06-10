// notify.js — the assertiveness ladder reaching PAST the app window.
//
// This is NOT a new notification system and NOT a reminder/streak engine (the
// «субстрат ждёт молча» guard, substrate-now §13c, stays intact). It is the ONE
// Authority dial (substrate.assertiveness — the same knob that gates the in-app
// proactive voice) reaching the OS when, and only when, ALL of:
//   1. you dialed it to speak/argue (≥ 0.55 — VOICE_SPEAK, self_goals.voice_level);
//   2. the tab is hidden (you're not in the app — nothing to deliver in-app);
//   3. a genuinely NEW proactive-voice emission appeared (briefing / камертон /
//      жизнь / spontaneous — the substrate reaching toward you, not its scratch
//      thoughts like scout/pump).
// At the 0.5 default (chip) and below (silent) it never fires — silent stays
// silent. No polling while the tab is visible (the in-app feed owns that).

(() => {
  const LS_KEY = 'baddle_notify_last_ts';
  // Proactive VOICE only — the substrate reaching out. Internal-thought emissions
  // (scout/pump/collapse/rem/idea/draft) are NOT pushed: that would be nagging.
  const PROACTIVE_KINDS = new Set(['briefing', 'analogy_probe', 'life', 'spontaneous']);
  const VOICE_SPEAK_FLOOR = 0.55;   // mirrors process/self_goals.voice_level (VOICE_SPEAK)
  const POLL_MS = 60000;

  let _assertiveness = 0.5;         // refreshed from /api/config

  function _lastTs() {
    try { return parseFloat(localStorage.getItem(LS_KEY)) || 0; }
    catch (e) { return 0; }
  }
  function _markTs(ts) {
    try { localStorage.setItem(LS_KEY, String(ts)); } catch (e) {}
  }

  async function refreshAssertiveness() {
    try {
      const r = await fetch('/api/config');
      const d = await r.json();
      if (typeof d.assertiveness === 'number') _assertiveness = d.assertiveness;
    } catch (e) {}
  }
  // Exposed so settings.js can push the new value the instant the slider moves
  // (no wait for the next refresh) and request permission at the same moment.
  window.baddleNotifySetAssertiveness = (v) => {
    if (typeof v === 'number') _assertiveness = v;
  };
  window.baddleNotifyEnabledLevel = () => _assertiveness >= VOICE_SPEAK_FLOOR;

  async function poll() {
    if (document.visibilityState !== 'hidden') return;          // in-app feed owns visible
    if (_assertiveness < VOICE_SPEAK_FLOOR) return;             // silent / chip → stay silent
    if (!('Notification' in window) || Notification.permission !== 'granted') return;
    const since = _lastTs();
    try {
      const url = '/api/emissions?limit=10' + (since ? ('&since=' + since) : '');
      const r = await fetch(url);
      const d = await r.json();
      const proactive = (d.emissions || [])
        .filter((e) => PROACTIVE_KINDS.has(e.kind) && e.text && (e.ts || 0) > since);
      if (!proactive.length) {
        // Advance the cursor past anything seen so a quiet poll doesn't re-fire later.
        if (d.now_ts) _markTs(Math.max(since, d.now_ts));
        return;
      }
      proactive.sort((a, b) => (a.ts || 0) - (b.ts || 0));
      // One notification per poll — the latest proactive voice (no burst spam).
      const latest = proactive[proactive.length - 1];
      const meta = (typeof EMISSION_KIND_META !== 'undefined'
        && EMISSION_KIND_META[latest.kind]) || { emoji: '◊', label: 'baddle' };
      const n = new Notification(`${meta.emoji} baddle`, {
        body: String(latest.text).slice(0, 180),
        tag: 'baddle-proactive',     // collapses, never stacks a pile
        silent: false,
      });
      n.onclick = () => { window.focus(); n.close(); };
      _markTs(latest.ts || d.now_ts || (Date.now() / 1000));
    } catch (e) {}
  }

  // Poll on a slow cadence; cheap when visible / dialed-down (early-returns).
  // Also poll the moment the tab is hidden, so a fresh reach-out lands promptly.
  setInterval(poll, POLL_MS);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden') poll();
  });
  refreshAssertiveness();
})();
