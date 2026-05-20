# Baddle's life in the chat — design plan (Igor's follow-ups)

Igor's questions after the Goals-tab redesign (#4+#5, done by another session).
He wants a PLAN, not implementation. Hand this to the next session.

## Unifying theme

All four points converge on one move: **baddle narrates its life through the
CHAT** — morning briefing, live actions + task lifecycle, evening recap — in
its own chem-grounded voice, volume-gated by `assertiveness` (the knob already
built). The **Goals tab becomes a read-only overview + change-log** (зашёл
посмотреть), not where you "do" things. And **baddle's self-created tasks
become real behavioural drivers**, not just bookkeeping.

## What already exists (REUSE — don't rebuild)

- **Chat = unified feed.** `#chat-thread` merges `/api/chat-history` (user +
  baddle turns) with `/api/emissions` non-chat kinds, by ts, as `role-emission`
  bubbles, **salience-gated** (main.js:6226-6244; css `.role-emission`;
  docs/paradigm.md:94). `process/emissions.collect()` currently surfaces:
  antenna / spontaneous / scout / pump / collapse / idea / draft (+ chat).
  → Putting MORE of baddle's life into chat = feeding it through this emission
  mechanism. NOT a new channel.
- **Event stream.** `_emit_event(kind,payload)` → `_recent_events` → SSE.
  Already emitted but NOT in the chat feed: self_goal_set, self_goal_resolved,
  plan_proposed, user_action(rest), day_journal, 4f_journal, habit_journal,
  end_of_day_satisfaction, introspection.
- **Morning briefing:** `Runtime.morning_briefing()` (runtime.py:2047) +
  `/api/briefing/morning`, regime-driven. Shown on Goals tab (collapsed).
- **Self-direction loop:** `process/self_goals.py` — maybe_set_own_goal
  (recovery/arc), maybe_resolve_own_goals (complete → valence/agency lift +
  Hebbian; miss → dip). RPE feedback already wired.
- **Day reflection bits:** maybe_reflect_on_day (LOW-day journal),
  maybe_end_of_day_satisfaction (good-day lift), event_compressor (per-day
  event summary), DailyChemLog (completed_count + chem trajectory).
- **Assertiveness knob:** `substrate.assertiveness ∈ [0,1]` +
  `self_goals.voice_level()` (silent/chip/speak/argue) — THE volume gate.
- **Scout hook:** `process/curiosity.maybe_scout()` (curiosity.py:127) — the
  place to bias autonomic exploration (Slice 5 arc/recovery).

## Slices (suggested order)

### Slice 1 — Goals tab = overview + change-log  [framing point]
Goals = "зашёл посмотреть". Add a read-only **change-log**: task/goal lifecycle
(created / started / done / missed, self_goal_set/resolved, plan_proposed,
user_action) newest-first. Compose from `event_compressor` daily + live
`_recent_events` (filter to lifecycle kinds) — reuse `/api/events/history` or a
thin `/api/goals/changelog`. No new store. The "doing" narration moves to chat
(Slice 2); Goals is the quiet full record.

### Slice 2 — route baddle's actions into chat, assertiveness-gated  [framing + Q1]
Make the lifecycle/action events appear as `role-emission` bubbles in
`#chat-thread`. Cleanest: extend `emissions.collect()` (or a sibling feed the UI
merges the same way) to include the salient lifecycle kinds — self_goal_set/
resolved, plan_proposed, user_action, briefings. Phrase ОТ chem (substrate
voice), not a robot log.
- **Gate by assertiveness** via `voice_level`: silent → only Goals change-log;
  chip → terse one-liner; speak/argue → full chat bubble. Reuses the knob,
  prevents chat noise.
- **DRY:** one event stream, two views — Goals change-log (full, quiet) + chat
  (salient, voiced). Don't duplicate logic.

### Slice 3 — morning briefing → chat  [Q1]
Post `morning_briefing()` into chat as a proactive substrate message, once per
morning (gate: morning hours + once/day + `_llm_active`). The "утром baddle сам
пишет" vision (Igor's other-LLM chat + autonomous-life). Emit as an emission
kind (e.g. `briefing`) so it flows through the existing chat merge. Becomes a
conversation opener; the Goals panel can stay or drop (chat is primary now).

### Slice 4 — evening briefing «что реально сделано» → chat  [Q3]
New `maybe_evening_briefing(rt)` (gate like maybe_reflect_on_day: evening,
once/day, LLM-active). COMPOSES existing pieces into one recap → chat:
- completed tasks/goals today (graph, done_ts == today)
- chem/mood trajectory (DailyChemLog today: valence/energy means, named_state)
- notable events (event_compressor today)
- → LLM writes «вот как день: сделал X, Y не дошло; ощущалось …» ОТ chem.
**Relationship to existing (Igor: «вроде уже есть похожее»):** day_journal =
the LOW-day reflection (a subset); EOD-satisfaction = good-day mood lift. The
evening briefing is the GENERAL recap (good AND bad). RECOMMEND: one
`maybe_evening_briefing` that always recaps, folding the «не вышел» tone when
valence is low (absorbs day_journal's role) — so there's a single evening LLM
call, no duplicate. Decide whether to retire/merge maybe_reflect_on_day.

### Slice 5 — self-goals as real DRIVERS  [Q2]
**Answer for Igor:** yes, they're drivers — but TODAY only via the completion
REWARD. complete_goal lifts valence/agency + Hebbian («this worked» →
reinforces the state that achieved it). What's MISSING: an active self-goal
doesn't yet BIAS what baddle DOES between set and resolve. Wire that in:
- active **arc** (curiosity) goal → bias scout/pump/wave_search toward its
  topic (scout is already topic-seeded — nudge seed selection to the arc topic).
  Baddle "works on" its arc → it completes when enough autonomic work done
  (already the resolve condition) → reward. Full loop.
- active **recovery** goal → bias toward REST: lengthen scout/pump cooldowns,
  favour idle/REM, lower autonomic LLM rate. Baddle "takes care of itself" →
  valence recovers → completes → reward.
This closes drive → goal → **BEHAVIOUR** → resolution → RPE (the behaviour step
is the current gap). Bias via existing knobs (scout cooldown, seed topic) — no
magic numbers. Semantics: self-goals ARE baddle's intrinsic motivation/«смысл»;
over weeks the ones that reliably relieve drives become its stable values
(Hebbian). This is the deepest/most valuable slice.

## Paradigm guards (carry over)

- Substrate speaks ОТ chem state — never «assistant playing a role».
- No magic chem numbers; bias via existing knobs (cooldowns, seed topics, deltas).
- `capacity_pressure` stays user-state-only (substrate goals never feed it).
- Don't flood chat — assertiveness gates VOLUME; the Goals change-log is the
  quiet full record. Salience floor (existing emission gating) still applies.
- Reuse the emission feed + event stream; no new stores/channels (anti-bloat).

## Sequencing

1 (Goals change-log) → 2 (events→chat, gated) → 3 (morning→chat) →
4 (evening recap→chat) → 5 (self-goals as drivers).
1-2 reshape the surfaces; 3-4 add the briefing bookends; 5 is the deepest.
Alternatively do 5 FIRST if Igor wants the "driver" substance before the chat
plumbing — they're largely independent.

## Verify before building (next session)

- How `emissions.collect()` salience-gates + how main.js renders role-emission
  bubbles (to add kinds cleanly + apply the assertiveness gate).
- `morning_briefing()` output shape; confirm nothing already posts it to chat.
- self_goals resolve conditions (arc = N autonomic nodes; recovery = valence
  target) — to wire the Slice-5 behaviour bias consistently.
- `process/curiosity.maybe_scout` seed-selection + cooldown knobs (arc topic
  bias + recovery rest bias).

## Session note (tooling)
Prior session hit a recurring tool-call format glitch on browser-eval / some
edits (emitted literal "court" + a non-prefixed invoke tag). If it recurs,
prefer Bash/Write/Read + small edits; verify UI by restarting the Claude
Preview server + screenshot rather than large eval expressions.
