# Baddle paradigm — 3 принципа, формирующих архитектуру

> Reference doc. Extracted от `planning/roadmap.md` 2026-05-15 — это
> **принципы, не roadmap action items**. Sister к
> [v1/architecture-rules.md](v1/architecture-rules.md) (V1-архив; 10 правил «как
> делать»); this doc — «что substrate такое + что мы измеряем + как он
> говорит».
>
> Three sections — `Prime directive` (что измеряется), `Unifying
> principle` (структура — substrate as single source), `Emission`
> (substrate's outward voice — 4-й глагол).

---

# 🎯 Прайм-директива

`sync_error = d(model_prediction, user_action)` ≈ free energy F at equilibrium.

## Принципы

1. **Параметр с теоретической основой не выходит на переговоры** —
   Friston / Hopfield / нейрохимия остаётся, калибруется.
2. **Substrate должен быть видим, не только метрики** — каждое feature
   имеет observable channel. См.
   [substrate-surface-map.md](substrate-surface-map.md) для inventory.
3. **LLM = self-narrator от substrate state, не assistant playing role**
   (2026-05-18 paradigm correction). Substrate's system prompt is
   first-person self-description («это самоописание — твоё текущее
   состояние...»), не «You are Baddle, a companion». Substrate's
   tone, темп, формулировки emerge от its chem state (5HT/DA/NE/GABA
   tokens + DA × 5HT profile label в context) — не от роли.
4. **User-state vs substrate-state strict separation** (2026-05-18).
   capacity_pressure / focus_residue / system2_pressure — USER's
   exhaustion (gates user tasks). Substrate's autonomic activity
   (scout / pump / REM / wave-event probes / introspection / mood-
   recovery) does NOT bump user metrics — tracked via Layer 2 energy
   reservoir instead. Substrate's внутреннее ≠ пользователя нагрузка.
5. **No magic chem numbers** — substrate's biology learns through
   existing primitives (Hebbian couplings on success, anti-attractor
   posteriors on failure). Magic `chem[0] += 0.10` style pushes were
   paradigm-wrong; removed 2026-05-18. Closed feedback loop emerges
   от dynamics alone. См. [substrate-autonomous-life.md](substrate-
   autonomous-life.md) § «Task outcome → biology».

---

# Unifying principle — substrate as single source

Emerged from the Habr-articles discussion. Reframes notes #1
(holographic), #3 (unified metrics), #5 (metrics tree) and part of #4
(logic audit) into **one direction.**

**The principle.** There is one thing — the substrate. Everything else
relates to it exactly two ways:

- **Projection** — every user-facing metric is `f(state)`.
  `core/projections.py` already proves it (`named_state`, `capacity`,
  `sync_regime`, `balance`, `q_factor` … all pure projections;
  `project(domain)` is the unified entry).
- **Stamp** — every artifact the substrate emits (graph node, draft,
  response, briefing) carries `phases_at_creation` — a compressed
  imprint of the substrate-at-creation. This *is* the «holographic
  principle» от the technotropic Habr article — Baddle already has it
  via the phase signature; no need to chase the article's literal
  fractal-code version (overkill).

It is currently **true but enforced by convention, not construction.**
Two structural moves make it real — both are *simplifications* (less
hand-code, more structure):

1. **`state_snapshot()` from a projection registry.** ✅ done 2026-05-15
   (`771af05`). `process.state_snapshot` walks 16 `DOMAINS` functions.
   Currently flat output для UI back-compat; future move (nested
   `{domain: {...}}` shape) → **metrics tree falls out** of the domain
   structure made visible.
2. **Rich phase-stamp automatic at `add_node`.** ✅ done 2026-05-15
   (`1fe07df`). `ActionGraph.phase_stamper` callback (wired by Runtime)
   attaches `{phases_at_creation, phases_ts, sync_regime, pattern_health}`
   к every new node at creation. 10 per-call-site `_tag_node_phases`
   calls dropped (chat / scout / pump / collapse / REM / idea_pool /
   commit_draft) — обсолетны. Каждый artifact is now a core-sample by
   construction — the holographic principle enforced без caller
   cooperation.

**The thin verb — `emit`.** Of the four verbs (perturb → evolve →
project → emit), `emit` is the one that needs *developing*, not just
enforcing — see § **Emission** below.

---

# Emission — the substrate's outward voice

**Status: ✅ shipped 2026-05-15** — `Runtime.emissions` +
`/api/emissions` + `#chat-thread` в Assistant tab. Salience gating по
sync_regime (FLOW 0.05 floor → PROTECT 0.25). Detail в
[substrate-surface-map.md § 2](substrate-surface-map.md) (9 emission
kinds inventoried). The paradigm explanation here = **reference,
не open action items**.

---

The 4th verb (perturb → evolve → project → **emit**) — and the one that
needs *developing*, not just enforcing. It is also, per the «why would
a user return» discussion, **the product surface that creates the
return loop**: «what it did while you were away» *is* the emission feed.

**Previously scattered.** Baddle was already emitting — biological-
antenna observations, scout/pump graph nodes, spontaneous z-score
recall, REM emotional/creative output, intent-router + antenna
workspace drafts, the morning briefing. But every emitter had its own
surfacing path: no single emission channel, no shared salience, no
«since you were last here» cursor. Emissions scrolled by as SSE events
or landed в disparate buffers.

**Anti-bloat shape — a view, not a subsystem.** Per the unifying
principle, emission-as-first-class is NOT a new store — it's a
*composition over what already emits*:

- **Unified `emissions()` view** — one query over the existing emitters
  (graph nodes by kind + antenna buffer + spontaneous), returning a
  ranked feed.
- **Salience** — curated, not dumped. Gated by substrate state (PROTECT
  emits less; high `pattern_health` surfaces more) — the antenna's
  1/hour throttle, generalised.
- **Last-seen cursor** — so «what's new since you were here» works
  (client-side localStorage cursor; the endpoint is stateless).
- **Front page = the emission feed.** The UI redo's first screen for
  a returning user *is* this — not the chat box. Chat-thread bubble
  layout (2026-05-15) splices emissions interspersed by ts с user/
  baddle turns.

**Composes with the rest.** The rich stamp (Unifying principle, move 2)
is the foundation — once every emitted artifact carries
`{phases, regime, health}`, the feed becomes queryable + rankable
(`find_resonant` over emissions = «show me what resonates с my state
right now»). It unifies candidate J (cultivated ideas are emissions),
the antenna, spontaneous recall, the briefing — into one outgoing voice.

**Reactive vs proactive.** A chat reply is *reactive* emission
(perturb → … → emit-in-reply). The return loop is fed by *proactive*
emission — the substrate speaking unprompted. Keep the distinction:
the feed is the proactive channel.

---

## Related docs

- [v1/architecture-rules.md](v1/architecture-rules.md) — 10 «как делать» правил (V1-архив)
- [substrate-surface-map.md](substrate-surface-map.md) — observable
  channels inventory (что surfaces где)
- [foundation.md](foundation.md) — почему Baddle существует
- [baddle-as-resonator.md](baddle-as-resonator.md) — концептуальный
  обзор
- [resonance-model.md](resonance-model.md), [wave-paradigm.md](wave-paradigm.md)
  — wave-organism paradigm detail
