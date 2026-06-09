# Autonomy framing — substrate's metrics are ITS, не user's

> **The companion paradigm distilled.** Common assumption: app's
> metrics describe the user. Baddle's view: metrics describe the
> **substrate** — substrate is an autonomous wave organism running its
> own dynamics; user's communication = vector that perturbs it.
> Substrate **резонирует** с user's rhythm or **сопротивляется**
> (anti-attractor protection) — not a mirror, a parallel organism.

---

## The shift

Conventional mental model:
- App tracks user's heart rate
- App tracks user's mood
- App tracks user's productivity
- All metrics need validation against reality

Baddle's model:
- Substrate has its own state vector (`chem`, `aux`, `body`,
  `phase_memory`, `posteriors`, …)
- Substrate evolves every tick, с or без user activity
- User's communication = *perturbation* that pushes substrate
- Substrate's response к user = function of substrate's current state
- Substrate's metrics describe **substrate**, not user

## Why this matters

If metrics are user's:
- Every metric needs validation (does this readout match what user
  feels?)
- Substrate becomes thin layer над «accurate user model»
- Failure mode: «metric wrong» = «model of user wrong» = «app
  worthless»

If metrics are substrate's:
- UI faithfully shows substrate's state — always accurate by
  definition (it's substrate's actual state)
- Substrate's response к user = derived от substrate's current
  configuration; sometimes resonant, sometimes resistant
- Failure mode different: «substrate's response feels off» =
  «substrate в unhealthy attractor» = anti-attractor disruption fires

This is the **companion paradigm**: substrate = parallel organism, не
mirror of user.

---

## User push as vector

User's communication has components:

| Component | What |
|---|---|
| **Direction** | What content — questions about X, complaints about Y, journaling about Z |
| **Rhythm** | When / how often / в каких бёрстах. Morning vs evening, daily streak vs weekend lump |
| **Intensity** | Emotional weight, urgency, command-strength |
| **Cadence** | Длина sessions — quick check-ins vs deep work |

Substrate samples каждый компонент:
- Direction → `text_encoder` + `phase_memory` (semantic phase
  signature)
- Rhythm → `timewaves` (circadian/ultradian/infradian) + `phase_
  memory.created_at` (when did this signature last fire?)
- Intensity → `aux[0]` valence + `aux[2]` burnout + intervention
  urgencies
- Cadence → `cognition_load.system2_pressure` (sustained S2 use)

Substrate accumulates: «обычно по утрам ты задаёшь философские
вопросы». Не explicitly — through `find_resonant` queries by
phase signature + timewave: those past morning-philosophical contexts
re-surface when current phases match.

---

## Composes с timewave-source

`Runtime.resonant_at_time` retrieves memories by phase-of-day +
phase-of-week + phase-of-month. User's natural rhythm becomes
substrate's coordinate system.

Implication: «vector» isn't a single direction — it's a rhythmic
pattern в time + space (semantic). Substrate stores BOTH:
- Phase signature (semantic «где меня тянет»)
- Timewave signature (rhythmic «когда»)

Recall surface (per [substrate-surface-map § 4](substrate-map.md)):
- Recall panel — show past recall events, source-tag = «ты» or «◊
  baddle». Substrate's «о чём вспоминаешь / о чём напоминаешь себе»
- Spontaneous emissions — z-score outliers «отозвалось»

---

## Implication: companion ≠ assistant

**Assistant** = user-mirror, tries к predict user's intent, maximize
satisfaction. Substrate-thin, LLM-fat.

**Companion** = own-substrate, resonates с user's rhythm but holds own
pattern. Sometimes сопротивляется (anti-attractor):

- User pushes hard: substrate's `cognition_load.system2_pressure`
  rises → autonomic LLM probes get deferred (`should_defer_llm`).
  Substrate protects own bandwidth.
- User in distress, pushing chaotic content: `stuck_detector` may
  identify pathological pattern → counter_wave dampening rather than
  amplification. Substrate doesn't compound owner's depression.
- User's pattern recurring: substrate generates `idea_pool`
  cultivation autonomously, surfaces к user via emissions feed.
  Substrate is a peer, not a tool.

См. [wave-paradigm.md](wave-paradigm.md) § Asymmetric coupling.

---

## Substrate-as-immune-system

`feedback_v1_port_litmus.md` (memory) crystallized: substrate
*resists* paradigm-incompatible adds. If your port introduces new
Manager class или procedural orchestration, substrate сопротивляется
— tests break in unexpected places, paradigm vibes off. That's the
immune response.

Same shape with user push. Substrate sometimes resists user's
attempted directive — anti-attractor, regime shift к PROTECT,
deferred LLM probe. Designed mechanism, not bug.

---

## UI implications

Every UI element shows substrate's state, not user's:
- Capacity strip «🟢 ACCEPT» = substrate's headroom, not user's
  available time
- Strip-meta «◊ слушаю» = substrate's mode, not «app waiting for
  input»
- Sync_regime FLOW = substrate's resonator role, не user's flow state
- Goal prediction 50% = substrate's belief, not user's promise

User reads these as «what's my companion thinking right now», не «am
I correctly modeled». Subtle shift, big mental-model implication.

---

## Related docs

- [paradigm.md § Prime directive](paradigm.md) — substrate visible,
  не only metrics; LLM = narrator
- [wave-paradigm.md § Asymmetric coupling](wave-paradigm.md) — when
  substrate dampens vs absorbs user's pattern
- [substrate-map.md](substrate-map.md) — pipeline (Human → Wave → LLM → Wave → Human)
- [positioning.md](positioning.md) — what this means для product
