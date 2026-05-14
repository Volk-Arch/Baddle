# Roadmap

> **Status (end of 2026-05-14):** **V3 merger COMPLETE** — Phase 3a-3g done,
> V2's wave substrate now carries V1's full task-solving surface (composed,
> not rewritten). **1127/1127 tests passing.** todo-24, 22 commits ahead of
> main (not yet pushed). + post-merger WaveBridge timewave-source.
>
> Substrate = pure wave organism per `docs/wave-paradigm.md` +
> `docs/resonance-model.md`. Companion paradigm (8/8 spec items, 2026-05-13)
> + V3 task-domain surface (graph ops · Cognitive Engine · substrate state
> layer · workspace/sessions · task Power model · briefing/tools/intent).
> Phase detail → memory `project_v3_phase3*` + `project_v2_companion_*`.
>
> **Next: post-merger consolidation — see Igor's notes below.**

---

## 🎯 Прайм-директива

`sync_error = d(model_prediction, user_action)` ≈ free energy F at equilibrium.

### Принципы
1. **Параметр с теоретической основой не выходит на переговоры** — Friston / Hopfield / нейрохимия остаётся, калибруется.
2. **Substrate должен быть видим, не только метрики** — каждое feature имеет observable channel.
3. **LLM = narrator своего substrate state, не fabricator** — substrate имеет independent dynamics.

---

## Post-merger consolidation — Igor's notes (2026-05-14)

V3 merger done. Igor's backlog for what's next — unordered, pick by
appetite. Endgame `git rm -r v1/...` + push to origin still pending.

**Cleanup / consolidation**
- **Move V2 → repo root.** `baddle-v2/` becomes the project. The bigger
  version of the endgame (`git rm -r v1/...` then relocate). Deliberate,
  one go — `docs/` stays.
- **V1 port audit.** Re-scan V1 for anything load-bearing not yet brought
  over (merger port-ratio was ~8% by design — verify nothing essential
  slipped). Feeds the move-to-root decision.
- **Logic audit.** Read the whole V2 surface — where the merger
  over-complicated, where a primitive does it simpler, where a concept
  got implemented wrong. A `feedback_v2_anti_bloat` retrospective.

**UI**
- **Full UI redo, V1-style layout.** Re-lay the pages properly — group
  related panels, make it genuinely usable. Supersedes the old piecemeal
  "UI integration of new metrics" candidate.
- **Metrics tree.** State is scattered across chips/panels — build a
  structured tree so the substrate is legible at a glance.

**Concept clarity (→ docs/)**
- **Role map.** Write the pipeline out: Human → Wave enriches the query →
  LLM → Wave → Human, + Wave stores memory + computes metrics. One doc,
  each component's role explicit.
- **Autonomy framing.** baddle is autonomous — the metrics shown are ITS
  state, not the user's. The user only *pushes* it; the meaningful
  quantity is the *vector* of where the user pushes. Sharpens the
  companion paradigm (`project_philosophy_3branches` + companion memory).

**Testing**
- **Human-double tests.** Beyond unit tests — a synthetic user that
  replays a week of realistic usage end-to-end. Catches integration
  drift the unit suite misses.

**Resolved from the notes**
- *named_state→8* — already done (`ce66c74`): 8-region Voronoi anchors +
  `named_state` + `named_state_proximities` in `core/projections.py`,
  tested (`test_state_metrics.py`), UI has 8 colors + 8 tooltips. Only
  the `projections.py` module docstring is stale ("placeholder") — a
  trivial cleanup, fold into the logic audit.

---

## Active candidates

Ordered by effort. Independent — pick любой.

### F. Real Polar BLE (~3-4ч · hardware-bound)
HRV adapter wired via `/api/feedback` (HRV simulator). Real Polar:
- Web Bluetooth API page (separate)
- Receive RR intervals → POST `/api/sensor/hrv`
- body[1] hr_phase updates real-time

Requires Polar device + Web Bluetooth permissions UX.

### G. Video / webcam input (~6-8ч)
Webcam → cortical slot [19, 24) (reserved для video, currently empty).
- `getUserMedia({video:true})` → MediaStreamVideoTrack
- 1-2 Hz frames (no need 30fps)
- Lightweight features (brightness, motion, hue, edge density) → 5-d → 5 phases
- Display webcam tile в Assistant tab (~120px corner)

### H. Daily summary / week trends (~4-5ч · embodied diary UX)
Substrate's chem/posterior trajectory over days surfaced:
- Daily chip — «balance avg today: 1.05»
- Week sparklines per chem axis
- Search by state — «показать что я читал когда balance > 1.2»

Foundation для surfacing biological antenna observations.

Files: `api/runtime.py` state_history buffer + `/api/metrics/daily` + Metrics tab panel.

### I. Time-keyed retrieval — время как ось памяти (~3-4ч remaining)
**Foundation DONE (`b4bcb8d`):** WaveBridge `query_timewaves` source —
derives a node's circadian/ultradian/infradian signature от `created_at`,
ranks by *weighted* `phase_proximity` (not shift-invariant
`circular_similarity`). `phase_proximity` gained per-channel weights;
`TimeWaves.phases_at` + `week_seconds_from_iso`; `Runtime.resonant_at_time`
+ `GET /api/resonant/time`.

Features still open on top of the source:
- **Rhythmic déjà vu** — substrate спонтанно surface'ит память от «этого
  часа суток на прошлой неделе». Circadian-резонанс как spontaneous
  trigger (`process/spontaneous.py` — add a timewave-probe source).
- **Rhythm-aware briefing** — morning briefing подтягивает «что ты обычно
  делаешь в этот час» из time-keyed памяти (composes with candidate H +
  the Phase 3f briefing).
- **Temporal pattern surface** — «ты в это время суток читаешь физику» —
  concrete pairing of time и content (LongPeriodObserver sees drift,
  time-key sees the specifics).
- **UI** — surface `/api/resonant/time` somewhere (composes with the UI
  redo + metrics tree above).

---

## Foundational / long-term (paradigm work)

### Char-level + co-occurrence SVD encoder (~500 LOC)
Replace sentence-transformer с pure-wave online encoding. Chars → phase
deltas, running co-occurrence + SVD каждые N words. Cold-start poor
(substrate learns via use). Approach: keep ST as fallback, add char-level
parallel, A/B accuracy over use.

### Full subtractive inversion (chem + posteriors)
Currently cortical_resonator subtractive; chem + posteriors additive.
Full inversion: chem default 1.0, posteriors → inhibition pattern,
Langevin gradient flipped, «attractor» = «what didn't suppress».
Months of work — defer до cortical POC validates 7+ days real use.

### N>3 body phases expansion
body[3] (breath/hr/typing) → 5-10. Real Polar adds: RSA peak / micro-rest
/ sleep cycle / GSR. N=5-10 unlocks asymmetric K (V1 STDP cross-time).

### Anchor α=1 deprecation
`E(S) = -½uwu - bu + ½α‖u‖²` с α=1 — pragmatic. Может быть лишним если
body phases properly Kuramoto-bounded + chem/aux clamped.

---

## Pending / open issues

Hardware/data-dependent (need real use):
- **Posterior real-data calibration** — 1-2 weeks daily use needed
- **HRV breath_phase noisy при real Polar** — alternative peak detection
- **Long-run drift validation** — 30-60min automated с metrics
- **Cortical activation calibration** — sometimes 0/64 active after heavy chat

Modest scope (not core paradigm):
- **typing_rate phase** — body[2] не extracted от keystroke timestamps (couple с UI work)
- **Real-LLM integration tests** — currently FakeGateway, ~3ч add
- **Path A E2E integration** — direct injection tested, не chain

---

## Decisions (still relevant)

| Item | Decision | Re-trigger |
| --- | --- | --- |
| EN i18n | Defer до B2C — single-user RU production | Second EN user materializes |
| Subtractive default | On для cortical_resonator | Long-run coherence ломается |
| /no_think | On для Qwen3 | Switch к non-thinking model |
| sentence-transformer | Keep — RAG works first chat | Char-level encoder lands |

---

## Next session bootstrap

1. `cd baddle-v2 && python -m pytest --timeout=120 --timeout-method=thread -q` → 1127 passing ~56s
2. `python baddle-v2/run.py --port 5001` — LM Studio Qwen3-8B локально
3. Read latest session memory (`project_v3_phase3*` + MEMORY.md recent-state)
4. **Endgame still open:** `git rm -r v1/...` + push origin/todo-24 (12 behind)
5. Open `localhost:5001`. Substrate avatar + chat + Goals tab (briefing/tools/capacity)
6. Pick from **Post-merger consolidation** (Igor's notes) or F / G / H / I

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI spec
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
