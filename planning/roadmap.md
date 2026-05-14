# Roadmap

> **Status (end of 2026-05-13):** baddle-v2/ paradigm-complete. 8/8 companion
> spec items landed today (`fbf904b` → `3aff8a4`). **730/730 tests passing.**
> Next strategic direction: V1+V2 merger (port V1 task-solving heuristics
> under V2 wave paradigm).
>
> Substrate = pure wave organism per `docs/wave-paradigm.md` +
> `docs/resonance-model.md` spec. 4-layer anti-attractor stack + universal
> phase address + companion's outside view + asymmetric Hebbian +
> Q-factor/aperture + System 1/2 + R-C regimes — all in place.

---

## 🎯 Прайм-директива

`sync_error = d(model_prediction, user_action)` ≈ free energy F at equilibrium.

### Принципы
1. **Параметр с теоретической основой не выходит на переговоры** — Friston / Hopfield / нейрохимия остаётся, калибруется.
2. **Substrate должен быть видим, не только метрики** — каждое feature имеет observable channel.
3. **LLM = narrator своего substrate state, не fabricator** — substrate имеет independent dynamics.

---

## 🎉 Companion paradigm spec gap-closure — COMPLETE (2026-05-13)

Все 8 spec items per `docs/wave-paradigm.md` + `docs/resonance-model.md`:

| # | Item | Commit | Module |
|---|---|---|---|
| 1 | L1 structural floors | (companion batch) | `core/posteriors.py` |
| 2 | L2 median anchor decay | (companion batch) | `core/posteriors.py` |
| 3 | L3 active disruption | `fbf904b` | `core/anti_attractor.py` |
| 4 | L4 outcome-driven Hebbian | `5e35418` | `process/goals.py` + Runtime wrappers |
| 5 | Phase signature universal | `d335113` | `core/wave_bridge.py` |
| 6 | Biological antenna | `2a49d0f` | `process/long_period_observer.py` |
| 7 | Asymmetric coupling | `ce8802e` | `core/anti_attractor.pattern_health_score` × Hebbian |
| 8 | Q-factor + aperture | `64fb055` | `core/projections.py` |
| 9 | System 1/2 explicit | `7cf6155` | `process/cognition_load.py` |
| 10 | R-C sync_regime | `3aff8a4` | `core/projections.sync_regime` |

Подробное описание landings — в memory `project_v2_companion_paradigm_20260513.md`
+ commit messages. Roadmap не дублирует.

---

## Active candidates

Ordered by effort. Independent — pick любой.

### V1+V2 merger (strategic — multi-session)
Port V1's LLM task-solving heuristics под V2 wave paradigm. V2 wave
substrate complete; V1 had stronger task / goal / deep_mode / capacity
zone logic. Selectively bring back what proved spec-grounded.

Plan: см. memory `project_v1_v2_merger_direction.md`. Litmus per V1 feature:
1. Mirror paradigm assumption? → reframe под companion
2. Continuous data dependency? → adapt к sparse / eventual consistency
3. Threshold detector? → keep as Signal source
4. Maps к existing V2 primitive? → use that

### UI integration of new metrics (~6-10ч)
Surface всё что landed 2026-05-13 в UI:
- **sync_regime chip** в header (🌊 поток / 💤 покой / 🛡 защита / 🙏 признаёт)
- **cognition load bars** (S1/S2 + saturation)
- **biological antenna panel** (recent observations list, 👁 icon)
- **Q-factor avatar scaling** (sharp focus vs blurry)
- **memory constellation** (already landed — verify rendering)
- **stuck_observation telemetry** panel
- **outcome success_rate chip**
- **pattern_health gauge**

Files: `api/static/main.js` + `main.css` + `templates/index.html`.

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

### I. Time-keyed retrieval — время как ось памяти (~4-6ч · new capability)
Эксперимент 2026-05-14 (`tools/time_reverse_experiment.py`, commit `353a7d1`)
доказал: момент времени = content-addressable ключ. Обратное кодирование
прошлого момента → timewave phase signature → `phase_proximity` retrieval
достаёт слова/память этого времени. **Никогда не было ни в V1, ни в V2 как
фича** — V1 имел только `reverse_recall` на сломанной метрике.

Фичи что ложатся на эту способность:
- **«Что было в это время»** — explicit query: encode прошлый момент →
  retrieve memory того часа/дня. `/api/memory/at-time?moment=...`
- **Rhythmic déjà vu** — substrate спонтанно surface'ит память от «этого
  часа суток на прошлой неделе». Circadian-резонанс как spontaneous trigger
  (расширение `spontaneous_recall` — добавить timewave-probe источником).
- **Rhythm-aware briefing** — morning briefing подтягивает «что ты обычно
  делаешь в этот час» из time-keyed памяти (composes с candidate H).
- **Temporal pattern surface** — «ты в это время суток читаешь физику» —
  concrete pairing времени и контента (LongPeriodObserver видит drift, time-
  key видит конкретику).
- **Timewave-source в WaveBridge** — время становится retrieval-осью наравне
  с семантикой. `find_resonant(probe, sources=['phase_memory','graph','time'])`.

**Зависимость:** требует `phase_proximity` + per-channel weights (см.
v3-merger-plan.md Phase 3a ⚠-пункт). Сначала метрика, потом фичи.
Snapshots должны нести timewave-сигнатуру (6-d body+timewaves уже несут;
8-d text — нет, нужен combined tag или отдельный time-index).

Files: `core/wave_bridge.py` time source + `core/phase_memory.py`
phase_proximity + `process/spontaneous.py` timewave-probe + endpoints.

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

1. `cd baddle-v2 && python -m pytest --timeout=120 --timeout-method=thread -q` → 730 passing ~40s
2. `python baddle-v2/run.py --port 5001` — LM Studio Qwen3-8B локально
3. Read `docs/wave-paradigm.md` + `docs/resonance-model.md` — spec orientation
4. Read latest session memory (`project_v2_companion_paradigm_20260513.md`)
5. Open `localhost:5001`. Substrate avatar пульсирует + chat + memory constellation
6. Pick: V1+V2 merger / UI integration / F / G / H (см. Active candidates выше)

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI spec
- [wave-overlay-spec.md](wave-overlay-spec.md) — mostly obviated
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
