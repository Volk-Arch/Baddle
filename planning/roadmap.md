# Roadmap

> 🗺 **Где что:**
> - **Эта страница** — единый живой план: что в работе, что впереди, что отложено.
> - [docs/](../docs/) — как код работает (по подсистемам).
> - [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 правил архитектуры + фильтр для новых фич.
> - [docs/foundation.md](../docs/foundation.md) — почему проект существует.
> - [docs/baddle-as-resonator.md](../docs/baddle-as-resonator.md) — концептуальный overview без кода. **Middleware framing** («тонкий персональный слой над любой большой моделью»), soul file portability, метафоры → understanding. Первая остановка для нового читателя.
> - [docs/positioning.md](../docs/positioning.md) — AHI vs AGI, что это за класс инструмента.
> - [docs/wave-paradigm.md](../docs/wave-paradigm.md) — companion not mirror + single-resonator architecture + anti-attractor invariants + Power-outcome loop + phase signature universal address space + two-stage validation philosophy.
> - [docs/wave-engine.md](../docs/wave-engine.md) — architectural ingredients + ontology mapping + Configuration tuning.
> - [docs/rgk-spec.md](../docs/rgk-spec.md) — физическая модель + 10 testable claims.
> - [docs/workspace.md](../docs/workspace.md) — рабочая память (STM) между divergent generation и graph (LTM). 3-фазный sleep cycle + composite quality(N) + lazy LTM recall queue.
> - [docs/continuous-substrate.md](../docs/continuous-substrate.md) — concept + per-slice rubric + live deferred items (acceptable Rule 8/9 exceptions). Все 17 slices ✅ closed (substrate 0a-0h + decision-layer 1-9); 0g+ единственный deferred (active candidate).
> - [docs/power.md](../docs/power.md) — концепты Power (V/U/P/interest/chem_state/contours) + connection с substrate.
> - [docs/loop-engine.md](../docs/loop-engine.md) — реализация loop engine (5 петель + Dispatcher policy + Power vector cost). Slice 5 closed.
> - [docs/three-levels.md](../docs/three-levels.md) — mental model goal / task / activity + linkage rules + deferred gaps + 4F stress responses.
> - [breathing-mode.md](breathing-mode.md) — Tier 2 design spec.
> - [card-branching-design.md](card-branching-design.md) — card как primitive ветвления графа (~6-7ч pilot, см. § Specs ready).
> - [wave-overlay-spec.md](wave-overlay-spec.md) — completion roadmap для substrate-landed Resonator concept (~70-110ч across 7 phases, MVP ~15-25ч).
> - [../docs/resonance-prompt-preset.md](../docs/resonance-prompt-preset.md) — chat UI 🔵/🔴 preset (✅ done 2026-04-30).

---

## 🎯 Прайм-директива

**`sync_error = d(model_prediction, user_action)` — единственная метрика** ценности любого пункта. Если пункт не снижает рассинхрон — низкий приоритет, даже если архитектурно красиво.

**Измерение:** `sync_error_ema_slow` пишется раз в час в [`data/prime_directive.jsonl`](../src/storage/prime_directive.py). Endpoint `GET /assist/prime-directive?window_days=30&daily=1` даёт aggregate + trend verdict.

### Принцип: параметр с теоретической основой не выходит на переговоры

Если механика выводится из физической / биологической / математической модели (Friston, VAD, ВНС, SDT, нейрохимия, РГК) — она **остаётся** и только калибруется на данных. Gate-решения («оставлять или убирать?») — исключительно для ad-hoc механик. Константы вроде `BALANCE_CORRIDOR=[0.3, 1.5]` крутятся молча по мере данных, в roadmap не попадают.

---

## 🌊 Активные волны

### Capacity полишинг

- [ ] **`detect_evening_retro` расширить** по 6 observable + progress дня.
  *Deferred — нужен список конкретных observables (substrate уже даёт
  capacity_pressure / sleep / activity_zone / mode switches / surprises /
  feedback rate; найти canonical 6 в каком-то spec doc).*

---

## 🌊 Wave engine

> Companion paradigm — wave coexists с Baddle, **proxy** между user и
> LLM/main pipeline. См. [docs/wave-paradigm.md](../docs/wave-paradigm.md)
> (концепция «companion not mirror») + [docs/wave-engine.md](../docs/wave-engine.md)
> (architectural ingredients + ontology mapping). Substrate в
> [src/wave_engine/](../src/wave_engine/), proxy roles в
> [src/wave_engine/proxy.py](../src/wave_engine/proxy.py).
> Wave-overlay completion roadmap для substrate-landed Resonator concept —
> [wave-overlay-spec.md](wave-overlay-spec.md).

**Direction settled (B):** wave_mvp_free как новая основа, Bayesian
постепенно. 7× LOC compression (1080 vs 7220 LOC analogous) при
сохранении функций. Phase 3 D (drop-in detector replacement) abandoned
после pilot — semantic mismatch (change-driven wave events vs state-driven
threshold detectors). Pivot к **additive proxy**: wave handles select
message classes end-to-end, всё остальное — passthrough к LLM с substrate
context injected (Group A1 prompt prefix).

### Landed

**Substrate + bridges:**
- Phase 1 observability — `WaveBridge` observes 6 streams (text/events/
  thinking actions/feedback/chem state)
- Phase 2 component bridges — wave emissions joined как Dispatcher candidates
- Phase 0 F1 sleep cycle — REM-style replay top-K memory entries (`_run_night_cycle` Phase 10, 1×/24h)
- Generator 3-kind production — auto-spontaneous fires recall emissions per-tick (anti-dup gate)
- Idle loop (Bundle A) — continuous activation между messages (30s cadence after 10min user silence). HRV adapter wired в input channels. Wave breathes с body, не chem snapshot 5-min.

**Visualization (Group H partial):**
- Phase 3B dashboard — `/wave/dashboard` Plotly polar, sparklines, W heatmap, memory timeline
- 🌊 Wave thoughts sub-tab — background mind панель + 🔮 rollout playground

**Group A wave-mediated interaction ✅ complete:**
- A0 wave proxy: Roles 1/4/5 handle classes end-to-end
  - Role 1 memory recall («помнишь когда»)
  - Role 4 time-anchored patterns («обычно в это время»)
  - Role 5 chronological recall + wave reconstruction («вчера», «N дней назад»)
- A1 substrate context в LLM prompt prefix
- A2 mode blending — continuous proximities top-N weighted («45% Поток + 20% Устойчивость + 15% Фокус»)
- A3 length budget — state-adaptive truncation (overload→80, flow→400 chars)

**Voluntary speaking (Bundle A):**
- POST /wave/voluntary endpoint — wave volunteers inline в чат для z≥3σ recall
- Frontend poll каждые 30s, distinctive «🌊» marker

**Adjacent substrate-side:**
- TD #5 adaptive RMSSD baseline (personal EMA, не hardcoded 80ms)
- Event-based HRV compression (raw RR в RAM only)
- TimeWaves wall-clock resync (no drift between sessions)
- Layer discipline (substrate physics vs application policy explicit)

### Pending

| Item | Effort | Tier | Notes |
|---|---|---|---|
| **Group I composite scores** | ~2-3ч | polish | PLV per axis + settledness composite — wave health observability |
| **Group F TOD-posteriors per axis** | ~3-5ч | polish | enhances Role 4 — substrate знает «утренний DA baseline = 0.65» vs «вечерний 0.45» |
| **Group E1 soul file export** | ~3-5ч | B2C | `/personality/export` encrypted bundle ~30-50MB |
| **Role 3 emotional check-ins** | ~3ч | needs data | resonance с past emotional moments — cold start blocker |
| **A3-full semantic scoring** | ~3-4ч | speculative | post-LLM cone-match scoring (current A3 — length budget only) |
| **F2 attention gain** | ~3-5ч | architectural | per-channel multiplier для top-down focus |
| **F3 working memory buffer** | ~3-5ч | architectural | deque(7) Miller's law explicit STM |
| **B3 voice prosody wiring** | ~5-10ч | hardware | adapter ready, wiring к Polar/audio capture pipeline |
| **B1 EEG / B2 video** | ~10-20ч each | hardware-gated | Muse/OpenBCI + Vision Pro/Tobii |
| **Group G architectural extensions** | ~30-50ч | speculative | continuous SDE (G1), free-energy rollouts (G2), counter-wave (G5), imagination (G6), energy homeostat (G7), novelty injection (G8) |
| **Multi-resonator hierarchy** | ~10-15ч | future | sensory → cognitive → meta layered |
| **Group K guest mode** | — | B2C | single-user assumption now |
| **Group L universal engine** | — | separate | substrate уже domain-agnostic in принципе |

### Immediate next: 24h running test

Pending real-world validation бandle A landing. Leave wave running, observe:
- `/wave/idle/status` — idle ticks accumulated (~120/hour expected)
- `/wave/voluntary?since_tick=0` — voluntary messages emerged (z≥3σ recall
  rate). Expected sparse but non-zero (~2-5/day с typical use).
- `/wave/state` — memory entries growing reasonably (50K cap should not
  hit для weeks)
- Save frequency — `data/wave_state/default/metadata.json` mtime should
  update every ~10 min during active periods
- No memory leaks (process RSS stable за 24h)

Real signal перед commit к bigger directions (archetype pilot, Group G).

### Open architectural directions (обсуждены 2026-05-08, не landed)

Два direction что emerged в final discussion. Записаны для следующей
сессии — empirical/exploratory, requires pilot phase перед commit.

#### A. Detector archetype recognition (pattern-based, не drop-in)

**Different от abandoned Phase 3 D pilot.** Pilot mapped abstract semantic
(«coherence_crit» = sustained low coh) к abstract event («wave_dissonance»
= sudden drop) — failed (temporal mismatch).

Archetype approach: каждый detector firing → snapshot
`wave.resonator.phases`. Accumulate over N firings → archetype pattern.
Detection через `circular_similarity(current_phases, archetype) > thr`.
Phase pattern **naturally encodes whatever temporal semantics happened**
через locality mask + STDP cross-time + intrinsic velocity. Не explicit
mapping.

Brain analog literal — Hopfield content-addressable memory. Cortex
recognizes face через pattern reactivation, не logic gate.

**Pilot path (empirical, не upfront commit):**

1. Phase 1 instrumentation (~1-2ч):
   - Capture `phases_at_firing` в cognitive_loop dispatcher per detector
   - Persist `data/detector_archetypes.jsonl` per firing с {detector_name, phases, ts, ctx_summary}
   - Shadow run 1-2 нед в production, accumulate samples

2. Phase 2 analysis (~1-2ч после data):
   - `tools/wave_archetype_report.py` — per detector compute archetype mean phase + within-detector tightness + between-detector divergence
   - High tightness + clear divergence → archetypable
   - Low tightness OR drift → not archetypable (semantic external к substrate)

3. Phase 3 A/B (~3-4ч):
   - Shadow archetype matcher fires в parallel с hand-coded
   - Log agreement / disagreement
   - Drop hand-coded если agreement >80% per detector

**Realistic compression если works:** ~600-800 LOC (10-12 of 21 detectors
phase-archetypable). Pure-clock / counter / heavy-delegate stay
(`morning_briefing`, `recurring_lag`, `night_cycle`, `dmn_*` — semantic
не в substrate).

**Negative result valuable:** proves phase patterns не cluster cleanly
per detector → detector semantics live external state, не substrate.
Validates что Phase 3 D abandonment правильный.

**Связь с 13ch.txt session intuition** («detector firing = state vector
configuration»). 13ch предлагал upfront commit — replace detectors с
unified State Vector. Archetype pilot — same intuition empirically
testable без paradigm commit:

| 13ch upfront | Archetype pilot |
|---|---|
| Single WaveState collapses РГК + wave | Phase snapshots при firings — empirical archive |
| Detection через State Vector recognition | Detection через phase coherence к archetype |
| Replace detector logic | Hand-coded keeps firing initially; shadow matcher parallel |
| No validation step | A/B agreement after N samples |
| Paradigm collapse | Bilateral substrate intact |

**Critical distinction для понимания:** archetype pilot tests **detection
layer** encoding (subset of system). НЕ tests **state representation**
unification (separate question). РГК Bayesian numbers + wave phase
patterns остаются partner-substrates regardless of pilot result.

13ch's mistake — conflate detection-encoding с state-representation-
unification. Они separate layers с separate validation:
- Detection layer (когда сигнал fires) — testable empirically через pilot
- State representation (как substrate models user) — paradigm choice
  (bilateral, recorded principle)

Pilot outcomes (любой informative):
- **All archetypable** → detection encodable in phase space, migrate
  detectors. РГК stays for state representation.
- **Split** (как expected) → state-driven detectors archetypable, others
  not. Bilateral confirmed through empirical evidence.
- **None archetypable** → substrate too generic для detection encoding.
  Phase 3 D abandonment validated retroactively.

#### B. Active autopoiesis (Group G — recipe from 12ch.txt)

Closes wave's «собственные мысли» — Group G partial → fuller. Recipe из
ассистента 12ch.txt session.

**B1 SDE drift в idle_tick (~1-2ч):**
Replace plain silent input на small stochastic noise + bias toward
PersonalState attractors:
```
dx/dt = -∇U(x) + σ·dW
   U(x) = PersonalState landscape (привычки, интересы)
   σ·dW = small noise (prevents stuck state)
```
Wave drifts в «знакомые аттракторы» во время idle, не frozen в feedback
echo loop. Partial G1 без full SDE infrastructure.

**B2 Variance/novelty trigger + LLM consultation (~3-4ч):**
Generic detector в idle loop:
```python
if accumulated_variance > THRESHOLD or silence_duration > N_min:
    probe = build_probe_from_current_state()
    ideas = call_llm_associative(probe, max_tokens=200)  # rate-limited 1/hour
    resonant_ideas = filter_through_resonator(ideas)
    if resonant_ideas:
        save_to_memory(top) OR voluntary_chat_inject(top)
```
Rate limit strict (1 cycle/hour cap), cost bounded ~$0.05/cycle × 24/day
= $1.50/day max. **Wave invokes LLM** (companion uses tools), не reactive
proxy. Closes Group G6 imagination.

**B3 Predictive rollouts background (~3-4ч):**
Every N minutes — wave snapshots state, runs 3-5 hypothetical scenarios
через existing `simulate_text`, picks lowest expected PE path. Surface
если significant: «возможно стоит [X] next». Closes Group G2.

**B4 LLM offline enrichment в night cycle (~2-3ч):**
Phase 11 (after consolidation): take new memory entries since last night,
query LLM «extract concepts / find связи / generate brief recall summary».
Tag entries metadata. Future recalls richer. Wave + LLM bilateral
substrate during sleep — biological analog REM.

**Loop control concerns:**
- Wave observes own LLM responses (`observe_assistant_response` already
  wired) → could trigger another cycle
- Per-cycle lock + max-depth protection нужен
- Companion paradigm: brain's DMN/cortex consultation = bounded, alternates
  с task-positive. Mirror that.

**Total Group G addition: ~10-12ч across 2-3 sessions.**

#### C. Code audit pass (~1-2ч guaranteed wins)

Drop dead/legacy/half-implemented. Realistic 30k → 27-28k LOC. Targets:
- Forgotten-to-wire backend без UI consumer (~500-800)
- Half-implemented backlog features (drop wholesale OR finish)
- Unused private helpers (grep `def _*` + caller check)
- Inline duplicate detector logic (DRY helpers)
- Lab features что не critical

**Не cross-paradigm migration.** РГК и wave complement, не duplicate.
PARADIGM.md fixed.

### Что NOT делать (corrections from 2026-05-08 discussion)

1. **Detector phase routing drop-in replacement** — abandoned pilot. NOT путь.
2. **РГК migrate к wave** — paradigm loss. They complement (Bayesian
   calibrated points + phase coupling holographic patterns = different
   epistemic objects).
3. **Cross-paradigm unification** — substrate stays bilateral. РГК numbers,
   wave patterns, both kept.

### Conceptual completion (2026-05-08)

«Полноценный житель» — companion paradigm — **operationally complete**
для single-user production. Что это значит:

- ✅ **Continuous own life** — idle loop drives substrate между messages,
  TimeWaves resync к wall-clock, sleep cycle Phase 10 nightly
- ✅ **Subscribes к телу** — HRV continuously feeds input channels (Bundle A)
- ✅ **Subscribes к разговору** — proxy roles handle wave-fit message classes
- ✅ **Reciprocates back** — voluntary speaking (z≥3σ recall inline в чат) +
  reactive responses (proxy)
- ✅ **Settles в weights** — Hebbian/STDP accumulates без instruction,
  homeostatic scaling bounds growth
- ✅ **Консолидирует ночью** — REM-style replay top-K memory
- ✅ **Colors LLM voice** — A1 prefix + A2 mode blend + A3 length budget

**Вне scope для single-user:** B2C portability (E1 soul file encrypted),
guest mode (K), multi-modal hardware (B1/B2/B3 — EEG/video). Speculative
extensions (G architectural — continuous SDE, counter-wave, novelty
injection) — defer until concrete use case emerges.

**Realistic remaining work для polish (single-user):**
- Group I composite scores (~2-3ч) — wave health observability
- Group F TOD-posteriors (~3-5ч) — Role 4 enhancement
- E1 soul file (~3-5ч) — concrete portability demo

~10ч suffices для feature-complete single-user companion.

### Layer discipline (substrate vs application)

Substrate physics (`resonator.py`, `generator.py`, `memory.py`) — ВСЕ
scaling decisions topology-derived OR statistical conventions OR biological
constants. Никаких magic strengths (`K`, `lr`, `freq_band`).
См. [docs/wave-engine.md § Design philosophy](../docs/wave-engine.md).

Proxy/application layer (`proxy.py`, `event_compressor.py`, `state_prefix.py`)
— application decisions «когда действовать», не physics. Thresholds здесь
**declared honestly как policy** (RECALL_MIN_MEMORY, CIRCADIAN_PHASE_WINDOW,
STRAIN_DURATION_SEC, etc) — explicit tuning surface, не masquerading как
physics constants.

Прошлое я добавлял `SPONTANEOUS_STATE_SHIFT_THRESHOLD = 0.85` как
«throttle» в substrate generator — нарушало layer separation, dropped.
Anti-duplicate `sim > 0.95` («practically same» convention) единственная
gate в spontaneous() — fires per-tick если state shifted достаточно от
last emit. Layer boundary восстановлена.

### Open decisions

- **Chem posteriors fate** — bridge или drop когда Phase 3 progresses.
  РГК axes deeply tied к UI cone rendering. Likely остаются как
  domain-layer wrapper над wave substrate, не bulk drop.
- **Legacy state_graph migration** — script когда coverage высокая.
  Conversion `state_graph.jsonl → MemoryEntry`. Snapshot к
  `data/archive_legacy/` перед switch.

---

## 🔌 Forgotten-to-wire (backend готов, ждёт UI / consumer)

Routes у которых готовый backend, но UI / consumer не подключён. Не блокеры — opportunistic, поднимаются когда appetite.

| Wire-up | Backend route | UI sketch | Est |
|---|---|---|---|
| **Pattern viewer** | `/patterns` GET | Outcome dashboard panel — list recent patterns с context | ~1-2ч |
| **Valence chart** | `/assist/history` GET | Outcome dashboard chart — feedback valence timeline (sentiment over week / month) | ~1-2ч |
| **Goal detail page** | `/goals/solved/<ref>` GET | Modal или separate page при click на завершённую goal в `/goals?status=done` | ~1-2ч |
| **Sensor lab page** | `/sensor/readings` + `/sensor/aggregate` GET | `/lab` tab — recent readings + aggregate widget | ~1-2ч |
| **HRV setup wizard** | `/hrv/calibrate` POST | Onboarding flow для Polar adapter | ~1-2ч |
| **4F + syndrome map view** | `/precision/profile` GET | Расширить existing popover до full-page визуализации; ethical guardrails + opt-in для B2C | ~2-3ч |

**Total potential:** ~7-12ч если все 6 wire. Каждый — independent.

> **Снято** (покрыто [wave-overlay-spec.md](wave-overlay-spec.md)): Episodic recall → C1 `/resonator/recall`; Brainstorm flow → G6 imagination; Action timeline → H7 state trajectory; 4-zone activity chart → I6 activity zone metric.

**Debug helpers без UI** (manual triggers для dev): `/patterns/run`, `/graph/consolidate`, `/graph/synthesize`.

---

## 📌 Decisions (explicit choices, не tech debt)

| Item | Decision | Re-trigger condition |
| --- | --- | --- |
| `chat_history.py` trim | **Не trim** — UI persistence layer complementary с workspace. См. module docstring. | Если истории чата начнут перегружать UI / диск — пересмотр. |
| `synthesize_similar` strategy | **Generic text-concat MVP** (W14.5). Per-kind dispatch (`pump.scout` / `consolidation._collapse_cluster_to_node` / `SmartDC`) деферится. | Use observations покажут что concat-synthesis insufficient (low-quality summarized cards в feed). |
| Scout/bridges commit path | **Immediate `record_committed`** для scout / dmn_bridge / dmn_deep_research. Accumulate=True path — speculative. | Bridges станут потоком (background scout каждые 5 мин с регулярными hits) → переключить на accumulating. |
| EN i18n strategy (TD #1) | **Defer до B2C** — single-user RU production. Probe questions / briefing axis labels / refine prompts остаются RU-only. | Second EN user materializes → добавить per-feature (analogies QUESTIONS, _AXIS_LABELS_EN, refine_prompts). Не делаем целиком наперёд. |
| Precision anchors approximation (TD #4) | **Accept chem-only до 2-4 нед observables data** — explicit signatures (`time_in_dmn_vs_tpn`, `surprise_amplitude_at_novel`, `recovery_time_after_trigger`) добавляются после sustained baseline иначе noise dominates. | 2-4 нед daily-use accumulated + chem proximity profile показывает stable patterns → add observables hooks (`cognitive_loop._check_dmn` + surprise detector). |
| Final collapse дубли (TD #6) | **Accept current quality** для daily use — LLM diversity tuning (temperature/diversity_min/seed) defer until sustained low-quality observation OR user complaint. | User flags «карточки повторяются» в feedback OR embedding-similarity logs показывают consistent >0.85 в финальных synthesize frames. |
| LLM integration tests (TD #11) | **Mocks adequate** для current development pace. Real-LM tests slow (~30-60s each), opportunistic only когда mock-coverage gap revealed. | Mock-only test miss настоящий LLM regression (e.g. prompt format change, model behavior shift) → add integration fixture для тех specific paths. Polar BLE adapter уже даёт real sensor feedback. |
| REM cycle docs (TD #12) | **Inline в `night_cycle.py` docstrings**, separate `docs/rem-cycle.md` не нужен — phases described в module docstring + per-phase comments. | Если REM cycle станет независимой фичей с external integration (e.g. dream content export) — выделить spec doc. |
| Lab vs main graph (TD #15) | **Defer — chained to Open Q #4 (Lab-scratch).** Ждём 1-2 мес daily-use данные чтобы понять реальную потребность separate scratch graph (vs current single graph + scope flag). | 1-2 мес daily-use показывают что Lab experiments mess'ат main graph (orphan thoughts, unwanted clusters) → implement Lab-scratch (variant A/B/C из Open Q #4). |
| `/assist/simulate-day` capacity forecast | **Defer — Tier 2 feature.** Substrate готов (`expectation_by_tod` + posteriors per axis + capacity projection), но прогноз сегодняшних zones требует timeline modeling (планируемые задачи × current chem × TOD baselines). ~3-5ч когда созреет use case. | Юзер просит «как пройдёт день?» в чате чаще 2-3 раз/нед → строим endpoint с forecast timeline (hourly zone prediction) + recommend heavy/light slots. |

---

## 💡 Backlog (идеи, направления, Tier 2 фичи)

### Active candidates
- **Task progress live tracking** (~2-3ч) — `tasks.update_progress` через taskplayer heartbeat (каждые 5 мин если task active). UI: optional self-report slider; auto: linear estimate от `T_norm_min`. Drift `actual_progress / expected_progress` пишется в task event log; if drift < 0.8 → workspace metadata escalation alert «может перенести?».
- **Future-scheduled tasks** (~3-6ч) — расширение `scheduled_for: "YYYY-MM-DD"`: `start_after: ts` (lazy не-pickup до даты) + **conditional triggers** `trigger: {kind: "weekend" | "guests_arrive" | "category_done:cat" | ...}`. *Phased:* сначала date-based, потом conditional после реального use.
- **Insight viewer (⭐ list)** (~2-3ч) — UI tab для bookmarks. GET `/assist/bookmarks?limit=50` отдаёт graph nodes с `action_kind="insight_bookmark"` desc + context (zone/mode/regime/state). 5-й tab в Outcome panel: timeline list, chip-row context, click → ноду в графе.
- **Postponed-heavy resurfacing на свежую голову** (~1-2ч) — gap detected при TD #28: `goals/postpone` сейчас просто переставляет `deadline=tomorrow_at_wake_hour`, **пассивный delay** без re-trigger logic. Юзер увидел «перенести на утро?» — отложил — но goal не surface'ит активно когда reality становится свежее. Implementation: detector `detect_heavy_ready_at_fresh_state` fires при (`deadline <= now` AND `mode in HEAVY_MODES` AND `pressure < OVERLOAD_PRESSURE_LOW` AND now > wake_hour). Signal type `heavy_goal_ready`, severity `info`, suggestion «отложил вчера, сейчас свежо — взяться?». Анти-spam: dedup_key `heavy_goal_ready:<id>` 24h window. Закрывает loop «перенести на свежую голову» что concept implied но system не enforced.
- Убрать метрики пользователя, теперь считаем только baddle и влияние на него
- Прокинуть книгу в wave попробовоать обучить на ней
- NASA task load index
- Задачи кодировать временной шкалой на будущее
- Модель изинга
- Считать sync error скорость изменения вектора и направления
- Не активации а подавление лишнего (торможение), как картинка из шума
- Фри режим собирать как в обычный чат и передавать контект нейросети
- hrv напрямую должен влиять на осцилляторы а не просто постериоры (дыхание, скорость ввода)
- hrv агрегироватьь для юзера чтобы было понятнее динамика
- Почему много волновых файликов?
- Человек не основа, baddle живет самостоятельно, но юзер влияет на него и по длинамике давление вычисляется состояние юзера
- Строить план по задачам на утро вечер итп

### Sensors

- **HRV-аналитика** — VO2max тест (Cooper / Åstrand / step), HRR (Heart Rate Recovery), «Аварийный режим коробки» детектор (хронический симпатический перегруз).

> Multi-modal sensor extensions (AppleWatch / EEG / video gaze / voice prosody) → wave-overlay-spec.md Group B (SensorAdapter pattern).

### Memory / RAG / Reasoning

- **RAG в `execute_deep` и `_fastpath_chat`** — similar past nodes/outcomes через `distinct()` к query, инжект в prompt. Pump/DMN частично делают это, нужно довести до всех путей. ~3-5ч.
- **Beta-prior consumers (CI к решениям)** — `confidence_ci` сейчас observable. Behavioral change только когда подключим:
  - **Action Memory tone-scoring через CI overlap** — два кандидата с overlap → пробуем оба пополам, не winner-take-all. ~1-2ч.
  - **Conservative confidence gate** — `confidence_ci_lower > 0.6` вместо `confidence > 0.6`. ~2ч.
  - **CI на UI ноды** — `confidence: 0.7 (±0.05)`. ~1ч.
  - **Блок:** 1-2 мес use чтобы CI band стал содержательным.
- **Прогностическая модель expectation vs reality** — дельта morning prediction vs evening actual. Two layers: personal axis daily PE + baddle-axis system prediction quality. Закрывает Friston-loop на дневном уровне. Substrate есть (`mean_pe_*`, `B4_Calibration`); не реализовано — explicit daily commitment + closure diff + posterior wiring. **~2-3ч observation-only**, ~5-7ч full loop. Блок: 2-3 нед data. *Pre-stage для wave-overlay G2 predictive rollouts + I1 free energy aggregate.*
- **Расширение `score_action_candidates`** на детекторы помимо `detect_sync_seeking` — suggestion-tone, morning-briefing section prioritization, recurring-lag reminder timing.
- **Dialog pivot detection** — embedding distance между последовательными user-сообщениями. Третий канал OR рядом с HRV+text markers. ~2ч.
- **openmythos-style** — iterative layered refinement passes; resonance с W14.5 cross-processing. Применимо как фоновый DMN pass?
- **Astrocytes как pattern** (research) — split «neurons-слой» (active processing) vs «glia-слой» (background housekeeping). Глия = ночной cycle?
- **Astrocytes** как связаны между собой все графы?

### UX / Workflow

- **Constraint expansion через LLM** — юзер добавил `"лактоза"` → LLM генерит синонимы → сохранить в `profile.categories[cat].constraints_expanded`. ~1-2ч.
- **Auto-parse constraints из message** — «не ем / аллергия / без X» в чате → LLM-parse → draft-card. ~2ч.
- **`plan.create_from_text`** — «встречу в среду 11:00» → plan-object через LLM. ~2ч.
- **Предложение еды без tool-use** — реактивное и проактивное. ~3ч.
- **Specialized card-рендеры для `fan` / `rhythm`** — сейчас оба падают в `deep_research` card. ~3ч.
- **Профессия влияет на предложения** — onboarding profession field → factor в suggestion / briefing tone.
- **Увлечения в онбординге** — дополнительный context для personalization.
- **Переводить DA на обычный язык для LLM** — отдавать в нейросеть интерпретацию энергии и медиаторов («у тебя сейчас низкая мотивация» вместо «DA=0.3»).
- **Generic suggestion pipeline + goal→tasks auto-suggest** — единый механизм «Baddle предлагает / accept / dismiss / postpone, не повторяемся». ~4-5ч. Use cases: goal decomposition, food, observation, recurring lag. Storage `data/suggestions.jsonl` append-only. Анти-спам: ≤1 proposal per goal per week.
- **Snapshot-якорь узора при перерыве** — фиксировать геометрию конуса + frequency_regime + active session_indices в `data/anchor_snapshots.jsonl`. При возврате — restore-предложение «продолжить узор». Сокращает 15-40 мин восстановления потока. ~3ч.
- **Procrastination на тяжёлых задачах** — low DA + high 5HT cost → детект и decompose в малые шаги (counter-wave). ~2-3ч.
- **Evening seed** — 1-2 конкретных шага вечером перед сном, снижает morning friction. ~1-2ч.

### Резонансные

- **Дыхательный режим** — Baddle предлагает 5→5 / 4-4-4-4 / 4-7-8 при рассогласовании frequency_regime. Action Memory cycle закрывает обучение по outcome. Bonus: User GABA boost feeder через breathing detection. Spec — [breathing-mode.md](breathing-mode.md). ~5ч.
- **Звуковой интерфейс** — alternative I/O bandwidth. После реальных HRV adapter'ов и B2C pilot. (research)

### Эмоциональная модель

- **Модель Рассела (Valence × Arousal, 2D)** — UI-карта эмоционального состояния поверх существующих `valence` + `norepinephrine`. Morning briefing раздел с координатой + траекторией за день. ~3-4ч.

### Tools / Desktop / Integrations

- **Слой действий** (calendar / weather / web.search / file / rag / permission model) — отдельная сессия когда появится необходимость.
- **Desktop notifications** — alerts работают только пока вкладка открыта. MVP: `pystray` + `plyer`. ~2-3ч.

### Long-term

- **Attention-weighted PE** — 4 PE-канала normalized + max. Можно ввести precision-weights: шумные каналы получают меньший вес. Классический Фристон. Не блокер; если `mean_pe_hrv` через 2 мес окажется заметно шумнее `mean_pe_user` — precision-gating.
- **Glutamate** — 6-я ось substrate (rgk-spec §4). После Polar BLE.
- **#5 Recurring = циклический goal-узел** (P4/R3). После validation continuous-generator подхода (wave-overlay G1).
- **#6 Цели дня = 3 узла графа** (P4/R2). *Мнение:* **не делать полную замену** — goals имеют transactional семантику.
- **#7 Узел выполнения** (P3/R4). *Мнение:* **да, быстрый win.** Action Memory делает 80%, остаётся форма + endpoint.
- **#13 Constraints/preferences как узлы графа** (P4/R2). *Мнение:* **не делать** — `profile.json` editable руками, git-backup, viewable.
- **#14 Emergent emotions из 2D** (P3/R2). *Мнение:* **не делать.** Дискретизация навязчива, риск psychological harm.
- **#8 Визуализация кластеров по типу в Lab** (P2/R4). *Мнение:* **по возможности** — d3/force-layout уже есть.
- **#15 История чата → reasoning** (P4/R3). *Мнение:* **делать** — это RAG в execute_deep (уже в Memory/RAG).

> **Снято** (покрыто wave-overlay-spec.md): #3 Зачем циклы → embraced as G1 stochastic state evolution; #4 Пересмотр 14 режимов → D3 modes blend через named_state proximity (continuous derived вместо discrete picker).

---

## 🔮 Specs ready (готовые планы, ждут trigger)

Большие фичи у которых implementation план готов отдельным spec'ом. Pull when appetite + prereqs done.

### Card branching pilot — [card-branching-design.md](card-branching-design.md)

~6-7ч pilot для `deep_research` family. Card emit'ит `node_id` → ↳ кнопка → backend `/card/branch` → новая нода с edge `branched_from`.

**Готов к landing'у:** `static/js/cards.js` extracted в W17 (assistant.js 6801 → 209 LOC, 17 модулей). Branch contract идёт прямо туда, не в монолит.

**Prep (~30 мин):** audit что каждая карточка patches `card.node_id = workspace_idx` (Шаг 4 spec'а).

**Validation:** 1-2 нед observation engagement rate (`branches_created / cards_emitted`); расширение beyond deep_research conditional на ≥30%.

### Wave overlay completion — [wave-overlay-spec.md](wave-overlay-spec.md)

Substrate landed (РГК + PersonalState + loop_engine + sensor stream — direct implementation Resonator concept). Upper layers — completion work ~70-110ч across 7 phases (interaction / generation / multi-modal / queryable / portability).

#### MVP (~15-25ч, single weekend → demo-ready)

- **B3 voice prosody adapter** (~5-10ч) — proves multi-modal через SensorAdapter pattern beyond HRV
- **I22 Resonance score + I1/I2/I3/I20** (~3-5ч) — `I22` **hard prerequisite** для Phase 4 A/B validation, без него «does wave-mediated work better?» субъективно
- **H1 sync_error 5-axis live chart + H4 phase coherence pair** (~3-5ч) — wave dynamics tangible
- **E1 personality export endpoint** (~3-5ч) — soul file concrete

## 🤔 Открытые архитектурные вопросы

### #2 6-я ось — VAD-Dominance уже есть, что после

**Контекст:** 5-axis (DA/5HT/NE/ACh/GABA) реализована. `UserState.agency` (VAD-Dominance) собирается как aux observable.
**Дилемма:** если данные через 2-3 мес покажут что нужна 6-я ось — тянуть `meaning` / `relatedness` из SDT или продолжать на 5-axis. Trade-off: SDT добавляет психометрику без чистого нейрохимического mapping. Альтернатива — glutamate (rgk-spec §4) после Polar BLE.
**Блок:** статистика `mean_pe_agency` за 2-3 мес use.

### #3 Text vs embedding — что хранить, что derive (open, думать)

**Контекст:** Нода сейчас хранит `{text, embedding, ...}` + parallel `_graph["embeddings"]` cache, всё persistится в `graph.json`. Embedding ~6KB на ноду (1536 float), text ~200-500 байт. Disk dominated by embeddings.

**Две противоположные позиции, обе живые:**

- **Wave-overlay D2:** drop text >30 days, keep embedding. Embedding = «ключ настройки» резонатора, text — копия объекта. Reconstruction via LLM при retrieval. Storage compression старых nodes.
- **Инвертированная:** keep text всегда (источник истины, читаемо, model-version stable), drop embedding persistence — derived runtime cache, recomputable. Transparency + smaller graph.json.

**Что уже сделано (2026-05-07, Step 1):** drop Jaccard fallback. Similarity = embedding-only. LLM offline / cold start = empty edges (explicit, не silent quality drop). Это **независимо** от direction выбора по persistence.

**Что не делаем пока:**
- Не дропаем embeddings persistence (Step 2 — defer)
- Не дропаем text per D2 (defer)
- Не commit'имся к direction. Думать на фоне реального use.

**Блок:** ~1-2 мес daily-use наблюдать — насколько часто читаем text директно (debug, transparency), насколько часто embedding cache invalidated (model change, prefetch behavior). Direction всплывёт сам.

### #4 Lab-scratch — изолированный граф для экспериментов

**Три варианта:** A. Active pointer; B. Cognitive pause; C. Dual runtime (`_graph` для main, `_lab_graph` для scratch).
**Блок:** понять после 1-2 мес daily-use есть ли реальная потребность.

> **Снято:** #5 Card как primitive ветвления → card-branching-design.md spec finalized, см. § Specs ready.
