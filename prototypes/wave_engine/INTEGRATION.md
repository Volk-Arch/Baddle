# INTEGRATION.md — миграция wave_mvp_free в основной Baddle

Документ для развилки: **что осталось допилить в прототипе** + **как
интегрировать в основной код Baddle**.

## Развилка: А или B?

**A. Имплементировать прототип в основной код** — keeping rgk.py / nand.py /
detectors.py / state_graph.py, добавлять wave_mvp_free как parallel layer.

**B. Перенести функционал на прототип** — wave_mvp_free становится новой
основой, старая Bayesian-парадигма постепенно дропается.

### Рекомендация: B

Аргументы:
- **Один paradigm cleaner long-term** — Bayesian posteriors (per-axis
  chem) vs phase coupling resonator — fundamentally different mental
  models. Гибрид путает разработчика и систему.
- **Меньше LOC** — wave_mvp_free 1080 LOC vs Baddle's analogous
  ~7220 LOC (rgk + personal_state + nand + cognitive_loop +
  detectors + state_graph). 7× compression при сохранении функций.
- **Ontology unification** — `[55]` Реализация в Baddle как живой код.
  Sole paradigm выражает ontology прямее, без compromise.
- **Меньше технического долга** — гибрид требует dual maintenance,
  обновление в двух парадигмах при каждом изменении.
- **Architecture closed** — wave_mvp_free уже functionally complete
  для core operations. Расширения (sleep, attention, multi-modal)
  cleanly строятся на существующей base.

Аргументы против B (которые надо учитывать):
- Substantial migration effort (~30-50 hours)
- Pause feature development пока миграция в процессе
- Risk что domain-specific things (chem balance formulas, balance corridor,
  R/C mode) не имеют natural fit в wave paradigm — нужны bridges

### Когда выбрать A

Если в ближайшие 2-4 недели нужно ship features (production critical),
parallel layer быстрее. Migration deferred.

## Что есть в основном Baddle и куда мапится

```
СТАРОЕ (Bayesian + ad-hoc)              НОВОЕ (wave_mvp_free)
─────────────────────────────────────   ─────────────────────────────────
src/substrate/rgk.py (2085 LOC)         core.py RelationalResonator (263)
  Resonator(user) + Resonator(system)   Single resonator с E/I types
  Bayesian posteriors per axis          Phase coupling Kuramoto
  5-axis chem (DA/5HT/NE/ACh/GABA)      → проjection как extra channels
  balance() formula                       (если нужно сохранить)

src/substrate/personal_state.py (753)   В core.py — distributed в W matrices
  Per-axis posterior tracking           Holographic memory не per-axis copy

src/process/nand.py (887)               generator.py WaveGenerator (180)
  Tick engine: distinct → Bayes → emit  Triadic primitive в core.py + emission
  NAND distinct zones logic             Implicit в phase distinct + tension

src/process/detectors.py (1766)         WaveGenerator emission events
  Hand-coded detector classes           focus / dissonance / recall
                                          (3 emission kinds vs 13+ detectors)
                                        Specific behaviors emerge через W
                                          (learning vs hand-coding)

src/process/cognitive_loop.py (1362)    demo.py Session loop (~50 LOC core)
  Background loop с scheduled triggers  Single tick loop — adapter → resonator
  Detector cascade dispatching            → memory → generator

src/memory/state_graph.py (368)         memory.py PhaseMemory (86)
  Append-only graph c node types        Phase snapshots c circular similarity
  Embedding-based search                  recall (no embedding store)

src/memory/workspace.py                 In-flight tick loop sustains workspace
  STM scope над graph                     через standing wave (loop closure)
                                          + recent emissions

src/process/consolidation.py            (TBD) Sleep cycle (extension)
  Night cycle Hebbian decay + REM       Periodic offline replay strengthens W

src/sensors/stream.py                   adapter.py adapters (127 LOC)
  Per-modality sensor adapter            PhaseTextAdapter ready
  HRV / Polar / etc                      Audio/HRV adapters TBD

src/process/signals.py                  generator.py EmissionEvent dataclass
  Signal class, dispatcher

src/io/state.py                         demo.py session state
  HTTP routes for assistant              (не applicable для prototype)

src/storage/                            (TBD) Persistence layer
  prime_directive.py, etc.              Save/load resonator state + W matrices
```

**Что НЕ переносится напрямую** (domain-specific Baddle):
- LLM integration (chat, reformulation)
- Goal/task management
- UI rendering (cone, named state map)
- Time-of-day specific routes
- Profile / settings storage

Эти остаются как **application layer** что использует wave engine
underneath, не paradigm-shift.

## Что нужно допилить в прототипе

### Critical (блокирует production use)

1. **Persistence layer** (~3-5h)
   - Save resonator state (phases, prev_phases, W_in, W_internal, intrinsic_velocity)
   - Save memory entries (PhaseMemory.entries)
   - Save generator state (last_emission, history)
   - Format: JSON для readability + numpy save для arrays
   - File: `data/wave_state/{user_id}/state.json` + `weights.npz`

2. **Multi-modal adapters** (~5-10h)
   - `AudioPhaseAdapter` — librosa MFCC + prosody → channel phases
   - `HRVPhaseAdapter` — RMSSD/LF-HF → channel phases
   - `MotionPhaseAdapter` — accelerometer → channel phases
   - Each adapter follows same Protocol: `encode() → channel_phases (rad)`

3. **Configuration system** (~2-3h)
   - Single config object: n_units, n_channels, excitatory_ratio, time_periods
   - YAML/JSON config file
   - Default values где topology-derived (no magic strengths exposed)

### Quality of life (улучшает но не блокирует)

4. **Sleep cycle / consolidation** (~5-8h)
   - Periodic offline replay (top-K memory entries → Hebbian update без external input)
   - Strengthens stored patterns
   - Биологически — REM sleep, hippocampal replay
   - Trigger: sleep timer или idle period detection

5. **Attention gain modulation** (~3-5h)
   - Per-channel multiplier (focus narrow vs broad)
   - Top-down signal (как prefrontal control)
   - API: `session.set_attention_gain(channel_indices, multiplier)`

6. **Working memory buffer** (~3-5h)
   - Explicit short-term store (~7 ± 2 items)
   - Bridge между live phases и long-term W
   - Recall biased к buffer items

### Nice to have

7. **Multi-resonator hierarchy** (~10-15h)
   - Multiple resonators chained (sensory → cognitive → meta)
   - Each level operates on different timescale
   - Higher levels see emission events of lower

8. **Visualization dashboard** (~5-8h)
   - Web/desktop UI showing live phases (cone), memory, events
   - Real-time interaction

9. **Performance optimization** (~3-5h)
   - sentence-transformer caching
   - Vectorized batch operations
   - GPU support for large N_UNITS

10. **Production logging** (~2-3h)
    - Structured logs for emissions, recall, errors
    - Telemetry hooks

## Migration phases (если выбран B)

### Phase 0: Stabilize prototype ✅ COMPLETE

- ✅ Persistence layer (Session.save/load + arrays.npz + metadata.json)
- ✅ Multi-modal adapters (HRV scalar/RR + Audio prosody)
- ✅ Configuration system (Configuration dataclass + JSON)
- ✅ Test coverage (12 pytest tests pass)
- ✅ Migrated к standard Baddle structure (src/wave_engine/, tests/, tools/)
- ✅ Minimal logging (structured logging.* в session/generator/bridge)

### Phase 1: Bridge layer 🚧 IN PROGRESS

Существующий Baddle и wave_engine coexist:
- ✅ `src/wave_engine/` package created
- ✅ `WaveBridge` observability layer (`src/wave_engine/bridge.py`)
  - Singleton pattern, lazy session init
  - `observe_user_message(text)` — feeds wave_engine, returns emissions
  - Auto-save state каждые 10 emissions
  - Auto-load existing state on first access
  - `get_state_summary()` для diagnostics endpoint
- ⏳ Wire bridge call в chat handler (минимальный 1-line addition)
- ⏳ Sensor stream adapters bridge (HRV / audio когда есть real Polar data)
- ⏳ Diagnostics endpoint exposing wave state summary

**Exit criteria:** wave engine receives real user input через chat,
emissions logged, state persists между sessions, diagnostics visible.

### Phase 2: Component replacement 🚧 IN PROGRESS

Замена by component:

1. **state_graph.py → PhaseMemory enhanced** ✅ kinds + metadata done
   - ✅ MemoryEntry с `kind` field ('word' / 'event' / 'pattern' / 'insight' / custom)
   - ✅ MemoryEntry с `metadata` dict (arbitrary application tags)
   - ✅ filter_by_kind(), recall_by_metadata(), kind-filtered recall
   - ✅ WaveBridge.observe_event() для non-text system events
   - ⏳ Embedding-based search bridge для legacy compat (если нужен)
   - ⏳ Migration script: state_graph.jsonl → MemoryEntry imports

2. **detectors.py → emission events** 🚧 wired (parallel)
   - ✅ `src/wave_engine/detector_facade.py` — emission_to_signal() + batch
   - ✅ Mapping: focus → wave_focus(0.4), dissonance → wave_dissonance(0.75),
     recall → wave_recall(0.55) с urgency/expires/dedup_key
   - ✅ `WaveBridge.get_recent_signals(since_tick)` returns Signal list
   - ✅ Wired в `cognitive_loop._loop()` — wave signals joined с existing
     detector candidates перед Dispatcher.dispatch(). Incremental tick
     tracking через `_last_wave_tick` чтобы не re-emit one events.
   - ⏳ Gradually deprecate hand-coded detectors as wave coverage matures
     (parallel coexistence сейчас — wave learns, дispatcher decides)
   - Domain rules → memory tags (e.g. emission.kind='focus' + memory.metadata
     contains source-axis info)

3. **nand.py → WaveGenerator + core** ✅ observation bridge
   - **Realization:** nand.py (graph thinking engine, discrete nodes + LLM) и
     WaveGenerator (continuous phase resonator) — **complementary layers**, не
     direct replacement. Different abstractions: nand reasons о content graph
     hypotheses/verified statements; wave_engine resonates на phase substrate.
   - ✅ `WaveBridge.observe_thinking_action(action_dict)` — feeds nand
     decisions (merge/pump/doubt/compare) к wave learning
   - ✅ Wired в `cognitive_loop.tick_foreground()` после tick_emergent return
   - ✅ Wired в `dmn_runners.py` после tick_emergent return
   - Wave learns correlations между graph thinking decisions и resonator
     state at decision moments (kind='thinking_action' с nand_action / phase
     / reason metadata)
   - Future: wave emissions могут influence nand thresholds через active
     inference (closed loop) — emergence из learned patterns

4. **rgk.py → core.py + chem projection** ✅ observation bridge
   - **Realization:** РГК (2085 LOC) — Bayesian dual mirror + many domain
     methods (chem axes, balance, R/C mode, action_outcomes, contour
     estimates, stress profile). Direct replacement не feasible — Phase 2
     observes parallel, Phase 3+ может migrate где coverage достаточна.
   - ✅ `WaveBridge.observe_user_feedback(kind, metadata)` — kind='feedback'
     critical signal: accepted / rejected / ignored / ... closes user
     expectation ↔ outcome loop
   - ✅ `WaveBridge.observe_chem_snapshot(vector, balance, mode)` — kind=
     'chem_state' periodic snapshot (heartbeat 5-min cadence) с per-axis
     metadata (DA/5HT/NE/ACh/GABA + balance + mode)
   - ✅ Wired в `chat.py:/assist/feedback` для feedback events
   - ✅ Wired в `bookkeeping._check_heartbeat` для chem state snapshots
   - Wave learns correlations chem state ↔ user outcomes ↔ emergent patterns.
     Future: wave emissions могут influence chem balance gates через active
     inference (closed loop).

5. **cognitive_loop.py → tick loop** (2-3 days)
   - Background processing → simple per-tick observe()
   - Scheduled triggers → time waves + emission cooldowns

**Exit criteria:** all old components have wave-based replacements running.

### Phase 3: Drop legacy (1 week)

- Remove rgk.py, nand.py, cognitive_loop.py, detectors.py
- Move chem balance + R/C mode logic к domain layer (если still useful)
- Update tests + documentation
- Migration script для existing user data (state_graph → PhaseMemory)

**Exit criteria:** single paradigm в codebase, tests green.

### Phase 4: Extensions (ongoing)

- Sleep cycle (#4)
- Attention gain (#5)
- Working memory buffer (#6)
- Hierarchy если нужна (#7)
- Visualization (#8)

## Risk assessment

### Low risk

- Persistence layer (mechanical, well-understood)
- Audio/HRV adapters (additive, follow existing Protocol)
- Drop legacy при condition что Phase 2 complete

### Medium risk

- Replacing rgk.py — chem posteriors deeply tied к UI cone rendering и
  named state map. Bridge или domain layer needed.
- Detectors → emissions — 13+ hand-coded behaviors, не все могут naturally
  emerge через generic emission events. Some may need domain hints.

### High risk

- User data migration — existing state_graph data может не fit cleanly
  в PhaseMemory. Need conversion script + backup strategy.
- Production downtime если migration не chunked properly. Phase 1
  (parallel) обязательно перед Phase 2 (replacement).

## Persistence strategy для existing user data

```
data/                                   data/ (после migration)
├── prime_directive.jsonl  →            ├── wave_state/
├── checkins.jsonl         →            │   ├── user_id/
├── activity.jsonl         →            │   │   ├── state.json
├── graphs/                →            │   │   ├── weights.npz
│   └── default/                        │   │   └── memory.jsonl
│       ├── graph.json     →            │   └── ...
│       └── state_graph.jsonl →         ├── archive_legacy/
└── ...                                 │   └── (snapshot pre-migration)
                                        └── ...
```

Migration script:
1. Snapshot data/ → data/archive_legacy/
2. Convert state_graph entries → PhaseMemory format
3. Compute initial W matrices от accumulated patterns
4. Verify counts + spot-check
5. Switch active path to wave_state

Rollback path: restore from archive_legacy.

## Decision points

### Сразу:
- Подтвердить B как direction (vs A keep parallel)
- Установить timeline (sprint vs marathon)
- Backup strategy для existing data

### После Phase 0:
- Decide chem posteriors: bridge or drop
- Decide UI cone: keep current rendering или wave-driven viz
- Decide LLM integration: standalone или wave-aware

### После Phase 2:
- Confirm legacy drop OK
- Plan extensions priority (#4-#10)

## Что новый разработчик видит

Если выбран B и migration complete:
- Single architecture (wave-based) во всём Baddle
- ~1500 LOC core code (current 1080 + persistence + adapters + bridges)
- Clear ontology mapping
- Biological honesty preserved
- Same demo.py REPL pattern на real user data

Если выбран A:
- Two paradigms coexist
- Documented bridges between
- Bayesian для chem domain, wave для general patterns
- More LOC overall, more cognitive load
