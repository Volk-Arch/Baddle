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

---

## ⭐ Текущее состояние (end of session, для pickup в следующей)

**Phase 1 + Phase 2 complete на bridge level.** Wave engine fully wired
parallel ко всему Baddle pipeline. 921/921 tests pass с активной LLM.

### Как это работает в чате — concrete flow

Когда юзер пишет «как мне найти время на работу»:

**1. POST /assist endpoint** (`src/io/routes/chat.py`)
```python
WaveBridge.get().observe_user_message(message)  # Phase 1 wired
```
- Lazy init Session на первом сообщении (sentence-transformer load ~5-10s)
- Auto-load state из `data/wave_state/default/` если есть

**2. Per word ~25 ticks** (resonator dynamics)
```
input_phases (24) ⊕ time_waves (3) ⊕ feedback_echo (6) = 33 channels
            ↓
RelationalResonator.step():
  • distinct: sin(channel - osc_phase)
  • tension: drive = (W_in × distinct).sum() + (W_int × osc_distinct).sum() + intrinsic
  • collapse: phase += drive
  • STDP: W ← cos(prev_phase - curr_phase) cross-time leaky integrator
  • Dale's law per source column (E giving +, I giving −)
  • Homeostatic scaling (row norm = 1)
  • Locality mask (ring + Gaussian decay)
```

**3. На peak each word** — memory snapshot
```python
memory.add(word, phases, coherence, distinctness, tick,
           kind='word', metadata={'source': 'user'})
```

**4. Generator observes per tick:**
- `coherence > running 75% quantile + stable` → **focus emission**
- `coherence > 2σ below recent mean` → **dissonance emission**
- `top memory match z > 2σ outlier` → **recall emission** (spontaneous)

**5. Existing Baddle continues unchanged** — chat-commands prefilter →
tool picker (LLM intent) → rgk.u_engage() → LLM response generation →
response_text formed.

**6. Wave observes assistant response** (Phase 2 proxy pattern)
```python
WaveBridge.get().observe_assistant_response(response_text,
    metadata={'path': 'main_llm', 'mode': mode_id})
```
Same flow с tag `source='assistant'`.

**7. Background CognitiveLoop tick** (`src/process/cognitive_loop.py`):
```python
candidates = [detector(ctx) for detector in DETECTORS]    # 21 hand-coded
wave_signals = WaveBridge.get().get_recent_signals(...)    # parallel
candidates.extend(wave_signals)
emitted = Dispatcher.dispatch(candidates, ...)              # urgency + dedup
for sig in emitted:
    workspace.add(sig)  → user UI alert
```

**8. Heartbeat (5 min)** — `bookkeeping._check_heartbeat`:
chem snapshot observed (`axis_DA / axis_5HT / ...` + balance + mode).

**9. User clicks "tick"** — `cognitive_loop.tick_foreground` →
`nand.tick_emergent` → `WaveBridge.observe_thinking_action(result)`.

**10. User feedback** (`POST /assist/feedback`):
`rgk.u_feedback(kind)` → `WaveBridge.observe_user_feedback(kind)`.

### Что wave знает после первого диалога — пример

```
memory.entries:
  [word, "как",       source='user',      tick=12, R=0.18]
  [word, "найти",     source='user',      tick=62, R=0.25]
  [word, "Попробуй",  source='assistant', tick=156, R=0.32, mode='briefing']
  [word, "записать",  source='assistant', tick=181, R=0.35]
  [feedback, "feedback_accepted", metadata={'feedback_kind':'accepted'}]
  [chem_state, "chem_snapshot_R", metadata={'axis_DA':0.5, 'balance':1.05}]

W_in matrix:        24×64 — какие channels связаны с какими oscillators
W_internal matrix:  64×64 — Dale's law per source, locality-masked
events:             [focus@tick 87, recall@tick 200, ...]
auto-saves каждые 10 emissions → data/wave_state/default/
```

### Read-only observability mode сейчас

Wave наблюдает 6 streams (user/assistant text + events + thinking actions
+ feedback + chem state) **read-only**. Generates Signal candidates →
Dispatcher decides. Но **user-facing decisions всё ещё governed
existing hand-coded detectors** — wave coexist, не replace yet.

---

## ⭐ Phase 3 — варианты дальнейших шагов

После накопления данных (real user sessions с wave wired) — выбор как
продвигаться дальше.

### A. Live use & accumulate ⭐ recommended

Используй Baddle нормально. Wave учится в фоне.

**Daily monitoring:**
```bash
curl localhost:5000/wave/state | jq
```

**Что проверять:**
- `tick` растёт с traffic (≥ 100/день при regular use)
- `memory_entries` растёт (~ 5-15/диалог, plus heartbeat chem snapshots)
- `events_total` — emission feed health:
  - `recent_events[]` per kind: focus / dissonance / recall ratio
  - Healthy: смесь всех трёх kinds
  - Warning: только dissonance = система не находит patterns
  - Warning: 0 emissions через day = generator thresholds too strict
- `coherence` ~ 0.15-0.45 (not 0, not 1) — healthy partial sync
- `distinctness` stable ~ 0.5

**Auto-save trigger:** каждые 10 emissions → `data/wave_state/default/`.
Через day-week появятся `arrays.npz` size ~ 200KB-1MB, `metadata.json`
с history. Backup folder перед Phase 3 experiments.

**Когда переходить к B/C/D:** после 2+ недель regular use, или 100+
events accumulated (whichever first).

### B. Visualization dashboard ⭐ recommended параллельно с A

**Implementation plan (~5-8h):**

**Backend endpoints добавить в `src/io/routes/chat.py`:**
```python
@assistant_bp.route("/wave/memory", methods=["GET"])
def _wave_memory():
    """Paginated memory entries для timeline view.
    Query: ?kind=word&since_tick=100&limit=50
    """
    from ...wave_engine.bridge import WaveBridge
    sess = WaveBridge.get().session
    entries = sess.memory.entries
    # filter by query params, return [{tick, word, kind, metadata, R, D}]
    ...

@assistant_bp.route("/wave/events", methods=["GET"])
def _wave_events():
    """Recent emission events feed."""
    sess = WaveBridge.get().session
    return jsonify({
        'events': [{'tick': e.tick, 'kind': e.kind, 'note': e.note,
                   'coherence': e.coherence, 'distinctness': e.distinctness}
                  for e in sess.events[-50:]]
    })

@assistant_bp.route("/wave/phases", methods=["GET"])
def _wave_phases():
    """Current phase distribution для polar plot."""
    sess = WaveBridge.get().session
    return jsonify({
        'phases': sess.resonator.phases.tolist(),
        'is_excitatory': sess.resonator.is_excitatory.tolist(),
        'intrinsic_velocity': sess.resonator.intrinsic_velocity.tolist(),
    })

@assistant_bp.route("/wave/w_thumbnail", methods=["GET"])
def _wave_w_thumbnail():
    """Downsampled W matrices для heatmap (~16x16 thumbnail)."""
    sess = WaveBridge.get().session
    # Average pool 64×64 → 16×16
    import numpy as np
    W_int = sess.resonator.W_internal
    pooled = W_int.reshape(16, 4, 16, 4).mean(axis=(1, 3))
    return jsonify({'W_internal_thumbnail': pooled.tolist()})
```

Add к `EXPECTED_ROUTES` в `tests/test_routes_smoke.py`.

**Frontend — новый файл `templates/wave_dashboard.html`** (или page в existing app):

Layout (suggested):
```
┌──────────────────────────────────────────────────────────┐
│  ← Wave Engine Dashboard          [auto-refresh 5s]     │
├────────────────────┬─────────────────────────────────────┤
│ Coherence (R)      │ Recent Emissions                   │
│ ════════════       │ ◉ tick 1247: R=0.42 stable        │
│ 0.34 ↑             │ ✗ tick 1198: dissonance R drop    │
│ [sparkline 60min]  │ ↺ tick 1102: «morning» z=3.4      │
├────────────────────┤                                     │
│ Distinctness (D)   │ Memory Timeline                     │
│ 0.49 →             │ tick 1247  word    "ready"  user   │
│ [sparkline]        │ tick 1232  word    "ok"     assist │
├────────────────────┤ tick 1180  feedback "accepted"     │
│  Phases (cone)     │ tick 1105  chem    DA=0.5 R=mode   │
│  [polar plot 64]   │ ...                                 │
│  E=blue I=red      │                                     │
├────────────────────┴─────────────────────────────────────┤
│  W Internal Heatmap 16×16            Stats               │
│  [gradient image]                     tick: 1247        │
│                                       memory: 156 (62 user, │
│                                              78 assistant,  │
│                                              12 events,     │
│                                              4 thinking)    │
│                                       events: 23 (12 focus, │
│                                               6 diss, 5 rec)│
└──────────────────────────────────────────────────────────┘
```

**Tech choices:**
- Plotly.js for polar plot (existing Baddle pattern — see static/js)
- Простые sparkline через canvas или Chart.js
- Heatmap через d3 или canvas
- Auto-refresh через setInterval(5000)

**Render route:**
```python
@assistant_bp.route("/wave/dashboard")
def _wave_dashboard():
    return render_template("wave_dashboard.html")
```

**Test additions:**
- Add new endpoints к EXPECTED_ROUTES
- test_wave_dashboard_renders — basic 200 OK check

### C. Validation reports

**Goal:** measure overlap между existing detector firings и wave emissions.
Когда wave coverage > 80% per detector → кандидат на deprecation.

**Implementation (~3-4h) — `tools/wave_validation_report.py`:**

```python
"""wave_validation_report.py — detector × wave emission overlap analysis.

Reads:
  - data/state_graph/state_graph.jsonl (existing detector signals via dispatcher)
  - data/wave_state/default/metadata.json (wave emissions)

Computes per-detector overlap:
  - count_detector_fired(detector_name, days=N)
  - count_wave_overlap(detector_name, wave_kind, time_window_s=60)
  - overlap_ratio = wave_overlap / detector_fired

Output: markdown table + suggested deprecation candidates.
"""

# Pseudo-implementation:
def main(days=14):
    detector_events = load_state_graph_signals(days)  # [(ts, type, content)]
    wave_events = load_wave_metadata_events(days)     # [(tick, kind, note)]

    # Convert wave ticks to timestamps via session metadata
    # (need session start_time for accurate mapping)

    overlaps = {}
    for det_type, det_events_list in group_by_type(detector_events).items():
        wave_matches = []
        for det_ev in det_events_list:
            # Find wave events within ±60s of detector event
            nearby = [w for w in wave_events
                      if abs(w.timestamp - det_ev.timestamp) < 60]
            wave_matches.append(nearby)
        overlap_count = sum(1 for m in wave_matches if m)
        overlaps[det_type] = {
            'detector_fired': len(det_events_list),
            'wave_overlap': overlap_count,
            'ratio': overlap_count / len(det_events_list)
                      if det_events_list else 0,
            'wave_kinds': Counter(w.kind for matches in wave_matches
                                  for w in matches),
        }

    print_report(overlaps)
    suggest_deprecation_candidates(overlaps, threshold=0.8)
```

**Sample output:**
```
Wave validation report — 14 days, 1247 ticks, 156 memory entries

Detector            | Fired | Wave overlap | Ratio | Wave kinds
detect_coherence_crit |   23  |      18      | 78%   | dissonance:14 focus:4
detect_morning_brief  |   14  |      14      | 100%  | focus:14
detect_sync_seeking   |    8  |       3      | 38%   | recall:3
...

Suggested for Phase 3 deprecation (>80% coverage):
  - detect_morning_briefing (100%) — replace с wave_focus при morning chem
  - detect_evening_retro (95%) — same pattern другой time
```

### D. Phase 3 — actual component replacement (gradual)

**Pick first detector based on C report.** Easiest candidates обычно:
- Ritual-based (morning_briefing / evening_retro) — predictable timing
- Coherence-based (coherence_crit / overloaded_state) — direct map к dissonance

**Replacement procedure для одного detector (~2-3h):**

1. **Mark as deprecated** в `src/process/detectors.py`:
```python
@deprecated('replaced by wave_dissonance + chem_state metadata filter')
def detect_coherence_crit(ctx):
    ...
```

2. **Add wave-side replacement** через emission filter в `detector_facade.py`:
```python
def wave_coherence_crit_emissions(events, threshold=0.25):
    """Emit wave_dissonance events когда chem_state.axis_HRV < threshold.
    Replaces detect_coherence_crit semantics через wave learning."""
    return [e for e in events
            if e.kind == 'dissonance'
            and e.metadata.get('chem_state', {}).get('axis_HRV', 1) < threshold]
```

3. **Add toggle config** в `src/wave_engine/config.py`:
```python
DEPRECATED_DETECTORS = {'detect_coherence_crit'}  # skip these
```

4. **Cognitive_loop respects toggle:**
```python
for detector in DETECTORS:
    if detector.__name__ in DEPRECATED_DETECTORS:
        continue
    candidates.append(detector(ctx))
```

5. **A/B compare неделю:**
- Half users (или dev/prod split): old detector active
- Half: wave replacement only
- Compare emission rates, false positive/negative

6. **If wave OK** — drop old code:
```bash
git rm test_coherence_crit
# delete detect_coherence_crit function
```

7. **Repeat** для следующего detector.

**Pace:** ~1 detector/week sustainable. Total ~21 detectors → 6 months
с testing + observation.

### E. Other Baddle features (return к main backlog)

См. `planning/roadmap.md` § Active candidates:
- Task progress live tracking (~2-3ч)
- Future-scheduled tasks (~3-6ч)
- Insight viewer ⭐ list (~2-3ч)
- Postponed-heavy resurfacing (~1-2ч)
- Adaptive RMSSD baseline (~1-2ч)

Wave continues learning в фоне zero overhead. Если decided что Phase 3
не приоритет — main roadmap continues normally.

### F. Phase 0 nice-to-haves (architectural extensions)

**Sleep cycle / consolidation (~5-8h):**
```python
# В src/wave_engine/session.py
def consolidate(self, n_replays=5):
    """Offline replay top-K recent memory entries для Hebbian
    strengthening. Биологически — REM sleep replay.

    Pick top-N by similarity к current state, re-run resonator с
    stored phases as input → Hebbian update strengthens patterns.
    Без external input — system autonomously consolidates."""
    if len(self.memory) < n_replays:
        return
    current = self.resonator.phases
    top = self.memory.recall(current, top_k=n_replays)
    for sim, entry in top:
        # Re-run brief sequence с stored phases as drive
        for _ in range(20):  # short replay
            self.resonator.step(entry.phases_snapshot)
```

Wire от `_check_heartbeat` ночью (e.g. 3 AM trigger) или idle period.

**Attention gain modulation (~3-5h):**
```python
# В RelationalResonator.step()
self.attention_gain: np.ndarray  # per-channel multiplier, default 1.0
# В drive computation:
ext_drive = (self.W_in * sin_diff * self.attention_gain[None, :]).sum(axis=1)
```

API:
```python
session.set_attention_gain(channel_indices, multiplier=2.0)
session.reset_attention_gain()
```

Use case: focus narrow на specific channels (e.g. only HRV channels во
время biofeedback).

**Working memory buffer (~3-5h):**
```python
# В session.py
self.working_memory = deque(maxlen=7)  # 7±2 Miller's law
# При process_text — push к buffer + decay older
# При recall — bias toward buffer entries (multiplier × similarity)
```

### Recommendation для следующей сессии

**Order:**

1. **Push commits** (`git push origin todo-22`) — wave engine landed
   live. 26 commits ready, 921/921 tests pass. ~5 min.

2. **B (Visualization dashboard)** — concrete plan above. ~5-8h work.
   Foundation для всех future decisions.

3. **A (Live use)** parallel — use Baddle с dashboard open. Daily
   monitor.

4. **После 2-4 weeks data:**
   - Run **C (Validation report)** — concrete overlap data
   - Decide **D (Phase 3 replacement)** start с highest-overlap detector
   - Or pivot к **E (main roadmap features)** if wave coverage слабый

**Quick win если хочется немедленно делать что-то — start B (dashboard).**
Это standalone work, не блокирует ничего, immediate intuition gain.

**Если контекст заканчивается** — push commits + finalize INTEGRATION.md
для следующей сессии (this section). Pickup directly to B implementation.

---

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
