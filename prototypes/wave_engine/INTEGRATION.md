# INTEGRATION.md — миграция wave_mvp_free в основной Baddle

> **Direction chosen: B** (wave_mvp_free как новая основа, Bayesian
> постепенно дропается). Phases 0/1/2 + 3B + F1 done; Phase 3 D (gradual
> detector replacement) — pending validation report после real-use data.
>
> **Why B:** один paradigm cleaner long-term · 7× compression (1080 LOC vs
> 7220 LOC analogous) · biological honesty / ontology unification · fewer
> dual maintenance points. Trade-off — substantial migration effort + risk
> что domain-specific stuff (chem balance, R/C mode) нужно перетащить как
> domain-layer wrapper, не drop.

---

## ⭐ Текущее состояние (2026-05-08)

**Phase 1 + Phase 2 complete на bridge level + Phase 3B (dashboard) +
Phase 0 F1 (sleep cycle consolidation).** Wave engine fully wired parallel
ко всему Baddle pipeline. 961/961 tests pass.

### Что landed после первого pickup (28-page diff после оригинальной волны)

- **Phase 3B Visualization dashboard** ✅ — `templates/wave_dashboard.html`
  + 4 JSON endpoints (`/wave/memory`, `/wave/events`, `/wave/phases`,
  `/wave/w_thumbnail`) + 1 page (`/wave/dashboard`). Plotly polar plot,
  SVG sparklines, canvas heatmap, memory timeline, auto-refresh 5s.
  «🌊 Wave» button в Baddle UI Настройки sub-tab.
- **Phase 0 F1 Sleep cycle / REM-style consolidation** ✅ — `Session.consolidate(n_replays=5, replay_ticks=20)` runs Hebbian-strengthening replay top-K memory entries без external input. Wired как Phase 10 в `_run_night_cycle` (1×/24h автоматически) + manual trigger `POST /wave/consolidate` + `💤 Consolidate` button на dashboard. `last_consolidation_ts` exposed в `get_state_summary`.
- **Adjacent (substrate-side, не wave_engine):** TD #5 adaptive RMSSD baseline closed (личный baseline EMA replaces hardcoded 80ms константу) + Event-based HRV compression закрыто (raw RR в RAM only; на диск только смысловые changes — transitions/anomalies/strain/baseline_update).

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

### B. Visualization dashboard ✅ landed (af2d993)

5 endpoints + page + Baddle button. Plotly polar plot (E blue / I red),
SVG sparklines (coherence/distinctness 200-tick window), canvas heatmap
(W_internal 16×16 pooled), memory timeline + emissions feed с kind-coded
badges, auto-refresh 5s + Pause/Save/💤 Consolidate buttons.

Files: `src/io/routes/chat.py` (5 endpoints) · `templates/wave_dashboard.html`
· `templates/index.html` (🌊 Wave button в Настройки sub-tab).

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

См. `planning/roadmap.md` § Active candidates. Wave continues learning в
фоне zero overhead. **Adjacent landed (substrate, не wave_engine):** TD #5
adaptive RMSSD baseline (5d66717) + Event-based HRV compression (e74c726).

### F. Phase 0 nice-to-haves (architectural extensions)

**F1 Sleep cycle / consolidation** ✅ landed (6d0287e). `Session.consolidate(n_replays=5, replay_ticks=20)` — REM-style replay top-K memory entries. Set resonator phases к stored snapshot, run K ticks с silent channels — STDP + homeostatic strengthen co-active oscillators. Wired как Phase 10 в `_run_night_cycle` (1×/24h) + `POST /wave/consolidate` + `💤 Consolidate` button. `last_consolidation_ts` exposed в state summary.

**F2 Attention gain modulation** (~3-5h, pending) — per-channel multiplier для top-down focus narrow на specific channels (e.g. HRV during biofeedback). Adds `self.attention_gain` к Resonator + `session.set_attention_gain(channel_idxs, multiplier)` API.

**F3 Working memory buffer** (~3-5h, pending) — deque(maxlen=7) Miller's law explicit STM. Push при process_text, recall biased к buffer entries (multiplier × similarity).

### Recommendation для следующей сессии

1. **Push commits** — branch ahead of origin, wave_engine + dashboard +
   sleep cycle + TD #5 + HRV events landed. ~5 min.
2. **A (Live use)** — passive, накапливает данные для будущего C report.
3. **C (Validation report)** через 2+ нед real use. Concrete overlap
   detector vs wave emission → decide D (component replacement).
4. **Or:** F2/F3 (attention gain, working memory) — pure architectural
   extensions, не зависят от usage data.
5. **Or:** Wave-overlay MVP B3 voice prosody + E1 soul file
   (см. `planning/wave-overlay-spec.md`).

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

| # | Item | Status |
|---|---|---|
| 1 | Persistence layer | ✅ done (Phase 0, Session.save/load + arrays.npz + metadata.json) |
| 2 | Multi-modal adapters | ✅ done (Phase 0, HRV scalar/RR + lightweight Audio prosody, Protocol-based) |
| 3 | Configuration system | ✅ done (Phase 0, Configuration dataclass + JSON) |
| 4 | Sleep cycle / consolidation | ✅ done (F1, `Session.consolidate` + night_cycle Phase 10) |
| 5 | Attention gain modulation | pending F2 (~3-5h) — per-channel multiplier для top-down focus |
| 6 | Working memory buffer | pending F3 (~3-5h) — deque(7) Miller's law explicit STM |
| 7 | Multi-resonator hierarchy | nice-to-have (~10-15h) — sensory → cognitive → meta layered |
| 8 | Visualization dashboard | ✅ done (Phase 3B) |
| 9 | Performance optimization | pending (~3-5h) — sentence-transformer caching, batch ops |
| 10 | Production logging | ✅ done (Phase 1, structured logging.* в session/generator/bridge) |

## Migration phases (если выбран B)

### Phase 0: Stabilize prototype ✅ COMPLETE

- ✅ Persistence layer (Session.save/load + arrays.npz + metadata.json)
- ✅ Multi-modal adapters (HRV scalar/RR + Audio prosody)
- ✅ Configuration system (Configuration dataclass + JSON)
- ✅ Test coverage (12 pytest tests pass)
- ✅ Migrated к standard Baddle structure (src/wave_engine/, tests/, tools/)
- ✅ Minimal logging (structured logging.* в session/generator/bridge)

### Phase 1: Bridge layer ✅ COMPLETE

Wave_engine coexists с Baddle, observes 6 streams read-only через
`WaveBridge` singleton:
- user/assistant text (`observe_user_message` / `observe_assistant_response`)
- thinking actions от nand (`observe_thinking_action`)
- user feedback (`observe_user_feedback`)
- chem snapshots heartbeat 5min (`observe_chem_snapshot`)
- system events (`observe_event`)

Lazy session init, auto-save каждые 10 emissions, auto-load on first access,
`get_state_summary` через `/wave/state` endpoint. Plus dashboard (Phase 3B).

### Phase 2: Component replacement ✅ COMPLETE на bridge level

| Component | Status |
|---|---|
| `state_graph.py` → `PhaseMemory` enhanced | ✅ kinds + metadata + filter_by_kind / recall_by_metadata. Embedding-based search bridge не нужен пока (LTM остаётся в state_graph). |
| `detectors.py` → emission events | ✅ wired parallel (`detector_facade.py`, `WaveBridge.get_recent_signals`, joined в cognitive_loop с `_last_wave_tick` incremental). Gradual deprecation — Phase 3 D на основе validation report. |
| `nand.py` → wave generator | ✅ observation bridge (complementary layers — nand graph thinking, wave phase substrate; не direct replacement). Wired в cognitive_loop + dmn_runners. |
| `rgk.py` → wave + chem projection | ✅ observation bridge (РГК 2085 LOC слишком rich для direct replacement; observed parallel via feedback + chem heartbeat snapshots). |
| `cognitive_loop.py` → tick loop | partial — wave runs parallel, full tick-loop replacement отложено к Phase 3 D. |

### Phase 3: Drop legacy

Gradual через A/B compare, не bulk drop. Procedure: validation report →
mark_deprecated detector → wave-side replacement → A/B неделя → drop. Pace
~1 detector/week sustainable. Не блокирует other work — wave learning
continues в фоне.

### Phase 4: Extensions (ongoing)

- ✅ Sleep cycle (F1)
- ✅ Visualization dashboard (Phase 3B)
- pending: F2 Attention gain · F3 Working memory · Multi-resonator hierarchy

## Risk assessment (актуально для оставшейся Phase 3 D)

- **Medium:** Replacing rgk.py — chem posteriors deeply tied к UI cone и
  named state map. Bridge / domain layer needed.
- **Medium:** Detectors → emissions — 21 hand-coded behaviors, не все
  могут naturally emerge через 3 generic emission kinds. Some may need
  domain hints (chem_state metadata filter pattern).
- **High:** User data migration — existing state_graph data может не fit
  cleanly в PhaseMemory. Conversion script + backup strategy needed.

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

## Open decision points

- **Chem posteriors fate** — bridge или drop когда Phase 3 D progresses.
  РГК axes (DA/5HT/NE/ACh/GABA + balance) deeply tied к UI cone rendering
  и named_state map. Возможно остаются как domain-layer wrapper над
  wave substrate, не bulk drop.
- **Multi-modal expansion** — wave-overlay-spec.md Group B (B3 voice
  prosody, B2 video gaze) priority после dashboard / sleep cycle landed.
- **Legacy state_graph migration** — script нужен когда Phase 3 D complete.
  Conversion `state_graph.jsonl → MemoryEntry` + initial W from accumulated
  patterns. Snapshot к `data/archive_legacy/` перед switch.
