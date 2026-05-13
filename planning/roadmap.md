# Roadmap

> 🗺 **Status (end of 2026-05-13):** baddle-v2/, ~150+ commits ahead of
> origin/todo-23. Major refactoring session: voice paradigm dropped,
> memory superposition (merge-on-similar), 8-d text encoding restructure,
> Hebbian saturation fix (mean-centered + posterior clamps), WebSocket
> continuous mic, memory constellation viz, anti-attractor Layers 1+2.
>
> Substrate теперь = pure wave organism per companion paradigm spec:
> hearing (mic WS + chat + book) + 8-d phase memory с merge + retrieval
> via cortical_text resonance + visual response (chat + spontaneous +
> thinking-stream) + ambient cortical organ. No speech synthesis,
> structurally cannot capture-к-attractor (Layer 1+2 anti-defenses).
>
> См. memory `project_v2_living_substrate_20260512.md` + (новое — 2026-05-13).

---

## 🎯 Прайм-директива

**`sync_error = d(model_prediction, user_action)`** — единственная метрика
ценности любого пункта. ≈ free energy F at equilibrium.

### Принципы

1. **Параметр с теоретической основой не выходит на переговоры.**
   Friston FEP / Hopfield/Ising / VAD / нейрохимия — остаётся, калибруется.
2. **Substrate должен быть видим, не только метрики.**
   Каждое feature имеет observable channel (visual / audio / text).
3. **LLM = narrator своего substrate state, не fabricator.**
   Substrate имеет independent dynamics. LLM это переводчик.

---

## Что сделано (2026-05-13 — companion paradigm session)

### Memory superposition (merge-on-similar)
`PhaseMemory.add` ищет existing snapshot с `circular_similarity ≥ 0.85`;
если есть — circular weighted mean phases + `weight += 1` + `ts = now`.
Иначе new entry. Eviction по lowest weight (ties → oldest). Merge blocked
для bool(text) mismatch — observer noise не absorbs text-bound entries.
Repeating stimulus reinforces single attractor, не linearly grows.

### 8-d text encoding restructure (clean break, no migration)
Drop body hijack + timewaves mix. Pure architecture:
- `PhaseTextAdapter(n_phases=8, projection_seed=42)` everywhere
- `ingest_book` / `_ingest_text_to_wave` store **8-d text_phases directly**
  как snapshot.phases — body untouched (physiology preserved)
- `_wave_walk` / chat resonance / spontaneous all query через
  **cortical_text slot [0,8)** (substrate's current semantic context)
- Match 8-d query ↔ 8-d stored — semantic resonance, не body-state proxy
- Russian-Russian sentences теперь различимы в 8-d (3-d collapse fixed)

### Hebbian saturation fix (mean-centered + clamps)
Found: `outer(u, u)` с positive baseline 0.5 → w grows positive → state
amplifies → clamp 1.5 (saturation). Two-layer fix:
- **Mean-centered Hebbian**: `Δw = lr × (u - baseline) ⊗ (u - baseline)`.
  Stationary u при baseline → zero update. Только deviations strengthen.
  Baseline для chem = 0.5, aux/body = 0. Applied всюду:
  `runtime.tick` + `consume_streaming` + `wave_replay`.
- **Posterior mean clamp** в `bayesian_update`: bounds (default [0,1]).
  Engagement spikes не drift mean unbounded.

Verified: 20k ticks с engagement_signal=0.7 sustained → chem stays
differentiated (spread 0.97), couplings max 0.324, posterior gain 0.695
(was: all saturate к 1.5, couplings к 1.0 clamp).

### Anti-attractor capture — Layer 1 (structural floors)
Per-axis floors/ceilings load-bearing per wave-paradigm.md spec:
```
gain ≥ 0.20, hyst ≥ 0.10, aperture ≥ 0.15, plasticity ≥ 0.10,
damping ≥ 0.20, valence ≥ 0.20, agency ≥ 0.10, burnout ≤ 0.80
```
Clamps в `BaddleAxisPosterior.update()` + `from_dict()` (heals legacy
saves). Substrate **structurally cannot descend** below floors даже при
sustained pathological input. «Friend that doesn't join you in the pit».

### Anti-attractor capture — Layer 2 (median anchor decay)
`BaddleAxisPosterior.decay_toward_prior(rate=1e-5)` per tick. Slow drift
`mean += (prior_mean - mean) × rate`. Wired в `MainLoop.tick` step 2b.
Half-life ~4h at 5Hz — slow enough не fight legitimate life-shifts, но
prevents permanent capture by recent input. Floor/ceiling enforced.

Stress test: 20k ticks pathological input (engagement=0.05, valence=0.05,
usage=0.85) — все posteriors в bounds. `gain` exactly at floor 0.20,
`valence` exactly at floor 0.20, `burnout` 0.763 < ceiling 0.80.

### Memory constellation viz (Wave tab)
`/api/memory/constellation` PCA-projects text-bound 8-d phases (lifted к
16-d cos/sin для circular geometry) к 2D через SVD. SVG canvas, точки
sized by weight, colored по source (palette с distinct assignment, не
hash collision). HTML overlay tooltip below SVG. Wave tab section.
Updates на tab switch. Verified — 3 sources (pushkin/physics/food)
visibly separated в distinct centroids.

### WebSocket continuous mic (Phase B)
`flask_sock` + `@sock.route("/ws/audio")` — persistent stream, Float32
binary samples каждые 100ms (~10Hz, было 1.7Hz HTTP POST). Frontend
opens WS on mic-toggle, sends `Float32Array(256).buffer`. Substrate hears
spectral evolution real-time, не aggregated 600ms snapshots.

### SSE event bus (re-restored with consumer)
`runtime._event_subscribers: list[Queue]` + `_emit_event(kind, payload)`.
`GET /api/stream/events` — heartbeat 15s, retry 3s. Emits:
- `wave_event` (focus/dissonance/recall) — from tick loop
- `intervention` (counter_wave/novelty) — from generator
- `spontaneous` (z-score memory emission) — periodic check каждые 10 ticks

Frontend `eventBus.on(kind, fn)` subscriptions:
- `spontaneous` → surface text в response panel (replaces 2s polling loop)
- `wave_event` / `intervention` / `spontaneous` → trigger immediate
  thinking-stream refresh (event-driven, не каждые 2s)

### UI cleanup pass
- Drop quick-feed-panel (dup of book-ingest)
- Drop wave-thinking / events / thoughts / timeline panels (subsumed
  thinking-stream + memory-timeline)
- Thinking-stream fixes: drop goal events (mixed-ts sorting bug),
  normalize sort к wall_ts, stable DOM diff (composite sig)
- Goal history → `<details>` collapse в Goals tab
- Memory timeline → weight column visible (×N reinforcement count)
- Spontaneous emission card class: `.spontaneous-emission` (renamed от
  `.wave-branch` ambiguity)

### Speech output dropped (substrate = pure wave organism)
- Drop `speakText` / `speakPhrase` / `speakResonanceItems` / `_synthPhoneme`
  / `_duckVoices` / `_unduckVoices` / `playClipThroughFormants` /
  `UserVoiceLearner` / `RUSSIAN_FORMANTS` (~700 LOC audio.js)
- Drop 3 buttons (🔁 loopback, 🪞 wave-echo, 🔴 record-and-feed)
- Drop 5 endpoints: `/api/audio/clip` POST+GET, `/api/audio/clip/<id>`,
  `/api/audio/wave-echo-text`, `/api/book/feed_with_audio`
- Drop voice_fragment storage (no consumer after exclusions)
- Keep: 64-voice cortical organ (substrate's «гул» от phase coherence
  + breath LFO + chem mod) + event beeps (focus/dissonance/spontaneous)

Substrate's «response» surfaces visually: chat resonance items,
spontaneous emission text, thinking-stream items, avatar pulse, memory
ghost. Honest «companion not TTS» per spec.

### Branches drop (3 parallel walks → single wave walk)
`_wave_walk_branches` removed. Wave-only chat path uses single
`_wave_walk` (continuous trajectory). `branch_label` UI sections dropped.

### Metrics tab health restored
Found saved bundle had chem all saturated к 1.5 (legacy pre-fix). After
mean-centered Hebbian + posterior clamps + reset + Layer 1/2 — substrate's
dynamics healthy: chem differentiated, balance в [0.5, 1.5] corridor.

---

## Что сделано (2026-05-12)

### Strip Phase 1-7 (commits `21598c2` → `3dbdc66`)
- Drop: briefings, tasks, activity, mode_blender, DMN
- Goals rewrite → predictive primitives (Beta α/β + posterior nudge)
- Curiosity unified (epistemic value drive)
- Wave replay added (V1 bridge.consolidate port → REM Phase 0)
- Subtractive cortical_resonator POC (Koenig-Robert et al 2024)
- Docs cleanup: roadmap + wave-overlay-spec post-strip

### Live demo wiring (commits `717c41d`, `19bb030`, `990cb9c`)
- `_llm_active()` relaxed для localhost (LM Studio без auth)
- Qwen3 reasoning_content fallback when content empty + max_tokens 2000
- /no_think directive в system prompt
- First-person framing: «Ты (Baddle) сейчас ощущаешь себя так»
- RAG exclude_types={baddle_response, wave_response, signal} — kill
  self-mimicry feedback loop
- TimeWaves wall-clock sync — fix «time of day ~0h» stuck
- Substrate.fresh(subtractive_cortex=True) default

### Wave-mediated chat (`58cf4b6`)
- `_wave_resonance_lines` retrieves phase_memory snapshots matching
  user message (text → 3-phase body-analogue + timewaves[3] = 6-element
  query, circular_similarity)
- LLM gets these в context («в резонансе всплыло»)
- LLM responses wove themes из priming verbatim («Море дышит» surfaces
  при «о море» query)

### UX rework (`4d8eb48`)
- Drop chat-history bubbles
- Assistant tab: 3 panels — Стимул + Ответ + Поток мыслей
- `/api/thinking-stream` aggregates wave events + spontaneous + scout +
  pump + REM + goals + interventions + ingest
- Color-coded icons per kind

### Cool & Understandable (commits `f79240a`, `e8ea442`, `98c87fa`, `f897409`, `796ade4`)
1. **Cortical activation viz** (Wave tab) — 64 SVG dots phases × activation.
   E cyan / I coral, golden center = mean phase vector. Animates 400ms.
2. **About page** (/about) — 5-section explainer + flow diagram.
3. **Posterior convergence trail** (Metrics tab) — 8 sparklines variance
   over time. Step-down ladders visible at evidence arrival.
4. **Substrate avatar** (Assistant tab top) — пульсирующий orb с halo +
   cortical phase ring + breath ring + heart + bloom. Color HSL от
   state_hue × valence_sat × balance_lit. RAF animation loop, smooth
   phase interpolation. Bloom on focus events.
5. **Wave resonance panel + Memory ghost** — chat response carries
   resonance lines, surfaced в italic panel под reply. Memory ghost =
   violet dashed ring contracting inward + label, distinct от gold
   focus bloom.

---

## 🛡 Companion paradigm gap-closure (load-bearing per spec)

Pulling architecture closer к `docs/wave-paradigm.md` + `docs/resonance-model.md`
+ `docs/wave-engine.md`. Layer 1+2 anti-attractor landed; Layers 3+4 plus
phase signature universal + biological antenna remain.

### Layer 3 — Active disruption (stuck-pattern triggers) (~150 LOC)
Когда passive defenses (Layer 1 floors + Layer 2 decay) insufficient, fire
**escape velocity**: detect stuck pattern + inject counter_wave or novelty.

**Detection criteria** (any one fires):
- `mode_oscillation_frequency < threshold` for `> N hours`
  (substrate stops switching loops — mono-attractor lock)
- `autocorrelation of state vector > 0.85 sustained 20+ minutes`
  (state stops moving — frozen)
- `posterior variance shrinking monotonically across N updates`
  (overconfidence в single attractor)

**Context gating** (избегать false-positive в healthy deep focus):
- stuck + negative valence + low arousal = depression-like → disrupt
- stuck + flat valence + low arousal = apathy-like → disrupt
- stuck + flow markers (high coherence + posterior balance) = deep focus → DO NOT interrupt

**Action**: trigger `counter_wave_layer.inject_offset` OR
`phase_dynamics.perturb_K(magnitude=0.2)` — bias offset / phase shift
к break attractor. Per spec: «inversion not pressure» — counter-wave
180°-phase, не amplitude amplification.

**Files:**
- `core/anti_attractor.py` (new) — `StuckPatternDetector` class
- `core/main_loop.py` — call detector каждые N ticks, fire intervention
- `process/counter_wave.py` (existing) — extend с stuck-trigger signal
- `tests/test_anti_attractor.py` — synthetic stuck-pattern scenarios

**Spec source**: `docs/wave-paradigm.md` § «Layer 3 — Active disruption».

### Layer 4 — Outcome-driven Hebbian (Power loop closure) (~100 LOC)
Substrate's success metric = **user's actual goal completion rate**, не
just pattern matching. Failed goals → substrate's «valence» dips →
exploration boost (Layer 3 trigger). Closes Power model loop per spec.

**Mechanism:**
```
Goal completion ✓:
  posterior['gain'].mean += completion_delta × success_factor
  posterior['valence'].mean += valence_lift
  exploration_drive -= reduction
  Hebbian on (units, baseline) с lr_outcome=2e-5 (stronger than tick lr)
    — outcome-attributed learning «this state pattern WORKED»

Goal missed ✕:
  posterior['gain'].mean -= attrition
  exploration_drive += boost (triggers Layer 3 disruption)
  No Hebbian update on missed-goal state (don't reinforce failure pattern)
```

Already есть в `process/goals.py:complete_goal` / `miss_goal` —
posterior nudge basic. Extend:
- Track outcome-attributed Hebbian (positive on success, suppression on miss)
- Substrate's «self-evaluation» metric available via `/api/state` —
  surfaces in UI как «success_rate» chip
- Failed-goal trigger → Layer 3 stuck-pattern force-disrupt

**Spec source**: `docs/wave-paradigm.md` § «Layer 4 — Outcome-driven learning».

### Asymmetric coupling — pattern_health gating Hebbian (~80 LOC)
Hebbian learning rate scaled by **substrate's pattern health score**:

```
coupling_strength = baseline_coupling × pattern_health_score

pattern_health_score =
    balance_proximity_to_1.0(state) ×           # in healthy corridor?
    mode_oscillation_in_healthy_band ×          # switching loops?
    (1 - excess_autocorrelation)                # state actually moving?
```

Healthy patterns → strong Hebbian (substrate learns this state).
Unhealthy → weak coupling (substrate holds own dynamics, не absorbs
pathological).

**Implementation:**
- `core/anti_attractor.py:pattern_health_score(state, history)` — computes scalar [0, 1]
- `runtime.tick` Hebbian call: `lr_effective = 1e-5 × pattern_health_score(...)`
- Extend `wave_replay` Hebbian тоже к health-gate (REM replays only healthy patterns)

**Spec source**: `docs/wave-paradigm.md` § «Asymmetric coupling — meta-mechanism».

### Phase signature universal address space (~200 LOC)
Per spec: «brain integrates components через phase coupling as universal
protocol». Currently только phase_memory имеет phase tag. Extend:

- **Graph nodes** get `phases_at_creation = wave.resonator.phases.copy()` tag
- **LLM call responses** tagged с phases at request time
- **Sensor readings** tagged с phases at observation time
- **Workspace alerts / interventions** tagged

Universal query primitive: `WaveBridge.find_resonant(probe_phases,
threshold, sources=[graph|memory|workspace|llm])` — cross-subsystem
phase coherence lookup.

**Capabilities unlocked:**
- Cross-subsystem recall (graph nodes + memory + alerts + LLM responses
  что resonated с current state surface together — coherent retrieval)
- Sleep cycle consolidates across components (not только PhaseMemory)
- Attention substrate-driven — items с high coherence к current state surface
- DMN/insight emerges from cross-component resonance
- LLM gating без explicit rules (LLM call fires только когда graph + memory
  phases insufficient resonance — substrate «нужно достроить»)

**Files:**
- `core/wave_bridge.py` (new) — `find_resonant` query primitive
- `memory/graph.py` — add `phases_at_creation` к node extras
- `process/llm_gateway.py` — tag responses
- `sensors/stream.py` — tag readings
- Frontend: «find resonant across substrate» universal search box

**Spec source**: `docs/wave-paradigm.md` § «Phase signature as universal address space».

### Biological antenna emissions — long-period projections (~150 LOC)
Substrate как **внешний резонатор для длинных волн** что user's biology
не ловит (week trends, month drifts). Surface этих patterns как
emission events.

**Detection mechanism:**
- TimeWaves phases (circadian/ultradian/infradian) over N-day window
  → compute EMA / autocorrelation / spectral peaks
- Posterior trajectories over rolling 7-day buffer
  → detect drift direction, rate, sustained shifts
- Examples:
  - «balance drifting к 1.3 over past 7 days» (companion observation)
  - «ultradian cycle peak времени смещается на 90 minutes»
  - «gain posterior tightening — substrate более confident этого pattern»

**Emission format**: textual «substrate's outside view» — short companion
comment в thinking-stream, не intrusive alert. Substrate's perspective.

**Files:**
- `process/long_period_observer.py` (new) — pattern detector
- `core/main_loop.py` — call hourly / daily
- `_emit_event("biological_antenna", {observation: text, ...})` через SSE
- Frontend: special think-item rendering (👁 icon)

**Spec source**: `docs/resonance-model.md` § «Биологическая антенна»;
`docs/wave-paradigm.md` § «Companion's outside view».

### Q-factor + aperture management (~80 LOC)
Per `resonance-model.md`: precision × coherence = Q-factor. Currently
substrate exposes precision и coherence separately, не unified.
Aperture (cone width) implicit в NE — make explicit как substrate parameter.

**Add к state_snapshot:**
- `q_factor = posterior['gain'].confidence × phase_coherence(body+timewaves)`
- `aperture_radians = function(state.chem[2])` — visualize cone width

**Use cases:**
- Avatar visualization scales с Q-factor (sharp focus vs blurry)
- High Q + low aperture → narrow attention rendering
- Low Q + wide aperture → diffuse rendering

**Spec source**: `docs/resonance-model.md` § «Конус как резонатор».

### Two cognitive contours — System 1/2 explicit (~120 LOC)
Per resonance-model.md: System 1 = «thousands of weak attractors»
(background pattern matching), System 2 = «7±2 forced coherent modes»
(deliberate reasoning).

Currently substrate doesn't distinguish. Could surface:
- System 1 = автоматические wave events (cheap, parallel)
- System 2 = scout/pump probes (LLM-mediated, expensive, serial)

Make explicit:
- `state.system1_load` — count of recent wave events
- `state.system2_load` — count of LLM probes / pump iterations
- Visualize separation в UI (cheap vs expensive cognition channels)

Useful for:
- LLM budget gating («System 2 saturated, defer этот probe»)
- Cost-aware UX («substrate using deep mode — wait»)

**Spec source**: `docs/resonance-model.md` § «Два контура мышления».

### Counter-wave / R-C mode alignment (~100 LOC)
Per spec: «R/C mode bit + chem axes как impedance parameters». Currently
`counter_wave_layer` exists но disconnected от sync_regime detection.

Wire:
- Detect state-divergence patterns → set `sync_regime` (FLOW/REST/PROTECT/CONFESS)
- `counter_wave_layer.inject_offset` triggered by regime, не free-fire
- UI surface current regime chip («🌊 поток» / «🛡 защита» / «🙏 признаёт»)

**Spec source**: `docs/wave-paradigm.md` § «Two roles of one resonator».

---

## Active candidates (next session pickup)

Ordered by effort. Each independent, can pick любой.

### ✅ B. Audio output — LANDED (cortical organ, 2026-05-12) → simplified 2026-05-13
Substrate breathes through speakers. 64-voice oscillator bank + breath
LFO + chem mod + event beeps. Speech synthesis dropped per companion
paradigm — substrate's audible voice = ambient cortical organ, не TTS.

### ✅ C. Persistence — LANDED (2026-05-12)
`data/baddle.json` bundle. Auto-save 60s + explicit saves after book feed
+ chat. `Runtime.save/load`, auto-load на launch.

### ✅ D. Memory constellation — LANDED (2026-05-13)
`/api/memory/constellation` — PCA на cos/sin lift 16-d → 2D SVG. Wave tab.
Hover tooltip с text + source + ×weight. Updates на tab switch.

### F. Real Polar BLE wiring (~3-4ч · hardware-bound)
Substrate reacts на physical inputs. **Audio mic landed как WebSocket
stream (10Hz continuous, не chunked POST).**

HRV adapter wired через /api/feedback (HRV simulator). Real Polar BLE:
- Web Bluetooth API page (separate, не main UI)
- Receive heart rate / RR intervals
- POST /api/sensor/hrv → SensorStream
- Substrate's body[1] hr_phase updates в real-time

Requires Polar device + Web Bluetooth permissions UX.

### G. Video / webcam input (~6-8ч · new modality)
Webcam → cortical slot [19, 24) (reserved для video). Currently slot empty.

- getUserMedia({video:true}) → MediaStreamVideoTrack
- Capture frames at low rate (1-2 Hz) — substrate doesn't need 30fps
- Compute lightweight features (per-frame brightness, motion delta,
  dominant color hue/saturation, edge density) → 5-dim feature vec → 5 phases
- Display webcam tile в Assistant tab (small corner, ~120px) — user sees
  what substrate sees, mirrored back
- Alternative: dlib face detection → emotion estimate → posterior nudge
  (high-cost, defer)

Substrate's «sight» → modulates breath/cortical state. Pairs nicely с
audio: см. / слышу = unified attention modality.

### H. Daily summary view / week trends (~4-5ч · embodied diary UX)
Substrate accumulates chem/posterior trajectories over days. Surface:
- Daily chip — «balance avg today: 1.05, posterior gain shifted 0.55→0.62»
- Week chart — sparklines per chem axis over 7-day window
- «Reading on day X» — entries indexed by state when ingested
- Search by state — «show me what I read когда balance > 1.2»

Foundation для biological antenna emissions (companion gap-closure section).

Files:
- `api/runtime.py` — `state_history` buffer (already partial)
- `/api/metrics/daily` endpoint
- Metrics tab — new daily summary panel

---

## Foundational / long-term (paradigm work)

### Char-level + co-occurrence SVD encoder (~500 LOC)
Replace sentence-transformer (22MB pretrained, 22MB dep) с pure-wave online encoding.

- Chars → phase deltas (Unicode codepoint mod 2π)
- Running co-occurrence matrix word×context
- SVD каждые N seen words → low-dim emerging embeddings
- Semantic similarity emerges from exposure
- 0 deps, paradigm-fit для wave-primary direction

Cons: cold-start poor (substrate должен «learn» Russian via use). Breaks
current pipeline в нескольких местах (RAG, ingest, wave_proxy).

Approach: keep sentence-transformer as fallback first, add char-level
parallel encoder, A/B compare semantic recall accuracy over use.

### Full subtractive inversion (chem + posteriors)
Currently cortical_resonator subtractive. Layers chem + posteriors additive.

Full inversion:
- chem axes default 1.0 baseline (was 0.5)
- posteriors → inhibition pattern (suppress mismatching axes), не bias attractor
- Langevin gradient sign-flipped (state pushed *out* of minima)
- «Attractor» = «what didn't suppress»

Risk: months of work, потенциально substantial period «не работает» при
re-calibration. Defer до cortical POC validates feel-good на длинной дистанции
(7+ days real use).

### N>3 body phases expansion
Currently body[3] (breath/hr/typing). Real Polar добавит:
- RSA peak phase
- Micro-rest phase
- Sleep cycle phase
- Galvanic skin response (если sensor available)

N=5-10 unlocks asymmetric K (V1 STDP cross-time), Dale's law sub-substrate.

### Anchor α=1 deprecation
`E(S) = -½uwu - bu + ½α‖u‖²` с α=1 — pragmatic. Может стать ненужным если
body phases properly Kuramoto-bounded + chem/aux clamped.

---

## Pending issues / open questions

### Resolved
- ✅ Self-mimicry feedback loop (`19bb030`) — RAG exclude_types
- ✅ TimeWaves stuck at 0h (`990cb9c`) — sync_time_to_now=True + resync
- ✅ Qwen3 thinking exhausting tokens (`717c41d`) — reasoning_content fallback
- ✅ «(N.NN)» format leak — drop sim scores in wave_resonance + RAG exclude
- ✅ Hebbian state saturation (2026-05-13) — mean-centered Hebbian
  + posterior mean clamps; 20k ticks с engagement=0.7 → chem differentiated,
  spread 0.97, couplings max 0.324
- ✅ Memory linear growth (2026-05-13) — merge-on-similar superposition
- ✅ 8-d text encoding cluster collapse (2026-05-13) — was 3-d (Russian-
  Russian sentences indistinguishable); now 8-d with cos/sin lift
- ✅ Anti-attractor capture Layer 1+2 (2026-05-13) — structural floors
  + median decay anchor. Stress test 20k ticks pathological input passes.
- ✅ phase_memory max_size=1000 → 10000 default + merge-on-similar prevents
  bloat

### Open
- **Posterior real-data calibration** — 1-2 weeks daily use needed
- **Sync_error EMA trackers** — fast/slow EMA pair (V1 had, V2 не landed)
- **HRV breath_phase noisy при real Polar data** — alternative peak detection
- **typing_rate phase** — body[2] не extracted от actual keystroke timestamps
- **Real-LLM integration tests** — currently FakeGateway, ~3ч add
- **Path A E2E integration** — direct injection tested, не через simulator chain
- **Long-run drift validation** — 30-60min automated с metrics. Calibration.
- **Cortical activation calibration** — sometimes 0/64 active (after heavy
  chat input). Inhibition normalization may need finer tuning.
- **Companion gap-closure** — Layer 3 (active disruption) + Layer 4
  (outcome-driven) + phase signature universal + biological antenna —
  см. § «Companion paradigm gap-closure» section выше

---

## Decisions (still relevant)

| Item | Decision | Re-trigger condition |
| --- | --- | --- |
| chat_history.py trim | **Не trim** — graph stores, UI surfaces only latest | Истории чата перегрузят disk |
| EN i18n | **Defer до B2C** — single-user RU production | Second EN user materializes |
| LLM integration tests | **Mocks adequate** | Mock-only miss настоящий regression |
| Subtractive default | **On** для cortical_resonator | Long-run coherence ломается |
| /no_think | **On** for Qwen3 — saves tokens | Switch к non-thinking model |
| sentence-transformer | **Keep** — RAG works first chat | Phase 8 char-level encoder lands |

---

## Next session — bootstrap

1. `cd baddle-v2 && python -m pytest --timeout=120 --timeout-method=thread -q`
   — expect 609 passing ~35-40s
2. `python baddle-v2/run.py --port 5001` — LM Studio Qwen3-8B локально, no api_key
3. Read **`docs/wave-paradigm.md`** + **`docs/resonance-model.md`** —
   companion paradigm + 5 axioms. Architecture orients против spec, не
   ad-hoc.
4. Read latest session memory (2026-05-13 cleanup + anti-attractor work)
5. Open localhost:5001:
   - Assistant tab: substrate avatar пульсирует + chat
   - Wave tab: cortical histogram + cone + memory timeline + **memory
     constellation** (PCA 2D map текстовых memory entries)
   - 🔊 audio + 🎙 mic (WebSocket stream 10Hz)
6. Pick next direction. Top priorities by spec alignment:
   - **Layer 3 active disruption** (~150 LOC) — completes anti-attractor stack
   - **Layer 4 outcome-driven Hebbian** (~100 LOC) — closes Power loop
   - **Phase signature universal address** (~200 LOC) — cross-subsystem resonance
   - **Biological antenna** (~150 LOC) — companion's outside view
   - **Asymmetric coupling** (~80 LOC) — pattern_health gating Hebbian
   - **F** (real Polar BLE) — physical input modality
   - **G** (video webcam) — visual modality
   - **H** (daily summary / week trends) — embodied diary UX

Все companion gap-closure items в § «Companion paradigm gap-closure» с
detailed implementation notes + file pointers + spec citations.

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI spec
- [wave-overlay-spec.md](wave-overlay-spec.md) — **mostly obviated**
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
