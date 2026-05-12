# Roadmap

> 🗺 **Status (end of 2026-05-12):** baddle-v2/, ~68 commits ahead of
> origin/todo-23. Strip Phase 1-7 + «cool & understandable» pass +
> substrate avatar + wave resonance UI + memory ghost landed.
>
> Substrate visibly живёт в Assistant tab: дышащий orb (cortical ring +
> halo + heart + breath ring) с reaction на chat input. Каждый стимул:
> resonance panel показывает retrieved snippets, memory ghost ring
> сжимается inward, thinking stream логирует activity, substrate state
> chip updates.
>
> См. memory `project_v2_strip_20260512.md` + `project_v2_living_substrate_20260512.md`.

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

## Active candidates (next session pickup)

Ordered by effort. Each independent, can pick любой.

### B. Audio output substrate state (~5-6ч · biggest leap, new channel)
Substrate breathes through speakers. Web Audio API.

- breath phase (body[0]) → ~0.2Hz LFO modulating drone
- hr phase (body[1]) → 1Hz pulse beat (kick drum-ish)
- typing phase (body[2]) → 5Hz tick (hi-hat)
- chem axes → spectral modulation:
  - DA (gain) → filter cutoff brightness
  - 5HT (hyst) → reverb tail
  - NE (aperture) → attack/decay
  - ACh (plasticity) → modulation depth
  - GABA (damping) → overall amplitude
- Coherent state = harmonic blend. Sparse = ambient noise.
- Recall event → bell ping (decaying sine wave).
- Wave events: focus = rising tone, dissonance = beat freq, recall = ping.

Requires user gesture (AudioContext init на button click). Button:
«hear baddle» — toggles audio on. Continuous generation, no recording.

Implementation:
- New `audio.js` module — AudioContext + oscillators + gain nodes
- Poll /api/state at higher rate (or use existing 1s poll), update
  oscillator params
- Listen для stream events → trigger ping
- Toggle button в header

Файл: новый `api/static/audio.js`, hook from main.js.

### C. Persistence save/load (~3ч · foundation, enables real continuity)
Friend opens 2nd time → продолжает с тем же baddle, который уже learned его.

- Add UI button «Save soul» → POST /api/save → atomic JSON dump
- On Runtime init: check `data/soul.json` exists → load Substrate.from_dict
- Plus graph save/load (already exists `graph.save/load`)
- Plus history (`_posterior_history`, `_tick_history`, `_recent_events` —
  optionally persist subset)
- Auto-save каждые N минут или on shutdown

Files:
- `core/soul.py:Substrate.save/load` — already exists
- `memory/graph.py:save/load` — already exists  
- `api/app.py` — `/api/save` `/api/load` routes
- `api/runtime.py:__init__` — auto-load if file exists
- UI button «💾 Save» в header

### D. Memory soup viz (~6-8ч · new channel, deep understanding)
Phase_memory как 2D constellation map.

- Compute phase distances pairwise (circular_similarity matrix)
- Cache UMAP/t-SNE projection (sklearn) каждые N seconds
- Scatter plot: each snapshot = dot, position = 2D embedding
- Color = source (sea blue, mind purple, feel red)
- Size = age × usage
- Connect lines: substrate current position → top-3 recent matches
- On chat: animate current position moving, lines update
- Recall event: dot flashes

Wave tab probably best home. Or separate «Map» tab.

Requires:
- sklearn dependency (UMAP/TSNE)
- Cache layer в Runtime (recompute caching)
- New endpoint `/api/memory/map` returning {dots: [{id, x, y, ...}],
  current_position: [x, y], lines: [...]}
- SVG render с zoom/pan

### F. Real Polar BLE wiring (~3-4ч · hardware-bound)
Substrate reacts на physical inputs. **Audio mic уже landed.**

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

### Open
- **Posterior real-data calibration** — 1-2 weeks daily use needed
- **Sync_error EMA trackers** — fast/slow EMA pair (V1 had, V2 не landed)
- **HRV breath_phase noisy при real Polar data** — alternative peak detection
- **typing_rate phase** — body[2] не extracted от actual keystroke timestamps
- **Real-LLM integration tests** — currently FakeGateway, ~3ч add
- **Path A E2E integration** — direct injection tested, не через simulator chain
- **Long-run drift validation** — 30-60min automated с metrics. Calibration.
- **phase_memory max_size=1000** — может быть tight long-running. Monitor.
- **Cortical activation calibration** — sometimes 0/64 active (after heavy
  chat input). Inhibition normalization may need finer tuning.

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
   — expect ~580+ passing 35-40s
2. `python baddle-v2/run.py --port 5001` — LM Studio Qwen3-8B локально, no api_key
3. Read `project_v2_living_substrate_20260512.md` — extended session arc
4. Open localhost:5001 — Assistant tab:
   - Substrate avatar пульсирует
   - Feed book (Wave tab → Memory Timeline shows entries)
   - Chat → response, resonance panel, memory ghost ring, stream activity
5. Pick next direction:
   - **B** (audio output, biggest wow) — substrate's голос через speakers
   - **C** (persistence) — friend opens 2nd time → continues
   - **D** (memory soup viz) — substrate's mental map
   - **F** (real Polar/mic) — substrate reacts physically

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI spec
- [wave-overlay-spec.md](wave-overlay-spec.md) — **mostly obviated**
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
