# Wave Overlay MVP — reference implementation

Runnable код что демонстрирует core architecture из
[`planning/wave-overlay-spec.md`](../../planning/wave-overlay-spec.md).
~1700 LOC pure NumPy + sentence-transformers, no GPU required.

## Quickstart — run полный system

```bash
pip install numpy pytest matplotlib sentence-transformers
python run.py
```

Это **integrated demo** — full pipeline за 20 секунд: text streaming +
HRV simulation + audio prosody → wave dynamics → reverse reconstruction.
Saves `wave_full_system.png`.

## Pipeline diagram

```
   ┌─────────────────────────────────────────────────────────┐
   │                  INPUT MODALITIES                        │
   │                                                          │
   │  StreamingTextAdapter  AudioAdapter      HRVAdapter     │
   │  «word at tick T»     mfcc-like stats  scalar coherence │
   │       (8 ch)            (8 ch)            (8 ch)        │
   └────────┬─────────────────┬──────────────────┬───────────┘
            │                 │                  │
            ▼                 ▼                  ▼
   ┌─────────────────────────────────────────────────────────┐
   │             UniversalEncoder (concat, no sum)           │
   │  persist_decay=0.92 — каналы waves, не impulses         │
   └─────────────────────┬───────────────────────────────────┘
                         │ 24 channels (32 если video)
                         ▼
   ┌──────────────────────────────────────────────┐
   │  MultiChannelResonator                        │
   │  ─────────────────────                        │
   │  • 64 coupled oscillators (Kuramoto mean field)│
   │  • W_in random + Hebbian с decay («канавки»)  │
   │  • TimeOscillator running (3-period sync)     │
   │  • phase_variance() — modality dissonance     │
   └──────────────────────┬───────────────────────┘
                          │ state vector (64-dim)
                          ▼
   ┌──────────────────────────────────────────────┐
   │  ResonatorMemory                              │
   │  ────────────────                             │
   │  Stores (s_before, action, s_after, time)    │
   │  • recall(probe)             — C1            │
   │  • recall_for_target(target) — C3            │
   │  • recall_by_time(phase)     — F             │
   │  • predict_state_at_time     — F             │
   │  • text_for_state            — D2/J6 stub    │
   │  • reverse_recall            — closed loop   │
   └──────────────────────┬───────────────────────┘
                          │
                          ▼
   ┌──────────────────────────────────────────────┐
   │  WaveGenerator                                │
   │  ──────────────                               │
   │  • G1 SDE noise (always-on background)        │
   │  • G2 rollouts (snapshot/restore)             │
   │  • G4 spontaneous question (high dissonance)  │
   └──────────────────────┬───────────────────────┘
                          │
                          ▼
                     emissions / actions
```

## Структура

### Core (`wave_overlay_mvp.py`)

| Class | Что делает | Spec ref |
|---|---|---|
| `Oscillator` | Single phase oscillator — Kuramoto building block | `loop_engine.py` style |
| `TimeOscillator` | Multi-period (circadian + ultradian + infradian) с wall-clock sync | Group F3 |
| `MultiChannelResonator` | 32-channel input → 64 coupled oscillators (Kuramoto mean field). Phase variance + per-subgroup variance + Hebbian с decay | Group B refinement, Group G3 |
| `SensorAdapter` Protocol | Universal interface для new modalities | Group L1 |
| `TextAdapter` | sentence-transformer `all-MiniLM-L6-v2` → 8 dims (real) | Group B |
| `AudioAdapter / HRVAdapter` | Basic statistics (works на real data, simple feature extraction) | Group B |
| `VideoAdapter` | Stub — kept для interface completeness, не используется в demos | Group B |
| `UniversalEncoder` | Concatenates adapters + persistent channels с decay (input as wave) | Group B refinement |
| `ResonatorMemory` | recall (state) / recall_for_target (C3) / recall_by_time (multi-period) / predict_state_at_time / text_for_state / reverse_recall | Group C1-3, J3 |
| `WaveGenerator` | G1 SDE noise + G2 rollouts (snapshot/restore) + G4 spontaneous questions | Group G |

### Streaming text

- `streaming_text.py` — `StreamingTextAdapter`: wraps core `TextAdapter` для
  per-word delivery с cosine-eased smooth interpolation (text как wave
  events во времени, не impulses)

### Demos (по degree of coverage)

- **`run.py`** — ⭐ **start here**. Integrated full pipeline (text + audio +
  HRV → wave → reconstruction) за 20-60 секунд session
- **`live_demo.py`** — **realtime monitoring**: console live trace или
  matplotlib animation showing memory recall heatmap as session runs.
  Прямой ответ «как посмотреть что текст запомнился».
- **`interactive_demo.py`** — **interactive REPL**: type text live, watch
  memory accumulate, replay arbitrary sequences. Commands: `:replay`,
  `:recall N`, `:predict`, `:state`, `:memory`, `:forget`, `:help`.
- `visualize.py` — phase variance / activation / polar / W_in heatmap. Coherent vs conflict scenarios
- `learning_demo.py` — weak persistent vs strong rare (1500 ticks, W_in column trajectories)
- `engraving_test.py` — 4 patterns same total integral, demonstrates «канавки» dynamics
- `inverse_demo.py` — closed-loop: text → wave → text reconstruction (100% match на test phrases). Pure text channel (no audio/HRV)

## Все демонстрации

```bash
# Tests (62, ~0.3s)
python -m pytest test_wave_overlay_mvp.py -v

# ⭐ Full integrated system (start here)
python run.py
python run.py --phrase "your custom phrase" --duration 60

# Live monitoring — посмотреть что запомнилось в реальном времени
python live_demo.py                          # matplotlib animation
python live_demo.py --no-anim                # console-only live trace
python live_demo.py --phrase "your phrase"   # custom

# Interactive REPL — type live, replay/recall any time
python interactive_demo.py
# you> calm relaxed peaceful breathing
# you> :replay   ← reconstruct full session
# you> :recall 5 ← top 5 active memories
# you> :state    ← phase_var, memory size, etc

# Per-aspect demos:
python visualize.py --compare --ticks 200                   # scenario comparison
python learning_demo.py                                     # weak vs strong (1500 ticks)
python engraving_test.py                                    # «канавки» dynamics
python inverse_demo.py --all-phrases                        # closed-loop test phrases
```

## Production gaps

What works в MVP vs what production system would need:

| Adapter | MVP status | Production replacement |
|---|---|---|
| **TextAdapter** | ✅ real (sentence-transformer all-MiniLM-L6-v2 → orthonormal projection 8-dim) | Same model или larger; per-domain fine-tuning |
| **AudioAdapter** | works на raw numpy array, simple statistics (mean/std/derivatives) | `librosa.feature.mfcc` + spectral_centroid + prosody features |
| **HRVAdapter** | works на scalar HRV в [0,1] | Real RMSSD / LF-HF ratio / coherence band power от Polar BLE |
| **VideoAdapter** | pure stub kept для interface completeness, не загружается demos | `mediapipe` (gaze/facial features) + frozen `CLIP` (scene embedding) |

**Generator gaps:**
- G7 (homeostatic energy reserve) — не implemented в prototype, see spec для full design
- G8 (exploration_rate update logic) — implemented но ни один demo не вызывает
  `update_exploration_rate()`. Нужен sync_error feedback wiring в downstream system.

## Что демонстрирует

**Phase variance как dissonance detector:**
Когда input channels conflict, internal oscillators не lock'аются →
phase variance растёт → automatic «I feel a contradiction» signal.

**32-channel input vs summation:**
Каждая модальность contributes own channels independently. Text 0-7,
audio 8-15, video 16-23, HRV 24-31. **Зеро premature aggregation** —
channel независимость preserves dissonance information.

**Multi-period time:**
TimeOscillator tracks 3 phases simultaneously — circadian (24h),
ultradian (90min), infradian (7 days). Phases modulate first 6
dimensions internal oscillator state — predictive prior emerges
naturally.

**Hebbian deepening:**
Outer product update `dw[i,j] = lr × state[i] × input[j]`. Часто
co-activating channels strengthen connections. Noisy channels
gradually weaken — selective attention via wave physics.

**Resonance recall:**
Memory.recall(probe) → cosine similarity over saved states → top-k.
**Approximate by design** — captures «similar pattern», не exact moment.

**Generator rollouts (snapshot/restore):**
G2 simulates n_steps forward от candidate input, returns predicted
final state. **Actual dynamics unaffected** через snapshot/restore —
clean separation между «думать» и «жить».

**G4 spontaneous questions:**
Fires когда (a) phase variance > threshold (dissonance), (b) current
state strongly resonates с past memory entry. Cooldown prevents spam.

## Производительность

На обычном CPU (no GPU):
- Single resonator step (N=64): <1 ms
- 100-tick session: ~100 ms
- Memory с 1000 entries, recall top-k=3: <5 ms

CUDA не нужна для core. Замените SensorAdapter stubs на real models
(sentence-transformer / librosa / MediaPipe / CLIP) — production
performance остаётся real-time на CPU plus optional GPU для encoders
если video CLIP needs.

## Что заменить для production

1. **`TextAdapter.encode`** → `sentence_transformers.SentenceTransformer('all-MiniLM-L6-v2').encode(text)` projected к 8 dims через linear layer
2. **`AudioAdapter.encode`** → `librosa.feature.mfcc/spectral_centroid` aggregated к 8 dims
3. **`VideoAdapter.encode`** → `mediapipe` face landmarks + `clip` scene embedding projected
4. **`HRVAdapter.encode`** → real HRV metrics (RMSSD, LF/HF, frequency bands)
5. **`ResonatorMemory`** — extend с D2 decay (drop old text, keep embeddings), J6 generative reconstruction для recall

Core (`MultiChannelResonator`, `WaveGenerator`, `TimeOscillator`)
stays same.

## Связь с existing Baddle

Этот prototype — **standalone reference**. Не integrates с current
Baddle (`src/substrate/rgk.py`, etc.) directly — это demonstration
что architecture работает в чистом виде.

Для integration в Baddle:
- `MultiChannelResonator` концептуально соответствует `РГК` + `loop_engine`
- `ResonatorMemory` — соответствует existing memory graph (более precise) + posteriors recall (approximate)
- `WaveGenerator` — replaces / extends DMN runners
- `SensorAdapter` Protocol — formalize existing `sensor_stream.py` adapters

См. spec для migration path и phase ordering.

## Troubleshooting

**`pytest` не findит tests:**
```bash
cd prototypes/wave_mvp
python -m pytest -v
```

**Import error:**
Files должны быть в same directory. `wave_overlay_mvp.py` рядом с
`test_wave_overlay_mvp.py`.

**Slow tests:**
Tests use random inputs — каждый run slightly different. Если test
flaky (не reproducible), check seed parameter в `MultiChannelResonator(seed=42)`.

## Дальше

После запуска demo + tests — следующие steps:

1. **Replace stub encoders на real ones** (sentence-transformer, librosa) — see «Что заменить» выше
2. **Wire to real sensor inputs** (HRV from existing Baddle stream, microphone capture, etc.)
3. **Connect WaveGenerator output** к Baddle action emission (alerts / messages)
4. **Add visualization** (Group H) — matplotlib live plot phase_variance over time, oscillator phases
5. **Integrate с graph layer** — store WaveGenerator выводы as graph nodes для declarative recall

См. [`planning/wave-overlay-spec.md`](../../planning/wave-overlay-spec.md)
section «MVP path» для full progression.
