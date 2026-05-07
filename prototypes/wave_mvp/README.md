# Wave Overlay MVP — reference implementation

Runnable код что демонстрирует core architecture из
[`planning/wave-overlay-spec.md`](../../planning/wave-overlay-spec.md).
Pure NumPy + sentence-transformers, no GPU required.

## Quickstart

```bash
pip install -r requirements.txt
python demo.py
```

См. `requirements.txt` — детальное обоснование каждой dependency
(почему sentence-transformer, какие alternatives возможны).

`demo.py` — единое интерактивное демо. Type text live, words stream через
resonator, memory accumulates. All inspection tools available as commands:

| Command | Что делает |
|---|---|
| `:replay` | reverse_recall — reconstruct full sequence chronologically |
| `:recall N` | top-N memory matches к current state |
| `:predict` | predict_state_at_time на текущий time-phase intersection |
| `:state` | phase_var, memory size, per-subgroup variance с bars |
| `:memory` | list all stored words в order they arrived |
| `:plot [file]` | save current-state PNG (3-panel: phase var trace + similarity bars + state heatmap) |
| `:test` | auto-run canonical phrase, validate 100% roundtrip |
| `:scenarios` | quick coherent/conflict/chaos comparison stats |
| `:forget` | reset session |
| `:help` / `:quit` | self-explanatory |

## Структура

6 файлов:

```
wave_overlay_mvp.py    Core: Oscillator / TimeOscillator / MultiChannelResonator /
                       ResonatorMemory / WaveGenerator / SensorAdapter Protocol +
                       TextAdapter (real sentence-transformer) / AudioAdapter /
                       HRVAdapter / VideoAdapter (stub) / UniversalEncoder
streaming_text.py      StreamingTextAdapter — per-word delivery с smooth
                       cosine-eased interpolation between word embeddings
demo.py                Interactive REPL — daily play / exploration
experiments.py         Controlled experiments — verify spec findings reproducibly
test_wave_overlay_mvp.py   62 pytest tests
README.md              Этот файл
```

### Когда что использовать

- **`demo.py`** — type text live, see what's stored, replay anytime, get vibe
- **`experiments.py`** — controlled scientific runs verifying spec claims:
  ```bash
  python experiments.py engraving       # 4-pattern same-integral test (engraving.png)
  python experiments.py learning        # 1500-tick Hebbian dynamics (learning.png)
  python experiments.py scenarios       # coherent/conflict/chaos plot (scenarios.png)
  ```

## Pipeline diagram

```
   ┌─────────────────────────────────────────────────────────┐
   │                  INPUT MODALITIES                        │
   │                                                          │
   │  StreamingTextAdapter  AudioAdapter      HRVAdapter     │
   │  word-by-word smooth   raw stats         scalar         │
   │       (8 ch)            (8 ch)            (8 ch)        │
   └────────┬─────────────────┬──────────────────┬───────────┘
            │                 │                  │
            ▼                 ▼                  ▼
   ┌─────────────────────────────────────────────────────────┐
   │             UniversalEncoder (concat, no sum)           │
   │  persist_decay=0.92 — каналы waves, не impulses         │
   └─────────────────────┬───────────────────────────────────┘
                         │ 24 channels
                         ▼
   ┌──────────────────────────────────────────────┐
   │  MultiChannelResonator                        │
   │  • 64 coupled oscillators (Kuramoto mean field)│
   │  • W_in random + Hebbian с decay («канавки»)  │
   │  • TimeOscillator running (3-period sync)     │
   │  • phase_variance() — modality dissonance     │
   └──────────────────────┬───────────────────────┘
                          │ state vector (64-dim)
                          ▼
   ┌──────────────────────────────────────────────┐
   │  ResonatorMemory                              │
   │  • recall (state)             — C1            │
   │  • recall_for_target          — C3            │
   │  • recall_by_time             — F             │
   │  • predict_state_at_time      — F             │
   │  • text_for_state             — D2/J6 stub    │
   │  • reverse_recall             — closed loop   │
   └──────────────────────┬───────────────────────┘
                          │
                          ▼
                     emissions / actions
```

## Production gaps

Что works в MVP vs production system:

| Adapter | MVP status | Production replacement |
|---|---|---|
| **TextAdapter** | ✅ real (sentence-transformer all-MiniLM-L6-v2 → orthonormal projection) | Same или larger; fine-tuning по domain |
| **AudioAdapter** | works на raw numpy array, simple statistics | librosa MFCC + spectral_centroid + prosody |
| **HRVAdapter** | works на scalar HRV в [0,1] | Real RMSSD / LF-HF от Polar BLE |
| **VideoAdapter** | pure stub kept для interface, не загружается demo | mediapipe (gaze) + frozen CLIP (scene) |
| **G7 homeostat** | not implemented | see spec Group G |
| **G8 exploration** | logic implemented но без consumers | sync_error feedback wiring needed |

## Тесты

```bash
python -m pytest test_wave_overlay_mvp.py -v
```

62 tests, ~15 seconds (sentence-transformer model load once at start).

Покрывают: Oscillator dynamics, TimeOscillator multi-period, all
SensorAdapter shapes/edges, UniversalEncoder persistence + reset,
MultiChannelResonator phases/coupling/Hebbian/exploration, ResonatorMemory
recall variants (cosine / time-based / target / inverse / chain walk),
WaveGenerator rollout snapshot/restore + spontaneous question + cooldown,
integration sessions.

## Findings (из реальных runs)

См. [`planning/wave-overlay-spec.md`](../../planning/wave-overlay-spec.md)
section «Prototype findings» — empirical detail после run'а. Каждое
finding reproducible через `experiments.py`:

| Finding | Reproduce via |
|---|---|
| Equal integral ≠ equal engraving (distribution matters) | `python experiments.py engraving` |
| Strong fast / weak durable trade-off | `python experiments.py learning` |
| Modality conflict detection | `python experiments.py scenarios` |
| Closed-loop text → wave → text 100% match | `python demo.py` → `:test` |

Architectural details:
- Default параметры spec'a NOT работали (Kuramoto coupling K below
  critical threshold, wide frequency band). Tuned values выводят sync.
- Block W_in structure (initial idea) replaced random + Hebbian emergence.
- Persistent encoder channels с decay — input как wave не impulse.
- Hebbian каждый tick + weight decay = «канавки» dynamics.
- Smooth cosine-eased interpolation в StreamingTextAdapter — true wave
  flow вместо step pulses.

## Не решает

- No proven advantage над simple statistics для modality conflict
  detection. Vector DB + LLM может outperform для retrieval.
- Architecture sound, но **practical Baddle integration не recommended**
  без specific failure mode existing detectors не closes.
- Phase variance — modality-level dissonance detector, не within-modality
  semantic detector.
