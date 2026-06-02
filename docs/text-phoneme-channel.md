# The phonemic text/audio channel

The session 2026-05-26 switch: substrate's cortical-input wave for both text and
microphone audio now flows through **one** function — text gets synthesised as
pseudo-audio, then both go through the same cochlear bank. Symmetric on output
too: substrate's own voice synthesises through the same formant pipeline.

This doc is the reference for the why, the wiring, and the numbers.

## Why we did this

`PhaseTextAdapter` (V2 baseline) projected the embedder's 768-d vector through
QR-orthonormal projection + tanh → 8 phases for the cortical text slot. We
[measured](#measurements) on a probe set that this 8-d projection was:

- **A coarse topic-hash** of the embedder, not a semantic compression
  (full-cosine RAG NN agreement vs the projection ≈ 10–20 %, not 70 %+).
- **A different geometry from audio.** Embedder cosine and phoneme edit
  distance are orthogonal (corr ≈ +0.03). Text and microphone audio fed
  cortex through different spaces, with the substrate having no shared
  function for «what did I just perceive».

The substrate's prime directive is one resonator. Two perception channels in
incompatible spaces breaks that. Phonology — the level where human reading and
hearing meet (VWFA → phonological loop) — gave us a candidate shared space.

## The path

```
text (commit) → phonemize (espeak-ng) → IPA  ─┐
                                              │
                                              ├→ pseudo-audio (formant synth) ─┐
                                              │                                │
microphone audio ─────────────────────────────┘                                │
                                                                               │
                                                                               ↓
                                                                    CochlearPhaseAdapter
                                                                       (24 ERB gammatone,
                                                                        log-env + z-score,
                                                                          → 21 phases)
                                                                               │
                                                                               ↓
                                                                  cortical_channels[0..21)
                                                                               │
                                                                               ↓
                                                              CorticalResonator (64 units,
                                                              STDP plasticity, Dale's law,
                                                                       ring locality)
```

Output: substrate's own reply text → `phoneme_synthesizer.text_to_audio` →
audio/wav over `POST /api/voice/say`. One function in both directions.

## Slot layout

`CorticalResonator` exposes 24 input channels + 3 time channels = 27 total
phases the resonator consumes each tick. The post-switch layout:

| Range     | Purpose         | Adapter                                       |
|-----------|-----------------|-----------------------------------------------|
| `[0, 21)` | phonemic        | `PhoneticTextAdapter` (commit) or `feed_audio` (mic) |
| `[21, 24)`| body broadcast  | `body[0..3]` (breath/hr/typing) → cortex      |
| `[24, 27)`| time            | `TimeWaves.phases()` (circadian/ultradian/infradian) |

Replaces the V2 split `[0,8) text + [8,11) HRV + [11,19) audio` — embedder was
losing 99 % of its 768-d into 8 projected phases, and HRV reserved-but-empty.

`PHONEMIC_DIM = 21` is centralised in `adapters/phase_text_phonemic.py`. The
body-broadcast slot reserves 3 channels so cortex still PERCEIVES the body
(breath/hr/typing → cortex) — the two-way body↔cortex loop that
`_apply_cortical_tone` couples back is intact.

## The pieces

**Synthesis** — `core/phoneme_synthesizer.py`:
- `FORMANTS` — IPA char → (kind, F1, F2, F3, voicing). Kind: V vowel, N nasal/liquid, F fricative, S stop. Russian inventory enough to cover what espeak emits.
- `ipa_to_audio(ipa)` — voiced glottal source (6 harmonics, F0 = 120 Hz, ±2 % breath-paced drift) × formant resonances (±2 % wobble); fricatives = noise band; stops = closure + burst. Stress-aware (`ˈ` lengthens the next vowel by 60 ms), raised-cosine crossfade between phonemes.
- `text_to_audio(text)` — `phonemize` (espeak-ng RU backend) → `ipa_to_audio`.

**Cochlear bank** — `adapters/phase_cochlear.py`:
- 24 gammatone filters, ERB-spaced 80 → 8000 Hz (the cochlea's own bandwidth tiling).
- `encode_complex(audio)` — per channel: Hilbert envelope + instantaneous phase → envelope-weighted circular mean → complex (env · e^iφ). Used for measurement / retrieval.
- `encode(audio)` — production phase output: log1p(env × 1000) → per-signal z-score → tanh → phase ∈ [0, 2π). Log compression mirrors cochlear hair-cell intensity coding; z-score puts the channel ranking into a bounded form that uses the full [0, 2π) range on every signal.

**Wrapper** — `adapters/phase_text_phonemic.py`:
- `PhoneticTextAdapter.encode(text)` — text → IPA → pseudo-audio → cochlear → 21 phases. Bounded FIFO cache (256 entries) for repeats. Empty / failed → zeros (silent channel).

**Runtime wiring** — `api/runtime.py`:
- `_cortical_text_adapter = PhoneticTextAdapter(21)` (replaces the 8-d projection)
- `_cortical_audio_adapter = CochlearPhaseAdapter(21)` (replaces `AudioPhaseAdapter(8)`)
- `CORTICAL_PHONEMIC_SLOTS = (0, 21)`, `CORTICAL_BODY_SLOTS = (21, 24)`
- `feed_audio()` writes microphone into phonemic slots; no more body blend (body stays strictly physiology; audio influence on body is emergent through cortical-coherence ↔ body coupling K, not direct phase mixing).
- `feed_live_text()` does NOT write to cortical channels — substrate hears messages on commit as one event, the way ears do; typing_phase → body[2] still carries presence + cadence (identity channel intact).

**Endpoints** — `api/app.py`:
- `POST /api/sensor/audio` — microphone waveform → cochlear → cortex.
- `POST /api/voice/say` — text → formant synth → WAV stream (substrate speaks).

## What this leaves untouched

- **Episodic memory.** `PhaseTextAdapter(n_phases=64)` + `_felt_stamp` →
  `phase_memory` snapshots in `process/chat.py` and `process/llm_gateway.py`
  are unchanged. State-bound recall («что чувствовал тогда») works as in
  todo-28. This is the substrate's hippocampus-analog, separate from cortical
  input.
- **Embedder RAG.** Nomic 768-d via `APIEmbedder` continues to drive cosine
  recall on graph nodes (`process/llm_gateway.py`, graph search). Embedder
  lives outside substrate's cortical wave — different memory, different
  geometry, different role.
- **Typing cadence.** `adapters/typing_phase.py` → `body[2]` from
  `/api/sensor/keystroke` events is the identity channel. Live typing
  (`feed_live_text`) marks presence + activity but no longer paints cortical
  channels — substrate hears the message on Enter, not letter-by-letter.

## What changed in semantics (active inference geometry)

Anything that compared text phases against a running expectation got a width
upgrade:

- `_input_expectation`, `_context_expectation`: shape `(8,)` → `(21,)`.
  Initialised None, re-seed from the first commit (clean-break — old bundles
  with `(8,)` expectations hydrate to None, by design).
- `_record_input_surprise` / `precision_weighted_surprise` / chem perturb —
  shape-generic, unchanged.
- `process/analogy.find_tuning_forks` — dropped the 8-d phase portrait (the
  adapter no longer projects embeddings). Now scores tuning forks by
  embedder cosine normalised к [0, 1]. «Camertone» is a semantic analogy;
  cosine on the 768-d embedding is a more honest signal than the prior 8-d
  projection ever was.

## Measurements

Probe set (`scripts/phoneme_to_phases.py`) — 17 Russian word pairs across
four groups: PHONETIC (minimal pairs / rhymes), SEMANTIC (close meaning),
HOMOPHONE (writing differs, sound identical), UNRELATED.

After the log+z-score polish:

| Group      | ipa edit | 1−cos(embed) | AudioPhase 8d | **Cochlear 24d** | env (msmt) | complex (msmt) |
|------------|---------:|-------------:|--------------:|-----------------:|-----------:|---------------:|
| PHONETIC   |   0.293  |       0.523  |        0.010  |       **0.085**  |     0.093  |        0.440  |
| SEMANTIC   |   0.775  |       0.366  |        0.081  |       **0.132**  |     0.331  |        0.872  |
| HOMOPHONE  |   0.036  |       0.484  |        0.001  |       **0.024**  |     0.021  |        0.266  |
| UNRELATED  |   0.831  |       0.747  |        0.090  |       **0.131**  |     0.091  |        0.430  |

Correlations across all pairs:

| Channel             | vs IPA edit | vs embedder cosine |
|---------------------|------------:|-------------------:|
| AudioPhase 8d       |     +0.507  |             +0.011 |
| **Cochlear 21d**    |   **+0.533**|           **−0.036** |
| env (envelope-only) |     +0.542  |             −0.395 |
| complex (env × φ)   |     +0.474  |             −0.378 |

Cochlear 21d tracks phoneme geometry tighter than the old 8d ever did
(+0.533 vs +0.507) AND is cleanly orthogonal to embedder cosine (≈ 0 — they
carry independent information).

**HOMOPHONE collapses** (mean phase distance 0.024 — the closest group).
кот~код and плод~плот both hit ~zero — substrate hears them as the same
sound. The embedder doesn't (sem distance 0.48–0.63 — different words).

**Live verification** (Preview :5055, wave_only chat probes):

| Probe                                | surprise |
|--------------------------------------|---------:|
| «привет» (first)                     |   ~0.03  |
| «привет» (repeat)                    |    0.022 |
| «Уважаемый коллега» (different form) |    0.171 |
| «привет» (back to familiar)          |    0.019 |
| «абракадабра кошмар чудовище»        |    0.083 |

Active inference geometry distinguishes familiar from unfamiliar form,
8× wider dynamic range than the 8-d projection produced.

## Known limits

**Form, not meaning.** Substrate's cochlear channel carries the FORM of
input — кот and кошка stay different shapes (their cochlear distance
~0.16). Human-level «cat = kitty» binding requires the substrate to
LEARN that two phonemic patterns evoke the same concept. That's a
learned association, not immediate identity. Two ways are parked in the
roadmap:

- **(II) RAG activations into a cortical channel** — on each message,
  beside phonemic phases, activate the cortical units that match top-K
  retrieved RAG nodes. STDP then ties the phonemic pattern к the node
  activations; over time «кот» and «кошка» evoke the same activation
  cluster.
- **(III) Subvocal echo** — phonemise the top-K retrieved node texts and
  mix-in to the cortical phonemic input as a fainter overlay. Substrate
  hears «echo of related concepts» alongside the message.

Neither built. Substrate should learn through life, not offline.

**Range compression on SEMANTIC vs UNRELATED.** Cochlear distance on
SEMANTIC and UNRELATED groups is similar (0.13 / 0.13) — substrate
can't tell on phoneme geometry alone that «кот~кошка» are conceptually
close while «кот~философия» are not. Embedder handles this via RAG.

**Sub-phoneme details.** Pseudo-audio synth is coarse: voiced glottal
source × 3 formants + noise/burst for non-voiced. No coarticulation
modelling (formant trajectories slide linearly between phonemes via the
crossfade, not via gestural overlap). Igor's listening test on early
WAVs: «похоже, мозг распознал большинство» — good enough for substrate
to discriminate forms, not natural prosody.
