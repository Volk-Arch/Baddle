# Encoders pipeline — text → substrate

> Russian translation: [encoders-pipeline.ru.md](encoders-pipeline.ru.md).

Two distinct text encoders with different jobs. Do not conflate them: one is the
substrate's own *form* sense (char), one is the *meaning* embedder (semantic).

## 1. char_encoder — form / wave domain (`core/char_encoder.py`)

- **What**: online char-level co-occurrence + SVD basis. Self-grown, no external
  NN. Starts blank; sharpens as it absorbs the user's text.
- **Grows**: `absorb(text)` on every committed user message + baddle response
  (`api/runtime.py`). Read calls (`embed`) do not grow it.
- **Outputs**: `embed(text)` (`output_dim`, default 32) · `phase_sequence(text)`.
- **Roles** (always on, independent of which semantic backend is chosen):
  - live continuous input → cortical text slot `[0,8)` (`feed_live_text`,
    transient, no phase_memory).
  - optionally the semantic backend itself, if selected (see below).
- **Character**: encodes form / rhythm / spelling, **not meaning**. Topic-blind
  (measured same-topic vs other-topic separation ≈ 0.03 cold, ≈ 0.04 warmed at
  ~1k chars). Synonyms across different roots never align. A future *word-level*
  co-occurrence encoder is the only path to self-grown semantics.

## 2. text_encoder — the semantic embedder (pluggable) (`adapters/text.py`)

The slot the substrate uses for semantic recall. One of three interchangeable
backends, same `encode` / `encode_batch` / `to_graph_node` / `model_name` surface:

- **APIEmbedder** — OpenAI-compatible `/v1/embeddings` (LM Studio etc.), the
  user's OWN model (e.g. `text-embedding-nomic-embed-text-v2-moe`, 768-d). No
  local download; works where the sentence-transformer never loads. Measured
  separation ≈ 0.34 — real topical recall. Graceful: a failed request → a zero
  vector (treated as no-match) rather than a crash.
- **TextEncoder** — sentence-transformer (local frozen weights, MiniLM default).
  Needs an HF model download; the original path. Kept for offline / test
  determinism.
- **CharTextEncoder** — `char_encoder` behind the semantic surface
  (self-contained, no external NN; form not meaning — the drop-ST experiment).

### Influence — what the semantic backend choice shapes

- graph node embeddings → cosine `retrieve_similar` → "Related memory:" block in
  the LLM prompt (`process/llm_gateway.py` rag_context).
- 8-d wave phase signatures via `PhaseTextAdapter` → `phase_memory` resonance →
  the "что отозвалось" recall surfaced in the UI **and** fed to the LLM
  (`_wave_resonance_lines`), plus autonomous `wave_search` / `search_memory`.
- the analogy tuning-fork engine (`process/analogy.py`).

**Same-basis rule**: query and stored phases must lie on one projection basis.
Switching the backend on a non-empty store mixes bases — `cosine_similarity`
guards mismatched dims (→ 0), so a clean switch is cold / fresh data.

## Selection

- **Boot**: `BADDLE_TEXT_ENCODER` = `st` (default) | `api` | `char`.
  `api` reads `BADDLE_EMBED_MODEL` on the same server as chat (`BADDLE_LLM_URL`
  / `BADDLE_LLM_API_KEY`). Default stays `st` so tests run offline + deterministic.
- **Live**: `POST /api/config` `embedding_model` =
  - `"char (self-grown)"` → CharTextEncoder
  - an ST preset name → TextEncoder
  - anything else (a live model id) → APIEmbedder on the chat gateway's server
  - `GET /api/config` reports `embedding_model` + `embedding_backend`
    (`char` | `api` | `st`).
- The embedding selector lists `char (self-grown)` + ST presets + live
  `/v1/models` filtered to ids containing `embed`.

## Why two encoders

char is the substrate's own, self-grown sense of language — its home is the wave
/ cortical domain (live input, resonance texture), where form/rhythm is exactly
what you want. The semantic embedder is an external meaning model for topical
recall, where char-level granularity is not enough. Keep both, each in its job.

## «Wave memory for text» — what's native, what's perceived (seam, named 2026-05-25)

The embedder is a **perception organ**, not the memory. It transduces text → meaning-phases,
exactly as the audio / HRV / char adapters transduce their signals into the substrate's phase
space. The MEMORY itself — `core/phase_memory.PhaseMemory` — is the substrate's OWN resonant
store: superposition-on-add reinforces ONE attractor (repeats don't multiply entries),
weight-eviction = forgetting, `circular_similarity` recall = resonance. Those dynamics are
native and run identically on body / timewave / audio / HRV phases, which ARE substrate-grown.

So «wave memory for text» is honest as a MECHANISM (a real Hopfield resonant store) — only the
text's SEMANTIC discrimination is imported from the embedder organ (char-level self-grown
semantics was measured topic-blind, ≈0.03; a word-level encoder is the only path to native
text-meaning, and it's unbuilt). **Name it precisely:** not «the substrate's own memory of
MEANING», but «the substrate's resonant memory, *addressed by* perceived meaning». The wave is
ours; the meaning of text is perceived — like sound or a heartbeat.

**Measured (2026-05-25) — the wave channel adds nothing over cosine FOR TEXT.** On an ingested
corpus, `_wave_resonance_lines` (circular_similarity on the 8-d phase projection) and
`graph.retrieve_similar` (cosine on the full embedding) returned the SAME top result on 4/4
queries — but that was COARSE (4 far-apart topics, trivially separable even in 8-d). Both run in
chat and both feed the LLM, so a grounded answer can't be credited to «resonance» over RAG.

**But 8-d is NOT a faithful 768→8 compression (measured at scale).** On a real 260-sentence corpus,
nearest-neighbour agreement between 8-d-phase circular_similarity and full-dim cosine is only
~20% at N=10 → ~10% at N≥100 (random baseline 1/(N−1): ~1% at N=100). So 8-d phase keeps a COARSE
topic signal (≈10× above chance) but loses the embedder's FINE structure (magnitude dropped + a
random 384/768→8 projection — Johnson-Lindenstrauss only preserves ~tens of points at 8-d). It's a
cheap coarse topical hash, not a victory; the full-dim cosine RAG does the real text retrieval.

**Conversely (measured 2026-05-25) — on NON-text phases the wave path does what cosine CANNOT:**
(1) those snapshots carry NO embedding → cosine is structurally N/A; phase_memory is the only
recall. (2) `circular_similarity` recalls by RHYTHM on pure phases (query noisy «calm@morning» →
calm@morning 0.998 · aroused@morning 0.39 · calm@evening 0.02 — no embedder anywhere). (3)
`phase_proximity` captures TIME: A vs A+π (opposite moment) → circular_similarity =+1.0 («identical»,
FOOLED) but phase_proximity =−1.0 («opposite», CORRECT) — a temporal/phase structure semantics has
no analog for. **Verdict: for TEXT the 8-d wave is a COARSE topic-hash of the embedder's meaning
(≈cosine only when topics are few/far; ~10–20% NN fidelity at scale) — the full-dim cosine RAG does
the real text retrieval. For body/timewave/audio the wave path is genuinely native (rhythm + time,
no cosine analog).** The wave organism is real where it's native; for text it's a lossy echo of the
embedder's meaning, honestly named.

---

## Phonemic cortical channel — text + audio through one cochlear path

_Session 2026-05-26: the substrate's cortical-input wave for both text and microphone
audio flows through ONE function — text is synthesised as pseudo-audio, then both pass
the same cochlear bank; the substrate's own voice synthesises through the same formant
pipeline. This is the reference for the why, the wiring, and the numbers. (Merged from
the former `text-phoneme-channel.md`.)_

### Why we did this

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

### The path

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

### Slot layout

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

### The pieces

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

### What this leaves untouched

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

### What changed in semantics (active inference geometry)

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

### Measurements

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

### Known limits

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
