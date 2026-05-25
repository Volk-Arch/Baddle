# Encoders pipeline — text → substrate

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
queries — only the less-relevant mid-ranks reorder (8-d projection noise). Both run in chat and
both feed the LLM, so a grounded answer can't be credited to «resonance» over RAG: for text it's
one semantic signal in two clothes. The wave path earns its keep on NON-text phases
(body/timewave/audio — substrate-native, not embedder-projected) + the Hopfield store dynamics.
