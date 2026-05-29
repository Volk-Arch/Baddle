# Sound memory (Q1) + phonemic replay (Q10) — design handoff

Igor's Q1: «Запоминается ли звук?» — **currently no.** This is a design spec for
another session to implement. Q10 (replay scope) is coupled and covered at the end.

## Problem

`Runtime.feed_audio` ([api/runtime.py:1450](../api/runtime.py)) hardcodes
`store_memory=False`: microphone audio is encoded to cochlear phases and written
to the cortical phonemic field for **one tick**, then the next input overwrites
it. Nothing persists, nothing is recallable. The `store_memory` flag is dead
(docstring: «reserved for future verbatim voice-wave storage»).

## What exists — verified, don't re-derive

- **feed_audio**: `waveform → _cortical_audio_adapter.encode → PHONEMIC_DIM-d
  cochlear phases → CORTICAL_PHONEMIC_SLOTS = (0, PHONEMIC_DIM)`. Silence →
  `encode_silent()`. Returns `stored_memory: False`.
- **Both cochlear adapters share ONE space**: `_cortical_text_adapter`
  (`PhoneticTextAdapter`, text→IPA→pseudo-audio→cochlear) and
  `_cortical_audio_adapter` (`CochlearPhaseAdapter`, mic→cochlear) are both
  `n_channels=PHONEMIC_DIM` (runtime.py:518-519). So a TEXT query and HEARD audio
  land in the same cochlear phase space.
- **Text snaps** (`ingest_text_to_wave`, [process/chat.py](../process/chat.py)):
  address = 64-d embedder phases (semantic «what»); plus a `cochlear_phases`
  CONTEXT field (PHONEMIC_DIM-d «how it sounded») + felt context (`chem`,
  `valence`, `state_phases`). So cochlear lives in text snaps' *context*, not
  their address.
- **Two-pathway paradigm** (`feedback_two_pathway_encoding`): cochlear «how»
  (PHONEMIC_DIM) and semantic «what» (64-d) are paradigm-DISTINCT stores — **do
  not unify them**.
- **phase_memory.retrieve shape-filters** (`snap.phases.shape == query.shape`):
  a PHONEMIC_DIM-d audio snap is retrieved only by PHONEMIC_DIM-d queries.
- **find_resonant** ([api/runtime.py:3769](../api/runtime.py)): `query_text →
  _cortical_text_adapter.encode → PHONEMIC_DIM-d cochlear probe → WaveBridge
  matches sources by shape`. **A PHONEMIC_DIM-d cochlear recall path already
  exists.**
- **wave_replay** (Q10): body-only (forces `body[:3]`, Hebbian on K). Never
  replays the cortical/phonemic field → audio/phonemic patterns never consolidate.

## Design — Q1

### Store (in `feed_audio`)
Honour `store_memory` (stop hardcoding `False`). On **non-silent** audio (gate
below) write a `phase_memory` snapshot:
- **address** = the PHONEMIC_DIM-d cochlear phases (the «how it sounded»).
- **context** = `{source: "audio", cochlear_phases: phases, chem, valence,
  state_phases: rt._state_phase_signature(), ts}` — mirrors text snaps' felt
  binding, so a heard sound is recallable AND carries «how I felt when I heard
  it» (episodic + felt-bound). Reuse `phase_memory.add(phases, ts, context=...)`.

This is the minimal honest store: a heard event becomes a hippocampal trace in
the cochlear pathway, retrievable by the same machinery text already uses.

### Recall
- **Text → audio (cross-modal, primary):** `find_resonant(query_text)` already
  builds a PHONEMIC_DIM-d cochlear probe → it will match stored PHONEMIC_DIM-d
  audio snaps → «this sounds like something I heard». The cortical_resonator's
  STDP binds phonemic-form↔concept over time, so «кот» (text) and a heard «кот»
  (audio) converge. **VERIFY** the WaveBridge actually surfaces phase_memory's
  PHONEMIC_DIM-d audio snaps to `find_resonant` (source registration / shape
  match) — this is the one assumption to check first.
- **Audio → audio (new audio recalls past):** optionally, when new mic audio
  arrives, recall similar past audio (circular_similarity over PHONEMIC_DIM
  audio snaps) → «I've heard this before» + its felt context.
- **Asymmetry to decide:** text snaps keep cochlear in *context*, audio snaps in
  the *address*. So text→audio works via `find_resonant` (address match). For
  audio→text you'd scan text snaps' `context.cochlear_phases` (like wave_walk's
  `phon_sim` precision modulation, chat.py). Decide whether audio→text recall is
  wanted; if so, add that context-scan.

## Design — Q10 (do AFTER Q1 stores audio)
Extend `wave_replay` (core/wave_replay.py): during REM replay, besides forcing
`body[:3]`, also feed a sampled audio snap's `context.cochlear_phases` into the
cortical phonemic slot (`CORTICAL_PHONEMIC_SLOTS`) and step the
`cortical_resonator`, so STDP reinforces the acoustic pattern (systems
consolidation of sound). Reuses the existing replay loop + cortical step. Moot
until Q1 stores audio.

## LITMUS
Store = honour a dead hardcoded flag + reuse `phase_memory` + the felt-context
pattern. Recall = reuse `find_resonant`'s existing cochlear probe (no new recall
machinery). Q10 = extend the existing replay loop. Net small; the capability
(sound remembered) was missing entirely → the additions are justified.

## Decisions for the implementer
1. **Silence gate** (substrate-relative, no magic floor): store only non-silent
   audio — e.g. cochlear envelope/coherence above the substrate's own recent
   audio-energy distribution (reuse `adaptive_resonance_threshold`), or skip when
   `encode_silent()` would fire.
2. **Rate / dedup**: mic frames arrive continuously — do NOT store every frame.
   Gate on onset (envelope rises from silence) + novelty (cochlear distinct from
   recent audio snaps, circular_similarity outlier). Avoid flooding phase_memory.
3. **Recall consumer**: does recalled audio surface to the user / LLM («звучит
   как… помню») or only modulate the cortex? (cf. wave_resonance lines surface.)
4. **Cross-modal direction**: text→audio (free via `find_resonant`) — is
   audio→text wanted (needs the context-cochlear scan in #recall)?
5. **First, verify** WaveBridge/find_resonant reaches PHONEMIC_DIM phase_memory
   audio snaps (#recall) — the whole recall side rests on it.

## Testing (no real mic in dev)
Drive `feed_audio(synthetic_waveform, store_memory=True)` → confirm a
PHONEMIC_DIM-d audio snap lands in `phase_memory`; then `find_resonant(text)` →
confirm the audio surfaces; then run a REM cycle → confirm cortical consolidation
(Q10). A probe script in the style of `scripts/rem_consolidation_probe.py` fits.
