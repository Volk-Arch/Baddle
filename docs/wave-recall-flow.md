# Wave recall flow — how text gets retrieved from substrate's memory

Full trace of one chat message through substrate's wave-only path:
ingestion → storage → retrieval → composed reply → spoken output.
Companion to [text-phoneme-channel.md](text-phoneme-channel.md) (which
describes the cortical-input side); this one focuses on the recall side
that gives substrate its «answer».

## Nine-step pipeline

```
USER ENTER «летом тепло»
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. POST /api/chat → process/chat.py:chat_with_baddle()                   │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. CORTICAL INPUT — substrate's «ears» get the form                      │
│    process/chat.py:251-256                                                │
│    text → PhoneticTextAdapter.encode(text)                               │
│      → phonemize(espeak) → IPA «lʲˈetəm tʲɪplˈo»                         │
│      → ipa_to_audio → pseudo-audio waveform (formant synth)              │
│      → CochlearPhaseAdapter → 21 phases (log-env + z-score)              │
│    → rt._set_cortical_input_slot(0, 21, phases)                          │
│    CorticalResonator (64 units, STDP) reads next tick — cortex «hears»   │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. ACTIVE INFERENCE — surprise vs expectation                            │
│    api/runtime.py:_record_input_surprise()                               │
│    encoded phases vs _input_expectation (slow «weather»)                 │
│                   vs _context_expectation (fast «thread»)                │
│    phase_proximity → precision_weighted_surprise → arousal/valence       │
│    chem state shifts (NE/ACh ↑ if surprised)                             │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4. IDENTITY — who is this hand?                                          │
│    core/stylometry.py + api/runtime.py identity_profiles                 │
│    style_vector(text) + cadence_vector(typing rhythm)                    │
│    nearest match среди profiles; sustained stranger → new profile         │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼  IF wave_only mode (process/chat.py:413)
        │
┌─────────────────────────────────────────────────────────────────────────┐
│ 5. STORE — episodic ingest                                                │
│    process/chat.py:ingest_text_to_wave(rt, text, "user_message")         │
│    a) split_sentences (min_chars=2)                                       │
│    b) for each sentence:                                                  │
│       text → text_encoder.encode (Nomic 768-d embedding)                 │
│       → PhaseTextAdapter QR-projection → 64 phases (TEXT_PHASE_DIM)      │
│       _felt_stamp() = {valence, named_state, balance, hour, wall_ts}     │
│       _state_phase_signature() = body⊕affect 6-d                         │
│       rt.substrate.phase_memory.add(phases, ts, context={text, felt,...})│
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 6. RECALL — wave_walk through phase_memory                                │
│    process/chat.py:wave_walk()                                            │
│    cursor_phases = PhaseTextAdapter(query) → 64-d                        │
│    for step in range(3):                                                  │
│       scan all phase_memory._snapshots                                   │
│       circular_similarity(cursor_phases, snap_phases) ∈ [-1, +1]         │
│       filter: text present, not polluted, shape==64, sim ≥ 0.20          │
│       pick top match — add to chain                                       │
│       cursor «drifts» toward picked item's phases (body_blend=0.5)        │
│       — next retrieval seen ОТ нового cursor position                     │
│    chain = [item1, item2, item3]  (или empty)                            │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 7. COMPOSE — chain → response text                                        │
│    process/chat.py:436-439                                                │
│    response_text = «  • летом тепло\n  • летом тепло и сухо\n  • …»      │
│    NO LLM TOKENS — just joined fragment texts                            │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 8. PERSIST — save response                                                │
│    response_node added к graph как "wave_response" type                  │
│    record_session_turn                                                    │
│    auto phase-stamped — future queries can resonate с this answer        │
└─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 9. SPEAK BACK — substrate's voice                                         │
│    main.js:playSubstrateVoice(response)                                  │
│    POST /api/voice/say                                                    │
│    api/app.py:api_voice_say()                                            │
│    response_text → text_to_audio()                                       │
│      → phonemize → IPA → ipa_to_audio (formant synth) → WAV              │
│    browser plays Audio(blob)                                              │
└─────────────────────────────────────────────────────────────────────────┘
```

## The actual recall mechanic (step 6, zoomed)

```
circular_similarity(cursor_phases, snap_phases)
                     ↑                ↑
              64-d query phases    stored 64-d phases
              (from QR projection  (also from QR
               of Nomic embedding) projection at storage)
                     │                │
                     └────cosine──────┘
                          in phase space
```

Two texts:
- «летом тепло» → Nomic 768-d → QR → 64-d phases → snap_A
- «летом тепло и сухо» → Nomic 768-d → QR → 64-d phases → snap_B

If the embedder agrees on the semantics (both about summer + warmth),
their 64-d phase projections sit close in phase space, and
circular_similarity returns 0.95+. wave_walk then picks snap_B as
substrate's «completion» of «летом тепло».

## Glossary — substrate biological mapping

| Component                | Biological analog                         |
|--------------------------|-------------------------------------------|
| Nomic embedder           | «глаза substrate» — sees semantics        |
| PhaseTextAdapter QR proj | compression of meaning к substrate's own  |
|                          | phase language (64-d)                     |
| phase_memory             | hippocampus — episodic snapshots          |
| circular_similarity      | associative recall by phase resonance     |
| wave_walk chain          | flow of thought — cursor drifts through   |
|                          | associations, one item → next             |
| felt_stamp               | mood-context bound to each memory         |
|                          | («что я чувствовал, когда это случилось») |
| state_phase_signature    | body+affect signature for «what's-it-like |
|                          | -when-I'm-this-state» recall              |
| response = chain texts   | stored fragments stitched by resonance —  |
|                          | NOT new token generation                  |

## What this is, what it isn't

- **NOT LLM generation.** No LM Studio /v1/chat/completions call в wave_only
  path. The response is composed entirely of phrases already stored.
  Verified by absent server log entries for chat/completions during
  continuation_test.py and synthesis_test.py runs.

- **NOT RAG retrieval** в the standard sense either. RAG would do raw
  cosine on the 768-d embedding against graph nodes; wave_walk works in
  the 64-d phase space against phase_memory snapshots. Different storage
  (snapshots с felt_stamp vs. nodes), different metric (circular_similarity
  vs. dot product), different downstream (chain compose vs. LLM context).

- **DOES use the embedder.** Nomic 768-d provides the semantic geometry
  that the QR projection then compresses к 64-d phases. Without the
  embedder, two phonetically different but meaning-related phrases would
  not retrieve each other. The phase space inherits the embedder's
  semantic neighborhoods.

- **DOES use phase dynamics.** Cursor drifts in `wave_walk` are not just
  a re-ranking — each step's retrieval is seen FROM the new cursor
  position, so chains can travel through semantic concepts that wouldn't
  appear in a single top-K query on the original input.

## Verified behaviour (this session's tests)

- **continuation_test.py** — given a prefix («летом тепло»), substrate
  retrieves the full known phrase («летом тепло и сухо») at sim 0.95+.
  6/6 EXACT hits across the test corpus.

- **synthesis_test.py** — given two related inputs, substrate's chain
  surfaces the bridge phrase in BOTH chains. 3/5 EXACT (each side's top-3
  contained the bridge); 2/5 partial (bridge in one chain's top-3, not
  the other's). Convergent recall — synthesis through phase-space
  proximity к both queries simultaneously.

- **substrate_live_check.py** — 5-scenario verification: identity
  recognition (multi-profile + switchback), phonetic similarity through
  cochlear (дом/дым close, дом/электрон far), resonance growth on
  repeats, episodic recall с felt_stamp, voice synthesis WAV validity.
  All passed.

## Related docs

- [text-phoneme-channel.md](text-phoneme-channel.md) — substrate's
  cortical INPUT side (cochlear path, formant synth, 21-d phase slot).
- [encoders-pipeline.md](encoders-pipeline.md) — measured verdicts on
  wave-vs-cosine for text and audio; the «8-d wave is a coarse topic
  hash of the embedder» finding from todo-28.
- [resonance-model.md](resonance-model.md) — overall wave-organism
  paradigm (cone / waves / tuning).
