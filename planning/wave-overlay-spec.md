# Wave overlay — SUPERSEDED (2026-05-12 strip update)

> 🗺 **STATUS:** Этот spec был completion roadmap для v1 Resonator concept
> (~2200 lines). Большинство groups landed под v2 paradigm, obviated, или
> dropped в strip Phase 1-5 (commits 21598c2 → 7360678).
>
> См. [docs/target-architecture.md](../docs/target-architecture.md) для current
> architecture + `project_v2_layer1_landed_20260511` memory для kickoff snapshot.
>
> **Post-strip update:** Group A (Wave-mediated interaction) — mode_blender
> dropped Phase 1; state_prefix still surfaces substrate context в LLM. Group
> H (Visualization) — 4 tabs landed, single chat viewport delivers magic.

---

## Status by group (post-strip 2026-05-12)

| Group | Status under v2 | Notes |
|---|---|---|
| **A — Wave-mediated interaction** | ✅ Closed (different mechanism) | v2: `LLMGateway.chat` + state prefix + RAG из graph + Mode Blender (continuous) |
| **B — Multi-modal sensors** | ⏳ Partial (text + HRV landed) | EEG/video defer; audio sketched в v1, не ported |
| **C — Queryable wave хранилище** | ✅ Closed | v2: `ActionGraph` (cosine retrieval) + `PhaseMemory` (Hopfield-style content-addressable) |
| **D — Simplification** | ✅ Closed | Continuous SDE + posteriors → bias unified; 21 detectors → 1 Generic Dispatcher; 14 modes → continuous Mode Blender |
| **E — Portability / Interop** | ✅ Closed | v2: `Substrate.save/.load` single soul.json (atomic write) |
| **F — Time-domain** | ⏳ Partial | TimeWaves landed; TOD-posteriors не built (Mode Blender + state prefix покрывают similar) |
| **G — Generator (active production)** | ✅ Closed | v2: `Generator` class (predict_next via zero-noise Langevin + PE + intervention signals) |
| **H — Visualization layer** | ❌ Not built | v2 has no UI yet — separate post-v2 work |
| **I — Health metrics** | ❌ Not built | TBD после data accumulation (composite scores) |
| **J — Storage architecture** | ✅ Closed | Single soul.json (wishlist item 11) |
| **K — Shared interactions / Guest** | ⏳ Deferred | Single-user assumption preserved |
| **L — Universal sync engine** | ⏳ Deferred | Substrate уже domain-agnostic |

---

## What remains relevant (post-v2)

### Group B extensions
- Audio prosody adapter (sentence-transformer text encoder уже ported в v2)
- EEG / Muse / OpenBCI (hardware-gated)
- Video / Tobii eye-tracking (hardware-gated)

### Group H — UI rewrite (post-v2)
v2 substrate stable; UI separate undertaking. Visualizations:
- Single cone (chem axes + named_state)
- Capacity bars
- Wave thoughts panel (recent dispatcher events)
- Coherence trajectory chart

### Group I — Composite health scores
После daily-use data accumulated:
- Wave health observability (PLV per axis + settledness)
- Free-energy aggregate visualization
- Sync_error trend chart

---

## Implementation guidance (post-v2)

Для extensions из Group B/H/I:
1. Read [docs/target-architecture.md](../docs/target-architecture.md) (current blueprint)
2. Pattern existing v2 adapter (sentence-transformer text → embedding; Polar BLE)
3. Wire через `SensorStream` (Path B Bayesian) или direct phase channel (Path A)
4. Tests-first (см. v2 tests/ для patterns)

---

> **Git history note:** Original 2200-line spec preserved в git revisions
> до `2026-05-11`. Если нужен historical context для конкретного group —
> checkout earlier commit.
