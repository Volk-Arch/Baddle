# Wave overlay — SUPERSEDED (2026-05-13 update)

> 🗺 **STATUS:** V1-era completion roadmap для Resonator concept (~2200
> lines original). Mostly landed под V2 paradigm или dropped в strip
> Phase 1-5 (2026-05-12 commits 21598c2 → 7360678). Companion gap-closure
> 2026-05-13 (commits fbf904b → 3aff8a4) finishes spec coverage.
>
> См. [docs/wave-paradigm.md](../docs/wave-paradigm.md) +
> [docs/resonance-model.md](../docs/resonance-model.md) для current
> architecture spec, [roadmap.md](roadmap.md) для active candidates.

---

## What's open (post-V2 + post-companion)

### Group B — Multi-modal sensors (partial)
- **Polar BLE** (F in roadmap, ~3-4ч) — Web Bluetooth API page → HRV phase
  injection real-time.
- **Video / webcam** (G в roadmap, ~6-8ч) — cortical slot [19, 24)
  reserved, currently empty.
- **EEG / Muse / OpenBCI** — hardware-gated, defer.
- **Tobii eye-tracking** — hardware-gated, defer.

### Group H — UI integration
Surface V2 + companion features в UI. Список в [roadmap.md § UI
integration of new metrics](roadmap.md). ~6-10ч.

### Group I — Composite health scores (defer)
После daily-use data accumulated:
- Wave health observability (PLV per axis + settledness)
- Free-energy aggregate visualization
- Sync_error trend chart (basic version landed под Metrics tab)

---

## Closed groups (для record)

| Group | V2 equivalent |
|---|---|
| A — Wave-mediated interaction | `LLMGateway.chat` + state prefix + RAG из graph |
| C — Queryable wave хранилище | `ActionGraph` + `PhaseMemory` (Hopfield, circular_similarity) |
| D — Simplification | Continuous SDE + posteriors→bias, 21 detectors→Dispatcher, 14 modes→continuous Mode Blender (then stripped) |
| E — Portability / Interop | `Substrate.save/load` single soul.json (now bundle с graph + loop) |
| F — Time-domain | TimeWaves (circadian/ultradian/infradian) landed |
| G — Generator | `Generator` class (predict_next, PE history, intervention signals) |
| J — Storage | Single `data/baddle.json` bundle с auto-save (commit `44adce1`) |

### Deferred
- **K — Shared / Guest** — single-user assumption preserved
- **L — Universal sync engine** — substrate already domain-agnostic

---

> **Git history:** original 2200-line spec preserved в revisions до
> `2026-05-11`. Checkout earlier commit if historical context needed
> для конкретного group.
