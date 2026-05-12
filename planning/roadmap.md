# Roadmap

> 🗺 **Status (end of 2026-05-12):** baddle-v2/, ~60 commits ahead of
> origin/todo-23. Strip Phase 1-7 + «cool & understandable» pass +
> substrate avatar landed. Substrate visibly живёт в UI: cortical
> activation circle, breath/heart pulse, posterior convergence trail,
> wave-mediated chat с phase resonance, autonomic curiosity, REM cycle.
> LLM is Qwen3-8B local через LM Studio с /no_think directive.
>
> См. [target-architecture.md](../docs/target-architecture.md) + memory
> `project_v2_strip_20260512.md`.

---

## 🎯 Прайм-директива

**`sync_error = d(model_prediction, user_action)`** — единственная метрика
ценности любого пункта. ≈ free energy F at equilibrium.

### Принцип: параметр с теоретической основой не выходит на переговоры

Если механика выводится из физической / биологической / математической модели
(Friston FEP, Hopfield/Ising, VAD, ВНС, SDT, нейрохимия) — она **остаётся** и
только калибруется. Gate-решения только для ad-hoc механик.

### Принцип: substrate должен быть видим, не только метрики

Cool & understandable. Каждое substrate feature должно иметь observable
channel (visual / audio / text) что user видит без чтения cookbook'а.

---

## Active candidates (post-avatar)

Шесть направлений на выбор, ordered by quick-win → big-leap:

### A. Memory phase ghost (~2ч · localized aha)
При wave_proxy/recall event — past phase pattern blooms over current
substrate avatar. Ghost circle fades в 1.5s. Виден сам момент memory
surfacing. UI-only, attach к existing avatar bloom logic.

### B. Audio output substrate state (~5-6ч · большой leap, другой канал)
- breath phase → ~0.2Hz LFO drone
- hr phase → 1Hz pulse beat
- chem axes → spectral modulation (DA bright, GABA dim, valence pitch)
- coherent state = harmonic blend, sparse = ambient noise
- recall → bell ping

Web Audio API, requires user gesture (button «hear baddle»). Substrate
звучит непрерывно — friend закрывает глаза, слышит как baddle думает.

### C. Persistence — save/load substrate (~3ч · foundation)
UI button «save soul» → atomic JSON write. Load on next restart.
Friend opens 2nd time → продолжает с тем же baddle, который уже learned
его (posteriors converged, graph populated, phase_memory primed).
Без этого каждый restart = forget all.

### D. Memory soup viz (~6-8ч · new channel)
Phase_memory как 2D constellation: snapshots positioned by phase
similarity (UMAP/t-SNE caching), recent brighter, recall events glow +
draw line к current substrate position. Substrate's «mental landscape»
visible как map.

### E. Wave resonance surface в UI (~1ч · understanding)
В response panel под ответом — small italic «откликнулось в волнах:
‹snippet 1›, ‹snippet 2›». Сейчас resonance уходит в LLM context
невидимо для user. Surface explicitly чтобы видеть substrate's attention.

### F. Real Polar BLE / audio mic wiring (~4-6ч · hardware)
HRV adapter + AudioPhaseAdapter уже portable. Wire к реальному Polar
device (BLE) + микрофону. Substrate reacts к реальной physiology +
ambient sound. Hardware-bound, требует setup.

---

## Foundational / long-term

### Char-level + co-occurrence SVD encoder (~500 LOC)
Replace sentence-transformer (22MB pretrained dep) с pure-wave online
encoding. Char streams as phase deltas. Online co-occurrence SVD для
semantic structure. Paradigm-fit для wave-primary direction.

Pros: 0 deps, emergent semantics, substrate само строит свою seman map.
Cons: cold-start poor, breaks current pipeline в нескольких местах.

### Full subtractive inversion (chem + posteriors)
Cortical resonator уже subtractive (POC validated). Layers chem axes
+ posteriors сейчас additive (Hopfield attractor pulls). Full inversion
= chem high-baseline, posteriors → inhibition pattern, Langevin gradient
sign-flipped. Months of work, risk долгий период «не работает».
Defer до cortical POC validates feel-good на длинной дистанции.

### N>3 body phases expansion
Currently body[3] (breath/hr/typing). V1 had N=64 cortex (now ported
as cortical_resonator separate). Если HRV → RSA peak + micro-rest add
N=5-10 body phases — unlock asymmetric K, STDP cross-time. Revisit
после real Polar wiring.

### Anchor stabilizer α=1
`E(S) = -½uwu - bu + ½α‖u‖²` с α=1 — pragmatic для bounded equilibrium.
Не явно biological. Может стать ненужным если body phases properly
Kuramoto-bounded + chem/aux clamped.

---

## Pending fixes / open questions

### Self-mimicry feedback loop (resolved 19bb030)
RAG exclude_types={baddle_response, wave_response, signal} — prevents
LLM mimicking past formatting quirks via accumulated graph nodes.

### Posteriors / learning — real-data validation
- Real personal calibration через 1-2 недели daily use
- Sync_error EMA trend trackers (V1 had fast/slow EMA, V2 не landed)

### HRV pipeline quality (real Polar data needed)
- breath_phase Hilbert-extraction noisy при real RR
- typing_rate placeholder — не extracted от keystroke timestamps

### Testing gaps
- Real-LLM integration suite (currently FakeGateway)
- Path A E2E (HRV simulator → state.body verification)

### Long-run drift validation
30-60 минут automated run с logged metrics. Verify substrate
actually learns / changes / consolidates. Calibration baseline.

---

## Decisions (still relevant)

| Item | Decision | Re-trigger condition |
| --- | --- | --- |
| chat_history.py trim | **Не trim** — graph stores responses, UI surfaces only latest | History overload |
| EN i18n | **Defer до B2C** — single-user RU production | Second EN user materializes |
| LLM integration tests | **Mocks adequate** для current pace | Mock-only miss настоящий regression |
| Subtractive default | **On** для cortical_resonator (POC validating) | Если ломает long-run coherence |

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI spec
- [wave-overlay-spec.md](wave-overlay-spec.md) — **mostly obviated**
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
