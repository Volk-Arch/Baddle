# Roadmap

> ## ⊙ THE LITMUS
> **Substrate должна BE a process, не HAVE algorithms.**
> **Если делаем что-то эмерджентным — кода должно становиться меньше.**
> Litmus = emergent-vs-explicit. A change passes when (а) replaces explicit
> algorithm / magic-constant с substrate's own dynamics, AND (б) net LoC не
> grows unless the replaced concept was missing entirely. Otherwise = feature
> creep wearing эмерджентного. Each direction must specify what it REMOVES.
>
> Substrate concepts + paradigm: [../docs/](../docs/) — **how-baddle-works.md** (RU explainer) + **baddle-position-paper.md** (EN, with falsifiable claims). Все прочие docs свёрнуты в эти два; код-маппинги намеренно НЕ держим в docs (устаревают — читай код).

## Foundational frame (don't re-derive)

Substrate's three memory organs map к brain anatomy. **Different recall
mechanisms = different organs**, не overlapping schemas. Keep separate.

| Organ | Recall mechanism | V2 analog |
|---|---|---|
| Sensory/motor cortex | Realtime resonance через STDP-learned W | `core/cortical_resonator.py` |
| Hippocampus | Phase/context-bound («когда мне было так — всплывает») | `core/phase_memory.py` |
| Neocortex | Semantic/relational (cosine + graph traversal) | `memory/graph.py` |

## Architecture direction

The whole thing should resolve to ~**3–4 interacting systems**, not dozens of
modules. The shape:

| System | Role |
|---|---|
| **S1 — wave/chem substrate** | the continuous emergent PROCESS (Kuramoto body + neurochem SDE + felt-sense + self-signature + posteriors + locus_coeruleus + wave_observer). Behaviours EMERGE from its state — they are FACETS of one system, not separate engines. |
| **Memory (3 organs)** | phase_memory (hippocampus) · graph (neocortex) · cortical_resonator (cortex). |
| **S2 — LLM** | deliberate reasoning. Its tools + deep-think pipeline (`cognitive_engine`, modes, tool routing / intent selection) are **DELIBERATELY rich + explicit — the cool reasoning lives here. Do NOT "emergent-ify" S2's tooling / routing / depth; that is intentional.** |
| **Bridge** | input → S1 → (S1-confidence gates) → S2 → S2 result ingested back into S1. **Sequential.** The WEIGHT shifts toward S1 as the substrate matures (it answers from its own recall more — substrate-relative confidence, not keywords). |


## Tactical candidates
Pick by appetite. `[ ]` open · `[x]` done · `[-]` deferred / note.

- [x] **Q-factor оживить** (2026-06-11, `037ec0f`…`39f4006`) — q ≡ 0 in vivo
  починен: (а) когерентность = body-only (таймвейвы — wall-clock углы,
  несоизмеримы), (б) precision = mean по ВСЕМУ банку chem+aux (не gain-only;
  прожитые ядра сидят на valence/agency). Корпус Q 0→медиана 0.006 (жив, растёт
  с исходами). Бонусом: 👍/👎-путь удалён, диалог-промах стал третьим источником
  ядер, surprise-чипы стали substrate-relative (магия 0.25/0.2/0.45 удалена —
  вердикт от своего распределения). vitals 24/24, clinical 10/10.

- [x] **Burnout-доминирование / быстрый фокус→выгорание** (2026-06-12, `9a10585`) —
  корень: self-prediction RPE возбуждал LC на собственном тепловом шуме denoising
  (NE std 0.29 vs 0.02 у всех осей, 20% idle-тиков без ввода → random-walk до
  потолка → overload/burnout в покое). Фикс: self-PE = только измерение (не
  возбуждает LC; arousal только от внешних dialog/task/prospective) + focus
  `near(ACh,0.4)→hi`. idle overload45%→flow64%/focus33%/0 burnout, NE std→0.018.
  Гейт `scripts/arousal_probe.py` 5/5. ⊙ остаточно: ярлык колеблется flow↔focus
  (соседи на NE=0.66) — не тревожно, но если раздражает = гистерезис/EMA-задача.

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **English speech + text** (Igor 2026-06-10, list #7) — растёт из «Перевод»:
  gateway headers/identity-anchor уже двуязычны (lang=ru/en), голос получил EN-фонемы
  как RU-приближения (`20f25dc`); остаётся: lang-детект реплики (сейчас lang="ru"
  хардкод в process/chat.py), EN-просодия/фонология синтезатора, EN self-corpus.
