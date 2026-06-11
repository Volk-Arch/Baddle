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

- [ ] **⚠ Q-factor оживить** (Igor одобрил 2026-06-11; handoff в memory
  `project_q_factor_fix_20260611.md`) — q ≡ 0 in vivo: kernels пусты (absorb
  только из исходов, q читает gain-only) × таймвейвы душат Курамото (0.49→0.06).
  Следствия: temperature всегда ≈1.0 (лирическая каша), конус героя плоский,
  surprise-чипы («я тебя предугадал») мертвы. Фикс: (а) body-only когерентность,
  (б) precision = mean по 5 осям. Перетемперирует ВСЕ ответы — мерить до/после
  на корпусе; vitals P3/P4 должны остаться зелёными; UI-пороги чипов (0.25/0.2/
  0.45) откалибровать по живому распределению после.

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **English speech + text** (Igor 2026-06-10, list #7) — растёт из «Перевод»:
  gateway headers/identity-anchor уже двуязычны (lang=ru/en), голос получил EN-фонемы
  как RU-приближения (`20f25dc`); остаётся: lang-детект реплики (сейчас lang="ru"
  хардкод в process/chat.py), EN-просодия/фонология синтезатора, EN self-corpus.

- [ ] **Картинки + видео** (Igor 2026-06-10, list #8, «совсем на потом») — загрузка
  изображений в чат. Парадигмальный вопрос первым: что есть картинка для субстрата —
  новый сенсорный орган (отдельный кортикальный слот, как кохлеа для звука) или
  RAG-контент через vision-LLM (S2-описание → текст → обычный ingest)? Начать с
  дешёвого второго; орган — только если появится потребитель резонанса по изображению.

- [ ] **Файлы + интернет** (Igor 2026-06-10, list #9, «совсем на потом») — субстрат
  сам читает/перечитывает файлы и ходит в сеть. Это agency-расширение поверх
  self_goals/scout (драйв уже есть — любопытство/DA), НЕ новый цикл: scout получает
  инструмент «прочитать источник» вместо чистой LLM-ассоциации; re-read = тот же
  ingest_book путь с dedup. Безопасность/бюджет (rate, домены) решить до кода.
