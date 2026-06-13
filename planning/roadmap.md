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

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **Аналогии** — На всех карточках была аналогия, при переработке интерфейса видимо пропало

- [ ] **Режимы** — Проверить сходимость режимов

- [ ] **Лайк** — Вернуть кнопку лайк дизлайк чтобы направлять субстрат в сторону своего мышления

- [ ] **Аналогии** — Опираться на интересы, сделано было, проверить.

- [ ] **Интересы** — Учитывать интересы  пользователя чтобы говорить на одном языке и растить субстрат в сторону пользователя

- [ ] **English speech + text** — растёт из «Перевод»:
  gateway headers/identity-anchor уже двуязычны (lang=ru/en), голос получил EN-фонемы
  как RU-приближения (`20f25dc`); остаётся: lang-детект реплики (сейчас lang="ru"
  хардкод в process/chat.py), EN-просодия/фонология синтезатора, EN self-corpus.

## Открытые направления
Ортогональные, не блокируют полноту парадигмы — вынесено из docs при чистке от
строительного журнала. Каждый пункт указывает, что он добавляет (litmus).

- [ ] **Energy → LLM sampling** — усталый субстрат всё ещё сэмплит с той же
  temperature/top_p. `energy_baseline_offset` гнёт chem-baseline (gain/plasticity/damping),
  но не сэмплинг напрямую. Прогнать energy через модуляцию `_last_llm_params` (путь
  V1-порт #9). Отложено до верификации поведения.

- [ ] **Spike-penalty за всплеск активности** — энергия линейна на LLM-вызов
  (`ENERGY_COST_LLM_CALL` fixed). Всплеск (5 вызовов / 10с) мог бы стоить больше
  равномерного (1 / мин). Добавить, когда паттерны выгорания всплывут на практике.

- [ ] **rephrase.length = f(coherence)** — остаток state-adaptive LLM-примитивов:
  `think.n_variants` уже эмерджентен (`_generate_until_dup` self-terminates на near-dup),
  но `rephrase.length` ещё fixed kwarg. Расширить паттерн `substrate_llm_params(q_factor)`.

- [ ] **text ↔ embedding дубль ноды** — текстовая форма ноды живёт рядом с embedding как
  human-readable trail. Открытый арх-вопрос: embedding — уже ключ настройки, text — скорее
  копия объекта (часть работы embedding уже делает). Ссылаются paradigm.md, wave-paradigm.md.

- [ ] **fep §a.3 — diffusion-literature mapping** — маппинг субтрактивного FEP на
  denoising-diffusion литературу (научный, для position-paper). Единственный незакрытый
  пункт a-workstream.

