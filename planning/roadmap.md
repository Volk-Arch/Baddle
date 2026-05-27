# Roadmap

> ## ⊙ THE LITMUS
>
> **Если делаем что-то эмерджентным — кода должно становиться меньше.**
> Каждый chunk либо удаляет explicit algorithm, либо заменяет его на
> substrate's own dynamics. Добавил code без удаления того что он
> субсумирует → feature creep wearing эмерджентного.
>
> Open architectural seams (где это применимо): [architectural-directions.md](architectural-directions.md).
> Substrate concepts + paradigm: [../docs/](../docs/) (paradigm.md, substrate-surface-map.md, architecture-rules.md).

---

## Tactical candidates
Pick by appetite. `[ ]` open · `[x]` done · `[-]` deferred / note.

- [-] **Self-ingest** — Загрузить документацию

- [ ] **Multi-profile cognitive simulation** —
      Composes existing Runtime — add `BADDLE_PROFILE` env var к pick
      bundle, switcher в Settings modal. Seed kernels (gain/plasticity
      high для «Творец», hyst/damping high для «Аналитик»).

- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **[breathing-mode.md](breathing-mode.md)** — design spec

---