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

- [ ] **Prediction-loop panel** — substrate's real prediction signals
      (dialog RPE / input_surprise / HRV PE / predict-input EMA) surface
      в UI вместо устаревших Bayesian posteriors trail. Substrate
      предсказывает себя и user input — отображение должно показывать
      этот active inference loop, не статичный μ/σ kernel snapshot.
      Design: «Substrate predicts» panel в Metrics tab — last response IS
      prediction; user message arrival is ground truth; RPE shifts 5HT;
      input_surprise spikes на topic jumps. Continuous + event-driven.

- [ ] **Self-ingest** — Загрузить документацию

- [ ] **Multi-profile cognitive simulation** —
      Composes existing Runtime — add `BADDLE_PROFILE` env var к pick
      bundle, switcher в Settings modal. Seed kernels (gain/plasticity
      high для «Творец», hyst/damping high для «Аналитик»).

- [ ] **Human-double tests** — synthetic user replays week-of-usage
      end-to-end; catches integration drift unit suite misses.

- [ ] **Перевод** — Перевести все термины на профессиональный английский, промпты и интерфейс смена языка

- [ ] **[breathing-mode.md](breathing-mode.md)** — design spec

- [ ] **Episodic memory polish** — recall works end-to-end after todo-29 fixes.
      UX surface remaining: surface state-resonance в the UI spontaneously
      («это напоминает, когда ты…») · add timewave к `_state_phase_signature`
      (V1 time-binding → «состояние В ЭТО время») · richer RU date NL в
      `_parse_time_filter` (now only утро/вечер/…/сегодня/вчера) · localize
      `named_state` для RU display (flow → поток).