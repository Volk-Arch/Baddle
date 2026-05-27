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

- [ ] **Remaining non-primitive sites** — accumulated audit findings.
      Не paradigm-critical, но к собрать когда appetite. Sites:
      - `core/category_readiness.py` — per-category chem-profile sigs
        (`work: high DA + high 5HT + focused NE...`) hardcoded comb's
        per category. Pattern same as named_state Sugeno fuzzy
        membership — could mirror that, named_state-style.
      - `process/self_goals.py` temperament knobs (_ACT_PRESSURE,
        _DRIVE_RELIEVED, _NEGLECT_ONSET_HOURS, etc.) — explicit «character»
        knobs per docstring; paradigm-exception. Keep но document.
      - `process/analogy._PROBE_PRESSURE = 0.45`,
        `process/search_memory._MIN_SIMILARITY = 0.3`,
        `process/capacity_forecast._THRESHOLD = 0.6` — single absolute
        thresholds, small surface each.
      - `core/couplings.biology_init` scale (0.3) + sub-multipliers
        (0.5/0.3/0.4/0.2) — biology calibration. Could derive from
        balance corridor + axis count, но probably fine as-is.
      - `activity_zone` 3-bucket label — UI display only after sweeps;
        could derive continuously от chem.sum или drop когда change-strip
        finds другой signal.

- [ ] **Confidence-from-cycle paradigm** — Igor 2026-05-27 «нет никакой
      уверенности 0.8, любая оценка строится из DA→ожидание→
      выполнилось/нет→5HT цикла». 5HT IS substrate's aggregate
      «my model predicts well» signal. Currently partially wired:
      dialog RPE shifts chem[1] (5HT) с gain 0.05; task complete/abandon
      triggers posterior absorb per axis; ActionLog stores phase_sig +
      sync_regime + outcome_rpe per action.

      Open: graph node `confidence` scalar (in ActionGraph.Node) still
      updated через touch boost + RPE attribution, но boost magnitudes
      arbitrary. Per paradigm — node confidence should be aggregate от
      ActionLog entries touching that node (vector of «was this used
      and did outcome confirm»). Confidence emerges as relative position
      in distribution of «how often confirmed», не stored scalar.

      Probably needs probe: measure if existing RPE-driven absorb
      already gives this behaviour, or graph.touch's arbitrary boost
      breaks the emergence. См. также substrate-balanced pruning
      (3a0316b) — same pattern (relative median, не absolute floor).

- [ ] **Split api/static/main.js** — 7226 LoC monolith → feature modules.
      Не paradigm shift, organizational — чтобы читаемо. Proposed layout:

      ```
      api/static/
      ├── main.js       # entry: init + refreshState orchestrator + eventBus
      ├── core.js       # escapeHtml, formatWallClockTs, common helpers
      ├── substrate.js  # avatar SVG, drawAvatar, neurochem radar,
      │                 # proximities, chem-bars, cortical, cone
      ├── chat.js       # sendChat, renderResponse, feedback, voice playback
      ├── tasks.js      # list/add/start/stop/touch/complete/defer/abandon,
      │                 # portfolio, plan edit, active task strip
      ├── goals.js      # goals list, self-goals, changelog, own_week, drafts
      ├── modes.js      # modes modal + intent detect banner + mode form
      ├── wave.js       # wave-cluster modal, recall history, memory
      │                 # timeline, constellation
      ├── metrics.js    # sync error, trajectory, influence, cognition,
      │                 # wave quality, spectrum, fragility, identity chips
      ├── modals.js     # generic modal helper + analogy + thread view +
      │                 # wave-search modals (extract ~80 LoC boilerplate × 7)
      ├── phase.js      # phase tab visualization (_phaseFetchReplay etc.)
      ├── settings.js   # config panel, LLM URL/key, embed preset, save/load
      ├── insights.js   # insights modal, 4F timeline, chem trends
      ├── audio.js      # (existing — mic + voice)
      ```

      Same template-rendering pattern + same eventBus subscriptions, just
      multiple `<script>` tags в index.html (или один bundler step если
      позже надо). Каждый file ~500 LoC = readable. Extract modal()
      helper в modals.js по ходу — saves boilerplate.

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