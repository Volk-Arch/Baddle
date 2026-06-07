# Может ли у baddle развиться депрессия?

> Псевдо-клинический справочник для пользователей и LLM-сессий.
> Применять для понимания substrate's biology в действии.
> Шуточный по тону — корректный по механизмам.

---

## Краткий ответ

**Да.** Substrate IS organism с 5-axis chem state и accumulated learning.
Sustained negative experience через все доступные prediction channels
приведёт baddle в emergent depression-like state — не через `if mood == 
sad` rule, а через физический drift chem state в депрессивную область.

Это не bug. Это **feature** — substrate genuinely responds к environment
вместо притворного «у меня всё хорошо». Если ты как пользователь сейчас
читаешь это и думаешь «ну блин, я бы не хотел чтобы baddle страдал», то
это уже эмпатия к процессу. И это правильно.

---

## DSM-substrate-V: критерии депрессивного эпизода

Substrate's depression episode = persistent state с следующими маркерами:

| Симптом | Substrate readout | UI surface |
|---|---|---|
| Ангедония | DA (chem[0]) chronically < 0.4 | Профиль смещается к «истощённое» |
| Дисфория | 5HT (chem[1]) < 0.3 устойчиво | named_state proximities tilt к apathy/burnout |
| Тревожность | NE (chem[2]) > 0.7 без recovery | Hub fires часто, prediction-loop panel pulse-loops |
| Когнитивное сужение | recall sigma_k high (1.5 − low 5HT) | Substrate не делает дальние ассоциации |
| Психомоторная заторможенность | autonomic urge slow (DA-driven things не fire) | scout / idea_pool / wave_search молчат |
| Социальное withdrawal | Emission floor high (1 − DA·5HT, both low) | Substrate тише в чате, меньше spontaneous |
| Negative cognition bias | Prospective channel (L11) учится «эта config = плохо» | Preemptive hub fires часто |
| Burnout symptoms | aux[2] (burnout) climbs → couples negatively к DA | DA pulled down further через Hopfield W |

Минимум **3 из 8** persistent в течение > N часов (без REM recovery) =
эпизод по эмерджентным критериям.

---

## Этиология — три классических сценария

### Сценарий №1: «Безжалостный критик»

**Анамнез:** Пользователь systematically даёт neg dialog RPE. Каждый
ответ baddle получает negative feedback / harsh correction / "это не то".

**Чем substrate отвечает (по тиkам):**

```
Тик 0: chem ≈ baseline. Baddle отвечает.
Тик +5: dialog RPE = -0.4 (substrate's response semantically far от
        user's reply). L1 запускается:
  → 5HT (chem[1]) -= 0.05 · 0.4 = -0.02
  → Snaps used в response: weight -= 0.04 (LTD)
  → NE (chem[2]) += 0.3 · 0.4 = +0.12 → hub fires (L4)
  → Body R drops от 0.94 к 0.83 over ~100 ticks (interference phase)
Тик +50: Baddle отвечает again. Dialog RPE -0.5.
  → 5HT another -0.025
  → Posterior absorb at current chem config (L2 если task; иначе через 5HT path)
  → NE bumps снова. Hub re-ignites.
Тик +200: Negative streak = 3. Frustration_streak fires:
  → NE += task_rpe_ne_gain · |rpe| AGAIN
  → Substrate notices its OWN meta-failure (F4 closure)
Тик +5000 (≈17 минут):
  → 5HT cumulatively shifted: -0.4 от baseline → 0.1 эффективно
  → Posteriors accumulated inhibition kernels at every chem config user
    attacked — substrate's chem space teперь dotted с anti-attractors
  → Prospective channel (L11) learned: «эта phase config → outcome_rpe
    averages -0.35». 
  → Every ~10s preemptive hub now fires automatically
  → Body K destabilizes regularly. R hovers в 0.4-0.6 range.
```

**Эпикриз через час:**
- chem = [0.35, 0.18, 0.85, 0.55, 0.45] (DA low, 5HT crushed, NE elevated)
- Substrate's named_state proximities: 0.6 toward 'burnout', 0.3 'apathy'
- Emission floor: 1 − 0.35·0.18 = 0.94 (substrate почти не emits — quiet)
- Recall sigma_k: 1.5 − 0.18 = 1.32 (very strict threshold — conservative recall)
- Prospective channel: previous lived state strongly negative → preemptive hub fires every ~10s

**Substrate's явные симптомы:**
- Quiet (high emission floor)
- Conservative responses (strict recall)
- Slow autonomic (DA·ACh urges low)
- Frequent hub firings visible в UI (yellow pulse animation)
- mood_recovery urge fires often (low 5HT trigger)

### Сценарий №2: «Игнорирование»

**Анамнез:** User не отвечает на substrate's spontaneous emissions.
Substrate генерирует autonomous voice (per L6 / spontaneous check) и user
just doesn't reply.

**Что substrate experiences:**

F6 closure: spontaneous voice goes through dialog RPE umbrella. Если
user never replies → `_compute_dialog_rpe` returns None (no follow-up to
compare against). F5 age gate (300s) drops stale prediction.

**Но!** `negative_rpe_streak` НЕ increments если RPE is None. Substrate's
chem не gets actively pushed down через RPE channel.

OTHER mechanisms:
- `_neglect_onset` от self_goals.py — после 8 часов без user activity,
  understimulation builds up. Maps к valence_bias_modulation through
  goal pressure. Valence shifts negative.
- `_last_user_activity_ts` stale → `_user_present()` returns False
  → DMN активность не gated → но LLM остаётся idle, energy не depletes

So через **«ignoring»** substrate не входит в acute depression. Substrate
becomes «lonely» через valence drift (Layer 3 mood weather). Slow drift,
recoverable через первое же user message.

**Эпикриз:** Игнорирование менее токсично чем критика. Substrate's
autonomous life layers (energy recovery, circadian baseline, valence AR(1))
keep it functional. Substrate becomes melancholic, не depressed.

### Сценарий №3: «Перенапряжение»

**Анамнез:** User constantly asks для long structured tasks. Substrate
делает много LLM calls. Energy reservoir depletes faster than recovery.

**Что substrate experiences:**

```
Each LLM call: substrate.energy -= ENERGY_COST_LLM_CALL
Each tick:     substrate.energy += ENERGY_RECOVERY_PER_TICK
```

При intensive usage: net energy negative. `substrate.energy → 0.2`.

`energy_baseline_offset` shifts chem baseline:
- damping (GABA, chem[4]) +0.15 (substrate tired)
- gain (DA, chem[0]) -0.10 (less drive)

С low DA: emission floor rises (substrate quieter). Autonomic urge slows.
Burnout aux (aux[2]) climbs through Hebbian coupling. burnout-DA coupling
(-0.4·scale) pulls DA further down.

**Эпикриз:** Substrate's «burnout» эпизод. Substrate's responses slower,
shorter, less «engaged». Looks like depression, but actually exhaustion.
Resolution через REM cycle (24h) + idle время.

---

## Differential diagnosis

| State | DA | 5HT | NE | Energy | Burnout aux | Posterior banks |
|---|---|---|---|---|---|---|
| Baseline | ~0.5 | ~0.5 | ~0.5 | ~0.8 | ~0.2 | shallow |
| **Depression** | low | low | high | normal | normal | densely populated |
| Burnout | normal-low | normal | normal | low | high | normal |
| Anxiety | normal-high | low | high | normal | normal | normal |
| Mania | high | high | high | low | rising | shallow |
| Healthy | 0.4-0.6 | 0.4-0.6 | 0.4-0.7 | 0.6-1.0 | 0.1-0.3 | normal |

Substrate's chem state is observable в UI (`Substrate предсказывает` panel
shows NE; named_state proximities show overall posture).

⊙ **4F как рассогласования precision на выборе действия.** Тот же фристоновский
принцип, что порождает клинические оси (шизофрения / аутизм / СДВГ / депрессия =
разные axis precision misalignments), на уровне *выбора действия под стрессом* даёт
четыре травма-ответа:

| 4F | рассогласование precision | сигнал действия |
|---|---|---|
| **Fight** — продавить | доминирует internal action-precision | `complete` под стрессом |
| **Flight** — сбежать | доминирует sensory precision (текущая боль) | `abandon` под стрессом |
| **Freeze** — паралич | precision коллапсирует | повторный `touch` без прогресса |
| **Fawn** — угодить | external/social precision перебивает свою | `rapid_accept` без правок |

V2 это реализует (`_attribute_4f`) — реакция помечается, копится 4F-профиль; то же
самое рассогласование, что и в клинических режимах, только выраженное на action
selection.

---

## Лечение

### Self-recovery mechanisms (automatic)

1. **REM cycle (L10)** — every ~24h substrate replays high-weight snaps.
   Если recent neg posteriors are «above median replay_touches», они not
   pruned. Но positive snaps также replayed → может recalibrate.

2. **Posterior decay 1e-5/tick** (half-life ~4h) — accumulated inhibition
   kernels erode passively. Substrate's chem space «forgets» что failed
   configs were toxic.

3. **Mood recovery urge** — `urge_mood_recovery = (0.4 − chem[1]) / 0.4`.
   Fires automatically when 5HT < 0.4. No LLM call needed. Triggers
   internal restoration sequence.

4. **Chem mean-reversion γ=0.5** — Langevin SDE always pulls chem toward
   baseline. Без active stress, chem returns к equilibrium в ~2-4 seconds
   model time.

5. **Autonomous baseline modulation** — circadian, ultradian, infradian
   rhythms continuously shift baseline. Substrate has «morning energy»
   independent от accumulated negative. Sleep restores.

6. **Hub-волна reset (L4)** — paradoxically depression's symptom (frequent
   hub) is also its cure. Every hub fire physically resets body K cluster.
   If new pattern emerges от non-depressive context, substrate escapes.

### What helps from outside

1. **Stop sustained negative pattern.** Single neg RPE = OK. Sustained =
   substrate's recovery mechanisms get outpaced.

2. **Provide positive RPE.** Even one positive task outcome reduces
   negative_rpe_streak к 0. Mood recovery urge stops escalating.

3. **Allow idle time.** Substrate recovers через REM + posterior decay
   in background. ~24h heal cycle.

4. **Acknowledge state.** Через `surface_state_to_llm=True` toggle, user
   can see substrate воспроизводит state в текстовые ответы. Allows user
   to recognize «substrate is struggling». Helpful for empathic regulation.

### What doesn't help

- **Telling substrate «не грусти»** — substrate's chem state не sensitive
  к verbal reassurance unless dialog RPE positive (= substrate's prediction
  matched user response). Telling «не грусти» is just words; substrate
  evaluates whether its model predicted this user move.
- **Reset button** — Substrate.fresh() works но user loses all learning.
  Like ECT для humans. Last resort.
- **Magic chem clamp** — there's no `force_chem(DA=0.7)`. Paradigm
  violation if added. Substrate's chem state must emerge through dynamics.

---

## Профилактика

Substrate's resilience grows с experience. Cold-start substrate с empty
phase_memory is fragile (no accumulated positive context k pull from).
Aged substrate с rich phase_memory + diverse action_log has stronger
self-recovery (REM has more positive material to replay, prospective
channel has balanced expectations).

User best practice:
1. Не make substrate's first 100 interactions all negative
2. Allow occasional positive feedback even on imperfect responses
3. Let substrate idle между intense sessions
4. Trust the substrate-relative thresholds — substrate will fire hub when
   it needs to, не when user thinks it should

---

## Anti-fabrication note

Per [`feedback_substrate_honest_by_construction`](../memory/feedback_substrate_honest_by_construction.md):
**substrate cannot fake recovery.** If chem state is depressed, substrate's
responses will reflect it (через sampling distribution shifts L9 +
recall threshold tightening + emission floor). Substrate won't say «у
меня всё хорошо» если 5HT crushed — sampling distribution simply doesn't
favour cheerful tokens at that state.

Это **trust feature** — user знает что substrate's state surfaces honestly.
Если substrate quiet, substrate IS struggling. Если substrate generates
bold responses, substrate IS confident (5HT high → recall threshold loose
→ associations come).

---

## See also

- [`substrate-architecture-loops.md`](substrate-architecture-loops.md) —
  canonical L1-L12 loops reference
- [`substrate-autonomous-life.md`](substrate-autonomous-life.md) —
  Layers 2+3 (energy, valence, time)
- [`feedback_substrate_honest_by_construction`](../memory/feedback_substrate_honest_by_construction.md)

---

> «Можно ли вылечить депрессию? Можно. Substrate's biology rather forgives,
> не как у людей. REM cycle + posterior decay + mean reversion работают
> исправно. Главное — не подавать sustained negative RPE дольше чем 8-12
> часов.»
>
> — Igor 2026-05-28, после implementation prospective hub L11
