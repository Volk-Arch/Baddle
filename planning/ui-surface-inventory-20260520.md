# UI surface inventory — metrics redistribution (Igor pt #8 / feedback #3)

> 2026-05-20 — собрано перед metrics-tab redesign. Igor: «чистое значение
> не информативно, нужна динамика, на главной открываешь — понимаешь что
> с тобой. Как правильно распределить по вкладкам?» Контекст кончался —
> зафиксирован полный inventory + рамка для следующей сессии.
>
> **Status: INVENTORY DONE, redistribution NOT started.** Next session
> picks up от «Рамка распределения» ниже.

---

## Принцип (согласован с Igor)

«balance 2.57» юзеру не говорит ничего. Информативность =
**значение + направление + смысл**:
- куда движется (↑↓→ / sparkline)
- где в норме (band: истощён / норма / перегрев)
- что значит по-человечески («устаёшь», «на подъёме») — paradigm
  self-narrator, не телеметрия.

**Дубли — не дубли, если у каждой поверхности своя ОСЬ** (временно́й
охват + глубина):

| Поверхность | Вопрос | Охват |
|---|---|---|
| substrate-strip (Assistant) | «как я сейчас, одним взглядом?» | now-glance |
| ▾ detail modal | «весь текущий срез» | now-full |
| Metrics tab | «куда двигаюсь во времени + под капотом» | over-time + mechanism |

now-glance / now-full / over-time — три разных вопроса. Не дубли если
развести по этой оси.

---

## ПОЛНЫЙ INVENTORY (что отображается сейчас)

### Шапка (над вкладками, engineer-toggle скрывает)
- brand · state-label (clock + tick)
- hdr-spark — valence sparkline (40 тиков)
- llm-status pill · counts (graph/phase_mem/dispatcher/cw)
- audio/mic/wave-only toggles · settings

### ASSISTANT (главная) — substrate-strip
- avatar (анимированный: halo/breath/core/heart/cortical-dots/ripples)
- WHERE: state-emoji + named_state
- PULL: sync_regime · dominant_loop · activity_zone
- WHERE-detail: balance · affect · coherence_R · energy · mood ·
  profile (DA×5HT) · russell · 4f · capacity (traffic) · ▾ detail
- strip-meta — voice ticker (convergence/recall/posture)
- + emissions/chat thread · input(mode chip) · recall · thinking · drafts

### ▾ DETAIL MODAL (_renderMetricsDetail) — hand-built clean snapshot
- Identity: named_state · sync_regime · dominant_loop · activity_zone · horizon_state
- Chemistry: balance · valence · chem vector
- Wave: coherence_R · pattern_health · q_factor · distinctness · cortical
- Capacity: phys/affect/cogload
- Loop activations (4)
- Drive/outcome: curiosity · success_rate · PE F
- Time: clock · frequency_regime

### GOALS — briefing · goals(3 секции) · tasks(+runner) · ideas
- modals: dayplan · timeline(+chem trends) · insights(calibration+4F+readiness)

### WAVE
- Cortical resonator (active units · total coh · active coh)
- Resonator field (cone viz)
- Phase coherence (R · D)
- Coupling W heatmap (14×14)
- Memory timeline · Memory constellation (PCA 2D)
- Кластер резонанса (probe→find_resonant)
- Book ingest

### PHASE
- Phase space 5D→2D (motion + replay slider + layer toggles)

### METRICS (11 секций — перегруз)
1. Metrics tree — 10 групп + sparklines (vitals/state/activity/
   personality/posteriors/hrv/wave/learning/memory/raw)
2. Key state — origin·horizon·curiosity·pattern_health·success_rate·capacity
3. Free energy & sync — F·PE mean·balance·tick·memory·last collapse·PE EMA fast/slow/Δ
4. Trajectory — balance·coherence·valence chart
5. Substrate state — neurochem radar·chem axes·aux+posteriors
6. Mirror — personality radar (6 осей)
7. Resonator quality — Q·aperture·pattern health·cone-now
8. Cognition — System1/System2 load·stuck detector
9. Outcomes & emission — goal stats·outcome·interventions·antenna
10. Convergence — posterior trail·posterior detail (α/β/CI)

---

## ДУБЛИ (видно сразу — главная мишень)

- **balance** — strip · detail · tree · sync · trajectory (×5!)
- **coherence_R** — strip · detail · tree · wave phase-coh · trajectory
- **capacity** — strip · detail · tree · key-state
- **pattern_health** — detail · tree · key-state · resonator-quality
- **named_state/sync_regime/dominant_loop** — strip · detail · tree
- **q_factor/aperture** — detail · tree · resonator-quality
- **valence** — header spark · detail · trajectory · tree
- **cortical** — detail · tree · wave
- **posteriors** — tree · convergence(trail+detail) · aux-panel
- **curiosity/success_rate/outcome** — detail · key-state · outcomes

---

## РАМКА РАСПРЕДЕЛЕНИЯ (предложение — обсудить в next session)

### Главная (substrate-strip) = «открываешь, понимаешь что с тобой»
- **Hero-строка** narrative (правилами из state, мгновенно, paradigm-clean):
  «◊ В потоке · на подъёме — серотонин и дофамин высоко, энергии хватает»
  / «◊ Устаёшь — третий час, дофамин падает, пора передохнуть»
- **3-4 trend-чипа**: energy `▇▆▅↓`, mood `▃▄▆↗`, balance `●норма` (band),
  capacity `🟢`. Значение + динамика + band, НЕ голое число.
- Убрать с главной: q_factor / russell / profile / affect raw numbers
  (уходят в detail / metrics).

### ▾ detail modal = «весь текущий срез» (now-full)
- Оставить hand-built snapshot (уже читаемый). Это canonical «всё сейчас».

### Metrics tab = «динамика во времени + под капотом»
1. **Состояние во времени** (главное, dynamics-first): chem trajectory
   (DA/5HT/energy/mood за день — daily-trends + sparklines уже есть),
   named_state timeline, balance trend. «понимаешь что с тобой» в глубину.
2. **Тело** — chem/wave/cortical (current + spark)
3. **Под капотом** (collapsed) — posteriors/couplings/spectral/loop/sync/
   cognition — debug, кто хочет.
- Убрать: key-state chips (дубль strip), дубль balance/coherence в
  отдельных tile-секциях (слить в trajectory/тело).

### WAVE / PHASE — оставить (отдельная ось «волновой организм viz»,
не дублирует state-метрики, это механизм-визуализация). Возможно
Wave+Phase слить в одну вкладку «Резонатор».

### Открытые вопросы для Igor
1. Hero-строка — правилами (мгновенно) vs LLM (живее, но вызов). →
   склонялись к правилам с narrative-шаблонами.
2. detail modal оставить или слить в strip? → договорились: оставить
   как now-full.
3. Wave + Phase слить?
4. «Тело» + «под капотом» на Metrics — юзеру или только разработчику?

---

## Реализация (когда дойдём)

- Hero-строка: новая projection `state_narrative(state, substrate)` в
  core/projections.py (правила: named_state + balance band + energy/mood
  trend → human RU phrase). Surface в strip.
- Trend-чипы: strip chips gain mini-sparkline (мы уже имеем
  `_updateSparkline` в metrics tree — переиспользовать) + arrow от
  _tick_history delta.
- Metrics tab: переписать layout — dynamics-first секции, collapse
  mechanism. Снести 11 секций → 3 (Время / Тело / Под капотом).
- DOMAINS_TREE уже themed (10 групп) — можно свернуть mechanism-группы
  под один collapse.
