# Волновая алгебра + рабочая память + завершённость цикла — handoff

> Большая сессия (Igor 2026-06-22, идеи с выходных + чат с другой ИИ про суперпозицию). «Последний
> кусочек паззла»: belief_core был фазовым Хопфилдом (аттракторы), не хватало **композиции** концептов
> и **рабочей памяти** как удерживаемого фазового портрета. Сделано много; контекст кончился — здесь
> ПОЛНОЕ состояние для следующей сессии.

## СДЕЛАНО (всё с пробами, на ветке todo-32)

### 1. Волновая алгебра — примитивы (`core/belief_core.py`, `03295c2`)
Концепт уже = фазовый паттерн `ξ` (`_nodes[key]`). Добавлены ОПЕРАЦИИ над ними:
- `superpose(keys, weights)` — Σ wₖ·e^{iξₖ}: несколько концептов активны разом (интерференция) → (phases, amplitude).
- `bind(a, b)` — **FHRR** phase binding `ξ_A+ξ_B`: НОВЫЙ концепт, не похож на родителей, ТОЧНО обратим
  (НЕ spatial circular convolution — та теряет амплитуду на unit-phase; FHRR — канон для фазовых).
- `unbind(C, b)` = `ξ_C−ξ_B` (точно). `decode(phases)` — какие концепты несёт поле.
- Проба `superposition_probe` ✓. Литмус: НЕ external composer/turn_on-API (HAVE-algorithm) — примитивы.

### 2. Рабочая память = удерживаемый фазовый ПОРТРЕТ (Igor's big reframe)
Суперпозиция — это РАБОЧАЯ ПАМЯТЬ, не только покой: вникая в задачу, накладываешь условия → держишь
ОДИН фазовый портрет ситуации; отвлекли — рассыпается; забыл, о чём говорили (дача⊕заправка⊕курица).
- `held_portrait()` / `compose()` (`90c8674`, `working_memory_probe`): портрет держит несколько разом;
  compose = bind ДВУХ самых ДАЛЁКИХ удерживаемых (синтез далёкого; близкое избыточно; causal-пары skip).
- `accrete_window(items, fray)` (`243cb47`, `portrait_fraying_probe`): окно НЕ сбрасывается — **накапливается**;
  резонирующие refresh, прочие decay по `fray`; вес < drop → ЗАБЫТ. `held_keys()` = «что держится в уме».
- **ВПЛЕТЕНО в живой разговор** (`db3184d` → потом волновой fray `423e254`): `_load_belief_window`
  accretes; проба `live_working_memory_probe` ✓.

### 3. Синтез метафор в дрейфе — «волновой алхимик» (`api/runtime_affect.py`, `c330432`)
`_maybe_bind_insight` (из `_daydream_drift`): держа портрет, bind две далёкие → метафора-концепт planted
(выживает если резонирует снова, иначе REM/prune прунит, как scout-листья). Гейт как self-gap (energy/dedup).
**LLM вербализует** метафору (decode родителей → свежий образ, как scout озвучивает разрыв; узел
`bind_metaphor`, gated LLM+cooldown; вошло в `debc85a`). Проба `bind_insight_probe` ✓ (offline = фазовая
метафора; вербализация на LLM). VERTICAL self-learning (синтез ≠ горизонтальная ассоциация).

### 4. Завершённость цикла (Habr 962424) — `belief_core.cycle_completion` (`d35b965`/`fdb4c47`)
962424: замкнутый цикл коры → успех, распавшийся (~30°) → потеря фокуса. `cycle_completion()` = superpose
портрет → settle → overlap с ближайшим аттрактором (собран 0.96 ↔ рассыпан 0.52; `cycle_completion_probe` ✓).
**Использование 1 — внутренний fray**: `fray = max(внешний, 1+(1−completion)·4)` → несобранный портрет
осыпается сам = ёмкость рабочей памяти («не удержал сложную мысль»).

### 5. ВОЛНОВЫЕ МЕТРИКИ — «смена темы = разрушение портрета» (`423e254`)
Заменил EMBEDDER thread-surprise fray на ВОЛНОВОЙ: external fray = портрет DISRUPTION — вход
`recognize`-overlap с держимым портретом; чужой (low fit) разрушает = topic-jump. Убрал
`_input_breaks_flow` fray-wiring (flow остался для каденции вопросов). Литмус-win (меньше кода,
substrate-native). coherent disruption 0.05 держит ↔ jump 0.88 рассыпает (`live_working_memory_probe`).

### 6. Эмерджентный hold — presence-gated (`debc85a`, Igor's пункт 3 «hold не биологичен»)
held-vs-clean РЕЖИМ ЭМЁРДЖИТ из присутствия, НЕ флаг: юзер ЗДЕСЬ → `_load_belief_window` держит
накапливающий портрет (рабочая память разговора); в ПОКОЕ (`not _user_present()`) — дрейф грузит ЧИСТОЕ
тематическое окно для causal_completion (иначе накопленное чужое → ложные gaps; это была регрессия
self_learning, поймана+починена). «Держу разговор пока собеседник тут; один — мысль блуждает.»

## ОСТАЛОСЬ (по пунктам Igor'а 2026-06-22)

### ✅ Сигнал успеха (пункт 1) — СДЕЛАНО (собранность→тон); концепция ИСПРАВЛЕНА (Igor 2026-06-22)
⚠⚠ **DA за СОБРАННОСТЬ (completion) — НЕВЕРНО.** DA = reward-prediction-error (Schultz): сначала выброс
за НЕОЖИДАННОЕ (новизна), потом, при ПОВТОРЕНИИ, переносится на хороший ПРЕДИКТОР — НЕ за «мысль
собралась» (это СОСТОЯНИЕ, не RPE). Откатил DA-блок (и `comp−last` rise всё равно не срабатывал —
`cycle_completion` не монотонна: 1 узел тривиально 1.0, coherent-портрет ~0.7). **DA в baddle уже
правильный** (phasic RPE: `_reward_curiosity` на закрытии разрыва better-than-expected, novelty_da на
новизне) — НЕ ТРОГАТЬ, НЕ добавлять DA-за-completion.
**Правильный сигнал успеха = собранность → уверенность ТОНА**: собранный портрет (high `cycle_completion`)
→ субстрат звучит увереннее (Q→temperature ниже). ⊙ НО не коллапсировать с cortical coherence (пункт 2) —
completion должен входить в тон ОТДЕЛЬНЫМ фактором (или как самостоятельный «собранность мысли»). Если
962424-успех когда-то даёт DA — только через ПРЕДСКАЗАНИЕ: замкнутый цикл = предиктор успеха действия; DA
на РАСХОЖДЕНИИ предсказанного успеха с реальностью (RPE), не на самой завершённости.
**РЕАЛИЗОВАНО**: 3-й слой `substrate_llm_params(cycle_completion=…)` (`core/projections.py`) — собранный
портрет (`collected = max(0, 2·comp−1)`, нейтраль ~0.5 = рассыпанное поле) снижает temperature на
≤`_LLM_COMPLETION_TEMP`(0.3), ОТДЕЛЬНО от Q (точность момента) и chem. Call-site `llm_gateway.chat` гейтит
по `n_nodes ≥ _CYCLE_MIN_NODES` (тривиальный 1-узел=1.0 ≠ собранность; портрет уже накоплен `_load_belief_window`
выше). DA НЕ добавлен (остаётся phasic RPE). Проба `tone_completion_probe` ✓ (A собранность→увереннее ·
B отдельная ось от Q · C baseline цел · D гейт против «тишина звучит уверенно»); `p4_tone_voice` stateless цел.

### ✅ Ещё волновые метрики (пункт 5) — АУДИТ СДЕЛАН + flow-line мигрирован
Сделана #1 (fray=портрет). `focus`/`dissonance` НЕ трогать — Igor подтвердил (пункт 2): не коллапсировать
3 когерентности. **Аудит embedder/explicit метрик** (что кормит ПОВЕДЕНИЕ): keep `info_gain` (appraisal-
coupling, не гейт), `clarity`/`dissonance` (телеметрия, не гейт). **flow-line вопрос → ВОЛНА** (последний
embedder-EMA рудимент): «а это к чему?» теперь от ПОРТРЕТА (`_portrait_disruption` = 1−recognize-overlap,
общий примитив с fray), `_thread_emb`/`_thread_surp_*` отмерли. ⊙ recognize-шкала ENCODER-зависима →
substrate-relative σ схлопывается на ровном треде → ABSOLUTE bar 0.5 (sound-прецедент). char 15/15, api
~7/10 (recognize-шум общий с fray, не flow-дефект; старый embedder был «WEAK on api» тоже). Детали +
урок: [[project_flow_line_wave_migration_20260622]]. `novelty` scout/pump — глубокая вода (familiarity-
костыль), НЕ трогать без слова. ⊙ предсущ. баг: maturation alien-gate (`_form_learnability(alien)=1.0`).

### Из изначального плана (пункт 7)
- ✅ **Активность↔mood** (Habr 1046820) СДЕЛАНО — «движение бодрит»: всплеск автономного действия ВЫШЕ
  своего уровня (`_urge_standout` = top_urge − свой mean+kσ bar; бывший bool-gate `_urge_stands_out`) даёт
  positive valence evidence → петля activity→mood→DA (`felt_baseline_offset` поднимает gain) →urges→activity.
  Двусторонняя (mood→activity уже была через felt→DA→urge), substrate-relative (превышение СВОЕГО уровня),
  само-лимит (растущий базис гасит boost + энергозатраты) = behavioral activation, обе спирали без расписания.
  Проба `activity_mood_probe` (A градуирован · B substrate-rel · C петля замыкается · D само-лимит); clinical
  10/10 + vitals 69/69 целы. boost ≤0.2 (familiar-voice класс). Детали: [[project_flow_line_wave_migration_20260622]] сосед.
- **Spiral / 2D-волны** (Habr 1049846): rotating waves, topological defects как маркеры attention/событий.
  Чат заключил «1D-Kuramoto несёт 90%, spiral = богатство на потом». Осознанно отложено (как vision).
- **Реальное радио** ([-] deferred, feeder + проба готовы `a944f67`): live-источник + самообучение из звука.

## Ключевые символы/файлы
- `core/belief_core.py`: `superpose`/`bind`/`unbind`/`decode`/`compose`/`held_portrait`/`accrete_window`/
  `cycle_completion`/`held_keys` + `_hold`/`_hold_phases` (вес удержания).
- `process/open_question.py`: `_load_belief_window` (presence-gated accrete vs clean; волновой fray =
  max(disrupt, internal); консты `_DISRUPT_FRAY_SCALE`/`_COMPLETION_FRAY_SCALE`/`_CYCLE_MIN_NODES`).
- `api/runtime_affect.py`: `_maybe_bind_insight` (синтез метафор в дрейфе + LLM-вербализация).
- Пробы: `superposition_probe` · `working_memory_probe` · `portrait_fraying_probe` · `live_working_memory_probe`
  · `bind_insight_probe` · `cycle_completion_probe` (все offline char, push-gate).

## Литмус-заметка
Объём БОЛЬШОЙ (новая способность — композиция/рабочая память; Igor: «последний кусочек»), но в духе:
substrate BE a process (метафора эмёрджит из дрейфа, hold из присутствия, fray из портрета — не флаги/
композеры). Волновые метрики УБИРАЮТ embedder-костыли (меньше кода). Не закоммичен только этот handoff.
