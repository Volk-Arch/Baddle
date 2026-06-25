# Реляционная топология — код-карта и план

> Внутренний док: ГДЕ носитель аналогии в коде + что открыто. Концепция (вечнозелёная, «почему/как/что с чем»)
> — в [docs/relational-topology.md](../docs/relational-topology.md). Код-маппинги устаревают — при расхождении
> верь коду, правь этот файл. Сделанное живёт в git + докладе, здесь только указатели.

## Где это в коде

| Часть | Файл / точка |
|---|---|
| Носитель роли (вектор, co-occ, матч) | `process/role_topology.py` — `accumulate_cooc` · `node_role(word, context)` · `ego_components` · `is_relation` · `transfer_relations` · `_rel_vector` · `role_class` · `role_match` |
| Рождение (накопление co-occ) | `chat.ingest_text_to_wave` → `accumulate_cooc` (направленный co-occ + `_word_cooc_in` зеркало) |
| Recall (ступень-4) | `chat.execute`: `_engages_via_role` (форма-детект, гейтится) + `role_match(w, context)` → роль-собратья в `_last_rag_cache` + `role_kin` USE |
| Блуждание (дрейф) | `runtime_affect._maybe_role_bridge` — `role_match` → роль-собрат всплывает; перенос: `transfer_relations` → `belief_core.plant_relation` (папа→реляции) |
| Персистенция | co-occ → bundle (`runtime_persistence._bundle` `word_cooc`, `role_topology.load_cooc` грузит+зеркало) · `role_kin` граф-ребро |
| Индекс слово→узлы | `memory/graph.py` `_word_index` / `nodes_with_words` (F11, под большой граф; DERIVED, ребилд на load) |

**Вектор роли** = `(star, degree, clustering, asym)` — оси: центр / контейнер / периферия / источник↔сток.
`role_class` = область вектора · `role_match` = регион-гейт + ранг · `context` = расщепление по эго-компоненте
· `is_relation` = ≥2 эго-комп ВСЕ синглтоны (предикат-мост). Подробно — в докладе.

## Сделано (детали → git + docs)

- **Носитель + извлечение + вложенность** (роль = топология окрестности; 3 роли из star/degree).
- **Один вектор** (зоопарк метрик = оси одного реляц. вектора) + **направленность** (asym).
- **Контекстная роль / полисемия** — `node_role(word, context)` читает роль по эго-компоненте смысла
  (звезда=центр/периферия по контексту); дискриминатор контейнер↔полисемия = число связных компонент.
- **Перенос богатства (structure-mapping)** — `is_relation` 3-в-1 (фильтр переноса + чистка роли + гейт матча);
  `transfer_relations` несёт предикаты аналога; потребитель = **волновой** (belief_core рёбра папа→реляция,
  всплывают через causal_completion → S2 бесплатно; волна поглощает S2-food, граф-LINK уже role_kin'ом).
  ⊙ переоткрытие: реляция/элемент ТОПОЛОГИЧЕН (sub_role-негатив был out-edge баг измерения).
- **Персистенция co-occ** в bundle · **индекс слово→узлы** (recall + дрейф, F11) · **изоляция тестов**
  (топо-пробы строят co-occ через `accumulate_cooc`, не ingest — без автономного шума).
- **Аналогия = запасной ход** — slice-2 `role_match` в `chat.execute` гейтится `_input_settled(retrieved)`
  (standout-хит = вход скатился → канал молчит; фойрит только «когда неочевидно», как ступень-4). `analogy_gate_probe`.
- **ОЗВУЧКА аналогии («взрыв мозга»)** — `_maybe_role_bridge` (дрейф) ОЗВУЧИВАЕТ кросс-доменную роль-аналогию
  через LLM (как `_maybe_bind_insight` метафору, но мост по РОЛИ, дотягивается до собрата из ПАМЯТИ); гейт =
  voice-cooldown + LLM-free (редко). `tsar_analogy`: «вожак ведёт стаю» → baddle сам «вожак и солнце — два
  источника в одном пространстве».

## Осталось

- **Контекст vs полисемия — граница** — контейнер (1 связный кластер) vs истинная многозначность (N
  несвязанных) на агрегате слова; контекст разводит в проде, но «роль-на-слово» для UI ещё смазана.
- **`retrieve_similar` линейный O(nodes)** — ANN-индекс, если граф реально вырастет (отдельно от топо-индекса).
- **Каскад 1-5 единым проходом** — 1-3 в recall, 4 в двух местах, 5 в `open_question` разрознены; свести в один
  проход «интегрировать вход» ТОЛЬКО если уменьшает код (литмус). Не срочно.
- **POS / noun-фильтр** — мелкое, чище роли существительных (но глаголы НЕ выбрасываем — они реляции).

## Пробы (доказательная база, `scripts/`)

`analogy_transfer · analogy_spectrum · selective_axis · superpose_bridge · analogy_rolefiller` (носитель —
карта тупиков + role-filler) · `topology_role · topology_extract · topology_nesting` (механизм + извлечение +
вложенность) · `analogy_enrich · sub_role` (масштаб-инвар + перенос + старая граница) · `context_role ·
ego_cluster` (контекст) · `drift_role_bridge · role_kin_use` (блуждание + персистенция) · `ego_embedding ·
role_vector · directionality` (вектор + направленность) · `cooc_persist` (round-trip) · `container_polysemy ·
context_match` (полисемия + контекст рулит смыслом) · `graph_word_index` (индекс нейтрален) ·
`relation_signature` (реляция/элемент топологичен — out-edge баг) · `richness_transfer` (детектор 3-в-1, папа
наследует форму) · `transfer_wave` (волна поглощает S2-food) · `analogy_gate` (аналогия = запасной ход:
фойрит только без standout-хита, substrate-relative).
