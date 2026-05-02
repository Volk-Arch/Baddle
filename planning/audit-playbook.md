# Subsystem audit playbook

> **Что:** методология для **subsystem audit'а** — 7-шаговый workflow + classification rubric.
> **Когда:** при добавлении новой subsystem (новая директория в `src/`), сильных изменениях существующей, либо новый crystal pass через 6+ мес use.
> **Извлечено из:** Crystal pass 2026-05-01 (18 commits, 7 chunked passes по subsystems sensors/storage/process/substrate/memory/io+chat — детали в git log).
>
> **Operationalizes:** [docs/architecture-rules.md § Правило 10](../docs/architecture-rules.md) — никаких backward-compat fallback'ов. Rubric ниже даёт concrete decision tree для real audit calls.

---

## 7-шаговый workflow

### 1. Inventory (~5-10 мин)

```bash
# Files + LOC
ls C:/git/Baddle/src/<subsys>/*.py
wc -l C:/git/Baddle/src/<subsys>/*.py | tail -10

# TODO/legacy/dup-path patterns
grep -niE "TODO|FIXME|XXX|deprecated|legacy|backward.compat|shim|stale" \
     C:/git/Baddle/src/<subsys>/*.py

# Pyflakes warnings (unused imports/variables/redefines)
python -m pyflakes C:/git/Baddle/src/<subsys>/
```

### 2. Cross-reference docs (~5 мин)

Каждый subsystem имеет соответствующие docs/* files:

- `src/sensors/` ↔ `docs/hrv-design.md`, `docs/foundation.md` § HRV
- `src/storage/` ↔ `docs/storage.md`, `docs/ontology.md`, `docs/task-tracker-design.md`
- `src/process/` ↔ `docs/architecture-rules.md § Правило 1`, `docs/alerts-and-cycles.md`, `docs/dmn-scout-design.md`
- `src/substrate/` ↔ `docs/rgk-spec.md`, `docs/neurochem-design.md`, `docs/horizon-design.md`, `docs/symbiosis-design.md`
- `src/memory/` ↔ `docs/workspace.md`, `docs/episodic-memory.md`, `docs/thinking-operations.md`
- `src/capacity/` ↔ `docs/loop-engine.md`, `docs/power.md`, `docs/capacity-design.md`
- `src/io/` (без routes) + `src/chat/` ↔ `docs/closure-architecture.md`

Скан docs на: stale file paths (после splits — например, `graph_routes.py` → `io/routes/graph.py`), устаревшие counts (правил, осей, детекторов), описания старых форм fields/parameters, missing live API references.

### 3. Per-row classification rubric

Для каждого «legacy/backward-compat/shim» mention — задать вопросы:

| Pattern | Verdict | Action |
|---|---|---|
| `kwargs.get("X", default)` где X **always written** by serialize | **Rule 10 violation** | Drop default → `kwargs["X"]` direct |
| `def fn(value, ignored_param=None)` где `ignored_param` not used | **Dead param** (Rule 10 anti-pattern) | Drop param + sweep callers |
| Dual paths `if old_format: convert; else: use_new` | **Legacy shim** | Drop, force re-init / migrate one-shot |
| Alias `old_name = new_name` для удалённого symbol | **Backward-compat alias** | Drop alias + rename callers |
| `kwargs.get("X")` где X **optional** (cold-start: новый user без evidence) | **Rule 9 § Cold start prior** | Keep, comment «cold start, не legacy compat» |
| Field shape preserved для analytics tools / UI / on-disk format | **Format contract** | Keep, comment «contract preservation, не shim» |
| Default arg `def fn(x=0.5)` где caller выбирает enable feature | **Default for convenience** | Keep, wording cleanup (не «backward-compat») |
| `try: ... except: ...` на actual runtime exception | **Defensive resilience** | Keep, Rule 10 § exception |
| `setdefault("X", default)` при load старой схемы (новые поля upgrade'ятся) | **Schema migration** | Keep, comment «schema upgrade на read» |
| Calibration TODO (`# TODO: cite norms`) | **Future-pointer** | Keep, Rule 10 § exception |

### 4. Apply fixes — common patterns

**Drop dead param:**
1. `Edit` сигнатуру (drop `param=default`)
2. `grep` callers — есть ли где `func(...arg=value)`?
3. Update callers (drop arg) + tests
4. Run pytest

**Drop alias:**
1. `grep` callers (production + tests)
2. Replace `old_name` → `new_name` (Edit replace_all=true в test файлах)
3. Drop alias declaration line
4. Run pytest

**Migrate dup path → primitive:**
1. Add primitive instance (e.g. `_store = JsonlStore(PATH, "log_prefix")`)
2. Replace raw IO в каждом entry/exit point of module (`_append`, `_read_all`)
3. Update path constant если bypass'ил `paths.py` (add to `paths.py` first)
4. Tests: monkeypatch `module._store.path` через `conftest` (см. existing pattern для goals_store / activity_log) или explicit `monkeypatch.setattr(module._store, "path", tmp_path / "X.jsonl")`
5. Run pytest

**Strict break (drop graceful defaults):**
1. Read serialize_X() — какие fields **always written**?
2. В load_X() drop `d.get("X", default)` → `d["X"]` direct (raise KeyError на partial)
3. Higher-level callers: либо catch + fallback (`try: load_X(d) except: skip`), либо conditional skip (`if d.get("section"): load_X(d["section"])`)
4. Drop tests которые explicitly test legacy partial dump behavior
5. Higher-level (`io/state.py`-style) обычно уже имеет try/except wrapping — старые saves graceful skip с error log

### 5. Sanity check (~30 сек)

```bash
python -m pytest 2>&1 | tail -5
python -m pyflakes src/<subsys>/ 2>&1 | head -5
```

### 6. Commit message style

```
Pass X.Y: <subsystem> — <one-line summary>

<one paragraph про каждый change category: drops, migrations, wording cleanups>

<list specific items с rationale per row>

<test count delta + pyflakes status>

Co-Authored-By: ...
```

Per-row commit message — **must explain rationale**, не просто action. Future-self должен понять «почему drop, почему keep».

### 7. Inline во всех passes (без отдельного pass)

- Stale ссылки fix (как находим)
- Header counts (правила N, осей M, детекторов N) в touched файлах
- Pyflakes warnings в touched файлах
- Test anchors → drop при concept refactor

---

## Что точно НЕ делается в audit pass

- Implementation новых фич (всегда после audit, в roadmap)
- B2C / EN i18n — wait for use case
- Forgotten-to-wire UI panels — opportunistic, в roadmap
- Hardware-blocked items (sensors which require physical device)

---

## Tip: где смотреть «как было сделано раньше»

```bash
# Crystal pass 2026-05-01 — proven patterns
git log --oneline --grep="Pass [1-5]" b710e17..5dd83d7
```

Каждый commit message содержит per-row rationale — pattern reusable для аналогичных decisions.

### Final audit (после всех волн)

**Что искать:**

1. **Magic numbers** — hardcoded значения которые должны быть РГК const'ами или EMA decay'ями.
2. **Inline формулы** — расчёты которые дублируют `_rgk.X` методы.
3. **Прямые state mutations** — `_rgk.user.gain.value = X` вместо `_rgk.u_X(...)`.
4. **Bespoke flows которые могут быть Signal-producers** — Правило 1.
5. **Routes vs Signal/Dispatcher несоответствие** — архитектурное напряжение.
6. **Переплетение IO с business** — `_load_state` → mutate → `_save_state`.
7. **Legacy code paths** — комментарии «Phase A», «before W3», «pre-Signal».

**Подход:**

1. Прогон Explore-агента на файл с конкретными вопросами выше
2. По находкам — оценка: trivial fix / wave / architectural redesign
3. Тривиальные → один commit. Wave-tier → отдельные подпункты.

---
