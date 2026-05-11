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

## Duplicate-detection scan (cross-cutting, без привязки к subsystem)

> **Когда:** периодически (раз в 1-2 мес use), либо после большого refactor когда подозрение на drift. Output — TDs в `roadmap.md § Tech debt` (не fixes сразу — research mode, fix отдельной сессией).

> **Извлечено из:** scan 2026-05-03 (todo-20) после audit конуса где обнаружился gap между chat path и horizon feedback. 30k LOC scan дал 10 TDs (#18-#27) от architectural drift до dead constants.

### Scan vectors (порядок важен — от architectural к косметике)

#### 1. Computed observables — single source?

```bash
# Pressures, proximities, scores — есть ли два места которые их computе?
grep -rn "def project\|@property" src/substrate/rgk.py | head
grep -rn "if domain == " src/substrate/rgk.py    # все project() domains
grep -rn "_compute_<thing>\|self\.<thing>\b" src/  # cross-module duplicate compute
```

**Кейсы:** `sync_error` (compute_sync_error), `named_state` (nearest_named_state), `capacity_pressure` (rgk.project), `precision_profile` (todo-20). Все должны иметь **один** compute path → читаемое через projection или pure function. Multiple inline computes = duplicate.

#### 2. State storage — dual representation?

```bash
# Что-то хранится одновременно в EMA + posterior + on-disk?
grep -n "= EMA(" src/substrate/rgk.py    # EMA registry
# Cross-check каждый axis: есть ли personal[axis] posterior?
grep -n '"<axis>"' src/substrate/median_baddle.json
# Кто читает EMA vs posterior?
grep -rn "self\.<axis>\.value\|personal\[\"<axis>\"\]" src/
```

**Кейс todo-20:** aux axes (valence/agency/burnout) имели **двойные writes** (EMA + posterior через update_personal) но posterior почти не read → incomplete Slice 0g migration. Fix path — ввести `_AuxAxisProjection` analog `_UserAxisProjection`.

#### 3. Calibration loops — parallel adaptation на same param?

```bash
# Кто пишет в decays / weights / thresholds?
grep -rn "decay_override\|edge_gain\|weight_multiplier\|calibration" src/ | head
# Множественные места с feedback loops на одинаковую цель?
```

**Кейсы:** B4_Calibration loop (per-tick), LoopCalibration (per-loop Welford), category posteriors. Если все adapt одинаковую thing — overlap. Должны иметь disjoint scopes.

#### 4. Singletons + shared state

```bash
grep -rn "def get_global_\|_global_.*=\s*None\|_GLOBAL_" src/substrate/ src/process/ | head
```

**Pattern check:** lock-free shared mutable state? Daemon thread + Flask handlers writing to same singleton без lock = race potential.

#### 5. Dual feed paths (one signal → multiple writes)

```bash
# Найти случаи когда одно событие записывается в два места:
grep -B2 -A2 "self\..*\.feed\|update_personal" src/substrate/rgk.py | head -50
```

**Кейс:** в одном handler — `self.agency.feed(ratio)` + `update_personal({"plan_completion_rate": ratio})`. Two-channel write на одно событие → maintenance burden.

#### 6. Function name duplicates (cross-module)

```bash
grep -rh "^def \|^    def " src/ --include="*.py" | grep -v __pycache__ | \
    sed 's/^[ ]*def \([a-z_][a-z0-9_]*\).*/\1/' | sort | uniq -c | \
    sort -rn | awk '$1 >= 3' | head -25
```

Найти names defined ≥3 раз. Кандидаты на consolidation:
- Utility функции (clamp, sigmoid, normalize) → `src/utils/`
- Method names (`_read_all`, `_append`, `_replay`) — обычно intentional pattern (per-store), не duplicate.

#### 7. Inline formula proliferation

```bash
# Inline copies utility-style выражений
grep -rn "max(0\.0, min(1\.0\|max(0, min(1" src/ --include="*.py" | wc -l
grep -rn "0\.5 \* (1 + math\.tanh\|1\.0 / (1\.0 + " src/ | wc -l
```

**Кейс todo-20:** 95 inline `max(0.0, min(1.0, ...))` clamps + 3 functionally identical utilities. Consolidate в `clamp01(x)` utility.

#### 8. Constants scattering

```bash
# Hardcoded values повторяющиеся в нескольких local definitions
grep -rn "= 0\.91\b\|= 0\.8\b\|stable_threshold\s*=" src/ --include="*.py" | head
# Сравнить с settings.json keys — есть ли setting НО hardcoded usage?
cat src/data/settings.json | python -c "import json,sys; print('\n'.join(json.load(sys.stdin)))"
```

**Кейсы:** `stable_threshold=0.8` 4× hardcoded; `threshold=0.91` hardcoded vs `neural_threshold` setting.

#### 9. Dead constants / misnamed live

```bash
# Constants declared в Decays/etc но never read
grep -rn "USER_.*\s*=\|class Decays" src/substrate/ema.py
# По каждому: count consumers
for k in USER_VALENCE_FEEDBACK USER_DOPAMINE_FEEDBACK; do
    count=$(grep -rn "$k" src/ --include="*.py" | grep -v __pycache__ | grep -v "def \|class " | wc -l)
    echo "$count $k"
done
```

**Кейс todo-20:** `USER_VALENCE_FEEDBACK` declared, never used. `USER_DOPAMINE_FEEDBACK` used, но имя устарело после Slice 0g (axis migrated, name leftover).

#### 10. Settings keys: declared vs consumed

```bash
keys=$(cat src/data/settings.json | python -c "import json,sys; print(' '.join(json.load(sys.stdin)))")
for k in $keys; do
    count=$(grep -rn "\"$k\"\|'$k'" src/ --include="*.py" | grep -v __pycache__ | wc -l)
    echo "$count $k"
done | sort -rn | head -25
```

Keys with `count=1` (только declaration в settings.json) = **dead settings**. Keys with count=2+ — consumed.

#### 11. Endpoint declared vs fetched

```bash
# Backend endpoints
grep -roh '@.*\.route("\([^"]*\)"' src/io/ | sed 's/.*route("//;s/"$//' | sort -u > /tmp/endpoints.txt
# Frontend fetches (string + template)
{ grep -roh "fetch(['\"][^'\"]*['\"]" static/js/ templates/ | sed 's/.*fetch(.//;s/.$//';
  grep -roh 'fetch(`[^`]*`' static/js/ | sed 's/fetch(`//;s/`$//' ; } | sort -u > /tmp/fetched.txt
# Diff (endpoints без fetch caller)
comm -23 <(sort /tmp/endpoints.txt) <(sort /tmp/fetched.txt | sed 's/[?].*//')
```

Filter known intentional (Lab page Lab, Forgotten-to-wire). Что осталось — кандидаты dead.

#### 12. Frontend duplicates

```bash
# Same helper defined в нескольких scopes
grep -n "function _briefActionHtml\|function _esc\|function _powerInit" static/js/assistant.js
# Count: defined vs used
grep -c "_briefActionHtml" static/js/assistant.js
```

**Кейс:** `_briefActionHtml` defined 3× (extract single, like `_briefItemsHtml` уже single).

#### 13. Detector signal kind overlap (probes)

```bash
# Все signal kinds emitted detectors:
grep -rn 'type="\|kind="' src/process/detectors.py | head -30
# Multiple detectors emit same kind?
grep -rn 'type="probe"\|type="surprise"\|type="alert"' src/process/detectors.py
```

**Open в todo-20 audit:** 5 probe detectors — trigger conditions disjoint? Mutual exclusion? Two surprise channels (text vs HRV) — consistent priority?

#### 14. Threading / concurrency

```bash
grep -rn "threading\.Thread\|RLock\|Lock(\|threading\.Lock" src/ --include="*.py"
```

Spot daemon threads + shared state writes. Check if writers of same singleton coordinate (lock / queue / actor).

---

## Output format

Findings → `roadmap.md § 🔧 Tech debt` table (numbered TDs). Each row:
- **Title** (короткая — что не так, в 5-10 слов)
- **Где** (file:line refs — exact pointers)
- **Plan** (один из patterns в Section 4 + estimate)

После scan'а — короткий **research log entry** в `roadmap.md § 🔬 Research notes`:
- Date + scope (subsystem или general)
- Что clean (single-source confirmed)
- Что recorded (TD numbers)
- Numbers: how many EMAs / detectors / endpoints / settings / etc.

---
