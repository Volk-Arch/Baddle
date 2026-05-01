# Crystal pass — cleanup plan

> **Status:** ✅ closed 2026-05-01 night. 18 commits + Polar BLE adapter
> side-quest. Net: planning −403 LOC, docs +10, src +207 (incl. Polar
> adapter +220), tests +232 (smoke +245). 661 passed, pyflakes 0.
>
> Этот файл сохраняется как **work plan reference + Methodology playbook**
> для будущих audit'ов или новых subsystem walks.
>
> **Pass-style:** chunked execution (2-3ч), priority order.
>
> **Где actionable items:** не здесь. Forgotten-to-wire UI / wave items / Slice 5b /
> tech debt — в [roadmap.md](roadmap.md). Slice 5 deferred архитектурные items —
> в [continuous-substrate.md](continuous-substrate.md). Этот файл = work plan для
> crystal pass'а + closed-pass summary.

---

## Progress

- ✅ **Pass 1 — Quick fixes** (commit `c0ae5cf` + `2285fd3`). Drift D1-D8 fixed; calibration-tasks.md absorbed; chat-history-trim-plan.md dropped; W14.6 stale `graph_routes.py` refs swept; Q1 partial-resolved note в roadmap.
- ✅ **Pass 2 — Routes audit + smoke tests** (commit `d134485`). 0 drops (per Igor: «не факт что dead — могли просто забыть подключить»). 11 routes без frontend usage классифицированы → 10 forgotten-to-wire (мигрированы в roadmap.md § 🔌 Forgotten-to-wire с UI sketches) + 3 debug helpers keep. Smoke tests `tests/test_routes_smoke.py` (registry guard, 5 tests).
- ✅ **Pass 3 — Roadmap cosmetic** (commit `4f45bad`). W6 routes table → 1-line pointer, W8 closed section dropped, Tier 2 strikethrough done items dropped, research notes длинные абзацы → bullets, Open углы Y1+Y4 dropped (closed в Pass 2). 467 → 428 LOC.
- ✅ **Pass 4 — Decisions** settled per Igor 2026-05-01: все 3 design docs в planning keep (`ui-split-plan.md` live, `workspace-design.md` keep — D10 + W14.9 (B), `card-branching-design.md` для Q5).
- ✅ **Pass 5.1 — sensors subsystem** (commits `e0e6cb0` + `75e3685` + `6744727` + `b0d0989`). Drop `adapters.py` (96 LOC dead); fix `manager._start_polar` silent fallback (Rule 10); revert `foundation.md` Polar status; sync `hrv-design.md` UserState→`_rgk.user`. **Bonus side-quest:** real `PolarH10Adapter` implementation (`src/sensors/polar_reader.py` через `bleak + bleakheart` — adapted из Igor's working code). Adaptive baseline + 4-zone chart + event compression spec → roadmap.
- ✅ **Pass 5.2 — storage subsystem** (commits `8ae9a4c` + `e0494f7`). Migrate `prime_directive.py` + `checkins.py` на `JsonlStore` primitive (2 dup paths, raw `open()` без primitive). Add `paths.PRIME_DIRECTIVE_FILE`. 4-row backward-compat audit: 3 wording cleanups (default args, UI/format contracts), 1 real fallback drop (`goals_store.py:246` `kind or "oneshot"` legacy fallback).
- ✅ **Pass 5.3 — process subsystem** (commit `cd8d7f0`). Drop `detect_low_energy = detect_low_capacity_heavy` alias + DETECTORS list update + tests rename. 4 wording cleanups: «backward-compat» → «UI/format contract preservation» в `_log_drop` jsonl format, `_bridges_for_status` shape, `low_energy_heavy` alert.type.
- ✅ **Pass 5.4 — substrate subsystem** (commits `191ea77` + `2047d43` strict break). Drop 3 dead parameter chains (`_UserAxisProjection.feed(decay_override)`, `rollover_day(hrv_recovery)` chain через user_dynamics + UserState + `io/state._ensure_daily_reset` (drop `rec` calculation), `_log_decision(mode_id, hrv_recovery)`). Drop ach/gaba defaults в `user_state_map`. Strict break per Igor: drop graceful defaults в `load_freeze/load_system/load_user` (~12 required scalars + dicts → `d["X"]` direct, raise KeyError на partial dump). `horizon._from_dict` → conditional skip if section missing. Drop `test_load_user_legacy_dump_keeps_priors`. Personal posteriors / hrv stay graceful (Rule 9 § Cold start prior + runtime variability — не legacy compat).
- ✅ **Pass 5.5 — memory subsystem + D10 sync** (commit `4e60aeb`). `docs/workspace.md` дополнен разделом «API живой реализации» — 12 public funcs table + W14.9 lazy LTM recall queue subsection + constants reference (PUSH_KINDS, COUNTER_WAVE_PENALTY=0.3, DEFAULT_TTL_SECONDS=3600, THRESHOLD_SIMILAR_CANDIDATES=3, BRIDGE_KINDS) + push-mute mechanic + night cycle integration pointer. Wording cleanup в `graph_logic.py` + `graph_store.py`: «backward-compat / legacy» → «schema migration» (legitimate schema upgrade на read для существующих graph.json files).
- ✅ **Pass 5.6 — io non-routes + chat** (commit `c4797cf`). Almost clean post Pass 5.4. `chat/history.py:72` `_migrate_intro_into_card` docstring «Legacy:» → «Schema migration:». 1-line fix.
- ✅ **Pass Final — crystallization** (this commit). MEMORY.md «Recent state pointer» → «v1 stable foundation / crystal pass closed». 18 commits aggregate (planning −403 LOC, src +207 incl. Polar adapter, docs +10 incl. workspace.md API ref, tests +232 incl. smoke).

---

## Remaining passes

### Pass 5.2 — `src/storage/` (~2ч)

Subsystem audit: `tasks.py`, `calibration.py` (post Slice 0e), `goals_store.py`, `recurring.py`, `plans.py`, `activity_log.py`, `jsonl_store.py`, `state_graph.py`, `prime_directive.py`, `user_profile.py`, `checkins.py`. Cross-ref с `docs/ontology.md` + `docs/storage.md` + `docs/task-tracker-design.md`. Найти dup paths, dead helpers, drift, anchor tests.

### Pass 5.3 — `src/process/` (~2-3ч)

Detectors (21 — verify all wired), bookkeeping, night_cycle, signals (recently touched в Slice 5 Phase C / Rule 10), suggestions, dmn_runners, cognitive_loop. Cross-ref с `docs/architecture-rules.md § Правило 1` + `docs/dmn-scout-design.md` + `docs/alerts-and-cycles.md`.

### Pass 5.4 — `src/substrate/` (~1.5ч)

Recently refactored под Slice 0 — light pass. `rgk.py` orphan helpers post-collapse, `personal_state.py`, `user_state.py` (UserState shim — W10 candidate), `user_state_map.py`, `horizon.py`, `modes.py`. Cross-ref `docs/rgk-spec.md` + `docs/neurochem-design.md` + `docs/horizon-design.md`.

### Pass 5.5 — `src/memory/` + D10 (~2-3ч)

Workspace primitive + graph_logic + consolidation + state_graph + graph_store. **D10:** `docs/workspace.md` под живую имплементацию (workspace.add accumulating + commit path + select + cross-processing). Cross-ref `planning/workspace-design.md` (W14 closed history) + `docs/workspace.md` (live arch) + `docs/episodic-memory.md` + `docs/thinking-operations.md`.

### Pass 5.6 — `src/io/` (без routes) + `src/chat/` (~1ч)

`io/state.py`, `io/graphs/`, остальные io non-routes. `chat/commands.py`, `chat/history.py`, `chat/routes.py`. Cross-ref `docs/closure-architecture.md`. Quick.

### Pass Final — Crystallization (~1ч)

- MEMORY.md «Recent state» pointer на «v1 stable / crystal pass closed»
- Optional `docs/CHANGELOG.md` summarizing waves для onboarding

---

## Methodology — как искать + как решать

Каждый subsystem pass следует этому workflow.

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

Скан docs на: stale file paths (после W14.6 split — `graph_routes.py` → `io/routes/graph.py`), устаревшие counts (правил, осей, детекторов), описания старых форм fields/parameters.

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
| Default arg `def fn(x=0.5)` где caller volnует enable feature | **Default for convenience** | Keep, wording cleanup (не «backward-compat») |
| `try: ... except: ...` на actual runtime exception | **Defensive resilience** | Keep, Rule 10 § exception |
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
5. `io/state.py` уже имеет try/except wrapping load_user — старые saves graceful skip с error log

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

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
```

Per-row commit message — **must explain rationale**, не просто action. Future-Igor / future-session должен понять «почему drop, почему keep».

### 7. Что делается inline во всех passes (без отдельного pass)

- Stale ссылки fix (как находим)
- Header counts (правила N, axes M) в touched файлах
- Pyflakes warnings в touched файлах
- Test anchors → drop при concept refactor

---

## Что точно НЕ делается в crystal pass

- Implementation новых фич (Power inputs UI, Task progress live tracking, adaptive RMSSD baseline, event-based HRV compression, Slice 5b adaptive weights, Slice 0g+) — после crystal, в roadmap
- B2C / EN i18n — wait for use case
- Forgotten-to-wire UI panels — в roadmap, opportunistic

---

## Total estimate

| Pass | Effort | Status |
|---|---|---|
| 1 — Quick fixes | 2ч | ✅ |
| 2 — Routes audit + smoke | 2ч | ✅ |
| 3 — Roadmap cosmetic | 1ч | ✅ |
| 4 — Decisions | — | ✅ |
| 5.1 — sensors + Polar adapter | 3ч | ✅ |
| 5.2 — storage | 2ч | ✅ |
| 5.3 — process | 1.5ч | ✅ |
| 5.4 — substrate (+ strict break) | 2ч | ✅ |
| 5.5 — memory + D10 | 2ч | ✅ |
| 5.6 — io non-routes + chat | 0.5ч | ✅ |
| Final — crystallization | 0.5ч | ✅ |

**Total:** ~17ч за один день (todo-19 evening + night).

**~5-6 chunked sessions remaining.**
