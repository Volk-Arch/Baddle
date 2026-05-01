# Crystal pass — cleanup plan

> **Status:** crystal pass в процессе (started 2026-05-01).
> **Цель:** docs ↔ code synced, dup paths удалены, open questions явно
> data-blocked. Не «v1 release» — кристаллизация архитектуры перед открытым review.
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
- 🔍 **D10 (live finding):** `docs/workspace.md` не отражает живую имплементацию workspace primitive. Пройдём в Pass 5.5 (`src/memory/`).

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

## Что делается inline во всех passes

- Stale ссылки fix (как находим)
- Header counts (правила N, axes M) в touched файлах
- Pyflakes warnings в touched файлах
- Test anchors → drop при concept refactor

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
| 5.5 — memory + D10 | ~2-3ч | next |
| 5.6 — io non-routes + chat | ~1ч | |
| Final | 1ч | |

**~5-6 chunked sessions remaining.**
