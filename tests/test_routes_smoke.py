"""Routes smoke — registry-level coverage (Pass 2 / Y1).

Не actual HTTP roundtrip — verify что Flask blueprints зарегистрированы
+ все expected routes присутствуют в `app.url_map`. Lightweight gate:

- Кто-то случайно удалил route → test fails
- Blueprint registration сломан / import-time error → test fails
- Route переименован без обновления callers → test fails (route в expected
  list missing)

Не покрывает:
- Behavior (HTTP status / response shape) — тестируется отдельными
  feature tests (test_tasks_routes / test_assist_recall / etc.)
- Frontend usage matching — Crystal pass 2026-05-01 audit (git log
  `Pass 2`); forgotten-to-wire backlog в planning/roadmap.md §
  🔌 Forgotten-to-wire.

При добавлении новой route: добавить URL в EXPECTED_ROUTES внизу.
При намеренном удалении: убрать из EXPECTED_ROUTES + delete handler.
"""
import pytest
from flask import Flask

from src.io.routes import assistant_bp
from src.io.routes.graph import graph_bp


@pytest.fixture(scope="module")
def app():
    a = Flask(__name__)
    a.register_blueprint(assistant_bp)
    a.register_blueprint(graph_bp)
    return a


@pytest.fixture(scope="module")
def registered_rules(app):
    return {r.rule for r in app.url_map.iter_rules()}


# ── Expected routes — single source of truth ───────────────────────────────
#
# Группировка по blueprint / domain. URL pattern with <var> matches Flask
# rule format. При changes — обновить эту константу.

EXPECTED_ROUTES = {
    # TD #8 (todo-21): /chat/send, /chat/reset, /chat/history dropped с
    # Lab chat. Single chat — main UI sub-tab через /assist/*.

    # assistant_bp / chat (assist/* + loop/*)
    "/assist",
    "/assist/status",
    "/loop/start",
    "/loop/stop",
    "/loop/status",
    "/assist/feedback",
    "/assist/camera",
    "/assist/state",
    "/assist/history",
    "/assist/prime-directive",
    "/assist/bookmark",
    "/assist/recall",
    "/assist/chat/history",
    "/assist/chat/append",
    "/assist/chat/clear",

    # assistant_bp / tool_picker (W19, todo-22)
    "/tools/list",

    # assistant_bp / briefings
    "/assist/morning",
    "/assist/weekly",
    "/assist/alerts",

    # assistant_bp / activity
    "/activity/active",
    "/activity/start",
    "/activity/stop",
    "/activity/today",
    "/activity/history",
    "/activity/update",
    "/activity/delete",

    # assistant_bp / transfer
    "/analogy/answer",
    "/feedback/refine",

    # assistant_bp / profile
    "/profile",
    "/profile/add",
    "/profile/remove",
    "/profile/context",
    "/profile/learn",

    # assistant_bp / goals
    "/goals",
    "/goals/stats",
    "/goals/add",
    "/goals/instance",
    "/goals/violation",
    "/goals/confirm-draft",
    "/goals/recurring",
    "/goals/constraints",
    "/goals/complete",
    "/goals/abandon",
    "/goals/postpone",
    "/goals/solved",
    "/goals/solved/<snapshot_ref>",

    # assistant_bp / tasks
    "/tasks/add",
    "/tasks/suggest-power",
    "/tasks/<tid>/schedule",
    "/tasks/<tid>/start",
    "/tasks/<tid>/done",
    "/tasks/<tid>/defer",
    "/tasks/<tid>/abandon",
    "/tasks/<tid>/complexity",
    "/tasks/<tid>/estimates",
    "/tasks/<tid>/goals",

    # assistant_bp / briefings (yesterday recap, LLM-on-demand only — GET
    # endpoint dropped 2026-05-04 TD #34, не fetched frontend'ом)
    "/briefings/yesterday-summary",

    # assistant_bp / precision profile (4F + syndrome anchors)
    "/precision/profile",
    "/precision/onboarding",
    "/tasks",
    "/tasks/backlog-for-day",

    # assistant_bp / checkins
    "/checkin",
    "/checkin/latest",
    "/checkin/history",

    # assistant_bp / plans
    "/plan/today",
    "/plan/add",
    "/plan/complete",
    "/plan/skip",
    "/plan/delete",

    # assistant_bp / misc
    "/patterns",
    "/patterns/run",
    "/graph/assist",
    "/assist/decompose",
    "/sensor/readings",
    "/sensor/aggregate",
    "/sensor/events",
    "/debug/alerts/trigger-all",

    # graph_bp / graph (lab + bayes + studio)
    "/graph/reset",
    "/graph/think",
    "/graph/recalc",
    "/graph/add",
    "/graph/remove",
    "/graph/confidence",
    "/graph/link",
    "/graph/collapse",
    "/graph/sync",
    "/graph/expand",
    "/graph/elaborate",
    "/graph/studio/generate",
    "/graph/studio/apply-rephrase",
    "/graph/studio/apply-child",
    "/graph/smartdc",
    "/graph/pump",
    "/graph/horizon-params",
    "/graph/compare",
    "/graph/bayes-estimate-prior",
    "/graph/bayes-estimate",
    "/graph/bayes-suggest",
    "/graph/horizon-feedback",
    "/graph/self",
    "/graph/self/similar",
    "/graph/brainstorm-seed",
    "/graph/render-node",
    "/graph/consolidate",
    "/graph/synthesize",
    "/graph/tick",
    "/graph/set-type",
    "/graph/add-evidence",
    "/graph/navigate",
    "/graph/walk",
    "/graph/actions-timeline",
    "/graph/list",
    "/graph/save",
    "/graph/load",
    "/graph/delete",

    # graph_bp / hrv (lives в graph.py)
    "/hrv/start",
    "/hrv/stop",
    "/hrv/status",
    "/hrv/metrics",
    "/hrv/calibrate",
    "/hrv/simulate",

    # wave_engine diagnostics (Phase 1 observability) + dashboard (Phase 3)
    # + sleep cycle consolidation (REM-style replay, F1 architectural extension)
    "/wave/state",
    "/wave/save",
    "/wave/memory",
    "/wave/events",
    "/wave/phases",
    "/wave/w_thumbnail",
    "/wave/dashboard",
    "/wave/consolidate",
    "/wave/thoughts",
    "/wave/rollout",
    "/wave/idle/start",
    "/wave/idle/stop",
    "/wave/idle/status",
    "/wave/voluntary",
    "/wave/reset",
    "/wave/spontaneous-now",
}


# ── Tests ──────────────────────────────────────────────────────────────────


def test_blueprints_registered(app):
    """2 blueprint'а — assistant_bp, graph_bp — registered без ошибок.
    TD #8: chat_bp dropped с Lab chat removal."""
    bp_names = set(app.blueprints.keys())
    assert "assistant" in bp_names
    assert "graph" in bp_names


def test_no_duplicate_rules(app):
    """Один URL не должен быть зарегистрирован под двумя handler'ами."""
    rule_strs = [r.rule for r in app.url_map.iter_rules()]
    duplicates = {r for r in rule_strs if rule_strs.count(r) > 1}
    # Flask автоматически добавляет /static/<path:filename> — это normal,
    # but у нас blueprint может зарегистрироваться дважды если import boilerplate
    # сломан. Allow только static.
    duplicates.discard("/static/<path:filename>")
    assert not duplicates, f"Duplicate routes registered: {duplicates}"


def test_all_expected_routes_registered(registered_rules):
    """Все routes из EXPECTED_ROUTES присутствуют в app.url_map."""
    missing = EXPECTED_ROUTES - registered_rules
    assert not missing, (
        f"{len(missing)} expected route(s) missing from registry: "
        f"{sorted(missing)}"
    )


def test_no_unexpected_routes(registered_rules):
    """Все registered routes (кроме static) присутствуют в EXPECTED_ROUTES.

    Если этот тест fails при добавлении новой route — добавить её URL в
    EXPECTED_ROUTES (single source of truth для smoke layer).
    """
    actual = {r for r in registered_rules if r != "/static/<path:filename>"}
    extra = actual - EXPECTED_ROUTES
    assert not extra, (
        f"{len(extra)} route(s) registered but not in EXPECTED_ROUTES "
        f"(add to constant or remove handler): {sorted(extra)}"
    )


def test_expected_route_count():
    """Sanity: ~117-135 routes ожидаются. Обновлять при добавлении/удалении."""
    # Floor — лень обновлять при каждой добавке; ceiling — flag когда что-то
    # внезапно появилось без ожидания.
    assert 100 <= len(EXPECTED_ROUTES) <= 140, (
        f"Unexpected EXPECTED_ROUTES count: {len(EXPECTED_ROUTES)} "
        f"(adjust bounds if intentional)"
    )
