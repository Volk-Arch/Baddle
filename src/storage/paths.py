"""Единый источник путей ко всем runtime-файлам.

Все runtime-данные живут под `data/` (кроме `graphs/main/` — граф мыслей,
state_graph, archive). Код ship-with-defaults там где нужно — см. ui.py.
"""
import logging
from pathlib import Path

log = logging.getLogger(__name__)


# `__file__` = src/storage/paths.py → .parent = src/storage → .parent.parent
# = src → .parent.parent.parent = repo root. Fix 2026-05-06: до ebe8d60
# (W18 cleanup) paths.py жил в `src/paths.py` и .parent.parent был корректен;
# при move в storage/ глубина не пересчитана → DATA_DIR ушёл в src/data/,
# рождая 2-storage split (root data/ + src/data/). Аналогично graphs/.
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
GRAPHS_DIR = PROJECT_ROOT / "graphs"

# ── Runtime data (per-person, не shared между юзерами) ─────────────────
SETTINGS_FILE         = DATA_DIR / "settings.json"
USER_STATE_FILE       = DATA_DIR / "user_state.json"
USER_PROFILE_FILE     = DATA_DIR / "user_profile.json"
GOALS_FILE            = DATA_DIR / "goals.jsonl"
ACTIVITY_FILE         = DATA_DIR / "activity.jsonl"
CHECKINS_FILE         = DATA_DIR / "checkins.jsonl"
PATTERNS_FILE         = DATA_DIR / "patterns.jsonl"
PLANS_FILE            = DATA_DIR / "plans.jsonl"
TASKS_FILE            = DATA_DIR / "tasks.jsonl"
CHAT_HISTORY_FILE     = DATA_DIR / "chat_history.jsonl"
SENSOR_READINGS_FILE  = DATA_DIR / "sensor_readings.jsonl"
HRV_EVENTS_FILE       = DATA_DIR / "hrv_events.jsonl"  # event-compressed HRV log
                                                          # (raw RR в RAM only)
THROTTLE_DROPS_FILE   = DATA_DIR / "throttle_drops.jsonl"  # когда proactive check
                                                           # детектил сигнал но
                                                           # throttle заблокировал
PRIME_DIRECTIVE_FILE  = DATA_DIR / "prime_directive.jsonl"  # sync_error EMA лог
TOOL_PICKER_AUDIT_FILE = DATA_DIR / "tool_picker_audit.jsonl"  # picker decisions for drift detection
DETECTOR_ARCHETYPES_FILE = DATA_DIR / "detector_archetypes.jsonl"  # phase snapshots при detector firings (archetype pilot)

# ── UI defaults (персистентные, но перезаписываемые; см. ui.py fallback) ──
ROLES_FILE            = DATA_DIR / "roles.json"
TEMPLATES_FILE        = DATA_DIR / "templates.json"


def ensure_data_dir() -> Path:
    """Создаёт `data/` если не существует. Возвращает путь."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR
