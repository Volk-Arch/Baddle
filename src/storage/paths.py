"""Единый источник путей ко всем runtime-файлам.

Все runtime-данные живут под `data/` (кроме `graphs/main/` — граф мыслей,
state_graph, archive). Код ship-with-defaults там где нужно — см. ui.py.
"""
import logging
from pathlib import Path

log = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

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
THROTTLE_DROPS_FILE   = DATA_DIR / "throttle_drops.jsonl"  # когда proactive check
                                                           # детектил сигнал но
                                                           # throttle заблокировал
PRIME_DIRECTIVE_FILE  = DATA_DIR / "prime_directive.jsonl"  # sync_error EMA лог

# ── UI defaults (персистентные, но перезаписываемые; см. ui.py fallback) ──
ROLES_FILE            = DATA_DIR / "roles.json"
TEMPLATES_FILE        = DATA_DIR / "templates.json"


def ensure_data_dir() -> Path:
    """Создаёт `data/` если не существует. Возвращает путь."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR
