"""Baddle Cognitive Loop — один когнитивный контур с NE-бюджетом.

Объединяет бывший Watchdog + точку входа /graph/tick в одну структуру.

Фоновая активность разнесена по временным шкалам:
  • DMN 10 min       — continuous pump (не сохраняет, только предлагает)
  • State-walk 20 min — эпизодическая память через state_graph similarity
  • Night cycle 24 h — единый ночной проход:
      1. Scout pump+save (persistent bridge)
      2. REM emotional (эпизоды с высоким |rpe| → pump их content)
      3. REM creative (close-in-embedding + far-in-path → manual_link)
      4. Consolidation (прунинг + архив state_graph)
Foreground вход:
  • tick_foreground() — /graph/tick ping, координация через shared timestamp

NE-бюджет:
  norepinephrine > 0.55          → юзер активен, фон на паузе
  Последний foreground < 30s     → недавно была работа, фон не лезет
  PROTECTIVE_FREEZE              → только decay, никаких новых действий

Design: poll-based, non-blocking. UI дёргает /assist/alerts чтобы увидеть
накопленные инсайты.
"""
import threading
import time
import logging
import random
from typing import Optional, Tuple

from ..memory.graph_logic import _graph
from ..substrate.horizon import get_global_state, PROTECTIVE_FREEZE
# NOTE: get_user_state удалён в W5; используем get_global_state().rgk напрямую
from .signals import Signal, Dispatcher
from .nand import NEURAL_THRESHOLD, STABLE_THRESHOLD
from .bookkeeping import BookkeepingMixin
from .dmn_runners import DMNRunnersMixin
from .night_cycle import NightCycleMixin
from .briefings import (
    _BRIEFING_SECTIONS,
    _bridges_for_status,
    _last_bridge_for_status,
)
from ..utils import clamp01

log = logging.getLogger(__name__)


# ── Module-level constants (W13 audit cleanup) ──────────────────────────

# DMN sampling temperature: T_baseline − dopamine, clamped at T_min.
# DA=0 → T=baseline (flat softmax, broader exploration);
# DA=1 → T=min (sharp softmax, top-pair concentration).
DMN_TEMP_MIN = 0.1
DMN_TEMP_BASELINE = 1.1

# Slice 4 (Rule 8): silence severity = continuous score, не discrete buckets.
# Anchors 0.2 / 0.55 / 0.85 — centers of 3 zones для proximity-weighted
# fallback template selection (см. _select_silence_fallback). LLM prompt
# получает continuous score numerically.
_SILENCE_ANCHOR_SIGMA = 0.15

# Adaptive sleep factor: TICK_INTERVAL × max(MIN, BASE − ne).
# NE=0 (quiet) → factor=BASE (медленнее), NE=1 (high) → factor=MIN (чаще).
ADAPTIVE_TICK_MIN_FACTOR = 0.5
ADAPTIVE_TICK_BASE_FACTOR = 1.2

def _uncertainty_from_confidence(conf: float) -> float:
    """Peak-at-0.5 uncertainty curve: confidence=0 или 1 → 0; confidence=0.5 → 1.

    Используется для curiosity ranking (untouched + uncertain → высший relevance).
    """
    return 1.0 - abs(conf - 0.5) * 2.0


def _find_distant_pair(nodes: list) -> Optional[Tuple[int, int]]:
    """Intrinsic pull — dopamine-modulated curiosity вместо случайного pivot.

    score(a, b) = novelty(a, b) · relevance(a) · relevance(b)

        novelty(a, b)  = distinct(emb_a, emb_b) — дистанция между идеями
        relevance(n)   = recency(n) · uncertainty(n) — недавно тронутое +
                         непроверенное (confidence около 0.5)

    Выбор пары: softmax по score с температурой T = 1.1 − dopamine.
    Высокий dopamine → резкий argmax (любопытство ведёт в самую новую связь).
    Низкий dopamine → мягкое распределение (ангедония, выбор ближе к рандому).

    Ограничение O(K²): берём top-K по relevance (K=20), пары только среди них.
    """
    from ..substrate.distinct import distinct
    from datetime import datetime, timezone
    import math
    import numpy as np

    # Filter candidates: active hypothesis/thought nodes with embeddings.
    # TD #17 asymmetric: closed nodes остаются в pool как passive target
    # (свежая нода может «вспомнить» прошлую closed сессию через bridge),
    # но pair (closed, closed) исключается ниже — закрытая мысль не должна
    # сама с собой запускать фоновое раздумье без свежего seed.
    candidates = []
    for i, n in enumerate(nodes):
        if n.get("depth", 0) < 0:
            continue
        if n.get("type") not in ("hypothesis", "thought"):
            continue
        if not n.get("embedding"):
            continue
        candidates.append(i)

    # Need at least one non-closed для valid pair (active seed required).
    if not any(not nodes[i].get("closed") for i in candidates):
        return None

    if len(candidates) < 2:
        return None

    def _recency(ts_iso) -> float:
        if not ts_iso:
            return 0.5
        try:
            ts = datetime.fromisoformat(str(ts_iso).replace("Z", "+00:00"))
            hours = (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0
            return float(math.exp(-max(0.0, hours) / 24.0))   # e-decay, half-life ≈ 17ч
        except Exception:
            return 0.5

    def _relevance(node) -> float:
        # Недавно тронутая нода + неочевидная (confidence около 0.5 = макс любопытство)
        r = _recency(node.get("last_accessed") or node.get("created_at"))
        uncertainty = _uncertainty_from_confidence(node.get("confidence", 0.5))
        return 0.5 * r + 0.5 * uncertainty

    relevance = {i: _relevance(nodes[i]) for i in candidates}

    # Top-K по relevance — O(n log n) вместо полного O(n²) перебора
    K = min(20, len(candidates))
    top_k = sorted(candidates, key=lambda i: relevance[i], reverse=True)[:K]

    # Compute pair scores (O(K²))
    scores = []
    for ii in range(len(top_k)):
        for jj in range(ii + 1, len(top_k)):
            i, j = top_k[ii], top_k[jj]
            # TD #17 asymmetric: pair (closed, closed) исключается. At least
            # one из двух — fresh seed (one closed как passive recall ok).
            if nodes[i].get("closed") and nodes[j].get("closed"):
                continue
            emb_a = np.array(nodes[i]["embedding"], dtype=np.float32)
            emb_b = np.array(nodes[j]["embedding"], dtype=np.float32)
            if emb_a.size == 0 or emb_b.size == 0:
                continue
            novelty = float(distinct(emb_a, emb_b))
            score = novelty * relevance[i] * relevance[j]
            scores.append((i, j, score))

    if not scores:
        return None

    # Dopamine → sampling temperature
    try:
        dopamine = float(get_global_state().rgk.system.gain.value)
    except Exception:
        dopamine = 0.5
    T = max(DMN_TEMP_MIN, DMN_TEMP_BASELINE - dopamine)   # DA=0 → T=base (flat); DA=1 → T=min (sharp)

    score_vec = np.asarray([s[2] for s in scores], dtype=np.float64)
    score_vec = score_vec / T
    score_vec -= score_vec.max()                 # числовая стабильность softmax
    probs = np.exp(score_vec)
    total = float(probs.sum())
    if total <= 0 or not np.isfinite(total):
        pick = random.randrange(len(scores))
    else:
        probs /= total
        pick = int(np.random.choice(len(scores), p=probs))
    return (scores[pick][0], scores[pick][1])


class CognitiveLoop(BookkeepingMixin, DMNRunnersMixin, NightCycleMixin):
    """Singleton: один фоновый контур + foreground tick entry."""

    # Интервалы в секундах
    DMN_INTERVAL = 600                # 10 минут между DMN continuous (content pump)
    STATE_WALK_INTERVAL = 20 * 60     # 20 минут между эпизодическими запросами к state_graph
    NIGHT_CYCLE_INTERVAL = 24 * 3600  # раз в сутки: Scout + REM + Consolidation единым блоком
    BRIEFING_INTERVAL = 20 * 3600     # раз в ~сутки: утренний briefing (< чем night чтобы не совпадать)
    HRV_PUSH_INTERVAL = 15            # каждые 15с синхронизируем HRV → rgk.user/aux
    TICK_INTERVAL = 60                # частота бэкграунд-проверок
    FOREGROUND_COOLDOWN = 30          # после юзер-тика DMN ждёт столько секунд
    DEFAULT_WAKE_HOUR = 7             # если profile.context.wake_hour не задан
    GRAPH_FLUSH_INTERVAL = 120        # каждые 2 мин — auto-save графа на диск
                                      # (nodes + embeddings) чтобы рестарт не терял данные
    # Phase C: LOW_ENERGY_THRESHOLD удалена — gate теперь через capacity_zone.
    HEAVY_MODES = ("dispute", "tournament", "bayes", "race", "builder", "cascade", "scales")

    # Plan reminders: push-alert за N min до planned events
    PLAN_REMINDER_MINUTES = 10        # за сколько минут до события пушить
    RECURRING_LAG_MIN = 1                    # alert когда отстаём ≥1 instance

    # Observation suggestions: раз в сутки собираем draft-карточки из
    # patterns / checkins / stress-зон. Юзер видит в alerts, может
    # подтвердить создание recurring/constraint или отклонить.
    SUGGESTIONS_CHECK_INTERVAL = 24 * 3600   # раз в сутки
    SUGGESTIONS_MAX_PER_DAY = 2              # не спамить карточками

    # Evening retrospective: раз в сутки поздним вечером
    EVENING_RETRO_HOUR_OFFSET = 14    # wake_hour + 14h = typical 21:00

    # Heartbeat: сводный снапшот в state_graph для DMN/scout substrate
    HEARTBEAT_INTERVAL = 300          # раз в 5 мин — пишет single state_node со стримами
    COGNITIVE_LOAD_UPDATE_INTERVAL = 300  # раз в 5 мин — capacity load aggregate (Phase C)

    # Workspace hygiene: archive nodes которые прошли expires_at без commit'а.
    # 10 мин — без него scope='workspace' накапливаются вечно (W14.5+ для
    # accumulate=True источников будет это критично).
    WORKSPACE_CLEANUP_INTERVAL = 600

    # Workspace select cycle: периодический emit accumulating workspace
    # кандидатов через convergence rule. 5 мин — даёт time для cross-processing
    # (3+ similar → synthesize) и Counter-wave window.
    WORKSPACE_SELECT_INTERVAL = 300

    # DMN autonomous deep-research: когда юзер idle давно и есть open-goal,
    # запускаем реальный 3-step pipeline (brainstorm → elaborate → smartdc)
    # на одной цели. Реальная работа мозга в фоне, не просто pump-bridge.
    DMN_DEEP_INTERVAL = 30 * 60       # раз в 30 мин (реже обычного DMN)
    DMN_CONVERGE_INTERVAL = 60 * 60   # раз в час — полный autorun loop до STABLE
    DMN_CONVERGE_MAX_STEPS = 100      # глубокое исследование, не вечно
    DMN_CONVERGE_MAX_WALL_S = 15 * 60 # но не дольше 15 минут wall-time
    DMN_CONVERGE_STALL_WINDOW = 12    # если за 12 тиков ноды не выросли — стоп

    # NE gating
    NE_BASELINE = 0.3            # baseline к которому дрейфует NE
    NE_HIGH_GATE = 0.55          # выше — юзер активен, DMN не лезет
    NE_DECAY_PER_TICK = 0.05     # EMA decay в сторону baseline

    # REM параметры
    REM_RPE_THRESHOLD = 0.15          # |rpe| выше → эпизод эмоционально насыщен
    REM_EMO_MAX_PUMPS = 3             # максимум пампов эмоциональной фазы за ночь
    REM_CREATIVE_DIST_MAX = 0.2       # embedding близость для creative-merge
    REM_CREATIVE_PATH_MIN = 3         # BFS-дистанция чтобы считаться «далёкими»
    REM_CREATIVE_MAX_MERGES = 3       # сколько парадоксальных пар линковать за ночь

    # Agency update (OQ #2 — 5-я ось):
    AGENCY_UPDATE_INTERVAL = 60 * 60  # раз в час обновляем agency EMA

    # Action Memory closing (этап 3):
    ACTION_OUTCOMES_CHECK_INTERVAL = 5 * 60  # раз в 5 мин проходим open actions
    # Per-kind timeout (сек): через сколько после emit считаем outcome closed.
    # До timeout — ждём user-reaction. После — forced close с текущим state.
    ACTION_TIMEOUTS = {
        "sync_seeking":            30 * 60,       # 30 мин
        "dmn_bridge":              24 * 3600,     # 24 часа (увидит утром?)
        "scout_bridge":            24 * 3600,
    }
    ACTION_TIMEOUT_DEFAULT = 60 * 60              # 1 час если kind не в словаре

    # Active sync-seeking (resonance protocol механика #3):
    # Sync-seeking, low-energy, plan reminders, recurring lag — Phase B
    # вынесены в детекторы (см. src/detectors.py). Throttle/dedup делает
    # Dispatcher; константы тут больше не нужны.

    # Adaptive idle (resonance protocol механики #2 + #4 together):
    # Multiplier = 1 + combined_burnout × (IDLE_MULTIPLIER_MAX - 1)
    # применяется ко всем investigation-интервалам. `combined_burnout` это
    # max(display_burnout, user.burnout) из ProtectiveFreeze (см. neurochem.py):
    #   • conflict_accumulator — графовые конфликты (single feeder активирует Bayes-freeze)
    #   • silence_pressure — хроническое молчание юзера (таймер)
    #   • imbalance_pressure — EMA |rgk.project("user_state")["surprise"]| (predictive error)
    #   • user.burnout — usage fatigue (decisions_today + rejects)
    # Семантика UI: «Усталость Baddle» = display_burnout (без user).
    #
    # Параметры silence_pressure живут в `ProtectiveFreeze.SILENCE_RAMP_SECONDS`:
    #   • 7 суток без user-event → +1.0 (линейно)
    #   • 1 user event → -SILENCE_EVENT_DROP (~20 событий для восстановления)
    IDLE_MULTIPLIER_MAX = 10.0
    SILENCE_EVENT_DROP = 0.05                  # сколько снижает 1 user-event

    # Prime-directive recording: раз в час пишем sync_error EMA trend в
    # `data/prime_directive.jsonl`. Читается `/assist/prime-directive`
    # endpoint для валидации через 2 мес use (mean_slow падает = OK).
    PRIME_DIRECTIVE_INTERVAL = 3600            # 1 час между snapshot'ами

    # User surprise detection (OQ #7): HRV + text markers → event.
    # Throttle 5 мин — surprise-события редкие, не спамим граф.
    # Processed message tracking: не повторно анализируем одно сообщение
    # при каждой проверке.
    USER_SURPRISE_CHECK_INTERVAL = 300         # 5 мин
    HORIZON_FEEDBACK_INTERVAL = 300            # 5 мин — sync_err → precision

    def __init__(self):
        self.is_running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._last_dmn = 0.0
        self._last_state_walk = 0.0
        self._last_night_cycle = 0.0
        self._last_briefing = 0.0
        self._last_hrv_push = 0.0
        self._last_foreground_tick = 0.0
        self._last_graph_flush = 0.0
        self._last_activity_tick = 0.0  # для activity → energy cost
        self._activity_cost_carry = 0.0  # остаток < 0.1 между тиками (не терять копейки)
        # Phase B: per-detector throttle полей _last_low_energy_check,
        # _last_plan_reminder_check, _reminded_plan_keys, _last_recurring_check,
        # _notified_lag, _last_sync_seeking, _last_proactive_alert_ts удалены
        # — их роль берёт Dispatcher (budget + dedup_key + window_s).
        self._last_evening_retro_date: str = ""  # YYYY-MM-DD последнего ретро (используется detector'ом)
        self._last_touch_reset_date: str = ""    # YYYY-MM-DD последнего W12 touch reset
        self._last_heartbeat = 0.0
        self._last_dmn_deep = 0.0  # таймер DMN autonomous deep-research
        self._last_dmn_converge = 0.0  # таймер server-side tick-autorun до STABLE
        self._last_suggestions_check = 0.0  # таймер observation suggestions (compute throttle)
        self._last_agency_update = 0.0      # таймер agency EMA update
        self._last_cognitive_load_update = 0.0  # Phase C: cogload bookkeeping
        self._last_action_outcomes_check = 0.0  # таймер closing action outcomes
        self._last_prime_directive = 0.0    # таймер hourly prime_directive.jsonl записи
        self._last_user_surprise_check = 0.0  # таймер OQ #7 detector
        self._last_workspace_cleanup = 0.0    # таймер archive_expired (10 мин)
        self._last_workspace_select = 0.0     # таймер select+commit (5 мин)
        self._last_alerts_poll_ts = 0.0       # W14.5c cursor для /assist/alerts.
        # Реальная инициализация cursor'а — в `start()` через time.time(),
        # чтобы init unit-tests (без mocking time) не consume'или time.time
        # call. Cursor=0 acceptable пока сервер не started.
        self._last_analyzed_msg_ts: float = 0.0  # timestamp последнего проанализированного user-msg
        # Action Memory — per-kind storage для open actions:
        # {action_idx: recorded_ts}. Используется `_check_action_outcomes`.
        self._open_actions: dict[int, float] = {}
        # Bridge findings — committed actions в графе (action_kind ∈ BRIDGE_KINDS).
        # UI/briefing читают через workspace.list_recent_bridges (W14.5c-3).
        # _recent_bridges deque удалена.
        self._last_night_summary: Optional[dict] = None
        self._lock = threading.Lock()

        # Thinking-state: что система сейчас делает в фоне. UI читает через
        # /assist/state → рисует живой конус (dual cones для pump, pulse для
        # elaborate, freeze-overlay для protective_freeze). Формат:
        #   {"kind": "pump"|"elaborate"|"smartdc"|"scout"|"synthesize"|"idle",
        #    "started_at": ts, "detail": ...}
        self._thinking_state: dict = {"kind": "idle", "started_at": 0.0}

        # Adaptive idle state. silence_pressure / imbalance_pressure /
        # sync_error_ema_* живут в neurochem.ProtectiveFreeze (через
        # horizon.get_global_state().freeze). Здесь только timestamp
        # последнего loop tick чтобы считать dt для `_advance_tick`.
        self._last_loop_tick_ts = 0.0

        # Signal dispatcher — Phase B (2026-04-25). 13 детекторов в DETECTORS
        # collect signals → dispatcher решает emit/drop по urgency+budget+dedup.
        # См. правило 1 в docs/architecture-rules.md.
        # Slice 5: budget определяется per-call через `policy` от dominant
        # loop (см. policy_router.BUDGET_MAP). Dispatcher без своего budget.
        self._dispatcher = Dispatcher(
            window_s=3600.0,             # 1 час окно для budget + dedup
            critical_threshold=0.9,      # urgency≥0.9 bypass budget
        )

        # Slice 5 Phase B (2026-05-01): cache последнего loop engine snapshot.
        # _loop tick вычисляет activate_loops + select_dominant один раз
        # и кладёт сюда; bookkeeping._compute_prime_directive_snapshot
        # подхватывает в jsonl entry. Default None — до первого tick'а.
        self._latest_loop_activations: dict | None = None
        self._latest_dominant_loop: str | None = None

        # Phase 2 wave_engine integration — track последний tick из wave
        # emissions чтобы incremental fetch (не re-emit одни и те же).
        self._last_wave_tick: Optional[int] = None

    def set_thinking(self, kind: str, detail: Optional[dict] = None):
        """Отметить текущее тяжёлое действие (pump / elaborate / ...).
        UI polls /assist/state и рисует соответствующий cone-режим. Вызывать
        перед долгой операцией и clear_thinking() после.
        """
        self._thinking_state = {
            "kind": kind,
            "started_at": time.time(),
            "detail": detail or {},
        }

    def clear_thinking(self):
        self._thinking_state = {"kind": "idle", "started_at": time.time()}

    def get_thinking(self) -> dict:
        return dict(self._thinking_state or {"kind": "idle", "started_at": 0.0})

    # ── Action Memory: запись + closing ────────────────────────────────




    def _record_baddle_action(self, action_kind: str, text: str,
                                extras: Optional[dict] = None) -> Optional[int]:
        """Записать baddle-side action через workspace + запомнить в _open_actions.
        Returns idx или None при ошибке. Используется в proactive check'ах
        после успешного emit (DMN bridges, scout, converge synth).

        W14.5c-3: переключено на workspace.record_committed — unified emission
        path (chat msgs / alerts / bridges все идут через workspace primitive).
        committed_at field позволяет list_recent_bridges фильтровать по
        cursor, заменяя legacy _recent_bridges deque.
        """
        from ..memory import workspace
        idx = workspace.record_committed(
            actor="baddle", action_kind=action_kind,
            text=(text[:200] if text else action_kind),
            urgency=0.5,
            accumulate=False,
            extras=extras,
        )
        if idx is not None:
            self._open_actions[idx] = time.time()
        return idx

    # ── Adaptive idle (resonance protocol mechanics #2 + #4) ──────────

    def _get_rgk(self):
        """Helper: быстрый доступ к РГК через global state. Возвращает None
        если horizon недоступен (init race)."""
        try:
            return get_global_state().rgk
        except Exception:
            return None

    def _idle_multiplier(self) -> float:
        """1.0 при полном resonance, MAX при max combined burnout.

        Делегирует в `_rgk.combined_burnout(user_burnout)` — единый расчёт
        для UI и замедления циклов. Эмпатия: если юзер устал
        (decisions/rejects → `user.burnout`), Baddle тоже тише.
        """
        r = self._get_rgk()
        if r is None:
            return 1.0
        try:
            user_burnout = float(r.burnout.value)
        except Exception:
            user_burnout = 0.0
        combined = r.combined_burnout(user_burnout)
        return 1.0 + combined * (self.IDLE_MULTIPLIER_MAX - 1.0)

    def _register_user_event(self, reason: str = ""):
        """User-event (сообщение, foreground tick, ручная правка графа).
        Снижает `silence_press` на SILENCE_EVENT_DROP (не обнуляет).
        ~20 таких событий возвращают multiplier в 1.0 из максимума.
        """
        r = self._get_rgk()
        if r is None:
            return
        prev = r.silence_press
        r.add_silence(-self.SILENCE_EVENT_DROP)
        if prev > 0.001:
            log.info(f"[cognitive_loop] silence_pressure {prev:.3f} -> "
                     f"{r.silence_press:.3f} (event: {reason}, "
                     f"multiplier now {self._idle_multiplier():.2f}×)")

    def signal_user_input(self):
        """Публичный вход: юзер написал сообщение / дёрнул tick / открыл карточку.
        Вызывается из /assist/chat/append, tick_foreground и других
        user-initiated endpoints.
        """
        self._register_user_event(reason="user_input")

    def _advance_tick(self):
        """Единый time-based update всех feeders ProtectiveFreeze + self-prediction.

        За один проход:
          • silence_pressure += dt / SILENCE_RAMP_SECONDS   (таймер тишины)
          • imbalance_pressure EMA ← max всех 4 PE-каналов  (Friston-aggregate)
          • sync_error_ema_fast EMA ← current sync_error     (для sync-seeking)
          • sync_error_ema_slow EMA ← current sync_error     (для prime-directive)
          • neuro.tick_expectation()                         (self-baseline Baddle)
          • user.tick_expectation() уже вызван из update_from_* обёрток

        4 источника imbalance — агрегат через `r.combined_imbalance()` API
        (см. docstring там). Все EMA — time-constant based (независимы от
        tick frequency).
        """
        now = time.time()
        if self._last_loop_tick_ts <= 0:
            self._last_loop_tick_ts = now
            return
        dt = min(now - self._last_loop_tick_ts, 300.0)  # cap 5 мин на случай пауз
        self._last_loop_tick_ts = now
        if dt <= 0:
            return
        r = self._get_rgk()
        if r is None:
            return
        sync_err = 0.0
        combined_imbalance = 0.0
        try:
            gs = get_global_state()
            sync_err = float(gs.sync_error)
            gs.rgk.tick_s_pred()                          # Baddle self-prediction
            combined_imbalance = gs.rgk.combined_imbalance()  # max of 4 PE-каналов
        except Exception:
            pass
        r.p_tick(dt=dt, sync_err=sync_err, imbalance=combined_imbalance)

        # Counter-wave (Правило 7): R/C bit через гистерезис.
        try:
            r.user.update_mode(sync_err)
            gs.rgk.system.update_mode(combined_imbalance)
        except Exception as e:
            log.debug(f"[advance_tick] counter-wave update_mode failed: {e}")

        # Phase D Step 5b — 5-axis chem feeders.
        # System ACh: node-creation rate (cap 10/hour → 1.0). v1 proxy.
        # System GABA: freeze.active boolean + embedding_scattering proxy
        #   (recent_bridges count за час / 5 cap). Больше bridges = больше
        #   distributed attention = низкий damping. v1 proxy без embedding ops.
        # User GABA: derived from focus_residue (existing field).
        # User ACh не fed здесь — только при surprise boost (см. _check_user_surprise).
        # См. docs/neurochem-design.md «ACh+GABA feeders».
        try:
            from ..memory.graph_logic import nodes_created_within
            from ..memory import workspace
            rate = min(1.0, nodes_created_within(3600) / 10.0)
            gs.rgk.s_ach_feed(node_creation_rate=rate)
            recent_bridge_count = len(
                workspace.list_recent_bridges(since_ts=now - 3600.0, limit=20)
            )
            scattering = min(1.0, recent_bridge_count / 5.0)
            gs.rgk.s_gaba_feed(freeze_active=r.freeze_active,
                                embedding_scattering=scattering)
            r.u_gaba_feed()
        except Exception as e:
            log.debug(f"[advance_tick] phase_d feeders failed: {e}")

        # Focus residue естественное затухание: −0.05 за минуту покоя.
        try:
            r.u_focus_decay(dt)
        except Exception:
            pass



    def _throttled(self, attr: str, interval_s: float) -> bool:
        """True если пора бежать _check_*, иначе False. Пишет `now` в attr при True.

        Заменяет 12 одинаковых двустрочников вида:
            if now - self._last_X < self.X_INTERVAL: return
            self._last_X = now
        Теперь: `if not self._throttled("_last_X", self.X_INTERVAL): return`.
        """
        now = time.time()
        last = getattr(self, attr, 0.0) or 0.0
        if now - last < interval_s:
            return False
        setattr(self, attr, now)
        return True

    def _throttled_idle(self, attr: str, base_interval_s: float) -> bool:
        """То же что `_throttled`, но интервал умножается на `_idle_multiplier`.
        Используется для investigation-checks (DMN / converge / scout / night /
        cross-graph) — чем дольше рассинхрон, тем реже они идут. Юзер-events
        постепенно снижают рассинхрон → эти циклы снова частят.
        """
        effective = base_interval_s * self._idle_multiplier()
        return self._throttled(attr, effective)


    # ── Lifecycle ──────────────────────────────────────────────────────

    def start(self):
        if self.is_running:
            return
        self.is_running = True
        self._stop_event.clear()
        # Cursor для /assist/alerts — baseline = server start. Без этого
        # первый poll после рестарта returns historical workspace alerts
        # (старый morning_briefing / scout_bridges committed до restart).
        # Reset также в /assist/chat/clear endpoint.
        self._last_alerts_poll_ts = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="cognitive_loop")
        self._thread.start()
        log.info("[cognitive_loop] started")

    def stop(self):
        self.is_running = False
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    # ── Foreground entry (юзер-инициированный тик) ─────────────────────

    def tick_foreground(self,
                        threshold: float = NEURAL_THRESHOLD,
                        stable_threshold: float = STABLE_THRESHOLD,
                        force_collapse: bool = False,
                        max_meta: int = 2,
                        min_hyp: int = 5) -> dict:
        """Юзер дёрнул /graph/tick → единый tick_emergent на текущем графе.

        Записываем timestamp в shared state чтобы background DMN не полез
        следующие FOREGROUND_COOLDOWN секунд.
        """
        from .nand import tick_emergent
        from ..memory.graph_logic import _compute_edges

        self._last_foreground_tick = time.time()
        # Юзер тикнул руками → снижаем silence_pressure (user-event)
        self._register_user_event(reason="foreground_tick")
        nodes = _graph["nodes"]
        edges = _compute_edges(nodes, threshold)
        result = tick_emergent(
            nodes, edges, _graph,
            threshold=threshold,
            stable_threshold=stable_threshold,
            force_collapse=force_collapse,
            max_meta=max_meta,
            min_hyp=min_hyp,
            user_initiated=True,
        )
        # Wave engine observes nand action — learn correlations между
        # graph thinking decisions и resonator state (Phase 2 step 4).
        try:
            from ..wave_engine.bridge import WaveBridge
            WaveBridge.get().observe_thinking_action(result)
        except Exception as _wave_e:
            log.debug(f"[cognitive_loop] wave nand observe failed: {_wave_e}")
        return result

    # ── Background loop ────────────────────────────────────────────────

    def _loop(self):
        """Main loop body. Phase B (2026-04-25):

        1. Feeders (advance_tick, NE homeostasis)
        2. Build DetectorContext, iterate DETECTORS, collect Signals
        3. Dispatcher.dispatch() → emitted alerts
        4. _emit_alert(sig, now) для каждого emitted (workspace.add/record_committed)
        5. Bookkeeping checks (action_outcomes, hrv_push, heartbeat,
           agency_update, activity_cost, graph_flush, user_surprise,
           prime_directive_record) — НЕ alert-emitting, остаются методами
        6. Adaptive sleep по NE

        DMN gate (frozen/ne_quiet/idle_enough) считается в build_detector_context
        и попадает в `ctx.dmn_eligible`. DMN-эвристические детекторы
        (dmn_bridge, dmn_deep, dmn_converge, state_walk, night_cycle) сами
        проверяют ctx.dmn_eligible в первой строке.
        """
        from .detectors import DETECTORS, build_detector_context

        while self.is_running and not self._stop_event.is_set():
            try:
                state = get_global_state()
                now = time.time()

                # 0. Adaptive idle + prime-directive feeders. Один проход
                # обновляет silence_pressure, imbalance_pressure (EMA |PE|),
                # sync_error_ema_{fast,slow}.
                self._advance_tick()

                # 1. NE homeostasis (decay toward baseline)
                state.rgk.s_ne_decay(self.NE_DECAY_PER_TICK, self.NE_BASELINE)

                # 2. Build context once, iterate detectors.
                # Phase 3 D: detectors в `DEPRECATED_DETECTORS` set skipped;
                # их wave-driven replacements run после loop (см. шаг 2.6).
                from ..wave_engine.config import DEPRECATED_DETECTORS
                from ..wave_engine.detector_replacements import (
                    log_ab_decision, REPLACEMENT_FUNCTIONS,
                )
                ctx = build_detector_context(self, now)
                candidates: list[Signal] = []
                for detector in DETECTORS:
                    name = detector.__name__
                    if name in DEPRECATED_DETECTORS:
                        # Original skipped — wave replacement takes over в шаге 2.6
                        continue
                    try:
                        result = detector(ctx)
                    except Exception as e:
                        log.warning(f"[detector] {name} failed: {e}")
                        continue
                    # A/B observation: log original's outcome для detectors
                    # с wave replacement available — даже когда original active.
                    # Это даёт baseline frequency vs wave coverage до flip switch.
                    if name in REPLACEMENT_FUNCTIONS:
                        log_ab_decision(
                            name, source='original',
                            fired=result is not None,
                            content_summary=(
                                {'urgency': round(float(result.urgency), 3),
                                 'type': result.type}
                                if isinstance(result, Signal) else None
                            ),
                        )
                    if result is None:
                        continue
                    if isinstance(result, Signal):
                        candidates.append(result)
                    else:
                        # Iterable[Signal] — observation_suggestions returns batch
                        try:
                            candidates.extend(result)
                        except TypeError:
                            log.warning(f"[detector] {name} returned "
                                        f"non-iterable non-Signal: {type(result)}")

                # 2.5. Wave engine emissions joined как dispatcher candidates
                # (Phase 2 integration). Wave learns patterns параллельно с
                # hand-coded detectors; her emissions go through same
                # dispatcher path (urgency + dedup + budget). Read-only,
                # graceful exception handling — wave failure не break loop.
                try:
                    from ..wave_engine.bridge import WaveBridge
                    wave_signals = WaveBridge.get().get_recent_signals(
                        since_tick=self._last_wave_tick,
                    )
                    if wave_signals:
                        candidates.extend(wave_signals)
                        ticks = [s.content.get('tick', 0) for s in wave_signals]
                        self._last_wave_tick = max(
                            self._last_wave_tick or 0, max(ticks),
                        )
                except Exception as _wave_e:
                    log.debug(
                        f"[cognitive_loop] wave signals unavailable: {_wave_e}"
                    )

                # 2.6. Wave-driven detector replacements (Phase 3 D).
                # Когда original detector в DEPRECATED_DETECTORS — replacement
                # function здесь generates Signal с original's type/dedup_key.
                # Когда NOT deprecated — observation only (logs frequency для
                # later compare с original's baseline через log_ab_decision).
                try:
                    from ..wave_engine.bridge import WaveBridge
                    recent_emissions = WaveBridge.get().get_recent_emissions(
                        since_seconds=60.0,
                    )
                    for det_name, replacement_fn in REPLACEMENT_FUNCTIONS.items():
                        is_active = det_name in DEPRECATED_DETECTORS
                        try:
                            sig = replacement_fn(state.rgk, recent_emissions, now)
                        except Exception as e:
                            log.warning(
                                f"[wave_replacement] {det_name} failed: {e}"
                            )
                            continue
                        # Always log replacement attempt — gives frequency
                        # baseline даже когда original active (parallel obs).
                        log_ab_decision(
                            det_name, source='wave_replacement',
                            fired=sig is not None,
                            content_summary=(
                                {'urgency': round(float(sig.urgency), 3),
                                 'type': sig.type,
                                 'active': is_active}
                                if sig is not None else None
                            ),
                        )
                        if sig is not None and is_active:
                            # Only emit когда original deprecated (avoid double-fire)
                            candidates.append(sig)
                except Exception as _wr_e:
                    log.debug(
                        f"[cognitive_loop] wave replacements unavailable: {_wr_e}"
                    )

                # 3. Dispatch — urgency sort + budget gate + dedup + drop logging.
                # Push-mute (Правило 7 + балансовая ось): is_push_muted() = True
                # при mode='C' OR balance>1.5 — понижает urgency push-style
                # сигналов на 0.3 (см. signals.py COUNTER_WAVE_PUSH_TYPES).
                push_muted = False
                try:
                    from ..substrate.user_state import is_push_muted
                    push_muted = is_push_muted(get_global_state().rgk)
                except Exception:
                    pass
                # Slice 5 Phase B + C: dominant loop drives dispatcher policy
                # (urgency_floor + budget) и пишется в prime_directive.
                # Defensive: если loop engine raises (Rule 10 § exceptions:
                # explicit fallback на named B1_Homeostasis policy при actual
                # exception ≠ legacy-compat fallback).
                from ..capacity.loop_engine import activate_loops, select_dominant
                from ..capacity.policy_router import get_policy
                try:
                    activations = activate_loops(state.rgk)
                    dominant = select_dominant(activations)
                except Exception as e:
                    log.warning(f"[cognitive_loop] loop engine failed, "
                                f"using B1_Homeostasis: {e}")
                    activations = None
                    dominant = "B1_Homeostasis"
                # 4F-aware policy: при R2_Stress dominant — variant tone/suggest
                # из personal `stress_response_profile` (см. precision_map.py).
                policy = get_policy(dominant, rgk=state.rgk)
                self._latest_loop_activations = activations
                self._latest_dominant_loop = dominant
                emitted = self._dispatcher.dispatch(candidates, now,
                                                     push_muted=push_muted,
                                                     policy=policy)
                for sig in emitted:
                    self._emit_alert(sig, now)

                # 4. Bookkeeping (НЕ alert-emitting — не идут через dispatcher)
                self._check_hrv_push()             # HRV → rgk.user/aux sync (15s)
                self._check_graph_flush()           # auto-save (2 min)
                self._check_activity_cost()         # energy debit per category
                self._check_heartbeat()             # state_graph pulse (5 min)
                self._check_agency_update()         # plan completion EMA (1h)
                self._check_cognitive_load_update()  # capacity load aggregate (5 min)
                self._check_action_outcomes()       # close action-memory entries
                self._check_prime_directive_record()  # sync_error snapshot (1h)
                self._check_user_surprise()         # HRV spike + text markers
                self._check_workspace_cleanup()     # archive expired ws nodes (10 min)
                self._check_workspace_select()      # W14.5b: emit accumulating (5 min)
                self._check_touch_reset()           # W12 part А: midnight tasks touched_today reset
                self._check_horizon_precision_feedback()  # TD #13: feed sync_error → horizon precision
            except Exception as e:
                log.warning(f"[cognitive_loop] error: {e}")

            # 5. Adaptive sleep. Cap на HRV_PUSH_INTERVAL чтобы physical
            # state не устаревал.
            try:
                ne = get_global_state().rgk.system.aperture.value
                scaled = self.TICK_INTERVAL * max(
                    ADAPTIVE_TICK_MIN_FACTOR,
                    ADAPTIVE_TICK_BASE_FACTOR - ne,
                )
            except Exception:
                scaled = self.TICK_INTERVAL
            scaled = min(scaled, float(self.HRV_PUSH_INTERVAL))
            self._stop_event.wait(scaled)

    # ── Pump bridge (shared helper: DMN runners + night cycle) ──────────

    def _run_pump_bridge(self, max_iterations: int = 2, save: bool = False) -> Optional[dict]:
        """Call pump between two most distant nodes. Optionally persist bridge.

        save=True → новый node + связи с обоими источниками (Scout path).
        save=False → только возвращаем bridge-дикт (DMN suggest).
        """
        from ..memory.graph_logic import _add_node, _ensure_embeddings
        from .pump import pump

        nodes = _graph.get("nodes", [])
        if len(nodes) < 4:
            return None

        try:
            texts = [n.get("text", "") for n in nodes]
            _ensure_embeddings(texts)
        except Exception as e:
            log.warning(f"[cognitive_loop] embeddings failed: {e}")
            return None

        pair = _find_distant_pair(nodes)
        if pair is None:
            return None

        idx_a, idx_b = pair
        log.info(f"[cognitive_loop] Pump #{idx_a} <-> #{idx_b}")

        try:
            result = pump(idx_a, idx_b, max_iterations=max_iterations, lang="ru")
        except Exception as e:
            log.warning(f"[cognitive_loop] pump failed: {e}")
            return None

        if result.get("error"):
            log.info(f"[cognitive_loop] pump error: {result['error']}")
            return None

        bridges = result.get("all_bridges", [])
        if not bridges:
            return None
        best = bridges[0]

        # Feed back to neurochem: хороший мост = низкое d (новизна подтверждена)
        try:
            quality = best.get("quality", 0.0)
            get_global_state().update_neurochem(d=(1.0 - quality))
        except Exception as e:
            log.debug(f"[cognitive_loop] neurochem feedback failed: {e}")

        if save:
            try:
                new_idx = _add_node(
                    best["text"],
                    depth=0, topic="",
                    node_type="hypothesis",
                    confidence=min(0.9, max(0.3, best.get("quality", 0.5))),
                )
                directed = _graph["edges"].setdefault("directed", [])
                directed.append([idx_a, new_idx])
                directed.append([idx_b, new_idx])
                manual_links = _graph["edges"].setdefault("manual_links", [])
                for other in (idx_a, idx_b):
                    pair_link = [min(new_idx, other), max(new_idx, other)]
                    if pair_link not in manual_links:
                        manual_links.append(pair_link)
                best["saved_idx"] = new_idx
                best["source_a"] = idx_a
                best["source_b"] = idx_b
            except Exception as e:
                log.warning(f"[cognitive_loop] bridge save failed: {e}")

        return best

    # ── State walk (DMN на state-графе: ищем похожие моменты из прошлого) ──

    def _build_current_state_signature(self) -> str:
        """Текст-сигнатура текущего момента для embedding запроса.

        Формат зеркалит `StateGraph._compute_embedding_text` — чтобы
        сравнение current vs past было эквивалентным.
        """
        from ..memory.graph_logic import _graph
        cs = get_global_state()
        sys = cs.rgk.system
        bits = [f"state:{cs.state}"]
        bits.append(f"S={sys.hyst.value:.2f} NE={sys.aperture.value:.2f} "
                    f"DA={sys.gain.value:.2f}")
        bits.append(cs.state_origin_hint or "1_rest")
        # Topic / goal text если есть
        topic = (_graph.get("meta") or {}).get("topic", "")
        if topic:
            bits.append(f"topic: {topic[:80]}")
        for n in _graph.get("nodes", []):
            if n.get("type") == "goal" and n.get("depth", 0) >= 0:
                bits.append(f"goal: {n.get('text', '')[:80]}")
                break
        return " | ".join(bits)

    # ── Morning briefing push (once per day, after wake_hour) ───────────

    def _build_morning_briefing_sections(self) -> list:
        """Структурированный briefing — список карточек {emoji, title, subtitle, kind}.

        Wave 3 cleanup (A5): каждая section → standalone helper в `_BRIEFING_SECTIONS`
        registry (см. ниже). Порядок registry = порядок отображения. Каждый
        builder возвращает dict | None (skip). Try/except + fallback централизован.

        kind ∈ {info, warn, highlight, neutral, alert} → CSS-класс акцента.

        Если все builders skip'ают (свежий старт, нет sleep/checkins/etc) —
        fallback на single section с aggregate text builder'а, чтобы UI всё
        равно рендерил unified brief-card (не plain assistant msg).
        """
        sections: list = []
        for name, builder in _BRIEFING_SECTIONS:
            try:
                section = builder(self)
            except Exception as e:
                log.debug(f"[briefing] section {name} failed: {e}")
                continue
            if section:
                sections.append(section)

        if not sections:
            try:
                text = self._build_morning_briefing_text()
            except Exception:
                text = ""
            sections.append({
                "emoji": "☀️",
                "title": "Доброе утро",
                "subtitle": text or "Привет.",
                "kind": "neutral",
            })
        return sections

    def _build_morning_briefing_text(self) -> str:
        """Собрать короткий morning-briefing из HRV + energy + open goals + profile.

        Не вызывает LLM — быстрая агрегация из state. UI показывает как alert;
        если юзер откроет /assist/morning — получит расширенную LLM-версию.
        """
        from ..sensors.manager import get_manager as get_hrv_manager
        from ..storage.goals_store import list_goals

        bits = ["Доброе утро."]

        # Sleep duration (из activity idle-gap или явной задачи «Сон»)
        try:
            from ..storage.activity_log import estimate_last_sleep_hours
            sleep = estimate_last_sleep_hours()
            if sleep and sleep.get("hours"):
                hrs = sleep["hours"]
                suffix = " (из трекера)" if sleep.get("source") == "explicit" else ""
                bits.append(f"Сон {hrs}ч{suffix}.")
        except Exception:
            pass

        # HRV recovery
        mgr = get_hrv_manager()
        recovery_pct = None
        if mgr.is_running:
            state = mgr.get_baddle_state() or {}
            rec = state.get("energy_recovery")
            if rec is not None:
                recovery_pct = int(rec * 100)
                bits.append(f"Восстановление {recovery_pct}%.")

        # User state (named region + capacity zone)
        try:
            cs = get_global_state()
            metrics = cs.get_metrics()
            user = metrics.get("user_state") or {}
            named = user.get("named_state") or {}
            if named.get("label"):
                bits.append(f"Состояние: {named['label'].lower()}.")
            cap_zone = user.get("capacity_zone")
            if cap_zone and cap_zone != "green":
                from .briefings import _capacity_causal_explanation
                detail = _capacity_causal_explanation(user.get("capacity_reason") or [])
                bits.append(f"Capacity: {cap_zone} ({detail}).")
        except Exception:
            pass

        # Open goals
        try:
            open_goals = list_goals(status="open", limit=3)
            if open_goals:
                bits.append(f"Открытых целей: {len(open_goals)}. "
                            f"Первая: «{open_goals[0].get('text', '')[:60]}».")
        except Exception:
            pass

        # Advice by recovery
        if recovery_pct is not None:
            if recovery_pct >= 80:
                bits.append("Хороший день для сложных задач.")
            elif recovery_pct >= 60:
                bits.append("Средний день — начни с важного.")
            else:
                bits.append("Береги энергию, лёгкие задачи первыми.")

        # Overnight Scout / DMN findings — что нашёл пока юзер спал.
        # Graph query (W14.5c-3): bridge action nodes за окно briefings.BRIDGES_LOOKBACK_SECONDS.
        try:
            from ..memory import workspace
            from .briefings import BRIDGES_LOOKBACK_SECONDS
            now_ts = time.time()
            cutoff = now_ts - BRIDGES_LOOKBACK_SECONDS
            recent = workspace.list_recent_bridges(since_ts=cutoff, limit=10)
            if recent:
                top = recent[:2]
                if len(recent) == 1:
                    bits.append(f"Пока спал, Scout нашёл мост: «{(top[0].get('text') or '')[:80]}».")
                else:
                    bits.append(f"Пока спал, Scout нашёл {len(recent)} мостов. "
                                f"Первый: «{(top[0].get('text') or '')[:80]}».")
            elif self._last_night_summary is not None:
                # Scout пробежал но мостов нет — отметим хотя бы консолидацию
                cs = self._last_night_summary.get("consolidation") or {}
                pr = cs.get("pruned", 0)
                ar = cs.get("archived", 0)
                if pr or ar:
                    bits.append(f"Ночная консолидация: прунинг {pr}, архив {ar}.")
        except Exception:
            pass

        # Pattern hint для сегодняшнего weekday (если ночью что-то нашли)
        try:
            from .patterns import patterns_for_today
            todays = patterns_for_today()
            if todays:
                # Один самый свежий — не заваливаем briefing
                todays.sort(key=lambda p: p.get("detected_at", 0), reverse=True)
                hint = todays[0].get("hint_ru") or ""
                if hint:
                    bits.append(f"💡 {hint}")
        except Exception:
            pass

        # Вчерашний activity summary — ground truth прошедшего дня
        try:
            from ..storage.activity_log import day_summary
            import time as _time
            yday = day_summary(ts=_time.time() - 86400)
            if (yday.get("activity_count") or 0) > 0:
                parts = [f"Вчера: {yday['total_tracked_h']}ч"]
                # Топ-2 по категориям
                cat_h = yday.get("by_category_h") or {}
                top_cats = sorted(cat_h.items(), key=lambda kv: kv[1], reverse=True)[:2]
                if top_cats:
                    parts.append("(" + ", ".join(f"{c} {h}ч" for c, h in top_cats if h > 0.1) + ")")
                sw = yday.get("switches") or 0
                if sw > 0:
                    parts.append(f"· {sw} переключ.")
                bits.append(" ".join(parts) + ".")
        except Exception:
            pass

        return " ".join(bits)

    # ── HRV → rgk.user/aux periodic push (15s) ──────────────────────────





    def _generate_sync_seeking_message(self, silence: float, idle_hours: float) -> tuple[str, str]:
        """LLM-генерация мягкого сообщения для восстановления контакта.

        Контекст в prompt: время суток, уровень тишины, сколько юзер
        молчит, последнее что он делал, recent topics из графа, HRV-снимок.
        Temperature высокая (0.9) + top_k большой → каждый раз разное.

        Returns: (text, tone) — tone выбирается LLM из палитры.
        Fallback при ошибке LLM: случайный короткий шаблон.
        """
        import random
        import datetime as _dt

        # --- Контекст ---
        now = _dt.datetime.now()
        hour = now.hour
        if 5 <= hour < 11:      time_of_day = "утро"
        elif 11 <= hour < 17:   time_of_day = "день"
        elif 17 <= hour < 23:   time_of_day = "вечер"
        else:                    time_of_day = "ночь"

        # Slice 4 (Rule 8): silence как continuous score [0, 1].
        # Discrete severity label не вычисляется — fallback selection
        # делает proximity-weighted pool ниже.
        severity_score = clamp01(float(silence))

        # Last activity category
        last_activity = ""
        try:
            from ..storage.activity_log import list_activities
            recent = list_activities(limit=1)
            if recent:
                la = recent[0]
                last_activity = la.get("category", "") or la.get("name", "") or ""
        except Exception:
            pass

        # Recent graph topics (top 3 by access)
        recent_topics = []
        try:
            from ..memory.graph_logic import _graph
            nodes = _graph.get("nodes", [])[-10:]  # последние 10 для context
            seen = set()
            for n in nodes:
                topic = n.get("topic", "") or n.get("text", "")[:40]
                if topic and topic not in seen:
                    seen.add(topic)
                    recent_topics.append(topic)
                if len(recent_topics) >= 3:
                    break
        except Exception:
            pass

        # HRV short summary
        hrv_hint = ""
        try:
            coh = get_global_state().rgk.hrv_coherence
            if coh is not None:
                if coh > 0.6:     hrv_hint = "спокоен"
                elif coh < 0.35:  hrv_hint = "напряжён"
                else:              hrv_hint = "смешанное"
        except Exception:
            pass

        # named_state (8-region РГК-карта по chem profile) имеет приоритет
        # над frequency_regime. 5-axis chem точнее ловит режим чем 2-axis
        # HRV-derived freq. См. docs/neurochem-design.md.
        # Mapping из РГК v1.0 §«Влияние на промпт-роутинг»:
        #   flow → ambient (поддержка потока, не мешать)
        #   stable → simple (нейтрально)
        #   focus → reference (по делу, без воды — туннельное внимание)
        #   explore → curious (поощрить exploration, аналогии)
        #   overload/apathy/burnout → caring (мягко, без давления)
        #   insight → reference (зафиксировать аттрактор)
        _NAMED_TO_TONE = {
            "flow": "ambient", "stable": "simple", "focus": "reference",
            "explore": "curious", "overload": "caring", "apathy": "caring",
            "burnout": "caring", "insight": "reference",
        }
        try:
            r = get_global_state().rgk
            ns = r.project("named_state") or {}
            ns_proximities = ns.get("proximities") or {}
            freq_proximities = r.frequency_proximities()
        except Exception:
            ns_proximities = {}
            freq_proximities = {"short_wave": 0.0, "long_wave": 0.0}

        # Slice 3 (Rule 8): continuous tone selection через named_state
        # proximities. Pick dominant anchor только если proximity > 0.30
        # (significantly above uniform 0.125); иначе fall through к
        # frequency / silence / hrv heuristics.
        sw_p = freq_proximities["short_wave"]
        lw_p = freq_proximities["long_wave"]
        ns_dominant = None
        ns_dominant_p = 0.0
        for k, p in ns_proximities.items():
            if k in _NAMED_TO_TONE and p > ns_dominant_p:
                ns_dominant = k
                ns_dominant_p = p

        if ns_dominant is not None and ns_dominant_p > 0.30:
            heuristic_tone = _NAMED_TO_TONE[ns_dominant]
        elif sw_p > 0.5 and sw_p >= lw_p:
            heuristic_tone = "simple" if not recent_topics else "reference"
        elif lw_p > 0.5:
            heuristic_tone = "curious" if recent_topics else "ambient"
        elif silence > 0.7:           heuristic_tone = "caring"
        elif hrv_hint == "напряжён":  heuristic_tone = "caring"
        elif recent_topics:           heuristic_tone = "reference"
        elif time_of_day == "ночь":   heuristic_tone = "ambient"
        else:                          heuristic_tone = "simple"

        # Counter-wave (Правило 7): при user.mode='C' резонатор уже активно
        # компенсирует рассинхрон. Push-style тоны (caring/simple) добавляют
        # шум: эмо-жалость или обыденный «как ты?» при desync воспринимаются
        # как давление. Сдвиг в reference (опираемся на факт из графа если
        # есть topics) или curious (мягкое любопытство без оценки).
        # Симметрия с signals.COUNTER_WAVE_PUSH_TYPES — там тот же тип
        # сигнала понижается по urgency, здесь — по тону.
        #
        # Apathy override (rgk-spec §6 #3): при balance < 0.5 (гипостабильность)
        # gentle тон сохраняем — апатия требует мягкости, не reference/curious.
        try:
            from ..substrate.user_state import is_apathic
            rgk_user = get_global_state().rgk.user
            if (rgk_user.mode == "C"
                and heuristic_tone in ("caring", "simple")
                and not is_apathic(get_global_state().rgk)):
                _old = heuristic_tone
                heuristic_tone = "reference" if recent_topics else "curious"
                log.debug(f"[counter-wave] sync_seeking tone {_old}→{heuristic_tone}")
        except Exception:
            pass

        # Action Memory (этап 5): если у нас есть история past sync_seeking
        # outcomes, override heuristic_tone если есть явный winner.
        # Cold start (<3 closed actions) → scoring=all 0 → heuristic wins.
        try:
            from ..memory.graph_logic import score_action_candidates
            tone_candidates = ["caring", "ambient", "curious", "reference", "simple"]
            # Map time_of_day русский → english для context-match
            tod_map = {"утро": "morning", "день": "day",
                        "вечер": "evening", "ночь": "night"}
            scores = score_action_candidates(
                action_kind="sync_seeking",
                candidates=tone_candidates,
                variant_field="tone",
                time_of_day=tod_map.get(time_of_day),
                min_history=3,
            )
            # Если есть non-trivial преимущество (max ≥ 0.05 разница над 2-м) — берём winner
            sorted_scores = sorted(scores.items(), key=lambda kv: -kv[1])
            if sorted_scores and sorted_scores[0][1] >= 0.05:
                top, top_score = sorted_scores[0]
                second_score = sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0
                if (top_score - second_score) >= 0.05:
                    log.info(f"[action-memory] sync_seeking tone override: "
                             f"{heuristic_tone} → {top} "
                             f"(score={top_score:+.3f}, heuristic lost)")
                    heuristic_tone = top
        except Exception as e:
            log.debug(f"[action-memory] score tones failed: {e}")

        # --- LLM prompt --- (templates in src/prompts.py § sync_seeking_*)
        from ..llm.prompts import _p
        system = _p("ru", "sync_seeking_system").format(
            idle_hours=idle_hours, severity_score=severity_score)
        user_ctx_parts = [_p("ru", "sync_seeking_ctx_time").format(value=time_of_day)]
        if last_activity:
            user_ctx_parts.append(
                _p("ru", "sync_seeking_ctx_last_activity").format(value=last_activity))
        if recent_topics:
            user_ctx_parts.append(_p("ru", "sync_seeking_ctx_recent_topics").format(
                value=", ".join(recent_topics[:3])))
        if hrv_hint:
            user_ctx_parts.append(
                _p("ru", "sync_seeking_ctx_hrv").format(value=hrv_hint))
        user_prompt = "\n".join(user_ctx_parts) + "\n\n" + _p("ru", "sync_seeking_ctx_message_label")

        try:
            from ..memory.graph_logic import _graph_generate
            res, _ent = _graph_generate(
                [{"role": "system", "content": system},
                 {"role": "user", "content": user_prompt}],
                max_tokens=150, temp=0.9, top_k=60,
            )
            res = (res or "").strip()
            if res:
                # Берём первую непустую строку — «сообщение»
                lines = [l.strip() for l in res.split("\n") if l.strip()]
                if lines:
                    text = lines[0].strip(' "«»')
                    # Отфильтровываем хвостовые tone-слова если модель их
                    # приклеила (например «... ambient» в конце)
                    for tw in ("caring", "ambient", "curious", "reference", "simple"):
                        if text.lower().endswith(" " + tw):
                            text = text[:-len(tw)].rstrip(" .,")
                            break
                    # Sanity: 3..200 знаков, не начинается с лейбла
                    bad_starts = ("message:", "сообщение:", "tone:", "тон:")
                    if (3 <= len(text) <= 200
                            and not any(text.lower().startswith(b) for b in bad_starts)):
                        return text, heuristic_tone
        except Exception as e:
            log.debug(f"[cognitive_loop] sync_seeking LLM failed: {e}")

        # Slice 4 collapse 2026-05-02: unified pool с per-message `severity`
        # anchor. Каждое сообщение получает Gaussian weight по proximity к
        # своему severity (single source — anchor живёт в message data, не
        # в bucket key). silence=0.3 → mostly severity≈0.2 candidates +
        # иногда 0.55 (smooth gradient).
        import math as _m
        weighted_pool: list[tuple[str, float]] = []
        for entry in _p("ru", "sync_seeking_fallback"):
            anchor = float(entry["severity"])
            w = _m.exp(-((severity_score - anchor) ** 2)
                        / (2 * _SILENCE_ANCHOR_SIGMA ** 2))
            weighted_pool.append((entry["text"], w))
        if weighted_pool:
            messages, weights = zip(*weighted_pool)
            return random.choices(messages, weights=weights, k=1)[0], "simple"
        return "Как ты?", "simple"

    # ── Activity → energy cost (category-based) ──────────────────────────



    def _emit_alert(self, sig, now: float):
        """Каноничный путь emitted Signal → workspace (W14.3+W14.5b/c).

        Два path в зависимости от sig.accumulating:

        1. **Accumulating** (sig.accumulating=True):
           workspace.add(accumulate=True), без commit. Накапливается,
           проходит cross-processing (3+ similar → synthesize), periodic
           _check_workspace_select делает emission через convergence rule.

        2. **Immediate** (default): record_committed(accumulate=False) —
           для critical alerts (overloaded_state, plan_reminder, coherence_crit).
           UI читает через `/assist/alerts` graph query (workspace.list_recent_alerts).

        Dispatcher уже применил pre-emit convergence (expired/dedup +
        counter-wave/budget для non-accumulating). Здесь — wire к workspace.
        """
        from ..memory import workspace
        text = (sig.content.get("text")
                or sig.content.get("text_en")
                or sig.type)
        ttl = max(60.0, sig.expires_at - now)

        if sig.accumulating:
            workspace.add(
                actor="baddle", action_kind=sig.type, text=text,
                urgency=float(sig.urgency), accumulate=True,
                dedup_key=sig.dedup_key, ttl_seconds=ttl,
                extras=dict(sig.content),
            )
            return

        idx = workspace.record_committed(
            actor="baddle", action_kind=sig.type, text=text,
            urgency=float(sig.urgency), accumulate=False,
            dedup_key=sig.dedup_key, ttl_seconds=ttl,
            extras=dict(sig.content),
        )
        # W13 audit fix: outcome tracking buffer для DMN/scout/sync_seeking
        # actions. Раньше делалось preemptively через _record_baddle_action в
        # _run_* (до Dispatcher decision → дубль граф ноды). Теперь только
        # post-dispatch. Recovery от created_at в _check_action_outcomes
        # handles missing entries.
        if idx is not None:
            self._open_actions[idx] = now

    def get_status(self) -> dict:
        now = time.time()
        # Gate diagnostics: почему/может ли DMN сейчас сработать
        gate = self._dmn_gate_diagnostics(now)
        # W14.5c: alerts_pending теперь = workspace pending count (alerts
        # которые накапливаются перед select cycle).
        try:
            from ..memory import workspace
            alerts_pending = len(workspace.list_pending())
        except Exception:
            alerts_pending = 0
        return {
            "running": self.is_running,
            "alerts_pending": alerts_pending,
            "last_dmn": self._last_dmn,
            "last_state_walk": self._last_state_walk,
            "last_night_cycle": self._last_night_cycle,
            "last_briefing": self._last_briefing,
            "last_foreground_tick": self._last_foreground_tick,
            "last_heartbeat": self._last_heartbeat,
            "heartbeat_interval_s": self.HEARTBEAT_INTERVAL,
            "last_dmn_deep": self._last_dmn_deep,
            "last_dmn_converge": self._last_dmn_converge,
            "recent_bridges": _bridges_for_status(limit=5),
            "dmn": gate,
        }

    def _dmn_gate_diagnostics(self, now: float) -> dict:
        """Детальный статус DMN-гейта — почему может / не может сработать.

        Для проверки: работает ли DMN автономно когда юзер idle.
        Гейт: not_frozen AND ne < NE_HIGH_GATE AND idle >= FOREGROUND_COOLDOWN
        Плюс DMN_INTERVAL между запусками.
        """
        try:
            st = get_global_state()
            ne = st.rgk.system.aperture.value
            state = st.state
            not_frozen = state != PROTECTIVE_FREEZE
        except Exception:
            ne = None
            state = "?"
            not_frozen = True
        idle_s = (now - self._last_foreground_tick) if self._last_foreground_tick else None
        since_dmn = now - self._last_dmn if self._last_dmn else None
        ne_quiet = (ne is not None and ne < self.NE_HIGH_GATE)
        # idle_enough: никогда не было foreground ИЛИ прошло больше cooldown
        idle_enough = (idle_s is None) or (idle_s >= self.FOREGROUND_COOLDOWN)
        interval_ok = since_dmn is None or since_dmn >= self.DMN_INTERVAL

        eligible = not_frozen and ne_quiet and idle_enough and interval_ok
        reason = None
        if not not_frozen:
            reason = f"PROTECTIVE_FREEZE (state={state})"
        elif not ne_quiet:
            reason = f"NE too high ({ne:.2f} >= {self.NE_HIGH_GATE})"
        elif not idle_enough:
            reason = f"user active recently ({idle_s:.0f}s < cooldown {self.FOREGROUND_COOLDOWN})"
        elif not interval_ok:
            reason = f"DMN_INTERVAL not elapsed ({since_dmn:.0f}s < {self.DMN_INTERVAL})"

        return {
            "eligible_now": eligible,
            "blocked_by": reason,
            "ne": round(ne, 3) if ne is not None else None,
            "ne_gate": self.NE_HIGH_GATE,
            "state": state,
            "idle_seconds": round(idle_s, 1) if idle_s is not None else None,
            "cooldown_s": self.FOREGROUND_COOLDOWN,
            "since_last_dmn_s": round(since_dmn, 1) if since_dmn is not None else None,
            "dmn_interval_s": self.DMN_INTERVAL,
            "last_bridge": _last_bridge_for_status(),
        }




# ── Singleton ─────────────────────────────────────────────────────────

_loop: Optional[CognitiveLoop] = None


def get_cognitive_loop() -> CognitiveLoop:
    global _loop
    if _loop is None:
        _loop = CognitiveLoop()
    return _loop
