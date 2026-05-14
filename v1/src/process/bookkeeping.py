"""BookkeepingMixin — все periodic _check_* для CognitiveLoop (W14.7 extract).

Из cognitive_loop.py extracted 12 _check_* методов (~628 LOC):

  - _check_workspace_cleanup    archive expired workspace nodes (10 min)
  - _check_workspace_select     periodic select+commit accumulating (5 min)
  - _check_action_outcomes      close open Baddle actions с outcome (5 min)
  - _check_user_surprise        HRV spike + text markers detection (15 min)
  - _check_prime_directive_record  prime_directive.jsonl snapshot (1 hour)
  - _check_hrv_push             HRV → rgk.user/aux sync (15 sec)
  - _check_heartbeat            state_graph pulse + reasoning trace (5 min)
  - _check_cognitive_load_update  capacity load aggregate (5 min)
  - _check_agency_update        plan completion EMA (1 hour)
  - _check_activity_cost        energy debit per category (per tick)
  - _check_graph_flush          auto-save graph to disk (2 min)
  - _check_touch_reset          W12 part А: midnight tasks touched_today (1/day)

Pure helpers (W13 #10 split — IO + business mixing untangled):
  - _compute_prime_directive_snapshot  RGK + freeze + sync_error → dict (no IO)

Все методы — instance methods на CognitiveLoop через mixin inheritance.
Constants (HEARTBEAT_INTERVAL, WORKSPACE_CLEANUP_INTERVAL, etc.) живут на
CognitiveLoop class — mixin читает через self.X.

Pattern: `if not self._throttled("_last_X", self.X_INTERVAL): return` —
unified throttle gate из cognitive_loop._throttled helper.
"""
import logging
import time

from ..substrate.horizon import get_global_state
from ..utils import clamp01

log = logging.getLogger(__name__)


# Sub-noise floor для user_surprise observations — слабые сигналы skip'аются
# (нет смысла записывать silent observations). Slice 7 (Rule 8) continuous gate.
USER_SURPRISE_NOISE_FLOOR = 0.1


class BookkeepingMixin:
    """Periodic bookkeeping checks для CognitiveLoop. См. module docstring."""

    def _check_workspace_cleanup(self):
        """Periodic archive_expired для workspace-нод (W14.1 hygiene).

        scope='workspace' nodes без commit'а до expires_at → scope='archived'.
        Накопление предотвращается. Вызывается раз в 10 мин (узкий cost —
        один pass по nodes).
        """
        if not self._throttled("_last_workspace_cleanup",
                                self.WORKSPACE_CLEANUP_INTERVAL):
            return
        try:
            from ..memory import workspace
            n = workspace.archive_expired()
            if n > 0:
                log.debug(f"[workspace] archived {n} expired nodes")
        except Exception as e:
            log.debug(f"[workspace] archive_expired failed: {e}")

    def _check_workspace_select(self):
        """W14.5b/c: periodic select+commit accumulating workspace nodes.

        Convergence rule (drop expired → counter-wave penalty → urgency
        top-K) превращает накопленные кандидаты в committed actions.
        UI читает их через graph query (workspace.list_recent_alerts) при
        polling /assist/alerts — без mirror в legacy queue.
        """
        if not self._throttled("_last_workspace_select",
                                self.WORKSPACE_SELECT_INTERVAL):
            return
        try:
            from ..memory import workspace
            idxs = workspace.select(max_emit=2)
            if not idxs:
                return
            workspace.commit(idxs)
            log.debug(f"[workspace] select+commit emitted {len(idxs)}")
        except Exception as e:
            log.debug(f"[workspace] select+commit failed: {e}")

    def _check_action_outcomes(self):
        """Раз в 5 мин проходим `_open_actions`, закрываем outcomes.

        Для каждого open action ищем:
          1. **User-reaction** в окне [action.ts, now]:
             - `user_chat` → reaction = "chat" (для sync_seeking / reminders)
             - `user_accept` / `user_reject` → для suggestions
             Если найдено — closing immediate, latency = от action до reaction.
          2. **Timeout expired** → forced close с reaction="silence"/"ignore".

        Delta = `sync_error_before` из action.context минус текущий sync_error.
        """
        if not self._throttled("_last_action_outcomes_check",
                                self.ACTION_OUTCOMES_CHECK_INTERVAL):
            return
        if not self._open_actions:
            return

        try:
            from ..memory.graph_logic import list_open_actions, close_action, _graph
        except Exception:
            return

        now = time.time()
        try:
            current_sync_err = float(get_global_state().sync_error)
        except Exception:
            current_sync_err = 0.0

        # Свежий snapshot open-actions из графа (не надёжно верить буферу —
        # ноды могли быть удалены через consolidation)
        open_list = list_open_actions()
        still_open_set = {idx for idx, _ in open_list}
        # Прочищаем _open_actions от несуществующих
        for idx in list(self._open_actions.keys()):
            if idx not in still_open_set:
                self._open_actions.pop(idx, None)

        # Читаем нод-буфер один раз
        nodes = _graph.get("nodes", [])

        for action_idx, action_node in open_list:
            kind = action_node.get("action_kind", "unknown")
            recorded_ts = self._open_actions.get(action_idx)
            if recorded_ts is None:
                # Action из старых сессий — восстановим ts из created_at
                from datetime import datetime as _dt
                try:
                    ts_iso = action_node.get("created_at")
                    if ts_iso:
                        recorded_ts = _dt.fromisoformat(str(ts_iso).replace("Z","+00:00")).timestamp()
                    else:
                        recorded_ts = now  # нет ts — считаем сейчас, игнорим в этот проход
                except Exception:
                    recorded_ts = now
                self._open_actions[action_idx] = recorded_ts

            age_s = now - recorded_ts
            timeout = self.ACTION_TIMEOUTS.get(kind, self.ACTION_TIMEOUT_DEFAULT)

            # 1. Ищем user-reaction в окне [recorded_ts, now]
            reaction = None
            reaction_ts = None
            # Быстрый проход по свежим нодам (последние 30 — юзер-реакции редкие)
            for later_node in reversed(nodes[-50:]):
                if later_node.get("type") != "action":
                    continue
                if later_node.get("actor") != "user":
                    continue
                later_kind = later_node.get("action_kind", "")
                later_ts_iso = later_node.get("created_at", "")
                try:
                    from datetime import datetime as _dt
                    later_ts = _dt.fromisoformat(str(later_ts_iso).replace("Z","+00:00")).timestamp()
                except Exception:
                    continue
                if later_ts < recorded_ts or later_ts > now:
                    continue
                # User-chat закрывает sync_seeking
                if later_kind == "user_chat" and kind == "sync_seeking":
                    reaction = "chat"
                    reaction_ts = later_ts
                    break
                # Accept/reject закрывает suggestions
                if kind.startswith("suggestion_"):
                    if later_kind == "user_accept":
                        reaction = "accept"
                        reaction_ts = later_ts
                        break
                    if later_kind == "user_reject":
                        reaction = "reject"
                        reaction_ts = later_ts
                        break

            # 2. Принимаем решение о закрытии
            close_now = False
            latency_s = 0.0
            if reaction is not None:
                close_now = True
                latency_s = (reaction_ts or now) - recorded_ts
            elif age_s >= timeout:
                close_now = True
                # Default reaction по kind
                if kind.startswith("suggestion_"):
                    reaction = "ignore"
                else:
                    reaction = "silence"
                latency_s = age_s

            if not close_now:
                continue

            # Считаем delta = after - before (стандартная математическая дельта)
            # Negative = sync_error упал = resonance улучшился (good)
            # Positive = sync_error вырос = стало хуже
            pre_err = action_node.get("context", {}).get("sync_error_before", current_sync_err)
            try:
                pre_err_f = float(pre_err)
            except Exception:
                pre_err_f = current_sync_err
            delta = current_sync_err - pre_err_f

            # Confidence — short latency = высокая; длинное timeout = низкая
            confidence = max(0.2, min(1.0, 1.0 - (age_s / (timeout * 2.0))))

            try:
                close_action(
                    action_idx=action_idx,
                    delta_sync_error=delta,
                    user_reaction=reaction,
                    latency_s=latency_s,
                    confidence=confidence,
                )
                self._open_actions.pop(action_idx, None)
            except Exception as e:
                log.debug(f"[action-memory] close_action failed for {action_idx}: {e}")

    def _check_horizon_precision_feedback(self):
        """TD #13 fix: feed substrate sync_error → horizon precision в chat
        path. Без этого cone-viz статичен на initial 0.4 в обычной работе
        (только Lab autorun feed'ил precision через `/graph/horizon-feedback`).

        Friston-frame logic same что в `nand.tick_nand`:
          - surprise = current sync_error (proxy для prediction error)
          - gradient neutral (0) — нет phase outcome в heartbeat
          - novelty None — heartbeat не measures разнообразие

        Throttle: 5 минут (slower than tick — precision не нужно высокую
        частоту обновления). Lab path продолжает feed'ить через explicit
        `/graph/horizon-feedback` если activity повышенная.
        """
        if not self._throttled("_last_horizon_feedback_check",
                                self.HORIZON_FEEDBACK_INTERVAL):
            return
        try:
            from ..substrate.horizon import get_global_state
            cs = get_global_state()
            sync_err = float(cs.sync_error)
            # surprise клампится в [0, 1] — sync_error может быть > 1 в edge
            # cases но treat как saturated.
            cs.update(surprise=clamp01(sync_err),
                       gradient=None, novelty=None)
        except Exception as e:
            log.debug(f"[cognitive_loop] horizon precision feedback failed: {e}")

    def _check_user_surprise(self):
        """OQ #7: detect момента когда юзер встретил неожиданное.

        Два канала (OR):
          A. HRV spike — RMSSD drop > 1.5σ от baseline (требует реального
             sensor_stream'а с HRV readings, иначе skip)
          B. Text markers — «воу», «не ожидал», «??», многоточие, капс
             в последнем user-сообщении

        При detect:
          1. `user_state.apply_surprise_boost(3)` — ускоренный EMA decay
             на 3 tick'а (expectation быстро подстроится к новой реальности)
          2. `record_action("user_surprise")` в граф — для action-memory
             и последующего DMN pump между surprise-нодами
          3. Log + alert с мягким wording (без кнопок, молчаливое
             замечание системы)

        Throttle 5 мин + processed_msg_ts protection — не анализируем
        одно user-сообщение повторно.
        """
        if not self._throttled("_last_user_surprise_check",
                                self.USER_SURPRISE_CHECK_INTERVAL):
            return
        try:
            from .detectors import detect_user_surprise
            from ..sensors.stream import get_stream
        except Exception as e:
            log.debug(f"[cognitive_loop] user_surprise import failed: {e}")
            return

        # Последнее user-сообщение — только новое (ts > last_analyzed)
        latest_msg_text = None
        latest_msg_ts = 0.0
        try:
            from ..chat.history import load_history
            history = load_history()
            for entry in reversed(history[-20:]):  # достаточно 20 свежих
                if (entry.get("role") or "").lower() == "user":
                    ts = float(entry.get("ts") or 0)
                    if ts > self._last_analyzed_msg_ts:
                        latest_msg_text = entry.get("content") or ""
                        latest_msg_ts = ts
                    break
        except Exception as e:
            log.debug(f"[cognitive_loop] chat_history load failed: {e}")

        # Activity magnitude — для HRV gate (игнорим если юзер бежит)
        activity = None
        try:
            activity = get_stream().recent_activity(window_s=60)
        except Exception:
            activity = None

        # Detect
        result = detect_user_surprise(
            text=latest_msg_text,
            activity_magnitude=activity,
        )

        # Mark message as processed (чтобы не триггерить дважды на одном)
        if latest_msg_ts > 0:
            self._last_analyzed_msg_ts = latest_msg_ts

        # Slice 7 (Rule 8): continuous strength gate. Sub-noise level skip
        # (USER_SURPRISE_NOISE_FLOOR) — нет смысла записывать silent observations.
        # Boost intensity пропорциональна strength: weak surprise (0.2) → mild,
        # strong (0.9) → full boost.
        strength = float(result.get("strength", 0.0))
        if strength < USER_SURPRISE_NOISE_FLOOR:
            return

        source = result.get("source", "unknown")
        hrv_info = result.get("hrv") or {}
        txt_info = result.get("text") or {}

        log.info(
            f"[cognitive_loop] user_surprise: source={source} "
            f"strength={strength:.2f} "
            f"hrv_z={hrv_info.get('score', 0)} "
            f"text_markers={txt_info.get('markers', [])}"
        )

        # 1. Apply boost к expectation EMA + ACh boost.
        # novelty proportional к strength → continuous gradient. boost=True
        # only при strong (>0.5) signal — кратковременный fast-decay.
        try:
            r = get_global_state().rgk
            r.u_apply_boost(n_ticks=3)
            r.u_ach_feed(novelty=strength, boost=strength > 0.5)
        except Exception as e:
            log.debug(f"[cognitive_loop] surprise_boost failed: {e}")

        # 2. Record user-action в граф для action memory / DMN
        try:
            from ..memory.graph_logic import record_action
            summary = (f"User surprise ({source}): "
                       f"{(latest_msg_text or '')[:80]}" if latest_msg_text
                       else f"User surprise (hrv-only, Δ={hrv_info.get('delta_ms')}ms)")
            record_action(
                actor="user",
                action_kind="user_surprise",
                text=summary[:200],
                context=None,
                extras={
                    "source": source,
                    "strength": round(strength, 3),
                    "hrv_z_score": hrv_info.get("score"),
                    "text_markers": txt_info.get("markers", []),
                },
            )
        except Exception as e:
            log.debug(f"[cognitive_loop] record user_surprise failed: {e}")

    def _compute_prime_directive_snapshot(self) -> dict | None:
        """Pure projection: РГК + freeze + sync_error → snapshot dict.

        Aggregate `imbalance_pressure` **плюс** decomposition на 4 PE-канала
        (user_imbalance, self_imbalance, agency_gap, hrv_surprise) — чтобы
        через 2 мес видеть не только общий тренд, но и какой именно канал
        реально двигал. Нулевые каналы → сигнал слабый (например Polar не
        подключен → hrv_surprise=0 везде).

        Returns kwargs-готовый dict для `record_tick(**snapshot)`. None если
        freeze state ещё не bootstrap'нут (cognitive_loop в init phase).
        """
        fz = self._get_freeze()
        if fz is None:
            return None
        from ..substrate.rgk import get_global_rgk
        r = get_global_rgk()
        us, sys_, cap = r.project("user_state"), r.project("system"), r.project("capacity")
        return {
            "sync_error":           float(get_global_state().sync_error),
            "sync_error_ema_fast":  float(fz.sync_error_ema_fast),
            "sync_error_ema_slow":  float(fz.sync_error_ema_slow),
            "imbalance_pressure":   float(fz.imbalance_pressure),
            "silence_pressure":     float(fz.silence_pressure),
            "conflict_accumulator": float(fz.conflict_accumulator),
            "user_imbalance":       us["imbalance"],
            "self_imbalance":       sys_["self_imbalance"],
            "agency_gap":           us["agency_gap"],
            "hrv_surprise":         us["hrv_surprise"],
            "balance_user":         us["balance"],
            "balance_system":       sys_["balance"],
            "capacity_zone":        cap["zone"],
            "frequency_regime":     us["frequency_regime"],
            "mode_user":            us["mode"],
            "mode_system":          sys_["mode"],
            "chem": {
                "da_user":   us["dopamine_gain"],   "s_user":    us["serotonin_hysteresis"],
                "ne_user":   us["norepinephrine_aperture"],
                "ach_user":  us["acetylcholine_plasticity"], "gaba_user": us["gaba_damping"],
                "da_sys":    sys_["dopamine_gain"], "s_sys":     sys_["serotonin_hysteresis"],
                "ne_sys":    sys_["norepinephrine_aperture"],
                "ach_sys":   sys_["acetylcholine_plasticity"], "gaba_sys":  sys_["gaba_damping"],
            },
            # Slice 5 Phase B: cached loop engine snapshot. Initialized в
            # CognitiveLoop.__init__:345-346 (None пока _loop tick не отработал).
            # record_tick пропустит эти поля если None.
            "dominant_loop":     self._latest_dominant_loop,
            "loop_activations":  self._latest_loop_activations,
        }

    def _check_prime_directive_record(self):
        """Throttle gate + snapshot compute + JSONL append (1ч).

        Раз в час пишем `data/prime_directive.jsonl` через pure
        `_compute_prime_directive_snapshot()` + thin write wrapper.
        """
        if not self._throttled("_last_prime_directive", self.PRIME_DIRECTIVE_INTERVAL):
            return
        try:
            snapshot = self._compute_prime_directive_snapshot()
            if snapshot is None:
                return
            from ..storage.prime_directive import record_tick
            record_tick(**snapshot)
        except Exception as e:
            log.debug(f"[cognitive_loop] prime_directive record failed: {e}")

    # ── Throttle helper ────────────────────────────────────────────────

    def _check_hrv_push(self):
        """Периодически синхронизирует SensorStream → rgk.user / aux.

        До этого rgk.hrv_* обновлялся только при **явном вызове**
        `/hrv/metrics` endpoint'а (pull-модель). Если UI не поллит — данные
        устаревают, `activity_zone` / `named_state` / `sync_regime` считаются
        на старом coherence. Этот push гарантирует свежесть каждые 15с.

        TD #7: source-agnostic — `refresh_hrv_from_stream()` читает все
        активные источники (Polar, simulator, future Apple Watch) через
        unified stream, не зная про конкретного manager'а.
        """
        if not self._throttled("_last_hrv_push", self.HRV_PUSH_INTERVAL):
            return
        try:
            get_global_state().rgk.refresh_hrv_from_stream()
        except Exception as e:
            log.debug(f"[cognitive_loop] hrv push failed: {e}")

    # ── Heartbeat: сводный снапшот всех стримов в state_graph ───────────

    def _check_heartbeat(self):
        """Раз в 5 мин пишем в state_graph «pulse»-запись — свёрнутый снапшот
        всего что система знает в этот момент: активная задача, pending plans,
        last check-in, recent surprises, open goals, live HRV.

        Зачем: DMN, state_walk и meta-tick читают tail state_graph'a как
        substrate. Если юзер idle — без heartbeat'a tail статичен и DMN
        варится только на content_graph. С heartbeat'ом поток живёт 24/7:
        система всегда видит СВОЁ текущее состояние во времени.

        Не эмитит alert — это наблюдательная запись, не сигнал.
        """
        if not self._throttled("_last_heartbeat", self.HEARTBEAT_INTERVAL):
            return
        now = time.time()
        snapshot: dict = {"ts": now}
        # 1. Active activity
        try:
            from ..storage.activity_log import get_active, day_summary
            active = get_active()
            if active:
                snapshot["active_activity"] = {
                    "name": active.get("name"),
                    "category": active.get("category"),
                    "elapsed_s": int(now - float(active.get("started_at") or now)),
                }
            today = day_summary()
            snapshot["today_activity"] = {
                "count": today.get("activity_count", 0),
                "total_h": today.get("total_tracked_h", 0),
                "switches": today.get("switches", 0),
            }
        except Exception:
            pass

        # 2. Plans today (pending + completed ratio)
        try:
            from ..storage.plans import schedule_for_day
            sched = schedule_for_day()
            snapshot["plans_today"] = {
                "total": len(sched),
                "done": sum(1 for s in sched if s.get("done")),
                "skipped": sum(1 for s in sched if s.get("skipped")),
                "pending": sum(1 for s in sched
                               if not s.get("done") and not s.get("skipped")),
            }
            # Ближайшее событие
            pending = [s for s in sched if not s.get("done") and not s.get("skipped")
                       and (s.get("planned_ts") or 0) >= now]
            if pending:
                nx = min(pending, key=lambda s: s.get("planned_ts") or 0)
                snapshot["next_plan_in_s"] = int((nx.get("planned_ts") or now) - now)
                snapshot["next_plan_name"] = nx.get("name")
        except Exception:
            pass

        # 3. Latest check-in
        try:
            from ..storage.checkins import latest_checkin
            ci = latest_checkin(hours=48)
            if ci:
                snapshot["last_checkin"] = {
                    "age_h": round((now - float(ci.get("ts") or now)) / 3600.0, 1),
                    "energy": ci.get("energy"),
                    "focus": ci.get("focus"),
                    "stress": ci.get("stress"),
                    "surprise": ci.get("surprise"),
                }
        except Exception:
            pass

        # 4. Open goals
        try:
            from ..storage.goals_store import list_goals
            open_count = len(list_goals(status="open", limit=50))
            snapshot["open_goals"] = open_count
        except Exception:
            pass

        # 5. Neurochem + RGK user-side scalars
        try:
            m = get_global_state().get_metrics()
            neuro = m.get("neurochem", {})
            us = m.get("user_state", {})
            snapshot["neuro"] = {
                "da": round(neuro.get("dopamine_gain", 0), 2),
                "s":  round(neuro.get("serotonin_hysteresis", 0), 2),
                "ne": round(neuro.get("norepinephrine_aperture", 0), 2),
                "burnout": round(neuro.get("burnout", 0), 2),
            }
            snapshot["user"] = {
                "capacity_zone": us.get("capacity_zone"),
                "cognitive_load": us.get("cognitive_load_today"),
                "named": (us.get("named_state") or {}).get("key"),
                "sync_regime": m.get("sync_regime"),
            }
        except Exception:
            pass

        # 6. Recent bridge (если был DMN хит, ≤1ч)
        try:
            from ..memory import workspace
            recent = workspace.list_recent_bridges(since_ts=now - 3600.0, limit=1)
            if recent:
                last_br = recent[0]
                snapshot["recent_bridge"] = {
                    "text": (last_br.get("text") or "")[:80],
                    "source": last_br.get("source") or last_br.get("action_kind"),
                    "age_s": int(now - float(last_br.get("committed_at") or now)),
                }
        except Exception:
            pass

        # Составляем короткую reason-строку (для читаемого tail)
        bits = []
        if snapshot.get("active_activity"):
            a = snapshot["active_activity"]
            bits.append(f"act:{a['name']}({a['elapsed_s']//60}m)")
        if snapshot.get("plans_today"):
            p = snapshot["plans_today"]
            bits.append(f"plans:{p['done']}/{p['total']}")
        if snapshot.get("next_plan_in_s") is not None:
            mins = snapshot["next_plan_in_s"] // 60
            bits.append(f"next:{snapshot.get('next_plan_name', '')}→{mins}m")
        if snapshot.get("open_goals"):
            bits.append(f"goals:{snapshot['open_goals']}")
        neuro = snapshot.get("neuro") or {}
        if neuro:
            bits.append(f"NE:{neuro.get('ne')}")
        reason = "heartbeat · " + (" ".join(bits) if bits else "idle")

        try:
            from ..memory.state_graph import get_state_graph
            sg = get_state_graph()
            # state_origin: 1_held если есть active activity, иначе 1_rest
            origin = "1_held" if snapshot.get("active_activity") else "1_rest"
            sg.append(
                action="heartbeat",
                phase="background",
                user_initiated=False,
                state_snapshot=snapshot,
                reason=reason,
                state_origin=origin,
            )
            log.debug(f"[cognitive_loop] heartbeat: {reason}")
        except Exception as e:
            log.debug(f"[cognitive_loop] heartbeat write failed: {e}")

        # Wave engine observes chem snapshot per heartbeat (5-min cadence).
        # Wave learns correlations chem state ↔ emergent patterns без
        # replacing rgk.py — parallel observation layer.
        try:
            rgk = self._get_rgk()
            chem_vec = rgk.user.vector().tolist() if hasattr(rgk, 'user') else []
            balance = float(rgk.user.balance()) if hasattr(rgk, 'user') else 1.0
            mode = str(getattr(rgk.user, 'mode', 'R')) if hasattr(rgk, 'user') else 'R'
            if chem_vec:
                from ..wave_engine.bridge import WaveBridge
                WaveBridge.get().observe_chem_snapshot(
                    vector=chem_vec, balance=balance, mode=mode,
                )
        except Exception as _wave_e:
            log.debug(f"[cognitive_loop] wave chem observe failed: {_wave_e}")

    # ── Agency update (OQ #2, 5-я ось) ─────────────────────────────────

    def _check_cognitive_load_update(self):
        """Phase C: раз в 5 мин пересчитать rgk.cognitive_load_today.

        Compute throttle (300s) — pull из activity_log + sync_error EMA для
        capacity zone. Не emit'ит alert, это bookkeeping.

        Spec: docs/capacity-design.md §Дневная метрика.
        """
        if not self._throttled("_last_cognitive_load_update",
                                self.COGNITIVE_LOAD_UPDATE_INTERVAL):
            return
        try:
            from ..substrate.user_dynamics import update_cognitive_load
            update_cognitive_load(get_global_state().rgk)
        except Exception as e:
            log.debug(f"[cognitive_load] update failed: {e}")

    def _check_agency_update(self):
        """Раз в час пересчитываем `rgk.agency` из сегодняшних
        plans + completed activities. EMA-сглаживание внутри РГК.

        Источник: `plans.schedule_for_day()` даёт запланированное +
        флаг `done`. Completed = count(done=True), planned = len(schedule).
        Если planned=0 — пропускаем (нет сигнала, не шумим baseline).
        """
        if not self._throttled("_last_agency_update", self.AGENCY_UPDATE_INTERVAL):
            return
        try:
            from ..storage.plans import schedule_for_day
        except Exception:
            return
        try:
            schedule = schedule_for_day()
        except Exception as e:
            log.debug(f"[cognitive_loop] schedule_for_day failed: {e}")
            return
        if not schedule:
            return
        planned = len(schedule)
        completed = sum(1 for s in schedule if s.get("done"))
        try:
            get_global_state().rgk.u_plan(completed, planned)
            log.debug(f"[cognitive_loop] agency update: {completed}/{planned}")
        except Exception as e:
            log.debug(f"[cognitive_loop] agency update failed: {e}")

    # ── Active sync-seeking: Baddle пишет первым когда долго молчит ────
    #
    # Phase B (2026-04-25): сама logic переехала в `detect_sync_seeking`
    # (src/detectors.py). Helper `_generate_sync_seeking_message` остаётся
    # здесь — детектор вызывает его через `ctx.loop._generate_sync_seeking_message(...)`.

    def _check_touch_reset(self):
        """W12 part А: midnight cron — clear touched_today flags.

        Once per local date: при первом tick'е после смены даты вызывает
        `tasks.reset_touched_flags()`. Tracking — `_last_touch_reset_date`
        (str YYYY-MM-DD).
        """
        from datetime import date as _date
        today_str = _date.today().isoformat()
        if self._last_touch_reset_date == today_str:
            return
        self._last_touch_reset_date = today_str
        try:
            from ..storage import tasks
            tasks.reset_touched_flags()
            log.debug(f"[touch_reset] cleared touched_today flags для {today_str}")
        except Exception as e:
            log.debug(f"[touch_reset] failed: {e}")

    def _check_activity_cost(self):
        """Списывает daily energy по категории текущей активной задачи.

        До этого `decision_cost` применялся только при `/assist/feedback`
        (разговор с Baddle) — реальный 2h митинг без Baddle не тратил
        энергию в модели. Теперь:
          - work      → 0.25/мин  (≈15/час)
          - meeting   → 0.40/мин  (override по name)
          - pause/sleep → отрицательное (лёгкое восстановление)

        Source of truth — daily_spent в assistant state (тот же что и
        /assist тратит, единый счётчик).
        """
        now = time.time()
        if self._last_activity_tick == 0.0:
            self._last_activity_tick = now
            return
        delta_s = now - self._last_activity_tick
        if delta_s < 10:  # слишком частые тики — пропускаем
            return

        try:
            from ..storage.activity_log import get_active, cost_per_min
            act = get_active()
            if not act:
                self._last_activity_tick = now
                return

            rate = cost_per_min(act.get("name", ""), act.get("category"))
            if rate == 0:
                self._last_activity_tick = now
                return

            minutes = delta_s / 60.0
            cost = rate * minutes + self._activity_cost_carry
            # Накапливаем под 0.1 чтобы не терять мелкие delta
            whole = round(cost, 2)
            self._activity_cost_carry = cost - whole

            if whole != 0:
                # Импорт io.state helpers (единый источник daily_spent)
                from ..io.state import _get_context, _save_state
                ctx = _get_context()
                state = ctx["state"]
                prev = float(state.get("daily_spent", 0.0))
                new = max(0.0, prev + whole)  # clamp в ноль при recovery
                state["daily_spent"] = new
                _save_state(state)
        except Exception as e:
            log.debug(f"[cognitive_loop] activity cost failed: {e}")
        finally:
            self._last_activity_tick = now

    # ── Graph auto-save (embeddings + nodes persistence) ─────────────

    def _check_graph_flush(self):
        """Каждые ~2 мин сбрасываем граф на диск.

        При крэше/рестарте без periodic flush терялись бы новые ноды и
        embeddings, накопленные с момента старта. Auto-flush делает
        persistence надёжным.
        """
        if not self._throttled("_last_graph_flush", self.GRAPH_FLUSH_INTERVAL):
            return
        try:
            from ..memory.graph_store import save_graph
            save_graph()
        except Exception as e:
            log.debug(f"[cognitive_loop] graph flush failed: {e}")

    # ── Alerts emission (W14.5c — _alerts_queue removed, UI reads from graph) ──

