"""DMNRunnersMixin — три DMN runner для CognitiveLoop (W13 #7 extract).

Из cognitive_loop.py extracted ~360 LOC:

  - _run_dmn_continuous       pump-bridge между удалёнными нодами (10 min)
  - _run_dmn_deep_research    autonomous deep на open-goal (~hourly idle)
  - _run_dmn_converge         server-side autorun до STABLE (~hourly idle)

Все методы — instance methods на CognitiveLoop через mixin inheritance.
Class constants (DMN_INTERVAL, DMN_DEEP_INTERVAL, DMN_CONVERGE_*) живут
на CognitiveLoop, mixin читает через self.X. Helpers `self._throttled_idle`,
`self.set_thinking`, `self.clear_thinking`, `self._record_baddle_action`,
`self._run_pump_bridge` — также с парента.

Module-level constants (HYPOTHESIS/EVIDENCE/COLLAPSE confidence defaults
+ `_clamp_01` helper) переехали сюда вместе с runner'ами — они нигде
больше не используются.
"""
import logging
import time
from typing import Optional

from ..memory.graph_logic import _graph
from ..llm.prompts import NO_THINK
from ..utils import clamp01
from .signals import Signal

log = logging.getLogger(__name__)


HYPOTHESIS_DEFAULT_CONFIDENCE = 0.5   # brainstorm-seed нода
EVIDENCE_DEFAULT_CONFIDENCE = 0.65    # elaborate-step нода
COLLAPSE_MAX_CONFIDENCE = 0.95        # cap при collapse hub boost (+0.1)


def _normalize_01(x: float, cap: float = 1.0) -> float:
    """Normalize x ∈ [0, cap] → [0.0, 1.0]. Different operation от `clamp01`
    (это `x/cap` mapping, не bounds clamp). Используется везде где raw count
    → [0, 1] feeder для chem-axes (novelty / quality)."""
    if cap <= 0:
        return 0.0
    return clamp01(x / cap)


class DMNRunnersMixin:
    """3 DMN runner'а для CognitiveLoop. См. module docstring."""

    def _run_dmn_deep_research(self, ctx) -> Optional[Signal]:
        """DMN autonomous deep-research: 3-step execute_deep на open-goal.

        Отличается от `_run_dmn_continuous` — полноценное исследование
        engine'ом chat'а на одной цели. Возвращает Signal с novelty-based
        urgency или None.

        Guards: ≥ 1 open goal, граф < 30 нод. Side effects: dmn_deep action в графе.
        Phase B (2026-04-25): экстрагировано из _check_dmn_deep_research.
        """
        # Adaptive idle: интервал масштабируется _idle_multiplier'ом (silence + PE)
        if not self._throttled_idle("_last_dmn_deep", self.DMN_DEEP_INTERVAL):
            return None
        try:
            from ..storage.goals_store import list_goals
            open_goals = list_goals(status="open", limit=5)
        except Exception:
            return None
        if not open_goals:
            return None
        if len(_graph.get("nodes", [])) > 30:
            return None
        goal = open_goals[0]
        goal_text = (goal.get("text") or "")[:200]
        if not goal_text:
            return None

        log.info(f"[cognitive_loop] DMN deep-research starting on goal: {goal_text[:60]}")
        self.set_thinking("synthesize", {"goal": goal_text[:60]})
        try:
            from ..process.assistant_exec import execute_deep
            result = execute_deep(goal_text, lang="ru", mode_id="horizon",
                                   profile_hint="")
        except Exception as e:
            log.warning(f"[cognitive_loop] DMN deep failed: {e}")
            self.clear_thinking()
            return None

        card = (result.get("cards") or [{}])[0]
        synthesis = (card.get("synthesis") or "")[:150]
        nodes_created = card.get("nodes_created") or 0
        trace_len = len(card.get("trace") or [])

        # Action граф запись делегирована _emit_alert (W13 audit fix):
        # дубликата не было — раньше _record_baddle_action писал ноду до
        # Dispatcher decision, _emit_alert писал вторую после. Теперь
        # одна запись, после успешного dispatch.
        if synthesis:
            # Phase D: System ACh boost — DMN deep research success.
            # Quality proxy = min(1.0, nodes_created/10) — research breadth.
            try:
                from ..substrate.horizon import get_global_state
                deep_quality = _normalize_01(nodes_created, cap=10.0)
                get_global_state().rgk.s_ach_feed(
                    node_creation_rate=0.0, bridge_quality=deep_quality)
            except Exception as e:
                log.debug(f"[dmn_deep] ACh feed failed: {e}")
        log.info(f"[cognitive_loop] DMN deep done: {nodes_created} nodes, synthesis={synthesis[:60]}")
        self.clear_thinking()

        # urgency: novelty proxy = nodes_created (clamped 0..1 на 10 нод max)
        novelty = _normalize_01(nodes_created, cap=10.0)
        return Signal(
            type="dmn_deep_research",
            urgency=0.4 + 0.3 * novelty,
            content={
                "type": "dmn_deep_research",
                "severity": "info",
                "text": f"🧠 DMN автономно исследовала цель «{goal_text[:50]}»: "
                        f"{nodes_created} нод, {trace_len} шагов."
                        + (f" Синтез: {synthesis[:100]}" if synthesis else ""),
                "text_en": f"DMN autonomous research on '{goal_text[:50]}': "
                           f"{nodes_created} nodes, {trace_len} steps. "
                           f"{synthesis[:100]}",
                "goal_id": goal.get("id"),
                "goal_text": goal_text,
                "nodes_created": nodes_created,
                "trace_len": trace_len,
                "synthesis": synthesis,
                "card": card,
            },
            expires_at=ctx.now + 7200,   # 2h — research insights stay relevant
            dedup_key=f"dmn_deep:{goal.get('id')}",
            source="detect_dmn_deep_research",
        )

    def _run_dmn_converge(self, ctx) -> Optional[Signal]:
        """DMN server-side autorun loop до STABLE — аналог graph-tab Run.

        Раз в час (когда юзер idle + NE low) tick→execute→tick-loop на
        текущем workspace графе. Заканчивается converged/wall_time/stalled/
        max_steps. Forced synthesis at end.

        Side effects: dmn_converge_pump + dmn_converge_synthesis actions в графе.
        Phase B (2026-04-25): экстрагировано из _check_dmn_converge.
        Returns: Signal с urgency=0.5 (fixed) или None.
        """
        if not self._throttled_idle("_last_dmn_converge", self.DMN_CONVERGE_INTERVAL):
            return None
        # TD #17: count non-closed only — closed session participants не
        # должны trigger'ить новый converge round фоном. Если все non-closed
        # < 5, считаем что свежей рефлексии нет, skip пока юзер не подкинет.
        nodes_n = sum(1 for n in _graph.get("nodes", []) if not n.get("closed"))
        if nodes_n < 5 or nodes_n > 40:
            return None
        # Depth config из settings — юзер может override class-level дефолты
        max_steps = self.DMN_CONVERGE_MAX_STEPS
        stall_window = self.DMN_CONVERGE_STALL_WINDOW
        max_wall_s = self.DMN_CONVERGE_MAX_WALL_S
        try:
            from ..llm.api_backend import get_depth_defaults
            _dd = get_depth_defaults()
            max_steps = int(_dd.get("dmn_converge_max_steps", max_steps))
            stall_window = int(_dd.get("dmn_converge_stall_window", stall_window))
            max_wall_s = int(_dd.get("dmn_converge_max_wall_s", max_wall_s))
        except Exception:
            pass
        log.info(f"[cognitive_loop] DMN converge-loop starting "
                 f"(nodes={nodes_n} max_steps={max_steps} max_wall={max_wall_s}s stall={stall_window})")

        from .nand import tick_emergent
        from ..memory.graph_logic import _compute_edges, _add_node, _graph_generate
        # executor dispatcher server-side
        steps_taken = 0
        actions_log = []
        final_action = None
        wall_start = time.time()
        last_growth_step = 0
        last_node_count = len(_graph.get("nodes", []))
        exit_reason = "converged"
        for step in range(max_steps):
            # Wall-time guard — не жжём LM дольше лимита
            if time.time() - wall_start > max_wall_s:
                exit_reason = "wall_time_limit"
                break
            # Progress guard — если STALL_WINDOW тиков без роста нод, стоп
            cur_n = len(_graph.get("nodes", []))
            if cur_n > last_node_count:
                last_node_count = cur_n
                last_growth_step = step
            elif step - last_growth_step >= stall_window:
                exit_reason = "stalled_no_growth"
                break

            from .nand import NEURAL_THRESHOLD
            nodes = _graph.get("nodes", [])
            edges = _compute_edges(nodes, NEURAL_THRESHOLD, "embedding")
            tick_result = tick_emergent(nodes, edges, _graph,
                                         threshold=NEURAL_THRESHOLD,
                                         min_hyp=5, user_initiated=False)
            # Wave engine observes nand action для pattern learning
            try:
                from ..wave_engine.bridge import WaveBridge
                WaveBridge.get().observe_thinking_action(tick_result)
            except Exception:
                pass
            action = tick_result.get("action", "?")
            actions_log.append(action)
            steps_taken += 1
            final_action = action
            if action in ("stable", "done", "none"):
                exit_reason = "converged"
                break
            # Dispatch action server-side (минимальный executor)
            target = tick_result.get("target")
            try:
                if action == "think_toward":
                    goal_idx = next((i for i, n in enumerate(nodes)
                                     if n.get("type") == "goal"), None)
                    if goal_idx is None:
                        break
                    goal_text = nodes[goal_idx].get("text", "")
                    res, _ = _graph_generate(
                        [{"role": "system", "content": NO_THINK.rstrip()},
                         {"role": "user",
                          "content": f"Тема: {goal_text}\nСгенерируй 3 гипотезы, по одной на строке."}],
                        max_tokens=2000, temp=0.7, top_k=40,
                    )
                    for line in res.split("\n"):
                        t = line.strip(" -•*1234567890.")
                        if len(t) > 8:
                            _add_node(t, depth=1, node_type="hypothesis",
                                       confidence=HYPOTHESIS_DEFAULT_CONFIDENCE)
                elif action == "elaborate" and isinstance(target, int):
                    if 0 <= target < len(nodes):
                        t_text = nodes[target].get("text", "")
                        res, _ = _graph_generate(
                            [{"role": "system", "content": NO_THINK.rstrip()},
                             {"role": "user",
                              "content": f"Углуби: «{t_text}». Дай 2 evidence."}],
                            max_tokens=2000, temp=0.5, top_k=30,
                        )
                        for line in res.split("\n"):
                            t = line.strip(" -•*1234567890.")
                            if len(t) > 8:
                                eidx = _add_node(t, depth=2, node_type="evidence",
                                                  confidence=EVIDENCE_DEFAULT_CONFIDENCE)
                                _graph["edges"].setdefault("directed", []).append([target, eidx])
                elif action == "collapse" and isinstance(target, list) and len(target) >= 2:
                    # Server-side minimal collapse: mark first as hub, drop similar
                    # Упрощённо: просто поднимаем confidence первого, не удаляем — safer.
                    if 0 <= target[0] < len(nodes):
                        nodes[target[0]]["confidence"] = min(
                            COLLAPSE_MAX_CONFIDENCE,
                            nodes[target[0]].get("confidence", HYPOTHESIS_DEFAULT_CONFIDENCE) + 0.1,
                        )
                elif action == "smartdc" and isinstance(target, int):
                    if 0 <= target < len(nodes):
                        t_text = nodes[target].get("text", "")
                        res, _ = _graph_generate(
                            [{"role": "system", "content": NO_THINK.rstrip()},
                             {"role": "user",
                              "content": f"Гипотеза: {t_text}\nFOR/AGAINST/SYNTHESIS. 3 строки."}],
                            max_tokens=2000, temp=0.4, top_k=20,
                        )
                        # Confidence-update по длинам fr / ag (synthesis line
                        # парсится моделью но не нужна здесь).
                        fr = ag = ""
                        for l in res.split("\n"):
                            L = l.strip()
                            if L.upper().startswith(("FOR:", "ЗА:")):
                                fr = L.split(":",1)[1].strip()
                            elif L.upper().startswith(("AGAINST:","ПРОТИВ:")):
                                ag = L.split(":",1)[1].strip()
                            # SYNTHESIS line парсится моделью но не нужен здесь —
                            # confidence weighting считается только по fr/ag len.
                        if fr and ag:
                            nodes[target]["confidence"] = (
                                0.75 if len(fr) >= len(ag) else 0.35)
                elif action == "pump":
                    bridge = self._run_pump_bridge(max_iterations=1, save=True)
                    if bridge:
                        b_quality = bridge.get("quality", 0)
                        self._record_baddle_action(
                            "dmn_converge_pump",
                            text=(bridge.get("text") or "")[:100],
                            extras={"quality": b_quality, "source": "converge_loop"},
                        )
                        # Phase D: System ACh boost — converge loop bridge.
                        if b_quality > 0.5:
                            try:
                                from ..substrate.horizon import get_global_state
                                get_global_state().rgk.s_ach_feed(
                                    node_creation_rate=0.0, bridge_quality=b_quality)
                            except Exception as e:
                                log.debug(f"[dmn_converge] ACh feed failed: {e}")
            except Exception as e:
                log.debug(f"[cognitive_loop] converge step {step} {action}: {e}")
                break

        final_nodes = len(_graph.get("nodes", []))
        from collections import Counter
        actions_count = Counter(actions_log)

        # Forced synthesis — общий helper `force_synthesize_top` из
        # graph_logic. Один source of truth для DMN + graph-tab autorun.
        forced_synthesis = None
        forced_confidence = None
        try:
            from ..memory.graph_logic import force_synthesize_top
            syn = force_synthesize_top(n=5, lang="ru", max_tokens=3000)
            if syn:
                forced_synthesis = syn["text"]
                forced_confidence = syn["confidence"]
                self._record_baddle_action(
                    "dmn_converge_synthesis",
                    text=f"[converge synthesis] {forced_synthesis[:100]}",
                    extras={"quality": forced_confidence or 0.5,
                             "source": "dmn_converge"},
                )
                log.info(f"[cognitive_loop] forced synth node #{syn.get('node_idx')} conf {forced_confidence}")
        except Exception as e:
            log.debug(f"[cognitive_loop] forced synth failed: {e}")

        wall_s = round(time.time() - wall_start, 1)
        if exit_reason == "converged" and final_action in ("stable", "done"):
            status_emoji = "✓"
            status_text = f"сошлось за {steps_taken} шагов ({wall_s}s)"
        elif exit_reason == "wall_time_limit":
            status_emoji = "⏱"
            status_text = f"wall-time лимит ({wall_s}s, {steps_taken} шагов)"
        elif exit_reason == "stalled_no_growth":
            status_emoji = "⊘"
            status_text = f"stall — нет роста {stall_window} шагов подряд ({steps_taken} total)"
        else:
            status_emoji = "⋯"
            status_text = f"MAX_STEPS {max_steps} ({wall_s}s)"
        summary_txt = (f"🔁 DMN converge: {status_emoji} {status_text}. "
                       f"Актов: {dict(actions_count)}. Нод стало: {final_nodes}.")
        if forced_synthesis:
            summary_txt += f"\n💡 Синтез (conf {forced_confidence}): {forced_synthesis[:150]}"

        log.info(f"[cognitive_loop] DMN converge done: {summary_txt}")
        return Signal(
            type="dmn_converge",
            urgency=0.5,
            content={
                "type": "dmn_converge",
                "severity": "info",
                "text": summary_txt,
                "text_en": summary_txt,
                "steps_taken": steps_taken,
                "final_action": final_action,
                "exit_reason": exit_reason,
                "wall_s": wall_s,
                "actions_count": dict(actions_count),
                "final_node_count": final_nodes,
                "synthesis": forced_synthesis,
                "synthesis_confidence": forced_confidence,
            },
            expires_at=ctx.now + 7200,   # 2h
            dedup_key="dmn_converge",
            source="detect_dmn_converge",
        )

    def _run_dmn_continuous(self, ctx) -> Optional[Signal]:
        """DMN pump-bridge между двумя удалёнными нодами графа.

        Side effects: _record_baddle_action(dmn_bridge) в граф через workspace.
        Filter: quality > 0.5 AND len(text) >= 10 — пустой LLM-output не emit.

        Returns: Signal с urgency = 0.2 + 0.7 × quality, или None.
        Phase B (2026-04-25): экстрагировано из _check_dmn_continuous,
        emission через workspace primitive — dispatcher → _emit_alert (W14.5c).
        """
        if len(_graph.get("nodes", [])) < 4:
            return None
        # Adaptive idle: интервал растягивается _idle_multiplier'ом — чем
        # выше combined_burnout тем реже pump. При burnout=0 — стандартные
        # 10 мин, при burnout=1 — 100 мин. Без бинарных порогов.
        if not self._throttled_idle("_last_dmn", self.DMN_INTERVAL):
            return None

        self.set_thinking("pump", {"source": "dmn"})
        try:
            bridge = self._run_pump_bridge(max_iterations=1, save=False)
        finally:
            self.clear_thinking()

        # Guard: пустой/слишком короткий текст моста = LLM-generation failed,
        # alert без тела был бы как пустой «🔗 DMN-инсайт:» — skip.
        if not bridge:
            return None
        quality = bridge.get("quality", 0)
        bridge_text = (bridge.get("text") or "").strip()
        if quality <= 0.5 or len(bridge_text) < 10:
            return None

        # Phase D: System ACh boost — DMN нашёл значимый мост (quality > 0.5).
        # Closes 50% отложенных Phase D feeders (см. docs/neurochem-design.md §6.5).
        # bridge_quality передаётся как secondary feeder; node_creation_rate здесь 0
        # (этот канал кормится в _advance_tick).
        try:
            from ..substrate.horizon import get_global_state
            get_global_state().rgk.s_ach_feed(
                node_creation_rate=0.0, bridge_quality=quality)
        except Exception as e:
            log.debug(f"[dmn_bridge] ACh feed failed: {e}")

        return Signal(
            type="dmn_bridge",
            urgency=min(1.0, 0.2 + 0.7 * quality),
            content={
                "type": "dmn_bridge",
                "severity": "info",
                "text": f"DMN-инсайт: {bridge_text[:80]} (quality {quality:.0%})",
                "text_en": f"DMN insight: {bridge_text[:80]} (quality {quality:.0%})",
                "bridge": bridge,
            },
            expires_at=ctx.now + 1800,   # 30 мин — bridge stale fast
            dedup_key="dmn_bridge",
            source="detect_dmn_bridge",
        )
