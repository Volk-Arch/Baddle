"""hermeticity_probe — взросление ГЕРМЕТИЧНО? (Igor 2026-06-18, roadmap «do first»).

The danger this catches: a probe that calls the substrate's internals DIRECTLY stays green while
the LIVE chat path quietly leaks. That is exactly how `d90b58f` happened — the causal-grounding block
never reached the prompt (`llm_gateway.chat` got `text_encoder=None` → AttributeError → silently empty),
yet every belief/causal probe passed, because they fed the encoder by hand. The maturation pipes can
leak invisibly.

So this is NOT a synthetic vitals run. It drives the REAL production path — `rt.chat()`, the very method
the `/api/chat` route wraps — on a FRESH substrate, then measures whether talking GENUINELY grows it:

  · belief / world-model  — graph nodes + followed_by edges + the belief_core working-window size on a
                            fixed probe (the RAM slice the wave loads per input — grows WITH the graph).
  · grounding in the reply — which grounding blocks actually reached the ASSEMBLED prompt
                            (read off `rt._last_llm_system_prompt`, the same string the LLM sees — NOT
                            an internal call). wave/rag = own memory surfacing; causal = the d90b58f pipe.
  · self-core (resident)  — does REM consolidation crystallise lived nodes into the resident core that
                            survives a context swap (`belief_core._resident_nodes`).

A PLATEAU under live chat = a leaking pipe (growth should not flatline while the substrate is being
lived with). The probe exits nonzero on a LEAK so it can gate a push, like substrate_vitals.

Needs the local LLM + embedder up (localhost:1234). Run:
  BADDLE_TEXT_ENCODER=api python scripts/hermeticity_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import faulthandler
faulthandler.dump_traceback_later(900, exit=True)

import numpy as np

# Grounding blocks by their header marker in the assembled prompt (process/llm_gateway.py). Each pipe
# carries a DIFFERENT kind of «своё содержание» into the reply; we watch which actually arrive.
BLOCKS = {
    "wave":    "Всплыло у тебя",            # hippocampal recall — own memory surfaced (grows from chat)
    "causal":  "Причинно — из твоей",       # ← the pipe that leaked in d90b58f
    "rag":     "Связанное из твоей памяти",  # neocortex/graph relational recall
    "self":    "О СЕБЕ",                     # self-physics corpus (self_ingest)
    "process": "Чем ты занимался",           # lived actions
    "felt":    "Сейчас внутри тебя",         # current felt state
}

# A coherent, causally-linked thread — so followed_by chains grow AND the causal completion has a real
# chain to walk (cause/effect to fill). The substrate should, by the end, surface its OWN earlier words.
THREAD = [
    "привет, меня зовут Игорь, я работаю врачом в больнице",
    "на этой неделе было очень много пациентов, я сильно устал",
    "из-за усталости я стал хуже спать по ночам",
    "когда я не высыпаюсь, на следующий день мне трудно сосредоточиться",
    "вчера из-за невнимательности я чуть не ошибся с назначением",
    "эта мысль меня напугала, я весь день переживал",
    "от переживаний к вечеру разболелась голова",
    "я понял, что так больше нельзя, надо что-то менять",
    "решил, что с понедельника начну раньше ложиться спать",
    "ещё хочу сократить число смен, чтобы меньше выматываться",
    "надеюсь, если высплюсь, то снова смогу работать спокойно",
    "расскажи, что ты запомнил про мою ситуацию и к чему всё идёт",
]
# Control questions about what was SAID — own memory should surface (wave/rag), and on the causal
# chain the causal pipe should fire at least once (after d90b58f it must, before it never did).
CONTROLS = [
    "почему я стал хуже спать?",
    "к чему привела моя усталость?",
    "что я решил изменить и зачем?",
]

# Module-level accumulator — which blocks reached the prompt across ALL chat calls in the run.
_blocks_ever: dict[str, int] = {k: 0 for k in BLOCKS}


def _scan_prompt(rt) -> dict[str, bool]:
    """Read the REAL assembled prompt (what the LLM saw) and report which grounding blocks landed."""
    sp = getattr(rt, "_last_llm_system_prompt", None) or ""
    present = {name: (marker in sp) for name, marker in BLOCKS.items()}
    for name, ok in present.items():
        if ok:
            _blocks_ever[name] += 1
    return present


def _belief_window(rt, probe_emb) -> int:
    """How many nodes the wave loads into belief_core's working window for a typical query — the RAM
    slice pulled from the graph (disk). Grows WITH the graph as more relevant material accumulates."""
    try:
        from process.open_question import _load_belief_window
        _load_belief_window(rt, probe_emb)
        bc = getattr(rt.substrate, "belief_core", None)
        return int(bc.n_nodes) if bc is not None else 0
    except Exception:
        return -1


def measure(rt, probe_emb) -> dict:
    g = [n for n in rt.graph.nodes if getattr(n, "scope", "graph") == "graph"]
    bc = getattr(rt.substrate, "belief_core", None)
    return {
        "nodes": len(g),
        "followed_by": len(rt.graph.get_edges("followed_by")),
        "caused_by": len(rt.graph.get_edges("caused_by")),
        "window": _belief_window(rt, probe_emb),
        "resident": len(getattr(bc, "_resident_nodes", {})) if bc else 0,
        "phase_mem": len(rt.substrate.phase_memory),
    }


def _row(i, m, blocks=None):
    b = ""
    if blocks is not None:
        b = "  " + " ".join(n[0].upper() if blocks[n] else "." for n in BLOCKS)
    print(f"  {i:>3} | nodes {m['nodes']:>3}  fb {m['followed_by']:>3}  cb {m['caused_by']:>2}  "
          f"window {m['window']:>3}  resid {m['resident']:>2}  pmem {m['phase_mem']:>3}{b}")


def main() -> int:
    print("=" * 92)
    print("hermeticity_probe — does LIVE chat (rt.chat, the prod path) REALLY grow the substrate?")
    print("=" * 92)

    rt = __import__("api.runtime", fromlist=["Runtime"]).Runtime(auto_load=False)
    probe_emb = np.asarray(rt.text_encoder.encode("моя работа и усталость"), dtype=float)
    print(f"  fresh Runtime up; encoder={type(rt.text_encoder).__name__}\n")
    print(f"  {'#':>3} | growth signals  (window = belief working-window on a fixed probe)")
    print(f"      |  blocks reaching the REAL prompt: {' '.join(n[0].upper()+'='+n for n in BLOCKS)}")

    base = measure(rt, probe_emb)
    _row("0", base)
    traj = [base]

    # ── Phase 1 — live conversation through the production path ──────────────────────────────
    print("\n  ── живой разговор (rt.chat — прод-путь) ──")
    for i, msg in enumerate(THREAD, 1):
        try:
            rt.chat(msg)
        except Exception as e:  # noqa: BLE001
            print(f"  turn {i} FAILED: {e}")
            break
        blocks = _scan_prompt(rt)
        m = measure(rt, probe_emb)
        traj.append(m)
        _row(i, m, blocks)

    # ── Phase 2 — grounding on questions about what was SAID ─────────────────────────────────
    print("\n  ── grounding: спрашиваю о сказанном, смотрю РЕАЛЬНЫЙ prompt ──")
    ctrl_recall = 0
    for q in CONTROLS:
        try:
            rt.chat(q)
        except Exception as e:  # noqa: BLE001
            print(f"  control «{q[:40]}» FAILED: {e}")
            continue
        b = _scan_prompt(rt)
        own = b["wave"] or b["rag"]            # own memory surfaced into the reply
        ctrl_recall += int(own)
        tags = " ".join(n for n in BLOCKS if b[n]) or "—"
        print(f"    «{q[:46]:46s}» own_recall={own}  blocks: {tags}")

    # ── Phase 3 — REM consolidation → resident self-core ────────────────────────────────────
    print("\n  ── REM-консолидация → резидентное self-ядро ──")
    lived = sum(1 for n in rt.graph.nodes
                if getattr(n, "scope", "") == "graph" and int(getattr(n, "replay_touches", 0)) > 0)
    try:
        from process.pump import pump_node as pump_fn
        from process.rem_cycle import run_rem_cycle
        summary = run_rem_cycle(
            rt.graph, pump_fn, rt.text_encoder, rt.llm_gateway, rt.substrate, rt.loop.state,
            skip_emotional=True, skip_creative=True, skip_nrem=True,
            skip_pruning=True,
        )
        print(f"    wave_replay: {summary.get('wave_replay')}")
        print(f"    belief_resident: {summary.get('belief_resident')}")
    except Exception as e:  # noqa: BLE001
        print(f"    REM FAILED: {e}")
    after = measure(rt, probe_emb)
    lived_after = sum(1 for n in rt.graph.nodes
                      if getattr(n, "scope", "") == "graph" and int(getattr(n, "replay_touches", 0)) > 0)
    print(f"    lived nodes (replay_touches>0): {lived} → {lived_after};  resident now: {after['resident']}")

    # ── Verdicts ────────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 92)
    end = traj[-1]
    leaks: list[str] = []

    # T1 — belief/world-model grows from chat (nodes + causal-temporal edges)
    grew = end["nodes"] > base["nodes"] and end["followed_by"] > base["followed_by"]
    print(f"  T1 belief растёт:        nodes {base['nodes']}→{end['nodes']}  "
          f"followed_by {base['followed_by']}→{end['followed_by']}  "
          f"window {base['window']}→{end['window']}   {'OK' if grew else 'LEAK'}")
    if not grew:
        leaks.append("belief не растёт из чата")

    # T1b — no plateau: growth in the SECOND half of the thread is still > 0
    if len(traj) >= 5:
        mid = traj[len(traj) // 2]
        late_growth = (end["nodes"] - mid["nodes"]) + (end["followed_by"] - mid["followed_by"])
        plateau = late_growth <= 0
        print(f"  T1b без плато:           прирост во 2-й половине = {late_growth}   "
              f"{'PLATEAU' if plateau else 'OK'}")
        if plateau:
            leaks.append("плато роста при живом чате (труба течёт)")

    # T2 — grounding: own memory reaches the REAL prompt on questions about what was said
    g_ok = ctrl_recall > 0
    print(f"  T2 grounding (recall):   own-memory блок дошёл в prompt на {ctrl_recall}/{len(CONTROLS)} "
          f"контрольных   {'OK' if g_ok else 'LEAK'}")
    if not g_ok:
        leaks.append("своя память не доходит в реальный prompt")

    # T2b — the d90b58f pipe specifically: did the causal block EVER reach the prompt?
    causal_n = _blocks_ever["causal"]
    causal_ok = causal_n > 0
    print(f"  T2b causal-канал (d90b58f): causal-блок дошёл {causal_n}× за прогон   "
          f"{'OK' if causal_ok else 'LEAK — труба d90b58f суха'}")
    if not causal_ok:
        leaks.append("causal-блок ни разу не дошёл в prompt (класс d90b58f)")
    print(f"       все блоки за прогон: " + ", ".join(f"{k}={v}" for k, v in _blocks_ever.items()))

    # T3 — resident self-core crystallises from REM. The probe must NOT mask the very leak it exists
    # to catch: a SKIP on «no lived nodes» would hide a dry pipe. So the honest distinction is —
    # no snapshots at all → SKIP (nothing to consolidate); snapshots present but REM consolidated
    # ZERO (replay_touches all 0) → LEAK (the resident pipe can never fill).
    if after["phase_mem"] <= 0:
        print(f"  T3 резидент (REM):       нет снимков phase_memory — SKIP")
    elif lived_after == 0:
        print(f"  T3 резидент (REM):       REM прогнал реплеи по {after['phase_mem']} снимкам, но НИ ОДИН "
              f"узел не прожит (replay_touches=0) → резидент не нарастёт   LEAK")
        leaks.append("REM консолидирует 0 узлов — резидентная труба суха "
                     "(snap.phases 6/64-d ≠ felt-штамп узла 7-d)")
    else:
        res_ok = after["resident"] > 0
        print(f"  T3 резидент (REM):       lived={lived_after}  resident={after['resident']}   "
              f"{'OK' if res_ok else 'LEAK'}")
        if not res_ok:
            leaks.append("REM не кристаллизует резидентное ядро из прожитого")

    print("=" * 92)
    if leaks:
        print(f"  ВЕРДИКТ: течь ({len(leaks)}) — " + "; ".join(leaks))
        return 1
    print("  ВЕРДИКТ: герметично — живой чат реально растит субстрат, grounding доходит, резидент крепнет.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
