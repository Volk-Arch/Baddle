"""self_learning_probe — самообучение в ПОКОЕ: дрейф находит СВОЙ causal-разрыв и закрывает его.

docs/how-baddle-works.md § «Сны наяву». The loop pieces all existed; the missing link was that gaps were
born ONLY from user input. Now the daydream drift (_daydream_drift → _maybe_self_gap), when it
wanders onto a node whose causal neighbourhood is INCOMPLETE (one side missing), notes the
substrate's OWN gap — so the graph grows from the drift, not only from the user. The existing
surface→scout→ingest→REM chain closes it; an unanswerable gap (the oracle has no knowledge) retires
to DORMANT without hurting the mood.

This is a push-gate like hermeticity_probe: it drives the REAL methods (not a re-implementation) and
exits NONZERO if the loop is broken — so it can't go green while the pipe is dry. It checks:

  1. core hook — a rest-walk over a causal graph BIRTHS self-gaps (open_question, trigger=drift_self_gap);
  2. not from noise — never on a causally-complete node, a lone/ungrounded node, or alien key-mash;
  3. typed right — missing cause → «почему», missing effect → «к чему»;
  4. rate is bounded — far fewer gaps than drift-visits (dedup + sharp-edge + energy brakes ⇒ no storm);
  5. energy brake — an exhausted substrate (energy < floor) opens no new loops;
  6. converge — a drift lingering on one node does NOT re-open the same gap (dedup);
  7. close — the oracle filling the missing side closes the gap (DA reward);
  8. dormant — repeated dry probes retire the gap WITHOUT a felt/DA sting, and it stops surfacing.

Offline (char encoder) — proves the MECHANICS. The live LLM scout itself is covered by
scout_pointed_probe; here _resolve_or_retire_gap is driven directly so the outcome logic is gated.

Run:  python scripts/self_learning_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")   # offline embedder, no LM Studio
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import faulthandler
faulthandler.dump_traceback_later(300, exit=True)

import numpy as np

# Several causally-linked threads written into the GRAPH (followed_by) so _load_belief_window pulls
# real chains and causal_completion has cause/effect to walk. The threads vary in topic/strength so
# present_overlap (edge sharpness) has a REAL distribution — the sharp-edge brake is only meaningful
# on a graph richer than a single chain (a toy 2-node chain has two overlap levels = a false test).
# Chain START = no cause → «почему»; END = no effect → «к чему»; MIDDLE = complete; LONE/ALIEN = noise.
THREADS = [
    ["на улице начался сильный дождь", "из-за дождя земля стала мокрой",
     "поэтому я надел резиновые сапоги", "так что ноги остались сухими"],
    ["я выпил много крепкого кофе вечером", "из-за кофеина никак не мог уснуть",
     "всю ночь я ворочался в постели", "наутро был совершенно разбитый"],
    ["друг внезапно позвал меня в поход", "мы поднялись высоко в горы",
     "оттуда открылся вид на долину"],
    ["кошка опрокинула вазу со стола", "вода разлилась по всему столу",
     "и книга на столе совсем промокла"],
]
LONE = "случайная мысль про далёкие галактики"   # no edges → both sides empty (оторванность, not a gap)
ALIEN = "qwfp zxcv hjkl bnm asdf ghjk"            # unreadable form → form brake
FILL = "а потом простыл и слёг с температурой"     # an «effect» the oracle could add after a dry END


def _ok(c):
    return "PASS" if c else "**FAIL**"


def _build():
    """Build the full multi-thread causal graph. Returns (rt, threads_ids) where threads_ids[i]
    is the node-id list of THREADS[i]."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.substrate.energy = 1.0
    threads_ids = []
    for th in THREADS:
        ids = [rt.graph.add_node(t, node_type="user_message", topic="chat") for t in th]
        for a, b in zip(ids, ids[1:]):
            rt.graph.add_edge(a, b, "followed_by")
        threads_ids.append(ids)
    rt.graph.add_node(LONE, node_type="user_message", topic="chat")
    return rt, threads_ids


def _force_sharp_open(rt):
    """Fixture: warm the edge-sharpness distribution to a low baseline so ANY real causal edge reads
    as an outlier → the sharp-edge brake passes. Lets PART B/C/D test the OTHER brakes in isolation
    (it sets the distribution the real `_edge_sharpness_outlier` judges against — it doesn't bypass it)."""
    rt._edge_sharp_mean, rt._edge_sharp_m2, rt._edge_sharp_n = 0.0, 0.0, 10


STARTS = [th[0] for th in THREADS]
ENDS = [th[-1] for th in THREADS]
MIDDLES = [t for th in THREADS for t in th[1:-1]]


def _emission(rt, text):
    """A daydream emission pointing at `text` (the felt channel needs a 7-d signature)."""
    try:
        sp = [float(p) for p in rt._state_phase_signature()]
    except Exception:
        sp = [0.0] * 7
    return {"text": text, "state_phases": sp, "valence": 0.0, "z": 2.0}


def _self_gaps(rt):
    return [n for n in rt.graph.nodes
            if getattr(n, "type", "") == "open_question"
            and (getattr(n, "extras", {}) or {}).get("trigger") == "drift_self_gap"]


def main() -> None:
    from process.open_question import (
        _resolve_or_retire_gap, retire_dormant, open_questions, MAX_ASKS)

    from process.open_question import note_gap
    fails = []

    # ─────────────────────────────────────────────────────────────────────────────
    # PART A — rest-walk births self-gaps on causal-incomplete nodes, and ONLY there.
    # ─────────────────────────────────────────────────────────────────────────────
    print("=== A. rest-walk → self-gaps from the drift (no user) ===")
    rt, _tids = _build()
    assert not rt._user_present(), "fresh runtime must read as 'no user' for the rest loop"
    walk = [t for th in THREADS for t in th] + [LONE, ALIEN]
    VISITS = len(walk) * 4
    for i in range(VISITS):                              # a long default-mode wander over every node
        rt.substrate.energy = 1.0                        # keep energy up for PART A (B tests that brake)
        rt._daydream_drift(_emission(rt, walk[i % len(walk)]))
    gaps = _self_gaps(rt)
    born = len(gaps) > 0
    print(f"   {VISITS} drift-visits → {len(gaps)} self-gaps born   {_ok(born)}")
    for g in gaps:
        print(f"      • [{(g.extras or {}).get('gap_kind')}] {g.text[:50]}")
    if not born:
        fails.append("A: core hook silent — no self-gap born from the drift (dead pipe)")

    # 2. not from noise — never on a complete middle, the lone node, or the alien form.
    def _cls(t):
        if t in STARTS: return "start"
        if t in ENDS: return "end"
        if t in MIDDLES: return "middle"
        return "noise"   # LONE / ALIEN
    bad = [g for g in gaps if _cls(g.text) in ("middle", "noise")]
    print(f"   gaps from noise/complete-node: {len(bad)}   {_ok(not bad)}")
    if bad:
        fails.append(f"A: gap born from noise/complete node ({[b.text[:30] for b in bad]})")

    # 3. typed right — EVERY start-gap is «почему», every end-gap is «к чему».
    mistyped = [g for g in gaps
                if (_cls(g.text) == "start" and (g.extras or {}).get("gap_kind") != "почему")
                or (_cls(g.text) == "end" and (g.extras or {}).get("gap_kind") != "к чему")]
    has_typed = any(_cls(g.text) in ("start", "end") for g in gaps)
    print(f"   typed by position (start→почему, end→к чему): mistyped={len(mistyped)}   "
          f"{_ok(has_typed and not mistyped)}")
    if mistyped or not has_typed:
        fails.append("A: gap kinds wrong — a gap not typed by its causal position")

    # 4. rate bounded — far fewer gaps than visits (brakes work, no storm).
    bound = max(4, VISITS // 6)
    bounded = len(gaps) <= bound
    print(f"   rate: {len(gaps)} gaps / {VISITS} visits ≤ {bound}   {_ok(bounded)}  (no storm)")
    if not bounded:
        fails.append(f"A: storm — {len(gaps)} gaps in {VISITS} visits (brakes leaking)")

    # ─────────────────────────────────────────────────────────────────────────────
    # PART B — energy brake: exhausted → no new loops (with sharpness warmed open).
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n=== B. energy brake — exhausted substrate opens no loops ===")
    rt2, _t2 = _build()
    end_txt = ENDS[0]
    _force_sharp_open(rt2)
    before = len(_self_gaps(rt2))
    rt2.substrate.energy = 0.2                            # below _SELF_GAP_ENERGY_FLOOR (0.5)
    for _ in range(10):
        _force_sharp_open(rt2)
        rt2._daydream_drift(_emission(rt2, end_txt))      # the END gap — but exhausted
    spent_block = len(_self_gaps(rt2)) == before
    print(f"   energy 0.2 → gaps added: {len(_self_gaps(rt2)) - before}   {_ok(spent_block)}  (brake holds)")
    if not spent_block:
        fails.append("B: energy brake leaked — opened a loop while exhausted")
    # and with energy restored it CAN open (so the brake isn't just always-off)
    rt2.substrate.energy = 1.0
    _force_sharp_open(rt2)
    rt2._daydream_drift(_emission(rt2, end_txt))
    opened = len(_self_gaps(rt2)) > before
    print(f"   energy restored → opens again: {_ok(opened)}  (brake is energy, not a mute)")
    if not opened:
        fails.append("B: never opens even rested — hook is dead, not gated")

    # ─────────────────────────────────────────────────────────────────────────────
    # PART C — converge: a drift lingering on one node doesn't re-open the same gap.
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n=== C. converge — no duplicate gap on the same node ===")
    end_gaps = [g for g in _self_gaps(rt2) if g.text == end_txt]
    for _ in range(15):                                   # hammer the SAME end node
        rt2.substrate.energy = 1.0
        _force_sharp_open(rt2)
        rt2._daydream_drift(_emission(rt2, end_txt))
    end_gaps_after = [g for g in _self_gaps(rt2) if g.text == end_txt]
    no_dup = len(end_gaps_after) == len(end_gaps) and len(end_gaps) >= 1
    print(f"   end-node gaps: {len(end_gaps)} → {len(end_gaps_after)} after 15 more visits   {_ok(no_dup)}")
    if not no_dup:
        fails.append(f"C: dedup failed — {len(end_gaps)}→{len(end_gaps_after)} gaps on one node (scatter)")

    # ─────────────────────────────────────────────────────────────────────────────
    # PART D — outcome: oracle fills the side → close; can't → dormant WITHOUT a sting.
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n=== D. close vs dormant (the «нет знаний» path) ===")
    # D1 — RESOLVED: take an END gap (effect missing), add the effect edge, re-resolve → answered.
    rtc, idc = _build()
    end_ids = idc[0]                                      # first thread's node ids
    gid = note_gap(rtc, ENDS[0], state_phases=[0.0] * 7, gap_kind="к чему")
    gnode = rtc.graph.get_node(gid)
    gnode.extras["trigger"] = "drift_self_gap"
    da_before = float(rtc.loop.state.chem[0])
    fill_id = rtc.graph.add_node(FILL, node_type="user_message", topic="chat")  # the oracle's answer
    rtc.graph.add_edge(end_ids[-1], fill_id, "followed_by")                      # END now HAS an effect
    _resolve_or_retire_gap(rtc, gnode)
    closed = (gnode.extras or {}).get("status") == "answered"
    da_after = float(rtc.loop.state.chem[0])
    print(f"   oracle filled effect → status={gnode.extras.get('status')} {_ok(closed)}   "
          f"DA {da_before:.3f}→{da_after:.3f} {_ok(da_after >= da_before)} (reward)")
    if not closed:
        fails.append("D1: gap not closed even though the missing causal side was filled")

    # D2 — DORMANT: a gap whose side is NEVER filled → after MAX_ASKS dry probes → dormant,
    #      and crucially WITHOUT hurting mood (no _curiosity_unmet): valence + DA untouched.
    rtd, _t4 = _build()
    qid = note_gap(rtd, STARTS[0], state_phases=[0.0] * 7, gap_kind="почему")  # cause missing, unfillable
    qn = rtd.graph.get_node(qid)
    qn.extras["trigger"] = "drift_self_gap"
    val_before = getattr(rtd.loop, "_pending_felt_valence", None)
    da0 = float(rtd.loop.state.chem[0])
    var_before = (qn.alpha * qn.beta) / (((qn.alpha + qn.beta) ** 2) * (qn.alpha + qn.beta + 1.0))
    for _ in range(MAX_ASKS + 1):                        # dry probes — the cause is never added
        _resolve_or_retire_gap(rtd, qn)
    val_after = getattr(rtd.loop, "_pending_felt_valence", None)
    da1 = float(rtd.loop.state.chem[0])
    var_after = (qn.alpha * qn.beta) / (((qn.alpha + qn.beta) ** 2) * (qn.alpha + qn.beta + 1.0))
    is_dormant = (qn.extras or {}).get("status") == "dormant"
    felt_untouched = (val_before == val_after) and abs(da1 - da0) < 1e-9
    settled = var_after < var_before
    surfaces = qn in open_questions(rtd)
    print(f"   {MAX_ASKS + 1} dry probes → status={qn.extras.get('status')} {_ok(is_dormant)}")
    print(f"   mood untouched (no sting): valence {val_before}→{val_after}, DA {da0:.3f}→{da1:.3f}  {_ok(felt_untouched)}")
    print(f"   loop settled (variance {var_before:.4f}→{var_after:.4f}) {_ok(settled)}   "
          f"still surfaces: {surfaces} {_ok(not surfaces)}")
    if not is_dormant:
        fails.append("D2: unfillable gap did not retire to dormant — eternal scout drain")
    if not felt_untouched:
        fails.append("D2: dormant retirement HURT the mood (valence/DA moved — Igor: must not)")
    if surfaces:
        fails.append("D2: dormant gap still surfaces (scout would keep draining)")

    # ─────────────────────────────────────────────────────────────────────────────
    # PART E — reactivation: a dormant gap CLOSES itself when knowledge later arrives.
    # Uses a SINGLE clean chain so the belief window stays topical — with the char encoder a
    # 4-topic graph loads almost everything into the window (char cos is high between any Russian
    # texts) and causal_completion blurs to both-none; the api encoder (nomic) discriminates, so
    # the window is topical and this is honest there. The mechanic under test is completion-accuracy,
    # not graph richness.
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n=== E. dormant revives → closes when knowledge arrives ===")
    from api.runtime import Runtime
    from process.open_question import retire_dormant
    rte = Runtime(auto_load=False)
    rte.substrate.energy = 1.0
    chain = ["на улице начался сильный дождь", "из-за дождя земля стала мокрой",
             "поэтому я надел резиновые сапоги", "так что ноги остались сухими"]
    cids = [rte.graph.add_node(t, node_type="user_message", topic="chat") for t in chain]
    for a, b in zip(cids, cids[1:]):
        rte.graph.add_edge(a, b, "followed_by")
    qide = note_gap(rte, chain[0], state_phases=[0.0] * 7, gap_kind="почему")  # START: cause missing
    qne = rte.graph.get_node(qide)
    qne.extras["trigger"] = "drift_self_gap"
    retire_dormant(rte, qide)                              # force it dormant («нет знаний»)
    was = (qne.extras or {}).get("status")
    # knowledge arrives: add the missing CAUSE before the start node (causally-related, distinct)
    cause_id = rte.graph.add_node("набежали тучи и захолодало перед грозой",
                                  node_type="user_message", topic="chat")
    rte.graph.add_edge(cause_id, cids[0], "followed_by")   # cause → START (START now HAS a cause)
    _force_sharp_open(rte)
    rte._daydream_drift(_emission(rte, chain[0]))          # drift revisits the topic
    revived = (qne.extras or {}).get("status")
    print(f"   dormant({was}) + knowledge on the topic → status={revived}   {_ok(revived == 'answered')}")
    if revived != "answered":
        fails.append("E: dormant gap did not close when knowledge arrived (causal completed)")

    # ── verdict ──
    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — self-learning-at-rest loop is broken:")
        for f in fails:
            print(f"    ✗ {f}")
        sys.exit(1)
    print("  PASS — the drift finds its OWN causal gaps, learns within bounds, and retires the")
    print("  unknowable ones without hurting the mood. The graph grows itself at rest.")


if __name__ == "__main__":
    main()
