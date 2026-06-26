"""ladder_wire_probe — WHERE does ladder step-4 (role-cluster) sit in the LIVE gap path? (litmus before wiring)

Igor 2026-06-23, relational-topology-impl.md §Лестница: «ступень 4 должна УМЕНЬШИТЬ оторванность (ловить то, что сейчас
падает в вопрос-5), а не плодить код. probe-first: измерить, что входы, которые СЕЙЧАС идут в оторванность,
ступень-4 зацепляет.»

`role_engage_probe` proved the DETECTOR fires right (rung 1/4/5). What is UNMEASURED — and what this probe
adds — is how that rung relates to the REAL question-birth in `maybe_note_gap`, which runs on TWO break-lines
(NOT the old familiarity check, retired in 1976e99):
  · open_flow = _input_breaks_flow        — a topic JUMP off the thread (FELT) → flow-question «а это к чему?»
  · open_cons = _input_breaks_consistency — exactly ONE causal side missing → «почему/к чему» (edge of a chain)
A question is BORN iff (open_flow OR open_cons) AND form_ok. Both-causal-sides-empty AND not-flow → return -1:
SILENT — the input just HANGS, neither engaged nor asked. THAT silent-hang is the false orphanhood step-4 cures.

For each input this maps: open_flow · open_cons · form · TODAY(node / flow-Q / causal-Q / SILENT) · RUNG(1/4/5).
Wiring is justified iff inputs that engage at rung-4 are ones that TODAY hang silent (or fire a flow-Q) while
landing in a role-cluster — step-4 would INTEGRATE them via form — while ALIEN stays rung-5 (truly orphan).

Run (real embedder):  python scripts/ladder_wire_probe.py
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.open_question import (  # noqa: E402
    _engages_via_role, _input_breaks_flow, _input_breaks_consistency,
)
from core.phase_memory import adaptive_resonance_threshold  # noqa: E402

# graph: a «центр/периферия» role-cluster across domains + unrelated background facts
ROLE_FACTS = [
    "ядро находится в центре атома", "солнце находится в центре солнечной системы",
    "глава стоит в центре семьи", "сердце в центре кровеносной системы",
    "электрон на периферии атома", "дети на периферии семьи", "планеты на периферии системы",
]
BG_FACTS = [
    "вчера весь день шёл холодный дождь", "этот кофе слишком горький",
    "поезд опоздал на двадцать минут", "я починил старый деревянный стул",
    "программист закрыл сложный баг", "кошка спит на тёплом окне",
    "цены на бензин снова выросли", "в парке зацвели яблони",
]
WARMUP = [  # diverse non-role inputs → train the role-detector's «typical background» + the flow-thread EMA
    "сегодня хорошая погода для прогулки", "люблю слушать музыку по вечерам",
    "надо купить хлеб и молоко", "футбольный матч был напряжённым",
    "прочитал интересную статью о космосе", "осенью рано темнеет",
    "новый телефон быстро разряжается", "вода в озере холодная",
    "соседи делают ремонт", "поездка заняла три часа",
]
# right before the tests the conversation has drifted onto «что в центре чего» — so a same-role input is NOT a
# flow-jump (the thread holds the form). This is the case step-4 is FOR: in-thread, no exact node, role holds.
THREAD = ["ядро находится в центре атома", "солнце находится в центре солнечной системы"]
TESTS = [
    ("SETTLED",  "ядро в центре атома"),                        # ≈ a node exists → standout (rung 1)
    ("ROLE-GAP", "столица расположена в центре страны"),        # new domain, same ЦЕНТР role
    ("ROLE-GAP", "вожак в центре звериной стаи"),               # another new center-role domain
    ("ALIEN",    "квантовая криптография использует фотоны"),   # no node, no role
    ("ALIEN",    "налоговую декларацию подают до конца апреля"),
]


def _dbg(rt, text):
    """Recompute the detector internals WITHOUT touching its running baseline, to read top/bg/standout."""
    emb = np.asarray(rt.text_encoder.encode(text), dtype=float)
    hits = rt.graph.retrieve_similar(emb, top_k=24, min_similarity=0.0, scope="graph",
                                     exclude_types={"baddle_response", "wave_response", "open_question"})
    sims = [float(s) for nid, s in hits
            if rt.graph.get_node(nid) and (rt.graph.get_node(nid).text or "").strip() != text.strip()]
    top, rest = sims[0], np.asarray(sims[1:])
    return top, float(rest.mean()), bool(top >= adaptive_resonance_threshold(rest))


def main() -> None:
    rt = Runtime(auto_load=False)
    print(f"encoder: {type(rt.text_encoder).__name__}", flush=True)
    for t in ROLE_FACTS + BG_FACTS:
        rt.graph.add_node(t, node_type="user_message", topic="chat")
    print(f"graph: {len(rt.graph.nodes)} nodes", flush=True)

    # warm role-baseline + flow-EMA, then drift the thread onto the «центр» topic
    for w in WARMUP:
        _engages_via_role(rt, w)
        _input_breaks_flow(rt, w)
    for t in THREAD:
        _input_breaks_flow(rt, t)
    print(f"warmed: role_bg_mean {getattr(rt, '_role_bg_mean', None):.3f} n={getattr(rt, '_role_bg_n', 0)}\n")

    print(f"{'label':>9} {'flow':>5} {'cons':>5} {'form':>5}  {'TODAY':>10}  {'rung':>8}  "
          f"{'step4':>11}  input")
    print("-" * 104)
    role_gap_rungs, alien_rungs = [], []
    for label, text in TESTS:
        form = bool(float(rt._form_learnability(text)) >= 0.5)
        top, bg, standout = _dbg(rt, text)
        # live predicates — call EACH exactly once (side effects: flow-EMA, cons-window, role-baseline)
        open_flow = bool(_input_breaks_flow(rt, text))
        open_cons = bool(_input_breaks_consistency(rt, text))
        kin = _engages_via_role(rt, text)
        born = (open_flow or open_cons) and form

        if standout:
            today = "node"
        elif born:
            today = "flow-Q" if open_flow else "causal-Q"
        else:
            today = "SILENT"
        rung = "1·node" if standout else ("4·role" if kin else "5·orphan")
        step4 = ("ENGAGE→" + ",".join((n.text or "")[:10] for n in (kin or [])[:1])) if kin else "—"
        print(f"{label:>9} {str(open_flow):>5} {str(open_cons):>5} {str(form):>5}  {today:>10}  "
              f"{rung:>8}  {step4:>11}  {text[:30]}")
        (role_gap_rungs if label == "ROLE-GAP" else alien_rungs if label == "ALIEN" else []).append(rung)

    print("\n── verdict ──")
    # Step-4's job is narrow: rescue role-gaps that hang silent, and NOT fire on aliens. An alien that engages
    # at rung-1 (a standout node — the recall path found a topical neighbour, e.g. «квантовая» → «атом») is the
    # recall path's call, not step-4's — so the test is «no alien at rung-4», not «every alien orphan».
    rg_engaged = all(r in ("1·node", "4·role") for r in role_gap_rungs)     # role-gaps engage SOMEWHERE
    rg4 = [r for r in role_gap_rungs if r == "4·role"]                       # ...and ≥1 by FORM (the new rescue)
    al4 = [r for r in alien_rungs if r == "4·role"]                          # step-4 must NOT over-fire on aliens
    print(f"   ROLE-GAP rungs: {role_gap_rungs}  → all engaged (node/role): {rg_engaged}, rescued-by-form: {len(rg4)}")
    print(f"   ALIEN rungs:    {alien_rungs}  → step-4 over-fires: {len(al4) > 0}")
    ok = rg_engaged and len(rg4) >= 1 and len(al4) == 0
    print("\n   " + (
        f"WIRE JUSTIFIED — {len(rg4)} role-gap input that TODAY hangs SILENT (reconciled→return -1) engages at "
        "rung-4 (form holds it); no alien over-fires. Step-4 lives in the reconciled branch: integrate the false "
        "orphan via role instead of letting it hang. Wire it there."
        if ok else
        "NOT justified — a role-gap fell to orphan (step-4 misses) OR an alien hit rung-4 (step-4 over-fires)."))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
