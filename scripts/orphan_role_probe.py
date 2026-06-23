"""orphan_role_probe — does ladder step-4 (role-cluster) cut FALSE orphanhood? (litmus before wiring)

Igor 2026-06-23, ladder step 4 (#1), build the probe before the wiring. Today an input with no STANDOUT
node → `_input_is_open` = True → orphanhood / question (step 5). But step 4 says: an input can have no exact
node yet still be ENGAGED by FORM — landing in a known role-cluster (live_role_probe: role-sentences cluster
across domains). The distinction to measure:

  · SETTLED   — a standout node exists (top ≫ background) → engaged by the node (step 1), not open.
  · ROLE-GAP  — NO standout (top doesn't beat background) BUT background is HIGH (a role-cluster is there) →
                engaged by FORM (step 4) — should NOT be a false orphan.
  · TRULY-ORPHAN — no standout AND background LOW (nothing resembles it) → real orphan → question (step 5).

So step 4 = «open (no standout) + background-resonance HIGH → engaged, not orphan». This probe checks that
ROLE-GAP separates from ALIEN by the background level, on the SAME retrieval `_input_is_open` already uses.

Verdict: ROLE-GAP background ≫ ALIEN background → step-4 cleanly rescues false orphans while leaving true
ones → safe to wire into `_input_is_open`. Else background doesn't separate them → form-engagement unreliable.

Run (real embedder):  python scripts/orphan_role_probe.py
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
from process.open_question import _input_is_open  # noqa: E402

TRAIN = [
    # role «центр» across domains
    "ядро находится в центре атома",
    "солнце находится в центре солнечной системы",
    "глава стоит в центре семьи",
    # role «периферия»
    "электрон находится на периферии атома",
    "дети растут на периферии семьи",
    # unrelated facts (graph isn't only role-sentences)
    "вчера весь день шёл холодный дождь",
    "этот кофе слишком горький на вкус",
    "поезд опоздал на двадцать минут",
    "я починил старый деревянный стул",
]

TESTS = [
    ("SETTLED", "ядро в центре атома"),                       # ≈ trained → standout node
    ("ROLE-GAP", "столица расположена в центре страны"),      # new domain, same ЦЕНТР role → cluster, no node
    ("ROLE-GAP", "вожак в центре звериной стаи"),             # another new center-role domain
    ("ALIEN", "квантовая криптография использует фотоны"),    # no node, no role
    ("ALIEN", "налоговая декларация подаётся в апреле"),      # no node, no role
]


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    print(f"encoder: {type(enc).__name__}\n", flush=True)
    for t in TRAIN:
        rt.graph.add_node(t, node_type="user_message", topic="chat")

    from core.phase_memory import adaptive_resonance_threshold, _ADAPTIVE_MIN_SAMPLES

    print(f"{'label':>10}  {'open?':>5}  {'top':>5} {'bg_mean':>7} {'bar':>5}  input")
    print("-" * 92)
    rows = []
    for label, text in TESTS:
        emb = np.asarray(enc.encode(text), dtype=float)
        hits = rt.graph.retrieve_similar(emb, top_k=24, min_similarity=0.0, scope="graph",
                                         exclude_types={"baddle_response", "wave_response"})
        sims = [float(s) for nid, s in hits
                if (rt.graph.get_node(nid) and (rt.graph.get_node(nid).text or "").strip() != text.strip())]
        top = sims[0] if sims else 0.0
        rest = np.asarray(sims[1:]) if len(sims) > 1 else np.asarray([0.0])
        bg_mean = float(rest.mean())
        bar = float(adaptive_resonance_threshold(rest)) if len(sims) > _ADAPTIVE_MIN_SAMPLES else float("nan")
        is_open = _input_is_open(rt, text)
        rows.append((label, is_open, top, bg_mean))
        print(f"{label:>10}  {str(is_open):>5}  {top:5.2f} {bg_mean:7.3f} {bar:5.2f}  {text[:48]}")

    # background level separates ROLE-GAP (form present) from ALIEN (nothing)?
    rg = [bg for lab, op, tp, bg in rows if lab == "ROLE-GAP"]
    al = [bg for lab, op, tp, bg in rows if lab == "ALIEN"]
    print(f"\n── background-resonance (form signal) ──")
    print(f"   ROLE-GAP bg_mean: {np.mean(rg):+.3f}   ALIEN bg_mean: {np.mean(al):+.3f}   "
          f"margin {np.mean(rg) - np.mean(al):+.3f}")

    print("\n── verdict ──")
    # step-4 rule: open AND bg_mean ≥ midpoint → engaged by form; open AND bg low → true orphan
    mid = (np.mean(rg) + np.mean(al)) / 2
    print(f"   proposed step-4 threshold (bg ≥ {mid:.3f} when open = engaged-by-form):")
    for label, is_open, top, bg in rows:
        if not is_open:
            verdict = "SETTLED (node)"
        elif bg >= mid:
            verdict = "ROLE-ENGAGED (step 4 — not orphan)"
        else:
            verdict = "TRULY-ORPHAN (step 5 question)"
        print(f"     {label:>10}: {verdict}")
    sep = np.mean(rg) - np.mean(al)
    print("\n   " + ("STEP-4 VIABLE — role-gaps rescued from false orphanhood by background-resonance, aliens "
                     f"stay orphan (margin {sep:+.3f}). Safe to wire into _input_is_open."
                     if sep > 0.08 else
                     f"background doesn't separate (margin {sep:+.3f}) — form-engagement unreliable, don't wire."))


if __name__ == "__main__":
    main()
