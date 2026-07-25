"""consequence_steers_action_probe — the CONSEQUENCE of what I see steers the act (Igor: следствие правит
действие), through active inference, not a reflex table.

An object carries a consequence (красный светофор → стоп). This closes perception→action: a held object
whose consequence means STOP/AVOID predicts a NEGATIVE outcome for continuing, GO a positive one — the
object→action edge (W_asym) reaching `_predicted_action_outcome`, the gate that already lets a predicted
result hold an act back. No hand-set «if red then brake»: the bias is substrate-relative to the semantic
stop↔go axis, so a NEW stop-like consequence steers the same way.

  1 · a held STOP-object (красный → стоп) → NEGATIVE outcome bias (hold back / act).
  2 · a held GO-object (зелёный → ехать) → POSITIVE bias (continue).
  3 · nothing with a consequence in view → None (no fabricated steer).
  4 · the bias reaches `_predicted_action_outcome` (active inference actually reads it).

Semantic embedder (nomic).

Run: PYTHONIOENCODING=utf-8 BADDLE_EMBED_MODEL=text-embedding-nomic-embed-text-v2-moe \
     .venv/Scripts/python.exe scripts/consequence_steers_action_probe.py
"""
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


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main():
    os.environ["BADDLE_TEXT_ENCODER"] = "api"
    os.environ.setdefault("BADDLE_EMBED_MODEL", "text-embedding-nomic-embed-text-v2-moe")
    from api.runtime import Runtime
    from core.belief_core import BeliefCore
    rt = Runtime(auto_load=False)
    try:
        rt.text_encoder.encode("проверка")
    except Exception as e:
        print(f"  [SKIP] semantic embedder unavailable ({e}).")
        return 1

    rt._object_proj = BeliefCore(n_units=256, seed=101)
    rt._object_protos = {}

    def plant(oid, name):
        rt._object_protos[oid] = rt._object_proj._project(np.asarray(rt.text_encoder.encode(name), dtype=float))

    plant("red", "красный светофор")
    plant("green", "зелёный светофор")
    plant("pit", "яма на дороге")
    plant("cloud", "облако")
    rt.learn_object_consequence("red", "стоп")
    rt.learn_object_consequence("green", "ехать")
    rt.learn_object_consequence("pit", "объехать")

    fails = []

    # ═══ 1 · a STOP-object → negative outcome bias ═══
    print("=== 1 · held STOP-object (красный → стоп) → NEGATIVE outcome bias ===")
    rt._object_held = {"red"}
    b_red = rt._consequence_outcome_bias()
    print(f"   красный светофор (стоп) → bias {b_red:+.3f}" if b_red is not None else "   None")
    s1 = b_red is not None and b_red < 0
    print(f"   {_ok(s1)} — seeing a stop-object predicts a negative outcome for continuing\n")
    if not s1:
        fails.append(f"1: stop-object did not bias negative ({b_red})")

    # ═══ 2 · a GO-object → positive bias ═══
    print("=== 2 · held GO-object (зелёный → ехать) → POSITIVE outcome bias ===")
    rt._object_held = {"green"}
    b_green = rt._consequence_outcome_bias()
    print(f"   зелёный светофор (ехать) → bias {b_green:+.3f}" if b_green is not None else "   None")
    s2 = b_green is not None and b_green > 0
    print(f"   {_ok(s2)} — seeing a go-object predicts a positive outcome for continuing\n")
    if not s2:
        fails.append(f"2: go-object did not bias positive ({b_green})")
    # and the pit (объехать = an act, avoid) should also read non-positive
    rt._object_held = {"pit"}
    b_pit = rt._consequence_outcome_bias()
    print(f"   (яма → объехать → bias {b_pit:+.3f} — an act needed, ≤ go)\n" if b_pit is not None else "")

    # ═══ 3 · nothing with a consequence → None ═══
    print("=== 3 · nothing with a consequence in view → None (no fabricated steer) ===")
    rt._object_held = {"cloud"}
    b_cloud = rt._consequence_outcome_bias()
    rt._object_held = set()
    b_empty = rt._consequence_outcome_bias()
    print(f"   облако (no consequence) → {b_cloud!r} · empty field → {b_empty!r}")
    s3 = b_cloud is None and b_empty is None
    print(f"   {_ok(s3)} — no consequence in view, no steer\n")
    if not s3:
        fails.append(f"3: fabricated a steer with no consequence ({b_cloud}, {b_empty})")

    # ═══ 4 · the bias reaches active inference ═══
    print("=== 4 · the consequence bias reaches `_predicted_action_outcome` (active inference reads it) ===")
    rt._object_held = {"red"}
    pred = rt._predicted_action_outcome()          # no rated history → prediction IS the consequence bias
    print(f"   with красный in view, predicted action outcome = {pred!r}")
    s4 = pred is not None and pred < 0
    print(f"   {_ok(s4)} — active inference holds the act back when a stop-object is seen\n")
    if not s4:
        fails.append(f"4: consequence did not reach active inference ({pred})")

    print("=== verdict ===")
    if not fails:
        print(f"  ⊙ THE CONSEQUENCE STEERS THE ACT: красный→стоп biases the predicted outcome negative")
        print(f"    ({b_red:+.2f}), зелёный→ехать positive ({b_green:+.2f}), nothing-in-view no steer, and it")
        print("    reaches `_predicted_action_outcome` — the object→action edge steering the motor act through")
        print("    active inference, substrate-relative (stop↔go), no reflex table. Perception predicts, act follows.")
        return 0
    print("  **FAIL** — the consequence does not steer the act:")
    for f in fails:
        print(f"    ✗ {f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
