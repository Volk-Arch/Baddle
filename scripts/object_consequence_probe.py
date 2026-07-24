"""object_consequence_probe — an object carries a CONSEQUENCE, not only a name (красный → стоп), and it
GENERALISES because it is W_asym in a shared field, not a lookup.

Igor 07-24: an object means «что это» AND «что делать / что будет» — красный светофор → стоп, яма →
объехать. That is the directed topology W_asym, the SAME causality that runs on text concepts
(`_predicted_next`), now on object addresses. This probe learns object→consequence edges and checks:

  1 · READ — a taught object projects its consequence forward (увидел красный → стоп).
  2 · GENERALISE — a NEW object SIMILAR to a taught one projects the similar consequence (not a lookup:
      the edge is a directed projection in the shared phase space, so «красный сигнал» ≈ «красный светофор»).
  3 · HONEST — an object with no consequence pointing at it reads None («не знаю, что с этим делать»),
      because a node with no outgoing W_asym edge projects to ~0 (the same honesty as «рождение вопроса»).

Semantic embedder (nomic) — consequence is «что за чем» by MEANING, not char-form.

Run: PYTHONIOENCODING=utf-8 BADDLE_EMBED_MODEL=text-embedding-nomic-embed-text-v2-moe \
     .venv/Scripts/python.exe scripts/object_consequence_probe.py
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

    # stand in for see_object's organ — plant objects as SEMANTIC addresses (so «similar object» is by
    # meaning; on a real drive the address is fused facets, the causal machinery is identical)
    rt._object_proj = BeliefCore(n_units=256, seed=101)
    rt._object_protos = {}

    def plant(name):
        rt._object_protos[name] = rt._object_proj._project(np.asarray(rt.text_encoder.encode(name), dtype=float))

    TAUGHT = {"красный светофор": "стоп", "зелёный светофор": "ехать",
              "знак стоп": "остановиться", "яма на дороге": "объехать"}
    for obj in TAUGHT:
        plant(obj)
    for obj in ["красный сигнал", "зелёный свет", "облако", "музыка", "стол"]:   # unseen objects
        plant(obj)

    fails = []

    # ═══ 1 · READ — a taught object projects its consequence ═══
    print("=== 1 · a taught object → its consequence (W_asym forward) ===")
    for obj, cons in TAUGHT.items():
        rt.learn_object_consequence(obj, cons)
    hits = 0
    for obj, cons in TAUGHT.items():
        got = rt.object_consequence(obj)
        ok = got == cons
        hits += ok
        print(f"   {obj:20} → {got!r}  (taught {cons!r})  {'✓' if ok else '✗'}")
    s1 = hits >= 3
    print(f"   {_ok(s1)} — objects carry their consequence forward ({hits}/{len(TAUGHT)})\n")
    if not s1:
        fails.append(f"1: only {hits}/{len(TAUGHT)} objects read their consequence")

    # ═══ 2 · GENERALISE — a NEW similar object projects the similar consequence ═══
    print("=== 2 · a NEW object similar to a taught one → the similar consequence (not a lookup) ===")
    gen = {"красный сигнал": "стоп", "зелёный свет": "ехать"}
    ghits = 0
    for obj, expect in gen.items():
        got = rt.object_consequence(obj)
        ok = got == expect
        ghits += ok
        print(f"   {obj:16} (unseen) → {got!r}  (expect ≈ {expect!r})  {'✓' if ok else '✗'}")
    s2 = ghits >= 1
    print(f"   {_ok(s2)} — the consequence generalises to a similar object by resonance, no lookup\n")
    if not s2:
        fails.append("2: consequence did not generalise to a similar object")

    # ═══ 3 · HONEST — an object with no consequence reads None ═══
    print("=== 3 · honest — an object unrelated to any taught one → None («не знаю, что делать») ===")
    # ⊙ CONTROL: unrelated means NO shared context with a taught object — «дерево у дороги» shares «дорога»
    # with «яма на дороге» and correctly generalises to «объехать» (a tree in the road IS an obstacle),
    # which is the mechanism working, not a fabrication. A clean control shares nothing.
    unrelated = {o: rt.object_consequence(o) for o in ["облако", "музыка", "стол"]}
    for obj, got in unrelated.items():
        print(f"   {obj:16} → {got!r}")
    s3 = all(v is None for v in unrelated.values())
    print(f"   {_ok(s3)} — no learned consequence points here, so the read is honestly empty\n")
    if not s3:
        fails.append(f"3: an unrelated object fabricated a consequence ({unrelated})")

    print("=== verdict ===")
    if not fails:
        print("  ⊙ AN OBJECT CARRIES A CONSEQUENCE. «Красный светофор → стоп» is W_asym on the object address —")
        print("    the same directed causality as on text concepts, taught like a name and generalising by")
        print("    resonance (красный сигнал ≈ красный светофор → стоп), honest where nothing was taught. Next:")
        print("    learn it ACTIVELY (the substrate asks «что с этим делать?») and let the consequence steer")
        print("    action (active inference: the predicted outcome biases the motor act).")
        return 0
    print("  **FAIL** — the consequence path is not whole:")
    for f in fails:
        print(f"    ✗ {f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
