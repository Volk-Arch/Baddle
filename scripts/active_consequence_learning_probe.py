"""active_consequence_learning_probe — the substrate ASKS «что с этим делать?» about a named object whose
CONSEQUENCE it doesn't know, and the answer teaches it (Igor: довести активное обучение следствий).

The next rung of «рождение вопроса» on vision: an object has a NAME (self-learned + taught) but no W_asym
edge forward — the missing side is now the CONSEQUENCE. So the substrate, standing at a known thing it
doesn't know what to DO about, asks — and the answer teaches `learn_object_consequence` (object → action).

  1 · a NAMED object with no consequence is a candidate — the substrate asks «что делать?», live S2.
  2 · the human ANSWERS → the object gets its consequence (teach_object_consequence).
  3 · it does NOT ask again — an object whose consequence is known is settled.

Live LLM (qwen) + semantic embedder (nomic).

Run: PYTHONIOENCODING=utf-8 BADDLE_EMBED_MODEL=text-embedding-nomic-embed-text-v2-moe \
     .venv/Scripts/python.exe scripts/active_consequence_learning_probe.py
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
    if not rt._llm_active():
        print("  [SKIP] LLM not active.")
        return 1

    # stand in for see_object: a NAMED, held object with NO consequence yet, that my own act has
    # already broken against — the gate is «мир перестал слушаться при нём», not dwell and not
    # nearness (Igor 07-25). Where that break COMES FROM is measured on the real motor tract in
    # `consequence_grounding_probe`; here it is state, so this probe stays about the QUESTION.
    rt._object_proj = BeliefCore(n_units=256, seed=101)
    rt._object_protos = {}
    oid = "obj1"
    rt._object_protos[oid] = rt._object_proj._project(np.asarray(rt.text_encoder.encode("красный светофор"), dtype=float))
    rt._object_named = {oid: "красный светофор"}
    rt._object_held = {oid}
    rt._object_grounded = {oid: 0.3}
    rt._object_weight = {oid: 5.0}
    rt._object_pos = {oid: {"cx": 0.5, "cy": 0.4, "bbox": [10, 10, 40, 40]}}

    fails = []

    # ═══ 1 · a named object with no consequence → the substrate asks «что делать?» ═══
    print("=== 1 · named object, no consequence → the substrate asks «что делать?» (live S2) ===")
    print(f"   object {oid} named {rt._object_named[oid]!r}, consequence = {rt.object_consequence(oid)!r}")
    events = []
    rt._emit_event = lambda k, v: events.append((k, v))
    rt._curious_about_consequence()
    q = [v for k, v in events if k == "consequence_question"]
    asking = getattr(rt, "_consequence_asking", None)
    if q:
        print(f"   question: {q[0].get('text')!r}")
    s1 = bool(q) and asking == oid
    print(f"   {_ok(s1)} — the substrate asked what to DO about the known object\n")
    if not s1:
        fails.append("1: no consequence question was asked")

    # ═══ 2 · the human answers → the consequence is taught ═══
    print("=== 2 · the human answers «стоп» → the consequence is bound (object → action) ===")
    taught = rt.teach_object_consequence("стоп") if asking else None
    got = rt.object_consequence(oid)
    print(f"   taught {taught!r} → consequence now {got!r}")
    s2 = taught == oid and got == "стоп"
    print(f"   {_ok(s2)} — the answer bound the consequence to the object it asked about\n")
    if not s2:
        fails.append(f"2: the answer did not teach the consequence (got {got!r})")

    # ═══ 3 · it does NOT ask again — the consequence is known ═══
    print("=== 3 · an object with a known consequence is not re-asked ===")
    events.clear()
    rt._curious_about_consequence()
    reasked = any(v.get("object") == oid for k, v in events if k == "consequence_question")
    print(f"   re-asked the now-settled object: {reasked}")
    s3 = not reasked
    print(f"   {_ok(s3)} — curiosity moves on once the consequence is known\n")
    if not s3:
        fails.append("3: it re-asked about an object whose consequence is known")

    print("=== verdict ===")
    if not fails:
        print("  ⊙ THE ACTIVE CONSEQUENCE LOOP CLOSES: the substrate knows WHAT an object is but not what to")
        print("    DO, so it asks «что с этим делать?», the answer teaches object → action (W_asym), and it")
        print("    doesn't ask again. The same «рождение вопроса» as the name, one rung up — the missing side")
        print("    is now the CONSEQUENCE. Next: the consequence steers the motor act (active inference).")
        return 0
    print("  **FAIL** — the active consequence loop is not whole:")
    for f in fails:
        print(f"    ✗ {f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
