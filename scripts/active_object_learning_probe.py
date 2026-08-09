"""active_object_learning_probe — the substrate ASKS «что это?» about a known-but-nameless object, and
the answer teaches it (Igor: «субстрат спрашивает человека, а тот отвечает»).

The visual spiral's naming, closed the active way: see_object self-learns a durable identity (address),
but with no word it is «крутится на языке» — recognised, held, nameless. So the substrate does the
epistemic act (active inference): it asks, with a deictic pointer, and the human's answer teaches the
name — a teacher that then ATROPHIES (the address carries recognition, the word only scaffolds). This is
«рождение вопроса» (wave-operations) on vision: the missing side is the NAME of a known object.

  1 · a DURABLE object forms (recurs on a drive) — the thing worth asking about.
  2 · the substrate FORMULATES a question about it, deictic (points without naming), live S2.
  3 · the human ANSWERS → the object is NAMED (teach_object_name), the recogniser learns the word.
  4 · it does NOT ask again — a named thing is not re-questioned (curiosity is about the UNKNOWN).

Live LLM (qwen). Needs media/carla_route (frames + depths). Run:
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/active_object_learning_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from process.carla_host import nearness  # noqa: E402  — метры капчура → канал субстрата (небо = 0)


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main():
    DATA = os.path.join(_ROOT, "media", "carla_route")
    if not os.path.exists(os.path.join(DATA, "frames.npy")) or not os.path.exists(os.path.join(DATA, "depths.npy")):
        print(f"  [SKIP] needs frames+depths in {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    frames = np.load(os.path.join(DATA, "frames.npy"), mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    rt = Runtime(auto_load=False)
    if not rt._llm_active():
        print("  [SKIP] LLM not active — the substrate cannot phrase its question.")
        return 1

    fails = []

    # ═══ 1 · a DURABLE object forms on the drive ═══
    print("=== 1 · a durable self-learned object forms (recurs on the drive) ===")
    for i in range(len(frames)):
        rt.see_object(np.asarray(frames[i], dtype=float), nearness(depths[i]))
    weights = getattr(rt, "_object_weight", {})
    durable = [(w, oid) for oid, w in weights.items() if w >= 3.0]
    print(f"   {len(weights)} objects · {len(durable)} durable (recurred ≥3×)")
    s1 = len(durable) >= 1
    print(f"   {_ok(s1)} — there is a recurring object worth asking about\n")
    if not s1:
        fails.append("1: no durable object formed to ask about")
        print("=== verdict ===\n  INCONCLUSIVE — no durable object on this footage.")
        return 1

    # ═══ 2 · the substrate FORMULATES a deictic question, live ═══
    print("=== 2 · the substrate asks «что это?» — deictic, live S2 ===")
    # ⊙ The question is opened by my own ACT breaking against the thing (Igor 07-25) — «газую, а
    # дерево держит» — not by dwelling on it. Give ONE durable object that lived break, the way the
    # motor backfill delivers it; the rest of the drive stays clean, which is why they raise no
    # question («не про каждое здание»). Where the break comes from: `consequence_grounding_probe`.
    _, target = max(durable)
    rt._object_held = {target}
    rt._ground_consequence(0.3)
    events = []
    rt._emit_event = lambda k, v: events.append((k, v))       # capture the emitted question
    rt._curious_about_object()
    q = [v for k, v in events if k == "object_question"]
    asked = getattr(rt, "_object_asking", None)
    if q:
        print(f"   deixis: {q[0].get('deixis')!r}")
        print(f"   question: {q[0].get('text')!r}")
    s2 = bool(q) and bool(asked)
    print(f"   {_ok(s2)} — the substrate pointed at a known object and asked its name\n")
    if not s2:
        fails.append("2: the substrate did not formulate a question")

    # ═══ 3 · the human ANSWERS → the object is NAMED ═══
    print("=== 3 · the human answers → the object is named (teacher, will atrophy) ===")
    taught = rt.teach_object_name("столб") if asked else None
    named = getattr(rt, "_object_named", {})
    print(f"   taught object {taught!r} → name {named.get(taught)!r}")
    s3 = taught is not None and named.get(taught) == "столб"
    print(f"   {_ok(s3)} — the answer bound the word to the object the substrate asked about\n")
    if not s3:
        fails.append("3: the answer did not teach the name")

    # ═══ 4 · it does NOT ask again about a named thing ═══
    print("=== 4 · a named thing is not re-questioned (curiosity is about the UNKNOWN) ===")
    events.clear()
    # force other objects below the durable bar so only the just-named one could be re-asked
    still_unnamed = [oid for oid, w in weights.items() if w >= 3.0 and oid not in named]
    rt._curious_about_object()
    reasked_named = any(v.get("object") == taught for k, v in events if k == "object_question")
    print(f"   after teaching, other durable-unnamed objects: {len(still_unnamed)}")
    print(f"   re-asked the NAMED object: {reasked_named}")
    s4 = not reasked_named
    print(f"   {_ok(s4)} — the named object is settled; curiosity moves to the still-unknown\n")
    if not s4:
        fails.append("4: it re-asked about an already-named object")

    print("=== verdict ===")
    if not fails:
        print("  ⊙ THE ACTIVE LOOP CLOSES: the substrate recognises an object it cannot name, ASKS «что это?»")
        print("    with a deictic pointer, the human's answer teaches the word, and it does not ask again.")
        print("    «Крутится на языке» for vision, resolved by an epistemic act — the teacher scaffolds, the")
        print("    self-learned address carries recognition. Next: the taught word atrophies as the object")
        print("    recurs named, and place_says_itself speaks these self-learned-then-named objects.")
        return 0
    print("  **FAIL** — the active loop is not whole:")
    for f in fails:
        print(f"    ✗ {f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
