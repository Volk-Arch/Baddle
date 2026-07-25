"""spiral_recursion_probe — does the naming spiral TURN more than once? (floor-1 names → floor-2 name)

Naming one metawell is a rung; the SPIRAL is the same operation on its own result. This asks whether a
chunk-of-chunks built from NAMED floor-1 metawells reads out through their NAMES (not their raw concretes)
and earns its OWN floor-2 name — «животные, растения, еда» → «существа» / «продукты природы». If it does,
naming is recursive: a named rung participates as an element wherever it sits, and the spiral climbs.

Two things are under test, both on the real organs:
  · RECURSIVE READ-OUT — `_readable_itog` of a floor-2 chunk returns the floor-1 NAMES (a named sub-chunk
    is a leaf), not the eight underlying concretes. That is the subsumption made recursive.
  · A FLOOR-2 NAME — S2 names the floor-2 metawell from those floor-1 names, the wave gates it, and it
    reads out as one word.

Live LLM (qwen) + semantic embedder (nomic). ⚠ both must be loaded on :1234.

Run: PYTHONIOENCODING=utf-8 BADDLE_TEXT_ENCODER=api \
     BADDLE_EMBED_MODEL=text-embedding-nomic-embed-text-v2-moe \
     .venv/Scripts/python.exe scripts/spiral_recursion_probe.py
"""
import os
import sys

os.environ["BADDLE_TEXT_ENCODER"] = "api"
os.environ.setdefault("BADDLE_EMBED_MODEL", "text-embedding-nomic-embed-text-v2-moe")

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

# three floor-1 themes with STRONG hypernyms the gate reliably accepts (measured: 3/3 named). Their L2 is
# a wide category (объекты/мир) — the point is that the spiral TURNS, not that the top word is poetic.
THEMES = {
    "животные":  ["собака", "кошка", "птица", "рыба", "лошадь", "корова"],
    "растения":  ["роза", "дуб", "трава", "сосна", "ромашка", "куст"],
    "транспорт": ["машина", "поезд", "самолёт", "велосипед", "корабль", "автобус"],
}
BG = ["машина", "поезд", "закон", "число", "музыка", "радость", "гнев", "город",
      "река", "гора", "ветер", "деньги", "книга", "окно", "дорога", "время"]


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    try:
        rt.text_encoder.encode("проверка")
    except Exception as e:
        print(f"  [SKIP] semantic embedder unavailable ({e}).")
        return 1
    if not rt._llm_active():
        print("  [SKIP] LLM not active.")
        return 1

    def ph(w):
        return bc._project(np.asarray(rt.text_encoder.encode(w), dtype=float))

    # mixed-theme background as concepts — the gate's control (a mature field knows many themes)
    for w in BG:
        bc._durable_concepts["bg_" + w] = [ph(w), 1.0]

    fails = []

    # ═══ 1 · three floor-1 metawells form and each EARNS a name ═══
    print("=== 1 · three floor-1 metawells crystallise and are named ===")
    L1 = []
    seen = set()
    for name, members in THEMES.items():
        for w in members:
            nid = rt.graph.add_node(w, embedding=np.asarray(rt.text_encoder.encode(w), dtype=float).tolist())
            bc.accrete_window([(str(nid), ph(w))], fray=1.0, capacity=3, chunk_min=3)
        fresh = [k for k in bc._durable_chunks if str(k).startswith("chunk:") and k not in seen]
        if not fresh:
            print(f"   [WARN] theme «{name}» laid no chunk")
            continue
        ck = fresh[0]
        seen.add(ck)
        rt._maybe_name_chunk()                            # live S2 + gate — while this theme is still held
        got = bc.chunk_name(ck)
        print(f"   «{name}»: {ck}  → named {got!r}  (members read {rt._readable_itog({ck: None})})")
        L1.append((ck, bc._durable_chunks[ck][0].copy(), got))
        # HARD context switch — clear working memory so the next theme forms its OWN chunk (else the
        # still-held chunk merges with the next theme into a mixed chunk-of-chunks). durable chunks survive.
        bc._hold.clear()
        bc._hold_phases.clear()
    named = [x for x in L1 if x[2]]
    s1 = len(named) >= 2
    print(f"   {_ok(s1)} — {len(named)}/3 floor-1 metawells earned a name\n")
    if not s1:
        fails.append(f"1: only {len(named)}/3 floor-1 chunks were named")

    # ═══ 2 · a floor-2 chunk-of-chunks forms from the named rungs ═══
    print("=== 2 · a floor-2 chunk-of-chunks forms from the named floor-1 rungs ===")
    for ck, cph, _ in L1:                                 # re-activate the named rungs into working memory
        bc.accrete_window([(ck, cph)], fray=1.0, capacity=9, chunk_min=3)
    bc.accrete_window([("J", np.random.default_rng(0).uniform(0, 2 * np.pi, bc.n))],
                      fray=6.0, capacity=1, chunk_min=3)   # a jump ages the rungs → they compress together
    L2 = [k for k in bc._durable_chunks
          if str(k).startswith("chunk:") and str(k).count("chunk:") >= 2]
    key2 = L2[-1] if L2 else None
    print(f"   floor-2 key: {key2!r}")
    s2 = key2 is not None
    print(f"   {_ok(s2)} — a chunk-of-chunks crystallised\n")
    if not s2:
        fails.append("2: no floor-2 chunk-of-chunks formed")

    # ═══ 3 · RECURSIVE READ-OUT — floor-2 reads through the floor-1 NAMES, not the concretes ═══
    print("=== 3 · recursive read-out — floor-2 reads the floor-1 NAMES, not raw concretes ===")
    s3 = False
    if key2:
        words = rt._readable_itog({key2: None})
        l1names = {x[2] for x in named}
        concretes = {m for th in THEMES.values() for m in th}
        thru_names = [w for w in words if w in l1names]
        leaked = [w for w in words if w in concretes]
        print(f"   floor-2 read-out: {words}")
        print(f"   through floor-1 names: {thru_names} · leaked concretes: {leaked}")
        s3 = len(thru_names) >= 2 and not leaked
        print(f"   {_ok(s3)} — the upper floor participates through its rungs, not their parts\n")
        if not s3:
            fails.append(f"3: floor-2 didn't read through names (names={thru_names}, leaked={leaked})")

    # ═══ 4 · the floor-2 metawell EARNS its own name ═══
    print("=== 4 · the floor-2 metawell earns its own name (the spiral turns again) ===")
    s4 = False
    if key2:
        rt._maybe_name_chunk()
        name2 = bc.chunk_name(key2)
        print(f"   floor-2 named: {name2!r}")
        after = rt._readable_itog({key2: None})
        print(f"   floor-2 now reads out as: {after}")
        s4 = bool(name2) and after == [name2]
        print(f"   {_ok(s4)} — a floor-2 abstraction the substrate named ITSELF, from floor-1 names\n")
        if not s4:
            fails.append(f"4: floor-2 was not named / didn't subsume (name={name2!r}, read={after})")

    print("=== verdict ===")
    if fails:
        print("  **FAIL** — the spiral does not turn cleanly twice:")
        for f in fails:
            print(f"    ✗ {f}")
        return 1
    l2 = bc.chunk_name(key2)
    print(f"  PASS — floor-1 {sorted(n[2] for n in named)} → floor-2 «{l2}». The spiral turns:")
    print("  a named rung is an element of the next floor, read through its NAME, and the next floor")
    print("  earns its own name in turn. Recursion by the same operation — no new mechanism (litmus).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
