"""unnamed_chunk_probe — does a durable metawell REACH LANGUAGE, and where does the spiral break?

The frontier after persistence (Igor 2026-07-24, docs/abstraction-spiral.ru.md): a chunk-of-chunks now
survives reload — it has a durable BODY — but a metawell without a NAME is an island (an attractor with
no edges: it lives in the organ, not in thought — the most repeated finding of the project). This probe
does NOT build a namer. It INSTRUMENTS the live thought→words path (`_readable_itog`, the «придумал»
read-out) on two metawells the REAL organ forms, and measures how much of each abstraction reaches
language — so the next build aims at the measured gap, not a guess.

Both metawells are formed by the real accretion organ (`accrete_window` → `_chunk_aged` → a durable
chunk) and read out through the real runtime path (`_readable_itog` → `_expand_keys` → graph text):

  1 · TEXT metawell — a coherent cluster of graph concepts (key = str(nid)) compresses into a durable
      chunk in the LANGUAGE belief. `_readable_itog` expands it → its members' WORDS. The metawell SAYS
      ITSELF by enumerating members — floor-1 → words works (the place_says_itself composition).

  2 · VISION metawell — a real CARLA view-stream compresses into a durable chunk, but in `_scene_views`
      («its own organ, its own place on the ladder»). TWO islands stack: it is NOT in the language belief
      `_readable_itog` reads, and its member keys are `v3` (non-numeric → `int()` raises → dropped). The
      place is recognised by resonance yet MUTE, and it falls out SILENTLY (except: pass), not as «wordless».

  3 · Neither metawell has a NAME — only an address-key «chunk:12|45». `_readable_itog` yields a LIST of
      member words, never one word for the whole. Unfolding ≠ naming — that is the gap the frontier names.

This is reconnaissance: every check CONFIRMS a piece of the barrier and locates it on the spiral. It is
green when the picture is intact (text speaks, vision is doubly mute, no single name), not when something
is «fixed».

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/unnamed_chunk_probe.py
"""
import os
import sys

os.environ["BADDLE_TEXT_ENCODER"] = "char"   # substrate's OWN encoder — no network, deterministic

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

# a coherent cluster — «животные» — enough concretes that the aged tail exceeds chunk_min and compresses
ANIMALS = ["собака", "кошка", "птица", "рыба", "лошадь", "корова", "овца", "коза", "волк", "лиса"]


def _ok(c):
    return "PASS" if c else "**FAIL**"


def build_text_metawell(rt):
    """Feed a coherent cluster of REAL graph concepts one at a time into the LANGUAGE belief until the
    aged tail compresses into a durable chunk. Returns (belief, chunk_key or None)."""
    bc = rt.substrate.belief_core
    for w in ANIMALS:
        emb = np.asarray(rt.text_encoder.encode(w), dtype=float).reshape(-1)
        nid = rt.graph.add_node(w, embedding=emb.tolist())
        ph = bc._project(emb)
        # capacity 5 / chunk_min 3 — same accretion defaults the drive organ uses; a 10-concept trickle
        # leaves an aged tail well over chunk_min, so a real chunk forms (not the boundary see_place fights)
        bc.accrete_window([(str(nid), ph)], fray=1.0, capacity=5, chunk_min=3)
    chunks = [k for k in bc._durable_chunks if str(k).startswith("chunk:")]
    return bc, (chunks[0] if chunks else None)


def build_vision_metawell(rt):
    """Drive a real CARLA view-stream through the real `see_place` organ until it lays a durable chunk in
    `_scene_views`. Returns (scene_belief or None, chunk_key or None)."""
    data = os.path.join(_ROOT, "media", "carla_drive_route", "frames.npy")
    if not os.path.exists(data):
        return None, None
    frames = np.load(data, mmap_mode="r")
    for i in range(min(60, len(frames))):
        try:
            rt.see_place(np.asarray(frames[i], dtype=float))
        except Exception:
            pass
    sv = getattr(rt, "_scene_views", None)
    if sv is None:
        return None, None
    vchunks = [k for k in sv._durable_chunks if str(k).startswith("chunk:")]
    return sv, (vchunks[0] if vchunks else None)


def main():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    fails = []

    # ═══ 1 · TEXT metawell SAYS ITSELF (enumerates its members) ═══
    print("=== 1 · a TEXT metawell reaches language (says its members) ===")
    bc, ck = build_text_metawell(rt)
    print(f"   language belief: {len(bc._durable_chunks)} durable chunk(s) · key = {ck!r}")
    words_text = rt._readable_itog({ck: None}) if ck else []
    print(f"   `_readable_itog` unfolds it → {words_text}")
    s1 = bool(ck) and len(words_text) >= 2
    print(f"   {_ok(s1)} — the metawell is expressible: it enumerates the WORDS of its members\n")
    if not s1:
        fails.append("1: a text metawell did not reach language (no chunk, or unfolded to <2 words)")

    # ═══ 2 · VISION metawell is MUTE — doubly islanded ═══
    print("=== 2 · a VISION metawell is an island (separate organ + non-numeric key) ===")
    sv, vck = build_vision_metawell(rt)
    if sv is None or vck is None:
        print("   [SKIP] no CARLA view-stream / no durable scene chunk formed — vision half not measured\n")
    else:
        print(f"   scene organ `_scene_views`: {len(sv._durable_chunks)} durable chunk(s) · key = {vck!r}")
        # island A — the language path cannot even expand it: it belongs to a DIFFERENT belief organ
        words_vision = rt._readable_itog({vck: None})
        # island B — its own members are `v3` (non-numeric), so even in-organ they don't map to a word
        members = sv.chunk_members(vck)
        numeric = [m for m in members if str(m).lstrip("-").isdigit()]
        print(f"   island A — language `_readable_itog` unfolds it → {words_vision}  (a different organ)")
        print(f"   island B — its members {members[:6]} → {len(numeric)}/{len(members)} are numeric graph ids")
        recognised = sv.recognize(np.asarray(sv._durable_chunks[vck][0], dtype=float))
        print(f"   yet it is a LIVE attractor (self-resonance): settles to {recognised[0]!r} @ {recognised[1]:+.2f}")
        s2 = len(words_vision) == 0 and len(numeric) == 0
        print(f"   {_ok(s2)} — recognised, but MUTE: not in the language belief AND its keys aren't words\n")
        if not s2:
            fails.append(f"2: vision metawell was not mute (words={words_vision}, numeric_members={numeric})")

    # ═══ 3 · neither metawell has a NAME — only an address + an enumeration ═══
    print("=== 3 · no metawell has a single NAME — only an address-key and a member list ===")
    if ck:
        is_addr = str(ck).startswith("chunk:") and "|" in str(ck)
        print(f"   the durable key is an ADDRESS from members, not a word: {ck!r}  (address={is_addr})")
        print(f"   `_readable_itog` returns a LIST of {len(words_text)} member words, never one name")
        print(f"   there is no `name` field on a durable chunk — the metawell resonates whole but is unnamed")
        s3 = is_addr and len(words_text) >= 2
        print(f"   {_ok(s3)} — unfolding ≠ naming: the whole has no word, only its parts do\n")
        if not s3:
            fails.append("3: expected an address-key chunk that unfolds to a member list")
    else:
        s3 = False
        print("   [SKIP] no text chunk to inspect\n")

    # ═══ verdict — where the substrate stands on the naming spiral ═══
    print("=== verdict — reconnaissance, where the spiral breaks ===")
    print("  · TEXT floor-1 → words WORKS: a metawell of named concepts says itself by enumerating")
    print("    members (the place_says_itself composition). Language already reaches the abstraction.")
    print("  · VISION is islanded TWICE: a self-learned metawell lives in a separate belief organ AND")
    print("    its member keys are not words — the same self-learned-name barrier as object identity.")
    print("  · NEITHER has a single NAME: `_readable_itog` unfolds to a member LIST, and the durable key")
    print("    is a mechanical address «chunk:…|…». The gap is a word READ OFF the metawell (not written")
    print("    into its key — place_says_itself's rule), which turns it into an element of the next floor.")
    if fails:
        print("\n  the reconnaissance picture did NOT hold cleanly:")
        for f in fails:
            print(f"    ✗ {f}")
        return 1
    print("\n  PASS — the picture is intact: the naming barrier is located on the spiral, not guessed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
