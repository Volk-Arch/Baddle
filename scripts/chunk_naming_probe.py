"""chunk_naming_probe — a nameless metawell EARNS a name (S2 proposes, the wave gates), end-to-end.

The frontier build (Igor 2026-07-24, docs/abstraction-spiral.ru.md): persistence gave a chunk-of-chunks
a durable BODY; naming gives it PARTICIPATION — it turns from an island (an attractor with no word) into
an element of the next floor of the spiral. This runs the REAL runtime path end to end:

  1 · a coherent cluster of real graph concepts crystallises into a durable chunk — NAMELESS.
  2 · `_maybe_name_chunk` unfolds it to its member words, S2 proposes ONE word, and `name_gate` accepts
      it only if the word RESONATES with the metawell above chance (name_resonance_probe: S2 generates,
      the wave gates — honest, the name is READ OFF the result, not written into the key).
  3 · SUBSUMPTION — `_readable_itog` now reads the chunk out as its NAME, not the member list. The
      metawell participates in thought AS a concept.
  4 · the gate has teeth — an unrelated word is REJECTED against the same metawell.
  5 · the name survives a RELOAD (persisted alongside the body — the 07-24 «existing ≠ persisted» rule).

Live LLM (qwen) proposes; semantic embedder (nomic) gates — a name is «recall по смыслу», char-form
won't do. ⚠ needs both loaded: `lms load qwen/qwen3-8b` + the nomic embedder on :1234.

Run: PYTHONIOENCODING=utf-8 BADDLE_TEXT_ENCODER=api \
     BADDLE_EMBED_MODEL=text-embedding-nomic-embed-text-v2-moe \
     .venv/Scripts/python.exe scripts/chunk_naming_probe.py
"""
import os
import sys

os.environ["BADDLE_TEXT_ENCODER"] = "api"                     # semantic — «имя по смыслу»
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

ANIMALS = ["собака", "кошка", "птица", "рыба", "лошадь", "корова", "овца", "коза"]


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core

    # sanity — the semantic embedder must be live, or the gate has no meaning
    try:
        rt.text_encoder.encode("проверка")
    except Exception as e:
        print(f"  [SKIP] semantic embedder unavailable ({e}). `lms` must have the nomic embedder loaded.")
        return 1

    fails = []

    # a mature substrate KNOWS many themes — the wave-gate calibrates against how a TYPICAL known word
    # fits (name_gate control). auto_load=False starts empty, so seed a mixed-theme background as
    # concepts (NOT via accrete — a one-at-a-time trickle would compress into junk chunks). This is the
    # realistic field the gate needs; a cold core has no controls and the gate falls back to a soft floor.
    BG = ["машина", "поезд", "суп", "хлеб", "радость", "гнев", "закон", "число",
          "гора", "музыка", "окно", "ветер", "город", "река", "книга", "деньги"]
    for w in BG:
        try:
            bc._durable_concepts["bg_" + w] = [bc._project(np.asarray(rt.text_encoder.encode(w), dtype=float)), 1.0]
        except Exception:
            pass

    # ═══ 1 · a metawell crystallises — NAMELESS ═══
    print("=== 1 · a coherent cluster crystallises into a nameless durable metawell ===")
    for w in ANIMALS:
        emb = np.asarray(rt.text_encoder.encode(w), dtype=float)
        nid = rt.graph.add_node(w, embedding=emb.tolist())
        bc.accrete_window([(str(nid), bc._project(emb))], fray=1.0, capacity=5, chunk_min=3)
    chunks = [k for k in bc._durable_chunks if str(k).startswith("chunk:")]
    key = chunks[0] if chunks else None
    before = rt._readable_itog({key: None}) if key else []
    print(f"   durable chunk: {key!r}")
    print(f"   unfolds (unnamed) → {before}")
    print(f"   chunk_name = {bc.chunk_name(key) if key else None!r}")
    s1 = bool(key) and bc.chunk_name(key) is None and len(before) >= 2
    print(f"   {_ok(s1)} — a metawell exists, has a member list, and NO name yet\n")
    if not s1:
        fails.append("1: no nameless metawell with a member list formed")

    # ═══ 2 · S2 proposes, the wave gates → the chunk earns a name ═══
    print("=== 2 · S2 proposes a word, the wave gates it → the chunk is NAMED ===")
    if not rt._llm_active():
        print("   [SKIP] the LLM is not active — cannot run the live namer.")
        return 1
    rt._maybe_name_chunk()                                    # the real runtime act (live qwen + gate)
    name = bc.chunk_name(key) if key else None
    print(f"   S2 proposed + wave accepted → chunk_name = {name!r}")
    s2 = bool(name)
    print(f"   {_ok(s2)} — the metawell earned a self-proposed, wave-gated name\n")
    if not s2:
        fails.append("2: the chunk was not named (S2 misfired or the gate rejected every try)")

    # ═══ 3 · SUBSUMPTION — the read-out is now the NAME, not the member list ═══
    print("=== 3 · subsumption — `_readable_itog` reads the NAME, not the members ===")
    after = rt._readable_itog({key: None}) if key else []
    print(f"   unfolds (named) → {after}")
    s3 = bool(name) and after == [name]
    print(f"   before: {before}  →  after: {after}")
    print(f"   {_ok(s3)} — the metawell now participates as ONE word, not an enumeration\n")
    if not s3:
        fails.append(f"3: read-out did not subsume to the name (got {after})")

    # ═══ 4 · the gate has teeth — an unrelated word is rejected ═══
    print("=== 4 · the gate has teeth — an unrelated word is rejected ===")
    controls = ["трактор", "погода", "закон"]
    verdicts = {}
    for c in controls:
        fits, res, bar = bc.name_gate(key, bc._project(np.asarray(rt.text_encoder.encode(c), dtype=float)))
        verdicts[c] = (fits, res, bar)
        print(f"   «{c}»: res={res:+.3f} bar={bar:+.3f} → {'ACCEPT' if fits else 'reject'}")
    s4 = key is not None and not any(v[0] for v in verdicts.values())
    print(f"   {_ok(s4)} — none of the unrelated words could sit on this metawell\n")
    if not s4:
        fails.append("4: the gate accepted an unrelated word (no teeth)")

    # ═══ 5 · the name survives a RELOAD ═══
    print("=== 5 · the name outlives a reload (persisted with the body) ===")
    from core.belief_core import BeliefCore
    bc2 = BeliefCore.from_dict(bc.to_dict())
    reloaded = bc2.chunk_name(key) if key else None
    s5 = bool(name) and reloaded == name
    print(f"   after reload: chunk_name = {reloaded!r}")
    print(f"   {_ok(s5)} — the rung persists; the spiral doesn't reset each session\n")
    if not s5:
        fails.append(f"5: the name did not survive reload (got {reloaded!r})")

    print("=== verdict ===")
    if fails:
        print("  **FAIL** — the naming path is not whole:")
        for f in fails:
            print(f"    ✗ {f}")
        return 1
    print(f"  PASS — a nameless metawell «{before}» earned the name «{name}» (S2 proposed, the wave gated),")
    print("  now reads out as that one word, rejects unrelated words, and keeps the name across a reload.")
    print("  The spiral rung is built: an abstraction the substrate named ITSELF, an element of the next floor.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
