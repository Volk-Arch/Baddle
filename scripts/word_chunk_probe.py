"""word_chunk_probe — a WORD is a chunk over letters, and it names itself.

Igor 07-23: «связный пропорциональный текст как АБСТРАКЦИЯ над буквой — не сегментация, а тот же
орган на уровень выше». A letter settled out of strokes; a word settles out of letters. This probe
holds the claim to the two things that make it a real rung rather than a lookup table:

  0 · a word must be READ SEVERAL TIMES before it settles — the cluster has to survive the window
      together, the way a child meets a word repeatedly. One reading leaves letters, not a word.
  1 · ORDER — the member is a letter-IN-A-PLACE. Plain superposition is commutative: «кот» and «ток»
      read cos +1.0000 and even collide on the chunk key (`chunk:к|о|т`). Binding the letter to its
      slot has to separate anagrams while keeping true neighbours near.
  2 · IT NAMES ITSELF — every earlier rung of the spiral needed a human («что это?») or S2 to
      propose a word. Here the members ARE letters, so the name is read off them in slot order. No
      LLM, no teacher, no gate.
  3 · WHOLE-WORD recognition (the fast path) — a familiar word answers as ONE unit.
  4 · UNFOLD (the slow path) — a word is still its letters; the same chunk read from the other end.
  5 · HONEST — a word never read is not recognised as some other word (no forced guess).
  6 · SUCCESSION — the letters also wire к→о→т as Hebbian counts, so the reader runs AHEAD of the
      text. This is the field's OTHER reading: the slot binding is W_sym («which word is this»),
      succession is W_asym («what follows»). The reverse-drive probe isolated exactly this pair —
      places recognised unchanged (+0), succession collapsing 79% → 9%, because only one of the two
      carries direction.
  7 · THE NEXT FLOOR — words fold into a sentence by the same operation, and it names itself from
      its words, because at that rung the members are already words too.

The letters come from the eye's OWN organ (`vision_concepts` attractors), not a second encoder.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/word_chunk_probe.py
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
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    fails = []

    # ── the eye learns its letters first (distinct synthetic glyph features, one per letter) ──
    rng = np.random.default_rng(4)
    alpha = "аеиклмопрстух"
    for ch in alpha:
        rt.vision_concepts.learn(rng.random(96), ch)
    print(f"=== 0 · the eye knows {len(rt.vision_concepts.concepts())} letters ===\n")

    def read(word, times=1):
        out = None
        for _ in range(times):
            out = rt.see_word(list(word))
        return out

    # ═══ 1 · ORDER — anagrams must not collide ═══
    print("=== 1 · a member is a letter-IN-A-PLACE — anagrams stay apart ===")
    r_kot = read("кот", times=8)
    r_tok = read("ток", times=8)
    print(f"   кот → key {r_kot['key']}\n   ток → key {r_tok['key']}")
    s1 = bool(r_kot["key"]) and bool(r_tok["key"]) and r_kot["key"] != r_tok["key"]
    print(f"   {_ok(s1)} — «кот» and «ток» are different addresses (plain letters gave ONE)\n")
    if not s1:
        fails.append("1: anagrams collided on the same chunk")

    # ═══ 2 · IT NAMES ITSELF — no S2, no human ═══
    print("=== 2 · the word names ITSELF, read off its members in order ===")
    print(f"   кот → name {r_kot['word']!r}   ток → name {r_tok['word']!r}")
    s2 = r_kot["word"] == "кот" and r_tok["word"] == "ток"
    print(f"   {_ok(s2)} — the first rung of the spiral that needs no teacher and no LLM\n")
    if not s2:
        fails.append(f"2: self-naming failed ({r_kot['word']!r} / {r_tok['word']!r})")

    # ═══ 3 · WHOLE-WORD recognition — the fast path ═══
    print("=== 3 · a familiar word is recognised WHOLE (word-superiority) ===")
    # a LONGER word needs more meetings than a short one — six letters have to survive the window
    # together, and each extra letter is another chance for the tail to fray before the cluster sets
    for w in ("молоко", "окно", "рука"):
        read(w, times=16 if len(w) > 4 else 8)
    got_k, sim_k = rt.read_word(list("кот"))
    got_m, sim_m = rt.read_word(list("молоко"))
    print(f"   кот    → {got_k!r} ({sim_k:+.3f})")
    print(f"   молоко → {got_m!r} ({sim_m:+.3f})")
    s3 = got_k == "кот" and got_m == "молоко"
    print(f"   {_ok(s3)} — the address answers as one unit, not letter by letter\n")
    if not s3:
        fails.append(f"3: whole-word recognition failed ({got_k!r}, {got_m!r})")

    # ═══ 4 · UNFOLD — the same chunk from its other end ═══
    print("=== 4 · a word is still its LETTERS — the slow path unfolds the same chunk ===")
    bc = rt._word_views
    # a word arrives as a chunk-of-CHUNKS, so the unfold is recursive — one level would give «т»
    members = sorted(bc._chunk_concrete_keys(r_kot["key"])) if r_kot["key"] else []
    print(f"   members of {r_kot['key']}: {members}")
    s4 = len(members) >= 2 and all("@" in m for m in members)
    print(f"   {_ok(s4)} — «чанк = адрес + разворот», both ends present\n")
    if not s4:
        fails.append("4: the chunk did not unfold to letters-in-place")

    # ═══ 5 · HONEST — an unread word is not forced onto a known one ═══
    print("=== 5 · honest — a word never read does not masquerade as a known one ===")
    got_x, sim_x = rt.read_word(list("турист"))
    print(f"   турист (never read) → {got_x!r} ({sim_x:+.3f})")
    s5 = got_x != "турист" and (got_x is None or got_x not in ("кот", "молоко", "окно", "рука"))
    print(f"   {_ok(s5)} — no forced guess; the slow path (letters) is what answers here\n")
    if not s5:
        fails.append(f"5: an unread word was claimed as {got_x!r}")

    # ═══ 6 · W_asym — the reader runs AHEAD of the text ═══
    print("=== 6 · succession — «что за чем» (W_asym), the half the reverse drive isolated ===")
    nxt_k, c_k = rt.expect_letter("к")
    nxt_m, c_m = rt.expect_letter("м")
    nxt_x, c_x = rt.expect_letter("ш")            # never read — must predict NOTHING
    print(f"   после «к» ждём {nxt_k!r} ({c_k:.2f})   после «м» ждём {nxt_m!r} ({c_m:.2f})")
    print(f"   после «ш» (не читалась) → {nxt_x!r}")
    s6 = nxt_k == "о" and nxt_m == "о" and nxt_x is None
    print(f"   {_ok(s6)} — the address says WHICH word, succession says WHAT FOLLOWS\n")
    if not s6:
        fails.append(f"6: succession wrong ({nxt_k!r}/{nxt_m!r}/{nxt_x!r})")

    # =7 · THE NEXT FLOOR — words fold into a sentence, by the same operation
    print("=== 7 · the next floor: words fold into a SENTENCE, same operation ===")
    for w in ("кот", "молоко"):
        read(w, times=10)
    read("ест", times=10)
    s_out = None
    for _ in range(10):
        s_out = rt.see_sentence(["кот", "ест", "молоко"])
    other = None
    for _ in range(10):
        other = rt.see_sentence(["молоко", "ест", "кот"])
    print(f"   «кот ест молоко» → {s_out['sentence']!r}")
    print(f"   «молоко ест кот» → {other['sentence']!r}   (same words, other order)")
    s7 = (s_out["sentence"] == "кот ест молоко" and other["sentence"] == "молоко ест кот")
    print(f"   {_ok(s7)} — a sentence names itself from its words, and word ORDER is carried\n")
    if not s7:
        fails.append(f"7: sentence floor gave {s_out['sentence']!r} / {other['sentence']!r}")

    print("=== verdict ===")
    if not fails:
        print("  ⊙ A WORD IS A CHUNK OVER LETTERS-IN-PLACE. The spiral turns one floor above the letter")
        print("    with no new engine: the same accretion, the same «адрес + разворот». Two things are")
        print("    new and both were forced by measurement — the member carries its SLOT (superposition")
        print("    is commutative, so plain letters made «кот» and «ток» one address, cos +1.0000), and")
        print("    the name is READ OFF the members rather than proposed, because at this rung the")
        print("    members are already words. Every other rung had to ask a human or S2 for its name.")
        return 0
    print("  **FAIL** — the word rung is not whole:")
    for f in fails:
        print(f"    ✗ {f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
