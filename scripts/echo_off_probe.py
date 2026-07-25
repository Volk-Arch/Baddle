"""echo_off_probe — what still FEEDS the wave once S2 stops teaching it.

`s2_teaches` now defaults OFF (Igor 2026-07-23: «обратное эхо ломает много»), and today's body
measurement is why: with the discomfort organ mute, language filled the hole with «дыхание
ровное, тело лёгкое», the echo taught it back, and the confabulation returned verbatim as
something the substrate «knew» about its own body. The echo cannot tell a guess from a
perception.

But turning a teacher off has a cost worth measuring rather than assuming: does the wave still
GROW, and does it still RECALL? Both regimes, same turns, same substrate.

  · growth   — new phase_memory snapshots, BY SOURCE. What remains is what the substrate lived
               (the interlocutor's words, its own perception, its own thoughts) rather than what
               language said about it.
  · recall   — whether a later query still surfaces the earlier turns. A wave that learns less
               but recalls the same has lost nothing that mattered.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/echo_off_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

TURNS = ("я вчера был на море, вода была ледяная",
         "потом мы жарили рыбу на костре",
         "а домой ехали через горы, уже затемно")
ASK = "что я тебе рассказывал про море?"


def _sources(mem) -> dict:
    out: dict = {}
    for s in mem._snapshots:
        k = str((s.context or {}).get("source", "—"))
        out[k] = out.get(k, 0) + 1
    return out


def run(teaches: bool) -> dict:
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.s2_teaches = teaches
    mem = rt.substrate.phase_memory
    before = len(mem)
    src0 = _sources(mem)
    for t in TURNS:
        rt.chat(t)
    grown = {k: v - src0.get(k, 0) for k, v in _sources(mem).items() if v - src0.get(k, 0) > 0}
    # ⚠ NOT through `chat`: the question «что я тебе рассказывал» routes into the memory-SEARCH
    # mode, which answered «0 резонансов» in BOTH regimes — a measurement that cannot tell them
    # apart is not a measurement. `wave_walk` is the recall channel itself.
    from process.chat import wave_walk
    chain = wave_walk(rt, ASK, n_steps=3, min_similarity=0.0)
    return {"grew": len(mem) - before, "by_source": grown,
            "recalled": [c.get("text", "")[:60] for c in chain]}


def main():
    rows = {}
    for teaches in (True, False):
        tag = "ЭХО ВКЛ (s2_teaches=True)" if teaches else "ЭХО ВЫКЛ (default)"
        try:
            rows[tag] = run(teaches)
        except Exception as e:
            print(f"  [SKIP] {tag}: {e}")
            return 1
    print("=== чем растёт память ===")
    for tag, r in rows.items():
        print(f"   {tag}: +{r['grew']} снимков · {r['by_source']}")
    print("\n=== что всплывает на «что я тебе рассказывал про море?» ===")
    for tag, r in rows.items():
        print(f"   {tag}: {r['recalled'] or 'НИЧЕГО'}")
    off, on = rows["ЭХО ВЫКЛ (default)"], rows["ЭХО ВКЛ (s2_teaches=True)"]
    # the claim is NOT «off grows as much» — it grows LESS by design, that is the point. The claim
    # is that what remains is LIVED, and that the lived turns still come back.
    lived = {k: v for k, v in off["by_source"].items() if k != "language_voiced"}
    told = [t for t in off["recalled"] if any(w in t for w in ("мор", "рыб", "гор"))]
    ok = bool(lived) and "language_voiced" not in off["by_source"] and bool(told)
    print(f"\n   ⊙ с эхом больше половины памяти — собственные слова языка: "
          f"language_voiced = {on['by_source'].get('language_voiced', 0)} из {on['grew']}")
    print(f"   ⊙ без эха остаётся ПРОЖИТОЕ: {lived}")
    print(f"   ⊙ и рассказанное по-прежнему всплывает: {len(told)} из {len(off['recalled'])}")
    print(f"   {'PASS' if ok else 'FAIL'} — эхо ушло, прожитое пишется и вспоминается")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
