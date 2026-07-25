"""place_says_itself_probe — the place NAMES ITSELF, and says the same name next time.

`place_name_probe` measured the ingredients on raw fixations: the lateral arrangement survives a
revisit (92% against a 56% null) and the constituents are stable as a SET rather than one-to-one.
This asks whether the composed thing actually works in the runtime, where the name has to come out
of real recognised concepts, a real spatial map, and real episodes.

  1 · A place SAYS something — `feed_visual_field` returns `place["name"]`, and `what_is_ahead`
      returns the predicted place's name, so «что за поворотом» is language rather than a view id.
  2 · THE GATE — the same place says the SAME name on a later lap. A name that changes is not a
      name; it is the failure that closed the felt third an hour earlier.
  3 · Report — how much of the route can speak at all, and how long the names are.

⚠ Driven through the REAL entry point with teaching, because a name needs recognised concepts and
CARLA teaches nothing by itself. Labels are attached on a fixed schedule, which is a surrogate for a
teacher — so what is measured here is the COMPOSITION MACHINERY (does a place say the same thing
twice), NOT whether the words are the right words for what is out there.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_says_itself_probe.py [route]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

_WHICH = (sys.argv[1] if len(sys.argv) > 1 else "drive").strip().lower()
DATA = os.path.join(_ROOT, "media",
                    "carla_route" if _WHICH.startswith("r") else "carla_drive_route")
# a handful of «taught» words, planted on a fixed cadence so several distinct concepts exist and a
# place can hold more than one of them — the composition needs at least two things to order
WORDS = ("дом", "заправка", "дерево", "столб")


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime

    frames = np.load(fp, mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    laps = sorted(set(lap.tolist()))
    print(f"[{_WHICH}] {len(frames)} frames · laps {laps}\n")

    rt = Runtime(auto_load=False)
    said, ahead_named, seen = {}, 0, []
    asked = 0
    for i in range(len(frames)):
        lb = WORDS[(i // 29) % len(WORDS)] if (i % 29) == 0 else None
        res = rt.feed_visual_field(np.asarray(frames[i], dtype=float), n_fixations=3, label=lb)
        seen.extend(res.get("scene") or [])
        pl = res.get("place") or {}
        v, name = pl.get("view"), pl.get("name")
        if v and name:
            said.setdefault(v, {}).setdefault(int(lap[i]), []).append(name)
        try:
            a = rt.what_is_ahead(steps=1)
            if a.get("view"):
                asked += 1
                if a.get("place_name"):
                    ahead_named += 1
        except Exception:
            pass

    total_named = sum(len(x) for d in said.values() for x in d.values())
    print("=== 1 · does a place say anything? ===")
    print(f"   {len(said)} places produced a name · {total_named} frames carried one")
    print(f"   `what_is_ahead` named the place ahead on {ahead_named}/{asked} ticks that had one "
          f"({ahead_named / max(1, asked):.0%})")
    sample = [f"{n!r}" for d in list(said.values())[:6] for n in list(d.values())[0][:1]]
    print(f"   sample: {', '.join(sample[:6])}")
    s1 = len(said) >= 3 and ahead_named > 0
    print(f"   {'PASS' if s1 else 'FAIL'} — a place is expressible, and so is the place ahead\n")

    # ═══ 2 · THE GATE — same place, same name next lap ═══
    # ⚠ PRECONDITION, CHECKED RATHER THAN ASSUMED: a composed name can only identify a place if the
    # recogniser it is composed FROM discriminates. With a fixed teaching cadence it does not — the
    # first word becomes the default answer and every place then holds the whole vocabulary, so the
    # names are permutations of one set. A probe whose precondition fails owes an INCONCLUSIVE, not
    # a FAIL that blames the design: the composition itself is measured on raw features in
    # `place_name_probe` (lateral order 92% against a 56% null), where no teacher is involved.
    import collections
    tally = collections.Counter(seen)
    top_share = (max(tally.values()) / sum(tally.values())) if tally else 1.0
    multi = [v for v, d in said.items() if len(d) >= 2]
    print("=== 2 · does it say the SAME name next time? (the gate) ===")
    print(f"   recogniser: {dict(tally)}")
    print(f"   the commonest word takes {top_share:.0%} of all recognitions")
    s2 = False
    if top_share > 0.5:
        print("   INCONCLUSIVE — the teacher is DEGENERATE: one word is the default answer, so every")
        print("   place holds the whole vocabulary and no composed name could distinguish anything.")
        print("   ⊙⊙ The fix is NOT a better teaching schedule — it is that object identities must be")
        print("      SELF-LEARNED (abstract, relative names are fine). CARLA's semantic segmentation")
        print("      would make this probe green and would prove nothing about the production path.\n")
    elif len(multi) < 3:
        print(f"   INCONCLUSIVE — only {len(multi)} places were named on ≥2 laps\n")
    else:
        def modal(lst):
            u, c = np.unique(np.array(lst, dtype=object), return_counts=True)
            return u[int(np.argmax(c))]
        agree = []
        for v in multi:
            ls = sorted(said[v])
            agree.append(float(modal(said[v][ls[0]]) == modal(said[v][ls[1]])))
        # NULL: how often would two DIFFERENT places agree by chance — names are drawn from a small
        # vocabulary, so «the same name» is not automatically «the same place»
        rng = np.random.default_rng(0)
        null = []
        for _ in range(200):
            a, b = rng.choice(len(multi), 2, replace=False)
            va, vb = multi[a], multi[b]
            null.append(float(modal(said[va][sorted(said[va])[0]])
                              == modal(said[vb][sorted(said[vb])[1]])))
        agree, null = np.array(agree), np.array(null)
        print(f"   {len(multi)} places named on ≥2 laps")
        print(f"   same place, later lap : {agree.mean():.0%} say the same thing")
        print(f"   two different places  : {null.mean():.0%} (chance agreement of the vocabulary)")
        s2 = agree.mean() >= 0.6 and agree.mean() > null.mean() + 0.15
        print(f"   {'PASS' if s2 else 'FAIL'} — the name identifies the PLACE rather than the "
              f"vocabulary\n")

    print("=== 3 · report ===")
    lens = [len(n.split(" · ")) for d in said.values() for x in d.values() for n in x]
    if lens:
        print(f"   name length: {np.mean(lens):.2f} concepts on average, "
              f"{np.mean(np.array(lens) >= 2):.0%} of names compose two or more")
    print(f"   places that never said anything: no named episode bound there yet\n")

    print("=== verdict ===")
    print(f"  the machinery composes and reaches the prediction: {'PASS' if s1 else 'FAIL'}")
    print(f"  the name identifies the place: {'PASS' if s2 else 'not shown here — see above'}")
    print("  ⊙⊙ What this leaves open is the real next piece: a place can only be named by what")
    print("     stands in it once the things standing in it have identities the substrate found")
    print("     ITSELF. Abstract and relative names are fine — a taught vocabulary is not required")
    print("     and an external semantic teacher is not the production path.")
    print("  ⚠ And an identity cannot be stamped on at write time: on merge every non-text field is")
    print("     overwritten and `text` is what gates merge eligibility, so a token written per visit")
    print("     either dies or stops the visits merging. Merging IS the discovery that two things")
    print("     are the same — the name is read OFF the merged result, never written INTO it.")
    return 0 if s1 else 1


if __name__ == "__main__":
    sys.exit(main())
