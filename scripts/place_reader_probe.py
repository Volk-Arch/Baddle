"""place_reader_probe — the map is built; can the substrate SAY where it is, and can a QUESTION
reach a place at all?

The navigation half is closed (`spatial-cognition` §9: guiding through a corner, heading, speed,
loop-closure). What is missing is the READER: «где я» · «что вокруг» · «я был там, когда случилось
X» never reach language. This measures the three things that decide what a reader can honestly be
made of — and NOTHING here leans on taught words, because on CARLA the taught vocabulary is
degenerate (`place_says_itself_probe`: one word takes 58% of all recognitions, so a composed name
cannot identify anything). Everything below runs on patterns the eye produced by itself.

  A · REACH — how much of the map the chat's own recall can even see. Episodes live in
      `phase_memory`, the SAME organ `wave_walk` walks, but a text query is 64-d and an episode is
      512-d (concat of place ⊕ object), so the shape guard in `retrieve` skips every one of them.
      Counted against a real query, not asserted from reading the source.

  B · TRUTH — a read-out has to be TRUE of the location. Two halves, measured apart because they
      can fail apart: the PLACE half (same metres on a later lap → same answer) and the
      FAMILIARITY half («знакомо» / «впервые»). ⚠ The familiarity half is the one that can be
      decoration: a reader that says «знакомо» everywhere is never wrong and never informative, so
      it is scored by whether it SEPARATES the first visit from the later ones.

  C · «ГДЕ Я ЭТО ВИДЕЛ» — the teacher-free form of «я был там, когда случилось X». Query with the
      object pattern the eye actually attended and ask which place it belongs to, against
      `_place_address` (§6 — the superpose that made a place addressable in the SHARED 256-d field
      where concepts live). Ground truth comes from POSES, never from the recogniser, or the
      question would be answered by the thing under test. Addresses are frozen BEFORE the held-out
      lap is fed, so no query has ever contributed to the address it is scored against.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_reader_probe.py [route]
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
                    "carla_route" if _WHICH.startswith("r") else "carla_full")


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    from api.runtime_sensors import _SCENE_UNITS      # where the episode splits place ⊕ object

    frames = np.load(fp, mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    xy = poses[:, :2].astype(float)
    lap = poses[:, 3].astype(int)
    laps = sorted(set(lap.tolist()))
    held = laps[-1]                       # the last lap is held out of every address
    print(f"[{_WHICH}] {len(frames)} frames · laps {laps} · held-out lap {held}\n")

    rt = Runtime(auto_load=False)

    # the object half of each episode, recorded the way `_lay_episodes` itself computes it —
    # the same projection on the same envelope, so the query is production's own pattern
    seen_obj: list = []
    _orig_lay = rt._lay_episodes

    def _spy(place, attended, **kw):                   # событие и памятность мига (09-11) — насквозь
        _orig_lay(place, attended, **kw)
        v = (place or {}).get("view")
        if not v:
            return
        for f, _c in attended:
            env = (f.get("features") or {}).get("envelope")
            if env is None:
                continue
            try:
                seen_obj.append((_cur[0], rt.vision_concepts._bc._project(env)))
            except Exception:
                pass

    rt._lay_episodes = _spy
    _cur = [0]                            # the frame index the spy is recording under

    addr_frozen: dict = {}                # view → address (superpose), frozen before the held-out lap
    eps_frozen: list = []                 # (view, object half) — the same places, unfolded
    read: list = []                       # per frame: (view, known, n_seen_before)
    visits: dict = {}
    for i in range(len(frames)):
        _cur[0] = i
        if int(lap[i]) == held and not addr_frozen:
            for v in [f"p{w}" for w in rt._places_core().alive()]:
                a = rt._place_address(v)
                if a is not None:
                    addr_frozen[v] = a
            # …and the same places as their MEMBERS — the unfold. Both carriers are frozen at the
            # same instant so neither has ever met a query it will be scored on.
            for s in rt.substrate.phase_memory._snapshots:
                c = s.context or {}
                if c.get("source") == "episode" and c.get("view"):
                    eps_frozen.append((c["view"], np.asarray(s.phases[_SCENE_UNITS:], dtype=float)))
            print(f"   … froze {len(addr_frozen)} place addresses and {len(eps_frozen)} members "
                  f"before lap {held}\n")
        res = rt.feed_visual_field(np.asarray(frames[i], dtype=float))
        pl = res.get("place") or {}
        v = pl.get("view")
        read.append((v, bool(pl.get("known")), visits.get(v, 0)))
        if v:
            visits[v] = visits.get(v, 0) + 1

    # ═══ A · REACH — what the chat's recall can see ═══
    pm = rt.substrate.phase_memory
    eps = [s for s in pm._snapshots if (s.context or {}).get("source") == "episode"]
    shapes: dict = {}
    for s in pm._snapshots:
        shapes[s.phases.shape[0]] = shapes.get(s.phases.shape[0], 0) + 1
    from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
    q = np.asarray(PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
                   .encode("где я был", rt.text_encoder), dtype=float) % (2 * np.pi)
    hits = pm.retrieve(q, top_k=50, min_similarity=0.0, adaptive=False)
    ep_hits = sum(1 for _, _, s in hits if (s.context or {}).get("source") == "episode")
    print("=== A · can the chat's own recall SEE the map? ===")
    print(f"   phase_memory holds {len(pm)} snapshots · shapes {shapes}")
    print(f"   episodes laid: {len(eps)} · of them carrying a word: "
          f"{sum(1 for s in eps if (s.context or {}).get('text'))}")
    print(f"   a {TEXT_PHASE_DIM}-d text query «где я был» returns {len(hits)} snapshots, "
          f"of which episodes: {ep_hits}")
    print(f"   ⊙ the island is one shape guard: a query only ever meets its own dimension\n")

    # ═══ B · TRUTH — is the read-out true of the LOCATION? ═══
    # B1 · the PLACE half. Pair every held-out-lap frame with the nearest EARLIER-lap frame in
    # METRES (ground truth from poses, never from the recogniser), and ask whether the answer
    # agrees. The control is the answer at a RANDOM earlier frame — that is what a reader saying
    # the same comfortable thing everywhere would also score, so it is what punishes genericity.
    print("=== B · is what it says TRUE of where it is? ===")
    print("   control: the same comparison against a RANDOM earlier frame — a read-out that says")
    print("   one thing everywhere scores the SAME on both, which is the failure it must expose.")
    early = np.flatnonzero(lap < held)
    late = np.flatnonzero(lap == held)
    rng = np.random.default_rng(0)
    b1 = False
    # measured at two pairing tolerances: views TILE the route, so a loose pairing can straddle a
    # boundary and score a correct read-out as a miss. If agreement climbs as the pairing tightens,
    # the looser number was measurement power, not the substrate.
    for tol in (5.0, 2.0):
        match, null = [], []
        for i in late:
            if read[i][0] is None:
                continue
            d = np.hypot(*(xy[early] - xy[i]).T)
            if float(d.min()) > tol:                 # no earlier visit this close — nothing to agree with
                continue
            j = int(early[int(np.argmin(d))])
            r = int(early[rng.integers(len(early))])
            match.append(float(read[i][0] == read[j][0]))
            null.append(float(read[i][0] == read[r][0]))
        if not match:
            print(f"   within {tol:.0f} m — no held-out frame had an earlier visit\n")
            continue
        match, null = np.array(match), np.array(null)
        print(f"   within {tol:.0f} m ({len(match)} frames) — same metres: {match.mean():.0%} · "
              f"random metres: {null.mean():.0%}")
        b1 = b1 or match.mean() > null.mean() + 0.2
    print(f"   {'PASS' if b1 else 'FAIL'} — the place half names WHERE, not a habit\n")

    # B2 · the FAMILIARITY half — the one that can be pure decoration.
    first = np.array([read[i][1] for i in np.flatnonzero(lap == laps[0]) if read[i][0]])
    later = np.array([read[i][1] for i in np.flatnonzero(lap > laps[0]) if read[i][0]])
    b2 = False
    if first.size and later.size:
        print(f"   «знакомо» on the FIRST lap : {first.mean():.0%}")
        print(f"   «знакомо» on later laps    : {later.mean():.0%}")
        b2 = later.mean() > first.mean() + 0.1
        print(f"   {'PASS' if b2 else 'FAIL'} — familiarity SEPARATES a first visit from a return "
              f"(else the word is decoration)\n")

    # ═══ C · «ГДЕ Я ЭТО ВИДЕЛ» — object pattern → place, in the shared field ═══
    print("=== C · can a QUESTION reach a place? (object pattern → which place) ===")
    print("   frozen before the held-out lap · ground truth from POSES · null = the same picks")
    print("   scored against a SHUFFLED place assignment. TWO carriers, because the docs predict")
    print("   they differ: the ADDRESS is a superpose («усреднение фаз → муть»), the MEMBERS are")
    print("   the unfold — «острое судится разворотом».")
    from core.phase_memory import circular_similarity
    keys = [v for v in addr_frozen if addr_frozen[v] is not None]
    if len(keys) >= 3 and seen_obj:
        # ground truth for a held-out frame: the view that stood at the nearest EARLIER metres.
        # Taken from the POSES so the recogniser is never asked to grade its own answer.
        gt_by_frame: dict = {}
        for i in late:
            d = np.hypot(*(xy[early] - xy[i]).T)
            if d.min() <= 5.0:
                gt_by_frame[int(i)] = read[int(early[int(np.argmin(d))])][0]
        A = np.stack([addr_frozen[k] for k in keys])
        mem = [(v, p) for v, p in eps_frozen if v in keys]
        gts = [g for g in gt_by_frame.values() if g in keys]
        res_c: dict = {}
        for carrier in ("address", "members"):
            ok, sh = [], []
            for i, p in seen_obj:
                gt = gt_by_frame.get(int(i))
                if gt not in keys or not gts:
                    continue
                if carrier == "address":
                    pick = keys[int(np.argmax([circular_similarity(p, a) for a in A]))]
                else:                              # the UNFOLD — nearest remembered member wins
                    if not mem:
                        continue
                    pick = mem[int(np.argmax([circular_similarity(p, q) for _, q in mem]))][0]
                ok.append(float(pick == gt))
                sh.append(float(pick == gts[rng.integers(len(gts))]))
            if ok:
                res_c[carrier] = (np.mean(ok), np.mean(sh), len(ok))
        if res_c:
            print(f"   {len(keys)} places · {len(mem)} frozen members · "
                  f"chance {1 / len(keys):.0%}")
            for k, (o, s, n) in res_c.items():
                print(f"   via {k:<8}: object → its own place {o:.0%} · shuffled {s:.0%}  (n={n})")
            c = any(o > s + 0.1 for o, s, _ in res_c.values())
            print(f"   {'PASS' if c else 'FAIL'} — «где я это видел» is answerable from the shared "
                  f"field\n")
        else:
            c = False
            print("   INCONCLUSIVE — no held-out object landed on an addressed place\n")
    else:
        c = False
        print(f"   INCONCLUSIVE — {len(keys)} addressed places, {len(seen_obj)} objects recorded\n")

    print("=== verdict ===")
    print(f"  A · the map is INVISIBLE to the chat's recall: {ep_hits} episodes reachable by a "
          f"text query")
    print(f"  B · the read-out is true of the location: place {'PASS' if b1 else 'no'} · "
          f"familiarity {'PASS' if b2 else 'no'}")
    print(f"  C · a question reaches a place through the shared field: {'PASS' if c else 'no'}")
    return 0 if (b1 and b2) else 1


if __name__ == "__main__":
    sys.exit(main())
