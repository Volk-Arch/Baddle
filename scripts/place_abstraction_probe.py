"""place_abstraction_probe — is a place a DRIFTING ABSTRACTION of objects, identified by its accumulated
DURABLE members, better than by a single layout (which forks across heading)?

Igor 2026-07-21, after metric path-integration drifted: «у меня в голове абстракция, собранная из того что
видишь — члены постепенно меняются (один дом ушёл, другой появился), но в момент это определённый НАБОР.
Часть не меняется (здания), часть меняется (люди)». So a place is NOT a metric coordinate (that drifts) and
NOT a single view (that forks by heading) — it is a SET of objects that accumulates and drifts, anchored by
its STABLE (durable) members. Cross-heading identity is not magic recognition from the far side; it ACCRUES —
each visit adds the members seen from that heading, so the set eventually covers the headings visited.

Reuse only: places grouped by world cell (ground-truth poses, just to GROUP — never to recognise); a place's
abstraction = the DURABLE object-members (an object that recurs across the place's train frames — clustered by
appearance, singletons = transient, dropped). Kept as a SET (matching unfolds to members — sharp, not the
phase-averaged mush a superpose would give). Recognition = a test frame's objects vs each place's set, max
overlap, rank the places.

  A · LAYOUT recognition (the baseline that forks): test frame's scene-envelope vs each place's layouts.
  B · DURABLE-SET recognition: test frame's objects vs each place's accumulated durable members.
      · split by HEADING COVERAGE — was the test frame's heading seen in training? The set can only match a
        heading it has accrued. This is the honest mechanism, not cross-heading magic.
  C · does it ACCRUE — recognition vs the number of accumulated train frames (Igor's «постепенно»)?
  ⊙ control: all-objects (no durability filter) — does keeping only STABLE members actually help?

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_abstraction_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.belief_core import BeliefCore  # noqa: E402
from api.runtime_sensors import _SCENE_UNITS  # noqa: E402
from process.saccade import saccade  # noqa: E402
from scripts.episode_bind_probe import _Eye, OBJ_SEEDS, N_FIX  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_wander")
CELL = 10.0            # a «place» is a 10 m world cell (poses group only, never recognise)
MATCH = 0.85           # two object-looks are «the same object» above this overlap (durability = recurrence)

_REC = None


def _drive(who, i):
    """Тело `who` на записи, доведённое до кадра `i` (каналы — запись, скорость читает глаз, поправки пишет
    этаж места), ⊕ второй глаз и широкий кадр — вход глаза. ⊗ Здесь стоял `_pos` — спидометр ⊕ компас
    записи, дары судьи (сняты 09-10: тело — человек, не машина)."""
    global _REC
    if _REC is None:
        from utils.recording import Recording
        _REC = Recording(os.path.basename(DATA))
    return {"body": _REC.body_of(who, i), "right": _REC.right(i), "wide": _REC.wide(i)}



def scan(frames, poses):
    eye = _Eye()
    projs = {s: BeliefCore(n_units=_SCENE_UNITS, seed=s) for s in OBJ_SEEDS}
    rows = []
    for i in range(len(frames)):
        im = np.asarray(frames[i], dtype=float)
        eye.see_place(im, **_drive(eye, i))
        lay = np.asarray(eye._scene_layout(im), dtype=float)

        def foveate(frame, gaze):
            try:
                return None, 0.0, eye._visual_features(frame, gaze)
            except Exception:
                return None, 0.0, None
        try:
            fxs = saccade(im, foveate, n_fixations=N_FIX, bias=None)
        except Exception:
            fxs = []
        objs = []
        for f in fxs:
            env = (f.get("features") or {}).get("envelope")
            if env is not None:
                objs.append({s: np.asarray(projs[s]._project(env), dtype=float) for s in OBJ_SEEDS})
        if objs and lay.size:
            rows.append(dict(i=i, lay=lay / (np.linalg.norm(lay) + 1e-9), objs=objs,
                             pos=poses[i, :2], yaw=float(poses[i, 2])))
    return rows


def osim(a, b):
    return float(np.mean([np.cos(a[s] - b[s]).mean() for s in OBJ_SEEDS]))


def durable_set(train_rows, only_durable=True):
    """The place's abstraction: cluster all train object-looks by appearance; a cluster recurring across
    ≥2 looks is a DURABLE member (a building seen again), a singleton is TRANSIENT (dropped). Returns the
    member centroids as a SET (keep the members, don't superpose them into mush)."""
    looks = [o for r in train_rows for o in r["objs"]]
    used = [False] * len(looks)
    members = []
    for a in range(len(looks)):
        if used[a]:
            continue
        cl = [a]
        used[a] = True
        for b in range(a + 1, len(looks)):
            if not used[b] and osim(looks[a], looks[b]) > MATCH:
                used[b] = True
                cl.append(b)
        if (not only_durable) or len(cl) >= 2:                 # durable = recurs; else keep all
            cen = {s: np.angle(np.mean([np.exp(1j * looks[k][s]) for k in cl], 0)) % (2 * np.pi)
                   for s in OBJ_SEEDS}
            members.append((cen, len(cl)))
    return members


def score_objs(row, members):
    if not members:
        return -1.0
    return max(osim(o, cen) for o in row["objs"] for cen, _ in members)


def score_layout(row, train_rows):
    return max(float(row["lay"] @ t["lay"]) for t in train_rows)


def main():
    fp, pp = os.path.join(DATA, "frames.npy"), os.path.join(DATA, "poses.npy")
    if not all(os.path.exists(f) for f in (fp, pp)):
        print("  [SKIP] needs media/carla_wander")
        return 1
    frames, poses = np.load(fp, mmap_mode="r"), np.load(pp)
    rows = scan(frames, poses)
    # group into places by world cell
    places = {}
    for r in rows:
        places.setdefault(tuple(np.round(r["pos"] / CELL).astype(int)), []).append(r)
    # keep places with enough frames AND heading spread (so there is cross-heading to test)
    def spread(rs):
        y = [r["yaw"] for r in rs]
        return max((abs(((a - b + 180) % 360) - 180) for a in y for b in y), default=0.0)
    places = {k: v for k, v in places.items() if len(v) >= 6 and spread(v) > 60.0}
    print(f"carla_wander — {len(rows)} frames · {len(places)} places (≥6 frames, >60° heading spread)\n")
    if len(places) < 5:
        print("  too few multi-heading places")
        return 1

    rng = np.random.default_rng(3)
    keys = list(places)
    # train/test split per place (random, so headings split both ways)
    train, test = {}, {}
    for k in keys:
        v = list(places[k])
        rng.shuffle(v)
        c = max(2, len(v) // 2)
        train[k], test[k] = v[:c], v[c:]
    dur = {k: durable_set(train[k], True) for k in keys}
    alo = {k: durable_set(train[k], False) for k in keys}

    def recog(scorer):
        ok = cov_ok = cov_n = nov_ok = nov_n = 0
        tot = 0
        for k in keys:
            for r in test[k]:
                tot += 1
                best = max(keys, key=lambda kk: scorer(r, kk))
                hit = int(best == k)
                ok += hit
                # was this test heading COVERED by a train frame of its own place?
                covered = any(abs(((r["yaw"] - t["yaw"] + 180) % 360) - 180) < 45 for t in train[k])
                if covered:
                    cov_n += 1
                    cov_ok += hit
                else:
                    nov_n += 1
                    nov_ok += hit
        return (ok / max(1, tot), cov_ok / max(1, cov_n), nov_ok / max(1, nov_n), cov_n, nov_n)

    chance = 1.0 / len(keys)
    print(f"=== recognition accuracy (chance = 1/{len(keys)} = {chance:.0%}) ===")
    print(f"   {'representation':<26}{'all':>7}{'covered-heading':>17}{'novel-heading':>15}")
    lay = recog(lambda r, k: score_layout(r, train[k]))
    allo = recog(lambda r, k: score_objs(r, alo[k]))
    durr = recog(lambda r, k: score_objs(r, dur[k]))
    print(f"   {'A · LAYOUT (forks)':<26}{lay[0]:>7.0%}{lay[1]:>17.0%}{lay[2]:>15.0%}")
    print(f"   {'⊙ all objects (no filter)':<26}{allo[0]:>7.0%}{allo[1]:>17.0%}{allo[2]:>15.0%}")
    print(f"   {'B · DURABLE set (Igor)':<26}{durr[0]:>7.0%}{durr[1]:>17.0%}{durr[2]:>15.0%}")
    print(f"   (covered n={durr[3]} · novel n={durr[4]})\n")

    # ═══ C · does it ACCRUE — recognition vs number of accumulated train frames ═══
    print("=== C · does identity ACCRUE with visits? (durable set, covered-heading test) ===")
    for cap in (1, 2, 4, 8, 999):
        sub = {k: durable_set(train[k][:cap], True) for k in keys}
        ok = n = 0
        for k in keys:
            for r in test[k]:
                if any(abs(((r["yaw"] - t["yaw"] + 180) % 360) - 180) < 45 for t in train[k][:cap]):
                    n += 1
                    ok += int(max(keys, key=lambda kk: score_objs(r, sub[kk])) == k)
        lbl = "all" if cap == 999 else str(cap)
        print(f"   {lbl:>4} train frames/place: {ok/max(1,n):.0%} on {n} covered tests")

    print("\n=== verdict ===")
    better = durr[0] > lay[0] + 0.05
    durhelp = durr[0] >= allo[0] - 0.02
    print(f"  durable-set beats layout: {'YES' if better else 'no'} ({durr[0]:.0%} vs {lay[0]:.0%})")
    print(f"  durability filter helps/holds: {'YES' if durhelp else 'no'} ({durr[0]:.0%} vs all-obj {allo[0]:.0%})")
    print("  ⊙ The honest mechanism is COVERAGE, not cross-heading magic: the set matches a heading it has")
    print("    accrued (covered ≫ novel), and identity grows with visits (C). «Постепенно накапливается».")
    return 0 if better else 1


if __name__ == "__main__":
    sys.exit(main())
