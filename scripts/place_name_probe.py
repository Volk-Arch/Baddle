"""place_name_probe — can a place be NAMED COMPOSITIONALLY? «дом рядом с заправкой».

Igor's framing, and it is the way into the last hole: a place does not need an invented atom, it
needs to be named by what STANDS in it. Both parts are already built — the episode binds named
objects to a view, and `SpatialMap.relation` decodes «справа / ниже / ближе» from the phase field,
which `feed_visual_field` already returns per scene.

⊙ But a name has to be the SAME name next time, and that is exactly what killed the felt third: a
label that is not reproducible does not identify anything, and worse, it SPLITS one place into many
episodes, because episode text drives merge eligibility. «дом справа от заправки» on one lap and
«дом ниже заправки» on the next is not a name — it is two.

So, before any naming code, the two halves are measured SEPARATELY, and neither needs a single
taught label — which matters, because teaching labels on this capture would attach words to whatever
the fovea happened to hit, and a surrogate path is not the path:

  1 · WHICH THINGS — are the same objects attended at a place across laps? (already known: the
      binding reads 0.96σ, but re-measured here per-object, since a NAME needs the individual
      constituents to be stable, not just the set to be recognisable)
  2 · THE ARRANGEMENT — for the objects that do recur, is their spatial relation the same? Sign of
      «справа/слева», «выше/ниже», «ближе/дальше», against a null that shuffles which place is which.

⚠ `SpatialMap` is a GLOBAL, egocentric map of the CURRENT scene (`shift` slides the whole field with
egomotion), not a per-place store. So a compositional name can only be composed WHILE STANDING THERE,
at lay time — never reconstructed later by querying the map. That is why this measures the relation
between fixations in the same frame.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_name_probe.py [route]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from api.runtime_sensors import _SCENE_UNITS  # noqa: E402
from core.belief_core import BeliefCore  # noqa: E402
from process.saccade import saccade_field, gaze_of_cell  # noqa: E402
from scripts.episode_bind_probe import _Eye  # noqa: E402

_WHICH = (sys.argv[1] if len(sys.argv) > 1 else "drive").strip().lower()
DATA = os.path.join(_ROOT, "media",
                    "carla_route" if _WHICH.startswith("r") else "carla_full")
# ⊗⊗⊗⊗ ЭТА ПРОБА НЕ ИМПОРТИРОВАЛАСЬ: она звала `FOVEA_PX` — ВЫРЕЗКУ, — а фовеация стала ВЗГЛЯДОМ
# (мерено: буква со смещением ±40% кадра — 27.3% кропом против 75.8% взглядом). Возвращать
# константу значило бы поднять судью, меряющего снятый способ смотреть. Проба переписана под тот же
# акт, каким живёт `saccade`: фиксация есть ВЗГЛЯД в долях полукадра, а радиус возвратного
# торможения ВЫВОДИТСЯ у органа (`fovea_radius`), а не назначается.
from process.saccade import fovea_radius       # НЕ копия: тот же радиус, что у живого скана
N_FIX, SEED = 3, 7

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



def attend(eye, frame, depth, proj):
    """`saccade`'s fixation loop, keeping WHERE each fixation landed as well as what it saw."""
    a = np.asarray(frame, dtype=float)
    H, W = a.shape[:2]
    prio = np.asarray(saccade_field(a), dtype=float)
    d = np.asarray(depth, dtype=float)
    # ⊙ Истина дальности читается В ПИКСЕЛЕ ПОСАДКИ, а не пере-сэмплится под ландшафт: ландшафт
    #   теперь в КЛЕТКАХ, и его форма к кадру отношения не имеет.
    r = int(round(fovea_radius(a.shape)))
    # ⊙ ЛАНДШАФТ ТЕПЕРЬ В КЛЕТКАХ СЕТЧАТКИ, А НЕ В ПИКСЕЛЯХ (08-28): пиксели есть только у острого
    #   кадра, и выбирать взгляд можно было лишь в 90° при сетчатке на 150° (вне выбора лежало 12.4%
    #   салиентности). Клетка переводится во взгляд `gaze_of_cell` — обратным ходом самой сетчатки.
    out = []
    for _ in range(N_FIX):
        if not np.any(prio > 0):
            break
        _r, _sp = np.unravel_index(int(np.argmax(prio)), prio.shape)
        gxf, gyf = gaze_of_cell(_r, _sp, a.shape[:2])
        px, py = int(round(np.clip(gxf, 0.0, 1.0) * (W - 1))), int(round(np.clip(gyf, 0.0, 1.0) * (H - 1)))
        try:
            # взгляд объявляется долей ПОЛУКАДРА — ровно так его передаёт `saccade`
            env = eye._visual_features(a, gaze=(2.0 * gxf - 1.0,
                                                -(2.0 * gyf - 1.0)))["envelope"]
            out.append(dict(obj=np.asarray(proj._project(env), dtype=float),
                            pos=(px / W, py / H), z=float(d[min(int(py * d.shape[0] / H), d.shape[0] - 1),
                                     min(int(px * d.shape[1] / W), d.shape[1] - 1)])))
        except Exception:
            pass
        _ns = prio.shape[1]
        _d = np.abs(np.arange(_ns) - _sp)
        prio[np.ix_(np.abs(np.arange(prio.shape[0]) - _r) <= 1,
                    np.minimum(_d, _ns - _d) <= 1)] = 0.0
    return out


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    laps = sorted(set(lap.tolist()))
    print(f"[{_WHICH}] {len(frames)} frames · laps {laps}\n")

    eye, proj = _Eye(), BeliefCore(n_units=_SCENE_UNITS, seed=SEED)
    rows = []
    for i in range(len(frames)):
        im = np.asarray(frames[i], dtype=float)
        v = eye.see_place(im, **_drive(eye, i)).get("view")
        if v is None:
            continue
        fx = attend(eye, im, depths[i], proj)
        if len(fx) >= 2:
            rows.append(dict(lap=int(lap[i]), view=v, fx=fx))
    print(f"{len(rows)} frames with a place and ≥2 fixations\n")

    by = {}
    for r in rows:
        by.setdefault(r["view"], {}).setdefault(r["lap"], []).append(r["fx"])
    multi = [v for v, d in by.items() if len(d) >= 2]
    if len(multi) < 4:
        print(f"  [FAIL] only {len(multi)} places met on ≥2 laps")
        return 1

    def match(A, B):
        """Pair each fixation in A with its most similar in B — «the same thing, seen again»."""
        pairs = []
        for ia, fa in enumerate(A):
            ib = int(np.argmax([float(np.cos(fa["obj"] - fb["obj"]).mean()) for fb in B]))
            pairs.append((ia, ib, float(np.cos(fa["obj"] - B[ib]["obj"]).mean())))
        return pairs

    # ═══ 1 · are the individual constituents stable? ═══
    sims, best_of_random = [], []
    rng = np.random.default_rng(0)
    for v in multi:
        ls = sorted(by[v])
        A, B = by[v][ls[0]][0], by[v][ls[1]][0]
        sims.extend(s for _, _, s in match(A, B))
        w = multi[int(rng.integers(len(multi)))]
        if w != v:
            best_of_random.extend(s for _, _, s in match(A, by[w][sorted(by[w])[1]][0]))
    sims, rnd = np.array(sims), np.array(best_of_random)
    pooled = float(np.sqrt((sims.var() + rnd.var()) / 2)) or 1e-9
    sep1 = (sims.mean() - rnd.mean()) / pooled
    print("=== 1 · do the same THINGS come back at a place? ===")
    print(f"   matched at the same place {sims.mean():.3f} · at a different place {rnd.mean():.3f} "
          f"→ {sep1:+.2f}σ")
    s1 = sep1 > 0.3
    print(f"   {'weak PASS' if s1 else 'FAIL'} — a place has constituents to be named after, but "
          f"only just:")
    print("   ⊙⊙ matched ONE-TO-ONE the constituents are weak (this line), while «the landmark is")
    print("      AMONG the fixations» reads 0.96σ in `episode_bind_probe`. What is stable at a place")
    print("      is the SET, not the individual member — so a composed name must be built from what")
    print("      the place reliably HOLDS (its strongest episodes), not from tracking one thing.\n")

    # ═══ 2 · THE GATE — is their ARRANGEMENT the same? ═══
    def agreement(labels):
        """For the two best-matched objects at a place, does their relation keep its SIGN?"""
        grp = {}
        for r, v in zip(rows, labels):
            grp.setdefault(v, {}).setdefault(r["lap"], []).append(r["fx"])
        ok = {"horiz": [], "vert": [], "depth": []}
        for v, d in grp.items():
            if len(d) < 2:
                continue
            ls = sorted(d)
            A, B = d[ls[0]][0], d[ls[1]][0]
            pairs = sorted(match(A, B), key=lambda p: -p[2])[:2]
            if len(pairs) < 2:
                continue
            (a1, b1, _), (a2, b2, _) = pairs
            if b1 == b2:
                continue                       # both matched the same thing — no pair to relate
            for key, f in (("horiz", lambda o: o["pos"][0]), ("vert", lambda o: o["pos"][1]),
                           ("depth", lambda o: -o["z"])):
                da, db = f(A[a1]) - f(A[a2]), f(B[b1]) - f(B[b2])
                if abs(da) > 0.05 and abs(db) > 0.05:
                    ok[key].append(float(np.sign(da) == np.sign(db)))
        return ok

    real = agreement([r["view"] for r in rows])

    def shuffled(rng):
        out, per_lap = [], {}
        for L in laps:
            vs_ = sorted({r["view"] for r in rows if r["lap"] == L})
            per_lap[L] = dict(zip(vs_, [vs_[k] for k in rng.permutation(len(vs_))]))
        for r in rows:
            out.append(per_lap[r["lap"]][r["view"]])
        return out

    # ⚠ ПЯТЬ ПЕРЕМЕШИВАНИЙ — ЭТО МНЕНИЕ, А НЕ ЗАМЕР: разброс контроля входит в бар прямо
    #   (`mean + 2σ`), и на пяти он сам шумит на десяток пунктов. Двадцать стоят секунды.
    nulls = [agreement(shuffled(np.random.default_rng(200 + k))) for k in range(20)]
    # ⚠ THE GATE IS THE LATERAL AXIS ONLY, and the narrowing is declared rather than quiet: with 13
    # place-pairs the vertical and depth nulls carry sd of 23–30%, which cannot resolve anything —
    # they are UNDERPOWERED, not refuted, and reporting them as failures would be as dishonest as
    # counting them as passes. «X рядом с Y» is a lateral claim anyway; depth is also confounded
    # here, since driving toward things changes what is nearer between visits.
    print("=== 2 · is their ARRANGEMENT the same next time? (the gate = lateral) ===")
    print(f"   {'axis':>12} {'agreement':>11} {'shuffled places':>18} {'n':>5}")
    s2 = False
    for key, ru in (("horiz", "справа/слева"), ("vert", "выше/ниже"), ("depth", "ближе/дальше")):
        r_ = np.array(real[key])
        n_ = np.array([np.mean(x[key]) for x in nulls if x[key]])
        if r_.size < 4 or n_.size < 2:
            print(f"   {ru:>12}   — too few pairs to judge")
            continue
        beats = r_.mean() > n_.mean() + 2 * max(float(n_.std()), 1e-9)
        if key == "horiz":
            s2 = beats
        print(f"   {ru:>12} {r_.mean():>10.0%} {n_.mean():>13.0%} ± {n_.std():.0%} {r_.size:>5}"
              f"   {'✓' if beats else '· underpowered'}")
    print(f"   {'PASS' if s2 else 'FAIL'} — «X рядом с Y» keeps its sense between visits, so a "
          f"composed name is a NAME\n")

    print("=== verdict ===")
    print(f"  constituents stable: {'PASS' if s1 else 'FAIL'} · "
          f"arrangement stable: {'PASS' if s2 else 'FAIL'}")
    print("  ⊙ An unreproducible name would be worse than none: episode text drives merge")
    print("    eligibility, so a name that changes SPLITS one place into many episodes.")
    return 0 if (s1 and s2) else 1


if __name__ == "__main__":
    sys.exit(main())
