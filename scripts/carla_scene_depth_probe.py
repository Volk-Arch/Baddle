"""carla_scene_depth_probe — is a PLACE better told by depth than by appearance?

Two questions at once, on driving views with ground-truth depth (capture: carla_scene_capture).

1. **Is the §8 driving negative a pooling artefact?** The old spatial-cognition §8 (now `docs/eye.md` §8) concluded that at
   the wheel a place CANNOT be given by its view — «общая компонента асфальта/неба топит ориентир»
   — and that a place must therefore be a SEQUENCE, not a snapshot. But the feature it was decided
   on pools Gabor over the WHOLE field, and under global pooling sky and asphalt necessarily
   dominate the mean. Retinotopically, sky lives in the upper cells and asphalt in the lower, and
   what actually differs between places — the built structure to the sides, which §8 itself names
   as the constellation — sits in its own cells and is not drowned.

2. **Is depth the layout, measured rather than inferred?** Biology says a place is its geometry
   (PPA; Epstein & Kanwisher 1998) and the scene gist is the SPATIAL ENVELOPE (Oliva & Torralba
   2001). A 2D Gabor arrangement only INFERS that geometry from projected edges; a depth map IS
   it. Baddle has depth on both live paths (stereo rig, simulator).

⊙ Depth enters as INVERSE depth (1/d), not metres — that is what an eye actually measures
(disparity ∝ 1/d), its precision falls off with distance the same way, and it keeps sky (1000 m at
the encoding ceiling) from dominating a descriptor that should be about the near geometry.

A «revisit» is the same pose jittered by a couple of metres and a few degrees — never a repeat frame.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/carla_scene_depth_probe.py
"""
# ⊘⊘⊘⊘ ЖДЁТ ОРГАНА — ПРОБА НЕ ИСПОЛНЯЕТСЯ, И ЭТО СКАЗАНО ВСЛУХ.
# Старый банк (`RetinalPhaseAdapter` ⊕ `ChromaticPhaseAdapter`) снесён вместе со своими двумя видами.
# Вопрос этой пробы его ПЕРЕЖИЛ, но органа, который на него отвечает, в дереве пока нет: перевести её
# на глаз нельзя, потому что переводить не на что — не хватает не проводки, а самого механизма.
# ⚠ Поэтому она честно ОТКАЗЫВАЕТСЯ, а не падает: падение читается прибором как поломка КОДА, отказ —
# как «мира не хватает», и это разные вещи. Появится орган — снять отказ и вернуть тело `_awaits_organ`.
import os
import sys
import glob

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.belief_core import BeliefCore  # noqa: E402

# The bar the substrate USED to consolidate on, kept here only as the reference this probe
# reports against — belief_core now derives it from each chunk's own basin width.
_REF_BAR = 0.5

DATA = os.path.join(_ROOT, "media", "carla_scenes")
GRID = 6



def _u(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _pool(x, grid=GRID):
    """Area-mean over a grid×grid tiling — the same coarse spatial pooling the Gabor layout uses."""
    h, w = x.shape[:2]
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    return np.array([[x[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean()
                      for j in range(grid)] for i in range(grid)]).ravel()


def look(rgb, depth):
    """Today's recognition feature — magno pooled over the WHOLE field ⊕ parvo colour."""
    g = _u(np.abs(np.asarray(_ret.encode_complex(rgb))))
    c = np.asarray(_chrom.encode_complex(rgb))
    return np.concatenate([g, _u(np.concatenate([c.real, c.imag]))])


def layout2d(rgb, depth):
    """The spatial envelope INFERRED from projected edges — retinotopic Gabor ⊕ parvo colour."""
    g = _u(np.abs(np.asarray(_ret.encode_local(rgb, grid=GRID))))
    c = np.asarray(_chrom.encode_complex(rgb))
    return np.concatenate([g, _u(np.concatenate([c.real, c.imag]))])


def geometry(rgb, depth):
    """The spatial envelope MEASURED — inverse depth pooled on the same coarse grid, RAW."""
    return _u(_pool(1.0 / np.maximum(np.asarray(depth, dtype=float), 1e-3)))


def geometry_contrast(rgb, depth):
    """The same geometry, coded the way the retina codes luminance — CONTRAST, not level.

    Raw pooled depth is dominated by the geometry every road view shares (ground near at the
    bottom, sky at the ceiling, road receding ahead), exactly the «общая компонента» §8 blamed for
    drowning the landmark. The magno path never has this problem because Gabor is bandpass and
    `_prep` z-norms first — it codes contrast by construction. So comparing raw depth against it
    is not a fair test: give depth the same DC removal (centre-surround) and ask again."""
    d = _pool(1.0 / np.maximum(np.asarray(depth, dtype=float), 1e-3))
    return _u(d - d.mean())


def layout_plus_geometry(rgb, depth):
    """Both halves of the layout — the projected arrangement and the measured geometry."""
    return np.concatenate([_u(layout2d(rgb, depth)), _u(geometry_contrast(rgb, depth))])


def main():
    print("ЖДЁТ ОРГАНА: место по дальности против места по виду — оба чтения ждут своего органа")
    return 0


def _awaits_organ():
    rgbs = sorted(glob.glob(os.path.join(DATA, "p*_v*_rgb.npy")))
    if not rgbs:
        print("  [SKIP] no capture — run scripts/carla_scene_capture.py on .venv-carla10 first")
        return 1
    views = {}
    for p in rgbs:
        base = os.path.basename(p)[:-8]
        place, visit = base.split("_")[0][1:], base.split("_")[1][1:]
        d = os.path.join(DATA, base + "_depth.npy")
        if os.path.exists(d):
            views[(int(place), int(visit))] = (np.load(p).astype(float), np.load(d).astype(float))
    places = sorted({p for p, _ in views})
    visits = sorted({v for _, v in views})
    print(f"{len(views)} views · {len(places)} places × {len(visits)} visits "
          f"(a revisit is the same pose jittered, never the same frame)\n")

    bc = BeliefCore()

    def res(a, b):
        return float(np.cos(a - b).mean())

    print(f"{'feature':34s} {'dim':>5} {'same':>7} {'diff':>7} {'sep':>7} {'false alarms':>13} {'split':>8}")
    results = {}
    for fn, name in ((look, "look (global pooling, today)"),
                     (layout2d, "layout 2D (retinotopic Gabor)"),
                     (geometry, "geometry RAW (inverse depth)"),
                     (geometry_contrast, "geometry CONTRAST (DC removed)"),
                     (layout_plus_geometry, "layout ⊕ geometry")):
        ph = {k: bc._project(fn(rgb, d)) for k, (rgb, d) in views.items()}
        same = np.array([res(ph[(p, a)], ph[(p, b)]) for p in places
                         for i, a in enumerate(visits) for b in visits[i + 1:]])
        diff = np.array([res(ph[(p, a)], ph[(q, b)])
                         for i, p in enumerate(places) for q in places[i + 1:]
                         for a in visits for b in visits])
        pooled = float(np.sqrt((same.var() + diff.var()) / 2)) or 1e-9
        sep = (same.mean() - diff.mean()) / pooled
        fa = int((diff > _REF_BAR).sum())
        clean = same.min() > diff.max()
        dim = fn(*views[(places[0], visits[0])]).size
        results[name] = (sep, fa / len(diff), clean)
        print(f"{name:34s} {dim:>5} {same.mean():>7.3f} {diff.mean():>7.3f} {sep:>6.2f}σ "
              f"{fa:>5}/{len(diff):<7} {'CLEAN' if clean else 'overlap':>8}")

    print()
    look_sep = results["look (global pooling, today)"][0]
    l2_sep = results["layout 2D (retinotopic Gabor)"][0]
    geo_sep = results["geometry CONTRAST (DC removed)"][0]
    geo_raw = results["geometry RAW (inverse depth)"][0]
    both_sep = results["layout ⊕ geometry"][0]

    print("=== 1 · was the §8 driving negative a POOLING artefact? ===")
    s1 = l2_sep > look_sep + 0.5
    print(f"   global {look_sep:.2f}σ → retinotopic {l2_sep:.2f}σ  ({l2_sep-look_sep:+.2f})")
    print(f"   {'PASS' if s1 else 'FAIL'} — road views {'DO' if s1 else 'do not'} carry place "
          f"identity once the feature stops averaging the sky and the asphalt over everything")

    print("\n=== 2 · is DEPTH the layout, measured rather than inferred? ===")
    s2 = geo_sep > look_sep
    print(f"   depth RAW {geo_raw:.2f}σ → depth CONTRAST {geo_sep:.2f}σ · with the 2D arrangement {both_sep:.2f}σ")
    print(f"   {'PASS' if s2 else 'FAIL'} — measured geometry beats the appearance feature "
          f"({geo_sep-look_sep:+.2f}σ) on {results['geometry CONTRAST (DC removed)'][1]*100:.0f}% false alarms")

    # ── 3 · does depth code the KIND of place rather than WHICH place? ──────────────
    print("\n=== 3 · does depth code the KIND of place instead? ===")
    kpath = os.path.join(DATA, "kinds.npy")
    s3 = False
    if not os.path.exists(kpath):
        print("   [skip] no kind labels — recapture to record them")
    else:
        kinds = np.load(kpath)[:, 0]          # junction (open space) vs open road (corridor), FROM THE MAP
        print(f"   {int(kinds.sum())} junctions / {len(kinds)-int(kinds.sum())} open road "
              f"(labels from CARLA's road graph, never from depth)")
        print(f"   {'feature':34s} {'same kind':>10} {'diff kind':>10} {'kind gap':>10}")
        gaps = {}
        for fn, name in ((look, "look (global pooling, today)"),
                         (layout2d, "layout 2D (retinotopic Gabor)"),
                         (geometry_contrast, "geometry CONTRAST (depth)")):
            ph = {k: bc._project(fn(rgb, d)) for k, (rgb, d) in views.items()}
            sk, dk = [], []
            for i, p in enumerate(places):
                for q in places[i + 1:]:
                    for a in visits:
                        for b in visits:
                            r = res(ph[(p, a)], ph[(q, b)])
                            (sk if kinds[p] == kinds[q] else dk).append(r)
            sk, dk = np.array(sk), np.array(dk)
            pooled = float(np.sqrt((sk.var() + dk.var()) / 2)) or 1e-9
            gaps[name] = (sk.mean() - dk.mean()) / pooled
            print(f"   {name:34s} {sk.mean():>10.3f} {dk.mean():>10.3f} {gaps[name]:>9.2f}σ")
        s3 = gaps["geometry CONTRAST (depth)"] > gaps["layout 2D (retinotopic Gabor)"]
        print(f"   {'PASS' if s3 else 'FAIL'} — depth {'DOES' if s3 else 'does not'} tell the kind "
              f"of place better than the appearance layout does "
              f"({gaps['geometry CONTRAST (depth)']:.2f}σ vs {gaps['layout 2D (retinotopic Gabor)']:.2f}σ)")

    print("\n=== verdict ===")
    best = max(results, key=lambda k: results[k][0])
    print(f"  WHICH place — best feature: {best} ({results[best][0]:.2f}σ)")
    print(f"  WHAT KIND of place — depth {'carries it' if s3 else 'does not carry it either'}")
    return 0 if (s1 and s2) else 1


if __name__ == "__main__":
    sys.exit(main())
