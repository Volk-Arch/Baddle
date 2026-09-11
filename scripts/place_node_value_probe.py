"""place_node_value_probe — does SEATING a place as a node buy anything the address doesn't already give?

§6's last open line is «посадка адреса в общее поле». `place_in_field_probe` measured whether it is
POSSIBLE (raw addresses drown the concepts 31%→1%; offsetting by the cluster mean lifts it back).
What was never measured is whether it is WORTH it — the doc parked it with «не вкручиваем, нет
потребителя», and that has stayed an assertion ever since.

So this asks the only question that decides it. Node-hood buys settling-onto-an-attractor,
causal edges and analogy. Edges and analogy have no material on a road nobody has labelled — but
RECOGNITION does, and it is precisely what `belief_core` exists for. If settling identifies a place
no better than comparing addresses directly, the seat buys nothing on the one task it can be
measured on, and «нет потребителя» stops being an assertion.

  · gallery — addresses frozen from the earlier laps
  · query   — the SAME places addressed from the held-out lap alone
  · arm A   — nearest frozen address by `phase_proximity` (what already exists, no seating)
  · arm B   — the same addresses SEATED in a BeliefCore (offset by the cluster mean, the fix
              `place_in_field_probe` found necessary) and identified by its own settle
  · cost    — what seating does to the concepts already living in that field

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_node_value_probe.py [route]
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


def _superpose(vs):
    z = np.exp(1j * np.stack(vs)).sum(0)
    return np.angle(z) % (2 * np.pi)


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    from core.belief_core import BeliefCore
    from core.phase_memory import phase_proximity

    frames = np.load(fp, mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    held = sorted(set(lap.tolist()))[-1]

    rt = Runtime(auto_load=False)
    seen: list = []                       # (lap, view, object-half) as production computes it
    _orig = rt._lay_episodes
    _cur = [0]

    def _spy(place, attended, **kw):                   # событие и памятность мига (09-11) — насквозь
        _orig(place, attended, **kw)
        v = (place or {}).get("view")
        if not v:
            return
        for f, _c in attended:
            env = (f.get("features") or {}).get("envelope")
            if env is None:
                continue
            try:
                seen.append((_cur[0], v, rt._place_proj()._project(env)))   # тот же проектор, что у эпизода (`_lay_episodes`); `vision_concepts` снесён
            except Exception:
                pass

    rt._lay_episodes = _spy
    gallery: dict = {}
    for i in range(len(frames)):
        _cur[0] = int(lap[i])
        if int(lap[i]) == held and not gallery:
            for v in [f"p{w}" for w in rt._places_core().alive()]:
                a = rt._place_address(v)
                if a is not None:
                    gallery[v] = a
        rt.feed_visual_field(np.asarray(frames[i], dtype=float), body=_drive(rt, i)["body"], frame_right=_REC.right(i), frame_wide=_REC.wide(i))

    by_view: dict = {}
    for lp, v, p in seen:
        if lp == held and v in gallery:
            by_view.setdefault(v, []).append(p)
    queries = {v: _superpose(ps) for v, ps in by_view.items() if len(ps) >= 2}
    keys = [k for k in gallery if k in queries]
    print(f"[{_WHICH}] {len(gallery)} мест в галерее · {len(queries)} адресуемы с отложенного круга "
          f"· пересечение {len(keys)}")
    if len(keys) < 4:
        print("   INCONCLUSIVE — слишком мало мест, видимых на обоих кругах\n")
        return 1

    # ═══ arm A — the address as it already exists ═══
    G = np.stack([gallery[k] for k in keys])
    hitsA = [float(keys[int(np.argmax([phase_proximity(queries[k], g) for g in G]))] == k)
             for k in keys]

    # ═══ arm B — the same addresses SEATED, identified by the field's own settle ═══
    # offset by the cluster mean: `place_in_field_probe` measured that raw addresses drown the
    # field, and that this is what removes the flood
    m = _superpose([gallery[k] for k in keys])
    bc = BeliefCore(n_units=G.shape[1], seed=7)
    for k in keys:
        try:
            bc.plant_node(f"place:{k}", (gallery[k] - m) % (2 * np.pi))
        except Exception:
            bc.plant_node(f"place:{k}", gallery[k])
    hitsB = []
    for k in keys:
        try:
            got = bc.recognize((queries[k] - m) % (2 * np.pi))
        except Exception:
            got = None
        name = got[0] if isinstance(got, (tuple, list)) and got else got
        hitsB.append(float(str(name) == f"place:{k}"))

    chance = 1.0 / len(keys)
    a, b = float(np.mean(hitsA)), float(np.mean(hitsB))
    print(f"\n=== узнаёт ли место на отложенном круге ({len(keys)} мест, случайно {chance:.0%}) ===")
    print(f"   A · прямое сравнение адресов : {a:.0%}")
    print(f"   B · посаженный УЗЕЛ, оседание: {b:.0%}")
    better = b > a + 0.1
    print(f"   → посадка {'ПОКУПАЕТ' if better else 'НЕ покупает'} узнавание поверх адреса\n")

    # ═══ cost — what the seat does to the concepts already in that field ═══
    print("=== чего посадка СТОИТ полю ===")
    rng = np.random.default_rng(0)
    cbc = BeliefCore(n_units=G.shape[1], seed=3)
    concepts = {f"c{i}": rng.uniform(0, 2 * np.pi, G.shape[1]) for i in range(12)}
    for n, p in concepts.items():
        cbc.plant_node(n, p)
    def _rate(core):
        ok = 0
        for n, p in concepts.items():
            q = (p + rng.normal(0, 0.25, p.shape)) % (2 * np.pi)
            try:
                got = core.recognize(q)
            except Exception:
                got = None
            nm = got[0] if isinstance(got, (tuple, list)) and got else got
            ok += (str(nm) == n)
        return ok / len(concepts)
    before = _rate(cbc)
    for k in keys:
        cbc.plant_node(f"place:{k}", (gallery[k] - m) % (2 * np.pi))
    after = _rate(cbc)
    print(f"   концепты узнавались {before:.0%} → после подсадки мест {after:.0%}")
    print("   ⚠ этот контроль СЛАБЫЙ и его нельзя читать как «посадка бесплатна»: концепты здесь")
    print("     случайные и почти ортогональные, то есть лёгкие. Настоящую цену мерил")
    print("     `place_in_field_probe` на живом поле — сырые адреса топили его 31%→1%.")

    print("\n=== вывод ===")
    if better:
        print("  Узел покупает узнавание → посадку стоит вкручивать.")
    else:
        print("  ⊗ Узел НЕ покупает ничего на единственной задаче, где его вообще можно измерить")
        print("    без учителя. Адрес уже сравним напрямую — оседание не добавляет к нему, а")
        print("    подсадка ещё и стоит полю. «Нет потребителя» перестаёт быть утверждением:")
        print("    читатель потребляет АДРЕС и ИМЯ, а не узловость.")
        print("  ⊘ Причинность и аналогии на местах остаются непроверенными — им нужен материал")
        print("    (события, привязанные к местам), которого в этом заезде нет вовсе.")
    return 0 if len(keys) >= 4 else 1


if __name__ == "__main__":
    sys.exit(main())
