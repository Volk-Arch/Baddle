"""НЕСЁТ ЛИ СЛОТ ГЛАЗА БИТ «КУДА МОЖНО ЕХАТЬ» — и читает ли его САМ СУБСТРАТ.

## ВОПРОС, И ПОЧЕМУ ОН ВЫШЕ ПРЕЖНЕГО

Прежняя стройка поля считала дальность, геометрию земли и остаток СНАРУЖИ субстрата и подавала
решателю готовый скаляр — CV-конвейер под именем поля (остановка Игоря 08-27). Вопрос выше: нужна ли
вторая сетка в метрах ВООБЩЕ, если «что где» уже лежит в общем алфавите — слот глаза есть
**ТРИ ПОЛОСЫ × ВОСЕМЬ СЕКТОРОВ АЗИМУТА**, а вестибуляр даёт тягу в тех же меридианах.

⚠⚠ ЗДЕСЬ НЕТ НИ ОДНОГО МОЕГО ВЫЧИСЛЕНИЯ НАД ВХОДОМ. Слот берётся КАК ЕСТЬ (24 фазы), сажается в
`BeliefCore` как узлы, и ответ даёт ОСЕДАНИЕ поля — тот самый орган, которым субстрат узнаёт. Ни
регрессии, ни подгонки, ни метров.

## СОПЕРНИКИ, КОТОРЫЕ МОГУТ ВЫИГРАТЬ

    БОЛЬШИНСТВО      всегда отвечать самым частым направлением — даётся даром
    ПЕРЕМЕШАННЫЙ     тот же слот, но привязанный к ЧУЖОМУ кадру: та же статистика, связь разорвана
    ⊙ и `gain` слота отдельно — вдруг весь бит в АМПЛИТУДЕ, а не в фазах

## ЧЕСТНОСТЬ

Истина (семантика мира) служит УЧИТЕЛЕМ на обучающей половине и СУДЬЁЙ на отложенной; отложенная
берётся ПО ВРЕМЕНИ (последняя треть прогона), потому что вход есть поток, а не выборка.

## ⊗ ЧТО ПОКАЗАЛ ПЕРВЫЙ ПРОГОН — И ЭТО НАДО БЫЛО ПОСЧИТАТЬ ДО НЕГО

**СЛОТ АРИФМЕТИЧЕСКИ СЛИШКОМ ГРУБ ДЛЯ РУЛЯ.** Восемь секторов азимута на поле 150° = **19° на
сектор**, а направление дороги живёт на **1-2°**. Орган на порядок грубее вопроса, и никакой замер
этого не изменит — как с пределом стерео, ответ выходит из арифметики ДО прогона.
⇒ слот есть сводка МОМЕНТА для связывания, а не пространственная карта для руля, и спрашивать у него
«куда ехать» — спрашивать не у того органа.

⊗⊗ И сам прогон был непригоден: соперник «большинство» набрал **100%** (на отложенной трети все кадры
одного сектора), а разброс дороги вышел −44…+1.1° — машина съехала, вопрос не был задан.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/slot_road_probe.py [кадров]
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np                                                       # noqa: E402
from utils.determinism import pin                                        # noqa: E402
pin()
from adapters.eye import Eye, focal_px                                   # noqa: E402
from core.belief_core import BeliefCore                                  # noqa: E402
from process.metadrive_world import MetaDriveWorld                       # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
BUCKETS = ("влево", "прямо", "вправо")


def road_azimuth(w, law, f, hw):
    sem = np.asarray(w.semantic)
    h, wd = hw
    band = sem[int(h * 0.66):, :]
    m = np.isin(band, (1, 2))
    if not m.any():
        return None
    cx = float(np.argwhere(m)[:, 1].mean())
    return float(np.arctan((cx - wd * float(law["heading_frac"])) / max(f, 1e-9)))


def bucket(a, edge):
    return 0 if a < -edge else (2 if a > edge else 1)


def read_back(train, test, n_units, shuffle=False):
    """ОТВЕТ ДАЁТ ОСЕДАНИЕ ПОЛЯ: узлы посажены видами, ответ — ярлык ближайшего аттрактора."""
    bc = BeliefCore(n_units=n_units, seed=7)
    lab = [b for _, b in train]
    if shuffle:
        lab = list(np.random.default_rng(3).permutation(lab))
    for i, ((ph, _), b) in enumerate(zip(train, lab)):
        bc.plant_node(f"{b}:{i}", ph)
    hit = 0
    for ph, b in test:
        got, _ = bc.recognize(ph)
        hit += int(got is not None and got.split(":")[0] == str(b))
    return hit / max(1, len(test))


def main():
    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    eye = Eye()
    rows = []
    rng = np.random.default_rng(5)
    st = 0.0
    for _ in range(N):
        st = float(np.clip(0.8 * st + rng.normal(0.0, 0.30), -0.6, 0.6))
        w.step(0.06, steer=st, throttle=0.35)
        L = w.render()
        law = w.depth_law()
        f = focal_px(float(law["fov_deg"]), L.shape[1])
        a = road_azimuth(w, law, f, L.shape[:2])
        if a is None:
            continue
        s = eye.look(eye.frames(L), fov_deg=float(law["fov_deg"]))
        ph, gn = s.slot
        rows.append((np.asarray(ph, float), np.asarray(gn, float), a))
    az = np.asarray([r[2] for r in rows])
    edge = float(np.percentile(np.abs(az - np.median(az)), 33)) + 1e-9
    labs = [bucket(a - np.median(az), edge) for a in az]
    k = int(len(rows) * 2 / 3)
    tr_ph = [(r[0], b) for r, b in zip(rows[:k], labs[:k])]
    te_ph = [(r[0], b) for r, b in zip(rows[k:], labs[k:])]
    tr_gn = [(np.angle(np.exp(1j * r[1] * np.pi)) % (2 * np.pi), b) for r, b in zip(rows[:k], labs[:k])]
    te_gn = [(np.angle(np.exp(1j * r[1] * np.pi)) % (2 * np.pi), b) for r, b in zip(rows[k:], labs[k:])]
    n = len(rows[0][0])
    maj = max(set(labs[k:]), key=labs[k:].count)
    base = sum(int(b == maj) for b in labs[k:]) / max(1, len(labs[k:]))
    print("=" * 78)
    print(f"ЧИТАЕТ ЛИ ПОЛЕ «КУДА ЕХАТЬ» ИЗ СЛОТА ГЛАЗА — {len(rows)} кадров, "
          f"{k} посажено · {len(rows)-k} отложено ПО ВРЕМЕНИ")
    print(f"  слот: {n} фаз (полоса × сектор азимута) · разброс дороги "
          f"{np.degrees(az.min()):+.1f}…{np.degrees(az.max()):+.1f}°, порог сектора {np.degrees(edge):.2f}°")
    print(f"  {'читатель':<34}{'угадал':>10}")
    print(f"  {'ФАЗЫ слота, оседание поля':<34}{read_back(tr_ph, te_ph, n):>10.1%}")
    print(f"  {'GAIN слота (амплитуда как фаза)':<34}{read_back(tr_gn, te_gn, len(rows[0][1])):>10.1%}")
    print(f"  {'соперник: слот от ЧУЖОГО кадра':<34}{read_back(tr_ph, te_ph, n, shuffle=True):>10.1%}")
    print(f"  {'соперник: всегда БОЛЬШИНСТВО':<34}{base:>10.1%}")
    print("-" * 78)
    got = read_back(tr_ph, te_ph, n)
    sh = read_back(tr_ph, te_ph, n, shuffle=True)
    print("  ВЕРДИКТ:", ("СЛОТ НЕСЁТ БИТ — вторая сетка в метрах может быть не нужна"
                         if got > max(base, sh) + 0.05 else
                         "СЛОТ БИТА НЕ НЕСЁТ — спрашивать, чем кормить сетку, приходится всерьёз"))
    print("=" * 78)


if __name__ == "__main__":
    main()
