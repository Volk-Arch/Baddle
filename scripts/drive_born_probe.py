"""МОЖЕТ ЛИ ВОЖДЕНИЕ РОДИТЬСЯ ИЗ ПОЛЯ — первый вопрос, и он не про руль.

Целевая говорит: глаз и вестибуляр кладут моды в общие слоты, акт лежит там же, а вождение есть
активный вывод — субстрат действует так, чтобы его собственное предсказание сбылось. Прежде чем
строить хоть что-то, надо спросить, есть ли чему учиться:

    ⭐ НЕСЁТ ЛИ СОБСТВЕННЫЙ АКТ БИТ О ТОМ, ЧТО Я УВИЖУ ДАЛЬШЕ?

Если вид следующего мига предсказывается из нынешнего вида ОДИНАКОВО ХОРОШО с командой и без неё,
то субстрату незачем командовать: связи «акт → исход» в данных нет, и никакая динамика её не
родит. Это эфферентная копия, спрошенная замером.

⚠ ВОПРОС ПОСТАВЛЕН ТАК, ЧТОБЫ НЕ БЫЛО УТЕЧКИ. Акт восстанавливается из ПОЗЫ (кривизна пути и
продольное ускорение — «свершившееся», а не «намерение»), а предсказывается ВИД — другая
модальность. Соперник «перемешанный акт» ловит остаток утечки: если бит на самом деле в том, что
акт коррелирует сам с собой во времени, перемешивание его не убьёт.

⚠⚠ И ЗАПИСИ КОМАНДЫ НЕ НЕСУТ ВОВСЕ: `POSE_COLS` = (x, y, yaw, lap, speed, pitch, roll, eye_h) —
руля и педали там нет. Это само по себе находка: судья вождения не может спросить у записи то,
чем вождение живёт. Здесь берётся прожитый акт; команду придётся записывать отдельно.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/drive_born_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np                                                        # noqa: E402

from adapters.eye import Eye                                              # noqa: E402
from adapters.vestibular import encode as vest_encode                     # noqa: E402
from core.belief_core import BeliefCore                                   # noqa: E402
from utils.recording import POSE_COLS, FRAME_DT                           # noqa: E402

REC = "media/carla_wide"
N_UNITS = 64
TWO_PI = 2 * np.pi


def lived_act(P):
    """ПРОЖИТЫЙ АКТ из позы: кривизна пути (руль) ⊕ продольное ускорение (педаль).

    ⊙ Это не команда, а то, ЧТО ВЫШЛО. По замеру проекта именно свершившееся, а не намерение,
    сцеплено с исходом (`corr(газ, g_lon) = +0.708` против −0.301 у зрительного зума)."""
    ci = {c: i for i, c in enumerate(POSE_COLS)}
    v = P[:, ci["speed"]]
    yaw = np.unwrap(np.radians(P[:, ci["yaw"]]))
    turn = np.gradient(yaw) / FRAME_DT
    steer = turn / np.maximum(v, 0.5)                    # кривизна пути, 1/м
    thr = np.gradient(v) / FRAME_DT / 9.81                # в g
    def nz(a):
        s = np.std(a) + 1e-9
        return np.clip(a / (3 * s), -1, 1)
    return np.stack([nz(steer), nz(thr)], 1), turn, v


def states(n_max=None):
    F = np.load(f"{REC}/frames.npy", mmap_mode="r")
    P = np.load(f"{REC}/poses.npy")
    n = len(P) if n_max is None else min(n_max, len(P))
    ci = {c: i for i, c in enumerate(POSE_COLS)}
    act, turn, v = lived_act(P)
    eye = Eye()
    vis, vest = [], []
    for i in range(n):
        s = eye.look(np.asarray(F[i]))
        ph, _ = s.slot
        cph, _ = s.chroma_slot
        vis.append(np.concatenate([ph, cph]))
        vp, _ = vest_encode(pitch=np.radians(-P[i, ci["pitch"]]),
                            roll=np.radians(P[i, ci["roll"]]),
                            accel_fwd=act[i, 1] * 9.81,
                            accel_lat=v[i] * turn[i], turn=turn[i])
        vest.append(vp)
    return np.asarray(vis), np.asarray(vest), act[:n]


def _cs(v):
    """Фазы → (cos, sin): круг нельзя усреднять по прямой, а линейному чтению нужны координаты."""
    return np.concatenate([np.cos(v), np.sin(v)], axis=-1)


def _r2(X, y, folds: int = 4, ridge: float = 1e-3):
    """R² вне обучения, гребневым чтением. Это ПРИБОР, а не орган: он спрашивает, ЕСТЬ ЛИ БИТ,
    и ничего не строит. Ёмкость субстрата — отдельный вопрос, и мешать их нельзя."""
    n = len(X)
    X = np.concatenate([X, np.ones((n, 1))], 1)
    idx = np.arange(n)
    num = den = 0.0
    for f in range(folds):
        te = idx[(idx % folds) == f]
        tr = idx[(idx % folds) != f]
        A = X[tr].T @ X[tr] + ridge * np.eye(X.shape[1]) * len(tr)
        W = np.linalg.solve(A, X[tr].T @ y[tr])
        p = X[te] @ W
        num += float(((y[te] - p) ** 2).sum())
        den += float(((y[te] - y[tr].mean(0)) ** 2).sum())
    return 1.0 - num / max(den, 1e-12)


def wheel_as_gaze():
    """③ ПРЕДСКАЗУЕМО ЛИ СЛЕДСТВИЕ РУЛЯ ТЕМ ЖЕ МЕХАНИЗМОМ, ЧТО И СЛЕДСТВИЕ ВЗГЛЯДА?

    Поворот кузова есть сдвиг взгляда, значит предсказание должно строиться так же: посмотреть на
    ТЕКУЩИЙ кадр туда, куда повернётся нос. Для взгляда это точно (1.0000, `efference_probe`)."""
    from adapters.eye import Eye
    from core.phase_memory import phase_proximity
    F = np.load(f"{REC}/frames.npy", mmap_mode="r")
    P = np.load(f"{REC}/poses.npy")
    ci = {c: i for i, c in enumerate(POSE_COLS)}
    yaw = np.unwrap(np.radians(P[:, ci["yaw"]]))
    v = P[:, ci["speed"]]
    d_yaw = np.diff(yaw)
    rng = np.random.default_rng(9)
    sh = d_yaw[rng.permutation(len(d_yaw))]
    eye = Eye()
    idx = [i for i in range(5, len(F) - 2)
           if abs(d_yaw[i]) > np.percentile(np.abs(d_yaw), 60)][:150]
    out = {"без предсказания (прошлый слот)": [], "предсказано ПОВОРОТОМ кузова": [],
           "поворот ПЕРЕМЕШАН (соперник)": []}
    for i in idx:
        fr0, fr1 = eye.frames(np.asarray(F[i])), eye.frames(np.asarray(F[i + 1]))
        now, _ = eye.look(fr0).slot
        got, _ = eye.look(fr1).slot
        p1, _ = eye.look(fr0, gaze=(-d_yaw[i], 0.0)).slot
        p2, _ = eye.look(fr0, gaze=(-sh[i], 0.0)).slot
        out["без предсказания (прошлый слот)"].append(float(phase_proximity(got, now)))
        out["предсказано ПОВОРОТОМ кузова"].append(float(phase_proximity(got, p1)))
        out["поворот ПЕРЕМЕШАН (соперник)"].append(float(phase_proximity(got, p2)))
    return out, float(np.degrees(np.median(np.abs(d_yaw[idx])))), float(np.median(v[idx]))


def main():
    vis, vest, act = states()
    n = len(vis)
    V = _cs(vis)                       # вид как (cos, sin)
    B = _cs(vest)
    A = act
    rng = np.random.default_rng(3)
    Ash = A[rng.permutation(n)]
    y = V[1:] - V[:-1]                 # ⭐ предсказывается ИЗМЕНЕНИЕ вида, а не вид: сам вид почти
    #                                    не меняется за 0.3 с, и «ничего не изменилось» съело бы всё
    same = float(np.mean([np.cos(vis[i] - vis[i + 1]).mean() for i in range(n - 1)]))
    rows = [("вид",                      V[:-1]),
            ("вид ⊕ тело",               np.c_[V[:-1], B[:-1]]),
            ("вид ⊕ тело ⊕ АКТ",         np.c_[V[:-1], B[:-1], A[:-1]]),
            ("вид ⊕ тело ⊕ акт ПЕРЕМЕШАН", np.c_[V[:-1], B[:-1], Ash[:-1]]),
            ("ОДИН АКТ",                 A[:-1])]
    print("=" * 82)
    print(f"НЕСЁТ ЛИ АКТ БИТ ОБ ИЗМЕНЕНИИ ВИДА — {n} кадров {REC}, шаг {FRAME_DT} с")
    print(f"  зрительных каналов {vis.shape[1]} · вестибулярных {vest.shape[1]} · актов {act.shape[1]}")
    print(f"  прожитый акт: руль σ {act[:, 0].std():.3f} · педаль σ {act[:, 1].std():.3f}")
    print(f"  соседние кадры похожи на {same:.4f} — вот почему предсказывается ИЗМЕНЕНИЕ")
    print("-" * 82)
    print(f"{'из чего предсказано':<34}{'R² вне обучения':>18}")
    for lbl, X in rows:
        print(f"  {lbl:<32}{_r2(np.asarray(X, float), y):>18.4f}")
    print("-" * 82)
    w, dyaw, spd = wheel_as_gaze()
    print(f"③ РУЛЬ ТЕМ ЖЕ МЕХАНИЗМОМ — поворот {dyaw:.2f}°/кадр при скорости {spd:.1f} м/с "
          f"(перенос {spd * FRAME_DT:.2f} м/кадр)")
    for k, vv in w.items():
        a = np.asarray(vv)
        print(f"  {k:<36}{a.mean():>10.4f} ±{a.std():.3f}")
    print("  ⇒ ОТРИЦАТЕЛЬНО: одним поворотом следствие руля не предсказывается — на этой записи")
    print("    кузов поворачивает на градус с небольшим, а ПРОЕЗЖАЕТ почти метр, и перенос")
    print("    перекрывает поворот. Перенос же без ДАЛЬНОСТИ ПО НАПРАВЛЕНИЯМ не предсказать —")
    print("    и это ровно то, что даёт БИЕНИЕ. Вот его потребитель: не карта для руля, а член")
    print("    прямой модели «что я увижу, проехав вперёд».")
    print("=" * 82)


if __name__ == "__main__":
    main()
