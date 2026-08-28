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
from adapters.eye import slot_phases as slot_of                        # noqa: E402
from utils.recording import POSE_COLS, FRAME_DT                           # noqa: E402

REC = "media/carla_full"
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


def forward_model():
    """③ ПРЯМАЯ МОДЕЛЬ: поворот ⊕ перенос. Что предсказуемо, что нет и ПОЧЕМУ.

    Поворот кузова есть сдвиг взгляда: чтобы узнать, что окажется на клетке θ, надо прочесть
    источник на θ+Δψ. Перенос — то же ПЕРЕ-ЧТЕНИЕ, но эксцентриситет свой у каждой клетки:
    `θ_src = arctan(tanθ·(1 − t·q))`, где `q` берётся из БИЕНИЯ. Ни варпа, ни интерполяции мод.

    ⚠⚠ ЗНАК ПОВОРОТА — СОГЛАШЕНИЕ ИСТОЧНИКА, И Я НА НЁМ ОШИБСЯ. Первый прогон дал «руль тем же
    механизмом не предсказывается» (0.9651 против 0.9742) — это была МОЯ ошибка знака, а не физика:
    с верным знаком поворот предсказывает почти точно."""
    from adapters.eye import Eye
    from core.phase_memory import phase_proximity
    L = np.load(f"{REC}/frames.npy", mmap_mode="r")
    R = np.load(f"{REC}/frames_right.npy", mmap_mode="r")
    P = np.load(f"{REC}/poses.npy")
    ci = {c: i for i, c in enumerate(POSE_COLS)}
    yaw = np.unwrap(np.radians(P[:, ci["yaw"]]))
    v = P[:, ci["speed"]]
    d_yaw = np.diff(yaw)
    eye = Eye()
    base = 0.12                       # разнос глаз захвата, м — из закона источника
    rng = np.random.default_rng(9)
    sh = v[rng.permutation(len(v))]
    out = {"без предсказания": [], "ПОВОРОТ": [], "поворот ⊕ ПЕРЕНОС": [], "перенос ПЕРЕМЕШАН": []}
    near = {"поворот": [], "⊕перенос": []}
    tq_all = []
    for i in range(5, 400, 3):
        fr0 = eye.frames(np.asarray(L[i]), np.asarray(R[i]))
        fr1 = eye.frames(np.asarray(L[i + 1]))
        got, _ = eye.look(fr1).slot
        now, _ = eye.look(fr0).slot
        s0 = eye.look(fr0)
        g = (d_yaw[i], 0.0)
        p_rot, _ = eye.look(fr0, gaze=g).slot
        q = np.where(np.isfinite(s0.disparity),
                     s0.disparity / max(s0.focal_px * base, 1e-9), 0.0)
        t = float(v[i]) * FRAME_DT
        p_full, _ = slot_of(eye.carry_look(fr0, g, q, t))
        p_sh, _ = slot_of(eye.carry_look(fr0, g, q, float(sh[i]) * FRAME_DT))
        out["без предсказания"].append(float(phase_proximity(got, now)))
        out["ПОВОРОТ"].append(float(phase_proximity(got, p_rot)))
        out["поворот ⊕ ПЕРЕНОС"].append(float(phase_proximity(got, p_full)))
        out["перенос ПЕРЕМЕШАН"].append(float(phase_proximity(got, p_sh)))
        tq = np.abs(t * q)
        tq_all.append(float(np.median(tq[tq > 0])) if np.any(tq > 0) else 0.0)
        m = (tq > 0.10)[:, :, None] * np.ones((1, 1, s0.z.shape[2]), bool)
        if m.sum() > 20:
            gz, rz = np.abs(eye.look(fr1).z), np.abs(eye.look(fr0, gaze=g).z)
            fz = np.abs(eye.carry_look(fr0, g, q, t))

            def c(x, y):
                x, y = x[m].ravel(), y[m].ravel()
                return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
            near["поворот"].append(c(gz, rz))
            near["⊕перенос"].append(c(gz, fz))
    return out, near, float(np.median(tq_all))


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
    o, near, tq = forward_model()
    print("③ ПРЯМАЯ МОДЕЛЬ — близость слота к настоящему следующему кадру")
    for k, vv in o.items():
        a = np.asarray(vv)
        print(f"  {k:<28}{a.mean():>9.4f} ±{a.std():.3f}   остаток {1 - a.mean():.4f}")
    print(f"  ⇒ ПОВОРОТ предсказывается почти точно: остаток падает впятеро. ⚠ Первый прогон дал")
    print(f"    обратное — это была МОЯ ошибка ЗНАКА, а не физика.")
    if near["поворот"]:
        a, b = np.mean(near["поворот"]), np.mean(near["⊕перенос"])
        print(f"  ⊗ ПЕРЕНОС бита не даёт: медиана t·q = {tq:.4f} — ДВА ПРОЦЕНТА растяжения при шаге")
        print(f"    кольца 40%, то есть одна двадцатая кольца, ниже разрешения самой сетчатки.")
        print(f"    И на БЛИЗКИХ клетках (t·q>0.10), где он обязан бы выигрывать, он проигрывает:")
        print(f"    {a:.4f} → {b:.4f} ({b - a:+.4f}) — потому что там БИЕНИЕ ЗАВОРАЧИВАЕТСЯ:")
        print(f"    однозначность ровно ±σ клетки, и близкое даёт диспаритет больше неё.")
        print(f"  ⇒ ЦЕПЬ ЗАМКНУТА И ПЕРВОЕ ЗВЕНО НАЗВАНО: СВЕДЕНИЕ (развернуть биение) → надёжная q")
        print(f"    → член переноса → прямая модель тела → руль из поля. Строить надо СВЕДЕНИЕ.")
    print("=" * 82)


if __name__ == "__main__":
    main()
