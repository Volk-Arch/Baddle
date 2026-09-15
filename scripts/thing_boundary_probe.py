"""thing_boundary_probe — РЕЖЕТ ЛИ АКТ ГРАНИЦУ ВЕЩИ, ИЛИ ЕЁ РЕЖЕТ КАРТИНКА.

⭐ ВОПРОС, И ОН НИ РАЗУ НЕ БЫЛ МЕРЕН. Прежняя карта тракта утверждала: «границу объекта проводит не
порог, а **СВЕДЕНИЕ**: две фиксации при одном `verge` и близком `gaze` — на одной вещи; смена
вергенции есть граница вещи». Это ЗАМЫСЕЛ, записанный как механизм. Спрашиваем прямо.

⊙ ЗАЧЕМ ЭТО НУЖНО ИМЕННО СЕЙЧАС. Вещь обязана рождаться ЭМЕРДЖЕНТНО, а не собираться из
перечисленных признаков — этаж, который так делал, снесён 08-27. Механизм рождения в доме уже
стои́т и работает этажом выше: `belief_core.accrete_window` держит резонирующее, остальное
распадается, а `_chunk_aged` сжимает пережившее распад ВМЕСТЕ в ОДИН чанк — без всякого теста на
членство («what survived the decay TOGETHER is already the coactive set»). Так рождается МЕСТО:
вид сцены на кадр → окно с `fray` от необычности скачка → чанк. Вещь есть ТО ЖЕ ОКНО ЭТАЖОМ НИЖЕ,
где элементы суть ФИКСАЦИИ. Всё, чего не хватает, — чем мерить `fray`. §10 отвечает «актом».
⇒ прежде чем заводить окно, спрашиваем у мира, ПРАВ ЛИ §10.

⚠⚠ ИСТИНА БЕРЁТСЯ У МИРА, А НЕ ВЫДУМЫВАЕТСЯ (три прогона подряд разбились о выдуманных судей).
Две точки кадра принадлежат ОДНОЙ вещи, если лежат в ОДНОЙ СВЯЗНОЙ ОБЛАСТИ одного семантического
класса записи — то есть мир сам говорит, где кончается вещь.

⚠ СОПЕРНИК ЧЕСТЕН, И ОН ЖЕ — НЫНЕШНИЙ МЕХАНИЗМ: картиночный скачок `1 − cos(вид, вид)`, ровно тем
живёт окно МЕСТА. Если он выигрывает — границу режет картинка, а не акт, и §10 надо переписать.

⚠⚠⚠ И ОДНО ЧТЕНИЕ ЗДЕСЬ ОБЯЗАТЕЛЬНО, ИНАЧЕ ВЕРГЕНЦИЮ СУДИТ СОПЕРНИК, КОТОРЫЙ НЕ МОЖЕТ ВЫИГРАТЬ.
База глаза 63.9 мм, и по арифметике `vision-laws` §8 такая пара есть орган ДОТЯГИВАНИЯ: дальше
полутора десятков метров её сигнал меньше собственной ошибки. Ездовая запись живёт ДАЛЬШЕ — медиана
истинной глубины 31.9 м, медиана диспаритета 1.48 px, — значит спрашивать там «режет ли сведение
границу» значит спрашивать у слепого. Поэтому пары читаются ещё раз, отобранные ИСТИННОЙ глубиной
мира: обе точки ближе `REACH_M`. Отбор назначен АРИФМЕТИКОЙ до прогона, а не по исходу.

⊙ Мера — AUC: насколько величина разделяет пары «разные вещи» от «та же вещь». 0.5 = монетка.
⚠ ДОРОГА И НЕБО суть ОДНА вещь каждая и тянутся через весь кадр, поэтому «та же вещь» честно
включает огромные скачки взгляда. Это свойство мира, а не помеха — но читается и отдельно, потому
что вопрос «где кончается машина» и вопрос «где кончается дорога» суть разные вопросы.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/thing_boundary_probe.py
        TBP_FRAMES=40 — сколько кадров записи взять
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy import ndimage

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")

from adapters.eye import Eye, focal_px                                     # noqa: E402
from process.saccade import saccade                                        # noqa: E402

REC = os.path.join(_ROOT, "media", "carla_full")
N_FIX = 8
FOV = 90.0
REACH_M = 15.0        # предел ЧЕСТНОГО стерео у базы 63.9 мм (`docs/vision-laws.md` §8)


def _nop(*_x):
    """Скан только ходит: узнавание здесь не спрашивается."""
    return None, 0.0, None


def auc(diff, same) -> float:
    """Доля пар, где «разные вещи» получили величину БОЛЬШЕ, чем «та же вещь». Ничьи — половина."""
    d, s = np.asarray(diff, float), np.asarray(same, float)
    if d.size == 0 or s.size == 0:
        return float("nan")
    gt = (d[:, None] > s[None, :]).sum()
    eq = (d[:, None] == s[None, :]).sum()
    return float((gt + 0.5 * eq) / (d.size * s.size))


def instance_map(sem: np.ndarray) -> np.ndarray:
    """МИР ГОВОРИТ, ГДЕ КОНЧАЕТСЯ ВЕЩЬ: связная область одного класса есть одна вещь."""
    out = np.zeros(sem.shape, dtype=np.int32)
    nxt = 0
    for cls in np.unique(sem):
        lab, n = ndimage.label(sem == cls)
        out[lab > 0] = lab[lab > 0] + nxt
        nxt += n
    return out


def main() -> int:
    if not os.path.exists(os.path.join(REC, "semantic.npy")):
        print(f"  [SKIP] нет записи {REC}")
        return 1
    n_frames = int(os.environ.get("TBP_FRAMES", "40"))
    F = np.load(os.path.join(REC, "frames.npy"), mmap_mode="r")
    R = np.load(os.path.join(REC, "frames_right.npy"), mmap_mode="r")
    S = np.load(os.path.join(REC, "semantic.npy"), mmap_mode="r")
    D = np.load(os.path.join(REC, "depths.npy"), mmap_mode="r")
    eye = Eye()
    H, W = F.shape[1], F.shape[2]
    foc = focal_px(FOV, W)
    step = max(1, len(F) // n_frames)

    rows = []   # (та же?, Δверге, Δвзгляд, картинка, крупная?, дальше REACH?, дальность пары)
    verges = []     # ⊙ мера обязана себя предъявлять: сколько сведение вообще ходит
    for i in range(0, min(len(F), step * n_frames), step):
        left = np.asarray(F[i])
        fr = eye.frames(left, np.asarray(R[i]), fov_deg=FOV)
        fx = saccade(left, _nop, n_fixations=N_FIX, frames_obj=fr, fov_deg=FOV)
        inst = instance_map(np.asarray(S[i]))
        dep = np.asarray(D[i], dtype=np.float32)
        big = set(np.argsort(np.bincount(inst.ravel()))[-3:].tolist())   # фон: дорога · небо · здание
        looks = []
        for f in fx:
            a = tuple(f["act"])
            s = eye.fixate(fr, gaze=a, fov_deg=FOV)
            px = int(np.clip(W * 0.5 + foc * np.tan(a[0]), 0, W - 1))
            py = int(np.clip(H * 0.5 - foc * np.tan(a[1]), 0, H - 1))
            verges.append(float(s.verge))
            looks.append((a, float(s.verge), np.abs(np.asarray(s.z)).ravel(), int(inst[py, px]),
                          float(dep[py, px])))
        for p in range(len(looks)):
            for q in range(p + 1, len(looks)):
                (ap, vp, zp, ip, dp), (aq, vq, zq, iq, dq) = looks[p], looks[q]
                if ip == 0 or iq == 0:
                    continue
                np_, nq = np.linalg.norm(zp), np.linalg.norm(zq)
                pic = 1.0 - float(zp @ zq / (np_ * nq)) if np_ > 1e-9 and nq > 1e-9 else 1.0
                rows.append((int(ip == iq), abs(vp - vq), float(np.hypot(ap[0] - aq[0], ap[1] - aq[1])),
                             pic, int(ip in big or iq in big), int(max(dp, dq) > REACH_M),
                             float(max(dp, dq))))
    if not rows:
        print("  [SKIP] ни одной пары")
        return 1
    A = np.array(rows, dtype=float)

    def report(tag, mask):
        m = A[mask]
        same, diff = m[m[:, 0] > 0], m[m[:, 0] < 1]
        if len(same) < 5 or len(diff) < 5:
            print(f"{tag}: пар мало ({len(same)} / {len(diff)})")
            return
        # ⊙ АКТ ЦЕЛИКОМ: две оси приводятся к СВОЕМУ разбросу (безразмерно собственной величиной,
        #   как ландшафт) и складываются — ни одна не назначена главнее.
        gz = m[:, 2] / (np.std(m[:, 2]) + 1e-9)
        vg = m[:, 1] / (np.std(m[:, 1]) + 1e-9)
        both = np.hypot(gz, vg)
        print(f"{tag}   пар: та же вещь {len(same)} · разные {len(diff)}")
        for name, col in (("Δ СВЕДЕНИЯ (verge)", m[:, 1]), ("Δ ВЗГЛЯДА (gaze)", m[:, 2]),
                          ("АКТ ЦЕЛИКОМ (оба)", both),
                          ("соперник: КАРТИНОЧНЫЙ скачок", m[:, 3])):
            print(f"    {name:<30} AUC {auc(col[m[:, 0] < 1], col[m[:, 0] > 0]):.4f}")

    print("=" * 78)
    print(f"ГРАНИЦА ВЕЩИ — РЕЖЕТ ЛИ ЕЁ АКТ ({n_frames} кадров записи, {N_FIX} фиксаций, "
          f"истина = связная область семантики)")
    print("-" * 78)
    _v = np.asarray(verges, dtype=float)
    print(f"сведение ходит: медиана {np.degrees(np.median(_v)):.3f}° · размах "
          f"{np.degrees(_v.max() - _v.min()):.3f}° · ненулевых {100.0 * np.mean(np.abs(_v) > 1e-9):.0f}%")
    print(f"пар в пределах дотягивания ({REACH_M:.0f} м): {int((A[:, 5] < 1).sum())} из {len(A)}")
    print("-" * 78)
    report("ВСЕ ПАРЫ", np.ones(len(A), dtype=bool))
    print()
    report("БЕЗ ТРЁХ КРУПНЕЙШИХ ОБЛАСТЕЙ (дорога · небо · фасад)", A[:, 4] < 1)
    print()
    # ⭐⭐ РАЗБИЕНИЕ ПО ДАЛЬНОСТИ ОТВЕЧАЕТ СРАЗУ НА ДВА ВОПРОСА: несёт ли сведение свой бит — и
    #    там ли, где арифметика §8 ему это позволяет. Одно отсечение сказать этого не может.
    for lo, hi in ((0.0, 15.0), (15.0, 30.0), (30.0, 60.0), (60.0, 1e9)):
        report(f"⭐ ДАЛЬНОСТЬ {lo:.0f}…{hi:.0f} м" if hi < 1e8 else f"⭐ ДАЛЬНОСТЬ дальше {lo:.0f} м",
               (A[:, 6] >= lo) & (A[:, 6] < hi))
        print()
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
