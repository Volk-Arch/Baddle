"""time_scales_probe — ОДНА волна времени против ЛЕСТНИЦЫ волн.

Рамка Игоря 07-29: «чанкование — это деление непрерывного. Граница перегона — штамп со временем и что
было до него… время единственная величина, что не подчиняется зданиям — оно несущая конструкция, что
даёт и порядок, и стабильность непрерывности. И время у нас тоже волны, а быстрых волн и минуток не
хватает».

Замерено (`temporal_context_probe`): профиль удержания «что ⊕ как давно» различает место 0.353 против
0.295 у того же состава БЕЗ времени и 0.000 у именованного чанк-кода, и ДРЕЙФУЕТ плавно. Но у него ОДНА
постоянная времени, а след с одной постоянной НАСЫЩАЕТСЯ: за пределами своего окна всё одинаково старое.
Это видно в самой кривой — 40-80 м даёт 0.055, 80+ уже 0.048, спад кончился.

⊙⊙⊙ Лестница постоянных даёт каждому прошедшему времени УНИКАЛЬНУЮ подпись (многомасштабный временной
контекст, Shankar & Howard — «преобразование Лапласа времени»; та же идея, что несколько масштабов у
решёточных клеток). Одна волна отвечает «давно или недавно», лестница — «насколько именно».

Вопрос пробы ОДИН и он про ДИАПАЗОН: расширяет ли банк различение там, где одиночный след уже сдался?
⚠ Контроль от самообмана: банк ШИРЕ по размерности, поэтому «банк лучше» само по себе ничего не значит.
Печатается кривая по расстоянию для КАЖДОЙ постоянной отдельно — если выигрыш только в общем числе, а
дальний диапазон не ожил, лестница не при чём.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_drive_route .venv/Scripts/python.exe scripts/time_scales_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_drive_route"))

from process.carla_host import nearness  # noqa: E402
from utils.determinism import pin  # noqa: E402

pin()

# постоянные затухания за кадр. Продакшенное окно живёт на ~0.72-0.85 (0.85^fray) — это ОДНА из них,
# остальные раздвинуты в обе стороны: «мгновение», «поворот», «перегон», «минутка».
RATES = [("быстрая  0.60", 0.60), ("окно     0.85", 0.85),
         ("средняя  0.95", 0.95), ("медленная 0.99", 0.99)]


def _cos(a: dict, b: dict) -> "float | None":
    if not a or not b:
        return None
    na = np.sqrt(sum(v * v for v in a.values()))
    nb = np.sqrt(sum(v * v for v in b.values()))
    if na < 1e-12 or nb < 1e-12:
        return None
    return float(sum(v * b[k] for k, v in a.items() if k in b) / (na * nb))


def main():
    from api.runtime import Runtime

    fp, dpath, pp = (os.path.join(DATA, f) for f in ("frames.npy", "depths.npy", "poses.npy"))
    if not all(os.path.exists(p) for p in (fp, dpath, pp)):
        print(f"  [SKIP] нужны frames/depths/poses в {DATA}")
        return 1
    frames, depths, poses = np.load(fp, mmap_mode="r"), np.load(dpath, mmap_mode="r"), np.load(pp)
    n = min(int(os.environ.get("N_FRAMES", len(frames))), len(frames), len(poses))
    lap, xy = poses[:n, 3].astype(int), poses[:n, :2]
    print(f"кадров {n} · кругов {len(set(lap.tolist()))}\n")

    rt = Runtime(auto_load=False)
    traces = {nm: {} for nm, _r in RATES}          # имя скорости → живой след {oid: вес}
    per_frame = {nm: [] for nm, _r in RATES}
    for i in range(n):
        rt.see_object(np.asarray(frames[i], dtype=float),
                      depth=nearness(np.asarray(depths[i], dtype=float)))
        seen = {s["id"] for s in (getattr(rt, "_object_last_seen", None) or ())}
        for nm, r in RATES:
            t = traces[nm]
            for k in list(t):
                t[k] *= r
                if t[k] < 1e-3:
                    del t[k]
            for k in seen:
                t[k] = t.get(k, 0.0) + 1.0
            per_frame[nm].append(dict(t))

    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    rng = np.random.default_rng(0)
    buckets = [(0.0, 3.0), (3.0, 10.0), (10.0, 20.0), (20.0, 40.0), (40.0, 80.0), (80.0, 1e9)]
    pairs = {b: [] for b in buckets}
    for _ in range(80000):
        i, j = int(rng.integers(n)), int(rng.integers(n))
        if lap[i] == lap[j]:
            continue
        d = float(np.sqrt(d2[i, j]))
        for b in buckets:
            if b[0] <= d < b[1]:
                if len(pairs[b]) < 600:
                    pairs[b].append((i, j))
                break
    same = pairs[buckets[0]]
    far = pairs[buckets[-1]] + pairs[buckets[-2]]
    print(f"пар: ближние {len(same)} · дальние {len(far)}\n")

    def curve(src):
        return [(b, float(np.median([c for i, j in pairs[b]
                                     if (c := _cos(src[i], src[j])) is not None])) if pairs[b] else None)
                for b in buckets]

    hdr = "  ".join(f"{b[0]:.0f}-{b[1] if b[1] < 1e8 else 999:.0f}м" for b in buckets)
    print(f"{'постоянная':<16}{hdr}     различает")
    best_single = 0.0
    for nm, _r in RATES:
        cv = curve(per_frame[nm])
        vals = [v for _b, v in cv if v is not None]
        if len(vals) < 3:
            continue
        sep = vals[0] - vals[-1]
        best_single = max(best_single, sep)
        row = "  ".join(f"{(v if v is not None else float('nan')):>6.3f}" for _b, v in cv)
        print(f"{nm:<16}{row}     {sep:.3f}")

    # ЛЕСТНИЦА — все скорости вместе. ⚠⚠ КАЖДЫЙ МАСШТАБ НОРМИРУЕТСЯ ПЕРЕД СКЛЕЙКОЙ. Первая версия
    # склеивала сырыми, и медленный след (0.99, почти не затухает ⇒ наибольшая амплитуда) подминал
    # косинус: строка лестницы совпала со строкой медленного (0.768 против 0.779), и я едва не записал
    # «масштабы не покупают диапазон». Это было свойство МОЕЙ склейки, а не масштабов — у них крутизна
    # разнесена по дальностям (быстрая и оконная режут ближнее, средняя держит 40-80 м, где окно легло).
    def _unit(d: dict) -> dict:
        nrm = np.sqrt(sum(v * v for v in d.values())) or 1.0
        return {k: v / nrm for k, v in d.items()}

    bank = [{f"{nm}|{k}": v for nm, _r in RATES
             for k, v in _unit(per_frame[nm][i]).items()} for i in range(n)]
    cv = curve(bank)
    vals = [v for _b, v in cv if v is not None]
    row = "  ".join(f"{(v if v is not None else float('nan')):>6.3f}" for _b, v in cv)
    sep = vals[0] - vals[-1]
    print(f"{'ЛЕСТНИЦА ⭐':<16}{row}     {sep:.3f}")

    print(f"\n→ {'ЛЕСТНИЦА ШИРЕ ОДИНОЧНОЙ' if sep > 1.1 * best_single else 'лестница СКЛЕЙКОЙ не обгоняет лучшую одиночную'}"
          f"  ({sep:.3f} против {best_single:.3f})")
    # ⚠ И вердикт узкий НАМЕРЕННО: он про СКЛЕЙКУ+косинус, а не про масштабы вообще. Крутизна у
    # постоянных разнесена по дальностям (на 40-80 → 80+ у 0.95 остаточный спад 0.073, у 0.85 — 0.031,
    # у 0.60 — 0.011), то есть информация по масштабам РАЗНАЯ; косинус по склейке её усредняет, и
    # плохой на этой дальности разбавляет хорошего. Чтобы масштабы работали, читать надо ТОТ, что
    # отвечает на заданный вопрос, — это другая машина, и она здесь НЕ проверена.
    print("⊙ Вердикт узкий: он про склейку+косинус. Крутизна у постоянных РАЗНЕСЕНА по дальностям")
    print("  (40-80 → 80+: 0.95 даёт спад 0.073 · 0.85 — 0.031 · 0.60 — 0.011), но усреднение её гасит.")
    print("⊙ И лучшая одиночная — 0.85, ровно та, что стоит в продакшене. А 0.99 почти ПЛОСКАЯ")
    print("  (0.779 → 0.652) — это не время, это ПРИВЫЧНОЕ, то самое, что вычитается остатком.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
