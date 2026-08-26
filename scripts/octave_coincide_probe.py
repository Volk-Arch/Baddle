"""octave_coincide — НЕСУТ ЛИ КОЭФФИЦИЕНТЫ БИТ ГРАНИЦЫ ПОПЕРЁК ОКТАВ.

## ⊙⊙⊙⊙ ПОВОД (Игорь 08-28)

«Ты говоришь про клетки, а надо ли нам их воспроизводить, если мы строим поле… мы ведь говорили о
комплексном поле, а скатились в клетки». Он прав: всё, во что упёрлась сессия — пустой след, перекос
клетки 2.30×, апертура, бар `√2·σ` завышенный в 58.2 раза, — есть свойства ДИСКРЕТИЗАЦИИ, а не мира.

⊙ И комплексное поле у нас УЖЕ ЕСТЬ, в коде: банк Габоров квадратурный по построению
(`phase_visual`: `env·exp(1j·2π·f·x)`, ядра расщеплены на re/im, отклик собирается в `complex128`).
Мы его считаем — и схлопываем в одно вещественное `q` на клетку.

## ⊙ ВОПРОС, КОТОРЫЙ РЕШАЕТ ВСЁ ОСТАЛЬНОЕ

Если поле держать коэффициентами, а не значениями, то **граница есть СОВПАДЕНИЕ крупных
коэффициентов на МНОГИХ октавах разом** (максимумы модуля поперёк масштабов). Бара при этом нет по
построению: отвечает совпадение, а не порог. Тогда следом идут и плоскость (линейный набег фазы), и
глубина (разность фаз двух копий), и заполнение (полосно-ограниченная реконструкция), и иллюзии
(в полосе нет низких частот) — из ОДНОГО представления.

Один вопрос: **несут ли октавы этот бит?** Если да — решётку можно сносить. Если нет — картина
красива и неверна, и лучше узнать это одним прогоном.

## ⊙ ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

  ⓪ САМОПРОВЕРКА. Случайное поле обязано дать AUC ≈ 0.5. Прибор, у которого шум различает шов,
    сломан, и остальным его числам верить нельзя.
  ① ЕСЛИ МОДАЛЬНАЯ КАРТИНА ВЕРНА: **AUC(совпадение) > AUC(любой ОДНОЙ октавы)**. Совпадение по
    масштабам обязано нести больше, чем лучшая октава порознь.
  ② СОПЕРНИК, КОТОРЫЙ ВЫИГРЫВАТЬ НЕ ДОЛЖЕН — **СУММА октав**. Она уже проваливалась в доме:
    «грубые октавы честно размытые, и их энергия на гладком ВЫШЕ — забила штрихи; рисование по
    памяти 88% → 19%» (`phase_visual.edge_energy`). Если сумма бьёт совпадение, то бит несёт
    ЯРКОСТЬ, а не совпадение масштабов.
  ③ ЕСЛИ ВСЕ AUC ≈ 0.5 — банк бита границы не несёт вовсе, и модальная картина для нас неверна.

⚠ МЕРА — AUC, а не лифт: **порога здесь нет и не должно быть**. В этом весь смысл утверждения.

## ⚠ ЧЕГО ЭТОТ ПРИБОР НЕ ВИДИТ

  · **всё меряется В ПИКСЕЛЯХ ИСТОЧНИКА** — и это НАРОЧНО: пере-сэмплирования на глазную сетку тут
    нет вовсе, а именно оттуда пришла вся сегодняшняя боль;
  · глубину, плоскость, заполнение — здесь только ГРАНИЦА, самый дешёвый из вопросов;
  · шов класса дан с точностью до пикселя, а отклик размыт огибающей ⇒ AUC печатается для
    нескольких допусков, а не для одного.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/octave_coincide_probe.py
     RT_SET=carla_wide   N=8   какая запись и сколько кадров
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

SET = os.environ.get("RT_SET", "carla_wide")
N = int(os.environ.get("N", 8))


def _auc(score, pos):
    """AUC «больше значит граница». Ранговая, поэтому масштаб величины не важен."""
    s = np.asarray(score, float).ravel()
    p = np.asarray(pos, bool).ravel()
    good = np.isfinite(s)
    s, p = s[good], p[good]
    a, b = int(p.sum()), int((~p).sum())
    if a < 64 or b < 64:
        return float("nan")
    r = np.empty(len(s), float)
    r[np.argsort(s, kind="mergesort")] = np.arange(1, len(s) + 1)
    return float((r[p].sum() - a * (a + 1) / 2.0) / (a * b))


def _octave_energy(bank, img):
    """ЭНЕРГИЯ КАЖДОЙ ОКТАВЫ ПОРОЗНЬ, в пикселях источника, каждая в СВОЁМ масштабе.
    ⊙ Нормировка на СВОЮ медиану, а не на среднее: у грубой октавы энергия на гладком выше, и
      среднее её же и тащит. Медиана — та же операция, которой дом меряет всё прочее."""
    import torch
    import torch.nn.functional as F
    out = []
    n_or = bank.n_orientations
    for r in bank._bank_octaves_memo(img):
        if r is None:
            out.append(None)
            continue
        e = torch.sqrt(r[:n_or] ** 2 + r[n_or:] ** 2).sum(0)
        if e.shape != img.shape:
            e = F.interpolate(e[None, None].float(), size=img.shape, mode="bilinear",
                              align_corners=False)[0, 0].double()
        a = e.cpu().numpy()
        med = float(np.median(a)) or 1e-9
        out.append(a / med)
    return out


def main() -> int:
    from utils.determinism import pin
    from utils.recording import Recording
    from adapters.phase_visual import set_retina, SPATIAL_FREQS, default_adapter
    from process.retina_ops import _grey
    from scipy.ndimage import binary_dilation

    print(__doc__.split("Run:")[0].rstrip())
    pin()
    rec = Recording(SET)
    sp = os.path.join(rec.dir, "semantic.npy")
    if not os.path.exists(sp):
        print(f"\n  [SKIP] нужна `semantic.npy` в media/{SET} — истина шва класса")
        return 0
    sem_all = np.load(sp, mmap_mode="r")
    set_retina(int(rec.frames.shape[2]))
    bank = default_adapter()
    print(f"\n  запись {SET} · кадров {min(N, rec.n)} · кадр {rec.frames.shape[2]}×{rec.frames.shape[1]}"
          f" · октавы {SPATIAL_FREQS} · ориентаций {bank.n_orientations}")
    print("  ⊙ всё в ПИКСЕЛЯХ источника: пере-сэмплирования на глазную сетку здесь нет вовсе")

    keys = ["совпадение (min по октавам)"] + [f"октава {f} одна" for f in SPATIAL_FREQS] \
        + ["СУММА октав (соперник)", "случайное поле (самопроверка)"]
    acc = {k: {0: [], 2: [], 4: []} for k in keys}
    rng = np.random.default_rng(3)
    for i in range(min(N, rec.n)):
        fr = np.asarray(rec.frames[i], float)
        img = np.asarray(_grey(fr), float)
        img = bank._prep(img)
        if img is None:
            continue
        es = _octave_energy(bank, img)
        live = [e for e in es if e is not None]
        if len(live) < 2:
            continue
        sm = np.asarray(sem_all[i], float)
        if sm.shape != np.shape(live[0]):
            yi = np.linspace(0, sm.shape[0] - 1, np.shape(live[0])[0]).astype(int)
            xi = np.linspace(0, sm.shape[1] - 1, np.shape(live[0])[1]).astype(int)
            sm = sm[np.ix_(yi, xi)]
        seam = np.zeros(sm.shape, bool)
        seam[1:, :] |= np.abs(sm[1:, :] - sm[:-1, :]) >= 0.5
        seam[:-1, :] |= np.abs(sm[1:, :] - sm[:-1, :]) >= 0.5
        seam[:, 1:] |= np.abs(sm[:, 1:] - sm[:, :-1]) >= 0.5
        seam[:, :-1] |= np.abs(sm[:, 1:] - sm[:, :-1]) >= 0.5
        scores = {keys[0]: np.minimum.reduce(live)}
        for f, e in zip(SPATIAL_FREQS, es):
            if e is not None:
                scores[f"октава {f} одна"] = e
        scores[keys[-2]] = np.add.reduce(live)
        scores[keys[-1]] = rng.random(np.shape(live[0]))
        for tol in (0, 2, 4):
            pos = seam if tol == 0 else binary_dilation(seam, iterations=tol)
            for k, v in scores.items():
                acc[k][tol].append(_auc(v, pos))

    print("\n  AUC ПРОТИВ ШВА КЛАССА — 0.5 = не различает, порога нет НИГДЕ")
    print(f"      {'величина':30s}  допуск 0 px   2 px     4 px")
    for k in keys:
        row = [np.nanmean(acc[k][t]) if acc[k][t] else float("nan") for t in (0, 2, 4)]
        print(f"      {k:30s}   {row[0]:8.4f}  {row[1]:7.4f}  {row[2]:7.4f}")

    base = np.nanmean(acc[keys[-1]][2]) if acc[keys[-1]][2] else float("nan")
    coin = np.nanmean(acc[keys[0]][2]) if acc[keys[0]][2] else float("nan")
    singles = [np.nanmean(acc[f"октава {f} одна"][2]) for f in SPATIAL_FREQS
               if acc.get(f"октава {f} одна", {}).get(2)]
    summ = np.nanmean(acc[keys[-2]][2]) if acc[keys[-2]][2] else float("nan")
    print("\n  ⓪ САМОПРОВЕРКА")
    ok0 = abs(base - 0.5) < 0.02
    print(f"      {'[ОК]' if ok0 else '[СЛОМАН]'} случайное поле {base:.4f} — обязано быть ≈ 0.5")
    print("\n  ГЕЙТ (пре-регистрирован)")
    best = max(singles) if singles else float("nan")
    print(f"   {'[ДА]' if coin > best else '[НЕТ]'} совпадение {coin:.4f} против лучшей одиночной"
          f" октавы {best:.4f}")
    print(f"   {'[ДА]' if coin > summ else '[НЕТ]'} совпадение {coin:.4f} против СУММЫ октав"
          f" {summ:.4f} — соперник, который выигрывать не должен")
    print(f"   {'[ДА]' if coin > 0.55 else '[НЕТ]'} совпадение {coin:.4f} вообще несёт бит (> 0.55)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
