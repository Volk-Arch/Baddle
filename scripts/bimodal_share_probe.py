"""bimodal_share_probe — СКОЛЬКО КЛЕТОК ДЕРЖАТ В СЛЕДЕ ДВЕ ПОВЕРХНОСТИ, И ЭТО ЧИСЛО РАЗНОЕ ПО ОКТАВАМ.

⊗⊗⊗⊗ ПОЧЕМУ СПРАШИВАЕТСЯ. В доме живут ДВА числа про одно, и они расходятся в 6-10 раз:
· **V3**: «ошибка у границы 1.08 против 0.19 вдали, и живёт это в **2-4%** клеток»
· **закон 08-21**: «перемешивание идёт ВНУТРИ ОГИБАЮЩЕЙ, **25%** сетчатки держит в следе две поверхности»
От того, какое верно, зависит ФОРМА архитектуры, а не её отделка. Если бимодальность транзиентна
(2%), то «приор есть скаляр, а на обрыве ненадолго пара» — дёшево и почти даром. Если она общий
случай (25%), такая конструкция ложна, и δ придётся нести иначе.

⊙⊙ И ПЕРВОЕ, ЧТО ВИДНО: ОДНОГО ЧИСЛА ЗДЕСЬ НЕ СУЩЕСТВУЕТ. Банк ПОСТОЯННОЙ ДОБРОТНОСТИ — одно ядро
(21 px, σ 2.0) на входе, уменьшенном в `k = f_max/f` раз, — значит след В ПИКСЕЛЯХ ИСТОЧНИКА у
грубой октавы впятеро шире, чем у тонкой:

    октава 0.25   k 1     след 4σ ≈  8 px    полуволна  2 px
    октава 0.10   k 2.5   след    ≈ 20 px    полуволна  5 px
    октава 0.05   k 5     след    ≈ 40 px    полуволна 10 px

⇒ доля бимодальных обязана считаться ПО ОКТАВАМ, и спор двух чисел, возможно, есть спор двух
масштабов, а не двух замеров.

## Как считается

Клетка бимодальна, если её след СОДЕРЖИТ СКАЧОК ДАЛЬНОСТИ. Скачок ищется по ИСТИНЕ МИРА между
соседними пикселями и меряется В ЕДИНИЦЕ КАНАЛА — в пикселях диспаритета (`d = f·B/z`), а не в
метрах: канал живёт в диспаритете, и «две поверхности» для него значит «две диспаратности дальше,
чем его собственный шум».
⊙ Наклонная поверхность даёт большой размах и при этом ОДНУ моду; поэтому ищется именно СКАЧОК между
соседями, а не размах по окну.
⊙ След берётся дилатацией скачка на радиус `2σ_src` (95% энергии огибающей).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/bimodal_share_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, r"C:\git\Baddle")

import numpy as np  # noqa: E402
from scipy.ndimage import maximum_filter  # noqa: E402

SET = os.environ.get("RT_SET", "carla_drive_route")
PER_LAP = int(os.environ.get("PER_LAP", 40))
Z_LO, Z_HI = 3.0, 40.0
GABOR_SIGMA = float(os.environ.get("BADDLE_GABOR_SIGMA", 2.0))


def main() -> int:
    from utils.recording import Recording, POSE_COLS
    from process.video import PHASE_NOISE_RAD
    from process.carla_host import focal_w_frac, CARLA_BASELINE_M
    from adapters.phase_visual import SPATIAL_FREQS

    rec = Recording(SET)
    P = rec.poses[:rec.n]
    lap_i = POSE_COLS.index("lap")
    law = rec.law_at(0)
    H, W = int(rec.frames.shape[1]), int(rec.frames.shape[2])
    f_px = focal_w_frac(float(law["fov_deg"])) * W
    B = float(law.get("baseline", CARLA_BASELINE_M))
    sigma_px = PHASE_NOISE_RAD * f_px

    ref = max(SPATIAL_FREQS)
    oct_k = {fq: ref / fq for fq in SPATIAL_FREQS}
    # ⊙ Радиус следа в пикселях ИСТОЧНИКА: огибающая σ 2.0 живёт в УМЕНЬШЕННОМ входе, значит в
    # источнике она в `k` раз шире; 2σ охватывает 95% энергии.
    foot_r = {fq: max(1, int(round(2.0 * GABOR_SIGMA * k))) for fq, k in oct_k.items()}

    print(f"\n  {SET} · кадр {W}×{H} · f {f_px:.0f} px · база {B} м · σ канала {sigma_px:.3f} px диспаритета")
    print("  октава    k    след 2σ    полуволна")
    for fq in sorted(SPATIAL_FREQS):
        print(f"   {fq:.2f}   {oct_k[fq]:>4.1f}   {2*foot_r[fq]:>5} px   {0.5/fq:>6.1f} px")

    laps = P[:, lap_i].astype(int)
    order: list[int] = []
    for lp in sorted(set(laps.tolist())):
        order.extend(np.flatnonzero(laps == lp)[:PER_LAP].tolist())

    # ⊙ Два бара НА ОДНОЙ шкале — собственный шум канала и половина тонкой полуволны. Первый
    # отвечает «различимы ли моды вообще», второй — «мешают ли они мерить».
    BARS = {"> σ (различимы)": 1.0, "> 3σ": 3.0, "> 1.0 px": 1.0 / max(sigma_px, 1e-9)}
    hit = {fq: {b: 0 for b in BARS} for fq in SPATIAL_FREQS}
    n_px = 0
    jump_px = {b: 0 for b in BARS}

    for i in order:
        z = np.asarray(rec.metres(i), float)
        good = np.isfinite(z) & (z > Z_LO) & (z < Z_HI)
        d = np.where(good, f_px * B / np.maximum(z, 1e-6), np.nan)
        # СКАЧОК между соседями, в пикселях диспаритета
        jx = np.abs(np.diff(d, axis=1)); jy = np.abs(np.diff(d, axis=0))
        jump = np.zeros_like(d)
        jump[:, :-1] = np.fmax(jump[:, :-1], np.nan_to_num(jx))
        jump[:, 1:] = np.fmax(jump[:, 1:], np.nan_to_num(jx))
        jump[:-1, :] = np.fmax(jump[:-1, :], np.nan_to_num(jy))
        jump[1:, :] = np.fmax(jump[1:, :], np.nan_to_num(jy))
        n_px += int(good.sum())
        for bname, k_sig in BARS.items():
            seed = (jump > k_sig * sigma_px) & good
            jump_px[bname] += int(seed.sum())
            for fq in SPATIAL_FREQS:
                r = foot_r[fq]
                grown = maximum_filter(seed.astype(np.uint8), size=2 * r + 1) > 0
                hit[fq][bname] += int((grown & good).sum())

    if not n_px:
        print("  ⊘ кадров не набралось"); return 1
    print(f"\n  клеток с истиной {n_px} ({len(order)} кадров)")
    print(f"\n  {'бар на скачок':<20}{'сам скачок':>12}" + "".join(f"{'окт '+f'{fq:.2f}':>12}" for fq in sorted(SPATIAL_FREQS)))
    for bname in BARS:
        row = f"  {bname:<20}{jump_px[bname]/n_px:>11.1%}"
        for fq in sorted(SPATIAL_FREQS):
            row += f"{hit[fq][bname]/n_px:>11.1%}"
        print(row)
    print("\n  ⊙ «сам скачок» — доля пикселей НА границе; остальные столбцы — доля клеток, чей СЛЕД")
    print("    её содержит, то есть держит в одном отклике две поверхности.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
