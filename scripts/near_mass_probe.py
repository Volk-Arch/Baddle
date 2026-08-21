"""near_mass_probe — КАКАЯ МАССА СЧИТАЕТСЯ БЛИЗКОЙ: своя дальность или дальность ПОЛА под ней.

⊗⊗⊗⊗ ПОВОД — второй член того же каскада, что варп (`warp_floor_probe`, 08-13). Чанк 2 свёл `f/dy`
из семи мест в одну `_z_floor` и заменил источник на ИЗМЕРЕНИЕ; уцелели те записи, которые НЕ
выглядят как `f/dy`. Здесь она выглядит как имя переменной:

    z_all = self._z_floor[:, None] * np.ones(...)          ← дальность ПОЛА, для КАЖДОЙ клетки
    near  = self._z_floor < 9.0
    win   = occ & (z_all < 7.5) & (np.abs(x_h) < 1.9)      ← а `x_h` уже ОТ ИЗМЕРЕНИЯ

То есть ОДНА клетка получает глубину от пола, а поперечное смещение от измерения — в одном
предикате. И оба потребителя живые: `squeeze` доходит до ЧУВСТВА (`_feel("pressure")`), `block` —
до обнуления капа в `drive_runner`.

## ЧТО ЭТО ЗНАЧИТ ФИЗИЧЕСКИ

Стена на дальности `Z` заслоняет пол во всех строках, где пол дальше неё, — то есть занимает строки
от своего подножия ВВЕРХ до горизонта. Дальность пола в этих строках растёт от `Z` до
бесконечности. Значит правило «близко = пол этой строки ближе 9 высот» засчитывает у стены лишь
УЗКУЮ ПОЛОСКУ над подножием, а всё остальное её тело объявляет далёким — при том, что стена целиком
стои́т на `Z`.

⊙ И у этого есть выворот наизнанку: клякса на асфальте в БЛИЖНЕЙ строке засчитывается полностью,
потому что пол там и правда близко. ⇒ **чувство давления ведут выдумки на полотне, а торчащее рядом
для него почти невидимо.**

## ПРЕ-РЕГИСТРАЦИЯ (написана ДО прогона)

Сцена синтетическая: пол ⊕ фронтальная стена в центральных столбцах на дальности `Z`. Читаются
ПРОДАКШЕННЫЕ величины `fld.squeeze` и `fld.block` — прибор ничего не воспроизводит.

  ⓪ КАНАРЕЙКА-НОЛЬ: чистый пол без стены ⇒ `squeeze` = 0. Иначе прибор мерит не массу.
  ⓪bis КАНАРЕЙКА-ВНЕ: стена на 20 высотах — заведомо ВНЕ полосы 7.5 ⇒ `squeeze` ≈ 0 в ОБЕИХ
    редакциях. Правка не вправе выдумывать давление там, где близкой массы нет.
  ① Доля тела стены, попадающая в полосу, считается ГЕОМЕТРИЕЙ и печатается рядом: с дальностью
    ПОЛА она мала и ПАДАЕТ с удалением стены (у дальней стены над подножием почти нет строк, чей
    пол ближе 7.5); со своей дальностью она равна единице для любой стены внутри полосы.
  ② ⇒ ожидание от правки: `squeeze` у стены на 8 высотах вырастет В РАЗЫ, у стены на 20 не
    шелохнётся, у чистого пола останется нулём. Иной исход читать как «правка трогает не то».

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/near_mass_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.affordance_field import Z_MAX  # noqa: E402
from process.carla_host import _DEPTH_SCALE as SC  # noqa: E402
from process.carla_host import v_design_h  # noqa: E402
from process.eye_field import EyeField  # noqa: E402
from process.video import _floor_q_rows as _floor_nearness  # noqa: E402

EYE_H = 1.5
H, W = 144, 256
LAW = {"fov_deg": 90.0, "v_design": v_design_h(EYE_H), "eye_h": EYE_H, "horizon_frac": 0.5}
F_PX = 0.5 * W / np.tan(np.radians(LAW["fov_deg"]) * 0.5)
Y_HOR = LAW["horizon_frac"] * H
DT, SPEED_FRAC = 0.18, 0.5
NOISE_PX, CONF = 0.05, 1.0
WALL_COLS = slice(W // 2 - 48, W // 2 + 48)
BAND = 7.5                            # полоса околотелесного, высот глаза — зеркало `eye_field`


def scene(z_wall):
    """(близость, z_измеренная, маска стены). Стена стои́т на полу: заслоняет его там, где он дальше."""
    dy = (np.arange(H, dtype=float) - Y_HOR)[:, None]
    zf = np.where(dy > 1e-6, F_PX / np.maximum(dy, 1e-6), np.inf)
    band = np.zeros((H, W), bool)
    band[:, WALL_COLS] = True
    hit = band & (zf > z_wall) if z_wall is not None else np.zeros((H, W), bool)
    z = np.where(hit, z_wall if z_wall is not None else 1.0, np.repeat(zf, W, axis=1))
    near = np.clip(1.0 - np.clip(z, 0.0, None) / Z_MAX, 0.0, 1.0) * SC
    return near.astype(float), (Z_MAX * (1.0 - np.clip(near, 0.0, SC) / SC)), hit


def counted_share(z_wall):
    """Доля тела стены, чья СТРОКА имеет пол ближе полосы — чистая геометрия, не замер.

    Это и есть то, что видит нынешнее правило. Со своей дальностью доля была бы 1.0 всюду,
    пока сама стена внутри полосы."""
    if z_wall is None:
        return float("nan")
    dy = np.arange(H, dtype=float) - Y_HOR
    ok = dy > 1e-6
    zf = np.where(ok, F_PX / np.maximum(dy, 1e-6), np.inf)
    body = ok & (zf > z_wall)
    if not body.any():
        return 0.0
    return float((body & (zf < BAND)).sum()) / float(body.sum())


def run(z_wall):
    """Два кадра через ПРОДАКШЕН — держимая картина обязана успеть наполниться."""
    fld = EyeField()
    floor = _floor_nearness(H, W, LAW)
    for _ in (0, 1):
        near, z_h, _hit = scene(z_wall)
        fld.build(near, speed_frac=SPEED_FRAC, law=LAW, conf=np.full((H, W), CONF),
                  noise_px=NOISE_PX, floor=floor, z_meas=z_h, ego_dx_px=0.0, dt_s=DT)
    return fld


def main():
    print("=" * 92)
    print("ОКОЛОТЕЛЕСНОЕ — ЧЬЕЙ ДАЛЬНОСТЬЮ СУДИТСЯ БЛИЗОСТЬ МАССЫ")
    print(f"кадр {H}×{W} · f {F_PX:.0f} px · полоса {BAND} высот ({BAND * EYE_H:.1f} м)\n")

    fld = run(None)
    z0 = float(fld.squeeze)
    print(f"⓪ КАНАРЕЙКА-НОЛЬ (чистый пол, массы нет): squeeze {z0:.4f} · block {fld.block}"
          f"   ⇒ {'ЧИСТО' if z0 < 1e-6 else '⚠⚠ ДАВЛЕНИЕ БЕЗ МАССЫ — ① НЕ ЧИТАТЬ'}")
    if z0 >= 1e-6:
        return 1

    print(f"\n① СТЕНА, СТОЯЩАЯ НА ПОЛУ (полоса {BAND} высот = {BAND * EYE_H:.1f} м)\n")
    print(f"{'Z, высот':>10}{'Z, м':>8}{'внутри полосы?':>17}{'засчитано тела':>17}"
          f"{'squeeze':>10}{'block':>12}")
    for z_wall in (20.0, 12.0, 8.0, 6.0, 4.0, 3.0):
        fld = run(z_wall)
        inside = "да" if z_wall < BAND else "НЕТ"
        print(f"{z_wall:>10.0f}{z_wall * EYE_H:>8.1f}{inside:>17}"
              f"{100 * counted_share(z_wall):>16.1f}%{float(fld.squeeze):>10.4f}{fld.block:>12}")
    print("\n  ⇒ «засчитано тела» есть доля стены, чья СТРОКА имеет пол внутри полосы, — то, что")
    print("    видит нынешнее правило. Со своей дальностью она обязана стать 100% для любой стены")
    print("    внутри полосы, и остаться нулём для той, что вне. Судить надо ПАРУ: выросло у")
    print("    ближних И не шелохнулось у дальней ⇒ правка трогает то, что заявлено.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
