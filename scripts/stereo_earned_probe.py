"""stereo_earned_probe — ЗАРАБОТАННАЯ глубина против ИСТИННОЙ: где стерео работает, а где слепо.

Вся зрительная дуга 07-29 измерена на ДАРОВОЙ глубине: и CARLA (`self.eyes = False` — «no stereo lane
from CARLA yet»), и песочница по умолчанию отдают геометрию мира бесплатно. У физической стереопары
глубина ЗАРАБАТЫВАЕТСЯ органом (`_earned_disparity`: фаза ⊕ плоскость), и это ДРУГОЙ ОРГАН: он ошибается там, где ground
truth точен, и его ошибка зависит от ДАЛЬНОСТИ. Пока это не измерено, все объектные числа относятся к
сенсору, которого у субстрата не будет.

⊙ Захват с парой (`CAP_STEREO=1`) даёт то, чего у настоящей камеры не будет никогда — ЭТАЛОН кадр в
кадр: заработанную глубину можно сверить с истинной на тех же пикселях.

⚠⚠ ПРЕ-РЕГИСТРАЦИЯ ИЗ АРИФМЕТИКИ, до прогона. Диспаритет `d = f·b/Z`, где `f = W/(2·tan(FOV/2))`.
При W=256, FOV=90° → f = 128 px; при базе 0.12 м произведение `f·b = 15.4 м·px`, значит:
  · 1 px диспаритета ↔ 15.4 м — ДАЛЬШЕ этого стерео не различает вообще ничего;
  · 24 px (весь поиск `max_disp`) ↔ 0.64 м — ближе этого поиск обрезан.
⇒ Вопрос пробы НЕ «работает ли стерео», а **на каком удалении оно работает**, и ответ должен выйти
диапазоном. Такая пара — орган ДОТЯГИВАНИЯ (0.6–15 м), а не дороги; если замер это подтвердит, то
объектный этаж на реальной камере видит только близкое, а карта не задета (она глубины не касается).

Что печатается:
  ① СОГЛАСИЕ по корзинам истинной дальности — медиана |заработанный − предсказанный| в пикселях
     и доля пикселей в пределах 1 px. Соперник не выдуман: предсказанный диспаритет считается ИЗ
     истинной глубины той же формулой, что и вся арифметика выше.
  ② ПЛОТНОСТЬ — какая доля кадра вообще несёт диспаритет выше пола (ниже пола стерео молчит).
  ③ ОБЪЕКТНЫЙ ЭТАЖ НА ОБОИХ КАНАЛАХ — масок на кадр · пустых кадров · крупнейшая маска, на
     ЗАРАБОТАННОЙ глубине против ИСТИННОЙ. Это и есть вопрос «выстоит ли вход на реальном сенсоре».

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_stereo .venv/Scripts/python.exe scripts/stereo_earned_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_stereo"))
BASELINE = float(os.environ.get("CAP_BASELINE", 0.12))

from utils.determinism import pin  # noqa: E402

pin()


def main():
    # ⊗ `_depth_segments` снесён 08-16; здесь он звался ради ПОБОЧНОГО — счёта масок, —
    # поэтому проба переводится на живой орган, а не сносится вместе с вопросом.
    # ⊗ ПРОБА БЫЛА МЕРТВА С 08-18: орган триангуляции переехал внутрь `video`, а импорт остался
    # ненаписанным — `NameError` на первом же кадре. Прибор, который не может ответить на свой
    # вопрос, молчит так же, как отсутствующий, и вопрос «что покупает разрешение» из-за этого
    # висел без ответа. Восстановлен 08-19 вместе с пере-съёмкой пары.
    from process.video import _earned_disparity, _segment_objects as _seg_live
    from process.carla_host import nearness
    from adapters.phase_visual import px, set_retina, focal_px, fov_deg

    fl = os.path.join(DATA, "frames.npy")
    fr = os.path.join(DATA, "frames_right.npy")
    fd = os.path.join(DATA, "depths.npy")
    if not all(os.path.exists(p) for p in (fl, fr, fd)):
        print(f"  [SKIP] нужны frames/frames_right/depths в {DATA}")
        print("  снять: CAP_SET=carla_stereo CAP_STEREO=1 CAP_LAPS=1 .venv-carla10/Scripts/python.exe"
              " scripts/carla_drive_route_capture.py")
        return 1
    L, R, D = (np.load(p, mmap_mode="r") for p in (fl, fr, fd))
    n = min(int(os.environ.get("N_FRAMES", 200)), len(L), len(R), len(D))
    H, W = L.shape[1], L.shape[2]
    # ⚠⚠ ОБЪЯВИТЬ ШИРИНУ ИСТОЧНИКА, иначе поиск диспаритета останется калиброванным под 256 и
    # ОБРЕЖЕТ ближний диапазон на плотной сетчатке (при 1024 всё ближе 2.56 м вместо 0.64 м).
    # Первая версия этой пробы грузила массивы напрямую и не объявляла ничего — та же ошибка, от
    # которой каскад и защищает продакшен, поймала пробу.
    set_retina(W)
    # ⊙ Фокус НЕ пересчитывается здесь: угол — объявленная геометрия источника, и `focal_px()`
    # выводит его из неё же (была четвёртая копия «FOV = 90.0», теперь одна на всех).
    f_px = focal_px()
    fb = f_px * BASELINE
    maxd = px(24)
    print(f"кадров {n} · {W}×{H} · поле {fov_deg():.0f}° · база {BASELINE:.3f} м · f {f_px:.0f} px"
          f" · f·b {fb:.1f} м·px · поиск {maxd} px")
    print(f"⇒ 1 px ↔ {fb:.1f} м · {maxd} px ↔ {fb / maxd:.2f} м — вне этого стерео слепо ПО ПОСТРОЕНИЮ\n")

    # ── ① согласие заработанного с предсказанным из истинной глубины ────────────────────────────
    # ⚠⚠ ДАЛЬНИЙ ХВОСТ ДРОБИТСЯ, ИНАЧЕ КОРЗИНА ОТВЕЧАЕТ ЗА НЕБО. Корзина «60+» была откалибрована
    # под предел 1024 (61.4 м) и тянулась до бесконечности: её медиана — это НЕБО, где диспаритет
    # 0.3 px при любом разрешении. При 2048 предел уезжает на 122.9 м, и выигрыш лежит РОВНО в
    # 60-120 м — то есть внутри корзины, которая не умела его показать. Тот же класс, что «срез,
    # смешивающий разную физику, отдаёт вердикт большинства».
    BANDS = [(0.6, 2), (2, 5), (5, 10), (10, 15), (15, 25), (25, 60),
             (60, 90), (90, 130), (130, 1e9)]
    agree = {b: [] for b in BANDS}
    dens = []
    for i in range(n):
        l = np.asarray(L[i], dtype=float)
        r = np.asarray(R[i], dtype=float)
        z = np.asarray(D[i], dtype=float)
        earned = _earned_disparity(l, r)
        if earned is None:
            continue
        pred = np.where(z > 1e-6, fb / np.maximum(z, 1e-6), 0.0)      # d = f·b/Z, тот же закон
        dens.append(float((earned > 1.0).mean()))
        err = np.abs(earned - pred)
        for lo, hi in BANDS:
            m = (z >= lo) & (z < hi)
            if m.sum() >= 50:
                agree[(lo, hi)].append((float(np.median(err[m])), float((err[m] < 1.0).mean()),
                                        float(np.median(pred[m]))))
    # ⚠⚠ СУДИТЬ ОТНОСИТЕЛЬНОЙ ОШИБКОЙ, А НЕ АБСОЛЮТНОЙ. Первая версия печатала «доля пикселей в
    # пределах 1 px» и объявила стерео верным НА ВСЕХ дальностях — включая 60+ м, где предсказанный
    # диспаритет 0.2 px, а ошибка 0.19 px. Это согласие НА НУЛЕ: критерий не мог провалиться там, где
    # сам сигнал меньше бара. Годность стерео = ошибка ПРОТИВ ВЕЛИЧИНЫ СИГНАЛА, и тогда предел
    # выходит сам и совпадает с арифметикой (1 px ↔ f·b метров).
    print("① СОГЛАСИЕ С ИСТИННОЙ ГЛУБИНОЙ по корзинам дальности")
    print(f"{'дальность, м':<14}{'предсказ. d, px':>16}{'|ошибка|, px':>14}{'ошибка/сигнал':>15}{'вердикт':>12}")
    ok_bands = []
    for lo, hi in BANDS:
        v = agree[(lo, hi)]
        if len(v) < 10:
            continue
        a = np.asarray(v, dtype=float)
        nm = f"{lo:g}–{hi:g}" if hi < 1e9 else f"{lo:g}+"
        sig, err = float(np.median(a[:, 2])), float(np.median(a[:, 0]))
        rel = err / max(sig, 1e-9)
        verdict = "годно" if rel < 0.15 else ("на грани" if rel < 0.35 else "СЛЕПО")
        print(f"{nm:<14}{sig:>16.1f}{err:>14.2f}{rel:>15.0%}{verdict:>12}")
        if rel < 0.15:
            ok_bands.append(nm)
    print(f"   → {'ЗАРАБОТАННАЯ ГЛУБИНА ГОДНА на ' + ', '.join(ok_bands) + ' м; дальше слепа' if ok_bands else 'годной корзины нет вовсе'}")
    print(f"   ⊙ Предел, предсказанный АРИФМЕТИКОЙ до прогона: диспаритет падает ниже пикселя за"
          f" {fb:.1f} м — там различать нечем по построению, и замер это подтверждает.")
    if dens:
        print(f"\n② ПЛОТНОСТЬ: диспаритет выше 1 px на {np.median(dens):.0%} кадра"
              f" (квартили {np.percentile(dens, 25):.0%}/{np.percentile(dens, 75):.0%})")

    # ── ③ объектный этаж на ЗАРАБОТАННОЙ против ИСТИННОЙ ────────────────────────────────────────
    # ⊙⊙ ОПЕРАТОРОВ ЗАРАБОТАННОЙ ГЛУБИНЫ ТЕПЕРЬ ТРИ, и они отвечают на РАЗНЫЕ вопросы: блок-матчинг ·
    # фаза с вергенцией от плоскости (ДАЛЬНОСТЬ) · ОСТАТОК фаза−плоскость (что стоит НАД дорогой).
    # Мерено 07-30: сшитое поле для границ непригодно, а остаток идёт вровень с блоком ⇒ дальность и
    # фигура-фон читаются с РАЗНЫХ полей, и эта таблица показывает, с каких.
    # ⚠ Совпадение масок считается с масками ТОГО ЖЕ оператора на истине: сверять с фигурой-фоном
    # `ground_domain` нельзя — это другое определение предмета, расходящееся вдвое даже на идеале.
    from process.video import _phase_disparity as _ph
    from adapters.phase_visual import eye_h as _eh, baseline as _bl
    _dy = np.clip(np.arange(H, dtype=float)[:, None] - 0.5 * H, 0.0, None) * np.ones((1, W))
    _dpl = _bl() * _dy / max(_eh(), 1e-6)

    def _verged(i):
        return _ph(np.asarray(L[i], dtype=float), np.asarray(R[i], dtype=float), prior=_dpl)

    def _resid(i):
        v = _verged(i)
        return None if v is None else np.clip(v - _dpl, 0.0, None)

    ref_masks = {}
    print("\n③ ОБЪЕКТНЫЙ ЭТАЖ — выстоит ли вход на РЕАЛЬНОМ сенсоре")
    print(f"{'канал':<26}{'масок/кадр':>12}{'пустых':>9}{'крупнейшая':>13}{'IoU с даровой':>15}")
    for tag, mk in (("истинная (даровая)", lambda i: nearness(np.asarray(D[i], dtype=float))),
                    ("орган глубины", lambda i: _earned_disparity(np.asarray(L[i], dtype=float),
                                                          np.asarray(R[i], dtype=float))),
                    ("фаза с вергенцией", _verged),
                    ("ОСТАТОК фаза−плоскость", _resid)):
        cnt, big, iou = [], [], []
        for i in range(n):
            d = mk(i)
            if d is None:
                continue
            # ⚠ Живой орган требует ЗАКОН источника: `figure` спрашивает ход пола, а он
            # есть геометрия камеры. Запись снята 90°, её и объявляем.
            ms = _seg_live(np.asarray(d, dtype=float), out_hw=(H, W),
                           law={'fov_deg': 90.0, 'horizon_frac': 0.5,
                                'eye_h': 1.5}) or []
            cnt.append(len(ms))
            big.append(max((int(np.asarray(m).sum()) for m in ms), default=0) / float(d.size))
            u = np.zeros((H, W), dtype=bool)
            for m in ms:
                u |= np.asarray(m, dtype=bool)
            if tag.startswith("истинная"):
                ref_masks[i] = u
            elif i in ref_masks:
                t = ref_masks[i]
                iou.append(float((u & t).sum() / max((u | t).sum(), 1)))
        if not cnt:
            continue
        c = np.asarray(cnt, dtype=float)
        print(f"{tag:<26}{np.median(c):>12.0f}{(c == 0).mean():>9.0%}{np.median(big):>13.1%}"
              f"{(f'{np.median(iou):.3f}' if iou else '—'):>15}")
    print("\n⚠ Читать вместе с §10septies ⑦: это ПЕРВЫЙ замер на заработанной глубине, и он про")
    print("   ДИАПАЗОН, а не про «годится/нет». Объектные числа 07-29 относятся к даровому каналу.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
