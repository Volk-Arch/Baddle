"""psi_view — ПОСМОТРЕТЬ НА Ψ ГЛАЗАМИ: один кадр, двенадцать вопросов, одна картинка.

⊙ ЗАЧЕМ. Правило ядра: **вопрос к полю возвращает КАРТУ; скаляр — это уже чьё-то решение.** Значит
всякий вопрос ОБЯЗАН рисоваться, и эта проба есть ГЕЙТ этого правила, а не витрина: что не
нарисовалось — не вопрос.
⊙ ПОЧЕМУ «В МОМЕНТЕ», А НЕ С ПЕРВОГО КАДРА. Ход рождается сравнением ДВУХ мигов, перенос — проездом,
популяция следа — накоплением; поэтому прогоняется несколько кадров, а рисуется последний.

⚠ КАРТЫ РИСУЮТСЯ НА СЕТКЕ САМОГО ГЛАЗА, а не в кадре: густой центр, редкая окраина. Оттого фовея
занимает середину картинки непропорционально — это и есть то, что субстрат видит, а не искажение.
⚠ «Нет ответа» рисуется ТЁМНО-СЕРЫМ и означает ровно «нет», а не ноль. У дальности и у вида это
РАЗНЫЕ молчания, и панели `ЧЕМ ОТВЕЧЕНА` их и разводят.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/psi_view_probe.py
     PV_N=… кадров (умолчание 8) · PV_OUT=… путь к png · PV_TURN=… градусов поворота глаза за кадр
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

N = int(os.environ.get("PV_N", 8))
TURN = float(os.environ.get("PV_TURN", 4.0))
OUT = os.environ.get("PV_OUT", os.path.join(_ROOT, "media", "psi_view.png"))

_NODATA = (38, 40, 50)          # «нет ответа» — не ноль, а отсутствие
#: КОДЫ РИСУЮТСЯ ЦВЕТОМ, А НЕ ЯРКОСТЬЮ: у номера нет порядка, и градиент по нему лгал бы.
_SRC_Q = {0: (38, 40, 50), 1: (86, 200, 240), 2: (120, 220, 130),
          3: (240, 190, 90), 4: (215, 110, 200)}
_SRC_V = {0: (38, 40, 50), 1: (240, 240, 245), 2: (150, 130, 210)}


def _turbo(t):
    """Непрерывная величина → цвет. Своя таблица, чтобы не зависеть от cv2/matplotlib."""
    t = np.clip(np.nan_to_num(t, nan=0.0), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def _paint(a, kind="scalar", lo=None, hi=None):
    """Карта → RGB. Шкала берётся по ПРОЖИТЫМ значениям (5-95 процентиль), а не по объявленной."""
    a = np.asarray(a)
    if kind == "code":
        pal = _SRC_Q if a.max(initial=0) > 2 or lo == "q" else _SRC_V
        out = np.zeros(a.shape + (3,), np.uint8)
        for k, c in pal.items():
            out[a == k] = c
        return out
    if kind == "bool":
        out = np.zeros(a.shape + (3,), np.uint8)
        out[...] = _NODATA
        out[np.asarray(a, bool)] = (250, 210, 90)
        return out
    f = np.asarray(a, float)
    fin = np.isfinite(f)
    if not fin.any():
        return np.full(f.shape + (3,), _NODATA, np.uint8)
    _lo = np.nanpercentile(f[fin], 5) if lo is None else lo
    _hi = np.nanpercentile(f[fin], 95) if hi is None else hi
    out = _turbo((f - _lo) / max(_hi - _lo, 1e-9))
    out[~fin] = _NODATA
    return out


def _rgb(v):
    """Вид на углах → картинка. Вне охвата — «нет», а не чёрное."""
    a = np.asarray(v, float)
    fin = np.isfinite(a).all(axis=-1)
    m = a[fin] if fin.any() else np.zeros((1, 3))
    lo, hi = float(np.percentile(m, 2)), float(np.percentile(m, 98))
    out = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    out = (np.nan_to_num(out) * 255).astype(np.uint8)
    out[~fin] = _NODATA
    return out


def main() -> int:
    print(__doc__.split("Run:")[0].rstrip())
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("  [SKIP] нужен PIL, чтобы собрать мозаику")
        return 1
    from adapters.phase_visual import set_optics, set_retina
    from process.metadrive_world import MetaDriveWorld
    from process.vision_core import Act, Optics, Psi, evidence

    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    psi, prev, sharp = Psi(), (0.0, 0.0), None
    for i in range(N):
        w.step(0.06, steer=0.0, throttle=0.35)
        sharp, right = w.render(), w.render_right()
        wide = w.render_wide()[0] if w.wide_deg > 0.0 else None
        law = w.depth_law()
        # ⊙окно ЗАМЕРА `PV_EYE_H=…` — объявить высоту глаза в N раз иной. Зажим ради ОДНОГО вопроса:
        #   наклон земли против тангенса есть `1/h` в единицах высоты глаза, значит он обязан
        #   ЧУВСТВОВАТЬ расхождение объявленной высоты с истинной ровно как `1/N`. Если наклон
        #   уходит пропорционально — промах в 33.2 σ есть СИСТЕМАТИКА высоты; если нет — она
        #   в другом месте, и высоту можно исключить.
        _eh = float(os.environ.get("PV_EYE_H", 1.0))
        if _eh != 1.0:
            law = dict(law, eye_h=law["eye_h"] * _eh)
        set_retina(np.shape(sharp)[1])
        set_optics(fov_deg=law["fov_deg"], eye_h=law["eye_h"],
                   baseline=law.get("baseline"), horizon_frac=law["horizon_frac"])
        pose = (0.0, np.radians(-TURN * i))       # глаз ХОДИТ: пусть видно, как едет сетка
        act = Act(sharp=Optics.of(law, np.shape(sharp)[:2]),
                  wide=(None if wide is None else Optics.of(w.wide_law(), np.shape(wide)[:2])),
                  pose=pose, d_pose=(0.0, pose[1] - prev[1]),
                  travel=float(w.speed) * 0.06 / max(float(law["eye_h"]), 1e-6))
        prev = pose
        psi.advect(act)
        psi.settle(*evidence(psi, sharp, right, wide, act))

    _, _, fit, _ = psi.surfaces()
    panels = [
        (" 1  оригинал — острый глаз", _rgb(np.asarray(sharp, float))),
        (" 2  ВИД на углах глаза", _rgb(psi.view)),
        # ⊗ ТРИ ПАНЕЛИ ОДНОЙ ВЕЩИ СВЕДЕНЫ В ОДНУ. «Чем отвечен вид» (код источника) и «разрешение
        #   клетки» рангово ТОЖДЕСТВЕННЫ — ρ 0.9999 по переписи 08-30, и это видно глазом: один и
        #   тот же силуэт острого квадрата в широкой рамке. Остаётся та, что несёт ВЕЛИЧИНУ:
        #   6.7′ у острой пары против 50.11′ у периферии — код из неё читается, а из кода величина нет.
        (" 3  РАЗРЕШЕНИЕ клетки, угл.мин (= чем отвечен вид)",
         _paint(np.degrees(psi.res_view) * 60.0)),
        (" 4  q — обратная дальность", _paint(psi.q)),
        # ⊙ ДАЛЬНОСТЬ ДЕЛИТ САМ ЧИТАТЕЛЬ: в поле её имени больше нет — оно было переименованием `q`.
        (" 5  z — дальность", _paint(np.where(np.asarray(psi.q, float) > 0.0,
                                              1.0 / np.asarray(psi.q, float), np.nan),
                                     hi=40.0, lo=0.0)),
        (" 6  σ полная", _paint(psi.sigma)),
        (" 7  σ ИЗМЕРЕНИЯ", _paint(psi.sigma_m)),
        (" 8  ЧЕМ ОТВЕЧЕНА ДАЛЬНОСТЬ", _paint(psi.src_q, "code", lo="q")),
        # ⊙ ВЕРДИКТ «ПОЛ» СНЕСЁН, РИСУЕТСЯ ВЕЛИЧИНА: высота глаза над поверхностью направления.
        #   Своя высота ⇒ та же поверхность · меньше ⇒ ступень · больше ⇒ провал · ∞ ⇒ стена.
        ("10  ВЫСОТА ГЛАЗА над поверхностью", _paint(psi.eye_over, hi=3.0, lo=0.0)),
        # ⊙ ТРИ ЧТЕНИЯ ГРАДУИРОВАНЫ, И РИСУЮТСЯ ОНИ ШКАЛОЙ, А НЕ ДВУМЯ ЦВЕТАМИ. Бар ушёл к
        #   потребителю, и на карте теперь видно то, чего маска не показывала: НАСКОЛЬКО.
        ("11  sky — невязка против НУЛЯ, σ", _paint(psi.sky, hi=3.0, lo=0.0)),
        ("12  brk — расход соседей, σ", _paint(psi.brk, hi=3.0, lo=0.0)),
        ("12b edge — громкость разрыва вида", _paint(psi.edge)),
        ("14  КУСКИ поверхности — предсказание", _paint(psi.q_model)),
        ("15  σ куска (невязка предсказания)", _paint(psi.q_model_sigma)),
        ("13  flow — ход", _paint(psi.flow) if psi.flow is not None
         else np.full(psi.q.shape + (3,), _NODATA, np.uint8)),
    ]
    h, wd = psi.q.shape
    sc = max(1, int(round(340.0 / max(wd, 1))))
    ph, pw, pad, cap = h * sc, wd * sc, 8, 24
    cols = 4
    rows = (len(panels) + cols - 1) // cols
    W = cols * (pw + pad) + pad
    H = rows * (ph + cap + pad) + pad + 26
    img = Image.new("RGB", (W, H), (16, 18, 26))
    dr = ImageDraw.Draw(img)
    # ⚠ Шрифт по умолчанию у PIL БЕЗ КИРИЛЛИЦЫ — подписи выходили квадратиками, то есть прибор
    #   печатал нечитаемое и молчал об этом. Берётся системный TTF; нет ни одного — говорим вслух.
    from PIL import ImageFont
    _fnt = _cap = None
    for _p in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(_p):
            _fnt, _cap = ImageFont.truetype(_p, 15), ImageFont.truetype(_p, 13)
            break
    if _fnt is None:
        print("  ⚠ кириллического шрифта не нашлось — подписи будут нечитаемы")
    for k, (name, m) in enumerate(panels):
        a = np.asarray(m, np.uint8)
        if a.shape[:2] != (h, wd):
            a = np.asarray(Image.fromarray(a).resize((wd, h), Image.BILINEAR))
        a = np.kron(a, np.ones((sc, sc, 1), np.uint8))
        x = pad + (k % cols) * (pw + pad)
        y = pad + (k // cols) * (ph + cap + pad)
        img.paste(Image.fromarray(a), (x, y))
        dr.text((x + 2, y + ph + 3), name, fill=(198, 204, 218), font=_fnt)
    foot = (f"Ψ {h}x{wd} · охват {np.degrees(psi.th_x[-1] - psi.th_x[0]):.0f}° · "
            f"поза глаза {np.degrees(psi.act.pose[1]):+.1f}° · кадров {N} · "
            # ⚠ ЧИСЛО БЕЗ СВОЕЙ ОШИБКИ НЕ ЧИТАЕТСЯ. Наклон печатался один, и «0.981 при законе
            #   1.000» звучало как «почти сошлось» — а во сколько СВОИХ ошибок это отклонение,
            #   не знал никто. Оно и решает, выполняется закон или нет: 08-30 попытка выбирать
            #   пол по «наклон 1 ВНУТРИ своей ошибки» нашла НОЛЬ кусков.
            f"земля наклон {'—' if fit is None else f'{fit[1]:.3f}'} (обязан 1.000"
            f"{'' if fit is None or not np.isfinite(fit[2]) or fit[2] <= 0 else f', отклонение {abs(fit[1]-1.0)/fit[2]:.1f} своих ошибок'})   ·   "
            f"дальность: стерео {np.mean(psi.src_q == 1):.0%} плоскость {np.mean(psi.src_q == 2):.0%} "
            f"перенос {np.mean(psi.src_q == 4):.0%} нет {np.mean(psi.src_q == 0):.0%}   ·   "
            f"вид: острая {np.mean(psi.src_view == 1):.0%} периферия {np.mean(psi.src_view == 2):.0%}")
    dr.text((pad, H - 19), foot, fill=(150, 158, 176), font=_cap)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    img.save(OUT)
    print(f"\n{foot}\n\nзаписано: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
