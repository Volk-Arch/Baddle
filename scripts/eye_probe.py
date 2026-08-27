"""СУДЬЯ НОВОГО ГЛАЗА — на его собственном этаже и за секунды.

Три вопроса, у каждого соперник, который МОЖЕТ выиграть, и ни одного бара:

  ЛИЧНОСТЬ   несёт ли код «какая это вещь». 33 буквы, два вида каждой (другой шрифт ⊕ сдвиг ⊕
             масштаб). Мера — AUC «свой/чужой» по собственному сходству кода ⊕ доля узнаваний
             через belief_core (посадил вид A, предъявил вид B).
  МЕСТО      то же на живом мире: 24 места маршрута, вид A = кадр i, вид B = кадр i+4.
  БИЕНИЕ     несёт ли `arg(z_L·conj(z_R))` дальность. Истина — carla depths.npy.

Соперники личности: нынешний вход в кору `phase_visual.encode` (24 числа, среднее по кадру) и его
локальная форма `encode_local` (сетка). Варианты самого глаза (несущая · энергия · без вырожденного
центра) сравниваются здесь же — орган уедет с ОДНИМ, выключателя у него не будет.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/eye_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np                                                        # noqa: E402
from PIL import Image, ImageDraw, ImageFont                               # noqa: E402

from adapters.eye import Eye, TWO_PI

KEY_RINGS = 4                      # вариант «только фовея» — соперник внутри самого глаза                           # noqa: E402
from core.belief_core import BeliefCore                                   # noqa: E402

ALPHA = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
FONT_A = "C:/Windows/Fonts/arial.ttf"
FONT_B = "C:/Windows/Fonts/times.ttf"
CARD = 512
FOV = 90.0


# ── карточки ───────────────────────────────────────────────────────────────
def card(ch: str, font_path: str, height: int, dx: float = 0.0, dy: float = 0.0,
         scale: float = 1.0, rot: float = 0.0) -> np.ndarray:
    """Буква на светлой странице ростом `height` px в центре — одна фиксация, на которую сел глаз."""
    im = Image.new("L", (CARD, CARD), 235)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(font_path, max(8, int(round(height * scale))))
    b = d.textbbox((0, 0), ch, font=f)
    d.text((CARD / 2 - (b[0] + b[2]) / 2 + dx, CARD / 2 - (b[1] + b[3]) / 2 + dy), ch, font=f, fill=25)
    if rot:
        im = im.rotate(rot, resample=Image.BILINEAR, fillcolor=235)
    return np.asarray(im, dtype=np.float32)


def key_height(eye: Eye) -> int:
    """Рост буквы, при котором она садится ровно в ключевые кольца — спрошено У САМОЙ СЕТЧАТКИ."""
    _, edge = eye._angles(np.radians(FOV) * 0.5)
    return int(round(2.0 * (CARD * 0.5 / np.tan(np.radians(FOV) * 0.5)) * np.tan(edge[KEY_RINGS])))


# ── меры ───────────────────────────────────────────────────────────────────
def auc(same: np.ndarray, diff: np.ndarray) -> float:
    """Доля пар, где свой похож сильнее чужого (ничьи — половиной). Бара нет."""
    s, d = np.asarray(same, float), np.asarray(diff, float)
    if s.size == 0 or d.size == 0:
        return float("nan")
    gt = (s[:, None] > d[None, :]).sum() + 0.5 * (s[:, None] == d[None, :]).sum()
    return float(gt) / (s.size * d.size)


def _sim_matrix(A: np.ndarray, B: np.ndarray, phase: bool) -> np.ndarray:
    if phase:
        return np.cos(A[:, None, :] - B[None, :, :]).mean(axis=2)
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return An @ Bn.T


def separability(A: np.ndarray, B: np.ndarray, phase: bool) -> float:
    m = _sim_matrix(A, B, phase)
    n = m.shape[0]
    eye_m = np.eye(n, dtype=bool)
    return auc(m[eye_m], m[~eye_m])


def belief_reads(A: np.ndarray, B: np.ndarray, names, phase: bool) -> float:
    """Тот же вопрос, но СПРАШИВАЕТ ПОТРЕБИТЕЛЬ: посадка вида A в belief, узнавание вида B."""
    # Фазовому коду поле даётся ЕГО ширины — узкий код не может занять больше, чем несёт, и
    # его бедность здесь честно читается как ЁМКОСТЬ. Векторный проецируется, как сегодня.
    bc = BeliefCore(n_units=(int(A.shape[1]) if phase else 512), seed=7)
    for i, nm in enumerate(names):
        bc.plant_node(nm, A[i] if phase else bc._project(A[i]))
    hit = 0
    for i, nm in enumerate(names):
        got, _ = bc.recognize(B[i] if phase else bc._project(B[i]))
        hit += int(got == nm)
    return hit / max(1, len(names))


# ── коды ───────────────────────────────────────────────────────────────────
def _energy_phase(z: np.ndarray, rings) -> np.ndarray:
    """Соперник внутри глаза: амплитуда КАК фаза (сложная клетка — к сдвигу глуха)."""
    a = np.abs(z[rings]).ravel()
    m, s = a.mean(), a.std() + 1e-12
    return (np.pi * (1.0 + np.tanh((a - m) / s))) % TWO_PI


CODES = {
    "eye:carrier 0-3": (lambda s: np.angle(s.z[:KEY_RINGS]).ravel() % TWO_PI, True),
    "eye:carrier 1-4": (lambda s: np.angle(s.z[1:KEY_RINGS + 1]).ravel() % TWO_PI, True),
    "eye:energy  0-3": (lambda s: _energy_phase(s.z, slice(0, KEY_RINGS)), True),
    "eye:energy  1-4": (lambda s: _energy_phase(s.z, slice(1, KEY_RINGS + 1)), True),
    "eye:energy  ВСЯ": (lambda s: _energy_phase(s.z, slice(None)), True),
    "eye:carrier ВСЯ": (lambda s: np.angle(s.z).ravel() % TWO_PI, True),
    "eye:|z| вектор 1-4": (lambda s: np.abs(s.z[1:KEY_RINGS + 1]).ravel(), False),
    "eye:|z| вектор ВСЯ": (lambda s: np.abs(s.z).ravel(), False),
}


def collect(eye, views, right=None, fov=FOV):
    out = {k: [] for k in CODES}
    for i, v in enumerate(views):
        s = eye.look(v, None if right is None else right[i], fov_deg=fov)
        for k, (fn, _) in CODES.items():
            out[k].append(fn(s))
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def rivals(views):
    """Нынешний вход в кору — его же и надо побить. `encode` даёт фазы, `encode_local` — комплекс,
    и это ровно тот признак, которым сегодня живёт `vision_concepts` (Re ⊕ Im в вектор)."""
    from adapters.phase_visual import RetinalPhaseAdapter
    ad = RetinalPhaseAdapter()
    glob, loc = [], []
    for v in views:
        a = np.asarray(v)
        img = a if a.ndim == 3 else np.repeat(a.astype(np.uint8)[:, :, None], 3, axis=2)
        g, l = ad.encode_both(img, grid=6)
        glob.append(np.angle(np.asarray(g)) % TWO_PI)
        loc.append(np.concatenate([np.real(l), np.imag(l)]))
    return {"rival:phase_visual.encode": (np.asarray(glob, dtype=float), True),
            "rival:encode_local(6)": (np.asarray(loc, dtype=float), False)}


# ── ЛИЧНОСТЬ: буквы ────────────────────────────────────────────────────────
def letters(eye) -> dict:
    h = key_height(eye)
    rng = np.random.default_rng(3)
    A = [card(c, FONT_A, h) for c in ALPHA]
    rows = {}
    for trial in range(3):
        B = [card(c, FONT_B, h,
                  dx=rng.uniform(-h * 0.06, h * 0.06), dy=rng.uniform(-h * 0.06, h * 0.06),
                  scale=rng.uniform(0.85, 1.18)) for c in ALPHA]
        ca, cb = collect(eye, A), collect(eye, B)
        for k in CODES:
            rows.setdefault(k, []).append((separability(ca[k], cb[k], CODES[k][1]),
                                           belief_reads(ca[k], cb[k], ALPHA, CODES[k][1])))
        ra, rb = rivals(A), rivals(B)
        for k in ra:
            rows.setdefault(k, []).append((separability(ra[k][0], rb[k][0], ra[k][1]),
                                           belief_reads(ra[k][0], rb[k][0], ALPHA, ra[k][1])))
    return {"height_px": h, "rows": rows}


# ── ЛИЧНОСТЬ: место ────────────────────────────────────────────────────────
def places(eye, n=24, gap=4) -> dict:
    F = np.load("media/carla_truth/frames.npy", mmap_mode="r")
    idx = np.linspace(0, len(F) - gap - 1, n).astype(int)
    A = [np.asarray(F[i]) for i in idx]
    B = [np.asarray(F[i + gap]) for i in idx]
    names = [f"p{i}" for i in idx]
    ca, cb = collect(eye, A), collect(eye, B)
    rows = {k: [(separability(ca[k], cb[k], CODES[k][1]),
                 belief_reads(ca[k], cb[k], names, CODES[k][1]))] for k in CODES}
    ra, rb = rivals(A), rivals(B)
    for k in ra:
        rows[k] = [(separability(ra[k][0], rb[k][0], ra[k][1]),
                    belief_reads(ra[k][0], rb[k][0], names, ra[k][1]))]
    return {"rows": rows}


# ── БИЕНИЕ: несёт ли оно дальность ─────────────────────────────────────────
def beat(eye, n=12) -> dict:
    L = np.load("media/carla_truth/frames.npy", mmap_mode="r")
    R = np.load("media/carla_truth/frames_right.npy", mmap_mode="r")
    D = np.load("media/carla_truth/depths.npy", mmap_mode="r")
    from adapters.phase_visual import BASELINE_REF_M
    h, w = D.shape[1], D.shape[2]
    f = (w * 0.5) / np.tan(np.radians(FOV) * 0.5)
    th = np.arange(8) * np.pi / 8
    got, want, rings, cell, frame = [], [], [], [], []
    for t in np.linspace(0, len(L) - 1, n).astype(int):
        s = eye.look(np.asarray(L[t]), np.asarray(R[t]), fov_deg=FOV)
        cx, cy, sigma, _, _ = eye._grid((h, w), FOV, (0.0, 0.0))
        d_true = f * BASELINE_REF_M / np.clip(np.asarray(D[t]), 0.1, 1e6)      # px диспаритета
        for r in range(eye.rings):
            sg = max(2.0, float(sigma[r]))
            k = np.pi / sg                       # своя частота кольца: однозначность ровно ±σ
            grid = np.linspace(-sg, sg, 81)
            for sp in range(eye.spokes):
                if not s.seen[r, sp]:
                    continue
                iy, ix = int(round(cy[r, sp])), int(round(cx[r, sp]))
                if not (0 <= iy < h and 0 <= ix < w):
                    continue
                rr = max(1, int(sg))             # клетка мерит СВОЙ след, а не свой центр
                dt = float(np.median(d_true[max(0, iy - rr):iy + rr + 1,
                                            max(0, ix - rr):ix + rr + 1]))
                if dt > sg:                      # за пределом однозначности кольца — молчит честно
                    continue
                p = s.beat[r, sp]
                # Смещение по горизонтали даёт клетке сдвиг фазы k·d·cosθ — вертикальный край
                # несёт его целиком, горизонтальный не несёт ничего (апертура). Сложение фазоров
                # по ориентациям и есть взвешивание апертурой, без единого выбранного числа.
                score = (np.abs(p)[None, :] * np.cos(np.angle(p)[None, :]
                                                     - k * grid[:, None] * np.cos(th)[None, :])).sum(1)
                got.append(float(grid[int(np.argmax(score))]))
                want.append(dt)
                rings.append(r)
                cell.append(r * eye.spokes + sp)
                frame.append(int(t))
    got, want, rings = np.asarray(got), np.asarray(want), np.asarray(rings)
    cell, frame = np.asarray(cell), np.asarray(frame)
    out = {"n": int(got.size)}
    if got.size > 8:
        out["corr"] = float(np.corrcoef(got, want)[0, 1])
        out["rank"] = float(np.corrcoef(np.argsort(np.argsort(got)),
                                        np.argsort(np.argsort(want)))[0, 1])
        out["median_px_err"] = float(np.median(np.abs(got - want)))
        out["truth_spread_px"] = float(np.std(want))
        # СОПЕРНИК, КОТОРЫЙ МОЖЕТ ВЫИГРАТЬ: «я стою на дороге» — предсказание диспаритета по
        # ОДНОМУ НОМЕРУ КЛЕТКИ, средним по кадрам. Геометрия пола не смотрит вовсе и всё же
        # объясняет большую часть; биение обязано побить именно это, а не ноль.
        # ⚠ соперник не смеет знать ОТВЕТ на своём кадре: его число — среднее по ЧУЖИМ кадрам
        # той же клетки. Иначе «пол» есть оракул, а не предсказание.
        flat = np.array([want[(cell == c) & (frame != t)].mean() if ((cell == c) & (frame != t)).any()
                         else want[cell == c].mean() for c, t in zip(cell, frame)])
        out["rival_floor_corr"] = float(np.corrcoef(flat, want)[0, 1])
        res_g = want - np.polyval(np.polyfit(got, want, 1), got)
        res_f = want - flat
        out["resid_px_beat"] = float(np.median(np.abs(res_g)))
        out["resid_px_floor"] = float(np.median(np.abs(res_f)))
        both = np.stack([got, flat], 1)
        cf = np.linalg.lstsq(np.c_[both, np.ones(len(got))], want, rcond=None)[0]
        out["corr_floor_plus_beat"] = float(np.corrcoef(np.c_[both, np.ones(len(got))] @ cf, want)[0, 1])
        # ⭐ ВОПРОС, В ЕДИНИЦАХ КОТОРОГО ЖИВЁТ ПОТРЕБИТЕЛЬ: пол объясняет дорогу и небо сам, и
        # биение нужно РОВНО ТАМ, ГДЕ ПОЛ НЕВЕРЕН. Значит судить надо ОСТАТОК против ОСТАТКА.
        out["resid_vs_resid_corr"] = float(np.corrcoef(got - flat, want - flat)[0, 1])
        out["resid_spread_px"] = float(np.std(want - flat))
        per = {}
        for r in range(eye.rings):
            m = rings == r
            if m.sum() > 8:
                per[r] = (int(m.sum()), round(float(np.corrcoef(got[m], want[m])[0, 1]), 3))
        out["per_ring"] = per
    return out


# ── ФОВЕАЦИЯ: взглядом или кропом ──────────────────────────────────────────
def foveation(eye) -> dict:
    """Лог-полярной сетчатке кроп НЕ НУЖЕН: она смотрит ТУДА своим взглядом. Вопрос — что лучше
    держит личность вещи, когда вещь не в центре. Учим по центрированным, спрашиваем смещённые."""
    h = key_height(eye)
    rng = np.random.default_rng(5)
    f = (CARD * 0.5) / np.tan(np.radians(FOV) * 0.5)

    def rgb(a):
        return np.repeat(a[:, :, None], 3, axis=2).astype(np.uint8)
    A = np.asarray([eye.look(rgb(card(c, FONT_A, h))).env for c in ALPHA])
    out = {}
    for frac in (0.03, 0.20, 0.40):
        crops, gazes = [], []
        for c in ALPHA:
            dx, dy = rng.uniform(-CARD * frac, CARD * frac), rng.uniform(-CARD * frac, CARD * frac)
            im = card(c, FONT_B, h, dx=dx, dy=dy, scale=rng.uniform(.85, 1.18))
            cxp, cyp, r = int(CARD / 2 + dx), int(CARD / 2 + dy), CARD // 4
            crops.append(eye.look(rgb(im[max(0, cyp - r):cyp + r, max(0, cxp - r):cxp + r])).env)
            gazes.append(eye.look(rgb(im), gaze=(np.arctan2(dx, f), np.arctan2(-dy, f))).env)
        out[frac] = {"кроп": belief_reads(A, np.asarray(crops), ALPHA, False),
                     "взгляд": belief_reads(A, np.asarray(gazes), ALPHA, False)}
    return out


# ── РАЗДЕЛИТЕЛЬ: зарабатывает ли дентат своё место при этом глазе ──────────
def separator(eye) -> dict:
    """Третье преобразование тракта — делительная нормировка — УЖЕ декоррелирует код. Спрашиваем,
    остаётся ли работа второму разделителю (`core/dentate` внутри `vision_concepts`)."""
    from core.vision_concepts import VisionConcepts
    h = key_height(eye)
    rng = np.random.default_rng(11)

    def rgb(a):
        return np.repeat(a[:, :, None], 3, axis=2).astype(np.uint8)
    A = [eye.look(rgb(card(c, FONT_A, h))).env for c in ALPHA]
    B = [eye.look(rgb(card(c, FONT_B, h, dx=rng.uniform(-h * .06, h * .06),
                          dy=rng.uniform(-h * .06, h * .06), scale=rng.uniform(.85, 1.18)))).env
         for c in ALPHA]
    out = {}
    for force in (None, False, True):
        vc = VisionConcepts()
        if force is not None:
            vc._separation_helps = lambda v=force: v      # ЗАЖИМ ЗАМЕРА, не ручка органа
        for i, c in enumerate(ALPHA):
            vc.learn(A[i], c)
        out["орган решил сам" if force is None else ("без разделителя" if not force else "с разделителем")] = (
            sum(vc.recognize(B[i])[0] == c for i, c in enumerate(ALPHA)) / len(ALPHA))
    return out


# ── ТРАКТ ЦЕЛИКОМ: тот же вопрос, но через живой рантайм ───────────────────
def _old_features(rt, image):
    """ПРИЗНАК ПРЕЖНЕГО ГЛАЗА, собранный тем же кодом, что стоял до правки — соперник для тракта.
    `feed_image` принимает готовые признаки, поэтому A/B идёт ПО ОДНОМУ И ТОМУ ЖЕ пути."""
    from adapters.phase_visual import field as _fld
    arr = np.asarray(_fld(image))
    gc = np.asarray(rt._cortical_visual_adapter.encode_complex(arr))
    mag = np.abs(gc)
    ph = (np.angle(gc) % TWO_PI) if np.any(mag > 1e-9) else np.zeros(gc.size)
    ch = np.asarray(rt._cortical_chromatic_adapter.encode_complex(arr))

    def _u(v):
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-9 else v
    return {"phases": ph, "vis_gain": mag / (mag.max() + 1e-12),
            "envelope": np.concatenate([_u(np.abs(gc)), _u(np.concatenate([ch.real, ch.imag]))])}


def wired(n_read: int = 2, old: bool = False) -> dict:
    """Буквы учатся и читаются ЧЕРЕЗ `feed_image` — то есть через слоты, `_visual_features` и
    `vision_concepts`, как в проде. Судится не признак, а ПУТЬ: доходит ли бит до потребителя."""
    from api.runtime import Runtime
    rt = Runtime()
    eye = Eye()
    h = key_height(eye)
    rng = np.random.default_rng(11)

    def rgb(a):
        return np.repeat(a[:, :, None], 3, axis=2).astype(np.uint8)

    def feats(img):
        return _old_features(rt, img) if old else None
    for c in ALPHA:                       # учитель показывает карточку и называет её
        im = rgb(card(c, FONT_A, h))
        rt.feed_image(im, label=c, features=feats(im))
    hit = tot = 0
    for _ in range(n_read):
        for c in ALPHA:
            im = rgb(card(c, FONT_B, h, dx=rng.uniform(-h * .06, h * .06),
                          dy=rng.uniform(-h * .06, h * .06), scale=rng.uniform(.85, 1.18)))
            r = rt.feed_image(im, features=feats(im))
            hit += int((r or {}).get("recognised") == c)
            tot += 1
    st, en = rt.CORTICAL_MOTOR_SLOTS
    return {"read": hit / max(1, tot), "n": tot,
            "motor_slot": (st, en), "motor_acts": dict(getattr(rt, "_motor_acts", {})),
            "visual_slot": rt.CORTICAL_VISUAL_SLOTS}


def wired_scan(n_read: int = 2) -> dict:
    """ТРАКТ, КОГДА ВЕЩЬ НЕ В ЦЕНТРЕ. Учим 33 буквы центрированными карточками через `feed_image`,
    затем ту же букву кладём в случайное место кадра и читаем ДВАЖДЫ: со взглядом туда и без него.
    Соперник здесь — тот же самый глаз, которому не сказали, куда смотреть."""
    from api.runtime import Runtime
    rt = Runtime()
    eye = Eye()
    h = key_height(eye)
    rng = np.random.default_rng(23)

    def rgb(a):
        return np.repeat(a[:, :, None], 3, axis=2).astype(np.uint8)
    for c in ALPHA:
        rt.feed_image(rgb(card(c, FONT_A, h)), label=c)
    hit_g = hit_0 = tot = 0
    for _ in range(n_read):
        for c in ALPHA:
            dx, dy = rng.uniform(-CARD * .3, CARD * .3), rng.uniform(-CARD * .3, CARD * .3)
            im = rgb(card(c, FONT_B, h, dx=dx, dy=dy, scale=rng.uniform(.85, 1.18)))
            gz = (dx / (CARD * 0.5), -dy / (CARD * 0.5))
            hit_g += int((rt.feed_image(im, gaze=gz) or {}).get("recognised") == c)
            hit_0 += int((rt.feed_image(im) or {}).get("recognised") == c)
            tot += 1
    return {"gaze": hit_g / max(1, tot), "straight": hit_0 / max(1, tot), "n": tot}


def main():
    eye = Eye()
    print("=" * 78)
    lt = letters(eye)
    print(f"ЛИЧНОСТЬ — 33 буквы, шрифт A → шрифт B ⊕ сдвиг ⊕ масштаб (глиф {lt['height_px']} px)")
    print(f"{'код':<26}{'AUC свой/чужой':>16}{'belief узнал':>16}")
    for k, v in lt["rows"].items():
        a = np.array([x[0] for x in v]); b = np.array([x[1] for x in v])
        print(f"{k:<26}{a.mean():>10.4f} ±{a.std():.3f}{b.mean():>11.1%} ±{b.std():.3f}")
    print("-" * 78)
    pl = places(eye)
    print("МЕСТО — 24 места маршрута, кадр i против кадра i+4")
    print(f"{'код':<26}{'AUC свой/чужой':>16}{'belief узнал':>16}")
    for k, v in pl["rows"].items():
        print(f"{k:<26}{v[0][0]:>16.4f}{v[0][1]:>16.1%}")
    print("-" * 78)
    bt = beat(eye)
    print("БИЕНИЕ — arg(z_L·conj(z_R))/k против истинного диспаритета (carla depths)")
    for k, v in bt.items():
        print(f"  {k}: {v}")
    print("-" * 78)
    fv = foveation(eye)
    print("ФОВЕАЦИЯ — буква не в центре: кроп вокруг неё против ВЗГЛЯДА туда же")
    for frac, v in fv.items():
        print(f"  смещение до ±{frac:.0%} кадра:  кроп {v['кроп']:5.1%}   взгляд {v['взгляд']:5.1%}")
    print("-" * 78)
    sp = separator(eye)
    print("РАЗДЕЛИТЕЛЬ — нужен ли дентат поверх собственной декорреляции глаза")
    for k, v in sp.items():
        print(f"  {k:<18}{v:>8.1%}")
    print("-" * 78)
    wd, wo = wired(), wired(old=True)
    print("ТРАКТ ЦЕЛИКОМ — учим 33 буквы через feed_image, читаем чужим шрифтом")
    print(f"  НОВЫЙ ГЛАЗ прочитал верно: {wd['read']:.1%} из {wd['n']}")
    print(f"  прежний глаз (тот же путь): {wo['read']:.1%} из {wo['n']}")
    print(f"  зрительный слот {wd['visual_slot']} · моторный {wd['motor_slot']}")
    print(f"  акты в поле: {wd['motor_acts']}")
    ws = wired_scan()
    print("  вещь НЕ В ЦЕНТРЕ (до ±30% кадра), тот же тракт:")
    print(f"    со взглядом туда: {ws['gaze']:.1%}   без взгляда: {ws['straight']:.1%}   из {ws['n']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
