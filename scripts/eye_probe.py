"""СУДЬЯ НОВОГО ГЛАЗА — на его собственном этаже и за секунды.

Три вопроса, у каждого соперник, который МОЖЕТ выиграть, и ни одного бара:

  ЛИЧНОСТЬ   несёт ли код «какая это вещь». 33 буквы, два вида каждой (другой шрифт ⊕ сдвиг ⊕
             масштаб). Мера — AUC «свой/чужой» по собственному сходству кода ⊕ доля узнаваний
             через belief_core (посадил вид A, предъявил вид B).
  МЕСТО      то же на живом мире: 24 места маршрута, вид A = кадр i, вид B = кадр i+4.
  БИЕНИЕ     несёт ли `arg(z_L·conj(z_R))` бит о дальности — и ГДЕ он живёт. Глаз не выносит
             вердикта «далеко/близко» и не спорит с плоскостью земли: он отдаёт МОДУ, а «пол»
             субстрат обязан вывести сам из всего входа сразу (для того ему и заведён
             вестибулярный слот, `adapters/vestibular`). Вопрос поэтому не «кто победит», а «есть
             ли в биении то, чего в остальном входе нет», и ответ разный в двух местах кадра.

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


CAP_DEG = 4.0                      # ФИЗИЧЕСКИЙ угловой размер буквы, а не размер под сетчатку


def key_height(eye: Eye = None) -> int:
    """Рост буквы В ПИКСЕЛЯХ при заданном УГЛОВОМ размере.

    ⚠⚠ Прежде он спрашивался У САМОЙ СЕТЧАТКИ (рост, при котором глиф садится в ключевые кольца) —
    то есть стимул калибровался под орган, и всякая правка сетчатки молча меняла вопрос. Мерено на
    честном предъявлении: глаз читает 100% в диапазоне 0.6°…32°, поэтому размер задаёт ФИЗИКА
    (4° — флешкарта в руке ближе, страница дальше), а сетчатка отвечает как есть.
    """
    return int(round(2.0 * (CARD * 0.5 / np.tan(np.radians(FOV) * 0.5)) * np.tan(np.radians(CAP_DEG) * 0.5)))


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
    F = np.load("media/carla_full/frames.npy", mmap_mode="r")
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


# ── БИЕНИЕ: где живёт его бит, и что делает сведение ───────────────────────
_SUPPORT_G = 9.81


def beat(eye, n: int = 14, hard: bool = True) -> dict:
    """ДАЛЬНОСТЬ НА ЖИВОМ СКАНЕ: куда смотреть, выбирает ГЛАЗ, а истина только СУДИТ.

    ⚠⚠ ЗДЕСЬ БЫЛА ПОДМЕНА, И ОНА ДВОЙНАЯ.
    ① Цели НАЗНАЧАЛИСЬ ИСТИНОЙ: проба брала пиксели по карте глубины и вела туда взгляд. Так
      судить нельзя — организм в мире не знает, где лежит ответ; гейт вправе предъявлять мир только
      так, как мир себя предъявляет. Теперь фиксации выбирает саккадное поле по СОБСТВЕННОЙ энергии
      клеток (`priority_map` ⊕ `hold_gaze`), а истина спрашивается ПОСЛЕ, в том пикселе, куда глаз
      сам встал.
    ② Соперником стояла ФОВЕЯ БЕЗ СВЕДЕНИЯ — то есть заведомо сломанное чтение: однозначность
      биения ровно ±σ клетки, у фовеи это ~2.8 px, и ближе двадцати метров её фаза ЗАВОРАЧИВАЕТСЯ.
      Соперник, который не может выиграть, покупает сведению победу даром. Настоящий соперник —
      ПЕРИФЕРИЯ ОДНА: она отвечает грубо, но однозначно, и разницу с ней сведение обязано купить.
    ⊙ И читается теперь ОРГАН, а не его копия: `Sight.disparity` абсолютен сам (поправку на угол
    сведения он доплачивает внутри), поэтому решателя в судье больше нет."""
    L = np.load("media/carla_full/frames.npy", mmap_mode="r")
    R = np.load("media/carla_full/frames_right.npy", mmap_mode="r")
    D = np.load("media/carla_full/depths.npy", mmap_mode="r")
    # ⊙ РАЗНОС ГЛАЗ ЗАПИСИ — факт СЪЁМКИ, и знает его тот, кто запись открыл.
    # Прежде он брался константой из `phase_visual`, то есть у органа спрашивали
    # то, чего он не знает: живую оптику объявляет МИР, а запись — своя.
    BASELINE_REF_M = 0.12          # `CAP_BASELINE` съёмки media/carla_*
    from process.saccade import saccade
    H, W = D.shape[1], D.shape[2]
    f = (W * 0.5) / np.tan(np.radians(FOV) * 0.5)
    eye_h = 1.5
    yy = np.repeat(np.arange(H)[:, None], W, axis=1)
    thy = np.arctan((H * 0.5 - yy) / f)
    z_ground = np.where(thy < -1e-4, eye_h / np.maximum(-np.tan(thy), 1e-9), np.inf)

    def fovea(sight):
        """⚠ ФОВЕЯ СПРАШИВАЕТСЯ У ОРГАНА, А НЕ РЕЖЕТСЯ СРЕЗОМ. Здесь стояло `disparity[:2]` — два
        кольца по НОМЕРУ; как только число колец стало выводиться из оптики тела (16 → 22), тот же
        срез стал другой фовеей, и сведённое чтение «просело» ровно на этом. Полоса фовеи у глаза
        объявлена своя (`_BAND_EDGES`), ею и спрашиваем."""
        from adapters.eye import _BAND_EDGES
        return float(np.nanmedian(sight.disparity[:_BAND_EDGES[1]]))

    rows = {"фовея, сведения нет": [], "периферия — СОПЕРНИК": [],
            "СВЕДЁННОЕ чтение": [], "плоскость земли": []}
    truth = []
    hold, prev = {}, None
    for t in np.linspace(0, len(L) - 1, n).astype(int):
        left = np.asarray(L[t])
        fr = eye.frames(left, np.asarray(R[t]), FOV)
        pre = eye.look(fr)                                   # предсаккадная периферия — одна на кадр
        # ⊙ ВЫБИРАЕТ ТОТ ЖЕ ОРГАН, ЧТО И В ТРАКТЕ, — со своим торможением возврата и удержанием.
        # Своего скана судья не заводит: у кого две реализации выбора, у того две правды о том, куда
        # глаз смотрит.
        fixations = saccade(left, lambda *_a: (None, 0.0, None), n_fixations=6,
                            prev=prev, hold=hold, sight=pre)
        prev = pre
        for fx in fixations:
            px, py = int(fx["pos"][0]), int(fx["pos"][1])
            px, py = min(max(px, 0), W - 1), min(max(py, 0), H - 1)
            dep = float(D[t][py, px])
            if not (4.0 < dep < 45.0):
                continue
            if hard and abs(dep - z_ground[py, px]) / dep <= 0.25:
                continue
            g = (float(np.arctan((px - W * 0.5) / f)), float(np.arctan((H * 0.5 - py) / f)))
            truth.append(f * BASELINE_REF_M / dep)
            rows["фовея, сведения нет"].append(fovea(eye.look(fr, gaze=g)))
            rows["периферия — СОПЕРНИК"].append(f * np.tan(pre.verge_for(g)))
            rows["СВЕДЁННОЕ чтение"].append(fovea(eye.fixate(fr, gaze=g, prior=pre)))
            rows["плоскость земли"].append(f * BASELINE_REF_M / float(z_ground[py, px])
                                           if np.isfinite(z_ground[py, px]) else np.nan)
    truth = np.asarray(truth)
    out = {"n": int(truth.size), "hard": hard,
           "спред истины px": round(float(truth.std()), 2) if truth.size else 0.0, "методы": {}}
    for k, v in rows.items():
        a = np.asarray(v, dtype=float)
        m = np.isfinite(a) & np.isfinite(truth)
        if m.sum() < 5:
            continue
        e = np.abs(a[m] - truth[m])
        out["методы"][k] = (round(float(np.corrcoef(a[m], truth[m])[0, 1]), 3),
                            round(float(np.median(e)), 2), round(float((e < 1.0).mean()), 3))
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


def wired_stereo(n: int = 6) -> dict:
    """ДОХОДИТ ЛИ ВТОРОЙ ГЛАЗ ДО ПОТРЕБИТЕЛЯ — на живой стереопаре, через `feed_visual_field`.

    ⚠⚠ Спрашивается не «умеет ли орган», а «СОВЕРШАЕТСЯ ЛИ АКТ». `Eye.frames` во всём проде звался
    один раз и всегда БЕЗ правого кадра: биение было `None` по построению, а `verge` писался
    постоянным нулём — акт, который никогда не совершался. Гейт красен, пока сведение не приходит
    в моторный слот и дальность фиксации не ложится на ось z карты мест."""
    from api.runtime import Runtime
    L = np.load("media/carla_full/frames.npy", mmap_mode="r")
    R = np.load("media/carla_full/frames_right.npy", mmap_mode="r")
    rt = Runtime()
    verges, depths, felt = [], [], []
    for i in np.linspace(0, len(L) - 1, n).astype(int):
        res = rt.feed_visual_field(np.asarray(L[i]), n_fixations=3, frame_right=np.asarray(R[i]))
        for f in res.get("fixations", []):
            verges.append(float(f.get("verge") or 0.0))
            d = f.get("depth_px")
            depths.append(float("nan") if d is None else float(d))
        felt.append(float((getattr(rt, "_motor_acts", {}) or {}).get("verge", 0.0)))
    a, d = np.asarray(verges), np.asarray(depths)
    return {"фиксаций": int(a.size),
            "сведение ненулевое": float((np.abs(a) > 1e-9).mean()),
            "размах сведения (доля предела)": round(float(a.max() - a.min()), 3),
            "дальность вынута": float(np.isfinite(d).mean()),
            "медиана дальности, px": round(float(np.nanmedian(d)), 2),
            "дошло до моторного слота": float((np.abs(np.asarray(felt)) > 1e-9).mean())}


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
    for hard in (False, True):
        bt = beat(eye, hard=hard)
        где = "ГДЕ ПЛОСКОСТЬ ЗЕМЛИ НЕВЕРНА" if hard else "везде, где стерео вообще работает"
        print(f"БИЕНИЕ — {где}: {bt['n']} целей, спред истины {bt['спред истины px']} px")
        print(f"  {'чтение':<24}{'corr':>8}{'медиана |ошибки| px':>22}{'в 1 px':>10}")
        for k, (c, md, fr1) in bt["методы"].items():
            print(f"  {k:<24}{c:>8.3f}{md:>22.2f}{fr1:>10.1%}")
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
    # ⚠ ЭТО КАРТОЧКИ, А НЕ ЕЗДА: карточка предъявляется ЦЕЛИКОМ (взгляд прямо ⇒ gaze = 0), пары у
    # неё нет (⇒ биения нет ⇒ verge = 0), руля с педалью на этом пути не существует. Нули здесь —
    # ЧЕСТНЫЙ ответ, а не мёртвый провод; акт, который МОЖЕТ быть ненулевым, судит `wired_stereo`
    # ниже («дошло до моторного слота»). Строка подписана, потому что без подписи её читают как
    # «субстрат не чувствует своего акта» — я сам так и прочитал 08-28.
    print(f"  акты в поле НА КАРТОЧКЕ (взгляд прямо, пары нет ⇒ нули честны): {wd['motor_acts']}")
    ws = wired_scan()
    print("  вещь НЕ В ЦЕНТРЕ (до ±30% кадра), тот же тракт:")
    print(f"    со взглядом туда: {ws['gaze']:.1%}   без взгляда: {ws['straight']:.1%}   из {ws['n']}")
    print("-" * 78)
    st = wired_stereo()
    print("ВТОРОЙ ГЛАЗ В ТРАКТЕ — живая пара через feed_visual_field")
    for k, v in st.items():
        print(f"  {k:<32}{v}")
    print("=" * 78)


if __name__ == "__main__":
    main()
