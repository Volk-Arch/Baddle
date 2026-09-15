"""field_carry_probe — ПЕРЕЖИВАЕТ ЛИ СТОЯЧЕЕ ПОЛЕ САККАДУ, И ГДЕ ИМЕННО ОНО ТЕРЯЕТ.

⭐ УЗЕЛ ③⊕②⊕① (09-03). Три открытых пункта яруса I упирались в одно предусловие: в живом тракте
поле переносилось через САККАДУ в градусы, а перенос жив до размера клетки (`docs/eye.md` §5).
Отсюда ③ — вещь, с которой глаз только что сошёл, снова манила (торможения возврата нет); ② —
судья из прожитого был слеп (неожиданность ≈ 1 у всех троих, даже у стоящей машины); ① — ландшафт
не нёс памяти поля между фиксациями.

ЧТО МЕРЕНО ПЕРВЫМ ПРОГОНОМ (09-03, до переписки органа). Гипотеза про СБОР (`_shift_map`): после
саккады от вещи её направление накрывает ГРУБАЯ клетка, источник у неё ТОНКИЙ, вес мал, остаток ≈ 1;
если грубое из тонкого есть СУПЕРПОЗИЦИЯ всех тонких в следе — торможение возврата выйдет само.
⊗ Отвергнуто: тонкое→грубое 0.91 · 1.00 · 1.05 одним источником и 0.84 · 1.01 · 1.10 суперпозицией
(1° · 3° · 10°), старая фовея после ухода ≈ 1, грубое→тонкое с весом по ширине ХУЖЕ пустого
(1.14 · 1.10 · 1.04), возврат A→B→A 0.82 на 3° при поле 0.02. Полосы колец не перекрываются, и поле,
носимое актом, было свежим взглядом после всякой саккады (`planning/rejected.md`).
⇒ ОРГАН ПЕРЕПИСАН: поле стои́т В СИСТЕМЕ ГОЛОВЫ, кормит его прямой взгляд раз на кадр, переносит
ход мира; фиксация поле ЧИТАЕТ той же картой сбора и метит себя ОСМОТРЕННОЙ; торможение возврата
есть память об акте (`adapters/inner_eye`). Итог на этом же приборе: возврат = пол (0.019 = 0.019),
скан путём тракта — в вещь 79%, возвраты 0.00, голос 80% (было 23% · 0.70 · 13%).
⊗ По дороге отвергнуты тем же судьёй: вес по масштабу как перекрытие спектров ядер (грубое→тонкое
3.30 против 1.14 у ширины) · ландшафт из одного остатка (скан вставал: 0% в вещь) · множитель
«досмотрит» на энергии (50% · 57%) · метка гауссом (57% · 53%) и профилем разрешения (22% · 20%).

⚠ ПРЕ-РЕГИСТРАЦИЯ — три чтения, у каждого соперник, который может выиграть.

  ⓐ ПО МАСШТАБУ. Тот же кадр, ИЗВЕСТНЫЙ собственный акт δ (мир не менялся): поле впитало взгляд
     в A, фиксация в A+δ его читает. Остаток Σ|z−P|/Σ|z| (1 = пусто, больше единицы — хуже пустого)
     по ОТНОШЕНИЮ МАСШТАБОВ источник/цель под картой сбора: ТОНКОЕ→ГРУБОЕ · ТО ЖЕ · ГРУБОЕ→ТОНКОЕ,
     и отдельно клетки, накрывшие СТАРУЮ ФОВЕЮ. Три сбора: ОРГАН (`read`, вес — отношение ширин
     колец), «ШИРИНА» (тот же вес, собранный здесь — тождество с органом есть самопроверка),
     «СУПЕРПОЗИЦИЯ» (ближайший без веса ⊕ все более тонкие в следе). Кандидат на честный вес —
     регрессия между полосами, мереная у глаза; пока её нет, столбец «орган» обязан совпадать со
     «ширина». Самопроверка: δ = 0 обязан дать 0.000 у всех; полосы цели при 0.15° поклеточно ≈ §4
     (фовея 0.868 · окрест 0.562 · периферия 0.380; здесь четыре стороны и кадр как у тракта).

  ⓑ ВОЗВРАТ. Поле сделало шаг взглядом A; фиксация B читает его (уход), фиксация A читает снова
     (возврат), кадр с датчиковым шумом σ = 2. Пол — то же чтение A у поля-близнеца. Поле актом не
     носится, значит возврат ОБЯЗАН равняться полу — это и есть память, которой не было: 0.82 на 3°
     против 0.02. Рядом — остаток на СТАРОЙ ФОВЕЕ при уходе (тонкое там необъяснено по построению,
     и это честно: его держит не поле, а этаж вещи целым видом ⊕ метка осмотра).

  ⓒ СКАН — на фактурной сцене с вещью 4…12° (стимул `object_chunk_probe`, не сочиняется второй раз;
     читается его же голосом). Доля выбранных посадок В ВЕЩЬ ⊕ «стои́т» (следующая в пределах фовеи
     от предыдущей) ⊕ ВОЗВРАТЫ (в пределах фовеи от любой более ранней). Три пути: чистая заметность
     (путь `object_chunk_probe`: 86% · 1.42 возврата · 70%) · поле без метки осмотра · поле ⊕ метка
     осмотра — ПУТЬ ТРАКТА. Бар задом наперёд: с торможением возврата возвратов ≈ 0 при вещи и
     голосе не ниже заметности; прежний путь тракта давал 23% · 0.70 · 13%.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/field_carry_probe.py
     FCP_SEEDS — сидов фактуры для ⓒ (3) · FCP_SKIP=c — без ⓒ
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np                                                        # noqa: E402

from adapters.eye import Eye, ORIENTS, _BAND_EDGES, gaze_px               # noqa: E402
from adapters.inner_eye import InnerEye                                   # noqa: E402
from core.belief_core import BeliefCore                                   # noqa: E402
from process.saccade import saccade                                       # noqa: E402
from utils.recording import Recording                                     # noqa: E402
from object_chunk_probe import scene, THINGS, POSES, W, H, FOV, FOCAL     # noqa: E402

DELTAS_DEG = (0.0, 0.15, 0.3, 1.0, 3.0, 10.0)
DIRS = (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)      # четыре стороны, усредняются
REC_FRAME = 300                                     # тот же кадр, что у `inner_eye_probe`
NOISE = 2.0                                         # датчиковый шум, уровни
GROUPS = ("тонкое→грубое", "то же", "грубое→тонкое", "старая фовея")
BANDS = ("фовея", "окрест", "периферия")
GATHERS = ("орган", "ширина", "суперп")



def _heaviest(mp):
    """Карта сбора — четыре соседа на клетку, у каждого комплексный вес (поворот несущей × доля × согласие × внутри);
    этой пробе нужен самый весомый: (кольцо, спица, внутри, поворот несущей, вес)."""
    ring, spoke, rw = mp
    w = np.abs(rw[..., 0])
    j = np.argmax(w, axis=-1)[..., None]
    take = lambda a: np.take_along_axis(a, j, axis=-1)[..., 0]
    wj = take(w)
    rj = np.take_along_axis(rw, j[..., None], axis=-2)[..., 0, :]
    return take(ring), take(spoke), wj > 0, rj / np.where(wj > 0, wj, 1.0)[..., None], wj

def _noisy(arr, rng):
    a = np.asarray(arr, dtype=np.float32)
    return np.clip(a + rng.normal(0.0, NOISE, a.shape), 0, 255).astype(np.uint8)


def rec_frames(eye, rec, i, rng=None):
    """Кадр записи, разложенный глазом ТАК, КАК ЕГО КОРМИТ ТРАКТ: пара ⊕ широкая камера."""
    kw = rec.feed_kwargs(i)
    fov = float(kw["law"]["fov_deg"])
    left = np.asarray(rec.frame(i), dtype=np.uint8)
    right = kw["frame_right"]
    right = None if right is None else np.asarray(right, dtype=np.uint8)
    wide = kw["frame_wide"]
    wide = None if wide is None else np.asarray(wide, dtype=np.uint8)
    if rng is not None:
        left = _noisy(left, rng)
        right = None if right is None else _noisy(right, rng)
        wide = None if wide is None else _noisy(wide, rng)
    return eye.frames(left, right, fov_deg=fov, wide=wide, wide_fov=rec.wide_fov)   # угол периферии — закон записи


def thing_dir(pose) -> tuple:
    """Направление ЦЕНТРА вещи (рад) ⊕ её угловой полуразмер — из той же геометрии, что у сцены."""
    deg, cx, cy = pose
    return ((float(np.arctan(cx * W * 0.5 / FOCAL)), -float(np.arctan(cy * H * 0.5 / FOCAL))),
            0.5 * float(np.radians(deg)))


# ── ⓐ ───────────────────────────────────────────────────────────────────────────
def pooled(fld: InnerEye, d) -> np.ndarray:
    """СБОР СУПЕРПОЗИЦИЕЙ — соперник: ближайший источник (тот же, что у органа, БЕЗ веса) ⊕ все
    БОЛЕЕ ТОНКИЕ источники, чей центр лежит в следе цели (половина её ширины вокруг точки-источника);
    каждый переносится своей несущей тем же измеренным законом; сведение — среднее фазоров. При
    δ = 0 это тождество (тоньше себя в своём следе нет никого) — самопроверка прибора."""
    ex, al, wid = fld._ecc, fld._alpha, fld._width
    R, S = fld.V.shape[:2]
    tx = ex[:, None] * np.cos(al)[None, :]
    ty = ex[:, None] * np.sin(al)[None, :]
    sx, sy = (tx - float(d[0])).ravel(), (ty - float(d[1])).ravel()      # точка-источник цели
    ccx, ccy = tx.ravel(), ty.ravel()                                     # центры источников
    cw, ck = np.repeat(wid, S), np.repeat(fld._k(), S)
    V = fld.V.reshape(-1, ORIENTS)
    vnz = np.abs(V).sum(axis=1) > 0                                       # пустой источник не голосует
    ex_ = sx[:, None] - ccx[None, :]                                      # (цель, источник)
    ey_ = sy[:, None] - ccy[None, :]
    dist = np.hypot(ex_, ey_)
    ring, spoke, inside, _, _ = _heaviest(fld._shift_map(d))
    nearest = np.zeros((R * S, R * S), dtype=bool)
    nearest[np.arange(R * S), (ring * S + spoke).ravel()] = inside.ravel()
    finer = (dist <= 0.5 * np.repeat(wid, S)[:, None]) & (cw[None, :] < np.repeat(wid, S)[:, None])
    take = (nearest | finer) & vnz[None, :]
    th = fld._theta
    ph = ck[None, :, None] * (-ex_[..., None] * np.cos(th)[None, None, :]
                              + ey_[..., None] * np.sin(th)[None, None, :])
    contrib = np.where(take[..., None], V[None, :, :] * np.exp(1j * ph), 0.0)
    cnt = take.sum(axis=1)
    P = contrib.sum(axis=1) / np.maximum(cnt, 1)[:, None]
    P[cnt == 0] = 0.0
    return P.reshape(R, S, ORIENTS).astype(np.complex64)


def width_law(fld: InnerEye, d) -> np.ndarray:
    """ТОТ ЖЕ ЗАКОН СБОРА, СОБРАННЫЙ ЗДЕСЬ — самопроверка органа: точка-источник цели при сдвиге `d`, четыре соседние
    клетки вокруг неё (два кольца × две спицы), у каждой — поворот несущей за свой недоезд (k источника), билинейная
    доля по положению точки и согласие ширин колец (min/max ширин источника и цели); вне поля — ноль."""
    ex, al, wid, k, th = fld._ecc, fld._alpha, fld._width, fld._k(), fld._theta
    R, S = fld.V.shape[:2]
    px = ex[:, None] * np.cos(al)[None, :] - float(d[0])
    py = ex[:, None] * np.sin(al)[None, :] - float(d[1])
    e_s = np.hypot(px, py)
    a_s = np.arctan2(py, px) % (2 * np.pi)
    r0 = np.clip(np.searchsorted(ex, e_s, side="right") - 1, 0, R - 1)
    r1 = np.minimum(r0 + 1, R - 1)
    span = ex[r1] - ex[r0]
    tr = np.clip((e_s - ex[r0]) / np.maximum(span, 1e-12), 0.0, 1.0) * (span > 0)
    f = a_s * S / (2 * np.pi)
    s0 = np.floor(f).astype(int) % S
    s1 = (s0 + 1) % S
    ta = f - np.floor(f)
    P = np.zeros((R, S, ORIENTS), dtype=complex)
    for rr, ss, share in ((r0, s0, (1 - tr) * (1 - ta)), (r0, s1, (1 - tr) * ta),
                          (r1, s0, tr * (1 - ta)), (r1, s1, tr * ta)):
        inside = (e_s <= ex[-1] * (1.0 + 1e-9)) & (share > 1e-6)      # центр крайнего кольца — внутри и в float64
        dx = px - ex[rr] * np.cos(al[ss])
        dy = py - ex[rr] * np.sin(al[ss])
        rot = np.exp(1j * k[rr][..., None] * (dy[..., None] * np.sin(th) - dx[..., None] * np.cos(th)))
        q = np.minimum(wid[rr], wid[:, None]) / np.maximum(wid[rr], wid[:, None])
        P += fld.V[rr, ss] * rot * (share * q * inside)[..., None]
    return P


def scale_readings(eye, fr, A, delta) -> dict:
    """Известный акт: поле впитало взгляд в A, фиксация в A+δ читает его. Остаток по группам."""
    fld = InnerEye(eye)
    fld.step(eye.look(fr, gaze=A))
    s1 = eye.look(fr, gaze=(A[0] + delta[0], A[1] + delta[1]))
    d = (-float(delta[0]), -float(delta[1]))                    # содержимое едет ПРОТИВ взгляда
    z = np.asarray(s1.z).astype(np.complex64)
    seen = np.asarray(s1.seen, dtype=bool)
    ring, spoke, inside, ramp, _w = _heaviest(fld._shift_map(d))
    zz = np.abs(z).sum(axis=2)
    ok = seen & inside & (np.abs(fld.V[ring, spoke]).sum(axis=2) > 0) & (zz > 1e-9)
    preds = {"орган": fld.read(s1.gaze),
             "ширина": width_law(fld, d),
             "суперп": pooled(fld, d)}
    err = {k: np.abs(z - P).sum(axis=2) for k, P in preds.items()}
    rho = fld._width[ring] / fld._width[:, None]                # ширина источника / ширина цели
    masks = {"тонкое→грубое": rho < 0.5, "то же": (rho >= 0.5) & (rho <= 2.0),
             "грубое→тонкое": rho > 2.0, "старая фовея": ring < _BAND_EDGES[1]}
    rows = np.arange(z.shape[0])[:, None] * np.ones(z.shape[1], dtype=int)[None, :]
    for nm, (a, b) in zip(BANDS, zip(_BAND_EDGES[:-1], _BAND_EDGES[1:])):
        masks["полоса " + nm] = (rows >= a) & (rows < b)
    out = {}
    for nm, m in masks.items():
        mm = m & ok
        if nm.startswith("полоса"):          # поклеточно, как §4 — самопроверка, орган
            out[nm] = (float((err["орган"][mm] / np.maximum(zz[mm], 1e-12)).sum()), int(mm.sum()))
        else:                                # энергией, как ландшафт — три сбора
            out[nm] = tuple(float(err[g][mm].sum()) for g in GATHERS) + (float(zz[mm].sum()), int(mm.sum()))
    return out


def scale_table(eye, fr, A, title: str) -> None:
    print(f"  {title}")
    print(f"  {'δ':>6}   " + "   ".join(f"{g:^24}" for g in GROUPS) + "   | полосы цели, орган, поклеточно")
    print(f"  {'':>6}   " + "   ".join(f"{'орган':>6} {'ширина':>6} {'суперп':>6} {'n':>3}" for _ in GROUPS)
          + "   |  фовея  окрест  периф")
    for dd in DELTAS_DEG:
        acc = {}
        for phi in (DIRS if dd > 0 else (0.0,)):
            delta = (np.radians(dd) * np.cos(phi), np.radians(dd) * np.sin(phi))
            for k, v in scale_readings(eye, fr, A, delta).items():
                a = acc.setdefault(k, [0.0] * len(v))
                for i, x in enumerate(v):
                    a[i] += x

        def cell(k):
            s1, s2, s3, e, n = acc.get(k, (0.0, 0.0, 0.0, 0.0, 0))
            return (f"{s1 / e:6.3f} {s2 / e:6.3f} {s3 / e:6.3f} {int(n):3d}" if n and e > 0
                    else f"{'—':>6} {'—':>6} {'—':>6} {0:3d}")

        bands = "  ".join((f"{acc['полоса ' + b][0] / acc['полоса ' + b][1]:6.3f}"
                           if acc.get("полоса " + b, (0, 0))[1] else f"{'—':>6}") for b in BANDS)
        print(f"  {dd:5.2f}°   " + "   ".join(cell(g) for g in GROUPS) + "   | " + bands)


# ── ⓑ ───────────────────────────────────────────────────────────────────────────
def return_readings(eye, frames_fn, A, delta, rng) -> tuple:
    """Шаг взглядом A → фиксация B читает → фиксация A читает снова.
    Отдаёт (пол, уход, остаток на старой фовее при уходе, возврат)."""
    twin = InnerEye(eye)
    twin.step(eye.look(frames_fn(rng), gaze=A))
    floor = twin.percept(eye.look(frames_fn(rng), gaze=A))["surprise"]
    fld = InnerEye(eye)
    fld.step(eye.look(frames_fn(rng), gaze=A))
    B = (A[0] + delta[0], A[1] + delta[1])
    sB = eye.look(frames_fn(rng), gaze=B)
    pcB = fld.percept(sB)
    z = np.asarray(sB.z).astype(np.complex64)
    zz = np.abs(z).sum(axis=2)
    ring, _spoke, inside, _r, _w = _heaviest(fld._shift_map((-float(delta[0]), -float(delta[1]))))
    old = (ring < _BAND_EDGES[1]) & np.asarray(sB.seen, dtype=bool) & inside & (zz > 1e-9)
    e = np.abs(pcB["E"]).sum(axis=2)
    old_fovea = float(e[old].sum() / zz[old].sum()) if old.any() else float("nan")
    back = fld.percept(eye.look(frames_fn(rng), gaze=A))["surprise"]
    return floor, pcB["surprise"], old_fovea, back


def return_table(eye, frames_fn, A, title: str, rng) -> None:
    print(f"  {title}")
    print(f"  {'δ':>6}   {'пол A→A':>8}   {'уход A→B':>9}   {'старая фовея':>13}   {'ВОЗВРАТ в A':>12}   пусто")
    for dd in DELTAS_DEG[1:]:
        acc = []
        for phi in DIRS:
            delta = (np.radians(dd) * np.cos(phi), np.radians(dd) * np.sin(phi))
            acc.append(np.asarray(return_readings(eye, frames_fn, A, delta, rng), dtype=float))
        f, aw, of, bk = np.nanmean(np.stack(acc), axis=0)     # старая фовея за кадром → nan, не голос
        print(f"  {dd:5.2f}°   {f:8.3f}   {aw:9.3f}   {of:13.3f}   {bk:12.3f}   1.000")


# ── ⓒ ───────────────────────────────────────────────────────────────────────────
def scan_behaviour(eye, mode: str, seed: int, n_fix: int = 6) -> dict:
    """Скан по сценам `object_chunk_probe` тем же `saccade`: `salience` — без поля (путь
    `object_chunk_probe`), `field` — поле без метки осмотра, `tract` — поле ⊕ метка (путь тракта)."""
    bc = BeliefCore()
    fovea = float(eye._ang[1][_BAND_EDGES[1]])              # радиус фовеи, рад — у самой сетчатки
    frames = {(ch, p): scene(ch, *POSES[p], seed=seed * 17 + 7 * p + (1000 if p == 3 else 0))
              for ch in THINGS for p in range(4)}

    def examine(arr):
        fr = eye.frames(arr)
        pre = eye.look(fr)
        fld = None if mode == "salience" else InnerEye(eye)
        if fld is not None:
            fld.step(pre)                                        # прямой взгляд кормит поле раз на кадр

        def foveate(frame, gz):
            # взгляд приходит долей полукадра — переводится ТЕМ ЖЕ законом, что у `_visual_features`
            g = gaze_px(gz[0] * W * 0.5, gz[1] * H * 0.5, arr.shape, FOV)
            if fld is not None:
                fld.percept(eye.look(fr, gaze=g))                # фиксация читает поле
                if mode == "tract":
                    fld.inspect(g)                               # …и метит себя осмотренной
            return None

        fx = saccade(arr, foveate, n_fixations=n_fix, frames_obj=fr, sight=pre, field=fld)
        acts = [tuple(f["act"]) for f in fx]
        # прибытие — самая длинная саккада осмотра, считая саккаду в нулевую с прямого взгляда (путь тракта)
        _a = [(0.0, 0.0)] + acts
        amps = [np.hypot(_a[k + 1][0] - _a[k][0], _a[k + 1][1] - _a[k][1]) for k in range(len(acts))]
        return acts, [eye.look(fr, gaze=g) for g in acts], int(np.argmax(amps)) if amps else 0

    def code(s):
        e = np.asarray(s.env, dtype=float)
        return e / (np.linalg.norm(e) + 1e-9)

    on = stays = rets = n_scan = 0
    train = {}
    tests = {}
    train_arr, tests_arr = {}, {}
    for ch in THINGS:
        for p in range(4):
            acts, views, i_arr = examine(frames[(ch, p)])
            centre, half = thing_dir(POSES[p])
            chosen = acts[1:]                                      # нулевая — унаследованный взгляд
            on += sum(1 for a in chosen if np.hypot(a[0] - centre[0], a[1] - centre[1]) <= half)
            for k in range(1, len(chosen)):
                if np.hypot(chosen[k][0] - chosen[k - 1][0], chosen[k][1] - chosen[k - 1][1]) <= fovea:
                    stays += 1
                elif any(np.hypot(chosen[k][0] - chosen[j][0], chosen[k][1] - chosen[j][1]) <= fovea
                         for j in range(k - 1)):
                    rets += 1
            n_scan += 1
            if p < 3:
                for j, s in enumerate(views):
                    train[(ch, p, j)] = code(s)
                train_arr[(ch, p)] = code(views[i_arr])
            else:
                tests[ch] = [code(s) for s in views]
                tests_arr[ch] = code(views[i_arr])
    # голос — читается ТЕМ ЖЕ рецептом, что `object_chunk_probe` (остаток против погоды, виды врозь)
    wx = np.stack(list(train.values())).mean(0)
    apart = [(ch, bc._project(v - wx)) for (ch, _p, _j), v in train.items()]
    hit = 0
    for ch, cs in tests.items():
        v = [max(apart, key=lambda t: float(np.cos(bc._project(c - wx) - t[1]).mean()))[0] for c in cs]
        hit += int(max(sorted(set(v)), key=v.count) == ch)     # ничья решается порядком, а не хэшем
    # прибытие — ОДИН вид прибытия против видов прибытия обучения: мерено 09-06, на фактуре 23% против 73…97 у голоса
    apart_arr = [(ch, bc._project(v - wx)) for (ch, _p), v in train_arr.items()]
    hit_arr = sum(int(max(apart_arr, key=lambda t: float(np.cos(bc._project(c - wx) - t[1]).mean()))[0] == ch)
                  for ch, c in tests_arr.items())
    n_chosen = n_scan * (n_fix - 1)
    return {"в вещь": on / n_chosen, "стои́т": stays / n_scan, "возвраты": rets / n_scan,
            "голос": hit / len(THINGS), "прибытие": hit_arr / len(THINGS)}


def main():
    eye = Eye()
    rec = Recording("carla_full")
    rng = np.random.default_rng(11)
    fr_rec = rec_frames(eye, rec, REC_FRAME)
    pose0 = POSES[0]
    letter = scene(THINGS[0], *pose0, seed=7)
    fr_let = eye.frames(letter)
    A_let, _half = thing_dir(pose0)
    print("=" * 112)
    if os.environ.get("FCP_ONLY", "") == "c":
        scan_only(eye)
        return
    print("ⓐ ЧТЕНИЕ ПО МАСШТАБУ — известный акт, тот же кадр; остаток Σ|z−P|/Σ|z| (1 = пусто, >1 хуже пустого)")
    print("   группы — по отношению ширин ИСТОЧНИК/ЦЕЛЬ под картой сбора, взвешены энергией, как ландшафт;")
    print("   «старая фовея» — клетки, чей источник лежит в фовее взгляда, сделавшего шаг. Сборы: орган — `read`")
    print("   (четыре соседа: доля × согласие ширин × поворот несущей) · ширина — тот же закон, собранный пробой")
    print("   (самопроверка: обязан совпасть с органом) · суперп — ближайший ⊕ тонкие")
    scale_table(eye, fr_rec, (0.0, 0.0), f"запись carla_full, кадр {REC_FRAME}, A = прямо (пара ⊕ широкая)")
    scale_table(eye, fr_let, A_let,
                f"буква «{THINGS[0]}» {pose0[0]:.0f}° на фактуре, A = на букве "
                f"({np.degrees(A_let[0]):+.1f}°, {np.degrees(A_let[1]):+.1f}°)")
    print("-" * 112)
    print("ⓑ ВОЗВРАТ — шаг взглядом A, фиксация B читает, фиксация A читает снова (шум σ=2); пол = близнец в A")
    return_table(eye, lambda r: rec_frames(eye, rec, REC_FRAME, r), (0.0, 0.0),
                 "запись, A = прямо", rng)
    return_table(eye, lambda r: eye.frames(_noisy(letter, r)), A_let, "буква, A = на букве", rng)
    if os.environ.get("FCP_SKIP", "") != "c":
        print("-" * 112)
        scan_only(eye)
    print("=" * 112)


def scan_only(eye) -> None:
    if True:
        n_seeds = int(os.environ.get("FCP_SEEDS", "3"))
        print(f"ⓒ СКАН — фактурная сцена, вещь 4…12°, 6 фиксаций, {n_seeds} сида × {len(THINGS)} вещей × 4 позы")
        print(f"  {'путь':<40}{'в вещь':>8}{'стои́т/скан':>13}{'возвраты/скан':>15}{'голос':>8}{'один вид':>14}")
        for tag, mode in (("чистая заметность (object_chunk)", "salience"),
                          ("поле без метки осмотра", "field"),
                          ("поле ⊕ метка осмотра — путь тракта", "tract")):
            rs = [scan_behaviour(eye, mode, seed=k) for k in range(n_seeds)]
            m = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            sd = float(np.std([r["голос"] for r in rs]))
            sa = float(np.std([r["прибытие"] for r in rs]))
            print(f"  {tag:<40}{m['в вещь']:8.0%}{m['стои́т']:13.2f}{m['возвраты']:15.2f}"
                  f"{m['голос']:7.0%} ±{sd:.0%}{m['прибытие']:8.0%} ±{sa:.0%}")


if __name__ == "__main__":
    main()
