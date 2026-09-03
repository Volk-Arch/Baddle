"""field_carry_probe — ПЕРЕЖИВАЕТ ЛИ СТОЯЧЕЕ ПОЛЕ САККАДУ, И ГДЕ ИМЕННО ОНО ТЕРЯЕТ.

⭐ УЗЕЛ ③⊕②⊕① (09-03). Три открытых пункта яруса I упираются в одно предусловие: в живом тракте
поле переносится через САККАДУ в градусы, а перенос жив до размера клетки (`docs/eye.md` §4).
Отсюда ③ — вещь, с которой глаз только что сошёл, снова манит (торможения возврата нет); ② — судья
из прожитого слеп (неожиданность ≈ 1 у всех троих, даже у стоящей машины); ① — ландшафт не несёт
памяти поля между фиксациями.

ГИПОТЕЗА ПРО УСТРОЙСТВО СБОРА (`InnerEye._shift_map`). Клетка собирает у ОДНОГО ближайшего источника
с весом согласия масштабов `q`. После саккады от вещи её направление накрывает ГРУБАЯ клетка, а
источник у неё — ТОНКИЙ фовеальный: `q` мал, предсказание ≈ 0, остаток ≈ 1, вещь манит снова. Если
грубое из тонкого есть СУПЕРПОЗИЦИЯ всех тонких источников в следе грубой клетки (так глаз и считает
грубую клетку из картинки), торможение возврата выйдет из переноса само, без радиуса.
Соперник гипотезы тоже физичен: полосы колец НЕ ПЕРЕКРЫВАЮТСЯ (габор в собственном масштабе клетки,
λ = 2σ), и тогда никакой сбор грубое из тонкого не предскажет — грубая полоса фовеированного
направления не была измерена ВОВСЕ, и память о ней надо ДЕРЖАТЬ, а не собирать.

⚠ ПРЕ-РЕГИСТРАЦИЯ — три чтения, у каждого соперник, который может выиграть, и сказано заранее,
каким будет число, если гипотеза верна.

  ⓐ ПО МАСШТАБУ. Тот же кадр, ИЗВЕСТНЫЙ собственный акт δ (мир не менялся). Поле впитало взгляд
     в A, перенесено на −δ (содержимое едет против взгляда), сравнивается со взглядом в A+δ.
     Остаток `|z − P|/|z|` по клеткам (1 = пусто, больше единицы — хуже пустого), сгруппированный
     по ОТНОШЕНИЮ МАСШТАБОВ источник/цель под картой сбора: ТОНКОЕ→ГРУБОЕ · ТО ЖЕ · ГРУБОЕ→ТОНКОЕ,
     и отдельно клетки, накрывшие СТАРУЮ ФОВЕЮ — направление, куда только что смотрел.
     Соперники: пустое предсказание (≡ 1) и СБОР СУПЕРПОЗИЦИЕЙ — ближайший источник (тот же, что у
     органа, но без `q`) ⊕ все БОЛЕЕ ТОНКИЕ источники, чей центр лежит в следе цели, каждый со своей
     несущей, среднее фазоров. Ровно гипотеза «грубое есть суперпозиция тонких», и ничего сверх.
     Если гипотеза сбора верна — «тонкое→грубое» с суперпозицией ЗАМЕТНО НИЖЕ 1; если полосы не
     перекрываются — ≈ 1 у обоих сборов. Самопроверка: δ = 0 обязан дать 0.000 у обоих; при 0.15°
     полосы цели обязаны повторить §4 (фовея 0.868 · окрест 0.562 · периферия 0.380 — там одна
     сторона и без широкой камеры, здесь четыре стороны и кадр как у тракта).

  ⓑ ВОЗВРАТ. A → B → A с объявленными актами, кадр с датчиковым шумом (σ = 2 уровня, как в
     `inner_eye_probe` ⓒ). Неожиданность при возвращении в A против ПОЛА (A → A, Трокслер: поле
     помнит) и против пустого (1). Разрыв между возвратом и полом есть память, которую перенос через
     саккаду уничтожает, — ровно то, чего не хватает ③ (на возврате «здесь» обязано быть объяснено),
     ② (прямой взгляд кадр к кадру после скана) и ①. Хранило бы поле то, что измерило в A, —
     возврат ≈ пол. Рядом печатается остаток на СТАРОЙ ФОВЕЕ сразу после ухода: объяснено ли то,
     с чего сошёл.

  ⓒ ВОЗВРАЩАЕТСЯ ЛИ СКАН — поведение сегодня, ПУТЁМ ТРАКТА (каждая фиксация впитывается полем,
     ландшафт — достроенный остаток), на фактурной сцене с вещью 4…12° — стимул `object_chunk_probe`,
     не сочиняется второй раз; читается его же голосом. Доля выбранных посадок В ВЕЩЬ ⊕ «стои́т»
     (следующая в пределах фовеи от предыдущей) ⊕ ВОЗВРАТЫ (в пределах фовеи от любой более ранней).
     Соперник — тот же скан по чистой заметности, путь `object_chunk_probe` (73% ±5 на трёх сидах).
     Бар задом наперёд: с торможением возврата возвратов ≈ 0 и голос не ниже соперника. Это судья,
     который правка обязана сдвинуть; здесь его сегодняшнее число.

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


def _noisy(arr, rng):
    a = np.asarray(arr, dtype=np.float32)
    return np.clip(a + rng.normal(0.0, NOISE, a.shape), 0, 255).astype(np.uint8)


def rec_frames(eye, rec, i, rng=None):
    """Кадр записи, разложенный глазом ТАК, КАК ЕГО КОРМИТ ТРАКТ: пара ⊕ широкая камера."""
    kw = rec.feed_kwargs(i)
    fov = float(kw["law"]["fov_deg"])
    left = np.asarray(rec.frame(i), dtype=np.uint8)
    right = kw.get("frame_right")
    right = None if right is None else np.asarray(right, dtype=np.uint8)
    wide = kw.get("frame_wide")
    wide = None if wide is None else np.asarray(wide, dtype=np.uint8)
    wl = kw.get("wide_law") or {}
    wfov = float(wl.get("fov_deg") or 150.0)
    if rng is not None:
        left = _noisy(left, rng)
        right = None if right is None else _noisy(right, rng)
        wide = None if wide is None else _noisy(wide, rng)
    return eye.frames(left, right, fov_deg=fov, wide=wide, wide_fov=wfov)


def thing_dir(pose) -> tuple:
    """Направление ЦЕНТРА вещи (рад) ⊕ её угловой полуразмер — из той же геометрии, что у сцены."""
    deg, cx, cy = pose
    return ((float(np.arctan(cx * W * 0.5 / FOCAL)), -float(np.arctan(cy * H * 0.5 / FOCAL))),
            0.5 * float(np.radians(deg)))


# ── ⓐ ───────────────────────────────────────────────────────────────────────────
def pooled(fld: InnerEye, d) -> np.ndarray:
    """СБОР СУПЕРПОЗИЦИЕЙ — соперник одного ближайшего источника с `q`. Цель берёт ближайший
    источник (тот же, что у органа, `_shift_map`, но без `q`) ⊕ все БОЛЕЕ ТОНКИЕ источники, чей центр
    лежит в её следе (половина её ширины вокруг точки-источника); каждый переносится своей несущей
    `π/σ` тем же измеренным законом; сведение — среднее фазоров, как в `_complete`. При δ = 0 это
    тождество (тоньше себя в своём следе нет никого) — самопроверка прибора."""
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
    ring, spoke, inside, _ = fld._shift_map(d)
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


def scale_readings(eye, fr, A, delta) -> dict:
    """Известный акт: поле впитало взгляд в A, предсказывает взгляд в A+δ. Остаток по группам."""
    fld = InnerEye(eye)
    fld.step(eye.look(fr, gaze=A), d_gaze=(0.0, 0.0))
    s1 = eye.look(fr, gaze=(A[0] + delta[0], A[1] + delta[1]))
    d = (-float(delta[0]), -float(delta[1]))                    # содержимое едет ПРОТИВ взгляда
    z = np.asarray(s1.z).astype(np.complex64)
    seen = np.asarray(s1.seen, dtype=bool)
    ring, spoke, inside, _ramp = fld._shift_map(d)
    zz = np.abs(z).sum(axis=2)
    ok = seen & inside & (np.abs(fld.V[ring, spoke]).sum(axis=2) > 0) & (zz > 1e-9)
    r_one = np.abs(z - fld._bare(d)).sum(axis=2) / np.maximum(zz, 1e-12)
    r_pool = np.abs(z - pooled(fld, d)).sum(axis=2) / np.maximum(zz, 1e-12)
    rho = fld._width[ring] / fld._width[:, None]                # ширина источника / ширина цели
    masks = {"тонкое→грубое": rho < 0.5, "то же": (rho >= 0.5) & (rho <= 2.0),
             "грубое→тонкое": rho > 2.0, "старая фовея": ring < _BAND_EDGES[1]}
    rows = np.arange(z.shape[0])[:, None] * np.ones(z.shape[1], dtype=int)[None, :]
    for nm, (a, b) in zip(BANDS, zip(_BAND_EDGES[:-1], _BAND_EDGES[1:])):
        masks["полоса " + nm] = (rows >= a) & (rows < b)
    # ⊙ ВЕЛИЧИНА ПОТРЕБИТЕЛЯ: ландшафт и неожиданность взвешены ЭНЕРГИЕЙ (Σ|z−P| / Σ|z|), клетка без
    #   энергии там не голосует; полосы печатаются поклеточно — это самопроверка против §4.
    e_one, e_pool = np.abs(z - fld._bare(d)).sum(axis=2), np.abs(z - pooled(fld, d)).sum(axis=2)
    out = {}
    for nm, m in masks.items():
        mm = m & ok
        if nm.startswith("полоса"):
            out[nm] = (float(r_one[mm].sum()), float(r_pool[mm].sum()), int(mm.sum()))
        else:
            out[nm] = (float(e_one[mm].sum()), float(e_pool[mm].sum()), float(zz[mm].sum()), int(mm.sum()))
    return out


def scale_table(eye, fr, A, title: str) -> None:
    print(f"  {title}")
    print(f"  {'δ':>6}   " + "   ".join(f"{g:^19}" for g in GROUPS) + "   | полосы цели, один источник")
    print(f"  {'':>6}   " + "   ".join(f"{'один':>6} {'суперп':>6} {'n':>5}" for _ in GROUPS)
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
            s1, s2, e, n = acc.get(k, (0.0, 0.0, 0.0, 0))
            return (f"{s1 / e:6.3f} {s2 / e:6.3f} {int(n):5d}" if n and e > 0
                    else f"{'—':>6} {'—':>6} {0:5d}")

        bands = "  ".join((f"{acc['полоса ' + b][0] / acc['полоса ' + b][2]:6.3f}"
                           if acc.get("полоса " + b, (0, 0, 0))[2] else f"{'—':>6}") for b in BANDS)
        # группы — Σ|z−P|/Σ|z| (энергия, как у ландшафта); полосы — среднее поклеточных (как §4)
        print(f"  {dd:5.2f}°   " + "   ".join(cell(g) for g in GROUPS) + "   | " + bands)


# ── ⓑ ───────────────────────────────────────────────────────────────────────────
def return_readings(eye, frames_fn, A, delta, rng) -> tuple:
    """A → B → A. Отдаёт (пол A→A, уход, остаток на старой фовее после ухода, возврат)."""
    twin = InnerEye(eye)
    twin.step(eye.look(frames_fn(rng), gaze=A), d_gaze=(0.0, 0.0))
    floor = twin.step(eye.look(frames_fn(rng), gaze=A), d_gaze=(0.0, 0.0))["surprise"]
    fld = InnerEye(eye)
    fld.step(eye.look(frames_fn(rng), gaze=A), d_gaze=(0.0, 0.0))
    B = (A[0] + delta[0], A[1] + delta[1])
    sB = eye.look(frames_fn(rng), gaze=B)
    d = (-float(delta[0]), -float(delta[1]))
    z = np.asarray(sB.z).astype(np.complex64)
    zz = np.abs(z).sum(axis=2)
    ring, spoke, inside, _ = fld._shift_map(d)
    old = (ring < _BAND_EDGES[1]) & np.asarray(sB.seen, dtype=bool) & inside & (zz > 1e-9)
    e = np.abs(z - fld._bare(d)).sum(axis=2)
    old_fovea = float(e[old].sum() / zz[old].sum()) if old.any() else float("nan")   # энергией, как ландшафт
    away = fld.step(sB, d_gaze=(float(delta[0]), float(delta[1])))["surprise"]
    back = fld.step(eye.look(frames_fn(rng), gaze=A),
                    d_gaze=(-float(delta[0]), -float(delta[1])))["surprise"]
    return floor, away, old_fovea, back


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
def scan_behaviour(eye, with_field: bool, seed: int, n_fix: int = 6) -> dict:
    """Скан по сценам `object_chunk_probe`: тем же `saccade`, с полем (путь тракта) или без."""
    bc = BeliefCore()
    fovea = float(eye._ang[1][_BAND_EDGES[1]])              # радиус фовеи, рад — у самой сетчатки
    frames = {(ch, p): scene(ch, *POSES[p], seed=seed * 17 + 7 * p + (1000 if p == 3 else 0))
              for ch in THINGS for p in range(4)}

    def examine(arr):
        fr = eye.frames(arr)
        fld = InnerEye(eye) if with_field else None
        st = {"prev": None}

        def foveate(frame, gz):
            # взгляд приходит долей полукадра — переводится ТЕМ ЖЕ законом, что у `_visual_features`
            g = gaze_px(gz[0] * W * 0.5, gz[1] * H * 0.5, arr.shape, FOV)
            s = eye.look(fr, gaze=g)
            if fld is not None:                                  # фиксация впитывается — путь тракта
                pv = st["prev"]
                fld.step(s, d_gaze=None if pv is None else (g[0] - pv[0], g[1] - pv[1]))
                st["prev"] = g
            return None, 0.0, None

        fx = saccade(arr, foveate, n_fixations=n_fix, frames_obj=fr, sight=eye.look(fr), field=fld)
        acts = [tuple(f["act"]) for f in fx]
        return acts, [eye.look(fr, gaze=g) for g in acts]

    def code(s):
        e = np.asarray(s.env, dtype=float)
        return e / (np.linalg.norm(e) + 1e-9)

    on = stays = rets = n_scan = 0
    train = {}
    tests = {}
    for ch in THINGS:
        for p in range(4):
            acts, views = examine(frames[(ch, p)])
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
            else:
                tests[ch] = [code(s) for s in views]
    # голос — читается ТЕМ ЖЕ рецептом, что `object_chunk_probe` (остаток против погоды, виды врозь)
    wx = np.stack(list(train.values())).mean(0)
    apart = [(ch, bc._project(v - wx)) for (ch, _p, _j), v in train.items()]
    hit = 0
    for ch, cs in tests.items():
        v = [max(apart, key=lambda t: float(np.cos(bc._project(c - wx) - t[1]).mean()))[0] for c in cs]
        hit += int(max(sorted(set(v)), key=v.count) == ch)     # ничья решается порядком, а не хэшем
    n_chosen = n_scan * (n_fix - 1)
    return {"в вещь": on / n_chosen, "стои́т": stays / n_scan, "возвраты": rets / n_scan,
            "голос": hit / len(THINGS)}


def main():
    eye = Eye()
    rec = Recording("carla_full")
    rng = np.random.default_rng(11)
    fr_rec = rec_frames(eye, rec, REC_FRAME)
    pose0 = POSES[0]
    letter = scene(THINGS[0], *pose0, seed=7)
    fr_let = eye.frames(letter)
    A_let, _half = thing_dir(pose0)
    print("=" * 100)
    print("ⓐ ПЕРЕНОС ПО МАСШТАБУ — известный акт, тот же кадр; остаток Σ|z−P|/Σ|z| (1 = пусто, >1 хуже пустого)")
    print("   группы — по отношению ширин ИСТОЧНИК/ЦЕЛЬ под картой сбора, взвешены энергией, как ландшафт;")
    print("   «старая фовея» — клетки, чей источник лежит в фовее прежнего взгляда. «один» — сбор одним")
    print("   источником с q (орган), «суперп» — ⊕ суперпозиция тонких. Полосы цели — поклеточно, как §4")
    scale_table(eye, fr_rec, (0.0, 0.0), f"запись carla_full, кадр {REC_FRAME}, A = прямо (пара ⊕ широкая)")
    scale_table(eye, fr_let, A_let,
                f"буква «{THINGS[0]}» {pose0[0]:.0f}° на фактуре, A = на букве "
                f"({np.degrees(A_let[0]):+.1f}°, {np.degrees(A_let[1]):+.1f}°)")
    print("-" * 100)
    print("ⓑ ВОЗВРАТ A→B→A — неожиданность `step` (кадр с датчиковым шумом σ=2); пол = A→A, память цела")
    return_table(eye, lambda r: rec_frames(eye, rec, REC_FRAME, r), (0.0, 0.0),
                 "запись, A = прямо", rng)
    return_table(eye, lambda r: eye.frames(_noisy(letter, r)), A_let, "буква, A = на букве", rng)
    if os.environ.get("FCP_SKIP", "") != "c":
        print("-" * 100)
        n_seeds = int(os.environ.get("FCP_SEEDS", "3"))
        print(f"ⓒ СКАН — фактурная сцена, вещь 4…12°, 6 фиксаций, {n_seeds} сида × {len(THINGS)} вещей × 4 позы")
        print(f"  {'путь':<34}{'в вещь':>8}{'стои́т/скан':>13}{'возвраты/скан':>15}{'голос':>8}")
        for tag, wf in (("чистая заметность (object_chunk)", False), ("поле — путь тракта", True)):
            rs = [scan_behaviour(eye, wf, seed=k) for k in range(n_seeds)]
            m = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            sd = float(np.std([r["голос"] for r in rs]))
            print(f"  {tag:<34}{m['в вещь']:8.0%}{m['стои́т']:13.2f}{m['возвраты']:15.2f}"
                  f"{m['голос']:7.0%} ±{sd:.0%}")
    print("=" * 100)


if __name__ == "__main__":
    main()
