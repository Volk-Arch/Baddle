"""vision — ЗРЕНИЕ БЕЗ СИМУЛЯТОРА (Игорь 10-25: «зрение, как слова, должно быстро проверяться»; «саккады между фигурами, чтобы
узнавал»): дома-коробки отрисованы парой кадров камеры записи (2048×1152, 90°, база 0.12 м) и входят в настоящий глаз той же
дверью, что запись (`thin` → `see` → `live`). Два мира одних домов одного сида:
  ГАЛЕРЕЯ — тело стоит, перед ним показ: два дома рядом в дешёвом поле глаза (свободный глаз стоя ходит в ±5° от прямо —
            пружина орбиты, «прямо даром»), показ за показом — другие пары; круги — другие пары, даль, шаг тела вбок, свет;
  УЛИЦА   — тело едет кругами по кварталу, дома по обе стороны, четыре правых поворота (рыскание и боковое ускорение
            положительны, как у записи); круги — сдвиг полосы и свет.
Истина — по построению: какой дом под лучом, с которого глаз взял вид (поза камеры ⊕ взгляд глаза в законе оптики
(tg az, tg el, 1)); её знает только судья; глубины организм не получает. Семьи фасадов (окна, полосы, столбцы, клетка) дают
родню — похожие дома; своё у дома — дверь, полоса под крышей, оттенок. Учитель на круге 0 называет дом, пока глаз держит его
`HOLD` кадров (фиксации — копия скачка, что взгляд отдаёт трекеру, `Gaze.now`); на кругах ≥ 1 рот судится по выходу
(`looking_at`). Всё — от сида: мир и организм детерминированы.
Бары (пре-рег. 10-25), в каждом мире: ⓐ на кругах ≥ 1 рот называет своё в ≥ половине встреч с названными домами · ⓑ ложных
имён (неназванный дом назван) ≤ 1 % кадров взгляда на неназванных · ⓒ чужих (названный назван чужим именем) ≤ 1 % кадров
взгляда на названных. Пере-рег. ⓑ ⓒ 10-28 (Игорь: «лес на любых деревьях — нормально»): рот говорит, чьё имя
(`looking_at`: вещи — припоминанием, рода — знакомостью); ложное — имя вещи на неназванном или имя рода чужой семьи
фасада; имя рода своей семьи — верно (печать «родом»); чужое — имя ДРУГОЙ ВЕЩИ на названном. Печать: сколько названо, доля
кадров со взглядом на доме, фиксаций.
"""
from __future__ import annotations

import gc

import numpy as np

from checks import Bar, mouth, runtime

#: камера записи (`carla_live2048`): кадр, поле, оптика тела — закон источника
H, W, FOV = 1152, 2048, 90.0
LAW = {"fov_deg": FOV, "toe": 0.0, "eye_h": 1.5647, "baseline": 0.12, "gravity": 9.81, "pivot": 2.44, "otolith": 1.14}
DT = 0.05                                    # шаг мира — как у записи
FAMILIES = ("окна", "полосы", "столбцы", "клетка")
WORDS = ("дом", "сад", "лес", "мост", "угол", "двор", "куст", "столб", "забор", "окно", "дверь", "крыша")
HOLD = 3
#: свет кругов: сила ⊕ азимут солнца, рад
LAP_SUN = ((1.0, 0.6), (0.82, 1.4), (1.12, -0.4))
#: улица: стороны квартала A × B м, радиус углов, полуширина дороги, отступ домов; ход, м/с; домов на сторону; сдвиг полосы
A_M, B_M, R_M, ROAD_M, SET_M, SPEED = 72.0, 54.0, 8.0, 3.5, 2.0, 9.0
STAND_S, ACC, PER_SIDE, STREET_LAPS = 2.0, 2.0, 3, 2
LAP_LANE = (0.0, 0.9, -0.9)
#: галерея: даль показа по кругам, м; шаг тела вбок, м; щель между домами, м; показ, с; кругов
GAL_DIST, GAL_SIDE, GAL_GAP, SHOW_S, GAL_LAPS = (60.0, 50.0, 70.0), (0.0, 1.0, -1.0), 3.0, 4.0, 3
GAL_X = 500.0                                # галерея — вдали от квартала: вокруг трава


class Houses:
    """Дома сида — облик и размер; где они стоят, решает мир."""

    def __init__(self, seed: int, n: int):
        rng = np.random.default_rng(seed)
        self.size = np.stack([rng.uniform(6.0, 9.0, n), rng.uniform(5.0, 8.0, n), rng.uniform(5.0, 12.0, n)], 1)
        fam = rng.integers(0, len(FAMILIES), size=n)
        base = {f: (rng.uniform(0.35, 0.8, 3), rng.uniform(0.1, 0.5, 3), rng.uniform(1.2, 3.0), rng.uniform(1.2, 3.0))
                for f in range(len(FAMILIES))}
        self.fam = fam
        # родня — семья фасада с её цветами и шагом; своё — сдвиг оттенка и шага, дверь, полоса под крышей
        self.c0 = np.array([np.clip(base[f][0] + rng.normal(0, 0.06, 3), 0, 1) for f in fam])
        self.c1 = np.array([np.clip(base[f][1] + rng.normal(0, 0.06, 3), 0, 1) for f in fam])
        self.p1 = np.array([base[f][2] * rng.uniform(0.85, 1.15) for f in fam])
        self.p2 = np.array([base[f][3] * rng.uniform(0.85, 1.15) for f in fam])
        self.door_s = rng.uniform(1.5, 5.0, n)
        self.door_c = rng.uniform(0.05, 0.9, (n, 3))
        self.roof_c = rng.uniform(0.1, 0.9, (n, 3))
        named = rng.permutation(n)[:min(n // 2, len(WORDS))]
        self.word = {int(k): w for k, w in zip(named, WORDS)}
        self.ground = rng.random((512, 512)).astype(np.float32)
        self.rng = rng


def hit(boxes, o, d):
    """Луч(и) o + t·d → (t ближайшего дома, его номер | −1); `boxes` — строки (дом, x0, x1, y0, y1, h); numpy."""
    o, d = np.asarray(o, float), np.asarray(d, float).reshape(-1, 3)
    best, idx = np.full(len(d), np.inf), np.full(len(d), -1)
    for k, x0, x1, y0, y1, h in boxes:
        lo, hi = np.array([x0, y0, 0.0]), np.array([x1, y1, h])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - o) / d, (hi - o) / d
        tn, tf = np.nanmax(np.minimum(t1, t2), axis=1), np.nanmin(np.maximum(t1, t2), axis=1)
        ok = (tn <= tf) & (tn > 0) & (tn < best)
        best[ok], idx[ok] = tn[ok], int(k)
    return best, idx


class Street:
    """Квартал: дома по обе стороны каждой улицы, путь тела кругами — прямые и правые дуги."""
    road = True

    def __init__(self, seed: int):
        self.segments = []                   # (начало x, y, курс, длина прямой)
        a, b, r = A_M, B_M, R_M
        for (x, y, psi, n) in ((r, 0.0, 0.0, a - 2 * r), (a, r, 0.5 * np.pi, b - 2 * r), (a - r, b, np.pi, a - 2 * r),
                               (0.0, b - r, 1.5 * np.pi, b - 2 * r)):
            self.segments.append((x, y, psi, n))
        self.lap_m = 2 * (a - 2 * r) + 2 * (b - 2 * r) + 2 * np.pi * r
        self.houses = Houses(seed, 4 * 2 * PER_SIDE)
        boxes, k = [], 0
        for (x, y, psi, n) in self.segments:
            fx, fy = np.cos(psi), np.sin(psi)
            rx, ry = -np.sin(psi), np.cos(psi)
            for side in (-1.0, 1.0):
                for i in range(PER_SIDE):
                    w, d, h = self.houses.size[k]
                    s = (i + 0.5) / PER_SIDE * n
                    off = side * (ROAD_M + SET_M + 0.5 * d)
                    cx, cy = x + fx * s + rx * off, y + fy * s + ry * off
                    ex, ey = (w, d) if abs(fx) > 0.5 else (d, w)
                    boxes.append((k, cx - ex / 2, cx + ex / 2, cy - ey / 2, cy + ey / 2, h))
                    k += 1
        self.boxes = np.array(boxes)

    def pose(self, s: float, lane: float):
        """Путь длиной `s` м от старта (кругами) → (x, y, курс): прямые и правые дуги радиуса `R_M`."""
        s = float(s) % self.lap_m
        r = R_M
        for (x, y, psi, n) in self.segments:
            fx, fy = np.cos(psi), np.sin(psi)
            if s <= n:
                px, py, p = x + fx * s, y + fy * s, psi
                break
            s -= n
            if s <= 0.5 * np.pi * r:
                ex, ey = x + fx * n, y + fy * n
                cx, cy = ex - np.sin(psi) * r, ey + np.cos(psi) * r          # центр — справа
                p = psi + s / r
                px, py = cx + r * np.sin(p), cy - r * np.cos(p)
                break
            s -= 0.5 * np.pi * r
        return px - np.sin(p) * lane, py + np.cos(p) * lane, p

    def script(self):
        """Тело кругами: просыпается стоя, разгон до хода. → по кадру (круг, x, y, курс, ускорение, ход, дома)."""
        t, s, v = 0.0, 0.0, 0.0
        while int(s // self.lap_m) < STREET_LAPS:
            lap = int(s // self.lap_m)
            a = 0.0 if t < STAND_S or v >= SPEED else ACC
            v = min(SPEED, v + a * DT)
            x, y, psi = self.pose(s, LAP_LANE[lap])
            yield lap, x, y, psi, a, v, self.boxes
            s += v * DT
            t += DT


class Gallery:
    """Тело стоит; показ — два дома рядом прямо перед ним; круг — все дома парами, круги — другие пары, даль, шаг, свет."""
    road = False

    def __init__(self, seed: int):
        self.houses = Houses(seed, 12)
        rng = self.houses.rng
        self.shows = []                      # по кругу: [(левый, правый)]
        for _lap in range(GAL_LAPS):
            p = rng.permutation(len(self.houses.fam))
            self.shows.append([(int(p[i]), int(p[i + 1])) for i in range(0, len(p), 2)])

    def boxes(self, lap: int, pair) -> np.ndarray:
        """Пара показа: фасады к телу, щель `GAL_GAP` между домами, даль круга."""
        x0 = GAL_X + GAL_DIST[lap]
        (wl, dl, hl), (wr, dr, hr) = (self.houses.size[k] for k in pair)
        return np.array([(pair[0], x0, x0 + dl, -wl - 0.5 * GAL_GAP, -0.5 * GAL_GAP, hl),
                         (pair[1], x0, x0 + dr, 0.5 * GAL_GAP, wr + 0.5 * GAL_GAP, hr)])

    def script(self):
        """Тело стоит, показ за показом. → по кадру (круг, x, y, курс, ускорение, ход, дома)."""
        for lap, pairs in enumerate(self.shows):
            for pair in pairs:
                b = self.boxes(lap, pair)
                for _f in range(int(round(SHOW_S / DT))):
                    yield lap, GAL_X, GAL_SIDE[lap], 0.0, 0.0, 0.0, b


class Camera:
    """Пара кадров дырочной камеры записи на устройстве: дома, земля (дорога, тротуар, трава), небо."""

    def __init__(self, world):
        from house.device import torch_device
        torch, dev = torch_device()
        self.torch, self.dev, self.world = torch, dev, world
        f = 0.5 * W / np.tan(np.radians(FOV) / 2)
        c = (torch.arange(W, device=dev, dtype=torch.float32) + 0.5 - W / 2) / f
        r = (torch.arange(H, device=dev, dtype=torch.float32) + 0.5 - H / 2) / f
        self.u, self.v = c[None, :].expand(H, W).reshape(-1), (-r)[:, None].expand(H, W).reshape(-1)
        T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)     # noqa: E731
        hs = world.houses
        self.c0, self.c1, self.p1, self.p2 = T(hs.c0), T(hs.c1), T(hs.p1), T(hs.p2)
        self.door_s, self.door_c, self.roof_c = T(hs.door_s), T(hs.door_c), T(hs.roof_c)
        self.fam = torch.as_tensor(hs.fam, device=dev)
        self.ground = T(hs.ground)

    def frame(self, x, y, psi, right_m, boxes, light, sun, seed: int):
        """Кадр глаза в (x, y) с курсом `psi`, сдвинутого вправо на `right_m` (правый глаз — база). → uint8 (H, W, 3)."""
        torch = self.torch
        fx, fy, rx, ry = np.cos(psi), np.sin(psi), -np.sin(psi), np.cos(psi)
        ox, oy, oz = x + rx * right_m, y + ry * right_m, LAW["eye_h"]
        dx, dy, dz = fx + self.u * rx, fy + self.u * ry, self.v
        n = dx.numel()
        best = torch.full((n,), float("inf"), device=self.dev)
        box = torch.full((n,), -1, dtype=torch.long, device=self.dev)
        face_x = torch.zeros(n, dtype=torch.bool, device=self.dev)
        lo = torch.zeros((len(boxes), 5), device=self.dev)
        eps = 1e-9
        for j, (k, x0, x1, y0, y1, h) in enumerate(boxes):
            cx, cy = 0.5 * (x0 + x1) - ox, 0.5 * (y0 + y1) - oy
            if cx * cx + cy * cy > 90.0 ** 2 or cx * fx + cy * fy < -8.0:       # далеко или позади — не в кадре
                continue
            lo[j] = torch.tensor([x0, x1, y0, y1, h], device=self.dev)
            tx1, tx2 = (x0 - ox) / (dx + eps), (x1 - ox) / (dx + eps)
            ty1, ty2 = (y0 - oy) / (dy + eps), (y1 - oy) / (dy + eps)
            tz1, tz2 = (0.0 - oz) / (dz + eps), (h - oz) / (dz + eps)
            ax, ay = torch.minimum(tx1, tx2), torch.minimum(ty1, ty2)
            tn = torch.maximum(torch.maximum(ax, ay), torch.minimum(tz1, tz2))
            tf = torch.minimum(torch.minimum(torch.maximum(tx1, tx2), torch.maximum(ty1, ty2)), torch.maximum(tz1, tz2))
            ok = (tn <= tf) & (tn > 0) & (tn < best)
            best = torch.where(ok, tn, best)
            box = torch.where(ok, torch.full_like(box, j), box)
            face_x = torch.where(ok, ax >= ay, face_x)
        rgb = torch.empty((n, 3), device=self.dev)
        # небо
        rgb[:] = torch.stack([0.85 - 0.4 * dz.clamp(0, 1), 0.88 - 0.28 * dz.clamp(0, 1), 0.92 - 0.07 * dz.clamp(0, 1)], 1)
        # земля: у улицы — дорога и тротуар по скруглённому прямоугольнику квартала, иначе трава
        tg = torch.where(dz < 0, -oz / torch.clamp(dz, max=-eps), torch.full_like(dz, float("inf")))
        gr = (tg < best) & (dz < 0)
        gx, gy = ox + tg[gr] * dx[gr], oy + tg[gr] * dy[gr]
        noise = self.ground[(gx / 0.25).long() % 512, (gy / 0.25).long() % 512]
        grass = torch.tensor([0.33, 0.45, 0.28], device=self.dev)
        if self.world.road:
            q0 = (gx - A_M / 2).abs() - (A_M / 2 - R_M)
            q1 = (gy - B_M / 2).abs() - (B_M / 2 - R_M)
            sd = (torch.sqrt(q0.clamp(min=0) ** 2 + q1.clamp(min=0) ** 2) + torch.maximum(q0, q1).clamp(max=0) - R_M).abs()
            road, walk = sd < ROAD_M, (sd >= ROAD_M) & (sd < ROAD_M + 1.6)
            base = torch.where(road[:, None], torch.tensor([0.28, 0.28, 0.30], device=self.dev),
                               torch.where(walk[:, None], torch.tensor([0.58, 0.57, 0.55], device=self.dev), grass))
        else:
            base = grass.expand(int(gr.sum()), 3)
        rgb[gr] = (base * (0.85 + 0.3 * noise[:, None])) * light
        # дома
        hb = box >= 0
        j = box[hb]
        k = torch.as_tensor(np.asarray([b[0] for b in boxes], dtype=np.int64), device=self.dev)[j]
        t = best[hb]
        hx, hy, hz = ox + t * dx[hb], oy + t * dy[hb], oz + t * dz[hb]
        fxm = face_x[hb]
        Bk = lo[j]
        s = torch.where(fxm, hy - Bk[:, 2], hx - Bk[:, 0])
        p1, p2, fam = self.p1[k], self.p2[k], self.fam[k]
        a1, a2 = torch.frac(s / p1), torch.frac(hz / p2)
        win = (a1 > 0.25) & (a1 < 0.75) & (a2 > 0.35) & (a2 < 0.8) & (hz > 1.0)
        chk = ((torch.floor(s / p1) + torch.floor(hz / p2)) % 2) == 0
        alt = torch.where(fam == 0, win, torch.where(fam == 1, a2 < 0.5, torch.where(fam == 2, a1 < 0.5, chk)))
        col = torch.where(alt[:, None], self.c1[k], self.c0[k])
        door = ((s - self.door_s[k]).abs() < 0.6) & (hz < 2.1)
        col = torch.where(door[:, None], self.door_c[k], col)
        col = torch.where((hz > Bk[:, 4] - 0.6)[:, None], self.roof_c[k], col)
        # свет: грань к солнцу ярче
        nx = torch.where(fxm, torch.sign(hx - (Bk[:, 0] + Bk[:, 1]) / 2), torch.zeros_like(hx))
        ny = torch.where(fxm, torch.zeros_like(hy), torch.sign(hy - (Bk[:, 2] + Bk[:, 3]) / 2))
        lam = (0.55 + 0.45 * (nx * np.cos(sun) + ny * np.sin(sun)).clamp(min=0))
        tex = torch.frac(torch.sin(s * 12.9898 + hz * 78.233 + k.float() * 37.719) * 43758.5453)
        rgb[hb] = col * (lam * light)[:, None] * (0.92 + 0.16 * tex[:, None])
        gen = torch.Generator(device=self.dev).manual_seed(int(seed))
        rgb = rgb + torch.randn(rgb.shape, generator=gen, device=self.dev) * (1.5 / 255.0)
        return (rgb.clamp(0, 1) * 255).to(torch.uint8).reshape(H, W, 3).cpu().numpy()


# ── жизнь ──
def _life(world, seed: int, watch=None) -> dict:
    """Жизнь организма в мире `world` по его сценарию тела; учитель на круге 0. → строки кадров и названное."""
    import speech.conversation as chat
    from checks import pin
    pin()
    rt = runtime()
    cam = Camera(world)
    words = world.houses.word
    fix = [0]
    look = rt.gaze.now

    def now_(*a, **kw):
        out = look(*a, **kw)
        fix[0] += int(out[2])
        return out
    rt.gaze.now = now_

    run = {"fix": None, "n": 0, "truth": None}
    taught, rows, psi_prev, t = {}, [], None, 0.0
    for k, (lap, x, y, psi, a, v, boxes) in enumerate(world.script()):
        light, sun = LAP_SUN[lap]
        yaw_rate = 0.0 if psi_prev is None else ((psi - psi_prev + np.pi) % (2 * np.pi) - np.pi) / DT
        psi_prev = psi
        law = dict(LAW, g_lon=a, g_lat=v * yaw_rate, yaw_rate=yaw_rate, t=t)
        left = cam.frame(x, y, psi, 0.0, boxes, light, sun, seed * 1_000_003 + 2 * k)
        right = cam.frame(x, y, psi, LAW["baseline"], boxes, light, sun, seed * 1_000_003 + 2 * k + 1)
        rt.thin(law, False, DT)
        rt.see(left, right, law, DT)
        rt.live(DT)
        eye = rt.gaze.eye
        truth = None
        if eye is not None:
            fx, fy, rx, ry = np.cos(psi), np.sin(psi), -np.sin(psi), np.cos(psi)
            ta, te = np.tan(float(eye[0])), np.tan(float(eye[1]))
            _t, idx = hit(boxes, np.array([x, y, LAW["eye_h"]]), np.array([fx + ta * rx, fy + ta * ry, te]))
            truth = int(idx[0]) if idx[0] >= 0 else None
        if fix[0] == run["fix"] and truth == run["truth"]:
            run["n"] += 1
        else:
            run.update(fix=fix[0], n=1, truth=truth)
        said, _az, item = rt.thing.looking_at(rt.law)
        if watch is not None:
            watch(k, lap, left, eye, truth, said)
        if lap == 0 and truth in words and truth not in taught and run["n"] >= HOLD:
            chat.read_into_field(rt, words[truth], "user_message")
            rt.hear_out()
            taught[truth] = k
        rows.append((k, lap, fix[0], truth, said, item))
        t += DT
    return {"rows": rows, "word": words, "taught": taught, "fam": world.houses.fam}


def _judge(life: dict) -> dict:
    rows = life["rows"]
    named = {h: w for h, w in life["word"].items() if h in life["taught"]}
    owner = {w: h for h, w in named.items()}                       # слово → дом, чьё оно (истина судьи)
    fam = life["fam"]
    out = {"enc": 0, "own": 0, "named_frames": 0, "foreign_frames": 0, "unnamed_frames": 0, "false": 0, "kind": 0,
           "on_house": 0, "frames": 0, "fixations": len({(r[1], r[2]) for r in rows if r[1] >= 1}), "taught": len(named)}
    by_fix: dict = {}
    for k, lap, fx, truth, said, item in rows:
        if lap < 1:
            continue
        out["frames"] += 1
        if truth is None:
            continue
        out["on_house"] += 1
        if truth in named:
            out["named_frames"] += 1
            out["foreign_frames"] += int(said is not None and said != named[truth] and item)
            by_fix.setdefault((lap, fx, truth), []).append(said)
        else:
            out["unnamed_frames"] += 1
            if said is not None:
                kin = not item and said in owner and int(fam[owner[said]]) == int(fam[truth])
                out["kind"] += int(kin)
                out["false"] += int(not kin)
    for (lap, fx, truth), said in by_fix.items():
        if len(said) >= HOLD:
            out["enc"] += 1
            out["own"] += int(named[truth] in said)
    return out


def _bars(title: str, res: dict) -> list:
    own = " · ".join(f"{r['own']}/{r['enc']}" for r in res.values())
    false = " · ".join(f"{r['false']}/{r['unnamed_frames']} (родом {r['kind']})" for r in res.values())
    foreign = " · ".join(f"{r['foreign_frames']}/{r['named_frames']}" for r in res.values())
    seen = " · ".join(f"{r['on_house'] / max(1, r['frames']):.0%} ({r['fixations']} фикс.)" for r in res.values())
    taught = " · ".join(f"{r['taught']}" for r in res.values())
    return [Bar(f"{title}: учитель назвал домов на круге 0 (сиды {', '.join(map(str, res))})", taught, "", None),
            Bar(f"{title}: круги ≥ 1 — взгляд на доме, кадров (фиксаций)", seen, "", None),
            Bar(f"{title} ⓐ своё в ≥ половине встреч с названными", own, "≥ ½ везде",
                all(r["enc"] > 0 and r["own"] >= 0.5 * r["enc"] for r in res.values())),
            Bar(f"{title} ⓑ ложных имён на неназванных, кадров", false, "≤ 1% везде",
                all(r["false"] <= 0.01 * max(1, r["unnamed_frames"]) for r in res.values())),
            Bar(f"{title} ⓒ чужих имён на названных, кадров", foreign, "≤ 1% везде",
                all(r["foreign_frames"] <= 0.01 * max(1, r["named_frames"]) for r in res.values()))]


def run(ctx) -> list:
    if not mouth():
        return [Bar("зрение без симулятора", "рта нет — пропущено", "", None)]
    bars = []
    for title, kind, seeds in (("галерея", Gallery, (1, 2, 3)), ("улица", Street, (1,))):
        res = {}
        for seed in seeds:
            res[seed] = _judge(_life(kind(seed), seed))
            gc.collect()
        bars += _bars(title, res)
    return bars
