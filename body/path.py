"""СВОЙ КОНУС — пространство тела в одометрии (`Body.now`: ход — отолиты и поток, поворот — каналы): стоящее и края везёт свой
ход, с глазами и без (пространственное обновление — Duhamel, Colby & Goldberg 1992; препятствие держится, пока ход его везёт —
McVea & Pearson 2006); глаз дописывает, невиданное тает законом картины, на которую не смотрят (`FATIGUE_KEEP`), края —
последнего взгляда. Путь — ВОСПРИЯТИЕ, не решение: поле открытости над своими дугами — стоящее и края в меру прожитой боли;
каждый просвет зовёт взгляд, нога читает дугу, по которой тело идёт, до встречи со стоящим (о линию не тормозят); куда идти,
решает фиксация взгляда, тело поворачивается за головой (цепь звеньев — `body.acts`); ни аргмакса, ни защёлки курса.
ИСХОД АКТА учит смысл края обоими знаками, без учителя; показ учит тем же законом, что своя езда (Gandhi, Pinto & Gupta 2017;
Kahn и др. 2018, 2021); ближнее учит дальнее (Dahlkamp и др. 2006). Путь — в `vision.world`.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from body.witnesses import cells_t, lived
from house.laws import HALF_SATURATED, Meaning


#: ТЕЛО — ±½ высоты глаза вбок, пока источник не объявил кузова; ростом — до глаза
BODY_HALF = 0.5


def body_half(law) -> float:
    """Полуширина тела, высот глаза — закон источника (`half`, м, на `eye_h`); иначе `BODY_HALF`."""
    return float(law["half"]) / float(law["eye_h"]) if law is not None and "half" in law else BODY_HALF


def body_length(law) -> float:
    """Тело за глазами, высот глаза (глаза обернувшейся головы — у зада кузова) — закон источника (`rear`, м); иначе 0."""
    return float(law["rear"]) / float(law["eye_h"]) if law is not None and "rear" in law else 0.0


def body_front(law) -> float:
    """Тело впереди глаз, высот глаза — закон источника (`front`, м); иначе 0."""
    return float(law["front"]) / float(law["eye_h"]) if law is not None and "front" in law else 0.0


#: ДАЛЬ ПОЛЯ ДУГ — четвертями октавы от ближней точки
QUARTERS = 4

#: ЧТЕНИЯ КРАЯ: светлота · энергия · вдоль потока · ближе земли по паре · по ходу · граница сред · линия; смысл находит исход
#:   (`Meaning`: врождённо край закрывает путь наполовину); стоящее не учится — бьёт по физике
READINGS = ("light", "energy", "align", "pair", "motion", "asym", "bar")

#: БЛИЖНЯЯ ТОЧКА — откуда глаз видит землю перед телом, высот глаза (Land & Horwood 1995); ближе — капот
NEAR_POINT = 2.0
#: ПРЕДЕЛ РУЛЯ, 1/высота глаза (радиус 8), выбрано: поле не читает, какая полоса — дорога, и круче путь вёл бы в тротуар
FULL_LOCK = 0.12

#: СВОИ ДУГИ ТЕЛА — кривизны ±`FULL_LOCK`; шаг 0.0025: соседние на горизонте (~30) расходятся ≤ полуширины тела
ARCS = np.linspace(-FULL_LOCK, FULL_LOCK, 2 * int(round(FULL_LOCK / 0.0025)) + 1)


def on_arc(f, s, k, half) -> tuple:
    """ЗАКОН ДУГИ: точки (вперёд · вбок) × дуги кривизны `k` → (длина дуги до точки, в полосе ли `half` впереди)."""
    F, S = np.asarray(f, dtype=float)[:, None], np.asarray(s, dtype=float)[:, None]
    K = np.atleast_1d(np.asarray(k, dtype=float))[None, :]
    flat = np.abs(K) < 1e-9
    R = 1.0 / np.where(flat, 1e-9, K)
    L = np.where(flat, F, np.abs(R) * np.arctan2(F, np.sign(R) * (R - S)))
    band = np.where(flat, np.abs(S) < half, np.abs(np.hypot(F, S - R) - np.abs(R)) < half)
    return L, band & (L > 0.0)


def path_of(stand, edges, now, hor, half, close) -> dict:
    """ОДНО ПОЛЕ НАД СВОИМИ ДУГАМИ, система хода, высот глаза: дуги — не дальше горизонта `hor` и полуоборота; стоящее (вера
    0…1) в полосе тела закрывает дугу, край — в меру прожитой боли (`close` — ожидание боли чтений края). `now` — дуга, по
    которой тело идёт. → {open (доля дуги, по которой иду, до встречи со стоящим: о линию не тормозят) · way (фокус расширения: куда тело идёт, на горизонте —
    той же дали, на которую тело правит) · ways (каждый просвет — пятном взгляду, долей открытого; отдельные просветы не
    усредняются) · lies (дуги × доли дали, для исхода)}."""
    hor = float(hor)
    out = {"open": 1.0, "way": None, "ways": []}
    nb = max(1, int(np.ceil(QUARTERS * np.log2(max(hor, NEAR_POINT) / NEAR_POINT))))
    lo = NEAR_POINT * 2.0 ** (np.arange(nb) / QUARTERS)
    radius = 1.0 / np.where(np.abs(ARCS) > 1e-9, ARCS, 1e-9)
    reach = np.minimum(hor, np.pi * np.abs(radius))                    # не дальше горизонта и полуоборота
    seg = np.clip(np.minimum(lo[None, :] * 2.0 ** (1.0 / QUARTERS), reach[:, None]) - lo[None, :], 0.0, None)   # дуги × доли дали

    def lies(f, sd, w) -> np.ndarray:
        """(дуги × ближняя ⊕ доли дали) — вера самой верной точки доли (одна вещь — одно присутствие)."""
        m = np.zeros((ARCS.size, nb + 1))
        if len(f):
            L, hit = on_arc(f, sd, ARCS, half)
            hit = hit & (L <= reach[None, :])
            b = np.where(L < NEAR_POINT, 0, 1 + np.floor(QUARTERS * np.log2(np.maximum(L, NEAR_POINT) / NEAR_POINT))).astype(int)
            pi, ai = np.nonzero(hit & (b <= nb))
            np.maximum.at(m, (ai, b[pi, ai]), w[pi])
        return m

    def kept(m) -> np.ndarray:
        """Открытая доля пути: каждая доля дали теряет веру лежащего."""
        return np.cumprod(1.0 - m, axis=1)
    ms = lies(stand[:, 0], stand[:, 1], stand[:, 2])
    ks = kept(ms)
    near = edges[:, 0] >= NEAR_POINT
    hurts = close(edges[:, 2:]) if len(edges) else np.zeros(0)                       # ожидание боли у края
    ke = kept(lies(edges[near, 0], edges[near, 1], hurts[near]))
    first = np.minimum(NEAR_POINT, reach) * ks[:, 0]
    stood = (first + (ks[:, 1:] * seg).sum(axis=1)) / hor                 # до встречи со стоящим
    opened = (first + (ks[:, 1:] * ke[:, 1:] * seg).sum(axis=1)) / hor    # ⊕ края в меру прожитой боли

    def aim(w) -> float:
        """Популяционный вектор — кривизна, 1/высота глаза."""
        return float((w * ARCS).sum() / w.sum()) if w.sum() > 0.0 else 0.0

    def toward(k) -> float:
        """Направление дуги `k` на горизонте (не дальше четверти оборота), рад."""
        if abs(k) < 1e-9:
            return 0.0
        L = min(hor, 0.5 * np.pi / abs(k))
        return float(np.arctan2((1.0 - np.cos(L * k)) / k, np.sin(L * k) / k))
    k = float(now)
    out["way"] = toward(k)
    # просветы — связные полосы дуг, открытые сверх обычного; каждый зовёт взгляд своим пятном
    over = np.clip(opened - float(opened.mean()), 0.0, None)
    tot = float(over.sum())
    if tot > 0.0:
        on = over > 0.0
        edges_on = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        for a0, a1 in zip(edges_on[::2], edges_on[1::2]):
            w = np.zeros_like(over)
            w[a0:a1] = over[a0:a1]
            out["ways"].append((toward(aim(w)), float(w.sum()) / tot))
    out["open"] = float(np.interp(k, ARCS, stood))               # нога — по дуге, по которой иду: о линию не тормозят
    out["lies"] = ms
    return out


class Cone:
    """Пространство тела в одометрии и всё, что о нём прожито: `stand` — (X · Y · ниже глаза · когда видели), `edges` — края
    последнего взгляда (X · Y · чтения)."""

    def __init__(self, rt):
        import threading
        self.rt = rt
        self._lock = threading.RLock()  # тонкий такт и взгляд — два потока
        self.stand = np.zeros((0, 4))
        self.edges = np.zeros((0, 2 + len(READINGS)))
        self._stood = None               # стоявшее прошлым шагом, на устройстве
        self._reach = None               # горизонт (`Lived`, окно глаза)
        self._witness = None             # точность хода и глаз ⊕ узор пары
        self._meaning = Meaning(READINGS)  # чем край грозит — прожито исходом акта
        self._lies = None                # (поза, часы, лежащее по дугам, края)
        self._pending = []               # ждут исхода

    def _pose(self) -> "tuple | None":
        """Поза глаз в системе хода (голова назад — глаза у зада кузова) → (x, y, курс)."""
        x, y, h = self.rt.body.now()
        if not self.rt.head.back:
            return x, y, h
        r = body_length(self.rt.law)
        h = h + np.pi
        return x + r * np.cos(h), y + r * np.sin(h), h

    def _clock(self) -> float:
        """Часы тела: всё пространство стареет одним временем."""
        return float(self.rt.body.t_sum)

    @staticmethod
    def _to_travel(X, Y, pose) -> tuple:
        x, y, h = pose
        dx, dy = np.asarray(X, dtype=float) - x, np.asarray(Y, dtype=float) - y
        return dx * np.cos(h) + dy * np.sin(h), -dx * np.sin(h) + dy * np.cos(h)

    @staticmethod
    def _to_world(f, s, pose) -> tuple:
        x, y, h = pose
        f, s = np.asarray(f, dtype=float), np.asarray(s, dtype=float)
        return x + f * np.cos(h) - s * np.sin(h), y + f * np.sin(h) + s * np.cos(h)

    def carried(self) -> np.ndarray:
        """Стоящее в системе хода: (вперёд · вбок · ниже глаза · когда)."""
        pose = self._pose()
        if pose is None or not len(self.stand):
            return np.zeros((0, 4))
        f, s = self._to_travel(self.stand[:, 0], self.stand[:, 1], pose)
        return np.stack([f, s, self.stand[:, 2], self.stand[:, 3]], axis=1)

    def keep(self, stand, edges) -> None:
        """Взгляд дописал стоящее и края (система хода); ближе ближней точки — свежо, пока тело не минует (взгляд не проверит)."""
        with self._lock:
            pose = self._pose()
            if pose is None:
                return
            stand = stand.copy()
            stand[np.hypot(stand[:, 0], stand[:, 1]) < NEAR_POINT, 3] = self._clock()
            X, Y = self._to_world(stand[:, 0], stand[:, 1], pose)
            self.stand = np.stack([X, Y, stand[:, 2], stand[:, 3]], axis=1) if len(stand) else np.zeros((0, 4))
            Xe, Ye = self._to_world(edges[:, 0], edges[:, 1], pose)
            self.edges = np.c_[Xe, Ye, edges[:, 2:]] if len(edges) else np.zeros((0, 2 + len(READINGS)))

    def turned(self) -> None:
        """Голова обернулась: стоявшее и ждущие — заново (замок держит `Head.turn`)."""
        with self._lock:
            if self._stood is not None:
                self._stood.zero_()                              # буфер записи шага — гасится на месте
            self._pending = []

    def outcome(self, hurt: bool, below: bool, still: bool) -> None:
        """ИСХОД АКТА (`Acts.live_frame`) на дуге, пройденной от позы взгляда: прошёл ближнюю долю дали всем собой без боли —
        «прошёл»; боль снизу (`below`) — доли под колёсами; удар о тело краю не урок; боль стоявшего тела (`still`) — не его
        акт, ждущие отпускаются. Края делят событие поровну, боль — за вычетом объяснённой стоящим (Rescorla & Wagner 1972),
        весом |исход − ожидание| (Pearce & Hall 1980)."""
        from vision.look import EVENT_WINDOW_S
        with self._lock:
            pose = self._pose()
            if pose is None or not self._pending:
                return
            if hurt and still:
                self._pending = []
                return
            law = self.rt.law
            front, body = body_front(law), body_length(law)
            ahead, behind = (0.0, body + front) if self.rt.head.back else (front, body)   # глядя назад, глаза у зада
            t, keep = self._clock(), []
            near = NEAR_POINT * 2.0 ** (1.0 / QUARTERS)        # ближняя доля дали
            w = self._meaning.weights()                         # удивление — против ожидания до исхода
            for look in self._pending:
                p0, t0, ms = look[:3]
                f, s = self._to_travel(pose[0], pose[1], p0)
                d = float(np.hypot(f, s))
                if not hurt and d < near + behind:
                    if t - t0 < float(EVENT_WINDOW_S):
                        keep.append(look)
                    continue
                if not f > 0.0:
                    continue                                       # ушло не туда, куда смотрел взгляд
                k = float(2.0 * s / (f * f + s * s))              # кривизна пройденного
                ends = NEAR_POINT * 2.0 ** (np.arange(ms.shape[1]) / QUARTERS)
                starts = np.r_[0.0, ends[:-1]]
                on = np.flatnonzero((starts < d + ahead) & (ends > d - behind) if hurt else starts < near)
                if hurt and not below:
                    continue                                       # удар о тело
                if hurt:                                           # под колёсами
                    on = np.flatnonzero(np.any((starts[:, None] <= np.array([d + ahead, d - behind])[None, :])
                                               & (ends[:, None] > np.array([d + ahead, d - behind])[None, :]), axis=1))
                ps = max((float(np.interp(k, ARCS, ms[:, b])) for b in on), default=0.0)   # стоящее объясняет боль
                pts = look[3]
                L, band = on_arc(pts[:, 0], pts[:, 1], k, body_half(law))
                L, band = L[:, 0], band[:, 0]
                lay = band & np.any((L[:, None] >= starts[on][None, :]) & (L[:, None] < ends[on][None, :]), axis=1)
                if lay.any():
                    self._meaning.learn(pts[lay, 2:], hurt, (1.0 - ps) if hurt else 1.0, w)
            self._pending = keep

    def meaning_to_dict(self) -> dict:
        """Смысл края; переживает сон."""
        return self._meaning.to_dict()

    def meaning_from_dict(self, d: dict) -> None:
        self._meaning.restore(d)

    def tick(self, hor) -> "dict | None":
        """Путь такта (`path_of`) — по дуге, по которой тело идёт (`Acts.arc`)."""
        from house.laws import FATIGUE_KEEP
        with self._lock:
            pose = self._pose()
            if pose is None or not hor:
                return None
            rt = self.rt
            t = self._clock()
            cs = self.carried()
            there = FATIGUE_KEEP ** (np.clip(t - cs[:, 3], 0.0, None) / float(rt.MOMENT_S))
            f, s = self._to_travel(self.edges[:, 0], self.edges[:, 1], pose)
            law = rt.law
            edges = np.c_[f, s, self.edges[:, 2:]]
            out = path_of(np.c_[cs[:, :2], there], edges, rt.acts.arc(), hor, body_half(law), self._meaning.of)
            self._lies = (pose, t, out.pop("lies"), edges)
            return out

    def witness_to_dict(self) -> "dict | None":
        """Свидетели с ключом источника (`Sight.source`); переживают сон."""
        w = self._witness
        if w is None:
            return None
        return {"source": list(w["source"]), "flow": w["flow"].to_list(), "eyes": w["eyes"].to_list(), "D": w["D"].to_list()}

    def witness_from_dict(self, d: dict) -> None:
        # старый ключ (одна острота) не совпадёт — проживутся заново
        key = tuple(d["source"]) if "source" in d else (float(d["acuity"]),)
        w = lived(key, len(d["flow"]))
        w["flow"].restore(d["flow"])
        w["eyes"].restore(d["eyes"])
        w["D"].restore(d["D"])
        self._witness = w

    def cells_args(self, sight, step_s: float, body) -> np.ndarray:
        """Входы `cells_t` (порядок — там); сменилась камера (`Sight.source`) — свидетели заново."""
        rings = int(np.asarray(sight.ecc).size)
        wit = self._witness
        if wit is None or wit["source"] != sight.source or len(wit["flow"]) != rings:
            wit = self._witness = lived(sight.source, rings)
        gear = -1.0 if self.rt.head.back else 1.0                            # глядя назад, пятясь — вперёд
        D = wit["D"].center()
        return np.r_[gear * float(body.flow) * float(step_s), max(float(step_s), 1e-9), 0.0 if D is None or not D > 0.0 else D,
                     body_half(self.rt.law), 1.0 if sight.paired else 0.0, wit["flow"].of(), wit["eyes"].of()]

    def reader(self, shape) -> SimpleNamespace:
        """Читатель клеток записи шага (`cells_t`); стоявшее — буфер на устройстве, его везёт карта шага (`InnerEye._carry`; на
        саккаде — переназначение). → (fn, held)."""
        import torch as _torch
        from house.device import torch_device
        _t, dev = torch_device()
        if self._stood is None or tuple(self._stood.shape) != tuple(shape):
            self._stood = _torch.zeros(tuple(shape), dtype=_torch.bool, device=dev)
        stood = self._stood

        def fn(field, io, q, mu, rot, geo, delta):
            carried = field._carry(stood.double(), rot, geo, delta) >= HALF_SATURATED
            c = field._dev()
            out = cells_t(c, c.fine, q, mu, io.seen, io.disp, io.fuse, carried, io.fz, io.flum, io.fseen, io.args[2:4], io.rargs,
                          int(q.shape[0]))
            stood.copy_(out["stand"])
            row = _torch.cat([_torch.as_tensor(t).reshape(-1).double() for t in
                              (out["stand"], out["fresh"], out["saw_ground"], out["points"], out["loom"],
                               out["anyq"], out["scene"], out["flow_spread"], out["eyes_spread"], out["D"], out["D_ok"],
                               out["reach"])])
            return row, out["lines"].float()
        return SimpleNamespace(fn=fn, held=(stood,))

    def read(self, step_s: float, cells) -> dict:
        with self._lock:
            return self._read(step_s, cells)

    def _read(self, step_s: float, cells) -> dict:
        """ПУТЬ — ЧТЕНИЕ ПОЛЯ: записанное шагом (`cells_t`) → память тела (свидетели, `keep`) и путь (`tick`)."""
        from house.laws import Lived
        from vision.look import EVENT_WINDOW_S
        out = {"loom": None, "open": None, "flow": None, "way": None, "ways": []}
        if cells is None or not step_s > 0.0:
            return out
        row, lines = cells
        fld = self.rt.vision.field()
        r, sp = fld._ecc.size, fld._alpha.size
        n = r * sp
        at = 0

        def take(k):
            nonlocal at
            a = row[at:at + k]
            at += k
            return a
        stand, fresh, saw = (take(n).reshape(r, sp) > 0.5 for _ in range(3))
        points = take(3 * n).reshape(r, sp, 3)
        loom, anyq, scene = take(3)
        flow_spread, eyes_spread = take(r), take(r)
        d_seen, d_ok, reach = take(3)
        wit, t = self._witness, self._clock()
        wit["flow"].live(flow_spread, t)
        wit["eyes"].live(eyes_spread, t)
        if d_ok > 0.5:
            wit["D"].add(float(d_seen), t)
        out["loom"] = None if not anyq > 0.5 else (max(0.0, float(loom)) / step_s if np.isfinite(loom) else 0.0)
        out["flow"] = float(scene) if np.isfinite(scene) else None
        # ГОРИЗОНТ — верхний дециль дали линий (дальняя у точки схода открывает всё), прожитый за окно глаза
        if self._reach is None:
            self._reach = Lived(EVENT_WINDOW_S, 1)                  # с первого взгляда
        e = lines[lines[..., 0] > 0.5]
        if e.size and np.isfinite(reach):
            self._reach.add(float(reach), t)
        from vision.eye import cell_dirs
        px, py = cell_dirs(fld._ecc, fld._alpha)
        x, gam = px - fld._foe[0], fld._foe[1] - py
        carried, cel = self._carry(x, gam, fld._width, saw)
        # свежее стоящее — заново, прежнее — где свежего нет
        kept = np.zeros((0, 4)) if carried is None else carried[~(cel[2] & fresh[cel[0], cel[1]])]
        pts = points[fresh]
        fresh_pts = np.c_[pts, np.full(len(pts), t)] if len(pts) else np.zeros((0, 4))
        er = 1.0 / np.tan(np.clip(e[:, 2], 1e-6, None))
        self.keep(np.r_[fresh_pts, kept], np.c_[er, er * np.tan(e[:, 1]), e[:, 3:10]])
        # путь сразу, до такта рук
        path = self.tick(self._reach.center())
        if path is not None:
            out.update(path)
            # ждёт исхода окно глаза
            tt = self._lies[1]
            self._pending = [p for p in self._pending if tt - p[1] < float(EVENT_WINDOW_S)] + [self._lies]
        return out

    def _carry(self, x, gam, width, saw) -> tuple:
        """СТОЯЩЕЕ ЕДЕТ С МОИМ ХОДОМ (околотелесное пространство — Graziano & Gross 1994…98: держится и у бока, где глаз нет) и
        стоит, пока свидетель не увидит там землю (`saw`). → (вперёд · вбок · ниже глаза; (кольцо, спица, легло ли)) или
        (None, None)."""
        c = self.carried()                                      # увёз мой ход
        if not len(c):
            return None, None
        # держится ближе разворота (`π / FULL_LOCK`) или горизонта, что дальше: обернувшись, тело видит назад короче
        hor = self._reach.center() if self._reach is not None else None
        c = c[np.hypot(c[:, 0], c[:, 1]) < max(float(hor or 0.0), np.pi / FULL_LOCK)]
        if not len(c):
            return None, None
        cx = np.arctan2(c[:, 1], c[:, 0])
        cg = np.arctan2(c[:, 2], np.hypot(c[:, 0], c[:, 1]))              # 4-й столбец — когда
        d = np.hypot(x[None] - cx[:, None, None], gam[None] - cg[:, None, None]).reshape(len(c), -1)
        flat = d.argmin(axis=1)
        r, k = np.unravel_index(flat, x.shape)
        seen = d[np.arange(len(c)), flat] <= width[r]               # легло в клетку взгляда
        keep = ~(seen & saw[r, k])
        c, r, k, seen = c[keep], r[keep], k[keep], seen[keep]
        if not len(c):
            return None, None
        return c, (r, k, seen)                                       # вне взгляда — памятью хода

    def thin(self) -> None:
        """Путь на каждом тонком такте: звенья читают пространство сейчас, не миг взгляда."""
        with self._lock:
            if self.rt.vision.world is None or self._reach is None:
                return
            hor = self._reach.center()
        path = self.tick(hor)
        if path is not None:
            self.rt.vision.world.update(path)
