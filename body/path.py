"""СВОЙ КОНУС — пространство тела в одометрии (`Body.now`: ход — отолиты и поток, поворот — каналы): стоящее и края везёт свой
ход, с глазами и без (пространственное обновление — Duhamel, Colby & Goldberg 1992; препятствие держится, пока ход его везёт —
McVea & Pearson 2006); глаз дописывает, невиданное тает законом картины, на которую не смотрят (`FATIGUE_KEEP`), края —
последнего взгляда. СВОЙ КУРС — кривизна своей дуги, фиксация законом взгляда (тектум — одна карта глазу и телу); ни аргмакса.
ИСХОД АКТА учит смысл края обоими знаками, без учителя; показ учит тем же законом, что своя езда (Gandhi, Pinto & Gupta 2017;
Kahn и др. 2018, 2021); ближнее учит дальнее (Dahlkamp и др. 2006). Путь — в `vision.world`.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from body.witnesses import cells_t, lived
from house.laws import HALF_SATURATED


#: ТЕЛО — ±½ высоты глаза вбок, пока источник не объявил кузова; ±1 сверх тела — полоса призраков у пути; ростом — до глаза
BODY_HALF, LANE_HALF = 0.5, 1.0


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
READINGS = ("light", "energy", "align", "pair", "motion", "asym", "bar")
#: ВРОЖДЁННЫЙ СМЫСЛ КРАЯ — Rescorla–Wagner (1972) в пределе, наименьшие квадраты боли на чтения; врождённо край закрывает путь
#:   наполовину (одно наблюдение на признак); стоящее не учится — бьёт по физике
INNATE = (np.eye(len(READINGS) + 1), np.r_[HALF_SATURATED, np.zeros(len(READINGS))])

#: БЛИЖНЯЯ ТОЧКА — откуда глаз видит землю перед телом, высот глаза (Land & Horwood 1995); ближе — капот
NEAR_POINT = 2.0
#: ПРЕДЕЛ РУЛЯ, 1/высота глаза (радиус 8), выбрано: поле не читает, какая полоса — дорога, и круче путь вёл бы в тротуар
FULL_LOCK = 0.12

#: СВОИ ДУГИ ТЕЛА — кривизны ±`FULL_LOCK`; шаг 0.0025: соседние на горизонте (~30) расходятся ≤ полуширины тела
ARCS = np.linspace(-FULL_LOCK, FULL_LOCK, 2 * int(round(FULL_LOCK / 0.0025)) + 1)


def _along(f, s, k, half) -> tuple:
    """Закон `on_arc` для одной дуги кривизны `k`: точки (вперёд · вбок) → (длина дуги до них, в полосе ли `half`)."""
    f, s = np.asarray(f, dtype=float), np.asarray(s, dtype=float)
    if abs(k) < 1e-9:
        return f, (np.abs(s) < half) & (f > 0.0)
    R = 1.0 / k
    L = abs(R) * np.arctan2(f, np.sign(R) * (R - s))
    return L, (np.abs(np.hypot(f, s - R) - abs(R)) < half) & (L > 0.0)


def path_of(stand, edges, course, build, relax, hor, half, length, close) -> dict:
    """ОДНО ПОЛЕ НАД СВОИМИ ДУГАМИ, система хода, высот глаза: дуги — не дальше горизонта `hor` и полуоборота; стоящее (вера
    0…1) в полосе тела закрывает дугу, край — в меру прожитой боли (`close`, свободный член первым). `course` — кривизна
    прошлого такта, `build` — накопленное по дугам, `relax` — доля мига, `length` — тело за глазами. → {open (ногам — только
    стоящее, по дуге курса) · away (нет места развороту: свободный путь короче радиуса полного руля) · behind (то же позади
    тела) · ask · way · ways · shut · course · build · lies (дуги × доли дали, для исхода)}."""
    from vision.eye import EYE_REST_DEG
    hor = float(hor)
    out = {"open": 1.0, "away": 0.0, "behind": 0.0, "ask": None, "way": None, "ways": [], "shut": float("nan"),
           "course": float(course), "build": build}
    nb = max(1, int(np.ceil(QUARTERS * np.log2(max(hor, NEAR_POINT) / NEAR_POINT))))
    lo = NEAR_POINT * 2.0 ** (np.arange(nb) / QUARTERS)
    radius = 1.0 / np.where(np.abs(ARCS) > 1e-9, ARCS, 1e-9)
    reach = np.minimum(hor, np.pi * np.abs(radius))                    # не дальше горизонта и полуоборота
    seg = np.clip(np.minimum(lo[None, :] * 2.0 ** (1.0 / QUARTERS), reach[:, None]) - lo[None, :], 0.0, None)   # дуги × доли дали

    def on_arc(f, sd) -> tuple:
        """(точки × дуги) → (в полосе ли, длина дуги)."""
        F, S, R = f[:, None], sd[:, None], radius[None, :]
        flat = np.abs(ARCS)[None, :] < 1e-9
        ang = np.arctan2(F, np.sign(R) * (R - S))
        L = np.where(flat, F, np.abs(R) * ang)
        band = np.where(flat, np.abs(S) < half, np.abs(np.hypot(F, S - R) - np.abs(R)) < half)
        return band & (L > 0.0) & (L <= reach[None, :]), L

    def lies(f, sd, w) -> np.ndarray:
        """(дуги × ближняя ⊕ доли дали) — вера самой верной точки доли (одна вещь — одно присутствие)."""
        m = np.zeros((ARCS.size, nb + 1))
        if len(f):
            hit, L = on_arc(f, sd)
            b = np.where(L < NEAR_POINT, 0, 1 + np.floor(QUARTERS * np.log2(np.maximum(L, NEAR_POINT) / NEAR_POINT))).astype(int)
            pi, ai = np.nonzero(hit & (b <= nb))
            np.maximum.at(m, (ai, b[pi, ai]), w[pi])
        return m

    def kept(m, c) -> np.ndarray:
        """Открытая доля пути: каждая доля дали теряет `c` веры лежащего."""
        return np.cumprod(1.0 - c * m, axis=1)

    def free_of(k) -> np.ndarray:
        """Сколько своей дуги свободно, высот глаза."""
        return np.minimum(NEAR_POINT, reach) * k[:, 0] + (k[:, 1:] * seg).sum(axis=1)
    sf, ss, sw = stand[:, 0], stand[:, 1], stand[:, 2]
    ms = lies(sf, ss, sw)
    ks = kept(ms, 1.0)
    er = edges[:, 0]
    near = er >= NEAR_POINT
    hurts = np.clip(np.c_[np.ones(len(edges)), edges[:, 2:]] @ close, 0.0, 1.0)     # ожидание боли у края
    ke = kept(lies(edges[near, 0], edges[near, 1], hurts[near]), 1.0)
    opened = (np.minimum(NEAR_POINT, reach) * ks[:, 0] + (ks[:, 1:] * ke[:, 1:] * seg).sum(axis=1)) / hor
    free = free_of(ks)
    bump = free / hor

    def aim(w) -> float:
        """Популяционный вектор — кривизна, 1/высота глаза."""
        return float((w * ARCS).sum() / w.sum()) if w.sum() > 0.0 else 0.0

    def toward(k) -> float:
        """Направление дуги `k` там, куда ложится взгляд в покое, рад."""
        if abs(k) < 1e-9:
            return 0.0
        L = min(1.0 / np.tan(np.radians(EYE_REST_DEG)), 0.5 * np.pi / abs(k))
        return float(np.arctan2((1.0 - np.cos(L * k)) / k, np.sin(L * k) / k))
    # СВОЙ КУРС — фиксация законом взгляда (`colliculus.gaze_process`): бассейн — дуги, расходящиеся со своей не больше
    #   полуширины тела у ближней точки; курс скользит за открытым (бассейн свободен — за всем полем, закрыт — внутри); вне
    #   бассейна копится открытое сверх держимого в меру закрытости, накопленное сверх обычного переводит курс в популяционный
    #   вектор — решение, оно держится, пока бассейн открыт. «Прямо» — покой рук, не путь
    over = np.clip(opened - float(opened.mean()), 0.0, None)
    c = float(course)
    wide = 2.0 * np.sin(np.arctan(half / NEAR_POINT)) / hor
    near_c = np.exp(-0.5 * ((ARCS - c) / wide) ** 2)
    hold = float((over * near_c).sum() / near_c.sum())
    excess = np.clip(over - hold, 0.0, None) * (1.0 - near_c)
    shut = 1.0 - float((bump * near_c).sum() / near_c.sum())
    build = build + float(relax) * (shut * excess - build)
    fire = np.clip(build - float(over.mean()), 0.0, None)
    track = over * near_c ** shut
    if float(fire.sum()) > 0.0:
        c, build = aim(fire), np.zeros_like(build)
    elif float(track.sum()) > 1e-12:
        c = c + float(relax) * (aim(track) - c)
    out["course"], out["build"], out["shut"] = c, build, shut
    near_c = np.exp(-0.5 * ((ARCS - c) / wide) ** 2)
    out["ask"] = c                                              # уже в своих пределах
    out["way"] = toward(c)
    # прочие просветы — взгляду, по обе стороны вне бассейна
    tot = float(over.sum())
    for side in (ARCS < c, ARCS > c):
        w = over * (1.0 - near_c) * side
        if tot > 0.0 and float(w.sum()) > 0.0:
            out["ways"].append((toward(aim(w)), HALF_SATURATED * float(w.sum()) / tot))
    out["open"] = float(np.interp(c, ARCS, bump))                # ноги — по дуге курса
    out["away"] = 1.0 - min(1.0, float(free.max()) * FULL_LOCK)
    out["behind"] = 1.0 - min(1.0, float(free_of(kept(lies(-(sf + length), -ss, sw), 1.0)).max()) * FULL_LOCK)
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
        self._course = None              # (кривизна, накопленное, часы тела)
        self._stood = None               # стоявшее прошлым шагом, на устройстве
        self._reach = None               # горизонт (`Lived`, окно глаза)
        self._witness = None             # точность хода и глаз ⊕ узор пары
        self._meaning = tuple(a.copy() for a in INNATE)   # (Σ чтений чтения, Σ боли чтения)
        self._lies = None                # (поза, часы, лежащее по дугам, края)
        self._pending = []               # ждут исхода

    def _pose(self) -> "tuple | None":
        """Поза глаз в системе хода (голова назад — глаза у зада кузова) → (x, y, курс) или None."""
        vs = self.rt._video_stream
        if vs is None or vs.body is None:
            return None
        x, y, h = vs.body.now()
        if not self.rt.vision._back:
            return x, y, h
        r = body_length(vs._depth_law)
        h = h + np.pi
        return x + r * np.cos(h), y + r * np.sin(h), h

    def _clock(self) -> float:
        """Часы тела (без тела — кадра): всё пространство стареет одним временем."""
        vs = self.rt._video_stream
        return float(vs.body.t_sum) if vs is not None and vs.body is not None else float(self.rt.vision.when)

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
        """Голова обернулась: курс, стоявшее и ждущие — заново (замок держит `Vision.world_step`)."""
        with self._lock:
            self._course = None
            if self._stood is not None:
                self._stood.zero_()                              # буфер записи шага — гасится на месте
            self._pending = []

    def weights(self) -> np.ndarray:
        """Веса смысла края (свободный член первым) — наименьшие квадраты боли на чтения."""
        A, z = self._meaning
        return np.linalg.solve(A, z)

    def outcome(self, hurt: bool, below: bool, still: bool) -> None:
        """ИСХОД АКТА (`Wheel.live_frame`) на дуге, пройденной от позы взгляда: прошёл ближнюю долю дали всем собой без боли —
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
            law = self.rt._video_stream._depth_law
            front, body = body_front(law), body_length(law)
            ahead, behind = (0.0, body + front) if self.rt.vision._back else (front, body)   # глядя назад, глаза у зада
            t, keep = self._clock(), []
            near = NEAR_POINT * 2.0 ** (1.0 / QUARTERS)        # ближняя доля дали
            w = self.weights()                                  # до исхода — мера удивления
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
                L, band = _along(pts[:, 0], pts[:, 1], k, body_half(law))
                lay = band & np.any((L[:, None] >= starts[on][None, :]) & (L[:, None] < ends[on][None, :]), axis=1)
                if lay.any():
                    r = np.c_[np.ones(int(lay.sum())), pts[lay, 2:]]
                    y = 1.0 if hurt else 0.0
                    surprise = abs(y - float(np.clip(r @ w, 0.0, 1.0).mean()))
                    wt = surprise * ((1.0 - ps) if hurt else 1.0) / float(lay.sum())
                    A, z = self._meaning
                    self._meaning = (A + wt * (r.T @ r), z + wt * y * r.sum(axis=0))
            self._pending = keep

    def meaning_to_dict(self) -> dict:
        """Смысл края; переживает сон."""
        A, z = self._meaning
        return {"readings": list(READINGS), "A": A.tolist(), "z": z.tolist()}

    def meaning_from_dict(self, d: dict) -> None:
        if list(d["readings"]) != list(READINGS):
            raise ValueError(f"смысл края прожит другими чтениями: {d['readings']} против {list(READINGS)}")
        self._meaning = (np.asarray(d["A"], dtype=float), np.asarray(d["z"], dtype=float))

    def tick(self, hor) -> "dict | None":
        """Путь такта (`path_of`); курс оседает по часам тела за миг, часы назад — заново."""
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
            course, relax, build = 0.0, 1.0, np.zeros(ARCS.size)
            if self._course is not None and t >= self._course[2]:
                course, build, t0 = self._course                 # курс телу свой, его не везут
                relax = min(1.0, (t - t0) / float(rt.MOMENT_S))
            law = rt._video_stream._depth_law
            edges = np.c_[f, s, self.edges[:, 2:]]
            out = path_of(np.c_[cs[:, :2], there], edges, course, build, relax, hor, body_half(law), body_length(law),
                          self.weights())
            self._course = (out["course"], out["build"], t)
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

    def cells_args(self, sight, took, step_s: float, body) -> np.ndarray:
        """Входы `cells_t` (порядок — там); сменилась камера (`Sight.source`) — свидетели заново."""
        from vision.eye import default_eye
        rings = int(np.asarray(sight.ecc).size)
        wit = self._witness
        if wit is None or wit["source"] != sight.source or len(wit["flow"]) != rings:
            wit = self._witness = lived(sight.source, rings)
        gear = -1.0 if self.rt.vision._back else 1.0                            # глядя назад, пятясь — вперёд
        D = wit["D"].center()
        reach = None if self._reach is None else self._reach.center()
        vs = self.rt._video_stream
        return np.r_[gear * float(body.flow) * float(step_s), max(float(step_s), 1e-9), 0.0 if D is None or not D > 0.0 else D,
                     body_half(vs._depth_law if vs is not None else None), float(took[0]) if took is not None else 0.0,
                     np.inf if reach is None else reach, 1.0 if sight.paired else 0.0, float(default_eye().thf),
                     wit["flow"].of(), wit["eyes"].of()]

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
                              (out["stand"], out["fresh"], out["saw_ground"], out["ghost"], out["points"], out["loom"],
                               out["anyq"], out["scene"], out["flow_spread"], out["eyes_spread"], out["D"], out["D_ok"],
                               out["reach"])])
            return row, out["lines"].float()
        return SimpleNamespace(fn=fn, held=(stood,))

    def read(self, sight, took, step_s: float, body, cells) -> dict:
        with self._lock:
            return self._read(sight, took, step_s, body, cells)

    def _read(self, sight, took, step_s: float, body, cells) -> dict:
        """ПУТЬ — ЧТЕНИЕ ПОЛЯ: записанное шагом (`cells_t`) → память тела (свидетели, `keep`) и путь (`tick`); `ground` — ход
        тела всегда."""
        from house.laws import Lived
        from vision.look import EVENT_WINDOW_S
        out = {"loom": None, "open": None, "away": None, "behind": None, "flow": None, "ground": float(body.flow), "way": None,
               "ways": [], "ghost": None, "ask": None, "shut": float("nan")}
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
        stand, fresh, saw, ghost = (take(n).reshape(r, sp) > 0.5 for _ in range(4))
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
        out["ghost"] = ghost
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
        out["ground"] = float(body.flow)           # 1/с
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
