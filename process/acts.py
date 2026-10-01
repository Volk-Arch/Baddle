"""ЧТО ДЕЛАЕТ МОЙ АКТ — ответ мира на свои акты, членами и рёбрами общего ядра (роадмап VII: 71 · 72; `docs/acts.ru.md`).

Акт — ПОВОРОТ ПОЛЯ: код акта ξ = Σ x·β по звеньям (дробная степень FHRR — у каждого звена свой базовый вектор фаз, значение
звена — его степень). Вид, в котором акт начат, повёрнутый актом (вид ⊛ ξ), — СИТУАЦИЯ АКТА; мир отвечает на неё исходом. Вид —
чтение глаза: ЧТО там, куда смотрю (мелкие клетки в пределах фовеи от взгляда, собранные: энергия по ориентациям в меру телесного
угла ⊕ цвет — вид не зависит от того, где на сетчатке его читать).

ДВА ЧТЕНИЯ ДОМА, ничего своего: всякий акт — свой ЭПИЗОД, член ядра с фазами своей ситуации, и рёбра от него к узлам ИСХОДОВ, на
каждый завершённый акт (темп поля: закон окна): ЗНАЮ (счёт), НИЧЕГО (мир не ответил: у места акта стоячее поле объяснило вид),
УДАР и СЛАДКОЕ мира; доля исхода — вес ребра в весе счёта. Ситуация читается посадкой к ближайшему эпизоду и его кластеру,
знакомость — сходство с ним над полом сходства (обычное сходство разных мест одного вида). Хорошо и плохо — только мир.
Эпизоды, а не наложение в одном поле: хранение хочет ортогональности (закон расщепления), а сходство видов широкое — через
наложение пустая клетка наследовала бы исходы занятых, которых прожито в разы больше.

ЗВЕНО ТЯНЕТ в меру того, что его акт отсюда меняет мир и не бьёт; незнакомая ситуация тянет целиком (поле не знает «к чему?» —
вопрос), испробованное и бесполезное перестаёт тянуть. Тот же вопрос у всякого места поля зрения — «что сделал бы мой акт,
смотри я туда» — ведёт взгляд (внимание ради акта). Ошибка ожидания исходов своих актов — прожитое (ось авторства: «я могу»).
"""
from __future__ import annotations

import zlib

import numpy as np

from core.belief_core import TWO_PI
from core.primitives import Lived

#: узлы исходов: ЗНАЮ — счёт прожитых актов ситуации, НИЧЕГО — мир не ответил, УДАР и СЛАДКОЕ — исходы мира
COUNT, NOTHING, BLOW, SWEET = "акт:знаю", "акт:ничего", "удар:мира", "сладко:мира"
OUTCOMES = (NOTHING, BLOW, SWEET)
#: эпизоды в ядре — члены этого рода
EPISODE = "ход:"


def _phases_of(name: str, n: int) -> np.ndarray:
    """Базовый вектор фаз по имени — у звена, у исхода мира: тот же на всяком рестарте (сид — имя)."""
    return np.random.default_rng(zlib.crc32(name.encode("utf-8"))).uniform(0.0, TWO_PI, n)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    m = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(m > 1e-12, v / np.maximum(m, 1e-12), v)


class Acts:
    """Писатель и читатель над общим ядром: ситуации своих актов — члены, их исходы — рёбра. Своих матриц и хранилищ нет."""

    def __init__(self, rt):
        self.rt = rt
        self._now = None                 # ЧТО там, куда смотрю этим мигом (фазы или None — глаз прыгнул) ⊕ взгляд
        self._prev = None                # …прошлым мигом: с него акт начинается
        self._open = None                # акт в полёте: код, начало, взгляд, ответ мира у места, исходы мира
        self._n = 0                      # счёт актов — имена эпизодов
        self._ep = None                  # эпизоды, прочитанные из ядра, — до следующей правки ядра
        self._sight = None               # взгляд этого мига — чтения мест
        self._geo = None                 # углы мелких клеток и их телесный угол — на устройстве взгляда
        self._acts: dict = {}            # акты, которые мир применял, — их и спрашивает взгляд
        self._elsewhere = 0.0            # прожитая тяга акта там, где он нужнее всего вне держимого (карта взгляда этого мига)
        self._mu = None                  # прожитый остаток у места взгляда: обычное «мир здесь не менялся»
        # ПОЛ СХОДСТВА — обычное сходство вида у места взгляда с видами прочих мест того же поля зрения (разные вещи одного
        #   мига): что значит «не похоже» для этого кода; знакомость ситуации — её лучший эпизод над полом
        self._floor = None
        # ошибка ожидания исходов своих актов — ось авторства: низко и сужается — «я могу»
        self.lived = Lived(1e9, 10)

    # ── коды ──
    def code(self, act: dict) -> np.ndarray:
        """Код акта ξ = Σ x·β (mod 2π): значения звеньев — степени их базовых векторов."""
        n = self.rt.substrate.belief_core.n
        xi = np.zeros(n)
        for k, x in act.items():
            xi = xi + float(x) * _phases_of(f"звено:{k}", n)
        return xi % TWO_PI

    def _phase(self, v) -> np.ndarray:
        """Вид(ы) ЧТО → фазы ядра, проектором дома (виды мест — разом, той же проекцией). Среднего не вычитают: пустое место и
        есть обычный стол — вычесть его значило бы стереть пустоту."""
        pr = self.rt.substrate.belief_core._projector
        u = _unit(v)
        if u.ndim == 1:
            return np.asarray(pr.project(u), dtype=float) % TWO_PI
        R = pr.prepare(u.shape[1])
        E = u.astype(np.float32)
        if isinstance(R, np.ndarray):
            Y = E @ R.T
        else:
            import torch
            Y = (torch.as_tensor(E, device=R.device) @ R.T).cpu().numpy()
        return ((np.tanh(Y) + 1.0) * np.pi).astype(float) % TWO_PI

    def _what(self, sight, loci) -> "np.ndarray | None":
        """ЧТО у мест `loci` ((k, 2), рад в системе головы): мелкие клетки взгляда в пределах фовеи от места, собранные — энергия
        по ориентациям в меру телесного угла клетки ⊕ цвет. → (k, ориентации + 2) или None (мелких клеток нет)."""
        import torch
        from adapters.eye import cell_dirs, default_eye, parvo_eye
        if sight.fine is None:
            return None
        z = sight.fine.z
        dev = z.device
        geo = self._geo
        if geo is None or geo[0] is not dev:
            pe = parvo_eye()
            ecc = np.asarray(pe.ecc_of(), dtype=float)
            al = np.asarray(pe._alpha, dtype=float)
            area = (ecc * np.diff(np.asarray(pe._ang[1], dtype=float)) * (TWO_PI / al.size))[:, None] * np.ones((1, al.size))
            cx, cy = cell_dirs(ecc, al)
            geo = self._geo = (dev, *(torch.as_tensor(a.ravel(), device=dev, dtype=torch.float32) for a in (cx, cy, area)))
        _d, cx, cy, area = geo
        L = torch.as_tensor(np.asarray(loci, dtype=float).reshape(-1, 2), device=dev, dtype=torch.float32)
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        near = torch.hypot(cx[None] + g[0] - L[:, :1], cy[None] + g[1] - L[:, 1:]) <= float(default_eye().thf)
        w = area[None] * near                                                        # (k, клетки)
        e = w @ (z.abs() ** 2).reshape(-1, z.shape[2]).float()                       # (k, ориентации)
        tot = torch.clamp(w.sum(dim=1, keepdim=True), min=1e-12)
        h = sight.fine.hue
        col = (torch.zeros((L.shape[0], 2), device=dev) if h is None else
               torch.stack([w @ h.real.reshape(-1).float(), w @ h.imag.reshape(-1).float()], dim=1) / tot)
        return np.concatenate([_unit(e.double().cpu().numpy()), col.double().cpu().numpy()], axis=1)

    # ── миг ──
    def moment(self, m, law: "dict | None") -> None:
        """Миг глаза по его снимку `m` и закону источника этого кадра: `act` — толчки звеньев, что мир применил за кадр ({звено:
        значение}, покой — ноль; непрерывные тяги звеньев — `pull`, их живёт рука, `Hand`), `blow` · `sweet` — исходы мира. У
        источника без звеньев (закон без `act`) органу жить нечем. Акт начинается с вида прошлого мига и кончается следующим
        актом."""
        if law is None or "act" not in law:
            return
        with self.rt._core:
            self._moment(m, law["act"], float(law["blow"]) if "blow" in law else 0.0,
                         float(law["sweet"]) if "sweet" in law else 0.0)

    def _moment(self, m, act: dict, blow: float, sweet: float) -> None:
        from adapters.eye import default_eye
        sight = m["look"]["sight"]
        self._sight = sight
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        what = None if bool(m["world"]["suppressed"]) else self._what(sight, [g])
        now = {"what": None if what is None else self._phase(what[0]), "gaze": g}
        applied = {k: float(v) for k, v in act.items() if float(v) != 0.0}
        if applied and self._prev is not None:             # толчок звена мира — акт мига (тяга сама к базе)
            self._start(applied, self._prev, held=False)
        mu = None
        if now["what"] is not None:                    # обычный остаток у места взгляда — прожитое глаза
            if self._mu is None:
                from process.vision import ordinary
                self._mu = ordinary()
            mu = self._changed(g, raw=True)
        o = self._open
        if o is not None:
            o["blow"] += float(blow)                   # исходы мира — акту в полёте, куда бы глаз ни смотрел
            o["sweet"] += float(sweet)
            if o["fresh"]:
                # ЧТО ответил мир у места акта — пока акт длится: у толчка звена — первым же мигом после него, пока поле не впитало
                #   ответ; у удерживаемого акта тела (дотянуться) — всякий миг, пока он держится; изменился ли вид там (стоячее поле
                #   объяснило ли его); глаз прыгнул или ушёл — ответа у места глаз не видел
                o["fresh"] = o["held"]
                if now["what"] is not None and np.hypot(g[0] - o["gaze"][0], g[1] - o["gaze"][1]) <= float(default_eye().thf):
                    o["end"] = now["what"]
                    o["changed"] = max(o["changed"], self._changed(o["gaze"]))
        if mu is not None:
            self._mu.add(mu, float(self.rt.vision.when))
        self._prev = self._now = now

    def _start(self, act: dict, at: dict, held: bool) -> None:
        """Акт начат с вида `at` (ЧТО ⊕ взгляд): прежний акт завершён; `held` — акт держится, пока не начат следующий."""
        self._acts[tuple(sorted(act.items()))] = act
        self._close()
        self._open = {"xi": self.code(act), "start": at["what"], "gaze": at["gaze"], "end": None,
                      "blow": 0.0, "sweet": 0.0, "changed": 0.0, "fresh": True, "held": held}

    def begin(self, act: dict) -> None:
        """АКТ ТЕЛА — не толчок звена мира, а то, что тело само начало и держит (дотянуться туда, куда смотрю, `Hand`): с вида
        этого мига, пока не начат следующий."""
        if self._now is not None and self._now["what"] is not None:
            with self.rt._core:
                self._start(act, self._now, held=True)

    def _changed(self, at, raw: bool = False) -> float:
        """ИЗМЕНИЛСЯ ЛИ МИР у места `at` (рад, система головы) этим шагом, 0…1: необъяснённое стоячим полем в пределах фовеи от
        места, энергией (как неожиданность шага мира, только у места) — поле предсказывает вид своим движением (и глаза тоже),
        так что остаток — ход самого мира, а не взгляда, — сверх обычного у места взгляда в мере бара «из ряда вон» (прожитое
        глаза: у неподвижного мира остаток не ноль). `raw` — как есть."""
        from adapters.eye import cell_dirs, default_eye
        fld = self.rt.vision.field()
        if fld._e0 is None or self._sight is None:
            return 0.0
        cx, cy = cell_dirs(fld._ecc, fld._alpha, fld._g0)
        near = (np.hypot(cx - float(at[0]), cy - float(at[1])) <= float(default_eye().thf)) & np.asarray(self._sight.seen, bool)
        zz = float(np.abs(np.asarray(self._sight.z)).sum(axis=2)[near].sum())
        mu = min(1.0, float(np.asarray(fld._e0, dtype=float)[near].sum()) / zz) if zz > 1e-12 else 0.0
        if raw or self._mu is None or not self._mu.lived:
            return mu
        # в мере «из ряда вон» своего прожитого: у бара прожитой ширины мир изменился вполне
        c, bar = self._mu.center(), self._mu.width()
        return float(np.clip((mu - c) / max(1e-9, bar - c), 0.0, 1.0))

    # ── эпизоды и их исходы ──
    def _episodes(self) -> tuple:
        """Эпизоды — из самого ядра: члены рода `ход:` и их исходы, веса рёбер к узлам исходов в весе ребра счёта. Своего
        хранилища у органа нет: что ночь ослабила, то ослабло и здесь; эпизод, прожитый раз и давно, из ядра ушёл — ушёл и отсюда
        (разовый день тонет). → (ключи, исходы (k, 3))."""
        bc = self.rt.substrate.belief_core
        e = bc._durable_edges
        ver = (bc._k, len(e), sum(e.values()))
        if self._ep is not None and self._ep[0] == ver:
            return self._ep[1], self._ep[2]
        keys = [k for k in bc._key_at[:bc._k] if k.startswith(EPISODE) and (k, COUNT) in e]
        Y = np.array([[float(e.get((k, o), 0.0)) / float(e[(k, COUNT)]) for o in OUTCOMES] for k in keys]).reshape(-1, len(OUTCOMES))
        self._ep = (ver, keys, Y)
        return keys, Y

    def _recall(self, S: np.ndarray) -> tuple:
        """Ситуации `S` ((k, n) фаз) → (знакомость 0…1, исходы (k, 3)): КЛАСТЕР БЛИЖАЙШЕГО ЭПИЗОДА — эпизоды, что ближе к
        ближайшему, чем к полу сходства (не наложение всего похожего: занятых клеток прожито в разы больше пустых, и среднее по
        похожим отдало бы пустой их исход), среднее их исходов и сходство с ближайшим над полом (у пола — ноль: на это ничто не
        похоже). Пола нет или эпизодов нет — ничто не знакомо."""
        from core.suppression_posterior import HALF_SATURATED
        bc = self.rt.substrate.belief_core
        keys, Y = self._episodes()
        S = np.atleast_2d(S)
        if not keys or self._floor is None or not self._floor.lived:
            return np.zeros(len(S)), np.zeros((len(S), len(OUTCOMES)))
        V = bc._V[np.asarray([bc._row[k] for k in keys])]                            # (эпизоды, 2n) — единичные векторы фаз
        sims = (np.concatenate([np.cos(S), np.sin(S)], axis=1) / np.sqrt(S.shape[1])) @ V.T   # (k, эпизоды): средний cos
        f = float(self._floor.center())
        best = sims.max(axis=1)
        # говорят эпизоды, что ближе к лучшему, чем к полу (середина — точка решения дома)
        near = (sims >= (f + HALF_SATURATED * (best - f))[:, None]).astype(float)
        out = (near @ Y) / np.maximum(near.sum(axis=1), 1.0)[:, None]
        return np.clip((best - f) / max(1e-9, 1.0 - f), 0.0, 1.0), out

    def _close(self) -> None:
        """Акт завершён — если его начало и ответ у места видны: новый эпизод и рёбра к узлам исходов весом исходов этого акта;
        ошибка ожидания — в прожитое авторства."""
        o, self._open = self._open, None
        if o is None or o["start"] is None or o["end"] is None:
            return
        bc = self.rt.substrate.belief_core
        self._n += 1
        frm = (o["start"] + o["xi"]) % TWO_PI
        y = np.array([1.0 - o["changed"], o["blow"], o["sweet"]])     # НИЧЕГО — мир у места акта не ответил
        fam, out = self._recall(frm)
        # ошибка ожидания: исход против ожидаемого в меру знакомости (незнакомое ждало всего — ошибка полная)
        self.lived.add(float(fam[0] * np.abs(y - out[0]).sum() + 1.0 - fam[0]), self._n)
        key = f"{EPISODE}{float(self.rt.vision.when):.2f}:{self._n}"      # всякий акт — свой эпизод
        for node, w in ((COUNT, 1.0),) + tuple(zip(OUTCOMES, y)):
            if w > 0.0:
                bc.plant_edge(frm, _phases_of(node, bc.n), float(w), durable=(key, node))

    # ── чтение вперёд ──
    def _read(self, S: np.ndarray, xi: np.ndarray) -> tuple:
        """Ситуации «вид ⊛ акт» → (знакомость, тяга знакомого) у каждой: тяга знакомого — в меру того, что мир меняется и не
        бьёт (сладкое — сверху)."""
        fam, out = self._recall((np.atleast_2d(S) + xi[None]) % TWO_PI)
        # мир меняется — единица; сладкое сверху её, удар — вниз
        return fam, np.clip(1.0 - out[:, 0] - out[:, 1] + out[:, 2], 0.0, None)

    def drive(self, act: dict) -> float:
        """Тяга акта отсюда, 0…1: знакомое — своей тягой, незнакомое — целиком (вопрос «к чему?»). Глаз прыгает — места акта нет,
        и тяги нет: рука делает то, что держит взгляд."""
        if self._now is None or self._now["what"] is None:
            return 0.0
        fam, known = self._read(self._now["what"], self.code(act))
        here = float(fam[0] * known[0] + 1.0 - fam[0])
        # АКТЫ СОПЕРНИЧАЮТ (Cisek 2007: выбор — соревнование возможностей): здесь тянет за вычетом того, насколько там, куда глаз
        #   может перевести руку, этот акт нужнее по прожитому — смотреть туда, а не жать здесь
        return max(0.0, here - max(0.0, self._elsewhere - here))

    def pulls(self, acts: dict) -> dict:
        """Звенья тянут в меру тяги своих актов отсюда: `acts` — {имя: акт} → {имя: тяга 0…1}. Тянул ли звено ход (`PULLED`) и
        что из тяги сделать — у звена и мира."""
        return {name: self.drive(a) for name, a in acts.items()}

    def wanted(self, sight) -> "tuple | None":
        """ВНИМАНИЕ РАДИ АКТА — две карты взгляда (кольца × спицы), 0…1, у каждой клетки карты против того места, куда глаз
        смотрит: НУЖНЕЕ — насколько там свой акт нужнее, о чём поле знает («что сделал бы мой акт, смотри я туда» — ЧТО у клетки ⊛
        акт), и ВОПРОС — насколько там акт незнакомее (смотреть туда, где рука ещё не пробовала). None — прожитых актов нет или
        места взгляда нет."""
        if not self._acts or self._now is None or self._now["what"] is None:
            return None
        from adapters.eye import cell_dirs, default_eye
        cx, cy = cell_dirs(np.asarray(sight.ecc, dtype=float), np.asarray(sight.alpha, dtype=float), sight.gaze)
        what = self._what(sight, np.stack([cx.ravel(), cy.ravel()], axis=1))
        if what is None:
            return None
        P = self._phase(what)
        if self._floor is None:
            from process.vision import ordinary
            self._floor = ordinary()
        self._floor.add(float(np.median(np.cos(P - self._now["what"][None]).mean(axis=1))), float(self.rt.vision.when))
        best, ask = np.zeros(len(P)), np.zeros(len(P))
        here = here_ask = 0.0
        for a in self._acts.values():
            xi = self.code(a)
            fam, known = self._read(P, xi)
            best, ask = np.maximum(best, fam * known), np.maximum(ask, 1.0 - fam)
            hf, hk = self._read(self._now["what"], xi)
            here, here_ask = max(here, float(hf[0] * hk[0])), max(here_ask, 1.0 - float(hf[0]))
        # у держимого — то, что там, куда глаз смотрит (фовея ⊕ протяжённость того, на что он сел, как у процесса взгляда): не
        #   его обрывки по краю, иначе держимое держали бы собственные клочки
        g = self._now["gaze"]
        reach = max(float(default_eye().thf), float(self.rt._gaze_hold["extent"]))
        seen = np.asarray(sight.seen, dtype=float) * (np.hypot(cx - g[0], cy - g[1]) > reach)
        self._elsewhere = float((best.reshape(cx.shape) * seen).max())
        return (np.clip(best - here, 0.0, None).reshape(cx.shape) * seen,
                np.clip(ask - here_ask, 0.0, None).reshape(cx.shape) * seen)
