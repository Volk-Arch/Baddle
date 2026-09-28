"""Зрение — орган одного дома (`rt.vision`): кадр раскладывается один раз, ОДИН ВЗГЛЯД НА МИГ (`look`: сетчатка там, куда
смотрит глаз, оба класса клеток одним чтением), стоячее поле шагает ходом мира этим взглядом, миг смотрит (`look_moment`) и
узнаётся (`recognise_moment`). Дому остаётся дверь пикселей (`feed_video_frame`), поток мигов и тело; этажи вещи и места,
взгляд, эпизоды — соседние органы (`process/`).

ПУТЬ — ЧТЕНИЕ ПОЛЯ, БЕЗ МЕТРОВ (Игорь 09-28: «человек не считает дальность, он смотрит скорость набегания»; `_way`): поле
читает набегание каждой клетки; земля набегает по своему узору (чем ниже под горизонтом, тем быстрее), и что набегает
быстрее земли на своём месте — стоит; далеко или близко — отношение набеганий. Ногам — набегание стоящего на своём ходу и
края своей земли (линии, которые ход пересечёт); рукам и взгляду — куда открыто (поле безопасного хода — Gibson & Crooks
1938: популяция направлений, которые закрывает стоящее и наполовину — линия); поток сцены — всё, что набегает.

Что орган держит: разложение текущего кадра (по тождеству объекта), взгляд мига, стоячее поле, прожитое последнего шага мира
(`world`), событие мира и памятность кадра (`event` · `memorable`), истории неожиданности и заряда (`Lived`).
"""
from __future__ import annotations

import numpy as np

from core.suppression_posterior import HALF_SATURATED

#: окно прожитого глаза, секунд мира: норма неожиданности шага мира (событие мира) и норма заряда момента — одно окно,
#: живьём и на записи одно
EVENT_WINDOW_S = 6.0
#: ТЕЛО на своём ходу — ±½ высоты глаза вбок (линия под ним — край своей земли); что стоит в ±1 — у него на пути
BODY_HALF, LANE_HALF = 0.5, 1.0
#: БЛИЖНЯЯ ТОЧКА — откуда глаз видит землю перед телом, высот глаза (Land & Horwood 1995): ближе — капот и то, что под телом
NEAR_POINT = 2.0
#: ДУГИ ХОДА — популяция путей поля безопасного хода, кривизна, 1/высота глаза (±0.12 — радиус 8 высот; поворот на
#:   перекрёстке — намерение памяти, не рефлекс): густо у прямой, реже к краю (квадрат равномерной сетки), вес — ширина своей
#:   клетки. ⊗ Прямые лучи вместо дуг (09-28, стенд): крутой луч вбок пересекает линию ближе ближней точки, её не видит и
#:   открыт до горизонта — в изгибе тело уходило за кромку
_U = np.linspace(-1.0, 1.0, 49)
ARCS = 0.12 * np.sign(_U) * _U * _U
ARC_W = np.gradient(ARCS)
#: меньше клеток земли, чем спиц в кольце сетчатки, — поток земли не читается (мир не течёт: тело стоит)
from adapters.eye import SPOKES as SPOKES_LEAST  # noqa: E402


def ground_of(gam, q, ok, least: int) -> "tuple | None":
    """ПОТОК ЗЕМЛИ, как его читают клетки: земля набегает по своему узору `G·sin γ` (γ — ниже горизонта), и у объяснённой клетки
    под горизонтом, чья доля пути за шаг `q` известна и положительна, `q / sin γ` — её чтение G; то, что едет с телом (свой
    капот), земли не несёт — его чтение ниже половины медианы и уходит. → (медиана, робастный разброс 1.4826·MAD), доля высоты
    глаза за шаг; None — клеток меньше `least` (мир не течёт: тело стоит, или глаз не видит земли)."""
    cand = ok & (gam > 0.0) & (q > 0.0)
    if int(cand.sum()) < least:
        return None
    r = q[cand] / np.sin(gam[cand])
    r = r[r >= HALF_SATURATED * np.median(r)]
    g = float(np.median(r))
    return g, 1.4826 * float(np.median(np.abs(r - g)))


def around(m):
    """Клетки сетчатки (кольца × спицы) ⊕ их соседи — кольцо и спица (спицы замкнуты)."""
    return (m | np.roll(m, 1, axis=1) | np.roll(m, -1, axis=1) | np.pad(m, ((1, 0), (0, 0)))[:-1]
            | np.pad(m, ((0, 1), (0, 0)))[1:])


def way_of(G, spread, x, gam, q, ok, lx, lg, turn, step_s, lim, norm, area=None, stood=None) -> dict:
    """ПУТЬ — ЗАКОН ЧТЕНИЯ, без метров (Игорь 09-28: «человек не считает дальность, он смотрит скорость набегания»). Клетки:
    места от оси тела (`x` — вправо, `gam` — ниже, рад), доля пути до содержимого за шаг `q`, читает ли клетка (`ok`); линии
    мелких клеток (`lx`, `lg`, рад); свой поворот за шаг `turn` (рад, вправо — плюс); поток земли `G` (доля высоты глаза за
    шаг) и его разброс; нормы мира — прожитое время до касания `lim` (1/с: стоящего или края своей земли — что ближе) и
    настойчивость `norm`; `area` — телесный угол читающих клеток (поток сцены); `stood` — что стояло на прошлом шаге. Что
    набегает быстрее земли на своём месте сверх её разброса — СТОИТ, и только как вещь: вещь накрывает не одну клетку и
    держится во времени; как далеко оно — отношение
    потоков `G/q` (высот глаза), линия лежит на земле — `1/tg γ`. Свой ход — дуга поворота на поток земли. НОГАМ — набегание
    стоящего (не одной клетки: вещь накрывает соседние) в полосе своего хода (±1 высота глаза) и края своей земли (линия, которую тело на своём ходу пересечёт, дальше
    ближней точки), 1/с; РУКАМ И ВЗГЛЯДУ — поле безопасного хода (Gibson & Crooks 1938): популяция дуг (`ARCS`), каждую
    закрывает стоящее в её полосе, за линией, которую тело на ней пересечёт, она открыта наполовину; горизонт — докуда
    тело дойдёт за прожитое время до касания, но не дальше, чем глаз видит линии; куда открыто — популяционный вектор дуг,
    открытых сверх обычного (среднее популяции, не победитель — Lee, Rohrer & Sparks 1988), настойчивость — их доля во всей
    открытости. → {`loom`, `edge` (1/с; None — глаз не читал, 0 — мир не течёт), `flow`, `ground` (1/с), `stood` — что стоит
    на этом шаге (клетки), `ask` — куда открыто в
    мере прожитой настойчивости, дуга, 1/высота глаза (None — не прожито), `way` — хорда этой дуги на горизонте, рад от оси
    тела (глазу), `insist`}."""
    out = {"loom": None, "edge": None, "flow": float("nan"), "ground": float("nan"), "way": None, "ask": None,
           "insist": float("nan"), "stood": None}
    if q is None:
        return out
    if area is not None:
        out["flow"] = float((area * np.maximum(q, 0.0)).sum() / max(float(area.sum()), 1e-12)) / step_s
    out["loom"], out["edge"] = 0.0, 0.0                               # мир не течёт — ничего не набегает
    if not G > 0.0:
        return out
    out["ground"] = G / step_s
    stand = ok & (q > (G + 2.0 * spread) * np.maximum(np.sin(gam), 0.0)) & (q > 0.0)
    # стоящее — вещь: накрывает не одну клетку (стоит и соседняя по сетчатке) и держится во времени (стояло и на прошлом шаге —
    #   здесь или по соседству: за шаг вещь уходит не дальше соседней клетки). Одиночная клетка одного мига — шум чтения (⊗ 09-28
    #   на записи кольца: без соседства — набегание 3…20 1/с на пустой прямой; без времени — «стоящее набегает» в 98% шагов,
    #   p50 1.04 1/с; норма набегания раздувалась, горизонт схлопывался за ближнюю точку, путь молчал)
    stand &= (np.roll(stand, 1, axis=1) | np.roll(stand, -1, axis=1) | np.pad(stand, ((1, 0), (0, 0)))[:-1]
              | np.pad(stand, ((0, 1), (0, 0)))[1:])
    out["stood"] = stand.copy()
    stand &= around(stood) if stood is not None else np.zeros_like(stand)
    D = G / q[stand]                                                  # высот глаза: отношение потоков
    fwd, side, qs = D * np.cos(x[stand]), D * np.sin(x[stand]), q[stand]
    lf = 1.0 / np.tan(lg)                                             # линия лежит на земле: угол под горизонтом
    ls = lf * np.tan(lx)
    k = float(turn) / G                                               # своя дуга: поворот на поток земли
    on = np.abs(side - 0.5 * k * fwd * fwd) < LANE_HALF
    out["loom"] = float(qs[on].max()) / step_s if on.any() else 0.0
    cross = (np.abs(ls - 0.5 * k * lf * lf) < BODY_HALF) & (lf >= NEAR_POINT)
    out["edge"] = float(G * np.sin(lg[cross]).max()) / step_s if cross.any() else 0.0
    # горизонт — докуда тело дойдёт за прожитое время до касания (стоящего или края своей земли: что из них мир подводил ближе);
    #   мир, где ничего не набегало, — докуда глаз видит линии
    hor = G / (float(lim) * step_s) if lim else float("inf")
    if lf.size:
        hor = min(hor, float(lf.max()))
    if not np.isfinite(hor):
        return out
    kk = ARCS[:, None]
    across = side[None] - 0.5 * kk * fwd[None] * fwd[None]
    s_st = np.where((np.abs(across) < LANE_HALF) & (fwd[None] > 0.0), fwd[None], np.inf).min(axis=1, initial=np.inf)
    across = ls[None] - 0.5 * kk * lf[None] * lf[None]
    s_ln = np.where((np.abs(across) < BODY_HALF) & (lf[None] >= NEAR_POINT), lf[None], np.inf).min(axis=1, initial=np.inf)
    stop = np.minimum(s_st, hor)
    opened = (np.minimum(s_ln, stop) + HALF_SATURATED * np.maximum(0.0, stop - s_ln)) / hor
    over = np.clip(opened - float((opened * ARC_W).sum() / ARC_W.sum()), 0.0, None) * ARC_W
    tot, whole = float(over.sum()), float((opened * ARC_W).sum())
    toward = float((over * ARCS).sum() / tot) if tot > 0.0 else 0.0
    out["insist"] = tot / whole if whole > 0.0 else 0.0
    if norm:
        ask = toward * min(1.0, out["insist"] / float(norm))
        out["ask"], out["way"] = ask, 0.5 * ask * hor
    return out


class Vision:
    """От света до снимка мига и его узнавания. Состояния между кадрами — стоячее поле и прожитое шага."""

    def __init__(self, rt):
        self.rt = rt
        self._memo = None                # разложение кадра — по тождеству кадра (`eye_frame`)
        self._look = None                # (разложение, взгляд мига) — прошлый даёт сведение следующему (`look`)
        self._inner = None               # стоячее поле (`adapters/inner_eye`), рождается первым кадром
        from process.saccade import Marks
        self.marks = Marks()             # метки осмотра — память актов взгляда (`process.saccade.Marks`)
        self.frame = None                # разложение кадра, которым поле шагнуло последним (`world_step` раз на кадр)
        self.when = 0.0                  # часы этого кадра, с мира: время источника, иначе часы тела; без обоих часов нет
        self._when_prev = None           # часы прошлого шага — их разность есть время шага для стоячего поля
        self._neck_prev = None           # где голова стояла на теле на прошлом шаге мира, рад
        self._tilt_prev = None           # насколько голова была наклонена к плечу на прошлом шаге мира, рад
        self._nod_prev = None            # насколько голова была кивнута на прошлом шаге мира, рад (подбородок вниз — плюс)
        self.world = None                # прожитое последнего шага мира: shift · surprise · explained · act_residual · advance · путь
        self._ground = float("nan")      # поток земли за шаг, доля высоты глаза — состояние: меняется не быстрее хода тела
        self._stood = None               # что стояло на прошлом шаге (клетки взгляда): вещь держится во времени
        self.event = False               # событие мира на последнем шаге — неожиданность из ряда вон над своей историей
        self.memorable = False           # памятен ли кадр: событие мира ⊕ заряд разбора (`_appraise_frame`)
        self._appraised = None           # кадр, разобранный аппрайзалом (раз на кадр)
        self._surprise_hist = None       # прожитая неожиданность шага мира (`Lived`)
        self._charge_hist = None         # прожитый заряд момента (`Lived`)

    # ── кадр ─────────────────────────────────────────────────────────────────────────────────────
    def eye_frame(self, image, right=None, wide=None, fov_deg=None, wide_fov=None, planes=None):
        """Кадр раскладывается один раз на кадр → (arr, frames); память — по тождеству кадров. `fov_deg` · `wide_fov` · `planes`
        — оптика источника и порядок плоскостей его кадра из его закона; без закона кадр читается камерами самого тела
        (`SHARP_CAM` · `WIDE_CAM`), плоскостями дома (RGB)."""
        from adapters.eye import SHARP_CAM, WIDE_CAM, default_eye
        # спрошенный без пары берёт снятый с парой: моды левого глаза от пары не зависят, только биение
        memo = self._memo
        if (memo is not None and memo[0] is image and (right is None or memo[3] is right)
                and (wide is None or memo[4] is wide)):
            return memo[1], memo[2]
        # глаз читает источник как есть: сетка размечена в углах (`docs/eye.md` §4), широкий кадр — та же сетка
        arr = np.asarray(image)
        fr = default_eye().frames(arr, None if right is None else np.asarray(right),
                                  fov_deg=SHARP_CAM[1] if fov_deg is None else float(fov_deg),
                                  wide=None if wide is None else np.asarray(wide),
                                  wide_fov=WIDE_CAM[1] if wide_fov is None else float(wide_fov),
                                  planes="RGB" if planes is None else str(planes))
        self._memo = (image, arr, fr, right, wide)
        return arr, fr

    def look(self, fr, gaze):
        """ВЗГЛЯД МИГА — одно чтение кадра на миг, как у человека: сетчатка стоит там, куда смотрит глаз (`gaze`, рад в системе
        головы), крупные и мелкие клетки одним чтением (`Eye.look`, `fine=parvo_eye()`). Сведение — от прошлого взгляда: его
        диспаритет там, куда глаз пришёл (грубая ступень лестницы — у зверя вергенция программируется с саккадой из
        предсаккадного сигнала; фовея следующего взгляда меряет малый остаток). Раз на разложение. ⊗ Два чтения на миг (до
        09-27): прямой взгляд по оси головы — поле, земля, место, ландшафт — и фиксация у взгляда — вещь, сведение."""
        from adapters.eye import default_eye, parvo_eye
        if self._look is not None and self._look[0] is fr:
            return self._look[1]
        prev = None if self._look is None else self._look[1]
        g = (float(gaze[0]), float(gaze[1]))
        sight = default_eye().look(fr, gaze=g, verge=prev.verge_for(g) if prev is not None else 0.0, fine=parvo_eye())
        self._look = (fr, sight)
        return sight

    def field(self):
        """Стоячее поле — одно на дом, в системе головы (`adapters/inner_eye`)."""
        inner = self._inner
        if inner is None:
            from adapters.inner_eye import InnerEye
            inner = self._inner = InnerEye()
        return inner

    # ── своё движение ⊕ шаг мира ──────────────────────────────────────────────────────────────────
    def feel(self, body=None, at=None, neck=None, tilt=None, nod=None) -> dict:
        """СВОЁ ДВИЖЕНИЕ ЗА ШАГ — раз на кадр, прежде чем глаз двинется (им глаз и поворачивается навстречу, VOR): часы кадра,
        интегралы тела (`Body.take`: поворот ⊕ тангаж каналов, время), поворот и кивок шеи — вместе поворот головы за кадр;
        наклон головы (крен содержимого); охват тела за кадр (`V_REACH_MS`, разносы глаз) и полоса. `at` — время мира кадра: на
        нём тело отдаёт интегралы (одни часы с глазом); None — всё накопленное (запись, камера). `neck` · `tilt` · `nod` — где
        голова стоит на теле (поворот, наклон к плечу и кивок, рад; проприоцепция шеи). → {step_s, took, turn, roll, reach,
        lane, at} (без тела — поворота, охвата и полосы нет)."""
        rt = self.rt
        # часы кадра — ими стареет прожитое глаза: время мира источника; без него — часы тела (сумма его тиков); у
        #   источника без тела и без времени (карточка) часов нет — история не стареет
        self.when = float(at) if at is not None else (float(body.t_sum) if body is not None else 0.0)
        step_s = 0.0 if self._when_prev is None else max(0.0, self.when - self._when_prev)   # секунд мира за шаг
        self._when_prev = self.when
        reach = took = lane = turn = None
        if body is not None:
            # одно чтение интегралов тела на шаг, на кадре глаза: поворот — приор поля, время — масштаб хода и шаг
            # пути; доложенное каналами, пока шаг идёт, достанется следующему
            body.take_fix()                    # поправки позы от узнанного места — хозяин тела вносит их здесь
            took = body.take(at)
            turn = took[:2]
            if neck is not None:
                # голова на шее: каналы чувствуют поворот ТЕЛА, а поле стоит в системе ГОЛОВЫ — его приор есть поворот
                #   тела ⊕ поворот шеи за тот же шаг (путь и курс тела шея не трогает: `body.advance` берёт одни каналы)
                turn = (turn[0] + (0.0 if self._neck_prev is None else float(neck) - self._neck_prev), turn[1])
                self._neck_prev = float(neck)
            if nod is not None:
                # кивок шеи — тот же тангаж глаза, что посадка кузова (вниз — минус приора: `Stream._intake`)
                turn = (turn[0], turn[1] - (0.0 if self._nod_prev is None else float(nod) - self._nod_prev))
                self._nod_prev = float(nod)
            if float(body.baseline) > 0.0:
                from process.body import V_REACH_MS
                reach = V_REACH_MS * took[2] / float(body.baseline)   # сколько тело способно пройти за этот шаг
                lane = rt._source_eye_h() / float(body.baseline)      # полоса тела — его же единица пути, разносов глаз
        # наклон головы за шаг вращает содержимое поля вокруг её оси (приор — проприоцепция шеи, как у поворота): без него
        #   наклон виду был остатком, и стоящее тело читало ход (09-23 живьём: 0.3…1.1 м/с на тормозе, пока шея пробовала
        #   наклон)
        roll = 0.0
        if tilt is not None:
            roll = 0.0 if self._tilt_prev is None else float(tilt) - self._tilt_prev
            self._tilt_prev = float(tilt)
        return {"step_s": step_s, "took": took, "turn": turn, "roll": roll, "reach": reach, "lane": lane, "at": at}

    def world_step(self, fr, sight, own, body=None, eye=(0.0, 0.0), saccade: bool = False, neck=None, tilt=None,
                   nod=None) -> dict:
        """Шаг мира — раз на кадр (узнаётся по разложению `fr`): стоячее поле переносится ходом мира и впитывает ВЗГЛЯД МИГА
        (`sight`). `own` — своё движение за шаг (`feel`): поворот головы — приор чтения хода (от своего поворота поле не
        пугается), охват тела — диапазон ландшафта хода; `eye` — поворот глаза в голове за шаг, рад (копия команды); `saccade`
        — глаз прыгнул: магно молчит (`InnerEye.step`). Прочитанный ход судит мозжечок, и тело делает шаг пути — здесь и больше
        нигде. `neck` · `tilt` · `nod` — где голова стоит на теле: куда идёт тело в системе головы (фокус расширения). Наружу —
        прожитое кадра: shift · surprise · explained · act_residual · advance · путь (`_way`) · suppressed."""
        if self.frame is fr:
            return self.world
        rt = self.rt
        step_s, took, turn, roll, reach, lane = (own["step_s"], own["took"], own["turn"], own["roll"], own["reach"],
                                                 own["lane"])
        # куда идёт тело — в системе головы (`body.on_head`): вперёд тела лежит против поворота шеи и по кивку (голова
        #   наклонена к плечу — повёрнуто и это направление)
        from process.body import on_head
        forward = on_head(0.0, 0.0, 0.0 if neck is None else float(neck), 0.0 if tilt is None else float(tilt),
                          0.0 if nod is None else float(nod))
        w = self.field().step(sight, turn=turn, reach=reach, dt=step_s, roll=roll, eye=eye, saccade=saccade, forward=forward)
        fld = self.field()
        self.marks.carry(fld.shift_at, fld.unexplained_at, step_s)   # метки осмотра едут с миром этого шага и тают его остатком
        self.frame = fr
        # прожитое кадра — одним присвоением: тонкий тик тела читает его из своего потока, и словаря без ключей пути он видеть
        #   не должен (⊗ 09-28 живьём: словарь, дополненный путём после присвоения, — KeyError в ногах на втором такте)
        self.world = {"shift": (float(w["shift"][0]), float(w["shift"][1])),
                      "surprise": float(w["surprise"]), "explained": float(w["explained"]),
                      "act_residual": w["act_residual"], "advance": w["advance"],
                      "suppressed": bool(w["suppressed"]),   # магно молчало (саккада): хода мира этот шаг не читали
                      **self._way(sight, took, step_s)}
        if body is not None:
            adv = w["advance"]
            if body.v == body.v and float(w["surprise"]) >= 1.0:
                # разрыв мира (предсказание поля бесполезно): ход тела неизвестен — его заново ставит глаз. Удар хода не гасит:
                #   его чувствуют отолиты, как всякий толчок (⊗ 09-23: «удар гасит скорость» при ходе-состоянии — касание
                #   бордюра обнуляло ход, глаз тянул его обратно секундами, и тело, считая себя стоящим, разгонялось к
                #   следующему изгибу до 12 м/с при своих 5)
                body.v = float("nan")
            elif adv is not None and adv == adv and took[2] > 0.0 and float(body.baseline) > 0.0:
                # ХОД — СОСТОЯНИЕ ТЕЛА (Игорь 09-23): его несёт перегрузка — отолиты каждый тонкий тик (`Stream._intake`), а
                #   глаз тянет его к своему чтению не быстрее, чем тело само меняет ход (`Cerebellum.pace_time`: обычный ход на
                #   обычный толчок). Что меняется быстрее и не толкнуло тело — не его ход, а мир или шум глаза: на зебре полосы
                #   перехода повторяются вдоль пути, ландшафт хода расплывается и садится вдвое выше (09-23: ×1.7…2.2 при ровном
                #   ходе учителя, на всех масштабах клеток — полосы Дентона), и тело, бравшее число глаза целиком каждый кадр,
                #   тормозило на выходе из изгиба. Уровень хода по-прежнему у глаза (Игорь 09-17: «вождение — по зрению ⊕
                #   неудобности от отолитов»); тело, не прожившее своего хода, верит глазу целиком. ⊗ Калитка, где отолиты
                #   отвергали глаз: живьём 38…56% шагов, на записи держала 3…6 м/с на 1.10 уровня (③)
                seen = float(adv) * float(body.baseline) / took[2]
                tau = rt._cerebellum.pace_time() if rt._cerebellum is not None else None
                body.v = (seen if tau is None or not (body.v == body.v)
                          else float(body.v) + (seen - float(body.v)) * min(1.0, took[2] / tau))
            body.advance(took[0], took[2])
        # событие кадра — неожиданность шага мира «из ряда вон» над нормой своего потока (`Lived`, бар не ниже 0.1);
        # смотреть ≠ запоминать. Шаг, на котором магно молчало (саккада), неожиданности не знает — и в её норму не входит
        from core.primitives import Lived
        hist = self._surprise_hist
        if hist is None:
            hist = self._surprise_hist = Lived(EVENT_WINDOW_S, 30, 2.0 * 1.4826, robust=True)
        # норма робастна (медиана ⊕ 2·1.4826·MAD): кадр-разрыв в окне иначе поднимает бар и глушит события на всё окно
        bar = max(0.1, hist.width()) if hist.lived else 0.1
        sp = float(self.world["surprise"])
        norm = hist.lived and not w["suppressed"]   # пока нормы нет, «из ряда вон» сказать не о чем
        if not w["suppressed"]:
            hist.add(sp, self.when)
        # два вопроса — два имени: событие мира кончает место; памятный кадр (событие ⊕ заряд разбора,
        # `_appraise_frame`) кладёт эпизод — место не кончается от того, что тело взволновалось
        self.event = bool(norm and sp > bar)
        self.memorable = self.event
        t = rt.thing._things                  # объектные файлы едут с миром и гаснут его остатком
        if t is not None:
            # …кроме того, за которым следил взгляд потока (`Stream._select_gaze` держит его яму)
            fld = self.field()
            t.step(fld.shift_at, fld.unexplained_at, attended=rt._gaze_hold["well"])
        return self.world

    def _way(self, sight, took, step_s: float) -> dict:
        """ПУТЬ — ЧТЕНИЕ ПОЛЯ (`way_of`): набегание клеток (`InnerEye._q0`, доля пути до содержимого за шаг) у объяснённых
        клеток взгляда, их места от оси тела (фокус расширения — `InnerEye._foe`), линии мелких клеток (`_lines`), свой
        поворот за шаг (`took`, каналы). ПОТОК ЗЕМЛИ — состояние: глаз тянет его к своему чтению (`ground_of`) не быстрее, чем
        тело само меняет ход (`Cerebellum.pace_time` — тот же закон, что у хода тела, `world_step`; не прожито — берёт
        чтение); чтения нет — держит своё. Глаз не читал — всё None."""
        from adapters.eye import cell_dirs
        fld, cb = self.field(), self.rt._cerebellum
        q, mu = fld._q0, fld._mu0
        if q is None or mu is None or not step_s > 0.0:
            return way_of(float("nan"), 0.0, None, None, None, None, None, None, 0.0, step_s, None, None)
        q = np.asarray(q, dtype=float)
        fx, fy = fld._foe
        px, py = cell_dirs(fld._ecc, fld._alpha)
        x, gam = px - fx, fy - py                                     # вправо от оси тела · ниже неё, рад
        # набегание знает клетка, которую видит источник, чьё содержимое поле объяснило и от которой фокус расширения дальше её
        #   ширины (у самого фокуса рычага нет — `InnerEye._looming`)
        ok = (np.asarray(sight.seen, dtype=bool) & (np.asarray(mu, dtype=float) < HALF_SATURATED) & np.isfinite(q)
              & (np.hypot(x, gam) >= fld._width[:, None]))
        seen_g = ground_of(gam, q, ok, SPOKES_LEAST)
        G, spread = self._ground, 0.0
        if seen_g is not None:
            tau = cb.pace_time() if cb is not None else None
            G = seen_g[0] if tau is None or not G == G else G + (seen_g[0] - G) * min(1.0, step_s / float(tau))
            spread = seen_g[1]
            self._ground = G
        lx, lg = self._lines(sight, (fx, fy))
        area = fld._area[:, None] * ok
        lims = [v for v in ((cb.loom_limit(), cb.edge_limit()) if cb is not None else ()) if v]
        out = way_of(G if seen_g is not None else float("nan"), spread, x, gam, q, ok, lx, lg,
                     float(took[0]) if took is not None else 0.0, step_s, max(lims) if lims else None,
                     cb.insist_limit() if cb is not None else None, area, self._stood)
        self._stood = out["stood"]
        return out

    @staticmethod
    def _lines(sight, foe) -> tuple:
        """ЛИНИИ ДОРОГИ — форма вдоль своего хода: мелкие клетки взгляда под горизонтом, чья энергия лежит вдоль луча от фокуса
        расширения через клетку (у прямого хода линии, параллельные ему, — разметка, кромка, край — идут по этим лучам, Lee &
        Lishman 1977; угол их сведения держит водителя на дороге — Beall & Loomis 1996); линия — клетка, где эта энергия не
        ниже половины сильнейшей в кадре (99-й перцентиль). → (вправо от оси тела, ниже неё — рад) линий."""
        from adapters.eye import _torch, default_eye
        torch, dev = _torch()
        form = sight.fine
        g = form.geo
        n = int(form.z.shape[0])
        th = np.asarray(default_eye()._theta, dtype=float)
        ct = torch.as_tensor(np.cos(th), dtype=torch.float64, device=dev)
        st = torch.as_tensor(np.sin(th), dtype=torch.float64, device=dev)
        e0 = g.ecc[:n, None].double()
        x = e0 * g.ca.double() - float(foe[0])
        b = float(foe[1]) - e0 * g.sa.double()
        nrm = torch.clamp(torch.hypot(x, b), min=1e-12)
        ux, uy = x / nrm, b / nrm                                   # луч от фокуса: вправо · вниз (ядро считает y вниз)
        c2 = 2.0 * ((-st) * ux[..., None] + ct * uy[..., None]) ** 2 - 1.0
        z = form.z
        e = torch.clamp(((z.real * z.real + z.imag * z.imag).double() * c2).sum(dim=2), min=0.0)
        keep = form.seen & (b > 0.0)
        x, b, e = x[keep].cpu().numpy(), b[keep].cpu().numpy(), e[keep].cpu().numpy()
        if e.size == 0:
            return x, b
        line = e >= HALF_SATURATED * float(np.percentile(e, 99))
        return x[line], b[line]

    # ── фиксация ─────────────────────────────────────────────────────────────────────────────────
    def _appraise_frame(self, view) -> None:
        """Кадр разбирается один раз — остатком шага мира: своё движение вычло само поле, остаётся «что изменилось
        в мире», и оно двигает химию тем же разбором, что текст и звук. Здесь же решается, памятен ли кадр. Пустой
        (плоский) кадр — молчащий канал, разбирать в нём нечего; шаг, на котором магно молчало (саккада), остатка не мерил."""
        if not bool(view.any()) or self.world["suppressed"]:       # вид на устройстве (`Form.view`)
            return
        wf = self.frame
        if wf is None or wf is self._appraised:
            return
        self._appraised = wf
        self.rt._appraise_and_apply(float(self.world["surprise"]))
        # …и заряд момента делает кадр памятным сверх события мира (`world_step`): всплеск валентности над
        # своей нормой
        from core.primitives import Lived
        c_hist = self._charge_hist
        if c_hist is None:
            c_hist = self._charge_hist = Lived(EVENT_WINDOW_S, 30, 2.0, robust=False)   # заряд момента: среднее ⊕ 2σ своей истории
        val = abs(float(self.rt.loop.state.valence))
        c_bar = max(0.15, c_hist.width()) if c_hist.lived else 0.15
        c_hist.add(val, self.when)
        if val > c_bar:
            self.memorable = True

    # ── два пути мига ────────────────────────────────────────────────────────────────────────────
    def look_moment(self, frame, label=None, frame_right=None, frame_wide=None, gaze=(0.0, 0.0), body=None,
                    extent: float = 0.0, at=None, settled: bool = True, own=None, eye=(0.0, 0.0), saccade: bool = False,
                    neck=None, tilt=None, nod=None, fov_deg=None, wide_fov=None, planes=None) -> dict:
        """Миг мира — ОДИН ВЗГЛЯД: кадр раскладывается, глаз читает его там, куда смотрит (`gaze`, рад в системе головы; куда
        смотреть, решил зовущий — `Stream`), поле шагает этим взглядом, вид мига идёт в яму вещи по непрерывности, раскладка
        места — картой головы. Наружу — снимок мига: всё, что нужно узнаванию (`recognise_moment`), не заглядывая в живые органы.

        `own` — своё движение за шаг (`feel`; не дано — чувствуется здесь); `eye` — поворот глаза в голове за шаг; `saccade` —
        глаз прыгнул. `extent` — протяжённость того, на что взгляд сел (рад); `body` — тело с одометрией (его каналы — поворот
        головы, шаг мира читает его ход и двигает его, его положение — файл места); `label` — слово учителя об этом миге (оно
        цепляется к тому, что осело, `_dig_thing`); `at` — время мира кадра; `settled` — взгляд осел (посадка кончена):
        личность читается у осевшей фиксации, взгляд в полёте ямы не роет. `fov_deg` · `wide_fov` · `planes` — закон источника."""
        arr, fr = self.eye_frame(frame, frame_right, frame_wide, fov_deg, wide_fov, planes)
        own = own if own is not None else self.feel(body, at, neck, tilt, nod)
        sight = self.look(fr, gaze)
        world = self.world_step(fr, sight, own, body, eye, saccade, neck, tilt, nod)
        self.marks.inspect(sight.gaze)
        # ЛИЧНОСТЬ ВЕЩИ — мелкими клетками взгляда (вентральный путь — парво), всем их полем (`Form.view`): слова учителя — места
        #   и вещи сцены, и узнаются они всем видом (мерено 09-27, `name_laps_probe` на `carla_live20`: фовея 2.5° — своё 1 ·
        #   чужое 10 из 284; 8° — 3 · 0 из 372; всё поле — 39 · 3 из 239)
        view = sight.fine.view()
        self._appraise_frame(view)
        act = (float(sight.gaze[0]), float(sight.gaze[1]))
        # вид мига идёт в яму вещи: «та же вещь» — по непрерывности взгляда, а не по имени; часы ямы — часы кадра
        #   (⊗ яма на каждый взгляд в полёте: 56% проходов взгляда по яме длились ОДИН кадр, 78% — не больше трёх)
        dug = (self.rt.thing._dig_thing([view], label=label, at=act, extent=float(extent))
               if settled or label else None)
        from adapters.eye import head_view
        head = head_view(sight)
        # снимок мига: событие и памятность — этого кадра. «Есть ли пара» (`paired`) спрашивается у глаза, а не у того, кто
        # передал кадры: правый кадр может прийти и не дать биения. Без пары дальность — nan, сведение — ноль
        return {"layout": self.rt.place._scene_layout(head),   # раскладка места — периферия карты головы
                "head": head,            # карта головы этого взгляда — ожидание места ему (`Stream`)
                "world": world,          # прожитое кадра: шаг мира взглядом мига
                "event": bool(self.event), "event_since": bool(self.event),
                "cut_since": float(world["surprise"]) >= 1.0, "memorable": bool(self.memorable),
                "view": view, "dug": dug, "label": label,
                "paired": bool(sight.paired),
                "pose": None if body is None else (float(body.x), float(body.y), float(body.heading)),
                "body": body,
                # взгляд этого мига наружу: куда смотрел (рад), сведение и сам взгляд — им пробы спрашивают дальность
                "look": {"act": act, "verge": sight.verge_norm, "sight": sight}}

    def recognise_moment(self, m: dict) -> dict:
        """Узнавание и память мига по его снимку (`look_moment`), под замком ядра: что это (`_read_dug` — ядро вещей,
        каким оно было до рытья), вещь — узлом общего ядра, где я (`_place_moment` — по раскладке и позе того мига; поправку
        позы место кладёт телу, вносит её хозяин), эпизод место ⊗ вещь. В такте глаза, подряд: миг узнаётся ~0.4 мс (мерено
        09-27 на записи кольца) — ⊗ поток узнавания, бравший самый свежий миг (до 09-27): неузнанные миги пропадали."""
        if m["label"]:
            self.rt.ear.hearing.code(m["label"])   # незнакомое слово учителя рот произносит секундами — до замка ядра
        with self.rt._core:                         # одна сессия записи ядра и гиппокампа
            return self._recognise(m)

    def _recognise(self, m: dict) -> dict:
        from process.body import Pose
        rt = self.rt
        pose = m["pose"]
        snap = Pose(*pose) if pose is not None else None
        # два чтения одного кадра, два органа: осмотр фовеи отвечает «что это», раскладка всего поля — «какое это
        # место» (раз на кадр, не на фиксацию)
        laid = rt.thing._read_dug(m["dug"])
        # наверх идёт только осевшее: вещь входит узлом в общее ядро ПО ПРАВУ — названа учителем, узнана как
        # названная или кадр памятен (событие мира ⊕ заряд разбора, из снимка мига); безымянный взгляд живёт на
        # своём этаже и мысль не толкает. Вещь — прежде места: конец толчка мысли — последний вошедший в окно узел, и
        # им должна быть самая крупная единица мига (место содержит вещь), иначе мысль по карте не начинается
        if m["label"] or laid["name"] or m["memorable"]:
            rt.thing.publish_thing(laid["key"], word=m["label"], seen=laid["name"], view=m["view"])
        place = rt.place._place_moment(m["layout"], snap, m["event"], m["event_since"], m["cut_since"])
        if snap is not None and (snap.x, snap.y, snap.heading) != tuple(pose):
            m["body"].post_fix(pose, (snap.x, snap.y, snap.heading))
        # где я ⊗ что здесь стоит — один эпизод
        rt.episodes._lay_episode(place, m["view"], event=m["event"], memorable=m["memorable"])
        return {"paired": m["paired"],
                "world": m["world"],     # прожитое кадра: шаг мира прямым взглядом
                "place": place,          # какое это место — «я это видел» или только что положенный вид
                "thing": laid["key"]}    # яма, в которую лёг осмотр (`t{n}`) — её файл держит взгляд потока
