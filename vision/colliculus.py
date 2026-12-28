"""Взгляд — верхние бугорки: одно поле карты (`Gaze.u`), держимая цель (`held`), прошлый взгляд (`eye`) и слой торможения
возврата (`ior`). Миг взгляда две половины: куда глаз смотрит сейчас (`now`: навстречу голове — VOR — или туда, куда
разрядилось поле) и куда смотреть дальше (`next`: побуждение ⊕ разрыв ⊕ покой входят в поле карты, оно оседает за миг и
разряжается, когда клетка накопления перешла порог). ВАЖНОЕ — то, что держит мысль, и то, где продолжение порвалось: сверху
место ПРЕДСКАЗЫВАЕТ раскладку (`PlaceFloor.mismatch`), мысль перераспределяет ток по виду (`template`), открытость
пути зовёт одним профилем лучей (`path_rest`), акт держит свою цель (`Acts.wanted`), копия своего акта гасит свой разрыв
(`Acts.mine`). Всё это взгляду ДАНО домом (`house/moment`): сам он читает лишь снимок мига. Взгляд держит саму цель; глаз —
её зажатый носитель в орбите: за орбитой глаз ждёт у упора, цель доносит голова (Guitton & Volle 1987). Тело идёт за
головой, голова — за взглядом (цепь звеньев, `body.acts`)."""
from __future__ import annotations

import numpy as np

from house.laws import out_of_ordinary


#: таяние торможения возврата, с мира — названо биологией: IOR сходит за ~3 с (Posner & Cohen 1984; Klein 2000;
#: Samuel & Kat 2003)
IOR_TAU_S = 1.0

# Два одинаковых полюса привода. В модели средняя задержка 2τ = 30 мс,
# 95% переноса за 71 мс. Частота кадров и время накопления поля независимы.
EYE_TAU_S = 0.015


def _spot(eye) -> np.ndarray:
    """Пятно клетки карты по кольцам, рад: шириной своей клетки, не уже фовеи."""
    return np.maximum(float(eye.thf), np.diff(np.asarray(eye.edge, dtype=float)))


def saccade_field(sight, field, mem=None) -> tuple:
    """→ (блуждание, разрыв), (RINGS, SPOKES). Блуждание — энергия формы у фовеи ⊕ остаток против памяти места (`mem`),
    долями средних по видимым клеткам. Разрыв — остаток поля сверх обычного этого шага (медиана ⊕ два робастных разброса),
    долей среднего — делительная нормировка: на ходу вспышка тонет в течении мира (Rensink, O'Regan & Clark 1997); свой
    канал: держимое им не держится, тяги покоя с ним не растут."""
    z = np.asarray(sight.z)
    seen = np.asarray(sight.seen, dtype=bool)
    zz = np.abs(z).sum(axis=2)
    # форма зовёт лишь у фовеи: E₂/(E₂ + e), как чистота цвета (Lennie, Haake & Williams 1991); периферия — переменой
    from vision.eye import default_eye
    thf = float(default_eye().thf)
    form = zz * (thf / (thf + np.asarray(sight.ecc, dtype=float)))[:, None]
    er = float(zz[seen].mean()) if seen.any() else 0.0
    # Цвет сравнивается со своим перенесённым следом в мелких клетках.
    # На крупную карту приходит модуль несовпадения до записи нового цвета.
    if field.color_rest is not None:
        from vision.eye import parent_cells, parvo_eye
        residual = field.color_rest.cpu().numpy()
        par = parent_cells(default_eye(), parvo_eye()).ravel()
        nc = zz.size
        col_a = (np.bincount(par, weights=residual.ravel(), minlength=nc) /
                 np.maximum(np.bincount(par, minlength=nc), 1)).reshape(zz.shape)
    else:
        col_a = np.abs(field.coarse_col())
    col_a = np.where(np.isfinite(col_a) & seen, col_a, 0.0)
    # Одна шкала за экспозицию. След хроматического шума не получает
    # столько же тока, сколько вся форма на почти сером изображении.
    signal = np.where(seen, form + col_a, 0.)
    level = float(signal[seen].mean()) if seen.any() else 0.
    if not level:
        return np.zeros_like(zz), np.zeros_like(zz)
    sal = signal / level
    if mem is not None and er > 0.:
        sal = sal + np.where(seen, mem / er, 0.0)
    # Память независимого движения: недавно двигавшийся, но замерший агент остаётся выделенным для взгляда.
    tr = np.where(seen, field.moving_trace(), 0.0)
    sal = sal + tr
    r = np.where(seen, field.residual(), 0.0)
    v = r[seen]
    m = float(v.mean())
    return sal, (np.clip(r - out_of_ordinary(v), 0.0, None) / m if m > 1e-12 else np.zeros_like(r))


def path_rest(sight, reading, going, ahead: float, width) -> np.ndarray:
    """ПУТЬ ЗОВЁТ ВЗГЛЯД ОДНИМ ПРОФИЛЕМ (поле безопасного хода — Gibson & Crooks 1938; смотрят туда, куда идут — Wilkie &
    Wann 2003, Lappi 2014): открытость лучей хода (`rays` · `opened` показания пути — стоящее ⊕ края в их прожитом смысле;
    лишь видимые лучи) зовёт сверх обычного видимых лучей, а луч, по которому тело идёт (`way`), — ещё темпом (`going`,
    `Acts.going`) × своей открытостью, профилем фовеи вокруг хода (гаусс в полфовеи). Каждая клетка карты читает профиль в
    своём поле — шириной `width` (не уже фовеи, как пятно клетки карты) наибольшим откликом (Riesenhuber & Poggio 1999; Lampl
    и др. 2004), на высоте покоя глаза; раздельные просветы разводит поле карты (`Gaze.next`), не разрез пути. `ahead` —
    куда идёт тело в голове, рад (`Head.feel`): луч хода t лежит в голове на t + `ahead`. Тела нет (`going` None) или путь
    не прочитан — не зовёт. → (RINGS, SPOKES) в доле открытого."""
    from vision.eye import EYE_REST_DEG, cell_dirs, default_eye
    cx, cy = cell_dirs(np.asarray(sight.ecc, dtype=float), np.asarray(sight.alpha, dtype=float), sight.gaze)
    if going is None or reading is None or reading["rays"] is None:
        return np.zeros_like(cx)
    r, o, way = np.asarray(reading["rays"], dtype=float), np.asarray(reading["opened"], dtype=float), float(reading["way"])
    half = 0.5 * float(default_eye().thf)
    p = np.clip(o - float(o.mean()), 0.0, None) + float(going) * o * np.exp(-(r - way) ** 2 / (2.0 * half * half))
    a = np.remainder(cx - float(ahead) + np.pi, 2.0 * np.pi) - np.pi                 # клетка в системе хода
    s = np.broadcast_to(np.asarray(width, dtype=float), cx.shape)
    h = (p[None, None, :] * np.exp(-(a[..., None] - r[None, None, :]) ** 2 / (2.0 * s[..., None] ** 2))).max(axis=-1)
    return h * np.exp(-(cy + np.radians(EYE_REST_DEG)) ** 2 / (2.0 * s * s))


class Gaze:
    """Состояние взгляда: держимая цель (`held`), прошлый взгляд (`eye`), поле карты (`u`), слой торможения возврата
    (`ior`)."""

    def __init__(self, on_reset=None):
        self._on_reset = on_reset
        self.held = None                 # держимая цель, рад, система головы (за орбитой — дальше глаза); None — не держит
        self._held_before = None         # тот же луч перед встречным ходом глаза
        self.eye = None                  # рад, система головы; None — ещё не смотрел
        self.velocity = np.zeros(2)      # собственная скорость глаза без встречного поворота головы, рад/с
        self.retinal_overlap = None      # измерение последней встречи для телеметрии наблюдателя
        self.spatial_overlap = None
        self.jump = 0.0                  # пройденный за миг угол без VOR, рад
        self.taken = 0.0                 # сколько вида под фовеей холст уже впитал
        self.u = None                    # мембрана поля карты (кольца × спицы), в обычном побуждении; None — в покое
        self.ior = None                  # слой торможения возврата на мелких клетках (кольца × спицы); None — пуст
        self._ior_at = None              # взгляд, на котором слой лежит, рад, система головы
        self._map = None                 # ядро поля карты ⊕ крупная клетка над каждой мелкой — раз на глаз

    def now(self, turn, flip: bool, dt: float | None = None, *, pitch: float | None = None) -> tuple:
        """Взгляд в голове, поворот за миг и саккада. Цель может лежать за орбитой.
        При заданном шаге глаз движется к ней с критическим затуханием.
        Вызов без времени возвращает положение равновесия. С известным наклоном головы к концу шага
        поворот задан в осях шеи, без наклона — угловым сдвигом карты."""
        from vision.eye import EYE_ORBIT_DEG, EYE_REST_DEG, default_eye
        if dt is not None and (not np.isfinite(dt) or dt < 0):
            raise ValueError("Invalid gaze interval")
        orb = float(np.radians(EYE_ORBIT_DEG))
        prev = self.eye
        if flip:
            if self._on_reset is not None:
                self._on_reset()
            self.held, self.u, self.taken = None, None, 0.0
            self.ior = self._ior_at = None
            self.velocity.fill(0.)
        start = np.array([0., -np.radians(EYE_REST_DEG)]) if prev is None or flip else np.asarray(prev)
        self._held_before = self.held
        target = None
        if self.held is not None:
            # VOR переносит фиксацию вместе с доступной частью цели. Пока цель
            # за упором, остаток угла по-прежнему доступен шее через held.
            before = np.clip(self.held, -orb, orb)
            if pitch is None:
                self.held = (self.held[0] - float(turn[0]), self.held[1] - float(turn[1]))
            elif turn[0] or turn[1]:
                from vision.standing_field import turned
                self.held = turned(np, *self.held, -turn[0], -turn[1], pitch - turn[1])
            target = np.clip(self.held, -orb, orb)
            start = np.clip(start + (target - before), -orb, orb)
        if dt is None:
            position = start if target is None else target
            self.velocity.fill(0.)
        elif target is None:
            # После отпускания цели остаются инерция и вязкое трение.
            position = start - self.velocity * (EYE_TAU_S / 2) * np.expm1(-2 * dt / EYE_TAU_S)
            self.velocity *= np.exp(-2 * dt / EYE_TAU_S)
        else:
            # Точное решение τ²x″ + 2τx′ + x = target за время между кадрами.
            r = dt / EYE_TAU_S
            decay = np.exp(-r)
            speed = self.velocity
            offset = target - start
            position = start + (-np.expm1(-r) - r * decay) * offset + dt * decay * speed
            self.velocity = decay * (speed + r * (offset / EYE_TAU_S - speed))
        self.velocity[(np.abs(position) >= orb) & (position * self.velocity > 0)] = 0.
        position = np.clip(position, -orb, orb)
        self.jump = float(np.linalg.norm(position - start))
        self.eye = tuple(map(float, position))
        eye = (0., 0.) if prev is None else (self.eye[0] - prev[0], self.eye[1] - prev[1])
        saccade = prev is None or self.jump > float(default_eye().thf) or bool(flip)
        return self.eye, eye, saccade

    def _geometry(self) -> tuple:
        """Геометрия карты, от взгляда не зависит → (K — связь клеток: пятно шириной своей клетки, не уже фовеи,
        `exp(−d²/2σᵢσⱼ)` — в пятне клетки сотрудничают, дальше соперничают (`1 − K`); крупная клетка над каждой мелкой)."""
        if self._map is None:
            from vision.eye import cell_dirs, default_eye, parent_cells, parvo_eye
            eye, pe = default_eye(), parvo_eye()
            x, y = (a.ravel() for a in cell_dirs(eye.ecc_of(), eye.alpha))
            s = np.broadcast_to(_spot(eye)[:, None], (eye.rings, eye.spokes)).ravel()
            K = np.exp(-((x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2) / (2.0 * s[:, None] * s[None, :]))
            self._map = (K, parent_cells(eye, pe).ravel())
        return self._map

    def _inhibition(self, fld, sight, dt: float, *, exposure_s: float | None = None) -> np.ndarray:
        """ТОРМОЖЕНИЕ ВОЗВРАТА — один тающий слой карты приоритета (Bisley & Goldberg 2010; Klein 2000), на мелких клетках:
        его везёт стоячее поле — клетка берёт то, что держала клетка, откуда пришло её содержимое (`InnerEye.source_at`:
        поворот ⊕ ход от фокуса; через саккаду — переназначение, Duhamel, Colby & Goldberg 1992), — и он тает необъяснённым
        (что поле не объяснило, того карта не помнит). Под фовеей растёт шунтирующим законом τ·İ = −I + D·(1 − I) (D = 1 под
        фовеей; Grossberg 1973): осматриваемое тормозится к половине — это и есть усталость фиксации, — оставленное тает с τ
        `IOR_TAU_S` (`dt` — шаг мира, с). Мелкие клетки — затем, что метка шириной фовеи в периферии крупных падает между их
        центрами (⊗ метка полем на клетках головы). → (RINGS, SPOKES) доля торможения крупной клетки — среднее мелких под ней."""
        from vision.eye import cell_dirs, cell_of, default_eye, parvo_eye
        pe, eye = parvo_eye(), default_eye()
        fe = np.asarray(pe.ecc_of(), dtype=float)
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        fx, fy = cell_dirs(fe, pe.alpha, g)
        ior = np.zeros(fx.shape)
        par = self._geometry()[1]                                        # крупная клетка над мелкой
        if self.ior is not None:
            source = fld.source_at(np.stack([fx.ravel(), fy.ravel()], axis=1))
            r, k, inside = cell_of(pe, *(source - self._ior_at).T)
            ior = np.where(inside, self.ior[r, k], 0.0).reshape(fx.shape)   # откуда пришло содержимое клетки
        ior = ior * (1.0 - np.asarray(fld.unexplained, dtype=float).ravel()[par].reshape(fx.shape))
        D = (fe <= float(eye.thf)).astype(float)[:, None]
        top = D / (1.0 + D)
        # Без света в уравнении шунта D = 0 и остаётся только утечка.
        exposed = dt if exposure_s is None else min(dt, exposure_s)
        ior *= np.exp(-(dt - exposed) / IOR_TAU_S)
        self.ior = top + (ior - top) * np.exp(-(1.0 + D) * exposed / IOR_TAU_S)
        self._ior_at = g
        n = eye.rings * eye.spokes
        share = np.bincount(par, weights=self.ior.ravel(), minlength=n) / np.maximum(np.bincount(par, minlength=n), 1)
        return share.reshape(eye.rings, eye.spokes)

    def next(self, m, mem, template, reading, going, wanted, mine, own, dt) -> None:
        """Куда смотреть дальше — ОДНО ПОЛЕ КАРТЫ каждый миг (нейронное поле — Amari 1977; верхние бугорки — Trappenberg,
        Dorris, Munoz & Klein 2001): мембрана клетки за миг `MOMENT_S` оседает к своему входу за вычетом торможения
        активности вне своего пятна (`_geometry`; одно пятно активности тормозит единицей). Вход — побуждение сверх обычного
        поля (обычное — порог разряда): блуждание (`saccade_field` ⊕ расхождение с местом, которое ждётся, `mem`), разрыв
        (без того, что предсказала копия своего акта, `mine`), покой — путь одним профилем (`path_rest`: `going` — темп, None —
        тела нет; `reading` — показание пути) ⊕ акт (`wanted` — его целевая волна), в мере самого заметного; побуждение и
        разрыв гасит слой торможения возврата (`_inhibition`); за вычетом цены ХОДА — насколько держать глаз там напряжённее,
        чем там, где он сейчас: разность потенциальной энергии пружины орбиты (Robinson 1964; звено у базы даром — Игорь 09-28),
        с шеей (`own["neck"]`) — всей цепи: прямо даром, а ход назад к прямому напряжение снимает (возвратная саккада, пила
        водителя — Lappi & Lehtonen 2013). ЗОНА ФИКСАЦИИ — бугор на держимой цели: фовея у цели ⊕ клетка, что цель вмещает; её держит
        лишь невзятое полем (`taken`; разрыв не держит) — взятый вид глаз отпускает, — и она тормозит клетки накопления.
        Держимая цель едет со сдвигом куска под фовеей (`InnerEye.held_shift`); не покрывает видимого — держать нечем.
        Ожидание перераспределяет ток видящих клеток до порога разряда. Когда
        `template` отсутствует, виды кандидатов не читаются. САККАДА — когда клетка накопления (вне зоны)
        перешла порог. Цель глаза даёт популяционный вектор разряда всей карты. Разряд тратит поле."""
        from body.self_motion import EYE_RANGE, HEAD_REACH
        from house.laws import MOMENT_S
        from vision.eye import VIEW_PARTS, cell_dirs, cell_of, default_eye, view_at
        fld, sight = m["field"], m["sight"]
        overlap = m.get("retinal_return")
        self.retinal_overlap = None if overlap is None else float(overlap.sum())
        eye = default_eye()
        g0 = (float(sight.gaze[0]), float(sight.gaze[1]))                    # где глаз
        cx, cy = cell_dirs(sight.ecc, sight.alpha, sight.gaze)
        seen = np.asarray(sight.seen, dtype=bool)
        spatial = m.get("spatial_return")
        self.spatial_overlap = None
        if spatial is not None:
            # Return an angular bin's power once, even when multiple fine
            # retinal cells now cover it. Never excite an invisible ray.
            hx, hy = cell_dirs(eye.ecc_of(), eye.alpha)
            r, s, inside = cell_of(eye, hx - g0[0], hy - g0[1])
            measured = inside & seen[r, s]
            returned = np.zeros(seen.shape)
            np.add.at(returned, (r[measured], s[measured]), spatial.sum(-1)[measured])
            self.spatial_overlap = float(returned.sum())
            overlap = returned if overlap is None else overlap + returned
        exposure = dt if m.get("exposure_s") is None else m["exposure_s"]
        free = 1.0 - self._inhibition(fld, sight, own["step_s"], exposure_s=exposure)
        zone = None
        if self.held is not None:
            # слежение: цель едет с куском под фовеей; держимое — что сетчатка у цели покрывает: фовея у цели ⊕ клетка, чьё
            #   поле цель вмещает (за орбитой фовея глаза до цели не достаёт); на пути едет с дорогой, назад — саккадой: пила
            #   водителя (Lappi & Lehtonen 2013; Authié & Mestre 2011)
            # VOR уже произошёл. Поле везёт исходный луч с поправкой света ровно один раз.
            if self._held_before is None:
                at, s = self.held, fld.held_shift()
            else:
                at, s = self._held_before, fld.held_shift(self._held_before)
            d0 = (float(at[0] + s[0]), float(at[1] + s[1]))
            r, k, inside = cell_of(eye, d0[0] - g0[0], d0[1] - g0[1])
            zone = np.hypot(cx - d0[0], cy - d0[1]) <= float(eye.thf)
            zone[r, k] |= bool(inside)
            zone &= seen
            self.held, zone = (d0, zone) if zone.any() else (None, None)
        prio, broke = saccade_field(sight, fld, mem)
        if mine is not None:
            K = np.sqrt(self._geometry()[0])
            own_spot = (K * mine.ravel()[None, :]).max(axis=1).reshape(mine.shape)
            prio = prio * (1.0 - own_spot)
            broke = broke * (1.0 - own_spot)                   # копия своего акта гасит пятно своей вещи (Sommer & Wurtz 2006)
        a = prio > 0.0                                         # видящие клетки — нейроны карты
        if not a.any():
            self.u = None
            return
        ordinary = float((prio + broke)[a].mean())             # обычное побуждение поля — порог разряда
        width = _spot(eye)[:, None]                            # пятно клетки
        top = float(prio.max())
        rest = top * path_rest(sight, reading, going, own["ahead"], width)
        # Локальное совпадение измеренного движения с прогнозом привода
        # на той же сетчатке. Раскладываем массу совпадения по пятну карты `K`,
        # а в зоне фиксации не ослабляем совпавший ход собственной руки IOR.
        K = self._geometry()[0]
        if overlap is not None:
            spot = (K @ overlap.ravel()).reshape(overlap.shape)
            mask = np.where(zone, 1.0, free) if zone is not None else free
            rest = rest + top * spot * mask
        if wanted is not None and float(wanted.max()) > 0.0:
            rest = rest + top * wanted / float(wanted.max()) * free
        def tension(ax, ay):                                   # держать глаз там: пружина орбиты (с шеей — всей цепи)
            return ((ax / EYE_RANGE) ** 2 + (ay / EYE_RANGE) ** 2 if own["neck"] is None else
                    (ax + float(own["neck"])) ** 2 / (EYE_RANGE ** 2 + HEAD_REACH ** 2) + (ay / EYE_RANGE) ** 2)
        cost = tension(cx, cy) - tension(g0[0], g0[1])          # цена хода — разность напряжений
        drive = prio + broke
        if zone is not None:
            # взятое — сколько вида под фовеей холст уже впитал (впитывание во времени, `InnerEye._surface`): новое держит
            #   глаз ~τ, знакомое отпускает скорее; активное совпадение хода руки в фовее остаётся невпитанным.
            self.taken = 1.0 - float(fld.unabsorbed)
            # За границей фиксации тот же вид может занимать много клеток.
            # Снимаем у них лишь долю, объяснённую и фактурой холста,
            # и местным переносом. Ток разрыва проходит целиком.
            unexplained = fld.unexplained
            if unexplained is not None:
                # В unexplained уже входит передача магно. При саккаде
                # молчат обе стороны сравнения, подтверждения нет.
                drive -= prio * self.taken * (fld.magno - unexplained)
            if overlap is not None:
                self.taken *= max(0.0, 1.0 - float(overlap[zone].sum()))
            drive = np.where(zone, prio * (1.0 - self.taken), drive)
        if template is not None:
            codes = view_at(sight, np.stack([cx[a], cy[a]], axis=1), None, fld, VIEW_PARTS)
            power = m.get("spatial_power")
            if power is None:
                drive[a] = template(codes, drive[a])
            else:
                bins = m["head"].back[a]
                local = np.where(bins >= 0, power.ravel()[bins], 0.)
                drive[a] = template(codes, drive[a], spatial_power=local)
        x = np.where(a, (drive * free + rest) / ordinary - cost - 1.0, -1.0)
        # поле после разряда: клетки накопления — в покое, клетки фиксации — у своего входа (фиксация тонична — Munoz &
        #   Wurtz 1993)
        u = self.u if self.u is not None else np.where(zone, x, -1.0) if zone is not None else np.full_like(x, -1.0)
        # В паузе карты нет входа. Сохранившийся заряд стекает к покою −1.
        if dt > exposure and self.u is not None:
            u = -1.0 + (u + 1.0) * np.exp(-(dt - exposure) / MOMENT_S)
        n = np.maximum(K @ a.ravel().astype(float), 1.)
        f = np.where(a.ravel(), np.clip(u.ravel(), 0.0, None) / n, 0.0)   # активность в пятнах
        inh = (f.sum() - K @ f).reshape(x.shape)
        # Точное решение τu′ = x − inh − u при постоянной подаче кадра.
        u = np.where(a, u - np.expm1(-exposure / MOMENT_S) * (x - inh - u), -1.0)
        build = (np.clip(u, 0.0, None) * (a if zone is None else a & ~zone)).ravel()
        # Вне пятна действует торможение 1 − K, внутри K связывает энергию
        # разряда с током соседей. Обе величины берём на пятно (1/n), как
        # у торможения: плотная фовеальная сетка не умножает энергию вида.
        energy = build * build / n
        current = build * ((K @ energy) / n)
        total = current.sum()
        if not total > 0.0:
            self.u = u
            return
        target = (float((current * cx.ravel()).sum() / total), float((current * cy.ravel()).sum() / total))
        self.held, self.taken, self.u = target, 0.0, None                   # разряд тратит поле
