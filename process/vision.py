"""Зрение — орган одного дома (`rt.vision`): кадр раскладывается один раз, стоячее поле шагает ходом мира, быстрый путь
смотрит (`look_moment`), медленный узнаёт (`recognise_moment`). Дому остаётся дверь пикселей (`feed_video_frame`),
поток мигов и тело; этажи вещи и места, взгляд, эпизоды — соседние органы (`process/`).

Что орган держит: разложение текущего кадра (по тождеству объекта), стоячее поле, прожитое последнего шага мира
(`world`), событие мира и памятность кадра (`event` · `memorable`), истории неожиданности и заряда (`Lived`).
"""
from __future__ import annotations

import numpy as np

#: окно прожитого глаза, секунд мира: норма неожиданности шага мира (событие мира) и норма заряда момента — одно окно,
#: живьём и на записи одно
EVENT_WINDOW_S = 6.0


class Vision:
    """От света до снимка мига и его узнавания. Состояния между кадрами — стоячее поле и прожитое шага."""

    def __init__(self, rt):
        self.rt = rt
        self._memo = None                # разложение кадра ⊕ прямой взгляд — по тождеству кадра (`eye_frame`)
        self._fine = None                # (разложение кадра, прямой взгляд ТОНКОГО пути) — по тождеству разложения (`look_fine`)
        self._inner = None               # стоячее поле (`adapters/inner_eye`), рождается первым кадром
        self.frame = None                # разложение кадра, которым поле шагнуло последним (`world_step` раз на кадр)
        self.when = 0.0                  # часы этого кадра, с мира: время источника, иначе часы тела; без обоих часов нет
        self._when_prev = None           # часы прошлого шага — их разность есть время шага для стоячего поля
        self._neck_prev = None           # где голова стояла на теле на прошлом шаге мира, рад
        self._tilt_prev = None           # насколько голова была наклонена к плечу на прошлом шаге мира, рад
        self._nod_prev = None            # насколько голова была кивнута на прошлом шаге мира, рад (подбородок вниз — плюс)
        self.world = None                # прожитое последнего шага мира: shift · surprise · explained · act_residual · advance · free · pull · flow · bend
        self.event = False               # событие мира на последнем шаге — неожиданность из ряда вон над своей историей
        self.memorable = False           # памятен ли кадр: событие мира ⊕ заряд разбора (`_appraise_frame`)
        self._appraised = None           # кадр, разобранный аппрайзалом (раз на кадр)
        self._surprise_hist = None       # прожитая неожиданность шага мира (`Lived`)
        self._charge_hist = None         # прожитый заряд момента (`Lived`)
        self._way: list = []             # (путь, ∫нагрузки, вид, ∫ситуации, вид в сторону) — виды пути за охват ног
        self._view = None                # вид тонкого пути, удержанный за миг: (сумма взглядов, их вес) — его читают ноги
        self._aside = np.random.default_rng(0)   # куда тонкий глаз взглянет в сторону (`_expect_load`: уроки из повёрнутой головы)
        self._path = 0.0                 # пройденный путь тела, м — счёт видов пути
        self._load = 0.0                 # ∫ боковой нагрузки, прочувствованной по пути (отолиты, м/с²) — урок ног
        self._sit = 0.0                  # путь, где руки были заняты ситуацией (`Wheel._situational`) — там посул не учится

    # ── кадр ─────────────────────────────────────────────────────────────────────────────────────
    def eye_frame(self, image, right=None, wide=None, fov_deg=None, wide_fov=None):
        """Кадр раскладывается и прямой взгляд снимается один раз на кадр → (arr, frames, взгляд); память — по
        тождеству кадров. Прямой взгляд — предсаккадная периферия: ландшафт саккадного поля и грубая ступень сведения.
        `fov_deg` · `wide_fov` — оптика источника из его закона (поток передаёт их первым чтением кадра); без закона
        кадр читается камерами самого тела (`SHARP_CAM` · `WIDE_CAM`)."""
        from adapters.eye import SHARP_CAM, WIDE_CAM, default_eye
        # спрошенный без пары берёт снятый с парой: моды левого глаза от пары не зависят, только биение;
        # обратное неверно — без пары биения взять негде
        memo = self._memo
        if (memo is not None and memo[0] is image and (right is None or memo[3] is right)
                and (wide is None or memo[5] is wide)):
            return memo[1], memo[2], memo[4]
        # глаз читает источник как есть: сетка размечена в углах (`docs/eye.md` §4), широкий кадр — та же сетка
        arr = np.asarray(image)
        fr = default_eye().frames(arr, None if right is None else np.asarray(right),
                                  fov_deg=SHARP_CAM[1] if fov_deg is None else float(fov_deg),
                                  wide=None if wide is None else np.asarray(wide),
                                  wide_fov=WIDE_CAM[1] if wide_fov is None else float(wide_fov))
        pre = default_eye().look(fr)
        self._memo = (image, arr, fr, right, pre, wide)
        return arr, fr, pre

    def look_fine(self, fr):
        """Прямой взгляд ТОНКОГО пути глаза (E₂ = 2.5°) по тому же разложению кадра — раз на кадр: форма и поверхности
        (линии дороги — рукам, вид — посулу ног), без пары (биение читает грубый путь — поле и набегание)."""
        if self._fine is not None and self._fine[0] is fr:
            return self._fine[1]
        from adapters.eye import Frames, parvo_eye
        one = Frames(fr.grey, fr.opp, None, fr.shape, fr.fov, fr.wide, fr.wshape, fr.wfov)
        sight = parvo_eye().look(one)
        self._fine = (fr, sight)
        return sight

    def field(self):
        """Стоячее поле — одно на дом, в системе головы (`adapters/inner_eye`)."""
        inner = self._inner
        if inner is None:
            from adapters.inner_eye import InnerEye
            inner = self._inner = InnerEye()
        return inner

    # ── шаг мира ─────────────────────────────────────────────────────────────────────────────────
    def world_step(self, fr, pre, body=None, at=None, neck=None, tilt=None, nod=None) -> dict:
        """Шаг мира — раз на кадр (узнаётся по разложению `fr`): стоячее поле переносится ходом мира и впитывает
        прямой взгляд. `body` (`process.body.Body`): его каналы (`Body.take`: поворот ⊕ тангаж) — поворот головы
        за кадр (рад), приор чтения хода: от своего поворота поле не пугается; охват тела за кадр (`V_REACH_MS`, разносы
        глаз) — диапазон ландшафта хода; прочитанный ход судит мозжечок, и тело делает шаг пути — здесь и больше нигде
        (спидометра и компаса у тела нет). `at` — время мира кадра: на нём тело отдаёт интегралы (одни часы с глазом);
        None — всё накопленное (запись, камера). `neck` · `tilt` · `nod` — где голова стоит на теле (поворот, наклон к плечу и
        кивок, рад; проприоцепция шеи): поворот и кивок шеи входят в приор хода мира, как поворот и тангаж тела, наклон вращает
        содержимое поля (у тела без оси ключа нет). Наружу — прожитое кадра: shift · surprise · explained · act_residual · advance · free (м, nan без тела)."""
        if self.frame is fr:
            return self.world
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
        w = self.field().step(pre, turn=turn, reach=reach, dt=step_s, roll=roll)
        self.frame = fr
        bl = float(body.baseline) if body is not None else 0.0
        # что лежит и стоит впереди — у ЗЕМЛИ поля (`InnerEye.ground`): её чтения кладутся ниже, когда тело сделало шаг
        self.world = {"shift": (float(w["shift"][0]), float(w["shift"][1])),
                      "surprise": float(w["surprise"]), "explained": float(w["explained"]),
                      "act_residual": w["act_residual"], "advance": w["advance"],
                      "free": float("nan"),             # свободная дальность до стоящего в полосе, м
                      "pull": (0.0, 0.0),               # тяги рук — углом обхода, рад: единица курса
                      "flanks": (0.0, 0.0),             # бока — сильнейший угловой поток стоящего вне полосы на единицу хода, 1/м
                      "lines": (0.0, 0.0),              # линии дороги слева и справа — центровке рук
                      "flow": float("nan"),             # поток сцены, 1/с: ход ⊕ близость того, что видит пара (земля поля)
                      "load_far": None}                 # сильнейшая боковая нагрузка на пути за время до касания — вид ногам, м/с²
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
            if lane is not None:
                self._ground_step(fr, pre, body, took, step_s, lane, neck, tilt, nod)
            self._expect_load(fr, body, step_s)
        # событие кадра — неожиданность шага мира «из ряда вон» над нормой своего потока (`Lived`, бар не ниже 0.1);
        # смотреть ≠ запоминать
        from core.primitives import Lived
        hist = self._surprise_hist
        if hist is None:
            hist = self._surprise_hist = Lived(EVENT_WINDOW_S, 30, 2.0 * 1.4826, robust=True)
        # норма робастна (медиана ⊕ 2·1.4826·MAD): кадр-разрыв в окне иначе поднимает бар и глушит события на всё окно
        bar = max(0.1, hist.width()) if hist.lived else 0.1
        sp = float(self.world["surprise"])
        norm = hist.lived                           # пока нормы нет, «из ряда вон» сказать не о чем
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

    def _ground_step(self, fr, pre, body, took, step_s: float, lane: float, neck, tilt, nod) -> None:
        """ЗЕМЛЯ ПОЛЯ — шаг: тело сделало свой шаг (путь ⊕ поворот каналов) — земля едет его ходом; что увидел этот кадр —
        в неё (линии — тонкий путь, стоящее и дорога — пара); тело читает только её (`world`: линии, свободная дальность, тяги
        рук, бока). Взгляды клетки стекают по времени (`Ground.carry`): у линий — за МИГ (`Runtime.MOMENT_S`, 0.2 с), у стоящего —
        за время, за которое тело своим прожитым ходом дошло бы до него. ⊗ Среднее за время, за которое тело проходит ближний
        пояс, и держать невиданное, пока его несёт ход (09-25): линии против сноса r −0.68 при −0.78 у кадра — сеткой (средним
        клеток сетчатки вместо их суммы), стоящее, увиденное раз, жило в полосе секундами — тяги в 92% тиков (Игорь: «поле должно
        быть острее и быстрее меняться»); ⊗ всё за миг — далёкое, которое грубая пара видит не каждый кадр, мигало, как в кадре
        (тяги 1.07 переключения в секунду)."""
        fld, cb = self.field(), self.rt._cerebellum
        eye_h = float(lane) * float(body.baseline)                  # высота глаза, м
        ground = fld.ground
        own = cb.own_pace() if cb is not None else None
        # перёд тела — геометрия тела из закона источника (как высота глаза); не объявлен — тела впереди глаза нет
        law = self.rt._video_stream._depth_law
        front = float(law["nose"]) / eye_h if "nose" in law else 0.0
        ground.carry(float(body.moved) / eye_h, float(took[0]), step_s, self.rt.MOMENT_S,
                     float(own) / eye_h if own else None, front)
        head = (0.0 if neck is None else float(neck), 0.0 if tilt is None else float(tilt), 0.0 if nod is None else float(nod))
        seen = fld.seen_stands(pre, lane, *head)
        if seen is not None:
            ground.see_stands(seen[0], seen[1], seen[2])
        lines = fld.seen_lines(self.look_fine(fr), lane, *head)
        if lines is not None:
            ground.lines.see(lines[0], lines[1], lines[2], total=True)
        # полоса тела гнётся по дуге, которой руль намерен идти (копия намерения руля, 1/м → 1/высота глаза)
        line_l, line_r, free, pull_l, pull_r, flank_l, flank_r, near = ground.read(float(self.rt.wheel.kappa_src) * eye_h)
        self.world["lines"] = (line_l, line_r)
        self.world["free"] = free * eye_h if free == free else float("nan")          # высот глаза → м
        self.world["pull"] = (pull_l, pull_r)
        self.world["flanks"] = (flank_l / eye_h, flank_r / eye_h)                   # 1/высота глаза → 1/м
        if body.v == body.v and near == near:
            # ПОТОК СЦЕНЫ — того же рода, что набегание (ход / дальность), но по всему, что видит пара, не по полосе: в узком
            #   месте он велик при том же ходе — второе чувство ног (`Wheel._feet`); близость — земли поля, взвешенная сетчаткой.
            #   ⊗ Медиана дальности пары кадра (до 09-25): порядковая статистика по сырому кадру, 18% за тик (p90, запись кольца)
            self.world["flow"] = max(0.0, float(body.v)) * near / eye_h

    def _expect_load(self, fr, body, step_s: float) -> None:
        """Вид говорит НОГАМ, какой нагрузки ждать: `world["load_far"]` — сильнейшая боковая нагрузка, которую тело почувствует на
        пути, пройденном за прожитое время до касания (правило гонщика: оттормозился ДО угла; против прожитого предела —
        `Wheel._senses`). Без этого ноги узнавали об изгибе от рук на самом входе, жали до прожитых пределов и входили на
        10…12 м/с при 8.2 у учителя (09-21). УЧИТ МИР: вид, снятый за охват ног отсюда, — сильнейшей нагрузкой, прочувствованной
        отолитами на этом пути (средней за горизонт рук), если весь этот путь вела дорога (путь, где руки были заняты
        ситуацией, — отворот, пячение, — не учит; удар не учит). Каждый кадр тонкий глаз ещё и взглядывает в сторону в пределах
        привычного диапазона (`Cerebellum.eye_range`) — нагрузка дороги впереди от взгляда не меняется, цель та же.
        ⊗ Дуга целью и бросок `дуга·v²` у ног (до 09-25) — формула квадрата, которой тело не знает (Игорь 09-25): нагрузку оно
        чувствует; ⊗ самая крутая прочувствованная дуга целью (до 09-24): объезды и перекрут хоста учили ноги тормозить там,
        где тело само вильнуло; ⊗ ПОСУЛ РУК (до 09-24 ночи) — память видов, учимая шумом центровки, увела тело с дороги: руки
        ведёт то, что видно сейчас (`Wheel._act`), посул у ног — помощь, не руль (Игорь 09-18). ВИД ДЕРЖИТСЯ ЗА МИГ, как
        положение в земле поля: взгляды складываются и стекают по времени (`Runtime.MOMENT_S`), ноги читают удержанное (Игорь
        09-25: «брать с сырого кадра неправильно»; ⊗ вид кадра как есть: посул ногам мерцал 0.53 м/с² за тик при 0.43 обычных,
        prereg12). Урок — не больше всей поправки (⊗ доля пути в охвате без меры: норма набегания 4.7·10⁹ дала доле 2·10⁸, и
        связь ушла в бесконечность и `nan`, prereg12)."""
        cb = self.rt._cerebellum
        if cb is None or not (body.v == body.v):
            return
        now = self.look_fine(fr).apart
        if now is None:
            return
        keep = float(np.exp(-float(step_s) / self.rt.MOMENT_S))
        s0, w0 = self._view if self._view is not None and self._view[0].size == now.size else (0.0, 0.0)
        self._view = (s0 * keep + now, w0 * keep + 1.0)
        held = self._view[0] / self._view[1]
        n = float(np.linalg.norm(held))
        ctx = held / n if n > 0.0 else held
        # НОГИ читают вид на СВОЁМ горизонте — времени до касания: какая нагрузка ждёт тело на пути, который оно пройдёт за
        #   это время
        self.world["load_far"] = cb.feet.promise.expect(ctx)
        lim = cb.loom_limit()
        if self.rt._crashed_now or not lim or not body.moved > 0.0:
            return
        span = cb.eye_range()
        aside = None
        if span:
            from adapters.eye import Frames, parvo_eye
            n = float(self._aside.uniform(-span, span))
            one = Frames(fr.grey, fr.opp, None, fr.shape, fr.fov, fr.wide, fr.wshape, fr.wfov)
            aside = (parvo_eye().look(one, gaze=(n, 0.0)).apart, n)
        wh, moved = self.rt.wheel, float(body.moved)
        self._path += moved
        # НАГРУЗКА по пути — интегралом (отолиты: что тело прочувствовало) ⊕ путь, где руки были заняты ситуацией
        law = self.rt._video_stream._depth_law
        self._load += (abs(float(law["g_lat"])) if law is not None and "g_lat" in law else 0.0) * moved
        self._sit += moved if wh._situational else 0.0
        self._way.append((self._path, self._load, ctx, self._sit, aside))
        # охват — ход не ниже своего малого (⊗ охват по ходу глаза без пола, до 09-23: у стоящего и ползущего тела урок рос
        #   без меры)
        own = cb.own_pace()
        pace = max(float(body.v), own if own is not None else 0.0)
        reach = pace / float(lim)
        if not reach > 0.0:
            return                                         # ход обнулён неожиданностью шага мира (удар о стену): охвата нет — урока нет
        hor = pace * cb.hands_horizon(self.rt.wheel._dt)   # горизонт рук — нагрузка пути меряется на нём
        far = max(hor, reach)                              # охват ног — время до касания
        while len(self._way) > 1 and self._path - self._way[1][0] >= far:
            self._way.pop(0)                               # самый старый вид — тот, что снят ровно за охват ног отсюда
        share = min(1.0, moved / reach)
        # урок НОГАМ: вид, снятый за охват ног отсюда, — сильнейшей нагрузкой, прочувствованной на этом пути, если путь вела
        #   дорога; взгляду в сторону — та же цель
        p0, _r0, c0, s0, a0 = self._way[0]
        if self._path - p0 >= far and self._sit == s0:
            strongest, b = 0.0, 0
            for a in range(len(self._way)):
                while b < len(self._way) - 1 and self._way[b][0] - self._way[a][0] < hor:
                    b += 1
                run = self._way[b][0] - self._way[a][0]
                if run >= hor:
                    strongest = max(strongest, abs(self._way[b][1] - self._way[a][1]) / run)
            cb.feet.promise.teach(c0, strongest, share, cb._t)
            if a0 is not None and a0[0] is not None:
                cb.feet.promise.teach(a0[0], strongest, share, cb._t)

    # ── фиксация ─────────────────────────────────────────────────────────────────────────────────
    def _features(self, image, gaze=(0.0, 0.0), right=None, wide=None) -> dict:
        """Одна фиксация в направлении `gaze` (доли полукадра) → {verge, sight, world, envelope}."""
        # размер выхода не зависит от плотности источника: сетчатка размечена в углах; на грубом источнике клетки
        # зажимаются в `_SIGMA_MIN`, и `indep` сам снимает им вес
        from adapters.eye import default_eye, gaze_px
        # кадр раскладывается один раз, от взгляда зависит только сетка
        arr, fr, pre = self.eye_frame(image, right, wide)
        # фовеация — взгляд, а не вырезка (кроп менял бы угловой размер вещи): `gaze` в долях полукадра, разрешение
        # туда даёт сама сетчатка. Фиксация — один акт: глаз поворачивается и сводится разом из предсаккадной
        # периферии (`Eye.fixate`); без сведения фаза фовеи заворачивается вблизи
        sight = default_eye().fixate(fr, gaze=gaze_px(gaze[0] * arr.shape[1] * 0.5,
                                                      gaze[1] * arr.shape[0] * 0.5, arr.shape),
                                     prior=pre)
        # стоячее поле (в системе головы) шагает прямым взглядом раз на кадр (`world_step`), а не фиксацией —
        # перенос актом саккады его разрушает; фиксация поле только читает и метит своё направление осмотренным,
        # а тонкое содержимое уходит на этаж вещи целым видом
        inner = self.field()
        self.world_step(fr, pre)
        inner.inspect(sight.gaze)

        def _u(v):
            n = float(np.linalg.norm(v))
            return v / n if n > 1e-9 else v
        # сведение — акт и оно же дальность фиксируемой вещи; дальность пробы спрашивают у взгляда (`sight`).
        # Признак узнавания — модули тех же мод ⊕ оппонентность тех же клеток. Личность читается у взгляда, а не у
        # стоячего поля: поле ретинотопно, и после саккады вещь лежит в нём на грубой периферии
        return {"verge": sight.verge_norm, "sight": sight, "world": dict(self.world),
                "envelope": np.concatenate([_u(sight.env), _u(sight.colour)])}

    def _appraise_frame(self, feat: dict) -> None:
        """Кадр разбирается один раз — остатком шага мира: своё движение вычло само поле, остаётся «что изменилось
        в мире», и оно двигает химию тем же разбором, что текст и звук. Здесь же решается, памятен ли кадр. Пустой
        (плоский) кадр — молчащий канал, разбирать в нём нечего."""
        env = np.asarray(feat["envelope"], dtype=float)
        if env.size == 0 or not np.any(env):
            return
        wf = self.frame
        if wf is None or wf is self._appraised:
            return
        self._appraised = wf
        self.rt._appraise_and_apply(float(feat["world"]["surprise"]))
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
    def look_moment(self, frame, label=None, frame_right=None, frame_wide=None,
                    gaze=None, body=None, extent: float = 0.0, at=None, settled: bool = True) -> dict:
        """Быстрый путь мига — «где»: шаг мира, один взгляд, вид в яму вещи по непрерывности, раскладка места.
        Наружу — снимок мига: всё, что нужно медленному пути (`recognise_moment`), не заглядывая в живые органы.

        Миг мира — один взгляд: куда смотреть, решил зовущий (`Stream._select_gaze`), и `gaze` приходит долей
        кадра (нет его — взгляд прямой); `extent` — протяжённость того, на что взгляд сел (рад), мерил её тот же
        выбор. `body` — тело с одометрией (`process.body.Body`): его каналы — поворот головы, шаг мира читает его
        ход и двигает его, его положение — файл места. `label` — слово учителя об этом миге: оно цепляется к тому,
        что осело (`_dig_thing`), а произносит его медленный путь. `at` — время мира кадра (часы прожитого). `settled`
        — взгляд осел (посадка кончена): личность читается у осевшей фиксации, взгляд в полёте ямы не роет."""
        arr = np.asarray(frame)
        gx, gy = (0.5, 0.5) if gaze is None else (float(gaze[0]), float(gaze[1]))
        _, fr, pre = self.eye_frame(arr, frame_right, frame_wide)
        # шаг мира — прямым взглядом, до фиксации и раз на кадр (повторный запрос отдаёт то же прожитое): перенос
        # актом саккады поле разрушил бы, а фиксация его только читает
        world = self.world_step(fr, pre, body, at)
        # фовеация — взгляд, а не вырезка (кроп менял бы угловой размер вещи): взгляд долей полукадра, у каждой
        # оси своё полуполе (y вверх), разрешение туда даёт сама сетчатка. Падение фиксации — падение органа, оно
        # обязано быть видно, а не глотаться взглядом в центр
        feat = self._features(arr, (2.0 * gx - 1.0, -(2.0 * gy - 1.0)), frame_right, frame_wide)
        self._appraise_frame(feat)
        view, sight = feat["envelope"], feat["sight"]
        # взгляд в радианах берётся у самого глаза (`Sight.gaze`), а не выводится обратно из округлённой доли кадра
        act = (float(sight.gaze[0]), float(sight.gaze[1]))
        # вид мига идёт в яму вещи: «та же вещь» — по непрерывности взгляда, а не по имени; часы ямы — часы кадра
        #   (⊗ яма на каждый взгляд в полёте: 56% проходов взгляда по яме длились ОДИН кадр, 78% — не больше трёх)
        dug = (self.rt.thing._dig_thing([view], label=label, at=act, extent=float(extent))
               if settled or label else None)
        # снимок мига: событие и памятность — этого кадра; `*_since` медленный путь конвейера копит сам.
        # «Есть ли пара» (`paired`) спрашивается у глаза, а не у того, кто передал кадры: правый кадр может прийти
        # и не дать биения. Без пары дальность — nan, сведение — ноль
        return {"layout": self.rt.place._scene_layout(arr),   # раскладка периферии прямого взгляда — вид места
                "world": world,          # прожитое кадра: шаг мира прямым взглядом
                "event": bool(self.event), "event_since": bool(self.event),
                "cut_since": float(world["surprise"]) >= 1.0, "memorable": bool(self.memorable),
                "view": view, "dug": dug, "label": label,
                "paired": bool(pre.paired),
                "pose": None if body is None else (float(body.x), float(body.y), float(body.heading)),
                "body": body,
                # взгляд этого мига наружу: куда смотрел (рад), сведение и сам взгляд — им пробы спрашивают дальность
                "look": {"act": act, "verge": feat["verge"], "sight": sight}}

    def recognise_moment(self, m: dict) -> dict:
        """Медленный путь мига — узнавание и память по снимку мига (`look_moment`), а не по живым органам, под
        замком ядра: что это (`_read_dug` — ядро вещей, каким оно было до рытья), вещь — узлом общего ядра, где я
        (`_place_moment` — по раскладке и позе того мига; поправку позы место кладёт телу, вносит её хозяин), эпизод
        место ⊗ вещь. Медленный, потому что узнавание дорожает с памятью, а глаз ждать не должен."""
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
