"""Зрение — орган одного дома (`rt.vision`): кадр раскладывается один раз, ОДИН ВЗГЛЯД НА МИГ (`look`: сетчатка там, куда
смотрит глаз, оба класса клеток одним чтением), стоячее поле шагает ходом мира этим взглядом, миг смотрит (`look_moment`) и
узнаётся (`recognise_moment`). Дому остаётся дверь пикселей (`feed_video_frame`), поток мигов и тело; этажи вещи и места,
взгляд, эпизоды — соседние органы (`process/`).

Что орган держит: разложение текущего кадра (по тождеству объекта), взгляд мига, стоячее поле, прожитое последнего шага мира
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
        self._memo = None                # разложение кадра — по тождеству кадра (`eye_frame`)
        self._look = None                # (разложение, взгляд мига) — прошлый даёт сведение следующему (`look`)
        self._inner = None               # стоячее поле (`adapters/inner_eye`), рождается первым кадром
        from process.saccade import Marks
        from process.senses import View
        self.marks = Marks()             # метки осмотра — память актов взгляда (`process.saccade.Marks`)
        self.view = View()               # вид за миг — ногам (`process.senses.View`)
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
        self._way: list = []             # (путь, ∫нагрузки, вид, ∫ситуации) — виды пути за охват ног
        self._path = 0.0                 # пройденный путь тела, м — счёт видов пути
        self._load = 0.0                 # ∫ боковой нагрузки, прочувствованной по пути (отолиты, м/с²) — урок ног
        self._sit = 0.0                  # путь, где руки были заняты ситуацией (`Wheel._situational`) — там посул не учится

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
        нигде (спидометра и компаса у тела нет). `neck` · `tilt` · `nod` — где голова стоит на теле: куда идёт тело в системе
        головы (фокус расширения). Наружу — прожитое кадра: shift · surprise · explained · act_residual · advance · free (м,
        nan без тела) · suppressed."""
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
        # свой ход вперёд за шаг — состояние тела (отолиты ⊕ прожитый ход, `Body.v`) в разносах глаз: его поток — приор поля
        ahead = (float(body.v) * step_s / float(body.baseline)
                 if body is not None and body.v == body.v and float(body.baseline) > 0.0 else None)
        w = self.field().step(sight, turn=turn, reach=reach, dt=step_s, roll=roll, eye=eye, saccade=saccade, forward=forward,
                              ahead=ahead)
        fld = self.field()
        self.marks.carry(fld.shift_at, fld.unexplained_at, step_s)   # метки осмотра едут с миром этого шага и тают его остатком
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
                      "load_far": None,                 # сильнейшая боковая нагрузка на пути за время до касания — вид ногам, м/с²
                      "suppressed": bool(w["suppressed"])}   # магно молчало (саккада): хода мира этот шаг не читали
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
                self._ground_step(sight, body, took, step_s, lane, neck, tilt, nod)
            self._expect_load(sight, body, step_s)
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

    def _ground_step(self, sight, body, took, step_s: float, lane: float, neck, tilt, nod) -> None:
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
        seen = fld.seen_stands(sight, lane, *head)
        if seen is not None:
            ground.see_stands(*seen)
        lines = fld.seen_lines(sight.fine, lane, *head)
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

    def _expect_load(self, sight, body, step_s: float) -> None:
        """Вид говорит НОГАМ, какой нагрузки ждать: `world["load_far"]` — сильнейшая боковая нагрузка, которую тело почувствует на
        пути, пройденном за прожитое время до касания (правило гонщика: оттормозился ДО угла; против прожитого предела —
        `Wheel._senses`). Без этого ноги узнавали об изгибе от рук на самом входе, жали до прожитых пределов и входили на
        10…12 м/с при 8.2 у учителя (09-21). УЧИТ МИР: вид, снятый за охват ног отсюда, — сильнейшей нагрузкой, прочувствованной
        отолитами на этом пути (средней за горизонт рук), если весь этот путь вела дорога (путь, где руки были заняты
        ситуацией, — отворот, пячение, — не учит; удар не учит). ВИД ДЕРЖИТ ПОЛЕ — за миг, как положение в земле поля
        (`senses.View`, на карте головы: стороны — тела, куда бы ни смотрел глаз): ноги читают удержанное. Урок — не больше всей поправки (⊗ доля пути в охвате без меры: норма
        набегания 4.7·10⁹ дала доле 2·10⁸, и связь ушла в бесконечность и `nan`, prereg12). ⊗ Уроки на взглядах в сторону
        (тонкий глаз каждый кадр ещё и взглядывал вбок в пределах привычного диапазона, та же цель; до 09-25): без них посул
        нагрузки впереди на записи кольца r +0.739 против +0.687 с ними — вид держит само поле, отдельного взгляда ему не нужно.
        ⊗ Дуга целью и бросок `дуга·v²` у ног (до 09-25) — формула квадрата, которой тело не знает (Игорь 09-25): нагрузку оно
        чувствует; ⊗ самая крутая прочувствованная дуга целью (до 09-24): объезды и перекрут хоста учили ноги тормозить там,
        где тело само вильнуло; ⊗ ПОСУЛ РУК (до 09-24 ночи) — память видов, учимая шумом центровки, увела тело с дороги: руки
        ведёт то, что видно сейчас (`Wheel._act`), посул у ног — помощь, не руль (Игорь 09-18)."""
        cb = self.rt._cerebellum
        if cb is None or not (body.v == body.v):
            return
        ctx = self.view.hold(sight.fine, step_s, self.rt.MOMENT_S)
        # НОГИ читают вид на СВОЁМ горизонте — времени до касания: какая нагрузка ждёт тело на пути, который оно пройдёт за
        #   это время
        self.world["load_far"] = cb.feet.promise.expect(ctx)
        lim = cb.loom_limit()
        if self.rt._crashed_now or not lim or not body.moved > 0.0:
            return
        wh, moved = self.rt.wheel, float(body.moved)
        self._path += moved
        # НАГРУЗКА по пути — интегралом (отолиты: что тело прочувствовало) ⊕ путь, где руки были заняты ситуацией
        law = self.rt._video_stream._depth_law
        self._load += (abs(float(law["g_lat"])) if law is not None and "g_lat" in law else 0.0) * moved
        self._sit += moved if wh._situational else 0.0
        self._way.append((self._path, self._load, ctx, self._sit))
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
        #   дорога
        p0, _r0, c0, s0 = self._way[0]
        if self._path - p0 >= far and self._sit == s0:
            strongest, b = 0.0, 0
            for a in range(len(self._way)):
                while b < len(self._way) - 1 and self._way[b][0] - self._way[a][0] < hor:
                    b += 1
                run = self._way[b][0] - self._way[a][0]
                if run >= hor:
                    strongest = max(strongest, abs(self._way[b][1] - self._way[a][1]) / run)
            cb.feet.promise.teach(c0, strongest, share, cb._t)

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
