"""Зрение — орган одного дома (`rt.vision`): кадр раскладывается один раз, стоячее поле шагает ходом мира, быстрый путь
смотрит (`look_moment`), медленный узнаёт (`recognise_moment`). Дому остаётся дверь пикселей (`feed_video_frame`),
поток мигов и тело; этажи вещи и места, взгляд, эпизоды — соседние органы (`process/`).

Что орган держит: разложение текущего кадра (по тождеству объекта), стоячее поле, прожитое последнего шага мира
(`world`), событие мира и памятность кадра (`event` · `memorable`), истории неожиданности и заряда (`Lived`).
"""
from __future__ import annotations

import numpy as np

#: ближняя точка закона двух точек, м пути: земля ближе неё держит ПОЛОСУ (~1 с хода; Salvucci & Gray 2004 — 10 м)
_NEAR_M = 10.0

#: окно прожитого глаза, секунд мира: норма неожиданности шага мира (событие мира) и норма заряда момента — одно окно,
#: живьём и на записи одно
EVENT_WINDOW_S = 6.0


class Vision:
    """От света до снимка мига и его узнавания. Состояния между кадрами — стоячее поле и прожитое шага."""

    def __init__(self, rt):
        self.rt = rt
        self._memo = None                # разложение кадра ⊕ прямой взгляд — по тождеству кадра (`eye_frame`)
        self._fine = None                # (разложение кадра, прямой взгляд ТОНКОГО пути) — по тождеству разложения (`look_fine`)
        self._near_mask = None           # какие числа взгляда «порознь» принадлежат ближней земле (`_near`)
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
        self._way: list = []             # (путь, интеграл каналов, что взгляд говорил порознь) — виды пути за прожитое время до касания
        self._aside = np.random.default_rng(0)   # куда тонкий глаз взглянет в сторону (`_expect_bend`: уроки из повёрнутой головы)
        self._path = 0.0                 # пройденный путь тела, м — счёт видов пути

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
        """Прямой взгляд ТОНКОГО пути глаза (E₂ = 2.5°) по тому же разложению кадра — раз на кадр, по требованию: форма и
        поверхности, без пары (биение читает грубый путь — поле и набегание)."""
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
        # копия намерения руля — глазу: полоса тела гнётся по дуге, которой руль намерен идти (1/разнос)
        bend = float(rt.wheel.kappa_src) * float(body.baseline) if body is not None else 0.0
        # наклон головы за шаг вращает содержимое поля вокруг её оси (приор — проприоцепция шеи, как у поворота): без него
        #   наклон виду был остатком, и стоящее тело читало ход (09-23 живьём: 0.3…1.1 м/с на тормозе, пока шея пробовала
        #   наклон)
        roll = 0.0
        if tilt is not None:
            roll = 0.0 if self._tilt_prev is None else float(tilt) - self._tilt_prev
            self._tilt_prev = float(tilt)
        w = self.field().step(pre, turn=turn, reach=reach, lane=lane, dt=step_s, bend=bend,
                              neck=0.0 if neck is None else float(neck), tilt=0.0 if tilt is None else float(tilt),
                              nod=0.0 if nod is None else float(nod), roll=roll)
        self.frame = fr
        # свободная дальность — наружу в метрах: разносы глаз переводит тело (`baseline`), как и ход
        free = float(w["free"])
        bl = float(body.baseline) if body is not None else 0.0
        self.world = {"shift": (float(w["shift"][0]), float(w["shift"][1])),
                      "surprise": float(w["surprise"]), "explained": float(w["explained"]),
                      "act_residual": w["act_residual"], "advance": w["advance"],
                      "free": (free * bl if body is not None and free == free else float("nan")),
                      # руки — кривизной в 1/м: разносы переводит тело, как дальность и ход
                      "pull": ((float(w["pull"][0]) / bl, float(w["pull"][1]) / bl) if bl > 0.0 else (0.0, 0.0)),
                      "flow": float("nan"),             # поток сцены, 1/с: ход глаза / обычная дальность видимого парой
                      "bend": None,                     # поворот на метр пути, который вид сулит телу впереди, 1/м
                      "bend_far": None,                 # самая крутая дуга на пути за время до касания — вид ногам, 1/м
                      "lane": None}                     # где тело на полосе: куда БЛИЖНИЙ путь уходит от оси ТЕЛА, 1/м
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
            self._expect_bend(fr, body, 0.0 if neck is None else float(neck))
            around = float(w["around"]) * bl
            if body.v == body.v and around == around and around > 0.0:
                # поток сцены — того же рода, что набегание (ход / дальность), но по всему видимому, не по полосе: в
                #   узком месте он велик при том же ходе — второе чувство ног (`Wheel._feet`)
                self.world["flow"] = max(0.0, float(body.v)) / around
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

    def _near(self, apart, law):
        """Ближняя земля взгляда — те числа «порознь», чьи клетки смотрят на землю ближе ближней точки (`_NEAR_M`); земля —
        из объявленной высоты глаза, округлённой до дециметра: набор клеток строится раз, а у ног одной связки высота разнится
        подвеской на миллиметры (09-21: связь, прожитая на другом наборе, молча отвечала «не прожита»). Глаза или высоты
        нет — None."""
        if apart is None or law is None or "eye_h" not in law:
            return None
        if self._near_mask is None:
            from adapters.eye import cell_dirs, parvo_eye
            e = parvo_eye()
            _ax, ay = cell_dirs(e._ang[0], e._alpha)
            h = round(float(law["eye_h"]), 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                dist = np.where(ay < 0.0, h / np.tan(-ay), np.inf)
            cell = (dist < _NEAR_M).ravel()
            self._near_mask = np.concatenate([np.repeat(cell, 3), np.repeat(cell, (apart.size - 3 * cell.size) // cell.size)])
        return apart[self._near_mask] if self._near_mask.size == apart.size else None

    def _expect_bend(self, fr, body, neck: float) -> None:
        """Вид говорит мышце рук, чего ждать: `world["bend"]` — поворот на метр пути, который тело почувствует на пути до
        точки, куда оно смотрит на ходу (`Gaze.way`). Учит его сам пройденный путь: вид, снятый за прожитое время до
        касания отсюда, связывается с поворотом каналов на метр пути, прочувствованным С ТЕХ ПОР (`Muscle.teach`; доля —
        время шага в прожитых временах до касания); удар не учит. Ни поз, ни метров мира — свой путь и свои каналы.
        ДВА ГОРИЗОНТА. Поворот сулится на горизонте РУК (`Cerebellum.hands_horizon` — несколько метров: та кривизна, которую
        тело почувствует, когда довернутое сейчас колесо подействует), а не на времени до касания — горизонте ног: средний
        поворот за 27 м, приложенный как дуга сейчас, заворачивал тело в угол за 27 м до входа (живьём 09-20/21: к входу тело
        сползало на метр внутрь от линии учителя, уходило с прожитой позы, и память гасла — 0.015 из 0.027). Поправка курса —
        наоборот, на ДЛИННОМ охвате (`2·угол/охват`): гасить ошибку курса быстрее, чем позволяет задержка всей цепи, значит
        раскачать её (⊗ 09-20: оба на 3 м — цель взгляда в сторону ±0.14 1/м, тело встало).
        Вид снят в системе ГОЛОВЫ — и посул говорит, куда путь уходит от оси головы: поворот тела с тех пор минус то, насколько
        голова тогда уже была повёрнута к пути (`2·шея/охват` в единице кривизны).
        УРОКИ НА ВЗГЛЯДАХ В СТОРОНУ: посул — память «вид → поворот с тех пор», и на пути учителя она видит один ряд видов —
        в изгибе это шаблон, падающий в обе стороны (мерено 09-20: недорулил на 6° → посул гаснет → тело выносит). Каждый
        кадр тонкий глаз ещё и взглядывает в сторону в пределах прожитого привычного диапазона глаза (`Cerebellum.eye_range`):
        взгляд, отведённый на n, есть вид тела с ошибкой курса n, и тот же пройденный путь учит его целью `поворот −
        2·(шея + n)/путь` (на сырье: из позы −8° в изгибе дуга +0.016 вместо +0.004 при нужной 0.024, прямые не портит)."""
        cb = self.rt._cerebellum
        if cb is None or not (body.v == body.v):
            return
        ctx = self.look_fine(fr).apart
        if ctx is None:
            return
        self.world["bend"] = cb.hands.promise.expect(ctx)
        # НОГИ читают ТОТ ЖЕ вид на СВОЁМ горизонте — времени до касания: какая самая крутая дуга ждёт тело на пути, который
        #   оно пройдёт за это время (боковой бросок `дуга·v²` против прожитого — `Wheel._feet`). Без этого ноги узнавали об
        #   изгибе от рук на самом входе, жали до прожитых пределов и входили на 10…12 м/с при 8.2 у учителя (09-21)
        self.world["bend_far"] = cb.feet.promise.expect(ctx)
        # ПОЛОСА — ближняя точка закона двух точек (Land & Horwood 1995; Salvucci & Gray 2004): погоня за одной дальней точкой
        #   ОБЯЗАНА дрейфовать, положение держит ближний путь. Читает его ближняя земля того же взгляда: наученная одними
        #   поворотами взгляда, она читает и настоящий боковой шаг (мерено 09-22 на учителе со сносом ±1 м: частная r −0.82,
        #   −0.0046 на метр, ноль на оси; дальняя земля и всё выше горизонта отвечают сносу обратным знаком)
        law = self.rt._video_stream._depth_law
        ground = self._near(ctx, law)
        self.world["lane"] = cb.lane.expect(ground) if ground is not None else None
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
        self._path += float(body.moved)
        self._way.append((self._path, float(body.yaw_sum), ctx, float(neck), aside))
        # охват — тот же, что у пути (`Gaze.way`): ход не ниже своего малого. ⊗ Охват по ходу глаза без пола (до 09-23): у
        #   стоящего и ползущего тела цель урока `2·шея/охват` росла без меры (живьём носом к стене — ход глаза 0.1…1.9 м/с от
        #   дрожи, посул ±16 1/м, руль бил в упор то влево, то вправо), а путь брал тот же угол шеи с полом — урок и путь мерили
        #   разными охватами
        own = cb.own_pace()
        reach = max(float(body.v), own if own is not None else 0.0) / float(lim)
        if not reach > 0.0:
            return                                         # ход обнулён неожиданностью шага мира (удар о стену): охвата нет — урока нет
        hor = max(float(body.v), own if own is not None else 0.0) * cb.hands_horizon(self.rt.wheel._dt)   # ход — не ниже своего малого
        far = max(hor, max(float(body.v), own if own is not None else 0.0) / float(lim))                  # охват ног — время до касания
        while len(self._way) > 1 and self._path - self._way[1][0] >= far:
            self._way.pop(0)                               # самый старый вид — тот, что снят ровно за охват ног отсюда
        share = float(body.moved) / reach
        # урок ПОЛОСЕ — только пока тело везёт УЧИТЕЛЬ: на его линии тело на оси полосы, что бы ни делала голова, — прямой
        #   взгляд учится НУЛЁМ, отведённый на n — `−2n/охват` (поворот самого взгляда: им ближняя земля и учится сдвигу, а
        #   настоящий боковой шаг читает как его часть). Ближняя земля — читатель ПОЛОЖЕНИЯ: поворота головы она почти не
        #   видит (мерено 09-22 на настоящем сносе: ~0.2 идеала). ⊗ Цель `−2·шея/охват` с приведением шеей в дуге рук (09-22):
        #   шея входила в дугу неснятой — голова качалась втрое, смена полосы в 4 ногах из 5 против 0 из 5 без полосы. На
        #   своей езде уставку не пишет никто, иначе она уплыла бы за телом
        if ground is not None and "driven" in law and law["driven"]:
            cb.lane.teach(ground, 0.0, share, cb._t)
            na = self._near(aside[0], law) if aside is not None and aside[0] is not None else None
            if na is not None:
                cb.lane.teach(na, -2.0 * aside[1] / reach, share, cb._t)
        # урок РУКАМ: вид, снятый за горизонт рук отсюда, — поворотом, прочувствованным с тех пор
        near = max((k for k in range(len(self._way)) if self._path - self._way[k][0] >= hor), default=None)
        if near is not None:
            p0, y0, c0, n0, a0 = self._way[near]
            turn, gone = float(body.yaw_sum) - y0, self._path - p0
            cb.hands.promise.teach(c0, turn / gone - 2.0 * n0 / reach, share, cb._t)
            if a0 is not None and a0[0] is not None:
                cb.hands.promise.teach(a0[0], turn / gone - 2.0 * (n0 + a0[1]) / reach, share, cb._t)
        # урок НОГАМ: вид, снятый за охват ног отсюда, — самой крутой дугой, прочувствованной на этом пути (дуги — на
        #   горизонте рук, без знака: ногам важен боковой бросок); взгляду в сторону — та же цель: ошибка курса дороги
        #   впереди не меняет
        p0, _y0, c0, _n0, a0 = self._way[0]
        if self._path - p0 >= far:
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
