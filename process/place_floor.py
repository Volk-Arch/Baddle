"""Этаж места: ямы из раскладок периферии, файл места — путь в одометрии тела (`docs/eye.md` §8).

Орган держит своё — ямы и их файлы — и спрашивает у соседей разложение кадра (`Vision.eye_frame`); путь тела — в высотах
глаза (поток земли, `Body.flow`), вид роется раз на высоту глаза пути. Узнаёт и держит переход ВИДОМ; одометрию тела правит,
но ею не судит.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from adapters.eye import TWO_PI, cell_dirs, default_eye

# Проекция гиппокампа, общая для обеих половин эпизода. Сколько структуры ~900-мерной раскладки она сохранит, решает
# розыгрыш случайной матрицы, и ширина этого не лечит; сид не подбирался — число любой пробы есть один розыгрыш.
_SCENE_UNITS = 256
_SCENE_SEED = 42
#: окно нормы шага места — в ВИДАХ: вид места роется на каждую высоту глаза пути, так что виды и есть путь тела
#: (120 видов ≈ 120 высот глаза); секунды тут ни при чём — стоя место видов не добавляет
_PLACE_STEP_VIEWS = 120.0



# ── КАРТА ГОЛОВЫ — что этот взгляд говорит о направлениях головы ─────────────────────────────────
def _look_cell(x, y) -> tuple:
    """Крупная клетка сетчатки вокруг её центра, покрывающая направление (x, y), рад от центра: кольцо — по краям колец, спица —
    ближайшая → (плоский номер, внутри ли поля)."""
    eye = default_eye()
    n_r, n_s = eye.rings, eye.spokes
    e = np.hypot(x, y)
    a = np.remainder(np.arctan2(y, x), TWO_PI)
    r = np.searchsorted(np.asarray(eye._ang[1], dtype=float), e, side="right") - 1
    ok = (r >= 0) & (r < n_r)
    sp = np.remainder(np.floor(a / (TWO_PI / n_s) + 0.5).astype(np.int64), n_s)
    return np.clip(r, 0, n_r - 1) * n_s + sp, ok


def head_view(sight, amp, col) -> SimpleNamespace:
    """КАРТА ГОЛОВЫ — что поле говорит о направлениях ГОЛОВЫ: крупные клетки сетки головы (та же сетчатка с фовеей на оси
    головы) берут громкость мод (`amp` — (R, S, O) клеток взгляда: громкость мод стоячего поля) и цвет (`col` — (R, S): цвет
    поверхности поля, увиденный фовеей и перенесённый) у клетки взгляда, что покрывает их направление. Сцену узнают за одну фиксацию по грубой периферии (Larson & Loschky 2009; PPA — в поясе периферии, где
    поля широки), и куда бы ни смотрел глаз, место одно: раскладка места и ожидание места живут на карте головы. У взгляда по
    оси головы карта и взгляд — одно. → (громкость (R, S, O), цвет (R, S), клетка головы у каждой клетки взгляда (R, S; −1 —
    вне поля) — обратный путь)."""
    eye = default_eye()
    ecc, alpha = np.asarray(eye.ecc_of(), dtype=float), np.asarray(eye._alpha, dtype=float)
    g = (float(sight.gaze[0]), float(sight.gaze[1]))
    hx, hy = cell_dirs(ecc, alpha)                                  # центры клеток головы
    idx, ok = _look_cell(hx - g[0], hy - g[1])                      # клетка взгляда, покрывающая направление
    a = np.asarray(amp)
    amp = np.where(ok[..., None], a.reshape(-1, a.shape[2])[idx], 0.0)
    hue = np.where(ok, np.asarray(col).reshape(-1)[idx], 0.0)
    back, bok = _look_cell(*cell_dirs(ecc, alpha, g))               # клетки взгляда в системе головы
    return SimpleNamespace(amp=amp, hue=hue, back=np.where(bok, back, -1))


class PlaceFloor:
    """«Где я» одного дома: ямы мест, их файлы в одометрии тела и узлы места в общем ядре."""

    def __init__(self, rt):
        self.rt = rt
        self._places = None                # этаж места
        self._places_proj = None
        self._place_cur = None
        self._place_prev = None
        self._place_dug_since = 0.0        # путь тела от последнего вырытого вида места
        self._place_at = None              # на каком прежнем виде тело сейчас — положение на маршруте (читает узнавание места)
        self._at_path = 0.0                # …и сколько пути пройдено от него: положение на маршруте держится ПУТЁМ
        self._at_head = None               # …и курс тела на нём: поворот перехода кончается своим доворотом, не одометрией
        self._felt_head = None             # курс тела у прошлого вырытого вида (любого места); None — отрезок не прожит
        self._felt_path = 0.0              # путь тела от прошлого вырытого вида — через границы мест

    def _scene_layout(self, hv) -> "np.ndarray":
        """Раскладка места — С ПОЛЯ, на КАРТЕ ГОЛОВЫ (`head_view`): периферия (внешняя треть колец — громкость мод
        стоячего поля) ⊕ цвет поверхности поля тех же клеток (цвет, увиденный фовеей и перенесённый, — достроенный памятью, а
        не цвет периферии), каждая половина единичной: куда бы ни смотрел глаз, место одно (сцену узнают за одну фиксацию по
        грубой периферии — Larson & Loschky 2009). Без цвета места квартала не различаются (10-01, `vision_memory_probe`
        `carla_live2048`: попаданий после сна 11%; с цветом поля — 55%, чужих 0). Равномерная сетка точнее, но у её клеток нет
        эксцентриситета, а значит и масштаба — это второй глаз (`planning/rejected.md`)."""
        import numpy as _np
        from adapters.eye import RINGS

        def _u(v):
            n = float(_np.linalg.norm(v))
            return v / n if n > 1e-9 else v
        return _np.concatenate([_u(hv.amp[2 * RINGS // 3:].ravel()), _u(_np.concatenate([hv.hue.real.ravel(), hv.hue.imag.ravel()]))])

    @staticmethod
    def layout_width() -> int:
        """Ширина раскладки места — внешняя треть колец карты головы × спицы × ориентации ⊕ цвет всех её клеток."""
        from adapters.eye import ORIENTS, RINGS, SPOKES
        return (RINGS - 2 * RINGS // 3) * SPOKES * ORIENTS + 2 * RINGS * SPOKES

    def _places_core(self):
        """Ядро мест — второй экземпляр органа ям вещи (`ThingField`), рождается лениво; вид — раскладка (`_scene_layout`).
        «То же место» решают непрерывность (пока шаг мира объясняет кадр, место длится) и чтение раскладки среди всех
        живых ям (норма одного шага отказывает, не сходство); файл — путь тела при видах ямы в его одометрии — правит
        одометрию узнанным видом. Руля место не ведёт (Игорь 09-28: «места конечно нужны, но не для руления»).
        Экземпляра два, потому что семьи признаков разные (`docs/eye.md` §13); «что за чем» — ребро общего ядра."""
        pf = self._places
        if pf is None:
            from adapters.thing_field import ThingField
            pf = self._places = ThingField(band=0.0, span=_PLACE_STEP_VIEWS)
            self._place_cur = None             # яма, в которой тело сейчас
            self._place_known = False          # на последнем событии узнана известная яма
            self._place_pos = None             # положение тела на прошлом кадре
            self._place_lost = True            # тело не знает, где оно (рождение · разрыв мира · пробуждение): читать сперва план
            self._frame_foreign = False        # позы мест — в одометрии прошлой жизни (проснулось): куда место, тело не знает
            self._place_tent = None            # яма, рождённая новой на этом входе: пока место длится, она спрашивает знакомых
            self._place_n0 = 0                 # сколько видов было во вместилище, когда тело вошло в нынешнее место
            self._place_from = None            # место, из которого тело вошло в нынешнее, — начало ребра при слиянии
            self._place_prev = None            # место, кончившееся последним событием — начало ребра
        return pf

    def _route_wells(self, pf) -> list:
        """Ямы, которых ждёт маршрут: вида, на котором тело стоит на прошлом проходе, и следующего за ним."""
        if self._place_at is None:
            return []
        n = min(int(self._place_n0), int(pf.n))
        return sorted({int(pf.well[j]) for j in (int(self._place_at), int(self._place_at) + 1) if 0 <= j < n})

    def plan_wells(self) -> set:
        """Ямы мест, которые мысль держит впереди (`Runtime._plan`, узлы «место:p»); читают руль и чтение места после
        разрыва мира."""
        return {int(str(k)[len("место:p"):]) for k in self.rt._plan
                if str(k).startswith("место:p") and str(k)[len("место:p"):].isdigit()}

    def _place_proj(self):
        """Проектор гиппокампа (`_SCENE_UNITS`) — одна проекция на обе половины эпизода, место и вещь."""
        pr = self._places_proj
        if pr is None:
            from core.primitives import Projector
            pr = self._places_proj = Projector(_SCENE_UNITS, _SCENE_SEED)
        return pr

    @staticmethod
    def _place_index(view) -> "int | None":
        v = str(view or "")
        return int(v[1:]) if v.startswith("p") and v[1:].isdigit() else None

    def _place_phases(self, view) -> "np.ndarray | None":
        """Фазы места для эпизодов — проекция средней раскладки ямы."""
        import numpy as _np
        w = self._place_index(view)
        look = self._places_core().portrait(w) if w is not None else None    # декоррелирован — как у вещи
        if look is None:
            return None
        return _np.asarray(self._place_proj().project(look), dtype=float) % (2 * _np.pi)

    def _place_moment(self, f, body, event: bool, cut_since: bool) -> dict:
        """«Где я» по раскладке `f` одного мига. `event` — этот миг есть событие мира; `cut_since` — мир рвался (неожиданность
        ≥ 1). `body` — тело либо поза мига (`process.body.Pose`): место правит её, в живое тело
        поправку вносит хозяин (`Body.take_fix`); второй системы координат нет.
        Событие кончает место, и ряд необъяснённых кадров — одна граница. Затем чтение раскладки среди всех живых ям
        (кроме кончившегося места) может отказать, и тогда, пройдя высоту глаза, тело роет новую яму.
        Узнанный вид правит положение и курс тела своей позой. Переход после события длится, пока раскладка ещё
        читается кончившимся местом; узнаёт только орган с прожитой нормой шага.
        → {view}."""
        import numpy as _np
        pf = self._places_core()
        if f.size == 0 or not _np.any(f):
            return {"view": None}
        p = None
        step = 0.0
        if body is not None:
            p = _np.array([float(body.x), float(body.y)])
            if self._place_pos is not None:
                step = float(_np.hypot(*(p - self._place_pos)))
            self._place_pos = p
            self._place_dug_since += step
            self._felt_path += step
            self._at_path += step
            # положение на маршруте держится путём: пройден отрезок к следующему виду прошлого прохода — тело на нём.
            # Отрезок ПЕРЕХОДА (длиннее обычного шага видов) несёт поворот перекрёстка, и кончает его свой доворот по
            # каналам: в крутом повороте глаз недочитывает путь (живьём 3.6 м/с при истинных 6.5), тело считало себя в
            # начале отрезка и доворачивало лишнее — 117° при 87° учителя
            while (self._place_at is not None and self._place_at + 1 < min(int(self._place_n0), int(pf.n))):
                k, ell = float(pf.pose[self._place_at + 1, 3]), float(pf.pose[self._place_at + 1, 4])
                ell = ell if ell == ell else 1.0
                turn = k * ell
                if ell > 2.0 and turn == turn and self._at_head is not None:
                    done = abs((float(body.heading) - self._at_head + _np.pi) % (2 * _np.pi) - _np.pi) >= abs(turn)
                else:
                    done = self._at_path >= ell
                if not done:
                    break
                self._place_at, self._at_path = self._place_at + 1, max(0.0, self._at_path - ell)
                self._at_head = float(body.heading)
        cur = self._place_cur
        if event:
            # граница: место кончилось, тело в переходе — до первого объяснённого кадра ничего не роется. Границу
            # ставит событие мира, не сходство раскладок: раскладка меняется медленно, и места сцепились бы.
            if cur is not None:
                self._place_prev = cur
            self._place_cur, self._place_known = None, False
            self._place_tent = None
            cur = None
            self._place_dug_since = 0.0                      # переход: путь до рождения нового места считается от границы
            # память руля переход ПЕРЕЖИВАЕТ: поворот на перекрёстке и есть переход — тело держит отрезок маршрута, на
            #   котором оно есть, пока не узнан вид за поворотом, и отрезок к первому виду нового места несёт поворот целиком
            if cut_since:
                self._place_lost = True                      # разрыв мира: ни где я, ни куда смотрю
                self._place_at, self._felt_head = None, None
            if event:
                return {"view": None}
            # событие было на пропущенном миге, а этот объяснён — он и есть первый кадр следующего места
        prev = self._place_prev
        # узнаёт только орган с прожитой нормой шага: без неё чтение не отказывает (вид садится к ближайшему), и «узнал»
        #   значило бы «ближайшая яма» (мерено 09-17 живьём: на 25-м метре жизни, стоя у светофора, тело «узнало» яму
        #   спавна и встало в её позу)
        reads = bool(pf.steps.lived) and bool(pf.where.shape[0])
        if cur is None and prev is not None and reads and pf.read([f], among=[int(prev)])[0] is not None:
            # переход длится, пока раскладка ещё читается кончившимся местом: чтение здесь узнало бы соседа, рытьё родило
            # бы яму на чужом пути. Следующее место начинается там, где вид перестал быть прежним; оттуда и считается
            # высота глаза. Судит вид, не одометрия.
            self._place_dug_since = 0.0
            return {"view": None}
        known = False
        same = cur
        if cur is None:
            same, hit = None, None
            if reads:
                # был ли я здесь: чтение раскладки среди ВСЕХ живых ям — отказывает только норма одного шага. Окна по
                # одометрии нет: место узнаётся видом, и узнанный вид правит одометрию, не она его (`planning/rejected.md`).
                # Кончившееся место не кандидат: оно побеждало бы свежестью видов.
                cands = [w for w in pf.alive() if w != prev]
                # первым читается место, которого ждёт маршрут (яма вида впереди положения на прошлом проходе): улицы
                # похожи, и среди всех ям вид садился к двойнику с чужой улицы — память руля играла её прямую, и тело
                # проезжало свой поворот (живьём 09-19)
                ahead = [w for w in self._route_wells(pf) if w in cands]
                if ahead:
                    same, _share, _ev, hit = pf.read([f], among=ahead)
                # потерявшееся тело первыми читает места, что мысль держит впереди (ожидание, где оно окажется);
                # отказ — тогда среди всех
                planned = [w for w in cands if w in self.plan_wells()] if self._place_lost else []
                if same is None and planned:
                    same, _share, _ev, hit = pf.read([f], among=planned)
                if same is None and cands:
                    same, _share, _ev, hit = pf.read([f], among=cands)
            known = same is not None
            if known:
                # узнанный вид помнит, откуда увиден: положение и курс тела — его поза, целиком (клетки направления головы
                # садятся по знакомому виду); вид, вырытый без тела, позы не несёт
                q = _np.asarray(pf.pose[int(hit)][:3], dtype=float)
                if body is not None and _np.isfinite(q).all():
                    body.x, body.y, body.heading = float(q[0]), float(q[1]), float(q[2]) % (2 * _np.pi)
                    p = q[:2].copy()
                    self._place_pos = p
                    self._frame_foreign = False      # узнанное место поставило тело в позу карты
                self._place_lost = False
                self._place_at, self._at_path = int(hit), 0.0            # «я на этом прежнем виде»
                self._at_head = None if body is None else float(body.heading)
                self._felt_head, self._felt_path = None, 0.0             # позу переставили — отрезок не прожит
        if cur is None and same is None and body is not None and self._place_dug_since < 1.0:
            # место рождается вторым видом: новая яма роется, лишь когда без узнавания пройдена высота глаза пути —
            # путь из одной точки не место (ямы-сироты в один вид сбивали бы узнавание и окно)
            return {"view": None}
        if cur is not None and reads and body is not None and self._place_dug_since >= 1.0:
            # ГДЕ Я, решает вид — на каждом виде, который место роет: спрашивается вместилище, каким оно было, когда тело
            # вошло сюда (`upto`: виды этого захода не голосуют — свежее побеждало бы всегда). Никто или нынешнее место —
            # оно длится. Другая знакомая яма: место, рождённое новым на этом входе, ею и было (яма роется медленно —
            # Игорь 09-17: «похоже, но не совсем — не углубляет яму, а расширяет»; старт пришёлся на кромку, где прошлый
            # круг не рыл): его виды расширяют её, вмятина уходит из карты; а знакомое место кончилось там, где начались
            # виды соседа, — тело перешло, ребро прежнее → новое. Границы кругов повторяются по видам, а не по тому, где
            # на этот раз случилось событие (мерено: длящееся место рыло себя поверх соседа — 86 м чужого перегона).
            k, _share, _ev, h = pf.read([f], upto=self._place_n0)
            # память маршрута: узнанный прежний вид — «я здесь»; не узнан — положение ведёт пройденный путь
            if k is not None:
                ahead = self._route_wells(pf)
                if (not ahead or int(k) in ahead
                        or pf.read([f], among=ahead, upto=self._place_n0)[0] is None):
                    self._place_at, self._at_path, self._at_head = int(h), 0.0, float(body.heading)
            if k is not None and int(k) != int(cur):
                if cur == self._place_tent:
                    pf.merge(int(cur), int(k))
                    bc = self.rt.substrate.belief_core
                    if bc is not None:
                        bc.forget({f"место:p{int(cur)}"})
                    origin = self._place_from
                else:
                    origin = int(cur)
                q = _np.asarray(pf.pose[int(h)][:3], dtype=float)
                if _np.isfinite(q).all():
                    body.x, body.y, body.heading = float(q[0]), float(q[1]), float(q[2]) % (2 * _np.pi)
                    p = q[:2].copy()
                    self._place_pos = p
                    self._frame_foreign = False
                self._place_publish(int(k), prev=origin, dug=True)
                self._place_cur = cur = same = int(k)
                self._place_from, self._place_n0 = origin, int(pf.n)
                self._felt_head, self._felt_path = None, 0.0  # поза переставлена — отрезок к этому виду не прожит
                known, self._place_tent, self._place_lost = True, None, False
        # вид помнит, что тело ЧУВСТВОВАЛО, идя к нему: поворот каналов на единицу своего пути за отрезок от прошлого
        # вырытого вида — ЛЮБОГО места: отрезок идёт и через переход (курс — интеграл каналов; позу переставили — отрезок
        # не прожит) ⊕ длина отрезка. Память руля при виде: «здесь дорога шла так» — без позы и без метров положения.
        felt = float("nan")
        if body is not None and self._felt_head is not None and self._felt_path > 0.0:
            dh = (float(body.heading) - self._felt_head + _np.pi) % (2 * _np.pi) - _np.pi
            felt = float(dh) / float(self._felt_path)
        pose = None if p is None else (float(p[0]), float(p[1]), float(body.heading), felt,
                                       self._felt_path if self._felt_path > 0.0 else float("nan"))
        # файл места — путь, не время: вид роется, когда тело прошло от прошлого вида высоту своего глаза; стоя вида
        # не добавляет (виды стоянок сжали бы норму шага, и чтение отказывало бы). Первый вид места роется всегда.
        dug = False
        if cur is not None and body is not None and self._place_dug_since < 1.0:
            w = cur
        else:
            w = pf.dig([f], float(pf.n), same=same, pose=pose)   # часы места — его же виды
            self._place_dug_since = 0.0
            self._felt_head, self._felt_path = (None if body is None else float(body.heading)), 0.0
            dug = True
        if cur is None:
            self._place_publish(w, prev=prev, dug=True)         # старт: узел места входит в окно
            self._place_tent, self._place_from = (None if known else w), prev
            self._place_n0 = int(pf.n) - 1                     # вместилище до первого вида этого захода
            self._place_prev = None
        else:
            self._place_publish(w, prev=cur, dug=dug)
        self._place_cur, self._place_known = w, known
        return {"view": f"p{w}"}

    def _place_publish(self, w: int, prev: "int | None", dug: bool) -> None:
        """Осевшее место — узлом общего ядра, как вещь (`publish_thing`): узел «место:p», портрет — средняя раскладка
        ямы проекцией ядра. На смене места — долговременное ребро прежнее → новое (`plant_edge(durable=…)`)."""
        import numpy as _np
        bc = self.rt.substrate.belief_core
        # вход в окно — на старте и на вырытом виде (портрет сменился); между ними тот же перцепт держит узел (`touch`)
        if not dug and prev == w and bc is not None and bc.touch(f"место:p{w}"):
            return
        # портрет декоррелирован (чем место отличается от всех виденных): раскладки мест делят дорогу и небо, и без
        # вычитания среднего ребро одного места читалось бы у всех
        pf = self._places_core()
        look = pf.portrait(w)
        if bc is None or look is None:
            return
        xt = _np.asarray(bc._project(look), dtype=float) % (2 * _np.pi)
        # окно от глаза не сворачивает чанков и заряда узлу места не даёт (его читает только ночь чанков)
        bc.accrete_window([(f"место:p{w}", xt)], chunk_min=0)
        if prev is not None and prev != w:
            lp = pf.portrait(prev)
            if lp is not None:
                xf = _np.asarray(bc._project(lp), dtype=float) % (2 * _np.pi)
                bc.plant_edge(xf, xt, durable=(f"место:p{prev}", f"место:p{w}"))

    def toward(self, w: int) -> "float | None":
        """ГДЕ МЕСТО ОТ МЕНЯ — перевод «от мира к себе» (ретроспленальная кора: Vann, Aggleton & Maguire 2009; гонщик смотрит в
        поворот раньше, чем тот виден): направление на вход в место `w` — первый вид ямы в файле, поза в одометрии тела, — от
        оси тела, рад (вправо — плюс). None — ямы нет, вид без позы, тело в этом месте или оно позади (туда глаз не посмотрит),
        или тело проснулось и ещё не узнало ни одного места: позы карты — в одометрии прошлой жизни, а одометрия нынешней
        начата с нуля (путь сводит с картой только узнанный ориентир — Etienne & Jeffery 2004)."""
        import numpy as _np
        pf, vs = self._places, self.rt._video_stream
        if pf is None or vs is None or w == self._place_cur or self._frame_foreign:
            return None
        views = _np.flatnonzero(_np.asarray(pf.well[:pf.n]) == int(w))
        if not views.size:
            return None
        q = _np.asarray(pf.pose[int(views[0])][:2], dtype=float)
        b = vs.body
        if not _np.isfinite(q).all() or not float(_np.hypot(q[0] - b.x, q[1] - b.y)) > 0.0:
            return None
        az = (float(_np.arctan2(q[1] - b.y, q[0] - b.x)) - float(b.heading) + _np.pi) % (2.0 * _np.pi) - _np.pi
        return az if abs(az) < 0.5 * _np.pi else None

    def where_am_i(self) -> dict:
        """«Где я» — the read side of the place map: {view, known, n_places[, ahead_confidence]}; {} while there is no
        place. `known` — the place was recognised on entry, not merely stored. A separate answer from «что вижу»
        (`docs/eye.md` §13)."""
        pf = self._places
        cur = self._place_cur
        if pf is None or cur is None:
            return {}
        v = f"p{cur}"
        out: dict = {"view": v, "known": bool(self._place_known), "n_places": pf.n_wells}
        a = self.rt.gaze.what_is_ahead()
        if a["view"]:
            out["ahead_confidence"] = a["confidence"]
        return out

    def sleep_places(self) -> dict:
        """Ночь для мест тем же законом (`ThingField.night` → `downscaled`): уходят ямы, не пережитые снова, и с ними
        рёбра «место → место», ведущие в них. → {"scene_views": {pruned, left}} — половина ответа `sleep_wave_organs`."""
        out: dict = {}
        pf = self._places
        if pf is not None:
            gone = pf.night()
            if gone:
                # durable edges into a well the night took lead nowhere — dropped with it
                bc = self.rt.substrate.belief_core
                dead = {f"место:p{w}" for w in gone}
                if bc is not None:
                    bc.forget(dead)
                if self._place_cur in gone:
                    self._place_cur = None
            out["scene_views"] = {"pruned": len(gone), "left": pf.n_wells}
        return out

    def _scene_map_to_dict(self) -> "dict | None":
        """Карта мест для связки: ямы с файлами, форма эпизода (она у `Episodes`, но без места половины эпизода нет);
        рёбра «место → место» едут с общим ядром. None, пока места не было."""
        pf = self._places
        if pf is None:
            return None
        es = self.rt.episodes._episode_shape
        return {"places": pf.to_dict(), "episode_shape": list(es) if es is not None else None}

    def _scene_map_from_dict(self, d: "dict | None") -> None:
        if not d or not d.get("places"):
            return
        from adapters.thing_field import ThingField
        self._places = ThingField.from_dict(d["places"])
        # просыпается нигде: места нет — первый кадр читает среди всех ям, место сна наравне с прочими (место сна
        # приором рыло бы в себя виды новой одометрии)
        self._place_cur, self._place_known, self._place_pos, self._place_prev = None, False, None, None
        self._place_lost, self._place_tent, self._place_from = True, None, None
        self._frame_foreign = True
        self._place_n0, self._place_at, self._at_path, self._at_head = 0, None, 0.0, None
        self._felt_head, self._felt_path = None, 0.0
        es = d.get("episode_shape")
        if es is not None:
            self.rt.episodes._episode_shape = tuple(es)
