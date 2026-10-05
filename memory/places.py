"""Этаж места: ямы из раскладок периферии, файл места — ПОРЯДОК его видов (`docs/eye.md` §8). Метров и позы у места нет
(Игорь 10-05: «у человека нет точности в метрах»): «где я» — сцена (раскладка садится в яму) и порядок (у какого вида прошлого
прохода тело узнало себя последним); тело место не переставляет — его путь остаётся его собственным.

Орган держит своё — ямы и их виды в порядке прожитого — и спрашивает у соседей разложение кадра (`Vision.eye_frame`); вид роется
раз на высоту глаза СВОЕГО ХОДА (`Body.walked`: сколько тело прошло, не где оно). Узнаёт и держит переход ВИДОМ.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.laws import NIGHT_FACTOR, NIGHT_FLOOR, OUT_OF_ORDINARY, TWO_PI, Lived, unit
from memory.wells import Belief
from vision.eye import cell_dirs, default_eye

#: окно нормы шага места — в ВИДАХ: вид места роется на каждую высоту глаза хода, так что виды и есть путь тела
#: (120 видов ≈ 120 высот глаза); секунды тут ни при чём — стоя место видов не добавляет
_PLACE_STEP_VIEWS = 120.0
#: норма одного шага: сколько шагов нужно прожить, прежде чем она своя
_STEP_MIN = 30


class PlaceField(Belief):
    """Ямы мест: виды-аттракторы `V` (n × D) и их ямы `well` (n,) — члены вместилища `memory.wells.Belief` (буфер, чтение
    оседанием); сверх них — прожитое ямы `lived` (сколько раз в неё рыли), норма одного шага `steps` (cos «вид → следующий вид
    той же ямы») и бегущие суммы видов (портрет). Порядок членов — порядок, в каком тело их прожило: им ведёт маршрут («за
    каким видом я»). Индекс ямы устойчив: ночь очищает виды, слот остаётся; ключ места в общем ядре — `место:p{индекс}`."""

    __slots__ = ("lived", "steps", "_sum_all", "_sum_w")

    def __init__(self, span: float):
        Belief.__init__(self, 0, dtype=np.float32)
        self.lived = np.zeros(0, dtype=float)
        self._sum_all = np.zeros(0)                       # сумма всех видов — портрет за O(D)
        self._sum_w = np.zeros((0, 0))                    # сумма видов по ямам
        self.steps = Lived(float(span), _STEP_MIN, OUT_OF_ORDINARY, robust=True, lower=True)

    @property
    def n(self) -> int:
        return self.n_members

    def _resum(self) -> None:
        """Бегущие суммы видов: всех и по ямам — пересчёт с нуля после ночи и загрузки."""
        V, well = self._rows()
        D = int(V.shape[1]) if V.ndim == 2 else 0
        self._sum_all = V.sum(axis=0, dtype=np.float64) if V.shape[0] else np.zeros(D)
        self._sum_w = np.zeros((int(self.lived.size), D))
        if V.shape[0]:
            np.add.at(self._sum_w, well, V.astype(np.float64))

    def dig(self, views, when: float, same: "int | None" = None) -> int:
        """Виды одного мига → одна яма: `same` либо новая. `when` — момент в единице органа (виды места): им стареет норма
        шага. Вид, легший в ту же яму, что и последний вид органа, отстоит от него на шаг — его cos к предшественнику и есть
        образец «то же место, шагом позже»."""
        vs = [unit(v) for v in (views or []) if v is not None and np.any(np.asarray(v))]
        if not vs:
            raise ValueError("вид места пуст")
        D = vs[0].size
        Vb, wb = self._rows()
        k = int(Vb.shape[0])
        if same is None or int(same) >= self.lived.size:
            same = int(self.lived.size)
            self.lived = np.append(self.lived, 0.0)
            self._sum_w = (np.vstack([self._sum_w, np.zeros((1, D))]) if self._sum_w.shape[1] == D
                           else np.zeros((self.lived.size, D)))
        last = Vb[k - 1] if k and int(wb[k - 1]) == int(same) else None
        for v in vs:
            if last is not None:
                self.steps.add(float(last @ v), float(when))
            last = v
        self.add(np.stack(vs), int(same))
        if self._sum_all.size != D or self._sum_w.shape != (self.lived.size, D):
            self._resum()
        else:
            add = np.stack(vs).sum(axis=0, dtype=np.float64)
            self._sum_all += add
            self._sum_w[int(same)] += add
        self.lived[int(same)] += 1.0
        return int(same)

    def merge(self, old: int, new: int) -> None:
        """Яма `old` оказалась ямой `new`: её виды расширяют ту (край бассейна, увиденный иначе), прожитое складывается, слот
        `old` пустеет. Третий исход чтения рядом с «попал» и «никто»: похоже, но не совсем — не вторая яма на том же, а та же
        яма шире."""
        old, new = int(old), int(new)
        self.relabel(old, new)
        self._sum_w[new] += self._sum_w[old]
        self._sum_w[old] = 0.0
        self.lived[new] += self.lived[old]
        self.lived[old] = 0.0

    def read(self, views, among=None, upto: "int | None" = None,
             bar: "float | None" = None) -> "tuple[int | None, float, np.ndarray, int | None]":
        """(яма, доля массы в ней, массы по ямам, аттрактор) — оседание вида к ближайшему члену (`Belief.read`); аттрактор —
        вид ямы-победителя, к которому вид осел: «у какого прежнего вида я». Никто (`None`) — лучший аттрактор победителя
        дальше нормы одного шага (`steps`); пока нормы нет, вид садится к ближайшему. `among` — ямы-кандидаты; `upto` — читать
        вместилище таким, каким оно было до рытья этого захода."""
        if bar is None:
            bar = self.steps.width()
        return Belief.read(self, views, among=among, upto=upto, bar=bar, m=int(self.lived.size))

    def mean(self, w: int) -> "np.ndarray | None":
        """Средний вид ямы как есть — им место целит глаз (ожидаемая раскладка)."""
        c = self.well_count(w)
        if self.n == 0 or c <= 0 or int(w) >= self._sum_w.shape[0]:
            return None
        return self._sum_w[int(w)] / c

    def portrait(self, w: int) -> "np.ndarray | None":
        """Портрет ямы для общего ядра — суперпозиция её видов, декоррелированная против всех прочих: раскладки мест делят
        дорогу и небо, и без вычитания среднего ребро одного места читалось бы у всех. Одна яма — портрет есть сама сумма."""
        w = int(w)
        c = self.well_count(w)
        if self.n == 0 or c <= 0 or w >= self._sum_w.shape[0]:
            return None
        own = self._sum_w[w] / c
        n_rest = float(self.n - c)
        if n_rest <= 0.0:
            return unit(own)
        return unit(own - (self._sum_all - self._sum_w[w]) / n_rest)

    def night(self, factor: float = NIGHT_FACTOR, floor: float = NIGHT_FLOOR) -> list:
        """Прожитое ослабевает (`house.laws.downscaled`); яма ниже пола уходит вместе со своими видами. Наружу — ушедшие."""
        if self.lived.size == 0:
            return []
        from house.laws import downscaled
        self.lived = downscaled(self.lived, factor, floor)
        gone = [int(w) for w in self.alive() if self.lived[w] < float(floor)]
        if gone:
            self.keep(~np.isin(self.well, gone))
            self.lived[gone] = 0.0
            self._resum()
        return gone

    def mass(self) -> float:
        """Сумма прожитого по ямам — доля этого поля в давлении сна."""
        return float(self.lived.sum()) if self.lived.size else 0.0

    def to_dict(self) -> dict:
        return {"span": float(self.steps.span), **self.members_to_dict(), "lived": self.lived.tolist(),
                "steps": self.steps.to_list()}

    @classmethod
    def from_dict(cls, d: dict) -> "PlaceField":
        t = cls(float(d["span"]))
        t.members_from_dict(d)
        t.lived = np.asarray(d["lived"], dtype=float)
        t.steps.restore(d["steps"])
        t._resum()
        return t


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
    """«Где я» одного дома: ямы мест, их виды в порядке прожитого и узлы места в общем ядре."""

    def __init__(self, rt):
        self.rt = rt
        self._places = None                # этаж места
        self._place_cur = None
        self._place_prev = None
        self._place_dug_since = 0.0        # ход тела от последнего вырытого вида места, высот глаза
        self._place_at = None              # у какого прежнего вида тело узнало себя последним — положение на маршруте ПОРЯДКОМ

    def _scene_layout(self, hv) -> "np.ndarray":
        """Раскладка места — С ПОЛЯ, на КАРТЕ ГОЛОВЫ (`head_view`): периферия (внешняя треть колец — громкость мод
        стоячего поля) ⊕ цвет поверхности поля тех же клеток (цвет, увиденный фовеей и перенесённый, — достроенный памятью, а
        не цвет периферии), каждая половина единичной: куда бы ни смотрел глаз, место одно (сцену узнают за одну фиксацию по
        грубой периферии — Larson & Loschky 2009). Без цвета места квартала не различаются (10-01, `vision_memory_probe`
        `carla_live2048`: попаданий после сна 11%; с цветом поля — 55%, чужих 0). Равномерная сетка точнее, но у её клеток нет
        эксцентриситета, а значит и масштаба — это второй глаз (`planning/rejected.md`)."""
        from vision.eye import RINGS
        return np.concatenate([unit(hv.amp[2 * RINGS // 3:], float),
                               unit(np.concatenate([hv.hue.real.ravel(), hv.hue.imag.ravel()]), float)])

    @staticmethod
    def layout_width() -> int:
        """Ширина раскладки места — внешняя треть колец карты головы × спицы × ориентации ⊕ цвет всех её клеток."""
        from vision.eye import ORIENTS, RINGS, SPOKES
        return (RINGS - 2 * RINGS // 3) * SPOKES * ORIENTS + 2 * RINGS * SPOKES

    def _places_core(self) -> PlaceField:
        """Ямы мест (`PlaceField`), рождаются лениво; вид — раскладка (`_scene_layout`). «То же место» решают непрерывность
        (пока шаг мира объясняет кадр, место длится) и чтение раскладки среди всех живых ям (норма одного шага отказывает, не
        сходство). Руля место не ведёт (Игорь 09-28: «места конечно нужны, но не для руления»); «что за чем» — ребро общего
        ядра."""
        pf = self._places
        if pf is None:
            pf = self._places = PlaceField(span=_PLACE_STEP_VIEWS)
            self._place_cur = None             # яма, в которой тело сейчас
            self._place_known = False          # на последнем событии узнана известная яма
            self._walked = None                # ход тела на прошлом миге, высот глаза
            self._place_lost = True            # тело не знает, где оно (рождение · разрыв мира · пробуждение): читать сперва план
            self._place_tent = None            # яма, рождённая новой на этом входе: пока место длится, она спрашивает знакомых
            self._place_n0 = 0                 # сколько видов было во вместилище, когда тело вошло в нынешнее место
            self._place_from = None            # место, из которого тело вошло в нынешнее, — начало ребра при слиянии
            self._place_prev = None            # место, кончившееся последним событием — начало ребра
        return pf

    def _route_wells(self, pf) -> list:
        """Ямы, которых ждёт маршрут ПОРЯДКОМ: вида прошлого прохода, у которого тело узнало себя последним, и следующего за
        ним в прожитом порядке."""
        if self._place_at is None:
            return []
        n = min(int(self._place_n0), int(pf.n))
        return sorted({int(pf.well[j]) for j in (int(self._place_at), int(self._place_at) + 1) if 0 <= j < n})

    def plan_wells(self) -> set:
        """Ямы мест, которые мысль держит впереди (`Runtime._plan`, узлы «место:p»); читает их само
        чтение места, потерявшее себя после разрыва мира; руля места не правят."""
        return {int(str(k)[len("место:p"):]) for k in self.rt._plan
                if str(k).startswith("место:p") and str(k)[len("место:p"):].isdigit()}

    @staticmethod
    def _place_index(view) -> "int | None":
        v = str(view or "")
        return int(v[1:]) if v.startswith("p") and v[1:].isdigit() else None

    def _place_moment(self, f, walked, event: bool, cut_since: bool) -> dict:
        """«Где я» по раскладке `f` одного мига — сценой и порядком, без метров. `walked` — ход тела, высот глаза (`Body.walked`;
        None — тела нет). `event` — этот миг есть событие мира; `cut_since` — мир рвался (неожиданность ≥ 1).
        Событие кончает место, и ряд необъяснённых кадров — одна граница. Затем чтение раскладки среди всех живых ям
        (кроме кончившегося места) может отказать, и тогда, пройдя высоту глаза, тело роет новую яму. Переход после события
        длится, пока раскладка ещё читается кончившимся местом; узнаёт только орган с прожитой нормой шага. Узнанный вид —
        положение на маршруте порядком («я у этого прежнего вида»), тело он не двигает. → {view}."""
        pf = self._places_core()
        if f.size == 0 or not np.any(f):
            return {"view": None}
        if walked is not None:
            step = max(0.0, float(walked) - self._walked) if self._walked is not None else 0.0
            self._walked = float(walked)
            self._place_dug_since += step
        cur = self._place_cur
        if event:
            # граница: место кончилось, тело в переходе — до первого объяснённого кадра ничего не роется. Границу
            # ставит событие мира, не сходство раскладок: раскладка меняется медленно, и места сцепились бы.
            if cur is not None:
                self._place_prev = cur
            self._place_cur, self._place_known = None, False
            self._place_tent = None
            self._place_dug_since = 0.0                      # переход: ход до рождения нового места считается от границы
            # положение на маршруте переход ПЕРЕЖИВАЕТ: поворот на перекрёстке и есть переход — тело ждёт вид, следующий в
            #   прожитом порядке за тем, у которого узнало себя последним; сбрасывает его только разрыв мира
            if cut_since:
                self._place_lost = True                      # разрыв мира: ни где я, ни что дальше
                self._place_at = None
            return {"view": None}
        prev = self._place_prev
        # узнаёт только орган с прожитой нормой шага: без неё чтение не отказывает (вид садится к ближайшему), и «узнал»
        #   значило бы «ближайшая яма» (мерено 09-17 живьём: на 25-м метре жизни, стоя у светофора, тело «узнало» яму спавна)
        reads = bool(pf.steps.lived) and bool(pf.lived.size)
        if cur is None and prev is not None and reads and pf.read([f], among=[int(prev)])[0] is not None:
            # переход длится, пока раскладка ещё читается кончившимся местом: чтение здесь узнало бы соседа, рытьё родило
            # бы яму на чужом пути. Следующее место начинается там, где вид перестал быть прежним. Судит вид.
            self._place_dug_since = 0.0
            return {"view": None}
        known = False
        same = cur
        if cur is None:
            same = None
            if reads:
                # был ли я здесь: чтение раскладки среди ВСЕХ живых ям — отказывает только норма одного шага; кончившееся
                #   место не кандидат (оно побеждало бы свежестью видов)
                cands = [w for w in pf.alive() if w != prev]
                # первым читается место, которого ждёт маршрут порядком (вид, следующий за тем, у которого тело узнало
                #   себя): улицы похожи, и среди всех ям вид садился к двойнику с чужой улицы (живьём 09-19)
                ahead = [w for w in self._route_wells(pf) if w in cands]
                hit = None
                if ahead:
                    same, _share, _ev, hit = pf.read([f], among=ahead)
                # потерявшееся тело первыми читает места, что мысль держит впереди (ожидание, где оно окажется)
                planned = [w for w in cands if w in self.plan_wells()] if self._place_lost else []
                if same is None and planned:
                    same, _share, _ev, hit = pf.read([f], among=planned)
                if same is None and cands:
                    same, _share, _ev, hit = pf.read([f], among=cands)
                if same is not None:
                    self._place_at = int(hit)                # «я у этого прежнего вида» — порядок, не поза
            known = same is not None
            if known:
                self._place_lost = False
        if cur is None and same is None and walked is not None and self._place_dug_since < 1.0:
            # место рождается вторым видом: новая яма роется, лишь когда без узнавания пройдена высота глаза хода —
            # путь из одной точки не место (ямы-сироты в один вид сбивали бы узнавание и окно)
            return {"view": None}
        if cur is not None and reads and walked is not None and self._place_dug_since >= 1.0:
            # ГДЕ Я, решает вид — на каждом виде, который место роет: спрашивается вместилище, каким оно было, когда тело
            # вошло сюда (`upto`: виды этого захода не голосуют — свежее побеждало бы всегда). Никто или нынешнее место —
            # оно длится. Другая знакомая яма: место, рождённое новым на этом входе, ею и было (яма роется медленно —
            # Игорь 09-17: «похоже, но не совсем — не углубляет яму, а расширяет»): его виды расширяют её, вмятина уходит из
            # карты; а знакомое место кончилось там, где начались виды соседа, — тело перешло, ребро прежнее → новое.
            k, _share, _ev, h = pf.read([f], upto=self._place_n0)
            if k is not None:
                ahead = self._route_wells(pf)
                if (not ahead or int(k) in ahead
                        or pf.read([f], among=ahead, upto=self._place_n0)[0] is None):
                    self._place_at = int(h)
            if k is not None and int(k) != int(cur):
                if cur == self._place_tent:
                    pf.merge(int(cur), int(k))
                    bc = self.rt.substrate.belief_core
                    if bc is not None:
                        bc.forget({f"место:p{int(cur)}"})
                    origin = self._place_from
                else:
                    origin = int(cur)
                self._place_publish(int(k), prev=origin, dug=True)
                self._place_cur = cur = same = int(k)
                self._place_from, self._place_n0 = origin, int(pf.n)
                known, self._place_tent, self._place_lost = True, None, False
        # файл места — порядок видов по ходу, не время: вид роется, когда тело прошло от прошлого вида высоту своего глаза;
        #   стоя вида не добавляет (виды стоянок сжали бы норму шага, и чтение отказывало бы). Первый вид места роется всегда.
        dug = False
        if cur is not None and walked is not None and self._place_dug_since < 1.0:
            w = cur
        else:
            w = pf.dig([f], float(pf.n), same=same)       # часы места — его же виды
            self._place_dug_since = 0.0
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
        bc = self.rt.substrate.belief_core
        # вход в окно — на старте и на вырытом виде (портрет сменился); между ними тот же перцепт держит узел (`touch`)
        if not dug and prev == w and bc is not None and bc.touch(f"место:p{w}"):
            return
        pf = self._places_core()
        look = pf.portrait(w)
        if bc is None or look is None:
            return
        xt = np.asarray(bc._project(look), dtype=float) % (2 * np.pi)
        # окно от глаза не сворачивает чанков и заряда узлу места не даёт (его читает только ночь чанков)
        bc.accrete_window([(f"место:p{w}", xt)], chunk_min=0)
        if prev is not None and prev != w:
            lp = pf.portrait(prev)
            if lp is not None:
                xf = np.asarray(bc._project(lp), dtype=float) % (2 * np.pi)
                bc.plant_edge(xf, xt, durable=(f"место:p{prev}", f"место:p{w}"))

    def where_am_i(self) -> dict:
        """«Где я» — the read side of the place map: {view, known, n_places[, ahead_confidence]}; {} while there is no
        place. `known` — the place was recognised on entry, not merely stored. A separate answer from «что вижу»
        (`docs/eye.md` §13)."""
        pf = self._places
        cur = self._place_cur
        if pf is None or cur is None:
            return {}
        out: dict = {"view": f"p{cur}", "known": bool(self._place_known), "n_places": pf.n_wells}
        a = self.rt.gaze.what_is_ahead()
        if a["view"]:
            out["ahead_confidence"] = a["confidence"]
        return out

    def sleep_places(self) -> dict:
        """Ночь для мест тем же законом (`PlaceField.night` → `downscaled`): уходят ямы, не пережитые снова, и с ними
        рёбра «место → место», ведущие в них. → {"scene_views": {pruned, left}} — половина ответа `sleep_wave_organs`."""
        out: dict = {}
        pf = self._places
        if pf is not None:
            gone = pf.night()
            if gone:
                # durable edges into a well the night took lead nowhere — dropped with it
                bc = self.rt.substrate.belief_core
                if bc is not None:
                    bc.forget({f"место:p{w}" for w in gone})
                if self._place_cur in gone:
                    self._place_cur = None
            out["scene_views"] = {"pruned": len(gone), "left": pf.n_wells}
        return out

    def _scene_map_to_dict(self) -> "dict | None":
        """Карта мест для связки: ямы с видами по порядку; рёбра «место → место» едут с общим ядром. None, пока места не было."""
        pf = self._places
        if pf is None:
            return None
        return {"places": pf.to_dict()}

    def _scene_map_from_dict(self, d: "dict | None") -> None:
        if not d or not d.get("places"):
            return
        self._places = PlaceField.from_dict(d["places"])
        # просыпается нигде: места нет — первый кадр читает среди всех ям, место сна наравне с прочими (место сна
        # приором рыло бы в себя виды новой жизни)
        self._place_cur, self._place_known, self._place_prev = None, False, None
        self._place_lost, self._place_tent, self._place_from = True, None, None
        self._place_n0, self._place_at, self._walked = 0, None, None
