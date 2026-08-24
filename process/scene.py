"""Ψ — что известно о каждом НАПРАВЛЕНИИ. Одна угловая сетка, один проход, одно прошлое.

Состояние: углы · `q` (обратная дальность) · две σ · вид · прошлое для переноса. Всё остальное —
ЧТЕНИЯ Ψ по требованию (таблица `_READ`), кэш живёт один кадр.

Законы, которыми это построено, и чем каждый куплен — `docs/vision-field.md` §Ψ.
"""
from __future__ import annotations

import math

import os

import numpy as np

# Единица длины — высота глаза: `Z/h = f/(y−y₀)` сокращает её, метров в тракте нет.
from process.affordance_field import Z_MAX      # одно объявление горизонта на весь дом
Z_MIN = 0.5             # ближе этого направление внутри меня


def _regrid(a, ty_old, tx_old, ty_new, tx_new):
    """Карта с одних углов на другие — линейно по двум осям. Вне прежнего охвата `nan`."""
    a = np.asarray(a, float)
    ty_o, tx_o = np.asarray(ty_old, float), np.asarray(tx_old, float)
    ty_n, tx_n = np.asarray(ty_new, float), np.asarray(tx_new, float)
    if a.shape != (ty_o.size, tx_o.size):
        return a
    out = np.empty((ty_o.size, tx_n.size), float)
    for i in range(ty_o.size):
        out[i] = np.interp(tx_n, tx_o, a[i], left=np.nan, right=np.nan)
    res = np.empty((ty_n.size, tx_n.size), float)
    for j in range(tx_n.size):
        res[:, j] = np.interp(ty_n, ty_o, out[:, j], left=np.nan, right=np.nan)
    return res


class Scene:
    """Что я знаю о каждом НАПРАВЛЕНИИ. Одна сетка, один проход, одно прошлое."""

    def __init__(self):
        # Ψ: состояние. Больше сцена не держит ничего.
        self.th_y = None        # углы строк вниз от горизонта
        self.th_x = None        # углы столбцов вбок от курса
        self.q = None           # обратная дальность — величина, которой живёт тракт
        self._noise = None      # σ полная: насколько может врать одномодовый ответ
        self._noise_ch = None   # σ ИЗМЕРЕНИЯ: ею судится, различимы ли два отсчёта
        self.img = None         # вид на тех же углах
        # прошлое: вторая половина «задержать ⊕ сравнить»
        self._prev = None
        self._prev_th = (None, None)   # углы, на которых снято: глаз мог повернуться
        self._travel = 0.0             # проезд с прошлого сравнения, высот глаза
        self._age = 0.0                # ⊙окно: проезд с ИЗМЕРЕНИЯ; `scene_truth_probe`
        self._flow_prev = None         # прошлое, приведённое к нынешним углам
        self._dt = 0.06
        # вердикт «торчит», посчитанный ТРАКТОМ на плотности источника
        self._fig_in = None
        self._fig_sigma_in = None
        self._tex_edge = None
        self._q_model_prev = None
        self._read = {}                # кэш чтений одного кадра

    # ── сетка ────────────────────────────────────────────────────────────────
    def adopt(self, th_y, th_x):
        """Принять углы, объявленные сетчаткой. Объявитель сетки один — иначе две правды."""
        self.th_y = np.asarray(th_y, float)
        self.th_x = np.asarray(th_x, float)
        return self

    def feed_sampled(self, q, noise=None, img=None, travel=0.0,
                     noise_ch=None,
                     dt=0.06, fig=None, tex_edge=None, fig_sigma=None):
        """Один проход на уже выбранных по углам картах: `q` ⊕ её σ ⊕ вид ⊕ вердикт канала."""
        if self.th_y is None:
            return self
        # Снимок прошлого — ДО очистки кэша: предсказатель судится невязкой с новым измерением.
        self._q_model_prev = (self._read.get("surfaces") or (None, None, None))[0]
        self._read = {}         # новый кадр — новые чтения
        self._flow_prev = None
        n = np.asarray(q, float)
        self.img = img          # ⊙окно: вид на углах — читают грани предмета
        self.q = n
        # ⊙окно: граница ВТОРОГО порядка (фактура рвётся) — третий голос в `_regions`
        self._tex_edge = (np.asarray(tex_edge, float)
                          if tex_edge is not None and np.shape(tex_edge) == n.shape else None)
        self._fig_in = (np.asarray(fig, float)
                        if fig is not None and np.shape(fig) == n.shape else None)
        # ⊙окно: σ самого вердикта — читает `_regions` (вместо бара 0.5); наружу она уходит
        #        чтением `fig_sigma`, и по нему её берут `_surfaces` и `honesty_probe`
        self._fig_sigma_in = (np.asarray(fig_sigma, float)
                              if fig_sigma is not None
                              and np.shape(fig_sigma) == n.shape else None)
        self._noise = noise
        # σ ИЗМЕРЕНИЯ отдельно от полной: полная включает расхождение с окрестностью, и судить
        # ею обрыв — петля (на уступе она растёт именно потому, что там соседи расходятся).
        self._noise_ch = noise_ch if noise_ch is not None else noise
        self._travel += max(float(travel), 0.0)
        # Прошлое лежит на СВОИХ углах: глаз повернулся — сравнение по номеру клетки внесло бы
        # собственный поворот в поток как движение мира. Сторож спрашивает УГЛЫ, не форму.
        _pty, _ptx = getattr(self, "_prev_th", (None, None))
        if self._prev is not None and _pty is not None:
            _pv = self._prev
            if (not np.array_equal(_pty, self.th_y)) or (not np.array_equal(_ptx, self.th_x)):
                _pv = _regrid(_pv, _pty, _ptx, self.th_y, self.th_x)
            if np.shape(_pv) == n.shape:
                self._flow_prev, self._dt = _pv, float(dt)
        self._prev, self._age = n, 0.0
        self._prev_th = (np.asarray(self.th_y, float), np.asarray(self.th_x, float))
        return self

    def _surfaces(self):
        """Куски поверхности с ориентацией (2.5D Марра) → (предсказание, его σ, найденная земля).

        `q` аффинна в тангенсах ⇒ всякая плоскость есть ПРЯМАЯ `q = a + b·tanθy + c·tanθx`, три
        числа на кусок. Куски берутся у своих же очертаний; земля — такая же плоскость.
        σ куска есть невязка ПРЕДСКАЗАНИЯ, а не подгонки: подгонка к своему же сносу ложится
        идеально и заявляет высокую точность (наклон земли уезжал 0.987 → 0.687).
        """
        lab = self.regions
        if lab is None or self.q is None or self.th_y is None:
            return (None, None, None)
        lab = np.asarray(lab)
        n = int(np.nanmax(lab)) if np.isfinite(np.nanmax(lab)) else 0
        if n < 1:
            return (None, None, None)
        q = np.asarray(self.q, float)
        ty = np.tan(np.asarray(self.th_y, float))[:, None] * np.ones((1, q.shape[1]))
        tx = np.tan(np.asarray(self.th_x, float))[None, :] * np.ones((q.shape[0], 1))
        out = np.full(q.shape, np.nan)
        sig = np.full(q.shape, np.nan)
        _fit = None
        # Кто пол — говорит собственный вердикт: «торчит» неотличимо от нуля своей же ошибкой.
        _fg, _fs = self.figure, getattr(self, "fig_sigma", None)
        _grp = [(lab == i) for i in range(1, n + 1)]
        _floor_grp = False
        if _fg is not None and _fs is not None and np.shape(_fg) == q.shape                 and np.shape(_fs) == q.shape:
            # Небо сюда не пускается той же разрешимостью: у него `q` не отличима от нуля,
            # и подгонка по нему уплощает землю.
            _nzq = getattr(self, "_noise", None)
            _nzq = (np.asarray(_nzq, float) if (_nzq is not None
                                                and np.shape(_nzq) == q.shape) else None)
            _seen = (q > np.asarray(_nzq, float)) if _nzq is not None else (q > 0.0)
            from process.figure_ground import is_floor
            _fl = is_floor(_fg, _fs) & np.isfinite(q) & _seen
            _floor_grp = bool(_fl.sum() >= 4)
            if _floor_grp:
                _grp.append(_fl)
        else:
            _floor_grp = False
        for _gi, m0 in enumerate(_grp):
            _is_floor = bool(_floor_grp and _gi == len(_grp) - 1)   # последняя группа — земля
            m = m0 & np.isfinite(q)
            k = int(m.sum())
            if k < 4:                      # из трёх точек плоскость выходит без остатка
                continue
            A = np.stack([np.ones(k), ty[m], tx[m]], axis=1)
            try:
                coef, *_ = np.linalg.lstsq(A, q[m], rcond=None)
            except np.linalg.LinAlgError:
                continue
            pred = A @ coef
            _pm = getattr(self, "_q_model_prev", None)
            res = float(np.sqrt(np.mean((q[m] - pred) ** 2)))
            if _pm is not None and np.shape(_pm) == q.shape:
                _in = np.abs(q[m] - np.asarray(_pm, float)[m])
                _in = _in[np.isfinite(_in)]
                if _in.size >= 4:
                    res = max(float(np.sqrt(np.mean(_in ** 2))), res)
            out[m0] = coef[0] + coef[1] * ty[m0] + coef[2] * tx[m0]
            sig[m0] = res
            if _is_floor:
                # Каналу отдаётся РАСХОЖДЕНИЕ с объявленной посадкой, а не значение земли:
                # значение замыкает петлю (дальность сцены 100.3%). Смещение = atan(−a/b).
                _b = float(coef[1])
                _off = (float(np.arctan(-float(coef[0]) / _b))
                        if abs(_b) > 1e-6 else float("nan"))
                # Своя ошибка наклона — стандартная ошибка МНК: допуск выводится, не назначается.
                _sp = float(np.sum((ty[m] - float(np.mean(ty[m]))) ** 2))
                _fit = (_off, _b, (res / np.sqrt(_sp)) if _sp > 0 else float("nan"))
        return (out, sig, _fit) if np.isfinite(out).any() else (None, None, None)

    def _regions(self):
        """Очертания — связность по `figure`, порог от РАЗРЕШИМОСТИ (0.15% кадра), не от решётки."""
        if self.figure is None:
            return None
        from process.figure_ground import regions
        n = max(4, int(round(0.0015 * self.figure.size)))
        # Три голоса границы: разрыв ВИДА (яркость ⊕ цвет) · ДАЛЬНОСТИ · ФАКТУРЫ. Третий —
        # единственный у двух касающихся вещей без контраста первого порядка.
        _e2 = getattr(self, "_tex_edge", None)
        # Разрыв спрашивается в `q`, не в `z`: там шум однороден, и небо есть ноль, а не inf.
        lab, _ = regions(np.nan_to_num(self.figure, nan=0.0), self.q, min_cells=n,
                         edge=getattr(self, "edge", None),
                         hard_edge=(None if _e2 is None else np.asarray(_e2, float) > 0.5),
                         sigma=getattr(self, "fig_sigma", None),
                         q_sigma=getattr(self, "_noise_ch", None))
        # Низ достраивается видом: у следа объекта дальность равна дальности пола, и глубина
        # там слепа по построению. Заработано замером: без достройки найдено 62.7 → 60.8%.
        _u = getattr(self, "unlike", None)
        if _u is not None and np.shape(_u) == np.shape(lab):
            from process.figure_ground import extend_by_look
            lab = extend_by_look(lab, _u)
        return lab

    def _look_unlike(self):
        """Непохожесть на поверхность под колёсами. Опора — низ поля зрения по КУРСУ (не по кадру).

        Медиана опоры берётся по КОНЕЧНЫМ отсчётам: один `nan` у края травит всё поле."""
        img = self.img
        if img is None or np.ndim(img) != 3 or self.z is None:
            return None
        im = np.asarray(img, dtype=np.float32)
        if im.shape[:2] != np.shape(self.z):
            return None
        cc = int(np.argmin(np.abs(self.th_x)))
        pat = im[-4:, max(cc - 8, 0):cc + 8].reshape(-1, im.shape[2])
        _pf = np.isfinite(pat).all(axis=1)
        if not _pf.any():
            return None
        return np.linalg.norm(im - np.median(pat[_pf], axis=0)[None, None, :], axis=2)

    def _chroma_edge(self, img):
        """Цвет и граница — одно поле, два вопроса: разрыв против плавного. Замыкание СО-ЛИНЕЙНОЕ."""
        if img is None or self.z is None:
            return None, None
        from process.retina_ops import _close_gaps, _feature_edge, _opponent_field
        a3 = np.asarray(img, float)
        if a3.ndim != 3 or a3.shape[:2] != self.z.shape:
            return None, None
        # NaN вне поля источника убивает грань ЦЕЛИКОМ и тихо (медиана от NaN есть NaN).
        # Замена — медиана своего канала, а не ноль: ноль есть чёрный, то есть выдуманный контраст.
        _fin = np.isfinite(a3)
        if not _fin.all():
            _mv = np.nanmedian(a3) if _fin.any() else 0.0
            a3 = np.where(_fin, a3, _mv)
        ca, cb = _opponent_field(a3)
        chroma = np.stack([ca, cb], axis=-1)
        near = getattr(self, "near", None)
        _d = np.asarray(near if near is not None else self.z, float)
        _df = np.isfinite(_d)
        if not _df.all():
            _d = np.where(_df, _d, np.nanmedian(_d) if _df.any() else 0.0)
        e = _feature_edge(_d, a3, sigma=getattr(self, '_noise_ch', None))
        if e is not None:
            # Ориентацию замыкания ведёт СЕРОЕ: `_close_gaps` ждёт двумерную карту.
            from process.retina_ops import _grey as _gr
            e = _close_gaps(np.asarray(e), np.asarray(_gr(a3), float),
                            int(np.prod(self.z.shape)))
        return chroma, (None if e is None else np.asarray(e, bool))

    def carry(self, travel):
        """Продолжить сцену своим движением: проехав `d`, направление стало ближе на `d·cos θ`.

        Стареет ОШИБКА, а не уверенность — за проход своей ширины σ растёт вдвое, и продолжение
        отличимо от измерения. `flow` не переносится: он есть сравнение двух мигов."""
        if self.z is None or travel is None:
            return self
        d = float(travel)
        if d <= 0.0:
            return self
        cs = np.cos(self.th_y)[:, None] * np.cos(self.th_x)[None, :]
        # Дальнего края нет: `inf − d = inf`, небо не приближается. Ближний — отказ, не полка.
        _zc = np.asarray(self.z, float) - d * cs
        self.q = 1.0 / np.maximum(np.where(_zc > 0.0, _zc, np.nan), 1e-9)
        self._read = {}                    # Ψ поехала — чтения обязаны пересчитаться
        _grow = float(np.exp(d / max(self._lam_carry, 1e-6)))
        self._age = float(getattr(self, "_age", 0.0)) + d
        for _nm in ("_noise", "_noise_ch"):
            _v = getattr(self, _nm, None)
            if _v is not None and np.ndim(_v):
                setattr(self, _nm, np.asarray(_v, float) * _grow)
        if self._fig_sigma_in is not None:
            self._fig_sigma_in = np.asarray(self._fig_sigma_in, float) * _grow
        return self

    @property
    def _lam_carry(self) -> float:
        """Мерка старения — своя ширина: проехав её, я вижу другую сцену."""
        return 2.0 * 0.6


    # ── ЧТЕНИЯ ───────────────────────────────────────────────────────────────
    #: Всякое имя, которого нет в Ψ, есть ВОПРОС к Ψ: считается по требованию, живёт в кэше КАДРА.
    #: имя → (ключ кэша · чем считать · какой член ответа брать)
    _READ = {
        "z":             ("z", lambda s: s._read_z(), None),        # 1/q — живущим в расстояниях
        "flow":          ("flow", lambda s: s._read_flow(), None),  # сравнение ДВУХ МИГОВ, рад/с
        "figure":        ("figure", lambda s: s._fig_in, None),   # вердикт КАНАЛА, на его плотности
        "fig_sigma":     ("fig_sigma", lambda s: s._fig_sigma_in, None),   # σ САМОГО вердикта
        "chroma":        ("chroma_edge", lambda s: s._chroma_edge(s.img), 0),  # ⊙окно: `scene_truth`
        "edge":          ("chroma_edge", lambda s: s._chroma_edge(s.img), 1),  # ВИД ⊕ ПОВЕРХНОСТЬ
        "unlike":        ("unlike", lambda s: s._look_unlike(), None),   # непохожесть на пол
        "regions":       ("regions", lambda s: s._regions(), None),      # связность «внутри σ»
        "q_model":       ("surfaces", lambda s: s._surfaces(), 0),   # ⊙окно: приор из КУСКОВ; канал
        "q_model_sigma": ("surfaces", lambda s: s._surfaces(), 1),   # ⊙окно: невязка куска; он же
        # ⊙окно: НАЙДЕННАЯ ЗЕМЛЯ — (расхождение с посадкой, рад · наклон · его СКО); `scene_truth` ⑧
        "floor_fit":     ("surfaces", lambda s: s._surfaces(), 2),
        "absorb":        ("absorb", lambda s: s._absorb(), None),    # ⊙окно: поглощение; `eye_field`
    }

    def __getattr__(self, name):
        spec = Scene._READ.get(name)
        if spec is None:
            raise AttributeError(name)
        key, fn, idx = spec
        cache = self.__dict__.setdefault("_read", {})
        if key not in cache:
            cache[key] = fn(self)
        v = cache[key]
        return v if idx is None else (v if v is not None else (None, None, None))[idx]

    def _read_z(self):
        """Дальность. Ноль в `q` есть ТОЧНОЕ «бесконечно далеко» ⇒ `inf`, а не отказ."""
        if self.q is None:
            return None
        n = np.asarray(self.q, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = 1.0 / np.where(n > 0.0, n, np.nan)
        return np.where(np.isfinite(n) & (n <= 0.0), np.inf, v)

    def _read_flow(self):
        """Ход. Прошлое приведено к нынешним углам — иначе поворот глаза войдёт как движение мира."""
        if self._flow_prev is None or self.q is None:
            return None
        return (np.asarray(self.q, float) - self._flow_prev) / max(float(self._dt), 1e-6)

    def _absorb(self):
        """Поглощение в натах: `−ln(1 − e)`, где `e` — притязание. Свойство мира, не решения.

        ⚠ Множитель разрешимости здесь — не уверенность, а ГАСИТЕЛЬ дальностного перекоса самой
        `figure` (мерено: голая figure идёт 0.40 → 1.00 по полосам). Честная замена — спад влияния
        препятствия с дальностью, и это работа поля (роадмап, ШАГ 6 ①).
        ⚠ Маску накладывает ПОТРЕБИТЕЛЬ: здесь величина по всем направлениям."""
        if self.z is None or self.figure is None:
            return None
        # Притязание зажимается ДО умножения: `figure` бывает больше единицы.
        occ = np.clip(np.nan_to_num(self.figure, nan=0.0), 0.0, 1.0)
        _nz = getattr(self, "_noise", None)
        if _nz is not None and self.q is not None and np.shape(_nz) == np.shape(occ):
            from process.retina_ops import resolvability
            occ = occ * resolvability(np.asarray(self.q, float), np.asarray(_nz, float))
        return -np.log(np.maximum(1.0 - np.clip(occ, 0.0, 1.0 - 1e-12), 1e-9))
