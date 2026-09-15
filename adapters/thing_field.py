"""ЯДРО ВЕЩЕЙ — бассейны из целых видов, объектные файлы в системе головы, чтение оседанием.

⭐⭐⭐⭐⭐ ЧТО ЭТО И ЧЕГО ЗДЕСЬ НЕТ. Периринальная кора: «что это» без «где» и без слова. Здесь нет
слов (слово — шестерёнка общего ядра: узел ⊕ долговременное ребро «вещь → слово»), нет словарей имён,
нет альбома с вердиктом. Есть четыре операции, и каждая — примитив дома:

  ⓵ РЫТЬ (`dig`)      — целые виды одного осмотра входят в ОДНУ яму: та же вещь по НЕПРЕРЫВНОСТИ
                        (осмотр — одна вещь; через кадры — объектный файл, см. ⓷) или по слову учителя
                        (общее ядро, обратная шестерёнка); ни по какому сходству (09-02: отрава).
  ⓶ ЧИТАТЬ (`read`)   — ЛУЧЕВОЙ КОНЕЦ семейства `softmin_ε` дома (`vision-laws` §12): кандидаты
                        узнавания суть ОТВЕТЫ, выживает один — каждый вид осмотра садится к ближайшему
                        виду-аттрактору, его яма берёт массу вида; наружу СРАВНЕНИЕ — яма с наибольшей
                        массой и её доля, не вердикт. ⊗ Мягкий конец (ε > 0, «бассейн между членами»)
                        мерен 09-06 дважды и отвергнут: β из разброса cos по всем аттракторам — у похожих
                        букв разброс мал, смесь съезжает к среднему (все читались одной ямой); β из
                        разброса видов ОДНОЙ вещи — масса ямы растёт с ЧИСЛОМ видов, два тождественных
                        вида считаются дважды (1 из 8). Виды одной вещи — не средства, а те же ответы.
                        ⊙ И У БАССЕЙНА ЕСТЬ КРАЙ — чтение умеет сказать «НИКТО» (09-10). Аттрактор тянет вид
                        не дальше, чем сама вещь уходит за ОДИН ШАГ: орган меряет это на себе — cos между
                        видом и следующим видом той же ямы по непрерывности (`steps`), и вид, севший к
                        лучшему аттрактору ниже нормы одного шага (медиана − 2σ по MAD, тот же бар, что у
                        события мира), не осел никуда. Мерено 09-10 на записи (1027 повторных кадров, 358
                        новых): тот же вид на другом круге cos ≥ 0.96 (p10), лучший чужой ≤ 0.84 (p90), норма
                        шага 0.95 ± 0.03 → бар ≈ 0.90: повторы проходят 99%, чужие 0%, новые 0%. ⊗ Нуль как
                        средний вид всего виденного (cos к нему 0.80 = уровень чужих: чужой проходил в 47%),
                        ⊗ бдительность по населению ОДНОГО чтения (`adaptive_resonance_threshold` по cos ко
                        всем видам: разброс населения гуляет от кадра к кадру — новый проходил в 47…93%).
  ⓷ ШАГ МИРА (`step`) — объектный файл зверя (Kahneman & Treisman): яма помнит направление, где её
                        рыли, в системе головы; ход мира везёт его тем же сдвигом, что и стоячее поле,
                        а след файла есть объяснённость мира в этом направлении СЕЙЧАС (1 − μ, без
                        памяти): вещь стои́т — файл жив без пере-осмотра; заменена (μ ≈ 1) — стёрт;
                        живой файл связывает новый осмотр с той же ямой (`at_well`). ⊗ След с памятью
                        (`trace *= 1 − μ`) таял шумом поля (μ ≈ 0.1/кадр на неподвижной сцене) и умирал
                        на восьмом кадре без события (мерено 09-06).
                        Порог связи — полоса фовеи глаза (различить ближе глаз не может) и середина [0, 1]
                        (`HALF_SATURATED`: мир объяснил больше половины — файл жив).
  ⓸ НОЧЬ (`night`)    — прожитое ослабевает на тот же множитель и до того же пола, что у ядра
                        (`_DURABLE_REM_FACTOR`, `_DURABLE_REM_FLOOR`), но ПЛОСКО, без закона глубины
                        (`core.primitives.downscaled` у ядра и уха): яма, не пережитая снова, уходит за
                        считанные ночи. 09-16: два закона названы; один ли они — открыто.

⊗ ЧТО СНЕСЕНО (09-06, ревизия): `_thing_src`/`_thing_names` — словари как память; ближайший член по
  cos с голосом большинства и тай-брейком по индексу — альбом с вердиктом; прямые записи в
  `_durable_chunks` чужого ядра и `reset()` каждый кадр; суперпозиция, которую считали и не читали.
⚠ ПРЕ-РЕГИСТРАЦИЯ (до прогона): `identity_miss_probe` ⓐ при ε > 0 не ниже лучевого конца (β = ∞) и
  выше него на 0.45…0.9°; ⓓ (n видов) растёт быстрее; `whole_view` вид прибытия ≥ 79; `eye_probe` тракт
  81.8 · 84.8; `vision_loop` слово 10/10 через шестерёнку, а не словарь; новый судья
  `thing_continuity_probe`: та же вещь через кадры — одна яма, заменённая на том же месте — новая.
"""
from __future__ import annotations


import numpy as np

from core.belief_core import _DURABLE_REM_FACTOR, _DURABLE_REM_FLOOR
from core.phase_memory import adaptive_resonance_threshold
from core.primitives import Lived
from core.suppression_posterior import HALF_SATURATED

#: норма одного шага — окно и мощность те же, что у события мира (`_world_step`): 120 шагов, не раньше 30
_STEP_WINDOW, _STEP_MIN = 120, 30


def _unit(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float32).ravel()
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-9 else a


class ThingField:
    """Виды-аттракторы `V` (n × D), их ямы `well` (n,), объектные файлы ям: `where` (m × 2, рад в
    системе головы), `trace` (m,), прожитое `lived` (m,). Индекс ямы устойчив: ночь очищает виды, слот
    остаётся, ключ вещи в общем ядре — `t{индекс}`."""

    __slots__ = ("band", "_buf", "where", "trace", "lived", "extent", "steps", "_sum_all", "_sum_w", "_cnt_w")

    def __init__(self, band: float):
        self.band = float(band)                                   # полоса фовеи глаза, рад
        # виды (n × D), их ямы (n,), откуда увиден вид (n × 3: x, y, курс тела в его одометрии; nan — не ведётся) —
        # буферы с запасом и число вырытого, одним кортежем (см. `V`)
        self._buf = (np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=np.int64),
                     np.zeros((0, 3), dtype=float), 0)
        self.where = np.zeros((0, 2), dtype=float)
        self.trace = np.zeros(0, dtype=float)
        self._sum_all = np.zeros(0)                       # сумма всех видов (42: портрет за O(D))
        self._sum_w = np.zeros((0, 0))                    # сумма видов по ямам
        self._cnt_w = np.zeros(0)                         # видов по ямам
        self.lived = np.zeros(0, dtype=float)
        self.extent = np.zeros(0, dtype=float)                    # протяжённость файла, рад — что нашла клетка запуска
        self.steps = Lived(_STEP_WINDOW, _STEP_MIN, 2.0 * 1.4826, robust=True, lower=True)            # cos «вид → следующий вид той же ямы» — норма одного шага

    # ── виды: буфер растёт вдвое, рытьё дописывает на место ──────────────────────────────
    # ⊙ ВИДЫ ЛЕЖАТ В БУФЕРЕ С ЗАПАСОМ, А ЧИСЛО ВЫРЫТОГО — В ТОМ ЖЕ КОРТЕЖЕ (09-11). Рытьё копировало ВСЕ виды на
    #   каждый вид (`np.vstack`): на записи 0.2 → 3.6 мс за 720 кадров, живьём к пяти тысячам видов — десятки мс
    #   на миг быстрого пути. Буфер растёт вдвое, новый вид пишется на место, а кортеж (буферы, число) меняется
    #   одним присваиванием, когда виды уже дописаны: читатель из другого потока (узнавание конвейера) видит
    #   вырытое целиком. Присваивание `V`/`well`/`pose` снаружи по-прежнему работает — заменяет свой буфер.
    @property
    def V(self) -> np.ndarray:
        b = self._buf
        return b[0][:b[3]]

    @V.setter
    def V(self, a) -> None:
        a = np.asarray(a, dtype=np.float32)
        b = self._buf
        self._buf = (a, b[1], b[2], int(a.shape[0]))

    @property
    def well(self) -> np.ndarray:
        b = self._buf
        return b[1][:b[3]]

    @well.setter
    def well(self, a) -> None:
        a = np.asarray(a, dtype=np.int64)
        b = self._buf
        self._buf = (b[0], a, b[2], int(a.shape[0]))

    @property
    def pose(self) -> np.ndarray:
        b = self._buf
        return b[2][:b[3]]

    @pose.setter
    def pose(self, a) -> None:
        a = np.asarray(a, dtype=float)
        b = self._buf
        self._buf = (b[0], b[1], a, int(a.shape[0]))

    # ── счёт ─────────────────────────────────────────────────────────────────────────
    @property
    def n(self) -> int:
        return int(self._buf[3])

    @property
    def n_wells(self) -> int:
        """Живые ямы — те, у кого есть хоть один вид."""
        return int(np.unique(self.well).size) if self.n else 0

    def alive(self) -> np.ndarray:
        return np.unique(self.well) if self.n else np.zeros(0, dtype=np.int64)

    # ── суммы видов — портрет и средний вид за O(D), не за копию всего хранилища (42) ──
    def _resum(self) -> None:
        """Бегущие суммы видов: всех и по ямам (⊕ счёт по ямам) — пересчёт с нуля после ночи и загрузки."""
        V, well = self._rows()
        m = int(self.where.shape[0])
        D = int(V.shape[1]) if V.ndim == 2 else 0
        self._sum_all = V.sum(axis=0, dtype=np.float64) if V.shape[0] else np.zeros(D)
        self._sum_w = np.zeros((m, D))
        self._cnt_w = np.bincount(well, minlength=m).astype(np.float64) if well.size else np.zeros(m)
        if V.shape[0]:
            np.add.at(self._sum_w, well, V.astype(np.float64))

    # ── ⓷ шаг мира: объектные файлы едут с миром и гаснут его остатком ─────────────────
    def step(self, shift_of, mu_of, attended: "int | None" = None) -> None:
        """`shift_of(dirs)` — ход мира за кадр в направлениях (k × 2) → (k × 2), рад: тот же, что у
        стоячего поля (поворот ⊕ радиальный ход клетки, держащей направление, — ход вперёд везёт
        файлы по спицам, ближние быстрее); `mu_of(dirs)` — доля необъяснённого мира в направлениях
        (k × 2) → (k,), от того же шага поля.
        `attended` — яма, чей файл весь этот шаг держал взгляд (фиксация потока ехала за вещью): ВНИМАНИЕ
        ДЕРЖИТ ФАЙЛ — он жив, что бы поле ни объяснило вокруг. Так живёт объектный файл зверя: за вещью
        следят — файл есть (MOT держит 4…5 файлов, пока за ними следят глазами или вниманием); оставлена —
        живёт тем, насколько мир на её месте объяснён. ⊗ Без этого файл вещи, на которой стоял глаз, гас
        на повороте каждым шагом (поле объясняет периферию наполовину, роадмап 2), и поток рыл новую яму на
        каждый кадр (мерено 09-11 на записи: 103 ямы на 120 кадров поворота)."""
        if self.where.shape[0] == 0:
            return
        # ⊙ едут только живые файлы: направление погасшего (след 0) не читает никто — вернуть его может лишь новое
        #   рытьё, и оно направление перепишет (09-11: прежде на каждом шаге ехали все файлы, какие были)
        fin = np.isfinite(self.where).all(axis=1) & (self.trace > 0.0)
        if fin.any():
            self.where[fin] += np.asarray(shift_of(self.where[fin]), dtype=float).reshape(-1, 2)
        live = self.trace > 0.0
        if live.any():
            mu = np.clip(np.asarray(mu_of(self.where[live]), dtype=float), 0.0, 1.0)
            self.trace[live] = 1.0 - mu                          # жив, насколько мир на его месте объяснён СЕЙЧАС
        if attended is not None and 0 <= int(attended) < self.trace.size and self.trace[int(attended)] > 0.0:
            self.trace[int(attended)] = 1.0

    def at_well(self, at) -> "int | None":
        """Яма, чей объектный файл накрывает направление `at` — в своей ПРОТЯЖЁННОСТИ (что клетка
        запуска увидела целиком; не у́же полосы фовеи) — и ещё жив (мир объяснил больше половины):
        самая живая из таких; иначе `None`. ⊗ Связь только полосой фовеи (мерено 09-06): части вещи в 6°
        осматриваются порознь и рыли по яме на часть (3 ямы на одну вещь)."""
        if self.where.shape[0] == 0 or at is None:
            return None
        d = np.hypot(self.where[:, 0] - float(at[0]), self.where[:, 1] - float(at[1]))
        ok = (d <= np.maximum(self.band, self.extent)) & (self.trace > HALF_SATURATED) \
            & np.isin(np.arange(self.where.shape[0]), self.alive())
        if not ok.any():
            return None
        return int(np.flatnonzero(ok)[np.argmax(self.trace[ok])])

    # ── ⓵ рыть ───────────────────────────────────────────────────────────────────────
    def dig(self, views, at=None, same: "int | None" = None, extent: float = 0.0, pose=None) -> int:
        """Виды одного осмотра → одна яма: `same` (по непрерывности или по слову) либо новая.
        Объектный файл ямы переписывается этим осмотром: направление `at`, след полный, протяжённость —
        не меньше `extent` (масштаб посадки прибытия — что нашла клетка запуска).
        `pose` — откуда тело видело эти виды (x, y, курс в его же одометрии): ФАЙЛ МЕСТА есть путь тела,
        пока место длилось, — по точке на вид, и узнанный вид отдаёт назад и точку, и курс."""
        vs = [_unit(v) for v in (views or []) if v is not None and np.any(np.asarray(v))]
        if not vs:
            raise ValueError("осмотр без единого вида")
        D = vs[0].size
        Vb, wb, pb, k = self._buf
        if Vb.shape[1] != D:
            if k:
                raise ValueError(f"вид шириной {D} в ядро шириной {Vb.shape[1]}")
            Vb = np.zeros((0, D), dtype=np.float32)
        if same is None or int(same) >= self.where.shape[0]:
            same = int(self.where.shape[0])
            self.where = np.vstack([self.where, np.full((1, 2), np.nan)])
            self.trace = np.append(self.trace, 0.0)
            self._sum_w = np.vstack([self._sum_w, np.zeros((1, D))]) if self._sum_w.shape[1] == D else np.zeros((self.where.shape[0], D))
            self._cnt_w = np.append(self._cnt_w, 0.0)
            self.lived = np.append(self.lived, 0.0)
            self.extent = np.append(self.extent, 0.0)
        # ⊙ НОРМА ОДНОГО ШАГА меряется на себе: вид, легший в ту же яму, что и ПОСЛЕДНИЙ вид органа
        #   (непрерывность во времени — следующий кадр места, следующая фиксация осмотра), отстоит от него
        #   на один шаг вещи; его cos к предшественнику и есть образец «та же, шагом позже»
        last = Vb[k - 1] if k and int(wb[k - 1]) == int(same) else None
        for v in vs:
            if last is not None:
                self.steps.add(float(last @ v))
            last = v
        m = len(vs)
        if k + m > min(Vb.shape[0], wb.shape[0], pb.shape[0]):
            cap = max(16, 2 * k, k + m)                          # запас вдвое — учёт, не физика
            nV = np.empty((cap, D), dtype=np.float32)
            nV[:k] = Vb[:k]
            nw = np.empty(cap, dtype=np.int64)
            nw[:k] = wb[:k]
            npz = np.empty((cap, 3), dtype=float)
            npz[:k] = pb[:k]
            Vb, wb, pb = nV, nw, npz
        Vb[k:k + m] = np.stack(vs)
        wb[k:k + m] = int(same)
        q = np.full(3, np.nan) if pose is None else np.asarray(pose, dtype=float).ravel()[:3]
        pb[k:k + m] = q
        self._buf = (Vb, wb, pb, k + m)                          # вырытое публикуется, когда уже дописано
        if self._sum_all.size != D or self._sum_w.shape != (self.where.shape[0], D) or self._cnt_w.size != self.where.shape[0]:
            self._resum()                                        # ширина или число ям разошлись — пересчёт с нуля
        else:
            add = np.stack(vs).sum(axis=0, dtype=np.float64)
            self._sum_all += add
            self._sum_w[int(same)] += add
            self._cnt_w[int(same)] += float(m)
        if at is not None and np.all(np.isfinite(np.asarray(at, dtype=float)[:2])):
            self.where[same] = (float(at[0]), float(at[1]))
            self.trace[same] = 1.0
            self.extent[same] = max(float(self.extent[same]), float(extent or 0.0))
        self.lived[same] += 1.0
        return int(same)

    # ── ⓶ читать: лучевой конец — выживает один ───────────────────────────────────────
    def read(self, views, among=None, upto: "int | None" = None,
             steps=None) -> "tuple[int | None, float, np.ndarray, int | None]":
        """(яма, доля массы в ней, массы по ямам, аттрактор). Каждый вид садится к ближайшему аттрактору
        (`argmax` — запись случившегося оседания на лучевом конце), его яма берёт массу вида; `аттрактор` —
        вид ямы-победителя, к которому осел последний вид (у места он помнит, откуда был увиден).
        `among` — ямы-кандидаты (напр. те, чей файл накрывает положение тела): чтение только среди них.
        НИКТО (`None`): лучший аттрактор победителя лежит дальше нормы одного шага (`steps`) — вид не в
        бассейне; пока нормы нет (меньше 30 шагов), край бассейна не известен и вид садится к ближайшему.
        `upto`, `steps` — читать орган таким, каким он был до рытья осмотра: первые `upto` видов при норме шага
        того мига (медленный путь конвейера читает позже, чем быстрый роет, — `Runtime._read_dug`)."""
        m = self.where.shape[0]
        V, well = self._rows()
        if upto is not None:
            V, well = V[:int(upto)], well[:int(upto)]
        if V.shape[0] == 0:
            return None, 0.0, np.zeros(m), None
        sel = np.ones(V.shape[0], dtype=bool) if among is None else np.isin(well, list(among))
        if not sel.any():
            return None, 0.0, np.zeros(m), None
        idx = np.flatnonzero(sel)
        ev = np.zeros(m, dtype=float)
        best = np.full(m, -np.inf)                                # лучший cos по ямам
        hit = np.full(m, -1, dtype=np.int64)                      # и чей аттрактор его дал
        for v in (views or []):
            if v is None or not np.any(np.asarray(v)):
                continue
            x = _unit(v)
            if x.size != V.shape[1]:
                continue
            sims = (V @ x) if idx.size == V.shape[0] else V[idx] @ x     # 42: без копии всего хранилища
            j = int(np.argmax(sims))
            w = int(well[idx[j]])
            ev[w] += 1.0
            if sims[j] >= best[w]:
                best[w], hit[w] = float(sims[j]), int(idx[j])
        tot = float(ev.sum())
        if tot <= 0.0:
            return None, 0.0, ev, None
        w = int(np.argmax(ev))                                    # ничья — за старшей ямой
        # ⊙ край бассейна — норма одного шага самой вещи: медиана − 2σ (MAD, приведённая к σ) — тот же
        #   бар «из ряда вон», что у события мира; −∞, пока шагов меньше 30
        bar = self.steps.width() if steps is None else adaptive_resonance_threshold(
            np.asarray(steps, dtype=float), sigma_k=2.0 * 1.4826, min_samples=_STEP_MIN, robust=True, lower_tail=True)
        if best[w] < bar:
            return None, 0.0, ev, None
        return w, float(ev[w] / tot), ev, int(hit[w])

    def mean(self, w: int) -> "np.ndarray | None":
        """Средний вид ямы КАК ЕСТЬ (сумма средств, не ответ) — им место целит глаз и им же
        проецируется наверх; личность читается по членам, не по нему."""
        if self.n == 0 or int(w) >= self._cnt_w.size or self._cnt_w[int(w)] <= 0.0:
            return None
        return self._sum_w[int(w)] / self._cnt_w[int(w)]           # 42: из бегущих сумм

    def _rows(self) -> tuple:
        """(виды, их ямы) — согласованным срезом: буферы и число вырытого берутся одним кортежем, а рытьё публикует
        новый кортеж, только дописав виды (читать может другой поток — узнавание конвейера, пока быстрый путь
        роет)."""
        Vb, wb, _pb, k = self._buf
        k = min(int(k), int(Vb.shape[0]), int(wb.shape[0]))
        return Vb[:k], wb[:k]

    def portrait(self, w: int) -> "np.ndarray | None":
        """Портрет ямы для общего ядра — суперпозиция её видов (сумма СРЕДСТВ, не ответ), ДЕКОРРЕЛИРОВАННАЯ
        против средней вещи: наверх идёт то, чем эта вещь отличается от всего виденного. Это разделение
        образов (зубчатая извилина, один из трёх декорреляторов дома): виды букв делят общую форму
        спектра (cos ≈ 0.8 между разными буквами), и без вычитания среднего их узлы в ядре сцеплены так,
        что направленное ребро одной вещи читается у всех (мерено 09-06: все ямы отдавали одно слово,
        проекции > 1). Когда отличаться не от чего (одна яма), портрет есть сама суперпозиция."""
        w = int(w)
        if self.n == 0 or w >= self._cnt_w.size or self._cnt_w[w] <= 0.0:
            return None
        own = self._sum_w[w] / self._cnt_w[w]                      # 42: из бегущих сумм, не из двух копий хранилища
        n_rest = float(self._cnt_w.sum() - self._cnt_w[w])
        if n_rest <= 0.0:
            return _unit(own)
        return _unit(own - (self._sum_all - self._sum_w[w]) / n_rest)

    # ── ⓸ ночь ───────────────────────────────────────────────────────────────────────
    def night(self, factor: float = _DURABLE_REM_FACTOR, floor: float = _DURABLE_REM_FLOOR) -> list:
        """Прожитое ослабевает; яма ниже пола уходит вместе со своими видами. Наружу — ушедшие."""
        if self.where.shape[0] == 0:
            return []
        self.lived *= float(factor)
        gone = [int(w) for w in self.alive() if self.lived[w] < float(floor)]
        if gone:
            keep = ~np.isin(self.well, gone)
            self._buf = (self.V[keep], self.well[keep], self.pose[keep], int(keep.sum()))
            self.trace[gone] = 0.0
            self.lived[gone] = 0.0
            self._resum()
        return gone

    # ── переживает перезапуск ─────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {"band": self.band, "V": self.V.tolist(), "well": self.well.tolist(), "pose": self.pose.tolist(),
                "where": self.where.tolist(), "trace": self.trace.tolist(), "lived": self.lived.tolist(),
                "extent": self.extent.tolist(), "steps": self.steps.to_list()}   # норма шага — часть органа

    @classmethod
    def from_dict(cls, d: dict) -> "ThingField":
        t = cls(float(d["band"]))
        V = np.asarray(d.get("V") or [], dtype=np.float32)
        V = V if V.ndim == 2 else np.zeros((0, 0), dtype=np.float32)
        well = np.asarray(d.get("well") or [], dtype=np.int64)
        q = np.asarray(d.get("pose") or [], dtype=float)
        q = q if q.ndim == 2 and q.shape[0] == well.size else np.full((well.size, 3), np.nan)
        t._buf = (V, well, q, int(min(V.shape[0], well.size)))
        w = np.asarray(d.get("where") or [], dtype=float)
        t.where = w if w.ndim == 2 else np.zeros((0, 2), dtype=float)
        t.trace = np.asarray(d.get("trace") or [], dtype=float)
        t.lived = np.asarray(d.get("lived") or [], dtype=float)
        t.extent = np.asarray(d.get("extent") or [0.0] * t.lived.size, dtype=float)
        t.steps.restore(d.get("steps") or [])
        t._resum()
        return t
