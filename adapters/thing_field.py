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
  ⓸ НОЧЬ (`night`)    — прожитое ослабевает тем же законом, что у всех волновых органов дома
                        (`_DURABLE_REM_FACTOR`, `_DURABLE_REM_FLOOR`): яма, не пережитая снова, уходит.

⊗ ЧТО СНЕСЕНО (09-06, ревизия): `_thing_src`/`_thing_names` — словари как память; ближайший член по
  cos с голосом большинства и тай-брейком по индексу — альбом с вердиктом; прямые записи в
  `_durable_chunks` чужого ядра и `reset()` каждый кадр; суперпозиция, которую считали и не читали.
⚠ ПРЕ-РЕГИСТРАЦИЯ (до прогона): `identity_miss_probe` ⓐ при ε > 0 не ниже лучевого конца (β = ∞) и
  выше него на 0.45…0.9°; ⓓ (n видов) растёт быстрее; `whole_view` вид прибытия ≥ 79; `eye_probe` тракт
  81.8 · 84.8; `vision_loop` слово 10/10 через шестерёнку, а не словарь; новый судья
  `thing_continuity_probe`: та же вещь через кадры — одна яма, заменённая на том же месте — новая.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from core.belief_core import _DURABLE_REM_FACTOR, _DURABLE_REM_FLOOR
from core.phase_memory import adaptive_resonance_threshold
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

    __slots__ = ("band", "V", "well", "pose", "where", "trace", "lived", "extent", "steps")

    def __init__(self, band: float):
        self.band = float(band)                                   # полоса фовеи глаза, рад
        self.V = np.zeros((0, 0), dtype=np.float32)
        self.well = np.zeros(0, dtype=np.int64)
        self.pose = np.zeros((0, 3), dtype=float)                 # откуда увиден вид: x, y, курс тела в его одометрии (nan — не ведётся)
        self.where = np.zeros((0, 2), dtype=float)
        self.trace = np.zeros(0, dtype=float)
        self.lived = np.zeros(0, dtype=float)
        self.extent = np.zeros(0, dtype=float)                    # протяжённость файла, рад — что нашла клетка запуска
        self.steps: deque = deque(maxlen=_STEP_WINDOW)            # cos «вид → следующий вид той же ямы» — норма одного шага

    # ── счёт ─────────────────────────────────────────────────────────────────────────
    @property
    def n(self) -> int:
        return int(self.V.shape[0])

    @property
    def n_wells(self) -> int:
        """Живые ямы — те, у кого есть хоть один вид."""
        return int(np.unique(self.well).size) if self.n else 0

    def alive(self) -> np.ndarray:
        return np.unique(self.well) if self.n else np.zeros(0, dtype=np.int64)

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
        fin = np.isfinite(self.where).all(axis=1)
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
        if self.V.shape[1] != D:
            if self.n:
                raise ValueError(f"вид шириной {D} в ядро шириной {self.V.shape[1]}")
            self.V = np.zeros((0, D), dtype=np.float32)
        if same is None or int(same) >= self.where.shape[0]:
            same = int(self.where.shape[0])
            self.where = np.vstack([self.where, np.full((1, 2), np.nan)])
            self.trace = np.append(self.trace, 0.0)
            self.lived = np.append(self.lived, 0.0)
            self.extent = np.append(self.extent, 0.0)
        # ⊙ НОРМА ОДНОГО ШАГА меряется на себе: вид, легший в ту же яму, что и ПОСЛЕДНИЙ вид органа
        #   (непрерывность во времени — следующий кадр места, следующая фиксация осмотра), отстоит от него
        #   на один шаг вещи; его cos к предшественнику и есть образец «та же, шагом позже»
        last = self.V[-1] if self.n and int(self.well[-1]) == int(same) else None
        for v in vs:
            if last is not None:
                self.steps.append(float(last @ v))
            last = v
        self.V = np.vstack([self.V, np.stack(vs)])
        self.well = np.append(self.well, np.full(len(vs), same, dtype=np.int64))
        q = np.full(3, np.nan) if pose is None else np.asarray(pose, dtype=float).ravel()[:3]
        self.pose = np.vstack([self.pose, np.tile(q, (len(vs), 1))])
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
            sims = V[idx] @ x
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
        bar = adaptive_resonance_threshold(np.asarray(self.steps if steps is None else steps, dtype=float),
                                           sigma_k=2.0 * 1.4826,
                                           min_samples=_STEP_MIN, robust=True, lower_tail=True)
        if best[w] < bar:
            return None, 0.0, ev, None
        return w, float(ev[w] / tot), ev, int(hit[w])

    def mean(self, w: int) -> "np.ndarray | None":
        """Средний вид ямы КАК ЕСТЬ (сумма средств, не ответ) — им место целит глаз и им же
        проецируется наверх; личность читается по членам, не по нему."""
        if self.n == 0:
            return None
        V, well = self._rows()
        sel = well == int(w)
        return V[sel].mean(axis=0) if sel.any() else None

    def _rows(self) -> tuple:
        """(виды, их ямы) — согласованным срезом. Рытьё переприсваивает `V` и `well` по очереди и дописывает в
        конец, а читать их может другой поток (медленный путь конвейера — портрет, пока быстрый роет):
        общая длина обоих и есть то, что уже вырыто целиком."""
        V, well = self.V, self.well
        k = min(int(V.shape[0]), int(well.size))
        return V[:k], well[:k]

    def portrait(self, w: int) -> "np.ndarray | None":
        """Портрет ямы для общего ядра — суперпозиция её видов (сумма СРЕДСТВ, не ответ), ДЕКОРРЕЛИРОВАННАЯ
        против средней вещи: наверх идёт то, чем эта вещь отличается от всего виденного. Это разделение
        образов (зубчатая извилина, один из трёх декорреляторов дома): виды букв делят общую форму
        спектра (cos ≈ 0.8 между разными буквами), и без вычитания среднего их узлы в ядре сцеплены так,
        что направленное ребро одной вещи читается у всех (мерено 09-06: все ямы отдавали одно слово,
        проекции > 1). Когда отличаться не от чего (одна яма), портрет есть сама суперпозиция."""
        if self.n == 0:
            return None
        V, well = self._rows()
        sel = well == int(w)
        if not sel.any():
            return None
        own = V[sel].mean(axis=0)
        rest = ~sel
        if not rest.any():
            return _unit(own)
        return _unit(own - V[rest].mean(axis=0))

    # ── ⓸ ночь ───────────────────────────────────────────────────────────────────────
    def night(self, factor: float = _DURABLE_REM_FACTOR, floor: float = _DURABLE_REM_FLOOR) -> list:
        """Прожитое ослабевает; яма ниже пола уходит вместе со своими видами. Наружу — ушедшие."""
        if self.where.shape[0] == 0:
            return []
        self.lived *= float(factor)
        gone = [int(w) for w in self.alive() if self.lived[w] < float(floor)]
        if gone:
            keep = ~np.isin(self.well, gone)
            self.V, self.well, self.pose = self.V[keep], self.well[keep], self.pose[keep]
            self.trace[gone] = 0.0
            self.lived[gone] = 0.0
        return gone

    # ── переживает перезапуск ─────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        return {"band": self.band, "V": self.V.tolist(), "well": self.well.tolist(), "pose": self.pose.tolist(),
                "where": self.where.tolist(), "trace": self.trace.tolist(), "lived": self.lived.tolist(),
                "extent": self.extent.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "ThingField":
        t = cls(float(d.get("band", 0.0)))
        V = np.asarray(d.get("V") or [], dtype=np.float32)
        t.V = V if V.ndim == 2 else np.zeros((0, 0), dtype=np.float32)
        t.well = np.asarray(d.get("well") or [], dtype=np.int64)
        q = np.asarray(d.get("pose") or [], dtype=float)
        t.pose = q if q.ndim == 2 and q.shape[0] == t.well.size else np.full((t.well.size, 3), np.nan)
        w = np.asarray(d.get("where") or [], dtype=float)
        t.where = w if w.ndim == 2 else np.zeros((0, 2), dtype=float)
        t.trace = np.asarray(d.get("trace") or [], dtype=float)
        t.lived = np.asarray(d.get("lived") or [], dtype=float)
        t.extent = np.asarray(d.get("extent") or [0.0] * t.lived.size, dtype=float)
        return t
