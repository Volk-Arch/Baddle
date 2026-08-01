"""VideoStream — vision as a continuous predictive STREAM, not discrete frames.

`feed_image` sees ONE frame. Real vision is a flow: предсказали → кадр → сравнили с ожиданием →
ошибка предсказания → скорректировали прогноз (active inference во времени, Фристон). VideoStream
drives that loop over a frame sequence — the way `process/radio` feeds audio: each frame goes
through `feed_visual_field` (saccade + recognise + close the loop + followed_by), the substrate
predicts the next view, so an UNexpected frame (a scene cut, a cyclist from a corner) spikes
prediction error → the loudest concept steals FOCUS. Reuses feed_visual_field per frame — the
stream only sequences time, no new recogniser.

Probe-first (`spatial_probe`, continuous-vision probe): predictable stream → prediction error 0,
the unexpected transition → spike; navigation/space already reuse belief_core + grid. The
integration WINDOW (how many frames fold into one judgement) is the magno/parvo tempo: short =
fast reaction to small motion, long = accumulate non-urgent change, deeper (Igor: 50ms cat /
200-300ms human — a window, NOT compute latency).
"""
from __future__ import annotations

from typing import Iterable, Optional

import os
import numpy as np


def _grey(a):
    """RGB → серый. ОДНО определение живёт в сетчатке (`phase_visual.grey`) — яркость есть её
    канал наравне с полем и цветооппонентностью. Имя оставлено: им зовут из двух десятков мест.

    ⚠ Импорт ЛЕНИВЫЙ намеренно: `phase_visual` тянет torch, а хост CARLA живёт на окружении БЕЗ
    него, и модульный импорт убил бы его на старте (регресс 07-30, полдня незамеченным)."""
    from adapters.phase_visual import grey as _g
    return _g(a)


def _block_max(sem, hw):
    """В опорную сетку МАКСИМУМОМ по блоку — для МЕТОК и для БЛИЗОСТИ. Не средним.

    ⊙⊙⊙⊙ ДЛЯ ГЛУБИНЫ ЭТО ФИЗИКА, А НЕ ОСТОРОЖНОСТЬ, и она меряна. Area-mean — правильная оптика
    для ЯРКОСТИ (камера и правда усредняет свет по площади сенсельки), но для ДАЛЬНОСТИ он врёт
    на границе окклюзии: усреднив столб и дорогу за ним, он выдумывает поверхность на
    промежуточной дальности — которой нет ни там, ни там. Проверено исходом: поле, собранное на
    усреднённой глубине, дало 2 → 106 съездов на сиде 1. Максимум близости = БЛИЖАЙШАЯ
    поверхность блока, то есть «сенселька, увидевшая препятствие, докладывает препятствие».

    ⊙ Для МЕТОК то же правило и по той же форме. Усреднять их нельзя тем более: между «дорогой»
    (1) и «пешеходом» (3) нет середины, area-mean выдал бы 2 — «красную стену» — там, где её нет.
    Ближайший сосед тоже не годится: редкие классы (красный ~1% кадра, пешеход) он выбивает
    децимацией, а это ровно та дыра, из-за которой редкий класс и не выучивается.
    Метки упорядочены по возрастанию критичности (0 прочее · 1 асфальт · 2 стоп-линия при
    красном · 3 пешеход), поэтому максимум = «худшее, что тут есть».
    ⇒ Обе величины сводит ОДНО правило: **блок, в котором есть опасность, ЕСТЬ опасный блок**,
    и ошибается оно в безопасную сторону — расширяет редкое и близкое, а не стирает.

    ⚠ Форма входа решает: совпали — вернуть как есть (при 256 это тождество)."""
    a = np.asarray(sem)
    H, W = a.shape[0], a.shape[1]
    th, tw = int(hw[0]), int(hw[1])
    if (H, W) == (th, tw):
        return a
    sy, sx = max(1, H // th), max(1, W // tw)
    h, w = th * sy, tw * sx
    return a[:h, :w].reshape(th, sy, tw, sx).max(1).max(2).astype(a.dtype)


def _egomotion(a, b) -> "tuple[int, int]":
    """Global frame shift of b relative to a (dx, dy) via phase correlation — the viewpoint's own
    motion between frames (optical flow's global component), no cv2. Drives path integration: as I
    move, the world slides opposite, and the grid shifts to keep static objects world-stable."""
    # ⊙⊙⊙⊙ ОЦЕНКА ЭГОДВИЖЕНИЯ — НА ОПОРНОЙ СЕТКЕ, и точность при этом НЕ ТЕРЯЕТСЯ: все её
    # потребители живут либо в единицах окна (оно теперь на этой же сетке), либо в НОРМИРОВАННЫХ
    # долях (`_spatial.shift(dx/w)`, вергенция вокселя `2·dx/w`). Найти пик с точностью до пикселя
    # ИСТОЧНИКА значило бы купить разрешение, которое некому получить, — и заплатить за него тремя
    # преобразованиями Фурье по полному кадру плюс двумя полнокадровыми переводами в серый.
    from adapters.phase_visual import look as _looke
    _w0 = np.shape(a)[1]
    a = _looke(a).grey
    b = _looke(b).grey
    h, w = a.shape
    _back = _w0 / max(w, 1)                          # ответ возвращается в пикселях ИСТОЧНИКА
    # ⊙ ТРИ ПРЕОБРАЗОВАНИЯ ФУРЬЕ ПО ПОЛНОМУ КАДРУ РАДИ ДВУХ ЦЕЛЫХ ЧИСЕЛ. Величина на выходе —
    # положение пика, то есть (dx, dy) в пикселях; numpy считал это 54 мс при 1024×576.
    # ⚠ Точность не приносится в жертву: то же float64, тот же закон, пик СОВПАДАЕТ.
    import torch
    from adapters.phase_visual import _resolve_device
    dev = _resolve_device()
    A = torch.fft.fft2(torch.as_tensor(a, dtype=torch.float64, device=dev))
    B = torch.fft.fft2(torch.as_tensor(b, dtype=torch.float64, device=dev))
    R = A * B.conj()
    R = R / (R.abs() + 1e-9)
    r = torch.fft.ifft2(R).real
    _i = int(r.argmax())
    pk = (_i // w, _i % w)
    dy = pk[0] - (h if pk[0] > h // 2 else 0)
    dx = pk[1] - (w if pk[1] > w // 2 else 0)
    return int(round(dx * _back)), int(round(dy * _back))


_LOOM_BINS: dict = {}                                # radial bin membership per frame shape (frame-independent)


def _looming(prev, cur, nb: int = 40) -> int:
    """Radial expansion between frames — an object growing from the centre (приближение = угроза).
    The radial intensity profile is cross-correlated: an OUTWARD shift = the object's border moved
    out = it's getting closer. Returns the shift in bins (>0 approach, <0 recede), no cv2 — the
    innate looming detector of the magno path (a thing flying AT you → startle before you name it).
    The radial histogram is a cached bin-index ⊕ np.bincount, not a per-bin Python loop (Δ=0)."""
    def profile(f):
        # ⊙⊙⊙⊙ ВЕЛИЧИНА ОТСЮДА — СДВИГ В СОРОКА РАДИАЛЬНЫХ КОРЗИНАХ, и на полном кадре он считался
        # с 590 тыс. отсчётов вместо 37 тыс. Сорок корзин не становятся точнее от шестнадцатикратной
        # выборки — они становятся дороже: 21 мс тонкого тика (`vision_scaling_probe`, ×26).
        from adapters.phase_visual import look as _look
        g = _look(f).grey
        h, w = g.shape
        cache = _LOOM_BINS.get((h, w, nb))
        if cache is None:                            # rad/bins depend only on shape → build once per shape
            y, x = np.mgrid[0:h, 0:w]
            rad = np.sqrt((x - w / 2.0) ** 2 + (y - h / 2.0) ** 2)
            bins = np.linspace(0, rad.max(), nb + 1)
            idx = np.searchsorted(bins, rad.ravel(), side="right") - 1   # bins[i]<=r<bins[i+1]; r==max excluded
            valid = (idx >= 0) & (idx < nb)
            iv = idx[valid]
            cnt = np.bincount(iv, minlength=nb).astype(float)
            cache = (iv, valid, np.where(cnt > 0, cnt, 1.0), cnt > 0)
            _LOOM_BINS[(h, w, nb)] = cache
        iv, valid, cnt_safe, nz = cache
        s = np.bincount(iv, weights=np.abs(g).ravel()[valid], minlength=nb)
        pr = np.where(nz, s / cnt_safe, 0.0)         # per-bin mean = Σ/count (identical to g[m].mean())
        return pr - pr.mean()
    pp, pc = profile(prev), profile(cur)
    xc = np.correlate(pc, pp, mode="full")
    pk = int(np.argmax(xc))
    off = 0.0
    if 0 < pk < len(xc) - 1:                          # parabolic sub-bin peak → fractional shift
        d = xc[pk - 1] - 2 * xc[pk] + xc[pk + 1]
        off = 0.5 * (xc[pk - 1] - xc[pk + 1]) / d if abs(d) > 1e-9 else 0.0
    return float(pk + off - (nb - 1))


def _earned_disparity(left, right, with_conf: bool = False, gaze=None):
    """ЗАРАБОТАННАЯ ГЛУБИНА — два источника, построенные из РАЗНОГО, сложенные точностью.

    Ни один канал не годится один. Мерено на `carla_traffic_1024`, всё в ДИСПАРИТЕТЕ (px) — в той
    величине, которую канал и производит, а не в метрах, которых у субстрата нет ни в одном органе:

      размах диспаритета в окне   фаза   плоскость   сшивка
      0-0.5  (ровное, далёкое)    0.45     1.84       0.47
      1.5-4  (дорога под колёсами) 1.21     0.19       0.17
      >4                          1.58     0.56       0.42
      ранговое согласие с истиной 0.858    0.844      0.915

    Сшивка нигде не хуже лучшего из двух и в двух корзинах лучше обоих, а по ПОРЯДКУ — то, чем
    живут `ground_domain` (медианы строк) и `_depth_segments` (разрывы) — обгоняет обе составляющие.

    ⊙⊙ Почему они дополняют друг друга — механизм, а не удача. Фазу губит РАЗМАХ ДИСПАРИТЕТА внутри
    огибающей: наклонная дорога уходит из-под колёс быстрее, чем габор успевает её проинтегрировать.
    Плоскость там точна ровно потому, что этот наклон и есть её модель. А на ровном и далёком всё
    наоборот: плоскости не на что опереться (пикселем «пола» может быть что угодно), а фазе там
    привольно. Ошибки антикоррелированы — как и должно быть у источников из разного.

    ⊙⊙⊙ Веса — ОТНОСИТЕЛЬНАЯ ТОЧНОСТЬ каждого про себя, ничего не подглядывая:
      · у стерео — КОГЕРЕНТНОСТЬ², и она заслужена замером: по её перцентилям ошибка фазы идёт
        1.45 → 0.48 px от нижней четверти к верхней десятине. Блок-матчинг так не умеет вовсе —
        он всегда отвечает;
      · у плоскости — `(y−y₀)²`, потому что ошибка горизонта `δ` даёт относительную `δ/(y−y₀)`:
        под колёсами уверена, у горизонта молчит. ⚠ Первая версия дала ей ПОСТОЯННУЮ точность и
        сшивка провалилась именно там, где плоскость врёт (1.65 против 0.45 у фазы одной).
    ⚠ НЕ усреднение: усреднение гасит именно то, чем каналы различаются. И не циркулярно — горизонт
    берётся геометрией (камера смотрит горизонтально), а не из глубины, которой судим.

    ⊙ Пол определяет СТЕРЕО: плоскость говорит лишь КАК ДАЛЕКО, а ЧТО здесь пол — вопрос к каналу,
    который видит вещи. Иначе плоскость подтверждала бы сама себя.

    ⚠ ЧИСЛО АДРЕСА ПЕРЕ-СНЯТО НА 300 КАДРАХ: 1.037 у органа против 0.948 у ДАРОВОЙ глубины и 0.931
    у блок-матчинга. Прежние 1.257 против 0.954 были на 88 парах — часть отрыва съела малая выборка.
    ⇒ Честно: орган ОБГОНЯЕТ блок и держится ВРОВЕНЬ с даровой, а не превосходит её.
    ⚠⚠ И конфаунд, который по этим данным не отделить: у органа масок БОЛЬШЕ (482 против 465), а пар
    МЕНЬШЕ (162 против 234) — в пару входит лишь то, у чего нашёлся пространственный преемник, так что
    его выборка более отобрана. Устойчивые маски дают более лёгкую «ту же вещь» по построению.

    ⊗ И ГОРИЗОНТ ПО `ground_domain` СУДИТЬ ЭТИМ НЕЛЬЗЯ. Он ищет «первые две подряд строки, где
    медиана выросла», то есть на ШУМНОМ поле срабатывает почти сразу от случайных колебаний: на
    истинной глубине даёт строку 5 из 576 («проезжая область — весь кадр, включая небо»), на
    блок-матчинге 47, на органе 124. Геометрический горизонт при этом 288, и ближе всех к нему
    именно ОРГАН. Мерка наказывает ЧИСТОТУ поля, а не ошибку — тот же орган, про который отдельно
    мерено, что горизонта он не находит вовсе (строка 8 против геометрических 72).

    ⚠⚠ ДВА ПОЛЯ, ДВА ВОПРОСА — и это не украшение, а замер. Сшитое поле годится для ДАЛЬНОСТИ и
    НЕПРИГОДНО для границ: с вергенцией оно становится настолько гладким, что `_depth_segments`
    не находит на нём ничего (0 масок, 67% пустых кадров, IoU 0.000). Фигура-фон должна читать
    ОСТАТОК `фаза − плоскость` — ноль на дороге, велик на том, что над ней стоит, — и он даёт
    0.146 вровень с блок-матчингом (0.169). Принцип этого и требует: «не смешивать в один ответ,
    держать оба и печатать атрибуцию».
    ⚠ И поправка к собственному замеру: «маски блок-матчинга не пересекаются с предметами вовсе»
    (IoU 0.000) было артефактом РАССОГЛАСОВАННОГО ЭТАЛОНА — я сверял маски `_depth_segments` с
    фигурой-фоном `ground_domain`, а это разные определения предмета, расходящиеся вдвое даже на
    идеальных данных. С согласованным эталоном (те же маски на истине) блок даёт 0.169.

    → карта диспаритета в пикселях сетчатки (больше = ближе), либо (карта, уверенность)."""
    from adapters.phase_visual import eye_h, baseline
    from process.affordance_field import ground_domain
    # ⊙⊙ ПЛОСКОСТЬ ВХОДИТ ДВАЖДЫ, И ЭТО РАЗНЫЕ РОЛИ. Сперва как ВЕРГЕНЦИЯ — предсказанное поле, от
    # которого фаза меряет ОСТАТОК (и потому ей хватает тонкой октавы); потом как ВТОРОЙ ГОЛОС в
    # сшивке — там, где остаток сам ненадёжен. Первое снимает диапазон, второе — неуверенность.
    # ⊗ А ТРЕТЬИМ ЗДЕСЬ СТОЯЛ ВЕСЬ КАСКАД БЕЗ ПРИОРА, и из него брались только `.shape` да проверка
    # на None. Три октавы, оба глаза — ради величины, которую даёт сам кадр. Вестиж схемы «каскад,
    # потом уточнение», пережившей переход на вергенцию: с приором грубые октавы не читаются вовсе,
    # а этот вызов считал их полностью и выбрасывал. Снят вместе с холостыми октавами ниже:
    # **164 → 64 мс, карта БИТ В БИТ** (10 кадров `carla_traffic_1024`, кадр 256×144, сетчатка 256,
    # против b301e6f; повторить — `scratchpad/depth_gate.py`).
    # ⊙ Горизонт — геометрия КАДРА (камера смотрит горизонтально), а не форма чужого выхода.
    # ⊙⊙ И СШИВКА ИДЁТ ТАМ ЖЕ, ГДЕ ПОСЧИТАНО ПОЛЕ. Всё ниже поэлементно на кадре источника: при
    # 1024×576 это десяток проходов по 590 тыс. отсчётов, и на CPU они стоили больше самой оценки
    # фазы. Информации в них не прибавляется ни на бит — только ширина шины.
    import torch
    _dev = _ph_adapter().device
    src = np.asarray(left)
    H, W = src.shape[0], src.shape[1]
    dy = (torch.arange(H, dtype=torch.float64, device=_dev) - 0.5 * H).clamp_min(0.0)[:, None] \
        * torch.ones((1, W), dtype=torch.float64, device=_dev)
    got = _phase_field(left, right, gaze=gaze, prior=baseline() * dy / max(eye_h(), 1e-6))
    if got is None:
        return None
    d_st, coh = got
    # ⊙⊙ ПЛОСКОСТЬ В ДИСПАРИТЕТЕ — это НОМЕР СТРОКИ. `Z = h·f/(y−y₀)` и `d = f·b/Z` дают
    # `d = b·(y−y₀)/h`: ФОКУС СОКРАЩАЕТСЯ. Ни метров, ни поля зрения, ни фокусного — база, высота
    # глаза и строка. Самая дешёвая глубина, какая бывает, и стоит она ровно там, где дороже всего
    # ошибиться: под колёсами.
    dy = dy[:d_st.shape[0], :d_st.shape[1]]
    d_pl = baseline() * dy / max(eye_h(), 1e-6)
    # ⊙ Пол ищется на CPU: `ground_domain` — общий орган поля, и он обязан оставаться без torch,
    # потому что тот же модуль читает хост CARLA на venv без него. Снимается одна карта, наверх
    # уходит одна маска.
    y0s, _lo, exs, gas, _m = ground_domain(d_st.cpu().numpy())
    floor = torch.zeros(d_st.shape, dtype=torch.bool, device=_dev)
    floor[y0s:, :] = torch.as_tensor(exs <= gas, device=_dev)
    # ⚠ Пороги ниже — не выбраны, а ИЗМЕРЕНЫ: 0.48 px это ошибка фазы в верхней десятине по
    # когерентности, 3.6 строки — неточность горизонта из σ наклона 0.40° (обе цифры сняты сегодня).
    p_st = (coh / coh.max().clamp_min(1e-9)) ** 2 / (0.48 ** 2)
    sig_pl = (baseline() * 3.6 / max(eye_h(), 1e-6)) * (3.6 / dy.clamp_min(1e-6)).clamp_min(1.0)
    p_pl = torch.where(floor, 1.0 / sig_pl.clamp_min(1e-6) ** 2, torch.zeros_like(sig_pl))
    d = (p_st * d_st + p_pl * d_pl) / (p_st + p_pl).clamp_min(1e-12)
    if not with_conf:
        return d.cpu().numpy()
    # ⊙ УВЕРЕННОСТЬ СШИВКИ — не сумма голосов, а СОГЛАСИЕ: два источника, указывающие на одно,
    # подтверждают друг друга; расходящиеся сообщают, что здесь субстрат не знает. Принцип записан
    # в `docs/principles.md` ДО этой, третьей его реализации.
    agree = 1.0 / (1.0 + (d_st - d_pl).abs() * torch.minimum(p_st, p_pl).sqrt())
    conf = torch.where(p_pl > 0, agree, coh / coh.max().clamp_min(1e-9))
    return d.cpu().numpy(), conf.cpu().numpy()


from adapters.phase_visual import box_filter as _box  # noqa: E402  — общий, см. там


def _up(t, size):
    """Билинейный подъём — то же, что делал `scipy.ndimage.zoom(order=1)`. У scipy при
    `grid_mode=False` крайние отсчёты закреплены, а это в точности `align_corners=True`
    (сверено на подъёме ×4: max|Δ| = 1.4e-14). ⚠ Поднимать так можно только ГЛАДКУЮ величину —
    диспаритет, согласие, точность; комплексный отклик нельзя, и его здесь и не поднимают."""
    import torch.nn.functional as F
    return F.interpolate(t[None, None], size=(int(size[0]), int(size[1])),
                         mode="bilinear", align_corners=True)[0, 0]


def _ph_adapter():
    """Банк на процесс один — глаз один. Заводится лениво и НЕ на импорте модуля: `process/video`
    достижим с хоста CARLA, а тот живёт на venv без torch."""
    global _PH_ADAPTER
    if _PH_ADAPTER is None:
        from adapters.phase_visual import default_adapter
        _PH_ADAPTER = default_adapter()
    return _PH_ADAPTER


def _phase_disparity(left, right, with_conf: bool = False, prior=None, gaze=None):
    """КРАЙ ОРГАНА для numpy-потребителей — проб и соперника в гейте. Поле снимается с устройства
    ЗДЕСЬ и только здесь: внутри субстрата его снимать незачем, `_earned_disparity` сшивает поле с
    плоскостью прямо там, где оно посчитано."""
    got = _phase_field(left, right, prior=prior, gaze=gaze)
    if got is None:
        return None
    d, conf = got[0].cpu().numpy(), got[1].cpu().numpy()
    return (d, conf) if with_conf else d


def _phase_field(left, right, prior=None, gaze=None):
    """СТЕРЕО КАК РАЗНОСТЬ ФАЗ — то, чем меряет глубину V1, а не перебор сдвигов.

    Бинокулярные простые клетки — это габоры с фазовым сдвигом между глазами: глубина читается из
    ТОГО ЖЕ банка, которым читается всё остальное, а не отдельной машинерией. Сдвиг `d` меняет фазу
    канала на `Δφ = 2π·f·cosθ·d` (несущая `_gabor` идёт по `x_t = x·cosθ + y·sinθ`), значит

        d = Δφ / (2π·f·cosθ)

    и это НЕПРЕРЫВНАЯ величина. Отсюда всё, что у блок-матчинга приходилось чинить, просто не
    возникает: субпиксель получается по построению (гиперакуитет: человек различает диспаритет
    втрое-впятеро тоньше шага собственных рецепторов), окно агрегации — это огибающая габора и она
    масштабно согласована, а поиска нет вовсе.

    ⊙⊙ ДИАПАЗОН БЕРЁТ КАСКАД, а не длина перебора: канал однозначен внутри полуволны, поэтому
    грубая октава кладёт грубую оценку широко, тонкие уточняют невязку. При 1024 (s=4) грубая
    (0.05 цикл/px банка) держит ±40 px сетчатки — то есть всё ближе 1.5 м.
    ⚠ Читать это стало возможно только с постоянной добротностью: при прежней σ=3 у грубой октавы
    было 0.6 цикла под огибающей, то есть фазы у неё не было вовсе, и каскад стартовал бы с мусора.

    ⊙⊙⊙ И УВЕРЕННОСТЬ ЗДЕСЬ — ФИЗИКА, А НЕ ДОБАВЛЕННАЯ ПРОВЕРКА. Бинокулярная когерентность
    `|L·conj(R)| / (|L|·|R|)` падает там, где глаза видят РАЗНОЕ — то есть в полузакрытой зоне у
    края предмета, где сопоставлять нечего в принципе. Блок-матчинг там молча возвращает фон и
    выдаёт его за глубину (мерено: +30% у границы, ореол в полокна). Фаза вместо этого говорит
    «не знаю». Это тот же принцип «согласие двух источников есть уверенность», но на уровне пикселя.

    → (диспаритет, когерентность) ТЕНЗОРАМИ на устройстве банка, в пикселях СЕТЧАТКИ (больше =
    ближе). Поле не снимается: следующий этаж читает его там же."""
    import torch
    import torch.nn.functional as F
    from adapters.phase_visual import scale
    ad = _ph_adapter()
    _L, _R = np.asarray(left), np.asarray(right)
    if _L.shape != _R.shape or _L.size == 0:
        return None
    # ⚠⚠⚠ УМЕНЬШЕНИЕ — УСРЕДНЕНИЕМ ПО ПЛОЩАДИ, НЕ `zoom`. Здесь решается судьба всего органа.
    # Билинейное уменьшение НЕ антиалиасное, а два глаза уменьшаются НЕЗАВИСИМО — дробный сдвиг
    # между ними искажается по-разному ЕЩЁ ДО того, как считается фаза, то есть уничтожается ровно
    # та величина, ради которой фаза и берётся. Мерено: с `zoom` сдвиг 0.5 px не читался вовсе, а
    # на сцене ошибка стояла 18-36% при 1-8% у блок-матчинга, и — вывернуто — была ХУЖЕ ВСЕГО на
    # ОДНОРОДНОЙ глубине, потому что однородное это далёкое, где диспаритет мал и субпиксельная
    # порча съедает его целиком. Усреднение по площади — честный низкочастотный фильтр (то же, что
    # `carla_host._to_retina` объявляет оптикой камеры), и субпиксельный сдвиг он сохраняет.
    # ⊙ Уменьшать при этом НУЖНО: диапазон однозначности грубой октавы это ±2 её пикселя, то есть
    # `2·k_oct·s` пикселей сетчатки. Без `s` он падает вчетверо (±10 px вместо ±40 при 1024) — и
    # ближняя зона, ради которой всё затевалось, уходит за предел.
    # ⊙ ЯРКОСТЬ И УМЕНЬШЕНИЕ — ОДИН ПРОХОД. Порознь это два обхода кадра 1024×576×3 на каждый глаз
    # (9.4 мс против 2.0), а величина ровно та же: усреднение по цвету и по блоку равновесно, так
    # что расходится только порядок сложения — 5.7e-14.
    s = scale()
    _k = max(1, int(round(s))) if s > 1.0 else 1

    def _lum(a):
        a = np.asarray(a, dtype=float)
        if _k > 1:
            _h, _w = a.shape[0] // _k * _k, a.shape[1] // _k * _k
            b = a[:_h, :_w].reshape((_h // _k, _k, _w // _k, _k) + a.shape[2:])
            return b.mean((1, 3, 4)) if b.ndim == 5 else b.mean((1, 3))
        return _grey(a)

    L, R = _lum(_L), _lum(_R)
    if _k > 1:
        s = float(_k)
    # ⚠ ОБЩАЯ НОРМИРОВКА НА ПАРУ. Нормируй каждый глаз своим средним и своим разбросом — и разница
    # экспозиции между ними сама станет разностью фаз. Оба глаза смотрят на одну сцену, поэтому
    # статистика у них одна по построению; расходиться ей позволять нельзя.
    m = 0.5 * (float(L.mean()) + float(R.mean()))
    sd = float(np.sqrt(0.5 * (L.var() + R.var())))
    if sd < 1e-9:
        return None
    Ln, Rn = (L - m) / sd, (R - m) / sd
    n_or = ad.n_orientations
    th = np.pi * np.arange(n_or) / n_or
    ct = np.cos(th)
    # ⊙⊙⊙ ВЕРГЕНЦИЯ: каскад стартует не с НУЛЯ, а с ПРЕДСКАЗАННОГО поля. Глаз сводится на предмет,
    # ставя его в ноль диспаритета, и меряет ОСТАТОК — а остаток мал, значит грубая октава с её
    # широкой огибающей не нужна, и вместе с ней уходит проблема градиента: губит фазу именно
    # размах диспаритета ВНУТРИ огибающей, а у тонкой она мала. Грубая нужна была только ради
    # диапазона, а с приором диапазона не требуется.
    _dev = ad.device
    if prior is not None:
        pr = torch.as_tensor(prior, dtype=torch.float64, device=_dev)
        if s > 1.0:
            _k = int(round(s)); _h, _w = pr.shape[0] // _k * _k, pr.shape[1] // _k * _k
            pr = pr[:_h, :_w].reshape(_h // _k, _k, _w // _k, _k).mean((1, 3)) / s
        d = pr[:Ln.shape[0], :Ln.shape[1]].clone()
    else:
        d = torch.zeros(Ln.shape, dtype=torch.float64, device=_dev)
    conf = torch.zeros_like(d)
    prec = torch.zeros_like(d)  # накопленная точность — ею октавы и складываются
    # ⊙⊙⊙ С ПРИОРОМ РАБОТАЕТ ОДНА ТОНКАЯ ОКТАВА. Грубые нужны были ТОЛЬКО ради диапазона: их
    # широкая огибающая тянет ±40 px, но она же и губит оценку — фазу ломает размах диспаритета
    # ВНУТРИ огибающей, а наклонная дорога уходит из-под колёс быстрее, чем габор её усредняет.
    # Приор диапазон снимает, и тогда достаточно тонкой, у которой огибающая мала. Мерено на
    # `carla_traffic_1024` (размах диспаритета в окне / ошибка px):
    #                        каскад из трёх   тонкая с нуля   ТОНКАЯ ОТ ПЛОСКОСТИ
    #   0-0.5                     0.45            0.40              0.40
    #   1.5-4                     1.21            6.87 (развал)     0.99
    #   >4                        1.58            2.26              1.06
    #   ранговое согласие         0.858           0.243             0.912
    # ⇒ одна октава с приором обгоняет весь каскад, и две трети свёрток для стерео не считаются.
    # ⊙ И СЧИТАЮТСЯ ТОЛЬКО ТЕ, ЧТО БУДУТ ПРОЧИТАНЫ. `_bank_octaves` гонит банк по всем октавам —
    # с приором две из трёх уходили в мусор сразу после свёртки (5.4 → 2.5 мс на глаз).
    _octs = [len(ad.freqs) - 1] if prior is not None else list(range(len(ad.freqs)))
    zl = {fi: ad._one_octave(Ln, ad._oct_k[fi]) for fi in _octs}
    zr = {fi: ad._one_octave(Rn, ad._oct_k[fi]) for fi in _octs}
    for fi in _octs:
        f = ad.freqs[fi]
        a, b = zl[fi], zr[fi]
        if a is None or b is None:
            continue
        # ⊙⊙⊙ ВОСЕМЬ ОРИЕНТАЦИЙ — ЭТО ОСЬ ТЕНЗОРА, А НЕ ЦИКЛ. Банк уже отдаёт их одним батчем на
        # устройстве; здесь отклик снимался на CPU (`.cpu().numpy()`) и восемь раз обходился
        # питоном — `np.angle` и `uniform_filter` по одной ориентации за раз. Болезнь та же, что у
        # float64 в банке: платили не за физику, а за ФОРМУ ЗАПИСИ. Всё в этом блоке поэлементно,
        # кроме окна, а окно разделимо — так что перенос дословный, без единой правки закона.
        A = torch.complex(a[:n_or], a[n_or:])
        B = torch.complex(b[:n_or], b[n_or:])
        # ⚠⚠ ФАЗА СЧИТАЕТСЯ НА СОБСТВЕННОЙ ВЫБОРКЕ ОКТАВЫ, а поднимается уже ДИСПАРИТЕТ.
        # Поднимать комплексный отклик нельзя: при своей выборке он крутится с периодом 1/_ref_f ≈
        # 4 отсчёта, и линейная интерполяция такого сигнала — алиасинг, после которого фаза
        # бессмысленна. Мерено: так пол давал 39% против 1% у блок-матчинга. Диспаритет же —
        # величина ГЛАДКАЯ, и его перенос между сетками честен.
        # ⊙ Билинейный подъём — тот же, что делал `scipy.ndimage.zoom(order=1)`: у него при
        # `grid_mode=False` крайние отсчёты закреплены, то есть ровно `align_corners=True`
        # (сверено: max|Δ| 1.4e-14 на подъёме ×4). Только теперь он идёт на устройстве.
        hs, ws = A.shape[-2], A.shape[-1]
        dpt = d if (hs, ws) == tuple(d.shape) else _up(d, (hs, ws))
        # ⊙⊙⊙ ЧАСТОТА БЕРЁТСЯ ИЗМЕРЕННАЯ, А НЕ ЗАЯВЛЕННАЯ. `d = Δφ/k` верно только если `k` —
        # тот наклон фазы, который на самом деле есть в этом месте; у габора это МГНОВЕННАЯ
        # частота `∂φ/∂x = Im(∂A/∂x · conj(A))/|A|²`, и она отличается от несущей, потому что
        # зависит от содержимого. Деление на номинальную давало ровный недобор 11-29% на
        # известном сдвиге — то есть ошибку не в сцене, а в допущении о собственном приборе.
        # ⊙ И один поставленный руками множитель при этом уходит: локальная частота УЖЕ несёт
        # горизонтальную проекцию ориентации, так что отдельный `cos²θ` не нужен. Вес — это
        # точность, а у оценки сдвига по фазе она идёт как `частота²` (Крамер-Рао), поэтому
        # канал с малой горизонтальной частотой гасит себя сам, без отдельного условия.
        # ⚠ ПРИРАЩЕНИЕ ФАЗЫ НА ОТСЧЁТ, а не производная через `np.gradient`: центральная
        # разность для несущей `e^{ikx}` даёт `sin(k)`, а не `k`, и при `k = 2π·0.25 = 1.571`
        # рад/отсчёт это занижение в 1.57 раза — диспаритет ровно во столько же завышался
        # (мерено: 1.25-1.37 против заданного). Приращение фазы точно и без малоугольного
        # приближения; берётся симметрично, чтобы не сдвинуть карту на полпикселя.
        _fwd = torch.angle(A[:, :, 1:] * A[:, :, :-1].conj())
        kloc = 0.5 * (F.pad(_fwd, (0, 1), mode="replicate") + F.pad(_fwd, (1, 0), mode="replicate"))
        # ⚠⚠ И ПЕРЕВЕСТИ В ЕДИНИЦЫ ОПОРНОЙ СЕТКИ. Приращение измерено на СОБСТВЕННОЙ выборке
        # октавы (радианы на ЕЁ пиксель), а `dp` и ответ ведутся в пикселях опорной. Один
        # пиксель грубой октавы это `k_oct` опорных, значит рад/опорный = kloc / k_oct.
        # Без этого у тонкой октавы (k_oct = 1) всё верно, а грубые входят с масштабом в 2.5 и
        # 5 раз мимо — каскад разваливается, и диапазон обрывается ровно там, где кончается
        # тонкая (мерено: верно до 8 px при 1024, дальше 0.22 от заданного). Номинальная
        # `2π·f_i` этой ошибки не имела — она изначально в опорных пикселях.
        kloc = kloc / float(ad._oct_k[fi])
        # ⊙ Канал молчит, когда у него НЕТ горизонтальной несущей ни номинально, ни на деле —
        # ровно прежнее `continue`, но как множитель: у оси тензора не бывает «пропустить шаг».
        _kn = torch.as_tensor(2.0 * np.pi * f * ct, dtype=torch.float64, device=A.device)
        alive = ~((_kn.abs() < 1e-6) & (kloc.abs().amax(-1).amax(-1) <= 1e-3))
        alive = alive.to(torch.float64)[:, None, None]
        # ⚠⚠ ЗНАК ВЫВОДИТСЯ ИЗ ГЕОМЕТРИИ ЗАХВАТА, А НЕ ИЗ ЭКСПЕРИМЕНТА. Правый глаз смещён на
        # `+y`, значит точка в правом кадре уезжает ВЛЕВО: `L[x] = R[x−d]` (та же посылка, на
        # которой стоит `_disparity`). Отсюда `отклик_L = отклик_R·e^{−ikd}`, то есть
        # `d = angle(R·conj(L))/k`.
        # ⊗ Я один раз перевернул это по своему же синтетическому тесту, где пара была собрана
        # сдвигом в другую сторону: тест «подтвердил» обратный знак, сцена сразу дала 813%.
        # Проверять знак надо ГЕОМЕТРИЕЙ, а стенд сверять с ней, а не наоборот.
        x = B * A.conj()
        # ⚠⚠⚠ КОГЕРЕНТНОСТЬ ТРЕБУЕТ ОБЪЕДИНЕНИЯ ПО ОКРЕСТНОСТИ. Поточечно она ТОЖДЕСТВЕННО
        # ЕДИНИЦА: для одного комплексного числа |B·conj(A)| ≡ |A|·|B|. Первая версия считала
        # именно так — и «уверенность, которую даёт физика» была константой 1 во всех октавах
        # при любом градиенте (мерено). Тракт построен, подключён, описан — и не срабатывал ни
        # разу; вес `coh²` был холостым, `with_conf` отдавал единицы.
        # ⇒ Согласие есть только у ПАРЫ ПОЛЕЙ: |⟨B·conj(A)⟩| / ⟨|A||B|⟩ по окну. Оно и падает
        # там, где фазовое соотношение гуляет внутри окна — то есть на наклонной поверхности,
        # где диспаритет меняется быстрее, чем огибающая успевает его считать.
        # ⊙ Окно выведено из ядра, а не выбрано: ОДНА длина волны на собственной выборке
        # октавы, `1/_ref_f` отсчёта.
        _wl = max(3, int(round(1.0 / ad._ref_f)))
        env = _box(A.abs() * B.abs(), _wl)
        coh = torch.hypot(_box(x.real, _wl), _box(x.imag, _wl)) / env.clamp_min(1e-12)
        dphi = torch.angle(x * torch.polar(torch.ones_like(kloc), -kloc * dpt))  # НЕВЯЗКА
        # ⊙⊙ ВЕС — ТОЧНОСТЬ, а не «сила»: энергия ⊗ квадрат согласия глаз ⊗ квадрат частоты.
        # Линейный вес пускал слабо-согласованные каналы в среднее почти наравне, а они несут
        # `dphi ≈ 0` и тянут ответ к АПРИОРНОМУ (к нулю на первой октаве). Тот же закон, что у
        # согласия двух источников этажом выше: вес — относительная точность, не «сила».
        w = env * (coh ** 2) * (kloc ** 2) * alive
        _kd = torch.where(kloc.abs() > 1e-6, kloc, torch.full_like(kloc, float("inf")))
        num = (w * (dpt + dphi / _kd)).sum(0)
        den = w.sum(0)
        cnum = (env * coh * alive).sum(0)
        # ⊗ ЗДЕСЬ СТОЯЛ ГЕЙТ `den > 1e-12`, ПИТАВШИЙСЯ НУЛЁМ. Померено на `carla_traffic_1024`:
        # минимум `den` по кадру 4.3e-05 при медиане 7.2, ниже бара не попал НИ ОДИН отсчёт из
        # 3.5 млн. Ветка «октава молчит — возьми априорное» не срабатывала ни разу, а бар был
        # голым числом, ничем не выведенным. Деление и так защищено `clamp_min`.
        d_oct = num / den.clamp_min(1e-12)
        c_oct = cnum / cnum.abs().max().clamp_min(1e-12)
        p_oct = den
        if tuple(d_oct.shape) != tuple(d.shape):         # ГЛАДКУЮ величину поднимать можно
            d_oct, c_oct, p_oct = (_up(t, tuple(d.shape)) for t in (d_oct, c_oct, den))
        # ⊙⊙⊙ ОКТАВЫ СКЛАДЫВАЮТСЯ ОТНОСИТЕЛЬНОЙ ТОЧНОСТЬЮ, а не «кто последний, тот и прав».
        # Прежде ответ брала ПОСЛЕДНЯЯ (самая тонкая) октава, а грубые служили лишь априорным —
        # ничем не обоснованное правило, и вредное там, где тонкая шумит: на 20-40 м истинный сдвиг
        # это доли пикселя опорной выборки, и её согласие глаз низкое. Теперь вклад каждой октавы
        # входит своим весом `den` (энергия ⊗ согласие² ⊗ частота²), то есть ровно принципом
        # «согласие двух источников есть уверенность»: вес — относительная точность π/(π+π).
        d = (prec * d + p_oct * d_oct) / (prec + p_oct).clamp_min(1e-12)
        conf = torch.maximum(conf, c_oct)
        prec = prec + p_oct
    # ⊙⊙⊙ ОБЪЕДИНИТЬ ОЦЕНКУ ПО ТОЧНОСТИ — иначе сравниваем оценку по ОДНОМУ отсчёту с оценкой по
    # ТЫСЯЧЕ. Блок-матчинг агрегирует стоимость по окну 37 px и ещё раз сглаживает победителя: у него
    # ~1400 пикселей свидетельств на одну оценку, у фазы был один. Шум падает как √N, и это половина
    # всей разницы, которую я весь день читал как «фаза хуже».
    # ⊙⊙ И объединять фаза может ТАК, КАК БЛОК НЕ УМЕЕТ: вес — когерентность², которая на границе
    # падает. Широкое окно поэтому не размывает поперёк разрыва — оно само там сжимается.
    # ⚠ Протяжённость НЕ выбрана: это то, на чём интегрирует сам банк на самой грубой октаве,
    # `k_окт × 4σ`. Мерено (ошибка px на ровном): без объединения 0.40 · окно 9 → 0.35 · 17 → 0.30 ·
    # 40 → 0.23 при блоковых 0.17. Со сшивкой ранг 0.933 против 0.944 у блока — вровень.
    _pool = max(3, int(round(ad._oct_k[0] * 4.0 * 2.0)))
    if os.environ.get("BADDLE_PHASE_POOL", "1") == "0":
        _pool = 1                                   # ручка для замера: объединение выкл
    _w = conf ** 2 + 1e-9
    # ⊙⊙⊙ ПРОТЯЖЁННОСТЬ ОБЪЕДИНЕНИЯ ПОДЧИНЯЕТСЯ ЗАКОНУ ЭКСЦЕНТРИСИТЕТА — узко в фовее, широко на
    # периферии. Единое окно было ошибкой той же породы, что вся сессия: оно ~160 px сетчатки, а
    # машина в 20 м занимает 50×30, то есть ОКНО БОЛЬШЕ ПРЕДМЕТА, который должно сохранить. Вес по
    # когерентности там не спасает: у предмета мельче окна вся площадь — граница. Мерено: у органа
    # мелкие маски различают 0.045-0.125 по всем граням при 0.629 у крупных.
    # ⊙ Закон не новый — `зерно(e) = bar·((1+e)/2)²` уже режет им обнаружение, радиус фовеи объявлен
    # в `saccade.fovea_radius`. Непрерывность на периферии, деталь в фовее.
    if _pool > 1:
        from process.saccade import fovea_radius
        _hh, _ww = int(d.shape[0]), int(d.shape[1])
        _r = max(float(fovea_radius((_hh, _ww))), 1.0)
        _gx = (0.5 if gaze is None else float(gaze[0])) * _ww
        _gy = (0.5 if gaze is None else float(gaze[1])) * _hh
        _ax = torch.arange(_ww, dtype=torch.float64, device=_dev)[None, :] - _gx
        _ay = torch.arange(_hh, dtype=torch.float64, device=_dev)[:, None] - _gy
        _e = torch.hypot(_ax, _ay) / _r
        _fine = max(3, int(round(4.0 * 2.0)))            # огибающая тонкой октавы, 4σ
        _dw = d * _w
        _pf = _box(_dw, _fine) / _box(_w, _fine).clamp_min(1e-12)
        _pp = _box(_dw, _pool) / _box(_w, _pool).clamp_min(1e-12)
        _a = ((((1.0 + _e) * 0.5) ** 2 - 0.25) / 0.75).clamp(0.0, 1.0)   # 0 у взгляда, 1 при e=1
        d = (1.0 - _a) * _pf + _a * _pp
    d = d.clamp_min(0.0) * s                             # обратно в пиксели СЕТЧАТКИ
    if s > 1.0:
        _src = np.asarray(left)
        _out = (int(round(d.shape[0] * s)), int(round(d.shape[1] * s)))
        d = _up(d, _out)[:_src.shape[0], :_src.shape[1]]
        conf = _up(conf, _out)[:d.shape[0], :d.shape[1]]
    return d, conf


_PH_ADAPTER = None


def _disparity(left, right, max_disp: "int | None" = None, win: "int | None" = None) -> "np.ndarray | None":
    """Horizontal block-matching stereo (epipolar) — the two eyes differ by a horizontal shift that
    grows with closeness, so per-pixel disparity IS a depth proxy. For each candidate shift d, aggregate
    SSD over a window; the per-pixel winner is the disparity (larger = nearer). np.roll + uniform_filter,
    same toolkit as the saccade priority map — no cv2, no new engine. → float map (0..max_disp), monotone
    with closeness (probe: a near patch recovers its true shift; a receding gradient rises far→near)."""
    from scipy.ndimage import uniform_filter
    # ⊙⊙ ПОИСК И ОКНО — В ЕДИНИЦАХ СЕТЧАТКИ, не в голых пикселях. То же физическое смещение даёт
    # вдвое больше пикселей на вдвое более широкой сетчатке, поэтому неизменный `max_disp` обрезал
    # бы БЛИЖНИЙ диапазон вдвое — то есть ровно то, ради чего стерео и нужно.
    from adapters.phase_visual import px as _px
    max_disp = _px(24) if max_disp is None else int(max_disp)
    win = (_px(9, odd=True) if win is None else int(win))
    L = _grey(left) if np.ndim(left) == 3 else np.asarray(left, dtype=float)
    R = _grey(right) if np.ndim(right) == 3 else np.asarray(right, dtype=float)
    if L.shape != R.shape or L.size == 0:
        return None
    if L.max() > 1.0:
        L = L / 255.0
    if R.max() > 1.0:
        R = R / 255.0
    cost = np.empty((max_disp,) + L.shape)
    for d in range(max_disp):
        cost[d] = uniform_filter((L - np.roll(R, d, axis=1)) ** 2, win)
    return uniform_filter(np.argmin(cost, axis=0).astype(float), win)


def _warp_scale(img, s: float, cy: float, cx: float):
    """Scale `img` by `s` about (cy, cx) — the un-zoom that removes forward-motion expansion."""
    from scipy.ndimage import affine_transform
    M = np.array([[1.0 / s, 0.0], [0.0, 1.0 / s]])
    off = [cy - cy / s, cx - cx / s]
    return affine_transform(img, M, offset=off, order=1, mode="nearest")


def _ground_flow(prev, cur) -> float:
    """Forward SPEED from near-GROUND optic flow — the road under the bumper streams DOWNWARD as the
    body moves forward, and the vertical shift (px/frame) rises with pace. Bottom-centre strip so a
    turn's horizontal flow doesn't dominate. THIS is what carries speed (corr 0.75 smoothed) where the
    global zoom is parallax-blind (r~0.12; scripts/forward_speed_probe.py). Returns the downward shift px."""
    if prev is None or getattr(prev, "shape", None) != getattr(cur, "shape", None):
        return 0.0
    # ⊙ ПОЛОСА БЕРЁТСЯ ПЕРВОЙ, серый — потом: он поэлементен, поэтому результат тот же БИТ В БИТ,
    # а считался он по ДВУМ ПОЛНЫМ КАДРАМ ради полосы в 7% кадра (18% высоты × 40% ширины).
    h, w = np.shape(prev)[0], np.shape(prev)[1]
    _y, _x0, _x1 = int(h * 0.82), int(w * 0.30), int(w * 0.70)
    _pa, _pb = np.asarray(prev)[_y:, _x0:_x1], np.asarray(cur)[_y:, _x0:_x1]
    a = _grey(_pa) if _pa.ndim == 3 else np.asarray(_pa, dtype=float)
    b = _grey(_pb) if _pb.ndim == 3 else np.asarray(_pb, dtype=float)
    best, bs = -2.0, 0
    for sh in range(0, 24):                              # downward shift maximising the strip's match
        aa, bb = a[:a.shape[0] - sh], b[sh:]
        if aa.std() > 1e-3 and bb.std() > 1e-3:
            c = float(np.corrcoef(aa.ravel(), bb.ravel())[0, 1])
            if c > best:
                best, bs = c, sh
    return float(bs)


def _warp_batch(imgs, s: float, cy: float, cx: float):
    """`_warp_scale` для СТОПКИ кадров одним проходом — та же карта, одни параметры на всех.

    ⊙ Кадры окна активности — ось батча, а не цикл: у них общий (dx, dy, s), а варп шёл по одному
    `scipy.affine_transform` на кадр (10 на тик при 1024). Сетка выборки строится один раз и
    применяется ко всей стопке.
    ⚠ Величина та же: `grid_sample(align_corners=True, padding_mode='border')` сверен с
    `affine_transform(order=1, mode='nearest')` — max|Δ| 6.4e-11 на кадре 576×1024."""
    import torch
    import torch.nn.functional as F
    from adapters.phase_visual import _resolve_device
    a = np.stack([np.asarray(i, dtype=float) for i in imgs])
    n, h, w = a.shape
    dev = _resolve_device()
    t = torch.as_tensor(a, dtype=torch.float64, device=dev)[:, None]
    ys = torch.arange(h, dtype=torch.float64, device=dev)[:, None]
    xs = torch.arange(w, dtype=torch.float64, device=dev)[None, :]
    gy = (2.0 * ((ys - cy) / s + cy) / (h - 1) - 1.0).expand(h, w)
    gx = (2.0 * ((xs - cx) / s + cx) / (w - 1) - 1.0).expand(h, w)
    g = torch.stack([gx, gy], -1)[None].expand(n, h, w, 2)
    out = F.grid_sample(t, g, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
    return list(out.cpu().numpy())


def _global_scale(prev, cur, foe=None, lo: float = 0.96, hi: float = 1.04, steps: int = 17) -> float:
    """Forward-motion egomotion — the global ZOOM between frames. Walking forward, the background
    EXPANDS from a focus-of-expansion (FOE); `_egomotion`'s (dx,dy) phase-correlation can't see an
    expansion (it's not a shift). A centre-zoom search returns the scale that best aligns prev→cur.
    Shift ⊕ scale stabilise the background so `_temporal_activity` sees only the object's OWN motion.
    FOE defaults to the frame centre (walking straight ahead). Returns ~1.0 for a static camera.
    ⊗ КОАРС-ТУ-ФАЙН ЗДЕСЬ БОЛЬШЕ НЕ НУЖЕН, И ЭТО НЕ УСКОРЕНИЕ, А УДАЛЕНИЕ АЛГОРИТМА. Он существовал
    ровно затем, чтобы сэкономить варпы («~11 вместо 17»), потому что каждый варп был отдельным
    `scipy.affine_transform` по ПОЛНОМУ кадру: 255 мс на тик при 1024, то есть пятая часть всего
    восприятия — ради ОДНОГО скаляра. Но кандидаты по масштабу — это ОСЬ БАТЧА, а не цикл: все 17
    сразу через `grid_sample` стоят дешевле одного прежнего варпа (9 варпов: 140 → 4.3 мс, 33×).
    Значит перебор снова полный, и рассуждение про унимодальность MSE больше ничего не держит.
    ⚠ Величина та же, а не «почти»: batched `grid_sample(align_corners=True, padding_mode='border')`
    сверен с `affine_transform(order=1, mode='nearest')` — max|Δ| 6.4e-11 на кадре 576×1024.

    ⊗⊗ И НЕ СНИМАТЬ ЭТОТ ОРГАН, хотя выглядит он константой. Мерено 08-01: σ 0.0073 при размахе
    поиска ±4%, среднее 1.0037, связь со своей скоростью всего +0.114 — по всем признакам «тракт,
    питающийся почти ничем». Но вопрос к такому не «сколько он шевелится», а ЧТО ОН ДВИГАЕТ, и
    ответ вышел обратный ожиданию: зажатый в 1.0, он ломает вождение НАСМЕРТЬ — съездов 0.0 → 85.5,
    |car_x| 0.271 → 1.038 (250 кадров × 2 сида, при 1024).
    ⇒ **Малый разброс не значит отсутствия следствия.** Зум за один тик и правда мал, но субстрат
    его ИНТЕГРИРУЕТ: на этой поправке стоит стабилизация окна, а на ней — всё обнаружение движения."""
    import torch
    import torch.nn.functional as F
    from adapters.phase_visual import _resolve_device
    # ⊙ Зум БЕЗРАЗМЕРЕН, поэтому опорная сетка не требует и обратного хода: перебор семнадцати
    # масштабов идёт по кадру в шестнадцать раз меньшему, и отвечает тем же числом.
    from adapters.phase_visual import look as _looks
    a = _looks(prev).grey if np.ndim(prev) == 3 else np.asarray(_looks(prev).field, dtype=float)
    b = _looks(cur).grey if np.ndim(cur) == 3 else np.asarray(_looks(cur).field, dtype=float)
    if a.shape != b.shape or min(a.shape) < 20:
        return 1.0
    h, w = a.shape
    cy, cx = (h / 2.0, w / 2.0) if foe is None else foe
    grid = np.linspace(lo, hi, steps)
    try:
        dev = _resolve_device()
        ta = torch.as_tensor(a, dtype=torch.float64, device=dev)[None, None]
        tb = torch.as_tensor(b, dtype=torch.float64, device=dev)
        s = torch.as_tensor(grid, dtype=torch.float64, device=dev)[:, None, None]
        ys = torch.arange(h, dtype=torch.float64, device=dev)[None, :, None]
        xs = torch.arange(w, dtype=torch.float64, device=dev)[None, None, :]
        # та же карта, что у affine_transform: out[y,x] = in[(y−cy)/s + cy, (x−cx)/s + cx]
        gy = (2.0 * ((ys - cy) / s + cy) / (h - 1) - 1.0).expand(steps, h, w)
        gx = (2.0 * ((xs - cx) / s + cx) / (w - 1) - 1.0).expand(steps, h, w)
        aw = F.grid_sample(ta.expand(steps, 1, h, w), torch.stack([gx, gy], -1),
                           mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
        mse = ((aw - tb)[:, 8:-8, 8:-8] ** 2).mean((1, 2))
        return float(grid[int(mse.argmin())])
    except Exception:
        return 1.0


def _motion_stack(frames):
    """The egomotion-compensated window as a mean-subtracted float stack (per-frame exposure removed),
    or None if too short / empty. BOTH motion signals read it: energy = its temporal std, coherence =
    its spatially-pooled std ratio — one window, one exposure-normalisation, two readouts."""
    if frames is None or len(frames) < 3:
        return None
    stack = np.array([_grey(f) if np.ndim(f) == 3 else np.asarray(f, dtype=float)
                      for f in frames], dtype=float)
    return stack - stack.reshape(len(stack), -1).mean(1)[:, None, None]


def _mask_components(field, thr_k: float = 0.3, min_frac: float = 0.008, close_iter: int = 2):
    """Substrate-relative figure/ground: a scalar field → connected masks above its OWN mean+kσ, LARGEST
    first; [] if none. The SHARED segmentor for both motion readouts — temporal-activity ENERGY and motion
    COHERENCE — so a second signal reuses ONE substrate-relative cut, not a second magic threshold."""
    field = np.asarray(field, dtype=float)
    if field.size == 0 or field.max() < 1e-9:
        return []
    m = field > field.mean() + thr_k * field.std()
    try:
        from scipy.ndimage import binary_closing, binary_fill_holes, label
        from adapters.phase_visual import px as _px
        m = binary_fill_holes(binary_closing(m, iterations=_px(close_iter)))
        lbl, n = label(m)
        if n == 0:
            return []
        sizes = np.bincount(lbl.ravel()); sizes[0] = 0
        min_px = max(4, int(min_frac * m.size))
        comps = sorted([(int(sizes[i]), i) for i in range(1, n + 1) if sizes[i] >= min_px], reverse=True)
        return [lbl == i for _, i in comps]
    except Exception:
        return [m] if m.any() else []


def _temporal_activity(frames, thr_k: float = 0.3, min_frac: float = 0.008):
    """Objects from MOTION ENERGY — the emergent figure/ground primitive (no colour, no learned objectness).
    Per-pixel temporal VARIANCE over a frame window: a moving thing varies in time, the still background
    ~doesn't. Returns a LIST of boolean masks — every connected mover ≥ min_frac of the frame, LARGEST
    first; [] if none. Several movers → several objects (the click picks which is in focus). Assumes a
    still background — the caller egomotion-compensates the window first so only own-motion remains."""
    stack = _motion_stack(frames)
    if stack is None:
        return []
    return _mask_components(stack.std(0), thr_k, min_frac)


def _motion_coherence(frames, sig: float = 3.0):
    """MT motion COHERENCE — does the NEIGHBOURHOOD move together, not just «is there motion» (that's
    energy). On a motion-DEFINED form — a shape made only of coherently-moving noise, with no static edge
    (text-in-flicker) — energy (`_temporal_activity`'s std) fires EQUALLY on figure and ground: the form
    is invisible to it. Coherence = std_t(spatially-blurred stack) / blur(std_t(stack)): motion that agrees
    across a neighbourhood survives the spatial pool, independent flicker cancels. Returns a [0,1] map —
    the coherently-moving figure bright, incoherent noise dark — gated to where motion EXISTS (energy above
    its own mean; coherence is undefined in the still background). Still / too-short window → None.

    Energy and coherence see DIFFERENT things (probe 2026-07-13): energy draws a clean object but only
    noise on motion-text; coherence reads the text but smears a smooth object — two aspects of one motion
    (how much / how agreed), like magno/parvo of one light. So this ADDS a readout, it does not replace."""
    stack = _motion_stack(frames)
    if stack is None:
        return None
    e = stack.std(0)
    if e.max() < 1e-9:
        return None
    from scipy.ndimage import gaussian_filter
    blur = np.stack([gaussian_filter(f, sig) for f in stack])
    coh = gaussian_filter(blur.std(0) / (gaussian_filter(e, sig) + 1e-6), 2.0)
    # MT coherence rides the ENERGY output — meaningful only where motion is SIGNIFICANT, the SAME
    # substrate-relative cut the energy segmentor uses (mean+0.3σ). Weaker gates let coherence bleed into
    # faint bloom/shadow motion OUTSIDE the real mover and phantom-segment a plain scene (probe: milk 54%
    # of the coherent figure sat off the object); tying it to energy's own figure keeps coherence a
    # REFINEMENT of motion (is it agreed?), never an invention of motion where energy sees none. On a
    # motion-defined form energy is ~uniformly high across the field, so this barely cuts the form spatially.
    coh = coh * (e > e.mean() + 0.3 * e.std())
    m = float(coh.max())
    return coh / m if m > 1e-9 else None


_ME_KERNELS: dict = {}   # cached spatial Gabor quadrature pairs per (orientation) — frame-independent


def _motion_energy_coherence(full, ds: int = 1):
    """MT direction-coherence anomaly (Adelson-Bergen motion-energy, no cv2) — the MOTION half of reading.
    Text where movement-coherence DEVIATES from the field: a motion-defined glyph in noise (a coherence
    PEAK) or a still glyph over a moving field (a DIP). Downsampled for cost; returns a [0,1] map at the
    FULL frame size, or None if the window is still (nothing moves → no motion signal)."""
    from scipy.ndimage import gaussian_filter
    from scipy.signal import fftconvolve
    from PIL import Image
    st = full[:, ::ds, ::ds].astype(float)
    st = st - st.mean((1, 2), keepdims=True)
    T, H, W = st.shape
    if H < 8 or W < 8 or float(st.std()) < 1e-3:         # a still window has no motion to read
        return None
    tt = np.arange(-4, 5)                                # temporal quadrature — fast(odd)/slow(even) → direction
    tcos = (np.exp(-tt ** 2 / 8.0) * np.cos(2 * np.pi * 0.18 * tt))[:, None, None]
    tsin = (np.exp(-tt ** 2 / 8.0) * np.sin(2 * np.pi * 0.18 * tt))[:, None, None]
    if not _ME_KERNELS:
        c = np.arange(-6, 7); xx, yy = np.meshgrid(c, c)
        env = np.exp(-(xx ** 2 + yy ** 2) / (2 * 3.0 ** 2))
        for th in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            xr = xx * np.cos(th) + yy * np.sin(th)
            _ME_KERNELS[th] = (env * np.cos(2 * np.pi * 0.28 * xr), env * np.sin(2 * np.pi * 0.28 * xr))
    vx = np.zeros((H, W)); vy = np.zeros((H, W)); tot = np.zeros((H, W))
    for th, (ge, go) in _ME_KERNELS.items():
        # ONE batched FFT over the whole stack (axes 1,2 = space), then a batched temporal convolution.
        se = fftconvolve(st, ge[None], mode="same", axes=(1, 2))
        so = fftconvolve(st, go[None], mode="same", axes=(1, 2))
        a = fftconvolve(se, tcos, mode="same", axes=0); b = fftconvolve(so, tsin, mode="same", axes=0)
        c2 = fftconvolve(so, tcos, mode="same", axes=0); d = fftconvolve(se, tsin, mode="same", axes=0)
        e_pos = ((a - b) ** 2 + (c2 + d) ** 2).mean(0)
        e_neg = ((a + b) ** 2 + (c2 - d) ** 2).mean(0)
        net = e_pos - e_neg
        vx += net * np.cos(th); vy += net * np.sin(th)
        tot += e_pos + e_neg
    coh = gaussian_filter(np.sqrt(vx ** 2 + vy ** 2) / (tot + 1e-6), 2.0)
    rm = np.abs(coh - float(np.median(coh)))             # the coherence anomaly (peak OR dip)
    lo, hi = float(rm.min()), float(rm.max())
    if hi <= lo:
        return None
    rm = (rm - lo) / (hi - lo)
    Hf, Wf = full.shape[1], full.shape[2]
    if (H, W) != (Hf, Wf):
        rm = np.asarray(Image.fromarray((rm * 255).astype("uint8")).resize((Wf, Hf), Image.BILINEAR), float) / 255.0
    return rm


def _read_coherence(frames):
    """READING map — where TEXT sits, letters BRIGHT. STATIC form is the BASIS (how a human reads — no
    movement needed): dark ink on a light page is a contrast anomaly, seen at a glance. MOTION is an OVERLAY
    (Adelson-Bergen MT), used only where static contrast can't carry the text — a motion-defined captcha, or
    a still text a moving field would swamp. ONE map, the stronger source per pixel: static wins a page,
    motion a captcha (probe 2026-07-13, Igor «а как человек распознаёт без движения?» — статика первична,
    движение надстройка, как в V1: краёв даёт и сетчатка, и MT).

    ONE decision — is the field STILL or MOVING? A still page → STATIC contrast (inverted luminance, dark
    ink → bright). A moving field → MOTION energy (`_motion_energy_coherence`, which covers BOTH a
    motion-defined captcha AND a static text over a moving background — the coherence DIP). You don't read
    contrast off a boiling noise field, and you don't need motion off a still page; the world's own motion
    picks the organ, as in the eye."""
    from scipy.ndimage import gaussian_filter
    if frames is None or len(frames) == 0:
        return None
    full = np.array([(_grey(f) if np.ndim(f) == 3 else np.asarray(f, dtype=float))
                     for f in frames], dtype=float)
    T = full.shape[0]
    moved = (float((full - full.mean((1, 2), keepdims=True)).std(0).mean()) if T > 1 else 0.0)
    if moved > 0.5 and T >= 6:                           # the field MOVES → motion-defined / static-on-moving
        return _motion_energy_coherence(full)
    last = full[-1]                                      # the field is STILL → static contrast (a page)
    inv = 1.0 - last / (float(last.max()) + 1e-9)        # dark ink → bright, light page → ~0
    static = gaussian_filter(np.clip(inv - float(np.median(inv)), 0.0, None), 1.0)
    hi = float(static.max())
    return static / hi if hi > 1e-9 else None


def _depth_segments(depth, min_frac: float = 0.006, gaze=None):
    """FIGURE-GROUND, not depth-level slicing: an object is a connected region that PROTRUDES above
    the GROUND plane; the floor is ONE surface, not a stack of «objects». Reuses the affordance
    field's `ground_domain` (`excess > gate` = mass) so segmentation and the field share ONE
    ground/figure split — a human sees the road as one ground with things standing out of it, and
    doesn't «see» boundaries where the smooth floor just recedes.

    The old n_levels quantisation carved the continuous ground into ~6 horizontal depth bands, each a
    phantom «object» — probe 2026-07-06: of ~8.5 masks/frame, ~8.4 were ground bands and ~0.2 real.
    The over-segmentation was self-inflicted boundary computation (Igor: «человек делит физически
    прекрасно»), not scene noise — task-irrelevance is a SEPARATE attention stage (the tunnel/fovea)."""
    d = np.asarray(depth, dtype=float)
    if d.size == 0:
        return []
    from process.affordance_field import ground_domain
    from scipy.ndimage import label, binary_closing, binary_fill_holes, sobel
    y0, lower, excess, gate, med = ground_domain(d)
    # ⊙⊙⊙ WHOSE ORGAN IS THIS (Igor 07-29: «в первую очередь дать каждому органу правильную работу»).
    # `excess > gate` — «what protrudes above the drivable floor» — is the DRIVING question, and it is
    # blind to exactly what a place is recognised by: a façade owns its rows' median, so its excess is
    # ~0 and it reads as ground (`ground_domain` says so itself: «sky and city facades stay excluded —
    # neither grows»). For a wheel that is correct. For «what stands here» it deletes the scene.
    # Measured on `carla_drive_route`: 1 mask per frame, 21-28% of frames with NONE, while the address
    # built on those masks separates a thing from a stranger 0.990 / −0.032 — an excellent recogniser
    # starved of anything to recognise, and a map whose order sits at 38% against a 41% shuffle.
    # The right split gives each organ its own question: `ground_domain` answers WHAT IS FLOOR (its job,
    # and it does it well), depth COHERENCE answers WHAT SURFACES ARE THERE, and a thing is a surface
    # that is not the floor. A façade is then found because it IS a surface — no protrusion test to be
    # blind with. Measured this way the empty frames vanish (0%) and 29% of the silhouettes sit above
    # the horizon row, where buildings, roofs and signs live and where nothing had ever been found.
    floor = np.zeros(d.shape, bool)
    floor[y0:] = ~(excess > gate)                                    # the drivable surface itself
    gmag = np.hypot(sobel(d, axis=1), sobel(d, axis=0))
    gmed = float(np.median(gmag))
    gmad = float(np.median(np.abs(gmag - gmed))) or 1e-9
    # a boundary is a depth DISCONTINUITY, judged against the frame's own spread — no metres, and the
    # scale of the map itself may change between sensors
    edge = gmag > (gmed + 6.0 * 1.4826 * gmad)
    from adapters.phase_visual import px as _px
    mass = binary_fill_holes(binary_closing(~edge, iterations=_px(1)))   # crisp, closed silhouettes
    mass &= ~floor
    # ⊗ THE SKY IS NOT CUT OUT HERE, and the first version's `d > 2% of max` was exactly the kind of
    # constant this project does not keep (Igor 07-29: «если есть намеренное избавление от неба как
    # процента кадра — лучше сделать вычитание среднего, убрать»). It is also unnecessary: the sky is
    # present in EVERY frame, so it IS the running mean the object address is measured against, and
    # its residual goes to zero by construction. What is always there cannot distinguish anything, and
    # the organ already knows that without being told where the sky is.
    lbl, n = label(mass)
    if n == 0:
        return []
    sizes = np.bincount(lbl.ravel()); sizes[0] = 0
    if gaze is None:
        # никто не смотрел — острота однородна, порог един (так же ведёт себя и монокулярный тракт)
        keep = [i for i in range(1, n + 1) if sizes[i] >= max(4, int(min_frac * d.size))]
        return sorted([lbl == i for i in keep], key=lambda m: -int(m.sum()))
    # ⊙⊙⊙⊙ ПОЛУКРУГ ЗРЕНИЯ — порог ОБНАРУЖЕНИЯ локален ко взгляду, а не един по кадру.
    # `R = угловой размер ÷ зерно(эксцентриситет)`: разрешающая способность падает от точки взгляда
    # (корковое увеличение), поэтому вещь не «включается», пересекая общий бар, а ВХОДИТ — далёкое
    # сбоку обязано быть крупным, у взгляда проходит мелкое.
    # ⊙ НОВЫХ КОНСТАНТ НЕТ, и это проверка правильности масштаба: `зерно(e) = порог·((1+e)/2)²`
    # даёт на e = 1 (граница фовеи) РОВНО сегодняшний порог, а в самой точке взгляда порог/4 =
    # 0.15% кадра — независимо измеренный предел разрешимости, ниже которого грани не несут
    # (`facet_resolution_probe`). Закон не вводит число, он РАССЕЛЯЕТ то, что уже стояло.
    # ⊙ Эксцентриситет ИЗОТРОПЕН (`saccade.fovea_radius`): спад остроты у человека радиально
    # симметричен, а вытянут ПОЛЕ — то есть где оно кончается, и это уже выражено формой кадра
    # (90° против 59°). Смешивать протяжённость с законом спада было ошибкой, снято 07-30.
    # ⚠ Действовать этому закону стало НА ЧЁМ только после того, как у глаза осталась ОДНА фовея:
    # при трёх островах за тик 41% кадра лежало внутри фовеи и дальше двух её радиусов — 11%.
    from process.saccade import fovea_radius
    from scipy.ndimage import center_of_mass
    r_fov = fovea_radius(d.shape)
    gx, gy = float(gaze[0]) * d.shape[1], float(gaze[1]) * d.shape[0]
    cs = center_of_mass(mass, lbl, list(range(1, n + 1)))
    keep = []
    for i, (cy, cx) in enumerate(cs, start=1):
        e = float(np.hypot(cx - gx, cy - gy)) / r_fov
        grain = min_frac * ((1.0 + e) * 0.5) ** 2
        if sizes[i] >= max(4, int(grain * d.size)):
            keep.append(i)
    return sorted([lbl == i for i in keep], key=lambda m: -int(m.sum()))


def _up_mask(m, hw):
    """Маска из единиц окна обратно в пиксели кадра — повтором, без интерполяции.

    ⊙ Маска БУЛЕВА: интерполировать её нельзя (получились бы доли принадлежности), а повтор —
    это ровно обратное к блочной выборке, которой окно и получено."""
    a = np.asarray(m)
    th, tw = int(hw[0]), int(hw[1])
    ky = max(1, -(-th // a.shape[0]))
    kx = max(1, -(-tw // a.shape[1]))
    return np.repeat(np.repeat(a, ky, axis=0), kx, axis=1)[:th, :tw]


def _segment_objects(frames, depth=None, gaze=None, out_hw=None):
    """Objects from the scene — the ONE depth-first path, stereo-ready. `depth` (a disparity map) is the
    SEAM: given it (stereo, soon), segment by depth coherence (`_depth_segments`) — the clean general
    binder. Until stereo, depth is None → fall back to MOTION ⊕ GOOD-CONTINUATION (Igor #2): the moving
    pixels, with gaps CLOSED so a body fragmented by uneven motion-variance re-connects into one (Gestalt
    continuation), then connected components. The foveal RECOGNITION then names the bound object (Igor #1 —
    learned up close binds it as a whole). Callers don't change when stereo fills `depth` — one seam."""
    if depth is not None:
        return _depth_segments(depth, gaze=gaze)
    masks = _temporal_activity(frames)               # motion ENERGY movers (fragmented by uneven variance)
    # motion COHERENCE movers — the figure that moves TOGETHER but has no static edge (a motion-defined
    # form: text-in-noise). Energy is blind to it (fires on the whole flickering field); coherence lifts it
    # out with the SAME substrate-relative cut. On a plain scene where energy already found the mover this
    # adds ~nothing (the object moves coherently → the two agree, overlapping masks fold into one below);
    # a motion-defined shape appears ONLY here — the reading arc's входной слой (probe 2026-07-13).
    coh = _motion_coherence(frames)
    if coh is not None:
        masks = masks + _mask_components(coh, thr_k=0.5)   # stricter cut: only a clean coherent figure
    if not masks:
        return []
    # ⚠⚠ ОКНО ЖИВЁТ НА ОПОРНОЙ СЕТКЕ, а маски читаются НА КАДРЕ. Без обратного хода формы
    # разъехались бы МОЛЧА: у `_track_object` стоит guard `m.shape == fov.shape`, то есть предмет
    # просто перестал бы находиться — «объектов нет» вместо ошибки. Ровно тот сорт стыка, что
    # сегодня уже дважды ловился в этом файле.
    if out_hw is not None and tuple(np.shape(masks[0])) != tuple(out_hw):
        masks = [_up_mask(m, out_hw) for m in masks]
    union = masks[0].copy()
    for m in masks[1:]:
        union |= m
    from scipy.ndimage import binary_closing, binary_fill_holes, label
    from adapters.phase_visual import px as _px
    bound = binary_fill_holes(binary_closing(union, iterations=_px(4)))  # close gaps → continuation re-binds
    lbl, n = label(bound)
    if n == 0:
        return []
    sizes = np.bincount(lbl.ravel()); sizes[0] = 0
    min_px = max(4, int(0.008 * bound.size))
    return sorted([lbl == i for i in range(1, n + 1) if sizes[i] >= min_px], key=lambda m: -int(m.sum()))


_PARTS_MEMO: list = []                # [(кадр, маска, результат), …] — двоих хватает


def _object_parts(frame, mask, min_px: "int | None" = None, kmax: int = 4, sil_bar: float = 0.5):
    """РАЗБОР НА ЧАСТИ ДЕРЖИТСЯ, А НЕ СЧИТАЕТСЯ ДВАЖДЫ (физика — в `_object_parts_raw` ниже).

    ⊗⊗ Потребителя два — грань «структура» (`_object_structure`) и дерево контейнеров для UI
    (`hierarchy`), — и каждый звал разбор ЗАНОВО на полном кадре, за один и тот же толстый тик.
    Это не только двойная цена: у чистой функции, вызванной дважды с РАЗОШЕДШИМИСЯ входами (кадр
    или маска успели обновиться между вызовами), два потребителя получили бы РАЗНЫЕ части одного
    предмета — и свели бы их в один адрес, не заметив.
    ⊙ Ключ — ТОЖДЕСТВО кадра И маски (не хеш содержимого, не адрес буфера): подменить их под тем
    же тождеством нельзя, ссылки держатся здесь же.
    ⚠ Найдено СТРЕСС-ПРОГОНОМ 1024→2048, а не парой 256→1024: там `hierarchy` вылез ×8.8, то есть
    СВЕРХЛИНЕЙНО — быстрее самих пикселей. Пара, на которой всё зелено, не доказывает инвариант."""
    for _f, _m, _out in _PARTS_MEMO:
        if _f is frame and _m is mask:
            return _out
    _res = _object_parts_raw(frame, mask, min_px=min_px, kmax=kmax, sil_bar=sil_bar)
    _PARTS_MEMO.append((frame, mask, _res))
    del _PARTS_MEMO[:-2]
    return _res


def _object_parts_raw(frame, mask, min_px: "int | None" = None, kmax: int = 4, sil_bar: float = 0.5):
    """Split an object into PARTS — the DATA-DRIVEN number of appearance-coherent regions (cab+bed
    = 2, a uniform sign = 1), NOT a fixed k. Colour is the part cue (skin, shirt, cab, bed are each
    ~uniform); position is a WEAK tiebreaker (down-weighted) so a split follows appearance, not the
    grid. The count EMERGES from the silhouette: the k∈[2,kmax] with the best cluster separation, or
    1 when no split beats the bar (the object is one uniform thing). The old fixed k=5 carved EVERY
    object — even a plain sign — into 5 arbitrary clusters (probe 2026-07-06: foveal parts were
    ALWAYS ~5). Returns (label_map, part_ids) or (None, [])."""
    from adapters.phase_visual import area_px as _area_px
    min_px = _area_px(25) if min_px is None else int(min_px)   # ПЛОЩАДЬ ⇒ растёт как квадрат
    arr = np.asarray(frame, dtype=float)
    if arr.ndim != 3 or mask is None or getattr(mask, "shape", None) != arr.shape[:2]:
        return None, []
    ys, xs = np.where(mask)
    if len(xs) < min_px * 2:
        return None, []
    h, w = mask.shape
    try:
        from scipy.cluster.vq import kmeans2
        from sklearn.metrics import silhouette_score
        # colour-dominant features: RGB raw-scaled, position ×0.25 (a weak split of same-colour blobs)
        feat = np.stack([arr[ys, xs, 0], arr[ys, xs, 1], arr[ys, xs, 2],
                         xs * 0.25 * 255.0 / w, ys * 0.25 * 255.0 / h], axis=-1).astype(float)
        fz = (feat - feat.mean(0)) / (feat.std(0) + 1e-9)
        # emergent k via silhouette on a subsample (O(n²)); final kmeans uses all pixels
        idx = np.random.default_rng(2).choice(len(fz), min(len(fz), 300), replace=False)
        # ⊙ РАССТОЯНИЯ НЕ ЗАВИСЯТ ОТ k — от него зависят только МЕТКИ. `silhouette_score` строил
        # полную матрицу 300×300 заново на каждое k: 64 мс тика на шесть перемножений ради выбора
        # ОДНОГО целого числа в [1,5]. Матрица считается один раз, дальше `metric="precomputed"`.
        # ⚠ Величина та же по построению: силуэт и определён через попарные расстояния.
        from sklearn.metrics import pairwise_distances
        _sub = fz[idx]
        _D = pairwise_distances(_sub)
        best_k, best_s = 1, -1.0
        for k in range(2, min(kmax, len(fz) // 15) + 1):
            _c, lab = kmeans2(_sub, k, minit="++", seed=2, iter=25)
            if len(set(lab.tolist())) < k:
                continue
            s = float(silhouette_score(_D, lab, metric="precomputed"))
            if s > best_s:
                best_s, best_k = s, k
        k_star = best_k if best_s >= sil_bar else 1
        # ⊗ ОДНОРОДНЫЙ ПРЕДМЕТ НЕ НУЖНО КЛАСТЕРИЗОВАТЬ. Когда ни одно разбиение не побило бар,
        # `k_star = 1` — то есть вещь признана ОДНОЙ, — а код всё равно гонял 25 итераций Ллойда по
        # всем пикселям маски ради ответа, который известен заранее: одна корзина, все метки нули.
        # Мерено на живых масках: медиана маски 108 тыс. px, крупные 212 тыс., и k=1 выходил на
        # четырёх из шести — каждый раз ~100 мс на константу.
        # ⚠ Это не приближение: при одном центроиде `vq` не может вернуть ничего, кроме нуля
        # (проверено на 500/5000/50000 точках).
        if k_star <= 1:
            lab = np.zeros(len(fz), dtype=int)
        else:
            _c, lab = kmeans2(fz, k_star, minit="++", seed=2, iter=25)
    except Exception:
        return None, []
    parts = np.full(mask.shape, -1, dtype=int)
    parts[ys, xs] = lab
    pids = [p for p in range(k_star) if int((parts == p).sum()) >= min_px]
    return parts, pids


def _shape_signature(mask, n_bins: int = 64, n_harm: int = 10):
    """The silhouette's SHAPE as a frequency signature — the contour organ the retina lacked (V4).
    r(θ) = centroid→boundary distance per angle → FFT magnitudes, normalised: translation-invariant
    (centroid-relative), scale-invariant (÷mean r), rotation-invariant (magnitudes). «Shape as
    resonant modes» — the same wave/resonator physics as the rest of the substrate. A truck's
    silhouette, a face's oval ARE curves; this reads them. Probe 2026-07-06: separates 6 shapes at
    acc 1.0 pose-invariant (a raw silhouette 0.5), and the sim's own object silhouettes at retina res
    0.67 (trees 0.80). Feeds category recognition by FORM where the raw Gabor patch was probe-NEG.
    Returns a unit n_harm-vector, or None if the silhouette is too small."""
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.where(m)
    if len(xs) < 16:
        return None
    from scipy.ndimage import binary_erosion
    cy, cx = ys.mean(), xs.mean()
    by, bx = np.where(m & ~binary_erosion(m))
    if len(bx) < 12:
        return None
    ang = np.arctan2(by - cy, bx - cx)
    rad = np.hypot(by - cy, bx - cx)
    bins = ((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    r = np.full(n_bins, np.nan)
    for b in range(n_bins):
        sel = rad[bins == b]
        if len(sel):
            r[b] = sel.max()                              # outer boundary per angle (the silhouette)
    good = ~np.isnan(r)
    if good.sum() < n_bins // 2:
        return None
    idx = np.arange(n_bins)
    r = np.interp(idx, idx[good], r[good], period=n_bins)  # close the contour over unseen angles
    r = r / (r.mean() + 1e-9)                             # scale-invariant
    fd = np.abs(np.fft.rfft(r))[1:1 + n_harm]             # rotation/translation-invariant magnitudes
    return fd / (np.linalg.norm(fd) + 1e-9)


def _mask_chroma(frame, mask):
    """The OBJECT's colour as a compact opponent summary — mean (a = red−green, b = yellow−blue) over
    the silhouette's OWN pixels. Category recognition's colour half: a red sign and a blue sign share
    a silhouette (the frequency signature is form-blind), so form alone collapses them; the mean
    opponent is what tells them apart. Coarse on purpose (parvo colour IS coarse — a colour, not a
    texture map). Greyscale frame / empty mask → zeros: a silent channel, no colour pull, like a flat
    retinal field. Reuses the parvo opponency (`_opponent`), the same «what is it» axis as recall."""
    raw = np.asarray(frame)
    m = np.asarray(mask, dtype=bool)
    if raw.ndim != 3 or raw.shape[2] < 3 or not m.any():
        return np.zeros(2)
    # ⊙ Цвет предмета берётся с ЕГО СОБСТВЕННЫХ пикселей, значит и считать оппонентность надо на
    # них: она ПОЭЛЕМЕНТНА, поэтому среднее по маске от кропа совпадает БИТ В БИТ со средним по
    # маске от кадра. Полнокадровый проход ради силуэта в несколько процентов кадра — чистая трата.
    # ⚠ И КРОП ИДЁТ ПЕРВЫМ, до промоушена во float: иначе экономия съедается тем, что весь кадр
    # всё равно переписан в 8 байт на отсчёт ради нескольких процентов своих пикселей.
    _ys, _xs = np.where(m)
    _y0, _y1, _x0, _x1 = _ys.min(), _ys.max() + 1, _xs.min(), _xs.max() + 1
    arr = np.asarray(raw[_y0:_y1, _x0:_x1, :3], dtype=float)
    if float(raw[..., :3].max()) > 1.0:              # диапазон объявляет ВЕСЬ кадр (одна редукция),
        arr = arr / 255.0                            # а оппонентность считается локально
    from adapters.phase_chromatic import _opponent
    a, yb = _opponent(arr)
    mc = m[_y0:_y1, _x0:_x1]
    return np.array([float(a[mc].mean()), float(yb[mc].mean())])


_STRUCT_N = 16   # oscillators of the part-graph FHRR signature (small — colour+role, not a texture map)


def _object_structure(frame, mask):
    """The object's STRUCTURE as a wave signature — «часть→целое», the piece the holistic contour is
    blind to (a mirror flips its parts but not its outline). Each part is bound (FHRR: phase addition,
    belief_core's binding primitive) to its ROLE (star ⊕ gravity-asym from _part_roles), and the parts
    are superposed. So «red-ABOVE-blue» ⊛ its role ≠ «blue-above-red» ⊛ its role ≠ their bare sum
    (probe 2026-07-06: mirror cos 0.39, sum-cos 0.17 — a NEW pattern, not the sum). Reuses the wave
    algebra already in belief_core — no new mechanism, gravity is the order the asym axis needs. Returns
    a (2·_STRUCT_N,) real vector (cos⊕sin of the superposed phases), or None for a uniform 1-part object
    (no internal structure → the channel is silent, the object rides on form⊕colour)."""
    parts, pids = _object_parts(frame, mask)
    if parts is None or len(pids) < 2:
        return None
    roles = _part_roles(parts, pids)
    arr = np.asarray(frame, dtype=float)
    rng = np.random.default_rng(7)                       # seed-fixed projection (deterministic across calls)
    Rp = rng.standard_normal((_STRUCT_N, 3))             # part colour (RGB) → phases
    Rr = rng.standard_normal((_STRUCT_N, 2))             # role (star, gravity-asym) → phases

    def _proj(R, e):
        e = np.asarray(e, dtype=float)
        e = e / (np.linalg.norm(e) + 1e-9)
        return (np.tanh(R @ e) + 1.0) * np.pi

    acc = np.zeros(_STRUCT_N, dtype=complex)
    for p in pids:
        yy, xx = np.where(parts == p)
        col = arr[yy, xx].mean(0)[:3]
        role = roles[p]                                  # (class, star, asym)
        bound = (_proj(Rp, col) + _proj(Rr, [role[1], role[2]])) % (2 * np.pi)   # part ⊛ role
        acc += np.exp(1j * bound)                        # superpose the bound parts
    ph = np.angle(acc) % (2 * np.pi)
    return np.concatenate([np.cos(ph), np.sin(ph)])


def _tex_dim() -> int:
    """Texture-signature width — DERIVED from the bank, not hardcoded: V1 marginals (VISUAL_DIM) ⊕ V2
    correlations (cross-orientation Δθ within each scale, + cross-scale Δθ for each ADJACENT octave
    pair). Octave bank (0.05, 0.10, 0.25) × 8 orientations → 24 + 3·4 + 2·5 = 46. Add a scale to the
    bank and this follows; nothing else in the facet needs touching."""
    from adapters.phase_visual import VISUAL_DIM, N_ORIENTATIONS, SPATIAL_FREQS
    S, O = len(SPATIAL_FREQS), N_ORIENTATIONS
    return VISUAL_DIM + S * (O // 2) + (S - 1) * (O // 2 + 1)


def _object_texture(frame, mask, retina):
    """The object's SURFACE as a V1→V2 texture signature — «мех или гладкий клубок» INSIDE one outline,
    the facet form/colour/structure are all blind to (a cat and a ball of yarn can share the silhouette,
    the mean colour AND the part-graph; the WEAVE is what separates them). V1 = the Gabor bank already
    run; V2 (Freeman & Simoncelli 2013) = CORRELATIONS across V1 channels — cross-orientation within
    scale ⊕ cross-scale energy correlations, ROTATION-AVERAGED over absolute orientation (only Δθ kept),
    so a fur rotated is still fur — the same invariance move _shape_signature gave form. Read over the
    silhouette's OWN grid cells (background excluded, like _mask_chroma) → the surface, not the scene.
    marg (V1, 1st order) ⊕ corr (V2, 2nd order), each unit. Probe 2026-07-07: fur↔yarn 93% through the
    real belief path (79% on the old 2-freq bank — the octave 0.05 lifted it), 8 real textures. None for
    a silhouette too small to carry a statistic (a silent channel — the object rides on form⊕colour⊕structure)."""
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.where(m)
    if len(xs) < 64:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if min(y1 - y0, x1 - x0) < 24:
        return None
    grid = int(np.clip(min(y1 - y0, x1 - x0) // 10, 6, 16))   # V2 RF scales with the object; cell ~10px
    loc = np.asarray(retina.encode_local(np.asarray(frame)[y0:y1, x0:x1], grid=grid))
    C = retina.n_channels
    E = np.abs(loc.reshape(C, grid, grid))
    from scipy.ndimage import zoom
    mc = m[y0:y1, x0:x1].astype(float)
    sel = (zoom(mc, (grid / mc.shape[0], grid / mc.shape[1]), order=1) > 0.5).ravel()
    if int(sel.sum()) < 4:                                    # too little surface inside the grid → silent
        return None
    S, O = len(retina.freqs), retina.n_orientations
    Ef = E.reshape(C, -1)[:, sel]                             # [C, surface cells only]
    marg = Ef.mean(1); marg = marg / (np.linalg.norm(marg) + 1e-9)       # V1 energy per channel
    En = Ef.reshape(S, O, -1)
    En = En - En.mean(2, keepdims=True)
    En = En / (np.linalg.norm(En, axis=2, keepdims=True) + 1e-9)         # spatial unit per channel
    corr = []
    for s in range(S):                                       # cross-orientation within scale, by Δθ
        for d in range(1, O // 2 + 1):
            corr.append(float(np.mean([En[s, o] @ En[s, (o + d) % O] for o in range(O)])))
    for s in range(S - 1):                                   # cross-scale between ADJACENT octaves, by Δθ
        for d in range(0, O // 2 + 1):
            corr.append(float(np.mean([En[s, o] @ En[s + 1, (o + d) % O] for o in range(O)])))
    corr = np.asarray(corr); corr = corr / (np.linalg.norm(corr) + 1e-9)
    v = np.concatenate([marg, corr])
    return v / (np.linalg.norm(v) + 1e-9)                     # (_tex_dim(),) unit — like the other facets


def _fuse_recognition(shape, colour, structure, texture=None, beta_s: float = 0.6, beta_t: float = 0.6):
    """Category feature = FORM ⊕ COLOUR ⊕ STRUCTURE ⊕ TEXTURE — the silhouette's frequency signature, the
    object's mean opponent colour, its part-graph FHRR signature, and its V1→V2 surface texture, each
    unit-normed then concatenated. Form is the outline, colour tells a red sign from a blue, structure
    tells «колесо под корпусом» from its mirror (which form+colour share), texture tells a cat from a
    ball of yarn (which share the outline, the colour AND the parts — only the WEAVE differs). beta_s /
    beta_t < 1 keep form/colour leading and structure/texture refining. Fixed dim 10+2+2·_STRUCT_N+_tex_dim()
    → the shape belief_core never re-projects; a uniform / colourless / silhouette-less / smooth object
    rides its silent channels (zeros). Whole unit-normed downstream by VisionConcepts."""
    if shape is None:
        return None
    s = np.asarray(shape, dtype=float)
    ns = float(np.linalg.norm(s))
    s = s / ns if ns > 1e-9 else s
    c = np.asarray(colour if colour is not None else np.zeros(2), dtype=float)
    nc = float(np.linalg.norm(c))
    c = c / nc if nc > 1e-9 else c
    st = np.asarray(structure if structure is not None else np.zeros(2 * _STRUCT_N), dtype=float)
    nst = float(np.linalg.norm(st))
    st = (beta_s * st / nst) if nst > 1e-9 else st
    tx = np.asarray(texture if texture is not None else np.zeros(_tex_dim()), dtype=float)
    ntx = float(np.linalg.norm(tx))
    tx = (beta_t * tx / ntx) if ntx > 1e-9 else tx
    return np.concatenate([s, c, st, tx])


def _part_roles(parts, pids):
    """Topological role of each part — REUSE role_topology over the parts' spatial co-occ. Returns
    {pid: (role, star, asym)}: role/star = centre-core vs periphery-detail (undirected shape); asym =
    the part's GRAVITY DIRECTION (+ = sits ABOVE, − = below). The co-occ is ORIENTED top→bottom (the
    higher part is the source), so the SAME role_topology.asym that carries causality reads part
    ARRANGEMENT — «колесо под корпусом» — which the holistic contour is blind to (a mirror flips the
    sign; probe 2026-07-06). No new mechanism: gravity is the ORDER the asym axis needs, as word order
    is in text. One level of the recursive scene>object>parts hierarchy."""
    if parts is None or len(pids) < 2:
        return {p: ("centre", 0.0, 0.0) for p in pids}
    cy = {p: float(np.where(parts == p)[0].mean()) for p in pids}    # row centroid — gravity order (y grows DOWN)
    co = {f"p{p}": {} for p in pids}
    inc = {f"p{p}": {} for p in pids}                                 # in-edge mirror (asym needs it)
    for dy, dx in ((1, 0), (0, 1)):
        a = parts[:-dy or None, :-dx or None]
        b = parts[dy:, dx:]
        m = (a != b) & (a >= 0) & (b >= 0)
        for pa, pb in zip(a[m], b[m]):
            src, dst = (pa, pb) if cy[pa] < cy[pb] else (pb, pa)      # HIGHER part = source → lower = sink
            ks, kd = f"p{src}", f"p{dst}"
            co[ks][kd] = co[ks].get(kd, 0.0) + 1.0
            inc[kd][ks] = inc[kd].get(ks, 0.0) + 1.0
    rt = type("_RT", (), {})()
    rt._word_cooc = co
    rt._word_cooc_in = inc
    from process.role_topology import role_class, node_role
    out = {}
    for p in pids:
        try:
            cls = role_class(rt, f"p{p}")
            r = node_role(rt, f"p{p}")
            out[p] = (cls or "periphery", float(r[0]) if r else 0.0, float(r[3]) if r else 0.0)
        except Exception:
            out[p] = ("periphery", 0.0, 0.0)
    return out


class ObjectTracker:
    """Objects as RIDING attractors. An object is a belief_core node whose prototype SLIDES with it
    frame-to-frame; identity is the CONTINUITY of that chain (front→profile→back stays ONE object),
    NOT class-recognition (which can't bridge those views — front↔back overlap ~0.3 on the wave
    feature; 11 probes confirmed low-level class recognition fails on real backgrounds). observe():
    the current view resonates with a tracked object → SAME, ride its prototype; no clear winner →
    a NEW object is planted. The wave SETTLES onto the nearest object (substrate-relative); reuses
    belief_core — no separate matcher. This subsumes «invariant recognition»: not needed, continuity
    carries identity (probe br_track_wave: riding held 25/25 through a turn, static lost it)."""

    # object PERMANENCE horizon: an object not re-seen in this many observe-ticks has driven out of the
    # world — forget it. The tracker holds SHORT-TERM continuity, not a lifelong registry; without this
    # `_protos` grew unbounded and _resonance re-plants ALL of them every parvo tick (O(n)), so a soak
    # starved parvo (objs 5→125, parvo 5.5→2.4Hz — the «здоровье узнавания» tail). ~40 ticks ≈ several
    # seconds at parvo pace; a thing gone that long is re-born fresh if it returns (place-memory is a
    # different organ). Bounding n_objects keeps resonance — and therefore parvo — fast.
    _STALE_TICKS = 40

    def __init__(self, n_units: int = 256, lr: float = 0.25, bar: float = 0.6, seed: int = 5):
        self._n = int(n_units)
        self.lr = float(lr)            # how fast the prototype rides toward the new view
        self.bar = float(bar)          # resonance below this = a different / new object
        self._seed = int(seed)
        self._protos: "dict[int, np.ndarray]" = {}     # object id → riding prototype feature
        self._thumbs: "dict[int, np.ndarray]" = {}     # object id → last-seen thumbnail (visual memory)
        self._chroma: "dict[int, np.ndarray]" = {}     # object id → last-seen opponent chroma (COLOUR memory)
        self._next = 0
        self._last_seen: "dict[int, int]" = {}
        self._tick = 0                 # monotonic observe counter (len(_frames) is capped → useless for recency)

    def _stands_out(self, feature):
        """⊙⊙⊙ WHAT STANDS OUT OF THE HABITUAL — the fourth floor to need this and the same law each
        time: the object address separates a thing from a stranger 0.277 raw and 1.022 as a residual,
        the view layout 0.165 and 0.896, a place only became readable as a residual. The tracker was
        the last one still comparing RAW features, and its symptom is the extreme case — on a driven
        street it collapsed to ONE identity over 300 frames, because at a fixed bar of 0.6 everything
        resonates with everything (two DIFFERENT city streets already sit at ~0.53).
        ⚠ Its own running mean, at its own rate: there is NO universal average view — measured, the
        mean of letters and the mean of a city are ANTI-correlated (−0.237), so each organ subtracts
        what IT habitually sees. First look has nothing to stand out against and passes through."""
        v = np.asarray(feature, dtype=float)
        m = getattr(self, "_habit", None)
        if m is None or m.shape != v.shape:
            self._habit = v.copy()
            return v
        self._habit = 0.98 * self._habit + 0.02 * v
        return v - self._habit

    def _resonance(self, feature):
        """Settle the feature onto the tracked-object attractors → (best_id, overlap, bar).

        ⊙ The bar is SUBSTRATE-RELATIVE, the same shape `see_object` uses for the same question: this
        proto stands out from the OTHER tracked ones (mean+σ over the rest), not a constant. A fixed
        0.6 was already wrong on raw features and would be doubly wrong on residuals, whose similarity
        distribution is different — leaving it would have swapped «one identity forever» for «a new
        identity every frame». Falls back to the declared bar while there are too few rivals to judge."""
        if not self._protos:
            return None, 0.0, self.bar
        from core.belief_core import BeliefCore
        bc = BeliefCore(n_units=self._n, seed=self._seed)
        for oid, proto in self._protos.items():
            bc.plant_belief(str(oid), self._stands_out(proto))
        settled = bc._settle(bc._project(self._stands_out(feature)), 80)
        sims = {k: float(np.cos(settled - xi).mean()) for k, xi in bc._nodes.items()}
        if not sims:
            return None, 0.0, self.bar
        key = max(sims, key=sims.get)
        rest = [v for k, v in sims.items() if k != key]
        bar = (float(np.mean(rest) + np.std(rest)) if len(rest) >= 3 else self.bar)
        return int(key), float(sims[key]), bar

    def observe(self, feature, thumb=None, chroma=None, t: int = 0, allow_new: bool = True):
        """Identify the object in this view — SAME tracked object (ride its prototype) or NEW (plant).
        Returns (object_id, is_new, overlap). Identity persists across views by the riding chain.
        `thumb` (a small crop) + `chroma` (the opponent a/b feature) are the VISUAL MEMORY — the held
        form ⊕ COLOUR refresh to the latest view, so a daydream / a glance away recalls it (form from the
        riding proto, colour wave-reconstructed from the held chroma — same L⊕ab as the live recall).

        allow_new=False — tunnel vision's other half: a familiar thing is recognised anywhere, but
        an UNKNOWN view outside the tunnel does not become an identity («пролетело — не заметил»)."""
        if feature is None or not np.any(feature):
            return None, False, 0.0
        feature = np.asarray(feature, dtype=float)
        self._tick += 1
        if self._protos:                                # forget objects long gone from view BEFORE the
            stale = [k for k, s in self._last_seen.items()   # resonance re-plants them — keeps it O(few)
                     if self._tick - s > self._STALE_TICKS]
            for k in stale:
                self._protos.pop(k, None); self._thumbs.pop(k, None)
                self._chroma.pop(k, None); self._last_seen.pop(k, None)
        oid, ov, _bar = self._resonance(feature)
        if oid is not None and ov >= _bar:
            self._protos[oid] = (1.0 - self.lr) * self._protos[oid] + self.lr * feature   # RIDE
            self._last_seen[oid] = self._tick
            if thumb is not None:
                self._thumbs[oid] = thumb               # refresh the held image to the latest view
            if chroma is not None:
                self._chroma[oid] = chroma              # refresh the held COLOUR (last view, not riding-averaged)
            return oid, False, ov
        if not allow_new:
            return None, False, ov
        nid = self._next
        self._next += 1
        self._protos[nid] = feature.copy()                  # a NEW object enters the scene
        self._last_seen[nid] = self._tick
        if thumb is not None:
            self._thumbs[nid] = thumb
        if chroma is not None:
            self._chroma[nid] = chroma
        return nid, True, ov

    @property
    def n_objects(self) -> int:
        return len(self._protos)


# CAMERA PRESENCE — a close moving body in a REAL camera = «someone is here», the third presence
# channel beside chat + typing. Motion FRACTION encodes closeness (a near person fills much of the
# frame, a distant one little) — the honest mono-camera signal, no depth needed. Geometric
# calibrations, not chem magic: a close body occupies a good chunk of the view, sensor noise / a
# distant flicker almost none.
_CAM_PRESENT_ENTER = 0.04   # ≥4% of the frame in motion → a close body arrived (the rising edge)
_CAM_PRESENT_STILL = 0.01   # <1% → still or empty; sustained ⇒ they left
_CAM_GONE_FRAMES = 30       # frames of stillness before presence drops (~3-6 s at webcam cadence) —
#                             hysteresis so a still moment isn't «gone» and doesn't re-fire the greet


class VideoStream:
    """Drive the predictive vision loop over a frame sequence; report focus + prediction error."""

    def __init__(self, runtime, n_fixations: int = 1, parvo_window: int = 5,
                 looming_threshold: float = 0.5, activity_window: int = 8):
        self.rt = runtime
        self.n_fixations = int(n_fixations)
        # integration windows: magno = THIS frame (~50ms, fast reaction to motion), parvo узнавание
        # accumulates over a window (~200ms @ ~40ms/frame) — awareness LAGS startle, stable to a
        # single-frame slip (Igor: 50ms cat reaction / 200-300ms human depth — a window, not latency).
        self.parvo_window = int(parvo_window)
        self._window: list = []                  # recent foci — the parvo integration window
        self._prev_parvo: Optional[str] = None
        # looming startle fires above this radial-expansion rate; calibrate on a real POV video
        # (a fast approach = угроза, a slow one = friend walking — only the fast one should jolt).
        self.looming_threshold = float(looming_threshold)
        # OBJECT segmentation + tracking — a window of egomotion-compensated frames → temporal-activity
        # mask (the object stands out by its own motion) → silhouette wave-feature → RIDING attractor.
        # The object is held by CONTINUITY through view-changes, NOT recognised by class — assembled
        # from the body_rotate / face.mp4 probes (DINOv2-free; replaces the disproven innate _face_score).
        self.activity_window = int(activity_window)
        self._frames: list = []                  # recent frames, warped into the latest frame's coords
        from adapters.phase_visual import default_adapter
        from adapters.phase_chromatic import ChromaticPhaseAdapter
        self._retina = default_adapter()
        self._chroma = ChromaticPhaseAdapter(grid=6)   # foveal colour for RECALL — finer than parvo-recognition
        #                                                grid 2 (which upsamples to ~monochrome) yet coarser than form 16
        self._tracker = ObjectTracker()
        # FORM⊕COLOUR recognition — a DEDICATED organ (its own VisionConcepts) keyed on the object's
        # silhouette frequency signature (_shape_signature) FUSED with its mean opponent colour, NOT the
        # shared vision_concepts: that one is fed the 24-d parvo envelope, and belief_core rebuilds its
        # projection on a dim change — a 12-d form⊕colour would thrash it. The Gabor foveal proto
        # (8192-d) that used to label objects was probe-NEG on category. Form is what a truck's OUTLINE
        # is; colour is what a red sign is (the outline can't tell it from a blue one) — узнавание reads
        # BOTH (probe: form-only is a coin-flip on colour, the fusion recovers it without losing form).
        from core.vision_concepts import VisionConcepts
        self._shape_concepts = VisionConcepts(n_units=128, seed=17)
        # PROPERTY concepts — the SAME primitive on a SINGLE facet, so a facet can be SPOKEN, not only
        # fused into a category: colour from the opponent, surface from the V1→V2 texture. Learned by the
        # user's «серая, пушистая» (teacher that decays), recognised back for «какое оно». Texture is dense
        # (all surfaces cos>0.9) so belief settle collapses on it raw (probe 07-07: 7%); DECORRELATE it —
        # subtract the running-mean texture (cortical divisive-norm) — and belief separates (76%). The
        # opponent is already decorrelated (r−g, b−y), so colour plants directly (63%).
        from collections import deque
        self._colour_concepts = VisionConcepts(n_units=64, seed=19)    # opponent → «серый/красный»
        self._texture_concepts = VisionConcepts(n_units=128, seed=23)  # decorrelated V2 → «пушистое/гладкое»
        self._texture_hist = deque(maxlen=200)   # recent textures → their mean is the decorrelation baseline
        self._last_shape = None           # the foveal object's silhouette signature (form half)
        self._last_form_colour = None     # the foveal object's mean opponent colour (colour half)
        self._last_structure = None       # the foveal object's part-graph FHRR signature (structure half)
        self._last_texture = None         # the foveal object's V1→V2 surface texture (the surface facet)
        self._shape_conf = 0.0            # running recognition confidence (the «earns it» read)
        self._shape_teacher_w = 1.0       # teacher-decay: 1 = leans on naming/DINO, →0 as shapes are learned
        # LEARNED SEMANTIC field — the road/verge layer EARNED from the retina (Gabor⊕chroma); the sim's
        # GT semantic is the TEACHER that dies (weight to S1). Once the prototypes mature the field reads
        # the LEARNED layer; the teacher keeps guarding the rare hazards (red/ped) until they're learned.
        from process.learned_semantic import LearnedSemantic
        self._learned_sem = LearnedSemantic(grid=8)
        self._sem_teacher_w = 1.0         # exposed maturation read: 1 = pure teacher, →0 as the eye earns it
        self._use_learned_sem = True      # toggle: field reads the LEARNED layer once mature (else pure teacher)
        self._last_mask = None            # last object mask + frame + id — for hierarchy()
        self._last_frame_arr = None
        self._coherence_map = None        # MT motion-coherence layer — bright on a motion-defined form (reading)
        # READING — a LONG raw-frame window (the flicker averages out over ~1s) + the throttled directional
        # read-map + its saccadic scan path. Filled only while a motion-defined form is present; farneback is
        # ~150ms so it recomputes every few thick ticks and the eye reads off the cache between.
        from collections import deque as _deque
        self._read_frames = _deque(maxlen=16)   # raw window for the reading map — ~16 frames is the MT sweet spot
        #                                          (clean glyphs at ~290ms full-res; longer only adds cost)
        self._read_map = None                   # 1 − direction-coherence, letters bright
        self._read_scan = []                    # fixation path [{x,y,r,row}] in reading order
        self._read_labels = []                  # the letter belief recognises at each fixation (None = unsure)
        self._read_tick = 0                     # throttle counter for the costly farneback pass
        # LETTER recognition — a glyph is an ATTRACTOR in a belief field (same organ as shapes/colours), keyed
        # on the fovea's RETINOTOPIC feature (encode_local — WHERE the strokes sit). The foveal feature is
        # dominated by a common component («ink is centred here», cos 0.84 between letters → belief collapses to
        # one basin, 3%); DECORRELATE it by subtracting the running-mean recent letter (cortical divisive-norm,
        # the SAME cure the texture facet uses) → belief separates the alphabet (probe 2026-07-13: 92%). The
        # teacher (a named line) grounds glyphs; recognition then reads them back, teacher decaying as it learns.
        self._letter_concepts = VisionConcepts(n_units=256, seed=29)
        self._letter_hist = _deque(maxlen=60)   # recent letter features → their mean is the decorrelation baseline
        self._read_teacher_w = 1.0              # teacher-decay: 1 = leans on naming, →0 as glyphs are learned
        self._drawing = None                    # last hand-drawing: {traj, ink, …} — the motor echo of reading
        self._letter_forms = {}                 # imprinted DRAWABLE form per glyph — the hand draws from memory
        self._object_forms = {}                 # imprinted DRAWABLE form per NAMED thing (shape/object) it has SEEN
        self._form_concepts = VisionConcepts(n_units=256, seed=31)   # SHAPE/object recognition (separate from letters)
        self._form_hist = _deque(maxlen=60)     # decorrelation baseline for shape features (own, not letters')
        self._last_form_name = None             # last named shape — context for the next recognition's prior
        self._word_memory = set()               # KNOWN words — the top-down prior that corrects noisy letters
        self._last_object_id = None
        self._last_chroma = None          # current foveal opponent chroma — the COLOUR half of recall (a/b)
        # What was learned in an earlier life — hydrated here rather than at load, so a runtime that
        # never opens an eye still never pays for building one.
        self.learned_from_dict(getattr(runtime, "_vision_saved", None))

    # ── persistence — the alphabet and the shapes must outlive the process ────────────
    def learned_to_dict(self) -> dict:
        """Everything the eye LEARNED: what it recognises (letters, shapes) and what it can DRAW.

        The two are separate traces on purpose — the key you recognise by is not the shape you can
        draw — so both are kept. Without this, «📖 выучить алфавит» had to be re-pressed every boot,
        and the substrate could not draw a letter it had known yesterday."""
        def _forms(d):
            return {k: [[round(float(v), 4) for v in row] for row in np.asarray(f)]
                    for k, f in (d or {}).items()}
        return {
            "letter_concepts": self._letter_concepts.to_dict(),
            "form_concepts": self._form_concepts.to_dict(),
            # OBJECT recognition by show-and-tell («это человек») and its named FACETS («цвет серый»,
            # «поверхность пушистая») — these learn persistently via name_object /
            # learn_object_properties, but were dropped on every reload: the eye woke up unable to
            # recognise an object it had been taught, and re-teaching was the only way. Same shape as
            # the scene map's gap (Igor 07-24 audit). VisionConcepts serialises fine — it just was
            # never in the bundle.
            "shape_concepts": self._shape_concepts.to_dict(),
            "colour_concepts": self._colour_concepts.to_dict(),
            "texture_concepts": self._texture_concepts.to_dict(),
            "letter_forms": _forms(self._letter_forms),
            "object_forms": _forms(self._object_forms),
            "word_memory": sorted(self._word_memory),
            # the teacher-decay curves — «вес к S1» is a lifetime measure, not a per-session one
            "read_teacher_w": float(getattr(self, "_read_teacher_w", 1.0)),
            "sem_teacher_w": float(getattr(self, "_sem_teacher_w", 1.0)),
            "shape_teacher_w": float(getattr(self, "_shape_teacher_w", 1.0)),
        }

    def learned_from_dict(self, d: "dict | None") -> None:
        """Wake up remembering. Deliberately NOT wrapped in a silent except: a swallowed error here
        looks exactly like «nothing was ever learned», and that is the one failure that must never be
        quiet — it hid this very bug (the ctor's parameter is `runtime`, not `rt`, so the lookup threw
        NameError and the whole learned life was dropped without a word)."""
        if not d:
            return
        from core.vision_concepts import VisionConcepts
        self._letter_concepts = VisionConcepts.from_dict(d.get("letter_concepts") or {})
        self._form_concepts = VisionConcepts.from_dict(d.get("form_concepts") or {})
        # taught objects + their facets — restore only when the bundle carries them (old bundles
        # keep the fresh __init__ organs, so a pre-fix save doesn't wipe a running session)
        if d.get("shape_concepts"):
            self._shape_concepts = VisionConcepts.from_dict(d["shape_concepts"])
        if d.get("colour_concepts"):
            self._colour_concepts = VisionConcepts.from_dict(d["colour_concepts"])
        if d.get("texture_concepts"):
            self._texture_concepts = VisionConcepts.from_dict(d["texture_concepts"])
        self._letter_forms = {k: np.asarray(f, dtype=float)
                              for k, f in (d.get("letter_forms") or {}).items()}
        self._object_forms = {k: np.asarray(f, dtype=float)
                              for k, f in (d.get("object_forms") or {}).items()}
        self._word_memory = set(d.get("word_memory") or [])
        self._read_teacher_w = float(d.get("read_teacher_w", 1.0))
        self._sem_teacher_w = float(d.get("sem_teacher_w", 1.0))
        self._shape_teacher_w = float(d.get("shape_teacher_w", 1.0))

    def _focus(self, fixations: list, expected: Optional[str] = None) -> Optional[str]:
        """FOCUS = the loudest WAVE — what occupies the «inner space of thought». Amplitude = the
        recognition strength, RAISED for the UNEXPECTED (a concept the wave didn't predict): the
        prediction error makes it louder, so the new / looming thing steals focus — the cyclist over
        the familiar friend. argmax amplitude across the scene's objects, not a bare majority."""
        amps: dict = {}
        for f in fixations:
            c = f.get("concept")
            if not c:
                continue
            amp = float(f.get("score", 0.0))
            if expected and c != expected:
                amp += 0.5                      # unexpected → louder (prediction-error boost)
            amps[c] = max(amps.get(c, 0.0), amp)
        return max(amps, key=amps.get) if amps else None

    @staticmethod
    def _warp(f, dx, dy, s, cy, cx):
        """Shift ⊕ scale a held frame into the new frame's coordinates (egomotion compensation)."""
        out = np.roll(np.roll(f, int(dy), axis=0), int(dx), axis=1)
        if abs(s - 1.0) > 1e-3:
            try:
                out = _warp_scale(out, s, cy, cx)
            except Exception:
                pass
        return out

    def _push_frame(self, arr, dx=None, dy=None, s=None):
        """Accrue an egomotion-COMPENSATED window: warp the held frames into the new frame's coords
        (shift from `_egomotion` ⊕ scale from `_global_scale`) so the BACKGROUND is stable across the
        window and `_temporal_activity` sees only the object's OWN motion. Bounded to activity_window.
        The caller passes the already-computed self-motion (dx,dy,s) so it isn't recomputed per frame."""
        # ⊙⊙⊙⊙ ОКНО ЖИВЁТ НА ОПОРНОЙ СЕТКЕ, и это следует из того, КТО его читает. На ездовом
        # тракте — никто, кому нужна плотность: `_segment_objects` при живой глубине выходит
        # ПЕРВОЙ СТРОКОЙ (`_depth_segments`), `_motion_coherence` считается только когда глубины
        # нет, а `_temporal_activity` даёт БУЛЕВО из средних. То есть полнокадровое окно
        # варпилось каждый тик почти ни для кого: 104 мс на шесть мест (`vision_scaling_probe`).
        # ⊙ И это ещё физиология, а не только цена: движение — величина МАГНО, а магно по
        # определению НИЗКОЧАСТОТЕН по пространству (шапка `phase_visual`: «coarse 0.05 — что
        # магно actually wants»). Считать его на самой плотной сетке — противоречие в терминах.
        from adapters.phase_visual import look as _lookw
        _lk = _lookw(arr)
        _kw = np.shape(_lk.field)[1] / max(np.shape(arr)[1], 1)  # пиксельные сдвиги — в единицы окна
        g = _lk.grey if np.ndim(_lk.field) == 3 else np.asarray(_lk.field, dtype=float)
        prev = getattr(self, "_prev_frame", None)
        if self._frames and prev is not None and getattr(prev, "shape", None) == arr.shape:
            try:
                if dx is None:
                    dx, dy = _egomotion(prev, arr); s = _global_scale(prev, arr)
                dx, dy = float(dx) * _kw, float(dy) * _kw
                h, w = g.shape
                # ⊙ ОДНОЙ СТОПКОЙ, а не покадрово: параметры эгодвижения у всех кадров окна ОДНИ.
                rolled = [np.roll(np.roll(f, int(dy), axis=0), int(dx), axis=1) for f in self._frames]
                self._frames = (_warp_batch(rolled, s, h / 2.0, w / 2.0)
                                if abs(s - 1.0) > 1e-3 and rolled else rolled)
            except Exception:
                pass
        self._frames.append(g)
        self._frames = self._frames[-self.activity_window:]

    def _field_movers(self, dx, dy, scale, rel_thick, depth=None):
        """Standing-mass blobs + their velocities for the affordance field's time race. Centroids are
        matched thick-to-thick with the PREVIOUS frame's centroids warped by the SAME egomotion
        (dx,dy,scale) the window warp uses — otherwise my own motion reads as «everything moves»
        (probe v1: an uncompensated diff gave the crosser +200px/s sideways). Top-3 blobs.
        Returns the BEV field's mover contract: (col_px, own_nearness, rad_px, vx_px_s, vt_s) —
        the blob's own depth and its RATE, which the projection turns into world velocities.
        `depth` — the caller's tick-consistent snapshot (a parallel thin tick republishes _depth_map)."""
        from process.affordance_field import ground_domain
        depth = self._depth_map if depth is None else depth
        y0, lower, excess, gate, _med = ground_domain(depth)
        h, w = depth.shape
        dmax = float(np.max(depth)) + 1e-9
        blobs = []
        m = excess > gate
        if m.any():
            from scipy.ndimage import label as _label
            lbl, n = _label(m)
            sizes = np.bincount(lbl.ravel()); sizes[0] = 0
            for i in np.argsort(sizes)[::-1][:3]:
                if sizes[i] < 8:
                    break
                ys, xs = np.where(lbl == i)
                blobs.append((float(ys.mean()) + y0, float(xs.mean()),
                              float(np.sqrt(sizes[i] / np.pi)),
                              float(np.median(lower[ys, xs])) / dmax))    # retina coords + own t
        dt = max(float(rel_thick) * 0.18, 1e-3)
        # A mass has INERTIA — its velocity cannot jump tick to tick (Igor: «мир не меняется
        # мгновенно; расчёт от кадра к кадру не должен скакать»). The raw two-tick centroid diff
        # divided by 0.18s turned every pixel of segmentation noise into a huge velocity spike:
        # the mover's bump breathed, φ breathed, v_open jumped by 0.66 p90 on an EMPTY straight
        # (jitter probe 2026-07-05). Tracks now carry the constant-velocity MLE — the cumulative
        # mean v̂ += (v_meas − v̂)/n — with a self-relative residual reset: a residual above the
        # track's own spread = a real manoeuvre, restart the estimate. Not an EMA primitive: n
        # grows, the estimator converges; the reset is what keeps it honest under turns.
        tracks = getattr(self, "_mover_tracks", [])
        new_tracks = []
        movers = []
        for (ry, rx, rad, t_m) in blobs:
            best = None
            for tr in tracks:
                wy2 = (tr["y"] - h / 2.0) * scale + h / 2.0 + dy
                wx2 = (tr["x"] - w / 2.0) * scale + w / 2.0 + dx
                d2 = (wy2 - ry) ** 2 + (wx2 - rx) ** 2
                if d2 < 25 ** 2 and (best is None or d2 < best[0]):
                    best = (d2, wy2, wx2, tr)
            if best is None:
                new_tracks.append({"y": ry, "x": rx, "t": t_m, "vy": 0.0, "vx": 0.0,
                                   "vt": 0.0, "n": 0, "r2": 0.0})
                continue
            _d2, wy2, wx2, tr = best
            tracks.remove(tr)                              # one blob per track
            vy_m, vx_m = (ry - wy2) / dt, (rx - wx2) / dt
            vt_m = (t_m - tr["t"]) / dt
            n = tr["n"]
            if n >= 1:
                res = float(np.hypot(vy_m - tr["vy"], vx_m - tr["vx"]))
                sig = float(np.sqrt(tr["r2"] / max(n, 1))) + 1e-6
                if n >= 3 and res > 2.5 * sig:
                    n = 0                                  # manoeuvre — the constant-v model broke
                else:
                    tr["r2"] += res * res
            k = 1.0 / (n + 1.0)
            tr["vy"] += (vy_m - tr["vy"]) * k
            tr["vx"] += (vx_m - tr["vx"]) * k
            tr["vt"] += (vt_m - tr["vt"]) * k
            tr["n"] = n + 1
            tr["y"], tr["x"], tr["t"] = ry, rx, t_m
            new_tracks.append(tr)
            # a MOVER is a mass that would displace by more than its own size within the field's
            # horizon (~2s) — its own radius sets the scale. Static masses (buildings, poles) stay
            # geometry (the occupied cells already carry them); listing them as movers double-counted
            # and, with the uncertainty cone, inflated them into road-blockers (deadlock 2026-07-03).
            if float(np.hypot(tr["vy"], tr["vx"])) * 2.0 > rad:
                movers.append((rx, t_m, rad, tr["vx"], tr["vt"]))   # the projection's mover contract
        self._mover_tracks = new_tracks
        return movers

    def _select_gaze(self, arr, full: bool = True):
        """GAZE SELECTION — the fast half of foveation (the fast-thin steering tick runs ONLY this):
        saccade priority (contrast ⊕ colour ⊕ motion ⊕ centre) × the forward-gaze horizon band ×
        smooth pursuit → the fovea; plus depth-nearness at the gaze («близко впереди» → NE). Updates
        `_last_fovea` / `_gaze` / `_last_nearness` and returns (gx, gy, fov_mask, g, H, W) for the
        thick path to continue with (segmentation, foveal encode, tracking).

        ⊙⊙⊙⊙ ВЫБОР ВЗГЛЯДА ЖИВЁТ НА ОПОРНОЙ СЕТКЕ. Выход отсюда — НОРМИРОВАННАЯ точка и два скаляра;
        ни одна из этих величин не становится точнее от шестнадцатикратной выборки. Мерено
        (`vision_scaling_probe`): при росте стороны вчетверо это место росло в 31 раз — больше всех.
        ⊙ `full=False` (тонкий тик) — маска фовеи и полный серый НЕ строятся: тонкий вызов их
        отбрасывал, а стоили они полнокадровых `mgrid` и `_grey`. Толстому они нужны, и он их берёт
        на ПОЛНОЙ плотности — фовея и есть то единственное, что читает источник как он есть."""
        from adapters.phase_visual import look as _look
        from process.saccade import priority_map
        arr = np.asarray(arr)
        fld = _look(arr).field                          # ПОЛЕ — одна выборка на кадр, на всех
        H, W = fld.shape[0], fld.shape[1]                # величины ниже — В ЕДИНИЦАХ ПОЛЯ
        click, age = getattr(self, "_focus_point", None), float(getattr(self, "_focus_age", 0))
        if click is not None and age > 0:               # a click saccade holds the gaze ~1.5s of REAL time
            gx, gy = click                              # (age counts 180ms design ticks; a slow cadence
            self._focus_age = age - getattr(self, "_dt_rel", 1.0)   # burns them faster, not longer)
        else:
            try:
                prio = priority_map(fld, self._frames[-2] if len(self._frames) >= 2 else None)
                # top-down DRIVING prior — the eye looks AHEAD along the road (the horizon band where the
                # lane lines converge on the apex), not down at the bright markings under the bonnet nor out
                # at the verge / oncoming car. A soft forward-gaze band lets the van-point win, so gaze tracks
                # «куда ехать» over the loudest bottom-up contrast — the missing top-down the audit flagged.
                # top-down «куда приехать» band — centered on the PATH-END row (not a fixed horizon), so
                # in a bend the eye rides up INTO the corner where the descent leads. lt = (col, row) frac.
                lt_x, lt_y = getattr(self, "_look_target", (0.5, 0.42))
                _yy = getattr(self, "_yy_grid", None)
                if _yy is None or _yy.shape != prio.shape:
                    _yy = self._yy_grid = np.mgrid[0:H, 0:W][0].astype(float)
                prio = prio * (0.55 + 0.45 * np.exp(-((_yy - lt_y * H) / (0.20 * H)) ** 2))
                # TUNNEL VISION — the useful field of view NARROWS with speed (Igor: «как не
                # замечать лишнего»): a racer doesn't inspect roadside trees, they stream by as
                # flow. The tunnel is the horizon band's lateral twin, width ∝ 1/own-pace: standing
                # still it is wide open (curiosity intact), at full pace the eye holds the vanishing
                # region. The floor keeps STRONG peripheral motion able to steal a saccade (a
                # crosser stepping out) — the magno reflexes (looming, field) see the whole frame
                # regardless. Recognition follows the eye, so this is what stops the tracker from
                # birthing a proto per roadside glance at speed (objs 119→195/6min soak).
                _spd_t = float(np.clip((float(getattr(self, "_last_speed", 1.0)) - 1.0) / 0.04,
                                       0.0, 1.0))
                _sig_t = 0.45 / (1.0 + 2.2 * _spd_t)
                self._tunnel_sigma = _sig_t
                _xn = getattr(self, "_tunnel_xn", None)
                if _xn is None or _xn.shape[1] != W:
                    _xn = self._tunnel_xn = (np.arange(W, dtype=float) / max(W - 1, 1))[None, :]
                prio = prio * (0.25 + 0.75 * np.exp(-0.5 * ((_xn - lt_x) / _sig_t) ** 2))  # tunnel on the LOOK dir
                # ⊙⊙⊙ THE GAZE IS A HELD STATE, not an argmax over a stack (Igor 07-27: «поле у нас
                # сохраняется и обновляется точечно, а не перестраивается каждый раз; картинка тоже
                # меняется постепенно, значит взгляд не может скакать каждый кадр»). Everything above
                # is DRIVE — bottom-up salience shaped by where the road leads and how fast we go; it
                # stays. What was WRONG is below: the eye used to be re-chosen every frame and its
                # continuity was manufactured by a pursuit gaussian around the previous pick. Measured:
                # remove that multiplier and real jumps go 1% → 7%, because the eye had nowhere to
                # STAND. Now it stands, and the same three operations the field already runs decide
                # whether it keeps standing (`belief_core` §6-7, `wave-operations`):
                #   · COMPETITION — the held point keeps the eye unless a rival's drive beats it;
                #   · FATIGUE — holding tires (the relay's own repetition-suppression form, and the
                #     same HALF_SATURATED), so a long hold yields to an ordinary rival: that IS the
                #     saccade, and it is why the eye leaves a thing it has finished looking at;
                #   · RELAXATION — when nothing is loud the tired hold loses to whatever is next, and
                #     the gaze WANDERS: «в аттракторы не падает, смотришь то туда, то сюда».
                # ⊙⊙⊙⊙ …и физика удержания живёт ТЕПЕРЬ В ОДНОМ МЕСТЕ (`saccade.hold_gaze`). Она
                # была написана здесь, а глаз восприятия (`feed_visual_field` → `saccade`) её не
                # имел вовсе — брал argmax заново каждый кадр. Два глаза на один вопрос, и карту
                # кормил тот, у которого состояния не было. Строки не переехали «для красоты»:
                # пока копия была одна на два тракта, «взгляд стоит» было верно про руль и ложно
                # про карту, а прочесть это по коду было нельзя.
                from process.saccade import hold_gaze
                st = getattr(self, "_gaze_state", None)
                if st is None:
                    st = self._gaze_state = {}
                gx, gy = hold_gaze(prio, st)
            except Exception:
                gx, gy = 0.5, 0.5
        self._gaze = (gx, gy)                            # remember the gaze for next frame's pursuit
        # ⊙ ОДНО объявление фовеи на проект (`saccade.FOVEA_PX`): круг вождения и кроп восприятия —
        # одна и та же фовея, и её радиус задан в ПИКСЕЛЯХ, поэтому угловой размер сжимается вместе с
        # плотностью источника. Прежние `0.30·min(H,W)` были ТРЕТЬИМ объявлением того же понятия.
        from process.saccade import fovea_radius as _fov_r
        sh, sw = arr.shape[0], arr.shape[1]             # ИСТОЧНИК: фовея объявлена в ЕГО пикселях
        rad = max(6, int(_fov_r((sh, sw))))             # round fovea — central high-acuity zone
        self._last_fovea = {"cx": round(gx, 3), "cy": round(gy, 3), "r": round(rad / min(sh, sw), 3)}
        depth = getattr(self, "_depth_map", None)       # stereo disparity (opt-in); None on the mono path
        # DEPTH as distance — the gaze's nearness RELATIVE to the scene: a focus markedly closer than its
        # surroundings = «что-то близко впереди» (a wall, a car), which jolts NE the same way looming does.
        # Substrate-relative (fovea vs scene median), not an absolute metre — the substrate feels «ближе», not «5 м».
        self._last_nearness = 0.0
        if depth is not None:
            # ⊙ БЛИЗОСТЬ СУБСТРАТ-ОТНОСИТЕЛЬНА (фовея против медианы сцены) — а такая величина от
            # плотности не зависит: она и считается на поле, вместе со своей маской.
            dfl = _look(depth).field
            fh, fw = dfl.shape[0], dfl.shape[1]
            rf = max(2.0, rad * fh / max(1, sh))
            _yo, _xo = np.ogrid[0:fh, 0:fw]
            fov_f = ((_xo - gx * fw) ** 2 + (_yo - gy * fh) ** 2) <= rf * rf
            depth = dfl
            near = float(dfl[fov_f].mean()) - float(np.median(dfl))
            self._last_nearness = round(near, 2)
            # SUBSTRATE-RELATIVE «близко впереди»: the fovea is nearer than the scene's OWN depth spread, not a
            # magic disparity number tied to the sim's parallax — so it works on ANY camera (real stereo has a
            # different disparity scale). Jolt ∝ how many spreads it stands out (like looming). (audit M5)
            spread = float(np.std(depth)) + 1e-6
            # «близко впереди» → the tonic discomfort organ: the fovea standing nearer than the
            # scene's own depth spread is a bodily load (how many spreads it stands out is the raw,
            # substrate-relative — works on any camera). `_feel` scales it against nearness's own
            # rest-scale. Subsumes the old outlier-jolt appraisal (one organ, not per-grain triggers).
            self.rt._feel("near", max(0.0, near) / spread)
        # (The corridor/severity/drift path-block primitive lived here one day — 2026-07-02/03. The
        # AFFORDANCE FIELD subsumed it (probe 8/8): built on the thick tick in feed_frame, read by
        # the motor as its held «чувство степеней свободы» — see process/affordance_field.py.)
        if not full:
            return gx, gy, None, None, sh, sw           # тонкий тик их и отбрасывал
        # ФОВЕЯ — единственное, что читает источник как он есть: её радиус объявлен в его пикселях.
        # ⊙ `ogrid` вместо `mgrid`: маске нужен БРОДКАСТ, а не две полнокадровые решётки (4 мс).
        _yo, _xo = np.ogrid[0:sh, 0:sw]
        fov = ((_xo - int(gx * sw)) ** 2 + (_yo - int(gy * sh)) ** 2) <= rad * rad
        # ⊙ ЯРКОСТЬ ИСТОЧНИКА — ЛЕНИВЫЙ канал взгляда, а не проход на каждый толстый тик:
        # её тянут только фовеальный кроп (там хватит кропа) и чтение (там нужен весь кадр,
        # но оно и включается лишь на текстовой сцене). Отдаётся сам ВЗГЛЯД — спросит, кому надо.
        return gx, gy, fov, _look(arr), sh, sw

    def _track_object(self, frame, gaze=None):
        """Active FOVEATION (biology) → (object_id, is_new). The gaze lands on the most INTERESTING point
        (see `_select_gaze` — the fast half); the FOVEA is a ROUND high-acuity patch there, and ONLY it
        enters the wave — the periphery is suppressed (the input IS the aperture, no extra denoise).
        Tracked as a riding attractor. Other movers are SEEN (peripheral outlines `_last_masks`), drawn
        dim, not the focus. Blank fovea → (None, False).

        `gaze=(gx, gy)` — a parallel parvo tick CONSUMES the thin-owned gaze instead of moving it
        (the _select_gaze double-writer mine): the fovea mask is rebuilt on THIS frame at that spot,
        and none of the gaze/fovea/nearness state is touched."""
        # ⊙⊙⊙⊙ FLOAT32 — И ЭТО ПРО ТО, ЧЕМ СУБСТРАТ ЖИВЁТ (Игорь 08-01: «у нас волновой субстрат
        # не сильно пиксельный»). Пиксель несёт ВОСЕМЬ бит; у float32 мантисса 24 — в 65 тысяч раз
        # больше, чем в данных вообще есть. Всё, что субстрат из кадра добывает, — фазы, разбросы,
        # средние по маскам, — живёт далеко выше уровня, где float32 отличается от float64. Банк
        # переведён 07-30, и там cos с прежним совпал до 1.0000000000.
        # ⚠ Плата названа честно: бит-в-бит теряется НИЖЕ ПО ТЕЧЕНИЮ ВЕЗДЕ, поэтому гейты после
        # такой правки СУДЯТ, а не сверяются. ⊗ Прежний отказ был от uint8 и по другой причине —
        # тихое ПЕРЕПОЛНЕНИЕ на вычитаниях у семи читателей `_last_frame_arr`; у float32 арифметика
        # та же, и это возражение к нему не относится.
        arr = np.asarray(frame, dtype=np.float32)
        from process.saccade import fovea_radius as _fov_r   # нужен ОБЕИМ ветвям ниже
        if gaze is None:
            # ⊙ СЫРОЙ кадр, а не его float64-копия: выборка поля памятлива по ТОЖДЕСТВУ, и с копией
            # тонкий тик и толстый считали бы одно и то же поле дважды за кадр.
            gx, gy, fov, _lk, H, W = self._select_gaze(frame)
        else:
            from adapters.phase_visual import look as _lookt
            _lk = _lookt(frame)
            H, W = np.shape(arr)[0], np.shape(arr)[1]
            gx, gy = float(gaze[0]), float(gaze[1])
            rad = max(6, int(_fov_r((H, W))))           # same round fovea _select_gaze builds
            cx, cy = int(gx * W), int(gy * H)
            yy, xx = np.mgrid[0:H, 0:W]
            fov = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2
        depth = getattr(self, "_depth_map", None)       # stereo disparity (opt-in); None on the mono path
        # взгляд вождения — тот же держащийся, что ведёт фовею (`_gaze_state`); порог обнаружения
        # локален к нему, см. `_depth_segments`
        self._last_masks = _segment_objects(
            self._frames, depth, gaze=(getattr(self, "_gaze_state", None) or {}).get("gaze"),
            out_hw=(H, W))
        # MT motion-coherence layer — an available slice of vision (drive preview + the reading arc's input).
        # On a plain scene the map is faint/empty; on a motion-defined form (text from flicker) the figure
        # lifts out where energy sees only noise (probe 2026-07-13). Computed on the mono path only (stereo
        # depth already binds figure/ground); one blur pass over the held window, so it's cheap.
        self._coherence_map = _motion_coherence(self._frames) if depth is None else None
        # READING — when a motion-defined form is PRESENT (the cheap scalar coherence found a coherent figure),
        # the eye reads it: accrue the long raw window, and every few ticks recompute the directional read-map
        # (farneback, ~150ms) + its left-to-right saccade path. Between recomputes the scan rides the cache, so
        # the costly flow runs ~1/sec while the fovea sweeps the line each frame. Off a text scene → cleared.
        # gate: a motion-defined form is present AND energy sees NO compact object — a coherently-moving
        # CAR is an object (energy binds it), not text, so it must not pay the ~150ms farneback nor read as
        # letters. Text is where coherence lifts a figure but energy only flickers (probe 2026-07-13).
        e_compact = any(0.01 < float(m.mean()) < 0.6 for m in _temporal_activity(self._frames))
        # TEXT present → read it. STATIC text (dark ink on a light page, seen at a glance — how a human
        # reads, no movement) OR MOTION-defined text (a coherence figure). Not a compact energy object (a
        # car). Static is primary; motion is the overlay for text a still frame can't carry (probe 07-13).
        text_here = False
        if depth is None and not e_compact:
            g = _lk.grey_src                             # ЧТЕНИЕ — единственный, кому нужен весь кадр
            mx = float(g.max())                          # dark ink is a MINORITY on a light page, so measure
            ink = float((g < 0.6 * mx).mean()) if mx > 5 else 0.0   # the fraction notably darker than the paper
            static_text = (0.01 < ink < 0.5) and (mx - float(g.min()) > 40)   # dark structure on a light field
            text_here = static_text or bool(self._coherence_summary().get("present"))
        if text_here:
            self._read_frames.append(g)
            self._read_tick += 1
            fw = np.asarray(list(self._read_frames), dtype=float)
            moved = (float((fw - fw.mean((1, 2), keepdims=True)).std(0).mean())
                     if len(self._read_frames) > 1 else 0.0)
            is_static = moved <= 0.5
            # STATIC contrast is cheap → recompute every tick (a page is read at a glance); MOTION energy is
            # ~290ms → throttle it, the eye dwells on the moving line and reads off the cache between.
            if is_static or self._read_map is None or self._read_tick % 4 == 1:
                rm = _read_coherence(list(self._read_frames))
                if rm is not None:
                    from process.saccade import reading_scan
                    self._read_map = rm
                    self._read_scan = reading_scan(rm)
                    self._read_frame_gray = g            # recognise on the crisp glyph for a still page
                    self._read_from_frame = is_static
                    self._read_labels = [self._recognise_letter(f) for f in self._read_scan]
        else:
            if self._read_frames:
                self._read_frames.clear()
            self._read_map = None
            self._read_scan = []
            self._read_labels = []
            self._read_from_frame = False
        self._last_mask = fov                           # the foveal region (parts cluster within it)
        # the SHAPE the eye is on — the silhouette of the figure-ground object under the fovea, read as
        # its frequency signature (the V4 contour organ) PLUS its mean opponent colour. Feeds category
        # by FORM⊕COLOUR; both None on open road (no figure under the fovea).
        self._last_shape = None
        self._last_form_colour = None
        self._last_structure = None
        self._last_texture = None
        if self._last_masks:
            best = max(self._last_masks,
                       key=lambda m: int((m & fov).sum()) if m.shape == fov.shape else 0)
            if best.shape == fov.shape and int((best & fov).sum()) > 4:
                self._last_shape = _shape_signature(best)
                self._last_form_colour = _mask_chroma(arr, best)   # the object's colour, from its own pixels
                self._last_structure = _object_structure(arr, best)   # the part-graph «часть→целое» wave signature
                self._last_texture = _object_texture(arr, best, self._retina)   # V1→V2 surface texture (мех vs клубок)
                if self._last_texture is not None:
                    self._texture_hist.append(self._last_texture)   # feed the decorrelation baseline
        # ⊙ Рамка фовеи ИЗВЕСТНА арифметически: она круг радиуса `rad` вокруг (cx, cy), и сканировать
        # ради неё весь кадр (`np.where` по 590 тыс. булевых) незачем — результат тот же до пикселя.
        _rr = int(max(1, round(_fov_r((H, W)))))
        _cx2, _cy2 = int(round(gx * W)), int(round(gy * H))
        y0, y1 = max(0, _cy2 - _rr), min(H, _cy2 + _rr + 1)
        x0, x1 = max(0, _cx2 - _rr), min(W, _cx2 + _rr + 1)
        if y1 <= y0 or x1 <= x0:
            ys, xs = np.where(fov)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        # ⊙ Серый ПОЭЛЕМЕНТЕН, поэтому `grey(кроп)` и `grey(кадр)[кроп]` совпадают БИТ В БИТ —
        # и полнокадровый проход ради патча 79×102 не нужен вовсе.
        _gc = _grey(np.asarray(arr)[y0:y1, x0:x1])
        c = self._retina.encode_local(_gc * fov[y0:y1, x0:x1], grid=16)   # round foveal patch → wave (periphery
        #                                          off); grid 16 (not 6) — a sharper recall («о чём думает» was too blurry)
        feat = np.concatenate([c.real, c.imag]) if np.any(np.abs(c) > 1e-9) else None
        self._last_feat = feat                          # the CURRENT foveal wave — the recall reconstructs THIS
        #                                                 (sharp, one view) not the riding-averaged proto (mush)
        self._last_frame_arr = arr
        if feat is None:
            self._last_object_id = None
            self._last_chroma = None
            return None, False
        rgb = arr if arr.ndim == 3 else np.stack([arr] * 3, axis=-1)
        sq = (rgb * fov[..., None])[y0:y1, x0:x1]
        self._last_chroma = self._chroma.encode_complex(sq)   # hold the fovea's opponent colour for recall
        try:
            from PIL import Image as _Im
            thumb = np.asarray(_Im.fromarray(np.clip(sq, 0, 255).astype("uint8")).resize((44, 44), _Im.BILINEAR), "uint8")
        except Exception:
            thumb = None
        # tunnel gate for BIRTH: recognition works anywhere, but an unknown view becomes a new
        # identity only inside the speed-narrowed tunnel (σ written by the thin gaze tick)
        sig_t = float(getattr(self, "_tunnel_sigma", 0.45))
        oid, new, _ov = self._tracker.observe(feat, thumb=thumb, chroma=self._last_chroma,
                                              t=len(self._frames),
                                              allow_new=(abs(gx - 0.5) <= 2.0 * sig_t))
        self._last_object_id = oid
        return oid, new

    def name_object(self, word: str) -> bool:
        """Ground a word to the CURRENTLY tracked object's wave feature (its riding belief prototype) —
        teaching by show-and-tell («это человек»). Recognition then names the object by phase resonance,
        no DINOv2. Called from the chat hook when the user names what's on screen."""
        feat = _fuse_recognition(self._last_shape, self._last_form_colour, self._last_structure, self._last_texture)
        if feat is None or not str(word or "").strip():
            return False
        self._shape_concepts.learn(feat, str(word).strip())   # ground the WORD to FORM⊕COLOUR⊕STRUCTURE
        return True

    def _object_label(self, oid):
        """The class the wave recognises this object as («человек»), or None → UI shows «объект #N».
        Recognition is by the silhouette's SHAPE (V4) fused with its COLOUR and its part-graph STRUCTURE
        — a truck is known by its OUTLINE, a red sign by colour (a blue one shares the outline), «колесо
        под корпусом» by structure (its mirror shares outline AND colour). `oid` is the tracked id; the
        form⊕colour⊕structure is the current foveal object's."""
        feat = _fuse_recognition(self._last_shape, self._last_form_colour, self._last_structure, self._last_texture)
        if feat is None:
            return None
        try:
            word, score = self._shape_concepts.recognize(feat)
            # TEACHER DECAY (shape) — as the substrate LEARNS shapes (grounded by naming) and recognises
            # them CONFIDENTLY, its reliance on the teacher (naming / the DINO fallback) FALLS: the
            # falsifiable «вес к S1» curve, the same shape as the semantic layer's _sem_teacher_w.
            # coverage (distinct shapes learned toward a target) × running recognition confidence =
            # maturity; teacher weight = 1 − it. On the unknown (low conf) the teacher is still needed.
            self._shape_conf = 0.9 * self._shape_conf + 0.1 * (float(score) if word is not None else 0.0)
            cov = min(1.0, len(self._shape_concepts.concepts()) / 6.0)
            self._shape_teacher_w = round(1.0 - cov * max(0.0, self._shape_conf), 2)
            return word
        except Exception:
            return None

    def _texture_decorr(self, sig):
        """Decorrelate a texture signature — subtract the running-mean texture (cortical divisive-norm),
        so belief SEPARATES dense surfaces instead of collapsing them (probe 07-07: raw 7% → decorr 76%).
        Empty history → pass through (cold start plants the absolute signature, re-centres as it fills)."""
        if sig is None:
            return None
        s = np.asarray(sig, dtype=float)
        return s - np.mean(self._texture_hist, axis=0) if self._texture_hist else s

    def learn_object_properties(self, category: "str | None" = None, colour: "str | None" = None,
                                texture: "str | None" = None) -> dict:
        """Teach the foveal object its NAME and its PROPERTIES by show-and-tell («это кошка, серая,
        пушистая») — each word grounds to its OWN facet (category→fuse, colour→opponent, surface→
        decorrelated V2), so the facet can later be SPOKEN, not only fused into the category. Each is
        the same VisionConcepts.learn (a teacher that decays). Returns what actually grounded — a facet
        whose signature is silent this frame is skipped (no colour on a grey frame, no texture on a
        silhouette too small)."""
        got = {}
        c = str(category or "").strip()
        if c and self.name_object(c):
            got["что"] = c
        col = str(colour or "").strip()
        if col and self._last_form_colour is not None:
            self._colour_concepts.learn(self._last_form_colour, col); got["цвет"] = col
        tex = str(texture or "").strip()
        if tex and self._last_texture is not None:
            self._texture_concepts.learn(self._texture_decorr(self._last_texture), tex); got["поверхность"] = tex
        return got

    def describe_object(self) -> dict:
        """«Какое оно» — the foveal object read back through EACH facet's concepts: category (fuse),
        colour (opponent), surface (decorrelated V2). Only facets the substrate has been TAUGHT and now
        recognises resonate; an untaught / unsure facet stays absent — honest «не знаю», not a guessed
        word. The read side of the property concepts: what the substrate can SAY about what it sees."""
        out = {}
        lbl = self._object_label(self._last_object_id)
        if lbl:
            out["что"] = lbl
        try:
            if self._last_form_colour is not None and self._colour_concepts.concepts():
                w, _s = self._colour_concepts.recognize(self._last_form_colour)
                if w:
                    out["цвет"] = w
            if self._last_texture is not None and self._texture_concepts.concepts():
                w, _s = self._texture_concepts.recognize(self._texture_decorr(self._last_texture))
                if w:
                    out["поверхность"] = w
        except Exception:
            pass
        return out

    def describe_scene(self, max_objects: int = 5) -> list:
        """EVERY figure-ground object with its spoken facets — not only the focal one. Each object mask
        (_last_masks) read through the SAME facet concepts (category·colour·surface) + its centroid, so
        the substrate can say «слева серый гладкий, справа коричневый пушистый», and search-by-description
        can match a NON-focal object. Computed on demand (not per frame) — reuses the facet functions, no
        per-object store. Only objects that resonate with SOMETHING taught are returned (honest silence)."""
        out = []
        arr = self._last_frame_arr
        if not self._last_masks or arr is None:
            return out
        for m in sorted(self._last_masks, key=lambda mm: -int(mm.sum()))[:max_objects]:
            try:
                col = _mask_chroma(arr, m); tex = _object_texture(arr, m, self._retina)
                feat = _fuse_recognition(_shape_signature(m), col, _object_structure(arr, m), tex)
                e = {}
                if feat is not None and self._shape_concepts.concepts():
                    w, _s = self._shape_concepts.recognize(feat)
                    if w: e["что"] = w
                if col is not None and self._colour_concepts.concepts():
                    w, _s = self._colour_concepts.recognize(col)
                    if w: e["цвет"] = w
                if tex is not None and self._texture_concepts.concepts():
                    w, _s = self._texture_concepts.recognize(self._texture_decorr(tex))
                    if w: e["поверхность"] = w
                if e:
                    ys, xs = np.where(m)
                    e["pos"] = (round(float(xs.mean()) / max(1, arr.shape[1]), 2),
                                round(float(ys.mean()) / max(1, arr.shape[0]), 2))
                    out.append(e)
            except Exception:
                continue
        return out

    def hierarchy(self):
        """The perceptual CONTAINER tree the substrate holds now (Igor's «вот контейнер, вот что
        внутри»): scene (container) > tracked objects (centre/periphery of the scene) > parts
        (centre-core / periphery-detail by role_topology). Recursive nesting; `role_class` reused per
        level — no new mechanism, just a visual co-occ fed in. {kind, role, children} — the shape a UI
        renders directly (the live form of the perception-hierarchy widget)."""
        objects = []
        mask, frame, oid = self._last_mask, self._last_frame_arr, self._last_object_id
        if mask is not None and frame is not None and oid is not None:
            parts, pids = _object_parts(frame, mask)
            roles = _part_roles(parts, pids)
            part_nodes = [{"kind": "part", "id": int(p), "role": roles[p][0],
                           "star": round(roles[p][1], 2)} for p in pids]
            objects.append({"kind": "object", "id": int(oid), "role": "centre", "tracked": True,
                            "label": self._object_label(oid),   # the recognised class, or None
                            "n_parts": len(part_nodes), "children": part_nodes})
        return {"kind": "scene", "role": "container",
                "n_objects": self._tracker.n_objects, "children": objects}

    def _sense_camera_presence(self, prev, cur) -> None:
        """A close moving body in a REAL camera = the user is here — the third presence channel
        beside chat + typing. This is where camera presence is EARNED honestly: the raw «any frame
        marks the user active» was cut (a saccade scan / a driven car POV / an empty-room webcam
        are not a user), so presence now comes from a PERSON. Motion FRACTION is the closeness cue
        (a near person fills much of the frame). While a body is present → mark_user_activity (the
        user is here); on the ARRIVAL edge → mark_user_arrived («looked up when someone walked in»
        — greet-first if they'd been missed). Held through stillness (rarely gone the instant they
        stop moving). Only called on a bare monocular frame — a driven POV declares a depth_law and
        is filtered at the call site."""
        a = np.asarray(cur, dtype=float); p = np.asarray(prev, dtype=float)
        if a.shape != p.shape or a.size == 0:
            return
        if a.ndim == 3:                                      # RGB camera → luminance
            a = _grey(a); p = _grey(p)
        rng = float(a.max() - a.min()) + 1e-6
        moving = float(np.mean(np.abs(a - p) > 0.15 * rng))  # fraction of the frame in motion
        if moving > _CAM_PRESENT_ENTER:
            if not getattr(self, "_cam_present", False):
                self._cam_present = True
                try:
                    self.rt.mark_user_arrived()              # the meeting edge — greet-first if missed
                except Exception:
                    pass
            self._cam_quiet = 0
        elif getattr(self, "_cam_present", False):
            if moving < _CAM_PRESENT_STILL:
                self._cam_quiet = getattr(self, "_cam_quiet", 0) + 1
                if self._cam_quiet > _CAM_GONE_FRAMES:
                    self._cam_present = False                # sustained stillness ⇒ they left
            else:
                self._cam_quiet = 0
        if getattr(self, "_cam_present", False):
            try:
                self.rt._mark_user_activity()                # a body is here → the user is present
            except Exception:
                pass

    def feed_frame(self, frame, frame_right=None, depth=None, semantic=None, nav: float = 0.0,
                   depth_law=None, dt: float = 0.18, thin: bool = False, parvo: bool = False) -> dict:
        """One stream tick — perceive a frame (saccade + recognise + loop), then judge it against the
        TEMPORAL prediction. The cross-frame followed_by lives HERE, not in feed_image: предсказали
        следующий фокус → увидели → ошибка. A focus the wave didn't expect (cut, cyclist) spikes
        prediction error and an NE jolt, so the loud new thing steals focus. Returns the per-frame
        trace {scene, focus, prediction_error}.

        thin=True — the FAST steering tick (мозжечок, «три волны» fast layer): only what the wheel
        consumes runs — looming + gaze selection (priority×band×pursuit → fovea, nearness off the HELD
        depth) — ~20-35ms instead of ~110-135. Everything else (zoom/speed, the compensated window,
        segmentation, tracking, recognition, belief, parvo) is THICK-only and its latest values HOLD
        between thick ticks; thick rates are measured thick-to-thick over the ACCUMULATED interval.

        parvo=True — the same full perception running on a WORKER thread BESIDE the thin ticks (the
        magno/parvo split is parallel in a brain too). The magno channel belongs to thin: no looming,
        no gaze write (the tracker consumes a SNAPSHOT of the thin-owned gaze), no live-depth blanking
        — the parvo tick computes and then PUBLISHES held state (field, tracker, concepts, windows) by
        plain assignment. thin=False, parvo=False = the synchronous lockstep tick, byte-for-byte the
        probe harness's behaviour."""
        arr = np.asarray(frame)
        # ⊙ КАСКАД: тракт вождения тоже объявляет ширину источника из самого кадра (`phase_visual`).
        # Он же кормит `_disparity`, чей поиск задан в пикселях — на плотной сетчатке неизменный
        # `max_disp` обрезал бы ближний диапазон, ради которого стерео и существует.
        if arr.ndim >= 2:
            from adapters.phase_visual import set_retina
            set_retina(arr.shape[1])
        # REAL inter-frame time (the browser stamps each sent frame) — per-interval diffs (forward zoom,
        # looming, click-hold) are otherwise CADENCE-dependent: the design assumed ~5.5Hz, but under load
        # the effective rate sank to ~1.5Hz and every rate-feature silently changed units (audit
        # 2026-07-02). `rel` = interval in 180ms design ticks; rate features rescale by it so their
        # learned scales hold at ANY cadence. Clamped — a stalled tab must not blow the windows open.
        rel = float(np.clip((float(dt) if dt else 0.18) / 0.18, 0.25, 8.0))
        if not parvo:
            self._dt_rel = rel          # the thin/lockstep cadence owns the live-rate state; a parallel
            #                             parvo tick measures thick-to-thick via the accumulator below
            self._dt_thick_acc = float(getattr(self, "_dt_thick_acc", 0.0)) + (float(dt) if dt else 0.18)
        # GROUND-TRUTH depth (the sim's own geometry; a real depth camera would land here too) — fresh
        # EVERY tick, thin included: it rides the source's render for free, and the collision reflex
        # needs CURRENT depth while an obstacle closes, not a value held from the last thick tick.
        # Block-matching `_disparity` (below, thick-only) remains the real STEREO-camera path — the
        # sim's rendered pair was noise to it (flat fills, nothing to match; probe 2026-07-02).
        if depth is not None:
            # float32 по той же причине: близость — величина 0..16 с субстрат-относительными
            # порогами, и её потребители (медианы строк, массовые гейты, сегменты) живут в
            # разбросах, а не в последнем бите.
            self._depth_map = np.asarray(depth, dtype=np.float32)
            if depth_law is not None:                        # the source's sensor contract
                self._depth_law = depth_law
        # looming — radial expansion (something flying AT me) → innate magno startle BEFORE I name it.
        # Runs EVERY tick (thin included — the threat reflex is the fast layer's whole point) against the
        # previous SEEN frame of any kind, rate-normalised by the call interval. MAGNO-owned: a parallel
        # parvo tick must not advance the frame pair under the reflex.
        looming = float(getattr(self, "_last_looming", 0.0))
        if not parvo:
            prev_any = getattr(self, "_prev_any_frame", None)
            looming = 0.0
            if prev_any is not None and getattr(prev_any, "shape", None) == arr.shape:
                try:
                    looming = _looming(prev_any, arr) / rel     # expansion accrues with the interval → per-tick RATE,
                    if looming >= self.looming_threshold:       # so the startle threshold means the same speed of
                        # An innate reflex, honestly — NOT a prediction error, and it never claimed to be
                        # (a thing flying at you startles you before you can name it, let alone expect it).
                        # But its size is not a constant: `looming` IS the rate of approach, computed right
                        # here and then thrown away for a flat 0.7. A thing drifting toward you and a thing
                        # hurled at you are not the same startle. Scaled by its own rate, relative to the
                        # threshold at which the reflex fires at all — no new number.
                        self.rt._appraise_and_apply(
                            min(1.0, 0.5 * looming / max(1e-6, self.looming_threshold)))
                except Exception:
                    pass
                if depth_law is None:                           # bare mono frame = a real webcam, not a
                    try:                                        # car POV (drive declares its sensor contract);
                        self._sense_camera_presence(prev_any, arr)  # → «someone is here» (3rd presence channel)
                    except Exception:
                        pass
            self._prev_any_frame = arr
            self._last_looming = float(looming)   # radial approach — a driving-relevant perception cue (motor probe)
        if thin:
            try:
                self._select_gaze(arr, full=False)          # fovea + pursuit + nearness (held depth) → the wheel
            except Exception:
                pass
            return {"thin": True, "looming": round(float(looming), 2),
                    "n_objects": self._tracker.n_objects}
        # ── THICK tick — full perception ─────────────────────────────────────────────────────────────
        # zoom/egomotion compare THICK-to-THICK: the interval is the ACCUMULATED time since the last
        # thick frame (thin calls in between don't advance the thick clock's frame pair).
        rel_thick = float(np.clip(float(getattr(self, "_dt_thick_acc", 0.0)) / 0.18, 0.25, 8.0))
        self._dt_thick_acc = 0.0
        # STEREO (opt-in): a right-eye frame → horizontal disparity IS depth. It plugs into _depth_map,
        # which _track_object reads to segment objects BY DEPTH (a turn is ONE depth, not fragmented by
        # motion). Mono (frame_right=None) → _depth_map None → the motion path, unchanged. A parvo tick
        # may EARN depth (disparity) but never blanks it — mono-parvo rides the thin ticks' live depth.
        if depth is None:
            if frame_right is not None:
                # ⊙⊙⊙ ЗАРАБОТАННАЯ ГЛУБИНА — ОРГАНОМ, не блок-матчингом. Два источника, построенные из
                # разного (фаза габоров ⊕ геометрия плоскости пола), сложенные ОТНОСИТЕЛЬНОЙ ТОЧНОСТЬЮ,
                # с объединением по закону эксцентриситета. Мерено на `carla_traffic_1024`:
                #   адрес предмета 1.037 против 0.931 у блока (даровая глубина 0.948) ·
                #   ошибка диспаритета 0.17/0.27/0.16/0.43 против 0.17/0.27/0.20/0.34 ·
                #   пол IoU 0.92 против 0.91 · пустых кадров 0% против 7%.
                # И то, чего у блок-матчинга нет ВОВСЕ: субпиксель (0.5 px читается), когерентность —
                # то есть знание, ГДЕ он не знает, — и ни одной подобранной константы его сорта
                # (`max_disp`, `win`, тай-брейк ушли вместе с ним).
                # ⊙⊙ ВЗГЛЯД ПРЕДЫДУЩЕГО ТИКА — и это не задержка, а физика: сводишься туда, куда уже
                # смотришь, и лишь потом переводишь взгляд. Глубина считается ДО `_select_gaze`, так
                # что свежей фиксации здесь нет и быть не может; вергенция и должна опираться на ту,
                # что уже держится (`saccade.hold_gaze`). Нет её — объединение садится в центр кадра.
                self._depth_map = _earned_disparity(arr, np.asarray(frame_right),
                                                    gaze=getattr(self, "_gaze", None))
            elif not parvo:
                self._depth_map = None
        # one SNAPSHOT of depth for the whole tick — a parallel thin tick may republish _depth_map
        # mid-pass (and on the very first parvo tick it may not exist yet); the field and the
        # fixations must see one consistent map
        depth_now = getattr(self, "_depth_map", None)
        # SELF-MOTION perceived ONCE per thick frame — egomotion shift ⊕ forward zoom (scale) — then REUSED
        # for the window warp, the grid path-integration, and the motor forward model. The forward ZOOM is
        # proprioceptive SPEED: moving forward expands the scene from the focus of expansion.
        prev = getattr(self, "_prev_frame", None)
        dx = dy = 0; scale = 1.0
        if prev is not None and getattr(prev, "shape", None) == arr.shape:
            try:
                # search window widened by rel_thick — over a longer interval the true zoom accrues as a
                # POWER of the per-tick rate, so the fixed ±4% grid would saturate and under-read speed.
                dx, dy = _egomotion(prev, arr)
                scale = _global_scale(prev, arr, lo=0.96 ** rel_thick, hi=1.04 ** rel_thick)
            except Exception:
                pass
        # forward SPEED = own pace, for the motor forward model. The zoom (scale, kept above for the
        # warp) is parallax-blind for PACE (r~0.12) — so speed now reads the near-GROUND optic flow
        # instead: the road under the bumper streams down ∝ v (corr 0.75; forward_speed_probe).
        # Smoothed (texture noise) + normalised to the body's own running-peak flow, onto the same
        # [1.0..1.04] pace-scale downstream already reads.
        gf = _ground_flow(prev, arr)
        self._gflow_sm = 0.6 * float(getattr(self, "_gflow_sm", 0.0)) + 0.4 * gf
        self._gflow_peak = max(0.98 * float(getattr(self, "_gflow_peak", 1.0)), self._gflow_sm, 1.0)
        self._last_speed = 1.0 + float(np.clip(self._gflow_sm / self._gflow_peak, 0.0, 1.0)) * 0.04
        # I HEAR MY OWN ENGINE — the same forward-zoom pace drives a faint engine note into the
        # phonemic slot (auditory speed proprioception). runtime.hear_self_motion keeps it quiet,
        # presence-free and yielding to any real voice; decoupled from depth so it hums even where
        # the field can't build. Same pace normalisation the field uses below.
        try:
            self.rt.hear_self_motion(float(np.clip((float(self._last_speed) - 1.0) / 0.04, 0.05, 1.0)))
        except Exception:
            pass
        # my own image drift — the turn the world shows back; ONE tuple assignment (seq, value):
        # the motor's body-lag sense (thin thread) consumes each publication exactly once
        self._ego_pub = (int(getattr(self, "_ego_pub", (0, 0.0))[0]) + 1, float(dx))
        self._push_frame(arr, dx, dy, scale)               # accrue the compensated window (RAW inter-frame
        #                                                    transform — the warp aligns actual frames)
        # path integration — egomotion between thick frames shifts the grid, so a static object keeps its
        # WORLD position as I move (the world slides opposite my motion). Phase-correlation flow.
        if prev is not None and getattr(prev, "shape", None) == arr.shape:
            try:
                h, w = arr.shape[:2]
                self.rt._spatial.shift(np.array([dx / w, dy / h]))
            except Exception:
                pass
        self._prev_frame = arr
        # AFFORDANCE FIELD — the drivable world as a medium (Igor 2026-07-03; probe 8/8). Built on
        # the THICK tick: the race already carries time (movers sit where they WILL be at my arrival,
        # widening with uncertainty), so the held field stays honest between ticks; the motor reads
        # it every thin tick. Movers = excess blobs, egomotion-compensated. speed_frac = my OWN pace
        # sense (forward zoom), which also prices lateral steps (перегрузка).
        if depth_now is not None:
            try:
                from adapters.phase_visual import look as _fieldz
                from process.affordance_field import AffordanceField
                # ⊙⊙⊙⊙ ВСЯ ЭТА СЕМЬЯ ЖИВЁТ НА ПОЛЕ, и это не оптимизация, а её собственное
                # объявление: у `build` в докстроке стоит «depth: **retina-size** nearness map»,
                # а подавалась полнокадровая. `carla_host._to_retina` говорит то же словами —
                # «поле и статистики глубины разрешения не требуют: медианы строк и массовые
                # гейты от пикселей не резче». Живой хост так и отдавал; в процессе — нет.
                # ⚠⚠ ЕДИНИЦЫ. `_field_movers` и `ground_domain` выводят ВСЁ из `depth.shape`,
                # поэтому на поле они самосогласованы сами. Наружу торчат ровно два входа в
                # ПИКСЕЛЯХ — сдвиг эгодвижения и семантика; их и надо перевести вместе с
                # глубиной, иначе получится молчаливое расхождение единиц (оно не падает).
                _fs = np.shape(_fieldz(arr).field)[:2]  # опорная сетка ЭТОГО кадра
                depth_f = _block_max(depth_now, _fs)    # ⚠ близость — МАКСИМУМОМ, не средним
                _k = depth_f.shape[1] / max(np.shape(depth_now)[1], 1)
                dxf, dyf = float(dx) * _k, float(dy) * _k
                movers = self._field_movers(dxf, dyf, scale, rel_thick, depth=depth_f)
                spd = float(np.clip((float(self._last_speed) - 1.0) / 0.04, 0.05, 1.0))
                # the sensor's declared nearness law (rectification-grade): the sim world hands its
                # own; the disparity path is the pinhole family with an uncalibrated scale for now
                law = getattr(self, "_depth_law", None) or ("recip", 1.0, 1.0)
                # ONE field instance across ticks — it carries the short-term spatial memory
                # (пере-варпится моим же движением; свежий stream = свежая память)
                fobj = getattr(self, "_field_obj", None)
                if fobj is None:
                    fobj = self._field_obj = AffordanceField()
                # LEARNED SEMANTIC — earn the layer from the retina; teacher dies as it matures. Train on
                # the GT when present, then the field reads the LEARNED layer once mature (the teacher only
                # still supplies the rare safety-critical hazards red/ped). Real camera (semantic=None) →
                # learned alone. Falsifiable: _sem_teacher_w falls as the eye earns road/verge.
                sem_for_field = (_block_max(semantic, depth_f.shape)
                                 if semantic is not None else None)
                try:
                    if semantic is not None:
                        self._learned_sem.observe(frame, semantic)
                    learned = self._learned_sem.predict(frame, depth_f.shape)
                    mat = self._learned_sem.maturity
                    self._sem_teacher_w = round(1.0 - mat, 2)
                    if learned is not None and mat >= 0.5 and self._use_learned_sem:
                        sem_for_field = learned
                        # ⊗ The teacher used to keep painting the rare hazards (red/ped) into the
                        # mature layer FOREVER — «until they're learned», except they cannot be:
                        # a patch label is the MODE of its 8×8 cell and a red light is ~1% of the
                        # frame, so it is never the majority anywhere and no prototype is created
                        # (probe 07-28: 2 of 4 categories learned, red recalled on 0% of its pixels).
                        # A hazard the world DECLARES is not a hazard the substrate recognises, so
                        # the guard is gone with the field's hazard layer (Igor 07-28).
                except Exception:
                    pass
                # VOXEL ON THE CAR — the held VOLUME: the third dimension the BEV projection
                # drops (height). Same held rule (observation overwrites, the unseen lives),
                # same egomotion (warp = the BEV re-warp one floor up), fed by the SAME depth
                # through the SAME declared law; the eye's pinhole is the sensor's fov-90
                # contract (f = W/2). Runs BEFORE the field build: the field asks the volume
                # whether a stalled band is a canopy (mass with passage under — the volume
                # KNOWS height, the old occlusion-gap heuristic guessed it). Units: world-u,
                # height y DOWN (camera level 0, the ground ≈ +0.3u). ⚠ The sandbox's arcade
                # render is NOT a vertical pinhole: near ground takes a squashed pseudo-
                # height and bends upward at the bumper — the volume is mechanics-true there
                # (fill/warp/shadows), height-true only on a real pinhole (CARLA).
                vd = None
                try:
                    from process.affordance_field import BIG as _BIGv, X_MAX as _XMv, Z_MAX as _ZMv
                    from process.voxel_field import VoxelField as _VF
                    vd = getattr(self, "_voxel_drive", None)
                    if vd is None:
                        vd = self._voxel_drive = _VF(
                            ((-_XMv, _XMv), (-0.9, 0.45), (0.125, _ZMv), 0.125))
                    h_d, w_d = depth_f.shape[0], depth_f.shape[1]
                    v_design = float(law[2]) if len(law) > 2 else 1.0
                    self._vox_warp = (spd * v_design * float(rel_thick) * 0.18,
                                      2.0 * float(dxf) / max(w_d, 1))  # yaw = dx/f (fov-90 pinhole)
                    vd.warp(*self._vox_warp)
                    t_map = np.clip(np.asarray(depth_f, float)
                                    / (float(np.max(depth_f)) + 1e-9), 1e-3, 1.0)
                    # t at the ceiling means «zero distance from the lens» — unphysical for any
                    # OUTWARD sensor (UE5's depth target leaks such texels along its bottom
                    # row); a hole, not a claim — ingest leaves holes alone
                    z_map = np.where(t_map >= 0.995, np.nan, AffordanceField._z_of(t_map, law))
                    # MY OWN BODY, learned from the stream itself: the hood BREATHES on the
                    # suspension (pitch), so no standing-start mask can pin it — but its pixels
                    # sit in the frame's lower half and read NEAR most of the time, which no
                    # honest scene does while driving. A running share does the recognition;
                    # body pixels become holes (not claims). A long clinch against a wall will
                    # slowly eat into this too — acceptable: the near-bumper clinch is the
                    # BEV's territory, and the share releases within seconds after.
                    near_thr = vd.z0 + 0.04 * (vd.z1 - vd.z0)
                    bf = getattr(self, "_vox_body_freq", None)
                    if bf is None or bf.shape != z_map.shape:
                        bf = self._vox_body_freq = np.zeros_like(z_map)
                    lower = np.zeros_like(z_map, bool)
                    lower[z_map.shape[0] // 2:, :] = True
                    bf += 0.02 * (((np.nan_to_num(z_map, nan=0.0) < near_thr) & lower)
                                  .astype(float) - bf)
                    z_map = np.where(bf > 0.3, np.nan, z_map)
                    vd.ingest(z_map, f=w_d / 2.0, cx=w_d / 2.0, cy=h_d / 2.0, baseline=_BIGv)
                    # the drive depth VIEWER (/api/sim/drive/depth.jpg): what the depth eye
                    # actually carries, near=warm — the tool that caught the UE5 own-body leak
                    import time as _t
                    if _t.time() - getattr(self, "_depth_jpg_t", 0.0) > 0.5:
                        self._depth_jpg_t = _t.time()
                        try:
                            import cv2 as _cv2
                            _d8 = np.clip(t_map * 255, 0, 255).astype(np.uint8)
                            _ok, _buf = _cv2.imencode(".jpg", _cv2.applyColorMap(
                                np.kron(_d8, np.ones((2, 2), np.uint8)), _cv2.COLORMAP_TURBO))
                            if _ok:
                                self._depth_jpg = _buf.tobytes()
                        except Exception:
                            pass
                except Exception:
                    pass
                self._last_field = fobj.build(depth_f, movers=movers,
                                              speed_frac=spd, semantic=sem_for_field,
                                              nav=float(nav), law=law,
                                              ego_dx_px=float(dxf),
                                              dt_s=float(rel_thick) * 0.18,
                                              voxel=vd,
                                              # what memory says about the unseen ahead — published by
                                              # the act tract one frame back (runtime_sensors._fog_prior)
                                              fog_prior=float(getattr(self.rt, "_fog_prior", 0.0) or 0.0))
                # LOOK WHERE YOU WANT TO ARRIVE (Igor / racing rule): the fovea looks AHEAD, swung
                # LATERALLY toward where the predicted path leads — into the corner, not straight. The
                # swing = the descent's own lateral drift (far end vs the car); a fixed forward row keeps
                # the eye on the vanishing-point band, not down at the hood (the raw endpoint collapses
                # near when the path is constrained). A demanding hazard still steals a saccade through
                # the bottom-up priority — this only sets where the eye RESTS. Held here (parvo); the thin
                # gaze reads it cheaply.
                try:
                    from process.affordance_field import NX as _NXf
                    # the eye rests on the HELD intention — stable, not rebuilt per tick
                    _tr = (getattr(self._last_field, "intent", None)
                           or self._last_field.trajectory(max_time_s=3.0))
                    _lat = 0.0
                    if len(_tr) >= 4:
                        # aim past the COMMITTED segment (actuation lag; the field is fresh here,
                        # so no age term) — the eye rests where the path leads from where I'll BE
                        _i0 = self._last_field.time_index(
                            _tr, float(getattr(self.rt, "_tau_act", 0.0)))
                        _lat = float(np.clip((_tr[-1][1] - _tr[_i0][1]) / (_NXf * 0.25), -1.0, 1.0))
                    self._look_target = (float(np.clip(0.5 + 0.42 * _lat, 0.05, 0.95)), 0.42)
                except Exception:
                    pass
                # PRESSURE → the tonic DISCOMFORT organ (Igor: «машина смещается — я чувствую, как
                # ДАВИТ; стена рядом давит») — the medium's resistance against its own free pace, and
                # a side squeeze, are peripersonal space FELT: a bodily load like the vestibular one.
                # `_feel` judges it against pressure's OWN slow rest-scale and holds the felt tone DOWN
                # while it presses — sustained pressure stays felt («держится пока давит»), not faded
                # in seconds. Subsumes the old per-grain outlier-jolt block (one organ, not triggers).
                pr = float(max(self._last_field.pressure, self._last_field.squeeze))
                self.rt._feel("pressure", pr)
            except Exception as e:
                # a repeating build exception SILENTLY freezes the held field (the wheel then
                # steers a fossil — the probe watched six bit-identical samples). Keep the
                # guard, surface the cause.
                self._field_err = f"{type(e).__name__}: {e}"
        else:
            self._last_field = None
            self._prev_field_blobs = []
            self._field_obj = None
        # OBJECT — segment the moving thing (temporal-activity over the compensated window) and TRACK
        # it as a riding attractor: a tracked object continues as ITSELF through any turn (continuity,
        # not class-recognition), a genuinely NEW object entering the scene is salient → orienting NE.
        # Replaces the disproven innate _face_score (11-probe negative — low-level face detection is
        # pareidolia on a real background; identity is carried by tracking, not invariant recognition).
        object_id, object_new = None, False
        try:
            # parvo consumes the thin-owned gaze as a snapshot (never moves the fovea from the worker);
            # the synchronous lockstep tick keeps selecting its own gaze, exactly as before.
            gaze = getattr(self, "_gaze", None) if parvo else None
            object_id, object_new = self._track_object(arr, gaze=gaze)
            if object_new and object_id is not None and object_id > 0:   # a new object (not the first seen)
                # A newcomer is NOVELTY, not a violated prediction — nothing had been predicted about it,
                # so nothing was broken. The startle it deserves ALREADY arrives through the frame-
                # difference surprise (a new thing changes the picture); a flat 0.4 on top of that
                # double-counted it, and dressed a constant up as an error. What the frame-difference
                # does NOT carry is that this thing is UNFAMILIAR — and that is the DA / Wundt channel,
                # where a newcomer belongs (interest, not alarm).
                self.rt._appraise_and_apply(0.0, novelty=1.0)
        except Exception:
            pass
        # THE EXPECTATION STANDS BEFORE THE DATA. `next_after` reads the PREVIOUS tick's awareness, so it
        # was computable all along — it used to be evaluated one line BELOW the frame it should have
        # anticipated, which made it a judge of the percept instead of its cause. Hoisted above the eye, the
        # same generative pass (belief_core's followed_by edges) now PRIMES perception: it rides into every
        # fixation as a top-down prior whose strength IS the prediction's own confidence (substrate-relative
        # — a sure expectation pulls hard, a vague one barely at all; no magic mu). Precision-weighted inside
        # feed_visual_field: a sharp percept overrides it, only an ambiguous one is tipped. Perception is now
        # predict → look → correct, not look → be surprised.
        expected, expected_conf = (self.rt.vision_concepts.next_after(self._prev_parvo)
                                   if self._prev_parvo else (None, 0.0))   # what I expect to see next
        # …but object→object succession does not know WHERE IT IS, and on a road where nothing has
        # been named it has nothing to work with at all. The PLACE does: `what_is_ahead` walks the
        # view succession to the place the road is about to become, and §4's episode says what stands
        # there. So the expectation prefers «что там за поворотом» over «что обычно следует за этим»
        # whenever the hippocampus holds a named episode for the predicted place — the same top-down
        # prior, sourced from the branch that actually knows. Object succession stays the fallback:
        # it is what a placeless scene (a room, a video, a still) has.
        # ⚠ Confidence still comes from the PREDICTION's own certainty — a place seen once pulls
        # weakly. Knowledge SERVES the action here, it does not steer: a sharp percept still wins.
        try:
            ahead = self.rt.what_is_ahead(steps=1)
            if ahead.get("expect"):
                expected, expected_conf = ahead["expect"], float(ahead.get("confidence") or 0.0)
            # …and the SAME prediction is left where the ACT can read it. The eye already paid for
            # this scan (a place's episodes are an O(store) walk — it is not run twice), so the act
            # inherits «что там впереди» for free instead of asking the hippocampus on its own tick.
            self.rt._ahead_expect = (ahead.get("expect"), float(ahead.get("confidence") or 0.0))
        except Exception:
            pass
        res = self.rt.feed_visual_field(frame, n_fixations=self.n_fixations, depth=depth_now,
                                        expect=expected, mu=float(expected_conf))
        scene = res.get("scene", [])
        focus = self._focus(res.get("fixations", []), expected)   # MAGNO — loudest wave (recognition + PE boost)
        # PARVO integration window — узнавание накапливается за окно (~200ms), осознание устойчиво и
        # ОТСТАЁТ от магно (startle до осознания). Short window = fast/jittery, long = stable/deep.
        self._window.append(focus)
        self._window = self._window[-self.parvo_window:]
        voted = [w for w in self._window if w]
        parvo = max(set(voted), key=voted.count) if voted else None
        # MAGNO startle — the fast focus diverged from the slow parvo awareness («вижу новое, ещё не
        # осознал»): the short window reacts before the long one catches up.
        magno_startle = 1.0 if (focus and parvo and focus != parvo) else 0.0
        # TEMPORAL followed_by + generative prediction error on the STABLE parvo awareness (not the
        # jittery per-frame focus) — a deliberate transition surprises, a one-frame slip doesn't.
        # The world model LEARNS from what actually followed what…
        if self._prev_parvo and parvo and self._prev_parvo != parvo:
            self.rt.vision_concepts.learn_transition(self._prev_parvo, parvo)
        # …and the ERROR is judged against the EXPECTATION, independently of whether the view changed.
        #
        # It used to live INSIDE the «the view changed» branch, which made the canonical case of
        # predictive coding structurally unreachable: expect a cat to turn into a dog, keep seeing the
        # cat — the expectation is violated, and the old code recorded nothing, because nothing moved.
        # A prediction is broken by what FAILS to happen just as much as by what does.
        #
        # And it is PRECISION-WEIGHTED now: the magnitude is the expectation's own confidence (which was
        # computed above and thrown away, while a hard 1.0 / 0.6 was used instead). A vague hunch that
        # misses is a shrug; a sure prediction that misses is a jolt. Everything else in the substrate is
        # weighted this way — this was the exception.
        prediction_error = 0.0
        if expected and parvo and parvo != expected:
            prediction_error = float(expected_conf)
            try:
                self.rt._appraise_and_apply(min(1.0, float(expected_conf)))
            except Exception:
                pass
        self._prev_parvo = parvo or self._prev_parvo
        # VISUAL EFFERENCE (relay) — the optical flow from my OWN driving is efference-known, the twin of
        # the engine note (hear_self_motion) and the saccade (_saccading): one corollary-discharge principle
        # across ear, eye and body. So on a driven POV the relay's visual attention is set from the EGO-
        # COMPENSATED residual — the temporal prediction error (what the motion-model did NOT foresee) plus
        # looming — NOT the raw self-flow that feed_visual_field just wrote. My own predictable flow adapts
        # out (attention → half), a mover / a looming thing (a lamppost, oncoming) breaks through on its own
        # residual. This is the honest input-gate the exclude_sources={'visual'} patch was standing in for.
        if depth_law is not None:                    # a driven POV declares its sensor contract — I am moving
            try:
                _resid = max(float(prediction_error),
                             min(1.0, float(looming) / max(1e-6, float(self.looming_threshold))))
                self.rt._relay_attend("visual", _resid)
            except Exception:
                pass
        # ACTIVE INFERENCE made visible — what the wave IMAGINES seeing next: a generative pass along
        # the learned followed_by edges from the CURRENT awareness (belief_core.predict on the concept
        # node, the same edges that flag an unexpected transition above). Empty until view-transitions
        # are learned (cold → None); surfaces «воображаю дальше: X» in the UI as the stream teaches it.
        predicted_next, predicted_conf = (
            self.rt.vision_concepts.next_after(parvo) if parvo else (None, 0.0))
        self.rt._relay_expected_visual = float(predicted_conf or 0.0)   # top-down: is the next view confidently expected?
        return {"scene": scene, "focus": focus, "parvo": parvo,
                "spatial": res.get("spatial", []),   # «что где» — objects' layout, read from the grid field
                "magno_startle": magno_startle, "prediction_error": prediction_error,
                "looming": round(float(looming), 2),
                "object_id": object_id, "object_new": bool(object_new),
                "n_objects": self._tracker.n_objects,
                "predicted_next": predicted_next,
                "predicted_conf": round(float(predicted_conf), 3),
                # the two «учитель отмирает» maturation curves (weight to S1) — the field's semantic
                # layer and the object's shape recognition each earn their teacher off over time
                "sem_teacher_w": float(getattr(self, "_sem_teacher_w", 1.0)),
                "shape_teacher_w": float(getattr(self, "_shape_teacher_w", 1.0)),
                "motion_coherence": self._coherence_summary(),   # MT согласованность движения — есть ли форма
                "fixations": res.get("fixations", [])}

    def _coherence_summary(self) -> dict:
        """Compact trace read of the motion-coherence layer: is a motion-defined figure present (a shape
        that moves TOGETHER where energy sees only flicker), and its area fraction. The full map is served
        for preview via `coherence_preview()`; the trace carries only this summary."""
        coh = getattr(self, "_coherence_map", None)
        if coh is None:
            return {"present": False}
        movers = _mask_components(coh, thr_k=0.5)
        frac = float(sum(int(m.sum()) for m in movers) / coh.size) if movers else 0.0
        return {"present": bool(movers) and frac > 0.02, "figure_frac": round(frac, 3)}

    def coherence_preview(self):
        """The motion-coherence layer as a uint8 map (drive preview / reading input) — bright where motion
        is spatially AGREED (a motion-defined form), dark on incoherent flicker. None until a window exists."""
        coh = getattr(self, "_coherence_map", None)
        if coh is None:
            return None
        return (np.clip(coh, 0.0, 1.0) * 255).astype(np.uint8)

    def look_page(self, image, coarse: "float | None" = None) -> list:
        """ОДИН фронт-энд чтения: дистанция → карта чернил → скан фиксаций. Возвращает скан.

        ⊙⊙ Он был в ТРЁХ КОПИЯХ — `see_page`, `see_page_words` и `perceive` внутри пробы, каждая
        строила `_read_map`/`_read_scan` сама. Пока копии совпадали, это выглядело безобидно; стоило
        добавить стадию (дистанцию чтения) в одну — и гейт стал СЛЕП к ней по построению, потому что
        гнал свою. Тракт, питающийся нулём, поймано вопросом «а сработал ли он».
        ⇒ Стадия теперь одна, и проба обязана звать ЕЁ, а не воспроизводить."""
        import numpy as _np
        from process.saccade import reading_scan
        arr = _np.asarray(image, dtype=float)
        self._read_map = _read_coherence([arr])
        self._read_frame_gray = _grey(arr)
        self._read_from_frame = True
        self._read_scan = ([] if self._read_map is None else
                           (reading_scan(self._read_map, coarse=float(coarse)) if coarse is not None
                            else reading_scan(self._read_map)))
        return self._read_scan

    # ── ⊗ АВТО-ДИСТАНЦИЯ ЧТЕНИЯ — ПОСТРОЕНА, ИЗМЕРЕНА И СНЯТА (07-30) ────────────────────────
    # Рамка Игоря: «человек не смотрит на буквы с 10 см, он отдаляет на 30-40 · сделать
    # авто-приближение/отдаление?». Затея верная по духу и снята ЗАМЕРОМ, а не по вкусу.
    #
    # Что было построено: высота строки из `reading_scan` → нужный масштаб, чтобы глиф лёг в аппетит
    # остроты. Цель выводилась, а не назначалась: буква кодируется `encode_local(grid=6)`, ячейке нужно
    # ≥2 px (мерено: высота строки 12 px роняет чтение, 14 проходит), комфорт 3 px ⇒ цель 6·3 = 18 px.
    #
    # ⊗ Почему снято — ДВА замера подряд:
    #   1. пересчёт НА КАЖДЫЙ вход даёт разный масштаб (0.47 у одиночной буквы, 0.50 у «молоко» —
    #      высота строки чуть разная), и 6% расхождения между обучением и чтением рвут совпадение по
    #      сетке 6×6: слово перестаёт читаться целиком («молоко» → 'лмоломо'). Сделал масштаб
    #      УДЕРЖИВАЕМЫМ состоянием (как стоящий взгляд) — и это не помогло, потому что
    #   2. РЕСЕМПЛИНГ НЕ ЕСТЬ ДИСТАНЦИЯ. Настоящее отдаление сохраняет резкость штриха (объектив
    #      перефокусируется), интерполяция её теряет: нативный глиф 32 px читается 5/5, тот же 64-й,
    #      ужатый до 18, — 4/5. А апскейл вовсе не добавляет информации (мелкий шрифт 10-12 px не
    #      ожил ни на сколько). Подделка в ОБЕ стороны.
    #
    # ⊙⊙⊙ И под этим лежит настоящая причина, ради которой стоит помнить весь эпизод: буква, выученная
    # с КАРТОЧКИ (глиф на 62% страницы, ~31°), должна узнаваться в СТРАНИЦЕ (мелкая) — а орган букв НЕ
    # ИНВАРИАНТЕН К МАСШТАБУ, и его собственный докстринг это признаёт. Именно поэтому всё и подавалось
    # крупно: не фовея такая, а инвариантности нет. Авто-дистанция была попыткой заклеить её
    # нормировкой входа — законный ход, но только ТАМ, ГДЕ ДЕТАЛЬ ЕЩЁ НЕ ПОТЕРЯНА:
    #   · для документа — выбирать размер РЕНДЕРА (деталь не терялась ни разу);
    #   · для камеры — вырезать и пере-выбрать из ПЛОТНОГО источника (каскад это уже умеет);
    #   · для готового мелкого битмапа — нельзя ничего, и это честно.
    # ⇒ Открыто в roadmap двумя пунктами: масштабная инвариантность органа букв ⊕ размер рендера на
    # загрузке документа. Ресемплинг готовой страницы не пере-пробовать.

    # ── letter recognition (the reading eye names each fixation) ──────────────────────────────
    # ⊙ КАНОН — МИНИМАКС ДИАПАЗОНА, а не подогнанное число. Патч равен ~высоте строки, и на кеглях,
    # которыми пользуются (16…64), он лежит в 14…36 px; точка, минимизирующая МАКСИМАЛЬНЫЙ коэффициент
    # ресемплинга, — геометрическое среднее √(14·36) = 22.4. Свип подтверждает и показывает ПЛАТО, а не
    # обрыв: канон 18 → 71% кросс-масштаба · 22 → 79% · 26 → 81% · 36 → 74% (без нормировки 58%).
    # Широкое плато и есть признак того, что величина не подогнана.
    _GLYPH_CANON = int(os.environ.get("GLYPH_CANON", 24))

    def _canonical_glyph(self, src):
        """Привести патч буквы к КАНОНИЧЕСКОЙ высоте — иначе один и тот же глиф даёт разные признаки.

        ⊙⊙⊙ Расхождение НЕ в кропе: он уже пропорционален строке (`fix["r"]` ≈ полстроки, патч 2r), то
        есть при шрифте 64 это ~36×36 px, а при 16 — ~14×14. Масштаб не инвариантен у БАНКА: ядра Gabor
        заданы в ПИКСЕЛЯХ, поэтому на патче 36 px они видят тонкую структуру, а на 14 px — грубую, и
        одна и та же буква приходит РАЗНЫМ числом отсчётов. Мерено (`letter_scale_probe`): тот же кегль
        100%, ДРУГОЙ — 58%, и падение ровно с отношением размеров (64→40 шесть из шести, 64→16 одна из
        шести и вырождение в два ответа).
        ⇒ Отсюда и вся история «почему всё подано крупно»: не фовея такая, а буква, выученная с карточки,
        не узнаётся в странице. Инвариантность нужна ОРГАНУ, и вот она.

        ⊗ И это НЕ снятая авто-дистанция. Там ресемплилась ВСЯ СТРАНИЦА ДО сегментации, из-за чего грубый
        канал иначе решал границы слов (слово рассыпалось на буквы). Здесь нормируется только ПАТЧ, уже
        ПОСЛЕ того как скан решил границы — ровно то разделение, что и в вентральном потоке: сегментация
        идёт по сетчаточной картинке, узнавание size-tolerant.
        ⊙ Высота, а не квадрат: буквы в строке делят ВЫСОТУ, а ширина у них разная («ш» шире «е»).
        Нормируя по высоте и сохраняя аспект, убираем масштаб и оставляем ширину значащей.
        ⊙ Канон 36 px = 6 ячеек сетки × 6 отсчётов на ячейку — то же правило, которым замерен аппетит
        чтения (ячейке нужно ≥2 px, комфорт 3); здесь взято с запасом, потому что ядро банка 21 px.
        ⚠ Апскейл информации не добавляет: мелкий глиф остаётся размытой версией того же признака — это
        и есть узнавание на расстоянии, а не фокус."""
        a = np.asarray(src, dtype=float)
        if a.ndim != 2 or a.size < 16:
            return a
        h = a.shape[0]
        if h <= 0 or abs(h - self._GLYPH_CANON) <= 1:
            return a
        k = float(self._GLYPH_CANON) / float(h)
        if not (0.15 <= k <= 8.0):
            return a
        from scipy.ndimage import zoom as _zoom
        return _zoom(a, [k, k], order=1)

    def _letter_feature(self, fix, learn: bool = False):
        """A fixation's DECORRELATED retinotopic foveal feature — the letter's signature. encode_local keeps
        WHERE the strokes sit (a glyph is its stroke MAP, not a pooled orientation sum); then subtract the
        running-mean recent letter (cortical divisive-norm) to strip the «ink is centred here» common
        component that otherwise collapses belief. `learn` feeds the baseline. None on an empty crop.

        The SOURCE is the CLEAN frame for a static page (dark ink → the same edges a human reads, no motion
        needed — this is what a glyph IS), and the read-map only for motion-defined text where the frame
        carries no static form. Recognising on the processed read-map blurred the glyph (probe: 64% vs 100%
        on the clean frame); the read-map's job is to say WHERE the text is, the frame's is WHAT it is."""
        from_frame = getattr(self, "_read_from_frame", False)
        gray = getattr(self, "_read_frame_gray", None)
        src = None
        if from_frame and gray is not None:
            H, W = gray.shape
            x, y, rr = int(fix["x"]), int(fix["y"]), int(fix["r"])
            c = gray[max(0, y - rr):min(H, y + rr), max(0, x - rr):min(W, x + rr)]
            if c.size >= 16:
                src = 255.0 - c.astype(float)            # dark ink → bright, matching read-map polarity
        if src is None:
            rm = self._read_map
            if rm is None:
                return None
            x, y, rr = int(fix["x"]), int(fix["y"]), int(fix["r"])
            H, W = rm.shape
            crop = rm[max(0, y - rr):min(H, y + rr), max(0, x - rr):min(W, x + rr)]
            if crop.size < 16:
                return None
            src = (crop * 255.0)
        src = self._canonical_glyph(src)
        v = np.abs(np.asarray(self._retina.encode_local(src.astype(float), grid=6)))
        n = float(np.linalg.norm(v))
        if n < 1e-9:
            return None
        f = v / n
        # ⊙⊙ THE BASELINE IS LEARNED, NOT RUNNING — and `learn` finally does what this docstring always
        # said it did. It was appended UNCONDITIONALLY, so reading a WORD refilled the baseline with
        # that word's own letters (4-8 fixations, read over and over, against maxlen 60): the mean
        # stopped being «ink is centred here» and became «this word», so subtracting it removed
        # exactly what those letters share. Measured: 6/6 letters on shuffled cards, then 0/3 of the
        # same letters inside a word — wrong, but STABLY wrong, because the contaminating context was
        # itself stable. A decorrelator has to be the baseline of the ALPHABET, held still while
        # reading, or it cancels the signal it exists to expose.
        if learn:
            self._letter_hist.append(f)
        if len(self._letter_hist) < 4:
            return f
        d = f - np.mean(self._letter_hist, axis=0)       # decorrelate: strip the common «a glyph is here» axis
        nd = float(np.linalg.norm(d))
        return d / nd if nd > 1e-9 else d

    def _recognise_letter(self, fix):
        """The letter belief settles onto at this fixation, or None (unsure → not yet taught / between glyphs).
        A «space» fixation (the eye jumping a word-gap) reads as a blank, not a glyph."""
        if fix.get("space"):
            return " "
        f = self._letter_feature(fix)
        if f is None:
            return None
        word, _score = self._letter_concepts.recognize(f)
        return word

    def teach_reading(self, text: str) -> int:
        """Ground the CURRENT scan's fixations to a named line («это SUP») — the teacher that decays. The
        fixation count rarely equals the letter count (the sweep over-samples), so map each fixation to the
        proportional letter of `text`; many passes average the smear out. Returns how many glyphs were fed."""
        chars = [c for c in str(text or "").strip() if not c.isspace()]
        letter_fix = [f for f in self._read_scan if not f.get("space")]   # spaces aren't glyphs to ground
        if not letter_fix or not chars:
            return 0
        n = 0
        M = len(chars)
        for k, fix in enumerate(letter_fix):
            f = self._letter_feature(fix, learn=True)
            if f is None:
                continue
            self._letter_concepts.learn(f, chars[min(M - 1, int(k / len(letter_fix) * M))])
            n += 1
        # teacher decays as the alphabet is grounded — the more distinct glyphs learned, the less it leans
        # on naming (weight to S1), the same maturation curve shape/semantic use.
        self._read_teacher_w = float(max(0.0, 1.0 - len(self._letter_concepts.concepts()) / 33.0))
        return n

    def learn_cards(self, labeled_frames, passes: int = 6) -> int:
        """Learn glyphs from named CARDS (one letter per card) — how a child learns the alphabet: shown a
        big clean letter and told its name. Each card is perceived as a STILL page (static read-map, centred
        fixation, recognise on the crisp frame) and grounded. Interleaved passes so the decorrelation
        baseline mixes letters. `labeled_frames` = [(label, HxWx3 frame)…]. Returns distinct glyphs learned."""
        import random as _rnd
        items = list(labeled_frames)
        order = items * max(1, int(passes))
        _rnd.Random(1).shuffle(order)
        for label, frame in order:
            self._read_map = _read_coherence([frame])
            if self._read_map is None:
                continue
            g = np.asarray(frame)
            self._read_frame_gray = _grey(g) if g.ndim == 3 else g.astype(float)
            self._read_from_frame = True                 # a still card → recognise the crisp glyph itself
            from process.saccade import reading_scan
            self._read_scan = reading_scan(self._read_map)
            self.teach_reading(str(label))
            self._imprint_form(str(label))               # …and imprint its DRAWABLE form (shape-memory)
        return len(self._letter_concepts.concepts())

    def _imprint_form(self, label: str, store=None, src=None) -> None:
        """Seal a canonical DRAWABLE form — the dense edge-energy field of what's attended, kept compact per
        label so the hand can reproduce it with NO copy present (a human draws «А», or a triangle, from
        memory). A SEPARATE trace from the belief recognition key (grid-6 decorrelated — a blob if
        reconstructed): the shape you can DRAW ≠ the key you RECOGNISE by, as in a brain. `store` is the dict
        it lands in (glyphs → `_letter_forms`; named shapes/objects → `_object_forms`); `src` overrides the
        source image (else the attended field)."""
        label = (label or "").strip()
        if not label:
            return
        held = self._held_ink_field(src=src)
        if held is None:
            return
        from scipy.ndimage import zoom
        field = held[0]
        h, w = field.shape                               # downsample to a max side of ~48 — a few hundred
        s = 48.0 / max(h, w)                             # floats/glyph, plenty for the pen (probe-checked)
        if s < 1.0:
            field = zoom(field, (s, s), order=1)
        (self._letter_forms if store is None else store)[label] = field.astype(np.float32)

    def _whole_shape_feature(self, gray):
        """One feature for the WHOLE attended shape — a shape/object is ONE thing, not a text line. Crop to
        the ink bbox, encode retinotopically (WHERE the strokes sit), decorrelate against recent SHAPES (its
        own baseline, so «a form is centred here» doesn't collapse belief — the same cure letters use)."""
        g = np.asarray(gray, dtype=float)
        if g.ndim == 3:
            g = _grey(g)
        mx = float(g.max())
        if mx < 5:
            return None
        ys, xs = np.where(g < 0.6 * mx)                  # the ink
        if len(xs) < 8:
            return None
        crop = (mx - g)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]   # dark ink → bright
        v = np.abs(np.asarray(self._retina.encode_local(crop.astype(float), grid=6)))
        n = float(np.linalg.norm(v))
        if n < 1e-9:
            return None
        f = v / n
        self._form_hist.append(f)
        if len(self._form_hist) < 3:
            return f
        d = f - np.mean(self._form_hist, axis=0)
        nd = float(np.linalg.norm(d))
        return d / nd if nd > 1e-9 else d

    def teach_form(self, name: str, frame) -> bool:
        """Learn how a NAMED thing looks — «это треугольник» while showing it (ONE shape/object per frame).
        Two traces, as for letters: RECOGNISE it (whole-shape feature → name, in its own concept store) AND
        imprint its DRAWABLE form (`_object_forms`, so the hand draws it FROM MEMORY). What it has NOT been
        shown, it honestly can't draw/name. Returns True if a form was captured."""
        name = str(name or "").strip()
        if not name:
            return False
        feat = self._whole_shape_feature(frame)          # RECOGNISE: the whole shape's signature → its name
        if feat is not None:
            self._form_concepts.learn(feat, name.lower())
        self._imprint_form(name.lower(), store=self._object_forms, src=np.asarray(frame))   # DRAW: its form
        self.teach_words([name])
        return name.lower() in self._object_forms

    def recognise_form(self, frame, thr: float = 0.30, expect: Optional[str] = None,
                       mu: float = 0.6, context: bool = False):
        """Name a shape/object the eye is shown — settle its whole-shape feature to the nearest LEARNED form
        concept. Returns (name, score), or (None, score) when nothing is learned/resonates («не знаю»).

        Active inference, PRECISION-WEIGHTED: first read bottom-up. A CLEAR percept (a definite winner) is
        returned as-is — the EXPECTATION never overrides a sharp signal. Only when the read is AMBIGUOUS (no
        clear winner) does an `expect`-ation tip the settle toward it (`belief_core._settle`'s top-down pull)
        — the brain corrects the uncertain, not the obvious. A real triangle stays a triangle even if you
        expected a square; a genuinely ambiguous shape becomes the expected one.

        `expect` is the honest expectation channel — a caller/context that KNOWS what's likely. `context=True`
        additionally lets the substrate's OWN prediction (`next_after` of the last shape) prime perception and
        learns the transition — but it is OPT-IN, not the default: with a heavily-ambiguous input there is no
        reliable bottom-up guard, so an over-eager auto-prior would name an UNKNOWN thing as the expectation
        (probe 2026-07-14) — breaking «честно не знаю». So autonomy stays behind a confident, real sequence."""
        feat = self._whole_shape_feature(frame)
        if feat is None:
            return (None, 0.0)
        exp = (expect or "").strip().lower() or None
        if exp is None and context:                              # the substrate's OWN expectation from context
            prev = getattr(self, "_last_form_name", None)
            if prev:
                nxt, _ = self._form_concepts.next_after(prev)
                exp = nxt
        name0, s0 = self._form_concepts.recognize(feat)          # bottom-up (no prior)
        result, score = (name0, s0)
        if not (name0 is not None and s0 >= thr) and exp is not None:   # ambiguous → let the expectation decide
            name1, s1 = self._form_concepts.recognize(feat, expect=exp, mu=mu)
            if name1 is not None and s1 >= thr:
                result, score = name1, s1
        result = result if (result is not None and score >= thr) else None
        if result is not None and context:                       # grow the world-model + remember for next time
            prev = getattr(self, "_last_form_name", None)
            if prev and prev != result:
                self._form_concepts.learn_transition(prev, result)
            self._last_form_name = result
        return (result, float(score))

    def _recall_form(self, name: str):
        """The drawable field recalled from memory for a name — a glyph (case-tolerant) OR a learned
        shape/object. Upsampled to a drawable resolution. None if it was never imprinted — i.e. the
        substrate has NOT seen this and honestly can't draw it."""
        small = None
        for forms in (getattr(self, "_letter_forms", {}), getattr(self, "_object_forms", {})):
            for k in (name, name.upper(), name.lower()):
                if k in forms:
                    small = forms[k]
                    break
            if small is not None:
                break
        if small is None:
            return None
        from scipy.ndimage import zoom
        h, w = small.shape
        s = 96.0 / max(h, w)                             # up to a smooth drawing size; the pen is size-agnostic
        return zoom(small.astype(float), (s, s), order=1) if s > 1.0 else small.astype(float)

    def knows_form(self, name: str) -> bool:
        """Has the substrate learned how `name` looks (a glyph or a shown shape/object)? The honest gate for
        «нарисуй X» — draw it if known, else say it doesn't know."""
        return self._recall_form(name) is not None

    def read_line(self) -> str:
        """The recognised text of the current scan, in reading order — «□» where belief is unsure. The
        UI shows this; empty until glyphs are taught."""
        if not self._read_labels:
            return ""
        return "".join((w if w else "□") for w in self._read_labels)

    def read_aloud_text(self) -> str:
        """The recognised line CLEANED for the voice — unsure fixations dropped, the sweep's over-sampled
        repeats collapsed (8 fixations over 6 glyphs read «SUUP22CH» → «SUP2CH»). This string goes to the
        substrate's OWN formant voice (ipa via espeak → formants), so the eye reads it aloud in its own
        voice — the glyph→sound half of «vision→phonemes», closing sight to speech (roadmap)."""
        out = []
        for w in self._read_labels:
            if w and (not out or out[-1] != w):     # drop «□», collapse consecutive duplicates (incl. spaces)
                out.append(w)
        return "".join(out).strip()                 # no leading/trailing space from an edge word-gap

    # ── predictive reading (the brain is a PREDICTOR — a word prior corrects noisy letters) ────────
    def teach_words(self, words) -> int:
        """Add KNOWN words to the reading prior. A read word with letter-noise settles to the nearest known
        word — «прЯвет»→«привет» — the top-down correction the audit flagged missing (recognition was purely
        bottom-up, per-letter). The substrate also knows the words IT writes and the words in its own
        vocabulary; this is the explicit-teaching channel."""
        n0 = len(self._word_memory)
        for w in words or []:
            w = str(w).strip().lower()
            if len(w) >= 2 and w.isalpha():
                self._word_memory.add(w)
        return len(self._word_memory) - n0

    def _known_words(self) -> list:
        """The reading prior's vocabulary: words explicitly taught / written PLUS the substrate's own
        vocabulary (frequent word-nodes in the graph — it corrects toward words it has actually met)."""
        words = set(self._word_memory)
        try:
            for n in getattr(self.rt.graph, "nodes", [])[-400:]:
                for tok in str(getattr(n, "text", "") or "").split():
                    tok = "".join(ch for ch in tok.lower() if ch.isalpha())
                    if len(tok) >= 3:
                        words.add(tok)
        except Exception:
            pass
        return list(words)

    @staticmethod
    def _resemble(a: str, b: str) -> float:
        """Letter resemblance ∈ [0,1] — case-blind, length-aware (a same-length word with one swapped letter
        scores above a longer near-match). The metric the word prior settles by."""
        import difflib
        a, b = a.lower(), b.lower()
        r = difflib.SequenceMatcher(None, a, b).ratio()
        if len(a) == len(b) and a:
            r = 0.5 * r + 0.5 * (sum(x == y for x, y in zip(a, b)) / len(a))
        return r

    def _correct_word(self, w: str, thr: float = 0.62) -> str:
        """Settle a noisy read word to the nearest KNOWN word (top-down prior), or keep it if nothing
        resonates enough — a non-word must NOT be forced onto a real word (the brain corrects «прЯвет», not
        gibberish). A word of the SAME length gets a small bonus (a 6-letter noisy read prefers a 6-letter
        known word — the length is strong evidence), which rescues even 3-letters-wrong reads without pulling
        gibberish onto a word. Case of the original is kept."""
        raw = (w or "").strip()
        core = raw.replace("□", "")
        if len(core) < 2:
            return raw
        best, bs = None, 0.0
        for kw in self._known_words():
            s = self._resemble(core, kw)
            if len(kw) == len(core):
                s = min(1.0, s + 0.12)                    # same length = strong evidence it's this word
            if s > bs:
                bs, best = s, kw
        if best is None or bs < thr or best.lower() == core.lower():
            return raw
        return best.upper() if core.isupper() else best   # preserve ALL-CAPS shout, else the known spelling

    def see_page(self, image) -> list:
        """LOOK AT A STILL PAGE and return the units the eye holds, in reading order — the one entry
        both the probe and the UI use, so «как субстрат читает» is a single tract rather than two
        similar ones. A shown word / picture becomes: ink contrast (`_read_coherence`) → a fixation
        per component (`reading_scan`) → the letter organ's read of each.

        ⊙ These units are NOT guaranteed to be letters, and that is measured, not a caveat: a printed
        word's gaps fall under the scan's split threshold, so the word is ONE component and gets swept
        at a fixed step (кот → 4 fixations, молоко → 8). The units are stable and word-specific, which
        is all the floor above needs — a word is recognised by its own address, not by its letters."""
        self.look_page(image)
        out = []
        for f in self._read_scan:
            if f.get("space"):
                continue
            w = self._recognise_letter(f)
            if w and w != " ":
                out.append(w)
        return out

    def see_page_words(self, image, coarse: float = 3.0) -> list:
        """A page → its WORDS, in reading order: rows top→bottom, words left→right.

        The scan already lays the order down (`reading_scan`: rows are Y-bands, components run
        left→right inside a row) and it already knows where one word ends — a printed word's letter
        gaps fall under the split threshold, so ONE component IS one word. That component index is
        all this needs; nothing is re-segmented. Returns [{row, word, units}] where `units` are what
        the letter organ holds at each fixation — stable and word-specific, not necessarily letters."""
        import numpy as _np
        self.look_page(image, coarse=float(coarse))
        groups: dict = {}
        meta: dict = {}
        order: list = []
        for f in self._read_scan:
            if f.get("space"):
                continue
            key = (int(f.get("row", 0)), int(f.get("comp", 0)))
            u = self._recognise_letter(f)
            if key not in groups:
                groups[key] = []
                meta[key] = {"gap": float(f.get("gap", 0.0)), "lead": float(f.get("lead", 0.0)),
                             "x": float(f.get("x", 0.0)), "y": float(f.get("y", 0.0)),
                             "r": float(f.get("r", 8.0)),
                             "box": [float(f.get("x", 0.0))] * 2}
                order.append(key)
            meta[key]["box"] = [min(meta[key]["box"][0], float(f.get("x", 0.0))),
                                max(meta[key]["box"][1], float(f.get("x", 0.0)))]
            if u and u != " ":
                groups[key].append(u)
        out = [{"row": k[0], "word": k[1], "units": groups[k], "gap": meta[k]["gap"],
                "lead": meta[k]["lead"], "x": meta[k]["x"], "y": meta[k]["y"],
                # …and WHERE ON THE PAGE it stands, so the reader can go back and look at it again
                "box": meta[k]["box"], "r": meta[k]["r"]}
               for k in order if groups[k]]
        # ⊙⊙ THE ORDER IS LEARNED, NOT DECLARED (Igor 07-25: «мозг выучивает, что слово пишется слева
        # направо… а у арабов наоборот»). Where the substrate has learned a reading direction
        # (`rt._read_dir`, laid down whenever a teacher names a line), the page is walked along IT.
        # With no experience the scan's own left→right, top→bottom fallback stands — that is the
        # cold start, not the law.
        d = getattr(self.rt, "_read_dir", None)
        if d is not None:
            dx, dy = float(d[0]), float(d[1])
            n = (dx * dx + dy * dy) ** 0.5
            if n > 1e-6:
                dx, dy = dx / n, dy / n
                # project each word onto the learned direction; the line step is what breaks ties
                # along the learned direction, grouped by the PERPENDICULAR (the line): for a
                # direction d=(dx,dy) the across-axis is (-dy, dx) — a line is a band of equal
                # across-value, and within it words are ordered by how far along d they sit
                out.sort(key=lambda w: (round((-w["x"] * dy + w["y"] * dx) / 40.0),
                                        w["x"] * dx + w["y"] * dy))
        return out

    def read_corrected(self) -> str:
        """The read line PASSED THROUGH the word prior — each word settled to the nearest known word. This is
        predictive reading: bottom-up letters give a noisy guess, the top-down lexicon corrects it. Falls back
        to the raw line word-for-word when nothing is known / resonates."""
        line = self.read_aloud_text()
        if not line:
            return ""
        return " ".join(self._correct_word(w) for w in line.split())

    # ── drawing (the hand reproduces the held wave — the motor echo of sight) ──────────────────
    def _held_ink_field(self, src=None):
        """The wave the eye HOLDS of what it sees, as an edge-energy field for the pen to follow: the
        retina's OWN dense Gabor energy (`phase_visual._bank`), cropped to where the contours are. This is
        the VIVID imprint (the form seen now), not the dim grid-6 recall a belief concept stores — you draw
        crisply only what you see clearly. It is LETTER-AGNOSTIC — edge energy is edge energy — so a shown
        SHAPE or picture is redrawn as a line-drawing, not only text. `src` overrides the source image; else
        the attended page, else the last frame the eye saw. Returns (field, (y0, x0)) or None."""
        gray = src
        if gray is None:
            gray = getattr(self, "_read_frame_gray", None)          # attended text
        if gray is None:
            gray = getattr(self, "_last_frame_arr", None)           # else the last picture the eye saw — redraw it
        if gray is None:
            return None
        g = np.asarray(gray, dtype=float)
        if g.ndim == 3:
            g = _grey(g)
        ink = 255.0 - g                                  # |Gabor| is polarity-blind, so this is identity for an
        E = self._retina.edge_energy(ink)                # image; for text it keeps dark ink bright (read polarity)
        if E is None:                                    # STROKE scale — the pen follows detail, not gist
            return None
        ys, xs = np.where(E > 0.25 * float(E.max()))
        if len(xs) < 8:
            return None
        pad = 4
        y0, y1 = max(0, ys.min() - pad), min(E.shape[0], ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(E.shape[1], xs.max() + pad)
        return E[y0:y1, x0:x1], (int(y0), int(x0))

    def draw(self, letter: Optional[str] = None, image=None) -> dict:
        """The hand reproduces a held wave as a pen trajectory — the motor twin of reading aloud, its ink
        legible to the eye that held it (sight→hand→sight). Sources of the held wave:
          • `letter` → recall its IMPRINTED form from memory (a human draws «А» without a copy); {} if
            that glyph was never learned.
          • `image` → REDRAW a shown picture (any form — the pen follows edge energy, letter-agnostic).
          • else → the VIVID field of whatever the eye sees now (attended text, or the last frame).
        Field → `pen_trajectory` (the inverse projector) → `render_ink`. Stores + returns the stroke path
        (with pen-up breaks), the ink, and the coord space (`frame_hw`) the trajectory lives in."""
        letter = str(letter or "").strip()
        is_scene = False
        if letter:
            field = self._recall_form(letter)
            if field is None:
                self._drawing = None
                return {}
            oy = ox = 0
            frame_hw = [int(field.shape[0]), int(field.shape[1])]
        else:
            # a shown picture (or the last frame). A COLOUR painting is PAINTED — its colour fields laid
            # down (a filled scene is not a contour: the sun/sky have no edges to trace); thin line-art and
            # text are TRACED by the contour pen. Split by whether the picture actually carries colour.
            rgb_src = None
            if image is not None and np.asarray(image).ndim == 3:
                rgb_src = np.asarray(image, dtype=float)
            else:
                lf = getattr(self, "_last_frame_arr", None)
                if lf is not None and np.asarray(lf).ndim == 3:
                    rgb_src = np.asarray(lf, dtype=float)
            if rgb_src is not None and self._is_colourful(rgb_src):
                return self._paint_image(rgb_src)
            held = self._held_ink_field(src=image)
            if held is None:
                self._drawing = None
                return {}
            field, (oy, ox) = held
            is_scene = True
            base = image if image is not None else getattr(self, "_read_frame_gray", None)
            if base is None:
                base = getattr(self, "_last_frame_arr", None)
            base = np.asarray(base) if base is not None else None
            frame_hw = [int(base.shape[0]), int(base.shape[1])] if base is not None else [int(field.shape[0]), int(field.shape[1])]
        from process.drawing import pen_trajectory, render_ink
        local = pen_trajectory(field, max_points=8000 if is_scene else 4000)   # a scene has many contours
        ink = render_ink(local, field.shape, brush=float(getattr(self, "_pen_brush", 2.2)))
        traj = [(float(x + ox), float(y + oy), bool(d)) for (x, y, d) in local]   # → page / field coords
        strokes = 1 + sum(1 for (_, _, d) in local if not d) if local else 0
        self._drawing = {"traj": traj, "ink": ink, "origin": (oy, ox), "frame_hw": frame_hw,
                         "hw": [int(field.shape[0]), int(field.shape[1])], "strokes": int(strokes),
                         "from_memory": bool(letter)}
        # COLOUR — the pen draws contours (V1 edges are achromatic), but tints each stroke by the PERCEIVED
        # colour there: a coarse (blurred) read of the source, since the substrate's colour sense is low-res,
        # not pixel-exact. Only for a colour scene — letters/mono redraws stay the default ink colour.
        if is_scene:
            src_rgb = image if (image is not None and np.asarray(image).ndim == 3) else None
            if src_rgb is None:
                lf = getattr(self, "_last_frame_arr", None)
                src_rgb = lf if (lf is not None and np.asarray(lf).ndim == 3) else None
            if src_rgb is not None:
                self._drawing["colors"] = self._perceived_colors(traj, np.asarray(src_rgb, dtype=float))
        return self._drawing

    def _perceived_colors(self, traj, rgb):
        """One coarse perceived colour per trajectory point — a blurred read of the source (the substrate
        sees colour at low spatial resolution). Returns [[r,g,b]…] uint8 parallel to `traj`, for the UI to
        tint each stroke the colour the eye held there."""
        from scipy.ndimage import gaussian_filter
        perc = np.stack([gaussian_filter(rgb[:, :, c], 6) for c in range(3)], -1)
        H, W = perc.shape[:2]
        out = []
        for (x, y, _d) in traj:
            c = perc[min(H - 1, max(0, int(y))), min(W - 1, max(0, int(x)))]
            out.append([int(c[0]), int(c[1]), int(c[2])])
        return out

    @staticmethod
    def _is_colourful(rgb) -> bool:
        """Does the picture carry real COLOUR (a painting/photo) vs be near-grey line-art? Mean saturation
        over the non-near-white pixels. High → paint the colour fields; low → trace contours."""
        rgb = np.asarray(rgb, dtype=float)
        if rgb.ndim != 3:
            return False
        mx = rgb.max(2); mn = rgb.min(2)
        sat = (mx - mn) / (mx + 1e-6)
        ink = mx < 245                                   # ignore the paper
        # 0.03 cleanly splits a pastel painting (measured 0.09) from grey line-art (exactly 0 — R=G=B)
        return bool(ink.any()) and float(sat[ink].mean()) > 0.03

    def _paint_image(self, rgb) -> dict:
        """PAINT a colour picture — the hand shades its perceived colour FIELDS. A filled painting is not a
        contour: a boustrophedon sweep lays colour where the picture differs from its paper (the corners'
        background), leaving paper for the background. Reproduces sun/sky/ground as colour where a contour
        pen would catch only sharp edges. Colour is the coarse perceived hue (low-res colour sense); the
        rows are a plausible shading motion, wide-brushed (`line_w`) so they fill."""
        from scipy.ndimage import gaussian_filter
        rgb = np.asarray(rgb, dtype=float)
        H, W, _ = rgb.shape
        perc = np.stack([gaussian_filter(rgb[:, :, c], 3) for c in range(3)], -1)
        bg = np.mean([perc[0, 0], perc[0, -1], perc[-1, 0], perc[-1, -1]], 0)
        brush, step, tol = 4, 6, 30.0
        traj, colors = [], []
        down = False
        for gy in range(brush, H - brush, step):
            xs = list(range(brush, W - brush, step))
            if (gy // step) % 2:
                xs = xs[::-1]
            for gx in xs:
                col = perc[gy, gx]
                if float(np.linalg.norm(col - bg)) < tol:
                    down = False                         # background → lift, leave the paper bare
                    continue
                traj.append((float(gx), float(gy), bool(down)))
                colors.append([int(col[0]), int(col[1]), int(col[2])])
                down = True
            down = False                                 # lift at each row's end
        ink = _grey(perc) / 255.0                        # luminance placeholder (a painting isn't read back)
        strokes = 1 + sum(1 for (_, _, d) in traj if not d) if traj else 0
        self._drawing = {"traj": traj, "ink": ink, "origin": (0, 0), "frame_hw": [H, W],
                         "hw": [H, W], "strokes": int(strokes), "from_memory": False,
                         "colors": colors, "paint": True, "line_w": step}
        return self._drawing

    def write(self, text: str, height: int = 72, gap: int = 22, space: int = 44) -> dict:
        """WRITE a word — the hand spells a held thought, glyph by glyph from memory, laid left-to-right.
        The motor twin of reading a LINE aloud: `read_aloud_text` sounds the recognised line, `write`
        draws one. Each letter is recalled (`_recall_form`) and its pen trajectory offset by a running
        cursor, with a lift between glyphs; the ink is rendered from the combined path (one source of
        truth). Unknown / unlearned glyphs advance the cursor as a blank. {} if nothing could be written."""
        from process.drawing import pen_trajectory, render_ink
        from scipy.ndimage import zoom
        text = str(text or "")
        cursor = float(gap)
        pad = 8
        traj: list = []
        for ch in text:
            if ch.isspace():
                cursor += space
                continue
            fld = self._recall_form(ch)
            if fld is None:
                cursor += space                          # unlearned glyph → a gap, not a guess
                continue
            f = zoom(fld, (height / fld.shape[0], height / fld.shape[0]), order=1)
            local = pen_trajectory(f)
            if not local:
                cursor += space
                continue
            for (x, y, d) in local:
                traj.append((float(x + cursor), float(y + pad), bool(d)))
            traj.append((traj[-1][0], traj[-1][1], False))   # lift the pen between glyphs
            cursor += f.shape[1] + gap
        if not traj:
            self._drawing = None
            return {}
        hw = [height + 2 * pad, int(cursor + gap)]
        ink = render_ink(traj, (hw[0], hw[1]), brush=float(getattr(self, "_pen_brush", 2.2)))
        strokes = 1 + sum(1 for (_, _, d) in traj if not d)
        self.teach_words(text.split())               # the substrate KNOWS the words it writes — a reading prior
        self._drawing = {"traj": traj, "ink": ink, "origin": (0, 0), "frame_hw": hw, "hw": hw,
                         "strokes": int(strokes), "from_memory": True, "text": text}
        return self._drawing

    def drawing_ink(self):
        """The pen's ink as a uint8 raster (0 = paper, 255 = ink) — for preview + for feeding the drawing
        back through the reading eye. None until `draw()` / `write()` has run."""
        d = getattr(self, "_drawing", None)
        if not d:
            return None
        return (np.clip(d["ink"], 0.0, 1.0) * 255).astype(np.uint8)

    def attend_page(self, frame) -> list:
        """Attend a still page — set the read-state (static contrast map + a centred fixation on each glyph)
        so the eye HOLDS the glyph's wave, ready to recognise OR draw. The single-frame form of the live
        static-reading path: hand a card / snapshot, the eye reads it at a glance. Returns the scan."""
        from process.saccade import reading_scan
        g = np.asarray(frame, dtype=float)
        rm = _read_coherence([g])
        self._read_map = rm
        self._read_frame_gray = _grey(g)
        self._read_from_frame = True
        self._read_scan = reading_scan(rm) if rm is not None else []
        self._read_labels = [self._recognise_letter(f) for f in self._read_scan]
        return self._read_scan

    def read_drawing(self) -> str:
        """Read the pen's OWN ink back — the eye attends its drawing as a page and recognises it. This is
        the closure of sight→hand→sight (the twin of hearing back what the voice said). Returns the read
        line, «» if nothing is drawn. The page ADAPTS to the ink width, so a single glyph or a whole
        written word both land at reading size. Note: this re-attends the ink (the held wave is now it)."""
        ink = self.drawing_ink()
        if ink is None:
            return ""
        from PIL import Image
        ih, iw = ink.shape
        gh = 72; gw = max(1, int(iw * gh / ih))          # fixed reading height, width by aspect (words go wide)
        g = np.asarray(Image.fromarray(ink).resize((gw, gh)), float)
        H, W = gh + 60, gw + 60                          # margins so fixations sit inside the field
        page = np.full((H, W), 245.0)
        y0 = (H - gh) // 2; x0 = 30
        page[y0:y0 + gh, x0:x0 + gw] = 245.0 - g          # ink dark on light
        self.attend_page(np.stack([page] * 3, -1))
        return self.read_corrected()                      # predictive read-back: the word prior fixes letter noise

    def feed(self, frames: Iterable) -> list:
        """Run the whole stream; returns the per-frame trace (focus, prediction_error). The
        substrate LIVES the video — узнаёт знакомое, прогноз сходится на предсказуемом, рвётся и
        смещает фокус на неожиданном. The trace is what a demo plots (PE + focus over time)."""
        return [{"t": i, **self.feed_frame(fr)} for i, fr in enumerate(frames)]
