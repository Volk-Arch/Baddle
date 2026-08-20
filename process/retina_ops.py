"""ОПЕРАЦИИ НАД КАРТИНКОЙ — то, что не знает ни про тик, ни про сцену, ни про поле.

⊙⊙⊙⊙ ЗАЧЕМ ОТДЕЛЬНЫЙ ФАЙЛ. Эти десять операций жили внутри тика (`process/video.py`), и из-за этого
сцена и фигура-фон импортировали ТИК ради `_grey` и `_feature_edge` — то есть этаж «что там» зависел
от этажа «как течёт кадр». Измерено графом импортов: `scene → video → scene` и
`figure_ground → video → figure_ground`, две круговые зависимости на ровном месте.
⇒ Примитив обязан лежать НИЖЕ всех, кто им пользуется. Тогда «правильно сцеплены» проверяется
глазом: стрелки идут в одну сторону.

Что здесь: перевод в яркость · выборка в опорную сетку максимумом · цветовая оппонентность ·
грань по признакам · заполнение разрывов · профиль пола по строке · перевод диспаритета в близость
и его шум · когерентность чтения. Ни одна из них не держит состояния и не знает, кто её зовёт.
"""
from __future__ import annotations

import math
import os

import numpy as np

_ME_KERNELS: dict = {}   # cached spatial Gabor quadrature pairs per (orientation) — frame-independent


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

def _disparity_to_nearness(d):
    """ДИСПАРИТЕТ (px) → канал БЛИЗОСТИ, тот же, каким входит объявленная миром глубина.

    ⊗⊗⊗⊗ ДВЕ РАЗНЫЕ ФУНКЦИИ ОТ Z ЖИЛИ В ОДНОМ КАНАЛЕ, и это мерено, а не вычитано из кода. В
    `_depth_map` даровой путь кладёт `nearness(Z) = clip(1 − Z/VIEW_M)·16` — ЛИНЕЙНУЮ по Z, — а
    заработанный клал сам диспаритет, то есть `f·b/Z`. Замер на 364 тысячах точек:
    `corr(d, 1/Z) = +0.986` против `corr(d, 1 − Z/60) = +0.732`, и медиана `d·Z = 33.77` против
    `f·b = 512·0.064 = 32.8` — сходится на 3%. Канал нёс то одно, то другое, смотря по ХАРНЕССУ.

    ⊙⊙ ПОЧЕМУ ЭТО ПЕРЕЖИЛО СТОЛЬКО ВРЕМЕНИ: известные потребители написаны ОТНОСИТЕЛЬНЫМИ намеренно
    и говорят это вслух — `ground_domain` («sky rows sit at ~0 for GT and for far disparity alike»),
    `_last_nearness` («substrate-relative, not an absolute metre»), разрывы объектов. Порядок обе
    функции держат одинаково, поэтому порядковые читатели не замечали подмены.
    ⊗⊗ Но НЕ ВСЕ читают порядок. У проекта записано прямым текстом: «закон близости ЛИНЕЕН, не 1/Z ⇒
    отношение приращения к величине даёт НЕ ту τ», а τ — это закон Ли, то есть ПЕДАЛЬ. Пока пара
    была опцией, расхождение спало; умолчание `eyes=True` (08-12) разбудило его.

    ⊙ Перевод стоит ЗДЕСЬ, на границе канала, а не в органе: диспаритет есть то, что орган
    ПРОИЗВОДИТ, и пробы стерео меряют именно его в пикселях (`stereo_baseline_probe` — «ошибка px»).
    Канал же несёт близость. Одна величина — одно место перевода.
    ⊙ И предел пары выходит сам собой, без отдельного порога: `d → 0` даёт `Z → ∞`, а `nearness`
    зажимает это в НОЛЬ. Прежде там рождались «512000000 высот глаза» — дальность, которой у
    стереопары не может быть по построению.
    """
    # ⊗⊗ ВЫСОТА ГЛАЗА БЕРЁТСЯ У ОБЪЯВЛЕННОЙ ОПТИКИ, А НЕ ПО УМОЛЧАНИЮ ЧУЖОГО МИРА. `nearness`
    # зажимает по `VIEW_M = Z_MAX·высота`, и умолчание там — глаз CARLA. Пока обе камеры стояли на
    # 1.5 м, это совпадало; подъём камеры молча оставил бы канал на прежнем пределе.
    from process.carla_host import nearness as _nearness
    from adapters.phase_visual import baseline as _base, eye_h as _eye_h, fov_deg as _fov
    d = np.asarray(d, dtype=np.float32)
    h, w = d.shape[:2]
    f_px = (w * 0.5) / max(math.tan(math.radians(float(_fov())) * 0.5), 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_m = (f_px * float(_base())) / d           # d ≤ 0 ⇒ inf ⇒ близость 0, как и должно быть
    z_m = np.where(np.isfinite(z_m) & (d > 0), z_m, np.inf)
    return np.asarray(_nearness(z_m, float(_eye_h())), dtype=np.float32)

def _floor_nearness(n_rows: int, n_cols: int, law):
    """ПРОФИЛЬ ПОЛА В ЕДИНИЦАХ КАНАЛА — какую близость обязан показать ровный пол в каждой строке.

    ⊙⊙⊙⊙ ЭТО ТО, ЧЕГО ПОЛЕ НЕ МОЖЕТ ЗНАТЬ САМО, и потому объявляет его канал: геометрия камеры
    (угол · горизонт · высота глаза) ⊕ закон близости — обе величины здешние. Поле получает готовый
    профиль и сравнивает с ним поклеточно; ему по-прежнему не нужно знать ни метров, ни `VIEW_M`.
    ⊙ `Z = h·f/dy` — угловое понижение, та же формула, которой поле читает дальность строки.
    Выше горизонта (`dy ≤ 0`) пол лежит на БЕСКОНЕЧНОСТИ ⇒ близость 0, и всё видимое там ближе
    пола ПО ПОСТРОЕНИЮ. Это и снимает дыру «выше горизонта — не знаю».
    ⊗ Что это заменяет: двухпроходную медиану строки ⊕ скан горизонта в `ground_domain`. Опора
    перестаёт быть выборкой из того же шума, который по ней и судится.
    """
    # ⭐⭐⭐⭐ ОДНА ФИЗИКА — ОДНО ТЕЛО. Здесь стояло второе выражение того же профиля
    # (`Z = h·f/dy` по номерам строк), и оно ТОЖДЕСТВЕННО угловому: `tan θ = dy/f`, значит
    # `h·f/dy ≡ h/tan θ` — фокус сокращается. Строчная запись есть ЧАСТНЫЙ СЛУЧАЙ угловой для
    # равномерной пиксельной сетки, и держать её отдельной значило бы иметь две правды об одном
    # поле: угловая переживает непостоянный шаг, строчная — нет.
    # ⊙ Сигнатура остаётся ради тех, кто живёт в СТРОКАХ (пробы на кадровых записях): им дают
    # строки, углы выводятся здесь, а считает одно место.
    law = law or {}
    fov = float(law.get("fov_deg", 90.0))
    eh = float(law.get("eye_h", 1.5)) or 1.5
    hf = float(law.get("horizon_frac", 0.5))
    f_px = 0.5 * float(n_cols) / max(math.tan(math.radians(fov) * 0.5), 1e-6)
    dy = np.arange(int(n_rows), dtype=float) - hf * float(n_rows)
    # ⚠ Выше горизонта пол лежит на БЕСКОНЕЧНОСТИ, и угол там ≤ 0: `arctan` отдаёт неположительное,
    # а угловая запись сама переводит это в близость 0 (`tan θ ≤ 0` ⇒ зажим `1e-9` ⇒ `Z → ∞`).
    return _floor_by_angle(np.arctan(dy / max(f_px, 1e-9)), eh)

def _nearness_noise(d, sigma_px: float):
    """Ошибка канала БЛИЗОСТИ, наведённая собственной ошибкой диспаритета `sigma_px`.

    ⊗⊗⊗⊗ БЕЗ ЭТОГО ПЕРЕВОД КАРТЫ ЛОМАЕТ ГЕЙТ ПРИТЯЗАНИЯ. Поле сравнивает `уверенность · выступ` с
    порогом (`eye_field`: «клетка, чья ошибка больше её же выступа, не свидетельствует ни о чём»), а
    выступ считается В ЕДИНИЦАХ КАНАЛА. Пока канал нёс диспаритет, порог 0.48 px был размерно верен;
    после перевода карты в близость сравнение стало «единицы близости против пикселей».

    ⊙ Перенос — тем же законом, дифференциалом: `near = (1 − Z/VIEW)·SCALE`, `Z = f·b/d` ⇒
    `|∂near/∂d| = SCALE·f·b / (VIEW·d²)`. Ошибка растёт как `1/d²`, то есть С ДАЛЬНОСТЬЮ — и это не
    неудобство, а сама физика пары: у далёкой клетки притязание слабее любого выступа, и гейт её
    честно снимает. Предел стерео входит в поле ЧЕРЕЗ ОШИБКУ, а не отдельным порогом дальности.
    """
    # ⊙ `VIEW` — тот же предел, что зажимает карту, и он зависит от ВЫСОТЫ ОБЪЯВЛЕННОГО глаза:
    # два перевода одной величины обязаны брать её из одного места, иначе гейт притязания и карта
    # разъедутся на первом же подъёме камеры.
    from process.carla_host import view_m as _view_m, _DEPTH_SCALE as _SC
    from adapters.phase_visual import baseline as _base, eye_h as _eye_h, fov_deg as _fov
    d = np.asarray(d, dtype=np.float32)
    w = d.shape[1]
    _VIEW = _view_m(float(_eye_h()))
    f_px = (w * 0.5) / max(math.tan(math.radians(float(_fov())) * 0.5), 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (_SC * f_px * float(_base())) / (_VIEW * np.square(d))
    # ⊙ `sigma_px` бывает и КАРТОЙ: с 08-18 канал отдаёт СВОЮ ошибку сшивки поклеточно (у неё есть
    # где быть меньше — там, где говорят обе половины). Скаляр остаётся законным входом для тех,
    # кто спрашивает орган о его типичной ошибке, а не о клетке.
    _s = np.asarray(sigma_px, dtype=np.float32)
    if _s.ndim and _s.shape != d.shape:
        _s = np.float32(np.nanmedian(_s)) if np.isfinite(_s).any() else np.float32(0.0)
    return np.asarray(np.where(np.isfinite(g) & (d > 0), g, np.inf) * _s, dtype=np.float32)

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

def _feature_edge(d, frame):
    """ГРАНИЦА — РАЗРЫВ ТОГО, ЧТО СЕТЧАТКА УЖЕ СЧИТАЕТ, В ЕЁ СОБСТВЕННОЙ ПЛОТНОСТИ.

    ⊗⊗⊗⊗ ЧТО ЗДЕСЬ СНЕСЕНО И ПОЧЕМУ (08-03, эталон по пикселям — `object_carrier_probe`). Раньше на
    этом месте стоял `_contour_border`: банк Габоров, поднятый ЧЕТЫРЬМЯ отдельными входами (глубина,
    яркость, цвет, энергия V1), сведённый максимумом по ориентациям, интеграция вдоль линии и
    утоньшение поперёк. Он измерен эталоном и НЕ НЕСЁТ границ вещей: покрытие истинного контура
    1.12× случайного при равной массе края, то есть на границе предмета его не больше, чем где
    угодно. Цена — 77-105 мс на кадр, 39% всей сегментации, и ПЯТЬ входов в банк мимо каскада,
    построенного 08-01 ради того, чтобы кадр входил в фронт-энд ОДИН раз.
    ⊙⊙⊙ Кандидаты мерены одним прибором при РАВНОЙ МАССЕ КРАЯ (иначе распределения разной формы
    несравнимы — правило, записанное в прежнем докстринге и там же нарушенное):
        цвет, полная сетка          2.30×   37 мс   ← и это самый дешёвый
        яркость ⊕ цвет              2.17×
        яркость, полная сетка       2.01×   33 мс
        phase congruency, полная    1.81×  150 мс
        DoG (центр−окружение)       1.50×
        глубина СТЕРЕО              1.26×
        прежний контур              1.12×  105 мс
        phase congruency НА ПОЛЕ    0.66×
    ⇒ Решает не богатство признаков и не фаза, а ПЛОТНОСТЬ: та же величина на поле 144×256 даёт
    0.66×, на полной сетке 1.81×. Ядро банка 21×21 живёт в сетке поля, а вещь минимального размера
    там 15×15 — ЯДРО БОЛЬШЕ ВЕЩИ, и граница размазывается по огибающей. Граница есть парво-величина
    и обязана считаться на парво-плотности.
    ⊗ Поэтому НЕ ПЕРЕ-ПРОБОВАТЬ: phase congruency (фаза вместо энергии — мерено, 1.81× за 150 мс,
    хуже простого разрыва) · DoG перед банком (1.50×, и 0.31× на крупном масштабе) · возврат банка
    в границу на любой плотности · стерео-диспаритет как источник границы (1.26×, а в смеси ТЯНЕТ
    ВНИЗ: 2.17 → 2.07×).
    ⊙ Что осталось от прежнего замысла и почему это верно: граница по-прежнему инвариантна к
    признаку — яркость и цвет сводятся КАЖДЫЙ В СВОИХ ЕДИНИЦАХ (делится на свою медиану, иначе
    громкий источник заглушит тихий) и максимумом. Изменилась не идея, а этаж, на котором она живёт.
    """
    arr = np.asarray(frame, dtype=float)
    if arr.ndim < 2 or arr.size == 0:
        return None
    g = np.asarray(_grey(arr), dtype=float)
    a, b = _opponent_field(arr)
    from scipy.ndimage import sobel
    cues = []
    for x in (g, np.asarray(a, float) + np.asarray(b, float)):
        if x.shape != g.shape:
            continue
        m = np.hypot(sobel(x, axis=1), sobel(x, axis=0))
        med = float(np.median(m))
        cues.append(m / (med + 1e-9))          # свои единицы — иначе громкий источник заглушит тихий
    if not cues:
        return None
    e = cues[0] if len(cues) == 1 else np.maximum(cues[0], cues[1])
    # ⊙⊙⊙⊙ РАЗМЕТКА — НЕ ГРАНИЦА, И ОТЛИЧАЕТ ИХ ГЛУБИНА. Увидено глазами на живом кадре: край по
    # яркости и цвету висел на ДОРОЖНОЙ РАЗМЕТКЕ и на окнах зданий — самом контрастном, что есть в
    # сцене, — и резал дорогу на клетки (427 областей до вычёркивания пола). Силуэт машины при этом
    # контраста почти не имеет. Разница физическая, а не статистическая: разметка ЛЕЖИТ НА
    # поверхности, глубина на ней гладкая; силуэт есть ОБРЫВ поверхности.
    # ⇒ Вид взвешивается разрывом глубины: где поверхность не рвётся, контраст не есть граница вещи.
    # Мерено при равной массе края: вид ⊕ глубина максимумом 2.17× · вид И глубина 2.50× ·
    # ВИД, ВЗВЕШЕННЫЙ ГЛУБИНОЙ **2.61×** за 10 мс (сама даровая глубина 2.77×, но её у камеры нет).
    # ⊙ Умножение, а не «И»: оно не отбрасывает край там, где глубина молчит, а лишь понижает его —
    # то же правило точности, по которому здесь складывается всё остальное.
    # ⚠ ВЗВЕШИВАНИЕ ПРОБОВАНО ДВАЖДЫ И ОТВЕРГНУТО: умножение на `dg/медиана` меняет само
    # РАСПРЕДЕЛЕНИЕ, а порог считается по нему же — и едет следом. Жёсткое (×dg) душило далёкие вещи
    # (найдено 64.1% → 36.5% при чистоте 0.930 и маска÷вещь 3.99); смягчённое (0.5+0.5·dg) раздуло
    # край с 8% до 18% кадра и измельчило сцену с 427 областей до 3002 — хуже обоих.
    # ⇒ Порог ставится КАЖДОМУ источнику отдельно, в его собственных единицах, и они сводятся
    # логикой, а не арифметикой: граница вещи есть контраст, ПОДТВЕРЖДЁННЫЙ обрывом поверхности.
    # Мерено при равной массе: вид 2.30× · вид ⊕ глубина максимумом 2.17× · ВИД И ГЛУБИНА **2.50×**,
    # и вдвое экономнее по плотности (0.106 против 0.28).
    med = float(np.median(e))
    mad = float(np.median(np.abs(e - med))) or 1e-9
    # ⭐⭐ ПОРОГ РАЗРЫВА ЗАВИСИТ ОТ ОБЪЁМА ВЫБОРКИ, А НЕ ЕСТЬ ЧИСЛО. «Шесть сигм» измерены на КАДРЕ в
    # четверть миллиона пикселей; на угловой сетчатке (18×49 = 882) таких хвостов нет вовсе, и порог
    # не достигается НИКЕМ — грань выходила ровно нулевой. Ожидаемый максимум шума из n отсчётов
    # растёт как `√(2 ln n)`: на кадре это ~5.0 (их 6.0 с запасом), на сетчатке 3.7.
    # ⇒ величина выводится из размера, и потому переживает смену сетки — чего число не умеет.
    _k = math.sqrt(2.0 * math.log(max(e.size, 3)))
    out = e > (med + _k * 1.4826 * mad)        # тот же закон разрыва, что у скалярной ветки
    _dd = np.asarray(d, dtype=float)
    if _dd.shape == out.shape:
        _dg = np.hypot(sobel(_dd, axis=1), sobel(_dd, axis=0))
        _dm = float(np.median(_dg))
        _dmad = float(np.median(np.abs(_dg - _dm))) or 1e-9
        _brk = _dg > (_dm + _k * 1.4826 * _dmad)           # обрыв поверхности, свой закон, свои единицы
        # ⊙ допуск в 3 px: край вида и обрыв глубины не совпадают пиксель в пиксель — у них разные
        # носители и разная локализация, и требовать совпадения точки было бы требованием к прибору,
        # которого физика не обещает.
        from scipy.ndimage import binary_dilation as _bd
        out = out & _bd(_brk, iterations=3)
    out = _close_gaps(out, g, d.size)
    if out.shape != d.shape:                   # в сетку глубины — ближайшим, край дискретен
        yi = np.linspace(0, out.shape[0] - 1, d.shape[0]).astype(int)
        xi = np.linspace(0, out.shape[1] - 1, d.shape[1]).astype(int)
        out = out[np.ix_(yi, xi)]
    return out

def _close_gaps(edge, g, frame_px, min_frac: float = 0.006):
    """СО-ЛИНЕЙНОЕ ЗАМЫКАНИЕ: разрыв заполняется, только если по ОБЕ стороны вдоль ОДНОЙ линии есть край.

    ⊙⊙⊙ Это association field V1 (Field, Hayes & Hess): длинные горизонтальные связи усиливают
    со-ориентированные и СО-ЛИНЕЙНЫЕ отклики, а не любых соседей. Отсюда и правило: пиксель
    достраивается не там, где рядом что-то есть, а там, где линия ПРОДОЛЖАЕТСЯ с обеих сторон.
    Ориентация берётся у самого градиента (край ⊥ градиенту) — новых величин не заводится.

    ⚠⚠ ПОЧЕМУ ЭТО НЕ ПОВТОР ОТВЕРГНУТОГО. Замыкание уже строилось (`f72820ee`) и было снято замером:
    чистота 0.696 → 0.826, но найдено 66.5 → 49.3%, дожило 0.687 → 0.397, различимость 0.922 → 0.521 —
    вещь рассыпалась на куски. НО мерилось оно НА СЛЕПОМ КОНТУРЕ: тот контур покрывал истинные
    границы вещей в 1.12× случайного, то есть замыкались линии, лежащие НЕ на вещах, и дробление было
    неизбежно по построению. Сейчас граница покрывает истинный контур 0.60 при запасе +0.457 над
    сдвинутой формой. Условие, при котором правку отвергли, больше не выполняется — это тот самый
    случай «верно, но преждевременно», который за день подтвердился дважды.

    ⊙ ДЛИНА РАЗРЫВА НЕ КОНСТАНТА: она выведена из уже объявленного порога различимости. Минимальная
    вещь занимает `min_frac` кадра, её сторона `√(min_frac·N)`; разрыв, который имеет право чинить
    зрение, — малая доля этой стороны (восьмая). При 1024×576 это 7 px.
    """
    from scipy.ndimage import sobel
    E = np.asarray(edge, bool)
    if not E.any():
        return E
    L = max(2, int(round(np.sqrt(min_frac * float(frame_px)) / float(os.environ.get('CLOSE_DIV', 8.0)))))
    gx = sobel(np.asarray(g, dtype=float), axis=1)
    gy = sobel(np.asarray(g, dtype=float), axis=0)
    # ориентация ЛИНИИ (⊥ градиенту), квантованная в четыре направления — столько и различает решётка
    th = (np.arctan2(gy, gx) + np.pi / 2.0) % np.pi
    q = np.round(th / (np.pi / 4.0)).astype(int) % 4
    bridge = np.zeros(E.shape, bool)
    for o, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (1, -1))):
        Eo = E & (q == o)
        if not Eo.any():
            continue
        fwd = np.zeros(E.shape, bool)
        bwd = np.zeros(E.shape, bool)
        for s in range(1, L + 1):
            fwd |= _shift(Eo, s * dy, s * dx)          # линия ПРОДОЛЖАЕТСЯ впереди
            bwd |= _shift(Eo, -s * dy, -s * dx)        # …и позади
        bridge |= fwd & bwd & (q == o)                 # достраиваем ТОЛЬКО между двумя концами одной линии
    return E | bridge

def _opponent_field(rgb):
    """Оппонентные каналы поля — тот же `_opponent`, что несёт грань «цвет»."""
    arr = np.asarray(rgb, dtype=float)
    if arr.ndim != 3 or arr.shape[2] < 3:
        z = np.zeros(arr.shape[:2])
        return z, z
    if float(arr[..., :3].max()) > 1.0:
        arr = arr / 255.0
    from adapters.phase_chromatic import _opponent
    return _opponent(arr[..., :3])

def _up_mask(m, hw):
    """Маска из единиц окна обратно в пиксели кадра — повтором, без интерполяции.

    ⊙ Маска БУЛЕВА: интерполировать её нельзя (получились бы доли принадлежности), а повтор —
    это ровно обратное к блочной выборке, которой окно и получено."""
    a = np.asarray(m)
    th, tw = int(hw[0]), int(hw[1])
    ky = max(1, -(-th // a.shape[0]))
    kx = max(1, -(-tw // a.shape[1]))
    return np.repeat(np.repeat(a, ky, axis=0), kx, axis=1)[:th, :tw]


def _floor_disparity(dy_px, eye_h: float, base_m: float):
    """ТРЕТЬЯ ДВЕРЬ К ТОМУ ЖЕ ТЕЛУ: профиль пола в ДИСПАРИТЕТЕ, а не в близости.

    ⊙⊙⊙⊙ ФИЗИКА ОДНА, ЗАПИСЕЙ БЫЛО ТРИ. `d = B·f/Z` при `Z = h/tan θ` и `dy = f·tan θ` даёт
    `d = B·dy/h` — фокус сокращается ровно так же, как в угловой записи близости. Пока это
    выражение стояло безымянным (и ДВАЖДЫ подряд в `_earned_disparity`: приором фазы и вторым
    свидетелем), у профиля пола было третье место рождения, и разойтись с угловым оно могло молча:
    поправка, внесённая в одну запись, другую не трогает.
    ⚠ Выше горизонта (`dy ≤ 0`) пол лежит на бесконечности ⇒ диспаритет 0, как и близость 0 у
    угловой двери. Зажимает это вызывающий, тем же `clamp_min(0)`, каким он строит `dy`.
    ⊙ Единицы: `dy` в пикселях ИСТОЧНИКА, `base_m` и `eye_h` в одних и тех же единицах длины —
    отношение безразмерно, поэтому метров здесь не появляется."""
    return base_m * dy_px / max(float(eye_h), 1e-6)


def _floor_by_angle(th_y, eye_h: float):
    """Профиль пола в единицах канала — по УГЛУ, а не по строке: `Z = h/tan θ`.

    ⊙ Та же физика, что у `_floor_nearness`, записанная без `f` и без номера строки, поэтому
    переживает сетку, чей шаг непостоянен."""
    from process.carla_host import nearness as _nearness
    z_m = float(eye_h) / np.maximum(np.tan(np.asarray(th_y, dtype=float)), 1e-9)
    return np.asarray(_nearness(z_m, float(eye_h)), dtype=np.float32)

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

def _shift(a, dy, dx):
    """Сдвиг булевой карты без обёртывания — то, чего `np.roll` не умеет."""
    out = np.zeros_like(a)
    H, W = a.shape
    y0, y1 = max(0, dy), min(H, H + dy)
    x0, x1 = max(0, dx), min(W, W + dx)
    if y0 < y1 and x0 < x1:
        out[y0:y1, x0:x1] = a[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out


def resolvability(value, noise):
    """РАЗРЕШИМОСТЬ — «во сколько раз величина крупнее собственной ошибки», в долях 0..1.

    ⭐⭐⭐⭐⭐ ОДНО ТЕЛО НА ВСЕХ. Форма `1/(1 + σ/|x|)` есть безразмерная мера того, отличима ли
    величина от нуля своей же ошибкой, и дом судит ею ВСЁ: дальность, «торчит ли», ручательство
    октавы. Пока она стояла в трёх местах, канал публиковал ТРИ её чтения (`conf` · `vouch` ·
    поклеточную σ), и 08-20 мерено, что ВСЕ ТРИ анти-предсказывали собственный хвост, а честная
    (`noise`) лежала рядом. Две публикации одной вещи суть два места, где она расходится с собой.
    ⇒ наружу идёт ОШИБКА, а разрешимость читает потребитель — здесь, в одном теле."""
    import numpy as _np
    v = _np.abs(_np.asarray(value, dtype=float))
    e = _np.asarray(noise, dtype=float)
    return _np.clip(1.0 / (1.0 + e / _np.maximum(v, 1e-9)), 0.0, 1.0)
