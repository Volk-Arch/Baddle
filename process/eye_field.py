"""EyeField — поле в КООРДИНАТАХ ГЛАЗА. Проекция есть тождество, потому что проецировать некуда.

⊙⊙⊙⊙ ВЫВОД, А НЕ ВЫБОР (рамка Игоря 08-04: «32 на 64 кажется мало · 60 метров мало · вбок должно
строиться от ПОЛНОГО зрения · не переусложнено ли всё»).

Дальность до земли берётся ПО СТРОКЕ (`Z = f/dy`, угловое понижение), а угол — ПО СТОЛБЦУ
(`atan(c/f)`). Значит равномерная сетка по ОБРАТНОЙ дальности и углу — это равномерная сетка по
строкам и столбцам кадра. **BEV в этих координатах и ЕСТЬ нижняя половина картинки.**

Отсюда разом:
  · **проекция исчезает.** Ни пересборки в отдельную сетку, ни ресемплинга, ни обратной проекции
    для вьюера: поле лежит НА кадре;
  · **границы сетки перестают объявляться.** `X_MAX` · `Z_MAX` · `NZ` · `NX` были четырьмя
    назначенными числами; здесь их задаёт кадр и предел разрешения строки (`dy ≥ DY_MIN`);
  · **боковое покрытие равно полю зрения по построению** — периферия строит поле наравне с центром;
  · **два представления мира становятся одним.** Картинка и сетка больше не могут разъехаться, а
    весь день 08-04 ушёл ровно на то, чтобы они не разъезжались (девять единиц дальности, семь
    смешений владельца величины).

⊙ Метрика не теряется — она переезжает в цену ребра якобианом:
      шаг по строке  `Δs = f/dy²`        шаг по столбцу  `Δs = 1/dy`
Решатель уже берёт РАЗДЕЛЬНЫЕ `cv`/`ch` на клетку, поэтому `_sweep` не тронут.

⊙ И эгодвижение тоже упрощается: вперёд на `Δs` даёт `dy' = dy/(1 − Δs·dy/f)`, рыскание на θ —
РАВНОМЕРНЫЙ сдвиг столбцов `c + f·θ`. Обе замкнутые, вместо двумерной интерполяции сетки.

## МЕРЕНО ДО СТРОЙКИ (`eye_field_probe`, 40 кадров)
    решатель 7.9 мс на сетке 70×256 = 17 920 клеток — вдевятеро больше нынешней 32×64 и столько же,
    сколько старое поле тратило на ПЯТЬ солвов бисекции · покрытие видимой земли 100% против 85.1%
    у окна ±5.5 · горизонт 64 высоты (≈96 м) против 40 (60 м).
⚠ Про периферию честно: выигрыш 15%, а не «в разы» — дальний край, где расхождение огромно, занимает
малую долю пикселей. Настоящий выигрыш в РАЗРЕШЕНИИ и ГОРИЗОНТЕ.

## ФИЗИКА РЕШЕНИЯ
Сцепление вместо цены поверхности · тормозной путь вместо цены тумана · маска вместо 300 ·
вычисленный темп вместо бисекции по бару. ⚠ И та же незакрытая часть: сцепление ОБЪЯВЛЕНО, а должно
чувствоваться телом (`g_lat` против команды руля).
"""
from __future__ import annotations

import os

import numpy as np

from process.affordance_field import _GATE_K, BIG, ground_domain, solve_field

DY_MIN = 2.0           # ближе к горизонту строка перестаёт разрешать дальность — предел ЗРЕНИЯ, а
#                        не назначенный горизонт: при f=128 это 64 высоты глаза (≈96 м)
MU_LOW = 0.5           # сцепление ЧУЖОЙ поверхности к своей — физический факт (асфальт ~0.8 против
#                        травы ~0.4). ⚠ ДОЛГ: должно ЧУВСТВОВАТЬСЯ, а не объявляться
A_BRAKE = 3.0          # тормозная способность тела при μ=1, высот глаза/с² (≈4.5 м/с²)
A_LAT_H = 1.17        # боковая власть тела, высот глаза/с (≈1.75 м/с) — ею же меряется,
#                        насколько спуск может уйти вбок, пока поднимается на строку
BODY_HALF = 0.60       # полуширина тела, высот глаза (≈0.9 м)
MASS_COST = 1e6        # непроходимо — МАСКА, выраженная числом лишь потому, что решатель берёт числа


class EyeField:
    """Поле, чья сетка есть кадр. Состояние: 0 неизвестно · 1 свободно · 2 занято."""

    def __init__(self):
        self.phi = None
        self.state = None
        self.road = None
        self.intent = None
        self.movers = []
        self.v_open = 1.0
        self.pedal = 0.0           # доля продольной власти тела, потребная чтобы прийти к v_plan
        self._sf = 1.0             # ПРОТИВ КАКОГО ТЕМПА посчитана лицензия (стык, молчавший до 08-05)
        self.shed = 0.0
        self.flow = 1.0
        self.pressure = 0.0
        self.tau_car = None
        self.tau_free = None
        self.side = 0.0
        self.lane_reads = []
        self.lane_gain = 0.0
        self.block = "none"
        self.block_z = None
        self.squeeze = 0.0
        self.shy = 0.0
        self.y0 = 0
        self._held = None          # (состояние, возраст) в координатах ГЛАЗА
        self._warp = (0.0, 0.0)
        self._limits = {}
        self._line_bev = None
        self._fpx = 1.0
        self._yhor = 0.0
        self._dy = None

    # ── геометрия сетки: она же геометрия кадра ─────────────────────────────
    def _grid(self, h, w, fov_deg, horizon_frac=0.5):
        """Строки НИЖЕ горизонта с `dy ≥ DY_MIN` × все столбцы. Размер зависит только от кадра,
        поэтому держимая картина имеет постоянную форму — в отличие от области земли, чья верхняя
        граница ездит по кадру.

        ⊗⊗⊗⊗ ГОРИЗОНТ ОБЪЯВЛЯЕТ ИСТОЧНИК, А НЕ МЫ. Здесь стояло `0.5·h` — предположение о нулевом
        тангаже, которое мир прямо опровергает: камера смотрит вниз на 5° (`_SENSOR_HPR`), и
        горизонт лежит на 45 строк выше середины. Вся дальность поля читается по `f/(y − y₀)`,
        значит ошибка в `y₀` — это ошибка в КАЖДОЙ дальности, и она квадратична по скорости
        (`v ∝ 1/d²`). Мерено косвенно ДО находки: чувство темпа переоценивало истину в 1.55-1.74."""
        self._fpx = 0.5 * w / np.tan(np.radians(float(fov_deg)) / 2.0)
        self._yhor = float(horizon_frac) * h
        r0 = int(np.ceil(self._yhor + DY_MIN))
        rows = np.arange(r0, h, dtype=float)
        self._dy = (rows - self._yhor)[:, None]
        self.y0 = r0
        return r0, len(rows)

    def world_zx(self):
        """(Z, X) каждой клетки в высотах глаза — для тех, кому нужен мир, а не кадр."""
        c = (np.arange(self.state.shape[1], dtype=float) - (self.state.shape[1] - 1) / 2.0)[None, :]
        return self._fpx / self._dy, c / self._dy

    # ── build ────────────────────────────────────────────────────────────────
    def build(self, depth, image=None, movers=(), speed_frac=1.0, semantic=None, nav=0.0,
              law=None, ego_dx_px=0.0, dt_s=0.18, voxel=None, fog_prior=0.0):
        h, w = np.shape(depth)[:2]
        # ⊙⊙⊙⊙ ПРОТИВ КАКОГО ТЕМПА посчитана лицензия — публикуется ПЕРВЫМ делом, до всякого раннего
        # выхода. Величина не поля, а потребителя: `v_open` есть доля ПРОЕКТНОЙ скорости, и одна она
        # не говорит, разгоняться или тормозить, — это говорит РАЗНОСТЬ с тем, чем я иду сейчас.
        # ⚠⚠ Здесь стоял МОЛЧАЛИВЫЙ СТЫК, и он держал машину: `_sf` ставило только старое поле
        # (`affordance_field:293`), новое — нет, а потребитель читает `getattr(fld, "_sf", 1.0) or 1.0`
        # ⇒ получал 1.0 ВСЕГДА, гейт «поле разрешает больше, чем я иду» становился тождественно
        # истинным, и кап `2·v_open − 1` накладывался безусловно. При v_open ≈ 0.49 это ≈ −0.02:
        # педаль зажата в ноль, акт не совершается, вигору не на чем подняться. Мерено 08-05:
        # два сида из трёх стояли (скорость 0.030 и 0.004), и решала одна величина — v_open ≷ 0.5.
        # ⊙ `getattr` с правдоподобным умолчанием есть проглоченный `except`: он не молчит, он
        # ВОЗВРАЩАЕТ ЧИСЛО, и потому неотличим от исправной работы ни по одному счётчику.
        self._sf = max(1e-2, float(speed_frac))
        r0, nr = self._grid(h, w, float(law["fov_deg"]),
                            float(law.get("horizon_frac", 0.5)))
        v_design = float(law["v_design"])
        if nr < 8:
            self.phi = None
            return self
        y0g, lower, excess, gate, med = ground_domain(depth)
        # ── СОДЕРЖИМОЕ КЛЕТКИ. Никакой проекции: строка кадра И ЕСТЬ строка сетки.
        st = np.zeros((nr, w), np.uint8)
        lo, hi = max(r0, y0g), h
        if hi > lo:
            sl = slice(lo - r0, hi - r0)
            mass = (excess > gate)[lo - y0g:hi - y0g]
            # ⊙⊙ ВЕРТИКАЛЬ, СЛЕПАЯ ДЛЯ ГЕЙТА МАССЫ. Стена во всю ширину ВЛАДЕЕТ медианой своих строк,
            # значит `excess ≈ 0` и она читается как земля. Её подпись другая: близость перестаёт
            # РАСТИ от строки к строке — у пола она растёт постоянным ходом, у вертикали ход нулевой.
            # ⚠ Величина безразмерная: отношение хода строки к типичному ходу, не порог по единицам.
            # ⊗ Найдено САМОПРОВЕРКОЙ: синтетическая стена в 190 столбцов из 256 не укорачивала
            # видимую даль вовсе, потому что этого органа в поле координат глаза просто не было.
            adv = np.diff(med)
            pos = adv[adv > 1e-9]
            am = float(np.median(pos)) if pos.size else 1e-9
            vert = np.zeros(len(med), bool)
            vert[:-1] = adv < 0.05 * am
            st[sl] = np.where(mass | vert[lo - y0g:hi - y0g, None], 2, 1)
        # выше области земли — неизвестно (0): туда глаз не смотрит как на пол
        self.state = st
        seen, occ = st != 0, st == 2

        # ── СЦЕПЛЕНИЕ от вида: похожесть на поверхность ПОДО МНОЙ. Классов нет.
        mu = np.ones((nr, w))
        if image is not None and np.ndim(image) == 3:
            im = np.asarray(image, dtype=np.float32)[r0:h]
            if im.shape[:2] == (nr, w):
                pat = im[-4:, w // 2 - 8:w // 2 + 8].reshape(-1, im.shape[2])
                d = np.linalg.norm(im - np.median(pat, axis=0)[None, None, :], axis=2)
                mg = float(np.median(d)); sg = float(np.median(np.abs(d - mg))) + 1e-6
                mu = 1.0 - (1.0 - MU_LOW) * np.clip((d - mg) / (_GATE_K * sg), 0.0, 1.0)
        # ── ДОРОГА: слой учителя/выученного, если он есть. Сетка та же, перевода нет.
        self.road = np.zeros((nr, w), bool)
        if semantic is not None:
            sm = np.asarray(semantic)
            if sm.shape[:2] == (h, w):
                self.road = (sm[r0:h] == 1)

        # ── ДЕРЖИМАЯ КАРТИНА в координатах глаза. Варп замкнутыми формулами.
        self._warp = (0.0, 0.0)
        ds = max(0.05, float(speed_frac)) * v_design * float(dt_s)
        yaw = -float(ego_dx_px) / max(w, 1)
        if self._held is not None and self._held[0].shape == (nr, w):
            from scipy.ndimage import map_coordinates as _mco
            h_s, h_a = self._held
            rr, cc = np.mgrid[0:nr, 0:w]
            dy_now = self._dy[:, 0][:, None] * np.ones((1, w))
            # откуда пришла эта клетка: назад по своему движению
            dy_src = dy_now / np.maximum(1.0 + ds * dy_now / self._fpx, 1e-3)
            r_src = dy_src - DY_MIN + (self._yhor + DY_MIN - r0)
            c_src = cc + self._fpx * yaw
            h_s = _mco(h_s, [r_src, c_src], order=0, mode="constant", cval=0)
            h_a = (_mco(h_a, [r_src, c_src], order=1, mode="constant", cval=1e6)
                   + float(dt_s)).astype(np.float32)
            self._warp = (float(ds), float(yaw))
        else:
            h_s = np.zeros((nr, w), np.uint8)
            h_a = np.full((nr, w), 1e6, np.float32)
        # ⊙⊙⊙⊙ ДВИЖЕНИЕ ЕСТЬ НЕВЯЗКА, а не объект (рамка Игоря 08-04: «зачем нам вообще помечать
        # встречку как-то… это просто масса, которая движется»). Держимая картина уже снесена МОИМ
        # движением; всё, что после этого не совпало с тем, что глаз видит сейчас, движется
        # относительно мира ПО ПОСТРОЕНИЮ. Ни меток, ни сопоставления пятен, ни треков, ни оценщика
        # постоянной скорости, ни гонки с конусами неопределённости.
        # ⊙⊙ И скорость каждой массы считать НЕ НУЖНО. Нужно не «где он будет», а «можно ли на это
        # рассчитывать»: клетка, чьё содержимое меняется, непредсказуема, а непредсказуемое у нас уже
        # имеет физический смысл — тормозной путь не длиннее того, на что можно положиться. Значит
        # движущаяся масса входит в поле СОКРАЩЕНИЕМ ВИДИМОЙ ДАЛИ, и торможение перед встречной
        # выпадает из закона Ли, а не из отдельного механизма.
        # ⚠ Риск назван и меряется: ошибка эгодвижения становится ложным движением. На статической
        # сцене невязка обязана быть около нуля — `churn_share` в `_limits`.
        churn = (h_a < 1.0) & seen & ((h_s == 2) != (st == 2))
        self._churn = churn
        h_s[seen] = st[seen]
        h_a[seen] = 0.0
        h_s[(h_s == 2) & (h_a > 2.5)] = 0          # стоящая масса могла уехать
        self._held = (h_s, h_a)
        self.state = st = h_s
        seen, occ = st != 0, st == 2

        # ── ЯКОБИАН: длина шага в мире, разная у строк и столбцов и разная с дальностью
        ds_row = self._fpx / (self._dy * self._dy) * np.ones((1, w))
        ds_col = (1.0 / self._dy) * np.ones((1, w))

        # ── ВИДИМАЯ ДАЛЬ по коридору тела ⇒ предел скорости по Ли
        c_off = (np.arange(w, dtype=float) - (w - 1) / 2.0)[None, :]
        x_h = c_off / self._dy
        corr = np.abs(x_h) < BODY_HALF * 2.0
        # ⊙ НЕПРЕДСКАЗУЕМОЕ СЧИТАЕТСЯ НАРАВНЕ С НЕВИДИМЫМ: на что нельзя положиться, за то нельзя
        # и заезжать быстрее, чем успеешь встать. Одна строка вместо органа движителей.
        trust = seen & ~occ & ~getattr(self, "_churn", np.zeros_like(seen))
        # ⊙⊙ ДАЛЬ КОНЧАЕТСЯ ТАМ, ГДЕ НЕ ОСТАЁТСЯ ЗАЗОРА ШИРИНОЙ С ТЕЛО, а не там, где испорчена
        # половина коридора. Водитель не тормозит перед машиной в СОСЕДНЕМ ряду — он тормозит, когда
        # проехать негде. ⊗ Прежнее правило «>50% коридора надёжны» суррогат: самопроверка показала,
        # что масса в 24 столбца из 72 его не трогала вовсе (d_vis 64.0 и на статике, и на движении).
        # ⊙ Ширина тела в столбцах растёт с приближением сама: `2·BODY_HALF·dy` — то же уравнение
        # проекции, никакой отдельной мерки.
        need = np.maximum((2.0 * BODY_HALF * self._dy[:, 0]).astype(int), 1)
        tw = (trust & corr)
        ok_row = np.zeros(nr, bool)
        for _r in range(nr):
            row = tw[_r]
            if not row.any():
                continue
            # самый длинный непрерывный пробег доверенных клеток в строке
            idx = np.flatnonzero(np.diff(np.r_[0, row.view(np.int8), 0]))
            ok_row[_r] = (idx[1::2] - idx[::2]).max() >= need[_r]
        z_row = (self._fpx / self._dy)[:, 0]
        # ⚠⚠ СЧИТАТЬ ОТ СЕБЯ ВДАЛЬ, А НЕ ОТ ГОРИЗОНТА К СЕБЕ. Строка 0 сетки — ГОРИЗОНТ, машина
        # стоит в ПОСЛЕДНЕЙ. Первая редакция искала первую надёжную строку сверху и мерила видимость
        # в обратную сторону: самопроверка показала, что стена в 190 столбцов из 256 не укорачивала
        # даль ВООБЩЕ (d_vis 64.0 при полностью перегороженном коридоре).
        # ⊙ Ближние строки, где опоры не видно, пропускаются — под собственным носом камера не видит
        # никогда, и это свойство моего положения к глазу, а не мира.
        ok_up = ok_row[::-1]                                  # от машины вдаль
        gi = np.where(ok_up)[0]
        if gi.size:
            bad = np.where(~ok_up[gi[0]:])[0]
            r_stop = (gi[0] + bad[0]) if bad.size else (nr - 1)
            d_vis = float(z_row[nr - 1 - r_stop] - z_row[nr - 1])
        else:
            d_vis = 0.5                                       # опоры не видно вовсе — только шагом
        d_vis = max(float(abs(d_vis)), 0.5)
        mu_here = float(np.median(mu[-3:, w // 2 - 8:w // 2 + 8]))
        v_sight = float(np.sqrt(max(2.0 * mu_here * A_BRAKE * d_vis, 1e-6)))

        # ── СРЕДА = 1/ДОСТИЖИМАЯ СКОРОСТЬ. Занятое — маска.
        v_cell = np.maximum(np.minimum(mu * v_design, v_sight), 1e-3)
        cv = np.where(occ, MASS_COST, ds_row / v_cell)
        ch = np.where(occ, MASS_COST, ds_col / v_cell)
        goal = (~occ)[:2, :].copy()
        gm = np.zeros((nr, w), bool)
        gm[:2, :] = goal
        if not gm.any():
            gm[0, :] = True
        phi = solve_field(cv, ch, gm)
        self.phi = phi
        cr, cc0 = nr - 1, w // 2
        tau = float(phi[cr, cc0])
        self.tau_car = tau
        reachable = tau < BIG / 2

        # ── ТЕМП вычисляется: минимум достижимой скорости на ОБЯЗАТЕЛЬНОМ участке (тормозной путь),
        # плюс предел по кривизне из КРУГА ТРЕНИЯ (то же сцепление держит и поворот, и торможение).
        tr = self.trajectory(max_steps=64)
        v_now = max(1e-2, float(speed_frac)) * v_design
        d_commit = max(v_now * v_now / (2.0 * mu_here * A_BRAKE), 1.0)
        v_plan = float(v_cell[cr, cc0])
        if tr:
            zc = self._fpx / self._dy[:, 0]
            keep = [(r, c) for (r, c) in tr if abs(zc[int(r)] - zc[cr]) <= d_commit]
            if keep:
                rr_ = np.array([int(r) for r, _ in keep]); cc_ = np.array([int(c) for _, c in keep])
                v_plan = float(np.min(v_cell[rr_, cc_]))
                if len(keep) >= 3:
                    dz = abs(zc[rr_[-1]] - zc[cr])
                    dx = abs((cc_[-1] - cc0) / float(self._dy[rr_[-1], 0]))
                    if dz > 1e-3 and dx > 1e-3:
                        v_plan = min(v_plan, float(np.sqrt(mu_here * A_BRAKE * dz * dz / (2.0 * dx))))
        self.v_open = float(np.clip(v_plan / max(v_design, 1e-9), 0.0, 1.3)) if reachable else 0.0
        sf = self._sf                                # ⊙ одна величина, объявленная в начале сборки
        self.shed = float(np.clip(1.0 - self.v_open / sf, 0.0, 1.0)) if reachable else 1.0
        # ⊙⊙⊙⊙ ПЕДАЛЬ — ЭТО УСКОРЕНИЕ, А НЕ УРОВЕНЬ, и потому она считается ЗДЕСЬ, где лежит физика.
        # Потребное ускорение, чтобы прийти к достижимому темпу на ОБЯЗАТЕЛЬНОМ участке (закон Ли:
        # `a = (v² − v₀²)/2d`), делённое на собственную власть тела над продольной осью (`μ·A_BRAKE`,
        # круг трения). Отношение безразмерно и есть доля педали — ни одной новой константы.
        # ⊗⊗⊗⊗ ЧТО ЭТО ЗАМЕНЯЕТ: `cap = 2·v_open − 1`. То отображение выведено из педали ПЕСОЧНИЦЫ
        # (`v_target = v_max·(1+t)/2`), а песочницу снесли 07-31; у MetaDrive педаль — газ/тормоз,
        # то есть УСКОРЕНИЕ. Прежняя форма несла мёртвую точку ровно на `v_open = 0.5` (мерено
        # 08-05: два сида из трёх стояли, и решала одна величина — v_open ≷ 0.5) и по построению
        # не могла тронуть машину: разрешение умеет только НЕ ЗАПРЕЩАТЬ, побудить оно не может.
        # ⊙ У разности знак верен сам собой, и мёртвой точки нет НИГДЕ: стоя `v_now → 0`, время
        # прибытия бесконечно, потребное ускорение максимально ⇒ педаль в пол. Тормоз — тот же член
        # с другим знаком, когда среда закрывается быстрее, чем я успеваю сбросить.
        # ⚠ Это ещё не ЦЕЛЬ, и выдавать это за неё нельзя: `v_plan` говорит, с какой скоростью
        # намерение достижимо, а само намерение (доехать до фронтира собственного зрения) держит
        # спуск поля. Настоящая цель — маршрут ⊕ эпистемический драйв — встанет сюда же, в `v_plan`.
        self.pedal = (float(np.clip((v_plan * v_plan - v_now * v_now)
                                    / (2.0 * d_commit * mu_here * A_BRAKE), -1.0, 1.0))
                      if reachable else -1.0)
        self.tau_free = float(z_row[0]) / max(v_now, 1e-2)
        self.flow = float(np.clip(self.tau_free / max(tau, 1e-9), 0.0, 1.0)) if reachable else 0.0
        self.pressure = float(np.clip(1.0 - self.flow, 0.0, 1.0))
        self._limits = {"d_vis": d_vis, "v_sight": v_sight, "mu_here": mu_here,
                        "v_plan": v_plan, "v_design": v_design,
                        "blocked_share": float(occ.mean()), "cells": int(nr * w),
                        "churn_share": float(getattr(self, "_churn", np.zeros(1)).mean())}

        near = (self._fpx / self._dy[:, 0]) < 9.0
        occ_ahead = occ & near[:, None] & corr
        self.block = "geometry" if (not reachable and bool(occ_ahead.any())) else "none"
        rws = np.where((occ & corr).any(axis=1))[0]
        self.block_z = float(z_row[rws.max()]) if rws.size else None

        # ── ОКОЛОТЕЛЕСНОЕ: масса рядом со мной, взвешенная близостью
        z_all = self._fpx / self._dy
        win = occ & (z_all < 7.5) & (np.abs(x_h) < 1.9)
        wcl = np.clip(1.0 - z_all / 7.5, 0.0, 1.0)
        nrm = max(float((z_all[:, 0] < 7.5).sum()) * 1.25, 1.0)
        pl = float((wcl * win * (x_h < 0)).sum()) / nrm
        pr = float((wcl * win * (x_h >= 0)).sum()) / nrm
        msq = 0.5 * (pl + pr)
        self.squeeze = float(msq / (1.0 + msq))
        self.shy = float(-(pr - pl) / (pl + pr + 1e-9)) * min(1.0, msq)

        # ⊙⊙ НАМЕРЕНИЕ ДЕРЖИТСЯ (рамка Игоря: «поле было сглажено по времени — как будто едешь по
        # стабильной карте, предметы не сильно двигаются же, а не пересчёт каждый тик»). Держимая
        # картина МИРА у нас есть, а держимая ЛИНИЯ при переписывании потерялась: я писал
        # `intent = fresh`. Линия — прошлая, снесённая моим движением и подтянутая к свежей.
        fresh = self.trajectory(max_steps=96)
        old = self.intent
        if (old is not None and len(old) > 3 and len(fresh) > 3
                and not os.environ.get('EF_NO_HOLD')):
            ti = np.linspace(0.0, 1.0, 48)

            def _rs(p):
                p = np.asarray(p, dtype=float)
                t = np.linspace(0.0, 1.0, len(p))
                return np.stack([np.interp(ti, t, p[:, 0]), np.interp(ti, t, p[:, 1])], 1)

            mix = 0.65 * _rs(old) + 0.35 * _rs(fresh)
            self.intent = [(float(r), float(c)) for r, c in mix]
        else:
            self.intent = [(float(r), float(c)) for r, c in fresh]
        self.movers = []
        return self

    # ── чтение ───────────────────────────────────────────────────────────────
    def trajectory(self, max_steps=64, start=None, max_time_s=None):
        """Спуск по τ от машины. Клетки — (строка, столбец) КАДРА, потому что сетка и есть кадр.

        ⊙⊙⊙⊙ БОКОВОЙ ШАГ — СТОЛЬКО, СКОЛЬКО ТЕЛО УСПЕВАЕТ, ПОКА ПОДНИМАЕТСЯ НА СТРОКУ. Не «один
        столбец», а `A_LAT·Δt` в мире, переведённое в столбцы той же проекцией (`·dy`). ⊗ Прежний
        перебор шести соседей был неверен ДВАЖДЫ, и обе стороны видны на картинке:
          · ОГИБАТЬ НЕЧЕМ. Столбец на строку в координатах глаза — ничтожное смещение: за все 70
            строк набирается ~1 высота глаза вбок. Поле не могло обойти ничего ПО ПОСТРОЕНИЮ
            (рамка Игоря: «поле зачастую это огибающая препятствий, оно скатывается не по прямой»);
          · НА РОВНОМ МЕСТЕ ДРЕЙФУЕТ. Без препятствий φ выходит горизонтальными полосами, столбцы
            равноценны, и ничья разрешалась СДВИГОМ ВБОК — 110 столбцов за 69 строк на пустой прямой.
            А `escape_dir` читает ровно этот снос, то есть поле командовало постоянный увод.
        ⇒ Ничья решается ПРЯМО ВПЕРЁД: вбок уходим, только если там СТРОГО лучше на величину, а не
        на разряд числа. Иначе «уехала и не вернулась» рождается в самом спуске, без всякой среды."""
        if self.phi is None:
            return []
        nr, nc = self.phi.shape
        r, c = (nr - 1, nc // 2) if start is None else start
        out, seen = [(r, c)], set()
        v = max(float(getattr(self, "_limits", {}).get("v_plan", 1.0)), 1e-3)
        for _ in range(max_steps):
            if r <= 0 or (r, c) in seen:
                break
            seen.add((r, c))
            dy_r = float(self._dy[r, 0])
            dt_row = (self._fpx / (dy_r * dy_r)) / v          # время подъёма на строку
            span = max(1, int(A_LAT_H * dt_row * dy_r))       # достижимо вбок, в столбцах
            r2 = r - 1
            lo, hi = max(0, c - span), min(nc, c + span + 1)
            seg = self.phi[r2, lo:hi]
            j = int(np.argmin(seg))
            here = self.phi[r, c]
            if not np.isfinite(seg[j]) or seg[j] >= here:
                break
            # ничья по столбцам — держим курс: вбок только за СТРОГО меньшее время
            straight = self.phi[r2, c] if lo <= c < hi else np.inf
            c2 = c if (np.isfinite(straight) and straight <= seg[j] * (1.0 + 1e-6)) else lo + j
            r, c = r2, int(c2)
            out.append((r, c))
        return out

    def time_index(self, tr, t_s: float) -> int:
        """Первая точка линии, куда я приеду через `t_s` — φ И ЕСТЬ время прибытия, поэтому спуск
        сам себе прямая модель: отдельного симулятора тела не нужно."""
        if t_s <= 1e-6 or len(tr) < 4 or self.phi is None:
            return 0
        p0 = float(self.phi[int(tr[0][0]), int(tr[0][1])])
        for j, (r, c) in enumerate(tr):
            if (p0 - float(self.phi[int(r), int(c)])) >= t_s:
                return min(j, len(tr) - 3)
        return len(tr) - 3

    def escape_dir(self, steps=12, from_time_s=0.0):
        """Боковой снос спуска в ВЫСОТАХ ГЛАЗА ∈ [−1..1] (+ вправо) — та же величина, что читает руль."""
        tr = self.trajectory(max_steps=steps + 4)
        if len(tr) < 4 or self._dy is None:
            return 0.0
        r0_, c0_ = tr[0]
        rk, ck = tr[min(steps, len(tr) - 1)]
        x0 = (c0_ - self.phi.shape[1] / 2.0) / float(self._dy[int(r0_), 0])
        xk = (ck - self.phi.shape[1] / 2.0) / float(self._dy[int(rk), 0])
        return float(np.clip(xk - x0, -1.0, 1.0))

    def to_image(self, pts):
        """Обратная проекция — ТОЖДЕСТВО (плюс смещение первой строки). Ради него держались профиль
        близости и двоичный поиск по нему; здесь их нет, потому что проецировать некуда."""
        return [(float(r) + self.y0, float(c)) for (r, c) in pts]

    def phi_image(self):
        return (self.phi, None if self.phi is None else (self.phi < BIG / 2))

    def mover_ghosts(self):
        return []

    def lane_paths(self, max_steps=24, max_time_s=None):
        return []
