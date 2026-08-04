"""TractionField — поле, у которого нет функции стоимости. Решает ФИЗИКА, а не веса.

⊙⊙⊙⊙ ЗАЧЕМ (рамка Игоря 08-04: «чинить соотношение членов среды звучит не биологично, а
выстраивание хардкодов; сама физика должна отвечать на вопрос куда ехать»).

У `AffordanceField._decide` среда есть СУММА разнородных членов с руками расставленными весами —
перепись насчитала восемь голых чисел и 34 зажима:

    стена 300.0 · туман 1.5 + 5.0·vf² · ореол 6.0·vf · подъём G_CLIMB 6.0
    бар течения flow > 0.55 · поиск темпа hi 1.3·sf, lo 0.15·sf · блок v_open < 0.12·sf

Ни одно из них не выведено. Их подбирали, и каждый подбор — это ответ на вопрос «куда ехать»,
данный руками вместо физики.

## ЧТО ЗАМЕНЯЕТ ИХ ЗДЕСЬ

**У поверхности нет цены — у неё есть СЦЕПЛЕНИЕ.** Сцепление не выбирают: оно входит в уравнения
движения и ограничивает ДОСТИЖИМОЕ. Отсюда всё остальное:

  · `v ≤ μ·v_design`            — по чему еду, то и несёт: на траве держит хуже, значит медленнее;
  · `v ≤ √(2·μ·a_torm·d_видно)` — тормозной путь не длиннее видимого (закон Ли). Туман перестаёт
                                  быть ЦЕНОЙ и становится ПРЕДЕЛОМ СКОРОСТИ, каким он и является;
  · конус достижимости от МЕСТНОГО сцепления — на траве он у́же, значит выхода оттуда на скорости
    НЕТ, и волна туда не течёт не потому что дорого, а потому что НЕКУДА;
  · занятая клетка — не цена 300, а МАСКА: непроходимо.

⊙⊙ И тогда съезд перестаёт штрафоваться. Он ОТНИМАЕТ ВОЗМОЖНОСТИ — ровно то, чем съезд и является
физически. Возвращающая сила не заводится отдельно: дорога быстрее, значит время через неё меньше,
значит спуск ведёт на неё сам.

⊙ Темп не ищется бисекцией по бару, взятому ниоткуда. Он ВЫЧИСЛЯЕТСЯ: самая быстрая скорость, при
которой весь план остаётся физически исполнимым, есть минимум достижимой скорости вдоль плана.

## ЧТО ОСТАЛОСЬ ОБЪЯВЛЕННЫМ, И ПОЧЕМУ ЭТО НЕ ВЕСА

Тело знает своё: тормозную способность и боковую власть. Мир знает свой проектный темп. Поверхность
знает своё сцепление — и это ФАКТ (асфальт ~0.8, трава ~0.4), а не подобранный коэффициент.
⚠⚠ Но объявлять его всё же не следует, и это записанный долг: сцепление ЧУВСТВУЕТСЯ — тело меряет
`g_lat` против того, что скомандовал руль, и расхождение и есть μ. Вестибулярный канал у субстрата
есть и доходит ровно до одного потребителя (`_feel_load`); сюда он не подключён. До тех пор `MU_LOW`
стоит объявлением с этой пометкой, а не выведенной величиной.
"""
from __future__ import annotations

import numpy as np

from process.affordance_field import (BIG, NX, NZ, X_MAX, Z_MAX, A_LAT, R_MIN, _CX, _CZ,
                                      AffordanceField, solve_field)

MU_LOW = 0.5           # сцепление ЧУЖОЙ поверхности к своей — физический факт (асфальт ~0.8 против
#                        травы/грунта ~0.4), а не подобранный вес. ⚠ ДОЛГ: должно ЧУВСТВОВАТЬСЯ
#                        телом (`g_lat` против команды руля), а не объявляться.
A_BRAKE = 3.0          # тормозная способность тела при μ=1, единиц поля/с² (высот глаза/с²; ≈4.5 м/с²
#                        — обычное комфортное замедление легковой). Свойство ТЕЛА, как и его ширина.


class TractionField(AffordanceField):
    """То же восприятие, другое решение. Наследуется ради `build` (проекция, держимая картина,
    движители, карта высот) — переопределяется ровно `_decide`."""

    def _decide(self, imp0, unk, nav, fog_mem, v_design):
        state, road = self.state, self.road
        body_hw, speed_frac = self._body_hw, self._sf
        zz_u = (np.arange(NZ, dtype=float) + 0.5) * _CZ
        xx_h = (np.arange(NX, dtype=float) + 0.5) * _CX - X_MAX
        yy, xx2 = np.mgrid[0:NZ, 0:NX]
        zz_cell = (yy + 0.5) * _CZ
        xx_cell = (xx2 + 0.5) * _CX - X_MAX

        # ── СЦЕПЛЕНИЕ на клетку. Отсчёт от поверхности ПОДО МНОЙ: своя = 1, чужая = MU_LOW, а
        # промежуточное — промежуточно (карта высот приходит из `build` и уже относительна).
        # ⊙ Сцепление берётся с ПОВЕРХНОСТИ, не с карты высот целиком: в той лежит ещё норма
        # (осевая), а краска не скользкая. См. `_surface_h` в `build`.
        h_rel = getattr(self, "_surface_h", None)
        if h_rel is None:
            mu = np.ones((NZ, NX))
        else:
            hb = float(np.median(np.asarray(h_rel)[:2, NX // 2 - 4:NX // 2 + 4]))
            d = np.clip(np.asarray(h_rel, dtype=float) - hb, 0.0, 1.0)
            mu = 1.0 - (1.0 - MU_LOW) * d
        seen = state != 0
        occ = state == 2

        # ── ВИДИМАЯ ДАЛЬ по своему коридору: докуда я ЗНАЮ, что опора есть. Это и есть предел
        # скорости по Ли — не цена незнания, а запрет ехать быстрее, чем можешь остановиться.
        corridor = np.abs(xx_h) < body_hw * 2.0
        col_ok = seen[:, corridor] & ~occ[:, corridor]
        # ⚠⚠ ПОД СОБСТВЕННЫМ НОСОМ КАМЕРА НЕ ВИДИТ НИКОГДА, и это не новость о мире. Ближние строки
        # неизвестны не потому, что там опасность, а потому, что я УЖЕ ТАМ — это свойство моего
        # положения относительно глаза, а не свойство дороги. Считать от них тормозной путь значит
        # решить, что дальше бампера ехать нельзя: мерено, `v_open` пришпиливался к 0.348 (квартили
        # 0.348/0.350 — почти константа), скорость 0.249. ⇒ даль считается от первой строки, где
        # опора ЕСТЬ, и до первой, где она пропала ПОСЛЕ неё.
        if col_ok.size and col_ok.shape[1]:
            ok_row = col_ok.mean(axis=1) > 0.5
            good = np.where(ok_row)[0]
            if good.size:
                bad = np.where(~ok_row[good[0]:])[0]
                d_vis = (float(zz_u[good[0] + bad[0]]) if bad.size else float(Z_MAX)) - float(zz_u[good[0]])
                d_vis = max(d_vis, float(_CZ))
            else:
                d_vis = float(_CZ)                    # опоры не видно вовсе — только шагом
        else:
            d_vis = float(Z_MAX)
        mu_here = float(np.median(mu[:2, NX // 2 - 4:NX // 2 + 4]))
        v_sight = float(np.sqrt(max(2.0 * mu_here * A_BRAKE * max(d_vis, 1e-3), 1e-6)))

        # ── ЦЕЛЬ: та же граница наблюдаемого, что и у родителя — это ВОСПРИЯТИЕ, а не вес.
        zmin = NZ // 5
        goal = np.zeros((NZ, NX), bool)
        goal[-3:, :] = road[-3:, :]
        goal[zmin:, 0:2] |= road[zmin:, 0:2]
        goal[zmin:, -2:] |= road[zmin:, -2:]
        if not goal.any():
            goal[-3:, :] = state[-3:, :] != 2
        if not goal.any():
            goal[-3:, :] = True
        cz, cx = 1, NX // 2
        self._goal_phi = None

        # ── СРЕДА = 1/ДОСТИЖИМАЯ СКОРОСТЬ. Медленность есть обратная скорость, и это не метафора:
        # время прохода клетки равно её размеру, делённому на то, с какой скоростью её ФИЗИЧЕСКИ
        # можно пройти. Никаких слагаемых и никаких весов.
        # ⚠⚠ ДОСТИЖИМАЯ СКОРОСТЬ — СВОЙСТВО КЛЕТКИ, А НЕ МОЕГО НЫНЕШНЕГО ТЕМПА. Первая редакция
        # брала `μ·speed_frac·v_design` и получала НЕПОДВИЖНУЮ ТОЧКУ: медленно сейчас ⇒ медленно
        # можно ⇒ ещё медленнее (мерено: v_open 0.026, скорость 0.004 — машина встала намертво).
        # ⊙ Различие физическое: КОНУС достижимости и правда зависит от текущей скорости — это факт
        # о теле сию секунду; а сколько держит ПОВЕРХНОСТЬ — факт о поверхности. Смешивать нельзя.
        v_now = max(1e-2, float(speed_frac)) * v_design       # чем иду СЕЙЧАС — только для конуса
        v_des = float(v_design)                               # проектный предел тела и мира
        v_cell = np.minimum(mu * v_des, v_sight)
        v_cell = np.maximum(v_cell, 1e-3)
        # непроходимое — МАСКА, а не большое число
        blocked = occ.copy()
        if self._halo is not None:
            blocked |= (self._halo > 0.5)          # тело не точка: его половина ширины занята тоже
        # ДВИЖИТЕЛИ занимают место там, где ОНИ будут, когда я туда приеду — геометрия, не цена
        for (z0, x0, rad_h, vz, vx) in self.movers:
            t_arr = max(float(z0) / max(v_des, 1e-3), 0.0)
            zg, xg = z0 + vz * t_arr, x0 + vx * t_arr
            zb = int(np.clip(zg / _CZ, 0, NZ - 1)); xb = int(np.clip((xg + X_MAX) / _CX, 0, NX - 1))
            r = max(1, int(round(rad_h / _CX)))
            blocked[max(0, zb - 1):zb + 2, max(0, xb - r):xb + r + 1] = True
        # ── КОНУС ДОСТИЖИМОСТИ от МЕСТНОГО сцепления: боковая власть падает вместе с ним, значит с
        # травы нет выхода на скорости. Прежде конус входил в среду ценой 300 — теперь он маска,
        # потому что недостижимое не «дорого», его просто НЕТ.
        arc = np.where(zz_cell < R_MIN,
                       R_MIN - np.sqrt(np.maximum(R_MIN ** 2 - zz_cell ** 2, 0.0)), X_MAX)
        reach = np.minimum(mu * A_LAT * zz_cell / max(v_now, 1e-3), arc)
        blocked |= np.abs(xx_cell) > (reach + body_hw)

        slow = 1.0 / v_cell
        slow = np.where(blocked, BIG / (4.0 * max(NZ, NX)), slow)
        cv, chh = _CZ * slow, _CX * slow
        phi = solve_field(cv, chh, goal)
        self.phi = phi
        tau = float(phi[cz, cx])
        self.tau_car = tau

        # ── ТЕМП ВЫЧИСЛЯЕТСЯ, А НЕ ИЩЕТСЯ БИСЕКЦИЕЙ. Самая быстрая скорость, при которой ВЕСЬ план
        # физически исполним, есть минимум достижимой скорости вдоль него. Ни бара 0.55, ни пробных
        # 1.3/0.15 — их заменяет то, что план либо исполним, либо нет.
        # ⚠⚠ ТЕМП СЕЙЧАС ЗАДАЁТ БЛИЖНЕЕ, А НЕ ХУДШЕЕ ВО ВСЁМ ПЛАНЕ. Минимум по всей траектории —
        # это «скорость, которую я обязан держать везде», а тормозят ТАМ, ГДЕ ПЛОХО: клетка в сорока
        # высотах впереди не обязана замедлять меня сейчас, до неё ещё можно сбросить. Обязателен
        # только УЧАСТОК, который я уже не успею отменить, — тормозной путь. Мерено, во что обходится
        # смешение: план задевал траву, и `v_open` прибивался к самому `MU_LOW` (0.524 при квартилях
        # 0.511/0.525 — почти константа), педаль отдавала 0.05 и машина ползла.
        tr = self.trajectory(max_steps=48)
        if tr:
            v_cur = max(float(speed_frac) * v_design, 1e-3)
            d_commit = max(v_cur * v_cur / (2.0 * mu_here * A_BRAKE), float(_CZ))
            zs, xs, keep = [], [], []
            for p in tr:
                z = int(np.clip(p[0], 0, NZ - 1)); x = int(np.clip(p[1], 0, NX - 1))
                if (z + 0.5) * _CZ - (cz + 0.5) * _CZ > d_commit:
                    break
                zs.append(z); xs.append(x); keep.append(p)
            if not zs:
                zs, xs = [cz], [cx]
            v_plan = float(np.min(v_cell[np.array(zs), np.array(xs)]))
            # ⊙⊙⊙⊙ ПРЕДЕЛ ПО КРИВИЗНЕ — ТО, ЧЕМ ТОРМОЗИТ ВОДИТЕЛЬ. Без него на чистой дороге темп не
            # ограничен ничем: сцепление под колесом полное, зрение далеко, маски ничего не удорожают
            # — и машина разгоняется втрое выше проектного и вылетает на первом повороте (мерено:
            # скорость 18.3 против 5.53, |car_x| 32). ⊙ Константы не нужно: КРУГ ТРЕНИЯ — одно и то
            # же сцепление держит и торможение, и поворот, поэтому `μ·A_BRAKE` работает в обе
            # стороны. Радиус берётся у СОБСТВЕННОГО плана: на дуге `x ≈ z²/2R`, значит `R ≈ z²/2|x|`.
            if len(zs) >= 3:
                dz = (zs[-1] - cz) * _CZ
                dx = abs((xs[-1] - cx) * _CX)
                if dz > 1e-3 and dx > 1e-3:
                    r_path = dz * dz / (2.0 * dx)
                    v_corner = float(np.sqrt(max(mu_here * A_BRAKE * r_path, 1e-6)))
                    v_plan = min(v_plan, v_corner)
        else:
            v_plan = float(v_cell[cz, cx])
        # ⊙ КАКОЕ ОГРАНИЧЕНИЕ СВЯЗЫВАЕТ — величина, а не догадка. Три предела спорят за темп
        # (сцепление · зрение · достижимость), и без этого поля прибор не может сказать, какой
        # именно прижал: три захода подряд я чинил не тот.
        self._limits = {"d_vis": float(d_vis), "v_sight": float(v_sight),
                        "mu_here": float(mu_here), "v_cell_here": float(v_cell[cz, cx]),
                        "v_plan": float(v_plan), "v_design": float(v_design),
                        "blocked_share": float(blocked.mean())}
        reachable = tau < BIG / 2
        self.v_open = float(np.clip(v_plan / max(v_design, 1e-9), 0.0, 1.3)) if reachable else 0.0
        sf = max(1e-2, float(speed_frac))
        self.shed = float(np.clip(1.0 - self.v_open / sf, 0.0, 1.0)) if reachable else 1.0
        self.tau_free = Z_MAX / max(v_des, 1e-2)
        self.flow = float(np.clip(self.tau_free / max(tau, 1e-9), 0.0, 1.0)) if reachable else 0.0
        self.pressure = float(np.clip(1.0 - self.flow, 0.0, 1.0))

        # ── ПОЧЕМУ ЗАКРЫТО: масса в своём коридоре прямо передо мной. Порога по темпу больше нет —
        # закрыто значит НЕДОСТИЖИМО, а это уже сказано маской.
        near = zz_u < 9.0
        occ_ahead = occ & near[:, None] & corridor[None, :]
        self.block = "geometry" if (not reachable and bool(occ_ahead.any())) else "none"
        _rows = np.where((occ & corridor[None, :]).any(axis=1))[0]
        self.block_z = (float((_rows.min() + 0.5) * _CZ) if _rows.size else None)

        # ── РЕШЕНИЯ по соседним рядам — та же читалка, что у родителя: φ есть поверхность значения
        # над каждым положением, и «если перестроюсь» читается из неё же.
        self._v_u = v_des
        self.lane_reads = []
        best_off, best_val = 0.0, None
        tau_here = tau if reachable else None
        for off in (-1.0, -0.5, 0.0, 0.5, 1.0):
            mc = abs(off) / max(mu_here * A_LAT, 1e-3)       # перестроение по СВОЕМУ сцеплению
            zbk = int(np.clip(cz + (v_des * mc) / _CZ, 0, NZ - 1))
            cxk = int(np.clip(cx + round(off / _CX), 0, NX - 1))
            tk = float(phi[zbk, cxk])
            tk = tk if tk < BIG / 2 else None
            self.lane_reads.append((off, tk, mc))
            if tk is not None and (best_val is None or tk + mc < best_val):
                best_off, best_val = off, tk + mc
        self.side = float(np.clip(best_off, -1.0, 1.0))
        self.lane_gain = (float(np.clip((tau_here - best_val) / max(self.tau_free, 1e-9), 0.0, 1.0))
                          if (tau_here is not None and best_val is not None) else
                          (0.5 if best_val is not None else 0.0))

        fresh = self.trajectory(max_steps=96)
        blended = False
        if self.intent is not None and len(self.intent) > 3 and len(fresh) > 3:
            ds_c, yaw = getattr(self, "_warp", (0.0, 0.0))
            old = np.asarray(self.intent, dtype=float)
            old[:, 0] -= ds_c
            old[:, 1] -= yaw * (old[:, 0] + 0.5) * (_CZ / _CX)
            old = old[old[:, 0] >= 0.5]
            if len(old) > 3:
                ti = np.linspace(0.0, 1.0, 48)

                def _rs(p):
                    t = np.linspace(0.0, 1.0, len(p))
                    return np.stack([np.interp(ti, t, p[:, 0]), np.interp(ti, t, p[:, 1])], 1)

                mix = 0.65 * _rs(old) + 0.35 * _rs(np.asarray(fresh, dtype=float))
                self.intent = [(float(z), float(x)) for z, x in mix]
                blended = True
        if not blended:
            self.intent = [(float(z), float(x)) for z, x in fresh]
        return self
