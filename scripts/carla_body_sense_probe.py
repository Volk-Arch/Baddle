"""carla_body_sense_probe — СУДЬЯ ЗНАКОВ ТЕЛЕСНЫХ КАНАЛОВ CARLA. Спрашивает МАНЁВРОМ, а не чтением.

⊗⊗⊗⊗ ЗАЧЕМ. 08-25 у CARLA впервые проведены до субстрата три величины тела — тангаж (с 09-28 — канал: гироскоп IMU,
`carla_host`: `S_PITCH` = свой тангаж, рад/с, носом вверх — плюс; до 09-28 — поза кузова `seat_pitch`) и прожитая перегрузка
(`wt.g_lat`/`g_lon` из IMU). Все три взяты ПО ПОСТРОЕНИЮ: в UE тангаж положителен носом вверх, оси кузова x вперёд · y вправо. Читанием кода это
не проверяется НИ В КАКУЮ сторону: знак спрашивается ТОЛЬКО манёвром — на прямой все редакции согласны.

⊙⊙ И У КАЖДОГО ВОПРОСА ЗДЕСЬ ЕСТЬ ВНЕШНЯЯ ОПОРА, а не мнение соседнего органа:

    тангаж      канал против ХОДА ПОЗЫ: свой тангаж — гироскоп (`−gyroscope.y`, носом вверх — плюс; в
                левой системе UE `ω × r` у оси y несёт нос вниз) против изменения тангажа позы мира; под
                тормозом нос ныряет ⇒ канал уходит в минус. Поза мира (`get_transform().rotation`) —
                оракул, годный СУДЬЁЙ, но не входом органа (⊗ до 09-28 органу шла сама поза)
    g_lat       против КИНЕМАТИКИ мира: `yaw_rate·v`, где `yaw_rate` берётся из
                `get_angular_velocity().z`, а не из разности курсов
    g_lon       против той же кинематики: `Δv/dt` по скорости мира
    рыскание    гироскоп (`gz`) против угловой скорости мира

⚠⚠ СОГЛАСИЕ ЗДЕСЬ НЕ ЕСТЬ ТОЧНОСТЬ. Отолит меряет УДЕЛЬНУЮ СИЛУ (с гравитацией), кинематика —
ускорение; на уклоне и под тангажом они РАСХОДЯТСЯ ПО СУЩЕСТВУ, и это не дефект (08-24: отвес
corr −0.999 с продольным ускорением — гравито-инерциальная неоднозначность в полный рост).
⇒ Проба судит ЗНАК И ПОРЯДОК, а не совпадение: `corr` по модулю близкая к +1 значит «ось та и знак
тот», близкая к −1 — «ось та, знак ПЕРЕВЁРНУТ», близкая к нулю — «взята не та ось».

⚠ Runs on .venv-carla10 (py3.12 wheel ABI), CARLA должна быть уже поднята:
    .venv-carla10/Scripts/python.exe scripts/carla_body_sense_probe.py [seconds]
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FPS = 20.0
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0


def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size < 8 or a.std() < 1e-9 or b.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _verdict(c: float, what: str) -> str:
    if not np.isfinite(c):
        return f"⊘ {what}: манёвра не хватило — величина не шевелилась"
    if c > 0.7:
        return f"✅ {what}: знак ВЕРЕН (corr {c:+.3f})"
    if c < -0.7:
        return f"⊗⊗⊗⊗ {what}: знак ПЕРЕВЁРНУТ (corr {c:+.3f}) — править ЗДЕСЬ, а не у потребителя"
    return f"⚠ {what}: ось под вопросом (corr {c:+.3f}) — не та компонента либо смешаны оси"


def main() -> int:
    import carla

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(60.0)
    world = client.get_world()
    original = world.get_settings()
    actors = []
    try:
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / FPS
        world.apply_settings(s)
        bp = world.get_blueprint_library()
        sp = world.get_map().get_spawn_points()[0]
        # ⊗⊗⊗⊗ КУЗОВ ОБЯЗАН БЫТЬ ТОТ ЖЕ, ЧТО У ЗАХВАТА. Первая редакция брала
        # `filter("vehicle.*")[0]` — первую попавшуюся, — и намерила высоту глаза на 187 мм
        # МЕНЬШЕ, чем захват на том же монтаже. Расхождение было не ошибкой ни одного из двух:
        # смещение корня есть свойство КУЗОВА (колёса ниже корня на свою величину), и оба
        # прибора были правы каждый про свою машину. ⇒ и это же довод против константы:
        # `EYE_H_M` не может быть верна для двух разных кузовов, её обязан МЕРИТЬ захват.
        vbp = (bp.filter("vehicle.dodge.charger") or bp.filter("vehicle.*"))[0]
        ego = world.spawn_actor(vbp, sp)
        actors.append(ego)

        imu_latest = {"ax": 0.0, "ay": 0.0, "az": 9.81, "gy": 0.0, "gz": 0.0}
        imu = world.spawn_actor(bp.find("sensor.other.imu"), carla.Transform(), attach_to=ego)
        actors.append(imu)
        imu.listen(lambda m: imu_latest.update(
            ax=float(m.accelerometer.x), ay=float(m.accelerometer.y),
            az=float(m.accelerometer.z), gy=float(m.gyroscope.y), gz=float(m.gyroscope.z)))

        # ⊙ МАНЁВР ПРЕДПИСАН, А НЕ СЛУЧАЕН: на прямой все редакции знака согласны, поэтому здесь
        # НАРОЧНО есть разгон, торможение и повороты в ОБЕ стороны. Иначе проба «согласится» ни с чем.
        n = int(SECONDS * FPS)
        plan = []
        for i in range(n):
            ph = (i / max(n, 1)) * 6.0
            if ph < 1.0:     plan.append((0.0, 0.7, 0.0))      # разгон прямо
            elif ph < 2.0:   plan.append((0.0, 0.0, 0.8))      # ТОРМОЖЕНИЕ — нос ныряет
            elif ph < 3.0:   plan.append((0.0, 0.7, 0.0))      # снова разгон
            elif ph < 4.0:   plan.append((+0.5, 0.4, 0.0))     # ПРАВЫЙ поворот
            elif ph < 5.0:   plan.append((-0.5, 0.4, 0.0))     # ЛЕВЫЙ поворот
            else:            plan.append((0.0, 0.0, 0.6))      # остановка

        rec = {k: [] for k in ("pitch", "gy", "dpitch", "ay", "ax", "gz", "w_world", "v",
                               "kin_lat", "kin_lon", "brake", "steer")}
        v_prev = pitch_prev = None
        for i in range(n):
            st, th, br = plan[i]
            ego.apply_control(carla.VehicleControl(throttle=th, steer=st, brake=br))
            world.tick()
            t = ego.get_transform()
            v = ego.get_velocity()
            wv = ego.get_angular_velocity()                      # град/с, ось z = рыскание
            v_ms = math.sqrt(v.x ** 2 + v.y ** 2)
            yaw_rate = math.radians(float(wv.z))
            if v_prev is None:
                v_prev, pitch_prev = v_ms, float(t.rotation.pitch)
                continue
            rec["pitch"].append(float(t.rotation.pitch))
            rec["gy"].append(float(imu_latest["gy"]))                  # канал тангажа, как его берёт хост (`S_PITCH` = −gy)
            rec["dpitch"].append(math.radians(float(t.rotation.pitch) - pitch_prev) * FPS)   # ход позы мира, рад/с — судья
            pitch_prev = float(t.rotation.pitch)
            rec["ay"].append(float(imu_latest["ay"]))
            rec["ax"].append(float(imu_latest["ax"]))
            # ⚠ ЕДИНИЦУ НЕ УГАДЫВАТЬ. Здесь на минуту стоял порог «если больше 6.5, значит
            # градусы» — то есть та же ложь константой, только в приборе. Величина берётся КАК
            # ЕСТЬ; корреляция к единице безразлична (она про знак и ось), а единицу показывает
            # ОТНОШЕНИЕ размахов: ≈1 — рад/с, ≈57.3 — градусы.
            rec["gz"].append(float(imu_latest["gz"]))
            rec["w_world"].append(yaw_rate)                      # истина мира, рад/с
            rec["v"].append(v_ms)
            rec["kin_lat"].append(yaw_rate * v_ms)               # кинематика мира
            rec["kin_lon"].append((v_ms - v_prev) * FPS)
            rec["brake"].append(br)
            rec["steer"].append(st)
            v_prev = v_ms

        r = {k: np.asarray(v, float) for k, v in rec.items()}
        print(f"\nКАДРОВ {len(r['pitch'])}\n")

        print("① ТАНГАЖ КАНАЛОМ — ГИРОСКОП ПРОТИВ ХОДА ПОЗЫ  (пре-регистрация: свой тангаж `−gy`, носом вверх — плюс,")
        print("   идёт с ходом тангажа позы мира; под тормозом нос ныряет ⇒ накопленный канал ниже, чем накатом)")
        q = -r["gy"]
        ok = np.abs(q) < 5.0                                        # рывок посадки на полосу — не тангаж кузова
        # судится на ПРЯМЫХ фазах: канал меряет поворот вокруг оси кузова, а поза — угол Эйлера; на повороте кузов накренён,
        #   и рыскание входит в канал тангажа (θ̇ = q·cos φ − r·sin φ) — это физика кузова, не ошибка оси (мерено 09-28:
        #   прямые 0.883, повороты 0.524, весь манёвр 0.747)
        line = ok & (np.abs(r["steer"]) < 0.1)
        c_q = _corr(q[line], r["dpitch"][line])
        _sq = q[line].std() / max(r["dpitch"][line].std(), 1e-9)
        print(f"   −gy против хода тангажа позы на прямых   corr {c_q:+.3f}   отношение размахов {_sq:.3f}"
              f"  ⇒ {'рад/с' if _sq < 5 else 'ГРАДУСЫ/с' if _sq > 20 else 'единица неясна'}"
              f"   (весь манёвр {_corr(q[ok], r['dpitch'][ok]):+.3f})")
        print("   " + _verdict(c_q, "тангаж каналом (носом вверх — плюс)"))
        brk = r["brake"] > 0.5
        fre = (r["brake"] < 0.1) & (np.abs(r["steer"]) < 0.1)
        if brk.sum() >= 4 and fre.sum() >= 4:
            ang = np.cumsum(np.where(ok, q, 0.0)) / FPS              # накопленный канал, рад (носом вверх — плюс)
            d = ang[brk].mean() - ang[fre].mean()
            print(f"   тангаж позы под тормозом {r['pitch'][brk].mean():+7.4f}°   накатом {r['pitch'][fre].mean():+7.4f}°")
            print(f"   ⇒ канал под тормозом против наката {math.degrees(d):+.3f}°"
                  f"   (поза {r['pitch'][brk].mean() - r['pitch'][fre].mean():+.3f}°)")
            print("   " + ("✅ нос НИЖЕ под тормозом и по каналу — знак канала верен" if d < 0 else
                           "⊗⊗⊗⊗ канал говорит «нос выше» под тормозом — знак ПЕРЕВЁРНУТ в `carla_host` (`wt.pitch_rate`)"))
        else:
            print("   ⊘ фаз торможения/наката не набралось")

        print("\n② ОТОЛИТ ПРОТИВ КИНЕМАТИКИ МИРА  (внешняя опора, не сосед)")
        # ⊗⊗⊗⊗ ВЫБРОС УБИВАЕТ КОРРЕЛЯЦИЮ, И ЭТО СВОЙСТВО ПРИБОРА, А НЕ ОТВЕТ ПРО ОСЬ. Первый прогон
        # 08-25 дал corr +0.008 при размахе `ay` [−9860, +4.97] м/с² — тысяча g на спавне/касании, —
        # и по нему читалось бы «ось не та», тогда как ④ на ТЕХ ЖЕ данных показал живую боковую ось
        # с противоположными знаками. ⇒ судим по УСЕЧЁННОМУ телу выборки, а выброшенное ПЕЧАТАЕМ:
        # молча отброшенный хвост есть та же ложь, что молча подставленное умолчание.
        keep = (np.abs(r["ay"]) < 50.0) & (np.abs(r["ax"]) < 50.0)
        drop = int((~keep).sum())
        c_lat = _corr(r["ay"][keep], r["kin_lat"][keep])
        c_lon = _corr(r["ax"][keep], r["kin_lon"][keep])
        print(f"   отброшено кадров с |a| > 50 м/с²: {drop} из {keep.size}"
              f"   (сырой размах ay [{r['ay'].min():+.1f}, {r['ay'].max():+.1f}])")
        print(f"   g_lat = ay      против yaw_rate·v   corr {c_lat:+.3f}")
        print(f"   g_lon = ax      против Δv/dt        corr {c_lon:+.3f}")
        print("   " + _verdict(c_lat, "боковая ось"))
        print("   " + _verdict(c_lon, "продольная ось"))
        print(f"   ⊙ размах в теле: ay [{r['ay'][keep].min():+.2f}, {r['ay'][keep].max():+.2f}] м/с² · "
              f"кинематика [{r['kin_lat'][keep].min():+.2f}, {r['kin_lat'][keep].max():+.2f}]")
        print("   ⚠ РАСХОЖДЕНИЕ ВЕЛИЧИН ЗДЕСЬ ЗАКОННО: отолит несёт гравитацию, кинематика нет.")
        c_gz = _corr(r["gz"][keep], r["w_world"][keep])
        _sd = r["gz"][keep].std() / max(r["w_world"][keep].std(), 1e-9)
        print(f"   gz (гироскоп) против угловой скорости мира   corr {c_gz:+.3f}"
              f"   отношение размахов {_sd:.3f}"
              f"  ⇒ {'рад/с' if _sd < 5 else 'ГРАДУСЫ/с' if _sd > 20 else 'единица неясна'}")
        print("   " + _verdict(c_gz, "рыскание гироскопом"))

        print("\n④ ПОВОРОТ РАЗЛИЧАЕТСЯ ЗНАКОМ  (иначе ось взята не та)")
        rt, lf = r["steer"] > 0.1, r["steer"] < -0.1
        if rt.sum() >= 4 and lf.sum() >= 4:
            print(f"   ay  вправо {r['ay'][rt].mean():+7.3f}   влево {r['ay'][lf].mean():+7.3f}")
            print("   " + ("✅ знаки противоположны — ось боковая и живая"
                           if r["ay"][rt].mean() * r["ay"][lf].mean() < 0 else
                           "⊗ знаки НЕ противоположны — взята не боковая ось"))
        else:
            print("   ⊘ поворотов не набралось")
        return 0
    finally:
        for a in actors:
            try:
                a.destroy()
            except Exception:
                pass
        world.apply_settings(original)


if __name__ == "__main__":
    raise SystemExit(main())
