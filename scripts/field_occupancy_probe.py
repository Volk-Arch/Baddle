"""field_occupancy_probe — спрашивает ли узнавание, СВОБОДНО ЛИ ПОЛЕ, или считается всегда.

Рамка Игоря (07-26), три состояния одного поля:
  · «смотрю в книгу, вижу фигу» — поле держит МЫСЛЬ, буквы приходят и не выигрывают;
  · сосредоточенное наблюдение — поле держит ВОСПРИЯТИЕ, внутренний монолог не стартует;
  · «идёшь, смотришь на предметы, они не резонируют, медленно перетекают» — не держит НИКТО,
    и драйв низкий: ничего не оседает, поле дрейфует.

Все три — одно неравенство «драйв входа против удержания поля», и ни одного из них у субстрата сейчас
быть не может: узнавание здесь не состояние поля, а сторонний расчёт. `see_place` и `see_object`
зовутся на каждом толстом тике безусловно, семь узнавателей оседают каждый в своём пространстве, и ни
один не спрашивает, занято ли общее поле. Единственная кросс-модальная уступка — деление числа фиксаций
пополам при фокусе «по кругу»/«прошлое», и она про ФОВЕА, а не про оседание.

Проба меряет это как ОТНОШЕНИЕ, не выводя из чтения кода: на каждом кадре читается сцепленность поля и
считается, что осело (узнано предметов · заведено личностей · легло эпизодов). Если гейт существует, при
высоком удержании оседать должно МЕНЬШЕ. Мерено: сильнейшая связь 0.105 — ГЕЙТА НЕТ.

⚠⚠ ТРИ ШВА, НА КОТОРЫХ ЭТА ПРОБА ЛОВИЛА САМА СЕБЯ — прежде чем мерить поле, проверь их:
 1. Курамото по ТЕЛУ (`loop.state.body`) сцеплен всегда: 1.000 во всех квартилях, «держит» и «свободно»
    становятся одним и тем же. Это не поле восприятия.
 2. Реле и шаг кортикального резонатора живут в `Runtime.tick()`, а НЕ в сенсорном тракте. Проба,
    которая зовёт только `feed_video_frame`, меряет субстрат с остановленным сердцем — когерентность
    выходит константой 0.115.
 3. И главный: кортикальный резонатор — вообще НЕ ТО поле (Игорь, 07-26: «а ты на каком поле
    экспериментируешь? не belief?»). Он — сенсорная кора со STDP; оседание в аттрактор, которое здесь
    обсуждается, живёт в `belief_core` (`_hold` / `held_keys` — что держится в рабочем окне).

⊗ ДВЕ ПОПЫТКИ ГЕЙТА, ПОСТРОЕННЫЕ И ОТКАЧЕННЫЕ (не повторять в этой форме):
 · «драйв ≥ удержание» напрямую — величины НЕСОИЗМЕРИМЫ (точность ~0.10, когерентность ~0.22), гейт
   закрывался 19 раз из 30 в ОБЫЧНОЙ езде, то есть был диммером восприятия, а не входом в другие
   состояния;
 · «каждая величина против собственного недавнего распределения» — состояния перестают ловиться вовсе
   (0 закрытий из 30 при наведённом удержании): ПРИНЦИП ОКНА, состояние длиннее памяти регулятора
   растворяется в его же базовой линии. «Смотрю в книгу» длится минуты — опора обязана быть НЕ
   адаптирующейся к самому состоянию.

⇒ Что осталось для следующей попытки: удержание брать с `belief_core`, а опору — с горизонта, заведомо
длиннее самого состояния (или с величины, которая с ним не плывёт).

Needs media/carla_full. Run:
  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/field_occupancy_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.carla_host import nearness  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_full")
N = int(os.environ.get("OCC_N", 250))


def _eps(rt):
    try:
        return sum(1 for s in rt.substrate.phase_memory._snapshots
                   if (s.context or {}).get("source") == "episode")
    except Exception:
        return 0


def main():
    fp, dp = (os.path.join(DATA, n) for n in ("frames.npy", "depths.npy"))
    if not all(os.path.exists(f) for f in (fp, dp)):
        print(f"  [SKIP] нужен заезд с глубиной в {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dp, mmap_mode="r")
    n = min(N, len(frames))

    rt = Runtime(auto_load=False)
    rows = []
    prev_eps, prev_ids = 0, 0
    for i in range(n):
        rt.feed_video_frame(np.asarray(frames[i], dtype=float))
        rt.tick()                                  # ⚠ БЕЗ ЭТОГО поле стоит: реле и шаг кортикального
        #                                            резонатора живут в tick(), а не в сенсорном тракте.
        #                                            Первые два прогона мерили субстрат с остановленным
        #                                            сердцем — обе «сцепленности» выходили константой.
        # ⚠ Не Курамото по ТЕЛУ: телесные осцилляторы сцеплены всегда (мерено — 1.000 во всех
        # квартилях, и «держит» с «свободно» становились одним и тем же). Поле восприятия — это
        # кортикальный резонатор, и держит его та когерентность, что считается по ЖИВЫМ единицам.
        cr = rt.substrate.cortical_resonator
        r = float(cr.active_coherence())
        ids = len(getattr(rt, "_thing_views", None)._durable_chunks) if getattr(rt, "_thing_views", None) else 0
        eps = _eps(rt)
        seen = len(getattr(rt, "_object_last_seen", None) or [])    # узнано предметов на этом кадре
        rows.append((r, seen, ids - prev_ids, eps - prev_eps))
        prev_ids, prev_eps = ids, eps

    R = np.array([x[0] for x in rows])
    seen = np.array([x[1] for x in rows], dtype=float)
    born = np.array([x[2] for x in rows], dtype=float)
    laid = np.array([x[3] for x in rows], dtype=float)
    print(f"{os.path.basename(DATA)} — {n} кадров")
    print(f"   сцепленность коры (по живым единицам): медиана {np.median(R):.3f} "
          f"[{np.percentile(R, 25):.3f}…{np.percentile(R, 75):.3f}]")
    print(f"   узнано предметов/кадр {seen.mean():.2f} · новых личностей {born.sum():.0f} · "
          f"эпизодов {laid.sum():.0f}\n")

    hi = R >= np.percentile(R, 75)          # поле ДЕРЖИТ (что бы его ни держало)
    lo = R <= np.percentile(R, 25)          # поле свободно / дрейфует
    print("=== оседает ли МЕНЬШЕ, когда поле держит? ===")
    print(f"   {'':22} {'поле держит':>13} {'поле свободно':>15}")
    for name, v in (("узнано предметов", seen), ("заведено личностей", born), ("легло эпизодов", laid)):
        print(f"   {name:22} {v[hi].mean():>13.3f} {v[lo].mean():>15.3f}")

    def corr(v):
        if v.std() < 1e-9 or R.std() < 1e-9:
            return 0.0
        return float(np.corrcoef(R, v)[0, 1])
    cs = {"узнано": corr(seen), "личности": corr(born), "эпизоды": corr(laid)}
    print("\n   связь со сцепленностью (корреляция): " +
          " · ".join(f"{k} {v:+.3f}" for k, v in cs.items()))

    print("\n=== 1bis · ЧЕМ ЖИВЁТ УДЕРЖАНИЕ МЫСЛИ в живом тике (риск от 07-26) ===")
    # Соперничество мысли (belief_core §8) блокирует оседание тем сильнее, чем крепче `_hold`. Если в
    # живой сессии он подолгу стоит у единицы, восприятие глохнет вместе с ним — гейты этого не ловят,
    # ловит только прогон. Здесь: распределение самого удержания и доля кадров, где НИКТО не выиграл поле.
    from core.belief_core import BeliefCore as _BC
    holds, unsettled = [], 0
    rt2 = Runtime(auto_load=False)
    for i in range(min(n, 150)):
        rt2.feed_video_frame(np.asarray(frames[i], dtype=float))
        rt2.tick()
        holds.append(float(getattr(_BC, "MIND_HOLD", 0.0) or 0.0))
        vc = getattr(rt2, "vision_concepts", None)
        if vc is not None and getattr(getattr(vc, "_bc", None), "_settled_won", True) is False:
            unsettled += 1
    h = np.array(holds)
    print(f"   удержание мысли: медиана {np.median(h):.3f} [{np.percentile(h,25):.3f}…{np.percentile(h,75):.3f}]"
          f" · максимум {h.max():.3f}")
    print(f"   доля кадров у ПОТОЛКА (>=0.9): {float((h >= 0.9).mean()):.0%}"
          f" · кадров, где поле никто не выиграл: {unsettled}/{len(holds)}")
    if h.max() <= 0.0:
        print("   ⊙ На чистой езде рабочее окно мысли ПУСТО — соперничать нечем, механизм инертен.")
        print("     Значит риск здесь не измерен, а ОТСУТСТВУЕТ по входным данным. Навожу состояние:")
        rt3 = Runtime(auto_load=False)
        rt3.tick()
        bc3 = rt3.substrate.belief_core
        bc3.plant_node("мысль", np.linspace(0.0, 6.0, bc3.n))     # что-то держится в уме…
        bc3._hold["мысль"] = 1.0                                   # …во всю силу, как свежесхваченное
        ids0 = len(getattr(rt3, "_thing_views", None)._durable_chunks) if getattr(rt3, "_thing_views", None) else 0
        quiet = 0
        for i in range(min(n, 40)):
            bc3._hold["мысль"] = 1.0                                # мысль держится всё это время
            rt3.feed_video_frame(np.asarray(frames[i], dtype=float))
            rt3.tick()
            vc3 = getattr(rt3, "vision_concepts", None)
            if vc3 is not None and getattr(getattr(vc3, "_bc", None), "_settled_won", True) is False:
                quiet += 1
        ids1 = len(getattr(rt3, "_thing_views", None)._durable_chunks) if getattr(rt3, "_thing_views", None) else 0
        print(f"     мысль держит 1.0 · 40 кадров → поле не выиграно {quiet} раз · "
              f"личностей заведено {ids1 - ids0}")
        print(f"     (для сравнения без мысли: {unsettled}/{len(holds)} и то, что напечатано выше)")

    print("\n=== 2 · ДОСТИЖИМЫ ли три состояния поля ===")
    # Условия наводятся руками ровно теми двумя величинами, которыми их наводит сам субстрат:
    # удержание — сгоняя кортикальный резонатор в когерентность выровненным каналом (так его гонит
    # `wave_replay`), драйв — опуская точность зрительного канала (так её опускает подавление повтора
    # и низкое бодрствование). Ничего фиктивного: гейт читает те же поля, что и в живом тике.
    def _run(label, hold_it=False, quiet=False, k=30):
        rt2 = Runtime(auto_load=False)
        rt2.tick()                                    # реле должно ожить, иначе гейт открыт по правилу
        s0, s1 = rt2.CORTICAL_VISUAL_SLOTS
        gaze_moved, drives, holds = 0, [], []
        # считаем сам гейт, а не догадываемся по числам ДО кадра: удержание меняется внутри тика
        # ⊙ ГЕЙТ ПЕРЕЕХАЛ, А ВОПРОС ОСТАЛСЯ. Прежде «свободно ли поле» спрашивалось отдельной
        #   функцией рантайма; теперь на это отвечает САМО ОСЕДАНИЕ: узел обязан побить сильнейшего
        #   соперника — а им может быть и удерживаемая МЫСЛЬ, — и `_settled_won` сообщает, выиграл
        #   ли кто-нибудь вообще. «Увидено, но не воспринято» есть разница между «поле осело» и
        #   «поле не двинулось», и она теперь публикуется органом, а не гейтом поверх него.
        seen_gate = {"open": 0, "shut": 0}
        _bc = rt2.substrate.belief_core
        _orig_settle = _bc._settle

        def _counted(*a, **k):
            out = _orig_settle(*a, **k)
            seen_gate["open" if getattr(_bc, "_settled_won", True) else "shut"] += 1
            return out
        _bc._settle = _counted
        for j in range(k):
            if hold_it:                               # поле ДЕРЖИТ: согнать кору в один аттрактор
                cr2 = rt2.substrate.cortical_resonator
                for _ in range(12):
                    cr2.step(np.zeros(cr2.n_channels))
            if quiet:                                 # драйв ТИХИЙ: канал, которому кора не доверяет
                rt2._channel_precision[s0:s1] = 0.02
            g0 = getattr(getattr(rt2, "_video_stream", None), "_gaze", None)
            drives.append(float(np.asarray(rt2._channel_precision[s0:s1]).mean()))
            holds.append(float(rt2.substrate.cortical_resonator.active_coherence()))
            rt2.feed_video_frame(np.asarray(frames[j], dtype=float))
            g1 = getattr(getattr(rt2, "_video_stream", None), "_gaze", None)
            if g0 != g1:
                gaze_moved += 1
            if not (hold_it or quiet):
                rt2.tick()
        return (len(getattr(rt2, "_thing_views", None)._durable_chunks) if getattr(rt2, "_thing_views", None) else 0, _eps(rt2), gaze_moved,
                float(np.median(drives)), float(np.median(holds)), seen_gate)

    print(f"   {'состояние':>16} {'драйв':>7} {'удерж.':>7} {'личностей':>10} "
          f"{'эпизодов':>9} {'взгляд':>8} {'гейт закрыт':>12}")
    for label, kw in (("обычно", {}), ("поле ДЕРЖИТ", {"hold_it": True}), ("драйв ТИХИЙ", {"quiet": True})):
        ids, eps, gm, dr, hd, gate = _run(label, **kw)
        print(f"   {label:>16} {dr:>7.3f} {hd:>7.3f} {ids:>10} {eps:>9} {gm:>7}/30 "
              f"{gate['shut']:>8}/{gate['shut'] + gate['open']}")

    print("\n=== вердикт ===")
    strongest = max(abs(v) for v in cs.values())
    if strongest < 0.15:
        print(f"  ⊙ Связь оседания со сцепленностью {strongest:.3f} — в обычной езде гейт НЕ вмешивается,")
        print("    и это правильно: он не диммер восприятия, а то, что делает возможными ДРУГИЕ состояния.")
    print("  Читать таблицу 2: если при удержании и при тихом драйве личности с эпизодами перестают")
    print("  появляться, А ВЗГЛЯД ПРОДОЛЖАЕТ ЖИТЬ — состояния «вижу фигу» и «предметы перетекают»")
    print("  субстрату доступны. Если личности рождаются всё равно — гейт стоит не на том тракте.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
