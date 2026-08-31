"""drive_settle_probe — РУЛЬ КАК ОСЕДАНИЕ ПОЛЯ: несёт ли `W_sym ⊕ W_asym` бит о том, куда ехать.

⭐⭐⭐⭐⭐ РАМКА ИГОРЯ 08-31: **вождение похоже на `W_asym`.** `W_sym` отвечает «что это» — им живёт
этаж вещи. `W_asym` отвечает «что за чем», и вождение есть именно это. Половина уже стоит
(`plant_edge` · λ-член в `_settle` · `_predicted_next`), а из зрения не сажается НИ ОДНОГО ребра.

⊙ ФОРМА, КОТОРУЮ ПРОБА СПРАШИВАЕТ — та же, что у этажа вещи, только приписка другая:

    УЗЕЛ   = ВИД («что где вокруг меня», слот стоячего поля). Своя яма на каждый прожитый миг.
    ПРИПИСКА = АКТ, который в этом виде был сделан. Читаемая, как имя у вещи, — не хранится в фазах.
    РЕБРО  = вид_t → вид_{t+1}  (`W_asym`): «за этим видом последовал этот».
    РУЛЬ   = оседание из нынешнего вида → чьи ямы выиграли → взвешенное среднее их актов.
             При `λ > 0` поле вдобавок ТЯНЕТ к тому, что обычно следует, — и это ровно вклад `W_asym`.

⊗⊗ ПЕРВАЯ РЕДАКЦИЯ СВЯЗЫВАЛА УЗЕЛ КАК `bind(вид, акт)` И ДАЛА corr **−0.327**, то есть перевёрнутый
и НЕслучайный ответ. Дефект структурный, а не знаковый: узел есть `вид + акт`, зонд был ГОЛЫМ видом,
и перекрытие `cos(v − v_j − a_j)` тем МЕНЬШЕ, чем больше был акт ⇒ оседание систематически
предпочитало узлы с малым рулём. Дополнять половину пары надо не сдвинутым узором, а СВОБОДНЫМИ
осцилляторами (`_settle(amp=…)`), либо не связывать вовсе — здесь выбрано второе, как у вещи.
⊗⊗ И ВТОРОЙ ДЕФЕКТ БЫЛ В ЕДИНИЦАХ: руль ∈ [−1,1] сравнивался с курсом В РАДИАНАХ. Теперь руль
переводится в курс СОБСТВЕННЫМ УСИЛЕНИЕМ ТЕЛА, снятым на ПРОЖИТОЙ части (МНК `курс = g·руль`), —
величина мира, а не моя.

⚠ ЧТО ПРОБА НЕ МЕРИТ: на записи субстрат ДЕЙСТВОВАТЬ не может, значит учится он на актах
ЗАПИСАННОГО водителя. Меряется МЕХАНИЗМ («умеет ли поле связать вид с актом и вспомнить акт по
виду»), а не замкнутая петля. Петля судится ездой и только после проводки.
⚠ СОПЕРНИКИ ОБЯЗАНЫ МОЧЬ ВЫИГРАТЬ: нынешний Орнштейн-Уленбек · ВСЕГДА НОЛЬ (на записи, где три
четверти кадров прямая, это сильнейший из них) · записанный руль как ПОТОЛОК.
⚠ Обучение отделено от вопроса: первые две трети записи — прожитое, последняя треть — вопрос.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/drive_settle_probe.py
        DSP_N=480 — сколько кадров прожить
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np                                                        # noqa: E402

from adapters.eye import Eye                                              # noqa: E402
from adapters.inner_eye import InnerEye                                   # noqa: E402
from core.belief_core import BeliefCore                                   # noqa: E402
from utils.recording import Recording                                     # noqa: E402

N_FRAMES = int(os.environ.get("DSP_N", "480"))
N_UNITS = 256
SEEDS = tuple(int(x) for x in os.environ.get("DSP_SEEDS", "17,29,41").split(","))
HORIZON_S = 1.5     # ⊙ горизонт называет ПОТРЕБИТЕЛЬ (`drive_truth_probe`): ~5.6 м на этой записи


def main():
    rec, eye = Recording("carla_full"), Eye()
    n = min(N_FRAMES, rec.n - 8)
    cut = (n * 2) // 3
    fld = InnerEye(eye)

    views, acts, truth = [], [], []
    bc0 = BeliefCore(n_units=N_UNITS, seed=17)
    for i in range(n):
        kw = rec.feed_kwargs(i)
        s = eye.look(np.asarray(rec.frame(i)),
                     right=(np.asarray(kw["frame_right"]) if kw.get("frame_right") is not None
                            else None))
        fld.step(s)
        ph, _g = fld.slot()
        views.append(np.asarray(ph, dtype=float))       # ⊙ СЫРОЙ слот: проекция — дело СИДА поля
        acts.append(float((rec.command_at(i) or {"steer": 0.0})["steer"]))
        c = rec.course_at(i, HORIZON_S)
        truth.append(np.nan if c is None else float(c))
    views, acts, truth = np.asarray(views), np.asarray(acts), np.asarray(truth)
    del bc0

    # ⊙ УСИЛЕНИЕ ТЕЛА СНИМАЕТСЯ У МИРА, НА ПРОЖИТОЙ ЧАСТИ: сколько курса даёт единица руля.
    tr = truth[:cut]
    okt = np.isfinite(tr)
    gain = float((acts[:cut][okt] @ tr[okt]) / max(float(acts[:cut][okt] @ acts[:cut][okt]), 1e-12))

    t = truth[cut:n]
    ok = np.isfinite(t)
    yr = np.abs(np.asarray(rec.poses[cut:n, 12], dtype=float))
    turn = ok & (yr > np.percentile(yr[ok], 70))
    rng = np.random.default_rng(3)
    ou = np.zeros(n - cut)
    for k in range(1, n - cut):
        ou[k] = ou[k - 1] * 0.40 + rng.normal(0.0, 0.024)

    print("=" * 92)
    print(f"РУЛЬ КАК ОСЕДАНИЕ — прожито {cut}, спрошено {n - cut}, горизонт {HORIZON_S} с, "
          f"усиление тела {gain:.4f} рад на единицу руля")

    def judge(v):
        r = (float(np.corrcoef(v[ok], t[ok])[0, 1]) if np.std(v[ok]) > 1e-12 else float("nan"))
        e_t = float(np.median(np.abs(v[turn] - t[turn]))) if turn.sum() else float("nan")
        return r, e_t

    print(f"{'источник курса':<40}{'corr с истиной':>16}{'|ошибка| НА ПОВОРОТЕ':>22}")
    base = {}
    for tag, v in (("соперник: нынешний Орнштейн-Уленбек", ou * gain),
                   ("соперник: ВСЕГДА НОЛЬ", np.zeros(n - cut)),
                   # ⚠ ДВА СОПЕРНИКА, БЕЗ КОТОРЫХ ЧИСЛО ПОЛЯ НИЧЕГО НЕ ЗНАЧИТ. Виды соседних
                   # кадров похожи по построению, значит «ближайший прожитый вид» есть k-NN ПО
                   # ВРЕМЕНИ, а «последний прожитый акт» — чистая персистентность. Если поле не
                   # бьёт их, бит несёт время, а не вид, и не оседание, а сравнение.
                   ("соперник: ПОСЛЕДНИЙ прожитый акт", np.full(n - cut, acts[cut - 1]) * gain),
                   ("потолок: ЗАПИСАННЫЙ руль", acts[cut:n] * gain)):
        r, e = judge(v)
        base[tag] = (r, e)
        print(f"{tag:<40}{r:>16.3f}{np.degrees(e):>21.2f}°")

    # ── ПОЛЕ: своя яма на прожитый миг, ребро «что за чем», акт — приписка ───────
    # ⊙ СОПЕРНИК-ЗАМЕР: то же чтение, но БЕЗ ОСЕДАНИЯ — сравнение с прожитыми видами напрямую.
    #   `wave-operations` §1/§3: проекция и settle суть РАЗНЫЕ операции, и различить их обязан замер.
    _bc = BeliefCore(n_units=N_UNITS, seed=17)
    _V = np.asarray([_bc._project(v) for v in views])
    for i in range(cut):
        _bc.plant_node(f"d{i}", _V[i] % (2 * np.pi), weight=1.0)
    _nph = np.asarray([_bc._nodes[f"d{i}"] for i in range(cut)])
    _knn = []
    for i in range(cut, n):
        w = np.cos(_V[i] % (2 * np.pi) - _nph).mean(axis=1)
        w = np.clip(w - w.mean(), 0.0, None)
        _knn.append(float((w @ acts[:cut]) / w.sum()) if w.sum() > 1e-9 else 0.0)
    r, e = judge(np.asarray(_knn) * gain)
    base["соперник: БЛИЖАЙШИЙ вид, БЕЗ оседания"] = (r, e)
    print(f"{'соперник: БЛИЖАЙШИЙ вид, БЕЗ оседания':<40}{r:>16.3f}{np.degrees(e):>21.2f}°")

    def field(lam, seed, act_train):
        # ⊙⊙ СИД ПОЛЯ ЕСТЬ И СИД ЕГО ПРОЕКЦИИ. Первая редакция проецировала виды ОДНИМ ядром
        #    снаружи, и «сиды сметены» давали ±0.000 — я смёл не сиды, а их видимость.
        bc = BeliefCore(n_units=N_UNITS, seed=seed)
        V = np.asarray([bc._project(v) for v in views])
        for i in range(cut):
            bc.plant_node(f"d{i}", V[i] % (2 * np.pi), weight=1.0)
            if i:
                bc.plant_edge(V[i - 1], V[i])
        node_ph = np.asarray([bc._nodes[f"d{i}"] for i in range(cut)])
        got = []
        for i in range(cut, n):
            theta = bc._settle(V[i] % (2 * np.pi), 40, lam=lam)
            w = np.cos(theta - node_ph).mean(axis=1)          # чьи ямы выиграли
            w = np.clip(w - w.mean(), 0.0, None)              # ⊙ безбарный отбор: выше СВОЕГО среднего
            got.append(float((w @ act_train) / w.sum()) if w.sum() > 1e-9 else 0.0)
        return np.asarray(got) * gain

    for lam in (0.0, 0.3, 1.0, 3.0):
        rr, ee = [], []
        for sd in SEEDS:                                      # ⊙ сиды поля сметены ПО-НАСТОЯЩЕМУ
            r, e = judge(field(lam, sd, acts[:cut]))
            rr.append(r); ee.append(e)
        r, e = float(np.mean(rr)), float(np.mean(ee))
        tagl = f"ОСЕДАНИЕ поля, λ = {lam:.1f}" + ("  (только W_sym)" if lam == 0 else "  (⊕ W_asym)")
        _se = float(np.std(rr)) / max(1.0, np.sqrt(len(rr)))
        print(f"{tagl:<40}{r:>10.3f} ±{_se:.3f}{np.degrees(e):>21.2f}°   (ср.ош.)")
        base[tagl] = (r, e)
    # ⚠⚠ РЕШАЮЩИЙ КОНТРОЛЬ: те же виды, те же рёбра, АКТЫ ПЕРЕМЕШАНЫ. Если бит остаётся, он приходит
    #    не от связи «вид → акт», а от чего-то ещё (например от гладкости самих актов во времени).
    _sh = np.random.default_rng(11).permutation(acts[:cut])
    rr = [judge(field(1.0, sd, _sh))[0] for sd in SEEDS]
    base["контроль: АКТЫ ПЕРЕМЕШАНЫ, λ = 1.0"] = (float(np.mean(rr)), float("nan"))
    print(f"{'контроль: АКТЫ ПЕРЕМЕШАНЫ, λ = 1.0':<40}{np.mean(rr):>10.3f} ±{np.std(rr):.3f}")
    print("-" * 92)
    best = max((k for k in base if k.startswith("ОСЕДАНИЕ")), key=lambda k: base[k][0])
    r_f, e_f = base[best]
    r_o, _ = base["соперник: нынешний Орнштейн-Уленбек"]
    _, e_z = base["соперник: ВСЕГДА НОЛЬ"]
    r_k, e_k = base["соперник: БЛИЖАЙШИЙ вид, БЕЗ оседания"]
    r_p, e_p = base["соперник: ПОСЛЕДНИЙ прожитый акт"]
    r_s = base["контроль: АКТЫ ПЕРЕМЕШАНЫ, λ = 1.0"][0]
    print(f"ПРОТИВ СИЛЬНЕЙШИХ: k-NN без оседания {r_k:+.3f} · персистентность {r_p:+.3f} · "
          f"перемешанные акты {r_s:+.3f}")
    print(f"ЛУЧШЕЕ ОСЕДАНИЕ: {best}")
    print("ВЕРДИКТ:", f"ПОЛЕ НЕСЁТ БИТ — corr {r_f:+.3f} против {r_o:+.3f} у блуждания, на повороте "
          f"{np.degrees(e_f):.2f}° против {np.degrees(e_z):.2f}° у ВСЕГДА НОЛЬ"
          if (r_f > 0.15 and e_f < e_z and r_f > max(r_k, r_o, r_s) + 0.05) else
          f"⊗ БИТА НЕТ — corr {r_f:+.3f}, на повороте {np.degrees(e_f):.2f}° против "
          f"{np.degrees(e_z):.2f}° у ВСЕГДА НОЛЬ")
    print("=" * 92)


if __name__ == "__main__":
    main()
