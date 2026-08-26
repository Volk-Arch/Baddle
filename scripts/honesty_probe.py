"""honesty_probe — ЗНАЕТ ЛИ ВЕЛИЧИНА, ГДЕ ОНА ВРЁТ. Гейт, а не отчёт.

⊗⊗⊗⊗ ГЛАВНАЯ ПОПРАВКА 08-25: СУДИТЬ НАДО ВНЕ ПОЛА, И ПЕЧАТАТЬ СОПЕРНИКА. Прибор считал по ВСЕМУ
кадру, а пол там 46%, и на нём отвечает ПЛОСКОСТЬ (ошибка втрое меньше). Оттого «честной» выходила
всякая величина, растущая с дальностью, и ПРОСТАЯ ДАЛЬНОСТЬ обгоняла все притязания тракта. Вне
пола та же σ падала с 0.769 до 0.552 — то есть к незнанию. Гейт был зелен над плоской валютой.

⊗⊗⊗⊗ ПОЧЕМУ ЭТОТ ПРИБОР ВООБЩЕ ПОНАДОБИЛСЯ (08-20). За день канал глубины улучшен втрое-впятнадцатеро,
и ТРИЖДЫ тракт не сдвинулся. Причина оказалась одна и та же: потребители читали величины, указывающие
НАЗАД. Из трёх проверенных суждений органа о себе перевёрнутыми были ТРИ:

    когерентность фазы                 0.3754   ⊗
    поклеточная σ = |d|·(1/vouch−1)    0.2661   ⊗
    `conf` СЦЕНЫ (agree · resolv)      0.3415   ⊗   ← а её читают ВСЕ потребители
    `noise` сцены                      0.8456   ⭐  ← честная лежала РЯДОМ

Ловились они по одной и случайно. Здесь спрашивается сразу у всех, и вопрос ставится ДВУМЯ мерами,
потому что «не умею» и «вру о том, что умею» — РАЗНЫЕ болезни и разные лекарства:

    КОМПЕТЕНТНОСТЬ  AUC самой величины против её ИСТИНЫ — умеет ли она вообще
    ЧЕСТНОСТЬ       AUC ПРИТЯЗАНИЯ против «клетка в ХВОСТЕ своей ошибки» — знает ли, где не умеет

⊙ 0.5 = не знает ничего. НИЖЕ 0.5 — не «слабо», а ПЕРЕВЁРНУТО: величина уверена ровно там, где врёт,
и всякий, кто взвесит её доверием, взвесит задом наперёд. Это и есть бар гейта.
⊙⊙ У величины БЕЗ ПРИТЯЗАНИЯ честность не спрашивается — и это тоже находка: «величина, которая
никогда не говорит „не знаю“», отвечает всегда и одинаково уверенно.

Истина берётся у мира записи: `depths.npy` (дальность) ⊕ `semantic.npy` (класс). Обе кладутся на
углы сетчатки ТЕМ ЖЕ переводом, каким туда попадает всё остальное — иначе судья мерит свою выборку.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_truth .venv/Scripts/python.exe scripts/honesty_probe.py
"""
import inspect
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_truth"))
N = int(os.environ.get("HP_N", 14))
TAIL = float(os.environ.get("HP_TAIL", 0.20))     # что считать ХВОСТОМ: отн. ошибка выше этого


def _lift(mark, pos):
    """ЛИФТ для ДВОИЧНОЙ величины: во сколько раз метка чаще истины, чем базовая доля.

    ⊗ AUC двоичной разрежённой величине НЕ ПОДХОДИТ, и это дефект, на котором прибор поймал сам
    себя (08-20): `edge` стои́т в 1.3% клеток, значит 98.7% пар — ничьи, и AUC не может выйти за
    ~0.565 даже у идеального органа. Мера, которая различает, — доля попаданий против базовой.
    → (лифт, покрытие истины, доля помеченных)."""
    mark = np.asarray(mark, bool)
    pos = np.asarray(pos, bool)
    base = pos.mean()
    if mark.sum() < 32 or base <= 0:
        return float("nan"), float("nan"), float(mark.mean())
    return float(pos[mark].mean() / base), float(mark[pos].mean()), float(mark.mean())


def _auc(x, pos):
    """AUC «больше значит pos». nan, если одной из групп почти нет."""
    x = np.asarray(x, float)
    pos = np.asarray(pos, bool)
    good = np.isfinite(x)
    x, pos = x[good], pos[good]
    a, b = x[pos], x[~pos]
    if len(a) < 64 or len(b) < 64:
        return float("nan")
    r = np.empty(len(x), float)
    r[np.argsort(x, kind="mergesort")] = np.arange(1, len(x) + 1)
    return float((r[pos].sum() - len(a) * (len(a) + 1) / 2.0) / (len(a) * len(b)))


def main() -> int:
    from adapters.phase_visual import set_retina
    from process.carla_host import EYE_H_M, v_design_h
    from process.video import _sample_angles

    def _z_of(sc):
        """ДАЛЬНОСТЬ — ЕДИНИЦА ПОТРЕБИТЕЛЯ, А НЕ ЧТЕНИЕ ПОЛЯ. Поле отдаёт `q`; `z = 1/q` есть
        деление, и держать для него имя в Ψ значило держать переименование (перепись 08-30:
        ρ 0.9814 с `q`). Судья делит сам — и сам решает, что `q ≤ 0` есть бесконечность."""
        q = np.asarray(getattr(sc, "q", None), float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.isfinite(q), np.where(q > 0.0, 1.0 / q, np.inf), np.nan)

    law = {"fov_deg": 90.0, "v_design": v_design_h(EYE_H_M), "eye_h": float(EYE_H_M),
           "horizon_frac": 0.5, "heading_frac": 0.5}
    need = ("frames.npy", "frames_right.npy", "depths.npy", "semantic.npy")
    if not all(os.path.exists(os.path.join(DATA, f)) for f in need):
        print(f"  [SKIP] нужны {', '.join(need)} в {DATA}")
        return 0
    frames, rights, deps, sems = (np.load(os.path.join(DATA, f), mmap_mode="r") for f in need)
    # ⭐ ПЕРИФЕРИЯ, ЕСЛИ ЗАПИСЬ ЕЁ НЕСЁТ. До 08-28 её не несла НИ ОДНА, и оттого этот судья не мог
    # увидеть периферию физически — а она шла в проде. Молчание об этом было тем же классом, что
    # «орган есть, акта нет»: гейт зелен, потому что участок не заходит.
    _wp, _lp = os.path.join(DATA, "frames_wide.npy"), os.path.join(DATA, "wide.npy")
    # ⊙окно ЗАМЕРА `HP_WIDE=0` — отнять периферию у ТОЙ ЖЕ записи, чтобы пара прогонов шла
    #   на одних кадрах. Зажим, а не выключатель: орган остаётся, отнимается вход.
    wides = (np.load(_wp, mmap_mode="r")
             if os.path.exists(_wp) and os.environ.get("HP_WIDE", "1") != "0" else None)
    wide_law = None
    if wides is not None and os.path.exists(_lp):
        _f, _ww, _wh = np.load(_lp).tolist()
        wide_law = dict(law, fov_deg=float(_f))
    print(f"  периферия: {'ЕСТЬ, ' + str(wide_law['fov_deg']) + '°' if wide_law else 'НЕТ В ЗАПИСИ'}")

    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    ok = set(inspect.signature(rt.feed_video_frame).parameters)

    # ⊙ ЧТО У ЧЕГО СПРАШИВАЕМ: (величина, её ИСТИНА, её ПРИТЯЗАНИЕ). Притязание `None` значит
    #   «величина никогда не говорит „не знаю“» — и честность у неё не спрашивается, а сообщается.
    # ⊗ `tau` снята 08-21 вместе с величиной: она была третьим экземпляром закона Ли, конечна
    #   в 19% клеток и ПЕРЕВЁРНУТА (0.398). Проба сносится вместе с вопросом.
    rows = ("z", "figure", "edge", "edge_z", "brk", "brk_z", "eye_over", "unlike")
    comp = {k: [] for k in rows}       # величина ⊕ её истина — КОМПЕТЕНТНОСТЬ (непрерывные)
    binm = {k: [] for k in rows}       # то же для ДВОИЧНЫХ — там мера ЛИФТ, а не AUC
    hon = {k: [] for k in rows}        # притязание ⊕ «в хвосте» — ЧЕСТНОСТЬ
    # ⊗⊗⊗⊗ ВТОРАЯ КОЛОНКА, БЕЗ КОТОРОЙ ПЕРВАЯ ЛЖЁТ (08-25). Прибор судил ВМЕСТЕ С ПОЛОМ, а пол —
    # 46% кадра, и там отвечает ПЛОСКОСТЬ, а не канал: ошибка там втрое меньше. Оттого всякая
    # величина, растущая с дальностью, выходила «честной», и ПРОСТАЯ ДАЛЬНОСТЬ била все притязания
    # тракта (0.842 против 0.769 у σ). Вне пола та же σ даёт **0.552** — то есть ничего.
    # ⇒ канал судится ТАМ, ГДЕ ОН ОТВЕЧАЕТ САМ, а соперник печатается рядом и выигрывать НЕ ДОЛЖЕН.
    hon_off = {k: [] for k in rows}    # то же, но ВНЕ ПОЛА
    rival = {"с полом": [], "вне пола": []}   # ⊙ соперник: сама ДАЛЬНОСТЬ
    claim_of = {"z": "своя σ канала", "figure": "СВОЯ σ вердикта", "edge": None,
                "edge_z": None, "brk": None, "brk_z": None, "eye_over": None, "unlike": None}
    used = 0
    _fl_all = []
    _scale = []
    _eye = []
    for i in range(min(N, len(frames))):
        fr = np.asarray(frames[i])
        set_retina(fr.shape[1])
        kw = dict(depth_law=law, skip_recall=True, dt=0.06,
                  frame_right=np.asarray(rights[i]))
        if wide_law is not None:
            kw["frame_wide"], kw["wide_law"] = np.asarray(wides[i]), wide_law
        rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in ok})
        vs = next((getattr(rt, n) for n in dir(rt)
                   if hasattr(getattr(rt, n, None), "_scene")
                   and hasattr(getattr(rt, n, None), "_last_masks")), None)
        sc = getattr(vs, "_scene", None)
        if sc is None or getattr(sc, "q", None) is None or i < 4:
            continue
        used += 1
        sem = np.asarray(sems[i])
        sem = sem[..., 0] if sem.ndim == 3 else sem
        zt = _sample_angles(np.asarray(deps[i], float) / float(EYE_H_M), law, sc.th_y, sc.th_x)
        st = _sample_angles(sem.astype(float), law, sc.th_y, sc.th_x, order=0)
        # ⊙ ЗЕМЛЯ — класс у самого низа кадра, как у всех судей дома; НЕБО — где дальности нет
        drive = float(np.median(sem[-4:, sem.shape[1] // 2 - 8:sem.shape[1] // 2 + 8]))
        ground = np.isfinite(st) & (np.abs(st - drive) < 0.5)
        seen = np.isfinite(zt) & (zt > 2.0) & (zt < 40.0)
        nz = getattr(sc, "sigma", None)
        nz = None if nz is None else np.asarray(nz, float)

        # ⊙ ПОЛ — ГЕОМЕТРИЧЕСКИЙ, а не по классу: у прибора не должно быть чужой разметки.
        #   Клетка есть пол, когда истинная дальность совпадает с той, что даёт плоскость под глазом.
        _thy = np.asarray(sc.th_y, float)
        if _thy.ndim == 1:
            _thy = _thy[:, None] * np.ones((1, np.asarray(_z_of(sc)).shape[1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            _zfl = 1.0 / np.maximum(np.tan(np.maximum(_thy, 1e-6)), 1e-6)   # в высотах глаза
        on_floor = np.isfinite(_zfl) & (np.abs(zt - _zfl) < 0.15 * np.abs(_zfl))
        off = seen & ~on_floor

        def add(k, val, truth_pos, claim, err_rel):
            """Одна строка: компетентность (величина против истины) ⊕ честность (притязание против хвоста)."""
            if val is None:
                return
            v = np.asarray(val, float)
            m = seen & np.isfinite(v)
            if truth_pos is not None:
                comp[k].append((v[m], truth_pos[m]))
            if claim is not None and err_rel is not None:
                c = np.asarray(claim, float)
                mm = m & np.isfinite(c) & np.isfinite(err_rel)
                hon[k].append((-c[mm], err_rel[mm] > TAIL))   # знак: БОЛЬШЕ = хуже
                mo = mm & off
                if mo.any():
                    hon_off[k].append((-c[mo], err_rel[mo] > TAIL))

        # ① ДАЛЬНОСТЬ: истина — сама дальность мира; хвост — её относительная ошибка
        rel_z = np.abs(np.asarray(_z_of(sc), float) - zt) / np.maximum(np.abs(zt), 1e-9)
        # ⭐⭐⭐⭐⭐ МАСШТАБ СУДИТСЯ ОТДЕЛЬНО ОТ УМЕНИЯ, И ЭТОГО СУДЬИ У ДОМА НЕ БЫЛО. AUC к
        # монотонному масштабу СЛЕПА (мерено 08-30), значит систематическая ошибка «всё на N%
        # мимо» не видна НИ В ОДНОЙ колонке выше. А она есть: наклон земли 0.981 при законе 1.000
        # означает масштабный промах ~1.9%, и зажимом доказано, что наклон линеен в объявленной
        # высоте. ⇒ печатается СМЕЩЕНИЕ (медиана относительной ошибки СО ЗНАКОМ) рядом с разбросом:
        # первое есть масштаб, второе — умение, и лечатся они разным.
        _sgn = (np.asarray(_z_of(sc), float) - zt) / np.maximum(np.abs(zt), 1e-9)
        _m = seen & np.isfinite(_sgn)
        if _m.any():
            _scale.append((float(np.median(_sgn[_m])), float(np.median(np.abs(_sgn[_m])))))
        # ⊙ 08-23: притязанием у дальности была `conf`, и она снята как не несущая своего бита
        #   (0.543 в слоях, `circular_gate`). Честное притязание канала — его же ОШИБКА.
        # ⊗⊗⊗⊗ ПРИТЯЗАНИЕ ОБЯЗАНО ЛЕЖАТЬ В ЕДИНИЦАХ ТОЙ ОШИБКИ, КОТОРУЮ СУДЯТ. Здесь стояла σ в
        # `q`, а ошибка мерится ОТНОСИТЕЛЬНОЙ в `z` — и рассогласование ПЕРЕВОРАЧИВАЛО ответ: на
        # клетках пола выходило 0.29, «уверена там, где врёт». Мерено 08-27 на 55 810 клетках:
        #     отн. ошибка z против σ_q          0.1344   ← как судили
        #     отн. ошибка z против σ_q/q² (абс) 0.8296   ⚠ ЭТО СОПЕРНИК-ДАЛЬНОСТЬ, а не σ:
        #                                                 обе величины делятся на q², и AUC мерит
        #                                                 «далеко ли», ровно ту подмену, ради
        #                                                 которой соперник и заведён
        #     отн. ошибка z против σ_q/q  (отн) 0.5274   ← ЧЕСТНАЯ ПАРА
        # ⇒ σ на полу бита почти не несёт, но НЕ перевёрнута. Утверждение меньше и верно.
        _qq = np.asarray(getattr(sc, "q", None), float)
        _claim = (None if nz is None or _qq.shape != np.shape(nz)
                  else -(np.asarray(nz, float) / np.maximum(np.abs(_qq), 1e-9)))
        add("z", _z_of(sc), None, _claim, rel_z)
        comp["z"].append((np.asarray(_z_of(sc), float)[seen], (zt > np.nanmedian(zt))[seen]))
        # ② ТОРЧИТ ЛИ: истина — «клетка НЕ земля». ⚠ Бар берётся ПОТРЕБИТЕЛЬСКИЙ (`regions`
        #   растит по `fig > 0.5`), а не выбранный судьёй, и клетки, где орган честно молчит
        #   (`nan`), из счёта ВЫБРОШЕНЫ: молчание не есть ошибка.
        if sc.fig is not None:
            fg = np.asarray(sc.fig, float)
            spoke = seen & np.isfinite(fg)
            wrong = np.where(spoke, ((fg > 0.5) != (~ground)).astype(float), np.nan)
            fs = getattr(sc, "fig_sigma", None)
            add("figure", np.where(spoke, fg, np.nan), ~ground,
                (None if nz is None else -nz) if fs is None else -np.asarray(fs, float), wrong)
        # ③ ГРАНИЦА: истина — шов класса. МАСКА судится ЛИФТОМ (см. `_lift`), а САМА ВЕЛИЧИНА — AUC.
        # ⭐⭐⭐⭐⭐ ДВЕ МЕРЫ РЯДОМ, ПОТОМУ ЧТО СПРАШИВАЮТ РАЗНОЕ. Лифт спрашивает «хороша ли метка,
        # которую поставил ПОТРЕБИТЕЛЬСКИЙ БАР»; AUC — «есть ли бит в самой величине, до всякого
        # бара». Пока орган отдаёт маску, вторая колонка есть AUC двоичного и лежит у 0.5 по
        # построению (`_lift` объясняет, почему); как только чтение станет градуированным, та же
        # колонка покажет, сколько бита бар выбрасывал. Мера ОДНА по обе стороны правки.
        if sc.edge is not None:
            e = np.asarray(sc.edge, float)
            # ⊗⊗⊗⊗ ЛИФТА У ГРАНИ БОЛЬШЕ НЕТ, И ЭТО НЕ ПОТЕРЯ. Лифт есть мера МАСКИ, а маски у поля
            #   не стало: чтение градуировано, а `cut` снят переписью 08-30 как не несущий своего
            #   содержания (AUC± 0.9967 с `edge`). Ставить бар здесь значило бы судить СВОЙ бар —
            #   второе лицо самообмана. Градуированное судится СРАВНЕНИЕМ, и колонка AUC для того
            #   и заведена.
            b = np.zeros(st.shape, bool)
            b[:, 1:] |= st[:, 1:] != st[:, :-1]
            b[:, :-1] |= st[:, 1:] != st[:, :-1]
            b[1:, :] |= st[1:, :] != st[:-1, :]
            b[:-1, :] |= st[1:, :] != st[:-1, :]
            # ⚠ Здесь `nan` НЕ обнуляется: молчание не есть «границы нет», и `_auc` его отбросит.
            comp["edge"].append((e[seen], b[seen]))
            # ⚠ И ВТОРАЯ ИСТИНА, ЧЕСТНАЯ ДЛЯ ЭТОГО ОРГАНА: он объявлен разрывом ДАЛЬНОСТИ ⊕ цвета,
            #   а шов КЛАССА включает и дорогу против тротуара, где разрыва нет вовсе. Спрашиваем
            #   тем же лифтом про настоящий уступ глубины — верхняя десятина |Δz| истины.
            dz = np.zeros(zt.shape)
            dz[:, 1:] = np.maximum(dz[:, 1:], np.abs(np.diff(zt, axis=1)))
            dz[:, :-1] = np.maximum(dz[:, :-1], np.abs(np.diff(zt, axis=1)))
            dz[1:, :] = np.maximum(dz[1:, :], np.abs(np.diff(zt, axis=0)))
            dz[:-1, :] = np.maximum(dz[:-1, :], np.abs(np.diff(zt, axis=0)))
            _q = np.nanpercentile(dz[seen], 90) if seen.any() else np.inf
            comp["edge_z"].append((e[seen], (dz > _q)[seen]))
            # ⊙⊙⊙⊙ ВТОРОЙ СВИДЕТЕЛЬ СПРАШИВАЕТСЯ ТОЙ ЖЕ МЕРОЙ И НА ТЕХ ЖЕ КЛЕТКАХ. Связность режет
            #   по КОНЪЮНКЦИИ грани с обрывом; конъюнкция может только гасить, поэтому вопрос
            #   «несёт ли обрыв свой бит» решает, законен ли второй сомножитель вообще.
            _bk = getattr(sc, "brk", None)
            if _bk is not None and np.shape(_bk) == np.shape(e):
                _bk = np.asarray(_bk, float)
                comp["brk"].append((_bk[seen], b[seen]))
                comp["brk_z"].append((_bk[seen], (dz > _q)[seen]))
        # ⊙ СОПЕРНИК: ДАЛЬНОСТЬ. Величина, не несущая НИ БИТА о канале. Если она выигрывает —
        #   прибор мерит «далеко ли», а не «знаю ли я, где вру».
        _zz = np.asarray(_z_of(sc), float)
        for _nm, _mk in (("с полом", seen), ("вне пола", off)):
            _mm = _mk & np.isfinite(_zz) & np.isfinite(rel_z)
            if _mm.any():
                rival[_nm].append((_zz[_mm], rel_z[_mm] > TAIL))
        # ④ ПОЛ: истина — ГЕОМЕТРИЧЕСКАЯ (`on_floor`), та же, которой прибор уже делит кадр.
        # ⊙⊙⊙⊙ ЭТОТ ВОПРОС ЗДЕСЬ НЕ СПРАШИВАЛСЯ НИ РАЗУ, а истина под него лежала готовой строкой
        #   выше. Мерить его понадобилось, когда `psi_view` показал 08-29, что `floor` метит и
        #   СКЛОНЫ: чтение отвечает «лежит ли клетка на СВОЁМ куске», а не «это ли пол».
        # ⊗ ВЕРДИКТ «ПОЛ» СНЕСЁН ИЗ ПОЛЯ 08-30, И СУДИТЬ ЕГО ЛИФТОМ БОЛЬШЕ НЕЧЕГО. Поле отдаёт
        #   ВЕЛИЧИНУ — высоту глаза над поверхностью направления, — и мера у величины СРАВНЕНИЕ:
        #   отклонение от медианы кадра обязано предсказывать «это НЕ дорога». Сравнения с
        #   единицей нет и быть не может: масштаб смещён (наклон 0.981), и оно объявило бы
        #   собственную дорогу ямой.
        _ov = getattr(sc, "eye_over", None)
        if _ov is not None and np.shape(_ov) == np.shape(zt):
            _ov = np.asarray(_ov, float)
            _f = seen & np.isfinite(_ov)
            if _f.any():
                comp["eye_over"].append(
                    (np.abs(_ov - float(np.median(_ov[_f])))[seen], (~ground)[seen]))
            # ⭐⭐⭐⭐⭐ У ЭТОЙ ВЕЛИЧИНЫ ЕСТЬ ПРЯМАЯ ПОКЛЕТОЧНАЯ ИСТИНА, И ОНА ЖЕ — ДВУСТОРОННИЙ СУДЬЯ
            # СЛИЯНИЯ КУСКОВ. Точка на луче `θy` на дальности `z` лежит НИЖЕ ГЛАЗА на `z·tan θy`:
            # у земли это ровно единица (высота глаза), у препятствия высотой Δ — `1 − Δ`. Значит
            # `eye_over` обязана предсказывать именно её.
            # ⊙ ДВУСТОРОННОСТЬ ПО ПОСТРОЕНИЮ: слилось всё в один кусок ⇒ величина КОНСТАНТА ⇒ ранг
            #   с истиной ноль; раздробилось на осколки ⇒ ШУМ ⇒ тоже ноль. Раньше «слишком
            #   свободно» опознавалось лишь лифтом 1.00, а «слишком туго» — долей пола 0.6%.
            # ⚠ Мера РАНГОВАЯ: масштаб величины смещён (наклон 0.981), и любая мера, чувствительная
            #   к общему множителю, судила бы калибровку вместо разметки.
            _thy2 = np.asarray(sc.th_y, float)[:, None] * np.ones((1, np.shape(zt)[1]))
            _htrue = zt * np.tan(np.maximum(_thy2, 1e-6))
            _mm = _f & np.isfinite(_htrue) & (_thy2 > 0.0)
            if _mm.sum() > 64:
                _eye.append((_ov[_mm].copy(), _htrue[_mm].copy(),
                             float(np.nanstd(_ov[_f]))))
        _fl = getattr(sc, "floor", None)
        if _fl is not None and np.shape(_fl) == np.shape(zt):
            _fl = np.asarray(_fl)
            _fm = (_fl.astype(bool) if _fl.dtype == bool
                   else np.nan_to_num(_fl.astype(float)) > 0.5)
            binm["floor"].append((_fm[seen], on_floor[seen]))
            # ⚠ ДОЛЯ ПО ВСЕМУ ПОЛЮ РЯДОМ С ДОЛЕЙ ПО СУДИМОМУ: судья видит лишь 2..40 м, и орган,
            #   метящий вне этой полосы, у него ЧИСЛЕННО ИСЧЕЗАЕТ — молчание судьи неотличимо от
            #   молчания органа, пока обе доли не напечатаны вместе.
            _fl_all.append((float(_fm.mean()), float(_fm[seen].mean()) if seen.any() else np.nan,
                            float(np.nanmedian(zt[_fm])) if _fm.any() else np.nan))
        # ⑤ НЕПОХОЖЕСТЬ НА ПОВЕРХНОСТЬ ПОДО МНОЙ: истина — «это не дорога»
        if getattr(sc, "unlike", None) is not None:
            comp["unlike"].append((np.asarray(sc.unlike, float)[seen], (~ground)[seen]))

    if not used:
        print("  [SKIP] сцена не построилась")
        return 0

    def cat(pairs, j):
        return np.concatenate([p[j] for p in pairs]) if pairs else np.array([])

    print(f"\nhonesty_probe · {os.path.basename(DATA)} · кадров {used} · хвост = отн. ошибка > {TAIL:.0%}")
    print("  ⊙ 0.5 = не знает ничего · НИЖЕ 0.5 = ПЕРЕВЁРНУТО (уверена там, где врёт)\n")
    print(f"{'величина':<12}{'притязание':<22}{'КОМПЕТЕНТНОСТЬ':>16}{'ЧЕСТН. с полом':>16}"
          f"{'ВНЕ ПОЛА':>10}")
    bad = []
    _off_best = []
    for k in rows:
        if binm[k]:
            mk, ps = cat(binm[k], 0).astype(bool), cat(binm[k], 1).astype(bool)
            lf, cov, frac = _lift(mk, ps)
            ag = _auc(cat(comp[k], 0), cat(comp[k], 1)) if comp[k] else float("nan")
            _nm = "edge/уступ" if k == "edge_z" else k
            # ⚠⚠ БАЗОВАЯ ДОЛЯ ПЕЧАТАЕТСЯ РЯДОМ, ИНАЧЕ ЛИФТ НЕЧИТАЕМ. Лифт есть отношение к ней, и
            #   при базовой доле у единицы он не может отличиться от единицы ни у какого органа —
            #   то есть соперник, который не может выиграть, только в другую сторону.
            print(f"{_nm:<12}{'— НЕТ ВОВСЕ':<22}{f'ЛИФТ {lf:.2f}x':>16}"
                  f"{(f'AUC {ag:.4f}' if np.isfinite(ag) else '—'):>12}"
                  f"   (помечено {frac:.1%} клеток, накрыто истины {cov:.1%}, "
                  f"истина в {ps.mean():.1%})")
            continue
        c = _auc(cat(comp[k], 0), cat(comp[k], 1)) if comp[k] else float("nan")
        h = _auc(cat(hon[k], 0), cat(hon[k], 1)) if hon[k] else float("nan")
        ho = _auc(cat(hon_off[k], 0), cat(hon_off[k], 1)) if hon_off[k] else float("nan")
        cl = claim_of.get(k) or "— НЕТ ВОВСЕ"
        print(f"{k:<12}{cl:<22}{c:>16.4f}{(f'{h:.4f}' if np.isfinite(h) else '—'):>16}"
              f"{(f'{ho:.4f}' if np.isfinite(ho) else '—'):>10}")
        # ⊙ ГЕЙТ СУДИТ колонку «ВНЕ ПОЛА»: на полу отвечает ПЛОСКОСТЬ, и там всякая
        #   величина, растущая с дальностью, выходит честной.
        _jd = ho if np.isfinite(ho) else h
        if np.isfinite(_jd) and _jd < 0.5:
            bad.append((k, cl, _jd))
        if k == "z" and np.isfinite(ho):
            _off_best.append((ho, k))     # ⊙ соперник — ДАЛЬНОСТЬ, и он соперник ИМЕННО `z`
    _rv = {k: (_auc(cat(v, 0), cat(v, 1)) if v else float("nan")) for k, v in rival.items()}
    _a, _b = _rv["с полом"], _rv["вне пола"]
    _fa = f"{_a:.4f}" if np.isfinite(_a) else "—"
    _fb = f"{_b:.4f}" if np.isfinite(_b) else "—"
    print(f"{'⊙ соперник':<12}{'ДАЛЬНОСТЬ (не бит)':<22}{'—':>16}{_fa:>16}{_fb:>10}")
    if _eye:
        def _rank(x):
            r = np.empty(len(x), float)
            r[np.argsort(x, kind="mergesort")] = np.arange(len(x), dtype=float)
            return r
        # ⚠ ИМЕНА ЗДЕСЬ СВОИ: первая редакция звала их `_a`/`_b` и ЗАТЕНИЛА соперника-дальность,
        #   после чего гейт сравнивал МАССИВ и падал. Прибор сломал сам себя именем.
        _ea = np.concatenate([p[0] for p in _eye])
        _eb = np.concatenate([p[1] for p in _eye])
        _ra, _rb = _rank(_ea), _rank(_eb)
        _rho = (float(((_ra - _ra.mean()) * (_rb - _rb.mean())).mean()
                      / max(_ra.std() * _rb.std(), 1e-12)))
        print(f"\n  ⊙ РАЗМЕТКА КУСКОВ — ДВУСТОРОННИЙ СУДЬЯ: ранг `eye_over` с истиной "
              f"`z·tan θy` = {_rho:+.4f} · разброс величины {np.mean([p[2] for p in _eye]):.4f}"
              f"\n     (слилось всё ⇒ константа ⇒ ноль · раздробилось ⇒ шум ⇒ тоже ноль)")
    if _scale:
        _a = np.asarray(_scale, float)
        print(f"\n  ⊙ МАСШТАБ `z`: СМЕЩЕНИЕ (медиана отн. ошибки СО ЗНАКОМ) "
              f"{np.mean(_a[:, 0]):+.1%} · РАЗБРОС (медиана |отн. ошибки|) {np.mean(_a[:, 1]):.1%}")
    if _fl_all:
        _a = np.asarray(_fl_all, float)
        print(f"\n  ⊙ ПОЛ: помечено по ВСЕМУ полю {np.nanmean(_a[:, 0]):.1%} · "
              f"внутри судимого {np.nanmean(_a[:, 1]):.1%} · "
              f"медиана истинной дальности на метке {np.nanmedian(_a[:, 2]):.1f} высот глаза")
    print("\nГЕЙТ")
    if bad:
        for k, cl, h in bad:
            print(f"   [FAIL] `{k}` судится `{cl}` ЗАДОМ НАПЕРЁД: {h:.4f} — потребитель взвешивает её "
                  f"обратно")
    else:
        print("   [PASS] ни одно притязание не перевёрнуто (все ≥ 0.5)")
    # ⊗⊗⊗⊗ СОПЕРНИК СУДИТСЯ СРАВНЕНИЕМ, И СРАВНИВАТЬ ЕГО НАДО С ТЕМ, ЧЕМУ ОН СОПЕРНИК. Здесь стояло `_b > 0.60` — абсолютное число,
    # которого у соперника нет причин соблюдать: он обязан ПРОИГРАТЬ органу, а не лежать ниже
    # константы. 08-27 это дало ложный FAIL при σ 0.6883 против соперника 0.6810, то есть ровно
    # тогда, когда орган ВПЕРВЫЕ его обошёл. Бар в абсолютном счёте переворачивается от выборки —
    # тот же класс, что уже ловили у доли пола.
    # ⚠ И вторая половина той же ошибки, поймана тем же днём: первая редакция сравнения брала
    #   ЛУЧШЕЕ притязание ЛЮБОГО органа (вердикт «торчит», 0.98) — и соперник дальности проходил
    #   мимо, потому что мерился не с тем. Он соперник ДАЛЬНОСТИ, с ней и сравнивается.
    _bst = max(_off_best)[0] if _off_best else float("nan")
    if np.isfinite(_b) and np.isfinite(_bst) and _b >= _bst:
        print(f"   [FAIL] ⊙ СОПЕРНИК-ДАЛЬНОСТЬ выигрывает ВНЕ ПОЛА ({_b:.4f} против {_bst:.4f}) — "
              f"прибор мерит «далеко ли», а не «знаю ли, где вру»")
    noclaim = [k for k in rows if claim_of.get(k) is None and comp[k]]
    if noclaim:
        print(f"   ⊘ БЕЗ ПРИТЯЗАНИЯ, то есть отвечают ВСЕГДА и одинаково уверенно: "
              f"{' · '.join('`' + k + '`' for k in noclaim)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
