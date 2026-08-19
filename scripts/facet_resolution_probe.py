"""facet_resolution_probe — РАЗРЕШАЕТСЯ ЛИ ГРАНЬ, или считается из шума.

Модель (Igor 07-29, «построить модель от грубого к детальному и по ней подключить»): всё решает одна
величина — сколько ОТСЧЁТОВ вещи доехало до субстрата. R = угловой размер ÷ зерно(эксцентриситет).
Зерно растёт от точки взгляда (корковое увеличение) и АНИЗОТРОПНО — поле зрения горизонтально
вытянуто (~180-200° против ~130°), поэтому «остров зрения»: гора в центре, пологие края.
Следствия модели совпадают с наблюдением: вдаль по центру чётко · близко сбоку грубо, но различимо ·
далеко сбоку не видно вовсе (R < 1) · материал ЗДАНИЯ различим издалека, потому что здание велико
ПО УГЛУ. Значит грани не равноправны: присутствие и движение требуют R≈1, силуэт и цвет — единиц,
а текстура/материал и структура частей — десятков отсчётов.

⊙⊙⊙ ЦЕНТРАЛЬНОЕ УТВЕРЖДЕНИЕ, которое здесь и проверяется: **грань, посчитанная ниже своего порога
отсчётов, не различает — она шум.** Сейчас каждому предмету считается ОДИН вектор из четырёх граней
независимо от того, сколько отсчётов было, и шумовые каналы входят в косинус с полным весом. Если
утверждение верно, у мелких масок различающая сила текстуры и структуры лежит около нуля и растёт с
размером — и тогда сравнивать надо по граням, которые РАЗРЕШИЛИСЬ у обеих вещей, а не по всем.

Мерка честная и с контролем ВНУТРИ:
  · ТА ЖЕ вещь = маска кадра t и ближайшая по положению маска кадра t+1 (пространственная
    преемственность мерена: предшественник рядом почти всегда);
  · РАЗНЫЕ вещи = маски, разнесённые по записи на ≥100 кадров (другое место — почти наверняка другая
    вещь). ⚠ Обе выборки строятся ОДНОЙ функцией граней, чтобы не мерить свой вариант органа.
Различающая сила грани = медиана(та же) − медиана(разные). Печатается ПО КОРЗИНАМ РАЗМЕРА.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/facet_resolution_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_drive_route"))

from process.carla_host import nearness  # noqa: E402
from utils.determinism import pin  # noqa: E402

pin()


def _cos(a, b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size != b.size or not a.size:
        return None
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return None
    return float(a @ b / (na * nb))


def main():
    from process.video import (_segment_objects, _shape_signature, _mask_chroma,
                               _object_texture, _object_structure)
    from api.runtime import Runtime

    fp = os.path.join(DATA, "frames.npy")
    dpath = os.path.join(DATA, "depths.npy")
    if not (os.path.exists(fp) and os.path.exists(dpath)):
        print(f"  [SKIP] нужна запись с глубиной в {DATA}")
        return 1
    # ⊙ Через загрузчик: он отдаёт глубину КАНАЛОМ СУБСТРАТА и несёт ручки загрубления
    # (`RT_COARSE_FRAME`/`RT_COARSE_DEPTH`), которыми снимается производная по разрешению.
    # Без него проба не увидела бы того самого эксперимента, ради которого её и зовут.
    from utils.recording import open_set
    _rec = open_set(n=int(os.environ.get("N_FRAMES", 500)))
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dpath, mmap_mode="r")
    n = _rec.n if _rec is not None else min(int(os.environ.get("N_FRAMES", 500)), len(frames))
    rt = Runtime(auto_load=False)
    adapter = getattr(rt, "_cortical_visual_adapter", None)
    # ⊙⊙ ГЛУБИНА МОЖЕТ БЫТЬ ЗАРАБОТАННОЙ (`DEPTH_OP=block|organ`). Вопрос «выстоит ли объектный этаж
    # на РЕАЛЬНОМ сенсоре» решается не числом масок и не их площадью, а РАЗЛИЧИМОСТЬЮ АДРЕСА: объект
    # здесь — суперпозиция граней (силуэт ⊕ цвет ⊕ структура ⊕ фактура), а не пятно единой глубины.
    # Дерево это крона и ствол, машина — колёса и кузов; совпадение масок по площади про это не судит.
    _op = os.environ.get("DEPTH_OP", "").strip().lower()
    _rp = os.path.join(DATA, "frames_right.npy")
    _rgt = np.load(_rp, mmap_mode="r") if (_op and os.path.exists(_rp)) else None
    if _op and _rgt is None:
        print(f"  [SKIP] для DEPTH_OP={_op} нужен frames_right.npy в {DATA}")
        return 1

    def _dep(i):
        if _rgt is None:
            return _rec.depth(i)
        from process.video import _earned_disparity
        from adapters.phase_visual import set_retina, set_optics
        l = np.asarray(frames[i], dtype=float)
        r = np.asarray(_rgt[i], dtype=float)
        set_retina(l.shape[1])
        set_optics(fov_deg=90.0, eye_h=1.5, baseline=0.12)
        return _earned_disparity(l, r)   # ⊗ блок-матчинг снесён 08-03: орган его обыгрывает

    print(f"кадров {n} · глубина: {_op or 'ДАРОВАЯ (канал записи)'}\n")

    # ── собрать грани всех масок, вместе с числом отсчётов ──
    recs = []          # (кадр, cx, cy, площадь_px, {грань: вектор})
    for i in range(n):
        arr = _rec.frame(i)
        dp = _dep(i)
        for m in (_segment_objects(dp, out_hw=np.shape(dp)[:2]) or [])[:5]:
            mm = np.asarray(m, dtype=bool)
            ys, xs = np.where(mm)
            if len(xs) < 4:
                continue
            f = {}
            for nm, fn in (("силуэт", lambda: _shape_signature(mm)),
                           ("цвет", lambda: _mask_chroma(arr, mm)),
                           ("структура", lambda: _object_structure(arr, mm)),
                           ("текстура", lambda: _object_texture(arr, mm, adapter))):
                try:
                    v = fn()
                except Exception:
                    v = None
                if v is not None:
                    f[nm] = np.asarray(v, dtype=float).ravel()
            if f:
                recs.append((i, float(xs.mean()) / mm.shape[1], float(ys.mean()) / mm.shape[0],
                             int(mm.sum()), f))
    print(f"масок собрано: {len(recs)}")
    if len(recs) < 40:
        print("  [SKIP] слишком мало масок")
        return 1

    areas = np.asarray([r[3] for r in recs], dtype=float)
    q1, q2 = np.percentile(areas, [33, 66])
    print(f"площадь маски (px): медиана {np.median(areas):.0f} ·"
          f" корзины <{q1:.0f} / {q1:.0f}-{q2:.0f} / >{q2:.0f}"
          f" · сторона √площади: {np.sqrt(np.median(areas)):.0f} px\n")

    def bucket(a):
        return "мелкие" if a < q1 else ("средние" if a < q2 else "крупные")

    # ── ТА ЖЕ вещь: соседние кадры, ближайшая по положению маска ──
    same = {}
    by_frame = {}
    for r in recs:
        by_frame.setdefault(r[0], []).append(r)
    for i, rs in by_frame.items():
        nxt = by_frame.get(i + 1)
        if not nxt:
            continue
        for r in rs:
            c = min(nxt, key=lambda q: abs(q[1] - r[1]) + abs(q[2] - r[2]))
            if abs(c[1] - r[1]) + abs(c[2] - r[2]) > 0.05:
                continue
            b = bucket(0.5 * (r[3] + c[3]))
            for nm in r[4]:
                if nm in c[4]:
                    v = _cos(r[4][nm], c[4][nm])
                    if v is not None:
                        same.setdefault((b, nm), []).append(v)

    # ── РАЗНЫЕ вещи: разнесены по записи ≥100 кадров ──
    diff = {}
    rng = np.random.default_rng(0)
    for _ in range(6000):
        a, b_ = recs[rng.integers(len(recs))], recs[rng.integers(len(recs))]
        if abs(a[0] - b_[0]) < 100:
            continue
        bk = bucket(0.5 * (a[3] + b_[3]))
        for nm in a[4]:
            if nm in b_[4]:
                v = _cos(a[4][nm], b_[4][nm])
                if v is not None:
                    diff.setdefault((bk, nm), []).append(v)

    print(f"{'грань':<11}{'корзина':<10}{'та же':>9}{'разные':>9}{'РАЗЛИЧАЕТ':>12}{'пар':>10}")
    for nm in ("силуэт", "цвет", "структура", "текстура"):
        for b in ("мелкие", "средние", "крупные"):
            s, d = same.get((b, nm)), diff.get((b, nm))
            if not s or not d or len(s) < 5:
                continue
            ms, md = float(np.median(s)), float(np.median(d))
            print(f"{nm:<11}{b:<10}{ms:>9.3f}{md:>9.3f}{ms - md:>12.3f}{len(s):>10}")
        print()

    print("⊙ ЧТЕНИЕ: «РАЗЛИЧАЕТ» = насколько та же вещь ближе к себе, чем к чужой. Около нуля —")
    print("  грань не несёт ничего и входит в косинус шумом. Модель предсказывает: у мелких масок")
    print("  текстура и структура ≈ 0 и растут с размером; силуэт и цвет держатся всюду.")

    # ⚠⚠ И ТЕПЕРЬ ТО, ЧТО ОРГАН СРАВНИВАЕТ НА САМОМ ДЕЛЕ. Выше мерены СЫРЫЕ грани, а `see_object`
    # сплавляет их (`_fuse_recognition`) и вычитает бегущее среднее (`_object_facet_weather`) —
    # вычитание введено ровно против того, что «общее усиливается». Если константные грани снимаются
    # им, вывод про них к продакшену не относится. Беру ПРОДАКШЕННЫЕ величины из самого рантайма:
    # `_object_feat[oid]` — это и есть сплав, а среднее читаю у него же в тот же момент.
    print("\n══ ТО ЖЕ, НО НА ПРОДАКШЕННОМ АДРЕСЕ (сплав и сплав-минус-среднее) ══")
    rt2 = Runtime(auto_load=False)
    fused_recs = []
    for i in range(n):
        arr = _rec.frame(i)
        dp = _dep(i)
        rt2.see_object(arr, **{k: v for k, v in rec.feed_kwargs(i).items() if k in ('depth', 'frame_right')})
        w = getattr(rt2, "_object_facet_weather", None)
        for s in (getattr(rt2, "_object_last_seen", None) or ()):
            f = (getattr(rt2, "_object_feat", None) or {}).get(s["id"])
            p = (getattr(rt2, "_object_pos", None) or {}).get(s["id"])
            if f is None or p is None:
                continue
            f = np.asarray(f, dtype=float)
            # ⚠⚠ АДРЕС БЕРЁТСЯ У ПРОДАКШЕНА, А НЕ СЧИТАЕТСЯ ЗДЕСЬ. Прежде тут стояло `f − w`, то есть
            # СВОЯ КОПИЯ вычитания, и она слепа к любой правке в самом тракте адреса по построению —
            # включая воздержание промолчавшей грани. Проба, воспроизводящая тракт вместо вызова,
            # отчитывается «изменений нет» и этим хоронит работающий механизм.
            _a = (getattr(rt2, "_object_addr", None) or {}).get(s["id"])
            if _a is None and w is not None and np.shape(w) == np.shape(f):
                _a = f - np.asarray(w, dtype=float)      # запасной путь: старый рантайм без адреса
            fused_recs.append((i, float(p["cx"]), float(p["cy"]), s["id"], f,
                               np.asarray(_a, dtype=float) if _a is not None else None))
    bf = {}
    for r in fused_recs:
        bf.setdefault(r[0], []).append(r)
    ssame, sdiff = {}, {}
    for i, rs in bf.items():
        nxt = bf.get(i + 1)
        if not nxt:
            continue
        for r in rs:
            c = min(nxt, key=lambda q: abs(q[1] - r[1]) + abs(q[2] - r[2]))
            if abs(c[1] - r[1]) + abs(c[2] - r[2]) > 0.05:
                continue
            for j, nm in ((4, "сплав"), (5, "сплав−среднее")):
                if r[j] is not None and c[j] is not None:
                    v = _cos(r[j], c[j])
                    if v is not None:
                        ssame.setdefault(nm, []).append(v)
    for _ in range(6000):
        a, b_ = fused_recs[rng.integers(len(fused_recs))], fused_recs[rng.integers(len(fused_recs))]
        if abs(a[0] - b_[0]) < 100:
            continue
        for j, nm in ((4, "сплав"), (5, "сплав−среднее")):
            if a[j] is not None and b_[j] is not None:
                v = _cos(a[j], b_[j])
                if v is not None:
                    sdiff.setdefault(nm, []).append(v)
    print(f"{'величина':<16}{'та же':>9}{'разные':>9}{'РАЗЛИЧАЕТ':>12}{'пар':>10}")
    for nm in ("сплав", "сплав−среднее"):
        s, d = ssame.get(nm), sdiff.get(nm)
        if not s or not d:
            continue
        ms, md = float(np.median(s)), float(np.median(d))
        print(f"{nm:<16}{ms:>9.3f}{md:>9.3f}{ms - md:>12.3f}{len(s):>10}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
