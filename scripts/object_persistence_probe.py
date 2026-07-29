"""object_persistence_probe — почему предмет не доживает до следующего кадра.

Под картой обнаружился рассыпанный вход (07-29): предметов в кадре 1-2, 10% кадров пусты, и в 37%
кадров с предыдущим кадром не совпадает НИ ОДИН предмет — при шаге записи около метра. Место есть
«компания, которую вещь держит»; при такой компании окно копит случайную выборку, а не состав.

Потеря может случиться на четырёх разных шагах, и это ЧЕТЫРЕ РАЗНЫЕ болезни:
  ① **не найдено** — сегментатор не выделил пятно (тогда чинить нечего выше);
  ② **гейт неизменности** — кадр признан статичным и не обрабатывался вовсе (`static`);
  ③ **найдено, но не узнано** — пятно есть, а идентичность рождается заново каждый кадр
     (`known=False` у почти всех) ⇒ болезнь та же, что была у места: пересчёт с нуля;
  ④ **адрес уплыл** — адрес считается как остаток против бегущего среднего `_object_facet_weather`;
     если среднее дрейфует, адрес ОДНОЙ И ТОЙ ЖЕ вещи дрейфует вместе с ним, и узнавание через
     сотню кадров невозможно по построению.

⊙ Трекер (`process.video.ObjectTracker`) — отдельный орган непрерывности (прототип ЕДЕТ с вещью,
идентичность = непрерывность цепочки), и `see_object` им НЕ пользуется: он живёт в `VideoStream` на
одном фовеальном объекте. Проба меряет, нужен ли он здесь, а не предполагает это.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/object_persistence_probe.py
     RT_SET=carla_drive_route .venv/Scripts/python.exe scripts/object_persistence_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_drive_route"))

from utils.determinism import pin  # noqa: E402

pin()


def main():
    from api.runtime import Runtime
    import process.video as _pv

    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] нет записи в {DATA}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    dpath = os.path.join(DATA, "depths.npy")
    depths = np.load(dpath, mmap_mode="r") if os.path.exists(dpath) else None
    n = int(os.environ.get("N_FRAMES", len(frames)))
    n = min(n, len(frames))
    print(f"кадров {n} · глубина {'есть' if depths is not None else 'НЕТ'}\n")

    # ── ① сколько пятен вообще находится: оборачиваю сегментатор, а не считаю свой ──
    seg_log: list = []
    ground_log: list = []
    _orig_seg = _pv._segment_objects

    def _seg(img, depth=None, *a, **k):
        ms = _orig_seg(img, depth, *a, **k)
        seg_log.append(len(ms) if ms else 0)
        # ⑤ ГДЕ ИМЕННО ТЕРЯЕТСЯ ФИГУРА. `_depth_segments` берёт фигурой то, что торчит над полом,
        # и только НИЖЕ строки горизонта `y0`: `mass[y0:] = excess > gate`. В городе выше этой
        # строки лежат здания, крыши и вывески — то есть ровно то, чем место и опознаётся. Считаю
        # ТЕМИ ЖЕ вызовами, что делает орган (`ground_domain`), а не своей копией.
        if depth is not None:
            try:
                from process.affordance_field import ground_domain
                d = np.asarray(depth, dtype=float)
                y0, _lower, excess, gate, _med = ground_domain(d)
                H = d.shape[0]
                below = np.zeros(d.shape, bool); below[y0:] = excess > gate
                whole = excess > gate
                biggest = max((int(np.asarray(m).sum()) for m in ms), default=0) / float(d.size)
                ground_log.append((y0 / max(1, H), float(below.mean()), float(whole.mean()), biggest))
            except Exception:
                pass
        return ms
    _pv._segment_objects = _seg

    rt = Runtime(auto_load=False)
    per_frame: list = []          # (масок, static, узнано, рождено, |окно|, перекрытие с прошлым)
    weather: list = []            # снимки бегущего среднего — дрейфует ли адресная база
    prev_held: set = set()
    for i in range(n):
        fr = np.asarray(frames[i], dtype=float)
        dp = np.asarray(depths[i], dtype=float) if depths is not None else None
        before_seg = len(seg_log)
        res = rt.see_object(fr, depth=dp)
        masks = seg_log[-1] if len(seg_log) > before_seg else 0
        seen = res.get("objects") or []
        known = sum(1 for s in seen if s.get("known"))
        held = {s["id"] for s in seen}
        u = len(prev_held | held)
        per_frame.append((masks, bool(res.get("static")), known, len(seen) - known,
                          len(held), (len(prev_held & held) / u) if u else float("nan")))
        prev_held = held
        fw = getattr(rt, "_object_facet_weather", None)
        if fw is not None and i % 25 == 0:
            weather.append(np.asarray(fw, dtype=float).copy())
    _pv._segment_objects = _orig_seg

    a = np.asarray([(m, float(s), k, nw, h) for m, s, k, nw, h, _o in per_frame], dtype=float)
    ov = np.asarray([o for *_r, o in per_frame], dtype=float)
    ov = ov[~np.isnan(ov)]
    masks, static, kn, nw, held_n = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    live = static < 0.5                       # кадры, которые ВООБЩЕ обрабатывались

    print("① НАХОДИТ ЛИ СЕГМЕНТАТОР")
    print(f"   масок на кадр: медиана {np.median(masks):.0f} · квартили"
          f" {np.percentile(masks, 25):.0f}/{np.percentile(masks, 75):.0f} · максимум {masks.max():.0f}")
    print(f"   кадров БЕЗ единой маски: {int((masks == 0).sum())} ({(masks == 0).mean():.0%})")

    print("\n② ГЕЙТ НЕИЗМЕННОСТИ")
    print(f"   кадров признано СТАТИЧНЫМИ (не обрабатывались): {int(static.sum())} ({static.mean():.0%})")

    print("\n③ УЗНАЁТ ЛИ — или рождает заново")
    tot_seen = float((kn + nw)[live].sum())
    print(f"   предметов предъявлено за прогон: {tot_seen:.0f} ·"
          f" УЗНАНО {kn[live].sum():.0f} ({kn[live].sum() / max(1.0, tot_seen):.0%}) ·"
          f" РОЖДЕНО заново {nw[live].sum():.0f} ({nw[live].sum() / max(1.0, tot_seen):.0%})")
    print(f"   всего идентичностей заведено: {len(getattr(rt, '_object_protos', None) or {})}")
    print(f"   перекрытие окна с прошлым кадром: медиана {np.median(ov):.2f} ·"
          f" кадров без единого общего предмета {int((ov == 0).sum())} ({(ov == 0).mean():.0%})")
    # ⚠ Доля «узнано» вырождена, если масок мало: узнавать нечего. Печатаю рядом, сколько пятен
    # доехало до сравнения — без этого «узнаёт 90%» и «предъявили одно пятно» неразличимы.
    print(f"   пятен доехало до сравнения на кадр (из найденных): медиана"
          f" {np.median((kn + nw)[live]):.0f} при медиане масок {np.median(masks[live]):.0f}")

    print("\n④ ПЛЫВЁТ ЛИ АДРЕСНАЯ БАЗА (`_object_facet_weather`)")
    if len(weather) >= 2:
        w0 = weather[0]
        cs = [float(np.dot(w0, w) / ((np.linalg.norm(w0) * np.linalg.norm(w)) + 1e-9)) for w in weather]
        step = [float(np.dot(weather[j - 1], weather[j])
                      / ((np.linalg.norm(weather[j - 1]) * np.linalg.norm(weather[j])) + 1e-9))
                for j in range(1, len(weather))]
        print(f"   косинус со СТАРТОВЫМ средним: {cs[-1]:.3f} через {25 * (len(weather) - 1)} кадров"
              f" (минимум по пути {min(cs):.3f})")
        print(f"   шаг за 25 кадров: медиана {np.median(step):.4f}")
        print(f"   → {'база СТОИТ — адрес вещи не уплывает от неё' if cs[-1] > 0.95 else 'база ПЛЫВЁТ — адрес одной и той же вещи дрейфует вместе с ней'}")
    else:
        print("   [SKIP] мало снимков")

    if ground_log:
        g = np.asarray(ground_log, dtype=float)
        print("\n⑤ ЧТО ОТРЕЗАНО ГОРИЗОНТОМ (фигура берётся только НИЖЕ строки y0)")
        # ⚠ `mass[y0:]` берёт строки ОТ y0 ВНИЗ ⇒ отброшены ВЕРХНИЕ y0 строк, а не нижние.
        print(f"   горизонт y0 стоит на {np.median(g[:, 0]):.0%} высоты кадра"
              f" ⇒ ВЕРХНИЕ {np.median(g[:, 0]):.0%} кадра в сегментацию не попадают")
        print(f"   масса «торчит над полом»: ниже горизонта {np.median(g[:, 1]):.1%} кадра ·"
              f" по ВСЕМУ кадру {np.median(g[:, 2]):.1%}")
        _lost = np.median(g[:, 2]) - np.median(g[:, 1])
        print(f"   → отброшено выше горизонта: {_lost:.1%} кадра"
              f" ({_lost / max(1e-9, np.median(g[:, 2])):.0%} всей фигуры)")
        print(f"   крупнейшая маска занимает {np.median(g[:, 3]):.1%} кадра (90-й"
              f" {np.percentile(g[:, 3], 90):.1%}) — {'СЛИПАНИЕ: город стал одним пятном' if np.percentile(g[:, 3], 90) > 0.25 else 'слипания нет'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
