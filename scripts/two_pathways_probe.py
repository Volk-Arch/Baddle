"""two_pathways_probe — ЧЕЙ это орган: что видит водительский сегментатор против того, что видит ГЛАЗ.

Найдено 07-29: объектный этаж карты голодает — 1 маска на кадр, 28% кадров пустые, 52% кадров не
делят с предыдущим ни одного предмета. Причина не в узнавании (узнаётся 95% предъявленного) и не в
дрейфе адреса (база стоит), а в том, что предъявлять нечего.

⊙⊙⊙ И причина этого — ЧУЖОЙ ОРГАН. `see_object` берёт фигуру у `_depth_segments`, а тот берёт
разделение фигуры и фона у `ground_domain` — органа ВОЖДЕНИЯ, отвечающего «куда я могу ехать». В нём
городские фасады исключены НАМЕРЕННО («sky and city facades stay excluded — neither grows»), потому
что для руля фасад не препятствие. Для «что определяет это место» фасад — это всё.

Рамка Игоря 07-29: «два сегментатора — грубый по всему полю даёт род места, фовеальный даёт детали»;
«суперточная система на супергрубых признаках»; «в первую очередь дать каждому органу правильную
работу». Фовеальный тракт в проекте ЕСТЬ и несёт непрерывность (`_select_gaze` → фовеа →
`ObjectTracker`: прототип ЕДЕТ с вещью, идентичность = непрерывность цепочки). Карта им не пользуется.

Проба гоняет ОДНУ запись через ОБА тракта и печатает то, из чего собирается место:
  · сколько вещей предъявлено на кадр;
  · ДЕРЖИТСЯ ЛИ вещь от кадра к кадру (та же идентичность подряд) — это и есть компания;
  · сколько идентичностей заведено за прогон (дешевизна хранения).
⚠ Оба тракта судятся ОДНОЙ меркой, и ни одна из них не про «красиво»: место есть состав окна, а окно
наполняется тем, что доживает до следующего кадра.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/two_pathways_probe.py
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


def _runs(ids):
    """Длины подряд идущих одинаковых идентичностей — «сколько кадров вещь прожила в глазу»."""
    out, cur, n = [], None, 0
    for k in ids:
        if k is not None and k == cur:
            n += 1
        else:
            if cur is not None:
                out.append(n)
            cur, n = k, 1
    if cur is not None:
        out.append(n)
    return np.asarray(out, dtype=float) if out else np.asarray([0.0])


def main():
    from process.video import VideoStream, _segment_objects

    # ⚠⚠ Глубина идёт КАНАЛОМ СУБСТРАТА (`utils/recording`), а не метрами капчура: на метрах
    # `ground_domain` не находит пола вовсе и небо слипается в маску на четверть кадра.
    from utils.recording import open_set
    _rec = open_set(n=int(os.environ.get("N_FRAMES", 400)))
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] нет записи в {DATA}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    dpath = os.path.join(DATA, "depths.npy")
    depths = np.load(dpath, mmap_mode="r") if os.path.exists(dpath) else None
    n = min(int(os.environ.get("N_FRAMES", 400)), len(frames))
    print(f"кадров {n} · глубина {'есть' if depths is not None else 'НЕТ'}\n")

    # ── A · ВОДИТЕЛЬСКИЙ ТРАКТ: то, чем карта питается сегодня ──────────────────────────────
    drv_counts, drv_over, prev_sig = [], [], None
    for i in range(n):
        _fk = ({k: v for k, v in _rec.feed_kwargs(i).items() if k in ('depth', 'frame_right')}
               if _rec is not None and _rec.has_depth else {})
        dp = _fk.get('depth')
        ms = _segment_objects(dp, out_hw=np.shape(dp)[:2]) if dp is not None else []
        drv_counts.append(len(ms) if ms else 0)
        # у пятен нет идентичности до узнавания, поэтому непрерывность меряю ПОЛОЖЕНИЕМ:
        # доля пятен этого кадра, у которых есть пятно прошлого кадра ближе 5% ширины
        sig = []
        for m in (ms or []):
            mm = np.asarray(m, dtype=bool)
            ys, xs = np.where(mm)
            if len(xs):
                sig.append((float(xs.mean()) / mm.shape[1], float(ys.mean()) / mm.shape[0]))
        if prev_sig is not None and sig and prev_sig:
            hit = sum(1 for c in sig
                      if min(abs(c[0] - p[0]) + abs(c[1] - p[1]) for p in prev_sig) < 0.05)
            drv_over.append(hit / len(sig))
        prev_sig = sig

    dc = np.asarray(drv_counts, dtype=float)
    do = np.asarray(drv_over, dtype=float) if drv_over else np.asarray([np.nan])
    print("A · ВОДИТЕЛЬСКИЙ ТРАКТ (`ground_domain` → `_depth_segments`) — вход карты СЕГОДНЯ")
    print(f"   пятен на кадр: медиана {np.median(dc):.0f} · кадров БЕЗ единого {int((dc == 0).sum())}"
          f" ({(dc == 0).mean():.0%})")
    print(f"   доля пятен, у которых есть предшественник рядом в прошлом кадре:"
          f" медиана {np.nanmedian(do):.2f}")

    # ⊙⊙⊙ И ТОГДА ГЛАВНЫЙ ВОПРОС ДРУГОЙ. Пятна ПРОСТРАНСТВЕННО непрерывны (предшественник рядом
    # почти всегда), а общих идентичностей между соседними кадрами нет в половине случаев. Значит
    # вещь не теряется — она ПЕРЕИМЕНОВЫВАЕТСЯ. «Узнано 95%» говорит лишь «срезонировало с каким-то
    # из прототипов выше бара», а не «с ТЕМ ЖЕ». Это ровно то, что докстринг трекера утверждает про
    # узнавание класса на реальном фоне: оно не мостит виды, мостит НЕПРЕРЫВНОСТЬ.
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    hops = same = 0
    prev_pos: dict = {}
    for i in range(n):
        fr = np.asarray(frames[i], dtype=float)
        _fk = ({k: v for k, v in _rec.feed_kwargs(i).items() if k in ('depth', 'frame_right')}
               if _rec is not None and _rec.has_depth else {})
        dp = _fk.get('depth')
        rt.see_object(fr, **_fk)
        pos = {}
        for s in (getattr(rt, "_object_last_seen", None) or ()):
            p = (getattr(rt, "_object_pos", None) or {}).get(s["id"])
            if p:
                pos[s["id"]] = (float(p["cx"]), float(p["cy"]))
        for oid, c in pos.items():
            if not prev_pos:
                continue
            near = min(prev_pos, key=lambda k: abs(prev_pos[k][0] - c[0]) + abs(prev_pos[k][1] - c[1]))
            d = abs(prev_pos[near][0] - c[0]) + abs(prev_pos[near][1] - c[1])
            if d < 0.05:                       # то же место в кадре ⇒ почти наверняка та же вещь
                if near == oid:
                    same += 1
                else:
                    hops += 1
        if pos:
            prev_pos = pos
    tot = same + hops
    print(f"   ⊙ ТА ЖЕ ВЕЩЬ НА ТОМ ЖЕ МЕСТЕ — тот же ли ей дан ИДЕНТИФИКАТОР: сохранён {same} из {tot}"
          f" ({same / max(1, tot):.0%}) · ПЕРЕИМЕНОВАН {hops} ({hops / max(1, tot):.0%})")
    print(f"   → {'идентичность держится' if same > 3 * max(1, hops) else 'ИДЕНТИЧНОСТЬ ПЕРЕСКАКИВАЕТ — вещь видят и узнают КАЖДЫЙ РАЗ ЗА ДРУГУЮ'}")

    # ── B · ФОВЕАЛЬНЫЙ ТРАКТ: взгляд + слежение (то, что уже построено и картой НЕ используется) ──
    vs = getattr(rt, "_video_stream", None) or VideoStream(rt)
    ids, news = [], 0
    for i in range(n):
        fr = np.asarray(frames[i], dtype=np.uint8)
        _fk = ({k: v for k, v in _rec.feed_kwargs(i).items() if k in ('depth', 'frame_right')}
               if _rec is not None and _rec.has_depth else {})
        dp = _fk.get('depth')
        try:
            vs.feed_frame(fr)
        except Exception as e:
            print(f"   [ERR] feed_frame упал на кадре {i}: {type(e).__name__}: {e}")
            break
        tk = getattr(vs, "_tracker", None)
        last = getattr(vs, "_last_object_id", None)
        if last is None and tk is not None and getattr(tk, "_last_seen", None):
            last = max(tk._last_seen, key=lambda k: tk._last_seen[k])
        ids.append(last)
    tk = getattr(vs, "_tracker", None)
    runs = _runs(ids)
    seen_n = sum(1 for k in ids if k is not None)
    print("\nB · ФОВЕАЛЬНЫЙ ТРАКТ (`_select_gaze` → фовеа → `ObjectTracker`, прототип ЕДЕТ)")
    print(f"   кадров с объектом в глазу: {seen_n} из {len(ids)} ({seen_n / max(1, len(ids)):.0%})")
    print(f"   вещь ДЕРЖИТСЯ подряд: медиана {np.median(runs):.0f} кадров ·"
          f" квартили {np.percentile(runs, 25):.0f}/{np.percentile(runs, 75):.0f} ·"
          f" максимум {runs.max():.0f}")
    print(f"   идентичностей в трекере сейчас: {len(getattr(tk, '_protos', None) or {})}"
          f" · различных за прогон: {len(set(k for k in ids if k is not None))}")

    print("\n⊙ ЧЕМ СОБИРАТЬ МЕСТО")
    print(f"   водительский: {np.median(dc):.0f} пятен/кадр, преемственность {np.nanmedian(do):.2f}")
    print(f"   фовеальный:   1 вещь/кадр, держится {np.median(runs):.0f} кадров подряд,"
          f" различных за прогон {len(set(k for k in ids if k is not None))}")
    # ⚠⚠ ДЛИТЕЛЬНОСТЬ БЕЗ РАЗЛИЧИМОСТИ — НЕ НЕПРЕРЫВНОСТЬ, А НЕРАЗЛИЧЕНИЕ. Первая версия этой
    # строки печатала «глаз даёт компанию» при ОДНОЙ идентичности на весь прогон: медиана пробега
    # равнялась длине записи просто потому, что всё было признано одной вещью. Та же болезнь, что
    # «один вид съел весь маршрут». Держаться и различать — два условия, и судить можно только по обоим.
    _uniq = len(set(k for k in ids if k is not None))
    if _uniq <= 1:
        print("   → ⊗ ГЛАЗ НЕ РАЗЛИЧАЕТ: одна идентичность на весь прогон — длительность здесь"
              " не непрерывность, а слипание")
    elif np.median(runs) >= 3:
        print("   → ГЛАЗ ДАЁТ КОМПАНИЮ — вещь и доживает до следующего кадра, и отличается от соседней")
    else:
        print("   → глаз тоже не даёт непрерывности — причина глубже обоих трактов")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
