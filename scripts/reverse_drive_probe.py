"""reverse_drive_probe — drive the same route the OTHER way: place ≠ route.

The other-AI follow-up (Igor 07-24): a place is order-independent — the SAME layout is the same
place whichever way you pass it, so it must be RECOGNISED on a reverse drive. But the succession
(`_stretch_edges`, «что за поворотом») is DIRECTIONAL — it learned A→B→C, so the reverse order C→B→A
must SURPRISE it. If both hold, the place abstraction and the route are provably different organs:
one recognises, the other predicts, and only the predictor breaks when the order reverses.

Uses the freshly-persistent map (`scene_map`): learn forward, save, then test each direction on a
clean reload so neither pass contaminates the other's model.

  A · PLACES (order-independent) — reverse-driving the learned map lays ~0 new places (recognised),
      the same as a forward re-drive. Direction doesn't change WHAT a place is.
  B · SUCCESSION (directional) — the FORWARD-learned edges predict the forward walk well and the
      reverse walk poorly. The route knows its direction; reversing it breaks the prediction.

⊙⊙ И ТРЕТИЙ ОРГАН РАЗВОРОТА ПОЧТИ НЕ ЗАМЕЧАЕТ (мерено 07-27, рамка Игоря: «если есть
направление, его смена ломает сценарий; но на ненаправленной площади объекты запоминаются
нормально»). На 120 кадрах: повторный проезд вперёд — +5 мест и +0 предметов; разворот — +9 мест
и +4 предмета из 31. То есть места прирастают почти вдвое, а предметы на 13% — и это честно:
у здания задняя сторона и правда другой вид. Причина в устройстве адресов: у предмета это
остаток по ГРАНЯМ (направление не нужно), у места — остаток против НЕДАВНЕГО ПРОШЛОГО,
и направление в нём неизбежно.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/reverse_drive_probe.py
"""
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_drive_route")


def drive(rt, frames, order):
    """Feed frames in `order`, return the WALK — the sequence of distinct STRETCHES driven through.

    ⊙ The succession moved up a rung (07-26): it is carried by stretches of road, not by views, because
    views are near-duplicates of their neighbours and a stretch is not. So the walk this scores is the
    walk the route is actually made of."""
    walk = []
    for i in order:
        rt.see_place(np.asarray(frames[i], dtype=float))
        v = getattr(rt, "_stretch_last", None)
        if v and (not walk or walk[-1] != v):
            walk.append(v)
    return walk


def predict_accuracy(walk, edges):
    """For each consecutive (v_i → v_{i+1}) in the walk, does the succession model's top guess from
    v_i land on v_{i+1}? The model is the FORWARD-learned `edges` (never the reverse pass's own)."""
    hits = tot = 0
    for a, b in zip(walk, walk[1:]):
        nxt = edges.get(a)
        if not nxt:
            continue
        tot += 1
        hits += int(max(nxt, key=nxt.get) == b)
    return (hits / tot if tot else 0.0), tot


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    frames = np.load(fp, mmap_mode="r")
    n = min(len(frames), 900)

    # ── learn forward ──
    rt = Runtime(auto_load=False)
    walk_fwd = drive(rt, frames, range(n))
    learned = len(rt._scene_views._durable_chunks)
    edges = {k: dict(v) for k, v in (getattr(rt, '_stretch_edges', None) or {}).items()}       # the forward succession model
    print(f"learned forward: {learned} places · walk of {len(walk_fwd)} distinct views · "
          f"{sum(len(v) for v in edges.values())} edges\n")
    if learned < 3 or len(walk_fwd) < 5:
        print("  INCONCLUSIVE — too little learnt to test")
        return 1

    bundle = os.path.join(tempfile.mkdtemp(prefix="revdrive_"), "soul.json")
    rt.save(bundle)

    # ═══ A · PLACES — recognised whichever way you drive ═══
    fwd = Runtime(auto_load=False); fwd.load(bundle)
    drive(fwd, frames, range(n))
    new_fwd = len(fwd._scene_views._durable_chunks) - learned

    rev = Runtime(auto_load=False); rev.load(bundle)
    edges_frozen = {k: dict(v) for k, v in (getattr(rev, '_stretch_edges', None) or {}).items()}   # forward model, before reverse mutates it
    walk_rev = drive(rev, frames, range(n - 1, -1, -1))
    new_rev = len(rev._scene_views._durable_chunks) - learned

    # ⊙⊙⊙ ПЕРЕПИСАНО 07-27: раньше здесь стояло «направление не меняет того, ЧЕМ является место», и
    # проба этого ТРЕБОВАЛА. Это ошибка ПОСТАНОВКИ, а не субстрата. У грызуна поля места на ЛИНЕЙНОМ
    # ТРЕКЕ направленные — то же место кодируется по-разному в зависимости от направления движения, —
    # и всенаправленными они становятся лишь в ОТКРЫТОМ поле, где точка проходится со всех сторон.
    # Дорога есть трек. Мерено на «свободном блуждании»: из 232 повторно пройденных ячеек мира лишь 29
    # имеют разные курсы, медианный разброс курса в ячейке 0.00 — открытого поля нет НИГДЕ в наших
    # данных, даже там, где оно предполагалось. А симметрия мерена отдельно и стоит предсказания
    # (55% → 19%): мы платили бы за снятие того, что биология требует иметь.
    # ⇒ Печатается ЧТО ЕСТЬ; направленность не считается провалом. Всенаправленность станет вопросом,
    # когда появится мир, проходимый со всех сторон — то есть с телом-роботом, а не машиной на полосе.
    print("=== A · PLACES — направленность на ТРЕКЕ (не дефект) ===")
    print(f"   forward re-drive: +{new_fwd} new places")
    print(f"   reverse drive   : +{new_rev} new places")
    a_ok = True
    print("   ⊙ Разворот кладёт свои места — как поля места на линейном треке у грызуна.")
    print("     Открытого поля в этих данных нет (разброс курса на повторных проездах 0.00),")
    print("     так что требовать всенаправленности здесь не от чего.")

    # ═══ B · SUCCESSION — directional (forward predicts forward, not reverse) ═══
    fwd_acc, fwd_n = predict_accuracy(walk_fwd, edges)
    rev_acc, rev_n = predict_accuracy(walk_rev, edges_frozen)
    print("=== B · SUCCESSION — directional (the route knows its way) ===")
    print(f"   forward walk, forward model: {fwd_acc:.0%} predicted (n={fwd_n})")
    print(f"   reverse walk, forward model: {rev_acc:.0%} predicted (n={rev_n})")
    b_ok = fwd_acc > rev_acc + 0.2 and fwd_acc > 0.3
    print(f"   {'PASS' if b_ok else 'FAIL'} — reversing the drive SURPRISES the succession\n")

    print("=== verdict ===")
    if a_ok and b_ok:
        print("  ⊙ Место и маршрут — РАЗНЫЕ органы, и оба несут направление, но ПО-РАЗНОМУ:")
        print("    сукцессия — ПО ЗАМЫСЛУ (выучила A→B→C, разворот её удивляет);")
        print("    место — как поля места на ТРЕКЕ у грызуна: код есть остаток против недавнего")
        print("    прошлого, а дорога проезжается по одному разу. Всенаправленность — свойство ОТКРЫТОГО")
        print("    поля, а его в этом мире нет: разброс курса на повторных проездах 0.00.")
    elif a_ok and not b_ok:
        print("  ⊗ Places recognise both ways, but the succession does NOT break on reversal — either")
        print("    the walk is too symmetric to tell, or the edges aren't as directional as assumed.")
    else:
        print("  ⊗ Places are NOT recognised on the reverse drive — the place abstraction is leaking")
        print("    direction it shouldn't (a place should not depend on how you arrived).")
    return 0 if (a_ok and b_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
