"""scene_map_persist_probe — the driven MAP survives a restart.

The place/scene organ built itself every frame and was dropped on every reload (`_scene_views` was
never in the bundle). So the substrate re-woke amnesiac about every place it had learned — it could
drive a route a hundred times and still not recognise it on the next launch. Igor 07-23: wire it in,
the map outlives the reload.

Drive a capture → save the bundle → load into a FRESH runtime that never saw a frame → ask the
reader. It must answer «где я» / «что за поворотом» from the reloaded map, not silence.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/scene_map_persist_probe.py
"""
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_full")

_REC = None


def _drive(who, i):
    """Тело `who` на записи, доведённое до кадра `i` (каналы — запись, скорость читает глаз, поправки пишет
    этаж места), ⊕ второй глаз и широкий кадр — вход глаза. ⊗ Здесь стоял `_pos` — спидометр ⊕ компас
    записи, дары судьи (сняты 09-10: тело — человек, не машина)."""
    global _REC
    if _REC is None:
        from utils.recording import Recording
        _REC = Recording(os.path.basename(DATA))
    return {"body": _REC.body_of(who, i), "right": _REC.right(i), "wide": _REC.wide(i)}



def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime

    frames = np.load(fp, mmap_mode="r")
    n = min(len(frames), 900)

    # ── drive a runtime so the map builds itself ──
    rt = Runtime(auto_load=False)
    for i in range(n):
        rt.feed_visual_field(np.asarray(frames[i], dtype=float), body=_drive(rt, i)["body"], frame_right=_REC.right(i), frame_wide=_REC.wide(i))
    before = rt.where_am_i()
    n_views = rt._places_core().n_wells
    n_edges = sum(1 for k in rt.substrate.belief_core._durable_edges if k[0].startswith("место:"))
    print(f"drove {n} frames → {n_views} places · {n_edges} succession edges")
    print(f"   where_am_i() before save: view={str(before.get('view'))[:24]}… "
          f"known={before.get('known')} ahead_conf={before.get('ahead_confidence')}\n")
    if n_views < 3:
        print("  INCONCLUSIVE — too few places learnt to test a map")
        return 1

    # ── save → load into a FRESH runtime that never saw a frame ──
    bundle = os.path.join(tempfile.mkdtemp(prefix="scenemap_"), "soul.json")
    rt.save(bundle)
    rt2 = Runtime(auto_load=False)
    print(f"   fresh runtime before load: has scene organ = "
          f"{getattr(rt2, '_places', None) is not None}")
    rt2.load(bundle)

    sv = getattr(rt2, "_places", None)
    n_views2 = sv.n_wells if sv is not None else 0
    n_edges2 = sum(1 for k in rt2.substrate.belief_core._durable_edges if k[0].startswith("место:"))
    print(f"   after load: {n_views2} places · {n_edges2} succession edges\n")

    w2 = rt2.where_am_i()

    # ── the map WORKS after reload: RE-DRIVE the route through the reloaded organ. A map that
    # RECOGNISES deepens its existing places; an amnesiac one lays the whole route AGAIN, so its
    # place count roughly DOUBLES. Control: a COLD runtime driven the same stretch lays them fresh. ──
    for i in range(n):
        rt2.see_place(np.asarray(frames[i], dtype=float), **_drive(rt2, i))
    after_redrive = rt2._places_core().n_wells

    cold = Runtime(auto_load=False)
    for i in range(n):
        cold.see_place(np.asarray(frames[i], dtype=float), **_drive(cold, i))
    cold_places = cold._places_core().n_wells

    # recognised ⇒ re-drive adds FEW new places (grows toward the cold count, not on top of the 24)
    grew = after_redrive - n_views2
    print(f"   re-drive of the reloaded map: {n_views2} → {after_redrive} places (+{grew})")
    print(f"   cold runtime, same drive:    0 → {cold_places} places (the from-scratch baseline)\n")

    print("=== verdict ===")
    kept_places = n_views2 >= max(3, int(0.8 * n_views))
    kept_edges = n_edges2 >= max(1, int(0.8 * n_edges))
    speaks = bool(w2.get("view"))
    # recognised: the re-drive did NOT re-lay the whole route (grew far less than a cold from-scratch)
    recognises = grew < 0.5 * cold_places
    print(f"   places survived reload : {n_views} → {n_views2} {'✓' if kept_places else '✗'}")
    print(f"   succession survived    : {n_edges} → {n_edges2} {'✓' if kept_edges else '✗'}")
    print(f"   reader speaks a place  : {'✓ ' + str(w2.get('view'))[:20] + '…' if speaks else '✗ silent'}")
    print(f"   map RECOGNISES on re-drive: +{grew} vs cold {cold_places} "
          f"{'✓ (deepens, does not re-lay)' if recognises else '✗ (re-lays — amnesiac)'}")
    ok = kept_places and kept_edges and speaks and recognises
    print(f"\n   {'PASS' if ok else 'FAIL'} — the driven map outlives the restart "
          f"(no re-drive needed to know where it is)")
    if not ok:
        print("   ⊗ the substrate still wakes amnesiac about places it had learned")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
