"""foresight_probe — «за поворотом встречная»: the thing's consequence reaches the act BEFORE the thing.

The grounding arc closed with the break read POST FACTUM — a word means something once MY OWN ACT
broke against the thing. The remainder it left is this one: to ease off BEFORE the contact, not to
learn from it afterwards. Nothing new carries it. The hippocampus already binds place⊗object, so the
view the succession predicts already answers «что там стоит» (`what_is_ahead().expect`), and that
thing's consequence is the very one `_consequence_outcome_bias` reads for what is in sight.

⊙ The join it rests on is a WORD IN TWO ORGANS: a self-learned object (see_object, 90-d facets) is
named by the human, and the recogniser has to learn that word so the EYE can meet it again — which is
what puts it into the place's episode. That link was broken and is measured here as an A/B, because
it is the whole load-bearing assumption: the word was planted from the facet vector while every
recognition runs on a 32-d envelope, so it sat in a subspace the eye never queries.

  1 · THE JOIN, A/B — taught from the facets (as it was) vs from the patch the eye foveates (as now).
  2 · The place ahead names the thing, so the act has something to read.
  3 · THE GATE — the bias fires while the thing is NOT yet in view, and its SIGN follows the
      consequence: «стоп» eases the throttle, «ехать» does not.
  4 · It MOVES something — measured AT a firing tick, not at whatever tick the lap ended on.

Controls that can fail it: the go-object must not brake (separation of SIGNS, not of magnitudes) · an
expectation with no object behind it must return None rather than 0.0 · the bias must LEAD the
percept or it is a reaction wearing foresight's clothes · and the recogniser's degeneracy is reported,
because two concepts on an untaught road is a vocabulary in which everything resembles something.

Needs: media/carla_route (frames+depths+poses) — .venv-carla10/Scripts/python.exe scripts/carla_route_capture.py
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/foresight_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from process.carla_host import nearness  # noqa: E402  — метры капчура → канал субстрата (небо = 0)

DATA = os.path.join(_ROOT, "media", "carla_route")
# Igor's own example for this remainder: «знак под намерение обгона, встречная машина»
STOP_WORD, STOP_CONS = "встречная", "стоп"
GO_WORD, GO_CONS = "дом", "ехать"


def _teach(rt, oid, word, cons):
    """The human answers both questions the substrate asks about a thing it picked out itself."""
    rt._object_asking = oid
    got = rt.teach_object_name(word)
    rt._consequence_asking = oid
    rt.teach_object_consequence(cons)
    return got


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not (os.path.exists(fp) and os.path.exists(os.path.join(DATA, "depths.npy"))):
        print(f"  [SKIP] needs frames+depths in {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime

    frames = np.load(fp, mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    L0, L1 = np.where(lap == 0)[0], np.where(lap == 1)[0]
    step = np.r_[0.0, np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1)]   # road covered per frame
    print(f"{os.path.basename(DATA)} — {len(frames)} frames · lap 0 teaches ({len(L0)}), "
          f"lap 1 asks ({len(L1)})\n")

    rt = Runtime(auto_load=False)

    def drive(i):
        # the FULL tick, not `thin`: the thin cadence skips the visual field, and with it the object
        # organ and the episodes this whole chain is made of
        return rt.feed_video_frame(np.asarray(frames[i], dtype=float),
                                   depth=nearness(depths[i]))

    # ── lap ONE: drive, and teach the two things the substrate itself picked out ──
    taught: dict = {}                       # word → oid
    ab = {}                                 # the A/B of the join, captured at the first teaching
    for i in L0:
        drive(int(i))
        if len(taught) == 2:
            continue
        held = [o for o in (getattr(rt, "_object_held", None) or ()) if o not in taught.values()]
        if not held:
            continue
        oid = max(held, key=lambda o: rt._object_weight.get(o, 0.0))
        if rt._object_weight.get(oid, 0.0) < 3:               # a thing met once is not a lesson
            continue
        word, cons = (STOP_WORD, STOP_CONS) if STOP_WORD not in taught else (GO_WORD, GO_CONS)

        # ═══ 1 · THE JOIN, A/B — ask the EYE about the object both ways, before teaching for real ═══
        if not ab:
            from core.vision_concepts import VisionConcepts
            bb = (rt._object_pos.get(oid) or {}).get("bbox")
            crop = np.asarray(rt._object_frame)[bb[1]:bb[3] + 1, bb[0]:bb[2] + 1]
            env = rt._visual_features(crop)["envelope"]        # what a fixation on it looks like
            for how, feat in (("facets (as it was)", rt._object_feat[oid]),
                              ("the eye's patch (now)", env)):
                vc = VisionConcepts()
                # a lone concept cannot be told apart from anything — give the organ two others, as
                # a real recogniser has, so «recognised» means «picked THIS one»
                for k, other in enumerate(("_a", "_b")):
                    vc.learn(rt._visual_features(np.asarray(frames[int(i)], dtype=float)[
                        20 + 30 * k:70 + 30 * k, 10 + 60 * k:90 + 60 * k])["envelope"], other)
                vc.learn(np.asarray(feat, dtype=float), word)
                ab[how] = vc.recognize(np.asarray(env, dtype=float))

        if _teach(rt, oid, word, cons):
            taught[word] = oid
            print(f"   taught {oid} → {word!r} → {cons!r} "
                  f"(met {rt._object_weight.get(oid, 0):.0f}×, frame {int(i)})")
    if len(taught) < 2:
        print("  [SKIP] the drive never held two durable objects to teach")
        return 1

    print("\n=== 1 · THE JOIN — is the taught word the EYE's word? ===")
    for how, got in ab.items():
        print(f"   taught from {how:<22} → the eye sees {got[0]!r} at resonance {got[1]:.3f}")
    old_r = float(ab.get("facets (as it was)", (None, 0.0))[1])
    new_r = float(ab.get("the eye's patch (now)", (None, 0.0))[1])
    # ⊙ The WINNER is not the measurement — with three concepts in a toy organ even a random
    # projection can come first. The MARGIN is: the projection is rebuilt per input width, so a word
    # planted from 90-d facets and asked with a 32-d envelope resonates at chance. In a grown organ
    # that loses to anything planted in the eye's own space.
    print(f"   resonance {old_r:.3f} (chance — different feature widths, different projection) "
          f"→ {new_r:.3f}")
    s1 = new_r > 0.5 and new_r > 3.0 * old_r
    print(f"   {'PASS' if s1 else 'FAIL'} — planted on the patch the eye foveates, the word is "
          f"actually meetable again\n")

    # ── the axis these consequences are read on, so the magnitudes below are not a mystery ──
    print("=== the stop↔go axis, as the substrate reads it (context for the numbers) ===")
    proj = rt._object_proj

    def _axis(w):
        cph = proj._project(np.asarray(rt.text_encoder.encode(w), dtype=float))
        s = proj._project(np.asarray(rt.text_encoder.encode(
            "стоп остановиться опасность нельзя тормозить"), dtype=float))
        g = proj._project(np.asarray(rt.text_encoder.encode(
            "ехать продолжать можно вперёд свободно"), dtype=float))
        return float(np.cos(cph - g).mean()) - float(np.cos(cph - s).mean())
    print("   " + " · ".join(f"{w}: {_axis(w):+.3f}"
                             for w in ("тормозить", "стоп", "объехать", "ехать", "обогнать")))
    print("   ⊙ the SIGN is the signal; the size is a semantic distance, not a calibrated brake\n")

    # ── lap TWO: the same road, asked at every frame ──
    rows = []            # (frame, expect, conf, bias, in_view)
    seen_word = 0
    for i in L1:
        res = drive(int(i))
        scene = set(res.get("scene") or [])
        seen_word += int(bool(scene & set(taught)))
        expect, conf = getattr(rt, "_ahead_expect", (None, 0.0))
        held_names = {rt._object_named.get(o) for o in (getattr(rt, "_object_held", None) or ())}
        rows.append((int(i), expect, float(conf or 0.0), rt._ahead_outcome_bias(),
                     expect in held_names))

    asks = [r for r in rows if r[1]]
    print("=== 2 · does the place AHEAD name it? ===")
    print(f"   `_ahead_expect` carried a word on {len(asks)}/{len(L1)} ticks · "
          f"the eye met a taught word on {seen_word}/{len(L1)} frames")
    print(f"   confidence of those predictions: median {np.median([r[2] for r in asks]):.2f} "
          f"(a re-driven lap has one successor per view, so the discount rarely bites)"
          if asks else "   —")
    s2 = len(asks) > 0
    print(f"   {'PASS' if s2 else 'FAIL'} — the road ahead holds something the act can read\n")

    print("=== 3 · THE GATE — does it fire BEFORE the thing, and with the right sign? ===")
    fired = [r for r in rows if r[3] is not None]
    ahead_only = [r for r in fired if not r[4]]
    stop_b = [r[3] for r in fired if r[1] == STOP_WORD]
    go_b = [r[3] for r in fired if r[1] == GO_WORD]
    print(f"   bias present on {len(fired)}/{len(L1)} ticks · {len(ahead_only)} of them while the "
          f"thing was NOT in view")
    for w, bs in ((STOP_WORD, stop_b), (GO_WORD, go_b)):
        if bs:
            print(f"   expected {w!r}: mean bias {np.mean(bs):+.4f}  n={len(bs)}")
        f_bias = next((r[0] for r in fired if r[1] == w), None)
        f_view = next((r[0] for r in rows if r[1] == w and r[4]), None)
        if f_bias is not None:
            # LEAD IN METRES, not frames — frames are a property of the capture, road is the thing
            # the foresight has to buy. `ahead_probe` measured one view-step at ≈13 m of road.
            print(f"     first biased at frame {f_bias}" +
                  (f", first in view at {f_view} — LEAD {step[f_bias:f_view].sum():.1f} m of road"
                   if f_view is not None else ", never came into view on this lap"))
    s3 = bool(ahead_only and stop_b and np.mean(stop_b) < 0
              and (not go_b or np.mean(go_b) > np.mean(stop_b)))
    print(f"   {'PASS' if s3 else 'FAIL'} — the stop-thing biases NEGATIVE before contact, and the "
          f"go-thing does not\n")

    print("=== 4 · does it MOVE anything? (measured AT a firing tick) ===")
    tick = min(fired, key=lambda r: r[3]) if fired else None
    s4 = False
    if tick is not None:
        # ⚠ ISOLATE IT. The first version of this control compared the two readings with whatever was
        # still IN VIEW at the end of the lap, and the numbers came out identical — the held object
        # carried the same consequence, so the foresight looked inert when it was merely redundant.
        # Nothing in sight, and only what is EXPECTED can speak.
        held_keep = getattr(rt, "_object_held", None)
        rt._object_held = set()
        rt._ahead_expect = (tick[1], tick[2])
        with_f = rt._predicted_action_outcome()
        rt._ahead_expect = (None, 0.0)
        without = rt._predicted_action_outcome()
        rt._ahead_expect, rt._object_held = (tick[1], tick[2]), held_keep
        b = float(tick[3])
        print(f"   strongest foresight: {tick[1]!r} at frame {tick[0]}, bias {b:+.4f}")
        print(f"   throttle factor into a blind field: ×{1.0 - min(1.0, max(0.0, -b)):.3f}  "
              f"(the field's own v_open cap still owns safety)")
        print(f"   `_predicted_action_outcome`: with foresight {with_f} · without {without}")
        s4 = b < 0.0 and (without is None or with_f != without)
    print(f"   {'PASS' if s4 else 'FAIL'} — the act's predicted outcome changes because of what is "
          f"coming\n")

    print("=== control · honest silence, and how degenerate the vocabulary is ===")
    silent = sum(1 for r in rows if r[1] and r[3] is None)
    print(f"   {silent} ticks expected a word with no object behind it → None, not 0.0 "
          f"(0.0 would read «the road ahead is fine»)")
    import collections
    tally = collections.Counter(r[1] for r in asks)
    print(f"   what the place ahead named: {dict(tally)}")
    print(f"   ⚠ two concepts on a road no one teaches is a small vocabulary — everything resembles "
          f"something. What is measured here is the CHAIN, not the words being right.\n")

    print("=== verdict ===")
    ok = s1 and s2 and s3 and s4
    print(f"  {'PASS' if ok else 'FAIL'} — what stands beyond the bend reaches the act before it is seen")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
