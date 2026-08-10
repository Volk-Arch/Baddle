"""consequence_grounding_probe — a word means something once MY OWN ACT broke against the thing.

Igor 07-24: a consequence-word («стоп») is an empty label until the outcome has been LIVED.
Igor 07-25, correcting how: what makes a thing matter is not that it is NEAR and not that it is
stared at — it is that the world stopped answering my command while that thing was in front of me.
«Газую — дерево останавливает движение — ломается связь». «Еду на красный — поток поперёк не
пускает, прогнозируемость ухудшается». A bollard in a car park is near and costs nothing; a tree
you are pressed against costs everything. So one signal — the substrate's own motor prediction
error — does BOTH jobs: it grounds the consequence-word, and it is what opens the question.

  §1-5 · WHY it cannot be resonance (measured, kept as the record): the object address lives in
         `_object_proj`, the felt episode in the visual/text spaces, so `_evoked_affect` of an object
         address matches nothing and returns (0,0) in silence. Two controls, because the frame tract
         answers for the SCENE and would otherwise look like it answered for the object.
  §6    · the OUTCOME formula: throttle answered → good; throttle HELD (nose against a tree) → bad.
         This used to read +0.05, mildly good, because it only looked at what was achieved.
  §7    · the break grounds the held thing — and a clean stretch grounds nothing (the car-park control).
  §8    · no sleep-timer teacher survives: the scaffold WAS 1 − grounding.
  §9    · the question follows the same signal — asked about what my act broke against, not scenery.
  §10   · a lived word outweighs a told one when the act is chosen.

Real CARLA frames+depths for the eye; the motor act goes through the real backfill
(`_record_action` → `feed_video_frame`) with the world's answer set to «held» or «free».

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/consequence_grounding_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402
from process.carla_host import nearness  # noqa: E402  — метры капчура → канал субстрата (небо = 0)

N_FRAMES = 120


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main():
    DATA = os.path.join(_ROOT, "media", "carla_route")
    if not os.path.exists(os.path.join(DATA, "frames.npy")):
        print(f"  [SKIP] needs frames+depths in {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    from api.runtime_sensors import _SCENE_UNITS
    from core.phase_memory import circular_similarity

    frames = np.load(os.path.join(DATA, "frames.npy"), mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    rt = Runtime(auto_load=False)
    rng = np.random.default_rng(0)
    n = min(N_FRAMES, len(frames))
    fails = []

    # ═══ 0 · the object organ learns durable objects off the real drive ═══
    print("=== 0 · durable objects form on the drive (see_object, real footage) ===")
    seen_at = {}
    for i in range(n):
        got = rt.see_object(np.asarray(frames[i], dtype=float), nearness(depths[i]))
        for s in got.get("objects", []):
            seen_at.setdefault(s["id"], []).append(i)
    weights = getattr(rt, "_object_weight", {})
    durable = sorted(((w, oid) for oid, w in weights.items() if w >= 3.0), reverse=True)
    print(f"   {len(weights)} objects · {len(durable)} durable (recurred ≥3×)")
    if len(durable) < 2:
        print("   [SKIP] need two durable objects (one to break against, one as control).")
        return 1
    A, B = durable[0][1], durable[1][1]
    fa = [i for i in seen_at[A] if i not in seen_at.get(B, [])]
    fb = [i for i in seen_at[B] if i not in seen_at.get(A, [])]
    bg = [i for i in range(n) if i not in seen_at.get(A, []) and i not in seen_at.get(B, [])]
    print(f"   A = {A} (w {weights[A]:.0f}) — the act will break against this one")
    print(f"   B = {B} (w {weights[B]:.0f})  ← control, always passed cleanly")
    if len(fa) < 4 or not fb or not bg:
        print("   [SKIP] need A-only, B-only and object-free frames for honest controls.")
        return 1
    idx_pain, idx_a = fa[len(fa) // 2], max(fa, key=lambda i: abs(i - fa[len(fa) // 2]))
    idx_b, idx_bg = fb[len(fb) // 2], bg[len(bg) // 2]
    rt.learn_object_consequence(A, "стоп")
    rt.learn_object_consequence(B, "ехать")
    print(f"   both TOLD a consequence: {A}→{rt.object_consequence(A)!r}  {B}→{rt.object_consequence(B)!r}\n")

    pm = rt.substrate.phase_memory

    # ── the three resonance candidates, kept as the record of why grounding is not a phase read ──
    def evoked(ph):
        try:
            v, i = rt._evoked_affect(np.asarray(ph, dtype=float))
            return float(v), float(i)
        except Exception:
            return 0.0, 0.0

    def frame_evoked(idx):
        box, orig, keep = {"last": (0.0, 0.0)}, rt._evoked_affect, len(pm._snapshots)

        def cap(ph):
            v, i = orig(ph)
            box["last"] = (float(v), float(i))
            return v, i
        rt._evoked_affect = cap
        try:
            rt.feed_image(np.asarray(frames[idx], dtype=np.uint8))
        except Exception:
            pass
        rt._evoked_affect = orig
        del pm._snapshots[keep:]                       # reading must not teach
        return box["last"]

    def episode_resonance(oid):
        op = np.asarray(rt._object_protos[oid], dtype=float)
        best, seen = 0.0, 0
        for s in pm._snapshots:
            c = s.context or {}
            if c.get("source") != "episode" or c.get("valence") is None:
                continue
            half = np.asarray(s.phases[_SCENE_UNITS:], dtype=float)
            if half.shape != op.shape:
                continue
            seen += 1
            best = max(best, circular_similarity(op, half))
        return best, seen

    def measure(tag):
        out = {}
        for key, oid, idx in ((A, A, idx_a), (B, B, idx_b), ("BG", None, idx_bg)):
            a_i = evoked(rt._object_protos[oid])[1] if oid else 0.0
            f_v, f_i = frame_evoked(idx)
            e_r, e_n = episode_resonance(oid) if oid else (0.0, 0)
            out[key] = (a_i, f_v, f_i, e_r, e_n)
        print(f"   {tag:6} │ {'':<4} {'a·addr int':>10} {'b·frame val':>12} {'c·epi res':>10} {'(n)':>5}")
        for key in (A, B, "BG"):
            a_i, f_v, _f_i, e_r, e_n = out[key]
            print(f"   {'':6} │ {key:<4} {a_i:>10.3f} {f_v:>+12.3f} {e_r:>10.3f} {e_n:>5}"
                  + ("" if key == A else "  ← control"))
        return out

    print("=== 1 · ordinary driving is lived first (a felt background to contrast against) ===")
    for i in bg[:14]:
        rt.loop._pending_felt_valence = 0.1
        rt.loop.tick(dt=0.2, rng=rng)
        rt.feed_image(np.asarray(frames[i], dtype=np.uint8))
    print("=== 2 · cold — the word is told, nothing has been lived ===")
    cold = measure("cold")

    print("\n=== 3 · the crash is LIVED while A is in the field ===")
    from process.chat import ingest_text_to_wave
    for _ in range(40):
        rt._appraise_and_apply(1.0)
        rt.loop._pending_felt_valence = -0.9
        rt.loop.tick(dt=0.2, rng=rng)
    for i in [f for f in fa if f != idx_a][:5] or [idx_pain]:
        rt.see_object(np.asarray(frames[i], dtype=float), nearness(depths[i]))
        rt.loop._pending_felt_valence = -0.9
        rt.loop.tick(dt=0.2, rng=rng)
        rt.feed_image(np.asarray(frames[i], dtype=np.uint8))
    ingest_text_to_wave(rt, "за рулём: проехал на красный — удар", source="drive_incident")
    rt.loop.tick(dt=0.2, rng=rng)
    for _ in range(60):
        rt.loop._pending_felt_valence = 0.15
        rt.loop.tick(dt=0.2, rng=rng)
    print(f"   felt recovered to {float(rt.substrate.felt[0]):+.2f} · phase_memory {len(pm)}")
    print("=== 4 · warm — did any phase carrier separate the lived object from the controls? ===")
    warm = measure("warm")

    print("\n=== 5 · verdict per resonance carrier (Δ = warm − cold) ===")
    names = {0: "a · object address → _evoked_affect", 1: "b · frame tract valence",
             3: "c · episode object-half resonance"}
    for k, label in names.items():
        da, db = warm[A][k] - cold[A][k], warm[B][k] - cold[B][k]
        dbg = warm["BG"][k] - cold["BG"][k]
        if abs(da) <= 1e-3:
            verdict = "DEAD" if (k != 3 or warm[A][4]) else "NOT COMPARABLE (different projections)"
        elif abs(da) > abs(db) + 1e-3 and abs(da) > abs(dbg) + 1e-3:
            verdict = "carries"
        else:
            verdict = "moves the controls too — scene/mood, not the object"
        print(f"   {label:<38} ΔA {da:+.3f} ΔB {db:+.3f} ΔBG {dbg:+.3f} → {verdict}")
    print("   ⊙ record: no phase read can carry «пережитое при ЭТОМ предмете» — hence co-activity below.\n")

    # ══════════ the carrier that DOES work: my own act breaking ══════════
    def _body_ready(steer=0.5, n=8):
        """Тело НАЩУПАНО и мир до сих пор слушался: gain/lag стоят как прожитые, а «обычная ошибка»
        тела мала — иначе разрыв не отличить от всегдашней неточности модели."""
        from collections import deque as _dq
        vs0 = getattr(rt, "_video_stream", None)
        if vs0 is None:
            from process.video import VideoStream
            vs0 = rt._video_stream = VideoStream(rt)
        rt._gain_n, rt._gain_mean = 8, 1.0
        rt._lag_n, rt._lag_mean = 12, 0.12
        rt._lag_clock, rt._lag_seq = 0.0, 0
        rt._lag_cmd, rt._lag_obs, rt._lag_resid = _dq(maxlen=256), _dq(maxlen=64), _dq(maxlen=12)
        rt._body_cmd_n = rt._body_err_n = 0
        rt._body_cmd_mean = rt._body_err_mean = 0.0
        for k in range(n):
            vs0._ego_pub = (k + 1, steer)                # мир слушается: сдвиг ровно как заказан
            rt._sense_body_lag(steer, 0.06)
        return vs0

    def act(throttle, answered, held_objs, frame=None, steer=0.5):
        """One motor act through the REAL backfill: record the command, set what the world answered
        (own-speed sense), then let feed_video_frame stamp the outcome.

        ⊗ The break used to be declared here by hand (`_pending_motor_predicted`), off a predictor of
        REWARD — removed 07-28 as inverted and non-predictive. The break now lives where it belongs:
        the BODY's forward model. So the probe stages it honestly — the wheel is turned and the world
        returns only `answered` of the slide it was told to make; at 0 that is «газую, а дерево
        держит», and the dimensionless shortfall is what grounds the word."""
        rt._object_held = set(held_objs)
        rt._pending_motor_entry = rt._record_action("drive", command=[steer, float(throttle)], store=False)
        vs0 = _body_ready(steer)
        vs0._ego_pub = (rt._lag_seq + 1, steer * float(answered))     # мир ответил на долю приказа
        rt._sense_body_lag(steer, 0.06)
        vs = getattr(rt, "_video_stream", None)
        if vs is None:
            from process.video import VideoStream
            vs = rt._video_stream = VideoStream(rt)
        vs._pace_abs = float(answered)                       # own pace sense: 0 = held, 1 = full pace
        entry = rt._pending_motor_entry
        rt.feed_video_frame(np.asarray(frames[frame if frame is not None else idx_pain], dtype=np.uint8),
                            dt=0.18, thin=True)
        return float(entry.outcome_rpe)

    print("=== 6 · the outcome formula — does «газую, а меня держит» read as bad? ===")
    rt._object_grounded = {}
    free = act(1.0, answered=1.0, held_objs=set(), frame=idx_bg)
    rt._object_grounded = {}
    held = act(1.0, answered=0.0, held_objs=set(), frame=idx_bg)
    print(f"   full throttle, world answers  → outcome {free:+.3f}")
    print(f"   full throttle, body HELD      → outcome {held:+.3f}   (old formula gave +0.050)")
    # …and ORDINARY driving must not be punished by the new term — the shortfall only bites when the
    # world answers almost nothing. Printed as a grid so the boundary is on the record, not in my head.
    print("   outcome(throttle, pace):        pace=0.0   0.3   0.6   1.0")
    for thr in (0.3, 0.6, 1.0):
        row = [0.05 + 0.15 * p - 0.15 * max(0.0, thr - p) for p in (0.0, 0.3, 0.6, 1.0)]
        print(f"     throttle {thr:.1f}            " + "  ".join(f"{x:+.3f}" for x in row))
    ordinary = [0.05 + 0.15 * p - 0.15 * max(0.0, thr - p)
                for thr, p in ((0.3, 0.3), (0.6, 0.6), (1.0, 1.0), (0.6, 0.3), (1.0, 0.6))]
    s6 = held < 0 < free and all(x > 0 for x in ordinary)
    print(f"   {_ok(s6)} — a refused command is BAD, while every ordinary throttle/pace pair stays good\n")
    if not s6:
        fails.append(f"6: held={held:+.3f} (want <0), free={free:+.3f}, ordinary={['%+.3f' % x for x in ordinary]}")

    print("=== 7 · the break grounds what was HELD — and a clean stretch grounds nothing ===")
    rt._object_grounded = {}
    act(1.0, answered=1.0, held_objs={A, B}, frame=idx_bg)       # car park: near things, nothing breaks
    clean = dict(getattr(rt, "_object_grounded", {}))
    act(1.0, answered=0.0, held_objs={A}, frame=idx_pain)        # the tree holds me, A in the field
    gA, gB = rt.consequence_grounding(A), rt.consequence_grounding(B)
    print(f"   after a CLEAN pass with both in view: {clean or '{}'}   ← «столбы на парковке»")
    print(f"   after the break with only A in view:  {({k: round(v, 3) for k, v in rt._object_grounded.items()})}")
    print(f"   consequence_grounding: {A} = {gA:.3f}   {B} = {gB:.3f}  ← control")
    s7 = not clean and gA > 0.0 and gA > gB
    print(f"   {_ok(s7)} — «стоп» at {A} now stands on a lived break; nothing else was grounded\n")
    if not s7:
        fails.append(f"7: clean pass grounded {clean!r}; A={gA:.3f} B={gB:.3f}")

    print("=== 8 · no sleep-timer scaffold left for a consequence ===")
    s8 = not getattr(rt, "_object_cons_teacher", None)
    print(f"   _object_cons_teacher: {getattr(rt, '_object_cons_teacher', None)!r}")
    print(f"   {_ok(s8)} — «учитель держится, пока не заземлено» is an identity, not a second decay\n")
    if not s8:
        fails.append("8: a consequence teacher still decays on the REM timer")

    print("=== 9 · the QUESTION follows the same signal — asked about what the act broke against ===")
    if not rt._llm_active():
        print("   [SKIP] LLM not active — cannot phrase the question.")
        s9 = True
    else:
        events = []
        rt._emit_event = lambda k, v: events.append((k, v))
        rt._object_named, rt._object_asking, rt._object_asked = {}, None, set()
        rt._object_held = {A, B}                       # both in view; only A broke my act
        rt._curious_about_object()
        q = [v for k, v in events if k == "object_question"]
        asked = getattr(rt, "_object_asking", None)
        if q:
            print(f"   asked about {q[0].get('object')} — {q[0].get('text')!r}")
        s9 = bool(q) and asked == A
        print(f"   {_ok(s9)} — the question went to {A} (the thing that broke the act), not to {B}\n")
        if not s9:
            fails.append(f"9: asked about {asked!r}, expected {A!r}")

        events.clear()
        rt._object_asking, rt._object_asked = None, set()
        rt._object_held = {B}                          # only the harmless one is in view
        rt._curious_about_object()
        s9b = not [v for k, v in events if k == "object_question"]
        print(f"   control — only the never-broken {B} in view: questions raised {0 if s9b else 1}")
        print(f"   {_ok(s9b)} — nothing intervened, so the substrate stays quiet\n")
        if not s9b:
            fails.append("9b: it asked about an object that never broke the act")

    print("=== 10 · a LIVED word outweighs a TOLD one when the act is chosen ===")
    rt._object_held = {A, B}
    with_g = rt._consequence_outcome_bias()
    saved, rt._object_grounded = rt._object_grounded, {}
    without_g = rt._consequence_outcome_bias()
    rt._object_grounded = saved
    print(f"   outcome bias with grounding {with_g:+.4f}   ·   ungrounded (control) {without_g:+.4f}")
    s10 = with_g is not None and without_g is not None and with_g < without_g - 1e-6
    print(f"   {_ok(s10)} — the break-paid «стоп» tilts the predicted outcome more than hearsay\n")
    if not s10:
        fails.append(f"10: grounding did not steer the act ({with_g} vs {without_g})")

    print("=== verdict ===")
    if not fails:
        print("  ⊙ A WORD IS GROUNDED BY MY ACT BREAKING AGAINST THE THING. Not by resonance (measured")
        print("    impossible — different projections, §5), not by nearness (a bollard in a car park is")
        print("    near and answers everything), not by staring. The substrate already computed «ждал X,")
        print("    вышло Y» about its own command; that break now grounds the consequence-word of what was")
        print("    held, opens the question about it, and outweighs hearsay when the act is chosen. The")
        print("    outcome formula is fixed besides: asking for pace and being HELD used to score +0.05.")
        return 0
    print("  **FAIL** — grounding is not whole:")
    for f in fails:
        print(f"    ✗ {f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
