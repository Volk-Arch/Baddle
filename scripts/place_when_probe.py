"""place_when_probe — «я был там, когда случилось X»: ЧТО несёт «когда», и на каком масштабе.

The naive answer is a join on `ts`, and Igor's correction is that the substrate does not know
time as a number — it runs TIME WAVES, and `TimeWaves.phases_at()` is a pure function of the
moment («time itself is the address», no storage). So the join has to be phase proximity in the
organ that owns «когда», not arithmetic on floats.

But the WINDOW PRINCIPLE decides which organ that is, and it decides it by SCALE: a process
cannot perceive an oscillation whose period exceeds its own memory, and the time organ's period
is two orders above the body's. Within one drive the timewaves are a CONSTANT — so if «когда»
has to resolve moments inside a session, the time channel physically cannot carry it, however
correct it is for days.

Three carriers, all of them phase, measured against the same ground truth (which episode was
actually laid nearest in time to the event):

  · TIMEWAVES     — `phases_at(ts)`, 3 channels (circadian · ultradian · infradian)
  · FELT STATE    — `_state_phase_signature`, 7-d body rhythm ⊕ affect, already stamped on both
                    episodes and text memories by `_felt_context` («когда мне было так»)
  · RAW TS        — NOT a design, the CEILING: what a database join would score. A carrier that
                    matches it has lost nothing by staying in phase.

⚠ Ticked every frame. Frame arrival is not the passage of time — without `tick` the chem SDE
and the body stand still, and a probe of «состояние тогда» measures its own bench (the trap that
made the felt third read as empty in `episode_bind_probe`).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_when_probe.py [route]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

_WHICH = (sys.argv[1] if len(sys.argv) > 1 else "drive").strip().lower()
DATA = os.path.join(_ROOT, "media",
                    "carla_route" if _WHICH.startswith("r") else "carla_drive_route")
EVENTS = ("мимо проехала скорая", "кто-то громко посигналил", "начался дождь",
          "дорогу перебежала кошка", "впереди упала ветка", "заглох двигатель")


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    from core.timewaves import TimeWaves
    from core.phase_memory import phase_proximity
    from process.chat import ingest_text_to_wave

    frames = np.load(fp, mmap_mode="r")
    n = min(len(frames), 900)
    rt = Runtime(auto_load=False)

    events: list = []                      # (text, ts, state_phases)
    every = max(1, n // (len(EVENTS) + 1))
    for i in range(n):
        rt.feed_visual_field(np.asarray(frames[i], dtype=float), n_fixations=3)
        rt.tick(1)                         # the frame is not the clock — the tick is
        if i and i % every == 0 and len(events) < len(EVENTS):
            txt = EVENTS[len(events)]
            ingest_text_to_wave(rt, txt, source="user_message")
            st = rt._state_phase_signature()
            events.append((txt, float(rt.loop.ts), np.asarray(st, dtype=float)))

    pm = rt.substrate.phase_memory
    eps = [s for s in pm._snapshots if (s.context or {}).get("source") == "episode"
           and (s.context or {}).get("view")]
    span = (max(s.ts for s in eps) - min(s.ts for s in eps)) if eps else 0.0
    print(f"[{_WHICH}] {n} frames · {len(eps)} episodes · {len(events)} events")
    print(f"   the drive spans {span:.1f} substrate-seconds\n")

    # ═══ what the WINDOW PRINCIPLE allows, before any scoring ═══
    print("=== the scale each channel can even resolve over this span ===")
    for name, period in TimeWaves.PERIODS_SEC.items():
        swept = 2 * np.pi * span / period
        print(f"   {name:<10} period {period:>7.0f}s → swept {swept:.4f} rad over the whole drive"
              f"{'   ← a CONSTANT here' if swept < 0.1 else ''}")
    print("   ⊙ a channel that barely moves cannot say WHEN inside this session — that is the")
    print("     window principle, not a defect of the channel.\n")

    if len(eps) < 5 or not events:
        print("   INCONCLUSIVE — not enough episodes or events")
        return 1

    ep_ts = np.array([float(s.ts) for s in eps])
    ep_tw = np.stack([TimeWaves.phases_at(float(s.ts)) for s in eps])
    ep_st, ok_st = [], []
    for s in eps:
        sp = (s.context or {}).get("state_phases")
        ep_st.append(np.asarray(sp, dtype=float) if sp else None)
        ok_st.append(sp is not None)
    n_st = sum(ok_st)
    print(f"=== which carrier finds the moment? ({n_st}/{len(eps)} episodes carry a felt stamp) ===")
    print("   ground truth = the episode actually laid nearest in TIME to the event;")
    print("   the control picks a RANDOM episode, which is what a carrier that cannot")
    print("   resolve anything also scores.")
    rng = np.random.default_rng(0)
    tol = max(1.0, span / len(eps) * 2)          # «the right moment» = within two episode-gaps
    rows = []
    for carrier in ("timewaves", "felt state", "raw ts (ceiling)", "random"):
        hits = []
        for _txt, ts, st in events:
            true_i = int(np.argmin(np.abs(ep_ts - ts)))
            if carrier == "timewaves":
                q = TimeWaves.phases_at(ts)
                pick = int(np.argmax([phase_proximity(q, p) for p in ep_tw]))
            elif carrier == "felt state":
                sims = [phase_proximity(st, p) if p is not None and p.shape == st.shape else -2.0
                        for p in ep_st]
                if max(sims) <= -2.0:
                    continue
                pick = int(np.argmax(sims))
            elif carrier == "random":
                pick = int(rng.integers(len(eps)))
            else:
                pick = true_i
            hits.append(float(abs(ep_ts[pick] - ep_ts[true_i]) <= tol))
        if hits:
            rows.append((carrier, float(np.mean(hits)), len(hits)))
    for name, acc, k in rows:
        print(f"   {name:<18}: lands on the right moment {acc:.0%}  (n={k})")
    got = dict((r[0], r[1]) for r in rows)
    best = max((v for k, v in got.items() if k not in ("raw ts (ceiling)", "random")), default=0.0)
    ok = best > got.get("random", 0.0) + 0.2
    print(f"   tolerance = {tol:.1f}s (two episode-gaps)")
    print(f"   {'PASS' if ok else 'FAIL'} — «когда» is carried by a PHASE, not by a number\n")

    # ═══ the READ, as the runtime actually exposes it ═══
    print("=== `where_was_i` — the read the conversation uses ===")
    named = hit = 0
    for _txt, ts, _st in events:
        w = rt.where_was_i(ts)
        if w:
            hit += 1
            named += bool(w.get("name"))
            true_i = int(np.argmin(np.abs(ep_ts - ts)))
            print(f"   «{_txt}» → {'место ' + w['name'] if w.get('name') else 'знакомое место'}"
                  f"  (Δ до истинного момента {abs(w['ts'] - ep_ts[true_i]):.1f}s)")
    # the coverage guard has to REFUSE, or it is not a guard: a moment long before the map
    # existed must come back empty rather than acquire the nearest place it can find
    before = rt.where_was_i(float(min(ep_ts)) - 10 * span)
    after = rt.where_was_i(float(max(ep_ts)) + 10 * span)
    print(f"   answered for {hit}/{len(events)} events ({named} of them by name)")
    print(f"   a moment far BEFORE the map: {before or 'молчит'} · far AFTER: {after or 'молчит'}")
    guard = not before and not after
    print(f"   {'PASS' if guard else 'FAIL'} — it refuses a moment it was not looking at\n")
    ok = ok and guard

    print("=== verdict ===")
    print("  Whichever channel wins, the answer stays in the organ that owns «когда» — the join")
    print("  is phase proximity, never arithmetic on timestamps. Which channel wins is decided by")
    print("  SCALE, and the table above says which scales exist in this recording at all.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
