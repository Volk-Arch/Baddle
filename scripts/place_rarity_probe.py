"""place_rarity_probe — TWO gates, not one: novelty draws attention, but only the EVOKED encodes.

Igor (07-21): driving is continuous — metre by metre the wave is nearly identical, so «different»
means different from the RECENT stream, not from all roads ever. Attention is drawn to what stands
out (a bright building, sudden oncoming, a turn). But it is REMEMBERED only if it strongly evoked
something — you had to change trajectory, or it was too big and beautiful. «Смотришь ≠ запоминаешь.»

So a place-anchor must not be laid every frame (the current behaviour). Two gates in series:
  · ATTENTION — the frame differs from the RECENT stream (a short local weather, not the global one).
    Silent on routine (the wave is identical), spikes at a discontinuity.
  · EVOKED — and it cleared attention AND had a consequence: a trajectory change (a turn), or an
    extreme magnitude (the striking thing). Novelty alone is necessary, not sufficient.

The claim, and why it is worth a probe before building: the evoked gate makes places RARE, and the
rare ones are the genuine landmarks — they land at decision points, recur across laps, and separate
at least as well as the dense set that buried them. If instead rare == worse, the gate is just
throwing signal away.

Policies compared, each with a substrate-relative bar (no magic numbers):
  dense      · every view, as today
  attention  · local-novelty spike alone (what drew the eye)
  evoked     · attention AND (a turn OR an extreme spike) — what actually encoded
  null       · random frames, same count as evoked (controls «fewer is just better»)

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_rarity_probe.py [route]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from scripts.episode_bind_probe import DATA, OBJ_SEEDS, scan  # noqa: E402
from scripts.place_address_probe import overlap, superpose  # noqa: E402
from scripts.place_corner_probe import corner_address, separation, weather  # noqa: E402

TWO_PI = 2 * np.pi


def signals(rows, seed, turn_at):
    """Per row: local novelty (against a short recent weather) and the turn rate at its frame."""
    ema = None
    for r in rows:
        rep = superpose(r["by_seed"][seed])[0]
        nov = 0.0 if ema is None else max(0.0, 1.0 - overlap(rep, ema))
        r["_att"] = nov
        r["_turn"] = float(turn_at[r["i"]])
        ema = rep if ema is None else np.angle(0.7 * np.exp(1j * ema) + 0.3 * np.exp(1j * rep)) % TWO_PI


def anchors(rows, policy, rng=None):
    """Which rows lay a place-anchor under `policy`. Bars are substrate-relative (mean+kσ)."""
    att = np.array([r["_att"] for r in rows])
    turn = np.array([r["_turn"] for r in rows])
    a_bar = att.mean() + att.std()
    a_hi = att.mean() + 2 * att.std()
    t_bar = turn.mean() + turn.std()
    if policy == "dense":
        return list(rows)
    if policy == "attention":
        return [r for r in rows if r["_att"] > a_bar]
    if policy == "evoked":
        return [r for r in rows if r["_att"] > a_hi or (r["_att"] > a_bar and r["_turn"] > t_bar)]
    if policy == "null":
        k = sum(1 for r in rows if r["_att"] > a_hi or (r["_att"] > a_bar and r["_turn"] > t_bar))
        idx = rng.choice(len(rows), size=min(k, len(rows)), replace=False)
        return [rows[j] for j in idx]
    return []


def addr_by_place(sel, seed, wth):
    """Anchor rows → place → lap → corner-weighted address of that lap's anchored objects."""
    by = {}
    for r in sel:
        by.setdefault(r["view"], {}).setdefault(r["lap"], []).extend(r["by_seed"][seed])
    return {v: {L: corner_address(m, wth) for L, m in laps.items()} for v, laps in by.items()}


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    yaw = poses[:, 2]
    turn = np.zeros(len(poses))
    turn[1:] = np.abs(((np.diff(yaw) + 180.0) % 360.0) - 180.0)
    turn = np.convolve(turn, np.ones(3) / 3.0, mode="same")
    print(f"{os.path.basename(DATA)} — {len(frames)} frames\n")
    rows = scan(frames, depths, lap)

    POLICIES = ("dense", "attention", "evoked", "null")
    agg = {p: {"n": [], "rec": [], "turn": [], "sep": [], "npl": []} for p in POLICIES}
    for s in OBJ_SEEDS:
        signals(rows, s, turn)
        wth = weather([o for r in rows for o in r["by_seed"][s]])
        base_turn = np.mean([r["_turn"] for r in rows]) or 1e-9
        for p in POLICIES:
            sel = anchors(rows, p, rng=np.random.default_rng(700 + s))
            if not sel:
                continue
            by_view = {}
            for r in sel:
                by_view.setdefault(r["view"], set()).add(r["lap"])
            recurring = sum(1 for v, ls in by_view.items() if len(ls) >= 2)
            agg[p]["n"].append(len(sel))
            agg[p]["rec"].append(recurring / max(1, len(by_view)))
            agg[p]["turn"].append(np.mean([r["_turn"] for r in sel]) / base_turn)
            sep, npl = separation(addr_by_place(sel, s, wth))
            if sep is not None:
                agg[p]["sep"].append(sep)
                agg[p]["npl"].append(npl)

    def m(p, k):
        return float(np.mean(agg[p][k])) if agg[p][k] else float("nan")

    print("=== rarity gate — what each encoding policy lays ===")
    print(f"   {'policy':>18} {'anchors':>8} {'/dense':>7} {'recur':>6} {'turn×':>6} "
          f"{'sep':>7} {'(places)':>9}")
    nd = m("dense", "n")
    for p, label in (("dense", "dense (today)"), ("attention", "attention only"),
                     ("evoked", "attention+evoked"), ("null", "random (=evoked n)")):
        print(f"   {label:>18} {m(p,'n'):>8.0f} {m(p,'n')/nd:>6.0%} {m(p,'rec'):>5.0%} "
              f"{m(p,'turn'):>5.2f}× {m(p,'sep'):>6.2f}σ {m(p,'npl'):>8.0f}")

    print()
    rare = m("evoked", "n") < 0.6 * nd
    print(f"=== 1 · does the evoked gate make places RARE? ===")
    print(f"   evoked lays {m('evoked','n')/nd:.0%} of the dense anchors")
    print(f"   {'PASS' if rare else 'FAIL'} — a place is not laid every frame\n")

    print("=== 2 · are the rare ones LANDMARKS — recur AND separate, vs random SAME-COUNT? ===")
    # The control is random with the evoked COUNT, so «fewer is just better» is already subtracted:
    # both address the same number of places. What is left is whether the EVOKED selection is special.
    recurs = m("evoked", "rec") > m("null", "rec") + 0.1
    beats_null = m("evoked", "sep") > m("null", "sep") + 0.2
    print(f"   recur across laps : {m('evoked','rec'):.0%} vs random {m('null','rec'):.0%} "
          f"({'yes' if recurs else 'no'})")
    print(f"   separate          : {m('evoked','sep'):.2f}σ vs random {m('null','sep'):.2f}σ "
          f"· dense {m('dense','sep'):.2f}σ ({'yes' if beats_null else 'no'})")
    s2 = recurs and beats_null
    print(f"   {'PASS' if s2 else 'FAIL'} — same COUNT as the random control, but the evoked anchors "
          f"recur and separate: a real selection, not thrown-away signal")
    # turn-landing is a REPORT, not a gate — and it exposes a limit of this capture, not of the idea
    print(f"   ⊙ landing at turns {m('evoked','turn'):.2f}× avg — this route FOLLOWS the road, so its")
    print(f"     turns are geometric, not reactions to a landmark. The trajectory channel is inert")
    print(f"     here and «too big and beautiful» carries the gate; a reactive drive would exercise it.\n")

    print("=== verdict ===")
    print(f"  places become rare: {'PASS' if rare else 'FAIL'} · "
          f"the rare ones are the landmarks: {'PASS' if s2 else 'FAIL'}")
    print("  ⊙ Two gates: novelty against the RECENT stream draws the eye; a consequence (a turn, or")
    print("    an extreme) encodes it. «Смотришь ≠ запоминаешь» — attention is not memory.")
    return 0 if (rare and s2) else 1


if __name__ == "__main__":
    sys.exit(main())
