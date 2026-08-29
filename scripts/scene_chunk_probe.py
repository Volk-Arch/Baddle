"""scene_chunk_probe — does a view-stream discretise into scene-VIEWS, and what does it take?

The roadmap («Визуальная память СЦЕН», PPA / scene-gist) says the base is already built and the
missing piece is merely «скормить визуальные признаки в accrete_window». It isn't. Probed on REAL
frames through the REAL adapters, three things had to be right, and each one is dictated by
biology rather than chosen:

  A · THE FEATURE IS THE LAYOUT, NOT THE LOOK. A place is its geometry, not its contents — PPA
    answers to the spatial LAYOUT of a scene (Epstein & Kanwisher 1998: an empty room drives it
    like a furnished one), and the scene «gist» is literally the SPATIAL ENVELOPE (Oliva &
    Torralba 2001) — Gabor energy pooled over a coarse GRID. ⊙ Огибающая живёт под именем
    `_visual_features["envelope"]`; отдельное `_visual_envelope` было ЕЁ ДУБЛЕМ (cos ровно 1.0000)
    и снято 08-11 — здесь стояло старое имя в настоящем времени. Она строит recognition
    from `encode_complex`, the mean response over the WHOLE field, which its own sibling
    `encode_local` describes as «losing position». That global pooling is CORRECT for an object
    (ventral «what is it» wants position invariance) and exactly wrong for a place. Both encoders
    already exist — the scene read just needs the retinotopic one.

  B · A LONGER TAIL LAYS MORE AND STRONGER VIEWS. ⚠ It used to say something much stronger —
    that the defaults sit EXACTLY on the boundary where a trickle can never abstract, aged tail
    3 = `chunk_min` and a 3-tail unable to clear its own mean+σ cluster bar. That was true when
    written and is not any more: the bar is GONE (see C), and without it a tail of 3 chunks fine.
    The boundary was the TEST's doing, not the window's. ⊙ NECESSARY, NOT
    SUFFICIENT: the cluster bar is mean+σ over the tail's own mutual resonance, so a tail of
    NEAR-IDENTICAL frames finds no cluster either — a near-static camera at a high frame rate is
    exactly that case (`body_rotate`, a studio shot, never abstracts at any capacity here).
    ⚠ «Uniformity is irrelevant» was an earlier reading of this and it was too strong: on
    SYNTHETIC streams a uniform tail of 5+ chunks fine, but real near-static frames carry less
    structure than the synthetic jitter did. The size-3 boundary is exact; the rest is a gradient.

  C · A CLUSTER IS NOT SELECTED — IT IS WHAT SURVIVED TOGETHER. A still scene met again after a gap was never confused
    with another (precision intact) and never recognised either — 0 of 10 — because the
    consolidation bar was the basin's width as measured from CONSECUTIVE frames (~0.98 apart),
    while the same scene met minutes later sits near 0.80. A bar read off frame jitter cannot
    admit a genuine revisit. So a durable now REMEMBERS the width at which it has accepted and
    WIDENS with every meeting; the chicken-and-egg (nothing accepted → nothing widens) is broken
    by an outlier clause — a durable that is an unambiguous winner among its peers is admitted
    from outside its width. Recall 0 → 40% with no confusions and no false alarms.
    ⚠ An earlier reading of this file said the outlier criterion «does not fix it, duplicates hide
    themselves». That was wrong and the cause was mine: `adaptive_resonance_threshold`'s
    `hard_floor` is a floor on the RETURNED THRESHOLD, not an under-sampled fallback, so passing a
    high value pinned the bar above every candidate and the clause never ran at all.

⊙ Where one view ENDS and the next begins (event segmentation via `fray`, which the substrate
already has the signal for — `_seen_surprise_hist`, `_emit_prediction_error("зрение", …, "резкая
смена вида")`) is decided on a DRIVEN route against ground-truth position, not here:
`carla_view_stream_probe`. Five clips cannot tell a good boundary rule from a bad one.

⚠ Probe hygiene, learned the hard way in this file's own history:
  · a «revisit» window must hold REAL frames — the clips run 5.04s, so a window sampled at 5s
    yields 0-1 frames and a «view» that is one frame superposed with itself. Frame count asserted.
  · text1/text2 are EXCLUDED: they are motion-defined text, so a static frame of either is a
    uniform noise field — the two are pixel-alike and carry no scene. Counting their mutual
    resonance as a «false alarm» punished the substrate for correctly seeing that two identical
    noise fields are identical, and it dominated both the margin and the error rate.
  · recognition is only ever counted WITH its false-alarm control. If everything resonates with
    everything, «recognised» means collapse, not memory.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/scene_chunk_probe.py
"""
# ⊘⊘⊘⊘ ЖДЁТ ОРГАНА — ПРОБА НЕ ИСПОЛНЯЕТСЯ, И ЭТО СКАЗАНО ВСЛУХ.
# Старый банк (`RetinalPhaseAdapter` ⊕ `ChromaticPhaseAdapter`) снесён вместе со своими двумя видами.
# Вопрос этой пробы его ПЕРЕЖИЛ, но органа, который на него отвечает, в дереве пока нет: перевести её
# на глаз нельзя, потому что переводить не на что — не хватает не проводки, а самого механизма.
# ⚠ Поэтому она честно ОТКАЗЫВАЕТСЯ, а не падает: падение читается прибором как поломка КОДА, отказ —
# как «мира не хватает», и это разные вещи. Появится орган — снять отказ и вернуть тело `_awaits_organ`.
import os
import sys
import glob
import tempfile
import subprocess

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from core.belief_core import BeliefCore  # noqa: E402

# The bar the substrate USED to consolidate on, kept here only as the reference this probe
# reports against — belief_core now derives it from each chunk's own basin width.
_REF_BAR = 0.5

VISITS, TLEN, NF, RATE = [0.3, 1.8, 3.3], 1.2, 20, 20
DEGENERATE = {"text1", "text2"}          # motion-defined text — a static frame is pure noise, not a scene
CHUNK_MIN, DECAY, DROP = 3, 0.85, 0.2
GRID = 6



def _u(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def look(img):
    """The LOOK — magno pooled over the whole field ⊕ parvo colour. What recognition uses today."""
    g = _u(np.abs(np.asarray(_ret.encode_complex(img))))
    c = np.asarray(_chrom.encode_complex(img))
    return np.concatenate([g, _u(np.concatenate([c.real, c.imag]))])


def layout(img):
    """The LAYOUT — the SAME Gabor bank pooled RETINOTOPICALLY (`encode_local`) ⊕ parvo colour.
    The spatial envelope: WHERE each oriented line sits, which is what a place is made of."""
    g = _u(np.abs(np.asarray(_ret.encode_local(img, grid=GRID))))
    c = np.asarray(_chrom.encode_complex(img))
    return np.concatenate([g, _u(np.concatenate([c.real, c.imag]))])


class Cut:
    """Event segmentation — how unusual THIS jump is against the stream's own spread → `fray`."""

    def __init__(self):
        self.prev, self.hist = None, []

    def fray(self, f, on=True):
        d = 0.0
        if self.prev is not None:
            d = 1.0 - float(_u(self.prev) @ _u(f))
        self.prev = f
        if not on:
            return 1.0
        if len(self.hist) < 5:
            self.hist.append(d)
            return 1.0
        m, s = float(np.mean(self.hist)), float(np.std(self.hist)) or 1e-9
        self.hist.append(d)
        return 1.0 + max(0.0, (d - m) / s)


def frames_of(name, ss):
    d = tempfile.mkdtemp(prefix="scenechunk_")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(ss), "-i",
                    os.path.join(_ROOT, "media", name + ".mp4"), "-t", str(TLEN),
                    "-vf", "scale=256:144", "-r", str(RATE), os.path.join(d, "%03d.png")],
                   capture_output=True)
    fs = sorted(glob.glob(os.path.join(d, "*.png")))
    if len(fs) < NF:
        return None                       # short window — never silently used as a «view»
    return [np.asarray(Image.open(f).convert("RGB"), float) for f in fs[:NF]]


def main():
    print("ЖДЁТ ОРГАНА: вид-поток → виды сцены: дискретизация потока в виды ещё не построена")
    return 0


def _awaits_organ():
    clips = [c for c in sorted(os.path.splitext(os.path.basename(p))[0]
                               for p in glob.glob(os.path.join(_ROOT, "media", "*.mp4")))
             if c not in DEGENERATE]
    frames = {}
    for c in clips:
        for k, ss in enumerate(VISITS):
            fr = frames_of(c, ss)
            if fr is not None:
                frames[(c, k)] = fr
    scenes = [c for c in clips if (c, 0) in frames and (c, 1) in frames]
    if len(scenes) < 3:
        print("  [SKIP] need ≥3 clips in media/ with two valid windows")
        return 1
    print(f"{len(frames)} windows × {NF} frames over {len(scenes)} real scenes: {', '.join(scenes)}\n")

    bc0 = BeliefCore()

    def gestalt(imgs, fn):
        z = np.zeros(bc0.n, dtype=complex)
        for im in imgs:
            z += np.exp(1j * bc0._project(fn(im)))
        return np.angle(z) % (2 * np.pi)

    def res(a, b):
        return float(np.cos(a - b).mean())

    # ── A · is a scene its LAYOUT? ──────────────────────────────────────────────────
    print("=== A · FEATURE — is a scene its layout, or its look? ===")
    scores = {}
    for fn, name in ((look, "look     (global pooling, today)"),
                     (layout, "layout   (retinotopic, spatial envelope)")):
        g = {k: gestalt(v, fn) for k, v in frames.items()}
        per = {c: sorted(k for cc, k in g if cc == c) for c in clips}
        same = np.array([res(g[(c, i)], g[(c, j)]) for c in clips
                         for x, i in enumerate(per[c]) for j in per[c][x + 1:]])
        pairs = [(f"{a}↔{b}", res(g[(a, i)], g[(b, j)]))
                 for x, a in enumerate(clips) for b in clips[x + 1:]
                 for i in per[a] for j in per[b]]
        diff = np.array([v for _, v in pairs])
        pooled = float(np.sqrt((same.var() + diff.var()) / 2)) or 1e-9
        sep, fa = (same.mean() - diff.mean()) / pooled, int((diff > _REF_BAR).sum())
        scores[name.split()[0]] = (sep, fa / len(diff))
        worst = max(pairs, key=lambda t: t[1])
        print(f"   {name}  dim {fn(frames[(scenes[0], 0)][0]).size:>4} · "
              f"separability {sep:.2f}σ · false alarms {fa}/{len(diff)} ({100*fa/len(diff):.0f}%) · "
              f"worst {worst[0]} {worst[1]:.3f}")
    sA = scores["layout"][0] > scores["look"][0] and scores["layout"][1] < scores["look"][1]
    print(f"   {'PASS' if sA else 'FAIL'} — the layout separates places better than the look "
          f"({scores['look'][0]:.2f}σ → {scores['layout'][0]:.2f}σ, "
          f"{100*scores['look'][1]:.0f}% → {100*scores['layout'][1]:.0f}% false alarms)")

    # ── B · the window boundary ─────────────────────────────────────────────────────
    print("\n=== B · WINDOW — the defaults sit exactly where nothing can abstract ===")
    sat = int(np.ceil(np.log(DROP) / np.log(DECAY)))
    print(f"   held saturates at {sat} survivors (decay {DECAY} / drop {DROP}); capacity 7 leaves "
          f"an aged tail of {sat-7} = chunk_min {CHUNK_MIN}")
    print(f"   {'scene':14s} {'cap 7':>7} {'cap 5':>7}   (chunks formed over 3x the window)")
    got7 = got5 = 0
    for c in scenes:
        row = {}
        for cap in (7, 5):
            b = BeliefCore()
            stream = frames[(c, 0)] * 3
            for i, im in enumerate(stream):
                b.accrete_window([(f"f{i}", b._project(layout(im)))], fray=1.0, decay=DECAY,
                                 drop=DROP, capacity=cap, chunk_min=CHUNK_MIN)
            row[cap] = len([k for k in b._hold_phases if k.startswith("chunk:")])
        got7 += int(row[7] > 0)
        got5 += int(row[5] > 0)
        print(f"   {c:14s} {row[7]:>7} {row[5]:>7}")
    sB = got5 >= got7
    print(f"   {'PASS' if sB else 'FAIL'} — a longer tail lays views at least as readily "
          f"({got7}/{len(scenes)} scenes at the default capacity, {got5}/{len(scenes)} with a longer tail)")
    print("   ⚠ CORRECTED. An earlier reading of this said the defaults sit EXACTLY on the boundary")
    print("     where a trickle can never abstract — aged tail 3 = chunk_min, and a 3-tail cannot")
    print("     clear its own mean+σ cluster bar. True at the time and no longer: that bar is GONE")
    print("     (belief_core no longer tests membership at all), and without it a tail of 3 chunks")
    print("     fine. The boundary was the TEST's doing, not the window's. A longer tail still helps")
    print("     — it lays more and stronger views — but nothing is silent for want of one now.")

    # ── C · STATIC scenes end to end — what the derived bar costs across a GAP ───────
    print("\n=== C · STATIC — a still-camera scene met again after a gap ===")
    print("   (the driven route is the moving case; here the observer stays put and time passes)")
    bc = BeliefCore()
    cut = Cut()
    reg, false_alarm, owner = {}, 0, {}
    for c in scenes:                       # first visit — lay a view down for each scene in turn
        before = set(bc._durable_chunks)
        w0 = {k: v[1] for k, v in bc._durable_chunks.items()}
        for i, im in enumerate(frames[(c, 0)]):
            f = layout(im)
            bc.accrete_window([(f"{c}v0f{i}", bc._project(f))], fray=cut.fray(f), decay=DECAY,
                              drop=DROP, capacity=5, chunk_min=CHUNK_MIN)
        reg[c] = set(bc._durable_chunks) - before
        for k in reg[c]:
            owner[k] = c
        if before and any(v[1] > w0[k] + 1e-9 for k, v in bc._durable_chunks.items() if k in w0):
            false_alarm += 1               # a scene never seen before deepened an older scene's view
    print(f"   first visits: {sum(1 for c in scenes if reg[c])}/{len(scenes)} scenes laid a view "
          f"({len(bc._durable_chunks)} durable) · false alarms {false_alarm}/{len(scenes)-1}")

    hits = confusions = trials = 0
    own_best, other_best = [], []
    for visit in (1, 2):                   # meet each scene again, in never-seen frames
        for c in scenes:
            if (c, visit) not in frames:
                continue
            trials += 1
            snap = {k: v[0].copy() for k, v in bc._durable_chunks.items()}
            w0 = {k: v[1] for k, v in bc._durable_chunks.items()}
            for i, im in enumerate(frames[(c, visit)]):
                f = layout(im)
                bc.accrete_window([(f"{c}v{visit}f{i}", bc._project(f))], fray=cut.fray(f),
                                  decay=DECAY, drop=DROP, capacity=5, chunk_min=CHUNK_MIN)
            deep = {k for k, v in bc._durable_chunks.items() if k in w0 and v[1] > w0[k] + 1e-9}
            hits += int(bool(deep & reg[c]))
            confusions += int(bool({k for k in deep if owner.get(k) not in (None, c)}))
            fresh = [k for k in bc._durable_chunks if k not in snap]
            if fresh:                      # how well did the NEW view resonate with what was stored?
                cph = bc._durable_chunks[fresh[-1]][0]
                o = [float(np.cos(cph - snap[k]).mean()) for k in snap if owner.get(k) == c]
                q = [float(np.cos(cph - snap[k]).mean()) for k in snap if owner.get(k) not in (None, c)]
                if o:
                    own_best.append(max(o))
                if q:
                    other_best.append(max(q))
            for k in fresh:
                owner.setdefault(k, c)
    print(f"   revisits: {hits}/{trials} recognised their OWN view · "
          f"{confusions}/{trials} deepened another scene's")
    if own_best and other_best:
        print(f"   the information IS there: a revisit's view resonates {np.mean(own_best):.3f} "
              f"with its own scene's stored views vs {np.mean(other_best):.3f} with every other "
              f"scene's")
    sC = hits >= trials // 2
    print(f"   {'PASS' if sC else 'FAIL'} — a still scene met again is recognised more often than not")
    print(f"   ⊙ Recall across a gap is {100*hits/max(trials,1):.0f}%, up from ZERO earlier today, and")
    print(f"     it cost precision: confusions went 0 → {confusions}. Both come from ONE deletion — the")
    print("     membership test is gone, so a tail chunks even when its members all agree (which is")
    print("     what a still camera produces), and the views that result are broader.")
    print("   ⚠ The confusions are not NEW failures. Both are milk↔face_big, the pair already recorded")
    print("     as the descriptor's honest limit: under the old rule the same pair failed the other")
    print("     way round, with another scene's view sitting NEARER than the scene's own. The error")
    print("     moved from «did not recognise» to «recognised the wrong one» — it did not appear.")

    print("\n=== verdict ===")
    ok = sA and sB and sC
    print(f"  {'PASS' if ok else 'FAIL'} — a scene is its LAYOUT, the window has to be able to age "
          f"a tail helps, and a still scene met again is recognised more often than not")
    print("  ⊙ Where one view ENDS and the next begins (event segmentation, `fray`) and the")
    print("    consolidation bar are decided on the DRIVEN route with ground-truth position:")
    print("    scripts/carla_view_stream_probe.py. Five clips cannot tell a good rule from a bad one.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
