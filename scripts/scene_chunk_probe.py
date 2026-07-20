"""scene_chunk_probe — does a view-stream discretise into scene-VIEWS, and what does it take?

The roadmap («Визуальная память СЦЕН», PPA / scene-gist) says the base is already built and the
missing piece is merely «скормить визуальные признаки в accrete_window». It isn't. Probed on REAL
frames through the REAL adapters, three things had to be right, and each one is dictated by
biology rather than chosen:

  A · THE FEATURE IS THE LAYOUT, NOT THE LOOK. A place is its geometry, not its contents — PPA
    answers to the spatial LAYOUT of a scene (Epstein & Kanwisher 1998: an empty room drives it
    like a furnished one), and the scene «gist» is literally the SPATIAL ENVELOPE (Oliva &
    Torralba 2001) — Gabor energy pooled over a coarse GRID. `_visual_envelope` builds recognition
    from `encode_complex`, the mean response over the WHOLE field, which its own sibling
    `encode_local` describes as «losing position». That global pooling is CORRECT for an object
    (ventral «what is it» wants position invariance) and exactly wrong for a place. Both encoders
    already exist — the scene read just needs the retinotopic one.

  B · THE WINDOW MUST BE ABLE TO AGE A TAIL. With the defaults, a one-frame-at-a-time stream
    saturates held at 10 survivors (decay .85 / drop .2); capacity 7 leaves an aged tail of
    exactly 3 = `chunk_min`, and a 3-item tail can never clear its own mean+σ cluster bar. The
    defaults sit precisely on the boundary where nothing ever abstracts. ⊙ Uniformity is NOT the
    obstacle (that was the first hypothesis, and it is false): uniform tails of 5, 10, 20, 40
    chunk perfectly well. Only size 3 fails.

  C · A SCENE CUT MUST FRAY THE PORTRAIT. Fed back-to-back, held carries frames ACROSS the cut and
    the chunk formed at the boundary is a hybrid of two scenes. `accrete_window` already takes
    `fray`, and no visual path sets it. Biologically this is event segmentation (Zacks): a spike
    in prediction error at an event boundary flushes working memory — and the substrate ALREADY
    computes visual surprise against its own running distribution (`_seen_surprise_hist`,
    `_emit_prediction_error("зрение", …, "резкая смена вида")`). Here that signal is stood in for
    by the view's own rate of change, z-scored against its own spread — substrate-relative, no
    threshold in absolute units of anything.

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

from core.belief_core import BeliefCore, _DURABLE_CHUNK_MATCH  # noqa: E402
from adapters.phase_visual import RetinalPhaseAdapter  # noqa: E402
from adapters.phase_chromatic import ChromaticPhaseAdapter  # noqa: E402

VISITS, TLEN, NF = [0.3, 1.8, 3.3], 1.2, 10
DEGENERATE = {"text1", "text2"}          # motion-defined text — a static frame is pure noise, not a scene
CHUNK_MIN, DECAY, DROP = 3, 0.85, 0.2
GRID = 6

_ret, _chrom = RetinalPhaseAdapter(), ChromaticPhaseAdapter()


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
                    "-vf", "scale=256:144", "-r", "10", os.path.join(d, "%03d.png")],
                   capture_output=True)
    fs = sorted(glob.glob(os.path.join(d, "*.png")))
    if len(fs) < NF:
        return None                       # short window — never silently used as a «view»
    return [np.asarray(Image.open(f).convert("RGB"), float) for f in fs[:NF]]


def main():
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
        sep, fa = (same.mean() - diff.mean()) / pooled, int((diff > _DURABLE_CHUNK_MATCH).sum())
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
    long_stream = frames[(scenes[0], 0)] * 3
    out = {}
    for cap in (7, 5):
        bc = BeliefCore()
        for i, im in enumerate(long_stream):
            bc.accrete_window([(f"f{i}", bc._project(layout(im)))], fray=1.0, decay=DECAY,
                              drop=DROP, capacity=cap, chunk_min=CHUNK_MIN)
        out[cap] = len([k for k in bc._hold_phases if k.startswith("chunk:")])
        print(f"   capacity {cap}: held saturates at {sat} · aged tail {sat-cap} "
              f"(chunk_min {CHUNK_MIN}) → chunks formed {out[cap]}")
    sB = out[7] == 0 and out[5] >= 1
    print(f"   {'PASS' if sB else 'FAIL'} — a trickle NEVER abstracts at the default capacity, and "
          f"does as soon as the aged tail can exceed chunk_min")

    # ── C · the cut ─────────────────────────────────────────────────────────────────
    print("\n=== C · CUT — does the view's own change, used as fray, keep scenes apart? ===")
    rows = []
    for on, name in ((False, "fray 1.0 (today)"), (True, "fray = event boundary")):
        bc, cut = BeliefCore(), Cut()
        reg, fa2 = {}, 0
        for c in scenes:
            before = set(bc._durable_chunks)
            w0 = {k: v[1] for k, v in bc._durable_chunks.items()}
            for i, im in enumerate(frames[(c, 0)]):
                f = layout(im)
                bc.accrete_window([(f"{c}{i}", bc._project(f))], fray=cut.fray(f, on),
                                  decay=DECAY, drop=DROP, capacity=5, chunk_min=CHUNK_MIN)
            reg[c] = set(bc._durable_chunks) - before
            if before and any(v[1] > w0[k] + 1e-9 for k, v in bc._durable_chunks.items() if k in w0):
                fa2 += 1
        hits, conf = 0, 0
        for c in scenes:
            w0 = {k: v[1] for k, v in bc._durable_chunks.items()}
            for i, im in enumerate(frames[(c, 1)]):
                f = layout(im)
                bc.accrete_window([(f"{c}R{i}", bc._project(f))], fray=cut.fray(f, on),
                                  decay=DECAY, drop=DROP, capacity=5, chunk_min=CHUNK_MIN)
            deep = {k for k, v in bc._durable_chunks.items() if k in w0 and v[1] > w0[k] + 1e-9}
            hits += int(bool(deep & reg[c]))
            conf += int(bool(deep - reg[c]))
        rows.append((sum(1 for c in scenes if reg[c]), fa2, hits, conf))
        print(f"   {name:24s} views {rows[-1][0]}/{len(scenes)} · false alarms {fa2}/{len(scenes)-1}"
              f" · revisit hits {hits}/{len(scenes)} · confused {conf}/{len(scenes)}")
    sC = rows[1][1] < rows[0][1] and rows[1][3] <= rows[0][3]
    print(f"   {'PASS' if sC else 'FAIL'} — the event boundary stops scenes blending across the cut")

    print("\n=== verdict ===")
    ok = sA and sB and sC
    print(f"  {'PASS' if ok else 'FAIL'} — all three conditions a view-stream needs to become "
          f"scene-views hold, and each is already built")
    print("  ⊙ Still OPEN, and not a wiring question: view formation is SPARSE — most scenes never")
    print("    register a durable view at all. Depth (stereo / simulator) is the layout measured")
    print("    directly rather than inferred from 2D Gabor arrangement, and is the next lever.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
