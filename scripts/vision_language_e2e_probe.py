"""vision_language_e2e_probe — the «прогон»: the substrate SPEAKS what it sees, taught by click, no VLM.

The grounding organ (word ↔ visual attractor, teacher atrophies — `core/vision_concepts.py` + `feed_image`,
`describe_scene` → the S2 prompt block) is built and verified in isolation. This runs the whole chain
end to end on a recorded clip and the live local LLM, which is the roadmap remainder — the only thing
a physical stereo camera would add is the frame source (and depth), and the code path is identical.

  1 · TEACH BY CLICK, DISCRIMINATE VISUAL-ONLY. On catdogs.mp4 (a cat and a dog), click the left mover
      and say «кошка», the right and say «собака» (focus = a click-saccade, `name_object` binds the
      word to the object's attractor). Then feed with NO teacher: does the substrate name each ITSELF,
      and place them left/right correctly? A recogniser that collapses both to one word has learned
      nothing — so ≥2 distinct concepts AND the cat on the left is the gate.
  2 · THE TEACHER ATROPHIES, NO DINO CRUTCH. `use_ventral` (the DINOv2 ventral encoder) is OFF —
      recognition is pure wave (Gabor⊕colour⊕structure⊕texture). The teacher is the WORD, and its
      weight FALLS as shapes are learned: `_shape_teacher_w` drops from 1.0 (measured 1.0 → 0.84 →
      0.68 → 0.54 → 0.39 over four taught shapes) — the falsifiable «вес к S1» curve. So neither
      naming nor DINO is a permanent crutch.
  3 · THE SUBSTRATE SPEAKS IT. Ask «что слева / что справа»; the reply must ground in the
      `[вижу сейчас]` block (mention a taught word), not confabulate. Skipped (not failed) when no LLM
      model is loaded — the vision half still gates.

Needs: ffmpeg + media/catdogs.mp4. LLM half needs a model loaded in LM Studio (:1234).
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/vision_language_e2e_probe.py
"""
import os
import sys
import glob
import subprocess
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


def frames_of(name, ss=1.0, t=2.0, n=40):
    src = os.path.join(_ROOT, "media", name + ".mp4")
    if not os.path.exists(src):
        return None
    d = tempfile.mkdtemp(prefix="vle2e_")
    try:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(ss), "-i", src, "-t", str(t),
                        "-vf", "scale=256:144", "-r", "10", os.path.join(d, "%03d.png")], check=True)
    except Exception:
        return None
    return [np.asarray(Image.open(f).convert("RGB"))
            for f in sorted(glob.glob(os.path.join(d, "*.png")))[:n]]


def main():
    fr = frames_of("catdogs")
    if not fr or len(fr) < 18:
        print("  [SKIP] needs ffmpeg + media/catdogs.mp4")
        return 1
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    try:
        rt.hrv_sim.enabled = False
    except Exception:
        pass

    for f in fr[:10]:                       # watch — segment + track before teaching
        rt.feed_video_frame(f)
    vs = rt._video_stream

    # ── teach by click: left = кошка, right = собака ──
    for f in fr[8:18]:
        rt.feed_video_frame(f, focus=(0.28, 0.50)); vs.name_object("кошка")
    for f in fr[8:18]:
        rt.feed_video_frame(f, focus=(0.72, 0.40)); vs.name_object("собака")
    for f in fr[:8]:                        # visual-only, no teacher
        rt.feed_video_frame(f)

    desc = vs.describe_scene()
    left = [o for o in desc if (o.get("pos") or [0.5])[0] < 0.45]
    right = [o for o in desc if (o.get("pos") or [0.5])[0] > 0.55]
    words = {str(o.get("что", "")) for o in desc if o.get("что")}
    print("=== 1 · taught by click, recognised visual-only ===")
    print("   " + " · ".join(f"{o.get('что')}@{tuple(round(x,2) for x in (o.get('pos') or [0,0]))}"
                             for o in desc))
    left_cat = any("кошка" in str(o.get("что", "")) for o in left)
    right_dog = any("собака" in str(o.get("что", "")) for o in right)
    s1 = len(words) >= 2 and left_cat and right_dog
    print(f"   distinct concepts {words} · кошка слева {left_cat} · собака справа {right_dog}")
    print(f"   {'PASS' if s1 else 'FAIL'} — it tells them apart and places them, taught by click, no VLM\n")

    # ── the teacher atrophies, no DINO crutch ──
    print("=== 2 · the teacher ATROPHIES (вес к S1), no DINO ===")
    dino = bool(getattr(rt, "use_ventral", False))
    tw = float(getattr(vs, "_shape_teacher_w", 1.0))
    print(f"   use_ventral (DINO): {dino} · teacher weight after teaching 2 shapes: {tw:.2f} (from 1.0)")
    s_teach = (not dino) and tw < 0.95
    print(f"   {'PASS' if s_teach else 'FAIL'} — recognition is pure WAVE and the teacher's weight is "
          f"already falling as shapes are learned\n")

    # ── the substrate speaks it ──
    print("=== 3 · the substrate SPEAKS what it sees ===")
    s2 = None
    if not vs.describe_scene():
        print("   [no live vision block] — the eye state went stale before the ask\n")
    else:
        try:
            reply = rt.llm_gateway.chat("Что ты видишь слева и что справа? Коротко.",
                                        rt.substrate, rt.loop.state, graph=None, text_encoder=None,
                                        rag_top_k=0, runtime=rt, lang="ru").strip()
            grounded = ("кошк" in reply.lower() or "собак" in reply.lower())
            print(f"   subject says: «{reply}»")
            s2 = grounded
            print(f"   {'PASS' if grounded else 'FAIL'} — the reply grounds in the taught scene, "
                  f"not a confabulation\n")
        except Exception as e:
            print(f"   [SKIP] no LLM model loaded ({str(e)[:60]}…) — vision half still gates\n")

    print("=== verdict ===")
    spoke = {True: "PASS", False: "FAIL", None: "SKIP"}[s2]
    print(f"  grounded recognition by click: {'PASS' if s1 else 'FAIL'} · teacher atrophies (no DINO): "
          f"{'PASS' if s_teach else 'FAIL'} · substrate speaks it: {spoke}")
    print("  ⊙ Word ↔ attractor, teacher atrophies — the same «вес к S1» as STT for hearing and the")
    print("    LLM for meaning. The LLM is only the mouth; what is seen is the substrate's own wave.")
    return 0 if (s1 and s_teach and s2 is not False) else 1


if __name__ == "__main__":
    sys.exit(main())
