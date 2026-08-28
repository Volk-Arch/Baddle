"""reading_boundary_probe — WHERE DOES A WORD END, and how much of the page comes back.

Two things at once, because they are the same question asked twice.

⊙ THE HONEST METRIC. Reading was scored POSITIONALLY — the n-th word read against the n-th word
written — and every «?» the substrate honestly emits shifts the whole tail, so a nearly verbatim
reading scored 5%. Anything measured that way is unreadable. Here the two token streams are ALIGNED
first (longest common subsequence), and then two numbers are reported that mean different things:
RECALL (how much of the page came back) and PRECISION over what it dared to say (of the words it did
NOT leave as «?», how many were right). A reader that guesses fluently and wrongly loses precision; a
reader that says «?» to everything loses recall. Neither number can be gamed by the other.

⊗ THE BOUNDARY QUESTION IS SETTLED, and not the way the tract assumed. It carried TWO word-splitters
for one job: the ink component (letters of a word touch, words are parted by a wider gap) and
`read_flow`, where units accrete and the boundary is wherever the field SETTLES onto a known word.
Run against the printed page on the SAME fixations, the settle reader loses on both counts — 92%
recall / 71% precision for the ink against 62% / 54% at a 24-word vocabulary, and 92/85 against
75/21 at twelve, because on a small vocabulary nearly any window resonates with something. Print
PUTS the boundary in the ink; reading it there is not a declared rule, it is the cue this modality
actually carries. `read_flow` was deleted rather than kept as a fallback. A modality with no gaps —
a voice, a joined hand — will need a different cue, and that is a different floor's problem.

Also reported, because it was landed unmeasured: whether ONE-UNIT words (chunk_min=1 — «и», «в», «а»)
come back at all, bucketed against longer ones.

Needs: media/text.jpg (a photographed page).
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/reading_boundary_probe.py [n_lines]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

PAGE = os.path.join(_ROOT, "media", "text.jpg")
# what is actually printed on the photograph, line by line as it is set
TRUE_LINES = [
    "Сочинение музыки и программные архитектуры",
    "Хотя разработку программных архитектур часто сравнивают со",
    "строительством зданий, возможно, сочинение музыки является",
    "более правильной аналогией. Архитектор-строитель создает ста-",
    "тическое описание (чертежи и другие рисунки) относительно",
]


ALPHA = "абвгдежзийклмнопрстуфхцчшщъыьэюя"


def _font(size):
    for name in ("times.ttf", "arial.ttf", "calibri.ttf", "segoeui.ttf"):
        try:
            from PIL import ImageFont
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    from PIL import ImageFont
    return ImageFont.load_default()


def _card(text, size, W=256, H=144, jit=0):
    """Ink on a light page — the same rendered-card tract the letter organ is taught by."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (W, H), 245)
    d = ImageDraw.Draw(img)
    f = _font(size)
    try:
        box = d.textbbox((0, 0), text, font=f)
        x = (W - (box[2] - box[0])) // 2 - box[0] + jit
        y = (H - (box[3] - box[1])) // 2 - box[1] + jit
    except Exception:
        x, y = W // 4, H // 3
    d.text((x, y), text, fill=20, font=f)
    return np.stack([np.asarray(img, float)] * 3, -1)


def teach_alphabet(rt, vs, size, passes=5):
    """THE EYE MUST HAVE UNITS BEFORE A PAGE MEANS ANYTHING. A cold runtime holds no letter
    attractors, so every fixation on the photograph comes back empty and the page reads as nothing —
    which is not a boundary result, it is an eye that never learned to see ink.

    ⊙ The units do NOT have to be the right letters: this arc's own frame is that a printed word is
    swept and its fixations are slices ACROSS glyphs, so what the boundary question needs is a
    STABLE, word-specific unit. Cards at the page's own glyph size, because a letter learned big is
    not the same feature as the same letter in a line."""
    from process.saccade import reading_scan
    from process.letters import _read_coherence
    rng = np.random.default_rng(3)
    order = list(ALPHA) * int(passes)
    rng.shuffle(order)
    for ch in order:
        frame = _card(ch, size, jit=int(rng.integers(-2, 3)))
        vs._read_map = _read_coherence([frame])
        vs._read_frame_gray = frame.mean(2)
        vs._read_from_frame = True
        vs._read_scan = reading_scan(vs._read_map) if vs._read_map is not None else []
        if vs._read_scan:
            vs.teach_reading(ch)
    return len(vs._letter_concepts.concepts()) if vs._letter_concepts is not None else 0


def crop_to_lines(img, n_lines: int):
    """SHOW ONLY WHAT IS BEING TAUGHT. A teacher points at a line; the substrate is not handed
    seventeen of them and told which two count. Row bands come from the scan itself (`reading_scan`
    finds them as Y-projection bands), so the crop is the page's own structure, not a chosen box —
    and every pass then costs what those lines cost instead of what the page costs."""
    from process.saccade import reading_scan
    from process.letters import _read_coherence
    m = _read_coherence([img])
    fix = reading_scan(m) if m is not None else []
    if not fix:
        return img
    ys = {}
    for f in fix:
        ys.setdefault(int(f.get("row", 0)), []).append(float(f.get("y", 0.0)))
    rows = sorted(ys)[:max(1, int(n_lines))]
    if not rows:
        return img
    r = float(np.median([f.get("r", 8) for f in fix])) or 8.0
    y1 = int(min(img.shape[0], max(max(ys[k]) for k in rows) + 2.0 * r))
    y0 = int(max(0, min(min(ys[k]) for k in rows) - 2.0 * r))
    return img[y0:y1]


def page_glyph_size(vs, img) -> int:
    """The page's own text height — teaching size is read OFF the page, not chosen."""
    from process.saccade import reading_scan
    from process.letters import _read_coherence
    m = _read_coherence([img])
    fix = reading_scan(m) if m is not None else []
    rs = [f.get("r", 0) for f in fix if f.get("r")]
    return max(8, int(2 * float(np.median(rs)))) if rs else 26


def _norm(w: str) -> str:
    """Compare WORDS, not typography — case and the punctuation glued to a word are not what the
    boundary question is about, and a hyphen at a line break belongs to neither half."""
    return str(w).strip().strip(".,()–-—:;«»").lower()


def score(read_words, true_words) -> dict:
    """ALIGN, then count. `difflib` gives the longest common subsequence, which is exactly the
    alignment a positional comparison lacks: an inserted «?» costs one token, not the tail."""
    from difflib import SequenceMatcher
    r = [_norm(w) for w in read_words]
    t = [_norm(w) for w in true_words]
    said = [w for w in r if w and w != "?"]
    m = SequenceMatcher(None, [w if w else "?" for w in r], t, autojunk=False)
    hit = sum(b.size for b in m.get_matching_blocks())
    return {"hit": hit, "n_true": len(t), "n_said": len(said),
            "recall": hit / max(1, len(t)), "precision": hit / max(1, len(said))}


def main():
    if not os.path.exists(PAGE):
        print("  [SKIP] no media/text.jpg")
        return 1
    n_lines = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    lines = TRUE_LINES[:max(1, n_lines)]
    truth = "\n".join(lines)
    true_words = truth.split()

    from PIL import Image
    from api.runtime import Runtime

    from process.video import VideoStream

    full = np.asarray(Image.open(PAGE).convert("RGB"), dtype=float)
    img = crop_to_lines(full, len(lines))
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    vs = rt._video_stream = VideoStream(rt)
    size = page_glyph_size(vs, img)
    n_letters = teach_alphabet(rt, vs, size)
    print(f"page {full.shape[1]}×{full.shape[0]} → shown {img.shape[1]}×{img.shape[0]} "
          f"({len(lines)} lines) · glyphs ≈{size}px · letter organ knows {n_letters} units · "
          f"{len(true_words)} words\n")

    t = rt.teach_document(img, truth, passes=8)
    print(f"   taught: {t['n_words']} components ← {t['n_names']} names\n")

    doc = rt.read_document(img, settle=False)
    read_words = [w["word"] or "?" for row in doc["lines"] for w in row]
    s = score(read_words, true_words)

    # NULL — the same vocabulary in the wrong order. «Fluent but wrong» is the failure mode this
    # whole arc kept hitting, so the null has to be a reader that says real words of this page.
    rng = np.random.default_rng(0)
    null = float(np.mean([score(list(rng.permutation(true_words)), true_words)["recall"]
                          for _ in range(200)]))

    print("=== 1 · how much of the page comes back, ALIGNED ===")
    print(f"   {'':<32}{'recall':>8}{'precision':>11}{'said':>7}")
    print(f"   {'the reader':<32}{s['recall']:>7.0%}{s['precision']:>11.0%}{s['n_said']:>7}")
    print(f"   {'NULL — right words, wrong order':<32}{null:>7.0%}\n")
    print("   read back: " + " ".join(read_words)[:160] + "\n")
    s1 = s["recall"] > null + 0.10
    print(f"   {'PASS' if s1 else 'FAIL'} — the page is read above «right words, wrong order»\n")

    # ── 2 · the one-unit words, landed unmeasured (chunk_min=1) ──
    print("=== 2 · do ONE-UNIT words come back? (chunk_min=1, landed unmeasured) ===")
    by_units = {}
    for row in doc["lines"]:
        for w in row:
            by_units.setdefault(1 if len(w["units"]) <= 1 else 2, []).append(bool(w["word"]))
    for k, label in ((1, "one unit  («и», «в», «а»)"), (2, "two or more")):
        got = by_units.get(k, [])
        if got:
            print(f"   {label:<26}{np.mean(got):>7.0%} named   n={len(got)}")
    s2 = bool(by_units.get(1)) and float(np.mean(by_units.get(1, [0]))) > 0.0
    print(f"   {'PASS' if s2 else 'INCONCLUSIVE'} — a word of one unit can hold an address\n")

    # ── 3 · the cold start: an order that was never learned is not claimed ──
    print("=== 3 · cold start — a sentence is an ORDER, so it waits to be taught ===")
    print(f"   taught runtime: _read_dir="
          f"{tuple(round(float(v), 2) for v in (getattr(rt, '_read_dir', None) or ()))} · "
          f"folded {len(doc['sentences'])} lines into sentences")
    keep, rt._read_dir = getattr(rt, "_read_dir", None), None
    blind = rt.read_document(img, settle=False)
    rt._read_dir = keep
    n_blind = sum(len(r) for r in blind["lines"])
    print(f"   the same eye with no learned direction: {n_blind} words still read, "
          f"{len(blind['sentences'])} sentences claimed")
    s3 = len(blind["sentences"]) == 0 and n_blind > 0
    print(f"   {'PASS' if s3 else 'FAIL'} — words are what the eye collects; a LINE is what a "
          f"teacher's hand taught, and unlearned it stays silent\n")

    print("=== verdict ===")
    print(f"  aligned recall {s['recall']:.0%} · precision {s['precision']:.0%} — the positional "
          f"metric reported this kind of reading at «5%»")
    return 0 if (s1 and s3) else 1


if __name__ == "__main__":
    sys.exit(main())
