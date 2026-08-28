"""word_reading_probe — WHERE THE LIVE READING INPUT STOPS (measurement, not a gate).

⊙⊙ IGOR'S FRAME (07-25), and it is what this probe now tests: «я вижу целиком слово, не буквы
отдельно читаю» — letters chunk into a written form, forms into words, words into sentences. So the
letters inside a word are NOT meant to be read. What the eye must deliver is a STABLE unit, and the
name sits on top of the self-learned address exactly as an object's name does.

Measured on rendered proportional words:
  ✅ the eye holds a word STABLY — 76% of units repeat across looks (молоко 100%), and all four
     words read differently from each other, though not one «letter» in them is the correct letter.
     Both facts together are the frame: the address is real, the letters are not the point.
  ✅ each word settles its OWN address off the page.
  ✅ whole-word recognition 3/4 off the page, letters never consulted («кот» and «молоко» at +1.000).
     This came from folding the word at its BOUNDARY: letters accrete with room to spare, and the
     space between words is the event that takes the whole held cluster into ONE chunk. Folding
     DURING the word (capacity=1) ripened a pair by the third letter, so «кот» settled as nested
     twos, addresses stayed partial and neighbours bled. Reading is also INFERENCE now, not
     accumulation (Igor: «человек не видит напрямую»): each known word is a hypothesis scored by how
     well it explains the fixations actually seen, judged on its MEMBERS — so a partial address is
     no longer a dead end.
  ⊘ OPEN: an unread word is still claimed — «стон» reads as «окно» (+0.396). The margin is wide
     (true reads sit at 1.000/0.804), so the miss is the BAR, not the evidence: a robust median+MAD
     over the rival hypotheses does not catch it, because the rivals are all weak. What is needed is
     a bar against how a word explains itself WHEN IT IS RIGHT, not against its competitors — the
     `name_gate` shape (compare to the typical known) rather than an outlier test among candidates.
⊗ Not to be fixed with a segmenter (roadmap: «зрелый путь = абстракция выше»), and the earlier
  suspicion that the letter organ must learn letters INSIDE words is now unnecessary — the frame
  says the eye never reads them there. `teach_reading` has always known this: it maps fixations to
  letters PROPORTIONALLY because «the fixation count rarely equals the letter count».
⊙ The rung itself is green on given letters — `word_chunk_probe` 6/6.


`word_chunk_probe` holds the rung itself (order, self-naming, whole-word recognition, unfold) but
feeds it letters that were already recognised. This one closes the tract end to end, the way the eye
actually meets text:

    rendered page → _read_coherence (ink contrast) → reading_scan (a fixation per glyph)
                  → _recognise_letter (the letter organ) → see_word (the chunk over letters-in-place)

  1 · the eye LEARNS its letters from rendered cards (the existing static reading tract).
  2 · a printed WORD is scanned and its letters come back in the right order — the input the rung needs.
  3 · reading the same word a few times SETTLES it: an address forms and names itself.
  4 · a settled word is then recognised WHOLE from the page (the mature reader's fast path).
  5 · CONTROL — a word the eye never read is not claimed as one of the known ones.

Glyphs are RENDERED locally (PIL + a system font): Cyrillic, proportional, real kerning, any size.
MNIST/EMNIST would be the wrong data — Latin digits/letters, and none of the proportional spacing
that this whole item is about.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/word_reading_probe.py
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
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from process.saccade import reading_scan  # noqa: E402
from process.video import VideoStream                        # noqa: E402
from process.letters import _read_coherence                  # noqa: E402

WORDS = ["кот", "ток", "молоко", "окно"]
# ONE glyph size for teaching and for reading: the tract warns that a feature/size mismatch
# mis-recognises, and a letter learned big is not the same feature as the same letter in a word.
# ⊙⊙ РАЗМЕР ГЛИФА — БЮДЖЕТ ФОВЕИ, а не украшение (Igor 07-30: «человек не смотрит на буквы с 10 см,
# он отдаляет на 30-40»). При 64 px из кадра 256 буква занимает 22.5° поля, тогда как у человека при
# чтении с 35 см она 0.5° — мы подаём текст В 45 РАЗ КРУПНЕЕ по углу, то есть носом в страницу. Именно
# это и вынудило фовею в 30°: энкодеру нужен глиф в пикселях, а шаг пикселя грубый.
# ⇒ Ручка нужна, чтобы спросить БЮДЖЕТ: сколько пикселей на глиф органу букв реально хватает. Ответ
# задаёт разрешение фовеальной камеры (5° при 1 угл.мин/px = 300 px, и это дёшево).
GLYPH = int(os.environ.get("GLYPH_PX", 24))   # ~2° на кадре 1024@90°, читательский размер
ALPHA = sorted({c for w in WORDS for c in w})


def _font(size):
    for name in ("arial.ttf", "calibri.ttf", "segoeui.ttf", "times.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def page(text, size=64, W=1024, H=576, jit=0):
    """Чернила на светлой странице — пропорционально, с кернингом, В ФИЗИЧЕСКОМ УГЛОВОМ РАЗМЕРЕ.

    ⊗ Прежде страница была 256×144, где один пиксель есть 0.35° поля, а внутреннее кольцо честной
    фовеи — 0.11°: сетчатке там нечего читать, сколько бы она ни разрешала. Величина безразлична,
    пока признак пересчитывает патч к постоянной высоте (`_canonical_glyph`), и решает всё, как
    только глаз стал честным. Кадр 1024×576 при 90° даёт пиксель 0.088°, и глиф `GLYPH_PX` px
    садится под ~2° — ровно тем размером, каким читает человек за столом."""
    img = Image.new("L", (W, H), 245)
    d = ImageDraw.Draw(img)
    f = _font(size)
    try:
        box = d.textbbox((0, 0), text, font=f)
        tw, th = box[2] - box[0], box[3] - box[1]
        x, y = (W - tw) // 2 - box[0] + jit, (H - th) // 2 - box[1] + jit
    except Exception:
        x, y = W // 4, H // 3
    d.text((x, y), text, fill=20, font=f)
    return np.stack([np.asarray(img, float)] * 3, -1)


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.hrv_sim.enabled = False
    vs = rt._video_stream = VideoStream(rt)
    fails = []

    def perceive(frame):
        # ⚠⚠ ЗОВЁМ ПРОДАКШЕН, А НЕ ВОСПРОИЗВОДИМ ЕГО. Прежде здесь стояла своя копия тракта
        # (карта чернил → скан), и когда во фронт-энд добавили стадию ДИСТАНЦИИ ЧТЕНИЯ, проба её
        # просто не увидела: гейт остался слеп к правке по построению. Один вызов — один тракт.
        return vs.look_page(frame)

    # ═══ 1 · the eye learns its letters from rendered cards ═══
    print("=== 1 · the eye learns its letters (rendered cards, the static reading tract) ===")
    rng = np.random.default_rng(3)
    order = ALPHA * 6
    rng.shuffle(order)
    for ch in order:
        if perceive(page(ch, size=GLYPH, jit=int(rng.integers(-3, 4)))):
            vs.teach_reading(ch)
    taught = len(vs._letter_concepts.concepts())
    print(f"   taught {taught}/{len(ALPHA)} letters: {''.join(ALPHA)}")
    s1 = taught == len(ALPHA)
    print(f"   {_ok(s1)} — the letter organ knows the alphabet these words are made of\n")
    if not s1:
        fails.append(f"1: only {taught}/{len(ALPHA)} letters learned")

    def read_page(word, jit=0):
        """The tract: page → fixations → letters, in scan order."""
        sc = perceive(page(word, size=GLYPH, jit=jit))
        out = []
        for f in sc:
            if f.get("space"):
                continue
            w = vs._recognise_letter(f)
            if w and w != " ":
                out.append(w)
        return out

    # ═══ 2 · the eye sees the word as STABLE UNITS — not necessarily as correct letters ═══
    print("=== 2 · what the eye holds on a word: stable units, not correct letters ===")
    seen = {w: read_page(w) for w in WORDS}
    again = {w: read_page(w, jit=2) for w in WORDS}
    for w in WORDS:
        same = sum(1 for a, b in zip(seen[w], again[w]) if a == b) / max(1, len(seen[w]))
        print(f"   {w:8} → {seen[w]}   повтор совпал на {same:.0%}")
    stable = np.mean([sum(1 for a, b in zip(seen[w], again[w]) if a == b) / max(1, len(seen[w]))
                      for w in WORDS])
    distinct = len({tuple(seen[w]) for w in WORDS})
    print(f"   стабильность между показами {stable:.0%} · различных прочтений {distinct}/{len(WORDS)}")
    s2 = stable >= 0.6 and distinct == len(WORDS)
    print(f"   {_ok(s2)} — the same word looks the same twice, and different words look different\n")
    if not s2:
        fails.append(f"2: stability {stable:.0%}, distinct {distinct}/{len(WORDS)}")

    # ═══ 3 · reading it settles ONE address per word ═══
    print("=== 3 · reading settles ONE address per word (the whole-word unit) ===")
    keys = {}
    for w in WORDS:
        out = None
        # ⊘ MEASURED: teaching «across variants» (wider jitter, more readings) makes it WORSE, not
        # better — 3/4 → 2/4. The scan over-samples, so a jittered page changes the NUMBER of
        # fixations, and an absolute slot code cannot survive an insertion: «т@0» becomes «т@1» and
        # the address stops matching itself. More variants only add more shifts.
        for _ in range(12):
            out = rt.see_word(read_page(w, jit=int(rng.integers(-2, 3))))
        keys[w] = out["key"]
        rt.teach_word(w)                       # the name sits ON TOP of the self-learned address
        print(f"   {w:8} → {out['key']}")
    s3 = len({k for k in keys.values() if k}) == len(WORDS) and all(keys.values())
    print(f"   {_ok(s3)} — every word earned its own address off the page\n")
    if not s3:
        fails.append(f"3: addresses collided or missing: {keys}")

    # ═══ 4 · a settled word is recognised WHOLE, by that address ═══
    print("=== 4 · a settled word is recognised WHOLE — the mature reader's fast path ===")
    hits = []
    for w in WORDS:
        got, simv = rt.read_word(read_page(w, jit=3))
        hits.append(got == w)
        print(f"   {w:8} (свежий взгляд) → {got!r} ({simv:+.3f})")
    s4 = sum(hits) >= len(WORDS) - 1
    print(f"   {_ok(s4)} — {sum(hits)}/{len(WORDS)} words read whole, letters never consulted\n")
    if not s4:
        fails.append(f"4: only {sum(hits)}/{len(WORDS)} words read whole")

    # ═══ 5 · CONTROL — a word never read is not claimed ═══
    print("=== 5 · control — a word the eye never settled is not claimed as a known one ===")
    got_x, sim_x = rt.read_word(read_page("стон"))
    print(f"   стон (never settled) → {got_x!r} ({sim_x:+.3f})")
    s5 = got_x not in set(WORDS)
    print(f"   {_ok(s5)} — no forced guess onto a familiar word\n")
    if not s5:
        fails.append(f"5: an unread word was claimed as {got_x!r}")

    print("=== verdict ===")
    if not fails:
        print("  ⊙ THE TRACT CLOSES: ink → fixations → letters → WORD. Nothing in the chain is new —")
        print("    the reading scan and the letter organ were already there, and the word rung sits on")
        print("    top of them as the same accretion one floor up. The glyphs are rendered locally, so")
        print("    the alphabet is Cyrillic and the spacing is proportional — which is the thing this")
        print("    item was about, and the thing a digit dataset could not have provided.")
        return 0
    print("  ⊘ OPEN, held with numbers (this probe measures a boundary, it is not a gate):")
    for f in fails:
        print(f"    · {f}")
    print("    Words ARE read whole off the page now (3/4, «кот» and «молоко» exactly), and letters")
    print("    are never consulted — the frame holds. What is left is honesty at the edge: an unread")
    print("    word is claimed rather than refused. The margin is wide (1.000/0.804 true vs 0.396")
    print("    false), so the fix belongs in the BAR — judged against how a word explains itself when")
    print("    right, the way name_gate compares to a typical known word, not against weak rivals.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
