"""Буквы, чтение страниц и рисование — этаж НА зрении, не входящий в тракт.

Вынесен из `video.py` без единой правки тела: смешаны они были только расположением. Тракт судится
`scene_truth`/`object_truth`/`object_vitals`, этот этаж — `alphabet_probe` и книжными пробами.
"""
from __future__ import annotations

from typing import Optional

import os

import numpy as np

from process.retina_ops import _grey, _read_coherence
from utils.swallow import swallowed


class LettersFloor:
    """Чтение и рисование как примесь к потоку: `look_page` → буквы → слова, и рука в обратную сторону."""

    def look_page(self, image, coarse: "float | None" = None) -> list:
        """ОДИН фронт-энд чтения: карта чернил → скан фиксаций → БУКВА В КАЖДОЙ. Возвращает скан.

        ⊙⊙ Он был в ТРЁХ КОПИЯХ — `see_page`, `see_page_words` и `perceive` внутри пробы, каждая
        строила `_read_map`/`_read_scan` сама. Пока копии совпадали, это выглядело безобидно; стоило
        добавить стадию (дистанцию чтения) в одну — и гейт стал СЛЕП к ней по построению, потому что
        гнал свою. Тракт, питающийся нулём, поймано вопросом «а сработал ли он».
        ⇒ Стадия теперь одна, и проба обязана звать ЕЁ, а не воспроизводить.

        ⊗⊗ И КОПИЙ БЫЛО НЕ ТРИ, А ЧЕТЫРЕ (08-11): `attend_page` и `learn_cards` строили тот же
        разбор своими руками, а разошлись копии не стадией, а СОСТАВОМ — здесь не ставились
        `_read_labels`. Пять полей меняются ВМЕСТЕ (это один разбор одной страницы), но ставились
        порознь, и потребитель ловил половину от новой страницы, половину от прошлой.
        **Померено:** после `look_page(Б)` скан от Б (3 буквы), меток 10 — от А, и `read_line()`
        отдавал строку ПРЕДЫДУЩЕЙ страницы. ⇒ разбор кладётся ЦЕЛИКОМ, одним местом.
        ⊙ Метки тут не лишняя работа: `see_page`/`see_page_words` всё равно звали `_recognise_letter`
        по каждой фиксации СРАЗУ ПОСЛЕ — теперь они читают готовое, и распознавание одно."""
        import numpy as _np
        from process.saccade import reading_scan
        arr = _np.asarray(image, dtype=float)
        self._read_map = _read_coherence([arr])
        self._read_frame_gray = _grey(arr)
        self._read_from_frame = True
        self._read_scan = ([] if self._read_map is None else
                           (reading_scan(self._read_map, coarse=float(coarse)) if coarse is not None
                            else reading_scan(self._read_map)))
        self._read_labels = [self._recognise_letter(f) for f in self._read_scan]
        return self._read_scan

    # ⊗ АВТО-ДИСТАНЦИЯ ЧТЕНИЯ построена, измерена и снята: приближать страницу целиком нельзя —
    # грубый канал начинает иначе решать границы слов. Нормируется ПАТЧ, а не страница
    # (`planning/rejected.md`: ресемплинг готовой страницы).
    _GLYPH_CANON = int(os.environ.get("GLYPH_CANON", 24))

    def _canonical_glyph(self, src):
        """Привести патч буквы к КАНОНИЧЕСКОЙ высоте — иначе один и тот же глиф даёт разные признаки.

        ⊙⊙⊙ Расхождение НЕ в кропе: он уже пропорционален строке (`fix["r"]` ≈ полстроки, патч 2r), то
        есть при шрифте 64 это ~36×36 px, а при 16 — ~14×14. Масштаб не инвариантен у БАНКА: ядра Gabor
        заданы в ПИКСЕЛЯХ, поэтому на патче 36 px они видят тонкую структуру, а на 14 px — грубую, и
        одна и та же буква приходит РАЗНЫМ числом отсчётов. Мерено (`letter_scale_probe`): тот же кегль
        100%, ДРУГОЙ — 58%, и падение ровно с отношением размеров (64→40 шесть из шести, 64→16 одна из
        шести и вырождение в два ответа).
        ⇒ Отсюда и вся история «почему всё подано крупно»: не фовея такая, а буква, выученная с карточки,
        не узнаётся в странице. Инвариантность нужна ОРГАНУ, и вот она.

        ⊗ И это НЕ снятая авто-дистанция. Там ресемплилась ВСЯ СТРАНИЦА ДО сегментации, из-за чего грубый
        канал иначе решал границы слов (слово рассыпалось на буквы). Здесь нормируется только ПАТЧ, уже
        ПОСЛЕ того как скан решил границы — ровно то разделение, что и в вентральном потоке: сегментация
        идёт по сетчаточной картинке, узнавание size-tolerant.
        ⊙ Высота, а не квадрат: буквы в строке делят ВЫСОТУ, а ширина у них разная («ш» шире «е»).
        Нормируя по высоте и сохраняя аспект, убираем масштаб и оставляем ширину значащей.
        ⊙ Канон 36 px = 6 ячеек сетки × 6 отсчётов на ячейку — то же правило, которым замерен аппетит
        чтения (ячейке нужно ≥2 px, комфорт 3); здесь взято с запасом, потому что ядро банка 21 px.
        ⚠ Апскейл информации не добавляет: мелкий глиф остаётся размытой версией того же признака — это
        и есть узнавание на расстоянии, а не фокус."""
        a = np.asarray(src, dtype=float)
        if a.ndim != 2 or a.size < 16:
            return a
        h = a.shape[0]
        if h <= 0 or abs(h - self._GLYPH_CANON) <= 1:
            return a
        k = float(self._GLYPH_CANON) / float(h)
        if not (0.15 <= k <= 8.0):
            return a
        from scipy.ndimage import zoom as _zoom
        return _zoom(a, [k, k], order=1)

    def _letter_feature(self, fix, learn: bool = False):
        """A fixation's DECORRELATED retinotopic foveal feature — the letter's signature. encode_local keeps
        WHERE the strokes sit (a glyph is its stroke MAP, not a pooled orientation sum); then subtract the
        running-mean recent letter (cortical divisive-norm) to strip the «ink is centred here» common
        component that otherwise collapses belief. `learn` feeds the baseline. None on an empty crop.

        The SOURCE is the CLEAN frame for a static page (dark ink → the same edges a human reads, no motion
        needed — this is what a glyph IS), and the read-map only for motion-defined text where the frame
        carries no static form. Recognising on the processed read-map blurred the glyph (probe: 64% vs 100%
        on the clean frame); the read-map's job is to say WHERE the text is, the frame's is WHAT it is."""
        from_frame = getattr(self, "_read_from_frame", False)
        gray = getattr(self, "_read_frame_gray", None)
        src = None
        if from_frame and gray is not None:
            H, W = gray.shape
            x, y, rr = int(fix["x"]), int(fix["y"]), int(fix["r"])
            c = gray[max(0, y - rr):min(H, y + rr), max(0, x - rr):min(W, x + rr)]
            if c.size >= 16:
                src = 255.0 - c.astype(float)            # dark ink → bright, matching read-map polarity
        if src is None:
            rm = self._read_map
            if rm is None:
                return None
            x, y, rr = int(fix["x"]), int(fix["y"]), int(fix["r"])
            H, W = rm.shape
            crop = rm[max(0, y - rr):min(H, y + rr), max(0, x - rr):min(W, x + rr)]
            if crop.size < 16:
                return None
            src = (crop * 255.0)
        src = self._canonical_glyph(src)
        v = np.abs(np.asarray(self._retina.encode_local(src.astype(float), grid=6)))
        n = float(np.linalg.norm(v))
        if n < 1e-9:
            return None
        f = v / n
        # ⊙⊙ THE BASELINE IS LEARNED, NOT RUNNING — and `learn` finally does what this docstring always
        # said it did. It was appended UNCONDITIONALLY, so reading a WORD refilled the baseline with
        # that word's own letters (4-8 fixations, read over and over, against maxlen 60): the mean
        # stopped being «ink is centred here» and became «this word», so subtracting it removed
        # exactly what those letters share. Measured: 6/6 letters on shuffled cards, then 0/3 of the
        # same letters inside a word — wrong, but STABLY wrong, because the contaminating context was
        # itself stable. A decorrelator has to be the baseline of the ALPHABET, held still while
        # reading, or it cancels the signal it exists to expose.
        if learn:
            self._letter_hist.append(f)
        if len(self._letter_hist) < 4:
            return f
        d = f - np.mean(self._letter_hist, axis=0)       # decorrelate: strip the common «a glyph is here» axis
        nd = float(np.linalg.norm(d))
        return d / nd if nd > 1e-9 else d

    def _recognise_letter(self, fix):
        """The letter belief settles onto at this fixation, or None (unsure → not yet taught / between glyphs).
        A «space» fixation (the eye jumping a word-gap) reads as a blank, not a glyph."""
        if fix.get("space"):
            return " "
        f = self._letter_feature(fix)
        if f is None:
            return None
        word, _score = self._letter_concepts.recognize(f)
        return word

    def teach_reading(self, text: str) -> int:
        """Ground the CURRENT scan's fixations to a named line («это SUP») — the teacher that decays. The
        fixation count rarely equals the letter count (the sweep over-samples), so map each fixation to the
        proportional letter of `text`; many passes average the smear out. Returns how many glyphs were fed."""
        chars = [c for c in str(text or "").strip() if not c.isspace()]
        letter_fix = [f for f in self._read_scan if not f.get("space")]   # spaces aren't glyphs to ground
        if not letter_fix or not chars:
            return 0
        n = 0
        M = len(chars)
        for k, fix in enumerate(letter_fix):
            f = self._letter_feature(fix, learn=True)
            if f is None:
                continue
            self._letter_concepts.learn(f, chars[min(M - 1, int(k / len(letter_fix) * M))])
            n += 1
        # teacher decays as the alphabet is grounded — the more distinct glyphs learned, the less it leans
        # on naming (weight to S1), the same maturation curve shape/semantic use.
        self._read_teacher_w = float(max(0.0, 1.0 - len(self._letter_concepts.concepts()) / 33.0))
        return n

    def learn_cards(self, labeled_frames, passes: int = 6) -> int:
        """Learn glyphs from named CARDS (one letter per card) — how a child learns the alphabet: shown a
        big clean letter and told its name. Each card is perceived as a STILL page (static read-map, centred
        fixation, recognise on the crisp frame) and grounded. Interleaved passes so the decorrelation
        baseline mixes letters. `labeled_frames` = [(label, HxWx3 frame)…]. Returns distinct glyphs learned."""
        import random as _rnd
        items = list(labeled_frames)
        order = items * max(1, int(passes))
        _rnd.Random(1).shuffle(order)
        for label, frame in order:
            # ⊙ Карточка — та же неподвижная страница: разбор берётся ОДНИМ фронт-эндом, а не
            # собирается заново (четвёртая копия жила здесь и расходилась составом, 08-11).
            if not self.look_page(frame):
                continue
            self.teach_reading(str(label))
            self._imprint_form(str(label))               # …and imprint its DRAWABLE form (shape-memory)
        return len(self._letter_concepts.concepts())

    def _imprint_form(self, label: str, store=None, src=None) -> None:
        """Seal a canonical DRAWABLE form — the dense edge-energy field of what's attended, kept compact per
        label so the hand can reproduce it with NO copy present (a human draws «А», or a triangle, from
        memory). A SEPARATE trace from the belief recognition key (grid-6 decorrelated — a blob if
        reconstructed): the shape you can DRAW ≠ the key you RECOGNISE by, as in a brain. `store` is the dict
        it lands in (glyphs → `_letter_forms`; named shapes/objects → `_object_forms`); `src` overrides the
        source image (else the attended field)."""
        label = (label or "").strip()
        if not label:
            return
        held = self._held_ink_field(src=src)
        if held is None:
            return
        from scipy.ndimage import zoom
        field = held[0]
        h, w = field.shape                               # downsample to a max side of ~48 — a few hundred
        s = 48.0 / max(h, w)                             # floats/glyph, plenty for the pen (probe-checked)
        if s < 1.0:
            field = zoom(field, (s, s), order=1)
        (self._letter_forms if store is None else store)[label] = field.astype(np.float32)

    def _whole_shape_feature(self, gray):
        """One feature for the WHOLE attended shape — a shape/object is ONE thing, not a text line. Crop to
        the ink bbox, encode retinotopically (WHERE the strokes sit), decorrelate against recent SHAPES (its
        own baseline, so «a form is centred here» doesn't collapse belief — the same cure letters use)."""
        g = np.asarray(gray, dtype=float)
        if g.ndim == 3:
            g = _grey(g)
        mx = float(g.max())
        if mx < 5:
            return None
        ys, xs = np.where(g < 0.6 * mx)                  # the ink
        if len(xs) < 8:
            return None
        crop = (mx - g)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]   # dark ink → bright
        v = np.abs(np.asarray(self._retina.encode_local(crop.astype(float), grid=6)))
        n = float(np.linalg.norm(v))
        if n < 1e-9:
            return None
        f = v / n
        self._form_hist.append(f)
        if len(self._form_hist) < 3:
            return f
        d = f - np.mean(self._form_hist, axis=0)
        nd = float(np.linalg.norm(d))
        return d / nd if nd > 1e-9 else d

    def teach_form(self, name: str, frame) -> bool:
        """Learn how a NAMED thing looks — «это треугольник» while showing it (ONE shape/object per frame).
        Two traces, as for letters: RECOGNISE it (whole-shape feature → name, in its own concept store) AND
        imprint its DRAWABLE form (`_object_forms`, so the hand draws it FROM MEMORY). What it has NOT been
        shown, it honestly can't draw/name. Returns True if a form was captured."""
        name = str(name or "").strip()
        if not name:
            return False
        feat = self._whole_shape_feature(frame)          # RECOGNISE: the whole shape's signature → its name
        if feat is not None:
            self._form_concepts.learn(feat, name.lower())
        self._imprint_form(name.lower(), store=self._object_forms, src=np.asarray(frame))   # DRAW: its form
        self.teach_words([name])
        return name.lower() in self._object_forms

    def recognise_form(self, frame, thr: float = 0.30, expect: Optional[str] = None,
                       mu: float = 0.6, context: bool = False):
        """Name a shape/object the eye is shown — settle its whole-shape feature to the nearest LEARNED form
        concept. Returns (name, score), or (None, score) when nothing is learned/resonates («не знаю»).

        Active inference, PRECISION-WEIGHTED: first read bottom-up. A CLEAR percept (a definite winner) is
        returned as-is — the EXPECTATION never overrides a sharp signal. Only when the read is AMBIGUOUS (no
        clear winner) does an `expect`-ation tip the settle toward it (`belief_core._settle`'s top-down pull)
        — the brain corrects the uncertain, not the obvious. A real triangle stays a triangle even if you
        expected a square; a genuinely ambiguous shape becomes the expected one.

        `expect` is the honest expectation channel — a caller/context that KNOWS what's likely. `context=True`
        additionally lets the substrate's OWN prediction (`next_after` of the last shape) prime perception and
        learns the transition — but it is OPT-IN, not the default: with a heavily-ambiguous input there is no
        reliable bottom-up guard, so an over-eager auto-prior would name an UNKNOWN thing as the expectation
        (probe 2026-07-14) — breaking «честно не знаю». So autonomy stays behind a confident, real sequence."""
        feat = self._whole_shape_feature(frame)
        if feat is None:
            return (None, 0.0)
        exp = (expect or "").strip().lower() or None
        if exp is None and context:                              # the substrate's OWN expectation from context
            prev = getattr(self, "_last_form_name", None)
            if prev:
                nxt, _ = self._form_concepts.next_after(prev)
                exp = nxt
        name0, s0 = self._form_concepts.recognize(feat)          # bottom-up (no prior)
        result, score = (name0, s0)
        if not (name0 is not None and s0 >= thr) and exp is not None:   # ambiguous → let the expectation decide
            name1, s1 = self._form_concepts.recognize(feat, expect=exp, mu=mu)
            if name1 is not None and s1 >= thr:
                result, score = name1, s1
        result = result if (result is not None and score >= thr) else None
        if result is not None and context:                       # grow the world-model + remember for next time
            prev = getattr(self, "_last_form_name", None)
            if prev and prev != result:
                self._form_concepts.learn_transition(prev, result)
            self._last_form_name = result
        return (result, float(score))

    def _recall_form(self, name: str):
        """The drawable field recalled from memory for a name — a glyph (case-tolerant) OR a learned
        shape/object. Upsampled to a drawable resolution. None if it was never imprinted — i.e. the
        substrate has NOT seen this and honestly can't draw it."""
        small = None
        for forms in (getattr(self, "_letter_forms", {}), getattr(self, "_object_forms", {})):
            for k in (name, name.upper(), name.lower()):
                if k in forms:
                    small = forms[k]
                    break
            if small is not None:
                break
        if small is None:
            return None
        from scipy.ndimage import zoom
        h, w = small.shape
        s = 96.0 / max(h, w)                             # up to a smooth drawing size; the pen is size-agnostic
        return zoom(small.astype(float), (s, s), order=1) if s > 1.0 else small.astype(float)

    def knows_form(self, name: str) -> bool:
        """Has the substrate learned how `name` looks (a glyph or a shown shape/object)? The honest gate for
        «нарисуй X» — draw it if known, else say it doesn't know."""
        return self._recall_form(name) is not None

    def read_line(self) -> str:
        """The recognised text of the current scan, in reading order — «□» where belief is unsure. The
        UI shows this; empty until glyphs are taught."""
        if not self._read_labels:
            return ""
        return "".join((w if w else "□") for w in self._read_labels)

    def read_aloud_text(self) -> str:
        """The recognised line CLEANED for the voice — unsure fixations dropped, the sweep's over-sampled
        repeats collapsed (8 fixations over 6 glyphs read «SUUP22CH» → «SUP2CH»). This string goes to the
        substrate's OWN formant voice (ipa via espeak → formants), so the eye reads it aloud in its own
        voice — the glyph→sound half of «vision→phonemes», closing sight to speech (roadmap)."""
        out = []
        for w in self._read_labels:
            if w and (not out or out[-1] != w):     # drop «□», collapse consecutive duplicates (incl. spaces)
                out.append(w)
        return "".join(out).strip()                 # no leading/trailing space from an edge word-gap

    # ── predictive reading (the brain is a PREDICTOR — a word prior corrects noisy letters) ────────
    def teach_words(self, words) -> int:
        """Add KNOWN words to the reading prior. A read word with letter-noise settles to the nearest known
        word — «прЯвет»→«привет» — the top-down correction the audit flagged missing (recognition was purely
        bottom-up, per-letter). The substrate also knows the words IT writes and the words in its own
        vocabulary; this is the explicit-teaching channel."""
        n0 = len(self._word_memory)
        for w in words or []:
            w = str(w).strip().lower()
            if len(w) >= 2 and w.isalpha():
                self._word_memory.add(w)
        return len(self._word_memory) - n0

    def _known_words(self) -> list:
        """The reading prior's vocabulary: words explicitly taught / written PLUS the substrate's own
        vocabulary (frequent word-nodes in the graph — it corrects toward words it has actually met)."""
        words = set(self._word_memory)
        try:
            for n in getattr(self.rt.graph, "nodes", [])[-400:]:
                for tok in str(getattr(n, "text", "") or "").split():
                    tok = "".join(ch for ch in tok.lower() if ch.isalpha())
                    if len(tok) >= 3:
                        words.add(tok)
        except Exception:
            swallowed()
        return list(words)

    @staticmethod
    def _resemble(a: str, b: str) -> float:
        """Letter resemblance ∈ [0,1] — case-blind, length-aware (a same-length word with one swapped letter
        scores above a longer near-match). The metric the word prior settles by."""
        import difflib
        a, b = a.lower(), b.lower()
        r = difflib.SequenceMatcher(None, a, b).ratio()
        if len(a) == len(b) and a:
            r = 0.5 * r + 0.5 * (sum(x == y for x, y in zip(a, b)) / len(a))
        return r

    def _correct_word(self, w: str, thr: float = 0.62) -> str:
        """Settle a noisy read word to the nearest KNOWN word (top-down prior), or keep it if nothing
        resonates enough — a non-word must NOT be forced onto a real word (the brain corrects «прЯвет», not
        gibberish). A word of the SAME length gets a small bonus (a 6-letter noisy read prefers a 6-letter
        known word — the length is strong evidence), which rescues even 3-letters-wrong reads without pulling
        gibberish onto a word. Case of the original is kept."""
        raw = (w or "").strip()
        core = raw.replace("□", "")
        if len(core) < 2:
            return raw
        best, bs = None, 0.0
        for kw in self._known_words():
            s = self._resemble(core, kw)
            if len(kw) == len(core):
                s = min(1.0, s + 0.12)                    # same length = strong evidence it's this word
            if s > bs:
                bs, best = s, kw
        if best is None or bs < thr or best.lower() == core.lower():
            return raw
        return best.upper() if core.isupper() else best   # preserve ALL-CAPS shout, else the known spelling

    def see_page(self, image) -> list:
        """LOOK AT A STILL PAGE and return the units the eye holds, in reading order — the one entry
        both the probe and the UI use, so «как субстрат читает» is a single tract rather than two
        similar ones. A shown word / picture becomes: ink contrast (`_read_coherence`) → a fixation
        per component (`reading_scan`) → the letter organ's read of each.

        ⊙ These units are NOT guaranteed to be letters, and that is measured, not a caveat: a printed
        word's gaps fall under the scan's split threshold, so the word is ONE component and gets swept
        at a fixed step (кот → 4 fixations, молоко → 8). The units are stable and word-specific, which
        is all the floor above needs — a word is recognised by its own address, not by its letters."""
        self.look_page(image)
        return [w for f, w in zip(self._read_scan, self._read_labels)
                if not f.get("space") and w and w != " "]

    def see_page_words(self, image, coarse: float = 3.0) -> list:
        """A page → its WORDS, in reading order: rows top→bottom, words left→right.

        The scan already lays the order down (`reading_scan`: rows are Y-bands, components run
        left→right inside a row) and it already knows where one word ends — a printed word's letter
        gaps fall under the split threshold, so ONE component IS one word. That component index is
        all this needs; nothing is re-segmented. Returns [{row, word, units}] where `units` are what
        the letter organ holds at each fixation — stable and word-specific, not necessarily letters."""
        import numpy as _np
        self.look_page(image, coarse=float(coarse))
        groups: dict = {}
        meta: dict = {}
        order: list = []
        for f, u in zip(self._read_scan, self._read_labels):
            if f.get("space"):
                continue
            key = (int(f.get("row", 0)), int(f.get("comp", 0)))
            if key not in groups:
                groups[key] = []
                meta[key] = {"gap": float(f.get("gap", 0.0)), "lead": float(f.get("lead", 0.0)),
                             "x": float(f.get("x", 0.0)), "y": float(f.get("y", 0.0)),
                             "r": float(f.get("r", 8.0)),
                             "box": [float(f.get("x", 0.0))] * 2}
                order.append(key)
            meta[key]["box"] = [min(meta[key]["box"][0], float(f.get("x", 0.0))),
                                max(meta[key]["box"][1], float(f.get("x", 0.0)))]
            if u and u != " ":
                groups[key].append(u)
        out = [{"row": k[0], "word": k[1], "units": groups[k], "gap": meta[k]["gap"],
                "lead": meta[k]["lead"], "x": meta[k]["x"], "y": meta[k]["y"],
                # …and WHERE ON THE PAGE it stands, so the reader can go back and look at it again
                "box": meta[k]["box"], "r": meta[k]["r"]}
               for k in order if groups[k]]
        # ⊙⊙ THE ORDER IS LEARNED, NOT DECLARED (Igor 07-25: «мозг выучивает, что слово пишется слева
        # направо… а у арабов наоборот»). Where the substrate has learned a reading direction
        # (`rt._read_dir`, laid down whenever a teacher names a line), the page is walked along IT.
        # With no experience the scan's own left→right, top→bottom fallback stands — that is the
        # cold start, not the law.
        d = getattr(self.rt, "_read_dir", None)
        if d is not None:
            dx, dy = float(d[0]), float(d[1])
            n = (dx * dx + dy * dy) ** 0.5
            if n > 1e-6:
                dx, dy = dx / n, dy / n
                # project each word onto the learned direction; the line step is what breaks ties
                # along the learned direction, grouped by the PERPENDICULAR (the line): for a
                # direction d=(dx,dy) the across-axis is (-dy, dx) — a line is a band of equal
                # across-value, and within it words are ordered by how far along d they sit
                out.sort(key=lambda w: (round((-w["x"] * dy + w["y"] * dx) / 40.0),
                                        w["x"] * dx + w["y"] * dy))
        return out

    def read_corrected(self) -> str:
        """The read line PASSED THROUGH the word prior — each word settled to the nearest known word. This is
        predictive reading: bottom-up letters give a noisy guess, the top-down lexicon corrects it. Falls back
        to the raw line word-for-word when nothing is known / resonates."""
        line = self.read_aloud_text()
        if not line:
            return ""
        return " ".join(self._correct_word(w) for w in line.split())

    # ── drawing (the hand reproduces the held wave — the motor echo of sight) ──────────────────
    def _held_ink_field(self, src=None):
        """The wave the eye HOLDS of what it sees, as an edge-energy field for the pen to follow: the
        retina's OWN dense Gabor energy (`phase_visual._bank`), cropped to where the contours are. This is
        the VIVID imprint (the form seen now), not the dim grid-6 recall a belief concept stores — you draw
        crisply only what you see clearly. It is LETTER-AGNOSTIC — edge energy is edge energy — so a shown
        SHAPE or picture is redrawn as a line-drawing, not only text. `src` overrides the source image; else
        the attended page, else the last frame the eye saw. Returns (field, (y0, x0)) or None."""
        gray = src
        if gray is None:
            gray = getattr(self, "_read_frame_gray", None)          # attended text
        if gray is None:
            gray = getattr(self, "_last_frame_arr", None)           # else the last picture the eye saw — redraw it
        if gray is None:
            return None
        g = np.asarray(gray, dtype=float)
        if g.ndim == 3:
            g = _grey(g)
        ink = 255.0 - g                                  # |Gabor| is polarity-blind, so this is identity for an
        E = self._retina.edge_energy(ink)                # image; for text it keeps dark ink bright (read polarity)
        if E is None:                                    # STROKE scale — the pen follows detail, not gist
            return None
        ys, xs = np.where(E > 0.25 * float(E.max()))
        if len(xs) < 8:
            return None
        pad = 4
        y0, y1 = max(0, ys.min() - pad), min(E.shape[0], ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(E.shape[1], xs.max() + pad)
        return E[y0:y1, x0:x1], (int(y0), int(x0))

    def draw(self, letter: Optional[str] = None, image=None) -> dict:
        """The hand reproduces a held wave as a pen trajectory — the motor twin of reading aloud, its ink
        legible to the eye that held it (sight→hand→sight). Sources of the held wave:
          • `letter` → recall its IMPRINTED form from memory (a human draws «А» without a copy); {} if
            that glyph was never learned.
          • `image` → REDRAW a shown picture (any form — the pen follows edge energy, letter-agnostic).
          • else → the VIVID field of whatever the eye sees now (attended text, or the last frame).
        Field → `pen_trajectory` (the inverse projector) → `render_ink`. Stores + returns the stroke path
        (with pen-up breaks), the ink, and the coord space (`frame_hw`) the trajectory lives in."""
        letter = str(letter or "").strip()
        is_scene = False
        if letter:
            field = self._recall_form(letter)
            if field is None:
                self._drawing = None
                return {}
            oy = ox = 0
            frame_hw = [int(field.shape[0]), int(field.shape[1])]
        else:
            # a shown picture (or the last frame). A COLOUR painting is PAINTED — its colour fields laid
            # down (a filled scene is not a contour: the sun/sky have no edges to trace); thin line-art and
            # text are TRACED by the contour pen. Split by whether the picture actually carries colour.
            rgb_src = None
            if image is not None and np.asarray(image).ndim == 3:
                rgb_src = np.asarray(image, dtype=float)
            else:
                lf = getattr(self, "_last_frame_arr", None)
                if lf is not None and np.asarray(lf).ndim == 3:
                    rgb_src = np.asarray(lf, dtype=float)
            if rgb_src is not None and self._is_colourful(rgb_src):
                return self._paint_image(rgb_src)
            held = self._held_ink_field(src=image)
            if held is None:
                self._drawing = None
                return {}
            field, (oy, ox) = held
            is_scene = True
            base = image if image is not None else getattr(self, "_read_frame_gray", None)
            if base is None:
                base = getattr(self, "_last_frame_arr", None)
            base = np.asarray(base) if base is not None else None
            frame_hw = [int(base.shape[0]), int(base.shape[1])] if base is not None else [int(field.shape[0]), int(field.shape[1])]
        from process.drawing import pen_trajectory, render_ink
        local = pen_trajectory(field, max_points=8000 if is_scene else 4000)   # a scene has many contours
        ink = render_ink(local, field.shape, brush=self._PEN_BRUSH)
        traj = [(float(x + ox), float(y + oy), bool(d)) for (x, y, d) in local]   # → page / field coords
        strokes = 1 + sum(1 for (_, _, d) in local if not d) if local else 0
        self._drawing = {"traj": traj, "ink": ink, "origin": (oy, ox), "frame_hw": frame_hw,
                         "hw": [int(field.shape[0]), int(field.shape[1])], "strokes": int(strokes),
                         "from_memory": bool(letter)}
        # COLOUR — the pen draws contours (V1 edges are achromatic), but tints each stroke by the PERCEIVED
        # colour there: a coarse (blurred) read of the source, since the substrate's colour sense is low-res,
        # not pixel-exact. Only for a colour scene — letters/mono redraws stay the default ink colour.
        if is_scene:
            src_rgb = image if (image is not None and np.asarray(image).ndim == 3) else None
            if src_rgb is None:
                lf = getattr(self, "_last_frame_arr", None)
                src_rgb = lf if (lf is not None and np.asarray(lf).ndim == 3) else None
            if src_rgb is not None:
                self._drawing["colors"] = self._perceived_colors(traj, np.asarray(src_rgb, dtype=float))
        return self._drawing

    def _perceived_colors(self, traj, rgb):
        """One coarse perceived colour per trajectory point — a blurred read of the source (the substrate
        sees colour at low spatial resolution). Returns [[r,g,b]…] uint8 parallel to `traj`, for the UI to
        tint each stroke the colour the eye held there."""
        from scipy.ndimage import gaussian_filter
        perc = np.stack([gaussian_filter(rgb[:, :, c], 6) for c in range(3)], -1)
        H, W = perc.shape[:2]
        out = []
        for (x, y, _d) in traj:
            c = perc[min(H - 1, max(0, int(y))), min(W - 1, max(0, int(x)))]
            out.append([int(c[0]), int(c[1]), int(c[2])])
        return out

    @staticmethod
    def _is_colourful(rgb) -> bool:
        """Does the picture carry real COLOUR (a painting/photo) vs be near-grey line-art? Mean saturation
        over the non-near-white pixels. High → paint the colour fields; low → trace contours."""
        rgb = np.asarray(rgb, dtype=float)
        if rgb.ndim != 3:
            return False
        mx = rgb.max(2); mn = rgb.min(2)
        sat = (mx - mn) / (mx + 1e-6)
        ink = mx < 245                                   # ignore the paper
        # 0.03 cleanly splits a pastel painting (measured 0.09) from grey line-art (exactly 0 — R=G=B)
        return bool(ink.any()) and float(sat[ink].mean()) > 0.03

    def _paint_image(self, rgb) -> dict:
        """PAINT a colour picture — the hand shades its perceived colour FIELDS. A filled painting is not a
        contour: a boustrophedon sweep lays colour where the picture differs from its paper (the corners'
        background), leaving paper for the background. Reproduces sun/sky/ground as colour where a contour
        pen would catch only sharp edges. Colour is the coarse perceived hue (low-res colour sense); the
        rows are a plausible shading motion, wide-brushed (`line_w`) so they fill."""
        from scipy.ndimage import gaussian_filter
        rgb = np.asarray(rgb, dtype=float)
        H, W, _ = rgb.shape
        perc = np.stack([gaussian_filter(rgb[:, :, c], 3) for c in range(3)], -1)
        bg = np.mean([perc[0, 0], perc[0, -1], perc[-1, 0], perc[-1, -1]], 0)
        brush, step, tol = 4, 6, 30.0
        traj, colors = [], []
        down = False
        for gy in range(brush, H - brush, step):
            xs = list(range(brush, W - brush, step))
            if (gy // step) % 2:
                xs = xs[::-1]
            for gx in xs:
                col = perc[gy, gx]
                if float(np.linalg.norm(col - bg)) < tol:
                    down = False                         # background → lift, leave the paper bare
                    continue
                traj.append((float(gx), float(gy), bool(down)))
                colors.append([int(col[0]), int(col[1]), int(col[2])])
                down = True
            down = False                                 # lift at each row's end
        ink = _grey(perc) / 255.0                        # luminance placeholder (a painting isn't read back)
        strokes = 1 + sum(1 for (_, _, d) in traj if not d) if traj else 0
        self._drawing = {"traj": traj, "ink": ink, "origin": (0, 0), "frame_hw": [H, W],
                         "hw": [H, W], "strokes": int(strokes), "from_memory": False,
                         "colors": colors, "paint": True, "line_w": step}
        return self._drawing

    def write(self, text: str, height: int = 72, gap: int = 22, space: int = 44) -> dict:
        """WRITE a word — the hand spells a held thought, glyph by glyph from memory, laid left-to-right.
        The motor twin of reading a LINE aloud: `read_aloud_text` sounds the recognised line, `write`
        draws one. Each letter is recalled (`_recall_form`) and its pen trajectory offset by a running
        cursor, with a lift between glyphs; the ink is rendered from the combined path (one source of
        truth). Unknown / unlearned glyphs advance the cursor as a blank. {} if nothing could be written."""
        from process.drawing import pen_trajectory, render_ink
        from scipy.ndimage import zoom
        text = str(text or "")
        cursor = float(gap)
        pad = 8
        traj: list = []
        for ch in text:
            if ch.isspace():
                cursor += space
                continue
            fld = self._recall_form(ch)
            if fld is None:
                cursor += space                          # unlearned glyph → a gap, not a guess
                continue
            f = zoom(fld, (height / fld.shape[0], height / fld.shape[0]), order=1)
            local = pen_trajectory(f)
            if not local:
                cursor += space
                continue
            for (x, y, d) in local:
                traj.append((float(x + cursor), float(y + pad), bool(d)))
            traj.append((traj[-1][0], traj[-1][1], False))   # lift the pen between glyphs
            cursor += f.shape[1] + gap
        if not traj:
            self._drawing = None
            return {}
        hw = [height + 2 * pad, int(cursor + gap)]
        ink = render_ink(traj, (hw[0], hw[1]), brush=self._PEN_BRUSH)
        strokes = 1 + sum(1 for (_, _, d) in traj if not d)
        self.teach_words(text.split())               # the substrate KNOWS the words it writes — a reading prior
        self._drawing = {"traj": traj, "ink": ink, "origin": (0, 0), "frame_hw": hw, "hw": hw,
                         "strokes": int(strokes), "from_memory": True, "text": text}
        return self._drawing

    def drawing_ink(self):
        """The pen's ink as a uint8 raster (0 = paper, 255 = ink) — for preview + for feeding the drawing
        back through the reading eye. None until `draw()` / `write()` has run."""
        d = getattr(self, "_drawing", None)
        if not d:
            return None
        return (np.clip(d["ink"], 0.0, 1.0) * 255).astype(np.uint8)

    def read_drawing(self) -> str:
        """Read the pen's OWN ink back — the eye attends its drawing as a page and recognises it. This is
        the closure of sight→hand→sight (the twin of hearing back what the voice said). Returns the read
        line, «» if nothing is drawn. The page ADAPTS to the ink width, so a single glyph or a whole
        written word both land at reading size. Note: this re-attends the ink (the held wave is now it)."""
        ink = self.drawing_ink()
        if ink is None:
            return ""
        from PIL import Image
        ih, iw = ink.shape
        gh = 72; gw = max(1, int(iw * gh / ih))          # fixed reading height, width by aspect (words go wide)
        g = np.asarray(Image.fromarray(ink).resize((gw, gh)), float)
        H, W = gh + 60, gw + 60                          # margins so fixations sit inside the field
        page = np.full((H, W), 245.0)
        y0 = (H - gh) // 2; x0 = 30
        page[y0:y0 + gh, x0:x0 + gw] = 245.0 - g          # ink dark on light
        self.look_page(np.stack([page] * 3, -1))
        return self.read_corrected()                      # predictive read-back: the word prior fixes letter noise
