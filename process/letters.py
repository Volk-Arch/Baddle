"""Буквы, чтение страниц и рисование — этаж НА зрении, не входящий в тракт.

Вынесен из `video.py` без единой правки тела: смешаны они были только расположением. Тракт судится
`scene_truth`/`object_truth`/`object_vitals`, этот этаж — `alphabet_probe` и книжными пробами.
"""
from __future__ import annotations

from typing import Optional

import os

import numpy as np

from adapters.eye import _grey
from utils.swallow import swallowed


class LettersFloor:
    """Чтение и рисование как примесь к потоку: `look_page` → буквы → слова, и рука в обратную сторону."""

    _PEN_BRUSH = 2.2

    def _declare_letters(self) -> None:
        """Состояние ЭТОГО этажа, объявленное здесь же. Прежде оно жило в `VideoStream.__init__`
        вместе с состоянием канала, сетчатки и объектного этажа — шестнадцать имён чужого дома."""
        from collections import deque as _deque

        from core.vision_concepts import VisionConcepts
        self._read_frames = _deque(maxlen=16)   # окно карты чернил; ~16 кадров — оптимум MT
        self._read_map = None                   # 1 − согласие направлений: буквы светлые
        self._read_scan = []                    # путь фиксаций [{x,y,r,row}] в порядке чтения
        self._read_labels = []                  # буква, на которую село убеждение (None = не уверен)
        self._read_tick = 0                     # счётчик прореживания дорогого прохода
        self._letter_concepts = VisionConcepts(n_units=256, seed=29)

        self._read_teacher_w = 1.0              # спад учителя: 1 = опора на называние, →0 по мере выучивания
        self._drawing = None                    # последний рисунок {traj, ink, …} — моторное эхо чтения
        self._letter_forms = {}                 # отпечатанная РИСУЕМАЯ форма глифа
        self._object_forms = {}                 # то же для НАЗВАННОЙ вещи, которую глаз видел
        self._form_concepts = VisionConcepts(n_units=256, seed=31)   # узнавание ФОРМ, отдельно от букв

        self._last_form_name = None             # последняя названная форма — приор для следующей
        self._word_memory = set()               # ЗНАЕМЫЕ слова: приор сверху, правящий шум букв

    def _read_step(self, _l) -> None:
        """ЕСТЬ ЛИ ЗДЕСЬ СТРАНИЦА — и если есть, прочесть её: чернила → скан → буква в каждой.

        Вопрос принадлежит ЭТОМУ этажу: объектный спрашивает «что за вещь», этот — «нет ли
        тут текста». Жил внутри `_track_object` вместе со всем состоянием чтения."""
        from process.video import _temporal_activity
        # ⊗ Здесь стоял зажим по `_depth_map` — «есть стерео-карта ⇒ это сцена, а не страница».
        #   Карта не ставилась НИ ОДНИМ писателем (потребитель без производителя), то есть условие
        #   было тождественно истинным; снято вместе с Ψ.
        e_compact = any(0.01 < float(m.mean()) < 0.6 for m in _temporal_activity(self._frames))
        text_here = False
        if not e_compact:
            from adapters.eye import _grey as _g
            g = _g(np.asarray(_l))                       # ⊙ чтению нужен весь кадр
            mx = float(g.max())                          # dark ink is a MINORITY on a light page, so measure
            ink = float((g < 0.6 * mx).mean()) if mx > 5 else 0.0   # the fraction notably darker than the paper
            static_text = (0.01 < ink < 0.5) and (mx - float(g.min()) > 40)   # dark structure on a light field
            text_here = static_text or bool(self._coherence_summary().get("present"))
        if text_here:
            self._read_frames.append(g)
            self._read_tick += 1
            fw = np.asarray(list(self._read_frames), dtype=float)
            moved = (float((fw - fw.mean((1, 2), keepdims=True)).std(0).mean())
                     if len(self._read_frames) > 1 else 0.0)
            is_static = moved <= 0.5
            # STATIC contrast is cheap → recompute every tick (a page is read at a glance); MOTION energy is
            if is_static or self._read_map is None or self._read_tick % 4 == 1:
                rm = _read_coherence(list(self._read_frames))
                if rm is not None:
                    from process.saccade import reading_scan
                    self._read_map = rm
                    self._read_scan = reading_scan(rm)
                    self._read_frame_gray = g            # recognise on the crisp glyph for a still page
                    self._read_from_frame = is_static
                    self._read_labels = [self._recognise_letter(f) for f in self._read_scan]
        else:
            if self._read_frames:
                self._read_frames.clear()
            self._read_map = None
            self._read_scan = []
            self._read_labels = []
            self._read_from_frame = False

    def look_page(self, image, coarse: "float | None" = None) -> list:
        """ОДИН фронт-энд чтения: карта чернил → скан фиксаций → БУКВА В КАЖДОЙ. Возвращает скан."""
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

    def _gaze_feature(self, page, x: float, y: float):
        """ЧТО ВИДИТ ГЛАЗ, СЕВ В ЭТУ ТОЧКУ. Один орган на всё — буква, форма, вещь, место.

        ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛ ТРЕТИЙ ГЛАЗ ТРАКТА, и все четыре его действия были лекарствами от бед,
        которых у лог-полярной сетчатки нет по построению:
          · ВЫРЕЗКА патча — потому что равномерная сетчатка иначе не даёт разрешения туда, куда
            смотришь; она же и портила, меняя УГЛОВОЙ РАЗМЕР вещи;
          · КАНОНИЗАЦИЯ высоты к 24 px — заплата на ту же рану, и ею же куплены прежние «100%»:
            орган ДЕЛАЛ ВИД, что буква всегда одного размера;
          · ВЫЧИТАНИЕ БЕГУЩЕГО СРЕДНЕГО — самодельная декорреляция, третья в тракте, со своей
            длиной окна; у глаза она в самом тракте (делительная нормировка ДО фазы);
          · ПОЛЯРНОСТЬ `255 − c` — модуль габора одинаков у чернил на белом и белого на чернилах.
        ⊙ `reading_probe` называл стену прямо: «отсутствующий адаптивный пространственный whitening
        сетчатки (center-surround, DC-структура)». Ядро габора без среднего есть центр-окружение,
        снятое линейно, а нормировка есть тот самый whitening.
        ⊙ Перевод пикселей в угол идёт ОДНИМ фокусом на обе оси (`gaze_px`) — на этом месте стояла
        ошибка, из-за которой вертикальный взгляд промахивался в W/H раз, и она одна держала весь
        прежний вывод «глаз не заменяет орган букв».
        """
        from adapters.eye import default_eye, gaze_px
        a = np.asarray(page, dtype=float)
        if a.ndim != 2 or a.size < 64:
            return None
        H, W = a.shape
        if not (0 <= x < W and 0 <= y < H):
            return None
        g = gaze_px(float(x) - W * 0.5, -(float(y) - H * 0.5), a.shape)
        return default_eye().look(a, gaze=g).env

    def _letter_feature(self, fix, learn: bool = False):
        """Признак глифа — взгляд, севший на него.

        The SOURCE is the CLEAN frame for a static page (dark ink → the same edges a human reads, no motion
        needed — this is what a glyph IS), and the read-map only for motion-defined text where the frame
        carries no static form. The read-map's job is to say WHERE the text is, the frame's is WHAT it is."""
        gray = getattr(self, "_read_frame_gray", None)
        page = gray if (getattr(self, "_read_from_frame", False) and gray is not None) else self._read_map
        if page is None:
            return None
        return self._gaze_feature(page, fix["x"], fix["y"])

    def _recognise_letter(self, fix):
        """The letter belief settles onto at this fixation, or None (unsure → not yet taught /
        between glyphs). A «space» fixation (the eye jumping a word-gap) reads as a blank, not a
        glyph."""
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
        """Признак ЦЕЛОЙ вещи — тот же взгляд, севший в середину её чернил. Вещь есть ОДНО, а не
        строка, поэтому взгляд ставится разом, а не бежит по фиксациям. Ни вырезки по рамке, ни
        своей базы декорреляции — см. `_gaze_feature`."""
        g = np.asarray(gray, dtype=float)
        if g.ndim == 3:
            g = _grey(g)
        mx = float(g.max())
        if mx < 5:
            return None
        ys, xs = np.where(g < 0.6 * mx)                  # the ink
        if len(xs) < 8:
            return None
        return self._gaze_feature(g, 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max()))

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
        """Name a shape/object the eye is shown — settle its whole-shape feature to the nearest
        LEARNED form concept. Returns (name, score), or (None, score) when nothing is
        learned/resonates («не знаю»)."""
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
        """The drawable field recalled from memory for a name — a glyph (case-tolerant) OR a
        learned shape/object. Upsampled to a drawable resolution. None if it was never imprinted —
        i.e. the substrate has NOT seen this and honestly can't draw it."""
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
        """Has the substrate learned how `name` looks (a glyph or a shown shape/object)? The honest
        gate for «нарисуй X» — draw it if known, else say it doesn't know."""
        return self._recall_form(name) is not None

    def read_line(self) -> str:
        """The recognised text of the current scan, in reading order — «□» where belief is unsure.
        The UI shows this; empty until glyphs are taught."""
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
        """The reading prior's vocabulary: words explicitly taught / written PLUS the substrate's
        own vocabulary (frequent word-nodes in the graph — it corrects toward words it has actually
        met)."""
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
        """Letter resemblance ∈ [0,1] — case-blind, length-aware (a same-length word with one
        swapped letter scores above a longer near-match). The metric the word prior settles by."""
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
        """A page → its WORDS, in reading order: rows top→bottom, words left→right."""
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
        d = getattr(self.rt, "_read_dir", None)
        if d is not None:
            dx, dy = float(d[0]), float(d[1])
            n = (dx * dx + dy * dy) ** 0.5
            if n > 1e-6:
                dx, dy = dx / n, dy / n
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
        retina's OWN dense Gabor energy, cropped to where the contours are. This is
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
        if is_scene:
            src_rgb = image if (image is not None and np.asarray(image).ndim == 3) else None
            if src_rgb is None:
                lf = getattr(self, "_last_frame_arr", None)
                src_rgb = lf if (lf is not None and np.asarray(lf).ndim == 3) else None
            if src_rgb is not None:
                self._drawing["colors"] = self._perceived_colors(traj, np.asarray(src_rgb, dtype=float))
        return self._drawing

    def _perceived_colors(self, traj, rgb):
        """One coarse perceived colour per trajectory point — a blurred read of the source (the
        substrate sees colour at low spatial resolution). Returns [[r,g,b]…] uint8 parallel to
        `traj`, for the UI to tint each stroke the colour the eye held there."""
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
        """Does the picture carry real COLOUR (a painting/photo) vs be near-grey line-art? Mean
        saturation over the non-near-white pixels. High → paint the colour fields; low → trace
        contours."""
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
        """The pen's ink as a uint8 raster (0 = paper, 255 = ink) — for preview + for feeding the
        drawing back through the reading eye. None until `draw()` / `write()` has run."""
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
        # ⭐ ЧЕРНИЛА ПРЕДЪЯВЛЯЮТСЯ В ТОМ ЖЕ УГЛОВОМ РАЗМЕРЕ, В КАКОМ ГЛАЗ УЧИЛСЯ. Прежде здесь стояла
        # ПОСТОЯННАЯ ВЫСОТА 72 px на странице 132 px — то есть глиф во ВСЁ ПОЛЕ (~57°) на кадре, где
        # фовее нечего читать. Это было безразлично, пока признак канонизировал патч к 24 px, и стало
        # решающим, как только орган стал честным: у сетчатки размер вещи есть часть вопроса.
        # ⊙ Страница берётся полноразмерной (1024 по ширине), а глиф — 2° по высоте, ровно как
        # карточка обучения. Слово идёт в ширину само, аспект не трогается.
        ih, iw = ink.shape
        W = 1024
        f = (W * 0.5) / np.tan(np.radians(90.0) * 0.5)
        gh = max(6, int(round(2.0 * f * np.tan(np.radians(2.0) * 0.5))))
        gw = max(1, int(iw * gh / ih))                   # ширина по аспекту (слова идут широкими)
        g = np.asarray(Image.fromarray(ink).resize((gw, gh)), float)
        W = max(W, gw + 60)
        H = max(576, gh + 60)                            # поля, чтобы фиксации сидели внутри кадра
        page = np.full((H, W), 245.0)
        y0 = (H - gh) // 2; x0 = (W - gw) // 2
        page[y0:y0 + gh, x0:x0 + gw] = 245.0 - g          # ink dark on light
        self.look_page(np.stack([page] * 3, -1))
        return self.read_corrected()                      # predictive read-back: the word prior fixes letter noise


# ⊗⊗ КАРТА ЧЕРНИЛ ПЕРЕЕХАЛА СЮДА ИЗ `process/retina_ops` (снесён с Ψ 08-27). Это орган ЧТЕНИЯ,
# а не примитив сетчатки: он спрашивает «нет ли тут текста», и уйдёт вместе с этим этажом.
_ME_KERNELS: dict = {}   # пространственные квадратурные габоры по ориентации — не зависят от кадра


def grey_stack(frames):
    """ОКНО КАДРОВ КАК СЕРАЯ СТОПКА — цветные переводятся, серые берутся как есть. → (T, H, W)."""
    return np.array([_grey(f) if np.ndim(f) == 3 else np.asarray(f, dtype=float) for f in frames],
                    dtype=float)


def _read_coherence(frames):
    """READING map — where TEXT sits, letters BRIGHT. STATIC form is the BASIS (how a human reads — no
    movement needed): dark ink on a light page is a contrast anomaly, seen at a glance. MOTION is an OVERLAY
    (Adelson-Bergen MT), used only where static contrast can't carry the text — a motion-defined captcha, or
    a still text a moving field would swamp. ONE map, the stronger source per pixel: static wins a page,
    motion a captcha (probe 2026-07-13, Igor «а как человек распознаёт без движения?» — статика первична,
    движение надстройка, как в V1: краёв даёт и сетчатка, и MT).

    ONE decision — is the field STILL or MOVING? A still page → STATIC contrast (inverted luminance, dark
    ink → bright). A moving field → MOTION energy (`_motion_energy_coherence`, which covers BOTH a
    motion-defined captcha AND a static text over a moving background — the coherence DIP). You don't read
    contrast off a boiling noise field, and you don't need motion off a still page; the world's own motion
    picks the organ, as in the eye."""
    from scipy.ndimage import gaussian_filter
    if frames is None or len(frames) == 0:
        return None
    full = np.array([(_grey(f) if np.ndim(f) == 3 else np.asarray(f, dtype=float))
                     for f in frames], dtype=float)
    T = full.shape[0]
    moved = (float((full - full.mean((1, 2), keepdims=True)).std(0).mean()) if T > 1 else 0.0)
    if moved > 0.5 and T >= 6:                           # the field MOVES → motion-defined / static-on-moving
        return _motion_energy_coherence(full)
    last = full[-1]                                      # the field is STILL → static contrast (a page)
    inv = 1.0 - last / (float(last.max()) + 1e-9)        # dark ink → bright, light page → ~0
    static = gaussian_filter(np.clip(inv - float(np.median(inv)), 0.0, None), 1.0)
    hi = float(static.max())
    return static / hi if hi > 1e-9 else None


def _motion_energy_coherence(full, ds: int = 1):
    """MT direction-coherence anomaly (Adelson-Bergen motion-energy, no cv2) — the MOTION half of reading.
    Text where movement-coherence DEVIATES from the field: a motion-defined glyph in noise (a coherence
    PEAK) or a still glyph over a moving field (a DIP). Downsampled for cost; returns a [0,1] map at the
    FULL frame size, or None if the window is still (nothing moves → no motion signal)."""
    from scipy.ndimage import gaussian_filter
    from scipy.signal import fftconvolve
    from PIL import Image
    st = full[:, ::ds, ::ds].astype(float)
    st = st - st.mean((1, 2), keepdims=True)
    T, H, W = st.shape
    if H < 8 or W < 8 or float(st.std()) < 1e-3:         # a still window has no motion to read
        return None
    tt = np.arange(-4, 5)                                # temporal quadrature — fast(odd)/slow(even) → direction
    tcos = (np.exp(-tt ** 2 / 8.0) * np.cos(2 * np.pi * 0.18 * tt))[:, None, None]
    tsin = (np.exp(-tt ** 2 / 8.0) * np.sin(2 * np.pi * 0.18 * tt))[:, None, None]
    if not _ME_KERNELS:
        # ⊙ ЯДРО ПЕРЕЕХАЛО СЮДА, К СВОЕМУ ЕДИНСТВЕННОМУ ЧИТАТЕЛЮ (08-28, старый банк снесён): чётная
        # и нечётная половины суть действительная и мнимая части ОДНОГО комплексного габора — это
        # мерено (`twice_probe`, 08-26), поэтому копии здесь нет, есть переезд.
        def _gabor(theta, freq, sigma=3.0, size=21):
            half = size // 2
            _y, _x = np.mgrid[-half:half + 1, -half:half + 1]
            xt = _x * np.cos(theta) + _y * np.sin(theta)
            yt = -_x * np.sin(theta) + _y * np.cos(theta)
            return (np.exp(-(xt ** 2 + yt ** 2) / (2 * sigma ** 2))
                    * np.exp(1j * 2 * np.pi * freq * xt))
        for th in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            g = _gabor(th, 0.28, sigma=3.0, size=13)
            _ME_KERNELS[th] = (g.real, g.imag)
    vx = np.zeros((H, W)); vy = np.zeros((H, W)); tot = np.zeros((H, W))
    for th, (ge, go) in _ME_KERNELS.items():
        # ONE batched FFT over the whole stack (axes 1,2 = space), then a batched temporal convolution.
        se = fftconvolve(st, ge[None], mode="same", axes=(1, 2))
        so = fftconvolve(st, go[None], mode="same", axes=(1, 2))
        a = fftconvolve(se, tcos, mode="same", axes=0); b = fftconvolve(so, tsin, mode="same", axes=0)
        c2 = fftconvolve(so, tcos, mode="same", axes=0); d = fftconvolve(se, tsin, mode="same", axes=0)
        e_pos = ((a - b) ** 2 + (c2 + d) ** 2).mean(0)
        e_neg = ((a + b) ** 2 + (c2 - d) ** 2).mean(0)
        net = e_pos - e_neg
        vx += net * np.cos(th); vy += net * np.sin(th)
        tot += e_pos + e_neg
    coh = gaussian_filter(np.sqrt(vx ** 2 + vy ** 2) / (tot + 1e-6), 2.0)
    rm = np.abs(coh - float(np.median(coh)))             # the coherence anomaly (peak OR dip)
    lo, hi = float(rm.min()), float(rm.max())
    if hi <= lo:
        return None
    rm = (rm - lo) / (hi - lo)
    Hf, Wf = full.shape[1], full.shape[2]
    if (H, W) != (Hf, Wf):
        rm = np.asarray(Image.fromarray((rm * 255).astype("uint8")).resize((Wf, Hf), Image.BILINEAR), float) / 255.0
    return rm
