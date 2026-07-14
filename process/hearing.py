"""Learned hearing — the substrate recognises WORDS by resonance; vosk is a teacher that atrophies.

Until now hearing was the ONE modality with no prediction in it at all (audit 2026-07-14): vosk
carried the words bottom-up, from outside the substrate, and `sound_memory` only asked «have I heard
a sound like this». Recognition was a lookup, never a settle.

⊙ WHY THE OLD FRONT COULD NOT CARRY A WORD (Igor, probe-first: «кохлея возможно вообще не несёт
смысла, только тон выше-ниже — иначе будем предсказывать непонятно что»). He was right to doubt it,
though the cause is sharper than tone: `CochlearPhaseAdapter.encode` averages the envelope over the
WHOLE clip. An average has no ORDER — so «кот» and «ток» must collapse, and measured, they do:
scripts/cochlear_meaning_probe puts «дом»≈«кит»≈«кот»≈«папа» at 1.000, i.e. *identical*. Planting a
word-attractor on that would be predicting nothing at all.

Restore time and the word comes back. `_framed` cuts the utterance into COCHLEAR_FRAMES equal
time-frames and encodes each — a fixed-length vector belief_core can hold as ONE node, with the
order intact. On that representation the same probe reads 87.7% word recognition (chance 7.7%),
anagrams and minimal pairs separate, and pitch shifts do NOT confuse identity. That is the honest
floor this module is built on.

The mechanism is not new — it is the organ the eye already uses. `VisionConcepts` is only named for
vision: it is «concept = phase attractor over some feature space», with a substrate-relative
recogniser, followed_by edges, and a top-down `expect`/`mu` prior. Sound plugs straight in, so
hearing gets active inference for free — the SAME prior that corrects «прЯвет» when reading now
corrects a smeared word when listening: what usually follows the last word primes the next one.

The teacher atrophies by construction: `hear()` settles FIRST and only calls vosk when its own read
is weak. `maturity()` reports the falling share of teacher calls — the «вес смещается к S1» curve,
now for hearing.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Optional

import numpy as np

from adapters.phase_cochlear import CochlearPhaseAdapter
from core.vision_concepts import VisionConcepts


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v

# 7 frames — the probe's optimum (k=3 → 81.5%, k=7 → 87.7%). Equal frames, not natural ones: the
# word is TIME-NORMALISED, which is what lets one node hold utterances of different tempo (the probe
# varies tempo ±18% and identity survives). Fewer frames blur the order back into a timbre.
COCHLEAR_FRAMES = 7


class LearnedHearing:
    """Heard sound → word, by the substrate's own resonance. vosk teaches; the substrate takes over."""

    def __init__(self, rt: Any, seed: int = 23):
        self.rt = rt
        self._adapter = CochlearPhaseAdapter()
        self._concepts = VisionConcepts(n_units=256, seed=seed)  # word → phase attractor (same organ)
        self._last_word: Optional[str] = None
        self._hist: deque = deque(maxlen=32)                     # recent sounds → the common component
        # «What a word I actually know resonates like» — grown from teacher-vouched hearings (Welford).
        self._match_n = 0
        self._match_mean = 0.0
        self._match_m2 = 0.0
        self.teacher_calls = 0
        self.own_calls = 0

    def _decorrelated(self, feat) -> np.ndarray:
        """Strip the «this is speech» axis that every utterance shares.

        Sounds are not like sights: any two words already resonate at cos 0.6–0.8, and a Hopfield field
        planted with CORRELATED patterns cross-talks — measured here, the raw feature separated the
        words 100% while the same feature through belief kept only 37.5%. The word survived the ear and
        died in the neocortex.

        Subtracting the running-mean recent sound (cortical divisive normalisation) removes the shared
        component and leaves what makes THIS word itself. Exactly the fix the alphabet already needed —
        there the common «ink is centred here» axis collapsed letter-belief to 3%."""
        f = _unit(np.asarray(feat, dtype=float))
        self._hist.append(f)
        if len(self._hist) < 4:                    # too few to know what «common» even is
            return f
        return _unit(f - np.mean(self._hist, axis=0))

    # ── the representation the probe validated ───────────────────────────────────────
    def _framed(self, wav) -> np.ndarray:
        """The utterance as an ORDERED sequence of cochlear frames (COCHLEAR_FRAMES × channels).

        This is the whole difference between hearing a word and hearing a timbre: the substrate's
        existing `encode` averages the clip, and an average cannot tell «кот» from «ток».

        The frame is the log ENVELOPE per channel — a FEATURE, the ear's analogue of the eye's Gabor
        envelope, which is what the concept organ expects (it unit-norms and projects its input into
        phases itself). Handing it raw cochlear PHASES instead would L2-normalise an angle — measured,
        that path recognised the wrong word 23 times out of 26."""
        x = np.asarray(wav, dtype=float).reshape(-1)
        n_ch = self._adapter.n_channels
        if x.size < COCHLEAR_FRAMES * 2:
            return np.zeros(COCHLEAR_FRAMES * n_ch)
        # A frame of a short word can be briefer than the cochlea's own impulse response; pad it so
        # the gammatone convolution still has something to run on (a hair cell doesn't fail on a
        # short sound — it just rings less).
        min_frame = int(0.04 * getattr(self._adapter, "sr", 22050)) + 2
        bounds = np.linspace(0, x.size, COCHLEAR_FRAMES + 1, dtype=int)
        frames = []
        for i in range(COCHLEAR_FRAMES):
            seg = x[bounds[i]:bounds[i + 1]]
            if seg.size < min_frame:
                seg = np.pad(seg, (0, min_frame - seg.size))
            env = np.abs(np.asarray(self._adapter.encode_complex(seg), dtype=complex))
            frames.append(np.log1p(env * 1000.0))     # cochlear log compression, as `encode` does
        return np.concatenate(frames)

    # ── learning ─────────────────────────────────────────────────────────────────────
    def learn(self, wav, word: str) -> None:
        """Bind THIS sound to that word — the teacher's label grounds the acoustic pattern. Repetition
        sharpens the attractor (a word heard once is a weak one), exactly as the eye grounds a view."""
        w = str(word or "").strip().lower()
        if not w:
            return
        feat = self._framed(wav)
        if not np.any(feat):
            return
        f = self._decorrelated(feat)
        # Before absorbing it, note how closely a word the teacher VOUCHES for matches its own PROTOTYPE.
        # That running distribution is «what hearing something I actually know feels like», and it is
        # what lets an unknown word be turned away (see `_resonate`). Measured in prototype space, not
        # phase space: the projection into the field crowds words together (a stranger resonates as
        # strongly as a friend there), while the prototype keeps them apart — known 0.60–0.95 vs unknown
        # 0.29–0.39. Ground truth comes from the teacher, so this cannot self-confirm.
        proto = self._concepts._proto.get(w)
        if proto is not None:
            c = float(_unit(proto) @ f)
            self._match_n += 1
            self._match_mean += (c - self._match_mean) / self._match_n
            self._match_m2 += (c - self._match_mean) ** 2
        self._concepts.learn(f, w)

    def knows(self, word: str) -> bool:
        return str(word or "").strip().lower() in self._concepts._proto

    @property
    def vocabulary(self) -> list:
        return sorted(self._concepts._proto)

    # ── recognition, prior-first ─────────────────────────────────────────────────────
    # A word is heard only when it stands OUT from the other words — never against an absolute bar.
    #
    # Cochlear phase space is CROWDED: any two utterances sit at cos 0.6–0.8 (the probe's «between»
    # column), where the eye's concepts sit far apart. Sight's recogniser is a false friend here, in
    # two ways, both measured: with ONE concept planted its lone-bar (0.5) is cleared by literally any
    # sound, so the first word swallows the world; and with two or three, `adaptive_resonance_threshold`
    # degenerates — the MAD of one or two neighbours is ~0, the bar collapses onto the neighbour
    # itself, and the argmax beats it BY CONSTRUCTION. Either way the substrate «recognises» a word it
    # has never heard, the vocabulary freezes, and vosk falls silent for the wrong reason entirely —
    # which would have looked exactly like success on the maturity curve.
    #
    # So: OUTLIER-among-the-others, z ≥ 2σ — the same convention the substrate already uses to decide a
    # memory resonates sharply enough to surface (SPONTANEOUS_Z_THRESHOLD). No magic floor, and it
    # needs a real distribution to speak against: below _MIN_CONTRAST words the honest answer is «не
    # знаю» (a child who knows two words does not recognise a third).
    _MIN_CONTRAST = 3
    _Z_BAR = 2.0

    def _resonate(self, feat, expect: Optional[str] = None, mu: float = 0.0) -> tuple:
        """Settle, then keep the winner only if it is an OUTLIER among the other known words."""
        settled = self._concepts._settle(feat, expect=expect, mu=mu)
        if settled is None:
            return (None, 0.0)
        nodes = self._concepts._bc._nodes
        words = list(nodes)
        if len(words) < self._MIN_CONTRAST:
            return (None, 0.0)
        sims = np.array([float(np.cos(settled - nodes[w]).mean()) for w in words])
        best = int(np.argmax(sims))
        rest = np.delete(sims, best)
        sd = float(rest.std())
        z = (float(sims[best]) - float(rest.mean())) / sd if sd > 1e-9 else 0.0
        if z < self._Z_BAR:
            return (None, float(sims[best]))
        # Standing out among the words I know is NOT enough — an unknown word stands out too, simply by
        # landing nearest to something (measured: «велосипед» and «абракадабра», never heard, scored
        # z = 3.4 and 4.4 and were named with confidence). So also ask the honest question: does this
        # sound like a word I actually know? Answered against the PROTOTYPE, and against the substrate's
        # own experience of familiar speech (mean − 2σ over teacher-vouched hearings) — no fixed floor.
        # Below it → «не знаю», and the teacher is asked. This is what keeps hearing from confabulating.
        #
        # The guard arms as soon as there is a spread to speak against (4 samples). It used to wait for
        # 8, and in the gap between «vocabulary grounded» and «guard armed» the substrate confidently
        # heard a phrase of words it had never met — the confabulation this whole bar exists to stop.
        if self._match_n >= 4:
            proto = self._concepts._proto.get(words[best])
            if proto is not None:
                sd_m = (self._match_m2 / self._match_n) ** 0.5
                if float(_unit(proto) @ feat) < self._match_mean - self._Z_BAR * sd_m:
                    return (None, float(sims[best]))
        return (words[best], float(sims[best]))

    def recognise(self, wav) -> tuple:
        """Settle the heard sound onto a word attractor, PRIMED by what usually follows the last word.

        The prior is precision-weighted the way the eye's is: bottom-up settles first, and the
        expectation only tips a read that had no clear winner — a crisply heard word overrides what
        was expected, an ambiguous one is rescued by it. Returns (word|None, score)."""
        raw = self._framed(wav)
        if not np.any(raw):
            return (None, 0.0)
        feat = self._decorrelated(raw)
        word, score = self._resonate(feat)                    # bottom-up first
        if word is None and self._last_word:                  # ambiguous → what usually follows?
            expect, conf = self._concepts.next_after(self._last_word)
            if expect:
                word, score = self._resonate(feat, expect=expect, mu=max(0.0, float(conf)))
        return (word, float(score))

    # A word is trusted on its own only once its attractor is GROUNDED — heard enough times to be a
    # prototype rather than a single impression. Without this the loop eats itself: a green attractor
    # built from ONE hearing fires on the next sound, the substrate believes it recognised something,
    # the teacher is never called, the vocabulary stops growing — and the maturity curve reports
    # triumph (measured: vocabulary froze at 3, teacher_share 0.15, and only 4 of 24 words right).
    # So the atrophy gate is EXPOSURE, not confidence: while a word is still green the teacher keeps
    # confirming it, exactly as a parent keeps naming. A child does not learn a word from one hearing.
    _MATURE_EXPOSURES = 3

    def hear(self, wav, teacher=None) -> dict:
        """One heard utterance → a word. The substrate tries FIRST; the teacher is called only when
        its own recognition comes up empty OR still rests on a green attractor — so the vosk share
        falls as the vocabulary matures, and only then.

        `teacher(wav) -> str` defaults to vosk (process.listen_words). A teacher's word is LEARNED
        (sound ↔ label) and the transition from the previous word is planted, so the sequence model
        that primes the next recognition grows out of ordinary listening."""
        word, score = self.recognise(wav)
        if word is not None and self._concepts._n.get(word, 0) < self._MATURE_EXPOSURES:
            word = None                       # heard it, but not yet often enough to trust myself
        source = "self"
        if word is None:
            if teacher is None:
                from process import listen_words
                teacher = (lambda w: listen_words.transcribe(w)) if listen_words.available() else None
            heard = (teacher(wav) or "").strip().lower() if teacher else ""
            heard = heard.split()[0] if heard else ""        # one utterance → its first word
            if not heard:
                return {"word": None, "source": "none", "score": 0.0}
            self.learn(wav, heard)
            self.teacher_calls += 1
            word, source, score = heard, "teacher", 0.0
        else:
            self.own_calls += 1
        if self._last_word and word and self._last_word != word:
            self._concepts.learn_transition(self._last_word, word)   # what follows what — the prior grows
        self._last_word = word
        return {"word": word, "source": source, "score": round(float(score), 3)}

    # ── listening to a real utterance (a PHRASE, not a single word) ──────────────────
    # A spoken turn is a stream; the substrate hears WORDS. Splitting the stream is the ear's half of
    # the problem reading has with proportional text — and it is honest to say where it ends: words
    # spoken with no gap between them stay one segment, and the teacher keeps carrying those.
    _SIL_MS = 60           # a gap shorter than this is inside a word, not between two
    _MIN_WORD_MS = 90      # anything briefer is a click, not a word

    def _segments(self, wav, sr: int) -> list:
        """Cut an utterance at its silences. The bar is the sound's OWN quiet — a fraction of its
        median energy — not a fixed dB floor, so a whisper and a shout segment alike."""
        x = np.asarray(wav, dtype=float).reshape(-1)
        win = max(1, int(sr * 0.01))                            # 10 ms frames
        n = x.size // win
        if n < 3:
            return [x] if x.size else []
        e = np.array([float(np.sqrt((x[i * win:(i + 1) * win] ** 2).mean() + 1e-12))
                      for i in range(n)])
        bar = 0.25 * float(np.median(e[e > 0])) if np.any(e > 0) else 0.0
        loud = e > bar
        segs, run = [], None
        gap = 0
        min_gap = max(1, int(self._SIL_MS / 10))
        for i, is_loud in enumerate(loud):
            if is_loud:
                if run is None:
                    run = i
                gap = 0
            elif run is not None:
                gap += 1
                if gap >= min_gap:
                    if (i - gap - run) * 10 >= self._MIN_WORD_MS:
                        segs.append(x[run * win:(i - gap) * win])
                    run, gap = None, 0
        if run is not None and (n - run) * 10 >= self._MIN_WORD_MS:
            segs.append(x[run * win:])
        return segs or ([x] if x.size else [])

    def listen(self, wav, sr: int = 22050, teacher=None) -> dict:
        """A whole spoken turn → text, hearing as much of it as it can ITSELF.

        Each segment is settled first. If the substrate recognises them all, the teacher is never
        called — that is the entire point, and it is what makes the atrophy curve real rather than
        decorative. Otherwise the teacher transcribes the turn, and its words are bound to the
        segments — but ONLY when the counts line up. A mismatch means the split disagrees with the
        teacher (running speech, an elided gap), and binding sound to the wrong label would poison
        the vocabulary for good; so nothing is learned from that turn, and it is simply carried.

        Returns {text, source: 'self'|'teacher'|'mixed'|'none', words, maturity}."""
        segs = self._segments(wav, sr)
        if not segs:
            return {"text": "", "source": "none", "words": [], "maturity": self.maturity()}

        heard = [self.recognise(s) for s in segs]
        for i, (w, _s) in enumerate(heard):                    # green attractors aren't trusted alone
            if w is not None and self._concepts._n.get(w, 0) < self._MATURE_EXPOSURES:
                heard[i] = (None, 0.0)
        words = [w for w, _ in heard]

        if all(w is not None for w in words):                  # heard the whole turn by myself
            self.own_calls += len(words)
            self._plant_sequence(words)
            return {"text": " ".join(words), "source": "self", "words": words,
                    "maturity": self.maturity()}

        if teacher is None:
            from process import listen_words
            teacher = ((lambda w: listen_words.transcribe(w, sr))
                       if listen_words.available() else None)
        told = (teacher(np.asarray(wav, dtype=float)) or "").strip().lower() if teacher else ""
        if not told:
            return {"text": "", "source": "none", "words": [],
                    "maturity": self.maturity()}
        self.teacher_calls += 1
        t_words = told.split()
        if len(t_words) == len(segs):                          # the split agrees → safe to bind
            for seg, w in zip(segs, t_words):
                self.learn(seg, w)
            self._plant_sequence(t_words)
        self.own_calls += sum(1 for w in words if w is not None)
        source = "mixed" if any(w is not None for w in words) else "teacher"
        return {"text": told, "source": source, "words": t_words,
                "maturity": self.maturity()}

    def _plant_sequence(self, words: list) -> None:
        """What follows what — the sequence prior grows out of ordinary listening."""
        prev = self._last_word
        for w in words:
            if prev and w and prev != w:
                self._concepts.learn_transition(prev, w)
            prev = w
        self._last_word = prev

    # ── the «weight shifts to S1» curve, for hearing ─────────────────────────────────
    def maturity(self) -> dict:
        """The falling share of teacher calls — the falsifiable sign that hearing is being learned
        (planning/learned-hearing.md: «доля обращений к STT на ЗНАКОМОЙ речи ПАДАЕТ»). Without it,
        it is far too easy to believe the substrate hears when the teacher is quietly doing the work."""
        total = self.teacher_calls + self.own_calls
        return {
            "vocabulary": len(self._concepts._proto),
            "teacher_calls": self.teacher_calls,
            "own_calls": self.own_calls,
            "teacher_share": round(self.teacher_calls / total, 3) if total else 1.0,
        }
