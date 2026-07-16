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
# ⊙ More frames (10) lift whole-word recognition on a real mouth (69→75%, record2 LOO) but do NOT
# sharpen CONSONANTS — equal frames dilute the brief onset with the shared vowel, and 10 tripped the
# synth cold-start gate. Sharper consonants want onset-emphasis / natural-rate frames, not more equal
# ones — its own chunk, deferred.
COCHLEAR_FRAMES = 7


class LearnedHearing:
    """Heard sound → word, by the substrate's own resonance. vosk teaches; the substrate takes over."""

    def __init__(self, rt: Any, seed: int = 23):
        self.rt = rt
        self._adapter = CochlearPhaseAdapter()
        self._concepts = VisionConcepts(n_units=256, seed=seed)  # word → phase attractor (same organ)
        self._last_word: Optional[str] = None
        self._assoc: dict = {}                                   # {prev: {cur: weight}} — Hebbian succession, graph-free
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
        """Name the sound by its nearest decorrelated PROTOTYPE, kept only if that winner is an
        OUTLIER among the other known words — and lifted toward what the last word predicts.

        Decides on the prototype, NOT the belief settle. Measured on a real mouth (record2, LOO):
        the settle denoises a little but over-commits, confabulating a heard word onto an acoustic
        NEIGHBOUR (кот→тик) — 42% confidently wrong; the word survived the ear and died in the
        neocortex. The decorrelated prototype the organ already keeps carries ~2× the settle's
        recognition, so deciding on it HALVES the confabulation into honest «не знаю» (defer → the
        teacher) at no cost to what it gets right. The settle's one real job here — hosting the
        top-down prior — becomes a precision-weighted lift on the EXPECTED word's match, so active
        inference survives: an ambiguous sound tips to what usually follows, a crisp one overrides it."""
        proto = self._concepts._proto
        words = list(proto)
        if len(words) < self._MIN_CONTRAST:
            return (None, 0.0)
        # `feat` is already unit-normed + decorrelated by `_decorrelated`, the same form the match
        # distribution below was accumulated on — so the decision and the guard speak one language.
        sims = np.array([float(_unit(proto[w]) @ feat) for w in words])   # RAW bottom-up match
        decide = sims
        if expect in proto and mu > 0.0:
            # Top-down prior — lift the EXPECTED word for the DECISION only, by up to the honesty
            # margin (_Z_BAR·σ at full confidence): a confident context can tip an ambiguous sound
            # by as much as the bar it must clear, no more. The lift moves WHICH word wins, never
            # WHETHER — the guard below reads the RAW match, so the prior cannot conjure a word the
            # ear did not hear. Measured on real connected speech (record4): rescues «тик» «с
            # полуслова» and lifts context-rescue 2/4→3/4, without hallucinating an absent word.
            decide = sims.copy()
            decide[words.index(expect)] += self._Z_BAR * float(mu) * float(sims.std())
        best = int(np.argmax(decide))
        rest = np.delete(decide, best)
        sd = float(rest.std())
        z = (float(decide[best]) - float(rest.mean())) / sd if sd > 1e-9 else 0.0
        if z < self._Z_BAR:
            return (None, float(sims[best]))
        # Standing out among the words I know is NOT enough — an unknown word stands out too, simply by
        # landing nearest to something (measured: «велосипед» and «абракадабра», never heard, scored
        # z = 3.4 and 4.4 and were named with confidence). So also ask the honest question: does this
        # match as well as a word I actually KNOW usually matches its prototype? — the running mean − 2σ
        # over teacher-vouched hearings, over the RAW bottom-up match (NOT the lifted one: the prior tips
        # which word, the ear says whether it's there at all). Below it → «не знаю», the teacher is asked.
        if self._match_n >= 4:
            sd_m = (self._match_m2 / self._match_n) ** 0.5
            if float(sims[best]) < self._match_mean - self._Z_BAR * sd_m:
                return (None, float(sims[best]))
        return (words[best], float(sims[best]))

    # ── the prior, WITHOUT a graph ────────────────────────────────────────────────────
    # «What follows what» was a followed_by edge planted in the neocortex (belief_core), and the ear
    # walked that little directed graph for its expectation. It doesn't need one. The context is
    # already the last word; the succession is a Hebbian weight over the words themselves, read back
    # in FEATURE space — the successors summed into one expected feature, resonated against the
    # prototypes. Measured on real connected speech (record4), this graph-free prior matched the edge
    # graph's rescue AND predicted adj→noun cleaner (the directed edges mispredicted сильный→кот where
    # the association got it right). The graph is a scaffold the association subsumes — so the ear
    # stops planting edges and reads its own field. (belief_core keeps its edges for vision/route.)
    def _associate(self, prev: str, cur: str) -> None:
        """cur followed prev → strengthen their succession (Hebbian, no edge planted)."""
        p, c = str(prev or "").strip(), str(cur or "").strip()
        if not p or not c or p == c:
            return
        self._assoc.setdefault(p, {})
        self._assoc[p][c] = self._assoc[p].get(c, 0.0) + 1.0

    def _predict_next(self, word: str) -> tuple:
        """What usually follows `word` — the prior, as an associative recall in feature space rather
        than a graph walk. Each successor is weighted by how often it followed and summed into one
        expected feature; the nearest prototype to that blend is the expectation. (word|None, conf)."""
        succ = self._assoc.get(str(word or "").strip())
        proto = self._concepts._proto
        if not succ or not proto:
            return (None, 0.0)
        total = sum(succ.values()) or 1.0
        dim = len(next(iter(proto.values())))
        pred = np.zeros(dim)
        for c, w in succ.items():
            if c in proto:
                pred = pred + (w / total) * _unit(proto[c])
        if not np.any(pred):
            return (None, 0.0)
        pred = _unit(pred)
        best, bs = None, -2.0
        for w, pv in proto.items():
            s = float(_unit(pv) @ pred)
            if s > bs:
                best, bs = w, s
        return (best, max(0.0, bs))

    def recognise(self, wav) -> tuple:
        """Name the heard sound by its nearest prototype, PRIMED by what usually follows the last word.

        The prior is precision-weighted the way the eye's is: bottom-up reads first, and the
        expectation only tips a read that had no clear winner — a crisply heard word overrides what
        was expected, an ambiguous one is rescued by it. Returns (word|None, score)."""
        raw = self._framed(wav)
        if not np.any(raw):
            return (None, 0.0)
        feat = self._decorrelated(raw)
        word, score = self._resonate(feat)                    # bottom-up first
        if word is None and self._last_word:                  # ambiguous → what usually follows?
            expect, conf = self._predict_next(self._last_word)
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
        """ONE word, spoken alone — the dictation path, and NOT a duplicate of `listen`.

        The two are different modes of hearing speech, and the difference is the whole point: a word
        offered on its own is taken WHOLE (this), while running speech must first be cut at its
        silences (`listen`). Collapsing this into a shim over `listen` looked like removing a
        duplicate and was a real regression: the segmenter trims a lone word's edges, so it no longer
        matches the prototype learned from the whole utterance — recognition fell 23/24 → 15/24 and it
        began confabulating («самолёт» heard as «хлеб»). Learning and hearing must see the same thing.

        Not called in production (`listen` owns the microphone) — it is how the substrate is TAUGHT a
        word directly, and how the learning probes speak to it."""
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
            self._associate(self._last_word, word)              # what follows what — the prior grows
        self._last_word = word
        return {"word": word, "source": source, "score": round(float(score), 3)}

    # ── listening to a real utterance (a PHRASE, not a single word) ──────────────────
    # A spoken turn is a stream; the substrate hears WORDS. Splitting the stream is the ear's half of
    # the problem reading has with proportional text — and it is honest to say where it ends: words
    # spoken with no gap between them stay one segment, and the teacher keeps carrying those.
    _SIL_MS = 60           # a gap shorter than this is inside a word, not between two
    _MIN_WORD_MS = 90      # anything briefer is a click, not a word

    def _segments(self, wav, sr: int) -> list:
        """Cut an utterance at its silences. The bar is the sound's OWN quiet — a fraction of how
        loud it gets WHEN sounding — not a fixed dB floor, so a whisper and a shout segment alike."""
        x = np.asarray(wav, dtype=float).reshape(-1)
        win = max(1, int(sr * 0.01))                            # 10 ms frames
        n = x.size // win
        if n < 3:
            return [x] if x.size else []
        e = np.array([float(np.sqrt((x[i * win:(i + 1) * win] ** 2).mean() + 1e-12))
                      for i in range(n)])
        # Silence is quiet relative to the SPEECH, not to the whole clip. The old bar took a
        # fraction of the MEDIAN frame — which silently inverts when the utterance is mostly pause
        # (a real mouth speaking isolated words with gaps): the median then sits DOWN in the
        # silence itself, the bar falls below the room floor, every frame reads «loud», and the turn
        # never splits — measured, 65s of clearly-spoken words collapsed to ONE segment. Anchor the
        # bar to the sound's own LOUD level instead — the median of the above-median frames — so a
        # clip that is 10% or 90% speech segments alike.
        med = float(np.median(e[e > 0])) if np.any(e > 0) else 0.0
        loud_level = float(np.median(e[e > med])) if np.any(e > med) else med
        bar = 0.15 * loud_level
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

    # ── carving running speech with EXPECTATION, where silence has nothing to find ────
    # A pause is a crutch. Fluent speech has no gaps between words, so the silence splitter returns
    # one lump, nothing binds, and the teacher carries that turn forever. But a boundary is not
    # really made of silence — it is where PREDICTION BREAKS (Saffran: infants segment a gapless
    # stream by exactly this). Both halves already exist here: attractors that resonate, and
    # followed_by edges that say what usually comes next. So the ear carves the stream with what it
    # already knows: sweep the window, and cut where a KNOWN word has just been heard.
    _CARVE_STEP_MS = 20        # how finely the window's end is swept
    _CARVE_MIN_MS = 120        # a word cannot be briefer than this
    _CARVE_MAX_MS = 900        # …nor longer

    def carve(self, wav, sr: int = 22050, use_prior: bool = True, strict: bool = True) -> list:
        """Cut a gapless stream into the words it recognises, by resonance rather than by silence.

        ⊙ PROVEN, AND NOT YET USABLE — kept because both halves of that sentence matter, and the
        second one is the expensive lesson.

        PROVEN: expectation really can carve running speech. On «привет кот дом» spoken with no gaps
        at all, the silence splitter returns 2 lumps; this returns 3 words with the boundaries in the
        right places (2 of the 3 words correct). That is the mechanism Igor asked for — a boundary is
        where prediction breaks, not where the air goes quiet (Saffran) — and it works.

        NOT USABLE: a greedy sweep cannot be made honest. Trying hundreds of windows is hundreds of
        chances to be wrong, and every bar we put on it failed in one of two directions, measured:
          · no bar        → a stream of three words it had NEVER heard was carved, with confidence,
                            into four words it knew. Confabulation.
          · per-window peak (winner must be an outlier among the windows tried) → it then found ONE
                            word out of three. The peak rule kills real boundaries too.
          · whole-path bar (the carve must resonate like known speech ON AVERAGE) → silence, always:
                            fluent speech genuinely resonates WORSE than isolated words (imprecise
                            cuts, coarticulation), so a bar learned on clean words is unreachable.
        The multiple-comparisons problem lives in the sweep itself, so no threshold on a window — or
        on the mean of windows — can answer it. What this needs is a real sequence decoder: score
        WHOLE segmentations (word hypotheses ⊕ followed_by transitions, Viterbi/beam), and reject the
        best path against a null model rather than against a per-word bar. That is its own chunk.

        Until then `listen` does NOT call this, and a gapless turn honestly goes to the teacher: an
        ear that confabulates is worse than an ear that defers. `strict=False` returns the raw carve
        (what the mechanism can do); `strict=True` adds the whole-path bar (honest, and usually mute).
        """
        x = np.asarray(wav, dtype=float).reshape(-1)
        step = max(1, int(sr * self._CARVE_STEP_MS / 1000.0))
        lo = int(sr * self._CARVE_MIN_MS / 1000.0)
        hi = int(sr * self._CARVE_MAX_MS / 1000.0)
        # ⊙ Costly by construction, and deliberately so. Pre-filtering the stream once and reading each
        # window off a running sum would be far faster — but `hilbert` is global, so a window read that
        # way is NOT the feature the words were learned on (measured: cos 0.93 against it). In a phase
        # space this crowded, 0.93 is a different sound. Carving must hear exactly what learning heard,
        # so every window pays for its own cochlear pass; the sweep is narrowed instead.
        out: list = []
        heard_scores: list = []
        prev = self._last_word if use_prior else None
        i = 0
        while i + lo <= x.size:
            cands, scores = [], []
            for end in range(i + lo, min(i + hi, x.size) + 1, step):
                w, s = self._resonate_seg(x[i:end], prev if use_prior else None)
                scores.append(s)
                if w is not None:
                    cands.append((w, s, end))
            if not cands:
                i += step                      # nothing here resonates — slide on, invent nothing
                continue
            ok = max(cands, key=lambda c: c[1])
            out.append(ok[0])
            heard_scores.append(float(ok[1]))
            prev = ok[0]
            i = ok[2]

        if not out or not strict:
            return out
        # The whole-path bar (see the docstring): honest, and — because fluent speech resonates worse
        # than the isolated words it was learned from — usually mute. Kept as the measurement it is.
        if self._match_n >= 4 and float(np.mean(heard_scores)) < self._match_mean:
            return []
        return out

    def _resonate_seg(self, seg, expect: Optional[str]) -> tuple:
        """One candidate window → (word|None, score), through the SAME feature learning used.

        Decorrelated like the rest of hearing, but WITHOUT absorbing: sweeping a stream is a
        hypothesis, not a hearing, and a hypothesis must not shift the substrate's sense of what
        «common» sounds like (hundreds of windows would otherwise drag the common axis around)."""
        f = _unit(np.asarray(self._framed(seg), dtype=float))
        if not np.any(f):
            return (None, 0.0)
        if len(self._hist) >= 4:
            f = _unit(f - np.mean(self._hist, axis=0))
        w, s = self._resonate(f)
        if w is None and expect:
            nxt, conf = self._predict_next(expect)
            if nxt:
                w, s = self._resonate(f, expect=nxt, mu=max(0.0, float(conf)))
        return (w, s)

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

        # ⊙ `carve` (expectation-based segmentation) is NOT called here — see its docstring. It really
        # does cut fluent speech where silence cannot, but a greedy sweep cannot be made honest, and an
        # ear that confabulates is worse than an ear that defers. Until it is a proper sequence decoder,
        # a gapless turn is carried by the teacher — and nothing is learned from it.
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
        """What follows what — the sequence prior grows out of ordinary listening (Hebbian, no graph)."""
        prev = self._last_word
        for w in words:
            if prev and w and prev != w:
                self._associate(prev, w)
            prev = w
        self._last_word = prev

    # ── persistence — hearing must not start from zero every boot ─────────────────────
    def to_dict(self) -> dict:
        """The learned ear, so it survives a restart.

        Without this the whole claim collapses into a demo: the atrophy curve (teacher 1.00 → 0.25)
        reset on every start, the substrate re-learned «привет» from scratch each boot, and vosk
        could never actually fall silent — it only fell silent WITHIN a session. Maturity has to
        accumulate across a life, or it is not maturity.

        Stored: the words themselves, the succession the ear has learned (`_assoc` — the graph-free
        prior, so «понимание с полуслова» outlives a restart too), and the substrate's sense of what
        recognising a familiar word FEELS like (`_match_*` — the bar that keeps it from confabulating;
        relearning it from zero would leave a grounded vocabulary briefly unguarded, which is exactly
        when it hallucinated before). The recent-sound history is NOT stored — it re-forms."""
        return {
            "concepts": self._concepts.to_dict(),
            "assoc": {p: dict(c) for p, c in self._assoc.items()},
            "match": {"n": int(self._match_n), "mean": float(self._match_mean),
                      "m2": float(self._match_m2)},
            "teacher_calls": int(self.teacher_calls),
            "own_calls": int(self.own_calls),
        }

    def load_dict(self, d: dict) -> None:
        """Wake up remembering. Not wrapped in a silent except, on purpose: a swallowed error here is
        indistinguishable from «it never learned anything», and losing a life quietly is the one
        failure mode that must be loud."""
        if not d:
            return
        self._concepts = VisionConcepts.from_dict(d.get("concepts") or {})
        self._assoc = {p: dict(c) for p, c in (d.get("assoc") or {}).items()}
        m = d.get("match") or {}
        self._match_n = int(m.get("n", 0))
        self._match_mean = float(m.get("mean", 0.0))
        self._match_m2 = float(m.get("m2", 0.0))
        self.teacher_calls = int(d.get("teacher_calls", 0))
        self.own_calls = int(d.get("own_calls", 0))

    # ── the «weight shifts to S1» curve, for hearing ─────────────────────────────────
    def maturity(self) -> dict:
        """The falling share of teacher calls — the falsifiable sign that hearing is being learned
        («доля обращений к STT на ЗНАКОМОЙ речи ПАДАЕТ»). Without it, it is far too easy to believe
        the substrate hears when the teacher is quietly doing the work."""
        total = self.teacher_calls + self.own_calls
        return {
            "vocabulary": len(self._concepts._proto),
            "teacher_calls": self.teacher_calls,
            "own_calls": self.own_calls,
            "teacher_share": round(self.teacher_calls / total, 3) if total else 1.0,
        }
