"""Learned hearing — the substrate recognises WORDS top-down; vosk is a teacher that atrophies.

⊙ WHY THE WORD IS HEARD ONLY ONCE IT IS KNOWN (Igor 2026-07-16). Hearing an unfamiliar language, you
cannot make out a word until you KNOW it — then it snaps into focus. Perception is TOP-DOWN: knowing
the word clarifies its sound, not the other way round. Two earlier attempts to build it bottom-up
failed exactly here — a static average of the clip has no order («кот»=«ток», measured 1.000), and a
codebook of phonemes-first (VQ / novelty-grown sub-attractors) either drifts or is the very
«learn the letters first» the ear does NOT do. What works is the opposite:

- A word is stored WHOLE, as its continuous cochlear TRAJECTORY (natural-length 10 ms frames). The
  word lives in the FLOW, not in 7 averaged snapshots — measured on a real mouth, 85% vs 60%.
- Recognition ALIGNS the heard flow to the KNOWN words (DTW — a slow saying and a quick one match
  because the warp lets a held sound dwell). The nearest known word is «heard clearly»; a sound that
  aligns with NOTHING known lands far from every word and is honestly «не разобрал» → the teacher.
  This is «слышу, раз знаю»: measured 61% right / 2.6% wrong on a real mouth (the static prototype was
  38% / 17%) — more right AND far more honest, because it defers what it cannot match to something known.
- What follows what still primes it: the Hebbian succession (`_assoc`, no graph) pulls an ambiguous
  sound toward the word context expects. Double top-down — knowing the word, and knowing the context.

The teacher atrophies by construction: `hear()`/`listen()` align FIRST and call vosk only for what
they cannot yet match to a known word. `maturity()` reports the falling teacher share — «вес к S1».

⊙ ЧТЕНИЕ — ТОЖЕ СЛУХ (09-12, по слову Игоря: «слово входит как речь»). Текст читается словами; слово,
которого ухо не знает СВОИМ голосом, произносит рот (piper, `process/piper_voice`), и ухо запоминает его
код — траекторию улитки, приведённую к K кадрам (порядок звуков сохранён: «кот» ≠ «ток», темп снят).
Этот код и есть слово в общем ядре (`Runtime._word_phases`): имя живёт у звука, а не у внешнего
эмбеддера. Точка или долгая пауза — разрыв цепи слов (`read`), как событие мира кончает место.

⊙ УХО ВЫРАВНИВАЕТ ТЕМБР ⊕ ДВИЖЕНИЕ ЗВУКА, И ЭКЗЕМПЛЯРЫ ЖИВУТ НОЧЬЮ (09-13, роадмап 33, мерено до правки на словах рта).
Кадр траектории, которую ухо хранит и выравнивает, — единичный вектор из тембра кадра ⊕ его разности с прошлым
(переходы формант, тем же законом, что код слова в ядре). Три закона кадра на ОДНИХ сказанных словах: темп ±25% на
40 трудных словах (минимальные пары) — тембр 0.875 · разности 0.887 · тембр ⊕ разности 0.900 (бар 0.9; на 40 обычных
словах разности дают 0.963 против 0.900 у тембра); страж честности (6 слов × 4 зашумлённых говорения, потом 8
незнакомых) — тембр отвергает 5/8 (три названы чужим словом), разности 7/8, тембр ⊕ разности 7/8: тембр держит
тянущийся звук и тишину шума, движение держит порядок и темп. Код ядра (K=8, косинус) узнаёт 0.39 — код узла не
узнаватель, темп остаётся делом уха. ⊗ Кольцо из пяти экземпляров на
слово было потолком под видом забывания: узнавание чужого голоса на неслыханных темпах росло с шестым (0.84 → 0.89),
свой голос насыщался на 2–3. Экземпляр несёт ВЕС — единица при учении, +1 когда он выиграл узнавание, — и ночь
спускает веса тем же законом, что рёбра ядра и снимки гиппокампа (`rem_downscale`): встреченное раз тонет за три
ночи, выигравшее держится; слово без экземпляров ухо не узнаёт, пока учитель не научит заново (код в ядре остаётся).
"""
from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np

from adapters.phase_cochlear import CochlearPhaseAdapter
from core.voice_identity import update_signature


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


class LearnedHearing:
    """Heard sound → word, by aligning the heard trajectory to the known ones. vosk teaches; it atrophies."""

    _MIN_CONTRAST = 3      # below this many words the honest answer is «не знаю» (no distribution to speak against)
    _Z_BAR = 2.0           # outlier-close / familiar-distance margin, the convention the substrate already uses
    _MATURE_EXPOSURES = 3  # a word isn't trusted on its own until heard this many times (a child, not one hearing)

    # ⊗ ЗДЕСЬ БЫЛ `seed: int = 23`, И ЭТО РУЧКА, КОТОРОЙ НЕТ. Он не сохранялся и не читался ничем,
    # то есть обещал управление воспроизводимостью и не давал его — тот же класс, что `_sf`:
    # стык, отдающий правдоподобное вместо поломки. Ни один из двух вызывающих его не передавал.
    def __init__(self):
        self._adapter = CochlearPhaseAdapter()           # улитка уха — и её частота: волна приходит на ней
        self._last_word: Optional[str] = None
        self._trajectories: dict = {}                # word → list[[(T,ch) movement frames, weight]] — every saying, weighted
        self._n: dict = {}                           # word → exposures (the maturity gate)
        self._assoc: dict = {}                       # {prev: {cur: weight}} — Hebbian succession, graph-free
        self._codes: dict = {}                       # word → its code in my OWN voice: the saying's MOVEMENT at K frames
        self._sounds: dict = {}                      # word → its static timbre (24 phases) — what the cortex hears
        self._read_words = 0                         # слов прочитано за жизнь ⊕ из них незнакомых — типичная новизна
        self._read_new = 0                           #   входа (Вундт: оптимум новизны есть своя история, не ручка)
        self._voice_sigs: dict = {}                  # speaker → [accumulated LTAS, n] — talker-norm; WHO is an
        #                                              id supplied by voice_identity, not decided here (WHO ⊥ WHAT)
        # «How close a word usually is to ITSELF» — the familiar-distance distribution (Welford over DTW),
        # the bar that turns an unknown away instead of naming it. Ground truth from the teacher's label.
        self._match_n = 0
        self._match_mean = 0.0
        self._match_m2 = 0.0
        self.teacher_calls = 0
        self.own_calls = 0

    # ── the continuous trajectory, TALKER-NORMALISED, and the alignment that reads it ─
    def _fine_seq(self, wav, speaker: Optional[Any] = None) -> np.ndarray:
        """The word as its continuous cochlear TRAJECTORY — 10 ms log-envelope frames, lightly smoothed,
        each unit-normed — TALKER-NORMALISED first so the flow carries the WORD, not the voice.

        WHO (voice identity) and WHAT (the word) are SEPARATE (Igor): the recogniser must not be
        voice-invariant itself, and it must not DECIDE who is speaking — that is voice_identity's organ.
        So `speaker` is handed IN (the runtime knows it — it read the voice a breath before the words);
        this keeps a per-speaker running LTAS and subtracts THAT person's accumulated colour. A speaker's
        FIRST utterance has no signature yet, so it self-normalises (per-utterance floor); once their
        colour firms (word means cancel over many words), subtracting it removes the mouth and keeps the
        word (measured 87% held vs 81% for a per-utterance mean that strips a single voice's colour). A
        different mouth firms under its OWN id, so a word survives across voices — cross-voice recognition
        being voice_identity's job upstream, never this recogniser guessing «my person» by a threshold."""
        E = self._frames(wav)
        if E.shape[0] == 0:
            return np.zeros((0, self._adapter.n_channels))
        ltas = E.mean(axis=0)                         # this utterance's voice colour
        key = "me" if speaker is None else str(speaker)
        sig, n = self._voice_sigs[key] if key in self._voice_sigs else (np.zeros(0), 0.0)
        self._voice_sigs[key] = list(update_signature(sig, n, ltas))   # the identity organ's running mean (no decay)
        if not n:
            sig = ltas                               # cold: no signature yet → self-normalise this once
        seq = np.asarray([_unit(e) for e in (E - sig) if np.any(e)])   # else subtract the FIRMED colour (read before the update)
        # ⊙ тембр ⊕ движение (см. шапку модуля, 09-13): кадр = единичный вектор из тембра кадра и его разности с прошлым —
        #   тянущийся звук ложится тембром, переход — движением; одни разности теряли стража честности на шуме
        if len(seq) < 2:
            return np.zeros((0, 2 * self._adapter.n_channels))
        move = np.asarray([_unit(e) for e in np.diff(seq, axis=0)])
        return np.asarray([_unit(np.concatenate([seq[i + 1], move[i]])) for i in range(len(move))])

    def _frames(self, wav) -> np.ndarray:
        """Кадры улитки, 10 мс: лог-огибающая по каналам, сглаженная на ~30 мс, тихие кадры выброшены."""
        F = self._adapter.encode_complex_frames(np.asarray(wav, dtype=float), hop_ms=10.0)
        E = np.log1p(np.abs(np.asarray(F, dtype=complex)) * 1000.0)
        if len(E) >= 3:                              # ~30 ms smoothing — a frame is noisy alone
            E = np.array([E[max(0, i - 2):i + 1].mean(axis=0) for i in range(len(E))])
        E = np.asarray([e for e in E if np.any(e)])
        return E if E.shape[0] else np.zeros((0, self._adapter.n_channels))

    @staticmethod
    def _dtw(a: np.ndarray, b: np.ndarray) -> float:
        """Dwelling-aligned distance between two trajectories: cost = 1 − cos per frame-pair, the best
        warping path, normalised by its length. A slow saying and a quick one match because the warp
        lets a held sound dwell — alignment is what carries the word (a fixed recurrence without it
        scored no better than the static average)."""
        n, m = len(a), len(b)
        if n == 0 or m == 0:
            return 9.9
        cost = 1.0 - (a @ b.T)                        # (n, m) cosine distance
        prev = np.full(m + 1, 1e9)
        prev[0] = 0.0
        for i in range(1, n + 1):
            cur = np.full(m + 1, 1e9)
            ci = cost[i - 1]
            for j in range(1, m + 1):
                cur[j] = ci[j - 1] + min(prev[j], cur[j - 1], prev[j - 1])
            prev = cur
        return float(prev[m]) / (n + m)

    @staticmethod
    def _conf(d: float) -> float:
        return round(float(max(0.0, 1.0 - d)), 3)     # DTW distance → a [0,1]-ish confidence

    # ── learning ─────────────────────────────────────────────────────────────────────
    def learn(self, wav, word: str, speaker: Optional[Any] = None) -> None:
        """Store THIS saying's whole trajectory under the word — the teacher's label grounds it. Every saying
        is kept with a weight; repetition gives the word more ways it can be said, and the night keeps the ways
        that won. `speaker` (from voice_identity) talker-normalises the stored trajectory to the right person,
        as recognition does."""
        w = str(word or "").strip().lower()
        if not w:
            return
        seq = self._fine_seq(wav, speaker)
        if seq.shape[0] == 0:
            return
        # how close this saying lands to the word's OWN existing exemplars — the running «how close a
        # word is to itself», the bar that later turns an unknown away. Ground truth is the teacher's
        # label, so it cannot self-confirm.
        if w in self._trajectories:
            d = min(self._dtw(seq, e) for e, _wt in self._trajectories[w])
            self._match_n += 1
            self._match_mean += (d - self._match_mean) / self._match_n
            self._match_m2 += (d - self._match_mean) ** 2
        self._trajectories.setdefault(w, []).append([seq, 1.0])     # вес: единица при учении, +1 за выигранное узнавание
        self._n.setdefault(w, 0)
        self._n[w] += 1

    def knows(self, word: str) -> bool:
        return str(word or "").strip().lower() in self._trajectories

    # ── чтение: слово входит как речь, рот учит ухо ───────────────────────────────────
    _K_FRAMES = 8                                          # кадров на код слова: порядок звуков сохранён, темп снят
    _SENT_RE = re.compile(r"[.!?…]+|\n\s*\n")            # точка или долгая пауза — разрыв цепи
    _WORD_RE = re.compile(r"[а-яёa-z0-9]+(?:-[а-яёa-z0-9]+)*", re.IGNORECASE)

    def _sentences(self, text: str) -> list:
        """Текст → [(предложение, [слова])]: точка или долгая пауза рвёт цепь."""
        sentences = []
        for raw in self._SENT_RE.split(text or ""):
            words = [w.lower() for w in self._WORD_RE.findall(raw)]
            if words:
                sentences.append((" ".join(raw.split()), words))
        return sentences

    def _known(self, sentences: list) -> list:
        """Незнакомое своим голосом слово произносит рот, и ухо запоминает его код; слово, которого рот
        не дал (рта нет, немота), выпадает — узла у него нет, и это честно."""
        unknown = sorted({w for _, ws in sentences for w in ws if w not in self._codes})
        if unknown:
            self._learn_from_mouth(unknown)
        return [(s, [w for w in ws if w in self._codes]) for s, ws in sentences]

    def words(self, text: str) -> list:
        """Слова текста, как их знает ухо: [(предложение, [слова])]. Это АДРЕСАЦИЯ, не чтение — в свою
        историю новизны (`novelty_optimum`) не идёт: текст, уже прочитанный в поле, второй раз
        не читается, а свой ответ не есть вход."""
        return self._known(self._sentences(text))

    def read(self, text: str) -> tuple:
        """Текст как речь → ([(предложение, [слова])], сколько слов было незнакомых). Чтение считается
        в свою историю: сколько слов встречено за жизнь и сколько из них были новыми."""
        sentences = self._sentences(text)
        n_new = sum(1 for _, ws in sentences for w in ws if w not in self._codes)
        self._read_words += sum(len(ws) for _, ws in sentences)
        self._read_new += n_new
        return self._known(sentences), n_new

    def novelty_optimum(self) -> float:
        """Своя типичная новизна входа — доля незнакомых слов за жизнь: холодное ухо ждёт нового во всём,
        начитанное — редко (оптимум кривой Вундта из собственной истории, без ручки и без EMA)."""
        if self._read_words <= 0:
            return 1.0
        return max(1e-3, self._read_new / self._read_words)

    def _learn_from_mouth(self, words: list) -> int:
        """Рот произносит слова партией (один процесс piper), ухо кладёт каждое своим кодом."""
        from process import piper_voice
        if not piper_voice.available():
            return 0
        said = piper_voice.say_words(list(words))
        n = 0
        for w, wav in said.items():
            E = self._frames(wav)
            if E.shape[0] < 3:
                continue
            # ⊙ КОД — ДВИЖЕНИЕ, НЕ ТЕМБР. Кадры одного голоса делят общий спектр (мерено 09-12 на 200 словах
            # рта: перекрытие кодов между разными словами +0.76 сырыми кадрами, +0.44 после центрирования по
            # слову), и в ядре общий компонент перехватывал причинное чтение — «дождь» находил причину, которой
            # нет. Разность соседних кадров (переходы формант) оставляет то, чем слово отличается от слова:
            # перекрытие +0.08, как у случайных кодов, при том же порядке звуков («кот» ≠ «ток»).
            self._codes[w] = self._resample(np.array([_unit(e) for e in np.diff(E, axis=0)]))
            m = E.mean(axis=0)                                  # а тембр — коре, статикой (закон `encode`)
            sd = float(m.std())
            self._sounds[w] = (((np.tanh((m - float(m.mean())) / sd) + 1.0) * np.pi) % (2 * np.pi)
                               if sd > 1e-9 else None)
            n += 1
        return n

    def _resample(self, seq: np.ndarray) -> np.ndarray:
        """Траектория любой длины → K кадров линейной интерполяцией, единичная норма целиком."""
        idx = np.linspace(0.0, len(seq) - 1, self._K_FRAMES)
        lo = np.floor(idx).astype(int)
        hi = np.minimum(lo + 1, len(seq) - 1)
        t = (idx - lo)[:, None]
        frames = (1.0 - t) * seq[lo] + t * seq[hi]
        return _unit(frames.reshape(-1))

    def code(self, word: str):
        """Код слова для общего ядра — движение его звука в моём голосе (K×каналы). Незнакомое — спросить рот."""
        w = str(word or "").strip().lower()
        if not w:
            return None
        if w not in self._codes:
            self._learn_from_mouth([w])
        return self._codes.get(w)

    def sound(self, word: str):
        """Как слово звучит для коры — фазы каналов улитки по среднему кадру, тем же законом,
        что `CochlearPhaseAdapter.encode` (лог-огибающая → z по банку → tanh → фаза)."""
        w = str(word or "").strip().lower()
        if w and w not in self._codes:
            self._learn_from_mouth([w])
        return self._sounds.get(w)

    @property
    def vocabulary(self) -> list:
        return sorted(self._trajectories)

    # ── recognition, top-down ─────────────────────────────────────────────────────────
    def _match_word(self, seq, expect: Optional[str] = None, mu: float = 0.0) -> tuple:
        """Align the heard trajectory to each KNOWN word (nearest over its exemplars) and keep the
        closest ONLY if it is an OUTLIER-CLOSE among the words AND as close as a word usually is to
        itself — else «не разобрал» (defer, → the teacher). This is «слышу, раз знаю»: a sound that
        aligns with nothing known lands far from every word and is honestly left unheard.

        The prior tips WHICH word by pulling the EXPECTED word's distance in, by up to the honesty
        margin (Z·σ) — a confident context can rescue an ambiguous sound. It never conjures a word the
        ear did not hear: the familiar-distance guard reads the RAW distance, so context moves which,
        the ear says whether. Returns (word|None, confidence)."""
        words = list(self._trajectories)
        if len(words) < self._MIN_CONTRAST or seq.shape[0] == 0:
            return (None, 0.0)
        near = [min((self._dtw(seq, e), i) for i, (e, _wt) in enumerate(self._trajectories[w])) for w in words]
        dist = np.array([d for d, _i in near])
        decide = dist
        if expect in self._trajectories and mu > 0.0:
            decide = dist.copy()
            decide[words.index(expect)] -= self._Z_BAR * float(mu) * float(dist.std())
        best = int(np.argmin(decide))
        rest = np.delete(decide, best)
        sd = float(rest.std())
        z = (float(rest.mean()) - float(decide[best])) / sd if sd > 1e-9 else 0.0
        if z < self._Z_BAR:                           # not clearly closer to one word than the rest
            return (None, self._conf(dist[best]))
        if self._match_n >= 4:                         # farther than a word ever is from itself → unknown
            sd_m = (self._match_m2 / self._match_n) ** 0.5
            if float(dist[best]) > self._match_mean + self._Z_BAR * sd_m:
                return (None, self._conf(dist[best]))
        self._trajectories[words[best]][near[best][1]][1] += 1.0   # выигравший экземпляр углубляется — ночь его сохранит
        return (words[best], self._conf(dist[best]))

    # ── the prior, WITHOUT a graph ────────────────────────────────────────────────────
    # «What follows what» was a followed_by edge in belief_core; the ear doesn't need one. The context
    # is the last word; the succession is a Hebbian weight over the words themselves. Measured on real
    # connected speech (record4) this graph-free prior matched the edge graph AND predicted cleaner.
    def _associate(self, prev: str, cur: str) -> None:
        """cur followed prev → strengthen their succession (Hebbian, no edge planted)."""
        p, c = str(prev or "").strip(), str(cur or "").strip()
        if not p or not c or p == c:
            return
        succ = self._assoc.setdefault(p, {})
        succ.setdefault(c, 0.0)
        succ[c] += 1.0

    def _predict_next(self, word: str) -> tuple:
        """What usually follows `word` — its most frequent successor, weighted by how consistently it
        followed (count / total). (word|None, conf). No graph, no feature blend: a Hebbian count."""
        key = str(word or "").strip()
        if key not in self._assoc:
            return (None, 0.0)
        succ = self._assoc[key]
        total = sum(succ.values()) or 1.0
        best = max(succ, key=succ.get)
        return (best, float(succ[best]) / total)

    def recognise(self, wav, speaker: Optional[Any] = None) -> tuple:
        """Name the heard sound by aligning it to the KNOWN words, PRIMED by what usually follows the
        last word. Bottom-up aligns first; the expectation only tips a read that had no clear winner —
        a crisp word overrides what was expected, an ambiguous one is rescued by it. (word|None, score).
        `speaker` (from voice_identity) is whose voice this is, so it is talker-normalised to them."""
        seq = self._fine_seq(wav, speaker)
        if seq.shape[0] == 0:
            return (None, 0.0)
        word, score = self._match_word(seq)                   # bottom-up first
        if word is None and self._last_word:                  # ambiguous → what usually follows?
            expect, conf = self._predict_next(self._last_word)
            if expect:
                word, score = self._match_word(seq, expect=expect, mu=max(0.0, float(conf)))
        return (word, float(score))

    def hear(self, wav, teacher=None, speaker: Optional[Any] = None) -> dict:
        """ONE word, spoken alone — the dictation path, and NOT a duplicate of `listen`.

        The two are different modes of hearing speech: a word offered on its own is taken WHOLE (this),
        while running speech must first be cut at its silences (`listen`). Collapsing this into a shim
        over `listen` was a real regression once — the segmenter trims a lone word's edges so it no
        longer matches what was learned. Learning and hearing must see the same thing.

        Not called in production (`listen` owns the microphone) — it is how the substrate is TAUGHT a
        word directly, and how the learning probes speak to it. `speaker` (from voice_identity) is
        whose voice this is; without one, a single default speaker («me»)."""
        word, score = self.recognise(wav, speaker)
        if word is not None and self._n[word] < self._MATURE_EXPOSURES:
            word = None                       # heard it, but not yet often enough to trust myself
        source = "self"
        if word is None:
            if teacher is None:
                from process import listen_words
                teacher = ((lambda w: listen_words.transcribe(w, self._adapter.sr))
                           if listen_words.available() else None)
            heard = (teacher(wav) or "").strip().lower() if teacher else ""
            heard = heard.split()[0] if heard else ""        # one utterance → its first word
            if not heard:
                return {"word": None, "source": "none", "score": 0.0}
            self.learn(wav, heard, speaker)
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

    def _segments(self, wav) -> list:
        """Cut an utterance at its silences. The bar is the sound's OWN quiet — a fraction of how
        loud it gets WHEN sounding — not a fixed dB floor, so a whisper and a shout segment alike."""
        x = np.asarray(wav, dtype=float).reshape(-1)
        win = max(1, int(self._adapter.sr * 0.01))              # 10 ms frames
        n = x.size // win
        if n < 3:
            return [x] if x.size else []
        e = np.array([float(np.sqrt((x[i * win:(i + 1) * win] ** 2).mean() + 1e-12))
                      for i in range(n)])
        # Silence is quiet relative to the SPEECH, not to the whole clip. A fraction of the MEDIAN frame
        # inverts when the utterance is mostly pause (isolated words with gaps): the median sits DOWN in
        # the silence, the bar falls below the room floor, and the turn never splits (measured: 65 s of
        # clear words collapsed to ONE segment). Anchor to the sound's own LOUD level instead.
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

    def listen(self, wav, teacher=None, speaker: Optional[Any] = None) -> dict:
        """A whole spoken turn (at the cochlea's own rate — the door resamples) → text, hearing as much
        of it as it can ITSELF.

        Each segment is aligned to the known words first. If the substrate recognises them all, the
        teacher is never called — that is the entire point, and what makes the atrophy curve real.
        Otherwise the teacher transcribes the turn, and its words are bound to the segments — but ONLY
        when the counts line up. A mismatch means the split disagrees with the teacher (running speech,
        an elided gap), and binding sound to the wrong label would poison the vocabulary for good; so
        nothing is learned from that turn, and it is simply carried.

        `speaker` (from voice_identity, read a breath before these words) talker-normalises the whole
        turn to that person — WHO is decided upstream, this only hears WHAT.

        Returns {text, source: 'self'|'teacher'|'mixed'|'none', words, maturity}."""
        segs = self._segments(wav)
        if not segs:
            return {"text": "", "source": "none", "words": [], "maturity": self.maturity()}

        heard = [self.recognise(s, speaker) for s in segs]
        for i, (w, _s) in enumerate(heard):                    # green words aren't trusted alone
            if w is not None and self._n[w] < self._MATURE_EXPOSURES:
                heard[i] = (None, 0.0)
        words = [w for w, _ in heard]

        if all(w is not None for w in words):                  # heard the whole turn by myself
            self.own_calls += len(words)
            self._plant_sequence(words)
            return {"text": " ".join(words), "source": "self", "words": words,
                    "maturity": self.maturity()}

        # A gapless turn (the split under-segments running speech) honestly goes to the teacher — an ear
        # that confabulates is worse than an ear that defers, and nothing is learned from a turn whose
        # word count disagrees with the split.
        if teacher is None:
            from process import listen_words
            teacher = ((lambda w: listen_words.transcribe(w, self._adapter.sr))
                       if listen_words.available() else None)
        told = (teacher(np.asarray(wav, dtype=float)) or "").strip().lower() if teacher else ""
        if not told:
            return {"text": "", "source": "none", "words": [],
                    "maturity": self.maturity()}
        self.teacher_calls += 1
        t_words = told.split()
        if len(t_words) == len(segs):                          # the split agrees → safe to bind
            for seg, w in zip(segs, t_words):
                self.learn(seg, w, speaker)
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
        """The learned ear, so it survives a restart. Without it the atrophy curve resets every boot
        and vosk could never actually fall silent. Stored: the word TRAJECTORIES themselves, their
        exposures, the succession (`_assoc`), the per-speaker voice signatures (`_voice_sigs` — the
        talker-norm that firms with a person), and the sense of how close a word is to itself (`_match_*`
        — the guard that keeps it from confabulating). The recent-sound history is NOT stored."""
        return {
            "trajectories": {w: [[[[round(float(v), 4) for v in f] for f in ex], float(wt)] for ex, wt in exs]
                             for w, exs in self._trajectories.items()},
            "n": {w: int(c) for w, c in self._n.items()},
            "assoc": {p: dict(c) for p, c in self._assoc.items()},
            "codes": {w: [round(float(v), 4) for v in c] for w, c in self._codes.items()},
            "sounds": {w: [round(float(v), 4) for v in s] for w, s in self._sounds.items() if s is not None},
            "read": {"words": int(self._read_words), "new": int(self._read_new)},
            "voice_sigs": {k: [[round(float(v), 5) for v in sig], float(n)]
                           for k, (sig, n) in self._voice_sigs.items()},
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
        self._trajectories = {w: [[np.asarray(ex, dtype=float), float(wt)] for ex, wt in exs]
                              for w, exs in d["trajectories"].items()}
        self._n = {w: int(c) for w, c in d["n"].items()}
        self._assoc = {p: dict(c) for p, c in d["assoc"].items()}
        self._codes = {w: np.asarray(c, dtype=float) for w, c in d["codes"].items()}
        self._sounds = {w: np.asarray(s, dtype=float) for w, s in d["sounds"].items()}
        self._read_words = int(d["read"]["words"])
        self._read_new = int(d["read"]["new"])
        self._voice_sigs = {k: [np.asarray(sig, dtype=float), float(n)]
                            for k, (sig, n) in d["voice_sigs"].items()}
        self._match_n = int(d["match"]["n"])
        self._match_mean = float(d["match"]["mean"])
        self._match_m2 = float(d["match"]["m2"])
        self.teacher_calls = int(d["teacher_calls"])
        self.own_calls = int(d["own_calls"])

    # ── ночь уха ──────────────────────────────────────────────────────────────────────
    def rem_downscale(self, factor: float = 0.7, floor: float = 0.6) -> int:
        """Ночь уха — тот же закон, что у рёбер ядра и снимков гиппокампа (Tononi SHY, Игорь «ночью связи
        ослабевают при сне»): всякий экземпляр слабеет на `factor` в степени, обратной своей глубине, и уходит
        ниже `floor`; выигравший узнавание за день держится, встреченный раз тонет за три ночи. Слово без
        экземпляров ухо больше не узнаёт — учитель научит заново; его код в ядре остаётся. Возвращает число
        ушедших экземпляров."""
        gone = 0
        for w in list(self._trajectories):
            kept = []
            for ex, wt in self._trajectories[w]:
                depth = 1.0 + float(wt) / max(float(floor), 1e-9)
                wt = float(wt) * float(factor) ** (1.0 / depth)
                if wt < float(floor):
                    gone += 1
                else:
                    kept.append([ex, wt])
            if kept:
                self._trajectories[w] = kept
            else:
                del self._trajectories[w]
        return gone

    # ── the «weight shifts to S1» curve, for hearing ─────────────────────────────────
    def maturity(self) -> dict:
        """The falling share of teacher calls — the falsifiable sign that hearing is being learned
        («доля обращений к STT на ЗНАКОМОЙ речи ПАДАЕТ»). Without it, it is far too easy to believe
        the substrate hears when the teacher is quietly doing the work."""
        total = self.teacher_calls + self.own_calls
        return {
            "vocabulary": len(self._trajectories),
            "codes": len(self._codes),
            "teacher_calls": self.teacher_calls,
            "own_calls": self.own_calls,
            "teacher_share": round(self.teacher_calls / total, 3) if total else 1.0,
        }
