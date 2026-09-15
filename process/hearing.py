"""Learned hearing — the substrate recognises WORDS top-down; vosk is a teacher that atrophies.

A word is stored whole as its cochlear trajectory; a heard sound is aligned (DTW) to the known exemplars, and what
aligns with nothing known goes to the teacher. The core's succession tips an ambiguous sound toward the expected word.
Чтение — тоже слух: незнакомое слово произносит рот (piper), и ухо кладёт его код — движение звука (`code`).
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


def _unit_rows(m) -> np.ndarray:
    """Каждая строка — единичной длины; нулевая остаётся нулевой."""
    m = np.asarray(m, dtype=float)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n > 1e-9, n, 1.0)


_DTW_CELLS = 4_000_000                                   # клеток динамики за раз (память, не физика)


def _dtw_many(a: np.ndarray, bs) -> np.ndarray:
    """Расстояние выравнивания (DTW) траектории `a` до каждой из `bs`: цена пары кадров 1 − cos, лучший путь с
    задержками, нормированный на n + m; пустая траектория — 9.9. Клетка (i, j) зависит лишь от двух прошлых
    антидиагоналей, поэтому диагональ считается одним действием для всех траекторий сразу."""
    n, K = len(a), len(bs)
    out = np.full(K, 9.9)
    ms = np.array([len(b) for b in bs], dtype=int)
    if n == 0 or K == 0 or not (ms > 0).any():
        return out
    step = max(1, _DTW_CELLS // ((n + 1) * (int(ms.max()) + 1)))
    for s in range(0, K, step):
        blk, mb = bs[s:s + step], ms[s:s + step]
        M = int(mb.max())
        if M == 0:
            continue
        C = np.ones((len(blk), n, M))
        for k, b in enumerate(blk):
            if len(b):
                C[k, :, :len(b)] = 1.0 - (a @ np.asarray(b).T)        # (n, m) cosine distance
        D = np.full((len(blk), n + 1, M + 1), 1e9)
        D[:, 0, 0] = 0.0
        for d in range(2, n + M + 1):
            i = np.arange(max(1, d - M), min(n, d - 1) + 1)
            j = d - i
            D[:, i, j] = C[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
        live = np.flatnonzero(mb > 0)
        out[s + live] = D[live, n, mb[live]] / (n + mb[live])
    return out


class LearnedHearing:
    """Heard sound → word, by aligning the heard trajectory to the known ones. vosk teaches; it atrophies."""

    _MIN_CONTRAST = 3      # below this many words the honest answer is «не знаю» (no distribution to speak against)
    _Z_BAR = 2.0           # outlier-close / familiar-distance margin, the convention the substrate already uses
    _MATURE_EXPOSURES = 3  # a word isn't trusted on its own until heard this many times (a child, not one hearing)

    def __init__(self, succession=None):
        self._succession = succession                # что обычно следует за словом — читает общее ядро (`Runtime._word_after`)
        self._adapter = CochlearPhaseAdapter()           # улитка уха — и её частота: волна приходит на ней
        self._last_word: Optional[str] = None
        self._trajectories: dict = {}                # word → list[[(T,ch) movement frames, weight]] — every saying, weighted
        self._n: dict = {}                           # word → exposures (the maturity gate)
        self._codes: dict = {}                       # word → its code in my own voice: the saying's movement at K frames
        self._read_words = 0                         # слов прочитано за жизнь
        self._read_new = 0                           # …из них незнакомых: своя типичная новизна (`novelty_optimum`)
        self._voice_sigs: dict = {}                  # speaker → [accumulated LTAS, n]; WHO comes from voice_identity
        # how close a word usually is to itself (Welford over DTW) — the bar that turns an unknown away
        self._match_n = 0
        self._match_mean = 0.0
        self._match_m2 = 0.0
        self.teacher_calls = 0
        self.own_calls = 0

    # ── the continuous trajectory, talker-normalised ──────────────────────────────────
    def _fine_seq(self, wav, speaker: Optional[Any] = None) -> np.ndarray:
        """The word as its cochlear trajectory, talker-normalised so the flow carries the word, not the voice:
        (T, 2·channels) unit frames of the colour ⊕ its change from the previous frame (empty under two frames).

        WHO ⊥ WHAT: `speaker` is handed in by voice_identity; this subtracts that speaker's accumulated LTAS (a
        first utterance, with no signature yet, is normalised by its own mean)."""
        E = self._frames(wav)
        if E.shape[0] == 0:
            return np.zeros((0, self._adapter.n_channels))
        ltas = E.mean(axis=0)                         # this utterance's voice colour
        key = "me" if speaker is None else str(speaker)
        sig, n = self._voice_sigs[key] if key in self._voice_sigs else (np.zeros(0), 0.0)
        self._voice_sigs[key] = list(update_signature(sig, n, ltas))   # the identity organ's running mean (no decay)
        if not n:
            sig = ltas                               # cold: no signature yet → self-normalise this once
        D = E - sig                                   # else subtract the firmed colour (read before the update)
        seq = _unit_rows(D[np.any(D, axis=1)])
        # кадр — единичный вектор из тембра кадра и его разности с прошлым: тянущийся звук ложится тембром, переход — движением
        if len(seq) < 2:
            return np.zeros((0, 2 * self._adapter.n_channels))
        return _unit_rows(np.concatenate([seq[1:], _unit_rows(np.diff(seq, axis=0))], axis=1))

    def _frames(self, wav) -> np.ndarray:
        """Кадры улитки, 10 мс: лог-огибающая по каналам, сглаженная на ~30 мс, тихие кадры выброшены."""
        F = self._adapter.encode_complex_frames(np.asarray(wav, dtype=float), hop_ms=10.0)
        E = np.log1p(np.abs(np.asarray(F, dtype=complex)) * 1000.0)
        if len(E) >= 3:                              # ~30 ms smoothing — a frame is noisy alone
            S = E.copy()
            S[1] = (E[0] + E[1]) / 2
            S[2:] = (E[:-2] + E[1:-1] + E[2:]) / 3
            E = S
        E = E[np.any(E, axis=1)]
        return E if E.shape[0] else np.zeros((0, self._adapter.n_channels))

    @staticmethod
    def _conf(d: float) -> float:
        return round(float(max(0.0, 1.0 - d)), 3)     # DTW distance → a [0,1]-ish confidence

    # ── learning ─────────────────────────────────────────────────────────────────────
    def learn(self, wav, word: str, speaker: Optional[Any] = None) -> None:
        """Store this saying's trajectory under the word (the teacher's label) at weight 1; the night keeps the
        exemplars that win recognition. `speaker` talker-normalises it as recognition does."""
        w = str(word or "").strip().lower()
        if not w:
            return
        seq = self._fine_seq(wav, speaker)
        if seq.shape[0] == 0:
            return
        # how close this saying lands to the word's own exemplars — the running familiar distance
        # (teacher-labelled, so it cannot self-confirm)
        if w in self._trajectories:
            d = float(_dtw_many(seq, [e for e, _wt in self._trajectories[w]]).min())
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
        """Слова текста, как их знает ухо: [(предложение, [слова])]. Это адресация, не чтение — в историю новизны
        (`novelty_optimum`) не идёт: прочитанный текст второй раз не читается, а свой ответ не есть вход."""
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
            # код — движение, не тембр: кадры одного голоса делят общий спектр, и в ядре он перехватывал бы направленное
            # чтение; разность соседних кадров (переходы формант) оставляет то, чем слово отличается от слова
            self._codes[w] = self._resample(_unit_rows(np.diff(E, axis=0)))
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

    @property
    def vocabulary(self) -> list:
        return sorted(self._trajectories)

    # ── recognition, top-down ─────────────────────────────────────────────────────────
    def _match_word(self, seq, expect: Optional[str] = None, mu: float = 0.0) -> tuple:
        """Align the heard trajectory to each known word (nearest of its exemplars); keep the closest only if it is
        an outlier-close among the words and as close as a word usually is to itself — else «не разобрал».

        `expect` pulls the expected word's distance in by up to Z·`mu`·σ, so context picks which word; the
        familiar-distance guard reads the raw distance, so the ear still decides whether. → (word|None, confidence)."""
        words = list(self._trajectories)
        if len(words) < self._MIN_CONTRAST or seq.shape[0] == 0:
            return (None, 0.0)
        d_all = _dtw_many(seq, [e for w in words for e, _wt in self._trajectories[w]])
        cut = np.cumsum([len(self._trajectories[w]) for w in words])[:-1]
        near = [(float(s.min()), int(s.argmin())) for s in np.split(d_all, cut)]   # у каждого слова — ближайший его образец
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

    # ── the prior — the core's own «what follows what» (`Runtime._word_after` → `belief_core.next_of`) ──
    def recognise(self, wav, speaker: Optional[Any] = None) -> tuple:
        """Name the heard sound by aligning it to the known words; only a read with no clear winner is tipped by the
        expectation (what usually follows the last word). `speaker` talker-normalises it. → (word|None, score)."""
        seq = self._fine_seq(wav, speaker)
        if seq.shape[0] == 0:
            return (None, 0.0)
        word, score = self._match_word(seq)                   # bottom-up first
        if word is None and self._last_word and self._succession is not None:   # ambiguous → what usually follows?
            expect, conf = self._succession(self._last_word)
            if expect:
                word, score = self._match_word(seq, expect=expect, mu=max(0.0, float(conf)))
        return (word, float(score))

    def hear(self, wav, teacher=None, speaker: Optional[Any] = None) -> dict:
        """One word spoken alone, taken whole — the dictation path: how a word is taught directly (probes).

        Not a shim over `listen`: its segmenter trims a lone word's edges, and learning and hearing must see the
        same thing. `speaker` — whose voice (from voice_identity); None is the default speaker «me»."""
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
        self._last_word = word                                  # the succession lives in the core (what was heard is read into the field as text)
        return {"word": word, "source": source, "score": round(float(score), 3)}

    # ── listening to a real utterance (a phrase, not a single word) ──────────────────
    # The turn is cut at its silences; words spoken with no gap stay one segment, and the teacher carries those.
    _SIL_MS = 60           # a gap shorter than this is inside a word, not between two
    _MIN_WORD_MS = 90      # anything briefer is a click, not a word

    def _segments(self, wav) -> list:
        """Cut an utterance at its silences. The bar is a fraction of the sound's own loud level, not a fixed dB
        floor, so a whisper and a shout segment alike."""
        x = np.asarray(wav, dtype=float).reshape(-1)
        win = max(1, int(self._adapter.sr * 0.01))              # 10 ms frames
        n = x.size // win
        if n < 3:
            return [x] if x.size else []
        e = np.array([float(np.sqrt((x[i * win:(i + 1) * win] ** 2).mean() + 1e-12))
                      for i in range(n)])
        # silence is quiet relative to the speech's loud level, not to the median frame: on a mostly-pause turn
        # the median sits in the silence and the turn never splits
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
        """A whole spoken turn (at the cochlea's rate) → text, hearing as much of it as it can itself.

        Each segment is aligned to the known words first; only when one is missed does the teacher transcribe the
        turn, and its words are learned only if their count matches the segments — a wrong label would poison the
        vocabulary. `speaker` (from voice_identity) talker-normalises the turn.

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

        # not all heard → the teacher: an ear that defers is better than one that confabulates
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
        """Remember the last heard word — the core's succession primes the next one from it."""
        for w in words:
            if w:
                self._last_word = w

    # ── persistence — hearing must not start from zero every boot ─────────────────────
    def to_dict(self) -> dict:
        """The learned ear, so it survives a restart (else the atrophy curve resets every boot): the weighted word
        trajectories, exposures, codes, reading counts, per-speaker voice signatures, the familiar-distance guard
        and the teacher/own call counts."""
        return {
            "trajectories": {w: [[[[round(float(v), 4) for v in f] for f in ex], float(wt)] for ex, wt in exs]
                             for w, exs in self._trajectories.items()},
            "n": {w: int(c) for w, c in self._n.items()},
            "codes": {w: [round(float(v), 4) for v in c] for w, c in self._codes.items()},
            "read": {"words": int(self._read_words), "new": int(self._read_new)},
            "voice_sigs": {k: [[round(float(v), 5) for v in sig], float(n)]
                           for k, (sig, n) in self._voice_sigs.items()},
            "match": {"n": int(self._match_n), "mean": float(self._match_mean),
                      "m2": float(self._match_m2)},
            "teacher_calls": int(self.teacher_calls),
            "own_calls": int(self.own_calls),
        }

    def load_dict(self, d: dict) -> None:
        """Wake up remembering. No silent except, on purpose: a swallowed error here would look like «it never
        learned anything»."""
        if not d:
            return
        self._trajectories = {w: [[np.asarray(ex, dtype=float), float(wt)] for ex, wt in exs]
                              for w, exs in d["trajectories"].items()}
        self._n = {w: int(c) for w, c in d["n"].items()}
        self._codes = {w: np.asarray(c, dtype=float) for w, c in d["codes"].items()}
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
        """Ночь уха — закон дома `core.primitives.downscaled` (Tononi SHY, глубокое слабеет медленнее): экземпляр ниже
        `floor` уходит, выигравший узнавание держится. Слово без экземпляров ухо не узнаёт, пока учитель не научит
        заново; его код в ядре остаётся. Возвращает число ушедших экземпляров."""
        from core.primitives import downscaled
        gone = 0
        for w in list(self._trajectories):
            kept = []
            for ex, wt in self._trajectories[w]:
                wt = downscaled(wt, factor, floor)
                if wt < float(floor):
                    gone += 1
                else:
                    kept.append([ex, wt])
            if kept:
                self._trajectories[w] = kept
            else:
                del self._trajectories[w]
        return gone

    def mass(self) -> float:
        """Сумма весов экземпляров — доля уха в давлении сна."""
        return float(sum(float(wt) for exs in self._trajectories.values() for _ex, wt in exs))

    # ── the «weight shifts to S1» curve, for hearing ─────────────────────────────────
    def maturity(self) -> dict:
        """The falling share of teacher calls — the falsifiable sign that hearing is being learned."""
        total = self.teacher_calls + self.own_calls
        return {
            "vocabulary": len(self._trajectories),
            "codes": len(self._codes),
            "teacher_calls": self.teacher_calls,
            "own_calls": self.own_calls,
            "teacher_share": round(self.teacher_calls / total, 3) if total else 1.0,
        }
