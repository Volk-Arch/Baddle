"""Learned hearing — words recognised top-down by DTW of cochlear trajectories against own exemplars; vosk teaches
and atrophies; the core's succession tips an ambiguous sound. Чтение — тоже слух: незнакомое слово говорит рот, ухо
кладёт его код (`code`).
"""
from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np

from hearing.cochlea import CochlearPhaseAdapter
from house.laws import NIGHT_FACTOR, NIGHT_FLOOR
from house.laws import unit_rows as _unit_rows




_DTW_CELLS = 4_000_000                                   # клеток динамики за раз (память, не физика)


def _dtw_many(a: np.ndarray, bs) -> np.ndarray:
    """DTW `a` до каждой из `bs`: цена 1 − cos, путь / (n + m); пустая — 9.9; антидиагональ — разом для всех."""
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
    """Heard sound → word."""

    _MIN_CONTRAST = 3      # fewer words → «не знаю»
    _MATURE_EXPOSURES = 3  # hearings before a word is trusted alone

    def __init__(self, succession=None):
        self._succession = succession                # `Runtime._word_after`
        self._adapter = CochlearPhaseAdapter()
        self._last_word: Optional[str] = None
        self._trajectories: dict = {}                # word → [[(T,ch) frames, weight]]
        self._n: dict = {}                           # word → exposures
        self._codes: dict = {}                       # сказанное ртом → волна, услышанная ухом; текст — у рта
        # свой голос: темп (кадров улитки на кусок) ⊕ Уэлфорд формы по кускам (молчавший кусок не в счёт)
        self._tempo = None
        self._voice_n = None
        self._voice_mean = None
        self._voice_m2 = None
        self._read_words = 0
        self._read_new = 0
        # Уэлфорд DTW слова до своих образцов: хвост — своя изменчивость, не выбросы → бар среднее ⊕ k·σ, не MAD
        self._match_n = 0
        self._match_mean = 0.0
        self._match_m2 = 0.0

    def _fine_seq(self, wav) -> np.ndarray:
        """→ (T, 2·каналы) единичных кадров: тембр ⊕ его изменение, свой средний цвет вычтен — адаптация в звуке,
        без хранимого портрета голоса."""
        E = self._frames(wav)
        if E.shape[0] == 0:
            return np.zeros((0, self._adapter.n_channels))
        D = E - E.mean(axis=0)
        seq = _unit_rows(D[np.any(D, axis=1)])
        if len(seq) < 2:
            return np.zeros((0, 2 * self._adapter.n_channels))
        return _unit_rows(np.concatenate([seq[1:], _unit_rows(np.diff(seq, axis=0))], axis=1))

    #: зерно уха — кадров улитки (~30 мс): тоньше ухо не различает
    _GRAIN = 3

    def _frames(self, wav) -> np.ndarray:
        """Кадры 10 мс: log1p огибающей, сглаженной на зерно; тихие выброшены."""
        F = self._adapter.encode_complex_frames(np.asarray(wav, dtype=float), hop_ms=10.0)
        E = np.log1p(np.abs(np.asarray(F, dtype=complex)) * 1000.0)
        if len(E) >= self._GRAIN:
            S = E.copy()
            S[1] = (E[0] + E[1]) / 2
            S[2:] = (E[:-2] + E[1:-1] + E[2:]) / 3
            E = S
        E = E[np.any(E, axis=1)]
        return E if E.shape[0] else np.zeros((0, self._adapter.n_channels))

    @staticmethod
    def _conf(d: float) -> float:
        return round(float(max(0.0, 1.0 - d)), 3)

    def learn(self, wav, word: str) -> None:
        """Teacher's label → exemplar at weight 1 ⊕ familiar-distance update."""
        w = str(word or "").strip().lower()
        if not w:
            return
        seq = self._fine_seq(wav)
        if seq.shape[0] == 0:
            return
        # teacher-labelled: cannot self-confirm
        if w in self._trajectories:
            d = float(_dtw_many(seq, [e for e, _wt in self._trajectories[w]]).min())
            self._match_n += 1
            delta = d - self._match_mean
            self._match_mean += delta / self._match_n
            self._match_m2 += delta * (d - self._match_mean)
        self._trajectories.setdefault(w, []).append([seq, 1.0])
        self._n.setdefault(w, 0)
        self._n[w] += 1

    _K_FRAMES = 8                                          # кусков лог-времени на волну слова
    _SENT_RE = re.compile(r"[.!?…]+|\n\s*\n")            # точка или долгая пауза — разрыв цепи
    _WORD_RE = re.compile(r"[а-яёa-z0-9]+(?:-[а-яёa-z0-9]+)*", re.IGNORECASE)

    def _sentences(self, text: str) -> list:
        sentences = []
        for raw in self._SENT_RE.split(text or ""):
            words = [w.lower() for w in self._WORD_RE.findall(raw)]
            if words:
                sentences.append((" ".join(raw.split()), words))
        return sentences

    def _known(self, sentences: list) -> list:
        """Незнакомое говорит рот; слово без кода выпадает."""
        unknown = sorted({w for _, ws in sentences for w in ws if w not in self._codes})
        if unknown:
            self._learn_from_mouth(unknown)
        return [(s, [w for w in ws if w in self._codes]) for s, ws in sentences]

    def words(self, text: str) -> list:
        """→ [(предложение, [слова])]; адресация, не чтение: без счёта новизны."""
        return self._known(self._sentences(text))

    def read(self, text: str) -> tuple:
        """→ ([(предложение, [слова])], число незнакомых); считается в новизну."""
        sentences = self._sentences(text)
        n_new = sum(1 for _, ws in sentences for w in ws if w not in self._codes)
        self._read_words += sum(len(ws) for _, ws in sentences)
        self._read_new += n_new
        return self._known(sentences), n_new

    def novelty_optimum(self) -> float:
        """Доля незнакомых слов за жизнь — оптимум Вундта из своей истории."""
        if self._read_words <= 0:
            return 1.0
        return max(1e-3, self._read_new / self._read_words)

    def _learn_from_mouth(self, words: list) -> int:
        """Рот говорит партию, ухо кладёт код каждого → число слов."""
        from speech import mouth as piper_voice
        if not piper_voice.available():
            return 0
        said = piper_voice.say_words(list(words))
        heard = {w: E for w, E in ((w, self._frames(wav)) for w, wav in said.items()) if E.shape[0] >= self._GRAIN}
        if not heard:
            return 0
        if self._tempo is None:
            # K кусков покрывают обычное своё слово
            self._tempo = max(1, int(round(float(np.median([len(E) for E in heard.values()])) / self._K_FRAMES)))
        shapes = {w: self._shape(E) for w, E in heard.items()}
        for f, m in shapes.values():
            if self._voice_n is None:
                self._voice_n = np.zeros(self._K_FRAMES)
                self._voice_mean, self._voice_m2 = np.zeros_like(f), np.zeros_like(f)
            self._voice_n = self._voice_n + m
            n = np.maximum(self._voice_n, 1.0)[:, None]
            d = (f - self._voice_mean) * m[:, None]
            self._voice_mean = self._voice_mean + d / n
            self._voice_m2 = self._voice_m2 + d * (f - self._voice_mean)
        for w, (f, m) in shapes.items():
            self._codes[w] = self._own(f, m)
        return len(shapes)

    def _edges(self) -> np.ndarray:
        """Границы кусков: первый — зерно, геометрический рост, K кусков — обычное слово. Лог-время (Shankar & Howard
        2012; Cao et al. 2022)."""
        K, b0, total = self._K_FRAMES, float(self._GRAIN), float(self._K_FRAMES * int(self._tempo))
        if total <= b0 * K:
            return np.arange(K + 1) * self._GRAIN
        lo, hi = 1.0, 2.0
        while b0 * (hi ** K - 1.0) / (hi - 1.0) < total:
            hi *= 2.0
        for _ in range(60):                                      # ratio by bisection
            r = 0.5 * (lo + hi)
            lo, hi = (r, hi) if b0 * (r ** K - 1.0) / (r - 1.0) < total else (lo, r)
        return np.round(np.concatenate([[0.0], np.cumsum(b0 * r ** np.arange(K))])).astype(int)

    def _shape(self, E: np.ndarray) -> tuple:
        """→ ((K, 2·каналы) форма ⊕ движение по кускам `_edges`, звучал ли кусок). Форма держит формы одного слова,
        движение — порядок звуков; дальше K кусков не слышно."""
        e = self._edges()
        mv = _unit_rows(np.diff(E, axis=0))
        c = E.shape[1]
        f = np.zeros((self._K_FRAMES, 2 * c))
        m = np.zeros(self._K_FRAMES)
        for k in range(self._K_FRAMES):
            part = E[e[k]:max(e[k + 1], e[k] + 1)]
            if len(part):
                f[k, :c], m[k] = part.mean(axis=0), 1.0
            move = mv[e[k]:max(e[k + 1], e[k] + 1)]
            if len(move):
                f[k, c:] = move.mean(axis=0)
        return f, m

    def _own(self, f: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Привыкание к своему голосу: z по куску до фаз (`docs/wave-operations.ru.md`); тишина — ноль, кусок, прожитый
        меньше чем двумя словами, — как есть; форма и движение поровну."""
        n = self._voice_n
        if n is None:
            g = f
        else:
            sd = np.sqrt(self._voice_m2 / np.maximum(n - 1.0, 1.0)[:, None])
            lived = (n >= 2.0)[:, None]
            g = np.where(lived, (f - self._voice_mean) / np.where(sd > 1e-9, sd, 1.0), f)
        g = g * m[:, None]
        c = g.shape[1] // 2
        return np.concatenate([_unit_rows(g[:, :c].reshape(1, -1))[0], _unit_rows(g[:, c:].reshape(1, -1))[0]]) / np.sqrt(2.0)

    def code(self, word: str):
        """Волна слова для ядра; несказанное — сказать ртом."""
        w = str(word or "").strip().lower()
        if not w:
            return None
        if w not in self._codes:
            self._learn_from_mouth([w])
        return self._codes.get(w)

    def _match_word(self, seq, expect: Optional[str] = None, mu: float = 0.0) -> tuple:
        """Nearest word if out of the ordinary close (lower tail) and within the familiar distance; `expect` pulls in
        by k·`mu`·σ, the familiar guard reads the raw distance. → (word|None, confidence)."""
        from house.laws import OUT_OF_ORDINARY, adaptive_resonance_threshold
        k = OUT_OF_ORDINARY / 1.4826                   # бар дома в σ
        words = list(self._trajectories)
        if len(words) < self._MIN_CONTRAST or seq.shape[0] == 0:
            return (None, 0.0)
        d_all = _dtw_many(seq, [e for w in words for e, _wt in self._trajectories[w]])
        cut = np.cumsum([len(self._trajectories[w]) for w in words])[:-1]
        near = [(float(s.min()), int(s.argmin())) for s in np.split(d_all, cut)]
        dist = np.array([d for d, _i in near])
        decide = dist
        if expect in self._trajectories and mu > 0.0:
            decide = dist.copy()
            decide[words.index(expect)] -= k * float(mu) * float(dist.std())
        best = int(np.argmin(decide))
        rest = np.delete(decide, best)
        if not float(decide[best]) < adaptive_resonance_threshold(rest, OUT_OF_ORDINARY, self._MIN_CONTRAST - 1,
                                                                  robust=True, lower_tail=True):
            return (None, self._conf(dist[best]))
        if self._match_n >= 4:                         # farther than a word ever is from itself → unknown
            sd_m = (self._match_m2 / self._match_n) ** 0.5
            if float(dist[best]) > self._match_mean + k * sd_m:
                return (None, self._conf(dist[best]))
        self._trajectories[words[best]][near[best][1]][1] += 1.0   # выигравший образец +1 — ночь его держит
        return (words[best], self._conf(dist[best]))

    def recognise(self, wav) -> tuple:
        """Bottom-up; no winner → tipped by the expected successor."""
        seq = self._fine_seq(wav)
        if seq.shape[0] == 0:
            return (None, 0.0)
        word, score = self._match_word(seq)
        if word is None and self._last_word and self._succession is not None:
            expect, conf = self._succession(self._last_word)
            if expect:
                word, score = self._match_word(seq, expect=expect, mu=max(0.0, float(conf)))
        return (word, float(score))

    _SIL_MS = 60           # shorter gap is inside a word
    _MIN_WORD_MS = 90      # briefer is a click

    def _segments(self, wav) -> list:
        """Cut at silences; bar — fraction of its own loud level, so a whisper and a shout segment alike."""
        x = np.asarray(wav, dtype=float).reshape(-1)
        win = max(1, int(self._adapter.sr * 0.01))              # 10 ms frames
        n = x.size // win
        if n < 3:
            return [x] if x.size else []
        e = np.sqrt((x[:n * win].reshape(n, win) ** 2).mean(axis=1) + 1e-12)
        # loud level, not median: on a mostly-pause turn the median is silence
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

    def listen(self, wav, teacher=None) -> dict:
        """Turn (at the cochlea's sr) → {text, source: self|teacher|mixed|none, words}; the teacher only when a segment
        is missed, its words bind only if counts match segments."""
        segs = self._segments(wav)
        if not segs:
            return {"text": "", "source": "none", "words": []}

        heard = [self.recognise(s) for s in segs]
        for i, (w, _s) in enumerate(heard):
            if w is not None and self._n[w] < self._MATURE_EXPOSURES:
                heard[i] = (None, 0.0)
        words = [w for w, _ in heard]

        if all(w is not None for w in words):
            self._plant_sequence(words)
            return {"text": " ".join(words), "source": "self", "words": words}

        if teacher is None:
            from hearing import teacher as listen_words
            teacher = ((lambda w: listen_words.transcribe(w, self._adapter.sr))
                       if listen_words.available() else None)
        told = (teacher(np.asarray(wav, dtype=float)) or "").strip().lower() if teacher else ""
        if not told:
            return {"text": "", "source": "none", "words": []}
        t_words = told.split()
        if len(t_words) == len(segs):
            for seg, w in zip(segs, t_words):
                self.learn(seg, w)
            self._plant_sequence(t_words)
        source = "mixed" if any(w is not None for w in words) else "teacher"
        return {"text": told, "source": source, "words": t_words}

    def _plant_sequence(self, words: list) -> None:
        for w in words:
            if w:
                self._last_word = w

    def to_dict(self) -> dict:
        return {
            "trajectories": {w: [[[[round(float(v), 4) for v in f] for f in ex], float(wt)] for ex, wt in exs]
                             for w, exs in self._trajectories.items()},
            "n": {w: int(c) for w, c in self._n.items()},
            "codes": {w: [round(float(v), 4) for v in c] for w, c in self._codes.items()},
            "voice": {"tempo": self._tempo,
                      "n": None if self._voice_n is None else [float(v) for v in self._voice_n],
                      "mean": None if self._voice_mean is None else np.round(self._voice_mean, 6).tolist(),
                      "m2": None if self._voice_m2 is None else np.round(self._voice_m2, 6).tolist()},
            "read": {"words": int(self._read_words), "new": int(self._read_new)},
            "match": {"n": int(self._match_n), "mean": float(self._match_mean),
                      "m2": float(self._match_m2)},
        }

    def load_dict(self, d: dict) -> None:
        """No silent except: a swallowed error would look like «never learned»."""
        if not d:
            return
        self._trajectories = {w: [[np.asarray(ex, dtype=float), float(wt)] for ex, wt in exs]
                              for w, exs in d["trajectories"].items()}
        self._n = {w: int(c) for w, c in d["n"].items()}
        self._codes = {w: np.asarray(c, dtype=float) for w, c in d["codes"].items()}
        v = d["voice"]
        self._tempo = None if v["tempo"] is None else int(v["tempo"])
        self._voice_n = None if v["n"] is None else np.asarray(v["n"], dtype=float)
        self._voice_mean = None if v["mean"] is None else np.asarray(v["mean"], dtype=float)
        self._voice_m2 = None if v["m2"] is None else np.asarray(v["m2"], dtype=float)
        self._read_words = int(d["read"]["words"])
        self._read_new = int(d["read"]["new"])
        self._match_n = int(d["match"]["n"])
        self._match_mean = float(d["match"]["mean"])
        self._match_m2 = float(d["match"]["m2"])

    def rem_downscale(self, factor: float = NIGHT_FACTOR, floor: float = NIGHT_FLOOR) -> int:
        """Ночь уха — `house.laws.downscaled` (Tononi SHY, глубокое держится): ниже `floor` уходит, код слова остаётся
        → число ушедших."""
        from house.laws import downscaled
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
        """Сумма весов образцов — доля уха в давлении сна."""
        return float(sum(float(wt) for exs in self._trajectories.values() for _ex, wt in exs))
