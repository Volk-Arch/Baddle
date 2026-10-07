"""Слух от рта: вход — текст, и слово звучит субстрату целиком (Игорь 10-07: непрерывную речь пришлось бы резать, и в
поле легли бы не слова). Незнакомое слово говорит рот (piper), улитка слышит: волна слова — форма его звука в кусках
лог-времени от начала, к которой ухо привыкло своим голосом (`code`), и время его звука (`sound_time`) — столько слово
держит свою сборку в поле. Чтение делит текст на предложения и слова.
"""
from __future__ import annotations

import re

import numpy as np

from hearing.cochlea import CochlearPhaseAdapter
from house.laws import unit_rows as _unit_rows


class LearnedHearing:
    """Слово → его волна и время звука; учит рот."""

    def __init__(self):
        self._adapter = CochlearPhaseAdapter()
        self._codes: dict = {}                       # сказанное ртом → волна, услышанная ухом; текст — у рта
        self._dur: dict = {}                         # сказанное ртом → время звука, с
        # свой голос: темп (кадров улитки на кусок) ⊕ Уэлфорд формы по кускам (молчавший кусок не в счёт)
        self._tempo = None
        self._voice_n = None
        self._voice_mean = None
        self._voice_m2 = None
        self._read_words = 0
        self._read_new = 0

    #: зерно уха — кадров улитки (~30 мс): тоньше ухо не различает
    _GRAIN = 3
    #: громче этой доли своего громкого уровня — звук слова, тише — пауза рендера (закон уха: шёпот и крик — одинаково)
    _VOICED = 0.15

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

    def _voiced_s(self, wav) -> float:
        """Время звука слова, с: окна 10 мс громче `_VOICED` своего громкого уровня (медиана окон выше медианы)."""
        x = np.asarray(wav, dtype=float).reshape(-1)
        win = max(1, int(self._adapter.sr * 0.01))
        n = x.size // win
        if n < 1:
            return 0.01
        e = np.sqrt((x[:n * win].reshape(n, win) ** 2).mean(axis=1))
        med = float(np.median(e[e > 0])) if np.any(e > 0) else 0.0
        loud = float(np.median(e[e > med])) if np.any(e > med) else med
        return 0.01 * max(1, int((e > self._VOICED * loud).sum()))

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
        """Рот говорит партию, ухо кладёт код и время звука каждого → число слов."""
        from speech import mouth as piper_voice
        if not piper_voice.available():
            return 0
        said = piper_voice.say_words(list(words))
        heard = {w: (E, wav) for w, wav in said.items() for E in [self._frames(wav)] if E.shape[0] >= self._GRAIN}
        if not heard:
            return 0
        if self._tempo is None:
            # K кусков покрывают обычное своё слово
            self._tempo = max(1, int(round(float(np.median([len(E) for E, _w in heard.values()])) / self._K_FRAMES)))
        shapes = {w: self._shape(E) for w, (E, _wav) in heard.items()}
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
            self._dur[w] = self._voiced_s(heard[w][1])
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

    def sound_time(self, word: str) -> float:
        """Время звука слова, с; несказанное — сказать ртом; рта нет — 0."""
        w = str(word or "").strip().lower()
        if w and w not in self._dur:
            self.code(w)
        return float(self._dur.get(w, 0.0))

    def to_dict(self) -> dict:
        return {
            "codes": {w: [round(float(v), 4) for v in c] for w, c in self._codes.items()},
            "dur": {w: round(float(t), 3) for w, t in self._dur.items()},
            "voice": {"tempo": self._tempo,
                      "n": None if self._voice_n is None else [float(v) for v in self._voice_n],
                      "mean": None if self._voice_mean is None else np.round(self._voice_mean, 6).tolist(),
                      "m2": None if self._voice_m2 is None else np.round(self._voice_m2, 6).tolist()},
            "read": {"words": int(self._read_words), "new": int(self._read_new)},
        }

    def load_dict(self, d: dict) -> None:
        """Без молчаливого except: проглоченная ошибка выглядела бы как «не учился»."""
        if not d:
            return
        self._codes = {w: np.asarray(c, dtype=float) for w, c in d["codes"].items()}
        self._dur = {w: float(t) for w, t in d["dur"].items()}
        v = d["voice"]
        self._tempo = None if v["tempo"] is None else int(v["tempo"])
        self._voice_n = None if v["n"] is None else np.asarray(v["n"], dtype=float)
        self._voice_mean = None if v["mean"] is None else np.asarray(v["mean"], dtype=float)
        self._voice_m2 = None if v["m2"] is None else np.asarray(v["m2"], dtype=float)
        self._read_words = int(d["read"]["words"])
        self._read_new = int(d["read"]["new"])
