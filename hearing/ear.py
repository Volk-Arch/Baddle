"""Ухо — один орган слуха от рта: вход — текст, и слово звучит субстрату целиком (Игорь 10-07: непрерывную речь пришлось
бы резать, и в поле легли бы не слова). Незнакомое слово говорит рот (piper), улитка слышит: код слова — форма его звука в
кусках лог-времени от начала, к которой ухо привыкло своим голосом (`code`), и время его звука (`sound_time`) — столько
слово держит свою сборку в поле. Чтение делит текст на предложения и слова. Среды ухо не держит: код в фазы среды
проецирует принимающая среда (`BeliefCore.project`). Закон слуха на среде — слушание реплики (`Listening`): конец слова,
точка, закрытие этажа (абзац, реплика)."""
from __future__ import annotations

import re

import numpy as np

from hearing.cochlea import CHANNELS, SR, envelope_frames
from house.laws import unit_rows as _unit_rows


class Ear:
    """Слух одного дома: слово → его код и время звука; учит рот."""

    #: зерно уха — кадров улитки (~30 мс): тоньше ухо не различает
    _GRAIN = 3
    #: громче этой доли своего громкого уровня — звук слова, тише — пауза рендера (закон уха: шёпот и крик — одинаково)
    _VOICED = 0.15
    _K_FRAMES = 8                                          # кусков лог-времени на код слова
    _SENT_RE = re.compile(r"[.!?…]+|\n\s*\n")            # точка или долгая пауза — разрыв цепи
    _WORD_RE = re.compile(r"[а-яёa-z0-9]+(?:-[а-яёa-z0-9]+)*", re.IGNORECASE)

    def __init__(self):
        self._codes: dict = {}                       # сказанное ртом → код, услышанный ухом; текст — у рта
        self._dur: dict = {}                         # сказанное ртом → время звука, с
        # свой голос: темп (кадров улитки на кусок) ⊕ Уэлфорд формы по кускам (молчавший кусок не в счёт)
        self._tempo = None
        self._voice_n = None
        self._voice_mean = None
        self._voice_m2 = None

    # ── чтение ──
    def read(self, text: str) -> list:
        """Текст абзаца → [(предложение, [слова])]; незнакомые слова ухо учит от рта, слово без кода выпадает."""
        return self._known(self._sentences(text))

    def code(self, word: str):
        """Код слова — его звук своим голосом; несказанное — сказать ртом; рта нет — None."""
        w = str(word or "").strip().lower()
        if not w:
            return None
        if w not in self._codes:
            self._learn_from_mouth([w])
        return self._codes[w] if w in self._codes else None

    def sound_time(self, word: str) -> float:
        """Время звука слова своим голосом, с; несказанное — сказать ртом; рта нет — 0."""
        w = str(word or "").strip().lower()
        if w and w not in self._dur:
            self.code(w)
        return float(self._dur[w]) if w in self._dur else 0.0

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

    # ── звук → код ──
    def _frames(self, wav) -> np.ndarray:
        """Кадры 10 мс: log1p огибающей (`envelope_frames`), сглаженной на зерно; тихие выброшены."""
        E = np.log1p(envelope_frames(wav) * 1000.0)
        if len(E) >= self._GRAIN:
            S = E.copy()
            S[1] = (E[0] + E[1]) / 2
            S[2:] = (E[:-2] + E[1:-1] + E[2:]) / 3
            E = S
        E = E[np.any(E, axis=1)]
        return E if E.shape[0] else np.zeros((0, CHANNELS))

    def _voiced_s(self, wav) -> float:
        """Время звука слова, с: окна 10 мс громче `_VOICED` своего громкого уровня (медиана окон выше медианы)."""
        x = np.asarray(wav, dtype=float).reshape(-1)
        win = max(1, int(SR * 0.01))
        n = x.size // win
        if n < 1:
            return 0.01
        e = np.sqrt((x[:n * win].reshape(n, win) ** 2).mean(axis=1))
        med = float(np.median(e[e > 0])) if np.any(e > 0) else 0.0
        loud = float(np.median(e[e > med])) if np.any(e > med) else med
        return 0.01 * max(1, int((e > self._VOICED * loud).sum()))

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

    # ── связка ──
    def to_dict(self) -> dict:
        return {
            "codes": {w: [round(float(v), 4) for v in c] for w, c in self._codes.items()},
            "dur": {w: round(float(t), 3) for w, t in self._dur.items()},
            "voice": {"tempo": self._tempo,
                      "n": None if self._voice_n is None else [float(v) for v in self._voice_n],
                      "mean": None if self._voice_mean is None else np.round(self._voice_mean, 6).tolist(),
                      "m2": None if self._voice_m2 is None else np.round(self._voice_m2, 6).tolist()},
        }

    def load(self, d: dict) -> None:
        """Слух из связки — строго: проглоченная ошибка выглядела бы как «не учился»."""
        self._codes = {w: np.asarray(c, dtype=float) for w, c in d["codes"].items()}
        self._dur = {w: float(t) for w, t in d["dur"].items()}
        v = d["voice"]
        self._tempo = None if v["tempo"] is None else int(v["tempo"])
        self._voice_n = None if v["n"] is None else np.asarray(v["n"], dtype=float)
        self._voice_mean = None if v["mean"] is None else np.asarray(v["mean"], dtype=float)
        self._voice_m2 = None if v["m2"] is None else np.asarray(v["m2"], dtype=float)


class Listening:
    """Слушание одной реплики — закон слуха на среде: конец слова (ребро «что за чем» — Хебб во времени), точка (звезда
    со-удержания — единица на слово, свёртка предложения), закрытие этажа — один закон на каждом (`close`): целые этажа
    ниже сворачиваются в одно (Hasson et al. 2008; Lerner et al. 2011)."""

    def __init__(self):
        self.prev = None                 # (узел, фазы) прошлого слова предложения
        self.parts: list = [[], []]      # целые предложений абзаца · целые абзацев реплики

    def word(self, bc, k: str, ph) -> None:
        """Конец слова: ребро прежнее → это."""
        prev = self.prev
        if prev is not None and prev[0] != k:
            bc.plant_edge(prev[1], ph, durable=(prev[0], k))
        self.prev = (k, ph)

    def sentence(self, bc, keyed: list):
        """Точка: звезда со-удержания (единица на слово), свёртка предложения. → адрес предложения (суперпозиция)."""
        self.prev = None
        if len(keyed) > 1:
            wa = 1.0 / (len(keyed) - 1)
            for i, (a, pa) in enumerate(keyed):
                for b, pb in keyed[i + 1:]:
                    if a != b:
                        bc.plant_assoc(pa, pb, weight=wa, durable=(a, b))
        ck = bc.wrap(keyed)
        if ck is not None:
            self.parts[0].append((ck, bc.phases(ck)))
        return bc.superpose([k for k, _p in keyed])

    def close(self, bc, floor: int) -> None:
        """Конец этажа `floor` (1 — абзац: пустая строка, 2 — реплика): его части — в одну свёртку; одна часть — сама себе
        целое и идёт этажом выше как есть."""
        ps, self.parts[floor - 1] = self.parts[floor - 1], []
        whole = bc.wrap(ps)
        part = (whole, bc.phases(whole)) if whole is not None else (ps[0] if ps else None)
        if floor < len(self.parts) and part is not None:
            self.parts[floor].append(part)
