"""Ухо — один орган слуха от рта: вход — текст, и слово звучит субстрату целиком (Игорь 10-07: непрерывную речь пришлось
бы резать, и в поле легли бы не слова). Незнакомое слово говорит рот (piper), улитка слышит: звучит то, что громче колена
улитки (`_sounding` — один закон «звучит»: тише — тишина комнаты); код слова — банк утечек огибающей с лог-шагом постоянных
от его начала (`code`: масштабно-инвариантная история — Shankar & Howard 2012), нормированный пулом каждой постоянной и
привыкший к своему голосу; время звука (`sound_time`) — столько слово держит свою сборку в поле. Чтение делит текст на
предложения и слова. Среды ухо не держит: код в фазы среды проецирует принимающая среда (`BeliefCore.project`). Ключи мира
на среде — точка, конец абзаца, конец реплики — свёртка одним законом этажа (`BeliefCore.wrap`; ставит их дверь текста).
Ухо учит лишь сказанное миром: своя фраза дома его не трогает (время акта — у рта, `speech.mouth.act_s`)."""
from __future__ import annotations

import re

import numpy as np

from hearing.cochlea import FRAME_S, envelope_frames
from house.laws import unit, unit_rows
from memory.field import GRAIN_S, TAU_S

#: колено сжатия волосковой клетки — на 30 дБ ниже уровня, к которому ухо приспособилось (делительная адаптация слухового
#:   нерва к статистике уровня — Dean, Harper & McAlpine 2005; Wen et al. 2009): там лежит тишина комнаты — свой диапазон
#:   речи 30 дБ (French & Steinberg 1947; ANSI S3.5), шум комнаты на 15…20 дБ ниже разговорной речи (Pearsons, Bennett &
#:   Fidell 1977); шёпот и крик звучат одним законом
KNEE = 10.0 ** (-30.0 / 20.0)
#: банк утечек огибающей — K постоянных лог-шагом от зерна уха (тоньше ухо не различает) до окна, в котором среда держит
#:   слово (`TAU_S`: дольше история слова в среде не живёт); масштабно-инвариантная история (Shankar & Howard 2012; клетки
#:   с разными постоянными адаптации после начала звука — Westerman & Smith 1984); K — устройство банка, как полосы улитки
K = 8
_TAU = GRAIN_S * (TAU_S / GRAIN_S) ** (np.arange(K) / (K - 1.0))


class Ear:
    """Слух одного дома: слово → его код и время звука; учит рот."""

    _SENT_RE = re.compile(r"[.!?…]+|\n\s*\n")            # точка или долгая пауза — разрыв цепи
    _WORD_RE = re.compile(r"[а-яёa-z0-9]+(?:-[а-яёa-z0-9]+)*", re.IGNORECASE)

    def __init__(self):
        self._codes: dict = {}                       # сказанное ртом → код, услышанный ухом; текст — у рта
        self._dur: dict = {}                         # сказанное ртом → время звука, с
        self._voice_n = 0                            # свой голос: слов прожито ⊕ сумма их откликов банка
        self._voice_sum = None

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
    @staticmethod
    def _sounding(wav) -> np.ndarray:
        """ЗВУЧИТ — один закон: громкость кадра улитки (`FRAME_S`; средняя по полосам огибающая) против уровня, к которому ухо
        приспособилось (самый громкий кадр голоса), сжата коленом (`KNEE`); слово — от первого звучащего кадра до последнего:
        тихая смычка внутри — часть слова и сама признак (Lisker 1957). Звука нет — пусто. → (кадров слова, каналы) сжатой
        огибающей."""
        env = envelope_frames(wav)
        L = float(env.mean(axis=1).max()) if env.size else 0.0
        if not L > 0.0:
            return env[:0]
        E = np.log1p(env / (KNEE * L))
        on = np.flatnonzero(E.mean(axis=1) > np.log(2.0))
        return E[on[0]:on[-1] + 1] if on.size else E[:0]

    @staticmethod
    def _bank(E: np.ndarray) -> np.ndarray:
        """Банк утечек от начала звука: постоянная τ копит огибающую (форма) и её ход (движение — порядок звуков) с весом
        exp(−t/τ) по времени звука от начала — короткая держит начало, длинная — слово целиком (преобразование Лапласа
        звука от начала: Shankar & Howard 2012); пул каждой постоянной нормирован делительно (Carandini & Heeger 2012):
        шёпот и крик — одно слово. → (K, 2·каналы) — форма ⊕ движение по постоянным."""
        t = np.arange(E.shape[0]) * FRAME_S
        W = np.exp(-t[None, :] / _TAU[:, None])
        form = W @ E
        move = W[:, 1:] @ unit_rows(np.diff(E, axis=0))
        return np.concatenate([unit_rows(form), unit_rows(move)], axis=1)

    def _learn_from_mouth(self, words: list) -> int:
        """Рот говорит партию, ухо кладёт код и время звука каждого: звучащее короче зерна уха не различается; свой голос
        прожит всей партией прежде кодов. → число слов."""
        from speech import mouth as piper_voice
        if not piper_voice.available():
            return 0
        grain = int(round(GRAIN_S / FRAME_S))
        heard = {w: E for w, wav in piper_voice.say_words(list(words)).items() for E in [self._sounding(wav)]
                 if E.shape[0] >= grain}
        if not heard:
            return 0
        banks = {w: self._bank(E) for w, E in heard.items()}
        for b in banks.values():
            self._voice_n += 1
            self._voice_sum = b if self._voice_sum is None else self._voice_sum + b
        for w, b in banks.items():
            self._codes[w] = self._own(b)
            self._dur[w] = heard[w].shape[0] * FRAME_S
        return len(banks)

    def _own(self, b: np.ndarray) -> np.ndarray:
        """ПРИВЫКАНИЕ к своему голосу: отклик банка за вычетом прожитого своего голоса — среднего откликов сказанного, сжатого
        к нулю на шум своей выборки (James & Stein 1961: среднее N откликов мощности 2K несёт шум 2K/N; голос, не стоящий над
        ним, не вычитается — первое слово остаётся собой): общее тождества не несёт — его гасят до проекции (`rejected.md`
        «несвязанные 0.51»); форма и движение поровну."""
        m = self._voice_sum / self._voice_n
        g = b - m * max(0.0, 1.0 - (2.0 * K / self._voice_n) / max(float((m * m).sum()), 1e-12))
        c = g.shape[1] // 2
        return np.concatenate([unit(g[:, :c], float), unit(g[:, c:], float)]) / np.sqrt(2.0)

    # ── связка ──
    def to_dict(self) -> dict:
        return {
            "codes": {w: [round(float(v), 4) for v in c] for w, c in self._codes.items()},
            "dur": {w: round(float(t), 3) for w, t in self._dur.items()},
            "voice": {"n": int(self._voice_n),
                      "sum": None if self._voice_sum is None else np.round(self._voice_sum, 6).tolist()},
        }

    def load(self, d: dict) -> None:
        """Слух из связки — строго: проглоченная ошибка выглядела бы как «не учился»."""
        self._codes = {w: np.asarray(c, dtype=float) for w, c in d["codes"].items()}
        self._dur = {w: float(t) for w, t in d["dur"].items()}
        v = d["voice"]
        self._voice_n = int(v["n"])
        self._voice_sum = None if v["sum"] is None else np.asarray(v["sum"], dtype=float)
