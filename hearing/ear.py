"""Ухо — один орган слуха от рта: вход — текст, и слово звучит субстрату целиком (Игорь 10-07: непрерывную речь пришлось
бы резать, и в поле легли бы не слова). Незнакомое слово говорит рот (piper), улитка слышит: звучит то, что громче колена
улитки (`_sounding` — один закон «звучит»: тише — тишина комнаты); код слова — банк утечек огибающей с лог-шагом постоянных
от его начала (`code`: масштабно-инвариантная история — Shankar & Howard 2012), нормированный пулом каждой постоянной и
привыкший к своему голосу; время звука (`sound_time`) — столько слово держит свою сборку в поле. Чтение делит текст на
предложения и слова. Среды ухо не держит: код в фазы среды проецирует принимающая среда (`BeliefCore.project`). Ключи мира
на среде — точка, конец абзаца, конец реплики — свёртка одним законом этажа (`BeliefCore.wrap`; ставит их дверь текста).
Ухо учит лишь сказанное миром: своя фраза дома его не трогает (время акта — у рта, `speech.mouth.render`)."""
from __future__ import annotations

import re
import base64
from collections import OrderedDict
from threading import Lock

import numpy as np

from hearing.cochlea import CHANNELS, FRAME_S, SR, envelope_frames
from house.laws import BODY_HZ, stein, unit, unit_rows
from memory.field import GRAIN_S, TAU_S

#: колено сжатия волосковой клетки — на 30 дБ ниже уровня, к которому ухо приспособилось (делительная адаптация слухового
#:   нерва к статистике уровня — Dean, Harper & McAlpine 2005; Wen et al. 2009): там лежит тишина комнаты — свой диапазон
#:   речи 30 дБ (French & Steinberg 1947; ANSI S3.5), шум комнаты на 15…20 дБ ниже разговорной речи (Pearsons, Bennett &
#:   Fidell 1977); шёпот и крик звучат одним законом
KNEE = 10.0 ** (-30.0 / 20.0)
#: клетки времени Поста (Shankar & Howard 2012, Eq. 5): K окон лог-шагом от зерна уха до окна слова (`TAU_S/3 ≈ 0.5 с`,
#:   порядок n = 4: пик на τ_k, ширина σ/τ = 1/√n — узкие локализованные окна во времени вместо перекрывающихся хвостов)
K = 8
_ORDER = 4
_sounds = OrderedDict()
_sounds_lock = Lock()
_TAU = GRAIN_S * ((TAU_S / 3.0) / GRAIN_S) ** (np.arange(K) / (K - 1.0))


class Ear:
    """Слух одного дома: слово → его код и время звука; учит рот."""

    _SENT_RE = re.compile(r"[.!?…]+|\n\s*\n")            # точка или долгая пауза — разрыв цепи
    _WORD_RE = re.compile(r"[а-яёa-z0-9]+(?:-[а-яёa-z0-9]+)*", re.IGNORECASE)

    def __init__(self):
        self._codes: dict = {}                       # сказанное ртом → код, услышанный ухом; текст — у рта
        self._dur: dict = {}                         # сказанное ртом → время звука, с
        self._voice_n = 0                            # свой голос: слов прожито ⊕ сумма их откликов банка
        self._voice_sum = None
        self._contours = {}               # огибающие улитки до свёртки в код слова
        self._last_wav: dict = {}                    # транзиентный буфер звука только что услышанных слов (для AuditoryCortex)
        self._last_ipa: dict = {}                    # транзиентный поток моторных фонем только что услышанных слов

    # ── чтение ──
    def read(self, text: str, limit: int | None = None) -> list:
        """Текст абзаца → [[слова предложения]]; незнакомые слова ухо учит от рта, слово без кода выпадает."""
        from itertools import islice
        return [ws for ws in self._known(list(islice(self._phrases(text), limit))) if ws]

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
        return list(self._phrases(text))

    def _phrases(self, text: str):
        text = (text or "") + "."
        start = 0
        for pause in self._SENT_RE.finditer(text):
            words = [w.lower() for w in self._WORD_RE.findall(text[start:pause.start()])]
            start = pause.end()
            if words:
                yield words

    def _known(self, sentences: list) -> list:
        """Незнакомое говорит рот; слово без кода выпадает."""
        unknown = sorted({w for ws in sentences for w in ws if w not in self._contours})
        if unknown:
            self._learn_from_mouth(unknown)
        return [[w for w in ws if w in self._codes] for ws in sentences]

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
        """Клетки времени Поста (Shankar & Howard 2012, Eq. 5: w_k(t) ∝ (t/τ_k)^n·exp(−n·t/τ_k)) от начала и от конца слова
        поверх латерального торможения улитки (Δf — форманты) и движения во времени (Δt — переходы согласных); пул каждой
        клетки нормирован делительно (Carandini & Heeger 2012): шёпот и крик — одно слово. → (K, 4·каналы−2)."""
        t = np.arange(E.shape[0]) * FRAME_S + 0.5 * FRAME_S
        u = t[None, :] / _TAU[:, None]
        W = (u ** _ORDER) * np.exp(-_ORDER * (u - 1.0))
        W[0] = np.exp(-t / _TAU[0])
        Ef = np.diff(E, axis=1)
        Et = np.diff(E, axis=0)
        return np.concatenate([unit_rows(W @ Ef), unit_rows(W @ Ef[::-1]),
                               unit_rows(W[:, 1:] @ unit_rows(Et)), unit_rows(W[:, 1:] @ unit_rows(Et[::-1]))], axis=1)

    def _learn_from_mouth(self, words: list) -> int:
        """Рот говорит партию, ухо кладёт код и время звука каждого: звучащее короче зерна уха не различается; свой голос
        прожит всей партией прежде кодов. → число слов."""
        from speech import mouth as piper_voice
        if not piper_voice.available():
            return 0
        # Между домами переиспользуем только детерминированный сигнал до
        # привыкания. Фон голоса и код конкретного уха остаются индивидуальны.
        signature = piper_voice.voice_signature()
        heard, missing = {}, []
        with _sounds_lock:
            for w in dict.fromkeys(words):
                key = (signature, w)
                if key in _sounds:
                    _sounds.move_to_end(key)
                    heard[w] = _sounds[key]
                else:
                    missing.append(w)
        if missing:
            grain = int(round(GRAIN_S / FRAME_S))
            wavs, ipas = piper_voice.say_words_with_ipa(missing)
            for w, wav in wavs.items():
                env = self._sounding(wav)
                if len(env) >= grain:
                    heard[w] = (self._bank(env), env, wav, ipas.get(w, ""))
            with _sounds_lock:
                for w in missing:
                    if w in heard:
                        _sounds[signature, w] = heard[w]
                while len(_sounds) > 512:
                    _sounds.popitem(last=False)
        for w, (_, env, wav, _) in heard.items():
            # Код слова привык к уровню голоса. Телу возвращаем энергию исходного
            # PCM в единицах времени контакта, без усиления тихих слов.
            contour = np.expm1(env)
            scale = np.linalg.norm(wav) * np.sqrt(BODY_HZ / SR) / np.linalg.norm(contour)
            self._contours[w] = (contour * scale).astype('<f2')
        ordered = [w for w in dict.fromkeys(words) if w in heard and w not in self._codes]
        for w in ordered:
            b = heard[w][0]
            self._voice_n += 1
            self._voice_sum = b if self._voice_sum is None else self._voice_sum + b
        for w in ordered:
            b, env, wav, ipa = heard[w]
            self._codes[w] = self._own(b)
            self._dur[w] = len(env) * FRAME_S
            self._last_wav[w] = wav.copy()
            if ipa:
                self._last_ipa[w] = ipa
        return len(ordered)

    def pop_sensory(self, word: str) -> tuple["np.ndarray | None", str]:
        """Забирает транзиентный акустический звук и IPA-фонемы только что услышанного слова для слуховой коры
        (`AuditoryCortex.imprint`), не оставляя текстовых копий в памяти уха."""
        w = str(word or "").strip().lower()
        return self._last_wav.pop(w, None), self._last_ipa.pop(w, "")

    def contour(self, word):
        """Тот же звук при повторном чтении, в том числе после загрузки."""
        return self._contours.get(word, ())

    # ── ЕДИНЫЙ СЛУХОВОЙ ТРАКТ (сырой звук: радио, микрофон, WAV/MP3, синтезированный голос) ──
    def hear_audio_events(self, wav: np.ndarray, sr: int = 22050) -> list[dict]:
        """Превращает непрерывный сырой звук (радио / микрофон / аудиофайл) в поток звуковых событий БЕЗ текста:
          1. Ресемплинг на частоту улитки `SR` (22050 Гц).
          2. Улитка (`cochlea.envelope_frames`) + адаптивный VAD по колену `KNEE`:
             вырезает звучащие сегменты (слоги/слова, ≥ 60 мс), разделённые паузами;
             длинная пауза (≥ 0.45 с) помечает конец фразы (`wrap=True`) — ровно как точка в речи!
          3. Каждый сегмент проходит тот же банк клеток Поста `_bank → _own` и возвращает:
             `[{"code": np.ndarray, "dur": float, "wav": np.ndarray, "pause_after": bool}]`."""
        from hearing.cochlea import SR
        x = np.asarray(wav, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return []
        if int(sr) != SR and x.size > 1:
            n_out = max(1, int(round(x.size * (SR / float(sr)))))
            idx = np.linspace(0.0, x.size - 1.0, n_out, dtype=np.float32)
            x = np.interp(idx, np.arange(x.size, dtype=np.float32), x).astype(np.float32)
        env = envelope_frames(x)
        L = float(env.mean(axis=1).max()) if env.size else 0.0
        if not L > 1e-6:
            return []
        E = np.log1p(env / (KNEE * L))
        active = E.mean(axis=1) > np.log(2.0)
        hop_samples = max(1, int(round(SR * FRAME_S)))
        min_seg = max(3, int(round(2.0 * GRAIN_S / FRAME_S)))      # событие ≥ 60 мс (2 зерна уха)
        gap_merge = max(2, int(round(0.09 / FRAME_S)))             # смычка внутри слова ≤ 90 мс не рвёт слово
        phrase_gap = max(8, int(round(0.45 / FRAME_S)))            # пауза ≥ 450 мс = конец фразы (wrap)

        # Группируем активные кадры с учётом коротких смычек
        segs: list[list[int]] = []
        i, n_f = 0, int(active.size)
        while i < n_f:
            if not active[i]:
                i += 1
                continue
            j = i
            while j < n_f and active[j]:
                j += 1
            if segs and (i - segs[-1][1]) <= gap_merge:
                segs[-1][1] = j
            else:
                segs.append([i, j])
            i = j

        events: list[dict] = []
        for idx_s, (a, b) in enumerate(segs):
            if (b - a) < min_seg:
                continue
            # Слишком длинный непрерывный поток (музыка/скороговорка > 1.0 с) делим окнами по ~0.55 с
            max_frames = int(round(0.60 / FRAME_S))
            sub_ranges = [(s0, min(b, s0 + max_frames)) for s0 in range(a, b, max_frames)]
            for k_sub, (s0, s1) in enumerate(sub_ranges):
                if (s1 - s0) < min_seg:
                    continue
                E_seg = E[s0:s1]
                bank = self._bank(E_seg)
                self._voice_n += 1
                self._voice_sum = bank if self._voice_sum is None else self._voice_sum + bank
                code = self._own(bank)
                dur = (s1 - s0) * FRAME_S
                wav_seg = x[s0 * hop_samples: min(x.size, s1 * hop_samples)]
                is_last_sub = (k_sub == len(sub_ranges) - 1)
                next_gap = (segs[idx_s + 1][0] - b) if (idx_s + 1 < len(segs)) else phrase_gap
                events.append({
                    "code": code,
                    "dur": float(dur),
                    "wav": wav_seg,
                    "pause_after": bool(is_last_sub and next_gap >= phrase_gap),
                })
        return events

    def _own(self, b: np.ndarray) -> np.ndarray:
        """ПРИВЫКАНИЕ к своему голосу: отклик банка за вычетом прожитого своего голоса — среднего откликов сказанного, сжатого
        к нулю на шум своей выборки (James & Stein 1961: среднее N откликов мощности 4K несёт шум 4K/N; голос, не стоящий над
        ним, не вычитается — первое слово остаётся собой): общее тождества не несёт — его гасят до проекции."""
        m = self._voice_sum / self._voice_n
        g = b - m * stein(4.0 * K / self._voice_n, max(float((m * m).sum()), 1e-12))
        return unit(g, float)

    # ── связка ──
    def to_dict(self) -> dict:
        return {
            "codes": {w: [round(float(v), 4) for v in c] for w, c in self._codes.items()},
            "dur": {w: round(float(t), 3) for w, t in self._dur.items()},
            "contours": {w: base64.b64encode(a.tobytes()).decode('ascii') for w, a in self._contours.items()},
            "voice": {"n": int(self._voice_n),
                      "sum": None if self._voice_sum is None else np.round(self._voice_sum, 6).tolist()},
        }

    def load(self, d: dict) -> None:
        """Слух из связки — строго: проглоченная ошибка выглядела бы как «не учился»."""
        self._codes = {w: np.asarray(c, dtype=float) for w, c in d["codes"].items()}
        self._dur = {w: float(t) for w, t in d["dur"].items()}
        self._contours = {w: np.frombuffer(base64.b64decode(s, validate=True), '<f2').reshape(-1, CHANNELS)
                          for w, s in d.get("contours", {}).items()}
        v = d["voice"]
        self._voice_n = int(v["n"])
        self._voice_sum = None if v["sum"] is None else np.asarray(v["sum"], dtype=float)
