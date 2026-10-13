"""Ухо — слух от рта (`hearing/words`): волна слова в ширине среды и время его звука; закон слуха на среде — слушание
реплики (`Listening`): конец слова, точка, конец абзаца, конец реплики."""
from __future__ import annotations

import numpy as np


class Ear:
    """Слух одного дома; `medium` — среда дома сейчас (связка её заменяет): слово звучит в её ширину."""

    def __init__(self, medium):
        from hearing.words import LearnedHearing
        self._medium = medium
        self._hearing = LearnedHearing()

    @property
    def hearing(self):
        """Выученный слух (коды слов от рта, время звука, новизна прожитого) — приборам."""
        return self._hearing

    def wave(self, word: str):
        """Волна слова в поле: код уха, спроецированный в ширину среды; рта нет → None."""
        c = self._hearing.code(word)
        if c is None:
            return None
        return self._medium().project(np.asarray(c, dtype=float)) % (2 * np.pi)

    def read(self, text: str) -> tuple:
        """Текст абзаца → ([(предложение, [слова])], незнакомых); считается в новизну."""
        return self._hearing.read(text)

    def sound_time(self, word: str) -> float:
        """Время звука слова своим голосом, с."""
        return self._hearing.sound_time(word)

    def novelty_optimum(self) -> float:
        """Доля незнакомых за жизнь — оптимум Вундта из своей истории."""
        return self._hearing.novelty_optimum()

    def text_code(self, text: str):
        """Адрес текста — суперпозиция волн его слов; среда не трогается; без слов — None."""
        sentences = self._hearing.words(text)
        z = np.zeros(self._medium().n, dtype=complex)
        n = 0
        for _s, words in sentences:
            for w in words:
                ph = self.wave(w)
                if ph is not None:
                    z += np.exp(1j * ph)
                    n += 1
        return (np.angle(z) % (2 * np.pi)) if n else None

    def to_dict(self) -> dict:
        return self._hearing.to_dict()

    def load(self, d: dict) -> None:
        self._hearing.load_dict(d)


class Listening:
    """Слушание одной реплики — закон слуха на среде: конец слова (причинная ошибка против прежнего, ребро «что за чем» —
    Хебб во времени), точка (звезда со-удержания — единица на слово, свёртка предложения), конец абзаца (его предложения —
    одна свёртка), конец реплики (свёртка её абзацев; средняя неожиданность)."""

    def __init__(self):
        self.prev = None                 # (узел, фазы) прошлого слова предложения
        self.surprises: list = []        # причинные ошибки реплики
        self.chunks: list = []           # свёртки предложений абзаца
        self.parts: list = []            # части реплики (абзацы)

    def word(self, bc, k: str, ph) -> None:
        """Конец слова: причинная ошибка среды против прежнего слова, потом ребро прежнее → это."""
        prev = self.prev
        if prev is not None:
            if bc.n_nodes >= 2:
                self.surprises.append(bc.surprise(prev[1], ph))
            if prev[0] != k:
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
            self.chunks.append((ck, bc.phases(ck)))
        return bc.superpose([k for k, _p in keyed])[0]

    def paragraph(self, bc) -> None:
        """Пустая строка (конец абзаца): его предложения — в одну свёртку; одно предложение — само себе часть."""
        chunks, self.chunks = self.chunks, []
        pk = bc.wrap(chunks) if len(chunks) > 1 else None
        part = (pk, bc.phases(pk)) if pk is not None else (chunks[0] if chunks else None)
        if part is not None:
            self.parts.append(part)

    def turn(self, bc) -> float:
        """Конец реплики: свёртка её абзацев (одного — нет: он и есть реплика). → средняя причинная ошибка реплики."""
        bc.wrap(self.parts)
        s = self.surprises
        return float(np.mean(s)) if s else 0.0
