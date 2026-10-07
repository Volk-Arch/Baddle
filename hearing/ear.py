"""Ухо — слух от рта (`hearing/words`): волна слова в ширине поля и время его звука; книга входит речью."""
from __future__ import annotations


class Ear:
    """Слух одного дома."""

    def __init__(self, rt):
        self.rt = rt
        from hearing.words import LearnedHearing
        self._hearing = LearnedHearing()

    @property
    def hearing(self):
        return self._hearing

    def wave(self, word: str):
        """Волна слова в поле: код уха, спроецированный в ширину поля; рта нет → None."""
        import numpy as _np
        c = self._hearing.code(word)
        if c is None:
            return None
        return self.rt.substrate.belief_core._project(_np.asarray(c, dtype=float)) % (2 * _np.pi)

    def ingest_book(self, text: str, source: str = "book", max_sentences: int = 500) -> int:
        """Книга — путём реплики (слово звучит, порядок — ребро, точка — свёртка) → число прочитанных предложений."""
        from speech.conversation import read_into_field
        return int(read_into_field(self.rt, text, source=source, max_sentences=max_sentences)["sentences"])
