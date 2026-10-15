"""Гиппокамп — индекс прожитого (Teyler & DiScenna 1986): эпизод ЕСТЬ целое среды — предложение (`BeliefCore.wrap`): из чего
сложено — его члены, адрес — его волна, припоминание — целые, что выжили под подсказкой (`BeliefCore.surfaced`); похожие не
сливаются — тождество целого одно на дом (`recall`). Сам гиппокамп держит лишь ГОЛОС источника каждого эпизода — откуда знаю
(контекст кодирования — Johnson, Hashtroudi & Lindsay 1993). Своей ночи нет: эпизод живёт, пока живо его целое."""
from __future__ import annotations


class Hippocampus:
    """Голоса эпизодов одного дома: целое → голоса, что его сказали."""

    def __init__(self):
        self._voices: dict = {}

    def lay(self, whole: str, voice: str) -> str:
        """Целое `whole`, сказанное голосом `voice`, — эпизод; голос добавляется к прежним. → ключ целого."""
        k = str(whole)
        self._voices[k] = (self._voices[k] if k in self._voices else frozenset()) | {str(voice)}
        return k

    def voices(self, whole) -> frozenset:
        """Голоса эпизода; не эпизод — пусто."""
        k = str(whole)
        return self._voices[k] if k in self._voices else frozenset()

    def __contains__(self, whole) -> bool:
        return str(whole) in self._voices

    def __len__(self) -> int:
        return len(self._voices)

    def clear(self) -> None:
        self._voices = {}

    def to_dict(self, alive) -> dict:
        """Голоса эпизодов, чьи целые живы в среде `alive`."""
        return {"voices": {k: sorted(v) for k, v in self._voices.items() if k in alive}}

    @classmethod
    def from_dict(cls, d: dict) -> "Hippocampus":
        inst = cls()
        inst._voices = {str(k): frozenset(str(v) for v in vs) for k, vs in d["voices"].items()}
        return inst
