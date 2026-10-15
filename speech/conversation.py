"""Разговор: текст входит речью — слово звучит субстрату целиком своим временем звука (`BeliefCore.sound`), узнаётся законом
тождества среды (`BeliefCore.hear`): код слова даёт один орган слуха (`hearing.ear.Ear`), в фазы его проецирует
принимающая среда; «что за чем» и со-удержание звучавшего растут в среде сами; ключи мира — точка, конец абзаца, конец
реплики — свёртка одним законом этажа (`BeliefCore.wrap`); целое предложения — эпизод гиппокампа (голос источника). Ответ —
язык, когда реплика прозвучала. Лента реплик и голоса во времени — орган разговора (`Talk`); дословной нити разговора рядом
с полем нет: сказанное живёт волнами и эпизодами, дословное забывается и при припоминании строится заново (Sachs 1967; Potter &
Lombardi 1990). Дверь текста (`read_into_field`) только ставит миги органов ключами мира.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import re

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from house.runtime import Runtime


class Talk:
    """Разговор одного дома: лента реплик (показ и событие наружу; рту не читается), голоса во времени мира (до когда
    звучит поставленное каждым), реплика, на которую отвечает круг (голос боя молчит)."""

    def __init__(self):
        self.turns: list[dict] = []
        self._voices: dict = {}          # голос → с мира, когда смолкнет поставленное им
        self.addressed = None            # реплика, на которую отвечает круг разговора

    def record(self, role: str, text: str, via: str = "") -> int:
        """Реплика в ленту → её индекс."""
        import time as _t
        self.turns.append({"role": str(role), "text": str(text)[:4000], "ts": float(_t.time()), "via": str(via)})
        return len(self.turns) - 1

    def sounds(self, voice: str, end: float) -> None:
        """Поставленное голосом `voice` звучит до `end`, с мира."""
        self._voices[voice] = float(end)

    def voice_end(self, voice: str) -> float:
        """С мира, когда смолкнет поставленное голосом `voice`; молчит — 0."""
        return self._voices[voice] if voice in self._voices else 0.0

    def end(self) -> float:
        """С мира, когда смолкнет всё поставленное; ничего — 0."""
        return max(self._voices.values()) if self._voices else 0.0

    def wake(self, turns: list) -> None:
        """Новая жизнь (загрузка связки): лента — прожитая, голоса — заново."""
        self.__init__()
        self.turns = [dict(t) for t in turns]


def read_into_field(rt: "Runtime", text: str, source: str, max_sentences: "int | None" = None) -> dict:
    """ДВЕРЬ ТЕКСТА: текст → звук во времени мира: слово звучит субстрату целиком своим временем (`BeliefCore.sound`) вслед
    за ещё звучащим тем же голосом (`source`; разные голоса звучат разом), узнаётся законом тождества среды; прожитое ложится
    ключами мира, когда прозвучало (`Runtime.at`), мигами органов: точка, пустая строка, конец реплики — свёртка этажа
    (`BeliefCore.wrap`), каждый ключ — зерно уха; целое точки — эпизод (`Hippocampus.lay`); одно слово собеседника — имя вещи
    под взглядом (совместное внимание: взгляд держит вещь, когда слово приходит). Времени дверь не двигает — его живёт мир
    (`Runtime.live`, `Runtime.hear_out`).
    Коды — до замка (рот говорит секундами); волна слова — код уха в фазах среды (`BeliefCore.project`). → {sentences,
    end — с мира, episodes — целые предложений, когда прозвучат}."""
    bc0 = rt.substrate.belief_core
    paras, left = [], max_sentences
    for para in re.split(r"\n\s*\n", text or ""):
        sentences = rt.ear.read(para)                             # слова без кода ухо не отдаёт
        if left is not None:
            sentences, left = sentences[:left], max(0, left - len(sentences))
        said = [[(w, bc0.project(rt.ear.code(w)), rt.ear.sound_time(w)) for w in words] for _s, words in sentences]
        said = [phs for phs in said if phs]
        if said:
            paras.append(said)
    n_words = sum(len(phs) for said in paras for phs in said)
    laid = {"sentences": sum(len(said) for said in paras), "episodes": []}
    one = paras[0][0][0][:2] if source == "user_message" and n_words == 1 else None   # (слово, волна)
    with rt._core:
        from memory.field import GRAIN_S
        bc = rt.substrate.belief_core
        # голос идёт вслед за ещё звучащим собой; звук приходит к уху не раньше следующего зерна
        t = max(rt.speaks_until(source), float(rt._clock) + GRAIN_S)
        if one is not None:
            # совместное внимание: взгляд держит вещь, когда приходит её слово, — одно слово собеседника называет её
            rt.thing.name_attended(one[0], one[1], rt.place.where(), rt.gaze.fixation)
        for said in paras:
            for phs in said:
                for w, ph, T in phs:
                    k = bc.hear(ph, w)                              # узнано — та же сборка, нет — новая дорожка
                    bc.sound(k, ph, t, t + T)
                    t += T
                rt.at(t, lambda: _sentence_heard(rt, source, laid))
                t += GRAIN_S                                        # точка — зерно уха: звучит свёрнутое, цепь закрыта
            rt.at(t, lambda: rt.substrate.belief_core.wrap(2))      # абзац
            t += GRAIN_S
        rt.at(t, lambda: rt.substrate.belief_core.wrap(3))          # реплика
        t += GRAIN_S
        rt.talk.sounds(source, t)
        laid["end"] = t
    return laid


def _sentence_heard(rt: "Runtime", source: str, laid: dict) -> None:
    """Точка: свёртка предложения (`BeliefCore.wrap`) → его целое — эпизод голоса `source`."""
    whole = rt.substrate.belief_core.wrap(1)
    if whole is not None:
        laid["episodes"].append(rt.substrate.hippocampus.lay(whole, source))




def field_theme(bc, k: int = 64) -> list:
    """Тема среды `bc`, до `k` меток рта (форма — именем лексемы): держимые целые прочным вперёд (когерентная масса суммы),
    держимые слова (где бродит мысль — среда активна, Игорь 10-08); хаб (кластеризация со-удержания ниже средней) — служебное
    слово: топология, не стоп-лист."""

    def said(key):
        lex = bc.lexeme_of(key)
        return bc.label(lex if lex is not None else key)

    words = [key for key in bc.held_keys() if str(key).startswith(("слово:", "имя:"))]
    chunks = [key for key in bc.held_keys() if str(key).startswith("chunk:")]
    if len(words) + len(chunks) < 2:
        return []
    cl = {key: bc.clustering(key) for key in words}                # по всей звезде, не по окну
    for ck in chunks:
        for m in bc.concrete_members(ck):
            if m not in cl:
                cl[m] = bc.clustering(m)
    bar = float(np.mean(list(cl.values()))) if cl else 1.0
    out: list = []

    def put(m):
        w = said(m)
        if w and w not in out:
            out.append(w)

    for ck in sorted(chunks, key=lambda c: -bc.mass_of(c)):
        for m in bc.concrete_members(ck):
            if cl[m] >= bar:
                put(m)
    for key in words:
        if cl[key] >= bar:
            put(key)
    return out[:k]


def recall_cue(episodes, bc) -> "np.ndarray | None":
    """Адрес припоминания — суперпозиция волн целых реплики (`episodes` — их ключи в среде `bc`): часть восстанавливает целое
    (Marr 1971); звук прошёл ухо один раз — второго слушания текста нет. Целых нет — None."""
    waves = [np.exp(1j * bc.phases(k)) for k in episodes if k in bc]
    return np.sum(waves, axis=0) if waves else None


def execute(rt: "Runtime", text: str) -> tuple[str, int, list[str]]:
    """Круг разговора: вход в поле → реплика прозвучала → припоминание волной → ответ рта (что дом держит — `Runtime.held`)
    → обе реплики в ленте. → (ответ, индекс ответа, строки резонанса). Круг кончается и тогда, когда рот или язык
    бросили: внутренний голос не остаётся немым."""
    rt.talk.addressed = str(text)                   # отвечает этот круг — голос боя молчит
    try:
        heard = read_into_field(rt, text, source="user_message")
        rt.hear_out(heard["end"])                   # отвечают на прозвучавшее
        laid = heard["episodes"]                    # прожитое этим входом себя не припоминает
        lines: list[str] = []
        with rt._core:
            query = recall_cue(laid, rt.substrate.belief_core)
            if query is not None:
                from speech.language import wave_resonance_lines
                lines = wave_resonance_lines(query, rt.substrate, exclude=laid)
        rt.talk.record("user", text)
        response = rt.llm_gateway.chat(text, rt.held(), wave_lines=lines)
        r_idx = rt.talk.record("baddle", response)
    finally:
        with rt._core:
            rt.talk.addressed = None
    return (response, r_idx, lines)
