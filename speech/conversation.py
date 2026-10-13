"""Разговор: текст входит речью — слово звучит субстрату целиком своим временем звука (`BeliefCore.sound`), узнаётся
резонансом своей волны (`BeliefCore.hear`); закон слуха — у уха (`hearing.ear.Listening`): соседние — ребро «что за
чем», предложение на точке и реплика на своём конце — свёртка; предложение — эпизод гиппокампа. Сюрприз — причинная ошибка
ядра, новизна — доля незнакомых. Ответ — язык, когда реплика прозвучала. Лента реплик, сессии и голоса во времени —
орган разговора (`Talk`); дверь текста (`read_into_field`) только ставит миги органов ключами мира.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import re

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from house.runtime import Runtime


class Talk:
    """Разговор одного дома: лента реплик, сессии собеседников, голоса во времени мира (до когда звучит поставленное
    каждым), последнее прозвучавшее слово, реплика, на которую отвечает круг (голос боя молчит)."""

    def __init__(self):
        self.turns: list[dict] = []
        self._sessions: dict[str, list[int]] = {}
        self._voices: dict = {}          # голос → с мира, когда смолкнет поставленное им
        self.last_heard = None           # (узел, фазы) последнего прозвучавшего слова
        self.addressed = None            # реплика, на которую отвечает круг разговора

    def record(self, role: str, text: str, via: str = "") -> int:
        """Реплика в ленту → её индекс."""
        import time as _t
        self.turns.append({"role": str(role), "text": str(text)[:4000], "ts": float(_t.time()), "via": str(via)})
        return len(self.turns) - 1

    def history(self, session_id: "str | None", prev: "list[int] | None", max_turns: int = 20) -> list[dict]:
        """Прежние реплики сессии → сообщения рта; сессия, которой дом не помнит, — продолжается индексами `prev`."""
        if not session_id:
            return []
        if session_id not in self._sessions:
            self._sessions[session_id] = []
        sess = self._sessions[session_id]
        if not sess and prev:
            sess.extend(int(i) for i in prev)
        out: list[dict] = []
        for i in sess[-max_turns:]:
            if 0 <= int(i) < len(self.turns):
                t = self.turns[int(i)]
                out.append({"role": "user" if t["role"] == "user" else "assistant", "content": t["text"]})
        return out

    def remember(self, session_id: "str | None", *idxs: int) -> None:
        """Реплики в свою сессию."""
        if session_id:
            if session_id not in self._sessions:
                self._sessions[session_id] = []
            self._sessions[session_id].extend(int(i) for i in idxs)

    def session(self, session_id: str) -> list[int]:
        return list(self._sessions[session_id]) if session_id in self._sessions else []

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
        """Новая жизнь (загрузка связки): лента — прожитая, голоса, сессии, последнее услышанное — заново."""
        self.__init__()
        self.turns = [dict(t) for t in turns]


def evoked_affect(hippocampus, text_phases) -> float:
    """∈ [0, 1]: |felt| резонирующих предложений, взвешенный избытком над средним (латеральное торможение)."""
    eps, s = hippocampus.resonance("sentence", text_phases)
    if not eps:
        return 0.0
    excess = np.maximum(0.0, s - float(s.mean()))
    tot = float(excess.sum())
    if tot <= 0:
        return 0.0
    return max(0.0, min(1.0, float((excess * np.abs([e.felt for e in eps])).sum() / tot)))


def read_into_field(rt: "Runtime", text: str, source: str, max_sentences: "int | None" = None) -> dict:
    """ДВЕРЬ ТЕКСТА: текст → звук во времени мира: слово звучит субстрату целиком своим временем (`BeliefCore.sound`) вслед
    за ещё звучащим тем же голосом (`source`; разные голоса звучат разом), узнаётся резонансом своей волны; прожитое ложится
    ключами мира, когда прозвучало (`Runtime.at`), мигами органов: конец слова, точка, пустая строка, конец реплики —
    слушание уха (`Listening`); на точке — отклик чувства (`MainLoop.evoke`) и эпизод (`Hippocampus.lay`); на конце
    реплики — аппрайзал и одно слово собеседника — имя вещи под взглядом (совместное внимание). Времени дверь не двигает —
    его живёт мир (`Runtime.live`, `Runtime.hear_out`). Коды — до замка (рот говорит секундами).
    → {sentences, words, new_words, end — с мира, surprise, novelty, episodes}; три последних — когда прозвучит."""
    from hearing.ear import Listening
    paras, n_new, left = [], 0, max_sentences
    for para in re.split(r"\n\s*\n", text or ""):
        sentences, k = rt.ear.read(para)
        n_new += k
        if left is not None:
            sentences, left = sentences[:left], max(0, left - len(sentences))
        said = [[(w, ph, rt.ear.sound_time(w)) for w in words for ph in [rt.ear.wave(w)] if ph is not None]
                for _s, words in sentences]
        said = [phs for phs in said if phs]
        if said:
            paras.append(said)
    n_words = sum(len(phs) for said in paras for phs in said)
    laid = {"sentences": sum(len(said) for said in paras), "words": n_words, "new_words": n_new,
            "surprise": 0.0, "novelty": 0.0, "episodes": []}
    with rt._core:
        bc = rt.substrate.belief_core
        t = rt.speaks_until(source)                               # голос идёт вслед за ещё звучащим собой
        heard = Listening()
        for said in paras:
            for phs in said:
                keyed = []
                for w, ph, T in phs:
                    k = bc.hear(ph, w)                              # та же волна — тот же узел, новая — дорожка
                    bc.sound(k, ph, t, t + T, own=(source == "settled_thought"))
                    t += T
                    keyed.append((k, ph))
                    rt.at(t, lambda k=k, ph=ph: heard.word(rt.substrate.belief_core, k, ph))
                rt.at(t, lambda keyed=keyed: _sentence_heard(rt, heard, keyed, source, laid))
            rt.at(t, lambda: heard.paragraph(rt.substrate.belief_core))
        one = paras[0][0][0][:2] if source == "user_message" and n_words == 1 else None   # (слово, волна)
        rt.at(t, lambda: _turn_heard(rt, heard, laid, one))
        rt.talk.sounds(source, t)
        laid["end"] = t
    return laid


def _sentence_heard(rt: "Runtime", heard, keyed: list, source: str, laid: dict) -> None:
    """Точка: слушание уха (звезда со-удержания, свёртка) → отклик чувства на то, с чем предложение резонирует в памяти, →
    эпизод; последнее прозвучавшее слово — разговору."""
    code = heard.sentence(rt.substrate.belief_core, keyed)
    rt.loop.evoke(evoked_affect(rt.substrate.hippocampus, code))
    laid["episodes"].append(rt.substrate.hippocampus.lay("sentence", [k for k, _p in keyed], ts=float(rt.loop.ts),
                                                         felt=float(rt.loop.state.valence), source=source, code=code))
    rt.talk.last_heard = keyed[-1]


def _turn_heard(rt: "Runtime", heard, laid: dict, one) -> None:
    """Конец реплики: слушание уха (свёртка реплики, неожиданность) → аппрайзал (сюрприз — средняя причинная ошибка, новизна —
    доля незнакомых); одно слово собеседника (`one` — (слово, волна)) — имя вещи под взглядом."""
    laid["surprise"] = heard.turn(rt.substrate.belief_core)
    laid["novelty"] = (laid["new_words"] / laid["words"]) if laid["words"] else 0.0
    if laid["words"]:
        rt.appraise(laid["surprise"], laid["novelty"], rt.ear.novelty_optimum())
    if one is not None:
        rt.thing.name_attended(one[0], one[1], rt.place.here(), rt.gaze.fixation)


def field_theme(bc, k: int = 64) -> list:
    """Тема среды `bc`, до `k` меток рта (форма — именем лексемы): цепь сказанного от свежего (о чём говорит мир), держимые
    чанки глубоким вперёд, держимые слова (где бродит мысль — среда активна, Игорь 10-08); хаб (кластеризация со-удержания
    ниже средней) — служебное слово: топология, не стоп-лист."""

    def said(key):
        lex = bc.lexeme_of(key)
        return bc.label(lex if lex is not None else key)

    chain = bc.chunk_chain()
    words = [key for key in bc.held_keys() if str(key).startswith(("слово:", "имя:"))]
    chunks = [key for key in bc.held_keys() if str(key).startswith("chunk:")]
    if len(words) + len(chunks) + len(chain) < 2:
        return []
    cl = {key: bc.clustering(key) for key in words}                # по всей звезде, не по окну
    for ck in chunks + chain:
        for m in bc.concrete_members(ck):
            if m not in cl:
                cl[m] = bc.clustering(m)
    bar = float(np.mean(list(cl.values()))) if cl else 1.0
    out: list = []

    def put(m):
        w = said(m)
        if w and w not in out:
            out.append(w)

    for ck in reversed(chain):
        for m in bc.chunk_members(ck):
            if cl.get(m, 1.0) >= bar:
                put(m)
    for ck in sorted(chunks, key=lambda c: -bc.depth_of(c)):
        for m in bc.concrete_members(ck):
            if cl.get(m, 1.0) >= bar:
                put(m)
    for key in words:
        if cl[key] >= bar:
            put(key)
    return out[:k]


def execute(rt: "Runtime", text: str, session_id: str | None = None,
            prev_session_indices: list[int] | None = None) -> tuple[str, int, list[str]]:
    """Круг разговора: вход в поле → реплика прозвучала → припоминание волной → ответ рта (что дом держит — `Runtime.held`)
    → обе реплики в ленте. → (ответ, индекс ответа, строки резонанса)."""
    rt.talk.addressed = str(text)                   # отвечает этот круг — голос боя молчит
    heard = read_into_field(rt, text, source="user_message")
    rt.hear_out(heard["end"])                       # отвечают на прозвучавшее
    laid = heard["episodes"]                        # прожитое этим входом себя не припоминает
    query = rt.ear.text_code(text)
    history = rt.talk.history(session_id, prev_session_indices)
    lines: list[str] = []
    if query is not None:
        from speech.language import wave_resonance_lines
        with rt._core:
            lines = wave_resonance_lines(query, rt.substrate, top_k=3, exclude=laid)
    u_idx = rt.talk.record("user", text)
    response = rt.llm_gateway.chat(text, rt.held(), history=history, wave_lines=lines)
    r_idx = rt.talk.record("baddle", response)
    rt.talk.remember(session_id, u_idx, r_idx)
    with rt._core:
        rt.thought.answered()
        rt.talk.addressed = None
    return (response, r_idx, lines)
