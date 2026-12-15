"""Разговор: текст входит речью — слово звучит субстрату целиком своим временем звука (`BeliefCore.sound`), узнаётся законом
тождества среды (`BeliefCore.hear`): код слова даёт один орган слуха (`hearing.ear.Ear`), в фазы его проецирует
принимающая среда; «что за чем» и со-удержание звучавшего (внутри целого, что складывается) растут в среде сами, силой
своего звука; ключи мира — точка, конец абзаца, конец реплики — свёртка одним законом этажа (`BeliefCore.wrap`); целое
предложения — эпизод гиппокампа (голос источника); тема — звезда держимого (`Runtime.theme`). Ответ —
язык, когда реплика прозвучала. Лента реплик и голоса во времени — орган разговора (`Talk`); дословной нити разговора рядом
с полем нет: сказанное живёт волнами и эпизодами, дословное забывается и при припоминании строится заново (Sachs 1967; Potter &
Lombardi 1990). Дверь текста (`read_into_field`) только ставит миги органов ключами мира.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import re

if TYPE_CHECKING:  # pragma: no cover
    from house.runtime import Runtime


#: голос рта дома — внутренний голос и ответ круга говорят им
MOUTH = "baddle"


class Talk:
    """Разговор одного дома: лента реплик (показ и событие наружу; рту не читается), голоса во времени мира (до когда
    звучит поставленное каждым) и РОТ — один моторный канал (Redgrave, Prescott & Gurney 1999): акт держит его от выбора до
    конца своего звука (`take` … `said`) — занят ли рот, один факт (`busy`)."""

    def __init__(self):
        self.turns: list[dict] = []
        self._voices: dict = {}          # голос → с мира, когда смолкнет поставленное им
        self._act = None                 # акт, что держит рот: готовит фразу, отвечает, спит

    def take(self, act) -> None:
        """Акт `act` берёт рот; прежний, что ещё готовился, снят — новый выбор канала перебивает старый."""
        self._act = act

    def said(self, act, end: float) -> bool:
        """Акт `act` кончился, его звук смолкнет в `end`, с мира; рот взял другой акт — сказанное отпадает (False)."""
        if self._act is not act:
            return False
        self._act = None
        self._voices[MOUTH] = float(end)
        return True

    def busy(self, now: float) -> bool:
        """Рот занят в час мира `now`: акт его держит или звук акта ещё звучит."""
        return self._act is not None or now < self.voice_end(MOUTH)

    def record(self, role: str, text: str, via: str = "") -> None:
        """Реплика в ленту."""
        import time as _t
        self.turns.append({"role": str(role), "text": str(text)[:4000], "ts": float(_t.time()), "via": str(via)})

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
        said = [[(w, bc0.project(rt.ear.code(w)), rt.ear.sound_time(w)) for w in words] for words in sentences]
        said = [phs for phs in said if phs]
        if said:
            paras.append(said)
    n_words = sum(len(phs) for said in paras for phs in said)
    laid = {"sentences": sum(len(said) for said in paras), "episodes": []}
    naming = source == "user_message" and n_words == 1         # одно слово собеседника — имя вещи под глазом
    with rt._core:
        from memory.field import GRAIN_S, WORD
        bc = rt.substrate.belief_core
        # голос идёт вслед за ещё звучащим собой; звук приходит к уху не раньше следующего зерна
        t = max(rt.talk.voice_end(source), float(rt._clock) + GRAIN_S)
        for said in paras:
            for phs in said:
                for w, ph, T in phs:
                    # узнано — та же сборка, нет — новая дорожка; совместное внимание: глаз ведёт вещь, когда приходит слово
                    k_word = bc.input(WORD, ph, t, t + T, label=w, naming=naming)
                    # Впекаем чистую волну слова в слухо-моторную кору (фонемный MC_ph + обратная кохлея M_aud, 0 строк слов!)
                    wav_w, ipa_w = rt.ear.pop_sensory(w)
                    if ipa_w or wav_w is not None:
                        rt.cortex.imprint(k_word, ph, ipa=ipa_w, wav=wav_w)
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
    """Точка: свёртка предложения (`BeliefCore.wrap`) → его целое — эпизод голоса `source`; предложение из одного слова
    целого не складывает (свёртка — семья самого слова): эпизода нет, слово — лишь адрес припоминания."""
    bc, hc = rt.substrate.belief_core, rt.substrate.hippocampus
    whole = bc.wrap(1)
    if whole is not None:
        if whole.startswith("chunk:"):
            # Если вопрос/фраза совпала по волне с УЖЕ знакомым эпизодом памяти — НЕ затираем его источник
            # и запоминаем как «узнанный факт» (`matched`), чтобы `recalled()` не прятала этот факт от ответа!
            if whole in hc:
                laid.setdefault("matched", []).append(whole)
                laid["episodes"].append(whole)
            else:
                bc.tag_context(whole, source)
                laid["episodes"].append(hc.lay(whole, source))
        else:
            laid["episodes"].append(whole)


def execute(rt: "Runtime", text: str) -> tuple[str, list[str]]:
    """Круг разговора: вход в поле → реплика прозвучала → припоминание волной (`speech.language.recalled`; прожитое этим
    входом себя не припоминает) → ответ рта (что дом держит — `Runtime.held`) → обе реплики в ленте. Круг держит рот от
    выбора до конца звука ответа (`Talk.take` … `said`, `mouth.act_s`) — голос боя молчит, готовившийся снят; рот
    отпускается и тогда, когда язык бросил: внутренний голос не остаётся немым. → (ответ, строки резонанса)."""
    from speech.language import recalled
    from speech.mouth import act_s
    act = object()
    with rt._core:
        rt.talk.take(act)
    T = 0.0
    try:
        heard = read_into_field(rt, text, source="user_message")
        rt.hear_out(heard["end"])                   # отвечают на прозвучавшее
        with rt._core:
            # Эпизоды, которые прямо сейчас УЗНАЛИСЬ в памяти (`matched`), НЕ исключаем из `recalled()` —
            # именно в них и лежит точный ответ на вопрос собеседника!
            matched = set(heard.get("matched", ()))
            lines = recalled(rt.substrate, heard["episodes"], keep_known=matched)
            surfaced_keys = []
            if rt.speech_mode in ("phonemes", "wave"):
                bc = rt.substrate.belief_core
                now = bc.now()
                import numpy as _np
                ws = [_np.exp(1j * now.phases(k)) for k in heard["episodes"] if now.key(k) is not None]
                besides = [k for k in heard["episodes"] if k not in matched]
                surfaced_keys = [wh for wh, _v in (bc.surfaced(_np.sum(ws, axis=0), 1, besides) if ws else [])][:2]
        rt.talk.record("user", text)
        if rt.speech_mode == "phonemes":
            # Режим 2: без LLM и без текста — фонемный 10D кристалл MC_ph разворачивает всплывший эпизод напрямую в речь
            target = surfaced_keys or None
            ipa, sr, wav = rt.speak_wave_phonemes(target=target)
            response = f"/{ipa}/" if ipa else "(в кристалле MC_ph нет фонем для этого ответа)"
            rt.talk.record("baddle", response, via="phonemes")
            T = (wav.size / float(sr)) if wav.size else 0.0
        elif rt.speech_mode == "wave":
            # Режим 3: без LLM, без текста и без фонем — прямая обратная кохлея M_aud от живой волны H(t)
            sr, wav = rt.hear_wave_thought(n_iter=20)
            preview = "; ".join(ln.strip().lstrip("•").strip() for ln in lines[:2])
            response = f"〰 сырая волна H(t) ({len(wav)/sr:.2f} с)" + (f" · {preview}" if preview else "")
            rt.talk.record("baddle", response, via="wave")
            T = (wav.size / float(sr)) if wav.size else 0.7
        else:
            response = rt.llm_gateway.chat(text, rt.held(), wave_lines=lines)
            rt.talk.record("baddle", response)
            T = act_s(response)
    finally:
        with rt._core:
            rt.talk.said(act, rt._clock + T)
    return response, lines
