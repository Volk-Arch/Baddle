"""Разговор: текст входит речью — слово звучит субстрату целиком своим временем звука (`BeliefCore.sound`), узнаётся
резонансом своей волны (`BeliefCore.hear`); соседние — ребро «что за чем», предложение на точке и реплика на своём конце —
свёртка (`BeliefCore.wrap`), предложение — эпизод гиппокампа. Сюрприз — причинная ошибка ядра, новизна — доля
незнакомых. Ответ — язык, когда реплика прозвучала.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import re

import numpy as np

from house.swallow import swallowed

if TYPE_CHECKING:  # pragma: no cover
    from house.runtime import Runtime


def evoked_affect(rt, text_phases) -> float:
    """∈ [0, 1]: |felt| резонирующих предложений, взвешенный избытком над средним (латеральное торможение)."""
    eps, s = rt.substrate.hippocampus.resonance("sentence", text_phases)
    if not eps:
        return 0.0
    excess = np.maximum(0.0, s - float(s.mean()))
    tot = float(excess.sum())
    if tot <= 0:
        return 0.0
    return max(0.0, min(1.0, float((excess * np.abs([e.felt for e in eps])).sum() / tot)))


def build_chat_history(rt: "Runtime", idxs: list[int], max_turns: int = 20) -> list[dict]:
    """Индексы реплик → сообщения рта."""
    out: list[dict] = []
    for i in idxs[-max_turns:]:
        if not (0 <= int(i) < len(rt._chat_turns)):
            continue
        t = rt._chat_turns[int(i)]
        out.append({"role": "user" if t.get("role") == "user" else "assistant", "content": str(t.get("text", ""))})
    return out


def session_history(rt: "Runtime", session_id: str | None, prev_session_indices: list[int] | None) -> list[dict]:
    if not session_id:
        return []
    sess = rt._active_sessions.setdefault(session_id, [])
    if not sess and prev_session_indices:
        try:
            sess.extend(int(i) for i in prev_session_indices)
        except (TypeError, ValueError):
            swallowed()
    return build_chat_history(rt, sess)


def record_session_turn(rt: "Runtime", session_id: str | None, user_idx: int | None, response_idx: int | None) -> None:
    if not session_id:
        return
    sess = rt._active_sessions.setdefault(session_id, [])
    for i in (user_idx, response_idx):
        if i is not None and int(i) >= 0:
            sess.append(int(i))


def text_code(rt: "Runtime", text: str):
    """Адрес текста — суперпозиция волн его слов; ядро не трогается."""
    sentences = rt.ear.hearing.words(text)
    z = np.zeros(rt.substrate.belief_core.n, dtype=complex)
    n = 0
    for _s, words in sentences:
        for w in words:
            ph = rt.ear.wave(w)
            if ph is not None:
                z += np.exp(1j * ph)
                n += 1
    return (np.angle(z) % (2 * np.pi)) if n else None


def read_into_field(rt: "Runtime", text: str, source: str, max_sentences: "int | None" = None) -> dict:
    """Текст → звук во времени мира: слово звучит субстрату целиком своим временем (`BeliefCore.sound`) вслед за ещё
    звучащим тем же голосом (`source`; разные голоса звучат разом), узнаётся резонансом своей волны; прожитое ложится
    ключами мира, когда прозвучало (`Runtime.at`): конец слова — ребро от прежнего (Хебб во времени), точка — свёртка
    предложения, со-удержание, эпизод, отклик чувства, пустая строка — свёртка абзаца, конец реплики — свёртка её частей и
    аппрайзал; одно слово собеседника — имя вещи под взглядом в миг, когда прозвучало (совместное внимание). Времени дверь
    не двигает — его живёт мир (`Runtime.live`, `Runtime.hear_out`). Коды — до замка (рот говорит секундами).
    → {sentences, words, new_words, end — с мира, surprise, novelty, episodes}; три последних — когда прозвучит."""
    paras, n_new, left = [], 0, max_sentences
    for para in re.split(r"\n\s*\n", text or ""):
        sentences, k = rt.ear.hearing.read(para)
        n_new += k
        if left is not None:
            sentences, left = sentences[:left], max(0, left - len(sentences))
        said = [[(w, ph, rt.ear.hearing.sound_time(w)) for w in words for ph in [rt.ear.wave(w)] if ph is not None]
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
        heard = {"prev": None, "surprises": [], "chunks": [], "parts": []}
        for said in paras:
            for phs in said:
                keyed = []
                for w, ph, T in phs:
                    k = bc.hear(ph, w)                              # та же волна — тот же узел, новая — дорожка
                    bc.sound(k, ph, t, t + T, own=(source == "settled_thought"))
                    t += T
                    keyed.append((k, ph))
                    rt.at(t, lambda k=k, ph=ph: _word_heard(rt, heard, k, ph))
                rt.at(t, lambda keyed=keyed: _sentence_heard(rt, heard, keyed, source, laid))
            rt.at(t, lambda: _paragraph_heard(rt, heard))
        one = paras[0][0][0][:2] if source == "user_message" and n_words == 1 else None   # (слово, волна)
        rt.at(t, lambda: _turn_heard(rt, heard, laid, one))
        rt._speech[source] = t
        laid["end"] = t
    return laid


def _word_heard(rt: "Runtime", heard: dict, k: str, ph) -> None:
    """Конец слова: причинная ошибка ядра против прежнего слова, потом ребро прежнее → это (Хебб во времени)."""
    bc = rt.substrate.belief_core
    prev = heard["prev"]
    if prev is not None:
        if bc.n_nodes >= 2:
            heard["surprises"].append(bc.surprise(prev[1], ph))
        if prev[0] != k:
            bc.plant_edge(prev[1], ph, durable=(prev[0], k))
    heard["prev"] = (k, ph)


def _sentence_heard(rt: "Runtime", heard: dict, keyed: list, source: str, laid: dict) -> None:
    """Точка: звезда со-удержания (единица на слово), свёртка предложения, отклик чувства, эпизод."""
    bc = rt.substrate.belief_core
    heard["prev"] = None
    if len(keyed) > 1:
        wa = 1.0 / (len(keyed) - 1)
        for i, (a, pa) in enumerate(keyed):
            for b, pb in keyed[i + 1:]:
                if a != b:
                    bc.plant_assoc(pa, pb, weight=wa, durable=(a, b))
    ck = bc.wrap(keyed)
    if ck is not None:
        heard["chunks"].append((ck, bc.phases(ck)))
    code, _amp = bc.superpose([k for k, _p in keyed])
    ev_int = evoked_affect(rt, code)
    if ev_int > 0.0:
        from chem.appraisal import arouse
        arouse(rt.loop.state.chem, ev_int)
    laid["episodes"].append(rt.substrate.hippocampus.lay("sentence", [k for k, _p in keyed], ts=float(rt.loop.ts),
                                                         felt=float(rt.loop.state.valence), source=source, code=code))
    rt._last_heard = keyed[-1]


def _paragraph_heard(rt: "Runtime", heard: dict) -> None:
    """Пустая строка (конец абзаца): его предложения — в одну свёртку; одно предложение — само себе часть."""
    chunks, heard["chunks"] = heard["chunks"], []
    pk = rt.substrate.belief_core.wrap(chunks) if len(chunks) > 1 else None
    part = (pk, rt.substrate.belief_core.phases(pk)) if pk is not None else (chunks[0] if chunks else None)
    if part is not None:
        heard["parts"].append(part)


def _turn_heard(rt: "Runtime", heard: dict, laid: dict, one: "str | None") -> None:
    """Конец реплики: свёртка её абзацев (одного — нет: он и есть реплика), аппрайзал (сюрприз — средняя причинная ошибка,
    новизна — доля незнакомых); одно слово собеседника — имя вещи под взглядом."""
    rt.substrate.belief_core.wrap(heard["parts"])
    s = heard["surprises"]
    laid["surprise"] = float(np.mean(s)) if s else 0.0
    laid["novelty"] = (laid["new_words"] / laid["words"]) if laid["words"] else 0.0
    if laid["words"]:
        rt.appraise(laid["surprise"], laid["novelty"], rt.ear.hearing.novelty_optimum())
    if one is not None:
        rt.thing.name_attended(one[0], one[1], rt.place.here(), rt.gaze.hold["well"], rt.gaze.hold["view"])


def field_theme(rt: "Runtime", k: int = 64) -> list:
    """Тема, до `k` меток рта (форма — именем лексемы): цепь сказанного от свежего (о чём говорит мир), держимые чанки
    глубоким вперёд, держимые слова (где бродит мысль — среда активна, Игорь 10-08); хаб (кластеризация со-удержания ниже
    средней) — служебное слово: топология, не стоп-лист."""
    bc = rt.substrate.belief_core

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
    """Вход в поле → реплика прозвучала → припоминание волной → ответ рта. → (ответ, id ответа, строки резонанса)."""
    rt._addressed = str(text)                       # отвечает этот круг — голос боя молчит
    heard = read_into_field(rt, text, source="user_message")
    rt.hear_out(heard["end"])                       # отвечают на прозвучавшее
    laid = heard["episodes"]                        # прожитое этим входом себя не припоминает
    query = text_code(rt, text)
    sess_history = session_history(rt, session_id, prev_session_indices)
    lines: list[str] = []
    if query is not None:
        from speech.language import _wave_resonance_lines
        with rt._core:
            lines = _wave_resonance_lines(query, rt.substrate, top_k=3, exclude=laid)
    u_idx, r_idx, response = rt.llm_gateway.chat_and_record(
        text, rt.substrate, runtime=rt, history=sess_history, query_code=query, wave_lines=lines)
    record_session_turn(rt, session_id, u_idx, r_idx)
    with rt._core:
        rt._bout["voiced"] = True
        rt._addressed = None
    return (response, r_idx, lines)
