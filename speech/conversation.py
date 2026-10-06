"""Разговор: текст входит речью — слово волной своего звука узнаётся резонансом (`BeliefCore.hear`), соседние — ребро
`W_asym`, предложение — эпизод гиппокампа. Сюрприз — причинная ошибка ядра, новизна — доля незнакомых. Ответ — язык.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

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


def read_into_field(rt: "Runtime", text: str, source: str, charge: float = 0.0,
                    max_sentences: "int | None" = None) -> dict:
    """Текст по предложениям → поле (`_lay_speech`); времени не двигает — миги идут по часам мира. Коды — до замка
    (рот говорит секундами). `charge` — значимость по слову зовущего. Одно слово собеседника — имя вещи под взглядом
    (совместное внимание). → {sentences, words, new_words, surprise, novelty, episodes}."""
    sentences, n_new = rt.ear.hearing.read(text)
    if max_sentences is not None:
        sentences = sentences[:max_sentences]
    said = [[(w, ph) for w in words for ph in [rt.ear.wave(w)] if ph is not None] for _s, words in sentences]
    heard = [w for phs in said for w, _p in phs]
    with rt._core:
        laid = _lay_speech(rt, said, n_new, source, charge)
        if source == "user_message" and len(heard) == 1:
            rt.thing.name_attended(heard[0])              # одна сессия записи с посадкой
        return laid


def _lay_speech(rt: "Runtime", said: list, n_new: int, source: str, charge: float) -> dict:
    """Узлы, рёбра, окно, эпизод, последнее слово в `_last_heard`; сюрприз — до посадки ребра. Под `rt._core`."""
    ear, bc = rt.ear.hearing, rt.substrate.belief_core
    n_words, surprises, last, episodes = 0, [], None, []
    for phs in said:
        if not phs:
            continue
        phs = [(bc.hear(ph, w), ph) for w, ph in phs]  # та же волна — тот же узел, новая — дорожка; текст — у рта
        n_words += len(phs)
        sent_s = []
        for (_a, pa), (_b, pb) in zip(phs, phs[1:]):
            if bc.n_nodes >= 2:
                sent_s.append(bc.surprise(pa, pb))
        surprises.extend(sent_s)
        s_mean = float(np.mean(sent_s)) if sent_s else 0.0
        # окно — всё предложение; через реплики не сцеплять (`planning/rejected.md`)
        bc.accrete_window(phs, fray=1.0 + s_mean, capacity=len(phs), charge=charge)
        for (a, pa), (b, pb) in zip(phs, phs[1:]):
            if a != b:
                bc.plant_edge(pa, pb, durable=(a, b))
        if len(phs) > 1:                                          # звезда со-удержания, единица на слово
            wa = 1.0 / (len(phs) - 1)
            for i, (a, pa) in enumerate(phs):
                for b, pb in phs[i + 1:]:
                    if a != b:
                        bc.plant_assoc(pa, pb, weight=wa, durable=(a, b))
        bc.close_sentence(phs)
        code, _amp = bc.superpose([k for k, _ in phs])
        ev_int = evoked_affect(rt, code)
        if ev_int > 0.0:
            from chem.appraisal import arouse
            arouse(rt.loop.state.chem, ev_int)
        episodes.append(rt.substrate.hippocampus.lay("sentence", [k for k, _ in phs], ts=float(rt.loop.ts),
                                                     felt=float(rt.loop.state.valence), source=source, code=code))
        last = (phs[-1][0], phs[-1][1])
    if last is not None:
        rt._last_heard = last
        rt._theme = field_theme(rt)
    surprise = float(np.mean(surprises)) if surprises else 0.0
    novelty = (n_new / n_words) if n_words else 0.0
    if n_words:
        appraisal = rt._appraise_and_apply(surprise, novelty, ear.novelty_optimum())
        rt._last_input_surprise = {"surprise": round(surprise, 3), "novelty": round(novelty, 3),
                                   "words": int(n_words), "new_words": int(n_new), **appraisal,
                                   "ts": float(rt.loop.ts)}
    return {"sentences": len(said), "words": n_words, "new_words": n_new,
            "surprise": surprise, "novelty": novelty, "episodes": episodes}


def field_theme(rt: "Runtime", k: int = 64) -> list:
    """Тема, до `k` меток рта (форма — именем лексемы): держимые чанки глубоким вперёд, цепь от свежего, держимые
    слова; хаб (кластеризация со-удержания ниже средней) — служебное слово: топология, не стоп-лист."""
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

    for ck in sorted(chunks, key=lambda c: -bc.depth_of(c)):
        for m in bc.concrete_members(ck):
            if cl.get(m, 1.0) >= bar:
                put(m)
    for ck in reversed(chain):
        for m in bc.chunk_members(ck):
            if cl.get(m, 1.0) >= bar:
                put(m)
    for key in words:
        if cl[key] >= bar:
            put(key)
    return out[:k]


def execute(rt: "Runtime", text: str, session_id: str | None = None,
            prev_session_indices: list[int] | None = None) -> tuple[str, int, list[str]]:
    """Вход в поле → припоминание волной → ответ рта (голос этого боя). → (ответ, id ответа, строки резонанса)."""
    rt._addressed = (str(text), "chat")             # отвечает этот круг — голос боя молчит
    laid = read_into_field(rt, text, source="user_message")["episodes"]   # прожитое этим входом себя не припоминает
    query = text_code(rt, text)
    sess_history = session_history(rt, session_id, prev_session_indices)
    lines: list[str] = []
    if query is not None:
        from speech.language import _wave_resonance_lines
        with rt._core:
            lines = _wave_resonance_lines(query, rt, rt.substrate, top_k=3, exclude=laid)
    u_idx, r_idx, response = rt.llm_gateway.chat_and_record(
        text, rt.substrate, runtime=rt, history=sess_history, query_code=query, wave_lines=lines)
    record_session_turn(rt, session_id, u_idx, r_idx)
    with rt._core:
        rt._bout["voiced"] = True
        rt._addressed = None
    return (response, r_idx, lines)
