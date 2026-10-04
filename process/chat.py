"""Разговор: текст входит как речь, ответ выходит через язык.

Слово — волна своего звука своим голосом (рот говорит, ухо слышит); в поле оно узнаётся резонансом — та же волна есть тот
же узел, новая прокладывает дорожку (`BeliefCore.hear`), текст остаётся меткой рта. Соседние слова связаны ребром `W_asym`,
предложение ложится в гиппокамп адресом-суперпозицией слов. Сюрприз входа — причинная ошибка ядра, новизна — доля
незнакомых уху слов. Ответ даёт язык (`llm_gateway`), заземлённый строками резонанса гиппокампа; свой ответ в поле
не сажается — язык озвучивает, а не учит.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


def is_text_polluted(text: str) -> bool:
    """Служебный мусор не память: «(0.83) …», «[вспомнил] …», «…тишина…» — ни хранить, ни вспоминать."""
    if not text:
        return True
    s = text.strip()
    if not s:
        return True
    if re.match(r'^\(\d+(\.\d+)?\)', s):
        return True
    if re.match(r'^\[[^\]\n]{1,40}\](?!\()', s):
        return True
    if s.lower().lstrip("…. ").startswith("тишина"):
        return True
    return False


def text_code(rt: "Runtime", text: str):
    """Адрес текста в поле — суперпозиция кодов его слов. Ухо учит незнакомые у рта; ядро не трогается."""
    sentences = rt.ear.hearing.words(text)
    z = np.zeros(rt.substrate.belief_core.n, dtype=complex)
    n = 0
    for _s, words in sentences:
        for w in words:
            ph = rt.thing._word_phases(w)
            if ph is not None:
                z += np.exp(1j * ph)
                n += 1
    return (np.angle(z) % (2 * np.pi)) if n else None


def read_into_field(rt: "Runtime", text: str, source: str, charge: float = 0.0,
                    max_sentences: "int | None" = None) -> dict:
    """Текст входит как речь, по предложениям: слова — узлами в окно веры, соседние — долговременным ребром `W_asym`,
    последнее — в `_last_heard` (рот продолжает его), предложение — в гиппокамп. Причинная ошибка меряется до посадки
    ребра (сюрприз), доля незнакомых слов — новизна; обе идут в аппрайзал. `charge` — значимость момента по слову
    зовущего. Вход толкает поле, но времени не двигает: миги поля идут по часам мира (`Runtime.live`).
    Коды слов считаются до замка ядра (незнакомое слово рот произносит секундами); посадка — под замком (`_lay_speech`).
    Одно слово собеседника, сказанное, пока глаз держит живую вещь, — её имя (совместное внимание,
    `ThingFloor.name_attended`); фраза — обычная речь и никого не называет.
    → {sentences, words, new_words, surprise, novelty}."""
    sentences, n_new = rt.ear.hearing.read(text)
    if max_sentences is not None:
        sentences = sentences[:max_sentences]
    said = [(sentence, [(w, ph) for w in words for ph in [rt.thing._word_phases(w)] if ph is not None])
            for sentence, words in sentences]
    heard = [w for _s, phs in said for w, _p in phs]
    with rt._core:
        bc = rt.substrate.belief_core
        # волна входит в поле слов резонансом: та же волна — тот же узел, новая прокладывает дорожку; текст — метка рта
        said = [(sentence, [(bc.hear(ph, w), ph) for w, ph in phs]) for sentence, phs in said]
        laid = _lay_speech(rt, said, n_new, source, charge)
        if source == "user_message" and len(heard) == 1:
            rt.thing.name_attended(heard[0])              # та же сессия записи: слово в поле и имя вещи — один вход
        return laid


def _lay_speech(rt: "Runtime", said: list, n_new: int, source: str, charge: float) -> dict:
    """Посадка прочитанного в поле веры и гиппокамп — одна сессия записи; вызывающий держит `rt._core`."""
    ear, bc = rt.ear.hearing, rt.substrate.belief_core
    n_words, surprises, last = 0, [], None
    for sentence, phs in said:
        if not phs:
            continue
        n_words += len(phs)
        sent_s = []
        for (_a, pa), (_b, pb) in zip(phs, phs[1:]):
            if bc.n_nodes >= 2:
                sent_s.append(bc.surprise(pa, pb))              # что ждало после слова — против того, что пришло
        surprises.extend(sent_s)
        s_mean = float(np.mean(sent_s)) if sent_s else 0.0
        # резкое окно — всё предложение (окно по счёту резало бы его надвое); прежние стареют и сворачиваются в чанк.
        # Через реплики слова не сцепляются: чанк первого предложения съел бы разговор (`planning/rejected.md`).
        bc.accrete_window(phs, fray=1.0 + s_mean, capacity=len(phs), charge=charge)
        for (a, pa), (b, pb) in zip(phs, phs[1:]):
            if a != b:
                bc.plant_edge(pa, pb, durable=(a, b))
        if len(phs) > 1:                                          # со-удержание: звезда предложения, единица на слово
            wa = 1.0 / (len(phs) - 1)
            for i, (a, pa) in enumerate(phs):
                for b, pb in phs[i + 1:]:
                    if a != b:
                        bc.plant_assoc(pa, pb, weight=wa, durable=(a, b))
        bc.close_sentence(phs)                                    # точка: предложение — чанк, «что за чем» от прошлого
        code, _amp = bc.superpose([k for k, _ in phs])
        ev_int = rt._evoked_affect(code)                          # как сильно это отозвалось в прожитом
        if ev_int > 0.0:
            from core.appraisal import arouse
            arouse(rt.loop.state.chem, ev_int)
        rt.substrate.phase_memory.add(
            code, ts=float(rt.loop.ts),
            context={"text": sentence[:300], "source": source, "kind": "sentence", **rt._felt_context()})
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
            "surprise": surprise, "novelty": novelty}


def field_theme(rt: "Runtime", k: int = 64) -> list:
    """Тема — о чём разговор, до `k` слов: держимые чанки глубоким вперёд (повтор углубляет), затем цепь предложений
    от свежего к давнему (под шапкой `k` живёт недавнее), затем держимые слова и имена. Хабы пропускаются: слово с
    кластеризацией со-удержания ниже средней стоит в каждом предложении и темы не несёт — служебное слово
    узнаётся топологией, без списка стоп-слов. Наружу — метки рта: форма, ставшая членом имени, звучит именем."""
    bc = rt.substrate.belief_core

    def said(key):
        lex = bc.lexeme_of(key)
        return bc.label(lex if lex is not None else key)

    chain = bc.chunk_chain()
    words = [key for key in bc.held_keys() if str(key).startswith(("слово:", "имя:"))]
    chunks = [key for key in bc.held_keys() if str(key).startswith("chunk:")]
    if len(words) + len(chunks) + len(chain) < 2:
        return []
    cl = {key: bc.clustering(key) for key in words}                # хаб — по всей звезде слова, не по окну
    for ck in chunks + chain:
        for m in bc._chunk_concrete_keys(ck):
            if m not in cl:
                cl[m] = bc.clustering(m)
    bar = float(np.mean(list(cl.values()))) if cl else 1.0
    out: list = []

    def put(m):
        w = said(m)
        if w and w not in out:
            out.append(w)

    for ck in sorted(chunks, key=lambda c: -float(bc._durable_chunks.get(c, [None, 0.0])[1])):
        for m in bc._chunk_concrete_keys(ck):
            if cl.get(m, 1.0) >= bar:
                put(m)
    for ck in reversed(chain):                                      # от свежего к давнему, слова предложения в их порядке
        for m in bc.chunk_members(ck):
            if cl.get(m, 1.0) >= bar:
                put(m)
    for key in words:
        if cl[key] >= bar:
            put(key)
    return out[:k]


def execute(rt: "Runtime", text: str, session_id: str | None = None,
            prev_session_indices: list[int] | None = None,
            history_override: list[dict] | None = None) -> tuple[str, int, list[str]]:
    """Круг разговора: вход читается в поле, припоминание волной — один проход (строки идут и рту, и наружу), ответ
    рта — голос боя мысли, открытого входом; реплики ложатся в ленту (`_chat_turns`).
    → (ответ, id узла ответа, строки резонанса)."""
    from process.chat_session import record_session_turn, session_history
    mem = rt.substrate.phase_memory
    n0 = len(mem)
    read_into_field(rt, text, source="user_message")
    laid = mem._snapshots[n0:]                       # что положил сам этот вход — себя он не припоминает
    query = text_code(rt, text)
    sess_history = (history_override if history_override is not None
                    else session_history(rt, session_id, prev_session_indices))
    lines: list[str] = []
    if query is not None:
        from process.llm_gateway import _wave_resonance_lines
        with rt._core:                               # гиппокамп пишут и другие потоки: миг мысли, узнавание, ухо
            lines = _wave_resonance_lines(query, rt, rt.substrate, top_k=3, exclude=laid)
    u_idx, r_idx, response = rt.llm_gateway.chat_and_record(
        text, rt.substrate, runtime=rt, history=sess_history, query_code=query, wave_lines=lines)
    record_session_turn(rt, session_id, u_idx, r_idx)
    with rt._core:
        rt._bout["voiced"] = True                    # ответ и есть голос этого боя мысли — второго не будет
    return (response, r_idx, lines)
