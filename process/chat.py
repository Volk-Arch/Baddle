"""Разговор — текст входит как речь, ответ выходит через язык.

Слово = узел общего ядра, код — его звук в собственном голосе (рот учит ухо, `LearnedHearing.read`);
«что за чем» = ребро `W_asym` между соседними словами, хеббовское; точка или долгая пауза = разрыв цепи.
Предложение ложится в гиппокамп своим адресом — суперпозицией его слов — с прожитым моментом.
Сюрприз входа есть причинная ошибка ядра (`surprise`: что ждало после слова против того, что пришло),
новизна — доля слов, которых ухо не знало своим голосом. Ответ даёт язык (`llm_gateway`), заземлённый
тем, что отозвалось в гиппокампе (строки резонанса, один проход на круг); свой ответ субстрат слышит (ухо
учит его слова), но в поле не сажает — язык озвучивает, а не учит (Игорь 07-23).
⊗ 09-12: эмбеддер на входе, граф как орган, ожидания-EMA входа сняты.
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


def _key(word: str) -> str:
    return f"слово:{word}"


def word_of(key) -> str:
    """Читаемое имя узла: «слово:кот» → «кот», прочие ключи — как есть."""
    k = str(key)
    return k.split(":", 1)[1] if k.startswith("слово:") else k


def text_code(rt: "Runtime", text: str):
    """Адрес текста в поле — суперпозиция кодов его слов. Ухо учит незнакомые у рта; ядро не трогается."""
    sentences = rt.hearing.words(text)
    z = np.zeros(rt.substrate.belief_core.n, dtype=complex)
    n = 0
    for _s, words in sentences:
        for w in words:
            ph = rt._word_phases(w)
            if ph is not None:
                z += np.exp(1j * ph)
                n += 1
    return (np.angle(z) % (2 * np.pi)) if n else None


def read_into_field(rt: "Runtime", text: str, source: str, charge: float = 0.0,
                    max_sentences: "int | None" = None) -> dict:
    """Текст входит как речь. По предложениям: слова — в окно веры (узлы), соседние — ребром `W_asym`
    (долговременным, хеббовским), последнее слово остаётся «последним услышанным» (`_last_heard` — рот
    продолжает его по `W_asym`), предложение — в гиппокамп адресом суперпозиции слов. Причинная ошибка меряется ДО посадки ребра — это и есть сюрприз входа; доля
    незнакомых слов — новизна; обе идут в аппрайзал (NE/ACh/DA). `charge` — значимость момента по слову
    зовущего (событие мира). Возвращает {sentences, words, new_words, surprise, novelty}.
    ⊙ Вход толкает поле и ВРЕМЕНИ НЕ ДВИГАЕТ (09-15): миги поля идут по часам его мира (`Runtime.live`). ⊗ Прежде чтение
      тикало мысль на каждом предложении — вторые часы рядом с часами дома; книга в 200 предложений была 200 тактами.
    ⊙ Коды слов — звук своим голосом (рот учит ухо) — считаются ДО замка ядра: незнакомое слово рот произносит
      секундами, и миг мысли всё это время не ждёт; сама посадка — одна сессия записи под замком (`_lay_speech`)."""
    sentences, n_new = rt.hearing.read(text)
    if max_sentences is not None:
        sentences = sentences[:max_sentences]
    said = [(sentence, [(w, ph) for w in words for ph in [rt._word_phases(w)] if ph is not None])
            for sentence, words in sentences]
    with rt._core:
        return _lay_speech(rt, said, n_new, source, charge)


def _lay_speech(rt: "Runtime", said: list, n_new: int, source: str, charge: float) -> dict:
    """Посадка прочитанного в поле веры и гиппокамп — одна сессия записи ядра (`read_into_field`)."""
    ear, bc = rt.hearing, rt.substrate.belief_core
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
        # ⊗ 09-13 вечер (37): со-удержание ЧЕРЕЗ реплики — слова, ещё держимые с прошлых предложений, ассоциируются с
        #   новыми весом удержания — построено и снято: соседние предложения сцеплялись все подряд, чанк первого
        #   съедал разговор (тождество по Жаккару проходит, когда старый чанк крупнее свежего предложения), тема
        #   стала первой репликой. Тему из трёх разных предложений об одном узнал бы повтор СЛОВА — которого без
        #   словоформ (39) и «он/она» нет; соседство во времени его не заменяет (`planning/rejected.md`).
        # резкое окно — само предложение (все его слова, не семь по счёту: счёт резал предложение надвое и мешал
        # его хвост с началом следующего); состарившееся — прежние предложения, они и сворачиваются в чанк (37)
        bc.accrete_window([(_key(w), p) for w, p in phs], fray=1.0 + s_mean, capacity=len(phs), charge=charge)
        for (a, pa), (b, pb) in zip(phs, phs[1:]):
            if a != b:
                bc.plant_edge(pa, pb, durable=(_key(a), _key(b)))
        if len(phs) > 1:                                          # со-удержание: звезда предложения, единица на слово
            wa = 1.0 / (len(phs) - 1)
            for i, (a, pa) in enumerate(phs):
                for b, pb in phs[i + 1:]:
                    if a != b:
                        bc.plant_assoc(pa, pb, weight=wa, durable=(_key(a), _key(b)))
        bc.close_sentence([(_key(w), p) for w, p in phs])       # точка: предложение — чанк, «что за чем» от прошлого (41)
        code, _amp = bc.superpose([_key(w) for w, _ in phs])
        ev_val, ev_int = rt._evoked_affect(code)                  # чем это отозвалось в прожитом
        if ev_int > 0.0:
            rt.loop._pending_felt_valence = float(ev_val)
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
        appraisal = rt._appraise_and_apply(surprise, novelty, ear.novelty_optimum(), source="речь")
        rt._last_input_surprise = {"surprise": round(surprise, 3), "novelty": round(novelty, 3),
                                   "words": int(n_words), "new_words": int(n_new), **appraisal,
                                   "ts": float(rt.loop.ts)}
    return {"sentences": len(said), "words": n_words, "new_words": n_new,
            "surprise": surprise, "novelty": novelty}


def field_theme(rt: "Runtime", k: int = 64) -> list:
    """ТЕМА — о чём разговор и что за чем было сказано. Сперва держимые чанки глубоким вперёд (повтор углубляет —
    абстракция, 37), затем цепь предложений (41: от последнего чанка назад по «что за чем» среди чанков — от свежего
    к давнему, чтобы под конечной шапкой жило недавнее; слова предложения в его порядке), затем держимые слова. Сжать двадцать
    предложений в четыре темы полю нечем без повтора (тема из одиночных упоминаний не собирается, мерено 09-13) —
    цепь и есть ответ «о чём мы говорили»: что за чем было сказано. Хаб — слово, чьи соседи по со-удержанию не знают
    друг друга (кластеризация всей его звезды ниже средней): стоит в каждом предложении и темы не несёт — служебное
    слово, выданное своей топологией (гейт старого `star`, 06-23), без списка стоп-слов."""
    bc = rt.substrate.belief_core
    chain = bc.chunk_chain()
    words = [key for key in bc.held_keys() if str(key).startswith("слово:")]
    chunks = [key for key in bc.held_keys() if str(key).startswith("chunk:")]
    if len(words) + len(chunks) + len(chain) < 2:
        return []
    cl = {key: bc.clustering(key) for key in words}                # хаб — по всей звезде слова, не по окну
    for ck in chunks + chain:
        for m in bc._chunk_concrete_keys(ck):
            cl.setdefault(m, bc.clustering(m))
    bar = float(np.mean(list(cl.values()))) if cl else 1.0
    out: list = []
    for ck in sorted(chunks, key=lambda c: -float(bc._durable_chunks.get(c, [None, 0.0])[1])):
        for m in bc._chunk_concrete_keys(ck):
            if cl.get(m, 1.0) >= bar and word_of(m) not in out:
                out.append(word_of(m))
    for ck in reversed(chain):                                      # от свежего к давнему, слова предложения в их порядке
        for m in bc.chunk_members(ck):
            if cl.get(m, 1.0) >= bar and word_of(m) not in out:
                out.append(word_of(m))
    for key in words:
        if cl[key] >= bar and word_of(key) not in out:
            out.append(word_of(key))
    return out[:k]


def execute(rt: "Runtime", text: str, session_id: str | None = None,
            prev_session_indices: list[int] | None = None,
            history_override: list[dict] | None = None) -> tuple[str, dict, int, list[str]]:
    """Круг разговора: вход читается в поле словами (узлы ⊕ рёбра ⊕ гиппокамп, сюрприз → химия); своё
    припоминание волной — ОДИН проход, его строки идут и рту, и наружу; рот со своим состоянием и памятью;
    реплики ложатся в ленту (`_chat_turns`). Ответ и есть голос боя мысли, который вход открыл.
    Возвращает (ответ, снимок состояния, id узла ответа, строки резонанса).
    ⊗ 09-16: «ошибка предсказания прошлого ответа» (близость кода входа к коду своего ответа) и вето памяти
      «не я сейчас» (узнавание себя по самоподписи) сняты — первое не было предсказанием, у второго не было судьи."""
    from process.chat_session import record_session_turn, session_history
    read_into_field(rt, text, source="user_message")
    query = text_code(rt, text)
    sess_history = (history_override if history_override is not None
                    else session_history(rt, session_id, prev_session_indices))
    lines: list[str] = []
    if query is not None:
        from process.llm_gateway import _wave_resonance_lines
        with rt._core:                               # гиппокамп пишут миг мысли, узнавание и ухо из своих потоков (09-15)
            lines = _wave_resonance_lines(query, rt, rt.substrate, top_k=3)
    u_idx, r_idx, response = rt.llm_gateway.chat_and_record(
        text, rt.substrate, rt.loop.state, runtime=rt, history=sess_history, query_code=query, wave_lines=lines)
    record_session_turn(rt, session_id, u_idx, r_idx)
    with rt._core:
        rt._bout["voiced"] = True                    # ответ и есть голос этого боя мысли — второго не будет
    return (response, rt.state_snapshot(), r_idx, lines)
