"""Разговор — текст входит как речь, ответ выходит через язык.

Слово = узел общего ядра, код — его звук в собственном голосе (рот учит ухо, `LearnedHearing.read`);
«что за чем» = ребро `W_asym` между соседними словами, хеббовское; точка или долгая пауза = разрыв цепи.
Предложение ложится в гиппокамп своим адресом — суперпозицией его слов — с прожитым моментом.
Сюрприз входа есть причинная ошибка ядра (`surprise`: что ждало после слова против того, что пришло),
новизна — доля слов, которых ухо не знало своим голосом. Ответ даёт язык (`llm_gateway`), заземлённый
тем, что отозвалось в гиппокампе (`wave_walk`, строки резонанса); свой ответ субстрат слышит (ухо
учит его слова), но в поле не сажает — язык озвучивает, а не учит (Игорь 07-23).
⊗ 09-12: эмбеддер на входе, граф как орган, ожидания-EMA входа сняты.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from utils.swallow import swallowed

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
    sentences, _n = rt.hearing.read(text)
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
                    max_sentences: "int | None" = None, tick: bool = True) -> dict:
    """Текст входит как речь. По предложениям: слова — в окно веры (узлы), соседние — ребром `W_asym`
    (долговременным, хеббовским), последнее слово звучит в кору, предложение — в гиппокамп адресом
    суперпозиции слов. Причинная ошибка меряется ДО посадки ребра — это и есть сюрприз входа; доля
    незнакомых слов — новизна; обе идут в аппрайзал (NE/ACh/DA). `charge` — значимость момента по слову
    зовущего (событие мира). Возвращает {sentences, words, new_words, surprise, novelty}."""
    ear, bc = rt.hearing, rt.substrate.belief_core
    sentences, n_new = ear.read(text)
    if max_sentences is not None:
        sentences = sentences[:max_sentences]
    n_words, surprises, last = 0, [], None
    for sentence, words in sentences:
        phs = [(w, ph) for w in words for ph in [rt._word_phases(w)] if ph is not None]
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
        #   словоформ (39) и «он/она» нет; соседство во времени его не заменяет (`rejected.md`).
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
        code, _amp = bc.superpose([_key(w) for w, _ in phs])
        snd = ear.sound(phs[-1][0])
        if snd is not None:
            rt._set_cortical_input_slot(*rt.CORTICAL_PHONEMIC_SLOTS, phases=snd)
        ev_val, ev_int = rt._evoked_affect(code)                  # чем это отозвалось в прожитом
        if ev_int > 0.0:
            rt.loop._pending_felt_valence = float(ev_val)
            from core.appraisal import arousal_offsets
            ne, ach = arousal_offsets(ev_int)
            st = rt.loop.state
            st.chem[2] = float(np.clip(st.chem[2] + ne, 0.05, 1.45))
            st.chem[3] = float(np.clip(st.chem[3] + ach, 0.05, 1.45))
        if tick:
            rt.tick(1)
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
        rt._relay_attend("phonemic", surprise)                    # реле: привычная речь адаптируется, сюрприз держит
        rt._last_input_surprise = {"surprise": round(surprise, 3), "novelty": round(novelty, 3),
                                   "words": int(n_words), "new_words": int(n_new), **appraisal,
                                   "ts": float(rt.loop.ts)}
        rt._emit_event("input_surprise", dict(rt._last_input_surprise))
        rt._emit_prediction_error("речь", surprise, text[:120], ne=appraisal.get("arousal"))
    return {"sentences": len(sentences), "words": n_words, "new_words": n_new,
            "surprise": surprise, "novelty": novelty}


def field_theme(rt: "Runtime", k: int = 6) -> list:
    """ТЕМА — держимые абстракции (чанки предложений, повторённые впереди) и слова без хабов: слово, чьи соседи по
    со-удержанию не знают друг друга (кластеризация всей его звезды ниже средней), стоит в каждом предложении и темы
    не несёт — служебное слово, выданное своей топологией (гейт старого `star`, 06-23), без списка стоп-слов.
    ⊗ Остаток против привычной компании (`stands_out`) читал новизну, а не тему (мерено 09-12)."""
    bc = rt.substrate.belief_core
    words = [key for key in bc.held_keys() if str(key).startswith("слово:")]
    chunks = [key for key in bc.held_keys() if str(key).startswith("chunk:")]
    if len(words) + len(chunks) < 2:
        return []
    cl = {key: bc.clustering(key) for key in words}                # хаб — по всей звезде слова, не по окну
    for ck in chunks:
        for m in bc._chunk_concrete_keys(ck):
            cl.setdefault(m, bc.clustering(m))
    bar = float(np.mean(list(cl.values()))) if cl else 1.0
    out: list = []
    # абстракции первыми, глубокие (повторённые) впереди: тема — то, что складывалось не раз
    for ck in sorted(chunks, key=lambda c: -float(bc._durable_chunks.get(c, [None, 0.0])[1])):
        for m in bc._chunk_concrete_keys(ck):
            if cl.get(m, 1.0) >= bar and word_of(m) not in out:
                out.append(word_of(m))
    for key in words:
        if cl[key] >= bar and word_of(key) not in out:
            out.append(word_of(key))
    return out[:k]


def wave_walk(rt: "Runtime", query_code, n_steps: int = 3, min_similarity: float = 0.20) -> list[dict]:
    """Припоминание ПОЛЕМ — память как среда, сквозь которую волна релаксирует (07-04; проба 2/2 против
    1/2 у жадного хода, и цепь несёт происхождение). Запрос сеет поле времени прихода над окном top-M
    текстовых снимков; цена ребра — контраст РАНГА (по собственному распределению сходств окна); цепь =
    первые n_steps по приходу, каждый с `via` — через что вспомнилось. Снимки цепи — на суд следующего
    входа (LTP/LTD диалога)."""
    from core.phase_memory import circular_similarity

    if query_code is None:
        return []
    cursor_phases = np.asarray(query_code, dtype=float) % (2 * np.pi)
    memory = rt.substrate.phase_memory
    if len(memory) < 1:
        return []
    chain: list[dict] = []
    chain_snap_refs: list = []
    now = float(rt.loop.ts)
    cands: list = []
    for snap in memory._snapshots:
        ctx = snap.context or {}
        text = ctx.get("text")
        if not text:
            continue
        text_str = str(text).strip()
        if len(text_str) < 3 or is_text_polluted(text_str):
            continue
        if str(ctx.get("source", "")) == "voice":
            continue
        snap_phases = np.asarray(snap.phases, dtype=float)
        if snap_phases.shape[0] != cursor_phases.shape[0]:
            continue
        sim = float(circular_similarity(cursor_phases, snap_phases))
        if sim >= min_similarity:
            cands.append((sim, snap, snap_phases))
    if cands:
        cands.sort(key=lambda c: -c[0])
        window = cands[:48]
        m = len(window)
        S = np.zeros((m + 1, m + 1))
        for i in range(m):
            S[0, i + 1] = S[i + 1, 0] = window[i][0]
            for j in range(i + 1, m):
                S[i + 1, j + 1] = S[j + 1, i + 1] = float(circular_similarity(window[i][2], window[j][2]))
        pool = np.sort(S[np.triu_indices(m + 1, k=1)])
        import heapq as _hq
        INF = 1e18
        dist = [INF] * (m + 1)
        prev_node = [-1] * (m + 1)
        dist[0] = 0.0
        pq = [(0.0, 0)]
        while pq:
            d, u = _hq.heappop(pq)
            if d > dist[u] + 1e-12:
                continue
            for v in range(1, m + 1):
                if v == u:
                    continue
                nd = d + float(1.0 - np.searchsorted(pool, S[u, v], side="left") / len(pool)) + 1e-3
                if nd < dist[v] - 1e-12:
                    dist[v] = nd
                    prev_node[v] = u
                    _hq.heappush(pq, (nd, v))
        dup_thr = float(pool[-max(1, len(pool) // 100)])          # клоны сворачиваются: p99 своего окна
        chosen_ph: list = []
        for v in sorted(range(1, m + 1), key=lambda v: dist[v]):
            if len(chain) >= n_steps:
                break
            if dist[v] >= INF / 2:
                continue
            sim_v, snap, _ph = window[v - 1]
            if chosen_ph and any(float(circular_similarity(_ph, c)) >= dup_thr for c in chosen_ph):
                continue
            chosen_ph.append(_ph)
            ctx = snap.context or {}
            via = []
            cur = prev_node[v]
            while cur > 0:
                via.append(str((window[cur - 1][1].context or {}).get("text", ""))[:80])
                cur = prev_node[cur]
            chain.append({"text": str(ctx.get("text", "")).strip()[:200],
                          "phases": [float(p) for p in snap.phases],
                          "similarity": round(sim_v, 3),
                          "age_seconds": round(max(0.0, now - snap.ts), 2),
                          "source": str(ctx.get("source", "")),
                          "via": list(reversed(via))})
            chain_snap_refs.append(snap)
    rt._last_chain_snap_refs = chain_snap_refs
    return chain


def _self_estranged(rt: "Runtime") -> bool:
    """«Не я сейчас» — узнавание себя ниже своей же истории на 2σ → на память не опираться."""
    sr = float(rt.loop._last_self_recognition)
    hist = rt._self_recognition_hist
    hist.append(sr)
    if len(hist) > 100:
        hist.pop(0)
    if len(hist) < 30:
        return False
    sa = np.asarray(hist, dtype=float)
    return sr < float(sa.mean()) - 2.0 * float(sa.std())


def execute(rt: "Runtime", text: str, session_id: str | None = None,
            prev_session_indices: list[int] | None = None, history_override: list[dict] | None = None,
            focus_thread: bool = False) -> tuple[str, dict, int, list[str], list[dict]]:
    """Круг разговора: вход читается в поле словами (узлы ⊕ рёбра ⊕ гиппокамп, сюрприз → химия); ошибка
    предсказания прошлого ответа судится кодом входа; своё припоминание волной; рот со своим состоянием и
    памятью; реплики ложатся в ленту (`_chat_turns`)."""
    from process.chat_session import record_session_turn, session_history
    rt._mark_user_activity()
    read_into_field(rt, text, source="user_message")
    query = text_code(rt, text)
    rt._apply_dialog_feedback(rt._compute_dialog_rpe(query))
    sess_history = (history_override if history_override is not None
                    else session_history(rt, session_id, prev_session_indices))
    lines: list[str] = []
    items: list[dict] = []
    if query is not None:
        from process.llm_gateway import _wave_resonance_lines, wave_resonance_lines_with_phases
        try:
            lines = _wave_resonance_lines(query, rt, rt.substrate, top_k=3)
            items = wave_resonance_lines_with_phases(query, rt, rt.substrate, top_k=3)
        except Exception:
            lines, items = [], []
        try:
            wave_walk(rt, query, n_steps=3)
        except Exception:
            swallowed()
    rt._last_self_estranged = _self_estranged(rt)
    kw = dict(runtime=rt, lang="ru", history=sess_history, query_code=query)
    if focus_thread:
        kw["suppress_wave"] = True
    u_idx, r_idx, response = rt.llm_gateway.chat_and_record(text, rt.substrate, rt.loop.state, **kw)
    record_session_turn(rt, session_id, u_idx, r_idx)
    rt._track_response_for_dialog_rpe(response or "", rt._last_chain_snap_refs)
    return (response, rt.state_snapshot(), r_idx, lines, items)
