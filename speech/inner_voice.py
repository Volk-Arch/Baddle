"""Внутренний голос: осевший бой мысли (`Runtime._bout_tick`) → фраза языка → поле как своё. Один рот — один голос,
вне такта. Ответ собеседнику — голос того же боя: готовится, пока реплика звучит (Levinson 2016; Bögels, Magyari &
Levinson 2015); дверь речи одна — через ухо.
"""
from __future__ import annotations

from house.swallow import swallowed


def voice(rt, settled: dict) -> None:
    """Вне такта: назвать свежий чанк, произнести мысль; пока звучит первый — второго нет."""
    import threading
    t = rt._voice_thread
    if t is not None and t.is_alive():
        return

    def speak():
        try:
            _name_chunk(rt)
        except Exception:
            swallowed()
        _say(rt, settled)
    th = threading.Thread(target=speak, daemon=True)
    rt._voice_thread = th
    th.start()


def said(rt, keys) -> list:
    """До шести меток пути: чанк — именем (безымянный раскрывается), слово — именем своей лексемы, иначе меткой;
    места и вещи немы."""
    bc = rt.substrate.belief_core

    def leaves(key, depth: int = 0) -> list:
        if depth > 4 or not str(key).startswith("chunk:") or bc.chunk_name(key):
            return [key]
        return [m for k in bc.chunk_members(key) for m in leaves(k, depth + 1)]
    concepts, seen = [], set()
    for key in keys:
        for m in leaves(key):
            if not str(m).startswith(("слово:", "chunk:", "имя:")):
                continue
            lex = bc.lexeme_of(m) if str(m).startswith("слово:") else None
            w = (bc.label(lex if lex is not None else m) or "").strip()[:50]
            if w and w.lower() not in seen:
                seen.add(w.lower())
                concepts.append(w)
            if len(concepts) >= 6:
                return concepts
    return concepts


def _say(rt, settled: dict) -> None:
    """Путь боя → фраза → поле как своё; бой идёт дальше озвученным — эхо второго голоса не рождает. Без языка путь
    пишется как есть и в поле не входит: его слова там уже есть."""
    itog = settled["itog"]
    asked = rt._addressed
    if asked is not None and asked[1] == "chat":
        return                                         # отвечает круг разговора
    if asked is not None:
        _answer(rt, asked[0], itog)
        return
    if len(itog) < 2:
        return
    path = " → ".join(str(x)[:40] for x in itog[:6])
    text = ""
    if rt.llm_gateway.active():
        prompt = (f"У тебя прошла мысль, она шла так: {path}. "
                  "Скажи эту мысль ОДНОЙ живой фразой от первого лица — что именно связалось или пришло; "
                  "не объясняй, не перечисляй, без кавычек.")
        try:
            text = rt.llm_gateway.chat(prompt, rt.substrate, runtime=rt).strip()
        except Exception:
            swallowed()
    if not text:
        mid = rt._record_turn("baddle", path, via="settled_thought")
        rt._emit_event("thought", {"text": path, "itog": itog[:6], "node_id": int(mid)})
        return
    mid = rt._record_turn("baddle", text[:300], via="settled_thought")
    rt._emit_event("thought", {"text": text[:400], "itog": itog[:6], "node_id": int(mid)})
    try:
        from speech.conversation import read_into_field
        read_into_field(rt, text, source="settled_thought")   # «сам додумался»
        with rt._core:
            rt._bout.update(open=True, voiced=True, path=[], ticks=0,
                            cursor=(rt._last_heard[0] if rt._last_heard else None))
    except Exception:
        swallowed()


def _answer(rt, heard: str, itog: list) -> None:
    """Ответ на услышанное с лентой до него → реплика, событие, поле как своё; рта нет — реплика ждёт следующего боя."""
    if not rt.llm_gateway.active():
        return
    from speech.conversation import build_chat_history, read_into_field
    rt._addressed = None
    try:
        text = rt.llm_gateway.chat(heard, rt.substrate, runtime=rt,
                                   history=build_chat_history(rt, list(range(len(rt._chat_turns) - 1)))).strip()
    except Exception:
        swallowed()
        return
    if not text:
        return
    mid = rt._record_turn("baddle", text[:4000], via="voice_reply")
    rt._emit_event("thought", {"text": text[:400], "itog": itog[:6], "node_id": int(mid)})
    try:
        read_into_field(rt, text, source="settled_thought")
        with rt._core:
            rt._bout.update(voiced=True)
    except Exception:
        swallowed()


def _name_chunk(rt) -> None:
    """Слово языка безымянному чанку; волна принимает, если резонанс с членами выше бара (`name_gate`)."""
    bc = rt.substrate.belief_core
    with rt._core:
        cands = bc.unnamed_held_chunks()
        if not cands:
            return
        key = cands[0]
        members = said(rt, [key])
    if len(members) < 2 or not rt.llm_gateway.active():
        return
    prompt = (f"Набор понятий, которые сошлись в одну тему: {', '.join(members[:6])}. "
              "Назови эту тему ОДНИМ обобщающим словом (существительное). "
              "Только само слово — без кавычек, без пояснений.")
    try:
        raw = rt.llm_gateway.chat(prompt, rt.substrate, runtime=rt).strip()
    except Exception:
        return
    name = (raw.split()[0].strip(".,!?;:«»\"'()[]").lower() if raw else "")
    if not name or len(name) > 40:
        return
    nph = rt.ear.wave(name)                                # имя — звук своим голосом: рот учит ухо
    if nph is None:
        return
    with rt._core:
        named = bc.name_chunk(key, name, nph)
    if named:
        rt._emit_event("chunk_named", {"name": name, "members": members[:6], "chunk": str(key)})
