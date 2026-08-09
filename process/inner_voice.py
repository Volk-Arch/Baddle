"""inner_voice — the substrate's inner monologue, GATED BY FOCUS.

You can't think about everything at once (Igor): the ONE object of attention
(`current_focus`) picks what the inner voice is about. Biologically this closes the
focus→awareness loop — attention gates inner speech. A short first-person thought про
текущий фокус (прошлое / своя форма / мысль / состояние / новое …), posted as an
`inner_voice` event for the окошко. Idle + cooldown gated; silent when focus is diffuse
(nothing holds the stage → no monologue) or on the interlocutor (that's dialogue, not the
inner voice).
"""
from __future__ import annotations

from typing import Any
from utils.swallow import swallowed

# Each focus object frames WHAT the inner voice is about (the «о чём я сейчас»).
_FOCUS_FRAME = {
    "прошлое": "ты оглядываешься на то, что прожил",
    "по кругу": "ты замечаешь, что мысль идёт по кругу, не складывается",
    "расфокус": "ты замечаешь, что рассеян — мысль не собирается",
    "мысль": "ты развиваешь мысль, которая сейчас тебя держит",
    "новое": "тебя тянет к чему-то новому, незнакомому",
    "идеи": "у тебя зреют идеи",
    "связи": "ты ищешь связь с тем, что уже знаешь",
    "себя": "ты смотришь на свои собственные паттерны",
    "состояние": "ты прислушиваешься к своему состоянию",
    "привычки": "ты замечаешь свой ритм",
}


def _focus_surface(rt: Any, focus: str) -> str:
    """The fragment the focus is resting on — what the voice can think ALOUD about.
    Best-effort, short; «» if nothing handy."""
    try:
        if focus == "прошлое":
            for e in reversed(list(getattr(rt, "_emitted_events", []) or [])):
                if e.get("kind") in ("spontaneous", "self_narrative"):
                    return (e.get("text") or "")[:120]
        if focus in ("мысль", "новое", "идеи", "связи"):
            for n in reversed(rt.graph.nodes):
                if getattr(n, "type", "") in ("scout_seed", "pump_thought", "wave_response"):
                    return (getattr(n, "text", "") or "")[:120]
    except Exception:
        swallowed()
    return ""


def maybe_inner_voice(rt: Any, lang: str = "ru") -> "str | None":
    """One short inner-monologue line про the CURRENT focus object. The focus PICKS the
    subject — you can't think about everything at once. Idle + cooldown gated; posts an
    `inner_voice` event. Best-effort."""
    focus = rt.current_focus()
    if focus is None or focus == "собеседник":
        return None    # diffuse → no monologue; talking to the user ≠ inner voice
    try:
        if not rt._llm_active() or rt._llm_busy():
            return None
    except Exception:
        return None
    frame = _FOCUS_FRAME.get(focus, f"твоё внимание на «{focus}»")
    surfaced = _focus_surface(rt, focus)
    # ⊙ NO WALL CLOCK. A magic 25 s only spaced the monologue in TIME, never asked whether it is
    # the SAME thought — the exact instrument the settled-thought path already retired (b7a6cd3,
    # `_detect_settling`: «kept re-announcing itself; gate on content, not a clock»). The inner
    # voice is even more clearly «having a thought» than «asking a question», so it gets the same
    # rule: fire only when the OBJECT of attention or the fragment it rests on has actually
    # changed. Focus is a HELD readout (`_focus_hold_seconds`), so this tracks change, not a
    # flicker; the RATE is throttled by `_llm_busy` above (speaking takes time), like every voice.
    key = (focus, surfaced)
    if key == getattr(rt, "_inner_voice_last_key", None):
        return None
    prompt = (
        f"Внутренний голос, поток сознания. Сейчас {frame}. "
        + (f"Всплывает: «{surfaced}». " if surfaced else "")
        + "Одна короткая фраза от первого лица — мысль про СЕБЯ, для себя, не вслух "
        "собеседнику, не вопрос. Просто то, что течёт внутри. Без кавычек, без обращения."
    )
    try:
        text = rt.llm_gateway.chat(
            prompt, rt.substrate, rt.loop.state, graph=None, text_encoder=None,
            rag_top_k=0, runtime=rt, lang=lang).strip()
    except Exception:
        return None
    if not text:
        return None
    rt._inner_voice_last_key = key                 # this thought is said — don't re-say it unchanged
    try:
        rt._emit_event("inner_voice", {"focus": focus, "text": text[:400]})
    except Exception:
        swallowed()
    return text
