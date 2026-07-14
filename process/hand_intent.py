"""Recognise a HAND intent from a message the way the substrate recognises anything else — by RESONANCE,
not a hardcoded regex intercept (Igor 2026-07-14: «перехват инструкций …это ведь не биологично»).

A message resonates with learned EXEMPLARS of each intent (write / draw / redraw) and with plain-CHAT
exemplars that pull the other way. The nearest, if it clearly beats chat, is the intent — so «изобрази
собаку» or «можешь начертить круг» fire the same as «нарисуй X», though no keyword matches: semantic
resonance generalises where a regex can't. And it LEARNS: a confirmed phrasing is added to that intent's
exemplars, so recognition grows from experience. The regex (`_parse_hand_command`) stays as a BOOTSTRAP —
the seed of what «нарисуй» means, and the fallback when the language faculty (embeddings) is offline.

The object (WHAT to write/draw) is still extracted mechanically — you have to know what to draw — but the
INTENT is recognised, not pattern-matched."""
from __future__ import annotations

import re
from typing import Any, Optional, Tuple

import numpy as np

# Seed exemplars — the bootstrap «meaning» of each intent (grows with experience). CHAT pulls the other
# way so an ordinary message doesn't fire a hand action.
_SEEDS = {
    "write": ["напиши привет", "напечатай слово дом", "запиши это слово", "выведи буквами моё имя"],
    "draw": ["нарисуй кота", "изобрази круг", "начерти треугольник", "нарисуй мне домик"],
    "redraw": ["перерисуй что видишь", "повтори рисунок с картинки", "срисуй эту фигуру"],
    "chat": ["как дела", "расскажи про море", "что ты думаешь о свободе", "почему небо голубое",
             "давай поговорим", "кто ты"],
}
_VERB_STEMS = {
    "write": ["напиш", "напечата", "запиш", "вывед"],
    "draw": ["нарису", "начерт", "изобраз", "рису"],
    "redraw": ["перерису", "срису", "повтори рисун", "срисов"],
}
_MARGIN = 0.04      # the winning intent must beat chat by this much
_FLOOR = 0.34       # …and clear this absolute resonance (else it's not clearly a command)


def _embed(rt: Any, text: str):
    v = np.asarray(rt.text_encoder.encode(text), dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def _exemplars(rt: Any):
    """The intent exemplar embeddings, built ONCE (a single batched encode — not 18 round-trips) and cached
    on the runtime; grows as intents are used."""
    cache = getattr(rt, "_hand_intent_ex", None)
    if cache is not None:
        return cache
    cache = {}
    try:
        flat = [(intent, p) for intent, phrases in _SEEDS.items() for p in phrases]
        vecs = np.asarray(rt.text_encoder.encode_batch([p for _, p in flat]), dtype=float)
        for (intent, _p), v in zip(flat, vecs):
            n = float(np.linalg.norm(v))
            if n > 1e-9:
                cache.setdefault(intent, []).append(v / n)
    except Exception:
        cache = {}
    rt._hand_intent_ex = cache
    return cache


def _clean_arg(arg: str) -> str:
    arg = re.sub(r"^((мне|нам|пожалуйста|-ка|слово|букву|цифру|это|вот\s+это)\s+)+", "", arg.strip(), flags=re.IGNORECASE).strip()
    return arg.strip(" \"'«».,!?:;—-").strip()


def _extract_object(text: str, verb: str) -> str:
    """The thing to write/draw — the content after the verb cue (any of its forms, anywhere in the phrase),
    else the leftover content words. Empty for a redraw (it redraws what's seen)."""
    if verb == "redraw":
        return ""
    low = text.lower()
    for stem in _VERB_STEMS.get(verb, []):
        i = low.find(stem)
        if i >= 0:
            tail = text[i + len(stem):]
            tail = re.sub(r"^[\wа-яё]*", "", tail, count=1, flags=re.IGNORECASE)   # drop the verb's ending
            arg = _clean_arg(tail)
            if arg:
                return arg
    return _clean_arg(re.sub(r"\b(можешь|ты|бы|не|пожалуйста)\b", "", text, flags=re.IGNORECASE))


def recognise_hand_intent(rt: Any, text: str) -> Optional[Tuple[str, str]]:
    """(«write»|«draw»|«redraw», object) if the message resonates as a hand command, else None. Semantic
    resonance with learned exemplars; falls back to the regex bootstrap when embeddings are unavailable."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        ex = _exemplars(rt)
        m = _embed(rt, text)
        if not ex or m is None:
            raise RuntimeError("no embeddings")
        scores = {intent: max(float(np.dot(m, e)) for e in vecs) for intent, vecs in ex.items()}
        chat = scores.get("chat", 0.0)
        body = {k: v for k, v in scores.items() if k != "chat"}
        if not body:
            raise RuntimeError("no body exemplars")
        verb = max(body, key=body.get)
        if body[verb] < _FLOOR or body[verb] < chat + _MARGIN:
            return None                                   # resonates more with plain chat → not a command
        arg = _extract_object(text, verb)
        if verb != "redraw" and not arg:
            return None
        return (verb, arg)
    except Exception:
        # bootstrap / offline — the seed regex still recognises the canonical imperative forms
        from process.chat import _parse_hand_command
        return _parse_hand_command(text)


def learn_hand_phrasing(rt: Any, text: str, verb: str) -> None:
    """A confirmed command grows that intent's exemplars — the substrate learns the phrasing from
    experience, so «начерти», «изобрази», … become known by having been used, not by a new regex."""
    try:
        ex = _exemplars(rt)
        v = _embed(rt, (text or "").strip())
        if v is not None and verb in ex and all(float(np.dot(v, e)) < 0.985 for e in ex[verb]):
            ex[verb].append(v)
            if len(ex[verb]) > 40:                        # bounded — keep the most recent
                ex[verb] = ex[verb][-40:]
    except Exception:
        pass
