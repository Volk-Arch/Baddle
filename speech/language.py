"""LLM gateway — calls an OpenAI-compatible /v1/chat/completions endpoint (LM Studio by default).

The system prompt is built from what the substrate itself holds: what resonated in the hippocampus
(`_wave_resonance_lines`), what the field holds and expects (words, chunks, `W_asym`), body and place; the mouth gathers
its reply only from that and says honestly when there is nothing. Sampling is the static config.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np

from memory.hippocampus import (
    _FELT_RECENT_WINDOW_TS, adaptive_resonance_threshold,
)
from house.substrate import Substrate
from speech.conversation import is_text_polluted
from house.swallow import swallowed


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think(text: str) -> str:
    """Remove stray `<think>…</think>` blocks a thinking model (Qwen3/R1) may emit
    despite the `/no_think` directive — they must never leak into the chat reply."""
    return _THINK_RE.sub("", text or "").strip()


@dataclass
class LLMConfig:
    api_url: str = "http://localhost:1234"
    api_key: str = ""
    model: str = ""
    temperature: float = 0.7
    # Generation ceiling, not the context window (the prompt is never truncated on our side) and not a target:
    # a high cap only keeps replies from being cut mid-answer. A reasoning model spends it on reasoning_content
    # too, so a low cap empties `content`. Overridden by data/v2/runtime_config.json / Settings.
    max_tokens: int = 8192
    timeout_seconds: float = 60.0
    # Qwen3 `/no_think` directive — suppresses the reasoning phase; other models ignore the token.
    # `reasoning_effort=none` is not used: on some models (gemma) it moves the chain-of-thought into `content`.
    no_think: bool = True


def _resonant_snaps(query_code, substrate: Substrate, exclude=()) -> "list[tuple[float, object]]":
    """Text-resonance retrieval behind `_wave_resonance_lines`: text-bound phase_memory snaps whose phase dim
    matches `query_code` (audio and observer snaps would eat the top-K), scored by the store's one read
    (`PhaseMemory.resonance`), kept to
    substrate-relative outliers (`adaptive_resonance_threshold`), sorted desc. Returns [(sim, snap)]. `exclude` — the
    snaps the very input being answered laid: a message is not a memory of itself.
    """
    memory = substrate.phase_memory
    if len(memory) < 3:
        return []

    if query_code is None:
        return []
    text_phases = np.asarray(query_code, dtype=float) % (2 * np.pi)

    skip = {id(s) for s in exclude}

    def _mine(snap) -> bool:
        """Снимок со словами, не свой собственный вход и не мусор разметки — форму сверяет само вместилище."""
        text = (snap.context or {}).get("text")
        return bool(text) and not is_text_polluted(text) and id(snap) not in skip
    snaps, sims = memory.resonance(text_phases, keep=_mine)
    if not len(snaps):
        return []
    bar = adaptive_resonance_threshold(sims)
    scored = [(float(sim), snap) for sim, snap in zip(sims, snaps) if sim >= bar]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def _provenance_tag(ctx: dict) -> str:
    """How a phase_memory snap is known — read, told by the interlocutor, or own unspoken thought; empty string
    otherwise: a surfaced snap is never attribution-less (an untagged one gets quoted back as the user's words, or
    an inner thought as «мы это обсуждали»). Read sources:
    «book» (`ingest_book`'s default), «etalon:…», «tracts:…», «self:…»."""
    src = str(ctx.get("source", ""))
    return ("я про это читал, но сам не переживал" if src.startswith(("book", "etalon:", "tracts:", "self:"))
            else "мне это говорил собеседник" if src == "user_message"
            else "я сам до этого додумался, вслух этого не было" if src == "settled_thought"
            else "")


def _wave_resonance_lines(query_code, runtime: Any, substrate: Substrate, top_k: int = 3, exclude=()) -> list[str]:
    """What the substrate recalls at this stimulus: phase_memory snaps resonant with the query's code
    (`speech.conversation.text_code`), as up to `top_k` first-person lines for the LLM context (possibly none); `exclude` —
    see `_resonant_snaps`.
    """
    scored = _resonant_snaps(query_code, substrate, exclude)

    lines: list[str] = []
    seen_texts: set[str] = set()
    for sim, snap in scored:
        ctx = snap.context or {}
        text_str = str(ctx.get("text", "")).strip()
        if len(text_str) < 3 or text_str.lower() in seen_texts:
            continue
        if is_text_polluted(text_str):
            continue  # polluted snaps (echoed service format) stay buried
        seen_texts.add(text_str.lower())
        # provenance (how it is known) ⊕ felt charge (whether it moved the substrate): read content is never
        # passed off as lived, and own thoughts are never attributed to the interlocutor
        prov = _provenance_tag(ctx)
        _v = ctx.get("valence")
        felt = ""
        if isinstance(_v, (int, float)) and abs(float(_v)) > 0.15:
            felt = "меня это задело" if float(_v) < 0 else "мне от этого было тепло"
        # felt age by episodic density, not the clock: few marks since this memory → «недавно», many → «давно»;
        # only past the recent stretch, where the global felt time already speaks
        felt_when = ""
        try:
            _now = float(runtime.loop.ts)
            _obj = _now - float(snap.ts)
            _base = substrate.phase_memory.mark_rate()
            if _base and _obj > _FELT_RECENT_WINDOW_TS:
                _r = (substrate.phase_memory.marks_between(float(snap.ts), _now)
                      / _base) / _obj
                felt_when = ("по ощущению это было давно" if _r >= 1.5
                             else "мне кажется, это было недавно" if _r <= 0.5 else "")
        except Exception:
            swallowed()
        # first person, not a bracketed tag: a bracket format teaches the model to emit brackets in the reply
        tag = ", ".join(x for x in (prov, felt, felt_when) if x)
        prefix = f"{tag} — " if tag else ""
        # where it happened — the moment is addressable (`where_was_i`); silent unless the map was looking then
        where = ""
        try:
            _w = runtime.episodes.where_was_i(float(snap.ts)) if runtime is not None else {}
            if _w:
                where = (f" — было это в месте: {_w['name']}" if _w.get("name")
                         else " — было это в знакомом мне месте")
        except Exception:
            swallowed()
        lines.append(f"  • {prefix}{text_str[:140]}{where}")
        if len(lines) >= top_k:
            break
    return lines


class LLMGateway:
    """LLM caller over an OpenAI-compatible HTTP API (urllib, no SDK); not a singleton."""

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()

    def chat(
        self,
        user_message: str,
        substrate: Substrate,
        runtime: Any | None = None,
        history: list[dict] | None = None,
        query_code: Any = None,
        wave_lines: list[str] | None = None,
    ) -> str:
        """Chat round. System prompt = one gathering instruction + what the substrate holds now, in its own voice:
        body, place, the named thing the eye holds, the theme it holds, what resonated in the hippocampus, the causal
        completion of the last heard word — never narrated state or a «behave like» line.

        `history` — prior {role, content} messages between the system prompt and the user message; None = one turn.
        `wave_lines` — hippocampal resonance the caller already computed this turn (`speech.conversation.execute`);
        None → computed here from `query_code` when one is given.
        """
        # wave resonance — what phase_memory recalls at the query; the lines carry no sim scores, so the LLM
        # never echoes them
        wave_context = ""
        if ((wave_lines is not None or query_code is not None) and runtime is not None
                and len(substrate.phase_memory) > 0):
            # how much surfaces is the confidence: the per-query outlier bar lets several snaps through on strong
            # resonance and none on weak — then there is nothing to gather from
            if wave_lines is None:
                wave_lines = _wave_resonance_lines(query_code, runtime, substrate, top_k=3)
            if wave_lines:
                # each line says in the substrate's own words how it is known (read, told, thought up)
                wave_context = "\n\nВсплыло в памяти:\n" + "\n".join(wave_lines)

        # поле продолжает последнее слово само: один направленный шаг по `W_asym` вперёд и назад
        causal_context = ""
        if runtime is not None:
            try:
                _lh = runtime._last_heard
                _bcc = substrate.belief_core
                if _lh is not None and _bcc.n_nodes >= 2:
                    comp = _bcc.causal_completion(_lh[1])
                    parts = []
                    _w = _bcc.label(_lh[0])
                    _c = _bcc.label(comp["cause"][0]) if comp.get("cause") else None
                    _e = _bcc.label(comp["effect"][0]) if comp.get("effect") else None
                    if _w and _c:
                        parts.append(f"- перед «{_w}» у меня обычно стоит «{_c}»")
                    if _w and _e:
                        parts.append(f"- после «{_w}» само собой ждёт «{_e}»")
                    if parts:
                        causal_context = ("\n\nМоё поле само продолжает последнее услышанное слово:\n"
                                          + "\n".join(parts))
            except Exception:
                swallowed()

        # о чём мысль как целое — что держит окно: слова и темы-чанки, которые поле свернуло само
        abstraction_context = ""
        try:
            _bc = substrate.belief_core
            _theme = [str(w) for w in (runtime._theme if runtime is not None else [])]
            _names = []
            for _k in _bc.held_keys()[:10]:
                if str(_k).startswith(("слово:", "имя:")):
                    _lx = _bc.lexeme_of(_k) if str(_k).startswith("слово:") else None
                    _nm = _bc.label(_lx if _lx is not None else _k)
                    if _nm and _nm not in _names and _nm not in _theme:
                        _names.append(_nm)
            _parts = []
            if _theme:
                _parts.append("о чём: " + ", ".join(_theme))          # что выступает из привычной компании
            if _names:
                _parts.append("держится: " + ", ".join(_names[:6]))
            if _parts:
                abstraction_context = ("\n\nМоя мысль сейчас в целом про это, и говорю я "
                                       "с этого уровня:\n" + " · ".join(_parts))
        except Exception:
            swallowed()

        # Qwen3 directive — suppresses the reasoning phase; other models ignore the token
        directive = "/no_think\n" if self.config.no_think else ""

        # no state narration, no «behave like» commands: content comes from memory

        # the body — the tonic discomfort organ, its own block: a load is not a mood
        body_context = ""
        if runtime is not None:
            try:
                _body = runtime.vestibular.how_is_my_body()
                if _body:
                    body_context = f"\nТелом мне сейчас так: {'; '.join(_body)}."
            except Exception:
                swallowed()

        # how I go — the links' own read: going or standing, and whether the way is open (the field of the body's arcs)
        going_context = ""
        if runtime is not None:
            try:
                _go = runtime.wheel.how_i_go()
                if _go:
                    going_context = f"\nСейчас: {'; '.join(_go)}."
            except Exception:
                swallowed()

        # where am I — the map's own read, a separate organ from sight (`docs/eye.md` §13: «где я» is the position);
        # says only what the map holds: familiar or new, and whether a known place lies ahead
        place_context = ""
        try:
            _w = runtime.place.where_am_i() if runtime is not None else {}
            if _w:
                _known = "знакомое место" if _w["known"] else "новое место, я тут впервые"
                _parts = [_known]
                if "ahead_confidence" in _w:
                    _parts.append("за поворотом — место, где я уже был")
                place_context = f"\nЯ сейчас здесь: {'; '.join(_parts)}."
        except Exception:
            swallowed()

        # на что смотрю и где оно — слово вещи, которую глаз держит сейчас, и сторона тела, где она (`ThingFloor.looking_at`:
        #   шестерёнка вещь → слово, названное учителем; угол взгляда ⊕ шея); безымянная вещь молчит — рту нечего выдумывать
        thing_context = ""
        try:
            _t, _s = runtime.thing.looking_at() if runtime is not None else (None, None)
            if _t:
                thing_context = f"\nЯ сейчас смотрю на: {_t}" + (f", {_s}" if _s else "") + "."
        except Exception:
            swallowed()
        blocks = (f"{body_context}{going_context}{place_context}{thing_context}{abstraction_context}{wave_context}"
                  f"{causal_context}")
        # одна инструкция: рот только собирает — что субстрат держит сейчас, то у него и есть; когда не дано ничего,
        #   ответ — честное «нет» (слово хозяина: «только собирал сообщение из того, что дали … если ничего нет — говорил
        #   честно: нет»). Блоки — его собственное «сейчас» от первого лица, без легенды и скобок
        instruction = (
            f"Ты {substrate.name or 'baddle'}. Ниже — всё, что у тебя сейчас есть. Всплывшее в памяти — это твоё "
            "знание. О чём держится мысль и что поле само продолжает — не знание, а чем ты сейчас занят: из этого "
            "не отвечают и вслух его не зачитывают. Как телу, как ты едешь и где ты — это про тебя. Ответь на сообщение своими "
            "словами, коротко, от первого лица, собрав ответ только из этого; ничего не добавляй от себя. Если "
            "спрашивают про то, чего среди всплывшего нет, так и скажи: об этом у меня ничего нет — и не складывай "
            "ответ из чужих кусков, они про другое."
        )
        system = f"{directive}{instruction}{blocks}".strip()
        if runtime is not None:
            runtime._last_llm_system_prompt = system[:4096]    # window for the probes and the tsar run

        messages: list[dict] = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        return self._call_api(messages)

    def chat_and_record(self, user_message: str, substrate: Substrate, runtime: Any,
                        **kwargs: Any) -> tuple[int, int, str]:
        """Круг с записью обеих реплик в ленту рантайма. Возвращает (индекс входа, индекс ответа, ответ)."""
        user_idx = runtime._record_turn("user", user_message)
        response = self.chat(user_message, substrate, runtime=runtime, **kwargs)
        response_idx = runtime._record_turn("baddle", response)
        return user_idx, response_idx, response

    def _call_api(self, messages: list[dict]) -> str:
        """POST /v1/chat/completions with the static sampling config, return the assistant content. Raises
        RuntimeError on a failed request."""
        url = f"{self.config.api_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise RuntimeError(f"LLM API call failed: {e}") from e

        msg = data["choices"][0]["message"]
        # stray <think>…</think> (Qwen3 despite /no_think) must never leak into the reply
        content = _strip_think(msg.get("content") or "")
        if not content:
            # empty `content` — the budget went to reasoning: take only the tail of `reasoning_content`, where the
            # conclusion lands, never the raw chain-of-thought
            reasoning = _strip_think(msg.get("reasoning_content") or "").strip()
            if reasoning:
                tail = [s for s in re.split(r"(?<=[.!?…])\s+", reasoning) if s.strip()]
                content = " ".join(tail[-2:]).strip() if tail else reasoning[-200:]
        return content
