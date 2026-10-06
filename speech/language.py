"""LLM gateway — OpenAI-compatible /v1/chat/completions (LM Studio by default). System prompt = what the substrate
holds (body, going, place, thing, theme, resonance, `W_asym` completion); the mouth gathers only from it and says
honestly when there is nothing. Sampling is the static config.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np

from house.laws import adaptive_resonance_threshold
from house.substrate import Substrate
from house.swallow import swallowed

_FELT_RECENT_WINDOW_TS: float = 900.0   # с; дольше — давность говорит плотность эпизодов, не часы


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think(text: str) -> str:
    """Remove stray `<think>…</think>` blocks (Qwen3/R1 despite `/no_think`)."""
    return _THINK_RE.sub("", text or "").strip()


@dataclass
class LLMConfig:
    api_url: str = "http://localhost:1234"
    api_key: str = ""
    model: str = ""
    temperature: float = 0.7
    # generation ceiling, not context; a reasoning model spends it too; runtime_config.json / Settings override
    max_tokens: int = 8192
    timeout_seconds: float = 60.0
    # Qwen3 `/no_think` (others ignore it); not `reasoning_effort=none`: gemma moves the chain-of-thought into `content`
    no_think: bool = True


def _resonant_episodes(query_code, substrate: Substrate, exclude=()) -> "list[tuple[float, object]]":
    """Предложения над баром резонанса, по убыванию; `exclude` — эпизоды этого входа. → [(сходство, эпизод)]."""
    memory = substrate.hippocampus
    if len(memory) < 3 or query_code is None:
        return []
    skip = {id(e) for e in exclude}
    eps, sims = memory.resonance("sentence", np.asarray(query_code, dtype=float) % (2 * np.pi),
                                 keep=lambda e: id(e) not in skip)
    if not eps:
        return []
    bar = adaptive_resonance_threshold(sims)
    scored = [(float(sim), e) for sim, e in zip(sims, eps) if sim >= bar]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def _provenance_tag(src: str) -> str:
    """How a sentence is known — read («book», «etalon:…», «tracts:…», «self:…»), told, or own thought; else «»."""
    return ("я про это читал, но сам не переживал" if src.startswith(("book", "etalon:", "tracts:", "self:"))
            else "мне это говорил собеседник" if src == "user_message"
            else "я сам до этого додумался, вслух этого не было" if src == "settled_thought"
            else "")


def _wave_resonance_lines(query_code, runtime: Any, substrate: Substrate, top_k: int = 3, exclude=()) -> list[str]:
    """Resonant sentences → ≤ `top_k` first-person lines of the mouth's labels; a word the field let go is not said."""
    scored = _resonant_episodes(query_code, substrate, exclude)
    bc = substrate.belief_core

    lines: list[str] = []
    for sim, snap in scored:
        text_str = " ".join(w for w in (bc.label(k) for k in snap.index) if w)
        if len(text_str) < 3:
            continue
        # read never passes as lived, own thought never as the interlocutor's
        prov = _provenance_tag(snap.source)
        felt = ""
        if abs(snap.felt) > 0.15:
            felt = "меня это задело" if snap.felt < 0 else "мне от этого было тепло"
        # felt age by episodic density, not the clock: few marks since → «недавно», many → «давно»
        felt_when = ""
        try:
            _now = float(runtime.loop.ts)
            _obj = _now - float(snap.ts)
            _base = substrate.hippocampus.mark_rate()
            if _base and _obj > _FELT_RECENT_WINDOW_TS:
                _r = (substrate.hippocampus.marks_between(float(snap.ts), _now)
                      / _base) / _obj
                felt_when = ("по ощущению это было давно" if _r >= 1.5
                             else "мне кажется, это было недавно" if _r <= 0.5 else "")
        except Exception:
            swallowed()
        # first person, no brackets — brackets teach the model to emit them
        tag = ", ".join(x for x in (prov, felt, felt_when) if x)
        prefix = f"{tag} — " if tag else ""
        # silent unless the map was looking then
        where = ""
        try:
            _w = substrate.hippocampus.where_was_i(float(snap.ts))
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
    """OpenAI-compatible HTTP caller (urllib, no SDK)."""

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()

    def active(self) -> bool:
        """Рот есть: локальный сервер или удалённый с ключом."""
        url = self.config.api_url
        if not url:
            return False
        if "localhost" in url or "127.0.0.1" in url:
            return True
        return bool(self.config.api_key)

    def chat(
        self,
        user_message: str,
        substrate: Substrate,
        runtime: Any | None = None,
        history: list[dict] | None = None,
        query_code: Any = None,
        wave_lines: list[str] | None = None,
    ) -> str:
        """System = one gathering instruction + what the substrate holds now, first person — never narrated state or a
        «behave like» line. `history` — prior turns (None = one turn); `wave_lines` — resonance already computed
        (None → from `query_code`)."""
        # lines carry no sim scores, so the LLM never echoes them
        wave_context = ""
        if ((wave_lines is not None or query_code is not None) and runtime is not None
                and len(substrate.hippocampus) > 0):
            # how much surfaces is the confidence: several on strong resonance, none on weak
            if wave_lines is None:
                wave_lines = _wave_resonance_lines(query_code, runtime, substrate, top_k=3)
            if wave_lines:
                wave_context = "\n\nВсплыло в памяти:\n" + "\n".join(wave_lines)

        # шаг по `W_asym` от последнего слова, вперёд и назад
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
                _parts.append("о чём: " + ", ".join(_theme))
            if _names:
                _parts.append("держится: " + ", ".join(_names[:6]))
            if _parts:
                abstraction_context = ("\n\nМоя мысль сейчас в целом про это, и говорю я "
                                       "с этого уровня:\n" + " · ".join(_parts))
        except Exception:
            swallowed()

        directive = "/no_think\n" if self.config.no_think else ""

        # the body, its own block: a load is not a mood
        body_context = ""
        if runtime is not None:
            try:
                _body = runtime.vestibular.how_is_my_body()
                if _body:
                    body_context = f"\nТелом мне сейчас так: {'; '.join(_body)}."
            except Exception:
                swallowed()

        going_context = ""
        if runtime is not None:
            try:
                _go = runtime.wheel.how_i_go()
                if _go:
                    going_context = f"\nСейчас: {'; '.join(_go)}."
            except Exception:
                swallowed()

        # the map's read, not sight (`docs/eye.md` §13)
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

        # слово вещи под взглядом ⊕ сторона тела; безымянная вещь молчит — рту нечего выдумывать
        thing_context = ""
        try:
            _t, _s = runtime.thing.looking_at() if runtime is not None else (None, None)
            if _t:
                thing_context = f"\nЯ сейчас смотрю на: {_t}" + (f", {_s}" if _s else "") + "."
        except Exception:
            swallowed()
        blocks = (f"{body_context}{going_context}{place_context}{thing_context}{abstraction_context}{wave_context}"
                  f"{causal_context}")
        # рот только собирает из данного; не дано ничего — честное «нет» (слово хозяина)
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
            runtime._last_llm_system_prompt = system[:4096]    # window for probes

        messages: list[dict] = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        return self._call_api(messages)

    def chat_and_record(self, user_message: str, substrate: Substrate, runtime: Any,
                        **kwargs: Any) -> tuple[int, int, str]:
        """→ (индекс входа, индекс ответа, ответ), обе реплики в ленте."""
        user_idx = runtime._record_turn("user", user_message)
        response = self.chat(user_message, substrate, runtime=runtime, **kwargs)
        response_idx = runtime._record_turn("baddle", response)
        return user_idx, response_idx, response

    def _call_api(self, messages: list[dict]) -> str:
        """POST /v1/chat/completions → assistant content; RuntimeError on a failed request."""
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
        content = _strip_think(msg.get("content") or "")
        if not content:
            # budget went to reasoning: only the conclusion tail
            reasoning = _strip_think(msg.get("reasoning_content") or "").strip()
            if reasoning:
                tail = [s for s in re.split(r"(?<=[.!?…])\s+", reasoning) if s.strip()]
                content = " ".join(tail[-2:]).strip() if tail else reasoning[-200:]
        return content
