"""LLM gateway — OpenAI-compatible /v1/chat/completions (LM Studio by default). System prompt = what the house holds
(`Runtime.held`: body, going, place, thing, theme, the field's own continuation of the last word) and what memory brought
up; the mouth gathers only from it and says honestly when there is nothing. Sampling is the static config.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
import numpy as np

from house.laws import adaptive_resonance_threshold
from house.substrate import Substrate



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


def wave_resonance_lines(query_code, substrate: Substrate, top_k: int = 3, exclude=()) -> list[str]:
    """Resonant sentences → ≤ `top_k` first-person lines of the mouth's labels; a word the field let go is not said."""
    scored = _resonant_episodes(query_code, substrate, exclude)
    bc = substrate.belief_core

    lines: list[str] = []
    for sim, snap in scored:
        text_str = " ".join(w for w in (bc.label(k) for k in snap.index) if w)
        if len(text_str) < 3:
            continue
        # пометка происхождения — единственное, что о состоянии входит в рот словами: прочитанное не выдаётся за прожитое,
        #   своя мысль — за слова собеседника; без скобок (скобки учат модель их печатать)
        prov = _provenance_tag(snap.source)
        prefix = f"{prov} — " if prov else ""
        lines.append(f"  • {prefix}{text_str[:140]}")
        if len(lines) >= top_k:
            break
    return lines


def held_names(bc, theme: list) -> list:
    """Держимые слова и имена среды (первые десять держимых), не вошедшие в тему, — именем своей лексемы."""
    names = []
    for k in bc.held_keys()[:10]:
        if str(k).startswith(("слово:", "имя:")):
            lx = bc.lexeme_of(k) if str(k).startswith("слово:") else None
            nm = bc.label(lx if lx is not None else k)
            if nm and nm not in names and nm not in theme:
                names.append(nm)
    return names


def causal_lines(bc, last) -> list:
    """Шаг «что за чем» среды от последнего прозвучавшего слова (`last` — (узел, фазы); None — не звучало), вперёд и назад
    → строки рта."""
    if last is None or bc.n_nodes < 2:
        return []
    comp = bc.causal_completion(last[1])
    w = bc.label(last[0])
    c = bc.label(comp["cause"][0]) if comp["cause"] else None
    e = bc.label(comp["effect"][0]) if comp["effect"] else None
    parts = []
    if w and c:
        parts.append(f"- перед «{w}» у меня обычно стоит «{c}»")
    if w and e:
        parts.append(f"- после «{w}» само собой ждёт «{e}»")
    return parts


class LLMGateway:
    """OpenAI-compatible HTTP caller (urllib, no SDK)."""

    def __init__(self, config: LLMConfig):
        self.config = config

    def active(self) -> bool:
        """Рот есть: локальный сервер или удалённый с ключом."""
        url = self.config.api_url
        if not url:
            return False
        if "localhost" in url or "127.0.0.1" in url:
            return True
        return bool(self.config.api_key)

    def chat(self, user_message: str, held: dict, history: "list[dict] | None" = None, wave_lines=()) -> str:
        """System = one gathering instruction + what the house holds now (`held` — `Runtime.held`), first person — never
        narrated state or a «behave like» line. `history` — prior turns; `wave_lines` — memory resonance already computed."""
        # lines carry no sim scores, so the LLM never echoes them; how much surfaces is the confidence
        wave_context = ("\n\nВсплыло в памяти:\n" + "\n".join(wave_lines)) if wave_lines else ""
        causal_context = ("\n\nМоё поле само продолжает последнее услышанное слово:\n" + "\n".join(held["causal"])
                          if held["causal"] else "")
        parts = []
        if held["theme"]:
            parts.append("о чём: " + ", ".join(held["theme"]))
        if held["names"]:
            parts.append("держится: " + ", ".join(held["names"][:6]))
        abstraction_context = ("\n\nМоя мысль сейчас в целом про это, и говорю я с этого уровня:\n" + " · ".join(parts)
                               if parts else "")
        directive = "/no_think\n" if self.config.no_think else ""
        # the body, its own block: a load is not a mood
        body_context = f"\nТелом мне сейчас так: {'; '.join(held['body'])}." if held["body"] else ""
        going_context = f"\nСейчас: {'; '.join(held['going'])}." if held["going"] else ""
        # the map's read, not sight (`docs/eye.md` §13)
        place_context = ""
        if held["where"] is not None:
            known, ahead = held["where"]
            where = ["знакомое место" if known else "новое место, я тут впервые"]
            if ahead:
                where.append("за поворотом — место, где я уже был")
            place_context = f"\nЯ сейчас здесь: {'; '.join(where)}."
        # слово вещи под взглядом ⊕ сторона тела; безымянная вещь молчит — рту нечего выдумывать
        word, side = held["looking"]
        thing_context = (f"\nЯ сейчас смотрю на: {word}" + (f", {side}" if side else "") + ".") if word else ""
        blocks = (f"{body_context}{going_context}{place_context}{thing_context}{abstraction_context}{wave_context}"
                  f"{causal_context}")
        # рот только собирает из данного; не дано ничего — честное «нет» (слово хозяина)
        instruction = (
            f"Ты {held['name']}. Ниже — всё, что у тебя сейчас есть. Всплывшее в памяти — это твоё "
            "знание. О чём держится мысль и что поле само продолжает — не знание, а чем ты сейчас занят: из этого "
            "не отвечают и вслух его не зачитывают. Как телу, как ты едешь и где ты — это про тебя. Ответь на сообщение своими "
            "словами, коротко, от первого лица, собрав ответ только из этого; ничего не добавляй от себя. Если "
            "спрашивают про то, чего среди всплывшего нет, так и скажи: об этом у меня ничего нет — и не складывай "
            "ответ из чужих кусков, они про другое."
        )
        system = f"{directive}{instruction}{blocks}".strip()

        messages: list[dict] = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        return self._call_api(messages)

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
