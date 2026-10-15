"""LLM gateway — OpenAI-compatible /v1/chat/completions (LM Studio by default). System prompt = what is present in the
medium (`Runtime.held`: theme, body assemblies, place familiarity, the named thing under the eye and its azimuth) and what
memory brought up — readings, never narrated state; the mouth gathers only from it and says honestly when there is nothing.
Sampling is the static config.
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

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


def _resonant_episodes(query_code, substrate: Substrate, exclude=()) -> "list[tuple[float, str]]":
    """Что всплыло — целые предложений, выжившие под подсказкой (`BeliefCore.surfaced`; кроме `exclude` — целых этого
    входа), у которых гиппокамп знает голос: сколько всплыло — столько и уверенность. → [(присутствие, целое)] по убыванию."""
    if query_code is None:
        return []
    return [(v, k) for k, v in substrate.belief_core.surfaced(query_code, 1, exclude) if k in substrate.hippocampus]


def _provenance_tag(voices) -> str:
    """Откуда знаю — по голосам, что сказали эпизод (контекст кодирования — Johnson, Hashtroudi & Lindsay 1993): говорил
    собеседник (`user_message`) · иначе — прочитанное."""
    if "user_message" in voices:
        return "мне это говорил собеседник"
    return "я про это читал, но сам не переживал"


def wave_resonance_lines(query_code, substrate: Substrate, exclude=()) -> list[str]:
    """Всплывшие предложения → строки рта от первого лица метками членов по цепи; слово, отпущенное средой, не говорится."""
    bc = substrate.belief_core
    lines: list[str] = []
    for _v, whole in _resonant_episodes(query_code, substrate, exclude):
        text_str = " ".join(w for w in (bc.label(k) for k in bc.chunk_members(whole)) if w)
        if len(text_str) < 3:
            continue
        # пометка происхождения — единственное, что о состоянии входит в рот словами: прочитанное не выдаётся за прожитое,
        #   своя мысль — за слова собеседника; без скобок (скобки учат модель их печатать)
        lines.append(f"  • {_provenance_tag(substrate.hippocampus.voices(whole))} — {text_str[:140]}")
    return lines


def voice(bc, key) -> "str | None":
    """Голос сборки рту: слово — именем своей лексемы, что присутствует сейчас, иначе сказанным о нём; имя — его формой;
    целое, вещь, место, тело — немы (None)."""
    k = str(key)
    if k.startswith("слово:"):
        lex = bc.lexeme_of(k)
        return bc.label(lex if lex is not None else k)
    return bc.label(k) if k.startswith("имя:") else None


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

    def chat(self, user_message: str, held: dict, wave_lines=()) -> str:
        """System = one gathering instruction + what the house holds now (`held` — `Runtime.held`), first person — never
        narrated state or a «behave like» line; then the message alone: no verbatim thread of prior turns beside the field.
        `wave_lines` — memory resonance already computed."""
        # lines carry no sim scores, so the LLM never echoes them; how much surfaces is the confidence
        wave_context = ("\n\nВсплыло в памяти:\n" + "\n".join(wave_lines)) if wave_lines else ""
        abstraction_context = ("\n\nМоя мысль сейчас в целом про это, и говорю я с этого уровня:\nо чём: "
                               + ", ".join(held["theme"]) if held["theme"] else "")
        directive = "/no_think\n" if self.config.no_think else ""
        # what the medium holds of me — readings, not phrases: body assemblies by the address of their sense, the graded
        #   familiarity of the place's view (`docs/eye.md` §13: the map's read, not sight), the named thing under the eye at
        #   its azimuth from the body; an unnamed thing is silent — nothing for the mouth to invent
        present = []
        if held["body"]:
            present.append("тело: " + ", ".join(held["body"]))
        if held["where"] is not None:
            fam, ahead = held["where"]
            present.append(f"место: знакомо на {fam:.2f}" + ("; за ним ждётся прожитое" if ahead else ""))
        word, az = held["looking"]
        if word:
            present.append(f"вещь под взглядом: {word}, азимут от тела {math.degrees(az):+.0f}°")
        self_context = ("\nВо мне сейчас держится:\n" + "\n".join(present)) if present else ""
        blocks = f"{self_context}{abstraction_context}{wave_context}"
        # рот только собирает из данного; не дано ничего — честное «нет» (слово хозяина)
        instruction = (
            f"Ты {held['name']}. Ниже — всё, что у тебя сейчас есть. Всплывшее в памяти — это твоё "
            "знание. О чём держится мысль — не знание, а чем ты сейчас занят: из этого "
            "не отвечают и вслух его не зачитывают. Тело, место и вещь под взглядом — это про тебя сейчас. "
            "Ответь на сообщение своими словами, коротко, от первого лица, собрав ответ только из этого; "
            "ничего не добавляй от себя. Если спрашивают про то, чего среди всплывшего нет, так и скажи: об этом у меня ничего нет — и не складывай "
            "ответ из чужих кусков, они про другое."
        )
        system = f"{directive}{instruction}{blocks}".strip()

        return self._call_api([{"role": "system", "content": system}, {"role": "user", "content": user_message}])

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
