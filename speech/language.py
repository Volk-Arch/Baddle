"""LLM gateway — OpenAI-compatible /v1/chat/completions (LM Studio by default). System prompt = what is present in the
medium (`Runtime.held`: theme, body assemblies, place familiarity, the named thing under the eye and its azimuth) and what
memory brought up — readings, never narrated state; the mouth gathers only from it and says honestly when there is nothing.
Sampling is static. The recalled sentences (`recalled`) and the inner phrase (`phrase`) are readings for the mouth; voices of
the medium come from its snapshot (`memory.readings.Now`).
"""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np

from house.swallow import swallowed

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_TEMPERATURE = 0.7
_TIMEOUT_S = 60.0


def _strip_think(text: str) -> str:
    """Remove stray `<think>…</think>` blocks (Qwen3/R1 despite `/no_think`)."""
    return _THINK_RE.sub("", text or "").strip()


@dataclass
class LLMConfig:
    api_url: str = "http://localhost:1234"
    api_key: str = ""
    model: str = ""
    # generation ceiling, not context; a reasoning model spends it too; runtime_config.json / Settings override
    max_tokens: int = 8192


def recalled(substrate, episodes, keep_known=()) -> list[str]:
    """Что всплыло: адрес — суперпозиция волн целых реплики (`episodes`): часть восстанавливает целое (Marr 1971); целые
    предложений, выжившие под ним (`BeliefCore.surfaced`, плюс 5-й уровень `BeliefCore.attend(mode='auto')` для
    причинно-цепочечных и ассоциативных связей — если `surfaced` нашла мало или есть 2-hop следствия!),
    у которых гиппокамп знает голос, — строками рта от первого лица голосами частей; сколько всплыло — столько и уверенность."""
    bc, hc = substrate.belief_core, substrate.hippocampus
    now = bc.now()
    waves = [np.exp(1j * now.phases(k)) for k in episodes if now.key(k) is not None]
    besides = [k for k in episodes if k not in keep_known]
    besides_set = set(besides)
    picked: list[str] = [wh for wh, _v in (bc.surfaced(np.sum(waves, axis=0), 1, besides) if waves else [])]
    # 5-й уровень обучения (эмерджентный `attend(mode="auto")`) автоматически подключается к припоминанию
    # и сам учится на обратной связи (самоподкрепление осей по уверенным попаданиям в живом диалоге!):
    if waves:
        from memory.core import CHUNK
        q_sum = np.sum(waves, axis=0)
        att_res = bc.attend(q_sum, area=CHUNK, mode="auto", top_k=6)
        if not att_res["abstain"] and att_res["weights"]:
            for wh_a, _wa in att_res["weights"]:
                if wh_a not in besides_set and wh_a not in picked and wh_a in hc:
                    picked.append(wh_a)
                    if len(picked) >= 6:
                        break
        best_t = next((k for k in picked if k in hc), None)
        if best_t is not None and (best_t in keep_known or not att_res["abstain"] or len(picked) >= 1):
            bc.attend_feedback(target_key=best_t, lr=0.15, gate_lr=0.20)
    lines: list[str] = []
    kept_waves: list[np.ndarray] = []
    for whole in picked:
        if whole not in hc:
            continue
        ph_w = now.phases(whole)
        if ph_w is not None:
            z_w = np.exp(1j * ph_w)
            # Волновая дедупликация: почти-дубликаты (cos > 0.65) не съедают слоты у других нужных фактов
            if any(float(np.real(np.vdot(z_w, prev)) / z_w.size) > 0.65 for prev in kept_waves):
                continue
            kept_waves.append(z_w)
        text = " ".join(w for k in now.members(whole) for w in [now.voice(k)] if w)
        if not text:
            continue
        # Эмерджентный провенанс прямо из 10D кристалла `MK` (живое переживание vs собеседник vs прочитанный текст),
        # с фолбэком на индекс гиппокампа для старых эпизодов, записанных до tag_context
        origin = bc.read_context(whole)
        if origin == "lived":
            said = "я сам это видел и переживал"
        elif origin == "user" or "user_message" in hc.voices(whole):
            said = "мне это говорил собеседник"
        else:
            said = "я про это читал, но сам не переживал"
        lines.append(f"  • {said} — {text[:140]}")
    return lines


def phrase(gateway, gist: str, held: dict) -> str:
    """Что сошлось в бою (`gist`) → фраза рта от первого лица (`held` — что дом держит): рту — сборки боя, не пересказ пути;
    язык не ответил — голоса как есть."""
    prompt = (f"В тебе сейчас сошлось: {gist}. "
              "Скажи это ОДНОЙ живой фразой от первого лица — что именно связалось или пришло; "
              "не объясняй, не перечисляй, без кавычек.")
    try:
        return gateway.chat(prompt, held).strip() or gist
    except Exception:
        swallowed()
        return gist


class LLMGateway:
    """OpenAI-compatible HTTP caller (urllib, no SDK)."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self._auto_model: str = ""

    def _resolve_model(self) -> str:
        """Если имя модели не задано в конфиге — один раз подхватывает активную модель с `/v1/models`."""
        if self.config.model:
            return self.config.model
        if self._auto_model:
            return self._auto_model
        try:
            url = f"{self.config.api_url.rstrip('/')}/v1/models"
            headers = {"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}
            req = urllib.request.Request(url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            items = data.get("data") or []
            if items and isinstance(items[0], dict) and items[0].get("id"):
                self._auto_model = str(items[0]["id"])
        except Exception:
            swallowed()
        return self._auto_model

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
        `wave_lines` — memory resonance already computed (`recalled`)."""
        # lines carry no sim scores, so the LLM never echoes them; how much surfaces is the confidence
        wave_context = ("\n\nВсплыло в памяти:\n" + "\n".join(wave_lines)) if wave_lines else ""
        abstraction_context = ("\n\nМоя мысль сейчас в целом про это, и говорю я с этого уровня:\nо чём: "
                               + ", ".join(held["theme"]) if held["theme"] else "")
        # Qwen3 `/no_think` (others ignore it); not `reasoning_effort=none`: gemma moves the chain-of-thought into `content`
        directive = "/no_think\n"
        # what the medium holds of me — readings, not phrases: body assemblies by the address of their sense, the graded
        #   familiarity of the place's view (`docs/eye.md` §13: the map's read, not sight), the named thing under the eye at
        #   its azimuth from the body; an unnamed thing is silent — nothing for the mouth to invent
        present = []
        if held["body"]:
            present.append("тело: " + ", ".join(held["body"]))
        if held["where"] is not None:
            fam, ahead = held["where"]
            present.append(f"место: знакомо на {fam:.2f}" + ("; за ним ждётся прожитое" if ahead else ""))
        word, az, item = held["looking"]
        if word:
            what = "вещь под взглядом" if item else "под взглядом что-то из рода"
            present.append(f"{what}: {word}, азимут от тела {math.degrees(az):+.0f}°")
        self_context = ("\nВо мне сейчас держится:\n" + "\n".join(present)) if present else ""
        blocks = f"{self_context}{abstraction_context}{wave_context}"
        # рот только собирает из данного; не дано ничего — честное «нет» (слово хозяина)
        instruction = (
            f"Ты {held['name']}. Ниже — всё, что у тебя сейчас есть. Всплывшее в памяти — это твоё знание, опирайся на него. "
            "Строка «о чём» — просто фоновые слова, из неё не отвечай и не зачитывай её. "
            "Тело, место и вещь под взглядом — про тебя сейчас. "
            "Ответь коротко, живо, от первого лица (без служебных префиксов вроде «мне это говорил собеседник —»). "
            "Если в «Всплыло в памяти» есть ответ на вопрос — обязательно ответь из него, не отказывайся. "
            "Только если вопрос о том, чего среди всплывшего совсем нет, ответь: об этом у меня ничего нет — и не придумывай."
        )
        system = f"{directive}{instruction}{blocks}".strip()

        return self._call_api([{"role": "system", "content": system}, {"role": "user", "content": user_message}])

    def _call_api(self, messages: list[dict]) -> str:
        """POST /v1/chat/completions → assistant content; RuntimeError on a failed request."""
        url = f"{self.config.api_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": self._resolve_model(),
            "messages": messages,
            "temperature": _TEMPERATURE,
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
            with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise RuntimeError(f"LLM API call failed: {e}") from e

        msg = data["choices"][0]["message"]
        content = _strip_think(msg.get("content") or "")
        # Если локальная LLM вдруг сэховала блок «о чём: … Ответ: …» из системного промпта — берём только чистый ответ
        if "Ответ:" in content and ("о чём:" in content or "Всплыло в памяти:" in content):
            content = content.rsplit("Ответ:", 1)[-1].strip()
        if not content:
            # budget went to reasoning: only the conclusion tail
            reasoning = _strip_think(msg.get("reasoning_content") or "").strip()
            if reasoning:
                tail = [s for s in re.split(r"(?<=[.!?…])\s+", reasoning) if s.strip()]
                content = " ".join(tail[-2:]).strip() if tail else reasoning[-200:]
        return content
