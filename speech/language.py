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


def recalled_keys(substrate, episodes) -> list[str]:
    """Один резонанс для текстового и фонемного выхода."""
    from speech.meaning import resonance
    ranked = resonance(substrate.belief_core, substrate.hippocampus, episodes)
    return [k for k, _ in ranked]


def _impressions(now, amplitudes):
    """В речь идут ощущения в момент фразы. Имя объекта остаётся ассоциацией."""
    details = []
    for key in sorted(amplitudes, key=amplitudes.get, reverse=True):
        kind, _, part = key.partition(":")
        if kind == "вещь":
            names = [n for wk, _, exact in now.names_of(key) if exact for n in [now.voice(wk)] if n]
            if len(names) == 1:
                details.append(f"образ, связанный со словом «{names[0]}»")
            elif len(names) > 1:
                details.append("образ, связанный со словами " + ", ".join(f"«{n}»" for n in names))
            else:
                details.append("зрительный образ")
        elif kind == "место":
            details.append("обстановка места")
        elif kind == "тело":
            details.append(part)
        elif kind == "слово":
            word = now.voice(key)
            details.append(f"«{word}»" if word else "звук")
    return ", ".join(dict.fromkeys(details))


def recalled(substrate, episodes, *, selected=None) -> list[str]:
    """Слова из MC, сопутствующие ощущения из MK и префронтальные выводы (MR / ME / внимание)."""
    bc, hc = substrate.belief_core, substrate.hippocampus
    now = bc.now()
    picked = recalled_keys(substrate, episodes) if selected is None else selected
    lines: list[str] = []
    recalled_words: set[str] = set()
    recalled_sets: list[set[str]] = []
    for whole in picked:
        if whole not in hc:
            continue
        members = now.members(whole)
        mset = set(members)
        recalled_words.update(mset)
        recalled_sets.append(mset)
        text = " ".join(w for k in members for w in [now.voice(k)] if w)
        sensed, inferred = now.provenance(whole, members)
        heard = any(k in sensed for k in members)
        if not text and not heard:
            continue
        said = "я это слышал" if heard else "вспомнилось"
        if any(k != whole and k in hc for _, parts in now.enclosing(whole) for k in parts):
            said += " в ряду других фраз"
        line = f"  • {said} — {text or 'звук без расшифровки'}"
        scene = _impressions(now, {k: a for k, a in sensed.items() if k not in members})
        if scene:
            line += f"\n    Одновременно воспринималось — {scene}"
        if inferred:
            line += f"\n    Тогда мысленно возникло — {_impressions(now, inferred)}"
        lines.append(line)

    # Живое подключение префронтальной коры (MR, ME-план и 5-й уровень внимания)
    # только при реальном входящем обращении (`episodes` не пуст).
    if episodes:
        in_words = list(dict.fromkeys(
            w for ep in episodes if ep in bc for w in now.members(ep) if w in bc
        ))
        in_set = set(in_words)

        # 1) Обобщение по абстрактным правилам 2-го этажа (MR): только новое следствие,
        # которого нет в вопросе и которое не встречалось с `w` в одном вспомненном эпизоде.
        if bc.MR is not None:
            emitted_rules: set[tuple[str, str]] = set()
            for w in in_words:
                res = bc.infer_rule_confident(w, threshold=0.5)
                ans = res["answer"]
                if (not res["abstain"] and ans is not None and ans not in in_set
                        and (w, ans) not in emitted_rules
                        and not any(w in ms and ans in ms for ms in recalled_sets)):
                    w_lbl, a_lbl = now.voice(w), now.voice(ans)
                    if w_lbl and a_lbl:
                        lines.append(f"  • по общему правилу — {w_lbl} → {a_lbl}")
                        emitted_rules.add((w, ans))

        # 2) Многошаговый причинный маршрут в ME (goal_plan) между знакомыми понятиями вопроса
        # через вспомненные (не из вопроса!) промежуточные шаги.
        plan_words = [w for w in in_words if w in recalled_words]
        if len(plan_words) >= 2:
            saved_goal = bc.H_goal
            best_plan = None
            for i, a in enumerate(plan_words):
                for b in plan_words[i + 1:]:
                    plan = bc.goal_plan(a, b, max_hops=6)
                    if (plan["reached"] and len(plan["path"]) >= 3 and plan["min_visibility"] >= 0.5
                            and not any(k in in_set for k in plan["path"][1:-1])):
                        if best_plan is None or len(plan["path"]) < len(best_plan["path"]):
                            best_plan = plan
            bc.H_goal = saved_goal
            if best_plan is not None:
                route = [now.voice(k) for k in best_plan["path"]]
                if all(route):
                    lines.append("  • путь в опыте — " + " → ".join(route))

        # 3) 5-й уровень обучения внимания (attend + attend_feedback) на успешном припоминании.
        if in_words and recalled_words:
            cue_w = max(in_words, key=lambda k: float(bc.span[bc._r(k)]))
            targets = [k for k in recalled_words if k in bc and k not in in_set]
            if targets:
                target_w = max(targets, key=lambda k: float(bc.span[bc._r(k)]))
                bc.attend(cue_w, mode="auto")
                bc.attend_feedback(target_key=target_w)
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
            "Ответь коротко, живо, от первого лица. Если источник слов неизвестен, не приписывай их никому. "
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
