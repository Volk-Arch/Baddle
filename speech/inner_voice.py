"""Внутренний голос: осевший бой мысли (`memory.thought.Thought`) → фраза языка. Один рот — один голос, вне такта: голос
боя молчит, пока круг разговора отвечает собеседнику. Голос говорит то, через что прошёл поток боя (`said`), — сборки
боя, не рассказ о пути; складывает просьбу ко рту и читает ответ; что сказано, дом пишет в ленту (`Runtime._say`).
"""
from __future__ import annotations

from house.swallow import swallowed
from speech.language import voice


def said(bc, path) -> list:
    """Через что прошёл поток боя (`path` — его зажигания в среде `bc`) — голоса по порядку (`speech.language.voice`): целое
    звучит тем, во что разворачивается (`BeliefCore.concrete_members` — поток идёт от целого к частям), вещи, места и тело
    немы; повтор не говорится дважды."""
    out: list = []
    for key in path:
        for m in (bc.concrete_members(key) if str(key).startswith("chunk:") else (key,)):
            w = voice(bc, m)
            if w and w not in out:
                out.append(w)
    return out


def phrase(itog: list, gateway, held: "dict | None") -> str:
    """Голоса боя → фраза рта от первого лица (`held` — что дом держит; None — рта нет): рту — сборки боя, что сошлись, не
    пересказ пути; без фразы — голоса как есть."""
    gist = ", ".join(str(x) for x in itog)
    text = ""
    if held is not None:
        prompt = (f"В тебе сейчас сошлось: {gist}. "
                  "Скажи это ОДНОЙ живой фразой от первого лица — что именно связалось или пришло; "
                  "не объясняй, не перечисляй, без кавычек.")
        try:
            text = gateway.chat(prompt, held).strip()
        except Exception:
            swallowed()
    return text or gist
