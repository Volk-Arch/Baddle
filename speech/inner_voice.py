"""Внутренний голос: осевший бой мысли (`memory.thought.Thought`) → фраза языка → поле как своё (звучит своим голосом).
Один рот — один голос, вне такта: голос боя молчит, пока круг разговора отвечает собеседнику и пока звучит своя фраза.
Голос только складывает просьбу ко рту и читает ответ; что сказано, кладёт дом (`Runtime._say`).
"""
from __future__ import annotations

from house.swallow import swallowed


def said(bc, keys) -> list:
    """До шести меток пути в среде `bc`: чанк имени не имеет — раскрывается своими членами, слово — именем своей лексемы,
    иначе меткой; места и вещи немы."""

    def leaves(key, depth: int = 0) -> list:
        if depth > 4 or not str(key).startswith("chunk:"):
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


def phrase(itog: list, gateway, held: "dict | None") -> tuple:
    """Путь боя → (что сказано, своё ли слово для поля): фраза рта от первого лица (`held` — что дом держит; None — рта
    нет); без фразы — путь как есть, и в поле он не входит: его слова там уже есть."""
    path = " → ".join(str(x)[:40] for x in itog[:6])
    text = ""
    if held is not None:
        prompt = (f"У тебя прошла мысль, она шла так: {path}. "
                  "Скажи эту мысль ОДНОЙ живой фразой от первого лица — что именно связалось или пришло; "
                  "не объясняй, не перечисляй, без кавычек.")
        try:
            text = gateway.chat(prompt, held).strip()
        except Exception:
            swallowed()
    return (text, True) if text else (path, False)
