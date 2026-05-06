"""Best-effort args extraction из user message.

Picker распознал thinking tool — frontend нужны pre-filled form fields для
лучшего UX. Heuristic-based (regex / split), без LLM-калов. Возвращает
`{field_name: value}` где value совместим с FieldSpec type:
  • text/textarea → str
  • list           → list[str]
  • number         → float
"""
from __future__ import annotations
import re

# Splits для multi-option phrasings.
_OPTIONS_SPLIT_RE = re.compile(
    r'\s+(?:vs|или|or|против)\s+|\s*[,;]\s*',
    flags=re.IGNORECASE,
)


def _split_options(text: str) -> list[str]:
    """«React vs Vue для нового проекта» → ['React', 'Vue для нового проекта']."""
    parts = _OPTIONS_SPLIT_RE.split(text or "")
    parts = [p.strip() for p in parts if p and p.strip()]
    return parts if len(parts) >= 2 else []


def prefill_args(tool_name: str, message: str) -> dict:
    """Heuristic prefill для form fields. Frontend renders form с этими
    значениями; юзер правит и запускает.
    """
    msg = (message or "").strip()
    if not msg:
        return {}

    if tool_name in ("tournament", "race"):
        opts = _split_options(msg)
        if opts:
            return {"options": opts, "topic": ""}
        return {"topic": msg, "options": []}

    if tool_name == "dispute":
        # Try split «X vs Y» как positions
        opts = _split_options(msg)
        if opts:
            return {"topic": "", "positions": opts}
        return {"topic": msg, "positions": []}

    if tool_name in ("cascade", "scales", "pipeline", "builder"):
        # Multi-item lists — может быть newline или comma separated.
        if "\n" in msg:
            items = [p.strip() for p in msg.split("\n") if p.strip()]
            if len(items) >= 2:
                return {"topic": "", "goals": items}
        opts = _split_options(msg)
        if opts:
            return {"topic": "", "goals": opts}
        return {"topic": msg, "goals": []}

    if tool_name == "bayes":
        return {"hypothesis": msg, "prior": 0.5, "observations": []}

    if tool_name in ("vector", "fan"):
        return {"goal": msg}

    if tool_name == "deep_research":
        return {"topic": msg}

    if tool_name == "scout":
        return {"topic": msg}

    return {}


def assemble_message(tool_name: str, args: dict, fallback: str = "") -> str:
    """Inverse — реконструирует message string из form args.

    Frontend submits form → backend execute_mode принимает message string
    (existing parsers). Мы формируем message в convention каждого mode.
    """
    if not args:
        return fallback or ""

    if tool_name in ("tournament", "race", "dispute"):
        topic = (args.get("topic") or "").strip()
        items = args.get("options") or args.get("positions") or []
        items = [str(i).strip() for i in items if str(i).strip()]
        if not items:
            return topic or fallback
        joined = " vs ".join(items)
        criteria = (args.get("criteria") or "").strip()
        parts = []
        if topic:
            parts.append(f"{topic}: {joined}")
        else:
            parts.append(joined)
        if criteria:
            parts.append(f"\nКритерии: {criteria}")
        return "".join(parts)

    if tool_name in ("cascade", "scales", "pipeline", "builder"):
        topic = (args.get("topic") or "").strip()
        items = args.get("goals") or []
        items = [str(i).strip() for i in items if str(i).strip()]
        lines = []
        if topic:
            lines.append(topic)
        lines.extend(items)
        return "\n".join(lines) if lines else fallback

    if tool_name == "bayes":
        hyp = (args.get("hypothesis") or "").strip()
        # Prior + observations пробрасываются через message (existing parser
        # ловит их если в формате; иначе обрабатываются в execute_bayes).
        prior = args.get("prior")
        obs = args.get("observations") or []
        obs = [str(o).strip() for o in obs if str(o).strip()]
        parts = [hyp]
        if prior is not None:
            parts.append(f"(prior={prior})")
        if obs:
            parts.append("Наблюдения: " + "; ".join(obs))
        return " ".join(parts) if hyp else fallback

    if tool_name in ("vector", "fan"):
        return (args.get("goal") or fallback).strip()

    if tool_name in ("deep_research", "scout"):
        return (args.get("topic") or fallback).strip()

    return fallback
