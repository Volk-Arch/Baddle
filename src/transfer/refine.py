"""W16.5 — Outbound LLM analogies / response reformulation.

При feedback=rejected с reason=`rephrase_requested` (segmented dislike из
W16.2 👎 modal) — LLM генерит reformulation через user's known patterns:
past accepted analogy responses + recent positive feedbacks. Substrate:
`data/analogies_log.jsonl` (W16.2 ✅) + workspace nodes с outcome.

Pipeline:
  1. pull_resonance_examples(limit=5) — accepted answers из analogies_log
     (event=answer, accepted=True). История что юзер реально написал.
  2. refine_via_llm(original, examples, lang) — LLM rewrite в этом стиле.
  3. log_refinement(...) → data/feedback_refinements.jsonl для replay/audit.

См. planning/roadmap.md § W16.5 + docs/foundation.md § Origin question.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Optional

from ..storage.paths import DATA_DIR
from ..llm.prompts import NO_THINK
from .analogies import ANALOGIES_LOG_FILE

log = logging.getLogger(__name__)

REFINEMENTS_LOG_FILE = DATA_DIR / "feedback_refinements.jsonl"

# Min examples needed для meaningful refinement. Меньше — fallback to generic.
MIN_EXAMPLES_FOR_REFINE = 1

# Max examples для LLM context — больше = шумнее, длиннее prompt.
MAX_EXAMPLES = 5


# ── Pull examples из истории ────────────────────────────────────────────────

def pull_resonance_examples(limit: int = MAX_EXAMPLES) -> list[dict]:
    """Top-N accepted analogy answers — стиль юзера.

    Читает analogies_log.jsonl (newest first), фильтрует event="answer" +
    accepted=True. Возвращает list of {text, target_state, resonance, ts}.
    Если файл отсутствует / нет accepted entries → пустой list.
    """
    if not ANALOGIES_LOG_FILE.exists():
        return []
    try:
        with open(ANALOGIES_LOG_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as e:
        log.warning(f"[refine] read analogies_log failed: {e}")
        return []

    out: list[dict] = []
    # Reverse: newest first
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("event") != "answer":
            continue
        if not e.get("accepted"):
            continue
        text = (e.get("text") or "").strip()
        if not text or len(text) < 10:
            continue
        out.append({
            "text": text,
            "target_state": e.get("target_state_key"),
            "resonance": e.get("resonance"),
            "ts": e.get("ts"),
        })
        if len(out) >= limit:
            break
    return out


# ── LLM reformulation ───────────────────────────────────────────────────────

def _build_refine_prompt(original: str, examples: list[dict],
                          lang: str = "ru") -> tuple[str, str]:
    """System + user prompts для reformulation. Examples — принятые юзером
    ответы (его собственный стиль), не assistant-history. Цель: rewrite
    `original` так чтобы попадал в этот стиль."""
    ex_block = "\n".join(
        f"  • {e['text']}" for e in examples if e.get("text")
    )
    if lang == "ru":
        sys_p = (
            NO_THINK +
            "Ты переформулируешь ответ ассистента так чтобы он попадал в "
            "стиль и резонанс конкретного юзера. Стиль виден из примеров — "
            "это то что юзер писал сам в моменты когда что-то ему резонировало. "
            "Сохрани смысл оригинала, но смести тон, длину, образность под "
            "примеры. Не добавляй emoji, не добавляй вводных «давай», «итак». "
            "Один ответ, без альтернатив."
        )
        user_p = (
            f"Примеры стиля юзера (что ему резонировало):\n{ex_block or '  (нет данных)'}\n\n"
            f"Оригинальный ответ ассистента:\n{original}\n\n"
            "Перефразируй его в стиле юзера. Только итоговый текст, без объяснений."
        )
    else:
        sys_p = (
            NO_THINK +
            "Rewrite the assistant's response to match the user's resonance "
            "style. Style is visible in the examples — these are texts the "
            "user wrote when something resonated for them. Keep the meaning, "
            "shift tone/length/imagery to match. No emoji, no «let's», no "
            "«so». One response, no alternatives."
        )
        user_p = (
            f"User's style examples (what resonated):\n{ex_block or '  (no data)'}\n\n"
            f"Original assistant response:\n{original}\n\n"
            "Rewrite in user's style. Only the final text, no explanations."
        )
    return sys_p, user_p


def refine_via_llm(original: str,
                    examples: Optional[list[dict]] = None,
                    lang: str = "ru") -> Optional[str]:
    """LLM reformulation. Returns refined text или None если LLM failed.

    Caller сам решает что делать на None — fallback на оригинал.
    """
    # `not original` пропускает whitespace-only ("   ") как truthy → LLM
    # получит «оригинал = пустышка» и галлюцинирует ответ типа «дай больше
    # информации». Bail сразу — caller fallback'ом и ограничится.
    if not original or not original.strip():
        return None
    examples = examples if examples is not None else pull_resonance_examples()
    if len(examples) < MIN_EXAMPLES_FOR_REFINE:
        log.info(f"[refine] only {len(examples)} examples — generic fallback")
        # Пройдём через LLM с пустым ex_block — модель сделает generic rewrite

    sys_p, user_p = _build_refine_prompt(original, examples, lang=lang)
    try:
        from ..memory.graph_logic import _graph_generate
        text, _ = _graph_generate(
            [{"role": "system", "content": sys_p},
             {"role": "user", "content": user_p}],
            max_tokens=400, temp=0.7, top_k=40,
        )
        out = (text or "").strip()
        if not out:
            return None
        return out
    except Exception as e:
        log.warning(f"[refine] LLM call failed: {e}")
        return None


# ── Log refinement events ───────────────────────────────────────────────────

def log_refinement(original: str, refined: Optional[str],
                    examples: list[dict], lang: str,
                    reason: str = "rephrase_requested") -> None:
    """Append-only log в feedback_refinements.jsonl. Caller вызывает после
    LLM call. refined может быть None — фиксируем неудачу тоже."""
    try:
        REFINEMENTS_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(REFINEMENTS_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "ts": time.time(),
                "reason": reason,
                "lang": lang,
                "original": original[:1000],
                "refined": (refined or "")[:1000],
                "ok": bool(refined),
                "examples_used": len(examples),
                "examples_preview": [e.get("text", "")[:80] for e in examples[:3]],
            }, ensure_ascii=False) + "\n")
    except Exception as e:
        log.warning(f"[refine] log append failed: {e}")
