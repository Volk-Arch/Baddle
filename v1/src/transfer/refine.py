"""W16.5 — Outbound LLM analogies / response reformulation.

При feedback=rejected с reason=`rephrase_requested` (segmented dislike из
W16.2 👎 modal) — LLM генерит reformulation через user's known patterns:
past accepted analogy responses + free-form user_chat / bookmark / checkin
тексты. Substrate: `data/analogies_log.jsonl` (W16.2 ✅) + graph nodes с
`actor='user'`.

Pipeline:
  1. pull_resonance_examples(limit=5) — accepted analogy answers (high
     signal) + graph user-text nodes (broader pool). История что юзер
     реально написал.
  2. refine_via_llm(original, examples, lang) — LLM rewrite в этом стиле.
  3. log_refinement(...) → data/feedback_refinements.jsonl для replay/audit.

См. planning/roadmap.md § W16.5 + docs/foundation.md § Origin question.
"""
from __future__ import annotations

import logging
from typing import Optional

from ..storage.paths import DATA_DIR
from ..storage.jsonl_store import JsonlStore
from ..llm.prompts import NO_THINK
from . import analogies as _analogies

log = logging.getLogger(__name__)

REFINEMENTS_LOG_FILE = DATA_DIR / "feedback_refinements.jsonl"
_refinements_store = JsonlStore(REFINEMENTS_LOG_FILE, log_prefix="refine")

# Min examples needed для meaningful refinement. Меньше — fallback to generic.
MIN_EXAMPLES_FOR_REFINE = 1

# Max examples для LLM context — больше = шумнее, длиннее prompt.
MAX_EXAMPLES = 5

# Action kinds где actor='user' carries free-form text worth pulling
# в style sample. user_activity_start/stop + user_goal_create_* — terse
# или structured; user_chat / bookmark / checkin — свободный текст.
_USER_TEXT_KINDS = ("user_chat", "insight_bookmark", "user_checkin")

# Cap длины snippet чтобы avoid одно длинное chat-сообщение dominate'ило
# context.
_MAX_SNIPPET_LEN = 500

# Min length чтобы исключить односложные ack ("ок", "да", "+").
_MIN_SNIPPET_LEN = 10


# ── Pull examples из истории ────────────────────────────────────────────────

def pull_resonance_examples(limit: int = MAX_EXAMPLES) -> list[dict]:
    """Top-N user-style snippets для refine LLM context (newest-first).

    Sources в порядке приоритета (high signal first, broader pool второй):
      1. analogies_log accepted answers — explicit resonance, user написал
         осмысленный текст в ответ на probe.
      2. Graph nodes actor='user' с textual action_kind (user_chat /
         insight_bookmark / user_checkin) — broader pool всего что юзер
         сам написал. Dedup по тексту с source 1.

    Возвращает list of `{text, source, ts, ...}` (target_state/resonance
    приcутствуют только для analogy_answer source). Если nothing → [].
    """
    out: list[dict] = []
    seen_keys: set[str] = set()

    def _add(text: str, src: str, ts, **extras) -> None:
        key = text.lower()[:200]
        if key in seen_keys:
            return
        seen_keys.add(key)
        entry = {"text": text, "source": src, "ts": ts}
        entry.update(extras)
        out.append(entry)

    # Source 1: accepted analogy answers (high signal)
    for e in reversed(_analogies._store.read_all()):
        if len(out) >= limit:
            return out
        if e.get("event") != "answer" or not e.get("accepted"):
            continue
        text = (e.get("text") or "").strip()
        if len(text) < _MIN_SNIPPET_LEN:
            continue
        _add(text, "analogy_answer", e.get("ts"),
             target_state=e.get("target_state_key"),
             resonance=e.get("resonance"))

    # Source 2: graph user nodes (broader pool)
    if len(out) < limit:
        out.extend(_pull_graph_user_examples(limit - len(out), seen_keys))

    return out[:limit]


def _pull_graph_user_examples(limit: int, seen_keys: set[str]) -> list[dict]:
    """User-written content из графа (newest first), dedup vs `seen_keys`."""
    if limit <= 0:
        return []
    # process-first import order: memory.workspace ↔ process.pump имеют
    # circular top-level imports которые resolve'ятся только когда process
    # инициализируется первым (graph_logic line 14 imports process.nand,
    # которая должна быть loaded к моменту memory init). Без этого cold-start
    # из transfer/refine triggers ImportError.
    import importlib
    importlib.import_module("src.process")
    from ..memory.graph_logic import _graph, graph_lock
    out: list[dict] = []
    with graph_lock:
        for node in reversed(_graph["nodes"]):
            if len(out) >= limit:
                break
            if node.get("actor") != "user":
                continue
            kind = node.get("action_kind")
            if kind not in _USER_TEXT_KINDS:
                continue
            text = (node.get("text") or "").strip()
            if len(text) < _MIN_SNIPPET_LEN:
                continue
            text = text[:_MAX_SNIPPET_LEN]
            key = text.lower()[:200]
            if key in seen_keys:
                continue
            seen_keys.add(key)
            out.append({
                "text": text,
                "source": kind,
                "ts": node.get("ts"),
            })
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
    """Append-only log в feedback_refinements.jsonl через JsonlStore primitive.
    Caller вызывает после LLM call. refined может быть None — фиксируем
    неудачу тоже."""
    _refinements_store.append({
        "reason": reason,
        "lang": lang,
        "original": original[:1000],
        "refined": (refined or "")[:1000],
        "ok": bool(refined),
        "examples_used": len(examples),
        "examples_preview": [e.get("text", "")[:80] for e in examples[:3]],
    })
