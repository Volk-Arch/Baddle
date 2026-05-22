"""Chat intent router — rules-first classification + mode arg prefill.

V1 had no clean intent classifier к port: its `intent_router.py` decayed
into 3 dispatch helpers and classification moved into the LLM tool_picker.
So this is net-new — rules-first per the «не усложняй» spirit + open
question 8: keyword/pattern matching, no LLM, deterministic + testable.

Four intent classes, first match wins in priority order:

  command     — explicit instruction: starts with «/» or matches a
                catalog tool (process/tools.pick_tool)
  task        — the user's own intent / goal: «нужно …», «сделать …»
  observation — first-person state statement: «устал», «чувствую …»
  chat        — default — a question / conversation

The Runtime routes each (`route_chat_intent`): command → pick_tool ·
task / observation → a workspace draft (Phase 3d — reviewable in the
Drafts panel) · chat → the normal chat path.

Mode arg prefill (V1's `prefill_args` port): once a mode-tool is picked,
`prefill_args(tool, text)` extracts field values from raw chat text per
the tool's `args_schema`. List fields (min_items ≥ 2) split on commas /
numbered lines; single-text fields take the whole message. Cheap regex
heuristic — LLM fallback layerable later когда ambiguity surfaces.
"""

from __future__ import annotations

import re

from process.modes import FieldSpec
from process.tools import Tool, pick_tool


INTENT_CLASSES = ("command", "task", "observation", "chat")

# Task-intent markers — the user describing something they mean to do.
# Trailing space on the short ambiguous ones (надо/нужно/хочу) so they
# don't match inside «надоело», «нужное», etc.
_TASK_MARKERS = (
    "нужно ", "надо ", "хочу ", "сделать", "доделать", "дописать",
    "выполнить", "план:", "цель:", "задача:",
)

# Observation markers — first-person state / feeling statements.
_OBSERVATION_MARKERS = (
    "устал", "вымотан", "выгор", "чувствую", "тревог", "не могу",
    "тяжело", "болит", "грустно", "нет сил",
)


def classify_intent(text: str) -> str:
    """Classify chat input — one of INTENT_CLASSES. First match wins, in
    priority order command → task → observation → chat."""
    s = (text or "").strip()
    low = s.lower()
    if not low:
        return "chat"
    # command — explicit slash, or a catalog-tool keyword match
    if s.startswith("/") or pick_tool(s) is not None:
        return "command"
    # task — the user's own intent
    if any(m in low for m in _TASK_MARKERS):
        return "task"
    # observation — first-person state statement
    if any(m in low for m in _OBSERVATION_MARKERS):
        return "observation"
    return "chat"


# ── Mode arg extraction (V1 prefill_args port) ──────────────────────────


# Split markers for list-type fields. Includes Russian/English vs/против,
# numbered lines, and comma-separated lists. Order matters — VS-style
# splits checked before bare commas.
_VS_SPLIT = re.compile(r"\s+(?:vs\.?|против|или)\s+", re.IGNORECASE)
_NUMBERED_LINE = re.compile(r"^\s*\d+[.\)]\s+", re.MULTILINE)

# After a vs-split, the LAST piece often carries trailing context
# («React vs Vue для нового проекта» → ["React", "Vue для нового
# проекта"] but really the user means [«React», «Vue»] с context «для
# нового проекта»). Heuristic: when other pieces are short option-like
# tokens, strip a trailing context tail off the final piece if its
# length-ratio exceeds threshold OR a context-marker word starts it.
_CONTEXT_HEADS = (
    "для ", "по ", "из ", "у ", "к ", "от ", "при ", "на ",
    "in ", "for ", "of ", "as ", "with ",
)


def _split_list(text: str) -> list[str]:
    """Heuristic split of raw text into list items.

    Tries (in order): numbered lines (1. X / 1) X) → newlines с bullets →
    vs/против/или splits с trailing-context trim → comma split. Returns
    trimmed non-empty items.
    """
    s = text.strip()
    if not s:
        return []
    # Numbered or bulleted lines
    if _NUMBERED_LINE.search(s) or "\n" in s:
        parts = re.split(r"\n+", s)
        cleaned = []
        for p in parts:
            p = re.sub(r"^\s*(?:\d+[.\)]|[-*•])\s*", "", p).strip()
            if p:
                cleaned.append(p)
        if len(cleaned) >= 2:
            return cleaned
    # vs / против / или splits — common comparison syntax
    if _VS_SPLIT.search(s):
        items = [p.strip() for p in _VS_SPLIT.split(s) if p.strip()]
        if len(items) >= 2:
            # Trim trailing context off the LAST piece if its word-count
            # exceeds 2× the median of the others — likely «<option> для
            # <context>» glued. Also strip when last piece starts с
            # a context-head word (для / по / for / etc.).
            if len(items) >= 2:
                option_lens = [len(it.split()) for it in items[:-1]]
                median_words = sorted(option_lens)[len(option_lens) // 2]
                last_words = items[-1].split()
                last_lower = items[-1].lower()
                head_idx = -1
                for i, w in enumerate(last_words):
                    if i == 0:
                        continue  # first word of last item IS the option
                    rest = " ".join(last_words[i:]).lower() + " "
                    if any(rest.startswith(h) for h in _CONTEXT_HEADS):
                        head_idx = i
                        break
                if head_idx > 0:
                    items[-1] = " ".join(last_words[:head_idx]).rstrip(",;:")
                elif median_words >= 1 and len(last_words) > median_words * 2 + 1:
                    items[-1] = " ".join(last_words[:median_words]).rstrip(",;:")
            return items
    # Bare commas — last resort (only if at least one comma present)
    if "," in s:
        items = [p.strip() for p in s.split(",") if p.strip()]
        if len(items) >= 2:
            return items
    return [s]


def _extract_field(spec: FieldSpec, text: str) -> object | None:
    """Best-effort extraction of one field's value от raw text."""
    if spec.type == "list":
        items = _split_list(text)
        if not items:
            return None
        return items
    if spec.type == "number":
        match = re.search(r"-?\d+(?:[.,]\d+)?", text)
        if match:
            try:
                return float(match.group(0).replace(",", "."))
            except ValueError:
                return None
        return None
    # text / textarea / select — take the trimmed message
    return text.strip() or None


def prefill_args(tool: Tool, text: str) -> dict:
    """Extract args от raw chat text per tool's schema.

    Returns `{field_name: extracted_value}` only for fields где extraction
    succeeded. Missing fields = caller (UI confirmation form) prompts user.

    Auto-extracted only:
      - The PRIMARY field (mode's `primary_field`) — gets the whole text.
      - The LIST field (mode's `list_field`) — `_split_list` heuristic.
      - Numeric fields — first number from text.

    Other text/textarea fields stay empty so they don't shadow the
    primary с redundant duplicates (V1 had this bleed too — confused
    LLM в downstream steps когда tournament's `criteria` echoed `topic`).
    """
    if not tool.args_schema:
        return {}
    from process.modes import get_mode
    mode = get_mode(tool.mode_id) if tool.mode_id else None
    primary = mode.primary_field if mode else ""
    list_field = mode.list_field if mode else None
    args: dict = {}
    for spec in tool.args_schema:
        if spec.type == "list" or spec.type == "number":
            value = _extract_field(spec, text)
        elif spec.name == primary or spec.name == list_field:
            value = _extract_field(spec, text)
        else:
            value = None  # secondary text/textarea → user fills explicitly
        if value is not None and value != "":
            args[spec.name] = value
    return args


def pick_mode_with_args(
    text: str,
    loop_activations: dict[str, float] | None = None,
    runtime: object | None = None,
) -> tuple[Tool | None, dict]:
    """One-shot mode classification + arg extraction — LLM-first.

    Returns `(tool, args)`. Tool is None когда no mode fits — caller falls back к
    plain chat. Args may be empty if extraction failed — the UI confirmation form
    is the recovery path.

    LLM-first (Igor 2026-05-22, «keyword ужасно»): when the LLM is active and the
    text is non-trivial (≥ `_LLM_CLASSIFY_MIN_CHARS`), ONE classify call asks the
    LLM к pick the best-fit mode (or «none») — understanding intent rather than
    crude substring matching. Short / casual text → plain chat без an LLM call.
    The keyword + state-affinity `pick_tool` is the OFFLINE fallback only — used
    when no LLM is reachable (tests / LLM down) so detection degrades gracefully
    instead of vanishing. This call only runs когда tool-search is ON (opt-in), so
    the per-message LLM cost is the user's deliberate choice.
    """
    llm_on = bool(
        runtime is not None
        and getattr(runtime, "_llm_active", None) is not None
        and runtime._llm_active()
    )
    tool: Tool | None = None
    if llm_on:
        if _llm_classify_eligible(text):
            tool = _llm_classify_mode(text, runtime)
    else:
        # No LLM — keyword + state-affinity fallback (graceful degradation).
        tool = pick_tool(text, loop_activations=loop_activations)
    if tool is None or not tool.mode_id:
        return None, {}
    return tool, prefill_args(tool, text)


def missing_required_fields(tool: Tool, args: dict) -> list[str]:
    """Return field names that are required но missing/empty in args.

    Drives the «ask when uncertain» UX: when intent classifier picks a
    mode but the user's text didn't supply enough к fire it (e.g.
    tournament without options, dispute without positions), surface
    the gap so substrate can ask the user к fill в в the confirmation
    form — instead of firing с garbage / hallucinating defaults.
    """
    missing: list[str] = []
    for spec in tool.args_schema:
        if not spec.required:
            continue
        v = args.get(spec.name)
        if v is None:
            missing.append(spec.name)
            continue
        if isinstance(v, str) and not v.strip():
            missing.append(spec.name)
        elif isinstance(v, list):
            min_items = spec.min_items or 1
            non_empty = [x for x in v if x and str(x).strip()]
            if len(non_empty) < min_items:
                missing.append(spec.name)
    return missing


# ── LLM intent classification fallback ──────────────────────────────────


_LLM_CLASSIFY_MIN_CHARS = 25  # too short → likely casual chat, skip LLM


def _llm_classify_eligible(text: str) -> bool:
    """Decide whether к spend an LLM call on intent classification.

    Skip casual short messages («привет», «как дела?», «спасибо») —
    these are conversational, никакой mode fit, LLM would return «none».
    Threshold = 25 chars — slightly above casual length, captures most
    real research-mode queries.
    """
    return len((text or "").strip()) >= _LLM_CLASSIFY_MIN_CHARS


def _llm_classify_mode(text: str, runtime: object) -> Tool | None:
    """One LLM call к pick the best mode (or none) when rules миssed.

    Builds a compact prompt listing all 11 modes by id + label + short
    hint. LLM returns one word; matched к catalog → corresponding Tool;
    «none» or no match → None.

    Safe — any failure (LLM unreachable, network error, garbled output)
    degrades к None и caller falls back к plain chat.
    """
    gateway = getattr(runtime, "llm_gateway", None)
    substrate = getattr(runtime, "substrate", None)
    loop = getattr(runtime, "loop", None)
    if gateway is None or substrate is None or loop is None:
        return None
    # Build mode list — id + label + description shortened.
    from process.modes import MODES
    catalog_lines = [
        f"  {m.id}: {m.label} — {m.description}"
        for m in MODES
    ]
    prompt = (
        'Выбери thinking-mode под запрос пользователя. Список (id: label — описание):\n'
        + "\n".join(catalog_lines)
        + '\n\nЗапрос: «' + text.strip() + '»\n\n'
        'Ответь ОДНИМ словом — id режима из списка, или «none» если не подходит '
        'ни один. Без пояснений, без кавычек.'
    )
    try:
        response = gateway.chat(
            user_message=prompt,
            substrate=substrate,
            state=loop.state,
            graph=None,
            text_encoder=None,
            # Clean classification — suppress the substrate self-description prefix
            # (the «отвечай ИЗ состояния, как живой собеседник» frame would make the
            # LLM answer conversationally instead of returning one mode id). On the
            # hot path (LLM-first) this contamination matters.
            suppress_state_prefix=True,
            system_prompt_base="Ты — классификатор thinking-mode. Ответь строго одним словом.",
        ).strip().lower()
    except Exception:
        return None
    # Parse — take first token, strip punctuation.
    token = re.split(r"[\s,.;:()«»\"']+", response, maxsplit=1)[0].strip()
    if not token or token == "none":
        return None
    # Match к Tool by mode_id
    from process.tools import get_tool
    return get_tool(token)
