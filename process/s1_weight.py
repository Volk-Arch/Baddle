"""«Вес смещается к S1» — measured at last, and measured as the thing it actually means.

The phrase has been in the architecture for months, and it was quietly ambiguous. Read one way it
promised a GATE: once the substrate is confident, it answers alone and the language organ stays
silent. That reading was rejected (Igor 2026-07-14) — teaching the wave to speak COHERENTLY is a hard
separate problem, and a language organ given rich context does not invent; it validates and voices.
Switching the organ off for purity would buy ideology with quality.

So the weight was never about WHO SPEAKS. It is about WHOSE CONTENT:

    how much of the answer came out of the substrate's own recall,
    and how much the language organ filled in by itself.

That is measurable, it is the only version worth measuring, and nothing measured it. A mature
substrate recalls more that is relevant, so more of what gets said traces back to something it
actually holds — and the curve rises on its own, exactly like the hearing teacher's share falls.

HONEST about its own crudeness: this is lexical grounding — content words of the answer that trace
back to the memory fragments the substrate put into the prompt, matched on a coarse Russian stem
(the language organ inflects: «кошка» → «кошки»). It will UNDERSTATE, because a paraphrase that
keeps the meaning and drops the words scores zero. That is the right way to be wrong: a metric of
groundedness must never flatter itself, and a rising floor is still a rising floor.
"""
from __future__ import annotations

import re
from typing import Any

# Function words carry no content, so they cannot ground anything — the same stop-list reading uses.
from process.role_topology import _STOP

_STEM_LEN = 5          # crude Russian stemmer: «кошка»/«кошки»/«кошке» → «кошк»
_MIN_LEN = 3


def _content(text: str) -> list[str]:
    return [w for w in re.findall(r"[а-яёa-z]+", (text or "").lower())
            if w not in _STOP and len(w) >= _MIN_LEN]


def _stem(w: str) -> str:
    return w[:_STEM_LEN]


def s1_content_weight(rt: Any, response: str) -> "dict | None":
    """What fraction of this answer's content came from the substrate rather than the language organ.

    The substrate's offering is exactly what it put into the prompt from its OWN memory: the phase-
    memory snapshots that resonated with this turn (`_last_chain_snap_refs` — the same refs the
    dialog-RPE already strengthens or weakens on the next turn, so this needs no new bookkeeping).

    Returns {grounded, offered, weight} and folds `weight` into a running mean — the maturation curve
    — or None when there is nothing to judge (an empty answer, or a turn the wave sat out)."""
    resp = _content(response)
    if not resp:
        return None
    snaps = list(getattr(rt, "_last_chain_snap_refs", None) or [])
    offered = " ".join(str(getattr(s, "text", "") or "") for s in snaps)
    s1 = {_stem(w) for w in _content(offered)}
    grounded = sum(1 for w in resp if _stem(w) in s1) if s1 else 0
    weight = grounded / len(resp)
    n = int(getattr(rt, "_s1_weight_n", 0)) + 1
    mean = float(getattr(rt, "_s1_weight_mean", 0.0))
    rt._s1_weight_n = n
    rt._s1_weight_mean = mean + (weight - mean) / n     # converging mean, as the body's gain
    out = {
        "weight": round(float(weight), 3),          # this turn
        "mean": round(float(rt._s1_weight_mean), 3),  # the curve — «вес к S1» over a life
        "offered": len(s1),                          # how much the substrate had to offer at all
        "turns": n,
    }
    rt._last_s1_weight = out
    return out
