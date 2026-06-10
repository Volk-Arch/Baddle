"""identity_imprint probe — the substrate FEELS its name, not just reads it in the prompt.

`imprint_identity` warms the first-person self-statement into the wave as a CHARGED
felt-bound memory (the one a-priori imprint — being named). After it, «baddle» should:
  - sit in phase_memory felt-bound (a positive self-charge), not as decontextual info;
  - re-evoke that charge when its phase pattern resonates (`_evoked_affect` > 0) — the name
    FEELS like the self, emergently, not via a prompt string;
  - surface through `_self_recall_hits` on a self-query.
Pure wave, no LLM. Bootstrap-honest: charge is set explicitly because a cold substrate has
nothing to evoke yet — the naming is the FIRST charged memory.

Run from repo root:  python scripts/identity_imprint_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from adapters.phase_text import TEXT_PHASE_DIM, PhaseTextAdapter
from api.runtime import Runtime


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def main() -> None:
    checks: list[bool] = []
    rt = Runtime(auto_load=False)
    if rt.text_encoder is None:
        print("(SKIP — no encoder)")
        return
    name = rt.substrate.name

    adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM)

    def _enc(t):
        return np.asarray(adapter.encode(t, rt.text_encoder), dtype=float) % (2 * np.pi)

    print("=== A. a realistic ground: mundane memories + (later) the charged identity ===")
    # Neutral bulk so _evoked_affect (divisive normalization) has a background to contrast
    # AGAINST — like a real substrate full of mostly-neutral physics/episodes.
    for t in ["Стол был сделан из дерева.", "На полке стояла синяя ваза.",
              "Часы показывали полдень.", "За окном проехала машина.",
              "Книга лежала на столе.", "Лампа давала тусклый свет.",
              "Чайник стоял на плите.", "Ковёр лежал на полу.",
              "Дверь была приоткрыта.", "Шкаф стоял в углу."]:
        rt.substrate.phase_memory.add(_enc(t), ts=0.0,
                                      context={"text": t, "source": "bulk", "valence": 0.0,
                                               "state_phases": [0.0] * 7})
    self_phrase = f"кто я такой, что я {name}"
    ev_cold, _i = rt._evoked_affect(_enc(self_phrase))
    a1 = abs(ev_cold) < 0.1
    print(f"   «кто я» evokes ~nothing pre-imprint: {_ok(a1)}  (evoked={ev_cold:.3f})")
    checks += [a1]

    print("\n=== B. imprint warms the identity into the wave (charged, felt-bound) ===")
    mem0 = len(rt.substrate.phase_memory)
    laid = rt.imprint_identity(repetitions=6)
    id_snaps = [s for s in rt.substrate.phase_memory._snapshots
                if (s.context or {}).get("source", "").startswith("identity:")]
    b1 = laid >= 6
    b2 = len(id_snaps) >= 3 and all((s.context or {}).get("valence", 0) > 0 for s in id_snaps)
    print(f"   imprint laid charged self-memories:  {_ok(b1 and b2)}  "
          f"({laid} laid, {len(id_snaps)} felt-bound identity snaps, mem {mem0}→{len(rt.substrate.phase_memory)})")
    checks += [b1, b2]

    print("\n=== C. now «кто я» FEELS positive — the charged self stands out of the bulk ===")
    ev_warm, _i2 = rt._evoked_affect(_enc(self_phrase))
    ev_neutral, _i3 = rt._evoked_affect(_enc("металлическая линейка на столе"))
    # Directional: after the imprint a self-phrase carries a POSITIVE self-charge that
    # STANDS OUT from a neutral word (was flat before). The magnitude scales with how rich
    # the self-corpus is — what matters is the name now feels (relatively) like the self.
    c1 = ev_warm > 0 and ev_warm > ev_cold and ev_warm > ev_neutral
    print(f"   self-phrase re-evokes positive self: {_ok(c1)}  "
          f"(pre {ev_cold:.3f} → post {ev_warm:.3f}; neutral word {ev_neutral:.3f})")
    checks += [c1]

    print("\n=== D. the imprinted identity reaches the chat prompt ===")
    # PROMPT-level assertion: the imprint substance may arrive via the dedicated self
    # channel (thin query) OR via plain RAG (when «{name}, ты кто?» itself retrieves an
    # imprint node above the bar — the thin-query gate then hands it to the RAG). Both
    # routes are correct; what matters is that beyond-anchor imprint content grounds
    # the reply. Distinctive imprint phrases (NOT in the always-present anchor):
    _imprint_marks = ("не набор правил", "не база данных", "орган речи")
    try:
        rt.llm_gateway.chat(f"{name}, ты кто?", rt.substrate, rt.loop.state,
                            graph=rt.graph, text_encoder=rt.text_encoder,
                            runtime=rt, lang="ru")
    except Exception:
        pass   # no LLM endpoint — the prompt is captured before the call
    prompt = getattr(rt, "_last_llm_system_prompt", "") or ""
    d1 = any(m in prompt for m in _imprint_marks)
    print(f"   «{name} ты кто?» → imprint grounds:  {_ok(d1)}")
    d2 = any("осознал себя" in e.action for e in rt.action_log.recent(50))
    print(f"   «осознал себя» action recorded:      {_ok(d2)}")
    checks += [d1, d2]

    print(f"\n{'=' * 56}\n{sum(checks)}/{len(checks)} checks passed")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
