"""wave_without_scout_probe — does the wave keep THINKING on its own if scout stops being a
tonic urge-drive? (step 2, Igor 2026-06-17: «волновая должна сформировать запрос, и точечно
идти в scout» — scout = an external oracle, not biologically honest as a per-tick background loop.)

Before cutting scout from the autonomic registry, prove two things on REAL idle ticks:
  1. The wave's OWN cognition is independent of scout — focus / dissonance / recall emissions come
     from the Generator + phase coherence, not from scout's LLM calls. Turning scout off must NOT
     silence them.
  2. The storm is STRUCTURAL (the urge mechanic: action-threshold collapse + starvation override),
     not scout-specific — so removing ONLY scout just hands the storm to the next-highest drive
     (idea_pool / wave_search). That's why the same fix has to reach all four (Igor's step 3).

Compares idle with scout in the registry vs scout removed: wave events by kind, what fires,
coherence, and how many graph nodes the LLM-drives pile up.

Run:  BADDLE_TEXT_ENCODER=char python scripts/wave_without_scout_probe.py
"""
from __future__ import annotations

import os
import sys

#: Есть ли ещё второй путь скаута в дереве. Ставится при сборке — печать различает «не сработал»
#: и «его нет», а без этого ноль сливает два разных диагноза в одно число.
_HAS_PATH_B = False

os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _build():
    """Fresh Runtime, OFFLINE char encoder forced (config>env would pin a dead api backend),
    fast varying mock chat, LLM gates open. Returns (rt, scout_path_counts)."""
    import api.runtime as R
    import process.autonomic as A
    import process.scout as S
    from api.runtime import Runtime

    rt = Runtime(auto_load=False)
    from adapters.text import CharTextEncoder
    rt.text_encoder = CharTextEncoder(rt.char_encoder)

    st = {"chat": 0}
    def _mock_chat(*a, **k):
        st["chat"] += 1
        return f"смежная мысль номер {st['chat']} про что-то другое"
    rt.llm_gateway.chat = _mock_chat
    rt._llm_active = lambda: True
    rt._llm_busy = lambda: False

    counts = {"A": 0, "B": 0}
    _orig_a = R.scout_fn
    def _wrap_a(*a, **k):
        counts["A"] += 1
        return _orig_a(*a, **k)
    R.scout_fn = _wrap_a
    _orig_b = getattr(S, "maybe_scout", None)   # maybe_scout was deleted in step 2 — guard for it
    global _HAS_PATH_B
    _HAS_PATH_B = _orig_b is not None
    if _orig_b is not None:
        def _wrap_b(rt_):
            counts["B"] += 1
            return _orig_b(rt_)
        S.maybe_scout = _wrap_b
    A._DRIVES = None
    return rt, counts, st


def _run(label: str, scout_in_registry: bool, n_ticks: int = 200):
    import numpy as np
    import process.autonomic as A
    from process.autonomic import _coherence
    from process.open_question import note_gap

    rt, counts, st = _build()
    A._drives()                                   # build the registry (captures wrapped maybe_scout)
    if not scout_in_registry:
        A._DRIVES = [d for d in A._DRIVES if d.name != "scout"]   # cut scout as a tonic drive

    # Count every emitted event by kind (wave_event split by its event_kind).
    ev: dict[str, int] = {}
    _orig_emit = rt._emit_event
    def _emit(kind, payload):
        k = kind if kind != "wave_event" else f"wave:{(payload or {}).get('event_kind', '?')}"
        ev[k] = ev.get(k, 0) + 1
        return _orig_emit(kind, payload)
    rt._emit_event = _emit

    # A little ordinary memory + one open question, so the wave has content to resonate with.
    for t in ["я работаю врачом", "люблю горы и тишину", "вчера весь день шёл дождь"]:
        rt.graph.add_node(t, node_type="user_message", topic="chat")
    note_gap(rt, "зачем ты записываешь наш разговор", valence=-0.2)
    rt._last_user_activity_ts = 0.0               # idle — autonomic drives eligible

    n0 = len(rt.graph.nodes)
    coh = []
    for _ in range(n_ticks):
        rt.tick(1)
        coh.append(_coherence(rt))

    wave_evt = {k: v for k, v in ev.items() if k.startswith("wave:")}
    other = {k: v for k, v in sorted(ev.items()) if not k.startswith("wave:")}
    print(f"\n=== {label} ===")
    # ⊙ Путь B (`maybe_scout`) СНЯТ — счётчик печатается «—», а не нулём: ноль здесь читался бы как
    # «путь есть и не сработал», тогда как правда — «пути нет». Три диагноза нуля, второй из них.
    _b = counts["B"] if _HAS_PATH_B else "—"
    print(f"   scout fires:   path A={counts['A']}   path B={_b}")
    print(f"   graph nodes:   {n0} → {len(rt.graph.nodes)}  (Δ{len(rt.graph.nodes) - n0}  ← LLM-drive pile-up)")
    print(f"   coherence:     mean={np.mean(coh):.3f}  range[{min(coh):.2f}, {max(coh):.2f}]")
    print(f"   wave events (the wave's OWN cognition): {wave_evt or '∅'}")
    print(f"   other emissions: {other or '∅'}")
    return ev, counts, len(rt.graph.nodes) - n0


def main() -> None:
    print("Does the wave keep thinking if scout stops being a tonic urge-drive? (step 2)")
    ev_on, c_on, grow_on = _run("scout IN the registry (current)", scout_in_registry=True)
    ev_off, c_off, grow_off = _run("scout REMOVED from the registry", scout_in_registry=False)

    def waves(ev):
        return sum(v for k, v in ev.items() if k.startswith("wave:"))

    print("\n=== verdict ===")
    print(f"   wave's own events:   with scout {waves(ev_on)}   without scout {waves(ev_off)}")
    print(f"   graph pile-up:       with scout Δ{grow_on}   without scout Δ{grow_off}")
    print(f"   scout path B fires:  with {c_on['B']}   without {c_off['B']}")
    alive = waves(ev_off) >= 0.5 * max(1, waves(ev_on))
    print("   → wave's own cognition survives without scout"
          if alive else "   → wave goes quiet without scout — it leans on scout more than expected")
    print("   (watch 'other emissions' without scout — if a sibling LLM-drive picks up the firing,")
    print("    the storm is the shared urge mechanic, not scout — same fix must reach all four)")


if __name__ == "__main__":
    main()
