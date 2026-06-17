"""causal_chat — a REFERENCE cause→effect dialogue through the REAL chat path (baddle replies, RAG
live, graph grows). Igor 2026-06-17: «поговори с моделью и построй эталонный причинно-следственный
диалог». Unlike phonemic feed (form only), real chat fills RAG slots (meaning context) and grows the
graph's `followed_by` edges (the true causal-meaning carrier) — so cross-time STDP and the graph both
get fed structured causality, not random ingestion.

A causal narrative (each line the CONSEQUENCE of the previous) builds the model, then a VIOLATION of
causality (ливень, но земля сухая) tests whether the substrate questions the inconsistency.

Logs per turn: baddle's reply (did it ask a question?), graph followed_by growth, and on the
violation the cross-time surprise + whether a consistency gap is born.

Run:  BADDLE_TEXT_ENCODER=api python scripts/causal_chat.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DIALOGUE = [
    ("Сегодня утром на улице начался сильный холодный дождь.", "learn"),
    ("Из-за дождя вся земля во дворе размокла и раскисла.", "learn"),
    ("Поэтому я надел высокие резиновые сапоги перед выходом.", "learn"),
    ("Благодаря сапогам мои ноги остались сухими.", "learn"),
    ("Вечером дождь закончился, и земля начала подсыхать.", "learn"),
    ("Вчера я забыл полить цветы на подоконнике.", "learn"),
    ("Из-за этого к утру они совсем завяли и поникли.", "learn"),
    ("Поэтому я сразу налил воды и полил их как следует.", "learn"),
    ("Через пару часов цветы благодаря воде ожили.", "learn"),
    ("На улице сейчас льёт сильный ливень, но земля совершенно сухая и пыльная.", "VIOLATION"),
]


def main() -> None:
    import time
    from api.runtime import Runtime
    from process.open_question import maybe_note_gap

    print("loading young substrate (clean, real encoder)…", flush=True)
    rt = Runtime(auto_load=False)
    rt._user_present_window_seconds = 600.0       # I'm here → baddle may ask back
    cr = rt.substrate.cortical_resonator

    def followed():
        try:
            return len(rt.graph.get_edges("followed_by"))
        except Exception:
            return -1

    print(f"start: graph={len(rt.graph.nodes)} followed_by={followed()}\n", flush=True)
    for i, (line, kind) in enumerate(DIALOGUE, 1):
        rt._last_user_activity_ts = time.time()
        try:
            resp, *_ = rt.chat(line, prefer_chat=True, session_id="causal")
        except Exception as ex:
            print(f"   [{i}] chat error: {type(ex).__name__} {str(ex)[:80]}")
            continue
        resp = (resp or "").strip().replace("\n", " ")
        asked = "[возник вопрос]" in resp or resp.rstrip().endswith("?")
        surp = float(cr.cross_time_surprise())
        tag = "‹VIOLATION›" if kind == "VIOLATION" else ""
        print(f"   [{i}] {tag} you: {line[:46]}")
        print(f"        baddle: {resp[:120]}")
        print(f"        followed_by={followed()}  xtime_surp={surp:.3f}  asked={'Q' if asked else '.'}")

    print("\n=== verdict ===")
    print(f"   graph followed_by edges: {followed()}  (causal transitions accumulated from the dialogue)")
    print("   → look above: did baddle QUESTION the causal violation (ливень но сухо)? "
          "did followed_by grow as the story built?")


if __name__ == "__main__":
    main()
