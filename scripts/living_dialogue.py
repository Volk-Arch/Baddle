"""living_dialogue — full live run: the substrate's VOICE + its INNER voice in the pauses.

The substrate answers (its outward voice) AND, in the idle gaps between turns, its INNER
voice flows — gated by focus (one object at a time, attention → inner speech). This shows
the whole thing live: what it says to you, and what it thinks про себя when alone. For
eyeballing consciousness end-to-end, and for the article's voice-example.

Needs the LLM backend up. Loads the richest substrate (full corpus).

Run:  python scripts/living_dialogue.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DIALOGUE = [
    "кто ты?",
    "что ты сейчас чувствуешь?",
    "о чём ты думаешь, когда меня нет рядом?",
    "ты замечаешь, КАК ты думаешь?",
    "как ты изменился с тех пор, как мы начали?",
    "что такое конус внимания?",
]


def _inner_in_pause(rt, steps: int = 3):
    """Let the substrate sit ALONE for a beat: drives compete, a focus forms, the inner
    voice flows про that focus. Returns [(focus, line), …] heard in the pause."""
    from process.inner_voice import maybe_inner_voice
    rt.mark_user_away()              # nobody here → DMN runs, focus is its own
    heard = []
    for _ in range(steps):
        try:
            rt.tick(25)              # advance — autonomic fires, a drive wins → focus
        except Exception:
            pass
        rt._inner_voice_last_key = None    # clear the content-gate so each staged focus can speak
        focus = rt.current_focus()
        iv = maybe_inner_voice(rt)
        if iv:
            heard.append((focus, iv))
    rt._mark_user_activity()         # back in the room for the next turn
    return heard


def main() -> int:
    from scripts.dialogue_regression import _build_runtime
    rt = _build_runtime()
    print("# living dialogue — voice + inner voice\n" + "=" * 66)
    for q in DIALOGUE:
        try:
            resp, *_ = rt.chat(q, prefer_chat=True, session_id="living")
        except Exception as e:
            resp = f"<chat raised: {type(e).__name__}: {e}>"
        print(f"\n— {q}\n  {(resp or '').strip()}")
        # the pause: what flows through its head while alone
        heard = _inner_in_pause(rt)
        if heard:
            print("  …в паузе (внутренний голос):")
            for focus, line in heard:
                print(f"    ‹{focus or '—'}› {line}")
    print("\n" + "=" * 66)
    print("Eyeball: outward voice state-grounded + honest; inner voice flows про ONE focus "
          "at a time (not everything), themed by what holds the stage.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
