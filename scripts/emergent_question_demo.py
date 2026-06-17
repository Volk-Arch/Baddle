"""emergent_question_demo — watch a YOUNG substrate ask its own questions through a real dialogue.

The full loop, live: each user turn → the wave checks openness × form → if a gap is born of this
turn, the LLM verbalizes it as a «[возник вопрос] …» block in the SAME reply (process.open_question
+ api.runtime.chat). A young substrate (empty memory) has almost everything open, so it should ask a
LOT — the maturation curve in action. As the dialogue fills its memory, the questions should taper.

DEMO honesty: the 90s cooldown (which spaces questions out in a live session) is reset each turn here,
so we SEE every question the substrate would raise. Needs a local LLM (LM Studio / Ollama).

Run: python scripts/emergent_question_demo.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime

print("constructing FRESH substrate (empty memory = young, should ask a lot)…", flush=True)
rt = Runtime(auto_load=False)
rt.wave_only_global = False                 # LLM on — the verbal layer voices the gap
rt._user_present_window_seconds = 600.0     # keep «user present» so questions aren't held

if not rt._llm_active():
    print("  ⚠ LLM not reachable (need LM Studio/Ollama on localhost) — questions can't verbalize.")
print(f"  encoder={type(rt.text_encoder).__name__}  llm_active={rt._llm_active()}\n", flush=True)

# LONG warm-up thread (≥10 turns) lets the flow-history settle, THEN sharp switches stand out:
# [semantic] questions throughout (young substrate), [flow] «а это к чему?» on the topic jumps.
DIALOGUE = [
    # one TIGHT thread (all about work), ≥13 turns — high continuity baseline + warm flow history,
    # so a later topic JUMP stands out as a [flow] question, not just [semantic]
    "привет, я работаю врачом в городской больнице",
    "у меня часто ночные дежурства в отделении",
    "за смену осматриваю десятки разных пациентов",
    "бывают тяжёлые случаи прямо в реанимации",
    "иногда приходится принимать решения за секунды",
    "после ночной смены я совершенно без сил",
    "коллеги говорят, что я слишком много работаю",
    "но я не могу оставить своих больных",
    "медицина для меня это настоящее призвание",
    "я мечтал лечить людей ещё с детства",
    "поступил в медицинский и ни разу не пожалел",
    "хотя учиться там было очень тяжело",
    "зато теперь я опытный врач",
    # SHARP SWITCHES (history warm, thread tight → jumps stand out)
    "кстати я недавно купил себе велосипед",
    "слушай, а ещё месяц назад я бросил курить",
    "знаешь, иногда я думаю о смысле жизни",
]

from process.open_question import open_questions

questions: list = []
print("=" * 78)
for i, user_text in enumerate(DIALOGUE, 1):
    rt._last_user_activity_ts = time.time()   # mark presence
    rt._last_question_ts = 0.0                 # DEMO: bypass cooldown to see every question
    try:
        result = rt.chat(user_text)
        resp = result[0] if result else ""
    except Exception as e:
        resp = f"(chat error: {e!r})"
    q = None
    if isinstance(resp, str) and "[возник вопрос]" in resp:
        body, _, qtext = resp.partition("[возник вопрос]")
        resp, q = body.strip(), qtext.strip()
    print(f"\n[{i:>2}] 👤 {user_text}")
    short = (resp[:130] + "…") if len(resp) > 130 else resp
    print(f"     🤖 {short}")
    if q:
        qk = ""
        _oqs = open_questions(rt)
        if _oqs:
            qk = (getattr(max(_oqs, key=lambda n: int(n.id)), "extras", {}) or {}).get("gap_kind", "")
        print(f"     ❓ [{qk}] {q}")
        questions.append((i, user_text, q, qk))

print("\n" + "=" * 78)
print(f"Substrate raised {len(questions)} questions across {len(DIALOGUE)} turns "
      f"(memory grew 0 → {len(rt.substrate.phase_memory)} snaps):\n")
for i, src, q, qk in questions:
    print(f"  turn {i:>2}  [{qk:<8}] «{src}»\n            → {q}")
