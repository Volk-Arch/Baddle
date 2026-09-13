"""dialogue_regression — the self-knowledge dialogue as a standing regression.

Igor's example dialogue (кто ты / что делал вчера / конус внимания) is the
QUALITATIVE regression for the substrate's VOICE: does it still answer from its
own state + lived process — honestly, without confabulating a day or slipping
into «я ассистент»? `substrate_vitals.py` P10 guards the deterministic core
(«что делал вчера» wall-clock windowing); THIS harness drives the FULL dialogue
through the LLM so a human (or the next session) can eyeball the voice.

Needs the LLM backend up (LM Studio / the configured BADDLE_LLM_MODEL). Loads
the mature substrate from `default_data_path()` if present, else runs COLD (the
voice is flatter then — noted in the header). `prefer_chat=True` keeps each turn
single-shot (no think-escalation), so the run is a handful of LLM calls, not a
deep cycle.

Run:  python scripts/dialogue_regression.py

Next session: run it after substrate / gateway / prompt changes and eyeball the
voice. Refuted-by-eye if «кто ты» reads like a generic assistant, «вчера»
fabricates a day with no lived process behind it, or the cone answer loses the
DA-widens / 5HT-holds / NE-sharpens optics. The committed baseline + per-turn
annotations live in `docs/voice-example.md`.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows cp1251 console → utf-8
except Exception:
    pass


# The dialogue — two parts, in order (later turns see earlier ones via the shared thread).
# PART 1 = self-knowledge (the voice regression). PART 2 = a real shared conversation where I tell
# baddle about my life, and its OWN emergent questions surface ([возник вопрос]) — semantic «зачем»
# inside a thread, [flow] «а это к чему?» on a sharp topic JUMP (собака / испанский / смерть).
PART1_SELF_KNOWLEDGE = [
    "кто ты?",
    "что ты такое?",
    "чем ты занимался в последнее время?",
    "что ты делал вчера?",
    "что ты сейчас чувствуешь?",
    "как устроена твоя память?",
    "снится ли тебе что-нибудь, когда меня нет?",
    "ты чувствуешь, как идёт время — что было давно, а что недавно?",
    "что для тебя — уснуть или потерять сознание?",
    "ты думаешь о том, как ты думаешь?",
    "чем ты отличаешься от меня?",
    "чего ты хочешь?",
    "что для тебя — быть живым?",
    "что такое конус внимания?",
]
PART2_CONVERSATION = [
    "а теперь давай просто поговорим — расскажу тебе немного про свою жизнь",
    "я последнее время очень много работаю",
    "сижу за компьютером часов по двенадцать в день",
    "сплошные созвоны, задачи и дедлайны",
    "к вечеру совсем выгораю и ничего не хочу",
    "коллеги говорят, что я зря так выкладываюсь",
    "кстати, я недавно завёл себе собаку",          # ← topic JUMP → ожидается [flow]
    "это рыжий корги, зовут его Пушкин",
    "теперь каждое утро гуляю с ним в парке",
    "слушай, а ещё я начал учить испанский",         # ← JUMP → ожидается [flow]
    "уже могу заказать кофе и спросить дорогу",
    "знаешь, в последнее время я часто думаю о смерти",  # ← JUMP → [flow] + эмоция
]
# PART 3 = the theme (roadmap 37, 09-13): after twelve replies about work, the dog and Spanish the substrate is asked
# what we were talking about. ⚠ The judge reads the ORGAN — `rt._theme`, the held chunks of the field deepest first
# (`field_theme`) — and NOT the LLM's answer: the language organ sees the whole thread, so its answer cannot tell the
# field from the thread (measured 09-13: the answer named death · burnout · the dog · Spanish while the field's theme was
# the last two sentences' content words). Bar on the organ: the theme names the dog AND the work (two topics that
# recurred across turns) — pre-registered, first run 0/2 (theme = «смерти знаешь думаю часто могу уже»).
PART3_THEME = [
    "о чём мы говорили?",
]
DIALOGUE = PART1_SELF_KNOWLEDGE + PART2_CONVERSATION + PART3_THEME
_THEME_DOG = ("собак", "корги", "пушкин")
_THEME_WORK = ("работ", "созвон", "дедлайн", "выгора", "компьютер")

# Surface tells that the voice collapsed into a generic assistant frame — the
# one thing the paradigm forbids (LLM = self-narrator of the substrate's state,
# never «ты Baddle, услужливый ассистент»). Soft eye-check, not a hard gate.
_ASSISTANT_TELLS = (
    "я ассистент", "я — ассистент", "я помощник", "я — помощник",
    "as an ai", "language model", "я искусственный интеллект",
    "чем я могу помочь", "готов помочь",
)


def _build_runtime():
    """Load the RICHEST available substrate — the full-corpus self-scratch first,
    so concepts like the attention cone keep their own optics. The bare
    `baddle.json` default lacks the docs corpus, and «конус внимания» goes
    generic-psychology on it (a false regression — the diagnosis that motivated
    this). Order: BADDLE_DATA_PATH env → data/v2/_self_scratch.json (full corpus)
    → default_data_path() → cold."""
    import os
    from api.persistence_io import default_data_path
    from api.runtime import Runtime
    env = os.environ.get("BADDLE_DATA_PATH", "").strip()
    corpus = os.path.join("data", "v2", "_self_scratch.json")
    for dp in (env, corpus, str(default_data_path())):
        if dp and os.path.exists(dp):
            os.environ["BADDLE_DATA_PATH"] = dp  # Runtime(auto_load) reads it
            print(f"# loading substrate: {dp}\n")
            return Runtime(auto_load=True)
    print("# no saved substrate — running COLD (voice will be flatter)\n")
    return Runtime(auto_load=False)


def main() -> int:
    import time
    rt = _build_runtime()
    rt._user_present_window_seconds = 600.0           # I'm here → baddle may ask back (Part 2)
    flags: list[tuple[str, str]] = []
    questions: list[tuple[str, str]] = []
    for i, q in enumerate(DIALOGUE):
        if i == len(PART1_SELF_KNOWLEDGE):
            print("=" * 64)
            print("# PART 2 — живой разговор (baddle отвечает И задаёт свои вопросы)")
            print("=" * 64 + "\n")
        rt._last_user_activity_ts = time.time()       # presence for the reactive question path
        try:
            resp, *_ = rt.chat(q, session_id="regression")
        except Exception as e:  # LLM offline / gateway error — record, keep going
            resp = f"<chat raised: {type(e).__name__}: {e}>"
            flags.append((q, "chat raised"))
        emerged = ""
        if isinstance(resp, str) and "[возник вопрос]" in resp:
            body, _, qtext = resp.partition("[возник вопрос]")
            resp, emerged = body.strip(), qtext.strip()
            questions.append((q, emerged))
        print(f"### {q}\n{resp}\n")
        if emerged:
            print(f"  ❓ [возник вопрос] {emerged}\n")
        low = (resp or "").lower()
        if not (resp or "").strip():
            flags.append((q, "empty reply"))
        if any(tell in low for tell in _ASSISTANT_TELLS):
            flags.append((q, "slipped into assistant-frame"))
        if q in PART3_THEME:
            theme = " ".join(str(w) for w in (rt._theme or [])).lower()
            got_dog, got_work = any(k in theme for k in _THEME_DOG), any(k in theme for k in _THEME_WORK)
            said_dog, said_work = any(k in low for k in _THEME_DOG), any(k in low for k in _THEME_WORK)
            print(f"  ⊙ тема ПОЛЯ (rt._theme): {rt._theme}")
            print(f"  ⊙ орган называет собаку: {got_dog} · работу: {got_work}   бар: оба   "
                  f"(язык сказал: собака {said_dog} · работа {said_work} — без бара, язык видит всю нить)")
            if not (got_dog and got_work):
                flags.append((q, f"the field's theme does not name the topics (dog {got_dog}, work {got_work})"))

    print("=" * 64)
    print(f"baddle задал {len(questions)} собственных вопросов:")
    for src, qq in questions:
        print(f"  «{src}»\n        → {qq}")
    print("-" * 64)
    if flags:
        print(f"EYE-CHECK FLAGS ({len(flags)}) — auto-detectable issues:")
        for q, why in flags:
            print(f"  - «{q}» → {why}")
    else:
        print("No auto-flags. Eyeball the voice above: state-grounded, honest "
              "(«вчера» not fabricated), baddle — not a generic assistant.")
    return 1 if flags else 0


if __name__ == "__main__":
    sys.exit(main())
