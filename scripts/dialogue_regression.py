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


# The dialogue itself — the self-knowledge probe, in order (later turns see the
# earlier ones via the shared session thread).
DIALOGUE = [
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
    rt = _build_runtime()
    flags: list[tuple[str, str]] = []
    for q in DIALOGUE:
        try:
            resp, *_ = rt.chat(q, prefer_chat=True, session_id="regression")
        except Exception as e:  # LLM offline / gateway error — record, keep going
            resp = f"<chat raised: {type(e).__name__}: {e}>"
            flags.append((q, "chat raised"))
        print(f"### {q}\n{resp}\n")
        low = (resp or "").lower()
        if not (resp or "").strip():
            flags.append((q, "empty reply"))
        if any(tell in low for tell in _ASSISTANT_TELLS):
            flags.append((q, "slipped into assistant-frame"))

    print("=" * 64)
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
