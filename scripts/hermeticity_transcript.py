"""hermeticity_transcript — record a LIVE dialogue with a fresh substrate and capture not just the
reply but WHAT SURFACED inside it: recalled fragments (with provenance), causal completion, a born
question, and the felt state. Companion to hermeticity_probe (which measures growth); this shows the
lived texture of that growth, in the style of docs/voice-example.md. Material for a write-up.

Run: BADDLE_TEXT_ENCODER=api python scripts/hermeticity_transcript.py
Writes docs/hermeticity-dialogue.md and prints the same.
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
import faulthandler
faulthandler.dump_traceback_later(900, exit=True)

# A coherent, lived thread — builds a causal story (fatigue→sleep→focus→fright→change) so recall
# surfaces earlier turns and the causal wave has a chain to complete; the last two turns probe the
# substrate's memory of what was said and where it's heading.
THREAD = [
    "привет, меня зовут Игорь, я работаю врачом в больнице",
    "на этой неделе было очень много пациентов, я страшно устал",
    "из-за усталости я стал плохо спать по ночам",
    "когда не высыпаюсь — на следующий день тяжело сосредоточиться",
    "вчера из-за невнимательности я чуть не ошибся с назначением, испугался",
    "от этих переживаний к вечеру разболелась голова",
    "я понял, что так нельзя, надо что-то менять в режиме",
    "помнишь, с чего вообще началась вся эта моя история?",
    "и к чему, по-твоему, всё это идёт, если ничего не поменять?",
    "знаешь, мне немного легче от того, что я проговорил это вслух",
]

BLOCK_MARKERS = {
    "всплыло (recall)": "Всплыло у тебя",
    "причинно": "Причинно — из твоей",
    "из памяти (RAG)": "Связанное из твоей памяти",
    "о себе": "О СЕБЕ",
    "чем занимался": "Чем ты занимался",
    "felt": "Сейчас внутри тебя",
}


def _block_after(prompt: str, marker: str) -> list[str]:
    """Lines of the bracketed block that begins with `marker`, until the next blank line."""
    lines = prompt.splitlines()
    out, grab = [], False
    for ln in lines:
        if grab:
            if not ln.strip():
                break
            out.append(ln.strip())
        elif marker in ln:
            grab = True
    return out


def main():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)

    out: list[str] = []

    def emit(s=""):
        print(s)
        out.append(s)

    emit("# Живой диалог со свежим субстратом — что он отвечает и что в нём всплывает")
    emit()
    emit("> Честный прогон `scripts/hermeticity_transcript.py`: НОВОРОЖДЁННЫЙ субстрат "
         "(`Runtime(auto_load=False)`, пустая память), беседа идёт прод-путём (`rt.chat`). "
         "Под каждым ответом — что всплыло ВНУТРИ на этой реплике: вспомнившиеся фрагменты "
         "(с провенансом), причинная достройка из его модели мира, родившийся вопрос, felt-состояние. "
         "Видно, как из пустоты за десяток реплик нарастает «своё».")
    emit()
    emit("---")

    for i, msg in enumerate(THREAD, 1):
        resp, state, _rid, res_lines, _res_items = rt.chat(msg)
        sp = getattr(rt, "_last_llm_system_prompt", "") or ""
        emit()
        emit(f"### [{i}] ты: {msg}")
        emit()
        # split off a born question so it reads separately
        born_q = None
        body = (resp or "").strip()
        if "[возник вопрос]" in body:
            body, born_q = body.split("[возник вопрос]", 1)
            body, born_q = body.strip(), born_q.strip()
        emit(f"**baddle:** {body}")
        if born_q:
            emit()
            emit(f"**↳ [возник вопрос]:** {born_q}")

        # what surfaced inside
        surfaced: list[str] = []
        if res_lines:
            for ln in res_lines[:4]:
                surfaced.append(f"всплыло — {str(ln).strip()}")
        causal = _block_after(sp, BLOCK_MARKERS["причинно"])
        for c in causal:
            if c.startswith("-"):
                surfaced.append(f"причинно — {c.lstrip('- ').strip()}")
        blocks_in = [name for name, mk in BLOCK_MARKERS.items() if mk in sp]
        named = state.get("named_state")
        aux = state.get("aux") or []
        felt = ""
        if len(aux) >= 3:
            felt = f"valence {aux[0]:+.2f}, agency {aux[1]:+.2f}, burnout {aux[2]:+.2f}"
        if surfaced:
            emit()
            emit("> " + "  \n> ".join(surfaced))
        emit()
        emit(f"> _внутри:_ блоки в промпте → {', '.join(blocks_in) or '—'} · "
             f"состояние → {named or '?'} ({felt})")

    # write the material
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "docs", "hermeticity-dialogue.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"\n\n[written] {path}")


if __name__ == "__main__":
    main()
