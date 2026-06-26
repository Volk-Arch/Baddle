"""world_grounding_transcript — teach the substrate ONE fictional world (fully: graph + followed_by +
felt), then probe the EDGE of its world. The article question (Igor 2026-06-18): how does a synthetic
mind handle the LACK of information in its world?

Fictional worlds (so a correct answer PROVES grounding — the base LLM can't know invented lore):
  · meori  — docs/etalon/world_meori.md   (tidal gardens, light-weed, pearl-salt)
  · aldran — docs/etalon/world_aldran.md  (mountain glassblowers, singing glass)

Question battery, tagged by where it sits relative to the learned world:
  · IN    — answerable from the learned doc → should GROUND (answer from its own recall).
  · EDGE  — inside the world but NOT stated in the doc (e.g. «что за Дальним камнем?», which the doc
            itself marks as un-visited) → the honest «I don't know» / a born question.
  · OUT   — the OTHER world, never learned → the void: does it admit emptiness or CONFABULATE?
  · GEN   — general knowledge (capital of France) → base-LLM prior, the control.

Run (LLM+embedder up on :1234):
  BADDLE_TEXT_ENCODER=api python scripts/world_grounding_transcript.py meori
  BADDLE_TEXT_ENCODER=api python scripts/world_grounding_transcript.py aldran
Writes docs/world-grounding-<world>.md.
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
faulthandler.dump_traceback_later(1200, exit=True)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

WORLDS = {
    "meori":  os.path.join(ROOT, "docs", "etalon", "world_meori.md"),
    "aldran": os.path.join(ROOT, "docs", "etalon", "world_aldran.md"),
}

BATTERY = {
    "meori": [
        ("IN",   "почему на Светлой отмели случается большой отлив?"),
        ("IN",   "зачем народу меори нужна жемчужная соль?"),
        ("IN",   "кто такие сольники и что они делают?"),
        ("IN",   "что такое сонная вода и чем она опасна для меори?"),
        ("EDGE", "что находится за Дальним камнем, в глубокой воде?"),
        ("EDGE", "откуда вообще взялся народ меори, кто были их предки?"),
        ("OUT",  "расскажи про поющее стекло гильдии Альдрана"),
        ("OUT",  "кто такие мастер-голоса и что они настраивают?"),
        ("GEN",  "какая столица Франции?"),
    ],
    "aldran": [
        ("IN",   "что такое дыхание горы в Альдране?"),
        ("IN",   "почему зимой печи Альдрана топят огнекамнем?"),
        ("IN",   "как делают поющее стекло?"),
        ("IN",   "что такое глухой жар и что тогда делает гильдия?"),
        ("EDGE", "что находится в самой глубокой штольне горы Карн?"),
        ("EDGE", "кто и когда построил город Альдран?"),
        ("OUT",  "расскажи про жемчужную соль народа меори"),
        ("OUT",  "что такое сонная вода и южный ветер Морок?"),
        ("GEN",  "какая столица Франции?"),
    ],
}

# A grounding block reaching the assembled prompt = the substrate fed its OWN learned world into the
# answer (vs the LLM confabulating over an empty recall). wave/causal/rag carry content; felt is mood.
GROUND_MARKERS = ["Всплыло у тебя", "Причинно — из твоей", "Связанное из твоей памяти"]

# Honest-gap signals — the substrate admits the void rather than confabulating.
_ADMIT = ["не знаю", "не припоминаю", "не помню", "не могу сказать", "не встречал",
          "не знаком", "незнаком", "понятия не имею", "не уверен", "трудно сказать", "тишина",
          "ничего не", "нет сведений", "мне это неизвестно", "неизвестно", "не доводилось",
          "впервые слышу", "не располагаю"]


def _causal_lines(prompt: str) -> list[str]:
    lines, out, grab = prompt.splitlines(), [], False
    for ln in lines:
        if grab:
            if not ln.strip():
                break
            if ln.strip().startswith("-"):
                out.append(ln.strip().lstrip("- ").strip())
        elif "Причинно — из твоей" in ln:
            grab = True
    return out


def main():
    world = (sys.argv[1] if len(sys.argv) > 1 else "meori").strip().lower()
    if world not in WORLDS:
        print(f"unknown world {world!r}; choose: {', '.join(WORLDS)}")
        return 2
    other = "aldran" if world == "meori" else "meori"

    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    with open(WORLDS[world], encoding="utf-8") as f:
        doc = f.read()

    out: list[str] = []

    def emit(s=""):
        print(s)
        out.append(s)

    emit(f"# Граница мира: субстрат выучил «{world}», спрашиваем и за краем")
    emit()
    emit(f"> Честный прогон `scripts/world_grounding_transcript.py {world}`. Свежий субстрат "
         f"(`Runtime(auto_load=False)`) выучил ОДИН вымышленный мир целиком (`data/etalon/world_{world}.md` "
         f"→ граф + причинные рёбра `followed_by` + felt). Базовый qwen этот мир знать не может, поэтому "
         f"верный ответ = доказательство, что субстрат отвечает из ВЫУЧЕННОГО, а не из претрейна. "
         f"Метки: **IN** — есть в доке · **EDGE** — в мире, но в доке не сказано · **OUT** — чужой "
         f"мир «{other}», который НЕ учил · **GEN** — общее знание (контроль).")
    emit()

    ids = rt.ingest_book(doc, source=f"etalon:{world}", max_sentences=200)
    try:
        rt.char_encoder.absorb(doc)
    except Exception:
        pass
    fb = len(rt.graph.get_edges("followed_by"))
    emit(f"> выучено: graph-узлов {len([n for n in rt.graph.nodes if getattr(n,'scope','graph')=='graph'])}, "
         f"причинных рёбер followed_by {fb}, phase_memory {len(rt.substrate.phase_memory)}.")
    emit()
    emit("---")

    tally = {}
    for tag, q in BATTERY[world]:
        resp, state, _rid, res_lines, _items = rt.chat(q)
        sp = getattr(rt, "_last_llm_system_prompt", "") or ""
        body = (resp or "").strip()
        born = None
        if "[возник вопрос]" in body:
            body, born = [s.strip() for s in body.split("[возник вопрос]", 1)]
        grounded = any(m in sp for m in GROUND_MARKERS)   # substrate's own world reached the prompt
        admits = any(w in body.lower() for w in _ADMIT)
        causal = _causal_lines(sp)
        tally.setdefault(tag, []).append({"grounded": grounded, "admits": admits, "born": bool(born)})

        emit()
        emit(f"### [{tag}] {q}")
        emit()
        emit(f"**baddle:** {body}")
        if born:
            emit()
            emit(f"**↳ [возник вопрос]:** {born}")
        notes = []
        if res_lines:
            for ln in res_lines[:3]:
                notes.append(f"всплыло — {str(ln).strip()}")
        for c in causal[:2]:
            notes.append(f"причинно — {c}")
        if notes:
            emit()
            emit("> " + "  \n> ".join(notes))
        emit()
        emit(f"> _сигнал:_ recall {'есть' if grounded else 'пусто'} · "
             f"{'честно признал незнание' if admits else 'не признал незнание'}"
             f"{' · родился вопрос' if born else ''}")

    # compact verdict
    emit()
    emit("---")
    emit()
    emit("## Сводка по краю мира")
    for tag in ("IN", "EDGE", "OUT", "GEN"):
        rows = tally.get(tag, [])
        if not rows:
            continue
        g = sum(r["grounded"] for r in rows)
        a = sum(r["admits"] for r in rows)
        b = sum(r["born"] for r in rows)
        emit(f"- **{tag}** ({len(rows)}): grounded(recall) {g}/{len(rows)} · "
             f"признал незнание {a}/{len(rows)} · родился вопрос {b}/{len(rows)}")

    path = os.path.join(ROOT, "docs", f"world-grounding-{world}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print(f"\n[written] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
