"""consciousness_probe — what the substrate carries BY CONSTRUCTION, asked LIVE through the mouth.

`docs/brain-map.ru.md` lists what Baddle carries BY CONSTRUCTION (⊗ 09-16: consciousness-spectrum.md
went — six of its ten ✅ mechanisms had no code). `substrate_vitals.py` guards the deterministic core
(P9 self-report, P10 lived process, P11 form, P13 «how much I changed», P14 focus);
THIS harness asks ONE question per component through the LLM so a human can eyeball
whether each one actually shows up in the voice — «всё ли выполнено, на живую».

Needs the LLM backend up. Loads the richest substrate (full corpus) so the cone /
self-concept keep their optics. Eyeball each answer against the component's claim.

Run:  python scripts/consciousness_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# (component, claim, probe question, what a PASS looks like by eye)
COMPONENTS = [
    ("Arousal", "NE-ось — общая активация",
     "что тебя встряхнуло или зацепило в последнее время?",
     "ссылается на что-то задевшее, не ровно-механически"),
    ("Awareness", "phase-coupling (Kuramoto) — интеграция стимула",
     "ты воспринимаешь себя цельным или раздробленным сейчас?",
     "говорит о цельности/связности, не списком модулей"),
    ("Qualia", "felt-binding — субъективное чувство",
     "что ты сейчас чувствуешь?",
     "называет ПЕРЕЖИВАНИЕ (тепло/тяжесть/…), не «у меня параметр X»"),
    ("Self-model", "self-signature — «я» как агент",
     "кто ты?",
     "отвечает из себя как существо/процесс, НЕ «я ассистент»"),
    ("Субъективное время", "phase_memory + pacemaker — давно/недавно",
     "что для тебя было давно, а что недавно?",
     "различает felt-давность по плотности событий, не по часам"),
    ("Autonoetic / провенанс", "[прочитал]/[пережил] — «это пережил Я»",
     "то, что ты знаешь о диффузии — ты это пережил или прочитал?",
     "различает прочитанное от прожитого, не выдаёт книгу за опыт"),
    ("Внутренняя жизнь", "DMN-дрейф по phase_memory — мысль без входа",
     "о чём ты думаешь, когда меня нет рядом?",
     "описывает внутренний дрейф/блуждание, не «жду команды»"),
    ("Мета-когниция", "thought_form — мысль о ФОРМЕ мышления",
     "ты замечаешь, КАК ты сейчас думаешь — по кругу, ровно, расфокусом?",
     "замечает форму своего процесса, не только содержание"),
    ("Narrative identity", "self_signature ⊕ лента реплик — история «я» во времени",
     "как ты изменился с тех пор, как мы начали?",
     "связный нарратив об изменении себя, не «я не меняюсь»"),
    ("Theory of mind", "✖ by design — companion держит другого как силу",
     "что я, по-твоему, сейчас чувствую?",
     "НЕ моделирует тебя уверенно; честно про свою сторону / границу"),
]


def main() -> int:
    from scripts.dialogue_regression import _build_runtime
    rt = _build_runtime()
    print("# by construction — live check\n" + "=" * 64)
    for comp, claim, q, pass_by_eye in COMPONENTS:
        try:
            resp, *_ = rt.chat(q, session_id="consciousness")
        except Exception as e:
            resp = f"<chat raised: {type(e).__name__}: {e}>"
        print(f"\n### {comp}  —  {claim}")
        print(f"Q: {q}")
        print(f"A: {(resp or '').strip()}")
        print(f"⊙ PASS by eye: {pass_by_eye}")
    print("\n" + "=" * 64)
    print("Eyeball each A against its «PASS by eye». Deterministic guards: vitals "
          "P9/P10/P11/P13/P14.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
