"""book_felt_probe — emotion RE-EVOKED by resonance (Igor's «прожитое»).

A fragment's charge is not computed — it is the affect re-awakened by resonance
with the substrate's felt-bound memories (limbic association). Seed a REALISTIC mix
(a mundane «bulk» + a few charged fire/joy memories) so the substrate-relative
outlier bar (adaptive_resonance_threshold) can engage, then probe fragments: «огонь»
re-evokes the negative, «смех» the positive, a mundane line ~nothing. Pure wave, no
LLM. Bootstrap-honest: a substrate with no charged memories stays flat.

Run: BADDLE_TEXT_ENCODER=api python scripts/book_felt_probe.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

print("constructing runtime…", flush=True)
import numpy as np

from adapters.phase_text import TEXT_PHASE_DIM, PhaseTextAdapter
from api.runtime import Runtime

rt = Runtime(auto_load=False)
adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM)
print(f"runtime up; encoder={type(rt.text_encoder).__name__}; seeding…", flush=True)


def _enc(text: str) -> np.ndarray:
    return np.asarray(adapter.encode(text, rt.text_encoder), dtype=float) % (2 * np.pi)


NEUTRAL = [
    "Стол был сделан из дерева.", "На полке стояла синяя ваза.",
    "В комнате было три стула и одно окно.", "Я положил карандаш на стол.",
    "Чайник стоял на плите.", "За окном проехала машина.",
    "Книга лежала на полке.", "Стены были выкрашены в серый цвет.",
    "На кухне горел свет.", "Часы показывали полдень.",
    "Дверь была приоткрыта.", "Ковёр лежал на полу.",
    "Шкаф стоял в углу.", "Лампа давала тусклый свет.",
]
FIRE = [
    "Был пожар, дым ел глаза, я задыхался, было страшно.",
    "Огонь охватил комнату, я не мог выбраться.",
    "Она кричала от боли, кровь была повсюду.",
    "Я почувствовал ужас, когда понял, что не спасу его.",
]
JOY = [
    "Мы смеялись до слёз, было тепло и радостно.",
    "Я обнял её, и счастье переполняло меня.",
    "Дети играли на солнце, всем было весело.",
    "Это был лучший день, я был полон радости.",
]
for grp, val in [(NEUTRAL, 0.0), (FIRE, -0.8), (JOY, +0.8)]:
    for t in grp:
        rt.substrate.phase_memory.add(_enc(t), ts=0.0, context={
            "text": t, "source": "lived_seed", "valence": val,
            "state_phases": [0.0] * 7,
        })
print(f"  seeded {len(NEUTRAL)} neutral + {len(FIRE)} fire + {len(JOY)} joy", flush=True)

print("\nRE-EVOKED affect (resonance with the seeded ground):")
PROBES = [
    ("FIRE   ", "Она закричала от ужаса, огонь рванулся к ней сквозь дым."),
    ("JOY    ", "Я был счастлив, мы обнимались и смеялись от радости."),
    ("NEUTRAL", "На письменном столе лежала металлическая линейка."),
]
for label, frag in PROBES:
    ev_val, ev_int = rt._evoked_affect(_enc(frag))
    verdict = ("→ negative ✓" if label.strip() == "FIRE" and ev_val < -0.1 else
               "→ positive ✓" if label.strip() == "JOY" and ev_val > 0.1 else
               "→ flat ✓" if label.strip() == "NEUTRAL" and abs(ev_val) < 0.1 else
               "→ ✗")
    print(f"  [{label}] valence={ev_val:+.3f}  intensity={ev_int:.3f}   {verdict}")
