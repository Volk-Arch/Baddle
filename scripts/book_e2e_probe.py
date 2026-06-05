"""book_e2e_probe — does «прожитое» fire on the REAL book?

Seed a substrate with emotional GROUND (lived fear / loss / love / joy + mundane),
then run real paragraphs of «Бывшие. Папина копия» through `_evoked_affect`. The
genuinely intense lines (огонь, любил, потеря) should re-evoke charge; descriptive
lines should stay flat. This is the bootstrap-honest end-to-end: the substrate feels
the book through what it has lived.

Run: BADDLE_TEXT_ENCODER=api python scripts/book_e2e_probe.py [n_paragraphs]
"""

from __future__ import annotations

import glob
import os
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

print("constructing runtime…", flush=True)
import numpy as np

from adapters.phase_text import TEXT_PHASE_DIM, PhaseTextAdapter
from api.runtime import Runtime

N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
rt = Runtime(auto_load=False)
adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM)
print(f"runtime up; encoder={type(rt.text_encoder).__name__}; seeding ground…", flush=True)


def _enc(text: str) -> np.ndarray:
    return np.asarray(adapter.encode(text, rt.text_encoder), dtype=float) % (2 * np.pi)


# Lived emotional GROUND — themes the book touches (fear / loss / love / joy) + bulk.
GROUND = [
    ("Был пожар, дым ел глаза, я задыхался, было очень страшно.", -0.8),
    ("Огонь охватил всё вокруг, я не мог выбраться, ужас сковал меня.", -0.8),
    ("Я потерял того, кого любил больше жизни, и пустота была невыносима.", -0.8),
    ("Её больше нет, и горе раздавило меня изнутри.", -0.8),
    ("Я держал её на руках, и сердце разрывалось от нежности и любви.", +0.7),
    ("Ребёнок доверчиво прижался ко мне, и стало тепло на душе.", +0.6),
    ("Мы смеялись до слёз, я был счастлив как никогда.", +0.8),
]
MUNDANE = [
    "Стол был сделан из дерева.", "На полке стояла синяя ваза.",
    "В комнате было три стула и одно окно.", "Чайник стоял на плите.",
    "За окном проехала машина.", "Книга лежала на полке.",
    "Стены были серыми.", "Часы показывали полдень.",
    "Дверь была приоткрыта.", "Лампа давала тусклый свет.",
]
for t, v in GROUND:
    rt.substrate.phase_memory.add(_enc(t), ts=0.0, context={
        "text": t, "source": "lived_seed", "valence": v, "state_phases": [0.0] * 7})
for t in MUNDANE:
    rt.substrate.phase_memory.add(_enc(t), ts=0.0, context={
        "text": t, "source": "lived_seed", "valence": 0.0, "state_phases": [0.0] * 7})
print(f"  seeded {len(GROUND)} charged + {len(MUNDANE)} mundane", flush=True)

# Real paragraphs from the fb2.
NS = "{http://www.gribuser.ru/xml/fictionbook/2.0}"
path = (glob.glob("book/*.fb2") or [None])[0]
if not path:
    print("no fb2 in book/"); sys.exit(0)
root = ET.parse(path).getroot()
paras = []
for body in root.iter(NS + "body"):
    for p in body.iter(NS + "p"):
        t = " ".join("".join(p.itertext()).split())
        if len(t) >= 12:
            paras.append(t)
paras = paras[:N]
print(f"\nbook: {os.path.basename(path)} — first {len(paras)} paragraphs through _evoked_affect:\n")

for t in paras:
    ev_val, ev_int = rt._evoked_affect(_enc(t))
    mark = "🔥" if ev_val < -0.15 else "💛" if ev_val > 0.15 else "·"
    print(f"  {mark} v={ev_val:+.2f} i={ev_int:.2f}  «{t[:60]}»")
