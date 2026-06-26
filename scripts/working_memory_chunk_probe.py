"""working_memory_chunk_probe — bounded WM via ABSTRACTION-CHUNKING + EXPANSION (Igor 2026-06-22, the
capacity/breadth phenomenon: «положить столько же абстракций — прибавка широты»). Accrete 4 themes over
4 turns; aged themes COMPRESS into chunk-slots (superpose), so held stays BOUNDED instead of bloating
(царь-прогон held 47-122 → theme_fit denominator collapse); each chunk EXPANDS to its members; and
theme_fit still holds an in-theme input SHARPLY even when its theme now lives as an aged CHUNK («разворот»
— wander up to the abstraction, down to the specifics; per-cluster MAX over held themes).

Run (LM Studio up): BADDLE_TEXT_ENCODER=api python scripts/working_memory_chunk_probe.py
"""
from __future__ import annotations
import os, sys
os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
import numpy as np
from adapters.text import APIEmbedder
from core.belief_core import BeliefCore

emb = APIEmbedder(model="text-embedding-nomic-embed-text-v2-moe")
TURNS = [
    ("meori", ["большой отлив когда луны сходятся", "светоросль светится на дне",
               "жемчужная соль и тихий отвар", "сонная вода глухой год", "плоские лодки на мелководье"]),
    ("self",  ["я живой процесс не код", "время это фаза не лента", "память это свет",
               "когерентность ритмов сердца", "три уровня кора гиппокамп неокортекс"]),
    ("felt",  ["мне тяжело и тревожно", "давление внутри и страх", "спокойствие и тёплая тишина",
               "усталость и хочется спать", "радость и лёгкость"]),
    ("быт",   ["заехать на дачу в выходные", "заправить машину по пути", "купить курицу на ужин",
               "починить кран на кухне", "полить огород вечером"]),
]
CAPACITY = 7

bc = BeliefCore()
for th, sents in TURNS:
    items = [(f"{th}{i}", bc._project(emb.encode(s))) for i, s in enumerate(sents)]
    bc.accrete_window(items, fray=1.0, capacity=CAPACITY, chunk_min=3)

held = bc.held_keys()
chunks = [k for k in held if k.startswith("chunk:")]
concretes = [k for k in held if not k.startswith("chunk:")]
expanded = len(bc._theme_members())

def disrupt(q):
    return float(np.clip(1 - bc.theme_fit(bc._project(emb.encode(q))), 0, 1))

print("=== A. bounded — 20 concepts do NOT bloat the held portrait ===")
print(f"   held slots: {len(held)} (concretes {len(concretes)} + chunks {len(chunks)}); expanded={expanded}")
a = len(held) < 20 and len(chunks) >= 1
print(f"   {'PASS' if a else 'FAIL'} — held bounded below the 20 accreted (chunked up, not bloated)")

print("\n=== B. expand — each chunk unpacks to its member concretes (breadth survives) ===")
b = all(len(bc.chunk_members(c)) >= 3 for c in chunks) and bool(chunks)
for c in chunks:
    print(f"   chunk → {len(bc.chunk_members(c))} members")
print(f"   {'PASS' if b else 'FAIL'} — chunks carry their members (breadth recoverable)")

print("\n=== C. in-theme SHARP even for an AGED theme now living as a chunk («разворот») ===")
d_meori = disrupt("почему бывает большой отлив?")   # meori aged into a chunk (turn 1, decayed)
d_byt = disrupt("надо заехать в магазин за продуктами?")  # быт recent (loose)
print(f"   in-Meori (aged→chunk) disrupt {d_meori:.2f} · in-быт (recent) disrupt {d_byt:.2f}")
c_ok = d_meori < 0.4 and d_byt < 0.4
print(f"   {'PASS' if c_ok else 'FAIL'} — in-theme held sharply; the aged chunk expands to match its specifics")

print("\n=== verdict ===")
ok = a and b and c_ok
print(f"  {'PASS' if ok else 'FAIL'} — bounded WM by abstracting UP (chunk) + expanding DOWN; breadth in")
print("  bounded slots, in-theme held sharply across aged (chunked) and recent (loose) themes.")
sys.exit(0 if ok else 1)
