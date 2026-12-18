"""Диагностика припоминания на сохранённой связке `demo/trained_piece.baddle` (после `train_demo_piece.py`):
  - какой канал поднимает книжные эпизоды на ВОПРОС: `surfaced` (LCA) или `attend(mode='auto')` (5-й уровень);
  - негативные контроли: чужой вопрос и вопрос без служебных слов;
  - лежит ли в памяти точный ответ («в первых рецензиях… превосходство над Игрой престолов») и всплывает ли он
    по своей же волне и по близкому смысловому ключу.
Каждый вопрос — на свежей загрузке связки (вопросы не засоряют друг друга). Отчёт: `demo/train_piece_probe.md`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from house.runtime import Runtime
from memory.core import CHUNK
from speech.language import recalled

BUNDLE = ROOT / "demo" / "trained_piece.baddle"
OUT = ROOT / "demo" / "train_piece_probe.md"

log: list[str] = []


def say(msg: str = "") -> None:
    print(msg, flush=True)
    log.append(msg)
    OUT.write_text("\n".join(log), encoding="utf-8")


def label_of(bc, k: str) -> str:
    now = bc.now()
    ws = [now.voice(m) for m in now.members(k)]
    txt = " ".join(w for w in ws if w)
    return txt[:90] if txt else str(k)


def probe(q: str) -> None:
    rt = Runtime()
    ld = rt.load(BUNDLE)
    assert ld["ok"], ld
    bc = rt.substrate.belief_core
    heard = rt.hear(q, source="user_message")
    rt.hear_out(heard["end"])
    eps = heard["episodes"]
    now = bc.now()
    waves = [np.exp(1j * now.phases(k)) for k in eps if now.key(k) is not None]
    say(f"### Вопрос: {q}")
    say()
    if not waves:
        say("(волн вопроса нет)")
        say()
        return
    q_sum = np.sum(waves, axis=0)
    besides = [k for k in eps if k not in set(heard.get("matched", ()))]
    surf = bc.surfaced(q_sum, 1, besides)
    att = bc.attend(q_sum, area=CHUNK, mode="auto", top_k=6)
    say(f"- `surfaced` (LCA-припоминание): {len(surf)}")
    for k, v in surf:
        say(f"    - {v:.3f} · {label_of(bc, k)}")
    if att["abstain"] or not att["weights"]:
        say(f"- `attend(auto)`: отказ (abstain={att['abstain']})")
    else:
        say(f"- `attend(auto)`: {len(att['weights'])}, visibility={att['visibility']:.3f}")
        for k, v in att["weights"]:
            say(f"    - {v:.3f} · {label_of(bc, k)}")
    lines = recalled(rt.substrate, eps, keep_known=set(heard.get("matched", ())))
    say(f"- `recalled` (итог для рта): {len(lines)}")
    for ln in lines:
        say(f"    {ln.strip()}")
    say()


def main() -> None:
    say("# Диагностика припоминания на обученной связке (строка 0 demo/parquet)")
    say()
    probe("Что кинокритики написали о сериале Ведьмак?")
    probe("Как приготовить борщ из свёклы?")
    probe("Квантовая запутанность фотонов")
    probe("Рецензии критиков: превосходство Ведьмака над Игрой престолов")

    say("### Точный ответ в памяти и его волна как ключ")
    say()
    rt = Runtime()
    ld = rt.load(BUNDLE)
    assert ld["ok"], ld
    bc = rt.substrate.belief_core
    now = bc.now()
    target = None
    for k in bc._row:
        if not k.startswith("chunk:"):
            continue
        txt = " ".join(w for w in (now.voice(m) for m in now.members(k)) if w)
        if "превосходство" in txt and "рецензиях" in txt:
            target = k
            say(f"Найден чанк точного ответа: `{k}` → «{txt[:120]}»")
            break
    if target is None:
        say("Чанк с «превосходство»+«рецензиях» НЕ найден среди живых сборок.")
    else:
        r = bc._row[target]
        surf = bc.surfaced(bc.Z[r].clone(), 1, [target])
        say(f"- `surfaced` по его собственной волне (без него самого): {len(surf)}")
        for k, v in surf[:6]:
            say(f"    - {v:.3f} · {label_of(bc, k)}")
        att = bc.attend(bc.Z[r].clone(), area=CHUNK, mode="auto", top_k=6)
        if att["abstain"] or not att["weights"]:
            say(f"- `attend(auto)` по его волне: отказ (abstain={att['abstain']})")
        else:
            say(f"- `attend(auto)` по его волне: {len(att['weights'])}")
            for k, v in att["weights"]:
                say(f"    - {v:.3f} · {label_of(bc, k)}")
    say()


if __name__ == "__main__":
    main()
