"""self_ingest — скормить субстрату его СОБСТВЕННУЮ физику (docs/*.md) как
`self_physics`: исключено из analogy-форков (никакого physics→physics
бриджинга), но живёт в RAG — холодный субстрат «знает, что он такое».

Scope (Igor, handoff tick_storm 2026-06-09): только физика/природа — IP-граница
«физика внутрь, код наружу» (protocol-vs-app § Self-ingest). RU-версия там, где
есть `.ru.md`. EXCLUDED: substrate-map · wave-recall-flow · wave-engine ·
encoders-pipeline · protocol-vs-app · substrate-autonomous-life · README
(impl/карты/мета).

Markdown чистится так же, как UI self-ingest кнопка (interaction.js
mdToParagraphs): прозу внутрь, разметку наружу.

Run (server up):  python scripts/self_ingest.py [--port 5057] [--only name[,name]]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DOCS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")

# Порядок = от «что я такое» к деталям; .ru.md там, где существует.
DOCS = [
    "how-baddle-works.md",
    "paradigm.md",
    "concepts.md",
    "cone.md",
    "diffusion-paradigm.ru.md",
    "fep-subtractive-derivation.ru.md",
    "baddle-position-paper.ru.md",
    "substrate-now.ru.md",
    "wave-paradigm.md",
    "coherence-article.md",
    "universe-as-git.md",
    "positioning.md",
    "can-baddle-develop-depression.md",
]


def _row_to_prose(m: "re.Match") -> str:
    """`| a | b | c |` → `a — b — c`. Пустые ячейки выпадают, содержимое остаётся."""
    cells = [c.strip() for c in m.group(1).split("|")]
    return " — ".join([c for c in cells if c])


def md_to_paragraphs(raw: str) -> list[str]:
    """Разметка наружу, проза внутрь: fence-маркеры, заголовки, списки, цитаты, inline-код,
    ссылки, ТАБЛИЦЫ и выделение.

    ⊗⊗ ДВЕ ДЫРЫ, НАЙДЕННЫЕ ЦАРЬ-ПРОГОНОМ. Субстрат вспоминал строку таблицы дословно — «| |
    Память (3 органа) | гиппокамп · неокортекс · кора (ниже).» — посреди ответа про костры, а
    жирное выделение доезжало до памяти звёздочками. Ни у строки таблицы, ни у `**` нет маркера
    НАЧАЛА СТРОКИ, поэтому прежние правила (заголовок · список · цитата) их не касались. Глазами
    это не видно: чистка отработала, абзацы получились — и только СОДЕРЖИМОЕ осталось разметкой.
    ⊙ Таблица не выбрасывается: в этих доках она несёт настоящее (оси химии, органы памяти), —
    строка становится прозой «ячейка — ячейка — ячейка», а строка-разделитель уходит."""
    raw = re.sub(r"^```.*$", "", raw, flags=re.M)
    out: list[str] = []
    for block in re.split(r"\n\s*\n", raw):
        block = re.sub(r"^#{1,6}\s+", "", block, flags=re.M)
        block = re.sub(r"^>\s?", "", block, flags=re.M)
        block = re.sub(r"^\s*[-*+]\s+", "", block, flags=re.M)
        block = re.sub(r"^\s*\d+\.\s+", "", block, flags=re.M)
        # ⚠ КЛАССЫ ЗДЕСЬ БЕЗ `\s`: он включает перевод строки и при `*` съедает СЛЕДУЮЩУЮ строку —
        #   заголовок таблицы слипался со строкой под ним в «рольS1». Пробел и табуляция явно.
        block = re.sub(r"^[ \t]*\|[ \t|:-]*\|[ \t]*$", "", block, flags=re.M)      # разделитель
        block = re.sub(r"^[ \t]*\|(.+)\|[ \t]*$", _row_to_prose, block, flags=re.M)  # строка таблицы
        block = re.sub(r"`([^`]+)`", r"\1", block)
        block = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", block)
        block = re.sub(r"\*\*([^*]+)\*\*", r"\1", block)                       # жирное
        block = re.sub(r"(?<!\w)__([^_]+)__(?!\w)", r"\1", block)              # оно же подчёркиванием
        block = " ".join(block.split())
        if len(block) >= 3:
            out.append(block)
    return out


def feed(base: str, name: str) -> tuple[int, float]:
    path = os.path.join(DOCS_DIR, name)
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    paras = md_to_paragraphs(raw)
    stem = re.sub(r"\.md$", "", name)
    body = json.dumps({
        "text": "\n\n".join(paras),
        "source": f"self:{stem}",
        "node_type": "self_physics",
        "max_sentences": 2000,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/api/book/feed", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    dt = time.monotonic() - t0
    if not d.get("ok"):
        raise RuntimeError(f"{name}: {d.get('error')}")
    return int(d.get("count", 0)), dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5057)
    ap.add_argument("--only", type=str, default="",
                    help="comma-list подстрок имён (например: concepts,cone)")
    args = ap.parse_args()
    base = f"http://localhost:{args.port}"
    todo = [d for d in DOCS
            if not args.only or any(s.strip() in d for s in args.only.split(","))]

    # ⊙ learning_mode ON for the whole run. Self-physics is alien-FORM to a thin
    # form-corpus (dense terms, formulas) → without it `_form_learnability` reads the
    # text as «not-yet-learnable» after ~8 fragments, so the substrate engages it
    # half-heartedly (low DA, weak felt-charge — «read flat», not owned). «Режим
    # обучения» forces form_learn=1.0: the substrate engages the unfamiliar ON PURPOSE,
    # which is exactly the intent of feeding it its OWN physics. Restored to its prior
    # value afterwards.
    prev_lm = _get_learning_mode(base)
    _set_learning_mode(base, True)
    total = 0
    t_all = time.monotonic()
    try:
        for name in todo:
            print(f"→ {name} …", flush=True)
            count, dt = feed(base, name)
            total += count
            print(f"  ✓ {count} фрагментов за {dt:.0f} s ({count / max(dt, 1e-9):.1f} фр/с)",
                  flush=True)
    finally:
        # Restore the prior value. If we couldn't read it (server down at start → None), DON'T leave it ON
        # — default to False so a half-read / interrupted run can't strand the form gate open (the alien
        # filter would stay bypassed in prod until someone notices). A hard kill still skips this finally.
        _set_learning_mode(base, prev_lm if prev_lm is not None else False)
    print(f"\nИТОГО: {total} фрагментов из {len(todo)} док(ов) "
          f"за {time.monotonic() - t_all:.0f} s (learning_mode ON)")


def _get_learning_mode(base: str) -> "bool | None":
    try:
        with urllib.request.urlopen(f"{base}/api/config", timeout=10) as r:
            return bool(json.loads(r.read().decode("utf-8")).get("learning_mode", False))
    except Exception:
        return None


def _set_learning_mode(base: str, on: bool) -> None:
    try:
        body = json.dumps({"learning_mode": bool(on)}).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/config", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


if __name__ == "__main__":
    main()
