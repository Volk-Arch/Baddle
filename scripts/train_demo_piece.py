"""Эксперимент (не доработка системы): обучить ОДИН кусочек датасета `demo/parquet` на свежем мозге
и проверить, что выучилось. Всё через публичные двери `Runtime`:

  1. свежий `Runtime()` (без пресета);
  2. контрольные вопросы ДО обучения (контентные + заведомо чужой) — что всплывает на пустом мозге;
  3. кусочек (одна строка датасета: input ⊕ think ⊕ output) звучит книгой (`rt.hear(source="book")`),
     мир проживает его время (`rt.hear_out`);
  4. те же вопросы СРАЗУ после чтения;
  5. одна ночь консолидации (`rt.sleep()`, Benna–Fusi) и те же вопросы после сна;
  6. сохранение связки `.baddle` → загрузка в чистый `Runtime` → вопрос после рестарта;
  7. безтекстовое чтение выученного: IPA-фонемы из кристалла `MC_ph` (`cortex.decode_phonemes`).

Отчёт пишется в `demo/train_piece_report.md` (папка demo gitignore-ится, как и сам датасет).
Запуск: `.venv\\Scripts\\python.exe scripts\\train_demo_piece.py [--row N] [--shard K] [--no-sleep]`
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq

# консоль Windows (cp1251) не печатает «≈» и т.п. — отчёт и stdout в UTF-8
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from house.runtime import Runtime
from speech.language import recalled

_WORD_RE = re.compile(r"[а-яёa-z0-9]+(?:-[а-яёa-z0-9]+)*", re.IGNORECASE)


def words_of(text: str) -> set:
    return {w.lower() for w in _WORD_RE.findall(text or "")}


def ask(rt: Runtime, q: str) -> list:
    """Вопрос как в живом разговоре: дверь текста → прожить → припоминание волной (без рта/LLM)."""
    heard = rt.hear(q, source="user_message")
    rt.hear_out(heard["end"])
    return recalled(rt.substrate, heard["episodes"], keep_known=set(heard.get("matched", ())))


def stats(rt: Runtime) -> dict:
    bc = rt.substrate.belief_core
    return {
        "assemblies": bc._m,
        "words": sum(1 for k in bc._row if k.startswith("слово:")),
        "chunks": sum(1 for k in bc._row if k.startswith("chunk:")),
        "episodes_hc": len(rt.substrate.hippocampus),
        "ear_codes": len(rt.ear._codes),
        "cortex_phonemes": len(rt.cortex.phonemes),
    }


def hits(lines: list, train_words: set, q_words: set) -> int:
    """Строки припоминания, несущие ≥2 слов выученного текста (не слов самого вопроса)."""
    target = train_words - q_words
    n = 0
    for ln in lines:
        body = ln.split("—", 1)[-1]
        if len(words_of(body) & target) >= 2:
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--no-sleep", action="store_true")
    args = ap.parse_args()

    shard = ROOT / "demo" / "parquet" / f"train-{args.shard:05d}-of-00004.parquet"
    rows = pq.read_table(shard).to_pylist()
    row = rows[args.row]
    text = (row["input"] or "").strip()
    if (row.get("think") or "").strip():
        text += "\n\n" + row["think"].strip()
    text += "\n\n" + (row["output"] or "").strip()
    train_words = words_of(text)

    out_md = ROOT / "demo" / "train_piece_report.md"
    log: list[str] = []

    def say(msg: str = "") -> None:
        print(msg, flush=True)
        log.append(msg)
        out_md.write_text("\n".join(log), encoding="utf-8")

    say(f"# Обучение одного кусочка demo/parquet — строка {args.row} (шард {args.shard})")
    say()
    say(f"Файл: `{shard.name}`, всего строк в шарде: {len(rows)}")
    say()
    say("## Кусочек датасета (как звучал книгой)")
    say()
    say("```text")
    say(text)
    say("```")
    say()
    say(f"Слов в кусочке (уникальных): {len(train_words)}")
    say()

    t0 = time.perf_counter()
    rt = Runtime()
    say(f"Свежий мозг рождён за {time.perf_counter() - t0:.1f} с: {stats(rt)}")
    say()

    content_qs = [
        "Что кинокритики написали о сериале Ведьмак?",
        "Какой сериал Netflix сравнивали с Игрой престолов?",
    ]
    alien_q = "Как приготовить борщ из свёклы?"
    qs = content_qs + [alien_q]

    say("## 1. Контроль ДО обучения (свежий мозг)")
    say()
    base = {}
    for q in qs:
        t = time.perf_counter()
        lines = ask(rt, q)
        base[q] = lines
        say(f"**Вопрос:** {q}  ({time.perf_counter() - t:.1f} с)")
        say()
        if lines:
            for ln in lines:
                say(f"    {ln.strip()}")
        else:
            say("    (ничего не всплыло)")
        say()

    say("## 2. Обучение: кусочек звучит книгой")
    say()
    t = time.perf_counter()
    heard = rt.hear(text, source="book")
    t_read = time.perf_counter() - t
    t = time.perf_counter()
    rt.hear_out(heard["end"])
    t_live = time.perf_counter() - t
    say(f"Дверь текста (ухо учит слова у рта): {t_read:.1f} с; предложений: {heard['sentences']}, "
        f"эпизодов: {len(heard['episodes'])}, звучало до t={heard['end']:.1f} с мира")
    say(f"Мир прожил это время: {t_live:.1f} с_wall (≈{t_live / max(heard['end'], 1e-9):.2f} с_wall на 1 с мира)")
    say(f"Состояние после чтения: {stats(rt)}")
    bundle = ROOT / "demo" / "trained_piece.baddle"
    t = time.perf_counter()
    sv = rt.save(bundle)
    say(f"Связка сохранена СРАЗУ после чтения (до вопросов и сна): ok={sv['ok']}, "
        f"{sv.get('bytes', 0) / 1e6:.2f} МБ, {time.perf_counter() - t:.1f} с → `{bundle}`")
    say()

    say("## 3. Те же вопросы СРАЗУ после чтения")
    say()
    after_read = {}
    for q in qs:
        t = time.perf_counter()
        lines = ask(rt, q)
        after_read[q] = lines
        say(f"**Вопрос:** {q}  ({time.perf_counter() - t:.1f} с)  · строк с ≥2 словами кусочка: "
            f"{hits(lines, train_words, words_of(q))}")
        say()
        if lines:
            for ln in lines:
                say(f"    {ln.strip()}")
        else:
            say("    (ничего не всплыло)")
        say()

    if not args.no_sleep:
        say("## 4. Одна ночь консолидации (Benna–Fusi)")
        say()
        t = time.perf_counter()
        sl = rt.sleep()
        say(f"Сон: {time.perf_counter() - t:.1f} с_wall, давление до сна: {sl['pressure']:.3f}, "
            f"эпизодов вещей проиграно: {sl['replayed']}")
        say(f"Состояние после сна: {stats(rt)}")
        say()
        say("## 5. Те же вопросы ПОСЛЕ сна")
        say()
        after_sleep = {}
        for q in qs:
            t = time.perf_counter()
            lines = ask(rt, q)
            after_sleep[q] = lines
            say(f"**Вопрос:** {q}  ({time.perf_counter() - t:.1f} с)  · строк с ≥2 словами кусочка: "
                f"{hits(lines, train_words, words_of(q))}")
            say()
            if lines:
                for ln in lines:
                    say(f"    {ln.strip()}")
            else:
                say("    (ничего не всплыло)")
            say()
    else:
        after_sleep = after_read

    say("## 6. Загрузка связки (состояние сразу после чтения) в чистый мозг")
    say()
    t = time.perf_counter()
    rt2 = Runtime()
    ld = rt2.load(bundle)
    say(f"Загружено в чистый Runtime: ok={ld['ok']}, err={ld.get('error')}, {time.perf_counter() - t:.1f} с")
    say(f"Состояние после загрузки: {stats(rt2)}")
    say()
    q = content_qs[0]
    lines2 = ask(rt2, q)
    say(f"**Вопрос после рестарта:** {q}  · строк с ≥2 словами кусочка: {hits(lines2, train_words, words_of(q))}")
    say()
    if lines2:
        for ln in lines2:
            say(f"    {ln.strip()}")
    else:
        say("    (ничего не всплыло)")
    say()

    say("## 7. Безтекстовое чтение выученного (фонемы из кристалла MC_ph)")
    say()
    bc = rt.substrate.belief_core
    shown = 0
    for k in list(bc._row):
        if not k.startswith("слово:") or shown >= 8:
            continue
        ipa = rt.cortex.decode_phonemes(bc.Z[bc._row[k]])
        if ipa:
            say(f"- `{k}` → /{ipa}/")
            shown += 1
    if shown == 0:
        say("(фонемных следов в MC_ph нет)")
    say()

    say("## Итог (автоматически)")
    say()
    for stage, res in (("до обучения", base), ("после чтения", after_read), ("после сна", after_sleep)):
        for q in content_qs:
            say(f"- {stage} · «{q}» → строк: {len(res[q])}, из них с ≥2 словами кусочка: "
                f"{hits(res[q], train_words, words_of(q))}")
    say(f"- негативный контроль «{alien_q}» → строк после чтения: {len(after_read[alien_q])}, "
        f"после сна: {len(after_sleep[alien_q])}")
    say(f"- после рестарта связки: строк {len(lines2)}, из них с ≥2 словами кусочка: "
        f"{hits(lines2, train_words, words_of(q))}")
    say()
    say(f"Полное время эксперимента: {time.perf_counter() - t0:.1f} с")


if __name__ == "__main__":
    main()
