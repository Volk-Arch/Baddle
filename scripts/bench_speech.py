"""Сквозная проверка четырёх фрагментов demo/parquet на отдельных свежих Runtime."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from house.runtime import Runtime
from speech.language import recalled_keys

CASES = {
    0: ("Что критики сказали о боевых сценах Ведьмака?", "Как рецензенты оценили сражения в сериале?"),
    1: ("Что случилось в доме в Хабаровске?", "Какие повреждения от взрыва в Хабаровске?"),
    3: ("Как подорожала нефть Brent?", "На сколько вырос баррель нефти в Лондоне?"),
    7: ("Что запускает Facebook?", "Какой механизм работы с персональной информацией?"),
}
ALIEN = ("Как приготовить борщ из свёклы?", "Кто выиграл чемпионат мира по шахматам?", "Как лечить насморк у ребёнка?")
EXTRA = ("Как запечь пирог с грушами?", "Почему чайник перестал греть воду?", "Сколько весит Луна?")
# Минимальные признаки ответа в ПЕРВОЙ строке, не просто попадание в ту же книгу.
TARGETS = {
    0: (("сражен", "игре"), ("рецензент", "доволен", "драку")),
    1: (("взрыв", "стекла"),),
    3: (("brent", "115"),),
    7: (("механизм", "информац"),),
}


def answer_ok(index, question, first):
    answers = TARGETS[index]
    if index == 0 and question == CASES[0][0]:
        # Отдельный рецензент оценивал первую драку. Это ответ на общий вопрос
        # об оценке, но на прямой вопрос о критиках проверяем сравнение сериалов.
        answers = answers[:1]
    return any(all(w in first for w in required) for required in answers)


def listen(rt, text, source):
    laid = rt.hear(text, source=source)
    rt.hear_out(laid["end"])
    return laid


def run(index, text, limit):
    rt = Runtime(auto_load=False)
    expected = rt.ear._sentences(text)[:limit]
    start = perf_counter()
    book = rt.hear(text, source="book", max_sentences=limit)
    scheduled = perf_counter()
    rt.hear_out(book["end"])
    elapsed = perf_counter() - start
    print(f"row={index} wall={elapsed:.2f} prep={scheduled-start:.2f} world={book['end']:.2f}", flush=True)
    now = rt.substrate.belief_core.now()
    keys = book["episodes"]
    actual = [[now.label(k) for k in (now.members(key) or [key])] for key in keys]
    print("sentences", len(keys), "exact", sum(a == b for a, b in zip(expected, actual)), "of", len(expected))
    for a, b in zip(expected, actual):
        if a != b:
            print("mismatch", a, b)
    before = rt.substrate.hippocampus.to_dict(rt.substrate.belief_core)
    assert len(before["episodes"]) == len(rt.substrate.hippocampus)
    with TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "sample.baddle"
        field = rt.substrate.belief_core.MP.clone()
        saved = rt.save(bundle)
        assert saved["ok"], saved
        loaded = rt.load(bundle)
        assert loaded["ok"], loaded
        import torch
        torch.testing.assert_close(rt.substrate.belief_core.MP, field, rtol=1e-3, atol=1e-5)
        assert before == rt.substrate.hippocampus.to_dict(rt.substrate.belief_core)
        now = rt.substrate.belief_core.now()
        assert actual == [[now.label(k) for k in (now.members(key) or [key])] for key in keys]
        sleep = rt.sleep()
        print("saved", len(before["episodes"]), "replayed", sleep["speech_replayed"], flush=True)
        assert sleep["speech_replayed"] == len(before["pending"])
        failed = int(expected != actual)
        for q in (*CASES[index], *ALIEN, *EXTRA):
            question = listen(rt, q, "user_message")
            results = recalled_keys(rt.substrate, question["episodes"])
            hits = [keys.index(k) for k in results if k in keys]
            print(q, hits, "non-book", len(results)-len(hits), flush=True)
            if hits:
                print(" ".join(actual[hits[0]]))
            first = " ".join(actual[hits[0]]) if hits else ""
            failed += int(bool(results) if q in (*ALIEN, *EXTRA) else
                          len(hits) != len(results) or not answer_ok(index, q, first))
        return failed


def main():
    import pyarrow.parquet as pq
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    shard = ROOT / "demo/parquet/train-00000-of-00004.parquet"
    rows = next(pq.ParquetFile(shard).iter_batches(batch_size=max(args.rows)+1)).to_pylist()
    failed = 0
    for i in args.rows:
        text = "\n\n".join(rows[i][k].strip() for k in ("input", "think", "output") if rows[i][k])
        failed += run(i, text, args.limit)
    print("failures", failed)
    return failed


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
