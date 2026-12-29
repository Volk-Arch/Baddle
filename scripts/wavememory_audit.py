"""Audit recall@1 and recall@3 without rewriting WaveMemory's experiment logs."""
import argparse
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch


def measure(module, mode, pool=60, length=8, total=40):
    cls = module.HolographicMemory
    recall = cls.recall
    rows = []

    def probe(mem, cue, **kwargs):
        if mode != "original":
            kwargs["reconsolidate"] = False
        if mode == "catalogue" and not rows:
            # Only the test object's in-memory association and order sums.
            mem._assoc_tot.fill(0)
            mem._dir_tot.fill(0)
            mem._power_cache = None
        hits = recall(mem, cue, **kwargs)
        # The original driver walks each episode once per condition, in insert order.
        expected = mem._items[len(rows) % total].text
        assert expected.split()[0] == cue.split()[0]
        words = cue.split()
        rank = next((i + 1 for i, x in enumerate(hits) if x["text"] == expected), 0)
        rows.append((words, rank))
        return hits

    with patch.object(cls, "recall", probe):
        if total == 30:
            module.idea4(io.StringIO())
            conditions = [(k, 0) for k in (1, 2, 3, 4, 6)]
        else:
            module.run_case(io.StringIO(), pool, total, length)
            conditions = [(k, j) for k in (1, 2, 3, length) for j in (0, 2, 4)]
    assert len(rows) == total * len(conditions)
    stats = []
    for i, (k, noise) in enumerate(conditions):
        block = rows[i*total:(i+1)*total]
        assert all(len(words) == k + noise for words, _ in block)
        stats.append(dict(words=k, noise=noise, count=total,
                          distinct=len({tuple(text) for text, _ in block}),
                          top1=sum(rank == 1 for _, rank in block),
                          top3=sum(rank > 0 for _, rank in block)))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve()))
    from experiments import five_ideas, hologram_deep
    report = {}
    for mode in ("original", "frozen", "catalogue"):
        report[mode] = {
            "six": measure(five_ideas, mode, 40, 6, 30),
            "eight": measure(hologram_deep, mode),
        }
        print(mode, [(x["top1"], x["top3"]) for x in report[mode]["eight"] if not x["noise"]], flush=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
