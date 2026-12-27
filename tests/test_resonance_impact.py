"""Offline comparison fixture. Deliberately no brain, GPU or saved research data."""
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.resonance_impact import ACTIVE, CASES, RECALL, RUNS, compare


def reading(visual=0., outlet=0., without=0.):
    return dict(visual=visual, outlet=outlet, without=without, effect=outlet-without,
                fresh=outlet/2, fresh_effect=(outlet-without)/2)


def archive(folder, seeds, changed=False):
    folder.mkdir()
    for name in RUNS:
        recall = name == "recall"
        cases = (*CASES, "absent") if recall else CASES
        trials = []
        for seed, wiring, side, case in product(range(seeds), (-1, 1), (-1, 1), cases):
            active = case == "interrupted"
            # Improve retention and weaken cue-based recall. Keep separate.
            gain = (seed+1) if (active and changed) else 0
            held = reading(float(active) + gain, .25 if gain else .25*wiring, .125*wiring)
            if recall:
                trace = dict(zip(RECALL, (held, reading(), reading(), reading(-gain))))
                pulse = {}
            else:
                trace = dict(zip(ACTIVE, (reading(), held, held, held)))
                pulse = dict(predicted=1., observed=float(not active), error=float(active))
            trials.append(dict(seed=seed, wiring=wiring, side=side, case=case, trace=trace, **pulse))
        meta = dict(groups=4*seeds, cue_s=.3) if recall else dict(
            triplets=4*seeds, passive=name == "passive", distractor_s=.3)
        data = dict(seeds=seeds, cycles=0 if name == "cold" else 8, delay_s=1.5,
                    summary={}, trials=trials[::-1] if changed else trials, **meta)
        (folder / (name + ".json")).write_text(json.dumps(data), encoding="utf-8")


class ResonanceImpactTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.old, self.new = (Path(temp.name) / name for name in ("old", "new"))
        archive(self.old, 2)
        archive(self.new, 2, changed=True)

    def test_permuted_pairs_keep_retention_and_recall_separate(self):
        report = compare(self.old, self.new)
        self.assertEqual(report["matched"], 8)
        self.assertEqual(report["wiring_pairs"], 4)
        delayed = report["results"]["trained"]["delayed"]
        gap = delayed["visual"]["interrupted_minus_complete"]
        self.assertEqual(gap["change_by_seed"], [1., 2.])
        self.assertEqual(gap["increased"], 8)
        self.assertEqual(gap["new"]["mean"], 2.5)
        self.assertEqual(delayed["effect"]["interrupted"]["new"]["mean"], .25)
        self.assertEqual(delayed["outlet"]["interrupted"]["old"]["rms"], .25)
        self.assertEqual(delayed["direction"]["old"]["both_wirings"]["outlet"], 0)
        self.assertEqual(delayed["direction"]["new"]["both_wirings"]["outlet"], 4)
        self.assertEqual(delayed["direction"]["new"]["towards"], 4)
        self.assertEqual(delayed["direction"]["new"]["away"], 0)
        wake = report["results"]["recall"]
        self.assertEqual(wake["reset"]["direction"]["new"]["silent"], 8)
        self.assertEqual(wake["recall"]["visual"]["interrupted_minus_absent"]["decreased"], 8)

    def test_explicit_seed_prefix_only(self):
        large = self.new.parent / "large"
        archive(large, 3)
        with self.assertRaisesRegex(ValueError, "Different protocols"):
            compare(large, self.new)
        with self.assertRaisesRegex(ValueError, "seed prefix"):
            compare(large, self.new, 3)
        sub = compare(large, self.new, 1)
        self.assertEqual(sub["matched"], 4)
        self.assertEqual(sub["results"]["cold"]["delayed"]["visual"]["interrupted"]["change_by_seed"], [1.])

    def damaged(self, name, change):
        path = self.new / (name + ".json")
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        change(data)
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ValueError):
            compare(self.old, self.new)
        path.write_text(raw, encoding="utf-8")

    def test_damaged_or_unmatched_histories_are_rejected(self):
        self.damaged("trained", lambda d: d["trials"].pop())
        self.damaged("cold", lambda d: d["trials"].append(d["trials"][0]))
        self.damaged("cold", lambda d: d.update(cycles=4))
        self.damaged("passive", lambda d: d.update(delay_s=1.))
        self.damaged("passive", lambda d: d["trials"][0].update(error=-1.))
        self.damaged("trained", lambda d: d["trials"][0]["trace"]["before"].update(visual=9.))
        self.damaged("trained", lambda d: d["trials"][0]["trace"]["after"].update(outlet=.9))
        self.damaged("trained", lambda d: d["trials"][0].update(observed=0.))
        self.damaged("recall", lambda d: d["trials"][-1]["trace"]["held"].update(visual=8.))
        self.damaged("recall", lambda d: d["trials"][0]["trace"]["reset"].update(visual=.1))
        self.damaged("recall", lambda d: d["trials"][0]["trace"]["recall"].update(fresh=float("nan")))
