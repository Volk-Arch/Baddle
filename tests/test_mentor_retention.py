"""Instrument tests. No real agent, Godot, TTS or GPU is needed."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import mentor_retention as measure


def synthetic(checkpoint, arms=1):
    gain = {"initial": 0., "final": 1., "after-sleep": .5}[checkpoint.stem]
    ports = measure.DUAL_PORTS if arms == 2 else measure.PORTS

    def echo(channels, stroke, change=None):
        if channels != ["room." + name for name in ports]:
            raise AssertionError("wrong ports")
        vector = np.asarray(stroke, complex)
        if change is not None:
            vector += 2j * change
        return None, SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: gain * vector))

    core = SimpleNamespace(seed=42, n=8, _lat=SimpleNamespace(k=4), H=SimpleNamespace(device="cpu"), motor_echo=echo,
                           MM=object() if gain else None, _labels={})
    state = dict(physics=dict(ticks=60), nights=1) if gain else None
    if state and arms == 2:
        state["physics"]["arms"] = arms
    return SimpleNamespace(substrate=SimpleNamespace(belief_core=core), world_state=state), None


class MentorRetentionTests(TestCase):
    def test_signed_complex_similarity_and_scale(self):
        x = np.array([1j, -1])
        self.assertEqual(measure.compare(x, -.5*x),
                         dict(final_rms=1., after_sleep_rms=.5, cosine=-1., projection=-.5))
        self.assertEqual(measure.compare(x, 1j*x)["cosine"], 0.)
        self.assertEqual(measure.compare(x, 1j*x)["projection"], 0.)
        self.assertEqual(measure.compare(x, 2*x)["projection"], 2.)

    def test_absent_or_subfloor_signal_has_no_normalized_score(self):
        for x, y in (([0], [0]), ([0], [1]), ([1], [1e-14]), ([1e-14], [1])):
            result = measure.compare(x, y)
            self.assertIsNone(result["projection"])
            self.assertIsNone(result["cosine"])
        with self.assertRaises(ValueError):
            measure.compare([0], [np.nan])
        with self.assertRaises(ValueError):
            measure.compare([0], [0, 0])

    def test_eight_actuators_use_both_independent_modes(self):
        rt, _ = synthetic(Path("final.baddle"))
        result = measure.responses(rt.substrate.belief_core)
        np.testing.assert_equal(result["hold"], np.eye(8))
        np.testing.assert_equal(result["change"], 2j*np.eye(8))

    def test_final_body_selects_all_twelve_axes_even_for_initial_without_world(self):
        paths = {phase: Path(phase+".baddle") for phase in measure.PHASES}
        with patch.object(measure.probe, "learner", side_effect=lambda p: synthetic(p, 2)), \
                patch.object(measure.gc, "collect"):
            result = measure.motor_report(paths, 0)
        self.assertTrue(result["initial_silent"])
        self.assertIsNone(result["checkpoints"]["initial"]["ticks"])
        self.assertEqual(result["checkpoints"]["initial"]["arms"], 2)
        for mode in measure.MODES:
            ports = result[mode]["ports"]
            self.assertEqual(tuple(ports), measure.DUAL_PORTS)
            self.assertEqual(len(ports), 12)
            self.assertEqual(ports["left_grip"]["projection"], .5)
            self.assertEqual(ports["left_reach"]["cosine"], 1.)

    def test_arm_count_cannot_change_across_sleep(self):
        paths = {phase: Path(phase+".baddle") for phase in measure.PHASES}

        def changed(path):
            return synthetic(path, 1 if path.stem == "after-sleep" else 2)

        with patch.object(measure.probe, "learner", side_effect=changed), patch.object(measure.gc, "collect"):
            with self.assertRaisesRegex(ValueError, "mismatch in arms"):
                measure.motor_report(paths, 0)

    def test_initial_control_and_same_world_tick_are_required(self):
        paths = {phase: Path(phase+".baddle") for phase in measure.PHASES}
        with patch.object(measure.probe, "learner", side_effect=synthetic):
            with self.assertRaisesRegex(ValueError, "Initial control"):
                measure.motor_report(dict(paths, initial=paths["final"]), 0)

        def changed(checkpoint):
            rt, ear = synthetic(checkpoint)
            if checkpoint.stem == "after-sleep":
                rt.world_state["physics"]["ticks"] += 1
            return rt, ear

        with patch.object(measure.probe, "learner", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "World time changed"):
                measure.motor_report(paths, 0)

    def test_same_object_reversals_and_misses_are_distinct(self):
        rows = []
        answers = [("ball", "ball"), ("cube", "ball"), (None, "cube"), ("ball", "cube")]
        for idx, pair in enumerate(answers):
            for word, first in zip(measure.probe.TOYS, pair):
                rows.append(dict(speaker="s", asked=word, ball_left=idx%2 == 0, view=idx//2, first=first))
        scores = measure.scores(rows)
        self.assertEqual(scores["pairs"], dict(both_correct=1, both_reversed=1, same_object=1, incomplete=1))
        self.assertEqual((scores["correct"], scores["missed"], scores["total"]), (4, 1, 8))
        with self.assertRaises(ValueError):
            measure.scores(rows[:-1])

    def test_matching_totals_on_different_scenes_do_not_count_as_retention(self):
        gaze = {}
        for phase in measure.PHASES:
            rows = []
            for view in measure.VIEWS:
                for side in (False, True):
                    for word in measure.probe.TOYS:
                        hit = phase != "initial" and (view == "test" or side == (phase == "final"))
                        rows.append(dict(speaker="s", view=view, ball_left=side, asked=word,
                                         first=word if hit else None))
            gaze[phase] = dict(trials=rows)
        paired = measure.paired_scores(gaze, "s")
        self.assertEqual(paired["trials"]["correct_before_sleep"], 6)
        self.assertEqual(paired["trials"]["still_correct"], 4)
        self.assertEqual(paired["both_words"]["new_correct_before_sleep"], 3)
        self.assertEqual(paired["both_words"]["new_still_correct"], 2)
        gaze["initial"]["trials"].pop()
        with self.assertRaises(ValueError):
            measure.paired_scores(gaze, "s")

    def test_mm_only_does_not_need_any_media(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for phase in measure.PHASES:
                (folder/(phase+".baddle")).write_bytes(phase.encode())
            report = folder/"mm.json"
            with patch.object(measure.probe, "learner", side_effect=synthetic), \
                    patch.object(measure.probe, "inputs") as inputs, patch.object(measure.gc, "collect"):
                measure.run(folder, report, folder, mm_only=True)
                inputs.assert_not_called()
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(data["complete"])
            self.assertEqual(data["gaze"], {})

    def test_report_probes_saved_states_directly_without_teaching(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for phase in measure.PHASES:
                (folder/(phase+".baddle")).write_bytes(phase.encode())
            for toy in measure.probe.TOYS:
                for view in measure.VIEWS:
                    (folder/f"{toy}_{view}.png").write_bytes(b"image")
                for speaker in measure.probe.SPEAKERS:
                    (folder/f"{speaker}_{toy}.wav").write_bytes(b"voice")
            images = {v: [np.full((52, 52, 3), i, dtype=np.uint8) for i in (60, 120)] for v in measure.VIEWS}
            sounds = {s: [np.ones(4), np.ones(4)] for s in measure.probe.SPEAKERS}
            report = folder/"report.json"
            with patch.object(measure.probe, "learner", side_effect=synthetic), \
                    patch.object(measure.probe, "inputs", return_value=(images, sounds)), \
                    patch.object(measure.probe, "trial", return_value=(0, 1, [[0., 0.]])) as trial, \
                    patch.object(measure.probe, "teach") as teach, patch.object(measure.gc, "collect"):
                measure.run(folder, report, folder)
                teach.assert_not_called()
            data = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(data["complete"])
            self.assertTrue(data["mm"]["initial_silent"])
            for mode in measure.MODES:
                self.assertEqual(data["mm"][mode]["pooled"]["projection"], .5)
                self.assertEqual(set(data["mm"][mode]["ports"]), set(measure.PORTS))
            self.assertEqual(Counter(c.args[0].stem for c in trial.call_args_list),
                             {phase: 16 for phase in measure.PHASES})
            for phase in measure.PHASES:
                self.assertEqual((folder/(phase+".baddle")).read_bytes(), phase.encode())
                for speaker in measure.probe.SPEAKERS:
                    s = data["gaze"][phase]["speakers"][speaker]
                    self.assertEqual((s["total"], s["correct"], s["left"], s["pairs"]["same_object"]),
                                     (8, 4, 4, 4))
                    self.assertEqual(data["paired_gaze"][speaker]["trials"]["new_still_correct"], 0)
