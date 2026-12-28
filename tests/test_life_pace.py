"""Recorder clock options, without starting a runtime or a renderer."""
from contextlib import redirect_stderr
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from scripts import mentor_life, world_life
from world.room_link import PHYSICS_HZ


class LifePaceTests(TestCase):
    def test_recorders_start_continuously_at_the_physics_rate(self):
        with patch.object(world_life.RoomRun, "__init__", return_value=None) as init:
            world_life.ObservedLife(None, "home", None, 1, None, None)
            mentor_life.Lesson(None, None, 1, None, None, None)
        self.assertEqual(init.call_count, 2)
        for call in init.call_args_list:
            self.assertTrue(call.kwargs["continuous"])
            self.assertEqual(call.kwargs["wall_hz"], PHYSICS_HZ)

    def test_both_commands_select_the_same_clock(self):
        for script in (world_life, mentor_life):
            for options, continuous, hz in (
                ([], True, PHYSICS_HZ),
                (["--continuous"], True, PHYSICS_HZ),
                (["--wall-hz", "1"], True, 1),
                (["--continuous", "--wall-hz", "60"], True, 60),
                (["--adaptive"], True, None),
                (["--continuous", "--adaptive"], True, None),
                (["--lockstep"], False, None),
            ):
                with self.subTest(script=script.__name__, options=options), patch.object(script, "main") as main:
                    script.cli(["out", *options])
                    self.assertIs(main.call_args.kwargs["continuous"], continuous)
                    self.assertEqual(main.call_args.kwargs["wall_hz"], hz)

    def test_invalid_options_fail_before_creating_a_run(self):
        for script in (world_life, mentor_life):
            for options in (
                ["--wall-hz", "0"], ["--wall-hz", "61"],
                ["--lockstep", "--continuous"], ["--lockstep", "--wall-hz", "60"],
                ["--lockstep", "--adaptive"], ["--adaptive", "--wall-hz", "20"],
            ):
                with self.subTest(script=script.__name__, options=options), patch.object(script, "main") as main:
                    with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as failed:
                        script.cli(["out", *options])
                    self.assertEqual(failed.exception.code, 2)
                    main.assert_not_called()
