"""Physical timing checks. Run with BADDLE_TEST_ROOM=1 and a local Godot."""
import base64
import math
import os
import time
from unittest import TestCase, skipUnless

import numpy as np

from world.room_link import PORTS, SENSES, SUBSTEPS, Room


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
class ContactSoundTests(TestCase):
    def test_radio_button_and_library_key_start_on_the_measured_boundary(self):
        with Room("home") as room:
            seed = room.step().state
        # Put the hand 48 mm short of the switch or page-turn key.
        # Four real steps at 0.82 m/s reach the control in each fixture.
        for x, y, cursor in [(-.695, .9, "audio"), (-22.568, .528, "read")]:
            with self.subTest(cursor=cursor):
                pose = dict(seed, pose=[x, 0, 1.15], hand=[x, y, .46], target=[0., y, -.69])
                with Room(resume=pose) as room:
                    hit = room.step(reach=1.)
                    held = room.step(reach=1.)
                self.assertGreater(hit.senses.body["touch"], 0)
                self.assertFalse(hit.senses.pcm[:1470].any())
                self.assertTrue(hit.senses.pcm[1470:].any())
                self.assertEqual(hit.state[cursor], (2205 - 1470) * 2)
                self.assertEqual(held.state[cursor], hit.state[cursor] + 4410)
                with Room(resume=hit.state) as room:
                    again = room.step(reach=1.)
                np.testing.assert_array_equal(again.senses.pcm, held.senses.pcm)

    def test_engine_uses_only_speed_already_measured_at_each_tick(self):
        with Room("track") as room:
            goal = dict(zip(PORTS, room.drive().state["servo"]["intent"]))
            frame = room.drive(dict(goal, drive=1.))
        speeds = np.r_[0., frame.history.body[:-1, SENSES.index("speed")]]
        boundaries = np.ceil(np.arange(SUBSTEPS + 1) * 2205 / SUBSTEPS).astype(int)
        running = np.abs(speeds) > .02
        start = boundaries[np.flatnonzero(running)[0]]
        self.assertFalse(frame.senses.pcm[:start].any())
        self.assertTrue(frame.senses.pcm[start:].any())
        hz = np.where(running, 68 + 18*np.abs(speeds), 0)
        phase = math.tau * np.dot(np.diff(boundaries), hz) / 22050
        self.assertAlmostEqual(frame.state["phase"], phase % math.tau, places=5)

    def test_terminal_consumes_partial_buffers_in_order_and_honours_mute(self):
        def sound(samples):
            return {"audio": base64.b64encode(samples.tobytes()).decode("ascii")}

        # The packet seam falls inside an audio block. There must be no
        # gaps, replay of an earlier slice, or loss of the remaining samples.
        ramp = np.arange(1, 4411, dtype="<i2") * 5
        with Room("terminal") as room:
            room.display = sound(ramp[:2605])
            a = room.step().senses.pcm
            room.display = sound(ramp[2605:])
            b = room.step().senses.pcm
            self.assertFalse(room.step().senses.pcm.any())
            room.display = sound(ramp[:2605])
            room.step()
            room.display = {"mute": True}
            self.assertFalse(room.step().senses.pcm.any())
        combined = np.r_[a, b] * 32768
        self.assertGreater(combined[0], 0)
        self.assertTrue(np.all(np.isin(np.diff(combined), [2., 3.])))

    def test_live_terminal_never_backdates_audio_into_previous_ticks(self):
        with Room("terminal", continuous=True) as room:
            goal = dict(zip(PORTS, room.drive().state["servo"]["intent"]))
            time.sleep(.22)
            pulse = np.full(2205, 10000, dtype="<i2")
            room.display = {"audio": base64.b64encode(pulse.tobytes()).decode("ascii")}
            hit = room.drive(goal)
            pcm = np.r_[hit.senses.pcm, room.drive().senses.pcm]
        boundary = hit.history.previous_ticks
        self.assertGreater(boundary, 0)
        start = math.ceil(boundary * 2205 / SUBSTEPS)
        self.assertFalse(pcm[:start].any())
        self.assertTrue((pcm[start:start+2205] > 0).all())
        self.assertFalse(pcm[start+2205:].any())

    def test_regulated_contact_is_audible_only_after_the_measured_tick(self):
        with Room("home") as room:
            goal = dict(zip(PORTS, room.drive().state["servo"]["intent"]))
            # Press the fixed tabletop to isolate the 900-sample wooden tap.
            # Contact with a movable block now also produces sliding sound.
            goal.update(lift=-.16, grip=1.)
            frames = [room.drive(goal), room.drive(), room.drive(), room.drive()]

        pressure = np.concatenate([f.history.body[:, SENSES.index("touch")] for f in frames])
        first = int(np.flatnonzero(pressure > 0)[0])
        self.assertTrue(np.all(pressure[first:] > 0))  # one sustained contact
        pcm = np.concatenate([f.senses.pcm for f in frames])
        start = math.ceil((first + 1) * 2205 / SUBSTEPS)
        self.assertGreater(start % 2205 + 900, 2205)  # decay crosses a packet boundary
        self.assertFalse(pcm[:start].any())
        self.assertTrue(pcm[start:start+10].any())
        self.assertTrue(pcm[start+890:start+900].any())
        self.assertFalse(pcm[start+900:].any())

        # Resume during decay. Only the unfinished samples should sound again.
        index = first // SUBSTEPS
        with Room(resume=frames[index].state) as room:
            np.testing.assert_array_equal(room.drive().senses.pcm, frames[index+1].senses.pcm)

    def test_sliding_block_is_audible_after_the_tap_and_resumes_mid_slide(self):
        with Room("home") as room:
            goal = dict(zip(PORTS, room.drive().state["servo"]["intent"]))
            goal.update(reach=1., grip=1.)
            frames = [room.drive(goal), room.drive(), room.drive(), room.drive()]
        pressure = np.concatenate([f.history.body[:, SENSES.index("touch")] for f in frames])
        first = int(np.flatnonzero(pressure > 0)[0])
        self.assertTrue(np.all(pressure[first:] > 0))
        pcm = np.concatenate([f.senses.pcm for f in frames])
        start = math.ceil((first + 1) * 2205 / SUBSTEPS)
        self.assertFalse(pcm[:start].any())
        self.assertTrue(pcm[start:start+10].any())
        self.assertTrue(pcm[start+900:].any())
        self.assertFalse(frames[-1].state["impact_sound"]["pulses"])
        self.assertTrue(frames[-1].state["impact_sound"]["tracks"])
        self.assertTrue(frames[-1].senses.pcm.any())
        # The first tick was determined before the snapshot. Subsequent
        # Jolt contacts are recomputed after loading a new physics world.
        index = first // SUBSTEPS
        with Room(resume=frames[index].state) as room:
            n = math.ceil(2205 / SUBSTEPS)
            np.testing.assert_array_equal(room.drive().senses.pcm[:n], frames[index+1].senses.pcm[:n])

    def test_legacy_last_tick_second_tap_and_independent_chassis_impact(self):
        with Room("home") as room:
            # Six downward steps reach the tabletop just as the first block ends.
            first = room.step(lift=-.55)
            self.assertGreater(first.senses.body["touch"], 0)
            self.assertFalse(first.senses.pcm.any())
            self.assertIsNone(first.history)
            # Release, tap on tick three, then release again. The header still
            # reports peak touch even though the hand is free at the end.
            taps = [[x if key == "lift" else 0. for key in PORTS]
                    for x in (1., -.7, -.8, -.5, 1., -.7)]
            second = room._exchange("motors", taps)
            self.assertGreater(second.senses.body["touch"], 0)
            self.assertFalse(second.state["contact"])
            pcm = second.senses.pcm
            self.assertEqual(len(pcm), 2205)
            self.assertTrue(pcm[:10].any())
            self.assertFalse(pcm[900:1103].any())
            self.assertTrue(pcm[1103:1113].any())
            self.assertFalse(pcm[2003:].any())
            held = room.step(lift=-.5)
            self.assertTrue(held.senses.pcm.any())
            self.assertFalse(room.step(lift=-.5).senses.pcm.any())
            # A hand left pressing must not silence a new base collision.
            wall = [room.step(drive=1., lift=-.5) for _ in range(3)]
            self.assertTrue(all(f.senses.body["touch"] > 0 for f in wall))
            self.assertGreater(wall[1].senses.body["bump"], 0)
            self.assertTrue(wall[1].senses.pcm.any())
            self.assertFalse(wall[2].senses.pcm.any())
            self.assertEqual(wall[2].state["hits"], 1)

        # Historical snapshots know the held contact, but have no saved tail.
        old = {k: v for k, v in held.state.items() if k != "impact_sound"}
        with Room(resume=old) as room:
            resumed = room.step(lift=-.5)
            self.assertGreater(resumed.senses.body["touch"], 0)
            self.assertFalse(resumed.senses.pcm.any())
