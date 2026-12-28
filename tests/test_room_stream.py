"""Live Godot stereo stream, without a learner or scripted observation requests."""
import os
import time
from unittest import TestCase, skipUnless

import numpy as np

from world.room_link import DT, LOAD_SENSES, PHYSICS_HZ, SHAPE, SUBSTEPS, Room


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
class RoomStreamTests(TestCase):
    def wait_for(self, condition, message):
        deadline = time.monotonic() + 15
        while not condition():
            if time.monotonic() >= deadline:
                self.fail(message)
            time.sleep(.01)

    def read_frame(self, room, seq):
        self.wait_for(lambda: room.pending, "The renderer stopped producing exposures")
        frame = room.exposure()
        self.assertEqual(frame.seq, seq)
        self.assertEqual(frame.state["ticks"], seq * SUBSTEPS)
        self.assertEqual(frame.state["wall_hz"], PHYSICS_HZ)
        self.assertEqual(frame.state["servo"]["stream"], 1)
        self.assertEqual(frame.history.ticks, SUBSTEPS)
        self.assertEqual(frame.history.loads.shape, (SUBSTEPS, len(LOAD_SENSES)))
        self.assertEqual(frame.senses.pcm.size, 2205)
        self.assertEqual(frame.senses.left.shape, SHAPE)
        self.assertEqual(frame.senses.right.shape, SHAPE)
        return frame

    def test_exposures_continue_without_motor_writes(self):
        with Room("park", continuous=True, dual=True, effort=True) as room:
            room.start_stream()
            # No actuator writes or exposure reads while the three packets arrive.
            self.wait_for(lambda: room.pending >= 3, "The camera waited for another command")
            for seq in (1, 2, 3):
                frame = self.read_frame(room, seq)
                self.assertEqual(frame.state["servo"]["command_id"], 0)
                self.assertEqual(frame.history.previous_ticks, 0 if seq == 1 else SUBSTEPS)
                np.testing.assert_array_equal(frame.history.drive, 0.)

    def test_receiver_can_ack_two_commands_before_the_consumer_reads_either(self):
        with Room("park", continuous=True, dual=True, effort=True) as room:
            room.start_stream()
            self.wait_for(lambda: room.ready and room.pending >= 2, "No initial acknowledgement")
            currents = (0., .5, -.5)
            for command_id in (1, 2):
                intent = dict.fromkeys(room.ports, 0.)
                intent["drive"] = currents[command_id]
                self.assertEqual(room.actuate(intent, elapsed=DT), command_id)
                self.wait_for(lambda: room.ready, f"Command {command_id} waited for the consumer")

            # The actuator is free even while older exposures are being read.
            # In effort mode each physical row carries the actual setpoint.
            previous = 0
            # The reader can publish an ACK just before it queues that frame.
            for seq in range(1, room.pending + 2):
                frame = self.read_frame(room, seq)
                self.assertTrue(room.ready)
                ack = frame.state["servo"]["command_id"]
                self.assertIn(ack, (previous, previous + 1))
                if seq <= 2:
                    self.assertEqual(ack, 0)
                p = frame.history.previous_ticks
                if seq == 1 or ack != previous:
                    self.assertLess(p, SUBSTEPS)
                else:
                    self.assertEqual(p, SUBSTEPS)
                drive = frame.history.drive[:, room.ports.index("drive")]
                np.testing.assert_array_equal(drive[:p], currents[previous])
                np.testing.assert_array_equal(drive[p:], currents[ack])
                previous = ack
                if ack == 2:
                    break
            else:
                self.fail("The acknowledged command was missing from the exposure queue")

            held = self.read_frame(room, seq + 1)
            self.assertEqual(held.state["servo"]["command_id"], 2)
            self.assertEqual(held.history.previous_ticks, SUBSTEPS)
            np.testing.assert_array_equal(held.history.drive[:, room.ports.index("drive")], currents[2])
