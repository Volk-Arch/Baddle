"""PCM16 World, the physical ear and its contact on the body's clock."""
from unittest import TestCase, mock

import numpy as np
import torch

from hearing.cochlea import FRAME_S, SR
from hearing.stream import Cochlea, SoundStream
from house.runtime import Runtime
from house.substrate import Substrate
from memory.core import GRAIN_S, TAU_S
from memory.crystal import EAR, SKIN
from memory.field import BeliefCore
from memory.hippocampus import Hippocampus
from world.room_link import DT


BLOCK = round(SR * DT)


def tone(hz, peak, blocks=3):
    t = np.arange(blocks * BLOCK) / SR
    pcm = np.rint(32768 * peak * np.sin(2*np.pi*hz*t)).astype("<i2")
    return pcm.astype(np.float32) / 32768


class AcousticInputs(TestCase):
    def setUp(self):
        self.bc = BeliefCore(n_units=512, k_bonds=16)

    def runtime(self):
        with mock.patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), self.bc)):
            return Runtime(auto_load=False)

    def test_pcm_scale_and_band_centres(self):
        self.assertEqual((SR, BLOCK), (22050, 2205))
        for index in (0, 4, 9, 14, 19, 23):
            ear = Cochlea()
            x = tone(ear.hz[index], .25)
            response = np.array([np.abs(y[len(x)//2:]).mean() for y in ear.bands(x)])
            with self.subTest(hz=ear.hz[index]):
                self.assertEqual(response.argmax(), index)
                self.assertAlmostEqual(response[index], .125, delta=2e-5)

    def test_envelope_and_one_bit_reach_the_raw_front(self):
        def measure(peak):
            self.bc.wake_at(0.)
            signal = SoundStream(self.bc).feed(tone(1000., peak))
            for wave, strength in signal:
                self.bc.incident(wave, strength)
                self.bc.live_to(self.bc.lived_to + GRAIN_S)
            return float(self.bc.sensory_front().norm()) * self.bc.x_min

        loud, quiet, bit = (measure(peak) for peak in (.25, .25/64, 1/32768))
        self.assertGreater(bit, 0.)
        self.assertLess(bit, quiet / 50)
        self.assertAlmostEqual(loud / quiet, 64., delta=2.)

    def test_silence_does_not_anticipate_sound_or_erase_a_weak_return(self):
        blank = np.zeros(3 * BLOCK)
        x = np.concatenate((blank, tone(1000., .25), blank, tone(1000., 1/32768)))
        signals, _ = SoundStream(self.bc).listen(x)
        self.assertFalse(any(a or w.any() for w, a in signals[:10]))
        self.assertGreater(signals[19][1], .1)
        self.assertLess(signals[29][1], 1e-8)
        self.assertGreater(signals[30][1], 0.)
        self.assertLess(signals[30][1], .001)

    def test_native_clock_is_invariant_to_room_packet_edges(self):
        x = tone(1234., .2)
        reference = SoundStream(self.bc).feed(x)
        stream, reading = SoundStream(self.bc), []
        for i, part in enumerate(np.split(x, 3)):
            grains, _ = stream.listen(part, window=(i*DT, (i+1)*DT))
            reading.extend(grains)
        self.assertEqual(len(reading), 10)
        for (a, x), (b, y) in zip(reading, reference, strict=True):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
            self.assertAlmostEqual(x, y)

    def test_half_sample_rounding_cannot_delay_a_completed_mark(self):
        x = tone(1000., .25)
        x[round(.18 * SR):] = 0.
        _, expected = SoundStream(self.bc).listen(x)
        stream, marks, at = SoundStream(self.bc), [], 0
        for i, part in enumerate(np.split(x, 3)):
            grains, ended = stream.listen(part, window=(i*DT, (i+1)*DT))
            marks.extend((at+j, z, wav) for j, z, wav in ended)
            at += len(grains)
        self.assertEqual(len(marks), 1)
        self.assertEqual(marks[0][0], expected[0][0])
        np.testing.assert_array_equal(marks[0][2], expected[0][2])

    def test_delayed_windows_share_one_contact_per_grain_without_resampling_pcm(self):
        rt = self.runtime()
        physical, stream = SoundStream(self.bc), SoundStream(self.bc)
        x = tone(1000., .25, blocks=6)
        # The physical ear runs for 100, 200 and 300 ms during three 100 ms exposures.
        # Native frame numbers at the ten successive boundaries of the crystal.
        stops = [3, 6, 9, 14, 20, 26, 33, 42, 51, 60]
        at = 0
        expected = []
        for frame in stops:
            end = round(frame * SR * FRAME_S)
            physical.feed(x[at:end])
            expected.append(physical.trace)
            at = end
        actual, fronts = [], []
        incident = self.bc.incident
        turn = self.bc._turn

        def record(z, a, **kwargs):
            actual.append((self.bc._k, z, a))
            incident(z, a, **kwargs)

        def capture(*args, **kwargs):
            turn(*args, **kwargs)
            fronts.append(self.bc.sensory_front())

        with mock.patch.object(self.bc, "incident", side_effect=record), \
                mock.patch.object(self.bc, "_turn", side_effect=capture):
            for part in np.split(x, [BLOCK, 3*BLOCK]):
                rt.hear_stream(stream, part, source="room", live_out=False, exposure=DT)
                rt.live(DT)
        self.assertEqual([i for i, _, _ in actual], list(range(10)))
        torch.testing.assert_close(torch.stack([z for _, z, _ in actual]), torch.stack(expected),
                                   atol=1e-6, rtol=1e-5)
        self.assertLess(np.ptp([a for _, _, a in actual[2:]]), .002)
        previous = 0.
        for frames, trace, (_, _, level), front in zip(
                np.diff([0] + stops), expected, actual, fronts, strict=True):
            fresh = trace - np.exp(-frames * FRAME_S / TAU_S) * previous
            reference = self.bc._lat.hop(self.bc.medium.wire(fresh.sgn(), EAR)) * level
            self.assertLess(float((front - reference).norm() / reference.norm()), 1e-4)
            previous = trace

    def test_quiet_restart_after_skipped_silence_uses_only_the_new_current(self):
        rt = self.runtime()
        stream = SoundStream(self.bc)
        first = tone(1000., .25)
        pause = np.zeros(3 * SR)
        weak = tone(4000., 1/32768)[:round(SR * GRAIN_S)]
        signal = np.concatenate((first, pause, weak))
        rt.hear_stream(stream, signal, source="room", live_out=False)
        rt.live((len(first) + len(pause)) / SR)
        # Outside silence still includes the final grain of the 3 s
        # heartbeat. There must be no other current at this boundary.
        heart = self.bc._lat.hop(self.bc.medium.wire(self.bc._z(rt.heart.phases), SKIN)) * self.bc.x_min
        torch.testing.assert_close(self.bc.sensory_front(), heart)
        rt.live(GRAIN_S)
        # At 22,050 Hz a 10 ms frame alternates half-sample roundings. Hold
        # the absolute sample positions fixed in the silent control.
        reference = SoundStream(self.bc).feed(np.r_[np.zeros_like(first), pause, weak])[-1][0]
        self.assertGreater(float(stream.trace.norm()), 100 * float(reference.norm()))
        direction = self.bc._lat.hop(self.bc.medium.wire(reference.sgn(), EAR))
        front = self.bc.sensory_front()
        self.assertGreater(float(front.norm()), 0.)
        torch.testing.assert_close(front / front.norm(), direction / direction.norm(), atol=1e-5, rtol=1e-4)

    def test_external_traces_only_subtract_their_own_history(self):
        bc = self.bc
        old, new = bc._motor_port("external")
        first, second = bc._motor_port("ear")
        bc.incident(old, .3)
        bc.incident(first, .2, fresh=first)
        bc.live_to(GRAIN_S)
        bc.incident(np.exp(-GRAIN_S/TAU_S)*old + new, .3)
        bc.incident(10*first + second, .2, fresh=second)
        bc.live_to(2 * GRAIN_S)
        torch.testing.assert_close(bc.sensory_front(), .5 * bc._lat.hop(bc.medium.wire((new + second).sgn(), EAR)))
        bc.incident(10*first + 2*second, .2, fresh=second)
        bc.live_to(3 * GRAIN_S)
        torch.testing.assert_close(bc.sensory_front(), .2 * bc._lat.hop(bc.medium.wire(second.sgn(), EAR)))
