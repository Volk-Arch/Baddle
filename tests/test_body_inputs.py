"""Numerical transduction tests. No engine metadata, images or motor commands."""
import math
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from body.self_motion import Body, Head
from body.vestibular import AXES, PLANAR_AXES, Vestibular
from memory.core import grain_weights
from memory.crystal import SKIN
from memory.field import BeliefCore, GRAIN_S, grain_of
from world.room import RoomBody
from world.room_link import DT, SENSES, SUBSTEPS


TICK = DT / SUBSTEPS


def samples(count=SUBSTEPS, **levels):
    rows = np.zeros((count, len(SENSES)))
    for name, level in levels.items():
        rows[:, SENSES.index(name)] = level
    return rows


class GrainWeights(TestCase):
    def test_packet_partition_preserves_each_sample_and_both_edges(self):
        for count in (1, 6, 12, 18):
            slots = dict(grain_weights(.1, .2, count))
            self.assertEqual(list(slots), [3, 4, 5, 6])
            w = np.stack(list(slots.values()))
            self.assertTrue((w >= 0).all())
            np.testing.assert_allclose(w.sum(1), [2/3, 1., 1., 2/3])
            np.testing.assert_allclose(w.sum(0), DT / (count * GRAIN_S))
        self.assertEqual(list(dict(grain_weights(.2, .1+.1+.1, 6))), [6, 7, 8, 9])
        self.assertEqual(list(grain_weights(.1, .1, 6)), [])
        for args in ((.1, 0., 6), (0., .1, 0), (0., np.inf, 6)):
            with self.assertRaises(ValueError):
                list(grain_weights(*args))


class BodyInputs(TestCase):
    def setUp(self):
        bc = self.bc = BeliefCore(n_units=512, k_bonds=16)
        self.rt = SimpleNamespace(substrate=SimpleNamespace(belief_core=bc), _clock=0.,
                                  body=Body(), vestibular=Vestibular(bc.seed, bc.n))
        self.animal = RoomBody(self.rt)

    def expose(self, rows):
        law = self.animal._sense(rows, TICK)
        self.rt._clock += DT
        fronts = []
        while self.bc._k < grain_of(self.rt._clock):
            self.bc.live_to((self.bc._k + 1) * GRAIN_S)
            fronts.append(self.bc.sensory_front().clone())
        return law, fronts

    def wave(self, key, level, sign=1):
        # The physical signal scales continuously down to zero.
        if key in self.rt.vestibular.phases:
            phase = self.rt.vestibular.phases[key]
            strength = math.sqrt(self.bc.n)
        else:
            phase = self.animal.phases[key, sign]
            strength = math.sqrt(self.bc.n / 10)
        gain = level * strength / math.sqrt(self.bc.n)
        return gain * self.bc._lat.hop(self.bc.medium.wire(self.bc._z(phase), SKIN))

    def test_all_ten_encoders_and_centripetal_load_reach_the_same_front(self):
        values = dict(speed=-.65, spin=.8, pan=-.25, tilt=-.32, slide=.4, lift=.5,
                      reach=.72, grip=.84, touch=.6, bump=.46)
        law, fronts = self.expose(samples(**values))
        self.assertEqual(tuple(values), SENSES)
        expected = sum(self.wave(k, abs(x), 1 if x > 0 else -1) for k, x in values.items())
        expected += self.wave(PLANAR_AXES[2], .65 * (.8 * 1.6) / 9.81)
        self.assertEqual(law["g_lon"], 0.)  # no fictitious acceleration at entry
        self.assertAlmostEqual(law["g_lat"], -.65 * .8 * 1.6)
        self.assertNotIn(AXES[2], self.bc)
        for front in fronts:
            torch.testing.assert_close(front, expected)

    def test_opposite_polarities_and_a_short_impact_cannot_cancel_before_transduction(self):
        rows = samples(slide=[.9, -.9, 0, 0, 0, 0], bump=[2., 0, 0, 0, 0, 0])
        _, fronts = self.expose(rows)
        # A 30 ms grain covers one 60 Hz tick and 80% of the next one.
        expected = self.wave("slide", .9*5/9) + self.wave("slide", .9*4/9, -1)
        expected += self.wave("bump", 5/9)  # saturation before integration
        torch.testing.assert_close(fronts[0], expected)
        self.assertFalse(fronts[-1].any())

    def test_partial_grain_carries_pressure_once_and_settlement_uses_the_last_complete_grain(self):
        bc = self.bc
        previous = bc.sensory_front()
        for level, count, tail in ((.9, 3, 1/3), (.6, 3, 2/3), (.3, 4, 0.)):
            bc.expect_motion(previous * 0)
            _, fronts = self.expose(samples(touch=level))
            if tail:
                self.assertEqual(len(bc._aff), 1)
                self.assertAlmostEqual(bc._aff[0][-1], tail * level * self.animal.strength)
            else:
                self.assertFalse(bc._aff)
            self.assertEqual(len(fronts), count)
            current = self.wave("touch", level)
            torch.testing.assert_close(fronts[-1], current)
            if count == 4:
                torch.testing.assert_close(fronts[0], self.wave("touch", (.6*2 + .3)/3))
            result = bc.settle_motion(None, DT)
            torch.testing.assert_close(result.observed, current - previous)
            previous = current

    def test_single_tick_contact_has_constant_area_in_every_position(self):
        for i in range(SUBSTEPS):
            rows = samples()
            rows[i, SENSES.index("touch")] = .9
            before = sum(row[-1] for row in self.bc._aff)
            self.animal._sense(rows, TICK)
            after = sum(row[-1] for row in self.bc._aff)
            self.assertAlmostEqual((after-before) * GRAIN_S, self.animal.strength * .9 * TICK)
            self.rt._clock += DT
            self.bc.live_to(self.rt._clock)
        # Already touching on entry. Five subsequent rising edges.
        self.assertEqual(self.animal.touches, 5)

    def test_longitudinal_load_is_in_metres_per_second_squared(self):
        # The initial speed is observed. The next five ticks decelerate at half g.
        law, fronts = self.expose(samples(speed=np.arange(5, -1, -1) * 4.905 * TICK))
        self.assertAlmostEqual(law["g_lon"], -4.905)
        # In [60,90) ms the speed samples are 2, 1 and 0 steps, with
        # durations 2/9, 5/9 and 2/9 of the grain. They survive alongside g.
        expected = self.wave(PLANAR_AXES[3], .5) + self.wave("speed", 4.905*TICK)
        torch.testing.assert_close(fronts[-1], expected)
        _, fronts = self.expose(samples())
        self.assertFalse(fronts[-1].any())

    def test_physical_units_survive_saturation_and_a_delayed_packet(self):
        head = Head()
        first, _ = self.expose(samples(pan=.25, tilt=-.35))
        head.feel(self.rt.body.take(first), first, 0.)
        law, fronts = self.expose(samples(2*SUBSTEPS, speed=7.5, spin=-1.25, pan=-.5, tilt=.25))
        direction = head.feel(self.rt.body.take(law), law, 0.)
        self.assertAlmostEqual(law["yaw_rate"], -2.)
        self.assertAlmostEqual(law["neck"], -.7)
        self.assertAlmostEqual(law["neck_pitch"], .33)
        self.assertAlmostEqual(law["eye_h"], 1.36 + .22 * math.sin(.33))
        self.assertAlmostEqual(law["baseline"], .068)
        self.assertAlmostEqual(law["t"], .3)
        self.assertAlmostEqual(direction["step_s"], .2)
        np.testing.assert_allclose(direction["turn"], (-2.*.2 - .75*1.4, .6*1.32))
        self.assertAlmostEqual(self.rt.body.yaw_sum, -.4)
        self.assertAlmostEqual(self.rt.body.t_sum, .3)
        self.assertAlmostEqual(self.bc.lived_to, .18)
        expected = self.wave("speed", 1) + self.wave("spin", 1, -1) + self.wave(PLANAR_AXES[2], 1)
        expected += self.wave("pan", .5, -1) + self.wave("tilt", .25)
        torch.testing.assert_close(fronts[-1], expected)

    def test_otolith_polarities_are_independent_and_the_original_phases_survive(self):
        organ = self.rt.vestibular
        rng = np.random.default_rng(self.bc.seed + 2)
        for key in AXES:
            np.testing.assert_array_equal(organ.phases[key], rng.uniform(0., 2*np.pi, self.bc.n))
        self.assertEqual(len(PLANAR_AXES), 4)
        for sign, keys in ((1., PLANAR_AXES[:2]), (-1., PLANAR_AXES[2:])):
            felt, hurt = organ.moment(dict(g_lat=sign*4., g_lon=sign*3., g_vert=10., gravity=10.))
            self.assertEqual(tuple(key for key, _, _ in felt), keys)
            self.assertFalse(hurt)
            for (key, ph, amplitude), fraction in zip(felt, (.4, .3), strict=True):
                self.assertIs(ph, organ.phases[key])
                self.assertAlmostEqual(amplitude, math.sqrt(self.bc.n) * fraction)
        for up, down in zip(PLANAR_AXES[:2], PLANAR_AXES[2:], strict=True):
            self.assertFalse(np.array_equal(organ.phases[up], organ.phases[down]))
        for vertical in (0., 20.):
            felt, hurt = organ.moment(dict(g_lat=0., g_lon=0., gravity=10., g_vert=vertical))
            self.assertEqual([key for key, _, _ in felt], [AXES[2]])
            self.assertTrue(hurt)

    def test_braking_and_acceleration_in_one_grain_keep_both_polarities(self):
        self.expose(samples())
        _, fronts = self.expose(samples(speed=[9.81*TICK, 0., 0., 0., 0., 0.]))
        # At t=.1 the current grain already contains 10 ms of rest.
        expected = self.wave(PLANAR_AXES[1], 5/9) + self.wave(PLANAR_AXES[3], 1/9)
        expected += self.wave("speed", 9.81*TICK*5/9)
        torch.testing.assert_close(fronts[0], expected)

    def test_neck_delta_does_not_bridge_passive_video_or_a_clock_reset(self):
        head = Head()
        head.feel((0., 0., .1, .1), dict(neck=.8, neck_pitch=.6), 0.)
        head.feel((0., 0., .1, .2), {}, 0.)
        for t, angle in ((.3, -.2), (.1, .7)):
            own = head.feel((.05, .1, .1, t), dict(neck=angle, neck_pitch=angle), 0.)
            np.testing.assert_allclose(own["turn"], (.05, .1))

    def test_video_time_does_not_extrapolate_a_turn_then_invert_it_on_resume(self):
        law, _ = self.expose(samples(spin=1.))
        take = self.rt.body.take
        np.testing.assert_allclose(take(law), [.16, 0., .1, .1])
        self.animal.elapsed += DT
        self.animal.prev = None
        np.testing.assert_allclose(take(dict(t=self.animal.elapsed)), [0., 0., 0., .2])
        law, _ = self.expose(samples())
        np.testing.assert_allclose(take(law), [0., 0., .1, .3], atol=1e-12)
