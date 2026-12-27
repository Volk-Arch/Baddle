"""Attention at fixed light, field, learned edges and mechanical state."""
from threading import RLock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from house.laws import MOMENT_S
from memory.field import BeliefCore
from memory.things import ThingFloor
from scripts.attention_probe import scenes, summarize, trial
from vision.colliculus import Gaze
from vision.eye import default_eye
from world.room_link import DT


class SharedAttentionTests(TestCase):
    def setUp(self):
        self.bc = BeliefCore(n_units=512, k_bonds=16)
        self.a = np.random.default_rng(19).uniform(0., 2*np.pi, self.bc.n)
        self.b = self.a + .5*np.pi
        self.floor = ThingFloor(SimpleNamespace(substrate=SimpleNamespace(belief_core=self.bc), _core=RLock()))

    def test_lit_modes_share_current_without_creating_light(self):
        bc = self.bc
        bc._pending = .2*bc._z(self.a)
        input_current = [.1, .9]
        # Equal overlap must not erase the ratio of physical input strengths.
        np.testing.assert_allclose(bc.orient(np.stack([self.a, self.a]), input_current), input_current)
        pair = bc.orient(np.stack([self.a, self.b]), input_current)
        self.assertGreater(pair[0], pair[1])
        self.assertAlmostEqual(pair.sum(), 1.)
        split = bc.orient(np.stack([self.b, self.a, self.a]), [.9, .08, .02])
        np.testing.assert_allclose([split[1]+split[2], split[0]], pair, atol=1e-6)
        dark = bc.orient(np.stack([self.a, self.b]), [0., 0.])
        np.testing.assert_array_equal(dark, 0.)
        almost = bc.orient(np.stack([self.a, self.b]), [1e-12, 1.])
        self.assertLess(almost[0], 1e-9)
        self.assertEqual(bc.motor_flow(["room.slide"], DT), [0.])

    def test_no_light_from_blank_texture_or_explained_modes(self):
        bc = self.bc
        views = np.vstack((np.zeros(12), np.ones(12), np.eye(2, 12)))
        bc._pending = bc._z(bc.project(self.floor.cortex.codes(views[2:])[0]))
        start = np.array([2., 4., 1., 3.])
        result = self.floor.template(views, start)
        np.testing.assert_array_equal(result[:2], start[:2])
        self.assertGreater(result[2], result[3])
        bc._absorbed = bc._pending.clone()
        self.assertFalse(bc.orienting())
        np.testing.assert_allclose(self.floor.template(views, start), start)
        bc._absorbed = None
        bc._pending = -bc._z(self.a)
        np.testing.assert_allclose(bc.orient(np.stack([self.a, self.b]), start[2:]), start[2:])
        self.assertEqual(self.floor.cortex._n, 0)
        self.assertIsNone(bc._front)

    def test_dim_visible_candidate_can_cross_the_threshold(self):
        eye = default_eye()
        prio = np.zeros((eye.rings, eye.spokes))
        prio[1, 0], prio[1, eye.spokes//2] = .2, 1.8
        seen = prio > 0
        sight = SimpleNamespace(gaze=(0., 0.), seen=seen, ecc=eye.ecc_of(), alpha=eye.alpha)
        views = np.eye(2, 12)
        goal = self.bc._z(self.bc.project(self.floor.cortex.codes(views)[0]))
        own = dict(turn=(0., 0.), neck=None, step_s=MOMENT_S, ahead=0.)
        moves = []
        for held in (None, goal):
            self.bc._pending = held
            eye_map = Gaze()
            eye_map.eye = sight.gaze
            with patch.object(eye_map, "_inhibition", return_value=prio*0), \
                    patch("vision.colliculus.saccade_field", return_value=(prio, prio*0)), \
                    patch("vision.eye.view_at", return_value=views) as read:
                eye_map.next(dict(sight=sight, field=None), None, self.floor.template,
                             None, None, None, None, own, MOMENT_S)
            self.assertEqual(len(read.call_args.args[1]), 2)
            moves.append(eye_map.now(own["turn"], False, DT)[0][0])
        self.assertLess(moves[0], 0.)
        self.assertGreater(moves[1], 0.)

    def test_same_expectation_with_reversed_motor_learning_and_swapped_pixels(self):
        # Real Vision, retinal textures, MA, MM, Gaze.next, Gaze.now and
        # motor_flow. The test does not inject a goal or a desired direction.
        images = scenes()
        forward, backward = (trial(0, p, *images) for p in (1, -1))
        result = summarize(forward + backward)
        self.assertEqual(result["intact"]["both"], 8)
        self.assertGreater(result["intact"]["both"], result["cancelled"]["both"])
        self.assertEqual(result["paired_change"]["motor"], 8)
        self.assertGreater(result["paired_change"]["both"], 0)
        for a, b in zip(forward, backward):
            self.assertAlmostEqual(a["eye_deg"], b["eye_deg"], places=4)

    def test_visual_things_stay_bounded_despite_long_speech_chunk(self):
        """Длинная фраза речи (lvl=1, span ~ 30 с) не должна растягивать окно
        следа зрительных вещей THING и блокировать их освобождение в `_sweep()`."""
        from memory.core import CHUNK, GRAIN_S, TAU_S, THING, WORD
        bc = self.bc
        rng = np.random.default_rng(77)
        # Создаём слово и длинный речевой чанк (30 с) на этаже lvl=1
        bc.input(WORD, rng.uniform(0, 2*np.pi, bc.n), 0., 0.3, label="урок")
        bc.live_to(0.3)
        ck = bc.wrap(1)
        bc.span[bc._r(ck)] = 30.0
        bc._restructure()
        # Подаём 30 различных зрительных вещей подряд каждые 0.5 с
        t = 0.5
        for _ in range(30):
            bc.input(THING, rng.uniform(0, 2*np.pi, bc.n), t, t + 0.1, onset=True)
            bc.live_to(t + 0.5)
            t += 0.5
        # Окно следа THING остаётся TAU_S, поэтому старые THING уже выметены `_sweep()`!
        own, above = bc._windows()
        thing_rows = ((bc.area[:bc._m] == THING) & bc.live[:bc._m]).nonzero().flatten()
        self.assertGreater(thing_rows.numel(), 0)
        self.assertLess(thing_rows.numel(), 20, f"THING не выметаются при длинной речи: {thing_rows.numel()}")
        self.assertAlmostEqual(float(above[thing_rows[0]]), TAU_S, places=4)

    def test_expectation_leads_motor_and_retinal_return_holds_contact_fixation(self):
        """Отмена ожидания гасит моторный отклик, а совпадение движения собственной
        руки (`retinal_return`) в зоне фиксации удерживает взгляд на месте контакта."""
        images = scenes()
        rows = trial(0, 1, *images)
        sm = summarize(rows)
        # Эффект непогашенного ожидания должен составлять заметную долю моторной тяги
        self.assertGreater(sm["paired_change"]["median_drive"], 0.3)
        self.assertLess(sm["cancelled"]["median_drive"], 0.4 * sm["intact"]["median_drive"])

        # В зоне фиксации (even with high taken + foveal IOR) совпавший retinal_return
        # не ослабляется IOR и удерживает взгляд от ухода на посторонний периферийный стимул.
        eye = default_eye()
        prio = np.full((eye.rings, eye.spokes), 0.5)
        prio[0, 0] = 1.0
        prio[4, eye.spokes // 2] = 2.0  # периферийный отвлекающий пик
        seen = np.ones_like(prio, dtype=bool)
        sight = SimpleNamespace(gaze=(0., 0.), seen=seen, ecc=eye.ecc_of(), alpha=eye.alpha)
        fld = SimpleNamespace(held_shift=lambda: (0., 0.), unabsorbed=0.1, unexplained=None)  # taken = 0.9!
        own = dict(turn=(0., 0.), neck=None, step_s=MOMENT_S, ahead=0.)
        overlap = np.zeros_like(prio)
        overlap[0, 0] = 1.0  # движение руки совпало с прогнозом MM прямо в фовее!
        ior = np.full_like(prio, 0.5)
        g_hold = Gaze()
        g_hold.eye = g_hold.held = (0., 0.)
        with patch.object(g_hold, "_inhibition", return_value=ior), \
                patch("vision.colliculus.saccade_field", return_value=(prio, prio * 0)):
            g_hold.next(dict(sight=sight, field=fld, retinal_return=overlap), None, None, None, None, None, None, own, MOMENT_S)
        # С совпавшим retinal_return в фовее взгляд остаётся у места контакта (не упрыгивает к периферии).
        self.assertLess(abs(g_hold.held[0]), float(eye.thf))
