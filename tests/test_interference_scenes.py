"""Волновая интерференция («наклонённая книга / Зейгарник») и сцены колыбели Baddle World."""
from __future__ import annotations

import os
from unittest import TestCase, skipUnless

import numpy as np

from house.runtime import Runtime
from memory.core import GRAIN_S
from memory.field import BeliefCore
from world.room import RoomBody
from world.room_link import DT, Room, SITES


class InterferenceAndScenesTests(TestCase):
    def test_tilted_book_interference_straightens_from_both_sides_without_reward(self):
        """Без награды, целей и правил: привычно ровная книга (0.0) даёт покой;
        отклонение +θ или −θ рождает знаковую квадратуру в expectation(), которая
        через MM тянет книгу обратно к 0.0 с обеих сторон!"""
        bc = BeliefCore(n_units=1024, seed=11, k_bonds=24)
        rng = np.random.default_rng(7)
        ctx = bc._z(rng.uniform(0, 2 * np.pi, bc.n))
        phi0 = rng.uniform(0, 2 * np.pi, bc.n)
        axis = rng.uniform(-2.0, 2.0, bc.n)

        def book(theta):
            return bc._z(phi0 + theta * axis)

        ports = ["arm"]
        for _ in range(20):
            for sgn in (1.0, -1.0):
                for th0 in (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75):
                    obs = bc._lat.hop(book(th0 + sgn * 0.25)) - bc._lat.hop(book(th0))
                    m, pred = bc.motor_echo(ports, [sgn])
                    bc.motor_return(m, obs - pred, DT)

        t = 0.0
        for _ in range(60):
            bc.incident(ctx, 0.8)
            bc.incident(book(0.0), 0.8)
            bc.live_to(t + GRAIN_S)
            t += GRAIN_S
        bc.wake_at(0.0, slept=3600.0)

        def run_closed_loop(th_init: float) -> float:
            b = BeliefCore.from_dict(bc.to_dict())
            b.wake_at(0.0)
            th, t2 = th_init, 0.0
            for _ in range(25):
                b.incident(ctx, 0.8)
                b.incident(book(th), 0.8)
                b.live_to(t2 + GRAIN_S)
                t2 += GRAIN_S
                th += 0.20 * b.motor_flow(ports, DT)[0]
            return th

        end_zero = run_closed_loop(0.0)
        end_pos = run_closed_loop(+0.8)
        end_neg = run_closed_loop(-0.8)
        self.assertLess(abs(end_zero), 0.15)
        self.assertLess(end_pos, 0.72)
        self.assertGreater(end_neg, -0.50)

    def test_new_arena_sites_registered(self):
        self.assertIn("cradle", SITES)
        self.assertIn("tilt", SITES)
        self.assertIn("push", SITES)

    @skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
    def test_cradle_and_tilt_live_physics_in_baddle_world(self):
        """Живая физика Baddle World:
        1) в `cradle` Baddle за 4 с сам щупает раздвижные стенки (касания > 0, зазор меняется);
        2) в `tilt` книга стоит ровно (0°), при толчке рукой плавно наклоняется и держит угол."""
        rt = Runtime(auto_load=False)
        body = RoomBody(rt, dual=True, effort=True)
        with Room("cradle", dual=True, continuous=False, effort=True) as room:
            frame = room.drive()
            gap0 = frame.state["cradle"]["gate1_gap"]
            self.assertGreater(gap0, 0.05)
            # Прямая проверка механики распашных шторок: толчок руками вперёд открывает створки и пропускает Baddle!
            zero = dict.fromkeys(room.ports, 0.0)
            open_cmd = {**zero, "drive": 0.35, "slide": 0.35, "left_slide": -0.35, "lift": 0.35, "left_lift": 0.35, "reach": 0.85, "left_reach": 0.85}
            pass_cmd = {**zero, "drive": 0.90, "slide": 0.10, "left_slide": -0.10, "lift": 0.30, "left_lift": 0.30, "reach": 0.65, "left_reach": 0.65}
            max_gap = gap0
            for step in range(85):
                frame = room.drive(open_cmd if step < 12 else pass_cmd)
                max_gap = max(max_gap, frame.state["cradle"]["gate1_gap"])
            self.assertGreater(max_gap, gap0 + 0.35, "шторки должны широко распахиваться от рук")
            self.assertGreater(frame.state["cradle"]["progress_z"], 0.60, "Baddle должен свободно проходить за створку")

        # Живой Baddle в `cradle` без скрипта сам находит стенки руками (касания > 0)!
        with Room("cradle", dual=True, continuous=False, effort=True) as room:
            intent = None
            for _ in range(130):
                frame = room.drive(intent)
                intent, _ = body.respond(frame.senses, frame.history)
                if body.touches > 0:
                    break
            self.assertGreater(body.touches, 0, "в колыбели руки Baddle должны сами нащупывать стенки")

        with Room("tilt", dual=True, continuous=False, effort=True) as room:
            f0 = room.drive()
            self.assertAlmostEqual(f0.state["tilt"]["angle_deg"], 0.0, delta=1.0)
            # Правая рука мягко толкает верх книги влево → книга плавно наклоняется и держит угол!
            nudge = {**dict.fromkeys(room.ports, 0.0), "slide": -0.85, "lift": 0.55, "reach": 0.25}
            for _ in range(14):
                f1 = room.drive(nudge)
            self.assertGreater(abs(f1.state["tilt"]["angle_deg"]), 3.0)
