"""RGB calibration at the physical boundary. The fixture never runs in a live session."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from house.device import torch_device
from vision.eye import FIELD_HALF_DEG, _to_cam
from vision.optics import focal, frames, gaze_frac
from world.room_link import Room, SHAPE, SUBSTEPS


class PixelTests(TestCase):
    def test_optical_axis_and_pixel_centres_have_distinct_origins(self):
        torch, dev = torch_device()
        geo = frames(np.zeros(SHAPE, np.uint8), fov_deg=90.).geo
        centre = np.array([191.5, 107.5])
        self.assertAlmostEqual(geo.f, 192.)
        self.assertEqual(gaze_frac((0., 0.), SHAPE, 90., geo.cams[0]), (.5, .5))
        pixels = np.array([centre, (91., 40.), (256., 136.)])
        rays = np.arctan((pixels - centre) / [geo.f, -geo.f])
        x, y, seen = _to_cam(geo, 0, *torch.as_tensor(rays.T, device=dev))
        self.assertTrue(bool(seen.all()))
        np.testing.assert_allclose(torch.stack((x, y), 1).cpu().numpy(), pixels, atol=1e-8)


# A test-only 68 mm RGB chart, fixed in space after the first tick. Magenta
# replaces red on non-exposure ticks. A separate falling block counts physical
# integrations. Neither the chart nor the rig sends extra data over the wire.
_RIG = """
extends SceneTree

class Rig:
    extends "res://room.gd"
    var flash
    var board: Transform3D

    func mark(point: Vector3, color: Color):
        var quad := QuadMesh.new()
        quad.size = Vector2(0.068, 0.068)
        var mat := StandardMaterial3D.new()
        mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
        mat.albedo_color = color
        quad.material = mat
        var marker := MeshInstance3D.new()
        marker.mesh = quad
        marker.layers = 1 << 19
        add_child(marker)
        marker.global_transform = board.translated_local(point)
        return mat

    func _physics_process(dt):
        if awaiting_frame and not flash:
            var block = life.bodies[0]
            block.sleeping = false
            block.linear_damp_mode = RigidBody3D.DAMP_MODE_REPLACE
            block.linear_damp = 0.0
            block.position = Vector3(23, 100, 16)
        super._physics_process(dt)
        if not controlled or life.ticks == 0:
            return
        if not flash:
            for i in 2:
                cameras[i].get_camera_3d().cull_mask = 1 << 19
            board = robot.head.global_transform.translated_local(Vector3(0, 0, -0.22))
            flash = mark(Vector3(0, 0, -0.816), Color.RED)
            mark(Vector3(0.272, 0.136, -1.632), Color.GREEN)
            mark(Vector3(-0.272, -0.136, -0.816), Color.BLUE)
        flash.albedo_color = Color.RED if pulse == 0 else Color.MAGENTA

func _initialize():
    root.add_child(Rig.new())
"""


@contextmanager
def chart(live=False, fov_deg=None):
    with TemporaryDirectory() as directory:
        script = Path(directory) / "chart.gd"
        script.write_text(_RIG, encoding="utf-8")
        popen = subprocess.Popen

        def launch(args, **kwargs):
            # More than six physical ticks can fall inside one render frame.
            fps = ["--fixed-fps", "8"] if live else []
            return popen([args[0], *fps, "--script", str(script), *args[1:]], **kwargs)

        with patch("world.room_link.subprocess.Popen", launch), Room("park", continuous=live, fov_deg=fov_deg) as room:
            yield room


def centres(rgb):
    points = []
    for channel in range(3):
        mask = (rgb[..., channel] > 210) & (np.delete(rgb, channel, axis=2).max(axis=2) < 45)
        y, x = np.nonzero(mask)
        if not x.size:
            raise AssertionError(f"RGB target {channel} absent at the exposure boundary")
        points.append((x.mean(), y.mean()))
    return np.array(points)


@skipUnless(os.environ.get("BADDLE_TEST_ROOM") == "1", "needs Godot and a graphical session")
class OpticalBoundaryTests(TestCase):
    def test_wide_stereo_calibration_matches_rendered_chart(self):
        field = 2 * FIELD_HALF_DEG
        with chart(fov_deg=field) as room:
            frame = room.step()
            self.assertEqual(room.fov_deg, field)
        self.assertEqual(frame.state["fov_deg"], field)
        left, right = centres(frame.senses.left), centres(frame.senses.right)
        f = focal(field, SHAPE[1])
        # Distances in the fixture are multiples of the physical stereo baseline.
        mid = f * np.array([(0., 0.), (1/6, -1/12), (-1/3, 1/6)])
        np.testing.assert_allclose((left + right) / 2, mid + [191.5, 107.5], atol=.55)
        np.testing.assert_allclose(left - right, f * np.array([(1/12, 0), (1/24, 0), (1/12, 0)]), atol=.8)

    def assert_integrated(self, earlier, later):
        ticks = later.state["ticks"] - earlier.state["ticks"]
        delta_v = later.state["props"][0][2][1] - earlier.state["props"][0][2][1]
        self.assertAlmostEqual(-delta_v * 60 / 9.8, ticks, delta=.01)

    def test_stereo_optics_and_turn_signs(self):
        with chart() as room:
            first = room.step()
            right = room.step(pan=.5)
            up = room.step(tilt=.5)
            back = room.step(turn=-.5)
        for a, b in [(first, right), (right, up), (up, back)]:
            self.assert_integrated(a, b)
        l, r = centres(first.senses.left), centres(first.senses.right)
        np.testing.assert_allclose(l - r, [(16, 0), (8, 0), (16, 0)], atol=.2)
        np.testing.assert_allclose((l + r) / 2, [(191.5, 107.5), (223.5, 91.5), (127.5, 139.5)], atol=.2)
        for name in ("left", "right"):
            p, q, s, t = [centres(getattr(f.senses, name))[0] for f in (first, right, up, back)]
            self.assertLess(q[0], p[0] - 12)
            self.assertGreater(s[1], q[1] + 8)
            self.assertAlmostEqual(t[0], p[0], delta=.6)
        self.assertGreater(right.senses.body["pan"], first.senses.body["pan"])
        self.assertGreater(up.senses.body["tilt"], right.senses.body["tilt"])
        self.assertLess(back.senses.body["spin"], 0.)

    def test_live_pair_is_exposed_on_the_last_recorded_tick(self):
        with chart(live=True) as room:
            first = room.drive()
            time.sleep(.05)
            second = room.drive()
        self.assertGreater(second.history.ticks, SUBSTEPS)
        self.assertEqual(second.state["ticks"] - first.state["ticks"], second.history.ticks)
        self.assert_integrated(first, second)
        for frame in (first, second):
            self.assertEqual(frame.senses.pcm.size, frame.history.ticks * 2205 // SUBSTEPS)
            l, r = centres(frame.senses.left), centres(frame.senses.right)
            np.testing.assert_allclose((l[0] + r[0]) / 2, (191.5, 107.5), atol=.2)
