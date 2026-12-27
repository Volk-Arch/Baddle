"""Synthetic clocks and passive observer records. No world or learner required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.continuity_compare import ARMS, BRANCHES, compare, energy, metrics, save, study
from scripts.table_observer import measure


def sample(t, fovea, command, effect, gap, *, touched=False):
    obs = dict(ball_fovea=fovea, ball_center_fovea=fovea, ball_in_view=True, pinch_m=gap)
    sensors = dict(pan=0., tilt=0., reach=.4, lift=.2, slide=.2, left_slide=-.2, left_lift=.2,
                   left_reach=.4, touch=0., left_touch=float(touched))
    return (dict(seconds=t, gaze=[0., 0.], observation=obs, held=False),
            dict(command=dict.fromkeys(ARMS, command), sensors=sensors,
                 effect=None if effect is None else dict.fromkeys(ARMS, effect)))


def fixture(folder, times, prefix):
    folder.mkdir()
    geometry = dict(a=[-.2, 1.36, -1.], b=[.2, 1.36, -1.], radius=.05)
    report = dict(memory="same", source="code-"+prefix, complete=True, results={}, exposure_s=1., free_s=1.)

    def write(name, value):
        (folder / (name + ".json")).write_text(json.dumps(value), encoding="utf8")

    write("initial", dict(tables=geometry))
    base = dict(holding_loss=2., return_energy=1., confirmed_energy=.5)
    for name in BRANCHES:
        first, last = name[0], name[2]
        state = dict(pose=[0., 0., 0.], yaw=0., head=[0., 0., 0.],
                     hand=[.22, .3, -.4], left_hand=[-.22, .3, -.4])
        point, gaze = geometry[last], [0., 0.]
        recorded = dict(pose=state["pose"], yaw=0., body=dict(pan=0., tilt=0.), gaze=gaze, ball=point)
        observation = measure(state, gaze, point, geometry[first], radius=geometry["radius"])
        rows, inside = [], []
        for frame, t in enumerate(times, 2):
            row, item = sample(t, False, .5, .25, .5)
            counters = dict(holding_loss=2.+t, return_energy=1.+.25*t, confirmed_energy=.5)
            row.update(observation=observation, frame=frame, goal=counters, drive=item["command"])
            item.update(frame=frame, t=t+1., phase="free")
            rows.append(row)
            inside.append(item)
        write(name+"-prefix", [dict(seconds=1., goal=base)])
        write(name+"-inside", inside)
        write(name, rows)
        player = dict(frames=[{}]+[dict(telemetry=recorded)]*len(times))
        (folder / (name+".html")).write_text('<script id="rw-record">'+json.dumps(player)+'</script>',
                                             encoding="utf8")
        report["results"][name] = dict(prefix_frames=1, free_frames=len(times), seconds=times[-1],
                                       familiar=first, released_on=last, prefix_sha256=prefix+first,
                                       live_sha256="live"+first, seed=1, grasped=False, placed=False,
                                       returned=False, longest_supported_s=0.)
    write("report", report)


class ContinuityCompareTests(TestCase):
    def test_measurements_weight_by_the_following_interval_and_clip_the_last_gap(self):
        rows, inside = zip(sample(.1, True, .5, .25, 1.),
                           sample(.3, False, .25, 0., .8, touched=True),
                           sample(1.2, False, 1., 1., .8))
        result = metrics(rows, inside, 1.)
        self.assertAlmostEqual(result["sampled_s"], .9)
        self.assertAlmostEqual(result["ball_fovea"], .2/.9)
        self.assertAlmostEqual(result["approach_fovea_m_s"], 1.)
        self.assertAlmostEqual(result["approach_outside_m_s"], 0.)
        self.assertAlmostEqual(result["arm_rms"]**2, (.2*.5**2+.7*.25**2)/.9)
        self.assertAlmostEqual(result["effect_rms"]**2, .2*.25**2/.9)
        self.assertAlmostEqual(result["early_ball_fovea"], .2/(1/3-.1))
        self.assertAlmostEqual(result["late_ball_fovea"], 0.)
        self.assertAlmostEqual(result["late_arm_rms"], .25)
        self.assertAlmostEqual(result["middle_effect_to_arm_rms"], 0.)
        self.assertEqual(result["touch_while_below_frames"], 1)
        self.assertEqual(result["first_touch_s"], .3)
        self.assertFalse(result["grasped"])

    def test_unmeasured_effect_is_not_a_zero_or_an_extra_denominator(self):
        rows, inside = zip(sample(.1, None, 1., None, 1.), sample(.5, True, .5, .25, .8),
                           sample(1., False, 0., 0., .8))
        result = metrics(rows, inside, 1.)
        self.assertAlmostEqual(result["effect_to_arm_rms"], .5)
        self.assertAlmostEqual(result["ball_fovea"], 1.)
        self.assertIsNone(result["approach_outside_m_s"])
        inside[1]["effect"] = None
        self.assertIsNone(metrics(rows, inside, 1.)["effect_rms"])
        with self.assertRaises(ValueError):
            metrics(rows[::-1], inside, 1.)

    def test_counters_subtract_habituation_and_never_hide_a_reset(self):
        prefix = [dict(goal=dict(holding_loss=7., confirmed_energy=2.))]
        frames = [dict(seconds=2., goal=dict(holding_loss=9., confirmed_energy=3.))]
        result = energy(prefix, frames)
        self.assertEqual(result["holding_loss_per_s"], 1.)
        self.assertEqual(result["confirmed_energy"], 1.)
        self.assertIsNone(result["loss_replaced"])
        with self.assertRaises(ValueError):
            energy(prefix, frames + [dict(seconds=3., goal=dict(holding_loss=8., confirmed_energy=4.))])

    def test_different_cadence_and_prefix_across_versions_are_descriptive(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            old, new = root/"old", root/"new"
            fixture(old, (.1, .5, 1.), "a")
            fixture(new, (.1, .4, .7, 1.1), "b")
            result = compare(old, new)
            self.assertEqual(result["same_inputs"], dict(a=False, b=False))
            self.assertEqual(result["before"]["summary"]["moved"]["frames"], 6)
            self.assertEqual(result["after"]["summary"]["moved"]["frames"], 8)
            self.assertAlmostEqual(result["after_minus_before"]["all"]["arm_rms"], 0.)
            self.assertAlmostEqual(result["after"]["summary"]["all"]["loss_replaced"], .25)
            with self.assertRaises(ValueError):
                save(result, old/"new.json")
            save(result, root/"report.json")
            with self.assertRaises(FileExistsError):
                save(result, root/"report.json")

    def test_unmatched_states_or_protocols_do_not_pass_as_a_comparison(self):
        with TemporaryDirectory() as name:
            old, new = Path(name)/"old", Path(name)/"new"
            for dest in (old, new):
                fixture(dest, (.1, .5, 1.), "a")
            path = new/"report.json"
            report = json.loads(path.read_bytes())
            report["memory"] = "different"
            path.write_text(json.dumps(report), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Different starting memory"):
                compare(old, new)
            report["results"]["a-b"]["live_sha256"] = "unexpected"
            path.write_text(json.dumps(report), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "unmatched"):
                study(new)
            report["complete"] = False
            path.write_text(json.dumps(report), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "complete"):
                study(new)
