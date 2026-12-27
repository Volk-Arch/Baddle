"""An autonomous life at a chosen site and a separate sleep, without examiner cues."""
from __future__ import annotations

import argparse
from collections import deque
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from house.runtime import Runtime
from memory.core import TAU_S
from memory.night import SLEEP_S
from scripts.world_life import ObservedLife, freeze, stamp, write
from world import mentor_voice
from world.room_link import DT, SITES, installation


class ExpectationTrace:
    """Passive measurements. Freeze an expectation and compare to later real input.

    The subtraction below removes just this exposure's pending current, holding
    H, MM, inertia and all actual inputs fixed. No alternate action is issued.
    """
    def __init__(self):
        self.history = deque(maxlen=31)

    def read(self, bc, channels, t):
        rest = bc.expectation()
        if rest is None or bc._front is None or not hasattr(bc._motor_wave, "norm"):
            self.history.clear()
            return None
        front = bc._front[1]
        current = bc._motor_wave
        direct = bc._direct_wave
        drive, base = bc.motor_sources(rest)
        command = bc.motor_output(channels, current, direct, previous=bc._opening_before)

        def contribution(without, background):
            alternative = current - bc.motor_response(0., drive - without, DT)
            bypass = direct - bc.motor_response(0., base - background, DT)
            return command - bc.motor_output(channels, alternative, bypass, previous=bc._opening_before)

        effect = contribution(*bc.motor_sources(None))
        recoil = contribution(*bc.motor_sources(rest, elastic=False)) if bc._recoil is not None else command * 0.
        rms = float(rest.norm()) * bc.x_min
        # Instantaneous free loss per second, distinct from both confirmation
        # and the body's integrated squared actuator effort.
        record = dict(rms=rms, holding_power=2.*rms**2 / TAU_S,
                      holding_loss=float(bc.holding_loss), confirmed_energy=float(bc.confirmed_energy),
                      return_energy=float(bc.return_energy),
                      heat=0. if bc._heat is None else float(bc._heat),
                      intent_rms=float(command.square().mean().sqrt()),
                      effect_rms=float(effect.square().mean().sqrt()),
                      strain_rms=0. if bc._strain is None else float(bc._strain.norm()) * bc.x_min,
                      recoil_rms=float(recoil.square().mean().sqrt()), recoil_delta=recoil.tolist(),
                      delta=effect.tolist())
        for delay in (1, 10, 30):
            if len(self.history) < delay:
                continue
            start, held, raw = self.history[-delay]
            motion = front - raw
            if not held.norm() > 0:
                continue

            def similarity(a, b):
                power = a.norm() * b.norm()
                return float((a.conj() @ b).real / power) if power > 0 else None

            record[str(delay)] = dict(span=t-start, persistence=similarity(held, rest),
                                      approach=similarity(held, motion),
                                      motion_rms=float(motion.norm()) * bc.x_min,
                                      shift=float((held.conj() @ motion).real * bc.x_min**2))
        self.history.append((t, rest.clone(), front.clone()))
        return record


class FovealTrace:
    """Compare consecutive foveal samples to the *earlier* expectation.

    The two appearances use the same background and projection. A new target
    can neither improve nor spoil the score of the preceding movement.
    """
    def __init__(self):
        self.previous = None

    def read(self, rt):
        from vision.eye import VIEW_PARTS, view_at
        eye = rt.vision._sight
        if eye is None:
            self.previous = None
            return None
        # No grouping mask or accumulated texture from outside the fovea.
        view = view_at(eye, [eye.gaze], None, None, VIEW_PARTS)
        return self.compare(rt.substrate.belief_core, rt.thing.cortex, view,
                            continuous=rt.vision._current is not None)

    def compare(self, bc, cortex, view, *, continuous):
        import torch
        last, self.previous = self.previous, None
        if not np.isfinite(view).all() or not np.ptp(view):
            return None
        sample = cortex._units(view)
        code = cortex.codes(view)
        goal = bc.expectation()
        if goal is not None and goal.norm() > 0 and code.norm() > 0:
            self.previous = goal.clone(), code, sample - code
        if last is None:
            return None
        target, start, background = last
        end = sample - background
        if end.norm() == 0:
            return None
        phases = bc.project_rows(torch.cat((start, end)))
        z = torch.exp(1j * phases).to(target.dtype)
        before, after = ((z @ target.conj()).real / (np.sqrt(bc.n) * target.norm())).tolist()
        return dict(before=before, after=after, gain=after-before, continuous=continuous)


class ObservedRuntime(Runtime):
    """Read the same probes by value before and after each ordinary consolidation."""
    observer = None
    right_frame = None

    def see(self, frame, frame_right, law, dt, *, defer_gaze=False):
        self.right_frame = frame_right
        return super().see(frame, frame_right, law, dt, defer_gaze=defer_gaze)

    def sleep(self, span_s=SLEEP_S):
        obs = self.observer
        if obs is None:
            return super().sleep(span_s)
        with self._core:
            before = obs.responses()
            # A natural night starts before the last exposure is logged.
            # Read the counters here, before wake_at clears them.
            bc = self.substrate.belief_core
            energy = dict(holding_loss=float(bc.holding_loss), confirmed_energy=float(bc.confirmed_energy),
                          return_energy=float(bc.return_energy))
            info = super().sleep(span_s)
            obs.trace.history.clear()
            obs.fovea.previous = None
            obs.sleeps.append(dict(at=stamp(), frame=obs.learner.steps, exposure_s=obs.learner.steps * DT,
                                   substrate_s=self._clock - obs.learner.started,
                                   span=span_s, terminal=obs.stopped, before=before,
                                   after=obs.responses(), energy=energy, replay=info))
            write(obs.output / "sleep.json", obs.sleeps)
            return info


class Lesson(ObservedLife):
    def __init__(self, rt, out, seconds, images, log, audio, continuous, velocity=None, *, right=None,
                 wall_hz=None, site="lesson"):
        super().__init__(rt, site, out, seconds, images, log, continuous=continuous, velocity=velocity,
                         wall_hz=wall_hz)
        self.audio = audio
        self.right = right
        self.trace = ExpectationTrace()
        self.fovea = FovealTrace()
        self.sleeps = []
        self.stopped = False

    def responses(self):
        bc = self.rt.substrate.belief_core
        return {str(i): list(bc.motor_read(self.learner.channels, z).values())
                for i, z in self.cues.items()}

    def _tick_done(self, frame, sim_dt):
        # The learner has already responded. Log the operator's view and the
        # actual acoustic mixture, including gaps between successive exposures.
        exposure = self.rewind.exposure(self.frames + 1)
        scene = self.rt.world_state["physics"]
        self.stats["audio_offset"] = self.audio.tell()
        self.stats["audio_bytes"] = len(exposure.pcm)
        self.stats["phrase"] = (scene.get("lesson") or {}).get("last")
        self.stats["ticks_total"] = scene["ticks"]
        # Observer only, after the action has been issued. No tracking data
        # enters a receptor or an efference copy.
        if scene.get("mentor"):
            self.stats["mentor"].update(hands=scene["mentor"]["hands"], yaw=scene["mentor"]["yaw"])
        self.stats["palms"] = [scene[name] for name in ("hand", "left_hand") if name in scene]
        self.stats["velocity"] = scene["servo"].get("velocity", False)
        sight = self.rt.vision._sight
        self.stats["vergence"] = None if sight is None else float(sight.verge)
        self.stats["retinal_overlap"] = self.rt.gaze.retinal_overlap
        self.stats["fovea"] = self.fovea.read(self.rt)
        # Keep the original three-view file compatible with existing players.
        if self.right is not None and self.rt.right_frame is not None:
            with BytesIO() as buf:
                Image.fromarray(self.rt.right_frame).save(buf, "JPEG", quality=85)
                self.stats["right_offset"] = self.right.tell()
                self.stats["right_bytes"] = self.right.write(buf.getvalue())
            self.right.flush()
        self.stats["goal"] = self.trace.read(self.rt.substrate.belief_core, self.learner.channels,
                                             self.learner.elapsed)
        self.audio.write(exposure.pcm)
        super()._tick_done(frame, sim_dt)
        if self.frames % 30 == 0:
            self.audio.flush()


def save(rt, target):
    result = rt.save(target, activate=False)
    if not result["ok"]:
        raise RuntimeError(result["error"])
    return result


def main(out, seconds, continuous=True, *, velocity=None, wall_hz=None, site="lesson"):
    os.environ.update(BADDLE_WORLD_WEB="0", BADDLE_WORLD_FEED="0")
    if site in mentor_voice.SITES:
        mentor_voice.prepare(installation()[0])
    out = out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    freeze(out)
    recorder = out/"source"/"mentor_life.py"
    shutil.copyfile(__file__, recorder)
    manifest = out/"source.json"
    hashes = json.loads(manifest.read_text(encoding="utf-8"))
    hashes[recorder.name] = sha256(recorder.read_bytes()).hexdigest()
    write(manifest, hashes)
    rt = ObservedRuntime(auto_load=False, data_path=out/"final.baddle")
    rt.speech_mode = "wave"
    rt.use_text_labels = rt.substrate.belief_core._use_labels = False
    write(out/"run.json", dict(started=stamp(), seconds=seconds, site=site, web=False,
                                continuous=continuous, wall_hz=wall_hz, velocity=bool(velocity), effort=velocity is None,
                                source=sha256(manifest.read_bytes()).hexdigest(),
                                control="reciprocal-mm", feed=False, parent=None, arms=2,
                                voice="wave", labels=False, audio_rate=mentor_voice.RATE))
    save(rt, out/"initial.baddle")
    with (out/"views.bin").open("xb") as images, (out/"room.pcm").open("xb") as audio, \
            (out/"right.bin").open("xb") as right, \
            (out/"timeline.jsonl").open("x", encoding="utf-8") as log:
        life = Lesson(rt, out, seconds, images, log, audio, continuous, velocity=velocity, right=right,
                      wall_hz=wall_hz, site=site)
        rt.observer = life
        life.start()
        life.thread.join()
        life.stopped = True
    if life.frames:
        life.read_cues(life.frames)
    result = save(rt, out/"final.baddle")
    write(out/"events.json", life.events)
    if life.error:
        write(out/"error.json", dict(now=stamp(), frames=life.frames, error=life.error_tb))
        raise RuntimeError(life.error_tb)
    # No new exposure, feedback or training loop between the two saves.
    night = rt.sleep(SLEEP_S)
    wake = save(rt, out/"after-sleep.baddle")
    write(out/"end.json", dict(now=stamp(), frames=life.frames, error=None, summary=life.summary,
                               result=result, sleep=night, after=wake))
    print("Finished", life.frames, "frames,", len(life.sleeps), "sleeps", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--site", choices=SITES, default="lesson", help="Starting site in Baddle World")
    parser.add_argument("--seconds", type=int, default=900, help="Wall time per lesson (default 15 minutes)")
    parser.add_argument("--lockstep", action="store_true")
    parser.add_argument("--wall-hz", type=int, help="Fixed physics ticks per wall second (1–60, default adaptive)")
    parser.add_argument("--servo", choices=("effort", "velocity", "position"), default="effort",
                        help="Active effort against passive joints, or either legacy servo")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("Expected positive duration")
    if args.wall_hz is not None and (not 1 <= args.wall_hz <= 60 or args.lockstep):
        parser.error("--wall-hz requires continuous physics and a value between 1 and 60")
    main(args.out, args.seconds, not args.lockstep, site=args.site,
         velocity=None if args.servo == "effort" else args.servo == "velocity", wall_hz=args.wall_hz)
