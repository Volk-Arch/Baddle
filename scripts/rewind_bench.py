"""Scripted apparatus check, never called by the learner. Undo uses the camera record alone."""
from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from world.room_link import Room
from world.room import telemetry
from world.assembly import evidence
from world.rewind import Rewind
from api.rewind_export import export_html


def unit(x):
    return max(-1., min(1., x))


class Fixture:
    # Fixed geometric calibration of the overhead camera, not the modules.
    PP_METRE = 450/1.20

    def __init__(self, world, folder):
        self.room = world
        self.folder = folder
        self.log = Rewind()
        self.latest = None
        self.truth = []

    def tick(self, count=1, **controls):
        for _ in range(count):
            frame = self.room.step(**controls)
            self.latest = frame
            self.log.push(frame.seq, frame.views, telemetry(frame, controls))
            # Record for the separate scorer. Not used to position the arm or to reconstruct.
            self.truth.append(dict(frame=frame.seq, held=frame.state["held"],
                                   positions=[row[0] for row in frame.state["props"][-4:]]))

    def position(self, x=None, y=None, reach=None, grip=0):
        # Manual test controller, only joint encoders are read here.
        for _ in range(24):
            body = self.latest.senses.body
            delta = [0. if goal is None else goal-body[key]*scale
                     for goal, key, scale in ((x,"slide",.72),(y,"lift",1.48),(reach,"reach",1.19))]
            if max(map(abs,delta)) < .002:
                return
            self.tick(slide=unit(delta[0]/.082)*.8, lift=unit(delta[1]/.082)*.8,
                      reach=unit(delta[2]/.082)*.8, grip=grip)
        raise RuntimeError(f"Hand blocked at frame {self.latest.seq}: {delta}")

    def photo(self, name):
        for i, jpg in enumerate(self.latest.views):
            (self.folder / f"{name}-{i}.jpg").write_bytes(jpg)

    def move(self, origin, target):
        x = (origin[0]-399.5)/self.PP_METRE
        depth = min(1.189, 24.86-23.748 - (origin[1]-224.5)/self.PP_METRE)
        self.position(x, 1.46, depth)
        self.tick(6, lift=-.42, grip=1.)
        if not self.latest.senses.body["touch"]:
            raise RuntimeError(f"No contact at {origin}, frame {self.latest.seq}")
        self.position(y=1.466, grip=1.)
        self.tick(2)
        self.position(x=x+(target[0]-origin[0])/self.PP_METRE,
                      reach=min(1.19,depth+(origin[1]-target[1])/self.PP_METRE))
        self.tick(3)
        self.position(y=1.36)
        self.tick(5, grip=-1.)
        self.position(y=1.46)
        self.position(reach=.405)
        self.tick(5)

    def score(self):
        # Ground truth enters only here, *after* all camera decisions.
        data = evidence(self.log.snapshot())
        errors = []
        for row in self.truth:
            for code, (u,v) in data["tags"][row["frame"]].items():
                x, _, z = row["positions"][code-1]
                dx = (u-399.5)/self.PP_METRE-(x-2)
                dz = (v-224.5)/self.PP_METRE-(z-23.748)
                errors.append((dx*dx+dz*dz)**.5*1000)
        residuals = []
        for initial, final in zip(self.truth[0]["positions"], self.truth[-1]["positions"]):
            residuals.append(round(sum((a-b)**2 for a,b in zip(initial,final))**.5*1000, 2))
        errors.sort()
        return dict(visible=len(errors), frames=self.latest.seq, expected_markers=4,
                    median_error_mm=round(errors[len(errors)//2],3), p95_error_mm=round(errors[int(.95*len(errors))],3),
                    rest_error_mm=residuals, moves=data["moves"], count=len(data["moves"]))


def camera_only(frames,path):
    """Emit only the top JPEGs as a conventional silent MP4. No states, detections or overlays."""
    encoder=shutil.which("ffmpeg")
    if not encoder:
        raise RuntimeError("ffmpeg missing")
    args=[encoder,"-n","-v","error","-nostdin","-f","rawvideo","-pix_fmt","rgb24","-s","800x450",
          "-framerate","10","-i","pipe:0","-an","-c:v","libx264","-crf","18","-threads","2",
          "-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as p:
        for frame in frames:
            with Image.open(BytesIO(frame.views[1])) as image:
                p.stdin.write(image.convert("RGB").tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Failed to encode the top camera")


def run(out, camera=False):
    out.mkdir(exist_ok=True,parents=True)
    with Room("bench") as room:
        f = Fixture(room,out)
        try:
            f.tick(8)
            f.photo("start")
            first = evidence(f.log.snapshot())["starts"]
            for code in (4,2,3,1):
                x,y = first[code]["xy"]
                f.move((x,y), (399.5+(-.575 if x<399.5 else .575)*f.PP_METRE, y))
                f.photo(f"pulled-{code}")
                print("Out",code,f.latest.seq,evidence(f.log.snapshot())["moves"][-1:],flush=True)
            f.tick(8)
            moves = evidence(f.log.snapshot())["moves"]
            if len(moves)!=4:
                raise RuntimeError(f"Expected four observed moves, got {moves}")
            for move in reversed(moves):
                f.move(move["target"],move["origin"])
                print("Back",move["code"],f.latest.seq,flush=True)
            f.tick(8)
            f.photo("end")
        finally:
            if f.latest:
                f.photo("last")
                report = f.score()
                (out/"accuracy.json").write_text(json.dumps(report, indent=2),encoding="utf-8")
                with (out/"Service.html").open("wb") as archive:
                    archive.writelines(export_html(f.log.snapshot(), caption=
                        "Сервисный стол  ·  демонстрация стенда. Разборка по сценарию, обратная сборка по данным верхней камеры."))
        print("Camera validation", {k:v for k,v in report.items() if k!="moves"})
        if camera:
            camera_only(f.log.snapshot(),out/"Bench-camera.mp4")
        if (report["count"] != 8 or max(report["rest_error_mm"]) > 20 or report["p95_error_mm"]>5
                or [m["code"] for m in report["moves"]] != [4,2,3,1,1,3,2,4]):
            raise RuntimeError("Camera reconstruction failed verification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--camera-video",action="store_true",help="Also create a silent MP4 for single-camera tests.")
    options=parser.parse_args()
    run(options.output,options.camera_video)
