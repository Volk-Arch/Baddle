"""List possible signal scalings, gates and calibration constants for review.

Static inventory, not a list of bugs. The sample is a real RoomBody attached
to synthetic RGB, PCM and encoders, with no world or memory file. A missed
line merely means this short sample did not exercise it.
"""
from __future__ import annotations

import argparse
import ast
import csv
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("body", "hearing", "house", "memory", "speech", "vision", "world")
OPS = (ast.Mult, ast.Div, ast.FloorDiv, ast.Pow, ast.Mod)
SHAPING = {"clip", "clamp", "clamp_min", "clamp_max", "maximum", "minimum",
           "lerp_", "mul_", "div_", "tanh", "sgn", "sign", "norm", "normalize",
           "where", "exp", "expm1", "unit", "unit_rows", "cancellation_gain"}


def candidates(source):
    lines = source.splitlines()
    hits = {}
    owners = {}

    class Inspect(ast.NodeVisitor):
        scope = ()

        def visit_FunctionDef(self, node):
            old = self.scope
            self.scope = (*old, node.name)
            self.generic_visit(node)
            self.scope = old

        visit_AsyncFunctionDef = visit_ClassDef = visit_FunctionDef

        def generic_visit(self, node):
            tag = None
            if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, OPS):
                tag = type(node.op).__name__
            elif isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", None))
                if name in SHAPING:
                    tag = name
            elif isinstance(node, ast.Constant) and type(node.value) in (int, float, complex):
                if node.value not in (0, 1):
                    tag = "number"
            elif isinstance(node, ast.Compare) and any(isinstance(op, (ast.Lt, ast.Gt, ast.LtE, ast.GtE))
                                                        for op in node.ops):
                tag = "threshold"
            if tag:
                owners[node.lineno] = ".".join(self.scope)
                hits.setdefault(node.lineno, set()).add(tag)
            super().generic_visit(node)

    Inspect().visit(ast.parse(source))
    for n, tags in sorted(hits.items()):
        yield n, owners[n], " ".join(sorted(tags)), lines[n-1].strip()


def trace_room():
    import numpy as np
    from unittest.mock import patch
    from house.runtime import Runtime
    from house.substrate import Substrate
    from memory.field import BeliefCore
    from memory.hippocampus import Hippocampus
    from scripts.vision_probe import image
    from world.room import RoomBody
    from world.room_link import (DT, SUBSTEPS, DUAL_PORTS, DUAL_SENSES,
                                 LOAD_SENSES, DriveHistory, Observation)
    from hearing.cochlea import SR

    root = str(ROOT) + os.sep
    ticks = set()

    def trace(frame, event, arg):
        path = frame.f_code.co_filename
        if not path.startswith(root) or path[len(root):].split(os.sep, 1)[0] not in PACKAGES:
            return None
        if event == "line":
            ticks.add((path, frame.f_lineno))
        return trace

    bc = BeliefCore(512, k_bonds=16)
    with patch.object(Substrate, "fresh", return_value=Substrate(Hippocampus(), bc)):
        rt = Runtime(auto_load=False)
    body = RoomBody(rt, dual=True, effort=True)
    rng = np.random.default_rng(117)
    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        for i in range(12):
            camera = image((4*i-24, 0))
            pcm = rng.normal(0., .01, round(DT*SR)).astype(np.float32)
            pose = np.full((SUBSTEPS, len(DUAL_SENSES)), .1)
            drive = np.full((SUBSTEPS, len(DUAL_PORTS)), .1*(-1)**i)
            loads = np.zeros((SUBSTEPS, len(LOAD_SENSES)))
            loads[:, 0] = i / 12
            body.respond(Observation(camera, camera, {}, pcm), DriveHistory(drive, pose, 0, loads))
    finally:
        sys.settrace(previous)
    return ticks


def inventory(output, trace=False):
    ticks = trace_room() if trace else set()
    total = active = files = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8-sig", newline="") as f:
        table = csv.writer(f, delimiter="\t")
        table.writerow(["file", "line", "function", "seen_in_sample", "operations", "source"])
        for package in PACKAGES:
            for path in sorted((ROOT/package).rglob("*.py")):
                files += 1
                for n, name, tags, line in candidates(path.read_text(encoding="utf-8-sig")):
                    used = int((str(path), n) in ticks)
                    table.writerow([path.relative_to(ROOT).as_posix(), n, name, used if trace else "", tags, line])
                    total += 1
                    active += used
    print(f"{files} files, {total} candidate lines, {active} observed in sample" if trace
          else f"{files} files, {total} candidate lines")


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trace", action="store_true")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    inventory(args.output, args.trace)
