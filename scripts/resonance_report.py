"""Render an offline, read-only comparison from resonance_probe measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def write(source, path, *, motor=None, minute=None):
    report = json.loads(source.read_bytes())
    if motor is not None:
        port = json.loads(motor.read_bytes())
        pairs = {(r["seed"], r["crossed"], w) for r in report["trials"] for w in (-1, 1)}
        actual = {(r["seed"], r["crossed"], r["wiring"]) for r in port["trials"]}
        if (report["full"] != port["full"] or pairs != actual or len(pairs) != len(port["trials"])
                or report["repeats"] != 64):
            raise ValueError("Motor histories do not match the sensory experiment")
        report["port"] = port["trials"]
        if "sustained" in port["trials"][0]["traces"]:
            by_history = {(r["seed"], r["crossed"]): r["records"]["quiet"]["trace"]
                          for r in report["trials"]}
            for trial in port["trials"]:
                sensors = by_history[trial["seed"], trial["crossed"]]
                prefix = trial["traces"]["sustained"][:len(sensors)]
                if len(prefix) != len(sensors) or any(any(sample[k] != value for k, value in ref.items())
                                                      for sample, ref in zip(prefix, sensors, strict=True)):
                    raise ValueError("Different sensory responses in the motor study")
            report["minute"] = port["trials"][0]["traces"]["sustained"]
            report["duration"] = port["summary"]["sustained"]
    if minute is not None:
        long_run = json.loads(minute.read_bytes())
        if long_run["quiet"][0] != report["trials"][0]["records"]["quiet"]["trace"][0]:
            raise ValueError("Different initial condition in minute recording")
        report["minute"] = long_run["quiet"]
    data = json.dumps(report, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    path.write_text(page.replace("/*DATA*/", data), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--motor", type=Path)
    parser.add_argument("--minute", type=Path)
    args = parser.parse_args()
    write(args.source, args.output, motor=args.motor, minute=args.minute)
