"""wave_archetype_report.py — analysis для archetype pilot data.

Reads `data/detector_archetypes.jsonl` (collected через cognitive_loop
hook когда detectors fire). Per detector computes:

  - n_samples: how many firings recorded
  - mean_phase: circular mean over samples (the archetype)
  - within_tightness: avg pairwise circular_similarity внутри detector group
                     (high = phase pattern reliably similar при firings)
  - between_divergence: avg circular_similarity к archetypes других detectors
                        (low = different detectors have distinct patterns)

Empirically validates 13ch State Vector intuition / archetype pilot direction:

  - High tightness + low between-divergence per detector → phase patterns
    cleanly cluster per detector → encoding works → migrate candidates
  - Low tightness OR high between-divergence → semantic external к substrate
    → bilateral substrate confirmed empirically

Run: `python tools/wave_archetype_report.py`

Optional: `python tools/wave_archetype_report.py --detector detect_X`
   focuses на single detector.

Output: markdown table + suggested migration candidates list.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import defaultdict
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Force UTF-8 stdout
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def circular_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1 - |⟨e^i·(a-b)⟩| ∈ [0, 1]. 1 = perfectly aligned phase pattern."""
    if a.shape != b.shape or len(a) == 0:
        return 0.0
    diff = a - b
    return float(np.abs(np.exp(1j * diff).mean()))


def circular_mean(phases_list: list[np.ndarray]) -> np.ndarray:
    """Circular mean over multiple phase vectors."""
    if not phases_list:
        return np.zeros(0)
    stacked = np.stack(phases_list)  # (n_samples, n_units)
    cos_sum = np.cos(stacked).sum(axis=0)
    sin_sum = np.sin(stacked).sum(axis=0)
    return np.arctan2(sin_sum, cos_sum) % (2 * np.pi)


def load_samples(path: Path) -> dict[str, list[dict]]:
    """Load detector firings grouped by detector name."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    if not path.exists():
        return grouped
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            grouped[entry["detector"]].append(entry)
    return grouped


def analyze(grouped: dict[str, list[dict]]) -> list[dict]:
    """Per-detector compute archetype + tightness; cross-detector divergence."""
    archetypes: dict[str, np.ndarray] = {}
    results: list[dict] = []

    # Compute mean phase + within-tightness per detector
    for det_name, samples in grouped.items():
        phases_list = [np.asarray(s["phases"]) for s in samples]
        n = len(phases_list)
        if n < 2:
            results.append({
                "detector":     det_name,
                "n_samples":    n,
                "tightness":    None,
                "skip_reason":  "need ≥2 samples for tightness",
            })
            if n == 1:
                archetypes[det_name] = phases_list[0]
            continue
        mean_phase = circular_mean(phases_list)
        # Within-tightness — avg sim of each sample к mean
        sims = [circular_similarity(p, mean_phase) for p in phases_list]
        tightness = float(np.mean(sims))
        archetypes[det_name] = mean_phase
        results.append({
            "detector":  det_name,
            "n_samples": n,
            "tightness": tightness,
            "mean_phase": mean_phase,
        })

    # Compute between-divergence — для each detector, avg sim к archetypes других
    for r in results:
        det = r["detector"]
        if r.get("tightness") is None or det not in archetypes:
            continue
        my_arch = archetypes[det]
        other_sims = [
            circular_similarity(my_arch, archetypes[d])
            for d in archetypes if d != det
        ]
        r["between_divergence"] = (1.0 - float(np.mean(other_sims))
                                     if other_sims else 1.0)

    return results


def print_report(results: list[dict]) -> None:
    """Markdown table + interpretation."""
    print("# Archetype pilot report\n")
    if not results:
        print("**No data.** Run Baddle some time first to accumulate firings.")
        return

    total = sum(r["n_samples"] for r in results)
    print(f"Total firings: **{total}** across **{len(results)}** detectors\n")

    print(f"| Detector | Samples | Tightness | Divergence | Verdict |")
    print(f"|---|---:|---:|---:|---|")

    migration_candidates = []
    bilateral_confirms = []

    for r in sorted(results, key=lambda x: -x["n_samples"]):
        det = r["detector"]
        n = r["n_samples"]
        tight = r.get("tightness")
        div = r.get("between_divergence")
        if tight is None:
            verdict = "insufficient samples"
            print(f"| {det} | {n} | — | — | {verdict} |")
            continue
        # Verdict heuristic
        if tight >= 0.7 and (div is None or div >= 0.3):
            verdict = "✅ archetypable (migrate candidate)"
            migration_candidates.append((det, tight, div))
        elif tight < 0.4:
            verdict = "❌ phase pattern не cluster (semantic external)"
            bilateral_confirms.append((det, tight))
        else:
            verdict = "⏸ ambiguous (more samples)"
        tight_str = f"{tight:.2f}"
        div_str = f"{div:.2f}" if div is not None else "—"
        print(f"| {det} | {n} | {tight_str} | {div_str} | {verdict} |")

    print()
    print("## Interpretation\n")
    print("- **Tightness ≥ 0.7** — phase pattern reliably similar при firings (archetypable)")
    print("- **Divergence ≥ 0.3** — different detectors have distinguishable patterns")
    print("- **Tightness < 0.4** — semantic NOT в substrate dynamics (bilateral confirmed)")
    print()

    if migration_candidates:
        print("## ✅ Migration candidates\n")
        for det, t, d in migration_candidates:
            d_str = f"{d:.2f}" if d is not None else "—"
            print(f"- `{det}` (tightness {t:.2f}, divergence {d_str})")
        print()
        print(f"**{len(migration_candidates)}** detectors phase-archetypable → "
              "consider phase-pattern matcher для these. Saves ~80 LOC each.")
    else:
        print("## No clear migration candidates yet\n")
        print("Either (a) insufficient samples (run longer), (b) substrate too "
              "generic для detection encoding, (c) detector semantics external "
              "к phase dynamics. Either way — bilateral substrate stays.")
    print()

    if bilateral_confirms:
        print("## ❌ Bilateral confirmed (semantics external)\n")
        for det, t in bilateral_confirms:
            print(f"- `{det}` (tightness {t:.2f}) — phase pattern не cluster, "
                  "semantic external к substrate")
        print()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Archetype pilot analysis")
    parser.add_argument("--path", default="data/detector_archetypes.jsonl",
                         help="Path to detector_archetypes.jsonl")
    parser.add_argument("--detector",
                         help="Focus на single detector (else all)")
    args = parser.parse_args()

    path = Path(args.path)
    grouped = load_samples(path)

    if not grouped:
        print(f"# Archetype pilot report\n\n**No data.** Path: `{path}`")
        print(f"\nRun Baddle production some time first; cognitive_loop will "
              "append per-detector firing к this jsonl.")
        return

    if args.detector:
        if args.detector not in grouped:
            print(f"Detector `{args.detector}` not in data. Available: "
                  f"{', '.join(sorted(grouped.keys()))}")
            return
        grouped = {args.detector: grouped[args.detector]}

    results = analyze(grouped)
    print_report(results)


if __name__ == "__main__":
    main()
