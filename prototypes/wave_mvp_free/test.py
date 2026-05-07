"""test.py — quick verification parameter-free wave architecture.

Multi-task generality test:
    coherent — channels phase 0 (all aligned)
    phase_scramble — каждый channel scrambled phase
    rotating_aligned — channels rotate at common rate, aligned phases
    rotating_scrambled — channels rotate, scrambled phases
    chaos — random phases per tick (white noise)

Per-detector AUC vs coherent. Single FreeResonator detector uses global
coherence. Naive baseline — variance of cos(channel_phases) (instantaneous
spread).

Run: python test.py
"""
from __future__ import annotations

import sys
import numpy as np
import matplotlib.pyplot as plt

from core import FreeResonator


N_CHANNELS = 24
N_UNITS = 64


# ── Scenarios — все output channel phases per tick ──────────────────────

def _coherent(tick):
    """Static channels phase 0."""
    return np.zeros(N_CHANNELS)


def _phase_scramble(tick):
    """Static channels with scrambled phases."""
    return (np.sin(np.arange(N_CHANNELS) * 1.7 + 3.14) + 1) * np.pi


def _rotating_aligned(tick):
    """Channels rotate at common rate, all phase 0 at t=0."""
    common_velocity = 0.3  # rad per tick — IS this magic? No: any nonzero rate works
    return np.full(N_CHANNELS, common_velocity * tick % (2 * np.pi))


def _rotating_scrambled(tick):
    """Channels rotate at common rate, with scrambled offsets."""
    common_velocity = 0.3
    offsets = (np.sin(np.arange(N_CHANNELS) * 1.7 + 3.14) + 1) * np.pi
    return (common_velocity * tick + offsets) % (2 * np.pi)


def _chaos(tick):
    """Каждый tick — fresh random phases (white noise input)."""
    np.random.seed(tick * 7919 + 12345)
    return np.random.uniform(0, 2 * np.pi, N_CHANNELS)


SCENARIOS = [
    ('coherent', _coherent, 0),
    ('phase_scramble', _phase_scramble, 1),
    ('rotating_aligned', _rotating_aligned, 0),
    ('rotating_scrambled', _rotating_scrambled, 1),
    ('chaos', _chaos, 1),
]


# ── Detectors ─────────────────────────────────────────────────────────────

class WaveDetector:
    """Single-pipeline detector через global coherence FreeResonator."""
    name = 'wave_coherence'

    def __init__(self, seed=42):
        self.r = FreeResonator(n_units=N_UNITS, n_channels=N_CHANNELS, seed=seed)

    def update(self, channel_phases):
        self.r.step(channel_phases)
        # Score = 1 - R: higher when scattered (conflict-like)
        return 1.0 - self.r.coherence()


class NaiveSpreadDetector:
    """Variance trёх equal-block channel cosines.
    Naive: instantaneous channel value spread."""
    name = 'naive_spread'

    def update(self, channel_phases):
        ch_cos = np.cos(channel_phases)
        n_per_block = N_CHANNELS // 3
        means = [ch_cos[i*n_per_block:(i+1)*n_per_block].mean()
                 for i in range(3)]
        return float(np.var(means))


# ── Run + evaluate ────────────────────────────────────────────────────────

def run_scenario(scenario_fn, n_ticks, label_fn, seed=42, warmup=200):
    """Run scenario, return per-detector scores + labels."""
    np.random.seed(seed)
    detectors = [WaveDetector(seed=seed), NaiveSpreadDetector()]
    scores = {d.name: [] for d in detectors}
    labels = []
    for tick in range(n_ticks):
        ch_phases = scenario_fn(tick)
        labels.append(int(label_fn(tick)))
        for d in detectors:
            scores[d.name].append(d.update(ch_phases))
    return ({n: np.array(s[warmup:]) for n, s in scores.items()},
            np.array(labels[warmup:]))


def roc_curve(scores, labels):
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(-scores)
    l_sorted = labels[order]
    tp = fp = 0
    fpr_list = [0.0]
    tpr_list = [0.0]
    for lbl in l_sorted:
        if lbl:
            tp += 1
        else:
            fp += 1
        fpr_list.append(fp / n_neg)
        tpr_list.append(tp / n_pos)
    fpr = np.array(fpr_list)
    tpr = np.array(tpr_list)
    auc = 0.0
    for i in range(1, len(fpr)):
        auc += (fpr[i] - fpr[i-1]) * (tpr[i] + tpr[i-1]) / 2
    return float(auc)


def main():
    print(f"Parameter-free wave architecture test")
    print(f"N_UNITS={N_UNITS}, N_CHANNELS={N_CHANNELS}, no magic strengths\n")

    n_ticks = 1500
    print(f"Running {n_ticks} ticks each scenario...")
    results = {}
    for name, fn, label in SCENARIOS:
        scores, labels = run_scenario(fn, n_ticks, lambda t: label)
        results[name] = (scores, labels)

    coh_scores, coh_labels = results['coherent']

    detector_names = list(results['coherent'][0].keys())
    print(f"\n{'detector':<18} | "
          + ' | '.join(f"{n[:18]:>18}" for n, _, lbl in SCENARIOS if lbl == 1))
    print('-' * 90)

    auc_matrix = {name: {} for name in detector_names}
    for det in detector_names:
        row = []
        for scen, _, label in SCENARIOS:
            if label == 0:
                continue
            cnf_scores, cnf_labels = results[scen]
            combined_scores = np.concatenate([coh_scores[det], cnf_scores[det]])
            combined_labels = np.concatenate([coh_labels, cnf_labels])
            auc = roc_curve(combined_scores, combined_labels)
            auc_matrix[det][scen] = auc
            row.append(auc)
        row_str = ' | '.join(f"{x:>18.3f}" for x in row)
        min_auc = min(row)
        print(f"{det:<18} | {row_str}  min={min_auc:.3f}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    conflict_scenarios = [n for n, _, lbl in SCENARIOS if lbl == 1]
    matrix = np.array([
        [auc_matrix[det][scen] for scen in conflict_scenarios]
        for det in detector_names
    ])
    im = ax.imshow(matrix, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    ax.set_xticks(range(len(conflict_scenarios)))
    ax.set_xticklabels(conflict_scenarios, rotation=15, ha='right')
    ax.set_yticks(range(len(detector_names)))
    ax.set_yticklabels(detector_names)
    for i in range(len(detector_names)):
        for j in range(len(conflict_scenarios)):
            txt_color = 'white' if matrix[i, j] < 0.5 else 'black'
            ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center',
                    color=txt_color, fontsize=10, weight='bold')
    plt.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title('Parameter-free wave: AUC per (detector, conflict)\n'
                 'wave_coherence — single pipeline; naive_spread — block-mean variance')
    fig.savefig('test_results.png', dpi=120, bbox_inches='tight')
    print("\nSaved: test_results.png")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
