"""multi_task.py — generality test wave architecture vs naive stats.

Тезис: wave architecture — generalist (one pipeline на всё), naive stats —
specialists (each best для один pattern type). Демонстрация через
matrix evaluation:

    Per (detector, conflict_type) AUC. Wave detector consistent across
    conflict types; naive stats каждый optimal только в своей нише.

    Generality metric = min(AUC) across conflict scenarios per detector.

Conflict scenarios:
    phase_scramble — same freq, scrambled phases (canonical phase test)
    freq_mismatch  — каналы slightly detuned around 5 Hz (4-6 Hz spread)
    partial_decoh  — half channels synced, half phase π/2 (group split)
    temporal_chaos — very different freqs (broadband decoherence)

Run: python multi_task.py
"""
from __future__ import annotations

import sys

import numpy as np
import matplotlib.pyplot as plt

from wave_overlay_mvp import DT
from baseline_comparison import (
    N_CHANNELS, FREQ_LO_HZ, FREQ_HI_HZ, DRIVE_FREQ_HZ,
    make_detectors, run_scenario, roc_curve,
)


# ── Conflict scenarios ──────────────────────────────────────────────────

def _coherent(tick):
    """All channels synced 5 Hz, phase 0."""
    t = tick * DT
    return np.full(N_CHANNELS, 2 * np.pi * DRIVE_FREQ_HZ * t)


def _phase_scramble(tick):
    """5 Hz, scrambled per-channel phase offsets."""
    t = tick * DT
    offsets = (np.sin(np.arange(N_CHANNELS) * 1.7 + 3.14) + 1) * np.pi
    return 2 * np.pi * DRIVE_FREQ_HZ * t + offsets


def _freq_mismatch(tick):
    """Каналы detuned around 5 Hz: 4-6 Hz spread, phase 0 at t=0.

    Phases drift apart as ω*t accumulates differently per channel.
    """
    t = tick * DT
    detunings = 0.5 * np.sin(np.arange(N_CHANNELS) * 0.5)  # ±0.5 Hz
    freqs = DRIVE_FREQ_HZ + detunings
    return 2 * np.pi * freqs * t


def _partial_decoh(tick):
    """Half channels synced phase 0, half phase π/2 (90° out).

    Магnitudes look bimodal — group-split conflict.
    """
    t = tick * DT
    offsets = np.zeros(N_CHANNELS)
    offsets[N_CHANNELS // 2:] = np.pi / 2
    return 2 * np.pi * DRIVE_FREQ_HZ * t + offsets


def _temporal_chaos(tick):
    """Каналы carry random freqs (NOT 5 Hz) with scattered phases."""
    t = tick * DT
    rand_freqs = FREQ_LO_HZ + ((np.arange(N_CHANNELS) * 7.3 + 13)
                                % (FREQ_HI_HZ - FREQ_LO_HZ))
    rand_offsets = (np.arange(N_CHANNELS) * 0.317) % (2 * np.pi)
    return 2 * np.pi * rand_freqs * t + rand_offsets


SCENARIOS = [
    ('coherent', _coherent, 0),
    ('phase_scramble', _phase_scramble, 1),
    ('freq_mismatch', _freq_mismatch, 1),
    ('partial_decoh', _partial_decoh, 1),
    ('temporal_chaos', _temporal_chaos, 1),
]


def main(out='multi_task.png'):
    print(f"Multi-task evaluation — {len(SCENARIOS)} scenarios × N detectors")
    print(f"DT={DT}s, {1/DT:.0f} Hz sampling, channel count={N_CHANNELS}")

    # Run all scenarios
    n_ticks = 6000
    print(f"\nRunning {n_ticks} ticks each...")
    results = {}
    for name, fn, label in SCENARIOS:
        scores, labels = run_scenario(fn, n_ticks, lambda t: label)
        results[name] = (scores, labels)
        print(f"  {name}: {len(labels)} eval ticks")

    detector_names = list(results['coherent'][0].keys())
    coh_scores, coh_labels = results['coherent']

    # Compute AUC per (detector, conflict_scenario)
    print(f"\n{'detector':<24} | "
          + ' | '.join(f"{n[:14]:>14}" for n, _, lbl in SCENARIOS if lbl == 1)
          + ' | min_AUC')
    print('-' * 105)

    auc_matrix = {name: {} for name in detector_names}
    for det in detector_names:
        row = []
        for scen, _, label in SCENARIOS:
            if label == 0:
                continue
            cnf_scores, cnf_labels = results[scen]
            combined_scores = np.concatenate([coh_scores[det], cnf_scores[det]])
            combined_labels = np.concatenate([coh_labels, cnf_labels])
            _, _, auc = roc_curve(combined_scores, combined_labels)
            auc_matrix[det][scen] = auc
            row.append(auc)
        min_auc = min(row)
        max_auc = max(row)
        spread = max_auc - min_auc
        row_str = ' | '.join(f"{x:>14.3f}" for x in row)
        print(f"{det:<24} | {row_str} | {min_auc:>7.3f} (spread {spread:.2f})")

    # Generality ranking
    print(f"\n{'detector':<24} | min AUC | mean AUC | max-min spread")
    print('-' * 70)
    rankings = []
    for det in detector_names:
        aucs = list(auc_matrix[det].values())
        min_a = min(aucs)
        mean_a = np.mean(aucs)
        spread = max(aucs) - min_a
        rankings.append((det, min_a, mean_a, spread))
    rankings.sort(key=lambda r: -r[1])  # by min AUC descending
    for det, min_a, mean_a, spread in rankings:
        print(f"{det:<24} | {min_a:>7.3f} | {mean_a:>8.3f} | {spread:>14.3f}")

    # ── Plot ─────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.3)

    colors = {
        'band_coh_mean_aligned': '#7c3aed',
        'band_coh_mean_random': '#a78bfa',
        'phase_var_aligned': '#4f46e5',
        'modality_var': '#10b981',
        'anti_corr': '#f59e0b',
        'zscore_dev': '#ec4899',
    }

    # Heatmap per (detector, scenario)
    ax = fig.add_subplot(gs[0, :])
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
                    color=txt_color, fontsize=9, weight='bold')
    plt.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title('AUC per (detector, conflict scenario) — green = better')

    # Min AUC bar (generality)
    ax = fig.add_subplot(gs[1, 0])
    sorted_dets = sorted(detector_names, key=lambda d: -min(auc_matrix[d].values()))
    min_aucs = [min(auc_matrix[d].values()) for d in sorted_dets]
    bar_colors = [colors.get(d, '#888') for d in sorted_dets]
    ax.bar(range(len(sorted_dets)), min_aucs, color=bar_colors)
    ax.axhline(0.5, color='gray', ls='--', lw=0.6, label='random')
    ax.axhline(0.8, color='red', ls='--', lw=0.6, label='good threshold')
    ax.set_xticks(range(len(sorted_dets)))
    ax.set_xticklabels(sorted_dets, rotation=20, fontsize=8, ha='right')
    ax.set_ylabel('min AUC across scenarios')
    ax.set_title('Generality — min AUC per detector (higher = more general)')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    # Spread bar (consistency)
    ax = fig.add_subplot(gs[1, 1])
    spreads = [(max(auc_matrix[d].values()) - min(auc_matrix[d].values()))
               for d in sorted_dets]
    ax.bar(range(len(sorted_dets)), spreads, color=bar_colors)
    ax.set_xticks(range(len(sorted_dets)))
    ax.set_xticklabels(sorted_dets, rotation=20, fontsize=8, ha='right')
    ax.set_ylabel('AUC spread (max - min)')
    ax.set_title('Specialization — high spread = specialist (depends on scenario)')
    ax.grid(axis='y', alpha=0.3)

    fig.suptitle('Multi-task generality: wave detector vs naive stats',
                 fontsize=13, weight='bold')
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
