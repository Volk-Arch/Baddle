"""multi_task.py — AUC matrix wave_mvp_free vs naive stats.

ВАЖНО: результат показывает что **wave architecture НЕ fits**
binary «coherent vs conflict» AUC framework как naive stats делают.

Wave detectors (wave_R, wave_D) измеряют **engagement / learning activity**:
    - Coherent rotating input → uniform drive → меньше Hebbian variability → low R
    - Conflict scenarios → diverse drive → more learning → higher R/D

Это означает wave AUC < 0.5 — fires opposite expected direction.
Naive `modality_var` тривиально AUC=1.0 потому что `cos(coherent rotating)`
gives uniform values → block means equal → variance 0.

Real wave generality НЕ в этом тесте. Это в functional capabilities:
    - Reverse recall (100% chronological reconstruction)
    - Predictive rollout (snapshot/restore branches)
    - Spontaneous emissions (focus/dissonance/recall events)
    - Loop closure (self-referential feedback)
    - Holographic memory (W matrices retain shadow)

Naive stats — single number per tick, без этих functionality.

Этот тест сохранён как honest documentation: wave architecture's value
не в AUC binary classification на synthetic scenarios.

Run: python multi_task.py
"""
from __future__ import annotations

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent.parent))
from collections import deque

import numpy as np
import matplotlib.pyplot as plt

from src.wave_engine.resonator import RelationalResonator, TimeWaves


N_UNITS = 64
N_INPUT_CHANNELS = 24
N_TIME_CHANNELS = 3
N_CHANNELS = N_INPUT_CHANNELS + N_TIME_CHANNELS  # 27 (no feedback для clean test)

DRIVE_RATE = 0.1  # baseline rotation rate (rad/tick)


# ── Scenarios — output channel phases (rad) ──────────────────────────────

def _coherent(tick):
    """Все channels rotating at common rate."""
    return np.full(N_INPUT_CHANNELS, DRIVE_RATE * tick % (2 * np.pi))


def _phase_scramble(tick):
    """Same rate, scrambled offsets per channel."""
    base = DRIVE_RATE * tick
    offsets = (np.sin(np.arange(N_INPUT_CHANNELS) * 1.7 + 3.14) + 1) * np.pi
    return (base + offsets) % (2 * np.pi)


def _freq_mismatch(tick):
    """Slightly detuned rotation rates per channel."""
    detunings = 0.05 * np.sin(np.arange(N_INPUT_CHANNELS) * 0.5)
    rates = DRIVE_RATE + detunings
    return (rates * tick) % (2 * np.pi)


def _partial_decoh(tick):
    """Half synced (offset 0), half anti-phase (offset π/2)."""
    base = DRIVE_RATE * tick
    offsets = np.zeros(N_INPUT_CHANNELS)
    offsets[N_INPUT_CHANNELS // 2:] = np.pi / 2
    return (base + offsets) % (2 * np.pi)


def _temporal_chaos(tick):
    """Каналы at random freqs + scattered phases."""
    rand_rates = 0.02 + (np.arange(N_INPUT_CHANNELS) * 0.13 + 0.07) % 0.5
    rand_offsets = (np.arange(N_INPUT_CHANNELS) * 0.317) % (2 * np.pi)
    return (rand_rates * tick + rand_offsets) % (2 * np.pi)


SCENARIOS = [
    ('coherent', _coherent, 0),
    ('phase_scramble', _phase_scramble, 1),
    ('freq_mismatch', _freq_mismatch, 1),
    ('partial_decoh', _partial_decoh, 1),
    ('temporal_chaos', _temporal_chaos, 1),
]


# ── Detectors ──────────────────────────────────────────────────────────────

class WaveDetector:
    """Single pipeline через RelationalResonator. Score = 1 - coherence."""
    name = 'wave_R'

    def __init__(self, seed=42):
        self.r = RelationalResonator(N_UNITS, N_CHANNELS, seed=seed)
        self.tw = TimeWaves(sync_to_now=False)

    def update(self, input_phases):
        self.tw.step(1.0)
        time_phases = self.tw.phases()
        ch_phases = np.concatenate([input_phases, time_phases])
        self.r.step(ch_phases)
        return 1.0 - self.r.coherence()


class WaveDistinctnessDetector:
    """Same resonator state, observable = distinctness D.
    Coherent input → uniform drive → osc similar → low D.
    Conflict input → diverse drive → osc differentiated → high D.
    """
    name = 'wave_D'

    def __init__(self, seed=42):
        self.r = RelationalResonator(N_UNITS, N_CHANNELS, seed=seed)
        self.tw = TimeWaves(sync_to_now=False)

    def update(self, input_phases):
        self.tw.step(1.0)
        time_phases = self.tw.phases()
        ch_phases = np.concatenate([input_phases, time_phases])
        self.r.step(ch_phases)
        return self.r.distinctness()


class ModalityVarDetector:
    """Naive: variance трёх block means на cos(phase)."""
    name = 'modality_var'

    def __init__(self, n_per_block=8):
        self.npb = n_per_block

    def update(self, input_phases):
        ch_cos = np.cos(input_phases)
        means = [ch_cos[i*self.npb:(i+1)*self.npb].mean()
                 for i in range(3)]
        return float(np.var(means))


class AntiCorrDetector:
    """1 - |corr(block_norm_a, block_norm_b)| rolling."""
    name = 'anti_corr'

    def __init__(self, window=60, n_per_block=8):
        self.window = window
        self.npb = n_per_block
        self.t_buf: deque[float] = deque(maxlen=window)
        self.a_buf: deque[float] = deque(maxlen=window)

    def update(self, input_phases):
        ch_cos = np.cos(input_phases)
        t = float(np.linalg.norm(ch_cos[:self.npb]))
        a = float(np.linalg.norm(ch_cos[self.npb:2*self.npb]))
        self.t_buf.append(t)
        self.a_buf.append(a)
        if len(self.t_buf) < self.window:
            return 0.0
        ta = np.array(self.t_buf)
        aa = np.array(self.a_buf)
        if ta.std() < 1e-8 or aa.std() < 1e-8:
            return 0.0
        r = np.corrcoef(ta, aa)[0, 1]
        return 1.0 - abs(r)


class ZScoreDetector:
    """mean |z| с EMA baseline."""
    name = 'zscore_dev'

    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.mu = None
        self.var = None

    def update(self, input_phases):
        ch_cos = np.cos(input_phases)
        if self.mu is None:
            self.mu = ch_cos.copy()
            self.var = np.ones_like(ch_cos) * 0.1
            return 0.0
        z = np.abs((ch_cos - self.mu) / np.sqrt(self.var + 1e-3))
        new_mu = (1 - self.alpha) * self.mu + self.alpha * ch_cos
        self.var = (1 - self.alpha) * self.var + self.alpha * (ch_cos - new_mu) ** 2
        self.mu = new_mu
        return float(z.mean())


def make_detectors(seed=42):
    return [
        WaveDetector(seed=seed),
        WaveDistinctnessDetector(seed=seed),
        ModalityVarDetector(),
        AntiCorrDetector(),
        ZScoreDetector(),
    ]


# ── Run + AUC ──────────────────────────────────────────────────────────────

def run_scenario(scenario_fn, n_ticks, label_fn, seed=42, warmup=200):
    np.random.seed(seed)
    detectors = make_detectors(seed=seed)
    scores: dict[str, list[float]] = {d.name: [] for d in detectors}
    labels: list[int] = []
    for tick in range(n_ticks):
        ch_phases = scenario_fn(tick)
        labels.append(int(label_fn(tick)))
        for d in detectors:
            scores[d.name].append(d.update(ch_phases))
    return ({n: np.array(s[warmup:]) for n, s in scores.items()},
            np.array(labels[warmup:]))


def roc_auc(scores, labels):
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


def main(out='multi_task.png'):
    print("Multi-task generality — wave_mvp_free architecture")
    print(f"N_UNITS={N_UNITS}, N_CHANNELS={N_CHANNELS}\n")

    n_ticks = 1000
    print(f"Running {n_ticks} ticks each scenario...")
    results = {}
    for name, fn, label in SCENARIOS:
        scores, labels = run_scenario(fn, n_ticks, lambda t: label)
        results[name] = (scores, labels)

    detector_names = list(results['coherent'][0].keys())
    coh_scores, coh_labels = results['coherent']

    conflict_names = [n for n, _, lbl in SCENARIOS if lbl == 1]
    header = ' | '.join(f"{n[:18]:>18}" for n in conflict_names)
    print(f"\n{'detector':<18} | {header}  | min  spread")
    print('-' * 110)

    auc_matrix: dict = {name: {} for name in detector_names}
    for det in detector_names:
        row = []
        for scen in conflict_names:
            cnf_scores, cnf_labels = results[scen]
            combined_scores = np.concatenate([coh_scores[det], cnf_scores[det]])
            combined_labels = np.concatenate([coh_labels, cnf_labels])
            auc = roc_auc(combined_scores, combined_labels)
            auc_matrix[det][scen] = auc
            row.append(auc)
        row_str = ' | '.join(f"{x:>18.3f}" for x in row)
        min_auc = min(row)
        spread = max(row) - min(row)
        print(f"{det:<18} | {row_str}  | {min_auc:.3f}  {spread:.2f}")

    print("\n=== Generality ranking (by min AUC) ===")
    rankings = sorted(detector_names, key=lambda d: -min(auc_matrix[d].values()))
    for det in rankings:
        aucs = list(auc_matrix[det].values())
        print(f"  {det}: min={min(aucs):.3f}  mean={np.mean(aucs):.3f}  "
              f"spread={max(aucs)-min(aucs):.2f}")

    # Heatmap
    fig, ax = plt.subplots(figsize=(11, 5))
    matrix = np.array([
        [auc_matrix[det][scen] for scen in conflict_names]
        for det in detector_names
    ])
    im = ax.imshow(matrix, aspect='auto', cmap='RdYlGn', vmin=0, vmax=1)
    ax.set_xticks(range(len(conflict_names)))
    ax.set_xticklabels(conflict_names, rotation=15, ha='right')
    ax.set_yticks(range(len(detector_names)))
    ax.set_yticklabels(detector_names)
    for i in range(len(detector_names)):
        for j in range(len(conflict_names)):
            txt_color = 'white' if matrix[i, j] < 0.5 else 'black'
            ax.text(j, i, f'{matrix[i, j]:.2f}', ha='center', va='center',
                    color=txt_color, fontsize=10, weight='bold')
    plt.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title('Multi-task AUC — wave_mvp_free generality\n'
                 'wave = single pipeline; naive = specialized stats')
    fig.savefig(out, dpi=120, bbox_inches='tight')
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
