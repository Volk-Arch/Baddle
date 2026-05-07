"""baseline_comparison.py — A/B test wave detectors vs simple statistics.

Архитектурный shift: input — единый broadband stream без modality boundaries.
24 channels синтетических waves разных частот; coherent vs conflict отличаются
**phase relationships across bands**, не magnitudes. Wave architecture должен
выигрывать в этом setup, naive stats — слепы.

Hypothesis под тест:
    `phase_coherence_per_band` детектирует cross-band binding failure лучше чем
    модально-агностичные простые статистики.

Detectors:
    1. band_coherence_var  — variance R-values across freq bands (wave)
    2. phase_variance      — global Kuramoto order parameter (wave)
    3. modality_var        — variance трёх средних (artifact от старого setup)
    4. zscore_dev          — mean |z| с EMA baseline (anomaly stat)
    5. anti_corr           — antiocrelation magnitude (rolling)

Scenarios (24-channel broadband, deterministic, no per-tick noise):
    coherent    — все каналы phase-locked в multiple harmonics (label=0)
    conflict    — channels split half-anti-phase same freq (label=1)
    chaos       — каждый канал own random freq (label=1)
    transition  — coherent → conflict в середине (для latency)

Output: comparison.png + console table.

Run: python baseline_comparison.py
"""
from __future__ import annotations

import sys
from collections import deque

import numpy as np
import matplotlib.pyplot as plt

from wave_overlay_mvp import DT, MultiChannelResonator


# Broadband channel count — каждый канал carries fixed-frequency wave
# (анатомия: «retinal cell signals at preferred freq»), log-uniform spread
# between FREQ_LO_HZ and FREQ_HI_HZ.
N_CHANNELS = 24
FREQ_LO_HZ = 1.0
FREQ_HI_HZ = 50.0
CHANNEL_FREQS_HZ = np.exp(np.linspace(
    np.log(FREQ_LO_HZ), np.log(FREQ_HI_HZ), N_CHANNELS,
))


# ── Scenarios — каждый канал carries oscillator at fixed freq ────────────
#
# Output: channel instantaneous phase (rad), плюс amplitude-projection
# для naive stats (cos of phase scaled). Wave detectors используют phase
# directly через step_phase_coupled — canonical Kuramoto.


def _phase_to_amplitude(phases):
    """Convert channel phases → amplitude representation для naive detectors."""
    return 0.5 * np.cos(phases)


# Simplified setup: ALL channels carry 5 Hz signal (theta drive).
# Coherent vs conflict отличаются ТОЛЬКО phase offsets — no ω·t accumulating
# differences. Это canonical Kuramoto entrainment test.
DRIVE_FREQ_HZ = 5.0


def _coherent_input(tick):
    """Все 24 channels carry 5 Hz signal в phase 0.

    Phase coupling drive sum_j sin(5*2π*t - osc_phase) — все channels add
    coherently → strong drive → theta osc entrain к 5*2π*t → coherence high.
    """
    t = tick * DT
    return np.full(N_CHANNELS, 2 * np.pi * DRIVE_FREQ_HZ * t)


def _conflict_input(tick):
    """Все channels carry 5 Hz но с scrambled phase offsets.

    Phase coupling drive sum_j sin(5*2π*t + φ_j - osc_phase) — random offsets
    cancel → drive ≈ 0 → osc free-run → no entrainment → coherence low.
    """
    t = tick * DT
    offsets = (np.sin(np.arange(N_CHANNELS) * 1.7 + 3.14) + 1) * np.pi
    return 2 * np.pi * DRIVE_FREQ_HZ * t + offsets


def _chaos_input(tick):
    """Каналы carry random freqs + scattered phases — no resonant drive."""
    t = tick * DT
    rand_freqs = FREQ_LO_HZ + ((np.arange(N_CHANNELS) * 7.3 + 13) % (FREQ_HI_HZ - FREQ_LO_HZ))
    rand_offsets = (np.arange(N_CHANNELS) * 0.317) % (2 * np.pi)
    return 2 * np.pi * rand_freqs * t + rand_offsets


# ── Detectors (uniform interface: update(channels) -> score) ─────────────

class BandCoherenceMeanDetector:
    """EMA-smoothed mean R across canonical freq bands.

    Instantaneous R oscillates rapidly (osc near sync but не fully locked)
    → distributions перекрываются. EMA сглаживает temporal fluctuations,
    distributions diverge.

    Score = `1 - EMA(mean(R))` — higher = more conflict-like.
    """

    def __init__(self, n_input_channels=N_CHANNELS, seed=42,
                 freq_aligned=False, channel_freqs_hz=None,
                 label_suffix='', ema_alpha=0.02):
        self.r = MultiChannelResonator(
            n_input_channels=n_input_channels, seed=seed,
            freq_aligned=freq_aligned,
            channel_freqs_hz=channel_freqs_hz,
        )
        self.name = f'band_coh_mean{label_suffix}'
        self.ema_alpha = ema_alpha
        self.ema_value = None

    def update(self, channel_phases):
        self.r.step_phase_coupled(channel_phases, dt=DT)
        bands = self.r.phase_coherence_per_band()
        if not bands:
            instant = 0.0
        else:
            instant = 1.0 - float(np.mean(list(bands.values())))
        if self.ema_value is None:
            self.ema_value = instant
        else:
            self.ema_value = (1 - self.ema_alpha) * self.ema_value + self.ema_alpha * instant
        return self.ema_value


class PhaseVarianceDetector:
    """Global Kuramoto order parameter — EMA-smoothed."""

    def __init__(self, n_input_channels=N_CHANNELS, seed=42,
                 freq_aligned=False, channel_freqs_hz=None,
                 label_suffix='', ema_alpha=0.02):
        self.r = MultiChannelResonator(
            n_input_channels=n_input_channels, seed=seed,
            freq_aligned=freq_aligned,
            channel_freqs_hz=channel_freqs_hz,
        )
        self.name = f'phase_var{label_suffix}'
        self.ema_alpha = ema_alpha
        self.ema_value = None

    def update(self, channel_phases):
        self.r.step_phase_coupled(channel_phases, dt=DT)
        instant = self.r.phase_variance()
        if self.ema_value is None:
            self.ema_value = instant
        else:
            self.ema_value = (1 - self.ema_alpha) * self.ema_value + self.ema_alpha * instant
        return self.ema_value


class ModalityVarDetector:
    """Naive: variance трёх equal-size channel block means.
    Принимает phases, converts к amplitude (cos) — same view как resonator-free
    detector видел бы channel signal."""
    name = 'modality_var'

    def __init__(self, n_per_modality=8, n_modalities=3):
        self.npm = n_per_modality
        self.n_mod = n_modalities

    def update(self, channel_phases):
        channels = np.cos(channel_phases)
        means = [channels[i*self.npm:(i+1)*self.npm].mean()
                 for i in range(self.n_mod)]
        return float(np.var(means))


class AntiCorrDetector:
    """1 - |corr(ch_block_0, ch_block_1)| over rolling window."""
    name = 'anti_corr'

    def __init__(self, window=60, n_per_block=8):
        self.window = window
        self.npb = n_per_block
        self.t_buf: deque[float] = deque(maxlen=window)
        self.a_buf: deque[float] = deque(maxlen=window)

    def update(self, channel_phases):
        channels = np.cos(channel_phases)
        t = float(np.linalg.norm(channels[:self.npb]))
        a = float(np.linalg.norm(channels[self.npb:2*self.npb]))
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
    """mean |z| с EMA mean+var. Anomalies show as high deviation."""
    name = 'zscore_dev'

    def __init__(self, alpha=0.05, eps=1e-3):
        self.alpha = alpha
        self.eps = eps
        self.mu = None
        self.var = None

    def update(self, channel_phases):
        channels = np.cos(channel_phases)
        if self.mu is None:
            self.mu = channels.copy()
            self.var = np.ones_like(channels) * 0.1
            return 0.0
        z = np.abs((channels - self.mu) / np.sqrt(self.var + self.eps))
        new_mu = (1 - self.alpha) * self.mu + self.alpha * channels
        self.var = (1 - self.alpha) * self.var + self.alpha * (channels - new_mu) ** 2
        self.mu = new_mu
        return float(z.mean())


def make_detectors(n_input_channels=N_CHANNELS, seed=42):
    return [
        BandCoherenceMeanDetector(
            n_input_channels=n_input_channels, seed=seed,
            freq_aligned=True, channel_freqs_hz=CHANNEL_FREQS_HZ,
            label_suffix='_aligned',
        ),
        BandCoherenceMeanDetector(
            n_input_channels=n_input_channels, seed=seed,
            freq_aligned=False, label_suffix='_random',
        ),
        PhaseVarianceDetector(
            n_input_channels=n_input_channels, seed=seed,
            freq_aligned=True, channel_freqs_hz=CHANNEL_FREQS_HZ,
            label_suffix='_aligned',
        ),
        ModalityVarDetector(),
        AntiCorrDetector(),
        ZScoreDetector(),
    ]


# ── Run loop ─────────────────────────────────────────────────────────────

def run_scenario(scenario_fn, n_ticks, label_fn, seed=42, warmup=600):
    """Run one scenario, return per-detector scores + labels (warmup truncated)."""
    np.random.seed(seed)
    detectors = make_detectors(seed=seed)

    scores: dict[str, list[float]] = {d.name: [] for d in detectors}
    labels: list[int] = []

    for tick in range(n_ticks):
        channels = scenario_fn(tick)
        labels.append(int(label_fn(tick)))
        for d in detectors:
            scores[d.name].append(d.update(channels))

    return ({name: np.array(s[warmup:]) for name, s in scores.items()},
            np.array(labels[warmup:]))


# ── Metrics ──────────────────────────────────────────────────────────────

def roc_curve(scores, labels):
    """Compute ROC: returns (fpr, tpr, auc)."""
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.array([0, 1]), np.array([0, 1]), float('nan')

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
    return fpr, tpr, float(auc)


def best_f1(scores, labels, n_thresholds=200):
    """Best F1 over linspace thresholds."""
    if labels.sum() == 0 or labels.sum() == len(labels):
        return float('nan'), float('nan')
    thresholds = np.linspace(scores.min(), scores.max(), n_thresholds)
    best, best_t = -1.0, thresholds[0]
    for t in thresholds:
        pred = scores > t
        tp = int((pred & (labels == 1)).sum())
        fp = int((pred & (labels == 0)).sum())
        fn = int((~pred & (labels == 1)).sum())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        if f > best:
            best, best_t = f, t
    return float(best), float(best_t)


def sliding_window_auc(coh_scores, conf_scores, window=600, step=200):
    """AUC через sliding window assuming aligned time series."""
    n = min(len(coh_scores), len(conf_scores))
    centers, aucs = [], []
    for start in range(0, n - window + 1, step):
        end = start + window
        sc = np.concatenate([coh_scores[start:end], conf_scores[start:end]])
        lbl = np.concatenate([np.zeros(window), np.ones(window)])
        _, _, auc = roc_curve(sc, lbl)
        centers.append(start + window // 2)
        aucs.append(auc)
    return np.array(centers), np.array(aucs)


def detection_latency(scores, labels, threshold, smooth_alpha=0.05):
    """Ticks от onset до smoothed score crosses threshold."""
    diff = np.diff(labels.astype(int))
    onsets = np.where(diff > 0)[0]
    if len(onsets) == 0:
        return None
    onset = int(onsets[0] + 1)

    smoothed = np.zeros_like(scores)
    smoothed[0] = scores[0]
    for i in range(1, len(scores)):
        smoothed[i] = (1 - smooth_alpha) * smoothed[i-1] + smooth_alpha * scores[i]

    above = np.where(smoothed[onset:] > threshold)[0]
    if len(above) == 0:
        return None
    return int(above[0])


# ── Main experiment ───────────────────────────────────────────────────────

def main(out='comparison.png'):
    print(f"Broadband wave A/B test — N_CHANNELS={N_CHANNELS}, DT={DT}s "
          f"({1/DT:.0f} Hz sampling)")

    # 6000 ticks @ DT=0.005 = 30 sec. Warmup 600 = 3 sec.
    n_ticks_pure = 6000
    coherent_scores, coherent_labels = run_scenario(_coherent_input, n_ticks_pure, lambda t: 0)
    conflict_scores, conflict_labels = run_scenario(_conflict_input, n_ticks_pure, lambda t: 1)
    chaos_scores, chaos_labels = run_scenario(_chaos_input, n_ticks_pure, lambda t: 1)

    detector_names = list(coherent_scores.keys())
    combined_scores = {
        name: np.concatenate([coherent_scores[name], conflict_scores[name]])
        for name in detector_names
    }
    combined_labels = np.concatenate([coherent_labels, conflict_labels])

    # Transition: coherent (0..onset) → conflict (onset..end)
    onset = 3000

    def _transition_input(tick):
        return _conflict_input(tick) if tick >= onset else _coherent_input(tick)

    def _transition_label(tick):
        return 1 if tick >= onset else 0

    transition_scores, transition_labels = run_scenario(
        _transition_input, n_ticks_pure, _transition_label,
    )

    print(f"\n{'detector':<24} {'AUC':>8} {'F1*':>8} {'thr*':>8} {'lat':>6} "
          f"{'FPR_coh':>9} {'TPR_chaos':>10}")
    print('-' * 80)

    rows = []
    for name in detector_names:
        sc = combined_scores[name]
        fpr, tpr, auc = roc_curve(sc, combined_labels)
        f1, f1_thr = best_f1(sc, combined_labels)

        coh = coherent_scores[name]
        if coh.std() > 1e-9:
            thr_fpr5 = float(np.percentile(coh, 95))
        else:
            thr_fpr5 = float(coh.max() + 1e-6)
        lat = detection_latency(transition_scores[name], transition_labels, thr_fpr5)
        fpr_coh = float((coherent_scores[name] > thr_fpr5).mean())
        tpr_chaos = float((chaos_scores[name] > thr_fpr5).mean())

        lat_str = f"{lat}" if lat is not None else "—"
        print(f"{name:<24} {auc:>8.3f} {f1:>8.3f} {f1_thr:>8.3f} "
              f"{lat_str:>6} {fpr_coh:>9.3f} {tpr_chaos:>10.3f}")
        rows.append({
            'name': name, 'auc': auc, 'f1': f1, 'f1_thr': f1_thr,
            'thr_fpr5': thr_fpr5, 'latency': lat,
            'fpr_coh': fpr_coh, 'tpr_chaos': tpr_chaos,
            'fpr': fpr, 'tpr': tpr,
        })

    # ── Plots ──
    fig = plt.figure(figsize=(15, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.3)

    colors = {
        'band_coh_mean_aligned': '#7c3aed',  # purple — wave with biology-honest routing
        'band_coh_mean_random': '#a78bfa',   # light purple — wave с random routing
        'phase_var_aligned': '#4f46e5',       # indigo — global wave aligned
        'modality_var': '#10b981',            # green — naive baseline
        'anti_corr': '#f59e0b',               # amber
        'zscore_dev': '#ec4899',              # pink
    }

    # Panel 1: ROC curves
    ax = fig.add_subplot(gs[0, 0])
    ax.plot([0, 1], [0, 1], '--', color='gray', alpha=0.4, lw=0.6)
    for row in rows:
        ax.plot(row['fpr'], row['tpr'],
                label=f"{row['name']} (AUC={row['auc']:.3f})",
                color=colors[row['name']], lw=1.5)
    ax.set_xlabel('FPR')
    ax.set_ylabel('TPR')
    ax.set_title('ROC — coherent vs conflict')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Panel 2: Score traces — coherent
    ax = fig.add_subplot(gs[0, 1])
    for name in detector_names:
        s = coherent_scores[name]
        if s.max() - s.min() > 1e-9:
            s_norm = (s - s.min()) / (s.max() - s.min())
        else:
            s_norm = np.zeros_like(s)
        ax.plot(s_norm, color=colors[name], label=name, lw=0.6, alpha=0.7)
    ax.set_xlabel('tick')
    ax.set_ylabel('normalized')
    ax.set_title('Coherent — score traces')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # Panel 3: Score traces — conflict
    ax = fig.add_subplot(gs[0, 2])
    for name in detector_names:
        s = conflict_scores[name]
        if s.max() - s.min() > 1e-9:
            s_norm = (s - s.min()) / (s.max() - s.min())
        else:
            s_norm = np.zeros_like(s)
        ax.plot(s_norm, color=colors[name], label=name, lw=0.6, alpha=0.7)
    ax.set_xlabel('tick')
    ax.set_ylabel('normalized')
    ax.set_title('Conflict — score traces')
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # Panel 4: Transition + latency markers
    ax = fig.add_subplot(gs[1, :2])
    onset_tick_post_warmup = onset - 600
    for row in rows:
        name = row['name']
        s = transition_scores[name]
        if s.max() - s.min() > 1e-9:
            s_norm = (s - s.min()) / (s.max() - s.min())
        else:
            s_norm = np.zeros_like(s)
        ax.plot(s_norm, color=colors[name], label=name, lw=0.8, alpha=0.7)
        if row['latency'] is not None:
            mark_x = onset_tick_post_warmup + row['latency']
            if 0 <= mark_x < len(s_norm):
                ax.scatter([mark_x], [s_norm[mark_x]],
                           marker='v', color=colors[name], s=80, zorder=5,
                           edgecolors='black', linewidths=0.6)
    ax.axvline(onset_tick_post_warmup, color='red', ls='--', lw=0.8,
               alpha=0.6, label=f'onset (tick {onset_tick_post_warmup})')
    ax.set_xlabel('tick (warmup-truncated)')
    ax.set_ylabel('normalized score')
    ax.set_title('Transition coherent→conflict — markers = detection (smoothed > thr)')
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(alpha=0.3)

    # Panel 5: Bar chart AUC
    ax = fig.add_subplot(gs[1, 2])
    names = [r['name'] for r in rows]
    aucs = [r['auc'] for r in rows]
    bar_colors = [colors[n] for n in names]
    ax.bar(range(len(names)), aucs, color=bar_colors)
    ax.axhline(0.5, color='gray', ls='--', lw=0.6, alpha=0.5, label='random')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, fontsize=7, ha='right')
    ax.set_ylabel('ROC AUC')
    ax.set_title('Detector quality')
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    # Panel 6: Sliding-window AUC
    ax = fig.add_subplot(gs[2, :])
    for name in detector_names:
        centers, aucs_window = sliding_window_auc(
            coherent_scores[name], conflict_scores[name],
            window=600, step=200,
        )
        ax.plot(centers * DT, aucs_window, color=colors[name], label=name, lw=1.5)
    ax.axhline(0.5, color='gray', ls='--', lw=0.6, alpha=0.5)
    ax.axhline(1.0, color='gray', ls=':', lw=0.4, alpha=0.3)
    ax.set_xlabel('time (sec, window center)')
    ax.set_ylabel('window AUC')
    ax.set_title('Sliding-window AUC over time')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(alpha=0.3)

    fig.suptitle('Broadband wave A/B — band_coherence_var vs naive stats',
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
