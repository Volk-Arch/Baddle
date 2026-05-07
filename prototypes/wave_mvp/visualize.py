"""Visualization для wave_overlay_mvp.

Запускает сессию (default — single conflict scenario) и сохраняет 2×2 figure:
  - top-left:  phase_variance over time — dissonance dynamics
  - top-right: state_norm over time — overall activation
  - bottom-left: oscillator phase distribution (polar) — final snapshot
  - bottom-right: W_in heatmap — input → oscillator coupling

В comparison mode — N sessions side-by-side. С --real-text адаптер
sentence-transformer + добавляется chaos scenario (rotating semantic).

Usage:
    python visualize.py                            # default conflict scenario
    python visualize.py --compare                  # 2 sessions stub text
    python visualize.py --compare --real-text      # 3 sessions с real text adapter
    python visualize.py --ticks 500 --show         # interactive window
"""
from __future__ import annotations

import argparse
import sys
from typing import Callable, Optional

import numpy as np
import matplotlib.pyplot as plt

from wave_overlay_mvp import (
    DIM_INTERNAL,
    AudioAdapter,
    HRVAdapter,
    MultiChannelResonator,
    ResonatorMemory,
    TextAdapter,
    UniversalEncoder,
    VideoAdapter,
    WaveGenerator,
)


# ── Session runners ──────────────────────────────────────────────────────

def run_session(
    n_ticks: int,
    input_fn: Callable[[int], dict],
    seed: Optional[int] = 42,
    label: str = "session",
    use_real_text: bool = False,
) -> dict:
    """Run wave session, collect trajectory.

    input_fn(tick) → {text, audio, hrv, video} dict для encoder.
    use_real_text: если True — RealTextAdapter (sentence-transformer ~80MB
    model). Otherwise stub TextAdapter (hash → sin pattern).
    Returns: {phase_variance, state_norm, final_phases, W_in, questions, label}
    """
    if use_real_text:
        from text_adapter_real import RealTextAdapter
        text_adapter = RealTextAdapter()
    else:
        text_adapter = TextAdapter()
    encoder = UniversalEncoder([
        text_adapter,
        AudioAdapter(),
        HRVAdapter(),
        VideoAdapter(),
    ])
    resonator = MultiChannelResonator(
        n_input_channels=encoder.total_channels,
        seed=seed,
    )
    memory = ResonatorMemory()
    generator = WaveGenerator(resonator, memory, cooldown_seconds=0.5)

    phase_vars = []
    state_norms = []
    per_mod_history = []
    questions = []

    for tick in range(n_ticks):
        modality = input_fn(tick)
        channels = encoder.encode(**modality)

        s_before = resonator.state().copy()
        resonator.step(channels, dt=0.1)
        s_after = resonator.state()

        action = modality.get('text') or "silent"
        memory.add(s_before, action, s_after, resonator.time_osc.vector())

        if tick % 5 == 0:
            resonator.hebbian_update(channels)

        phase_vars.append(resonator.phase_variance())
        state_norms.append(float(np.linalg.norm(s_after)))
        per_mod_history.append(resonator.per_modality_variance())

        q = generator.maybe_emit_question()
        if q:
            questions.append((tick, q))

    final_phases = np.array([osc.phase for osc in resonator.oscillators])

    per_mod_arrays = {
        k: np.array([h[k] for h in per_mod_history])
        for k in (per_mod_history[0].keys() if per_mod_history else [])
    }
    return {
        'label': label,
        'phase_variance': np.array(phase_vars),
        'state_norm': np.array(state_norms),
        'per_modality': per_mod_arrays,
        'final_phases': final_phases,
        'W_in': resonator.W_in.copy(),
        'questions': questions,
    }


# Variety текстов для real adapter (вместо одного повторяющегося).
# Каждая категория описывает одно состояние через разные слова — semantic
# embeddings будут close внутри категории, distant между.
CALM_TEXTS = [
    "calm relaxed peaceful breathing slowly",
    "feeling settled and grounded",
    "soft mindful awareness of the present",
    "gentle quiet content state of mind",
    "tranquil restful unhurried moment",
]
EXCITED_TEXTS = [
    "excited engaged actively involved",
    "vibrant energetic enthusiastic attention",
    "alive sharp focused on the task",
    "buzzing alert ready for action",
    "intense involved energized purposeful",
]
ANXIOUS_TEXTS = [
    "I feel anxious about the deadline",
    "worried tense stressed about everything",
    "racing thoughts cant slow down",
    "overwhelmed pressure heart pounding",
    "edgy restless cant settle down",
]


def noise_input(tick: int) -> dict:
    """Conflicting modalities — text says calm, voice loud, HRV stressed.

    Это сценарий из spec: «text calm + voice stressed = average noise»
    при premature aggregation. С multi-channel modalities contribute
    conflicting signals → oscillators не lock → high phase variance.
    """
    text = None
    if tick % 3 == 0:
        text = CALM_TEXTS[(tick // 3) % len(CALM_TEXTS)]
    return {
        'text': text,
        'audio': np.random.randn(50) * 0.8 + 1.5,
        'hrv': float(0.15 + 0.05 * np.random.randn()),
        'video': None,
    }


def structured_input(tick: int) -> dict:
    """Coherent excitement — все модальности соглашаются.

    Audio loud + энергичный, text excited, HRV elevated coherent.
    Все три channels дают consistent active engaged state — oscillators
    sync через coherent external drive → low phase variance.
    """
    text = None
    if tick % 3 == 0:
        text = EXCITED_TEXTS[(tick // 3) % len(EXCITED_TEXTS)]
    return {
        'text': text,
        'audio': np.random.randn(50) * 0.1 + 1.5,
        'hrv': float(0.75 + 0.02 * np.random.randn()),
        'video': None,
    }


def chaos_input(tick: int) -> dict:
    """Semantic chaos — text rotates через unrelated topics.

    Real text adapter покажет high cosine distance между consecutive
    texts. Tests dissonance detection beyond modality conflict —
    within-modality semantic disorder.
    """
    pool = CALM_TEXTS + EXCITED_TEXTS + ANXIOUS_TEXTS
    text = None
    if tick % 3 == 0:
        idx = (tick * 7 + 13) % len(pool)
        text = pool[idx]
    return {
        'text': text,
        'audio': np.random.randn(50) * 0.5 + (1.0 + np.sin(tick * 0.3)),
        'hrv': float(0.5 + 0.4 * np.sin(tick * 0.4 + np.random.randn() * 0.3)),
        'video': None,
    }




def weak_persistent_input(tick: int) -> dict:
    """Слабый persistent сигнал — small HRV constantly + occasional text.

    Через много ticks weak signal должен engrave Hebbian связи.
    """
    return {
        'text': "stable focus" if tick % 30 == 0 else None,
        'audio': np.ones(50) * 0.05 + np.random.randn(50) * 0.01,
        'hrv': 0.5 + 0.02 * np.random.randn(),
        'video': None,
    }


def strong_rare_input(tick: int) -> dict:
    """Strong rare сигнал — burst раз в 50 ticks. Между noise.

    Hypothesis: strong rare без repetition decay'ает прежде чем engrave.
    """
    spike = (tick % 50 == 0)
    return {
        'text': "URGENT IMPORTANT INTENSE EMERGENCY" if spike else None,
        'audio': (np.random.randn(50) * 2.0 + 3.0) if spike else np.random.randn(50) * 0.02,
        'hrv': 0.05 if spike else 0.5 + 0.01 * np.random.randn(),
        'video': None,
    }

# ── Plotting ─────────────────────────────────────────────────────────────

def plot_session(result: dict, ax_grid: list, color: str = '#4f46e5') -> None:
    """Render one session into 4 axes.

    ax_grid: [phase_var_ax, state_norm_ax, polar_ax, heatmap_ax]
    """
    label = result['label']

    # 1. Phase variance over time
    ax = ax_grid[0]
    ax.plot(result['phase_variance'], color=color, lw=1.5, label=label)
    ax.axhline(0.7, color='#ef4444', ls='--', lw=0.8, alpha=0.5, label='dissonance threshold')
    ax.set_ylim(0, 1)
    ax.set_xlabel('tick')
    ax.set_ylabel('phase variance')
    ax.set_title(f'Dissonance dynamics — {label}')
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2. State norm over time
    ax = ax_grid[1]
    ax.plot(result['state_norm'], color=color, lw=1.5, label=label)
    ax.set_xlabel('tick')
    ax.set_ylabel('||state||')
    ax.set_title(f'Activation level — {label}')
    ax.grid(True, alpha=0.3)

    # 3. Final oscillator phases (polar)
    ax = ax_grid[2]
    phases = result['final_phases']
    radii = np.ones_like(phases)
    ax.scatter(phases, radii, c=color, s=20, alpha=0.6)
    # Mean direction (resultant vector)
    complex_sum = np.exp(1j * phases).mean()
    mean_phase = np.angle(complex_sum)
    coherence = np.abs(complex_sum)
    ax.plot([0, mean_phase], [0, coherence], color='#ef4444', lw=2,
            label=f'R={coherence:.2f}')
    ax.set_ylim(0, 1.1)
    ax.set_yticks([])  # hide radial ticks
    ax.set_title(f'Phase distribution — {label}')
    ax.legend(loc='lower right', fontsize=8)

    # 4. W_in heatmap (input channels × oscillators)
    ax = ax_grid[3]
    im = ax.imshow(result['W_in'], aspect='auto', cmap='RdBu_r',
                   vmin=-0.3, vmax=0.3, interpolation='nearest')
    ax.set_xlabel('input channel')
    ax.set_ylabel('oscillator')
    ax.set_title(f'W_in (after Hebbian) — {label}')
    # Channel group separators (text 0-7 / audio 8-15 / hrv 16-23 / video 24-31)
    for x in [8, 16, 24]:
        ax.axvline(x - 0.5, color='black', lw=0.5, alpha=0.3)


def figure_single(result: dict, save_path: Optional[str] = None) -> None:
    """2×2 grid — one session."""
    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25)

    ax_phase = fig.add_subplot(gs[0, 0])
    ax_norm = fig.add_subplot(gs[0, 1])
    ax_polar = fig.add_subplot(gs[1, 0], projection='polar')
    ax_heat = fig.add_subplot(gs[1, 1])

    plot_session(result, [ax_phase, ax_norm, ax_polar, ax_heat])

    fig.suptitle(f'Wave Overlay MVP — {result["label"]}', fontsize=13, weight='bold')

    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


def figure_compare(results: list[dict], save_path: Optional[str] = None) -> None:
    """4×2 grid — два sessions side-by-side для сравнения dynamics."""
    n = len(results)
    fig = plt.figure(figsize=(7 * n, 9))
    gs = fig.add_gridspec(2, 2 * n, hspace=0.35, wspace=0.3)

    colors = ['#4f46e5', '#10b981', '#f59e0b', '#ec4899']

    for i, result in enumerate(results):
        col_left = 2 * i
        col_right = 2 * i + 1
        ax_phase = fig.add_subplot(gs[0, col_left])
        ax_norm = fig.add_subplot(gs[0, col_right])
        ax_polar = fig.add_subplot(gs[1, col_left], projection='polar')
        ax_heat = fig.add_subplot(gs[1, col_right])
        plot_session(result, [ax_phase, ax_norm, ax_polar, ax_heat],
                     color=colors[i % len(colors)])

    fig.suptitle('Wave Overlay MVP — Noise vs Structured input', fontsize=14, weight='bold')

    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


# ── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compare', action='store_true',
                        help='Side-by-side coherent vs conflict (+ chaos если --real-text)')
    parser.add_argument('--real-text', action='store_true',
                        help='Use sentence-transformer TextAdapter (~80MB model)')
    parser.add_argument('--ticks', type=int, default=200,
                        help='Number of ticks (default 200)')
    parser.add_argument('--show', action='store_true',
                        help='Show interactive window (default just save)')
    parser.add_argument('--out', type=str, default=None,
                        help='Output PNG path')
    args = parser.parse_args()

    if args.compare:
        scenarios = [
            ('coherent (excited+loud+HRV-up)', structured_input),
            ('conflict (calm+loud+HRV-stress)', noise_input),
        ]
        if args.real_text:
            scenarios.append(('chaos (rotating topics)', chaos_input))

        results = []
        for label, fn in scenarios:
            print(f"Running {label} session ({args.ticks} ticks)...")
            r = run_session(args.ticks, fn, seed=42, label=label,
                            use_real_text=args.real_text)
            results.append(r)

        suffix = '_real' if args.real_text else ''
        out = args.out or f'wave_dynamics_compare{suffix}.png'
        figure_compare(results, save_path=out)

        print("\n=== Comparison ===")
        for r in results:
            v = r['phase_variance']
            pm = r['per_modality']
            pm_final = {k: arr[-1] for k, arr in pm.items()}
            print(f"  {r['label']:40} phase_var: mean={v.mean():.3f} "
                  f"final={v[-1]:.3f}  questions: {len(r['questions'])}")
            print(f"    {' '*40} per-mod final: text={pm_final.get('text',0):.2f} "
                  f"audio={pm_final.get('audio',0):.2f} hrv={pm_final.get('hrv',0):.2f} video={pm_final.get('video',0):.2f}")
    else:
        print(f"Running default session ({args.ticks} ticks)...")
        result = run_session(args.ticks, noise_input, seed=42, label='conflict',
                             use_real_text=args.real_text)
        suffix = '_real' if args.real_text else ''
        out = args.out or f'wave_dynamics{suffix}.png'
        figure_single(result, save_path=out)

    if args.show:
        plt.show()


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
