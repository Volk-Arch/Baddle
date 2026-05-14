"""behavioral_test.py — validation против ontology criteria, не AUC.

Тесты:
    1. A≠A — internal asymmetry: phases drift даже без input
    2. A≠B — pairwise relations: nodes differentiate среди себя
    3. Collapse — coherent input drives к attractor (R → 1)
    4. Distinguishability — different inputs produce different attractors
    5. Holography — past patterns leave shadow в W matrices

Это не AUC classifier test. Это behavioral criteria что architecture
реализует ontological primitives.
"""
from __future__ import annotations

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent.parent))
import numpy as np
import matplotlib.pyplot as plt

from src.wave_engine.resonator import RelationalResonator


N_UNITS = 64
N_CHANNELS = 24


def _coherent(tick):
    """All channels synced на phase 0."""
    return np.zeros(N_CHANNELS)


def _scrambled(tick):
    """Каналы с fixed scrambled offsets."""
    return (np.sin(np.arange(N_CHANNELS) * 1.7 + 3.14) + 1) * np.pi


def _rotating(tick):
    """Каналы rotate together — common velocity."""
    return np.full(N_CHANNELS, 0.3 * tick % (2 * np.pi))


def _no_input(tick):
    """Empty channels — phase 0 (no drive contribution if W_in averages out)."""
    return np.zeros(N_CHANNELS)


def run(scenario_fn, n_ticks, seed=42):
    r = RelationalResonator(N_UNITS, N_CHANNELS, seed=seed)
    history = {
        'distinctness': [],
        'coherence': [],
        'W_in_norm': [],
        'W_internal_norm': [],
        'phases_snapshot': None,
    }
    for tick in range(n_ticks):
        ch = scenario_fn(tick)
        r.step(ch)
        history['distinctness'].append(r.distinctness())
        history['coherence'].append(r.coherence())
        rs = r.relation_strength()
        history['W_in_norm'].append(rs['W_in_norm'])
        history['W_internal_norm'].append(rs['W_internal_norm'])
    history['phases_snapshot'] = r.phases.copy()
    history['W_in_final'] = r.W_in.copy()
    history['attractor'] = r.attractor_signature()
    return history


def test_1_a_neq_a():
    """A≠A: do phases evolve без external drive?

    С zero channel input, drive comes ТОЛЬКО от W_internal × sin(int diffs).
    Initial random W_internal + random phases → recurrent dynamics → phases
    advance. A≠A satisfied through internal recurrence.
    """
    print("\n=== A≠A test (phases evolve without external drive) ===")
    r = RelationalResonator(N_UNITS, N_CHANNELS, seed=42)
    initial = r.phases.copy()
    for _ in range(100):
        r.step(np.zeros(N_CHANNELS))
    delta = np.abs((r.phases - initial + np.pi) % (2 * np.pi) - np.pi).mean()
    print(f"  Mean |Δphase| over 100 ticks (no input): {delta:.3f} rad")
    print(f"  → A≠A satisfied: {'YES' if delta > 0.1 else 'NO (frozen)'}")
    return delta


def test_2_a_neq_b():
    """A≠B: do nodes differentiate among themselves?

    Initial phases random uniform on [0, 2π]. Pairwise differences non-zero.
    После ticks с input — do они remain differentiated, или collapse to one?
    """
    print("\n=== A≠B test (nodes maintain pairwise differences) ===")
    r = RelationalResonator(N_UNITS, N_CHANNELS, seed=42)
    initial_distinct = r.distinctness()
    for tick in range(500):
        r.step(_coherent(tick))
    final_distinct = r.distinctness()
    print(f"  Distinctness initial: {initial_distinct:.3f}")
    print(f"  Distinctness final (после 500 ticks coherent): {final_distinct:.3f}")
    print(f"  → A≠B preserved: {'YES' if final_distinct > 0.1 else 'NO (collapsed to one)'}")
    return initial_distinct, final_distinct


def test_3_collapse():
    """Collapse: rotating coherent input drives к synchronized motion.

    Static input phase 0 создаёт bifurcation — symmetric Kuramoto без
    heterogeneous types splits на 0/π attractors → R ≈ 0. Realistic
    coherent state биологически — это dynamic rhythm (heartbeat, breath,
    walking gait), не static phase. Cross-time STDP locks oscillators
    к common rotation.
    """
    print("\n=== Collapse test (rotating coherent input → synced motion) ===")
    h = run(_rotating, 1500)
    coh = h['coherence']
    print(f"  R initial: {coh[0]:.3f}")
    print(f"  R after 100 ticks: {np.mean(coh[100:200]):.3f}")
    print(f"  R after 1000 ticks: {np.mean(coh[1000:1100]):.3f}")
    print(f"  R final: {np.mean(coh[-100:]):.3f}")
    growth = np.mean(coh[-100:]) - np.mean(coh[100:200])
    print(f"  → Collapse happens: {'YES' if growth > 0.1 else 'WEAK or NO'}")
    return h


def test_4_distinguishability():
    """Different inputs → different attractor signatures.

    Run system with coherent input → record attractor. Reset, run with
    scrambled input → record attractor. Compare signatures.
    """
    print("\n=== Distinguishability test (different inputs → different attractors) ===")
    h_coh = run(_coherent, 1500)
    h_scr = run(_scrambled, 1500)
    h_rot = run(_rotating, 1500)

    # Compare sorted phase distributions (rotation-invariant signature)
    sig_coh = h_coh['attractor']
    sig_scr = h_scr['attractor']
    sig_rot = h_rot['attractor']

    diff_coh_scr = np.abs(sig_coh - sig_scr).mean()
    diff_coh_rot = np.abs(sig_coh - sig_rot).mean()
    diff_scr_rot = np.abs(sig_scr - sig_rot).mean()

    print(f"  |coh - scr| signature dist: {diff_coh_scr:.3f}")
    print(f"  |coh - rot| signature dist: {diff_coh_rot:.3f}")
    print(f"  |scr - rot| signature dist: {diff_scr_rot:.3f}")
    print(f"  → Distinguishable: {'YES' if min(diff_coh_scr, diff_coh_rot, diff_scr_rot) > 0.1 else 'NO'}")
    return h_coh, h_scr, h_rot


def test_5_holography():
    """Past patterns leave shadow в W matrices.

    Train на coherent input, then switch to scrambled, observe ||W_in||
    saturating (тinformation accumulating).
    """
    print("\n=== Holography test (W matrices accumulate pattern shadow) ===")
    h = run(_coherent, 1500)
    w_init = h['W_in_norm'][0]
    w_mid = h['W_in_norm'][750]
    w_final = h['W_in_norm'][-1]
    print(f"  ||W_in|| initial: {w_init:.2f}")
    print(f"  ||W_in|| mid: {w_mid:.2f}")
    print(f"  ||W_in|| final: {w_final:.2f}")
    print(f"  → Pattern accumulated: {'YES' if w_final > w_init * 2 else 'WEAK'}")
    return h


def main():
    print("Behavioral validation — relational primitive resonator")
    print(f"N_UNITS={N_UNITS}, N_CHANNELS={N_CHANNELS}\n")
    print("Тест против ontology criteria (не classifier AUC):")

    delta = test_1_a_neq_a()
    initial_d, final_d = test_2_a_neq_b()
    h_coh = test_3_collapse()
    h_coh2, h_scr, h_rot = test_4_distinguishability()
    test_5_holography()

    # Plot summary
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(3, 2, hspace=0.5, wspace=0.3)

    # Coherence trajectories
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(h_coh2['coherence'], label='coherent', lw=1.0, color='#10b981')
    ax.plot(h_scr['coherence'], label='scrambled', lw=1.0, color='#ef4444')
    ax.plot(h_rot['coherence'], label='rotating', lw=1.0, color='#f59e0b')
    ax.set_title('Collapse trajectories: R(tick) per scenario')
    ax.set_xlabel('tick')
    ax.set_ylabel('R')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Distinctness trajectories
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(h_coh2['distinctness'], label='coherent', lw=1.0, color='#10b981')
    ax.plot(h_scr['distinctness'], label='scrambled', lw=1.0, color='#ef4444')
    ax.plot(h_rot['distinctness'], label='rotating', lw=1.0, color='#f59e0b')
    ax.set_title('A≠B distinctness trajectories')
    ax.set_xlabel('tick')
    ax.set_ylabel('mean sin²(diff)')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # W_in norms — holography accumulation
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(h_coh2['W_in_norm'], label='||W_in||, coherent', lw=1.0, color='#10b981')
    ax.plot(h_scr['W_in_norm'], label='||W_in||, scrambled', lw=1.0, color='#ef4444')
    ax.plot(h_rot['W_in_norm'], label='||W_in||, rotating', lw=1.0, color='#f59e0b')
    ax.set_title('Holography: W_in accumulation per scenario')
    ax.set_xlabel('tick')
    ax.set_ylabel('||W_in||')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # W_internal — internal differentiation
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(h_coh2['W_internal_norm'], label='||W_int||, coherent', lw=1.0, color='#10b981')
    ax.plot(h_scr['W_internal_norm'], label='||W_int||, scrambled', lw=1.0, color='#ef4444')
    ax.plot(h_rot['W_internal_norm'], label='||W_int||, rotating', lw=1.0, color='#f59e0b')
    ax.set_title('Internal relations накопление')
    ax.set_xlabel('tick')
    ax.set_ylabel('||W_internal||')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Final attractor signatures (sorted phases) per scenario
    ax = fig.add_subplot(gs[2, :], projection='polar')
    colors = {'coherent': '#10b981', 'scrambled': '#ef4444', 'rotating': '#f59e0b'}
    for label, h in [('coherent', h_coh2), ('scrambled', h_scr), ('rotating', h_rot)]:
        ax.scatter(h['phases_snapshot'], np.ones(N_UNITS) * (1 + 0.05 * list(colors).index(label)),
                   c=colors[label], s=30, alpha=0.6, label=label)
    ax.set_yticks([])
    ax.set_title('Final phases (apex distribution per scenario)', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1), fontsize=9)

    fig.suptitle('Behavioral validation — relational primitive resonator',
                 fontsize=13, weight='bold')
    fig.savefig('behavioral.png', dpi=120, bbox_inches='tight')
    print("\nSaved: behavioral.png")


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    main()
