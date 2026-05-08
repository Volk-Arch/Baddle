"""generator.py — output side wave architecture.

Замыкает loop: resonator state → emission events.

Онтология:
    - `[3]` Можно всё → стало одно (главная операция emit moment)
    - `[19]` Фокус — точка стабилизации
    - `[10]` Бытие = вечный акт выбора (rollout = пробовать ветви)
    - `[40]` Голография — past patterns surface при resonance match

Параметр-free thresholds:
    - Emission: coherence > running 75th quantile AND recent stability
      (quartile decomposition — mathematical convention, не magic)
    - Spontaneous: top match similarity > rest mean + 2σ (z-score outlier,
      universal stats convention 95% rule)
    - Anti-duplicate: skip emit если phase signature ≈ last_emit
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .resonator import RelationalResonator
from .memory import PhaseMemory, MemoryEntry

logger = logging.getLogger(__name__)


@dataclass
class EmissionEvent:
    """One emission event from generator."""
    tick: int
    kind: str  # 'focus' / 'recall' / 'dissonance'
    phases: np.ndarray
    coherence: float
    distinctness: float
    note: str = ''


class WaveGenerator:
    """Output side resonator. Наблюдает живой Resonator, эмиттит events.

    Three event kinds:
        focus       — стабильный focus (high coherence + low recent change)
        recall      — current state strong-resonates с past memory
        dissonance  — coherence sharply dropped relative own history
    """

    # Spontaneous state-change gate — sim threshold above which we skip
    # check ('state didn't shift enough since last spontaneous attempt').
    # 0.85 ≈ ~15% pattern shift required, semantic «новое слышу» trigger.
    SPONTANEOUS_STATE_SHIFT_THRESHOLD = 0.85

    def __init__(
        self,
        resonator: RelationalResonator,
        history_window: int = 200,
        cooldown_ticks: int = 10,
    ):
        self.r = resonator
        self.coh_history: deque[float] = deque(maxlen=history_window)
        self.dist_history: deque[float] = deque(maxlen=history_window)
        self.last_emit_signature: Optional[np.ndarray] = None
        self.last_emit_tick: int = -1
        self.tick_count: int = 0
        self.cooldown_ticks = cooldown_ticks
        # State-change tracking для spontaneous (separate от last_emit_signature
        # потому что spontaneous может skip без emit — нужен independent
        # «когда последний раз check'ал» marker).
        self._last_spontaneous_state: Optional[np.ndarray] = None

    def observe(self) -> Optional[EmissionEvent]:
        """One tick observation. Returns event если эмиссия наступила."""
        coh = self.r.coherence()
        dist = self.r.distinctness()
        self.coh_history.append(coh)
        self.dist_history.append(dist)
        self.tick_count += 1

        if len(self.coh_history) < 50:
            return None  # warmup — не достаточно history для quantiles

        # Cooldown — после emit подождать перед следующей
        if self.tick_count - self.last_emit_tick < self.cooldown_ticks:
            return None

        # Anti-duplicate — skip если phase pattern ≈ last emit
        if self.last_emit_signature is not None:
            sim = PhaseMemory.circular_similarity(
                self.r.phases, self.last_emit_signature
            )
            if sim > 0.95:
                return None

        # Detect dissonance — coherence sharply dropped
        recent = list(self.coh_history)
        recent_mean = np.mean(recent[-30:])
        recent_std = np.std(recent[-30:])
        if recent_std > 1e-6 and coh < recent_mean - 2 * recent_std:
            return self._emit('dissonance', coh, dist,
                              note=f'R={coh:.2f} below {recent_mean:.2f}-2σ')

        # Detect focus — coherence at top quartile + stable recent
        q75 = float(np.quantile(recent, 0.75))
        if coh > q75:
            recent_change = float(np.abs(np.diff(recent[-10:])).mean())
            if recent_change < recent_std * 0.5:
                return self._emit('focus', coh, dist,
                                  note=f'R={coh:.2f} > q75={q75:.2f}, stable')

        return None

    def _emit(self, kind: str, coh: float, dist: float, note: str = '') -> EmissionEvent:
        event = EmissionEvent(
            tick=self.tick_count,
            kind=kind,
            phases=self.r.phases.copy(),
            coherence=coh,
            distinctness=dist,
            note=note,
        )
        self.last_emit_signature = self.r.phases.copy()
        self.last_emit_tick = self.tick_count
        return event

    def spontaneous(self, memory: PhaseMemory) -> Optional[EmissionEvent]:
        """Surface strong past pattern matching current state.

        Z-score outlier: top match significantly above rest of memory by 2σ.
        Не magic threshold — universal stats convention.

        Two-stage gating:
          1. **State-change gate** — skip если current phase ≈
             `_last_spontaneous_state` (sim > SPONTANEOUS_STATE_SHIFT_THRESHOLD).
             «Wave настройка не сдвинулась с последней проверки → нет смысла
             заново сравнивать с памятью». Это semantic «когда что-то новое
             слышу» trigger, не tick-counter throttle. Adaptive density:
             stable state → silent; shifting state → frequent recall checks.
          2. **Anti-duplicate** — skip если current phase ≈ last_emit_signature
             (sim > 0.95). Same gate как observe() — prevents spam после emit.

        Cost per call O(n_units × len(memory)) — typically <1ms даже при
        N=1000 entries, но state-change gate skips most calls anyway.
        """
        if len(memory) < 5:
            return None
        # State-change gate (1) — primary throttle, semantic «новое слышу»
        if self._last_spontaneous_state is not None:
            shift_sim = PhaseMemory.circular_similarity(
                self.r.phases, self._last_spontaneous_state
            )
            if shift_sim > self.SPONTANEOUS_STATE_SHIFT_THRESHOLD:
                return None
        self._last_spontaneous_state = self.r.phases.copy()
        # Anti-duplicate (2) — same gate как observe()
        if self.last_emit_signature is not None:
            sim = PhaseMemory.circular_similarity(
                self.r.phases, self.last_emit_signature
            )
            if sim > 0.95:
                return None
        all_matches = memory.recall(self.r.phases, top_k=len(memory))
        sims = np.array([s for s, _ in all_matches])
        top_sim, top_entry = all_matches[0]
        rest = sims[1:]
        if len(rest) < 2:
            return None
        rest_mean = float(rest.mean())
        rest_std = float(rest.std())
        if rest_std < 1e-6:
            return None
        z = (top_sim - rest_mean) / rest_std
        if z > 2.0:
            # Use _emit() helper для anti-duplicate signature update +
            # last_emit_tick → consistent state с observe() emissions
            event = self._emit(
                'recall', self.r.coherence(), self.r.distinctness(),
                note=f'«{top_entry.word}» z={z:.2f}',
            )
            logger.info("spontaneous recall: %s", event.note)
            return event
        return None

    def save_state(self) -> dict:
        sig = self.last_emit_signature
        return {
            'coh_history': list(self.coh_history),
            'dist_history': list(self.dist_history),
            'last_emit_signature': sig.tolist() if sig is not None else None,
            'last_emit_tick': int(self.last_emit_tick),
            'tick_count': int(self.tick_count),
        }

    def load_state(self, state: dict) -> None:
        from collections import deque
        maxlen = self.coh_history.maxlen
        self.coh_history = deque(state['coh_history'], maxlen=maxlen)
        self.dist_history = deque(state['dist_history'], maxlen=maxlen)
        sig = state['last_emit_signature']
        self.last_emit_signature = (
            np.asarray(sig).copy() if sig is not None else None
        )
        self.last_emit_tick = int(state['last_emit_tick'])
        self.tick_count = int(state['tick_count'])

    def rollout(self, n_steps: int, hypothetical_input: np.ndarray) -> dict:
        """Predictive rollout с snapshot/restore.

        Simulate forward с гипотетическим input — return final state +
        coherence trajectory. Restore actual state after — без mutation.
        """
        # Snapshot full state
        saved_phases = self.r.phases.copy()
        saved_prev_phases = self.r.prev_phases.copy()
        saved_prev_ch = self.r.prev_channel_phases.copy()
        saved_W_in = self.r.W_in.copy()
        saved_W_int = self.r.W_internal.copy()
        saved_first = self.r._first_step

        coh_traj = []
        try:
            for _ in range(n_steps):
                self.r.step(hypothetical_input)
                coh_traj.append(self.r.coherence())
            return {
                'final_phases': self.r.phases.copy(),
                'final_coherence': self.r.coherence(),
                'final_distinctness': self.r.distinctness(),
                'coherence_trajectory': np.array(coh_traj),
            }
        finally:
            # Restore — actual dynamics не affected
            self.r.phases = saved_phases
            self.r.prev_phases = saved_prev_phases
            self.r.prev_channel_phases = saved_prev_ch
            self.r.W_in = saved_W_in
            self.r.W_internal = saved_W_int
            self.r._first_step = saved_first
