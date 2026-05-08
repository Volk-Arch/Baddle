"""config.py — system configuration.

Single source of truth для topology choices. All scaling decisions
topology-derived или statistical conventions — никаких magic strengths.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
from typing import Optional


@dataclass
class Configuration:
    """Wave_mvp_free system configuration.

    All values — topology choices или biological constants. Scaling
    decisions derived (Xavier 1/√fan-in, plasticity 1/√N, etc.).
    """
    # Topology
    n_units: int = 64
    n_input_channels: int = 24
    n_time_channels: int = 3
    n_feedback_channels: int = 6

    # Biology — Dale's law cortical ratio
    excitatory_ratio: float = 0.8

    # Loop closure window — echoic memory analogue
    feedback_duration_ticks: int = 50

    # Per-tick simulated time advance
    tick_seconds: float = 1.0

    # Streaming text rate
    words_per_tick: float = 0.04

    # TimeWaves periods (biological reality, не tuning)
    time_periods_sec: dict = field(default_factory=lambda: {
        'circadian': 24 * 3600,
        'ultradian': 90 * 60,
        'infradian': 7 * 24 * 3600,
    })

    # PhaseMemory cap — FIFO eviction beyond this size (kind-aware:
    # drops oldest 'word' entries first, preserves consolidation/feedback).
    # Default 50000 ≈ 30-40MB cap (~3-6 months typical use). Set None
    # для unbounded (memory grows with all entries forever — careful).
    max_memory_entries: Optional[int] = 50_000

    # Generator behavior
    history_window: int = 200
    cooldown_ticks: int = 10
    # Auto-spontaneous: per-tick invocation gated through generator's
    # state-change check (sim > 0.85 to last check → skip). Wave-native
    # rhythm — «когда настройка изменилась» trigger, не tick counter.
    # `False` opts out — recall fires только manually через REPL.
    auto_spontaneous: bool = True

    # Reproducibility
    seed: int = 42

    # Time sync — initialize phases от wall-clock
    sync_time_to_now: bool = True

    @property
    def n_channels(self) -> int:
        """Total resonator input channels."""
        return (self.n_input_channels + self.n_time_channels
                + self.n_feedback_channels)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'Configuration':
        return cls(**d)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path | str) -> 'Configuration':
        path = Path(path)
        with open(path, 'r', encoding='utf-8') as f:
            return cls.from_dict(json.load(f))
