"""config.py — system configuration.

Single source of truth для topology choices. All scaling decisions
topology-derived или statistical conventions — никаких magic strengths.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
import json
from pathlib import Path
from typing import Optional


# ── Phase 3 D — gradual detector replacement ──────────────────────────────
#
# Hand-coded detectors named here skipped в cognitive_loop main loop;
# wave-driven replacements (см. `detector_replacements.py`) emit signals
# с original detector's type/dedup_key чтобы UI сделать seamless switch.
#
# Включается через env var `WAVE_DEPRECATED_DETECTORS` (comma-separated)
# OR runtime mutation `DEPRECATED_DETECTORS.add('detect_X')`.
# Initially pure observation — both old + new fire parallel, A/B log
# в `data/detector_ab_log.jsonl` фиксирует что когда сработало.
#
# Pilot kandidates ordered by replacement risk (low → high):
#   1. detect_coherence_crit       — simple threshold, static text, no actions
#   2. detect_morning_briefing     — ritual timing, predictable
#   3. detect_evening_retro        — ritual timing
#   4. detect_overloaded_state     — rich (heavy_goal, actions) — late stage
DEPRECATED_DETECTORS: set[str] = set(
    name.strip() for name in
    (os.environ.get("WAVE_DEPRECATED_DETECTORS") or "").split(",")
    if name.strip()
)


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

    # Generator behavior
    history_window: int = 200
    cooldown_ticks: int = 10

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
