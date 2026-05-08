"""wave_engine — relation-primitive wave architecture.

Парameter-free резонатор on coupled oscillators с биологически
обоснованными architectural ingredients. См. prototypes/wave_engine/
для design docs (PARADIGM.md, INTEGRATION.md, README.md).

Public API:
    Configuration       — system topology + biology constants
    Session             — orchestration (text → resonator → memory + events)
    RelationalResonator — coupled oscillator network
    TimeWaves           — circadian/ultradian/infradian rhythm channels
    PhaseTextAdapter    — sentence-transformer → phases
    StreamingPhaseAdapter — per-word streaming с slerp
    HRVPhaseAdapter     — heart rate variability → phases
    AudioPhaseAdapter   — audio prosody → phases
    PhaseMemory         — phase snapshots + circular similarity recall
    MemoryEntry         — single memory entry
    WaveGenerator       — emission events + predictive rollout
    EmissionEvent       — focus / dissonance / recall event
"""
from .config import Configuration
from .session import Session
from .resonator import RelationalResonator, TimeWaves
from .adapters import (
    PhaseTextAdapter,
    StreamingPhaseAdapter,
    HRVPhaseAdapter,
    AudioPhaseAdapter,
)
from .memory import PhaseMemory, MemoryEntry
from .generator import WaveGenerator, EmissionEvent
from .bridge import WaveBridge

__all__ = [
    'Configuration',
    'Session',
    'WaveBridge',
    'RelationalResonator',
    'TimeWaves',
    'PhaseTextAdapter',
    'StreamingPhaseAdapter',
    'HRVPhaseAdapter',
    'AudioPhaseAdapter',
    'PhaseMemory',
    'MemoryEntry',
    'WaveGenerator',
    'EmissionEvent',
]
