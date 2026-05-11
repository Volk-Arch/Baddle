"""detector_facade.py — bridge wave emissions ↔ Baddle Signal dispatcher.

Wave EmissionEvent от WaveGenerator конвертируется в `Signal` objects
compatible с `src/process/signals.py` Dispatcher. Это enables gradual
replacement hand-coded detectors:

    src/process/detectors.py (1766 LOC, 21 detectors)
        ↓ replaced by
    Wave emissions → emission_to_signal() → existing Dispatcher

Mapping conventions:
    Wave kind     → Signal type        urgency  expires
    'focus'       → 'wave_focus'       0.4      60s    (advisory)
    'dissonance'  → 'wave_dissonance'  0.75     300s   (significant)
    'recall'      → 'wave_recall'      0.55     600s   (suggestion)

Existing detector concepts что wave наследует:
    detect_coherence_crit / detect_overloaded_state →
        wave dissonance с metadata source='hrv'/'arousal'
    detect_sync_seeking / detect_*_probe →
        wave recall с metadata pattern_match info
    detect_morning_briefing / detect_evening_retro →
        wave_engine.observe_event() с kind='ritual'
        (не wave-emission, а explicit ritual marker)
"""
from __future__ import annotations

import time
from typing import Any, List, Optional

from .generator import EmissionEvent


# Default urgencies — wave emissions advisory, не critical
DEFAULT_URGENCY = {
    'focus':            0.4,   # noticing stable state — gentle
    'dissonance':       0.75,  # significant pattern divergence
    'recall':           0.55,  # past pattern surface — suggestion
    # ── Phase 3' additive (placeholders, см. INTEGRATION.md §C+D).
    # Actual detection logic landed per-kind в WaveGenerator / separate
    # detector functions; mapping здесь чтобы emission_to_signal знал
    # urgency/expires/severity при появлении.
    'resonance_match':  0.55,  # rich recall (z>2σ + substantive metadata)
    'focus_lock':       0.35,  # sustained focus N ticks — positive reinforcement
    'dissonance_burst': 0.65,  # explicit semantic complement к coherence_crit
    'pattern_emerged':  0.45,  # W matrix crystallization milestone (~1/hour cap)
}

# Default expires durations (seconds) — pattern relevance window
DEFAULT_EXPIRES_SEC = {
    'focus':            60.0,    # 1 min — focus state fades quickly
    'dissonance':       300.0,   # 5 min — mismatch persists awhile
    'recall':           600.0,   # 10 min — past patterns relevant longer
    'resonance_match':  900.0,   # 15 min — recall context relevant дольше
    'focus_lock':       120.0,   # 2 min — flow state markup
    'dissonance_burst': 300.0,
    'pattern_emerged':  3600.0,  # 1 hour — milestone, не frequent
}

# Severity mapping для Signal content
DEFAULT_SEVERITY = {
    'focus':            'info',
    'dissonance':       'medium',
    'recall':           'info',
    'resonance_match':  'info',
    'focus_lock':       'info',
    'dissonance_burst': 'medium',
    'pattern_emerged':  'info',
}


def emission_to_signal(event: EmissionEvent,
                       now: Optional[float] = None,
                       extra_metadata: Optional[dict] = None) -> Any:
    """Convert wave EmissionEvent → Baddle Signal.

    Lazy import Signal — позволяет detector_facade быть testable без
    full Baddle pipeline imports.
    """
    from src.process.signals import Signal

    now_ts = now if now is not None else time.time()
    sig_type = f"wave_{event.kind}"
    urgency = DEFAULT_URGENCY.get(event.kind, 0.5)
    expires_at = now_ts + DEFAULT_EXPIRES_SEC.get(event.kind, 300.0)
    severity = DEFAULT_SEVERITY.get(event.kind, 'info')

    content = {
        'type': sig_type,
        'severity': severity,
        'text': event.note,
        'wave_kind': event.kind,
        'coherence': float(event.coherence),
        'distinctness': float(event.distinctness),
        'tick': int(event.tick),
    }
    if extra_metadata:
        content.update(extra_metadata)

    # dedup_key — unique per-event но short window (tick + note prefix)
    dedup_key = f"{sig_type}:{event.tick}:{event.note[:40]}"

    return Signal(
        type=sig_type,
        urgency=urgency,
        content=content,
        expires_at=expires_at,
        dedup_key=dedup_key,
        source='wave_engine',
    )


def emissions_to_signals(events: List[EmissionEvent],
                         now: Optional[float] = None,
                         extra_metadata: Optional[dict] = None) -> List[Any]:
    """Batch convert — для Dispatcher candidate list."""
    return [emission_to_signal(e, now=now, extra_metadata=extra_metadata)
            for e in events]
