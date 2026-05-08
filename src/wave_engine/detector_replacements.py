"""Wave-driven replacements для hand-coded detectors (Phase 3 D pilot).

Phase 3 D — gradual deprecation `src/process/detectors.py` через wave engine.
Pattern: each function maps wave emissions + chem/HRV state → optional
`Signal` с **original detector's type/text/dedup_key** чтобы UI сделать
seamless switch. Когда replacement validated, hand-coded detector добавляется
в `config.DEPRECATED_DETECTORS` set → cognitive_loop skip'ает оригинал.

## Procedure для miграции одного detector

1. Write replacement function here (this file)
2. Add к `REPLACEMENT_FUNCTIONS` dict (keyed by original detector name)
3. Run parallel неделю — A/B log fixes когда old vs new fires
4. If overlap ≥ 80% и no false positives → add detector name к
   `DEPRECATED_DETECTORS` env var → config flag picks up на restart
5. Hand-coded detector marked `@deprecated`, dropped в следующий cleanup pass

## Pilot #1: detect_coherence_crit → coherence_crit_from_wave

Original logic: HRV coherence < 0.25 → fire warning «Coherence очень низкая».
Wave logic: recent dissonance emission AND user.hrv_coherence below threshold.
Wave dissonance = sudden coherence drop > 2σ; combined с absolute threshold
filters false positives (random low coh during HRV warmup).
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional, Callable

logger = logging.getLogger(__name__)


# Thresholds — copy from src/process/detectors.py для self-contained replacement.
# Источник: detect_coherence_crit использовал HRV_COHERENCE_CRITICAL=0.25.
HRV_COHERENCE_CRITICAL = 0.25


def coherence_crit_from_wave(rgk: Any, recent_events: list,
                              now: Optional[float] = None) -> Optional[Any]:
    """Replaces `detect_coherence_crit` через wave_dissonance + chem state.

    Fires когда:
      - Recent wave_dissonance emission (last 60s of activity)
      - AND `rgk.hrv_coherence` < HRV_COHERENCE_CRITICAL
      - AND HRV manager actually running (parity с original detector)

    Returns Signal с type='coherence_crit' (same UI handler) или None.

    Args:
        rgk: РГК instance (даёт hrv_coherence + manager check)
        recent_events: list[EmissionEvent] — wave emissions since recent past
        now: epoch seconds (default time.time())
    """
    if now is None:
        now = time.time()

    # Sanity gate: HRV manager должен быть active (мы trust its data)
    try:
        from ..sensors.manager import get_manager as get_hrv_manager
        if not get_hrv_manager().is_running:
            return None
    except Exception:
        return None

    # Wave gate: recent dissonance emission (sudden coherence drop)
    has_dissonance = any(e.kind == 'dissonance' for e in recent_events)
    if not has_dissonance:
        return None

    # Threshold gate: absolute coherence below critical
    coh = getattr(rgk, 'hrv_coherence', None)
    if coh is None or coh >= HRV_COHERENCE_CRITICAL:
        return None

    from ..process.signals import Signal
    return Signal(
        type='coherence_crit',
        urgency=max(0.75, min(1.0, 1.0 - float(coh))),
        content={
            'type':       'coherence_crit',
            'severity':   'warning',
            'text':       'Coherence очень низкая. Сделай паузу.',
            'text_en':    'Coherence very low. Take a break.',
            # Provenance — debug visibility, не shown в UI
            'wave_replacement': True,
            'wave_kinds_seen': sorted({e.kind for e in recent_events}),
        },
        expires_at=now + 600,  # 10 мин — same as original
        dedup_key='coherence_crit',  # collide с old → dispatcher dedup
        source='wave_engine_replaces:detect_coherence_crit',
    )


# Registry — original detector name → replacement function. Когда detector
# попадает в DEPRECATED_DETECTORS, cognitive_loop runs соответствующую
# replacement function вместо original. Replacement functions accept
# (rgk, recent_events, now) и возвращают Optional[Signal].
REPLACEMENT_FUNCTIONS: dict[str, Callable] = {
    'detect_coherence_crit': coherence_crit_from_wave,
}


# ── A/B logging ──────────────────────────────────────────────────────────


def log_ab_decision(detector_name: str, source: str, fired: bool,
                     content_summary: Optional[dict] = None) -> None:
    """Append к `data/detector_ab_log.jsonl` для post-hoc analysis.

    Args:
        detector_name: 'detect_coherence_crit' etc.
        source: 'original' или 'wave_replacement'
        fired: True if Signal returned, False if path skipped/empty
        content_summary: optional fields для diagnosis (urgency, text head, ...)
    """
    import json
    from ..storage.paths import DATA_DIR

    entry = {
        'ts':            round(time.time(), 3),
        'detector':      detector_name,
        'source':        source,
        'fired':         bool(fired),
    }
    if content_summary:
        entry['content'] = content_summary
    try:
        path = DATA_DIR / 'detector_ab_log.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    except OSError as e:
        logger.debug(f"[detector_ab] log write failed: {e}")
