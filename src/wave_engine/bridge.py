"""bridge.py — integration layer wave_engine ↔ Baddle.

Phase 1: observability mode. wave_engine receives same text input как
Baddle, accumulates patterns, logs emissions. **Не влияет на decisions.**

Phase 2 (future): emission-driven actions, replace some Baddle detectors.

Usage в Baddle code:

    from src.wave_engine.bridge import WaveBridge

    # При обработке user message:
    try:
        WaveBridge.get().observe_user_message(text)
    except Exception as e:
        logger.warning("wave bridge failed: %s", e)

WaveBridge handles:
- Lazy initialization (sentence-transformer не загружается до первого use)
- Auto-load state if exists, save periodically
- Graceful failure — exceptions logged, не break Baddle
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .session import Session
from .config import Configuration
from .generator import EmissionEvent

logger = logging.getLogger(__name__)

# Default persistence path — created lazily при first save
DEFAULT_STATE_PATH = Path('data/wave_state/default')


class WaveBridge:
    """Singleton-like bridge между Baddle и wave_engine.

    Lazy-initialized — sentence-transformer load deferred. Auto-saves
    state every N emissions для durability в production.
    """
    _instance: Optional['WaveBridge'] = None

    @classmethod
    def get(cls, state_path: Path | str = DEFAULT_STATE_PATH,
            config: Optional[Configuration] = None) -> 'WaveBridge':
        """Singleton accessor — same instance across Baddle process."""
        if cls._instance is None:
            cls._instance = cls(state_path, config)
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset singleton — для testing."""
        cls._instance = None

    def __init__(self, state_path: Path | str = DEFAULT_STATE_PATH,
                 config: Optional[Configuration] = None,
                 auto_save_every: int = 10):
        self.state_path = Path(state_path)
        self.config = config
        self._session: Optional[Session] = None
        self._auto_save_every = auto_save_every
        self._emissions_since_save = 0
        logger.debug("WaveBridge created — state_path=%s", self.state_path)

    @property
    def session(self) -> Session:
        """Lazy-init Session — defers heavy sentence-transformer load."""
        if self._session is None:
            self._session = Session(self.config)
            # Auto-load existing state если найдём
            if (self.state_path.is_dir()
                    and (self.state_path / 'config.json').exists()):
                try:
                    self._session.load(self.state_path)
                    logger.info(
                        "WaveBridge: loaded state from %s "
                        "(memory=%d, events=%d, tick=%d)",
                        self.state_path, len(self._session.memory),
                        len(self._session.events), self._session.tick,
                    )
                except Exception as e:
                    logger.warning(
                        "WaveBridge: failed loading from %s — %s",
                        self.state_path, e,
                    )
        return self._session

    def observe_user_message(self, message: str) -> list[EmissionEvent]:
        """Feed user message → wave_engine. Returns emission events.

        Phase 1: read-only. Events logged. Baddle decisions не affected.
        """
        if not message or not message.strip():
            return []
        try:
            events = self.session.process_text(message.strip())
            if events:
                logger.info(
                    "WaveBridge observed %d emissions: %s",
                    len(events),
                    ', '.join(f"{e.kind}({e.note[:30]})" for e in events),
                )
                self._emissions_since_save += len(events)
                if self._emissions_since_save >= self._auto_save_every:
                    self.save_state()
            return events
        except Exception as e:
            logger.exception("WaveBridge observe failed: %s", e)
            return []

    def save_state(self) -> None:
        """Persist current session state. Called auto + on demand."""
        if self._session is None:
            return
        try:
            self._session.save(self.state_path)
            self._emissions_since_save = 0
            logger.debug("WaveBridge state saved к %s", self.state_path)
        except Exception as e:
            logger.warning("WaveBridge save failed — %s", e)

    def get_state_summary(self) -> dict:
        """Snapshot для diagnostics / monitoring endpoints.

        Lightweight — без heavy data, только metrics.
        """
        if self._session is None:
            return {'initialized': False}
        s = self._session
        return {
            'initialized': True,
            'tick': s.tick,
            'memory_entries': len(s.memory),
            'events_total': len(s.events),
            'coherence': float(s.resonator.coherence()),
            'distinctness': float(s.resonator.distinctness()),
            'recent_events': [
                {'tick': e.tick, 'kind': e.kind, 'note': e.note}
                for e in s.events[-5:]
            ],
            'time_seconds': float(s.time_waves.t_seconds),
        }
