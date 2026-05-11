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

import numpy as np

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

    # Auto-save policy — time-based + emergency flush.
    # Was count-based (every 10 emissions) — generated 25MB writes раз в
    # минуту при active use → 3.6GB/day SSD wear. Time-based caps freq;
    # emergency flush prevents losing >N emissions если crash без save.
    DEFAULT_AUTO_SAVE_INTERVAL_SEC = 600.0  # 10 min minimum between saves
    EMERGENCY_FLUSH_EMISSIONS = 100         # force save если accumulated много

    def __init__(self, state_path: Path | str = DEFAULT_STATE_PATH,
                 config: Optional[Configuration] = None,
                 auto_save_interval_sec: Optional[float] = None):
        import time as _time
        self.state_path = Path(state_path)
        self.config = config
        self._session: Optional[Session] = None
        self._auto_save_interval_sec = (auto_save_interval_sec
                                          if auto_save_interval_sec is not None
                                          else self.DEFAULT_AUTO_SAVE_INTERVAL_SEC)
        self._emissions_since_save = 0
        self._last_save_ts: float = _time.time()  # init now → next save в 10 min
        # Last consolidation tracking — для diagnostics + 24h gate
        self._last_consolidation_ts: Optional[float] = None
        self._last_consolidation_summary: Optional[dict] = None
        # Idle loop — continuous activation между user messages
        self._idle_loop: Optional["WaveIdleLoop"] = None  # noqa: F821
        logger.debug("WaveBridge created — state_path=%s, save_interval=%.0fs",
                      self.state_path, self._auto_save_interval_sec)

    def _maybe_auto_save(self, n_new_emissions: int) -> None:
        """Time-throttled auto-save с emergency flush.

        Saves когда EITHER `_auto_save_interval_sec` elapsed (10 min default)
        OR `_emissions_since_save >= EMERGENCY_FLUSH_EMISSIONS` (>100 — risk
        loss too high). No-op если no new emissions accumulated.
        """
        import time as _time
        self._emissions_since_save += max(0, n_new_emissions)
        if self._emissions_since_save <= 0:
            return  # nothing к save
        now = _time.time()
        elapsed = now - self._last_save_ts
        force = self._emissions_since_save >= self.EMERGENCY_FLUSH_EMISSIONS
        if force or elapsed >= self._auto_save_interval_sec:
            self.save_state()  # resets counter + updates _last_save_ts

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
        Memory entries tagged kind='word' с metadata source='user'.

        Notifies idle loop (если running) — resets silence timer чтобы
        idle ticks не overlap с active conversation.
        """
        if self._idle_loop is not None:
            self._idle_loop.notify_user_activity()
        return self._observe_text(message, source='user')

    def observe_assistant_response(self, text: str,
                                   metadata: Optional[dict] = None) -> list[EmissionEvent]:
        """Feed LLM/system assistant response → wave_engine.

        Proxy pattern: wave learns от обеих сторон диалога — user input
        AND assistant output. Memory tagged source='assistant', plus
        any provided metadata (mode, intent, etc.).
        """
        meta = dict(metadata or {})
        meta.setdefault('source', 'assistant')
        return self._observe_text(text, source='assistant', metadata=meta)

    def _observe_text(self, text: str, source: str,
                       metadata: Optional[dict] = None) -> list[EmissionEvent]:
        """Internal — common path для user / assistant text observation."""
        if not text or not text.strip():
            return []
        try:
            sess = self.session
            # Snapshot starting tick — для tagging entries from this call
            start_tick = sess.tick
            events = sess.process_text(text.strip())
            # Tag memory entries created в этом call'е
            if metadata:
                for entry in sess.memory.entries:
                    if entry.tick > start_tick and not entry.metadata:
                        entry.metadata = dict(metadata)
                    elif entry.tick > start_tick:
                        entry.metadata.update(metadata)
            else:
                for entry in sess.memory.entries:
                    if entry.tick > start_tick and 'source' not in entry.metadata:
                        entry.metadata['source'] = source

            if events:
                logger.info(
                    "WaveBridge[%s] %d emissions: %s",
                    source, len(events),
                    ', '.join(f"{e.kind}({e.note[:30]})" for e in events),
                )
                self._maybe_auto_save(len(events))
            return events
        except Exception as e:
            logger.exception("WaveBridge observe[%s] failed: %s", source, e)
            return []

    def observe_event(self, name: str, kind: str = 'event',
                      metadata: Optional[dict] = None) -> list[EmissionEvent]:
        """Feed system event → wave_engine. Stored с metadata.

        Returns triggered emissions (Phase 1 logged).

        Examples:
            observe_event("morning_briefing", kind='event',
                          metadata={'rpe': 0.5})
            observe_event("focus_pattern_detected", kind='pattern',
                          metadata={'modality': 'hrv'})
        """
        if not name or not name.strip():
            return []
        try:
            # Get/create session, then add event manually + run minimal ticks
            sess = self.session
            # Use name as "word" surrogate via PhaseTextAdapter fallback
            from .adapters import PhaseTextAdapter
            adapter = PhaseTextAdapter(
                n_channels=sess.config.n_input_channels, seed=sess.config.seed,
            )
            input_phases = adapter.encode(name)

            # Run one tick с этим input
            sess.time_waves.step(sess.config.tick_seconds)
            time_phases = sess.time_waves.phases()
            feedback_phases = sess._feedback_phases()
            ch_phases = np.concatenate([input_phases, time_phases, feedback_phases])
            sess.resonator.step(ch_phases)
            sess.tick += 1

            coh = sess.resonator.coherence()
            dist = sess.resonator.distinctness()
            sess.coherence_history.append(coh)
            sess.distinctness_history.append(dist)

            # Store с specified kind + metadata + time anchor.
            # time_phases (circadian/ultradian/infradian) snapshot enables
            # time-conditioned recall (Role 4 «обычно в это время»);
            # created_at wall-clock — chronological recall (Role 5 «вчера»).
            import time as _time
            event_metadata = dict(metadata or {})
            event_metadata.setdefault('time_phases', time_phases.tolist())
            event_metadata.setdefault('created_at', _time.time())
            sess.memory.add(
                word=name.strip(),
                phases=sess.resonator.phases,
                coherence=coh,
                distinctness=dist,
                tick=sess.tick,
                kind=kind,
                metadata=event_metadata,
            )

            # Generator observe для emission detection
            event = sess.generator.observe()
            emissions = []
            if event is not None:
                sess.events.append(event)
                sess.last_emission = event
                emissions.append(event)
                logger.info(
                    "WaveBridge event '%s' triggered emission [%s]: %s",
                    name, event.kind, event.note,
                )
                self._maybe_auto_save(1)
            return emissions
        except Exception as e:
            logger.exception("WaveBridge observe_event failed: %s", e)
            return []

    def observe_thinking_action(self, action_dict: dict) -> list[EmissionEvent]:
        """Feed nand thinking action → wave_engine.

        Action dict from tick_emergent: {'action', 'phase', 'reason', ...}.
        Stored as kind='thinking_action' с full nand context as metadata.

        Allows wave to learn correlations между:
        - nand zones (CONFIRM/EXPLORE/CONFLICT)
        - nand actions (merge/pump/doubt/compare)
        - resonator state at decision moments

        Future: wave emissions могут influence nand thresholds (active
        inference closed loop — nand actions tagged с emission feedback).
        """
        if not action_dict:
            return []
        action = str(action_dict.get('action', 'unknown'))
        phase = str(action_dict.get('phase', ''))
        reason = str(action_dict.get('reason', ''))[:100]
        name = f"nand_{action}"
        if phase:
            name = f"{name}_{phase}"
        return self.observe_event(
            name,
            kind='thinking_action',
            metadata={
                'nand_action': action,
                'nand_phase': phase,
                'nand_reason': reason,
            },
        )

    def observe_user_feedback(self, kind: str,
                              metadata: Optional[dict] = None) -> list[EmissionEvent]:
        """Feed user feedback (accepted/rejected/ignored) → wave_engine.

        Critical signal: feedback closes loop user expectation → outcome.
        Wave learns which patterns lead к accepted vs rejected responses.

        Args:
            kind: feedback type — 'accepted' / 'rejected' / 'ignored' / etc.
            metadata: additional context (response_id, prompt, ...).
        """
        if not kind:
            return []
        meta = dict(metadata or {})
        meta['feedback_kind'] = kind
        return self.observe_event(
            f"feedback_{kind}",
            kind='feedback',
            metadata=meta,
        )

    def observe_chem_snapshot(self, vector: list[float],
                              balance: float, mode: str,
                              axis_names: Optional[list[str]] = None) -> list[EmissionEvent]:
        """Feed РГК chem state snapshot → wave_engine.

        Tracks correlations между chemistry-axis dynamics и emergent
        wave patterns. Periodic snapshot (heartbeat-frequency) sufficient.

        Args:
            vector: 5-dim chem state [DA, 5HT, NE, ACh, GABA] нормированный к [0, 1]
            balance: balance() formula result (~1.0 = corridor center)
            mode: R/C mode
            axis_names: optional names — default ['DA', '5HT', 'NE', 'ACh', 'GABA']
        """
        names = axis_names or ['DA', '5HT', 'NE', 'ACh', 'GABA']
        meta = {
            'balance': float(balance),
            'mode': str(mode),
            'chem_vector': [float(v) for v in vector],
        }
        for n, v in zip(names, vector):
            meta[f'axis_{n}'] = float(v)
        return self.observe_event(
            f"chem_snapshot_{mode}",
            kind='chem_state',
            metadata=meta,
        )

    def try_handle(self, message: str, lang: str = "ru") -> Optional[dict]:
        """Wave first-responder proxy. Returns response dict if handled, else None.

        Wave intercepts select message classes (memory recall, state queries,
        emotional resonance) до chat-commands → tool_picker → LLM. Если wave
        не уверена что responds well — graceful passthrough (None).

        См. `src/wave_engine/proxy.py` для dispatch logic + supported roles.
        """
        from .proxy import try_handle as _proxy_try_handle
        return _proxy_try_handle(self, message, lang)

    # ── Idle loop control ────────────────────────────────────────────

    def start_idle(self,
                    hrv_provider: Optional[callable] = None) -> dict:
        """Start background idle loop — continuous activation между messages.

        Args:
            hrv_provider: optional callable returning current RR intervals
                (list of floats in ms). None — substrate runs silent input.

        Returns: status dict.
        """
        from .idle_loop import WaveIdleLoop
        if self._idle_loop is None:
            self._idle_loop = WaveIdleLoop(self, hrv_provider=hrv_provider)
        else:
            # Update HRV provider if changed
            self._idle_loop._hrv = hrv_provider
        self._idle_loop.start()
        return self._idle_loop.get_status()

    def stop_idle(self) -> dict:
        """Stop background idle loop. No-op if not running."""
        if self._idle_loop is not None:
            self._idle_loop.stop()
            return self._idle_loop.get_status()
        return {"is_running": False}

    def get_idle_status(self) -> dict:
        """Idle loop diagnostics — для /wave/idle/status endpoint."""
        if self._idle_loop is None:
            return {"is_running": False, "ever_started": False}
        status = self._idle_loop.get_status()
        status["ever_started"] = True
        return status

    def reset_session(self) -> dict:
        """Drop в-memory session + delete saved state files. Wave starts fresh.

        Equivalent of demo `:forget` — useful для dev/testing or fresh start.
        Stops idle loop если running. Does NOT delete `data/wave_state/`
        backup — preserve history если требуется restore.

        Returns: dict с stats up к moment reset (memory_entries, events_total,
        ticks). Useful для logging «what was lost».
        """
        stats = {"memory_entries": 0, "events_total": 0, "tick": 0}
        if self._session is not None:
            stats = {
                "memory_entries": len(self._session.memory),
                "events_total":   len(self._session.events),
                "tick":           int(self._session.tick),
            }
        if self._idle_loop is not None and self._idle_loop.is_running:
            self._idle_loop.stop(timeout=2.0)
            self._idle_loop = None
        self._session = None
        self._emissions_since_save = 0
        self._last_consolidation_ts = None
        self._last_consolidation_summary = None
        logger.info("WaveBridge reset — pre-state: %s", stats)
        return stats

    def trigger_spontaneous(self) -> Optional[dict]:
        """Manually invoke `generator.spontaneous(memory)` для debug/test.

        Auto-spontaneous fires per-tick automatically через process_text /
        idle_tick — manual trigger useful для testing «check now» без
        waiting for next tick.

        Returns: emission dict если fired (kind/note/coherence) или None.
        """
        if self._session is None:
            return None
        try:
            event = self._session.generator.spontaneous(self._session.memory)
            if event is not None:
                self._session.events.append(event)
                self._session.last_emission = event
                logger.info("manual spontaneous: %s", event.note)
                return {
                    "tick":         int(event.tick),
                    "kind":         event.kind,
                    "note":         event.note,
                    "coherence":    float(event.coherence),
                }
            return None
        except Exception as e:
            logger.warning("manual spontaneous failed: %s", e)
            return None

    def simulate(self, text: str, ticks_after: int = 0) -> dict:
        """Wrap Session.simulate_text — predictive rollout exposed via bridge.

        Returns trajectory + final state без mutation. Used by wave thoughts
        playground (`POST /wave/rollout`).
        """
        if self._session is None:
            return {'error': 'session_not_initialized'}
        try:
            return self._session.simulate_text(text, ticks_after=ticks_after)
        except Exception as e:
            logger.warning("WaveBridge simulate failed: %s", e)
            return {'error': str(e)}

    def consolidate(self, n_replays: int = 5,
                     replay_ticks: int = 20) -> dict:
        """Trigger sleep-cycle consolidation на existing session.

        Wrapper над Session.consolidate с logging + auto-save + tracking.
        Биологически — REM replay / hippocampal pattern reactivation.

        Args:
            n_replays: top-K memory entries replayed (default 5)
            replay_ticks: ticks per replay sequence (default 20)

        Returns: summary dict (Session.consolidate output) или
                 {'replays': 0, 'reason': '...'} если session не initialized.
        """
        import time as _time
        if self._session is None:
            return {'replays': 0, 'reason': 'session_not_initialized'}
        try:
            summary = self._session.consolidate(
                n_replays=n_replays, replay_ticks=replay_ticks,
            )
            self._last_consolidation_ts = _time.time()
            self._last_consolidation_summary = summary
            # Persist after consolidation — patterns strengthened, save W
            self.save_state()
            logger.info(
                "WaveBridge consolidate: %d replays, tick %d→%d",
                summary.get('replays', 0),
                summary.get('tick_start', 0), summary.get('tick_end', 0),
            )
            return summary
        except Exception as e:
            logger.exception("WaveBridge consolidate failed: %s", e)
            return {'replays': 0, 'reason': f'error: {e}'}

    def save_state(self) -> None:
        """Persist current session state. Called auto (time-throttled) + on demand."""
        import time as _time
        if self._session is None:
            return
        try:
            self._session.save(self.state_path)
            self._emissions_since_save = 0
            self._last_save_ts = _time.time()
            logger.debug("WaveBridge state saved к %s", self.state_path)
        except Exception as e:
            logger.warning("WaveBridge save failed — %s", e)

    def get_recent_emissions(self, since_seconds: float = 60.0) -> list:
        """Recent EmissionEvent objects от session.events (filtered by age).

        Phase 3 D detector replacements consume recent emissions, не Signals
        (raw events дают access к coherence/distinctness/note без convert
        overhead). Если session не initialized — пустой list.

        Note: events не имеют wall-clock ts, только tick. Used as proxy:
        last N events ≈ last 60s assuming ~1 tick/sec sustained traffic.
        Для idle periods — overshoots, OK для replacement gating.
        """
        if self._session is None:
            return []
        # Approximate: 60s ≈ 60 ticks @ Polar 1Hz. Take last N events
        # where N is conservative 50 — should cover 60s worth of activity
        # без overflow в high-emission burst.
        return list(self._session.events[-50:])

    def get_recent_signals(self, since_tick: Optional[int] = None,
                           extra_metadata: Optional[dict] = None) -> list:
        """Convert recent wave emissions → Baddle Signal objects.

        For cognitive_loop integration: bridge can be queried per cycle,
        emissions become candidate Signals для Dispatcher вместе с
        existing detectors output.

        Args:
            since_tick: only emissions с tick > since_tick. None = all.
            extra_metadata: additional content fields для signal.

        Returns: list[Signal] (lazy import — empty list если signals
        module unavailable).
        """
        if self._session is None:
            return []
        events = self._session.events
        if since_tick is not None:
            events = [e for e in events if e.tick > since_tick]
        if not events:
            return []
        try:
            from .detector_facade import emissions_to_signals
            return emissions_to_signals(events, extra_metadata=extra_metadata)
        except Exception as e:
            logger.warning("WaveBridge get_recent_signals failed: %s", e)
            return []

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
            'last_consolidation_ts': self._last_consolidation_ts,
            'last_consolidation_summary': self._last_consolidation_summary,
        }
