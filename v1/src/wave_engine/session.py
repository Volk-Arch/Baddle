"""session.py — orchestration of resonator + adapters + memory + generator.

Session — public API surface для wave_engine. Объединяет компоненты
в integrated pipeline: text input → phases → resonator → memory + emissions.
Без UI concerns — clean library API. Interactive REPL живёт в tools/wave_demo.py.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import time as _time
from pathlib import Path
from typing import Optional

import numpy as np

from .config import Configuration
from .resonator import RelationalResonator, TimeWaves
from .adapters import StreamingPhaseAdapter
from .memory import PhaseMemory
from .generator import WaveGenerator, EmissionEvent

logger = logging.getLogger(__name__)


class Session:
    """Integrated wave engine session.

    Composes:
        - StreamingPhaseAdapter (text → phases)
        - TimeWaves (biological rhythms)
        - RelationalResonator (substrate)
        - PhaseMemory (snapshots + recall)
        - WaveGenerator (emission events)
        - Loop closure feedback (echo channels)

    External API:
        process_text(text)  — push text, run ticks
        save(path) / load(path) — persistence

    События emit во время process_text — captured в self.events. UI layer
    в tools/wave_demo.py renders inline.
    """

    def __init__(self, config: Optional[Configuration] = None):
        self.config = config or Configuration()
        c = self.config

        self.adapter = StreamingPhaseAdapter(
            words_per_tick=c.words_per_tick,
            n_channels=c.n_input_channels,
            seed=c.seed,
        )
        self.resonator = RelationalResonator(
            n_units=c.n_units,
            n_channels=c.n_channels,
            seed=c.seed,
            excitatory_ratio=c.excitatory_ratio,
        )
        self.time_waves = TimeWaves(sync_to_now=c.sync_time_to_now)
        self.memory = PhaseMemory(max_entries=c.max_memory_entries)
        self.generator = WaveGenerator(
            self.resonator,
            history_window=c.history_window,
            cooldown_ticks=c.cooldown_ticks,
        )

        self.coherence_history: list[float] = []
        self.distinctness_history: list[float] = []
        self.events: list[EmissionEvent] = []
        self.last_emission: Optional[EmissionEvent] = None
        self.tick = 0

        logger.debug(
            "Session init: n_units=%d, n_channels=%d, E/I=%.2f, seed=%d",
            c.n_units, c.n_channels, c.excitatory_ratio, c.seed,
        )

    def reset(self) -> None:
        """Re-initialize всех компонентов (preserve config)."""
        self.__init__(self.config)

    # ── Time wave reconstruction (chronological recall) ─────────────────

    @staticmethod
    def _time_phases_at(target_ts: float) -> np.ndarray:
        """Compute TimeWaves phases для arbitrary wall-clock timestamp.

        Mirrors `TimeWaves.phases()` logic: project target_ts на week-relative
        offset (Monday 0:00 = 0) и derive 3 phases (circadian/ultradian/
        infradian). Stateless — не mutates session.time_waves.
        """
        from .resonator import TimeWaves
        target_dt = _dt.datetime.fromtimestamp(target_ts)
        secs_today = (target_dt.hour * 3600 + target_dt.minute * 60
                       + target_dt.second)
        secs_week = target_dt.weekday() * 86400 + secs_today
        return np.array([
            (2 * np.pi * secs_week / period) % (2 * np.pi)
            for period in TimeWaves.PERIODS_SEC.values()
        ])

    def reconstruct_phases_for_time(self, target_ts: float,
                                      run_ticks: int = 30) -> np.ndarray:
        """Reconstruct resonator's settled phases for given past timestamp.

        Mechanism (`[35]` ontology «резонатор настраивается, не хранит»):
            1. Compute target time_waves для target_ts (3 phases — circadian/
               ultradian/infradian)
            2. Snapshot current resonator state (phases + W matrices + STDP buffer)
            3. Drive resonator с ONLY time-channels active (input + feedback zero)
               for run_ticks — settles в time-conditioned attractor
            4. Capture settled phases
            5. Restore original state (no mutation)

        Result — phase pattern что resonator имел бы при только time inputs
        в тот момент. Used as probe для PhaseMemory.recall — surfaces entries
        что resonated с этим time-attractor (chronological recall).

        Args:
            target_ts: target wall-clock timestamp (epoch seconds)
            run_ticks: drive duration. 30 ticks ~ enough для settle при
                normal resonator dynamics. Above ~50 — diminishing returns
                (homeostatic scaling bounds growth).

        Returns: settled phases (n_units,) — probe для recall.
        """
        c = self.config
        n_inp = c.n_input_channels
        n_time = c.n_time_channels
        n_fb = c.n_feedback_channels

        # 1. Compute target time phases
        target_time = self._time_phases_at(target_ts)
        if target_time.shape != (n_time,):
            raise ValueError(
                f"target_time shape mismatch: expected ({n_time},), "
                f"got {target_time.shape}"
            )

        # 2. Snapshot resonator state (mirrors consolidate's preserve pattern,
        # plus W matrices because drive с time-only causes Hebbian update).
        saved_phases = self.resonator.phases.copy()
        saved_prev_phases = self.resonator.prev_phases.copy()
        saved_prev_ch = self.resonator.prev_channel_phases.copy()
        saved_W_in = self.resonator.W_in.copy()
        saved_W_int = self.resonator.W_internal.copy()
        saved_first = self.resonator._first_step

        try:
            # 3. Build silent input + target time + zero feedback
            silent_input = np.zeros(n_inp)
            zero_feedback = np.zeros(n_fb)
            drive = np.concatenate([silent_input, target_time, zero_feedback])
            # Reset prev для clean STDP — иначе past tick correlates с current
            # waking state, не с time-attractor reconstruction
            self.resonator.prev_phases = self.resonator.phases.copy()
            self.resonator.prev_channel_phases = drive.copy()
            for _ in range(run_ticks):
                self.resonator.step(drive)
            # 4. Capture settled phases
            settled = self.resonator.phases.copy()
        finally:
            # 5. Restore — no side effects на main session state
            self.resonator.phases = saved_phases
            self.resonator.prev_phases = saved_prev_phases
            self.resonator.prev_channel_phases = saved_prev_ch
            self.resonator.W_in = saved_W_in
            self.resonator.W_internal = saved_W_int
            self.resonator._first_step = saved_first

        return settled

    # ── Idle tick (continuous activation between user messages) ────────

    def idle_tick(self,
                   sensor_input_phases: Optional[np.ndarray] = None,
                   ) -> Optional[EmissionEvent]:
        """Single resonator tick без adapter streaming.

        Used by `WaveIdleLoop` для continuous activation между user
        messages. Drives resonator c silent text channels (или sensor
        phases если provided), TimeWaves advance, feedback echo. Generator
        observes — focus/dissonance fire automatically; spontaneous fires
        per `auto_spontaneous` config.

        Companion paradigm: substrate continues живёт без user prompt.
        Hebbian/STDP accumulate с ambient sensor signals + biological
        rhythms.

        Args:
            sensor_input_phases: optional (n_input_channels,) array. Если
                provided — drives input channels через encode'd sensor
                phases (e.g. HRV adapter output padded к full input).
                None — silent (zero) input.

        Returns: emission event если any fired этим tick, иначе None.
                 (Returns most recent: spontaneous overrides observe если
                 оба fire same tick.)
        """
        c = self.config
        # Resync TimeWaves к wall-clock — handles long idle gaps where
        # tick advance lagged behind real time.
        self.time_waves.resync_to_wall_clock()

        if sensor_input_phases is None:
            input_phases = np.zeros(c.n_input_channels)
        else:
            arr = np.asarray(sensor_input_phases, dtype=np.float64)
            if arr.shape != (c.n_input_channels,):
                # Pad / truncate к expected size
                input_phases = np.zeros(c.n_input_channels)
                copy_len = min(arr.shape[0], c.n_input_channels)
                input_phases[:copy_len] = arr[:copy_len]
            else:
                input_phases = arr

        self.time_waves.step(c.tick_seconds)
        time_phases = self.time_waves.phases()
        feedback_phases = self._feedback_phases()
        ch = np.concatenate([input_phases, time_phases, feedback_phases])

        self.resonator.step(ch)
        self.tick += 1

        coh = self.resonator.coherence()
        dist = self.resonator.distinctness()
        self.coherence_history.append(coh)
        self.distinctness_history.append(dist)

        emitted: Optional[EmissionEvent] = None
        event = self.generator.observe()
        if event is not None:
            self.events.append(event)
            self.last_emission = event
            emitted = event
            logger.info("idle emission [%s] tick=%d: %s",
                         event.kind, event.tick, event.note)

        if c.auto_spontaneous:
            spont = self.generator.spontaneous(self.memory)
            if spont is not None:
                self.events.append(spont)
                self.last_emission = spont
                emitted = spont
                logger.info("idle spontaneous [%s] tick=%d: %s",
                             spont.kind, spont.tick, spont.note)

        return emitted

    # ── Predictive rollout ──────────────────────────────────────────────

    def simulate_text(self, text: str,
                       ticks_after: int = 0) -> dict:
        """Snapshot/run/restore — predictive what-if simulation для текста.

        Mirrors `[10]` ontology «бытие = вечный акт выбора, можно пробовать
        ветви». Wraps process_text в snapshot/restore — runs simulation
        forward с гипотетическим input, captures coherence trajectory,
        восстанавливает все state без mutation.

        Use case — wave thoughts playground: «what if я скажу X?» — user
        sees как state would shift через простой trajectory plot. Не
        commit'ит anything, exploration tool.

        Args:
            text: hypothetical input текст
            ticks_after: дополнительные ticks с silent input после text drained
                (~simulate post-input «settling»)

        Returns: dict с trajectory + final state.
        """
        import copy as _copy

        # Snapshot полное session state
        saved = {
            'phases':        self.resonator.phases.copy(),
            'prev_phases':   self.resonator.prev_phases.copy(),
            'prev_ch':       self.resonator.prev_channel_phases.copy(),
            'W_in':          self.resonator.W_in.copy(),
            'W_int':         self.resonator.W_internal.copy(),
            'first':         self.resonator._first_step,
            'tick':          self.tick,
            'tw_t':          self.time_waves.t_seconds,
            'gen_state':     self.generator.save_state(),
            'last_emission': self.last_emission,
            'coh_hist':      list(self.coherence_history),
            'dist_hist':     list(self.distinctness_history),
            'memory_count':  len(self.memory.entries),
            'adapter':       _copy.deepcopy(self.adapter),
            'events_count':  len(self.events),
        }

        start_tick = self.tick
        try:
            sim_events = self.process_text(text)
            # Capture trajectory — slice coherence_history от start point
            traj_coh = list(self.coherence_history[len(saved['coh_hist']):])
            traj_dist = list(self.distinctness_history[len(saved['dist_hist']):])

            # Optional silent ticks после text drained — settling phase
            for _ in range(max(0, ticks_after)):
                silent = np.zeros(self.config.n_input_channels)
                self.time_waves.step(self.config.tick_seconds)
                time_phases = self.time_waves.phases()
                feedback_phases = self._feedback_phases()
                ch = np.concatenate([silent, time_phases, feedback_phases])
                self.resonator.step(ch)
                self.tick += 1
                traj_coh.append(self.resonator.coherence())
                traj_dist.append(self.resonator.distinctness())

            return {
                'trajectory_R':       [float(x) for x in traj_coh],
                'trajectory_D':       [float(x) for x in traj_dist],
                'n_ticks':            len(traj_coh),
                'events_emitted':     len(sim_events) if sim_events else 0,
                'event_kinds':        [e.kind for e in sim_events] if sim_events else [],
                'start_tick':         start_tick,
                'final_R':            float(self.resonator.coherence()),
                'final_D':            float(self.resonator.distinctness()),
                'starting_R':         float(saved['coh_hist'][-1]) if saved['coh_hist'] else 0.0,
                'starting_D':         float(saved['dist_hist'][-1]) if saved['dist_hist'] else 0.0,
            }
        finally:
            # Restore все session state — no mutation
            self.resonator.phases = saved['phases']
            self.resonator.prev_phases = saved['prev_phases']
            self.resonator.prev_channel_phases = saved['prev_ch']
            self.resonator.W_in = saved['W_in']
            self.resonator.W_internal = saved['W_int']
            self.resonator._first_step = saved['first']
            self.tick = saved['tick']
            self.time_waves.t_seconds = saved['tw_t']
            self.generator.load_state(saved['gen_state'])
            self.last_emission = saved['last_emission']
            self.coherence_history = saved['coh_hist']
            self.distinctness_history = saved['dist_hist']
            # Trim memory back к pre-simulation count
            self.memory.entries = self.memory.entries[:saved['memory_count']]
            # Adapter — restore deep copy
            self.adapter = saved['adapter']
            # Events trim
            self.events = self.events[:saved['events_count']]

    # ── Sleep cycle / consolidation ──────────────────────────────────────

    def consolidate(self, n_replays: int = 5,
                     replay_ticks: int = 20) -> dict:
        """Offline replay top-K memory entries для Hebbian strengthening.

        Биологически — REM sleep replay / hippocampal pattern reactivation.
        Без external input — система autonomously усиливает stored patterns
        через свою же plasticity machinery (STDP cross-time + homeostatic
        scaling per row).

        Mechanism:
            1. Pick top-K memory entries by similarity к current resonator state
               (entries that resonated с recent activity get prioritized)
            2. For each: directly set resonator phases к stored snapshot,
               then run K ticks с silent channel input (zero phases)
            3. Internal dynamics + STDP strengthen connections that supported
               the stored pattern + temporal transitions from it
            4. Homeostatic scaling после каждого step bounds growth — patterns
               sharpen без runaway

        Args:
            n_replays: number of memory entries to replay (top-K by current similarity)
            replay_ticks: ticks per replay sequence (биологически — short bursts,
                          longer = more aggressive consolidation)

        Returns: summary dict с replays count + tick advance + final stats
        """
        if len(self.memory) < n_replays:
            return {
                'replays': 0,
                'reason': f'memory_too_small ({len(self.memory)} < {n_replays})',
                'tick': self.tick,
            }

        start_tick = self.tick
        # Pick entries by similarity к current state — recent attractors
        current = self.resonator.phases.copy()
        top = self.memory.recall(current, top_k=n_replays)

        # Silent channels — let internal dynamics + Hebbian dominate
        silent = np.zeros(self.config.n_channels)

        replayed = []
        for sim, entry in top:
            # Reactivate stored pattern: set both current и prev phases
            # (clean slate для STDP cross-time correlation)
            self.resonator.phases = entry.phases_snapshot.copy()
            self.resonator.prev_phases = entry.phases_snapshot.copy()
            self.resonator.prev_channel_phases = silent.copy()
            # Brief evolution с silent channels — internal W_internal dynamics
            # учат correlations между co-active oscillators в этом pattern
            for _ in range(replay_ticks):
                self.resonator.step(silent)
                self.tick += 1
            replayed.append({
                'word': entry.word,
                'kind': entry.kind,
                'similarity': float(sim),
                'source_tick': int(entry.tick),
            })

        # Tag consolidation event в memory чтобы оно было visible в timeline.
        # time_phases captured так же как в process_text (Role 4 anchor).
        # created_at wall-clock — для chronological recall (Role 5 «вчера»).
        self.memory.add(
            word=f'consolidate_{n_replays}x{replay_ticks}',
            phases=self.resonator.phases,
            coherence=self.resonator.coherence(),
            distinctness=self.resonator.distinctness(),
            tick=self.tick,
            kind='consolidation',
            metadata={
                'n_replays': n_replays,
                'replay_ticks': replay_ticks,
                'time_phases': self.time_waves.phases().tolist(),
                'created_at': _time.time(),
                'replayed': replayed,
            },
        )

        logger.info(
            "consolidate: %d replays × %d ticks (tick %d → %d), "
            "final R=%.3f D=%.3f",
            n_replays, replay_ticks, start_tick, self.tick,
            self.resonator.coherence(), self.resonator.distinctness(),
        )

        return {
            'replays': len(replayed),
            'replay_ticks': replay_ticks,
            'tick_start': start_tick,
            'tick_end': self.tick,
            'replayed': replayed,
            'final_coherence': float(self.resonator.coherence()),
            'final_distinctness': float(self.resonator.distinctness()),
        }

    def _feedback_phases(self) -> np.ndarray:
        """Echo phases от last emission — loop closure feedback channel."""
        if self.last_emission is None:
            return np.zeros(self.config.n_feedback_channels)
        age = self.tick - self.last_emission.tick
        if age > self.config.feedback_duration_ticks:
            return np.zeros(self.config.n_feedback_channels)
        return self.last_emission.phases[:self.config.n_feedback_channels].copy()

    def process_text(self, text: str) -> list[EmissionEvent]:
        """Push text + run ticks until adapter drained.

        Returns: list of emission events triggered during processing.
        """
        # Resync TimeWaves к wall-clock — handles drift между process_text
        # calls (idle periods где tick не advanced). Internal step() advances
        # by tick_seconds within call (continuous drive), но boundary
        # resync prevents accumulated drift.
        self.time_waves.resync_to_wall_clock()
        self.adapter.push_text(text)
        events_this_call: list[EmissionEvent] = []

        while self.adapter.has_pending():
            input_phases = self.adapter.encode()
            self.time_waves.step(self.config.tick_seconds)
            time_phases = self.time_waves.phases()
            feedback_phases = self._feedback_phases()
            ch_phases = np.concatenate([input_phases, time_phases, feedback_phases])

            self.resonator.step(ch_phases)
            self.tick += 1

            coh = self.resonator.coherence()
            dist = self.resonator.distinctness()
            self.coherence_history.append(coh)
            self.distinctness_history.append(dist)

            if self.adapter.at_peak() and self.adapter.current_word:
                # Time anchor — circadian/ultradian/infradian phase snapshot
                # для time-conditioned recall (Role 4 «обычно в это время»).
                # `created_at` wall-clock — для chronological recall Role 5
                # («вчера / N дней назад»): wave reconstruction даёт time-
                # attractor, wall-clock filter discriminates конкретный day.
                self.memory.add(
                    word=self.adapter.current_word,
                    phases=self.resonator.phases,
                    coherence=coh,
                    distinctness=dist,
                    tick=self.tick,
                    metadata={
                        'time_phases': time_phases.tolist(),
                        'created_at': _time.time(),
                    },
                )

            event = self.generator.observe()
            if event is not None:
                self.events.append(event)
                self.last_emission = event
                events_this_call.append(event)
                logger.info(
                    "emission [%s] tick=%d: %s",
                    event.kind, event.tick, event.note,
                )

            # Auto-spontaneous — closes documented 3-kind generator design.
            # Production раньше fired только focus/dissonance via observe().
            # Recall (`spontaneous`) was manual-only через REPL.
            #
            # Per-tick invocation; throttling через generator's state-change
            # gate (sim > 0.85 to last check → skip). Wave-native rhythm —
            # «когда настройка изменилась — проверь резонанс с прошлым»,
            # не word-boundary tick counter. `auto_spontaneous=False` opts out.
            if self.config.auto_spontaneous:
                spont = self.generator.spontaneous(self.memory)
                if spont is not None:
                    self.events.append(spont)
                    self.last_emission = spont
                    events_this_call.append(spont)
                    logger.info(
                        "emission [%s] tick=%d: %s",
                        spont.kind, spont.tick, spont.note,
                    )

        return events_this_call

    # ── Persistence ──────────────────────────────────────────────────────

    def save(self, path: Path | str) -> None:
        """Save full session state в directory."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        logger.info(
            "save → %s (memory=%d, events=%d, tick=%d)",
            path, len(self.memory), len(self.events), self.tick,
        )

        self.config.save(path / 'config.json')

        r_state = self.resonator.save_state()
        m_state = self.memory.save_state()
        arrays = {f'r_{k}': v for k, v in r_state.items()
                  if isinstance(v, np.ndarray)}
        arrays['m_phases_snapshots'] = m_state['phases_snapshots']
        # Compressed save (zlib) — ~50-70% reduction для float arrays.
        # Cuts disk I/O / SSD wear при frequent saves (memory cap 50K
        # entries → 25MB raw → ~10-12MB compressed). CPU cost negligible.
        np.savez_compressed(path / 'arrays.npz', **arrays)

        meta = {
            'time_waves': self.time_waves.save_state(),
            'memory_meta': m_state['meta'],
            'generator': self.generator.save_state(),
            'tick': int(self.tick),
            'resonator_first_step': bool(r_state['first_step']),
            'last_emission': (
                {
                    'tick': self.last_emission.tick,
                    'kind': self.last_emission.kind,
                    'phases': self.last_emission.phases.tolist(),
                    'coherence': float(self.last_emission.coherence),
                    'distinctness': float(self.last_emission.distinctness),
                    'note': self.last_emission.note,
                } if self.last_emission else None
            ),
            'coherence_history': list(self.coherence_history),
            'distinctness_history': list(self.distinctness_history),
            'events': [
                {
                    'tick': e.tick, 'kind': e.kind,
                    'phases': e.phases.tolist(),
                    'coherence': float(e.coherence),
                    'distinctness': float(e.distinctness),
                    'note': e.note,
                } for e in self.events
            ],
        }
        with open(path / 'metadata.json', 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    def load(self, path: Path | str) -> None:
        """Restore session state from directory saved via .save()."""
        path = Path(path)
        if not path.is_dir():
            raise FileNotFoundError(f"State directory not found: {path}")

        config = Configuration.load(path / 'config.json')
        if (config.n_units != self.config.n_units
                or config.n_channels != self.config.n_channels):
            logger.warning(
                "config mismatch on load: saved n_units=%d n_channels=%d "
                "vs current n_units=%d n_channels=%d",
                config.n_units, config.n_channels,
                self.config.n_units, self.config.n_channels,
            )
            raise ValueError(
                f"Config mismatch: saved n_units={config.n_units}, "
                f"n_channels={config.n_channels}; current "
                f"n_units={self.config.n_units}, n_channels={self.config.n_channels}"
            )

        arrays = np.load(path / 'arrays.npz', allow_pickle=False)
        with open(path / 'metadata.json', 'r', encoding='utf-8') as f:
            meta = json.load(f)

        r_state = {k[2:]: arrays[k] for k in arrays.files if k.startswith('r_')}
        r_state['first_step'] = meta['resonator_first_step']
        self.resonator.load_state(r_state)

        self.time_waves.load_state(meta['time_waves'])

        self.memory.load_state({
            'phases_snapshots': arrays['m_phases_snapshots'],
            'meta': meta['memory_meta'],
        })

        self.generator.load_state(meta['generator'])

        self.tick = int(meta['tick'])
        self.coherence_history = list(meta['coherence_history'])
        self.distinctness_history = list(meta['distinctness_history'])
        last_em = meta.get('last_emission')
        if last_em:
            self.last_emission = EmissionEvent(
                tick=last_em['tick'], kind=last_em['kind'],
                phases=np.array(last_em['phases']),
                coherence=last_em['coherence'],
                distinctness=last_em['distinctness'],
                note=last_em['note'],
            )
        else:
            self.last_emission = None
        self.events = [
            EmissionEvent(
                tick=e['tick'], kind=e['kind'],
                phases=np.array(e['phases']),
                coherence=e['coherence'], distinctness=e['distinctness'],
                note=e['note'],
            ) for e in meta.get('events', [])
        ]
        self.adapter.reset()
        logger.info(
            "load ← %s (memory=%d, events=%d, tick=%d)",
            path, len(self.memory), len(self.events), self.tick,
        )
