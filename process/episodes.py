"""ГИППОКАМП — МЕСТО ⊗ ВЕЩЬ ОДНИМ ЭПИЗОДОМ, И «КОГДА» ЧИТАЕТСЯ ТЕМ ЖЕ АДРЕСОМ.

⊙ Перенесено из `api/runtime_sensors` как есть. Орган держит одно — ФОРМУ эпизода (`_episode_shape`),
которой читающая сторона находит эпизоды без полного скана; она едет в связке вместе с картой мест
(`PlaceFloor._scene_map_to_dict`), потому что половины эпизода нет без места. Сюда же сливается
очередь эпизодов удара: пишет её тонкий путь руля, читает — поток ядра, у которого один писатель.
"""
from __future__ import annotations


class Episodes:
    """Сведение двух ветвей зрения: «где я» ⊗ «что здесь стои́т» — одним снимком в `phase_memory`."""

    def __init__(self, rt):
        self.rt = rt
        self._episode_shape = None

    def drain_incidents(self) -> None:
        """ЭПИЗОДЫ УДАРА — В ЯДРО ЕГО ЖЕ ПОТОКОМ (09-15): тонкий путь руля кладёт рассказ в очередь
        (`Wheel._incidents`), медленный путь читает его сюда — у ядра один писатель, и чтение с
        тонкого потока рвало `accrete_window` узнавания («dictionary changed size»)."""
        inc = self.rt.wheel._incidents
        while inc:
            from process.chat import read_into_field
            read_into_field(self.rt, inc.popleft(), source="drive_incident", charge=1.0)

    def _lay_episodes(self, place: "dict | None", fixations: list, event: bool = False,
                      memorable: bool = True) -> None:
        """BIND «where I am» to «what stands there» — the stage the two visual branches never had.

        Both branches already run on every frame and their answers never met: the place did not know
        what stood in it, the object did not know where it is usually seen. A landmark is neither —
        «за поворотом дом» is an OBJECT AT A DECISION POINT, so it lives on the join. Three attempts
        to build it inside one branch or the other failed while being technically correct, because
        «what» and «where» converge in neither: in humans they meet in the HIPPOCAMPUS, and the
        result of the convergence is an EPISODE.

        So nothing is built here. `phase_memory` is that organ and it already does the whole job:
        concat(place, object) makes its own merge bar demand BOTH halves agree (the place half alone
        tops out at half the mean), and merge-on-add IS «крепнет повторами» — the same pair met again
        blends and takes weight, which is exactly how a landmark selects itself over repeats.

        ⊙ The object half is projected WITHOUT the dentate. Sparsification buys orthogonality for
        the settle at the cost of gradation (`docs/eye.md` §13 — three decorrelators), and a merge is a graded
        comparison — the separator belongs on recognition, not here.

        ⊙ This write is self-limiting where the ungated «seen» write is not: repetition FOLDS, so
        the store grows with the number of distinct place⊗object pairs rather than with time.

        Measured (episode_bind_probe, 4-lap CARLA route, leave-one-lap-out): asked on a lap it never
        saw, a place's strongest surviving episode recalls what stands there at 0.99 ± 0.19σ over 20
        lap×seed runs, beating a shuffled binding in 4/4 folds; and it reaches FORWARD — the view the
        succession predicts carries what the eye actually attends on arrival, 1.26 ± 0.45σ over 692
        arrivals. Corner coverage 12% → 36%, where the place-only portrait frayed worst."""
        import numpy as _np
        if not place:
            return
        place_floor = self.rt.place
        view = place.get("view")
        if view is None and event and place_floor._place_prev is not None:
            # the event ENDED a place (the boundary is edge-triggered since 09-09; the transition frame
            # has no place of its own): the episode binds the place just lived to what stood in it
            view = f"p{place_floor._place_prev}"
        if not memorable:
            return                           # «смотришь ≠ запоминаешь» — a place-anchor is laid ONLY on a memorable frame
        ph_place = place_floor._place_phases(view)  # 42: портрет и проекция — только когда есть что класть
        if ph_place is None:
            return
        felt = self.rt._felt_context()       # the «состояние» third — the moment it was lived in
        # ⊗ 09-14: «погода вещей» (медленное круговое EMA всех осмотренных) снята — её читал только адрес места по
        #   углу (`_place_address`), мёртвый с 08-31 вместе с текстом эпизода (`concept`): слово вещи в эпизод не
        #   писал никто с сноса `vision_concepts`.
        for f in fixations:
            env = (f.get("features") or {}).get("envelope")
            if env is None:
                continue
            ph_obj = _np.asarray(place_floor._place_proj().project(env), dtype=float)
            ctx = {"source": "episode", "view": view, **felt}
            ep = _np.concatenate([ph_place, ph_obj])
            self._episode_shape = ep.shape      # so the read side can find episodes without a full scan
            self.rt.substrate.phase_memory.add(
                ep, ts=float(self.rt.loop.ts), context=ctx, merge=True)

    def where_was_i(self, ts: float) -> dict:
        """«Я был там, когда случилось X» — the place the substrate stood at a given MOMENT.

        The naive form of this is a join on `ts`, and it is wrong for a reason worth keeping:
        the substrate does not know time as a number, it RUNS it. `TimeWaves.phases_at()` is a
        pure function of the moment — «time itself is the address», nothing has to be stored —
        so «когда» is answered by phase proximity in the organ that owns it, exactly like every
        other recall here. (Igor 2026-07-23: «join по TS там разве не кодируется волнами
        времени?» — it is.)

        ⊙ And it costs nothing to stay in the organ. Measured (`place_when_probe`): over a
        157-second drive the timewave address lands on the right moment 100%, matching the raw-ts
        ceiling exactly, against 0% for a random episode. The circadian and infradian channels are
        FLAT at this scale (0.011 and 0.002 rad swept over the whole drive — the window principle),
        but the phase is computed, not perceived, so the ultradian sliver is a perfect index: a
        monotone function of the moment is an exact ordering however small the arc.
        ⊙⊙ Past roughly half the shortest period the address ALIASES — a moment at the same hour
        on another day matches. That is not a defect either: «когда» becoming «в такое же время»
        once the exact moment is out of reach is what remembering time is like.

        ⊗ The felt state signature is NOT the carrier, though it is the intuitive candidate
        («когда мне было так — всплывает»): same probe, 17% against the timewaves' 100%. It
        agrees with what closed the felt third — state follows the DRIVING, not the moment.

        Returns {} when the map cannot answer honestly: no episodes, or the moment falls outside
        the stretch they cover (asking about a time the substrate was not looking is not a
        question the map may guess at)."""
        import numpy as _np
        from core.timewaves import TimeWaves
        shape = self._episode_shape
        if shape is None:
            return {}
        eps = [(float(s.ts), (s.context or {}).get("view"))
               for s in self.rt.substrate.phase_memory._shape_group(shape)
               if (s.context or {}).get("source") == "episode" and (s.context or {}).get("view")]
        if len(eps) < 2:
            return {}
        eps.sort()
        stamps = _np.array([t for t, _ in eps])
        # ⊙⊙ TWO QUESTIONS, AND ONLY ONE OF THEM IS PHASE. «Which place» is phase — that is the
        # organ's own address. «Was the map even running then» must NOT be, precisely BECAUSE
        # the address aliases: a moment from another day carries almost the same phase and would
        # otherwise walk off with a place it never saw. So coverage is judged on the plain stretch
        # the episodes span, and the aliasing stays safe instead of becoming a lie.
        lo, hi = float(stamps[0]), float(stamps[-1])
        margin = (float(_np.median(_np.diff(stamps))) if len(stamps) > 2 else (hi - lo)) * 4.0
        if not (lo - margin <= float(ts) <= hi + margin):
            return {}
        q = TimeWaves.phases_at(float(ts))
        periods = _np.array(list(TimeWaves.PERIODS_SEC.values()), dtype=float)
        at = (2 * _np.pi * stamps[:, None] / periods) % (2 * _np.pi)       # фазы волн времени всех эпизодов разом
        k = int(_np.argmax(_np.cos(q - at).mean(axis=1)))
        return {"view": eps[k][1], "ts": stamps[k]}
