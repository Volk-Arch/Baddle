"""Гиппокамп: место ⊗ вещь одним эпизодом в `phase_memory`; «когда» читается адресом волн времени.

Держит форму эпизода (`_episode_shape`), по которой читающая сторона находит эпизоды без полного скана; форма
едет в связке с картой мест (`PlaceFloor._scene_map_to_dict`).
"""
from __future__ import annotations


class Episodes:
    """Сведение двух ветвей зрения: «где я» ⊗ «что здесь стои́т» — одним снимком в `phase_memory`."""

    def __init__(self, rt):
        self.rt = rt
        self._episode_shape = None

    def drain_incidents(self) -> None:
        """Эпизоды удара — в ядро его же потоком: тонкий путь руля кладёт рассказ в очередь (`Wheel._incidents`),
        здесь её читает поток ядра. У ядра один писатель: чтение с тонкого потока рвёт `accrete_window`."""
        inc = self.rt.wheel._incidents
        while inc:
            from process.chat import read_into_field
            read_into_field(self.rt, inc.popleft(), source="drive_incident", charge=1.0)

    def _lay_episodes(self, place: "dict | None", fixations: list, event: bool = False,
                      memorable: bool = True) -> None:
        """Bind «where I am» to «what stands there»: each fixation lays concat(place, object) into `phase_memory`.

        The merge bar then demands both halves agree, and merge-on-add strengthens a landmark over repeats; repetition
        folds, so the store grows with distinct place⊗object pairs, not with time. The object half is projected without
        the dentate: a merge is a graded comparison, sparsification belongs to recognition (`docs/eye.md` §13)."""
        import numpy as _np
        if not place:
            return
        place_floor = self.rt.place
        view = place.get("view")
        if view is None and event and place_floor._place_prev is not None:
            # the event ended a place (the transition frame has no place of its own): bind the place just lived
            view = f"p{place_floor._place_prev}"
        if not memorable:
            return                           # «смотришь ≠ запоминаешь»: a place-anchor is laid only on a memorable frame
        ph_place = place_floor._place_phases(view)  # портрет и проекция — только когда есть что класть
        if ph_place is None:
            return
        felt = self.rt._felt_context()       # the «состояние» third — the moment it was lived in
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
        """The place the substrate stood at a given moment — «я был там, когда случилось X».

        «Когда» is phase proximity of the timewave address (`TimeWaves.phases_at` is a pure function of the
        moment), like every other recall here, not a join on `ts`. Past about half the shortest period the address
        aliases into «в такое же время» — intended. Returns {} with fewer than two episodes, or when the moment
        falls outside the stretch they cover."""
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
        # «which place» is phase; «was the map running then» is judged on the plain ts stretch — the address
        # aliases, and a moment from another day would walk off with a place it never saw
        lo, hi = float(stamps[0]), float(stamps[-1])
        margin = (float(_np.median(_np.diff(stamps))) if len(stamps) > 2 else (hi - lo)) * 4.0
        if not (lo - margin <= float(ts) <= hi + margin):
            return {}
        q = TimeWaves.phases_at(float(ts))
        periods = _np.array(list(TimeWaves.PERIODS_SEC.values()), dtype=float)
        at = (2 * _np.pi * stamps[:, None] / periods) % (2 * _np.pi)       # фазы волн времени всех эпизодов разом
        k = int(_np.argmax(_np.cos(q - at).mean(axis=1)))
        return {"view": eps[k][1], "ts": stamps[k]}
