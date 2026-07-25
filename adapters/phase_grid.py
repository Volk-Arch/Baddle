"""GridCells + SpatialMap — position as PHASE (the brain's grid/place code).

Space in a wave system isn't XYZ — position is the phases of several oscillators with different
wave vectors (grid cells, Moser; oscillatory interference). Direction and distance read back from
PHASE DIFFERENCES: «кухня справа от двери» without coordinates (spatial_probe [2b]). This is the
METRIC layer; concepts/route live in belief_core (place-attractors + followed_by), mental rotation
in vision (§9 ring). One adapter, like phase_visual for sight — and it is fed BY vision: saccade
fixation positions become the scene's spatial map (probed on real video: «клубок справа от кошки»).

Position is never stored as numbers — it lives in the phase field, read out as «right/left/closer»
when asked. Movement between frames shifts every phase (path integration), egocentric.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2 * np.pi


class GridCells:
    """Position → phases of `n_cells` wave vectors; direction/distance decoded from phase diffs."""

    def __init__(self, n_cells: int = 8, seed: int = 7):
        rng = np.random.default_rng(seed)
        # small wave vectors → no phase wrap over a normalised 0..1 field, so the decode is unambiguous.
        # 3 axes: x, y, and DEPTH (z) from stereo — position in the field is now volumetric.
        self.K = rng.uniform(-0.6, 0.6, (int(n_cells), 3))

    def encode(self, pos) -> np.ndarray:
        """(n_cells,) grid phases for a NORMALISED position (x, y[, depth]) ∈ [0,1]³. A 2-vector (no
        stereo) is read as depth 0 — the map stays flat, the mono path is unchanged."""
        p = np.asarray(pos, dtype=float)
        if p.size == 2:
            p = np.array([p[0], p[1], 0.0])
        return (self.K @ p) % TWO_PI

    def decode_vec(self, ph_a, ph_b) -> np.ndarray:
        """Recover the displacement (dx, dy) from a→b out of their phase difference (invert K)."""
        dphi = (np.asarray(ph_b, float) - np.asarray(ph_a, float) + np.pi) % TWO_PI - np.pi
        v, *_ = np.linalg.lstsq(self.K, dphi, rcond=None)
        return v


class SpatialMap:
    """The scene/world map — concept → its grid phase (position in the field). Vision's saccades
    place objects here; «X справа от Y» is a phase-difference decode. Route/navigation stays in
    belief_core followed_by — this is the metric beside it. Image y grows DOWNWARD (so +dy = ниже)."""

    def __init__(self, grid: "GridCells | None" = None):
        self.grid = grid or GridCells()
        self._places: dict[str, np.ndarray] = {}    # concept → grid phase (position, never a number)

    def place(self, concept: str, pos, frame_shape, depth: "float | None" = None) -> None:
        """Put a recognised object at its image position — normalised by the frame, plus its stereo
        DEPTH as the z axis (∈[0,1], larger = nearer) — then encoded to phases. Re-placing updates
        (the object moved / a fresher fixation). depth None (mono) → z 0, a flat map."""
        c = str(concept or "").strip()
        if not c:
            return
        h, w = frame_shape[0], frame_shape[1]
        norm = np.array([float(pos[0]) / max(1.0, w), float(pos[1]) / max(1.0, h),
                         float(depth) if depth is not None else 0.0])
        self._places[c] = self.grid.encode(norm)

    def relation(self, a: str, b: str) -> "dict | None":
        """Spatial relation of b WITH RESPECT TO a, read from the phase field. None if either is
        not on the map. «справа/слева» + «выше/ниже» + distance, no coordinates retained."""
        if a not in self._places or b not in self._places:
            return None
        v = self.grid.decode_vec(self._places[a], self._places[b])
        dz = float(v[2]) if v.size > 2 else 0.0
        return {"dx": float(v[0]), "dy": float(v[1]), "dz": dz, "distance": float(np.linalg.norm(v)),
                "horiz": "справа" if v[0] > 0.05 else "слева" if v[0] < -0.05 else "—",
                "vert": "ниже" if v[1] > 0.05 else "выше" if v[1] < -0.05 else "—",
                "depth": "ближе" if dz > 0.05 else "дальше" if dz < -0.05 else "—"}

    def shift(self, dnorm) -> None:
        """Path integration — self-movement shifts the WHOLE field (egocentric: the world slides
        opposite to my motion). dnorm = normalised displacement of the viewpoint between frames."""
        dphi = self.grid.encode(dnorm)
        for c in self._places:
            self._places[c] = (self._places[c] - dphi) % TWO_PI

    def where(self, concept: str) -> "tuple[float, float] | None":
        """Where this concept sits, in normalised frame coords — the read-out `place` never stored.
        Decoded as the displacement from the field CENTRE (the same `decode_vec` the relation read
        uses), so position stays a phase and no coordinates are kept. None if never seen.

        This is what lets an EXPECTATION aim the gaze: «I expect a car next → look where cars have
        been» (contextual guidance). Egocentric — `shift` keeps it true as the viewpoint moves."""
        p = self._places.get(str(concept or "").strip())
        if p is None:
            return None
        v = self.grid.decode_vec(self.grid.encode(np.array([0.5, 0.5, 0.0])), p)
        return (float(np.clip(0.5 + v[0], 0.0, 1.0)), float(np.clip(0.5 + v[1], 0.0, 1.0)))

    def places(self) -> list:
        return list(self._places)
