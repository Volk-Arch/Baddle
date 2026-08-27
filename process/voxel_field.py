"""VoxelField — the manipulation-scale (x,y,z) medium: the scene as a VOLUME the reach relaxes through.

The BEV affordance field answers «куда может катиться тело» on the road plane; this is the same
organ one floor up. «Рука между колонкой и монитором — щель есть» is not a geometry query — it is
the SAME eikonal through a voxel medium built from stereo depth: observed surface = occupied, the
ray up to it = free (occlusion falls out of the projection — behind a surface is UNKNOWN, fog at a
cost, not a wall), the field relaxes from the GOAL and τ at the hand IS the answer.

Depth: the calibrated pair at native scale (`StereoCamera.read_rectified()` + `.Q`). SGBM runs on
the HALF-res pair — the disparity range then covers the desk from ~180 mm out (full-res 128 levels
went blind nearer than ~640 mm — the probe's can on the desk sat in a hole), and it is ~4× faster.
Reprojection is written out as z = f·B/d, x = (u−cx)·z/f, y = (v−cy)·z/f — the exact map
`reprojectImageTo3D(Q)` encodes (the swapped pair flips Q's signs; explicit forms keep the axes'
physics visible and come out positive-z straight away). Axes: x right, y DOWN, z forward, mm.

Holes are FUNDAMENTAL to passive stereo — textureless/dark/specular yield no disparity (the
monitor's face, the black desk mat). A hole ray carries NO claim: its voxels keep their held
state. The eikonal prices unknown like the BEV fog — passable at a cost — so a gap the eye cannot
finish still answers «щель ВОЗМОЖНА», and a fresh look refines it. The held rule is the BEV
grid's, one floor up: observation OVERWRITES, the unseen LIVES (the camera is parked — no
ego-warp; a future moving eye would add the same warp the BEV grid carries, fed by saccades
like SpatialMap).

Solver: the 2-D fast-sweeping `_sweep` from affordance_field IS the kernel — the 3-D sweep is
Gauss-Seidel across z-slices with the exact in-slice 2-D relaxation between passes. One solver,
two organs.
"""
from __future__ import annotations

import numpy as np

from process.affordance_field import BIG, _sweep

HAND_R = 40.0                  # mm — the hand's half-width: ONE body constant, the BEV BODY_HW's
#                                sibling. Occupied dilates by it (configuration space): a gap
#                                narrower than the hand is a wall FOR THE HAND, not for the eye.
_W_WALL = 300.0                # the BEV wall price — finite, so a sealed goal still names its cost
_W_UNK = 2.5                   # fog at a cost: the BEV crawl-fog price (reach has no pace to
#                                scale it — an arm explores the unseen at the same care)


def auto_volume(depth, f: float, cx: float, cy: float):
    """The working volume is the EYE'S OWN CONE cut at the scene's depth tail — nothing to pick
    (the desk/room preset radio died here). x/y bounds are the frustum at z1 (honestly asymmetric:
    the calibration's principal point sits well off-centre), z1 = the scene's own p97 depth, and
    the voxel edge scales with it — so the GRID is ~the same ~63×35×60 whatever the scene, only
    its metric changes. A hand (2·HAND_R) spans ≥3 voxels even at the far clamp. The clamps are
    the stereo eye's own limits: nearer than ~0.8 m the 64 mm baseline can't fuse, past ~4 m the
    z² noise (≥0.4 m) outgrows any useful voxel."""
    d = np.asarray(depth, dtype=float)
    ok = np.isfinite(d)
    z1 = float(np.clip(np.percentile(d[ok], 97) * 1.15, 800.0, 4000.0)) if ok.any() else 2000.0
    H, W = d.shape
    vox = float(np.clip(z1 / 64.0, 20.0, 50.0))
    return (((0 - cx) * z1 / f, (W - cx) * z1 / f),
            ((0 - cy) * z1 / f, (H - cy) * z1 / f),
            (150.0, z1), vox)


class VoxelField:
    """The held voxel picture + the reach eikonal. `ingest()` per rectified frame (observation
    overwrites, holes leave the held state alone), `solve(goal)` relaxes τ from the goal,
    `reach(start)` reads τ + the streamline. All coordinates in camera-frame mm."""

    def __init__(self, volume):
        (self.x0, self.x1), (self.y0, self.y1), (self.z0, self.z1), self.vox = volume
        self.nx = int((self.x1 - self.x0) / self.vox)
        self.ny = int((self.y1 - self.y0) / self.vox)
        self.nz = int((self.z1 - self.z0) / self.vox)
        self.state = np.zeros((self.nz, self.ny, self.nx), np.uint8)  # 0 unknown · 1 free · 2 occ
        self.phi = None
        self._m = None                                   # the medium the last solve ran through
        self._proj = None                                # cached voxel→pixel maps (parked camera)
        # voxel-centre world coordinates, once
        zc = self.z0 + (np.arange(self.nz) + 0.5) * self.vox
        yc = self.y0 + (np.arange(self.ny) + 0.5) * self.vox
        xc = self.x0 + (np.arange(self.nx) + 0.5) * self.vox
        self._ZZ = zc[:, None, None] * np.ones((1, self.ny, self.nx))
        self._YY = yc[None, :, None] * np.ones((self.nz, 1, self.nx))
        self._XX = xc[None, None, :] * np.ones((self.nz, self.ny, 1))

    # ── ingest ───────────────────────────────────────────────────────────────
    @staticmethod
    def _neigh3(x):
        """(минимум, медиана) по окрестности 3×3 — одной стопкой из девяти смещённых копий.
        Край отражается вместе с крайним отсчётом (`scipy` `mode='reflect'`)."""
        import torch
        from utils.device import resolve_device as _resolve_device
        H, W = x.shape
        t = torch.as_tensor(x, dtype=torch.float32, device=_resolve_device())   # ⊙ порядковые
        # статистики (мин/медиана) — арифметики нет вовсе, прецизия здесь ни при чём
        t2 = torch.cat([t[:1], t, t[-1:]], 0)
        p = torch.cat([t2[:, :1], t2, t2[:, -1:]], 1)
        s = torch.stack([p[i:i + H, j:j + W] for i in range(3) for j in range(3)])
        # ⚠ Медиана берётся СОРТИРОВКОЙ, а не `median()`: у torch медиана на CUDA объявлена
        # НЕДЕТЕРМИНИРОВАННОЙ (она возвращает и индексы, а их выбор при равных значениях не
        # закреплён), и `use_deterministic_algorithms` честно на это ругается. У нас детерминизм
        # закреплён `utils/determinism.pin()`, и молча держать в тике недетерминированную операцию
        # нельзя. Сортировка детерминирована по построению; проверено — те же значения, +0.7 мс.
        return s.amin(0).cpu().numpy(), s.sort(0).values[4].cpu().numpy()

    def ingest(self, depth, f: float, cx: float, cy: float, baseline: float) -> dict:
        """One rectified depth map (mm, NaN in holes) → the held picture. Free = the voxel sits
        IN FRONT of the observed surface along its own pixel ray (carving by projection — no ray
        march); occupied = the surface's own points splatted at their voxel. Behind the surface
        and under holes: NOT TOUCHED — the held state lives. Returns state shares for probes."""
        d = np.asarray(depth, dtype=float)
        H, W = d.shape
        key = (f, cx, cy, H, W)
        if self._proj is None or self._proj[0] != key:
            u = (f * self._XX / self._ZZ + cx).round().astype(int)
            v = (f * self._YY / self._ZZ + cy).round().astype(int)
            inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            self._proj = (key, np.where(inb, u, 0), np.where(inb, v, 0), inb)
        _, u, v, inb = self._proj
        # the voxel's pixel FOOTPRINT, not one centre ray: a voxel projects to a patch of pixels
        # (~3×3 half-res at desk range) — carving needs the whole footprint free (min-filtered
        # depth), else silhouette pixels flickering between object and background (hundreds of
        # mm — no noise margin covers that) ate the surface's edges every frame. A hole inside
        # the footprint still carves off its valid neighbours — their rays' claim covers it.
        # ⊙⊙ ДЕВЯТЬ СДВИГОВ СЧИТАЮТСЯ ОДИН РАЗ НА ОБА ФИЛЬТРА. Окрестность 3×3 нужна здесь дважды —
        # минимумом (след воксельного пятна для выскабливания) и медианой (согласие точки со своими
        # соседями). Обе — редукции по ОДНОЙ И ТОЙ ЖЕ стопке из девяти смещённых копий, и обе шли
        # отдельными проходами scipy по полному кадру: 63 мс на 576×1024, причём медиана 51 из них
        # (она неразделима, в отличие от минимума).
        # ⚠ Величина та же, а не «в пределах»: max|Δ| = 0.000e+00 по конечным, и бесконечности
        # (дыры) совпадают позиция в позицию. Край отражается ВМЕСТЕ с крайним отсчётом — это
        # `mode='reflect'` у scipy, воспроизведён дословно.
        _dmm = self._neigh3(np.where(np.isfinite(d), d, np.inf))
        dmin, dmed = _dmm
        zobs = dmin[v, u]
        seen = inb & np.isfinite(zobs)
        zobs = np.where(seen, zobs, 0.0)      # keep inf out of the arithmetic below
        # stereo noise grows ~z² (dz = z²·Δd/(f·B) at Δd ≈ 1 px) — the carve margin is the
        # geometry's own, not a magic floor
        noise = (zobs * zobs) / max(f * baseline, 1e-6)
        margin = np.maximum(self.vox, noise)
        free = seen & (self._ZZ < zobs - margin)
        # hysteresis, two bars of the same NOISE distribution (the IMU pattern): ONE point may
        # claim a surface, but erasing it takes seeing clearly beyond it by another noise-width
        # — otherwise ±1-step depth flicker ate ~6% of the surface occ↔free every frame. The
        # second bar is the SENSOR's, not the grid's: a 2×margin bar collapsed to two voxels on
        # the car's coarse GT grid and warp-smeared phantoms near the bumper became UNERASABLE
        # (the road behind them never read «far enough»). A noise-free teacher depth erases at
        # the carve bar itself — no hysteresis needed where nothing flickers.
        free &= (self.state != 2) | (self._ZZ < zobs - margin - noise)
        self.state[free] = 1
        # splat the surface itself — but only points that AGREE with their own neighbourhood:
        # depth-EDGE texels (anti-aliased body/scene and object/background seams) carry
        # interpolated depths that belong to NOTHING — the car's hood rim read 1-3 m and built
        # a phantom wall dead ahead; stereo silhouettes shed the same lone outliers. Same
        # physics as the carve footprint: a surface is locally consistent, an edge texel sits
        # alone between two honest depths. The tolerance is the carve margin's own law.
        agree = np.isfinite(d) & np.isfinite(dmed) & \
            (np.abs(d - dmed) <= np.maximum(self.vox, (d * d) / max(f * baseline, 1e-6)))
        # floor, NOT astype(int): truncation rounds toward zero, so a point one voxel OUTSIDE
        # the volume's near/left faces (negative fraction) landed in cell 0 as if legal — the
        # own-body remnant at z<z0 splatted a permanent «mass at 1.4 m» dead ahead
        ys, xs = np.where(agree)
        if ys.size:
            z = d[ys, xs]
            x = (xs - cx) * z / f
            y = (ys - cy) * z / f
            ix = np.floor((x - self.x0) / self.vox).astype(int)
            iy = np.floor((y - self.y0) / self.vox).astype(int)
            iz = np.floor((z - self.z0) / self.vox).astype(int)
            ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny) \
                & (iz >= 0) & (iz < self.nz)
            self.state[iz[ok], iy[ok], ix[ok]] = 2
        n = self.state.size
        return {"free": float((self.state == 1).sum()) / n,
                "occ": float((self.state == 2).sum()) / n,
                "unknown": float((self.state == 0).sum()) / n}

    # ── the medium + the solve ───────────────────────────────────────────────
    def solve(self, goal_mm, hand_r: float = HAND_R, cycles: int = 3):
        """Relax arrival-cost φ from the goal through the medium: free 1 · unknown fog · occupied
        (dilated by the HAND — configuration space) wall. τ is in mm of equivalent free path."""
        from scipy.ndimage import binary_dilation, generate_binary_structure
        occ = self.state == 2
        it = max(1, int(np.ceil(hand_r / self.vox)))
        core = binary_dilation(occ, generate_binary_structure(3, 1), iterations=it)
        m = np.where(core, _W_WALL, np.where(self.state == 0, _W_UNK, 1.0))
        self._m = m
        gi = self._idx(goal_mm)
        if gi is None:
            return None
        self._goal = np.array(goal_mm, dtype=float)
        phi = np.full((self.nz, self.ny, self.nx), BIG)
        phi[gi] = 0.0
        for _ in range(int(cycles)):
            prev = np.minimum(phi, 1e6)
            for down in (True, False):
                order = range(self.nz) if down else range(self.nz - 1, -1, -1)
                for iz in order:
                    a = np.minimum(phi[iz - 1] if iz > 0 else BIG,
                                   phi[iz + 1] if iz < self.nz - 1 else BIG)
                    c = self.vox * m[iz]
                    phi[iz] = np.minimum(phi[iz], a + c)
                    phi[iz] = _sweep(phi[iz], c, c)
                    phi[gi] = 0.0
            if np.allclose(np.minimum(phi, 1e6), prev, atol=1e-3):
                break
        self.phi = phi
        return phi

    # ── readouts ─────────────────────────────────────────────────────────────
    def _idx(self, p_mm):
        ix = int(np.floor((p_mm[0] - self.x0) / self.vox))   # floor: trunc-to-zero admits points
        iy = int(np.floor((p_mm[1] - self.y0) / self.vox))   # a voxel outside the near faces
        iz = int(np.floor((p_mm[2] - self.z0) / self.vox))
        if 0 <= ix < self.nx and 0 <= iy < self.ny and 0 <= iz < self.nz:
            return iz, iy, ix
        return None

    def _cell(self, p_mm):
        """The trilinear cell around a world point: (2×2×2 node values, tz, ty, tx)."""
        p = self._phi_capped
        fz = np.clip((p_mm[2] - self.z0) / self.vox - 0.5, 0, self.nz - 1.001)
        fy = np.clip((p_mm[1] - self.y0) / self.vox - 0.5, 0, self.ny - 1.001)
        fx = np.clip((p_mm[0] - self.x0) / self.vox - 0.5, 0, self.nx - 1.001)
        iz, iy, ix = int(fz), int(fy), int(fx)
        return p[iz:iz + 2, iy:iy + 2, ix:ix + 2], fz - iz, fy - iy, fx - ix

    def _phi_at(self, p_mm) -> float:
        """Trilinear φ at a world point (blocked cells capped, so the surface stays finite)."""
        c, tz, ty, tx = self._cell(p_mm)
        w = np.array([1 - tz, tz])[:, None, None] * np.array([1 - ty, ty])[None, :, None] \
            * np.array([1 - tx, tx])[None, None, :]
        return float((c * w).sum())

    def _grad_at(self, p_mm) -> np.ndarray:
        """The trilinear surface's OWN gradient — weighted node differences of the cell. Central
        differences at a half-voxel step jump cell ridges and stalled the descent mid-slope; the
        analytic form is exact inside the cell."""
        c, tz, ty, tx = self._cell(p_mm)
        wz = np.array([1 - tz, tz])[:, None]
        wy = np.array([1 - ty, ty])[:, None]
        wx = np.array([1 - tx, tx])[:, None]
        gx = float((c[:, :, 1] - c[:, :, 0]) .ravel() @ (wz * wy.T).ravel()) / self.vox
        gy = float((c[:, 1, :] - c[:, 0, :]) .ravel() @ (wz * wx.T).ravel()) / self.vox
        gz = float((c[1, :, :] - c[0, :, :]) .ravel() @ (wy * wx.T).ravel()) / self.vox
        return np.array([gx, gy, gz])

    def warp(self, ds_units: float, yaw_rad: float) -> None:
        """EGOMOTION slides the held volume through the grid — the BEV held-grid's move, one
        dimension up: I advance ds along my own z and turn yaw about the vertical axis; the
        WORLD does the opposite. Cells that slide in from beyond the edge are UNKNOWN (fog) —
        exactly the BEV's cval. Height (y) rides untouched: ground vehicles don't roll/pitch
        here (the sim has no vertical motion; CARLA's is noise at this voxel size)."""
        if abs(ds_units) < 1e-9 and abs(yaw_rad) < 1e-9:
            return
        from scipy.ndimage import map_coordinates
        zz, yy, xx = np.mgrid[0:self.nz, 0:self.ny, 0:self.nx].astype(float)
        zc = (zz + 0.5) + self.z0 / self.vox          # cell centres in vox units FROM THE CAMERA
        xc = (xx + 0.5) + self.x0 / self.vox
        c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
        src_z = (c * zc + s * xc) + ds_units / self.vox - self.z0 / self.vox - 0.5
        src_x = (-s * zc + c * xc) - self.x0 / self.vox - 0.5
        self.state = map_coordinates(self.state, [src_z, yy, src_x],
                                     order=0, mode="constant", cval=0)

    def _floor_iy(self) -> int:
        """The FLOOR layer: the dominant occupied y-layer of the volume's own lower half (the
        road under the car, the desk/floor before the parked eye); none seen → the upper-0.7
        fallback (a wall-facing desk eye)."""
        occ_y = (self.state == 2).sum(axis=(0, 2))
        half = self.ny // 2
        return (half + int(occ_y[half:].argmax())) if occ_y[half:].max() > 0 \
            else min(self.ny, int((0.7 * self.y1 - self.y0) / self.vox))

    def passage_under(self, z_lo, z_hi, x_lo, x_hi) -> "tuple[bool, float]":
        """Is the mass in the band z∈[z_lo..z_hi], x∈[x_lo..x_hi] an OVERHEAD span — a mass
        with clear passage under it down to the floor? PER COLUMN: a pole under the bridge is
        honest occupancy in ITS column and must not wall the span; the span is overhead where
        MOST occupied columns keep a gap ≥2 voxels with seen-free between their lowest mass
        cell and the floor. → (is_passage, clear_height_in_field_units). The BEV's 2.5D
        occlusion-gap guess dissolves into this read — the volume simply KNOWS height."""
        iy1 = self._floor_iy()
        iz0 = max(0, int(np.floor((z_lo - self.z0) / self.vox)))
        iz1 = min(self.nz, int(np.ceil((z_hi - self.z0) / self.vox)) + 1)
        ix0 = max(0, int(np.floor((x_lo - self.x0) / self.vox)))
        ix1 = min(self.nx, int(np.ceil((x_hi - self.x0) / self.vox)) + 1)
        if iz1 <= iz0 or ix1 <= ix0 or iy1 <= 0:
            return False, 0.0
        band = self.state[iz0:iz1, :iy1, ix0:ix1]           # (nzb, iy1, nxb)
        occ_cols = (band == 2).any(axis=1)                  # (nzb, nxb)
        n_occ, gaps = 0, []
        for bz, bx in np.argwhere(occ_cols):
            col = band[bz, :, bx]
            b = int(np.where(col == 2)[0].max())
            n_occ += 1
            if (iy1 - 1 - b) >= 2 and (col[b + 1:] == 1).any():
                gaps.append(iy1 - 1 - b)
        if n_occ and gaps and len(gaps) >= 0.5 * n_occ:
            return True, float(np.median(gaps)) * self.vox
        return False, 0.0

    def describe(self, to_m: float = 0.001) -> str:
        """The volume put into WORDS — the substrate's own modality speaking (a field, not
        objects): per sector of the eye's cone (left / centre / right), the nearest MASS, the
        occlusion SHADOW behind it («за ней не видно до…»), and how deep the free space runs.
        No names here on purpose: the percept block carries this next to the named facets
        (describe_scene) and S2 glues «слева серый гладкий» to «слева масса в 0.9 м» itself —
        no object↔voxel machinery. Metric metres — the voxel organ is the one map that has
        them; to_m converts this field's own units (mm for the desk eye, world-u on the car)."""
        # the scan band is the WHOLE column above the floor: the FLOOR is not a «mass» («по
        # центру масса в 0.2 м» was the road itself). Starting from the volume's TOP keeps an
        # overhead mass (a bridge) in the scan.
        iy1 = self._floor_iy()
        if iy1 <= 0:
            return ""
        # the scan lives in the eye's own CONE — and the exact cone already exists BY
        # CONSTRUCTION: the projection's in-frame mask (aspect, off-centre principal point and
        # all). A rectangular grid's cells outside it are blind forever (never carved) — warp
        # residue parks there and an unmasked scan read it as «масса в 1.4 м» on an open
        # street (the near ground below the frame's bottom edge was the worst offender).
        # Sectors split by AZIMUTH, not absolute x: centre ±15°, flanks to the fov edge.
        cone3 = self._proj[3][:, :iy1, :] if self._proj is not None \
            else np.ones((self.nz, iy1, self.nx), bool)
        band = self.state[:, :iy1, :]
        occ = ((band == 2) & cone3).any(axis=1)            # (nz, nx)
        free = ((band == 1) & cone3).any(axis=1)
        seen = cone3.any(axis=1)                           # the eye can in principle see here
        unk = seen & ~occ & ~free
        az = np.arctan2(self._XX[:, 0, :], self._ZZ[:, 0, :])
        parts = []
        for name, sec in (("слева", az < -np.pi / 12),
                          ("по центру", np.abs(az) <= np.pi / 12),
                          ("справа", az > np.pi / 12)):
            m = seen & sec
            o, fr, un = occ & m, free & m, unk & m
            zs = np.where(o.any(axis=1))[0]
            if zs.size:
                iz_n = int(zs.min())
                z_n = (self.z0 + (iz_n + 0.5) * self.vox) * to_m
                seg = f"масса в {z_n:.1f} м"
                # CANOPY: a mass with FREE under it down to the floor is an overhead span, not
                # a wall (passage_under: per-column, so a pole at the verge stays honest in
                # ITS column without walling the span)
                xs_o = np.where(o[iz_n])[0]
                ok_p, clear_u = self.passage_under(
                    self.z0 + iz_n * self.vox, self.z0 + (iz_n + 1) * self.vox,
                    self.x0 + xs_o.min() * self.vox, self.x0 + (xs_o.max() + 1) * self.vox)
                if ok_p:
                    seg = f"навес в {z_n:.1f} м, под ним свободно ~{clear_u * to_m:.1f} м"
                # the shadow: rows past the mass where the sector is mostly unseen — occlusion
                # falls out of the projection, so «за ней не видно» is the grid's own state
                mrow = m[iz_n + 1:].sum(axis=1)
                sh = np.where(un[iz_n + 1:].sum(axis=1) > 0.6 * np.maximum(mrow, 1))[0]
                if sh.size:
                    z_sh_u = self.z0 + (iz_n + 1 + int(sh.max()) + 0.5) * self.vox
                    z_sh = z_sh_u * to_m
                    if z_sh_u > self.z1 - 1.5 * self.vox:
                        seg += ", за ней не видно дальше"     # the shadow runs off the field
                    elif z_sh - z_n > 0.15:
                        seg += f", за ней не видно до {z_sh:.1f} м"
                parts.append(f"{name} {seg}")
            elif fr.any():
                z_f = (self.z0 + (int(np.where(fr.any(axis=1))[0].max()) + 0.5) * self.vox) * to_m
                parts.append(f"{name} свободно до {z_f:.1f} м")
            else:
                parts.append(f"{name} не видно")
        return "; ".join(parts)

    def reach(self, start_mm, max_steps: int = 900) -> dict:
        """The reach answer from a hand-entry point: τ (mm of equivalent free path), flow vs the
        straight free line, the streamline [(x,y,z) mm], and the WORST medium along it — worst <
        wall means the way is open (through fog = «не вижу, но щель возможна»)."""
        if self.phi is None:
            return {"tau": None}
        fin = self.phi[self.phi < BIG / 2]
        cap = 3.0 * float(fin.max()) + 1.0 if fin.size else 1.0
        self._phi_capped = np.minimum(self.phi, cap)
        p = np.array(start_mm, dtype=float)
        tau = self._phi_at(p)
        goal = getattr(self, "_goal", p)
        straight = float(np.abs(goal - p).sum())              # Manhattan — the solver's own metric
        path = [p.copy()]
        worst = 1.0
        cur = tau
        for _ in range(max_steps):
            g = self._grad_at(p)
            n = float(np.linalg.norm(g))
            q, nxt = p, cur
            if n > 1e-9:
                h = self.vox * 0.5
                while h > self.vox * 0.1:                     # backtrack over a cell ridge
                    q = p - h * g / n
                    q[0] = np.clip(q[0], self.x0 + 1, self.x1 - 1)
                    q[1] = np.clip(q[1], self.y0 + 1, self.y1 - 1)
                    q[2] = np.clip(q[2], self.z0 + 1, self.z1 - 1)
                    nxt = self._phi_at(q)
                    if nxt < cur - 1e-9:
                        break
                    h *= 0.5
            if nxt >= cur - 1e-9:
                # a diagonal saddle of the Manhattan metric — the smooth gradient sees uphill on
                # every axis while a diagonal neighbour is lower. The DISCRETE 6-neighbour step
                # is monotone by the solve's own construction (every non-goal node has a cheaper
                # axis neighbour); one voxel hop escapes, the smooth descent resumes.
                iz, iy, ix = self._idx(p) or (0, 0, 0)
                node = float(self._phi_capped[iz, iy, ix])
                cand = None
                for dz, dy, dx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                                   (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    jz, jy, jx = iz + dz, iy + dy, ix + dx
                    if 0 <= jz < self.nz and 0 <= jy < self.ny and 0 <= jx < self.nx:
                        v = float(self._phi_capped[jz, jy, jx])
                        if v < min(node, cur) - 1e-9 and (cand is None or v < cand[0]):
                            cand = (v, jz, jy, jx)
                if cand is None:
                    break                                     # the basin floor — the goal
                nxt = cand[0]
                q = np.array([self.x0 + (cand[3] + 0.5) * self.vox,
                              self.y0 + (cand[2] + 0.5) * self.vox,
                              self.z0 + (cand[1] + 0.5) * self.vox])
            p, cur = q, nxt
            path.append(p.copy())
            i = self._idx(p)
            if i is not None and self._m is not None:
                worst = max(worst, float(self._m[i]))
        # SMOOTH the descent (the 2-D field's own move, one floor up): the Manhattan metric's
        # saddle hops and voxel steps herringbone the raw line — «очень изогнуты на концах»
        # (Igor). A centred running mean whose window TRULY shrinks to 1 at both ends — the
        # first cut averaged the last three points and the drawn line stopped short of the
        # goal star («не доходят до нужной точки»). Local by construction — a global polyfit
        # could visually cut through a wall. worst was read on the RAW path above.
        if len(path) >= 5:
            P = np.asarray(path)
            n_p = len(P)
            path = [P[i - w:i + w + 1].mean(axis=0)
                    for i in range(n_p) for w in (min(i, n_p - 1 - i, 2),)]
        return {"tau": (float(tau) if tau < BIG / 2 else None),
                "flow": (float(np.clip(straight / max(tau, 1e-9), 0.0, 1.0))
                         if tau < BIG / 2 else 0.0),
                "worst": worst,
                "path": [tuple(float(v) for v in q) for q in path]}


# ── the depth pipeline (the voxel organ's eye) ──────────────────────────────
_SGBM = None


def dense_depth(left, right, Q):
    """Rectified native pair → (depth mm half-res, f, cx, cy, baseline). SGBM at HALF resolution —
    the 128-level range then reaches from ~180 mm (the desk's own scale) and runs ~4× faster; the
    half grid's intrinsics are the full ones halved (z = f·B/d is scale-invariant in that pair).
    Holes → NaN. Q supplies f, cx, cy, B — the calibration is the single source of geometry."""
    import cv2
    global _SGBM
    if _SGBM is None:
        _SGBM = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=128, blockSize=5,
            P1=8 * 5 * 5, P2=32 * 5 * 5, disp12MaxDiff=1, uniquenessRatio=10,
            speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    h, w = left.shape
    L = cv2.resize(left, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    R = cv2.resize(right, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    disp = _SGBM.compute(L, R).astype(np.float32) / 16.0
    f = float(Q[2, 3]) / 2.0
    cx = float(-Q[0, 3]) / 2.0
    cy = float(-Q[1, 3]) / 2.0
    B = abs(1.0 / float(Q[3, 2]))
    depth = np.where(disp > 0.5, f * B / np.maximum(disp, 1e-6), np.nan)
    return depth, f, cx, cy, B


class VoxelRun:
    """The voxel organ's live host — camera → dense depth → the held field, one small thread the
    UI polls (the sim-drive shape: one-shot JPEGs + state JSON; no MJPEG worker starvation). The
    volume comes from the FIRST frame (auto_volume — the eye's cone on the scene's depth tail);
    a click on the left eye becomes the GOAL (pixel ray × its own observed depth), the reach runs
    in the loop. Also owns the RECALIBRATION arc: release the eye, run the board dance
    (scripts/stereo_calib: grab pairs → SB-corner fit), the refit lands in
    process/stereo_calib.npz, the eye reopens on it."""

    def __init__(self):
        self.vf = None                   # born from the first frame's own scene
        self.running = False
        self.frames = 0
        self.valid = 0.0                 # share of pixels with disparity — focus feedback #1
        self.noise_mm = None             # median |Δz| frame-to-frame — focus feedback #2
        self.shares = {}
        self.goal = None
        self.res = None                  # last reach readout
        self._pending = None             # (fx, fy) click in frame fractions, waiting for the loop
        self._jpg = {}
        self._calib = {"running": False, "lines": []}
        self._prev = None
        self.error = None
        self._th = None

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self):
        import threading
        if self.running:
            return self
        self.running = True
        self.error = None
        self._th = threading.Thread(target=self._loop, daemon=True, name="voxel-run")
        self._th.start()
        return self

    def stop(self):
        self.running = False
        return self

    def set_goal(self, fx: float, fy: float):
        """A click on the live left frame, in [0..1] fractions — resolved in the loop against
        the frame's own depth (the pixel ray needs its z)."""
        self._pending = (float(fx), float(fy))

    def _loop(self):
        import time
        from process.stereo_camera import StereoCamera
        try:
            cam = StereoCamera()
        except Exception as e:
            self.error, self.running = f"камера: {e}", False
            return
        try:
            if cam.Q is None:
                self.error = "нет калибровки — запусти её кнопкой"
                return
            last_draw = 0.0
            fresh = True
            while self.running:
                L, R = cam.read_rectified()
                if L is None:
                    time.sleep(0.1)
                    continue
                depth, f, cx, cy, B = dense_depth(L, R, cam.Q)
                if fresh:                    # each start looks at the scene anew: the volume is
                    fresh = False            # the first frame's own cone×depth-tail
                    self.vf = VoxelField(auto_volume(depth, f, cx, cy))
                    self.goal, self.res = None, None
                self.shares = self.vf.ingest(depth, f, cx, cy, B)
                self.frames += 1
                ok = np.isfinite(depth)
                self.valid = float(ok.mean())
                if self._prev is not None and self._prev.shape == depth.shape:
                    both = ok & np.isfinite(self._prev)
                    if both.any():
                        self.noise_mm = float(np.median(np.abs(depth[both] - self._prev[both])))
                self._prev = depth
                if self._pending is not None:
                    (fx, fy), self._pending = self._pending, None
                    self._resolve_goal(depth, f, cx, cy, B, fx, fy)
                now = time.time()
                if now - last_draw > 0.2:
                    last_draw = now
                    self._render(L, depth, f, cx, cy)
                time.sleep(0.05)
        finally:
            cam.release()

    # ── the click → goal → reach ─────────────────────────────────────────────
    def _resolve_goal(self, depth, f, cx, cy, baseline, fx, fy):
        """Pixel fractions → the observed point on that ray (median depth in a growing window —
        a hole under the finger borrows its ring), then solve + reach."""
        H, W = depth.shape
        u, v = int(fx * (W - 1)), int(fy * (H - 1))
        z = None
        for r in (2, 5, 10, 20):
            win = depth[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
            good = win[np.isfinite(win)]
            if good.size >= 3:
                z = float(np.median(good))
                break
        if z is None:
            self.res = {"tau": None, "note": "не вижу глубины под кликом"}
            return
        gx, gy = (u - cx) * z / f, (v - cy) * z / f
        # aim SHORT of the surface along the ray — the surface voxel is occupied and the hand's
        # dilation claims its neighbours, so the retreat must clear the grid ((dilation+1.5)
        # voxels), the hand (2·HAND_R), AND the depth's own noise at this range (z²/(f·B), the
        # same law the carve margin uses — a far wall is ±26 cm of splatted fuzz at 3.3 m, and
        # a fixed 12.5 cm retreat drowned inside it: every far click read «сквозь стену»)
        vf = self.vf
        it = int(np.ceil(HAND_R / vf.vox))
        retreat = max(2.0 * HAND_R, (it + 1.5) * vf.vox,
                      (z * z) / max(f * baseline, 1e-6) + (it + 0.5) * vf.vox)
        p = np.array([gx, gy, z]) * max(0.0, (z - retreat) / max(z, 1e-6))
        # a click through a doorway aims BEYOND the field — pull the goal back along its own
        # ray to where the volume ends (the reach answers as far as the field reaches)
        k = min(1.0,
                (vf.x1 - vf.vox) / p[0] if p[0] > vf.x1 - vf.vox else 1.0,
                (vf.x0 + vf.vox) / p[0] if p[0] < vf.x0 + vf.vox else 1.0,
                (vf.y1 - vf.vox) / p[1] if p[1] > vf.y1 - vf.vox else 1.0,
                (vf.y0 + vf.vox) / p[1] if p[1] < vf.y0 + vf.vox else 1.0,
                (vf.z1 - vf.vox) / p[2] if p[2] > vf.z1 - vf.vox else 1.0)
        p = p * max(0.0, k)
        p[2] = max(p[2], vf.z0 + vf.vox)
        self.goal = tuple(float(x) for x in p)
        if vf.solve(self.goal) is None:
            self.res = {"tau": None, "note": "цель вне поля"}
            return
        start = (0.0, 0.5 * vf.y1, vf.z0 + 150.0)
        self.res = vf.reach(start)

    # ── renders (loop-side, time-gated; requests take ready bytes) ──────────
    @staticmethod
    def _jpeg(bgr, q=80):
        import cv2
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        return buf.tobytes() if ok else None

    def _render(self, L, depth, f, cx, cy):
        import cv2
        vf = self.vf
        H, W = depth.shape
        # left eye (half-res) + the goal + the path projected back onto the pixels. The path's
        # first stretch runs 20-40 cm from the camera BELOW the frame — those points project to
        # thousands of pixels off-screen, and unfiltered segments drew long false chords across
        # the view (Igor: «рисуется криво в глазу, на поле сверху нормально»). Only segments
        # whose BOTH ends sit within the slightly-padded frame are the eye's to draw.
        left = cv2.cvtColor(cv2.resize(L, (W, H)), cv2.COLOR_GRAY2BGR)
        if self.res and self.res.get("path"):
            pts = []
            for (px, py, pz) in self.res["path"]:
                if pz > 1e-6:
                    uu, vv = f * px / pz + cx, f * py / pz + cy
                    pts.append((int(uu), int(vv))
                               if -0.2 * W < uu < 1.2 * W and -0.2 * H < vv < 1.2 * H else None)
                else:
                    pts.append(None)
            for a, b in zip(pts[:-1], pts[1:]):
                if a is not None and b is not None:
                    cv2.line(left, a, b, (80, 220, 80), 2, cv2.LINE_AA)
        if self.goal is not None:
            gu = int(f * self.goal[0] / self.goal[2] + cx)
            gv = int(f * self.goal[1] / self.goal[2] + cy)
            cv2.drawMarker(left, (gu, gv), (60, 220, 255), cv2.MARKER_STAR, 22, 2)
        self._jpg["frame"] = self._jpeg(left)
        # depth colormap — the focus-turning viewer (near warm, holes dark)
        d8 = np.zeros((H, W), np.uint8)
        okm = np.isfinite(depth)
        if okm.any():
            lo, hi = np.percentile(depth[okm], [2, 98])
            d8[okm] = np.clip(255 * (1.0 - (depth[okm] - lo) / max(1e-6, hi - lo)),
                              0, 255).astype(np.uint8)
        dep = cv2.applyColorMap(d8, cv2.COLORMAP_TURBO)
        dep[~okm] = (25, 25, 25)
        self._jpg["depth"] = self._jpeg(dep)
        # top-down field over the object-height band, far at top
        iy0 = int((0 - vf.y0) / vf.vox)
        iy1 = min(vf.ny, int((0.7 * vf.y1 - vf.y0) / vf.vox))
        band = vf.state[:, iy0:iy1, :]
        st = np.zeros((vf.nz, vf.nx), np.uint8)
        st[(band == 1).any(axis=1)] = 1
        st[(band == 2).any(axis=1)] = 2
        sc = max(4, 320 // vf.nx)
        img = np.zeros((vf.nz * sc, vf.nx * sc, 3), np.uint8)
        for s, c in ((0, (55, 55, 55)), (1, (230, 230, 230)), (2, (45, 45, 210))):
            img[np.kron(st[::-1] == s, np.ones((sc, sc), bool))] = c
        if self.res and self.res.get("path"):
            for (px, py, pz) in self.res["path"]:
                cxp = int((px - vf.x0) / vf.vox * sc)
                czp = int((vf.nz - (pz - vf.z0) / vf.vox) * sc)
                cv2.circle(img, (cxp, czp), max(1, sc // 3), (70, 210, 70), -1)
        if self.goal is not None:
            gxp = int((self.goal[0] - vf.x0) / vf.vox * sc)
            gzp = int((vf.nz - (self.goal[2] - vf.z0) / vf.vox) * sc)
            cv2.drawMarker(img, (gxp, gzp), (60, 220, 255), cv2.MARKER_STAR, 3 * sc, 2)
        self._jpg["field"] = self._jpeg(img)

    def jpeg(self, kind: str):
        return self._jpg.get(kind)

    # ── recalibration (camera moved / focus turned) ─────────────────────────
    def calibrate(self):
        """The full board dance, backgrounded: release the eye → clear old pairs → calib_auto
        (grab ~20 board poses, Igor moves the board) → calib_run (SB corners, FIX_INTRINSIC,
        writes process/stereo_calib.npz) → the eye reopens on the fresh fit. Progress lines
        land in state()['calib']."""
        import glob
        import os
        import subprocess
        import sys
        import threading
        if self._calib["running"]:
            return False
        was = self.running
        self.stop()
        self._calib = {"running": True, "lines": ["останавливаю глаз…"]}

        def _dance():
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            calib_dir = os.path.join(root, "scripts", "stereo_calib")
            for p in glob.glob(os.path.join(calib_dir, "calib", "pair_*.png")):
                os.remove(p)                       # a NEW fit — old poses are the old focus
            if self._th is not None:
                self._th.join(timeout=5.0)         # the camera must be free for the grabber
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            for script in ("calib_auto.py", "calib_run.py"):
                self._calib["lines"].append(f"── {script}")
                pr = subprocess.Popen([sys.executable, os.path.join(calib_dir, script)],
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace", env=env)
                for line in pr.stdout:
                    self._calib["lines"] = (self._calib["lines"] + [line.rstrip()])[-14:]
                if pr.wait() != 0:
                    self._calib["lines"].append(f"✗ {script} упал")
                    self._calib["running"] = False
                    return
            self._calib["lines"].append("✓ калибровка вшита — открываю глаз")
            self._calib["running"] = False
            self._prev = None
            self.vf = None                       # the reopened eye re-measures its volume
            if was:
                self.start()

        threading.Thread(target=_dance, daemon=True, name="voxel-calib").start()
        return True

    def state(self) -> dict:
        r = self.res or {}
        vf = self.vf
        vol = (f"{vf.nx}×{vf.ny}×{vf.nz} @ {vf.vox:.0f}мм, z до {vf.z1 / 1000:.1f}м"
               if vf is not None else None)
        return {"running": self.running, "frames": self.frames, "volume": vol,
                "scene": (self.vf.describe() if (self.running and self.vf is not None) else None),
                "valid": round(self.valid, 3),
                "noise_mm": (round(self.noise_mm, 1) if self.noise_mm is not None else None),
                "shares": {k: round(v, 3) for k, v in self.shares.items()},
                "goal": (tuple(round(v) for v in self.goal) if self.goal else None),
                "reach": {"tau": (round(r["tau"]) if r.get("tau") is not None else None),
                          "flow": round(r.get("flow", 0.0), 2),
                          "worst": r.get("worst"), "note": r.get("note")} if r else None,
                "calib": {"running": self._calib["running"],
                          "lines": self._calib["lines"][-10:]},
                "error": self.error}


def _demo(n: int = 8, goal=None):
    """Live: build the scene's voxel picture from the parked camera, optionally solve a reach.
    Run: .venv/Scripts/python.exe -m process.voxel_field [gx gy gz]"""
    from process.stereo_camera import StereoCamera
    vf = None
    with StereoCamera() as cam:
        if cam.Q is None:
            print("no calibration — run scripts/stereo_calib")
            return
        for i in range(n):
            L, R = cam.read_rectified()
            if L is None:
                continue
            depth, f, cx, cy, B = dense_depth(L, R, cam.Q)
            if vf is None:
                vf = VoxelField(auto_volume(depth, f, cx, cy))
                print(f"volume: {vf.nx}×{vf.ny}×{vf.nz} @ {vf.vox:.0f}mm, z to {vf.z1:.0f}")
            sh = vf.ingest(depth, f, cx, cy, B)
            print(f"frame {i}: free {sh['free']:.2f}  occ {sh['occ']:.3f}  unknown {sh['unknown']:.2f}")
    if vf is not None and goal is not None:
        import time
        t0 = time.time()
        vf.solve(goal)
        r = vf.reach((0.0, 0.5 * vf.y1, vf.z0 + 150.0))   # the hand enters low, before the camera
        print(f"solve {time.time() - t0:.2f}s  tau={r['tau']}  flow={r['flow']:.2f}  "
              f"worst={r['worst']:.0f}  path {len(r['path'])} pts")
    return vf


if __name__ == "__main__":
    import sys
    g = tuple(float(v) for v in sys.argv[1:4]) if len(sys.argv) >= 4 else None
    _demo(goal=g)
