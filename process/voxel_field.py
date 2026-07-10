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

DESK = ((-600.0, 600.0), (-450.0, 450.0), (150.0, 1350.0), 25.0)
#        x right            y DOWN           z forward       voxel edge — mm. The default volume:
#        the desk in front of the parked camera; 25 mm ≈ a passable hand-gap (~120 mm) spans ~5
#        cells. The volume is the SENSOR-BODY contract (like the retina size) — a room-scale
#        scene passes its own bounds/voxel; the field's physics is scale-free.
HAND_R = 40.0                  # mm — the hand's half-width: ONE body constant, the BEV BODY_HW's
#                                sibling. Occupied dilates by it (configuration space): a gap
#                                narrower than the hand is a wall FOR THE HAND, not for the eye.
_W_WALL = 300.0                # the BEV wall price — finite, so a sealed goal still names its cost
_W_UNK = 2.5                   # fog at a cost: the BEV crawl-fog price (reach has no pace to
#                                scale it — an arm explores the unseen at the same care)


class VoxelField:
    """The held voxel picture + the reach eikonal. `ingest()` per rectified frame (observation
    overwrites, holes leave the held state alone), `solve(goal)` relaxes τ from the goal,
    `reach(start)` reads τ + the streamline. All coordinates in camera-frame mm."""

    def __init__(self, volume=DESK):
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
        from scipy.ndimage import minimum_filter
        dmin = minimum_filter(np.where(np.isfinite(d), d, np.inf), size=3)
        zobs = dmin[v, u]
        seen = inb & np.isfinite(zobs)
        zobs = np.where(seen, zobs, 0.0)      # keep inf out of the arithmetic below
        # stereo noise grows ~z² (dz = z²·Δd/(f·B) at Δd ≈ 1 px) — the carve margin is the
        # geometry's own, not a magic floor
        margin = np.maximum(self.vox, (zobs * zobs) / max(f * baseline, 1e-6))
        free = seen & (self._ZZ < zobs - margin)
        # hysteresis, two bars of the same noise distribution (the IMU pattern): ONE point may
        # claim a surface, but erasing it takes seeing clearly BEYOND it (2×margin) — otherwise
        # ±1-step depth noise flickered ~6% of the surface occ↔free every frame. A removed
        # object still vanishes at once: the depth behind it jumps by far more than the margin.
        free &= (self.state != 2) | (self._ZZ < zobs - 2.0 * margin)
        self.state[free] = 1
        # splat the surface itself
        ys, xs = np.where(np.isfinite(d))
        if ys.size:
            z = d[ys, xs]
            x = (xs - cx) * z / f
            y = (ys - cy) * z / f
            ix = ((x - self.x0) / self.vox).astype(int)
            iy = ((y - self.y0) / self.vox).astype(int)
            iz = ((z - self.z0) / self.vox).astype(int)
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
        ix = int((p_mm[0] - self.x0) / self.vox)
        iy = int((p_mm[1] - self.y0) / self.vox)
        iz = int((p_mm[2] - self.z0) / self.vox)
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

    def reach(self, start_mm, max_steps: int = 400) -> dict:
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


ROOM = ((-1600.0, 1600.0), (-900.0, 800.0), (150.0, 3200.0), 50.0)
#        a room-scale preset for the demo: the same field, coarser voxel (the reach question is
#        then «пронести руку/предмет», not thread a finger)


def _demo(n: int = 8, goal=None, volume=DESK):
    """Live: build the scene's voxel picture from the parked camera, optionally solve a reach.
    Run: .venv/Scripts/python.exe -m process.voxel_field [room] [gx gy gz]"""
    from process.stereo_camera import StereoCamera
    vf = VoxelField(volume)
    with StereoCamera() as cam:
        if cam.Q is None:
            print("no calibration — run scripts/stereo_calib")
            return
        for i in range(n):
            L, R = cam.read_rectified()
            if L is None:
                continue
            depth, f, cx, cy, B = dense_depth(L, R, cam.Q)
            sh = vf.ingest(depth, f, cx, cy, B)
            print(f"frame {i}: free {sh['free']:.2f}  occ {sh['occ']:.3f}  unknown {sh['unknown']:.2f}")
    if goal is not None:
        import time
        t0 = time.time()
        vf.solve(goal)
        r = vf.reach((0.0, 0.5 * vf.y1, vf.z0 + 150.0))   # the hand enters low, before the camera
        print(f"solve {time.time() - t0:.2f}s  tau={r['tau']}  flow={r['flow']:.2f}  "
              f"worst={r['worst']:.0f}  path {len(r['path'])} pts")
    return vf


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    vol = ROOM if args and args[0] == "room" else DESK
    if args and args[0] == "room":
        args = args[1:]
    g = tuple(float(v) for v in args[:3]) if len(args) >= 3 else None
    _demo(goal=g, volume=vol)
