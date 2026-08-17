"""Isometric field view — the substrate's spatial understanding, drawn as a tilted field of tiles.

The affordance field (process/affordance_field.py) already holds everything: the BEV occupancy grid
(free / verge / occupied / UNKNOWN-fog), the eikonal arrival-time surface φ (the wave from the goal),
the movers raced into the future, the chosen descent streamline and the lane-change counterfactuals.
This renders it isometrically so an operator SEES what the wheel feels — oncoming traffic, lanes, a
red wall, the path it's taking — instead of reading a flat corner inset. Display-only: the substrate
never sees this (it perceives the POV camera); this is the mind's-eye readout.

One renderer, shared by the host painter and the server route (the flat BEV inset was drawn twice).
"""
from __future__ import annotations

import numpy as np
from utils.swallow import swallowed

# palette (dark theme, matches the viewer)
_BG      = (16, 18, 26)
_FOG     = (30, 33, 46)      # unknown — fog, not a wall
_GRASS   = (38, 58, 44)      # verge: passable, pricier
_ROAD    = (46, 50, 66)      # asphalt
_OCC_T   = (210, 78, 62)     # blocked block — top face
_OCC_S   = (128, 44, 36)     # blocked block — side face
_MOV_T   = (250, 186, 84)    # mover — top face
_MOV_S   = (176, 120, 44)    # mover — side face
_WAVE    = (120, 244, 212)   # eikonal isochrone / directional glow
_PATH    = (140, 244, 172)   # chosen descent
_LANE    = (128, 134, 152)   # lane-change counterfactuals
_EGO     = (236, 242, 252)


def render_field_iso(field, w: int = 560, h: int = 420) -> "np.ndarray | None":
    """An RGB uint8 (h, w, 3) isometric view of an AffordanceField, or None if it can't be read."""
    try:
        from PIL import Image, ImageDraw
        from process.affordance_field import NZ, NX, NB, Z_MAX, X_MAX
        phi = getattr(field, "amp", None)   # ⊗ носитель стал комплексным: рисуем АМПЛИТУДУ
        state = getattr(field, "state", None)
        if phi is None or state is None:
            return None
        phi = np.asarray(phi); state = np.asarray(state)
        road = getattr(field, "road", None)
        road = np.asarray(road) if road is not None else (state == 1)
        movers = list(getattr(field, "movers", []) or [])
        held = getattr(field, "_held", None)                 # the persistent picture (with the tail)
        cz, cx = Z_MAX / NZ, 2.0 * X_MAX / NX

        # tilted ground plane: z −NB(behind,bottom) -> NZ(far,top), perspective (near wide, far narrow)
        ground_y, top_y = h - 24.0, 70.0
        near_hw, far_hw = w * 0.47, w * 0.12
        cxp = w / 2.0

        def iso(z, x):
            t = (z + NB) / (NZ + NB)
            sy = ground_y - t * (ground_y - top_y)
            hw = near_hw + (far_hw - near_hw) * t
            return cxp + ((x - NX / 2.0) / (NX / 2.0)) * hw, sy

        def iso_up(z, x, lift):
            sx, sy = iso(z, x)
            return sx, sy - lift * (0.45 + 0.55 * (1 - (z + NB) / (NZ + NB)))

        reach = phi < 1e6
        pmax = float(phi[reach].max()) if reach.any() else 1.0
        pstep = pmax / 7.0 if pmax > 0 else 1.0

        img = Image.new("RGB", (w, h), _BG)
        d = ImageDraw.Draw(img, "RGBA")

        # ── ground cells, far -> near (painter's occlusion) ──
        for z in range(NZ - 1, -1, -1):
            for x in range(NX):
                s = int(state[z, x])
                if s == 2:
                    continue                         # blocked → raised block below
                if s == 0:
                    col = _FOG
                else:
                    col = _ROAD if road[z, x] else _GRASS
                    if reach[z, x]:                  # faint directional glow toward the goal
                        dt = 1.0 - phi[z, x] / max(pmax, 1e-6)
                        col = tuple(int(c + (wc - c) * 0.16 * dt) for c, wc in zip(col, _WAVE))
                d.polygon([iso(z, x), iso(z, x + 1), iso(z + 1, x + 1), iso(z + 1, x)],
                          fill=col + (255,), outline=(0, 0, 0, 60))
        # ── the TAIL — what already passed BEHIND the bumper, remembered not seen: the held
        # picture's rows [0:NB), drawn dimmer as their memory ages («часть уходит назад»)
        if held is not None:
            h_s, h_a = held
            for tz in range(NB):                     # tail row tz ↔ world z = tz − NB
                zdraw = tz - NB
                for x in range(NX):
                    s = int(h_s[tz, x])
                    if s == 0:
                        col = _FOG
                    else:
                        base = _ROAD if s == 3 else (_OCC_S if s == 2 else _GRASS)
                        fade = float(np.exp(-float(h_a[tz, x]) / 6.0))
                        col = tuple(int(f * (0.35 + 0.5 * fade)) for f in base)
                    d.polygon([iso(zdraw, x), iso(zdraw, x + 1),
                               iso(zdraw + 1, x + 1), iso(zdraw + 1, x)],
                              fill=col + (255,), outline=(0, 0, 0, 40))

        # ── the WAVE: arrival-time isochrones sweeping from the goal, confined to the road corridor ──
        for z in range(NZ - 1):
            for x in range(NX):
                if (reach[z, x] and reach[z + 1, x] and road[z, x] and road[z + 1, x]
                        and int(phi[z, x] // pstep) != int(phi[z + 1, x] // pstep)):
                    d.line([iso(z + 1, x), iso(z + 1, x + 1)], fill=_WAVE + (255,), width=3)

        # ── the centre double-solid divider (the viscous ridge the wave holds its lane against) ──
        line_bev = getattr(field, "_line_bev", None)
        if line_bev is not None:
            line_bev = np.asarray(line_bev)
            for z in range(NZ - 1):
                cols = np.where(line_bev[z])[0]
                if len(cols):
                    xm = float(cols.mean())
                    d.line([iso(z, xm), iso(z + 1, xm)], fill=(228, 202, 74, 220), width=2)

        # ── lane-change counterfactual ghosts, then the chosen descent (bright) ──
        # ⊙ Поле отдаёт план в ФИЗИЧЕСКИХ `(z, x)`, а рисуем мы по клеткам — перевод берётся у
        # самого поля (`cells`), единственного места, которому он позволен. Прежде здесь пары
        # читались как «строка, столбец» напрямую: пока план и приходил номерами, это работало, и
        # ровно поэтому номер расползался по читателям.
        try:
            for _off, pth in field.lane_paths(max_time_s=3.0):
                if len(pth) > 2:
                    d.line([iso(z, x) for z, x in field.cells(pth)], fill=_LANE + (150,), width=2)
        except Exception:
            swallowed()
        try:
            # the HELD intention to the goal, dim and STABLE — «траектория длиннее и не с
            # нуля»; the committed ~3s stays bright on top (what the wheel is buying now)
            traj_full = getattr(field, "intent", None) or field.trajectory(max_steps=96)
            if len(traj_full) > 1:
                d.line([iso(z, x) for z, x in field.cells(traj_full)],
                       fill=_PATH + (110,), width=2)
            traj = field.trajectory(max_time_s=3.0)
            if len(traj) > 1:
                d.line([iso(z, x) for z, x in field.cells(traj)],
                       fill=_PATH + (255,), width=4, joint="curve")
        except Exception:
            swallowed()

        # ── blocked runs as raised red walls, far -> near ──
        def block(zc, xc, wc_cells, topcol, sidecol, lift):
            b0, b1 = iso(zc, xc), iso(zc, xc + wc_cells)
            t0, t1 = iso_up(zc, xc, lift), iso_up(zc, xc + wc_cells, lift)
            t2, t3 = iso_up(zc + 1, xc + wc_cells, lift), iso_up(zc + 1, xc, lift)
            d.polygon([b0, b1, t1, t0], fill=sidecol + (255,))                       # front
            d.polygon([b1, iso(zc + 1, xc + wc_cells), t2, t1],
                      fill=tuple(int(c * 0.8) for c in sidecol) + (255,))            # side
            d.polygon([t0, t1, t2, t3], fill=topcol + (255,))                        # top

        for z in range(NZ - 1, -1, -1):
            x = 0
            while x < NX:
                if int(state[z, x]) == 2:
                    x2 = x
                    while x2 < NX and int(state[z, x2]) == 2:
                        x2 += 1
                    block(z, x, x2 - x, _OCC_T, _OCC_S, 20.0)
                    x = x2
                else:
                    x += 1

        # ── movers: now-block + raced-future ghost + velocity ──
        for mv in movers:
            try:
                z_u, x_hw, rad, vz, vx = (float(v) for v in mv[:5])
            except Exception:
                continue
            zb, xb = z_u / cz, (x_hw + X_MAX) / cx
            if not (0 <= zb < NZ and 0 <= xb < NX):
                continue
            tau = float(np.clip(phi[int(zb), int(xb)], 0.0, 6.0)) if reach[int(zb), int(xb)] else 1.5
            rc = max(1.0, rad / cx)
            block(zb - rc, xb - rc, 2 * rc, _MOV_T, _MOV_S, 16.0)
            gz, gx = (z_u + vz * tau) / cz, (x_hw + vx * tau + X_MAX) / cx
            if 0 <= gz < NZ and 0 <= gx < NX:
                d.polygon([iso_up(gz - rc, gx - rc, 16), iso_up(gz - rc, gx + rc, 16),
                           iso_up(gz + rc, gx + rc, 16), iso_up(gz + rc, gx - rc, 16)],
                          outline=_MOV_T + (220,), width=2)
                d.line([iso(zb, xb), iso(gz, gx)], fill=_MOV_T + (150,), width=2)

        # ── ego marker (self, near-centre) ──
        ex, ey = iso(0.4, NX / 2.0)
        d.polygon([(ex, ey - 12), (ex - 8, ey + 6), (ex + 8, ey + 6)], fill=_EGO + (255,))

        # ⊗ Здесь печатался `shed`, и это была ТРЕТЬЯ запись одного отношения (см. `eye_field`):
        # `shed = 1 − v_open/_sf` против `pedal = (v_open/_sf)² − 1`. Панель показывает то, ЧЕМ
        # субстрат действует, а не производную от неё форму.
        v_open = float(getattr(field, "v_open", 0.0)); pedal = float(getattr(field, "pedal", 0.0))
        d.text((10, 8), f"AFFORDANCE FIELD   v_open={v_open:.2f}   pedal={pedal:+.2f}   movers={len(movers)}",
               fill=(200, 208, 224, 255))
        return np.asarray(img, dtype=np.uint8)
    except Exception:
        return None
