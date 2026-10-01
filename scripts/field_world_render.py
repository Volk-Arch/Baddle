"""WHAT THE STANDING FIELD HOLDS — a video: each frame of a record (thin-tick replay, free gaze), the left eye's frame beside
the field's dense layer drawn in HEAD angles over the retina's whole half-field (a virtual parallel pinhole of 2·FIELD_HALF_DEG:
the right crescent beyond the left frame is on the canvas; every fine cell painted with the lightness and colour the FIELD holds
there — not the look). Green ring: the gaze. Output: <OUT>.mp4 (side by side) and <OUT>_f<k>.png stills; printed: the share of
frames whose field holds lightness beyond +45° of the head (the right crescent).
usage: RT_SET=tjunc0929_own [N_FRAMES=800] [W=960] OUT=media/field_world/tjunc .venv/Scripts/python.exe scratchpad/rebuild/field_world_render.py"""
import os
import sys

ROOT = r"C:\git\Baddle"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
from adapters.eye import FIELD_HALF_DEG, cell_dirs, focal_px, gaze_frac, parvo_eye  # noqa: E402
from api.runtime import Runtime  # noqa: E402
from utils.recording import open_set  # noqa: E402

rec = open_set(os.environ["RT_SET"], int(os.environ["N_FRAMES"]) if os.environ.get("N_FRAMES") else None)
OUT = os.environ.get("OUT", "media/field_world/" + rec.name)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
W = int(os.environ.get("W", "960"))
STILLS = {int(x) for x in os.environ.get("STILLS", "200,400,600").split(",")}


def to_rgb(img, law):
    a = np.asarray(img)[..., :3]
    planes = law["planes"] if "planes" in law else "RGB"
    return a[..., ::-1] if planes.upper().startswith("BGR") else a


def main():
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    vs = rt._stream()
    pe = parvo_eye()
    edge = np.asarray(pe._ang[1], dtype=float)
    sp = int(pe.spokes)
    step = 2.0 * np.pi / sp
    ex, _ey = cell_dirs(pe._ang[0], pe._alpha)                  # клетки поля от взгляда, рад
    crescent = []
    writer = None
    for i in range(rec.n):
        fk = rec.feed_kwargs(i)
        law = fk["law"]
        lim = rt._cerebellum.limit("lon")
        vs.body.reach = float(lim) / float(law["eye_h"]) if lim else None
        rec.drive(vs.body, i)
        vs._depth_law = law
        rt.wheel.live_frame(False, 0.0, law, rec.dt, parvo=False)
        frame = rec.frame(i)
        rt.feed_video_frame(frame, frame_right=fk["frame_right"], depth_law=law, dt=rec.dt, parvo=True)
        fld = rt.vision.field()
        if fld.lum is None or vs._eye is None:
            continue
        cam = to_rgb(frame, law)
        h0, w0 = cam.shape[:2]
        H = int(round(W * h0 / w0))
        fov = float(law["fov_deg"])
        f = focal_px(fov, W)
        fh = focal_px(2.0 * FIELD_HALF_DEG, W)                    # поле — в углах головы на всё полуполе сетчатки
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        tx, ty = np.arctan((xx - W * 0.5) / fh), np.arctan((H * 0.5 - yy) / fh)
        g = vs._eye
        crescent.append(bool((fld.lum.detach().cpu().numpy()[float(g[0]) + ex > np.radians(45.0)] > 0.0).any()))
        rx, ry = tx - float(g[0]), ty - float(g[1])
        ecc, ang = np.hypot(rx, ry), np.arctan2(ry, rx) % (2.0 * np.pi)
        ring = np.searchsorted(edge, ecc, side="right") - 1
        inside = (ring >= 0) & (ring < edge.size - 1)
        ring = np.clip(ring, 0, edge.size - 2)
        spoke = np.floor((ang + 0.5 * step) / step).astype(int) % sp
        L = fld.lum.detach().cpu().numpy().astype(np.float64)[ring, spoke]
        C = fld.col.detach().cpu().numpy()[ring, spoke]
        a, b = C.real.astype(np.float64), C.imag.astype(np.float64)
        S = 2.0 * L + 2.0 * b / 3.0
        rgb = np.stack([(S + a) / 2.0, (S - a) / 2.0, L - 2.0 * b / 3.0], axis=-1)
        rgb = np.clip(np.where(inside[..., None], rgb, 0.0), 0, 255).astype(np.uint8)
        camr = cv2.resize(cam, (W, H), interpolation=cv2.INTER_AREA)
        u, v = gaze_frac(g, (H, W), fov, -np.radians(float(law["toe"])))     # взгляд на кадре левого глаза — его законом
        both = np.concatenate([camr, rgb], axis=1)
        bgr = cv2.cvtColor(both, cv2.COLOR_RGB2BGR)
        cv2.circle(bgr, (int(round(u * W)), int(round(v * H))), max(3, int(f * np.tan(np.radians(2.5)))), (0, 220, 0), 1,
                   cv2.LINE_AA)
        cv2.circle(bgr, (W + int(round(W * 0.5 + fh * np.tan(float(g[0])))), int(round(H * 0.5 - fh * np.tan(float(g[1]))))),
                   max(3, int(fh * np.tan(np.radians(2.5)))), (0, 220, 0), 1, cv2.LINE_AA)
        cv2.putText(bgr, "left eye", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bgr, f"standing field, head angles +-{FIELD_HALF_DEG:.0f} deg, frame {i}", (W + 8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if writer is None:
            writer = cv2.VideoWriter(OUT + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / rec.dt, (2 * W, H))
        writer.write(bgr)
        if i in STILLS:
            cv2.imwrite(f"{OUT}_f{i:04d}.png", bgr)
        if i % 100 == 0:
            print(f"  frame {i}/{rec.n}", flush=True)
    if writer is not None:
        writer.release()
    print("wrote", OUT + ".mp4")
    print(f"frames whose field holds lightness beyond +45° of the head (the right crescent): "
          f"{np.mean(crescent) if crescent else float('nan'):.2f} of {len(crescent)}")


if __name__ == "__main__":
    main()
