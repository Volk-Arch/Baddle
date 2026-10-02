"""WHAT THE STANDING FIELD HOLDS — a video: each frame of a record (thin-tick replay, free gaze), the left eye's frame beside
the field's dense layer drawn in HEAD angles over the retina's whole half-field, LINEARLY in angle (equidistant: a degree is
the same number of pixels everywhere and the retina's disk is a disk; the right crescent beyond the left frame is on the canvas;
every fine cell painted with the lightness and colour the FIELD holds there — not the look). Green ring: the fovea (2.5°). Top
left of the field panel: the fovea's inset, ±ZOOM° (default 6) around the gaze — the left camera beside the field. Output: <OUT>.mp4 (side by side) and <OUT>_f<k>.png stills; printed: the share of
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
from adapters.eye import FIELD_HALF_DEG, cell_dirs, eye_cams, focal_px, gaze_frac, optics_of, parvo_eye  # noqa: E402
from api.runtime import Runtime  # noqa: E402
from utils.recording import open_set  # noqa: E402

rec = open_set(os.environ["RT_SET"], int(os.environ["N_FRAMES"]) if os.environ.get("N_FRAMES") else None)
OUT = os.environ.get("OUT", "media/field_world/" + rec.name)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
W = int(os.environ.get("W", "960"))
STILLS = {int(x) for x in os.environ.get("STILLS", "200,400,600").split(",")}
ZOOM = float(os.environ.get("ZOOM", "6"))                          # полуширина вставки фовеи, град
ZPX = int(os.environ.get("ZPX", "200"))                            # её сторона, точек


def to_rgb(img, law):
    a = np.asarray(img)[..., :3]
    planes = law["planes"] if "planes" in law else "RGB"
    return a[..., ::-1] if planes.upper().startswith("BGR") else a


def cells(fld, tx, ty, g, edge, sp, step):
    """Лучи головы (tx, ty; рад) → цвет плотного слоя поля, каким он держит их (клетки сетчатки от взгляда `g`), и внутри ли."""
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
    return np.clip(np.where(inside[..., None], rgb, 0.0), 0, 255).astype(np.uint8)


def camera_at(cam, tx, ty, fov, left, lens):
    """Лучи головы → точки кадра левого глаза его законом (`gaze_frac`, векторно); вне кадра — чёрное."""
    h, w = cam.shape[:2]
    u, v = gaze_frac((tx, ty), (h, w), fov, left, lens)
    u, v = u * w, v * h
    ok = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    out = cam[np.clip(v, 0, h - 1).astype(int), np.clip(u, 0, w - 1).astype(int)]
    return np.where(ok[..., None], out, 0).astype(np.uint8)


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
        opt = optics_of(law)
        left = eye_cams(opt["toe_deg"], opt["tilt_deg"], opt["roll_deg"])[0]           # камера левого глаза — законом источника
        dpx = W / (2.0 * FIELD_HALF_DEG)                          # поле — в углах головы, линейно: точек на градус
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        tx, ty = np.radians((xx - W * 0.5) / dpx), np.radians((H * 0.5 - yy) / dpx)
        g = vs._eye
        crescent.append(bool((fld.lum.detach().cpu().numpy()[float(g[0]) + ex > np.radians(45.0)] > 0.0).any()))
        rgb = cells(fld, tx, ty, g, edge, sp, step)
        # ВСТАВКА ФОВЕИ: ±ZOOM° вокруг взгляда — кадр левого глаза и поле рядом, одним масштабом
        zy, zx = np.mgrid[0:ZPX, 0:ZPX].astype(np.float64)
        ztx = float(g[0]) + np.radians((zx - ZPX * 0.5) * 2.0 * ZOOM / ZPX)
        zty = float(g[1]) + np.radians((ZPX * 0.5 - zy) * 2.0 * ZOOM / ZPX)
        zc = camera_at(cam, ztx, zty, fov, left, opt["lens"])
        zf = cells(fld, ztx, zty, g, edge, sp, step)
        r2 = int(round(2.5 * ZPX / (2.0 * ZOOM)))
        for z_ in (zc, zf):
            cv2.circle(z_, (ZPX // 2, ZPX // 2), r2, (0, 220, 0), 1, cv2.LINE_AA)
        rgb[0:ZPX, 0:ZPX] = zc
        rgb[0:ZPX, ZPX + 4:2 * ZPX + 4] = zf
        camr = cv2.resize(cam, (W, H), interpolation=cv2.INTER_AREA)
        u, v = gaze_frac(g, (H, W), fov, left, opt["lens"])                  # взгляд на кадре левого глаза — его законом
        both = np.concatenate([camr, rgb], axis=1)
        bgr = cv2.cvtColor(both, cv2.COLOR_RGB2BGR)
        cv2.circle(bgr, (int(round(u * W)), int(round(v * H))), max(3, int(f * np.tan(np.radians(2.5)))), (0, 220, 0), 1,
                   cv2.LINE_AA)
        cv2.circle(bgr, (W + int(round(W * 0.5 + np.degrees(float(g[0])) * dpx)), int(round(H * 0.5 - np.degrees(float(g[1])) * dpx))),
                   max(3, int(round(2.5 * dpx))), (0, 220, 0), 1, cv2.LINE_AA)
        cv2.putText(bgr, "left eye", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bgr, f"camera | field, +-{ZOOM:.0f} deg at the gaze", (W + 4, ZPX + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bgr, f"standing field, head angles +-{FIELD_HALF_DEG:.0f} deg linear, frame {i}", (W + 2 * ZPX + 16, 22),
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
