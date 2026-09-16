"""place_album_render — КУДА СМОТРЕЛ И ЧТО ЗАПОМНИЛ: картинка, не гейт (Игорь 09-15).

Переигрывает два круга записи тем же путём, что судья, и на каждом кадре снимает фовею (куда глаз смотрел) и место
(в какой яме тело, узнана ли). Потом рисует: для каждой ямы — кадр, где она была вырыта на первом круге (фовея обведена),
рядом кадр, где второй круг её УЗНАЛ (или пусто, если не узнал); внизу — след взгляда по кругу на одном кадре
(точки фовей) и доля кадров по кольцам эксцентриситета. Это прибор-показ: он ничего не меняет и ничего не судит.
Run: PYTHONIOENCODING=utf-8 RT_SET=carla_live20 .venv/Scripts/python.exe scripts/place_album_render.py [OUT_DIR]
Выход: OUT_DIR/album_places.png · OUT_DIR/album_gaze.png · OUT_DIR/album.txt
"""
from __future__ import annotations
import os
import sys
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("RT_SET", "carla_live20")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import numpy as np


def main() -> int:
    from PIL import Image, ImageDraw
    from scripts.lived_record_probe import open_set
    from utils.recording import POSE_COLS
    from api.runtime import Runtime
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "media", "album")
    os.makedirs(out_dir, exist_ok=True)
    rec = open_set()
    P = rec.poses
    ilap = POSE_COLS.index("lap")
    laps = P[:, ilap].astype(int)
    end2 = int(np.flatnonzero(laps >= 2)[0]) if (laps >= 2).any() else min(rec.n, 2 * (rec.n // 3))
    times = rec.t[:rec.n] if rec.t is not None else np.arange(rec.n) * rec.dt
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    fov, place, known = [], [], []
    for i in range(end2):
        fk = rec.feed_kwargs(i)
        vs = rt._video_stream
        if vs is not None:
            rec.drive(vs.body, i)
        rt.feed_video_frame(rec.frame(i), frame_right=fk.get("frame_right"), depth_law=fk.get("law"), dt=rec.dt, parvo=True)
        vs = rt._video_stream
        f = vs._last_fovea if vs is not None else None
        fov.append((f["cx"], f["cy"], f["r"]) if f else (np.nan, np.nan, np.nan))
        place.append(rt.place._place_cur if rt.place._place_cur is not None else -1)
        known.append(bool(rt.place._place_known))
        if i % 400 == 0:
            print(f"  кадр {i}/{end2} · место {rt.place._place_cur}", flush=True)
    place = np.asarray(place); known = np.asarray(known); fov = np.asarray(fov, dtype=float)
    # первый кадр каждой ямы на круге 1 и первый кадр её узнавания на круге 2
    first_dig, first_rec = {}, {}
    for i in range(end2):
        w = int(place[i])
        if w < 0:
            continue
        if laps[i] == 0 and w not in first_dig:
            first_dig[w] = i
        if laps[i] >= 1 and known[i] and w in first_dig and w not in first_rec:
            first_rec[w] = i
    H, W = rec.frame(0).shape[:2]
    th = 240
    tw = int(W * th / H)
    rows = sorted(first_dig)
    canvas = Image.new("RGB", (2 * tw + 30, len(rows) * (th + 24) + 10), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)

    def tile(i, y, x, title):
        im = Image.fromarray(np.ascontiguousarray(rec.frame(i)[..., :3])).resize((tw, th))
        d = ImageDraw.Draw(im)
        cx, cy, r = fov[i]
        if np.isfinite(cx):
            R = max(6, int(r * min(tw, th)))
            d.ellipse([cx * tw - R, cy * th - R, cx * tw + R, cy * th + R], outline=(255, 220, 40), width=3)
        canvas.paste(im, (x, y))
        draw.text((x + 4, y + th + 4), title, fill=(230, 230, 230))

    lines = []
    for k, w in enumerate(rows):
        y = 10 + k * (th + 24)
        i0 = first_dig[w]
        tile(i0, y, 10, f"яма p{w}: вырыта на круге 1, кадр {i0}, t {times[i0]:.1f} с")
        if w in first_rec:
            i1 = first_rec[w]
            tile(i1, y, tw + 20, f"узнана на круге 2, кадр {i1}, t {times[i1]:.1f} с")
            lines.append(f"p{w}: dug {i0} → recognised {i1} (+{times[i1] - times[i0]:.0f} s)")
        else:
            draw.text((tw + 24, y + th // 2), "на втором круге не узнана", fill=(220, 90, 90))
            lines.append(f"p{w}: dug {i0} → not recognised on lap 2")
    canvas.save(os.path.join(out_dir, "album_places.png"))
    # след взгляда: все фовеи круга 1 на одном кадре ⊕ доля по кольцам
    base = Image.fromarray(np.ascontiguousarray(rec.frame(end2 // 3)[..., :3])).convert("RGB")
    d = ImageDraw.Draw(base)
    m = laps[:end2] == 0
    for cx, cy, r in fov[m]:
        if np.isfinite(cx):
            d.ellipse([cx * W - 3, cy * H - 3, cx * W + 3, cy * H + 3], fill=(255, 220, 40))
    base.save(os.path.join(out_dir, "album_gaze.png"))
    ecc = np.hypot((fov[m, 0] - 0.5) * W, (fov[m, 1] - 0.5) * H) / (0.5 * H)
    ecc = ecc[np.isfinite(ecc)]
    bands = [(0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 9.0)]
    shares = [float(((ecc >= a) & (ecc < b)).mean()) for a, b in bands]
    txt = [f"{rec.name}: кадров {end2} · мест {len(rows)} · узнано на круге 2: {len(first_rec)} из {len(rows)}",
           "взгляд на круге 1 по эксцентриситету (доли полукадра): " + " · ".join(f"{a}…{b}: {s:.0%}" for (a, b), s in zip(bands, shares)),
           *lines]
    with open(os.path.join(out_dir, "album.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(txt) + "\n")
    print("\n".join(txt))
    print(f"→ {out_dir}/album_places.png · album_gaze.png")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    code = main()
    os._exit(code)
