"""Drive ring — shared-memory protocol host (`world/carla_host`) ↔ substrate; numpy only (the host has no torch).
Host publishes every frame pair; the substrate samples the latest at its pace, writes motor (zero-order hold).
Frames wait for nobody, except in the judge's world (`waits`): the next tick renders after the eye took the last.
Layout (8-aligned f64 — an aligned 8-byte store is atomic on x86-64; seqlock slots): header · ctrl · hits ring ·
K meta slots · 2 pair slots (one tick's left ⊕ right, `PLANES`; the input is a pair, no mono mode) · 2 JPEG slots.
"""
from __future__ import annotations

import numpy as np

_ALIGN = 8


def _al(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


RING_SLOTS = 4
#: плоскости кадра — как отдаёт движок; закон источника объявляет их глазу
PLANES = "BGRA"

# ── header cells ─────────────────────────────────────────────────────────────
H_MAGIC = 0; H_WRITE_IDX = 1; H_READY = 4    # ячейки 2, 3 и 6 свободны
H_DL_FOV = 5; H_DL_EYE_H = 7; H_DL_BASE = 8                   # закон источника; высота глаза — анатомия, раз
H_DL_TOE = 9                                                  # разворот наружу, град (левый −, правый +); 0 — параллельны
# REAR…G: 0 — не объявлено
H_DL_REAR = 10                                                # глаза обернувшейся головы — на столько за глазами, м
H_DL_NECK = 11                                                # полная тяга шеи, рад/с
H_DL_HALF = 12                                                # полуширина кузова, м
H_DL_FRONT = 13                                               # перёд кузова — на столько впереди глаз, м
H_DL_G = 14                                                   # тяжесть мира, м/с²
H_DL_HANDS = 15                                               # руки на органах управления: 1 — своя команда ведёт мир
_HEADER_N = 16
_MAGIC = 47821.0  # 0xBADD

# ── ctrl cells (субстрат → мир) ──────────────────────────────────────────────
C_STEER = 1; C_THROTTLE = 2; C_STOP = 3; C_HEARTBEAT = 4        # 0 свободна
C_FOVEA_CX = 5; C_FOVEA_CY = 6; C_FOVEA_R = 7      # взгляд, которым владеет тонкий тик
C_VIEW_WANTED = 8
C_TAKEN = 9                                         # кадр (seq), который взял глаз: мир судьи рендерит следующий после него
C_NECK = 10                                         # тяга шеи −1…1 (вправо +)
_CTRL_N = 16

_HITS_CAP = 64
#: Касания — битами порознь; краска и бордюр — судье (бордюр тело чувствует само — вертикалью отолита).
HIT_STATIC = 1; HIT_KERB = 2; HIT_VEHICLE = 4; HIT_PAINT = 8; HIT_WALKER = 16
HIT_TOUCH = HIT_STATIC | HIT_VEHICLE | HIT_WALKER

# ── ready JPEG (host → server) ───────────────────────────────────────────────
_JPEG_CAP = 3 * 1024 * 1024        # кадр 3584×2016 q72 — до ~1.4 МБ; больший зритель теряет

# ── slot meta cells ──────────────────────────────────────────────────────────
S_SIM_TIME = 0; S_SPEED = 1        # `S_SPEED` — только судье
S_G_LAT = 2; S_G_LON = 3           # м/с², отолиты
S_YAW = 4                          # рыскание, рад/с (гироскоп)
S_PITCH = 6                        # тангаж, рад/с (гироскоп), нос вверх +   (5 свободна)
S_POSE_PITCH = 7; S_POSE_ROLL = 15  # град. — только судье
S_NECK = 10                        # рад (вправо +)
S_G_VERT = 11                      # м/с², отолит по вертикали (саккулус): тяжесть ⊕ толчок снизу   (14 свободна)
S_STEER = 8; S_THROTTLE = 9        # применённый акт тика; телу — лишь когда руки объявлены
_META_N = 16


class DriveRing:
    """Both ends of the protocol, one layout: host writes frames, server reads; ctrl flows back."""

    def __init__(self, shm, w: int, h: int):
        """`w × h` — кадр глаза."""
        self.shm = shm
        self.w, self.h, self.K = int(w), int(h), RING_SLOTS
        K = self.K
        ret_n = h * w * len(PLANES)
        off = 0
        self._o_header = off; off += _al(_HEADER_N * 8)
        self._o_ctrl = off; off += _al(_CTRL_N * 8)
        self._o_hits = off; off += _al((2 + _HITS_CAP * 2) * 8)
        self._o_slot = off
        self._slot_meta = _al((1 + _META_N) * 8)          # seq_head + meta
        o = self._slot_meta
        self._so_tail = o; o += 8
        self._slot_bytes = _al(o)
        off += self._slot_bytes * K
        # pair ring (2 slots): hdr f64[4] (seq_head, sim_time) + left + right + tail
        self._o_right = off
        ro = _al(4 * 8)
        self._ro_left = ro; ro += _al(ret_n)
        self._ro_right = ro; ro += _al(ret_n)
        self._ro_tail = ro; ro += 8
        self._right_bytes = _al(ro)
        off += self._right_bytes * 2
        # JPEG double buffer: 2 × [seq, len, bytes]
        self._o_jpg = off
        self._jpg_slot_bytes = _al(2 * 8 + _JPEG_CAP)
        off += self._jpg_slot_bytes * 2
        self.total_bytes = off
        if shm is not None:
            self._attach()

    # numpy views — drop them (close()) before shm.close()
    def _attach(self) -> None:
        buf = self.shm.buf
        f8 = lambda o, n: np.frombuffer(buf, np.float64, n, offset=o)
        self.header = f8(self._o_header, _HEADER_N)
        self.ctrl = f8(self._o_ctrl, _CTRL_N)
        self.hits = f8(self._o_hits, 2 + _HITS_CAP * 2)
        h, w = self.h, self.w
        self._slots = []
        for i in range(self.K):
            b = self._o_slot + i * self._slot_bytes
            self._slots.append({
                "seq": f8(b, 1), "meta": f8(b + 8, _META_N),
                "tail": f8(b + self._so_tail, 1),
            })
        self._rights = []
        for i in range(2):
            b = self._o_right + i * self._right_bytes
            self._rights.append({
                "hdr": f8(b, 4),   # [seq_head, sim_time, pad, pad]
                "left": np.frombuffer(buf, np.uint8, h * w * len(PLANES), offset=b + self._ro_left).reshape(h, w, len(PLANES)),
                "right": np.frombuffer(buf, np.uint8, h * w * len(PLANES), offset=b + self._ro_right).reshape(h, w, len(PLANES)),
                "tail": f8(b + self._ro_tail, 1),
            })
        self._jpgs = []
        for i in range(2):
            b = self._o_jpg + i * self._jpg_slot_bytes
            self._jpgs.append({
                "hdr": f8(b, 2),   # [seq, len]
                "buf": np.frombuffer(buf, np.uint8, _JPEG_CAP, offset=b + 16),
            })

    def close(self) -> None:
        """Release the numpy views so SharedMemory.close() can unmap."""
        self.header = self.ctrl = self.hits = None
        self._slots = []; self._rights = []
        self._jpgs = []

    # ── host side ────────────────────────────────────────────────────────────
    def init_header(self, depth_law: dict) -> None:
        hd = self.header
        hd[H_MAGIC] = _MAGIC
        hd[H_WRITE_IDX] = -1.0
        hd[H_DL_FOV] = float(depth_law["fov_deg"])
        hd[H_DL_EYE_H] = float(depth_law["eye_h"])
        hd[H_DL_BASE] = float(depth_law["baseline"])
        hd[H_DL_TOE] = float(depth_law["toe"]) if "toe" in depth_law else 0.0
        hd[H_DL_NECK] = float(depth_law["neck_rate"]) if "neck_rate" in depth_law else 0.0
        hd[H_DL_HALF] = float(depth_law["half"]) if "half" in depth_law else 0.0
        hd[H_DL_REAR] = float(depth_law["rear"]) if "rear" in depth_law else 0.0
        hd[H_DL_FRONT] = float(depth_law["front"]) if "front" in depth_law else 0.0
        hd[H_DL_G] = float(depth_law["gravity"]) if "gravity" in depth_law else 0.0
        hd[H_DL_HANDS] = float(depth_law["hands"]) if "hands" in depth_law else 0.0
        hd[H_READY] = 1.0

    def publish(self, ctr: int, meta: "np.ndarray") -> None:
        """Tick meta into the NEXT slot, then advance write_idx; the seqlock catches a K-laps-behind reader."""
        s = self._slots[(int(self.header[H_WRITE_IDX]) + 1) % self.K]
        s["seq"][0] = 0.0                                   # invalid while writing
        s["meta"][:len(meta)] = meta
        s["tail"][0] = float(ctr)
        s["seq"][0] = float(ctr)                            # valid — head last
        self.header[H_WRITE_IDX] = (int(self.header[H_WRITE_IDX]) + 1) % self.K

    def publish_pair(self, left, right, ctr: int, sim_time: float) -> None:
        r = self._rights[ctr % 2]
        r["hdr"][0] = 0.0
        r["hdr"][1] = sim_time
        r["left"][:] = left; r["right"][:] = right
        r["tail"][0] = float(ctr); r["hdr"][0] = float(ctr)

    def push_hit(self, kinds: int, speed: float) -> None:
        head = int(self.hits[0])
        i = head % _HITS_CAP
        self.hits[2 + i * 2] = float(kinds); self.hits[3 + i * 2] = float(speed)
        self.hits[0] = float(head + 1)                      # count last — reader sees complete rows

    def read_ctrl(self) -> "tuple[float, float, bool]":
        c = self.ctrl
        return float(c[C_STEER]), float(c[C_THROTTLE]), bool(c[C_STOP])

    def taken(self) -> int:
        return int(self.ctrl[C_TAKEN])

    # ── server side ──────────────────────────────────────────────────────────
    def ready(self) -> bool:
        return self.header is not None and self.header[H_MAGIC] == _MAGIC and self.header[H_READY] == 1.0

    def depth_law(self, meta=None) -> dict:
        """Закон источника: оптика и анатомия из заголовка, тело — из меты кадра; руль и педаль — телу, лишь когда руки на
        них объявлены (сцепка звеньев с органами управления — конфигурация тела, как шея); необъявленное не подставляется."""
        hd = self.header
        law = {"fov_deg": float(hd[H_DL_FOV]),
               "eye_h": float(hd[H_DL_EYE_H]), "baseline": float(hd[H_DL_BASE]), "planes": PLANES}
        law["toe"] = float(hd[H_DL_TOE])
        if float(hd[H_DL_HALF]) > 0.0:
            law["half"] = float(hd[H_DL_HALF])
        if float(hd[H_DL_REAR]) > 0.0:
            law["rear"] = float(hd[H_DL_REAR])
        if float(hd[H_DL_FRONT]) > 0.0:
            law["front"] = float(hd[H_DL_FRONT])
        if float(hd[H_DL_G]) > 0.0:
            law["gravity"] = float(hd[H_DL_G])
        if meta is not None:
            law["g_lat"] = float(meta[S_G_LAT])
            law["g_lon"] = float(meta[S_G_LON])
            law["yaw_rate"] = float(meta[S_YAW])
            law["pitch_rate"] = float(meta[S_PITCH])
            law["g_vert"] = float(meta[S_G_VERT])
            law["t"] = float(meta[S_SIM_TIME])          # время мира кадра (`Body.take(at)`)
            if float(hd[H_DL_HANDS]) > 0.0:
                law["steer"] = float(meta[S_STEER])
                law["throttle"] = float(meta[S_THROTTLE])
            if float(hd[H_DL_NECK]) > 0.0:
                law["neck"] = float(meta[S_NECK])
        return law

    def latest(self, after: int) -> "dict | None":
        """Last complete slot newer than `after` (seqlock) → {seq, meta}; None if none newer."""
        for _ in range(4):
            idx = int(self.header[H_WRITE_IDX])
            if idx < 0:
                return None
            s = self._slots[idx]
            seq = float(s["seq"][0])
            if seq <= 0.0:
                continue
            if seq <= float(after):
                return None
            out = {"seq": int(seq), "meta": s["meta"].copy()}
            if float(s["tail"][0]) == seq and float(s["seq"][0]) == seq:
                return out
        return None

    def latest_right(self, after: int, copy: bool) -> "dict | None":
        """Newest complete pair newer than `after` → {seq, sim_time, left, right}; `copy` False — in place: a world that
        waits for the eye rewrites this slot only two ticks later."""
        if not self._rights:
            return None
        best = None
        for r in self._rights:
            seq = float(r["hdr"][0])
            if seq <= 0.0:
                continue
            if best is None or seq > float(best["hdr"][0]):
                best = r
        if best is None:
            return None
        seq = float(best["hdr"][0])
        if seq <= float(after):
            return None
        out = {"seq": int(seq), "sim_time": float(best["hdr"][1]),
               "left": best["left"].copy() if copy else best["left"], "right": best["right"].copy() if copy else best["right"]}
        return out if float(best["tail"][0]) == seq and float(best["hdr"][0]) == seq else None

    def hits_since(self, last_head: int) -> "tuple[int, bool, float, int]":
        """→ (new_head, touch — касание тела, max_speed — судье, OR-kinds)."""
        head = int(self.hits[0])
        if head <= last_head:
            return head, False, 0.0, 0
        first = max(last_head, head - _HITS_CAP)            # ring overwrote anything older
        kinds, speed = 0, 0.0
        for c in range(first, head):
            i = c % _HITS_CAP
            kinds |= int(self.hits[2 + i * 2]); speed = max(speed, float(self.hits[3 + i * 2]))
        return head, bool(kinds & HIT_TOUCH), speed, kinds

    def write_motor(self, steer: float, throttle: float, neck: float) -> None:
        c = self.ctrl
        c[C_STEER] = float(steer); c[C_THROTTLE] = float(throttle); c[C_NECK] = float(neck)

    def heartbeat(self) -> None:
        import time
        self.ctrl[C_HEARTBEAT] = time.time()

    def mark_taken(self, seq: int) -> None:
        self.ctrl[C_TAKEN] = float(seq)

    def request_stop(self) -> None:
        self.ctrl[C_STOP] = 1.0

    def write_fovea(self, cx: float, cy: float, r: float) -> None:
        c = self.ctrl
        if c is None:
            return
        c[C_FOVEA_CX] = float(cx); c[C_FOVEA_CY] = float(cy); c[C_FOVEA_R] = float(r)

    def set_view_wanted(self) -> None:
        import time
        if self.ctrl is None:                  # session already shut down
            return
        self.ctrl[C_VIEW_WANTED] = time.time()

    # ── host side (viewer) ───────────────────────────────────────────────────
    def view_wanted(self, within_s: float = 2.0) -> bool:
        import time
        return (time.time() - float(self.ctrl[C_VIEW_WANTED])) < within_s

    def read_fovea(self) -> "tuple[float, float, float]":
        c = self.ctrl
        return float(c[C_FOVEA_CX]), float(c[C_FOVEA_CY]), float(c[C_FOVEA_R])

    def write_jpeg(self, data: bytes) -> None:
        if len(data) > _JPEG_CAP:
            return
        # the reader takes the higher seq — write the other slot
        seq = max(float(self._jpgs[0]["hdr"][0]), float(self._jpgs[1]["hdr"][0])) + 1.0
        s = self._jpgs[int(seq) % 2]
        s["hdr"][0] = 0.0
        s["buf"][:len(data)] = np.frombuffer(data, np.uint8)
        s["hdr"][1] = float(len(data))
        s["hdr"][0] = seq

    def read_jpeg(self) -> "bytes | None":
        if not self._jpgs:
            return None
        a, b = self._jpgs
        s = a if float(a["hdr"][0]) >= float(b["hdr"][0]) else b
        seq = float(s["hdr"][0]); n = int(s["hdr"][1])
        if seq <= 0.0 or n <= 0:
            return None
        data = bytes(s["buf"][:n])
        return data if float(s["hdr"][0]) == seq else None


# ── the viewer painter (host side) ───────────────────────────────────────────

def _draw_pov(frame, fovea, quality: int = 72, planes: str = "RGB") -> bytes:
    """Frame → JPEG with the fovea ring; `fovea` = (cx, cy, r), frame fractions (r ≤ 0 — no ring)."""
    import io
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame if planes == "RGB" else np.ascontiguousarray(frame[..., [planes.index(c) for c in "RGB"]]))
    d = ImageDraw.Draw(img)
    cx, cy, r = fovea
    if r > 0:
        cxp, cyp = cx * img.width, cy * img.height
        rp = r * min(img.width, img.height)
        d.ellipse([cxp - rp, cyp - rp, cxp + rp, cyp + rp], outline=(70, 224, 138), width=2)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _viewer_loop(ring: DriveRing, shared: dict, stop_evt) -> None:
    """Host encode thread: while watched, every fresh frame → JPEG buffer."""
    import time
    last_ctr = -1
    while not stop_evt.is_set():
        if not ring.view_wanted():
            time.sleep(0.10)
            continue
        frame = shared["frame"]
        ctr = shared["ctr"]                         # кадр пишется раньше номера
        if frame is None or ctr is None or ctr == last_ctr:
            time.sleep(0.004)
            continue
        try:
            ring.write_jpeg(_draw_pov(frame, ring.read_fovea(), planes=PLANES))
            last_ctr = ctr
        except Exception:
            time.sleep(0.05)
            continue


def _meta_from(world, sim_time: float) -> "np.ndarray":
    m = np.zeros(_META_N)
    m[S_SIM_TIME] = sim_time
    m[S_SPEED] = float(world.speed)
    # факты тела едут тем же кадром, что картинка
    m[S_G_LAT] = float(world.g_lat)
    m[S_G_LON] = float(world.g_lon)
    m[S_YAW] = float(world.yaw_rate)
    m[S_PITCH] = float(world.pitch_rate)
    m[S_POSE_PITCH] = float(world.pose_pitch)
    m[S_POSE_ROLL] = float(world.pose_roll)
    m[S_STEER] = float(world.steer)
    m[S_THROTTLE] = float(world.throttle)
    m[S_NECK] = float(world.neck)
    m[S_G_VERT] = float(world.g_vert)
    return m
