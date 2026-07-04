"""Free-run world HOST — the world lives in its OWN process (Igor's cadence principle: the viewer's
FPS is not the decision rate). The host steps physics by WALL time continuously, renders at a fixed
~30fps, and publishes every frame into a shared-memory ring; the substrate (in the server process)
samples the LATEST frame at its own pace and writes motor commands into a control block. The world
executes the last command until a new one lands — zero-order hold, the way a human holds the wheel
between decisions. Frames wait for nobody (a real camera), motor latency is real.

The lockstep loop (process/drive_runner.DriveRun) REMAINS the probe/fast-forward harness — seeded
runs stay deterministic there. This host is the live shape.

Process contract: the server spawns `python -m process.drive_host <shm_name> <cfg-json>` via
subprocess (NOT multiprocessing — a spawn child re-imports the parent's __main__, i.e. the whole
Flask server). This module imports numpy only; DriveWorld loads inside host_main. The child exits
on the ctrl STOP flag, or on its own when the server's heartbeat goes stale (orphan protection).

Shared-memory layout (one block, all offsets 8-aligned, all scalars f64 — an aligned 8-byte store
is atomic on x86-64, and every slot is seqlock-guarded anyway):

  header f64[24]   magic · geometry (w,h,S,K) · eyes/right_every · fps · write_idx (last COMPLETE
                   slot) · frame_ctr · host fps EMA · ready/error flags · depth_law numbers
  ctrl   f64[8]    motor seq/steer/throttle · stop flag · server heartbeat (wall ts)
  hits   f64[2+64*2]  crash-event ring: head counter + 64×(kinds, impact_speed) — the world's
                   take_hits() latch is read by the HOST every frame and queued here, so a slow
                   sampler misses nothing (it ORs kinds / maxes speed since its last read)
  slot×K           seq_head · meta f64[32] (sim_time, nav, telemetry) · retina u8 · depth f32 ·
                   semantic u8 · frame_hi u8 · seq_tail   (writer never touches write_idx's slot)
  right×2          eyes mode: a self-consistent stereo PAIR (left+right retina of the SAME pose,
                   + semantic) published every right_every-th frame on its own tiny seqlock ring
"""
from __future__ import annotations

import numpy as np

_ALIGN = 8


def _al(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


# ── header cells ─────────────────────────────────────────────────────────────
H_MAGIC = 0; H_W = 1; H_H = 2; H_S = 3; H_K = 4; H_EYES = 5; H_RIGHT_EVERY = 6
H_FPS_TARGET = 7; H_WRITE_IDX = 8; H_FRAME_CTR = 9; H_FPS_EMA = 10
H_READY = 11; H_ERROR = 12
H_DL_SCALE = 13; H_DL_V = 14; H_DL_HWA = 15; H_DL_HWB = 16
_HEADER_N = 24
_MAGIC = 47821.0  # 0xBADD

# ── ctrl cells ───────────────────────────────────────────────────────────────
C_SEQ = 0; C_STEER = 1; C_THROTTLE = 2; C_STOP = 3; C_HEARTBEAT = 4
_CTRL_N = 8

_HITS_CAP = 64

# ── slot meta cells ──────────────────────────────────────────────────────────
S_SEQ = 0; S_SIM_TIME = 1; S_NAV = 2; S_OFFROAD = 3; S_SPEED = 4; S_WHEEL = 5
S_CARX = 6; S_FRAC = 7; S_LAP = 8; S_LAP_CLOCK = 9; S_LAST_LAP = 10
S_BEST_LAP = 11; S_LAP_CRASHES = 12; S_LAP_REDS = 13; S_LAST_LAP_CRASHES = 14
S_LAST_LAP_REDS = 15; S_LIGHT_DIST = 16; S_LIGHT_COLOR = 17
_META_N = 32

_LIGHT_ENUM = {"green": 0.0, "red": 1.0}
_LIGHT_NAME = {0.0: "green", 1.0: "red"}


class DriveRing:
    """Both ends of the shared-memory protocol — the host WRITES, the server READS; the ctrl block
    flows the other way. One class so the layout lives in exactly one place."""

    def __init__(self, shm, w: int, h: int, S: int, K: int = 4, eyes: bool = False):
        self.shm = shm
        self.w, self.h, self.S, self.K, self.eyes = int(w), int(h), int(S), int(K), bool(eyes)
        hi_n = (S * h) * (S * w) * 3
        ret_n, dep_n, sem_n = h * w * 3, h * w * 4, h * w
        off = 0
        self._o_header = off; off += _al(_HEADER_N * 8)
        self._o_ctrl = off; off += _al(_CTRL_N * 8)
        self._o_hits = off; off += _al((2 + _HITS_CAP * 2) * 8)
        self._o_slot = off
        self._slot_meta = _al((1 + _META_N) * 8)          # seq_head + meta
        o = self._slot_meta
        self._so_ret = o; o += _al(ret_n)
        self._so_dep = o; o += _al(dep_n)
        self._so_sem = o; o += _al(sem_n)
        self._so_hi = o; o += _al(hi_n)
        self._so_tail = o; o += 8
        self._slot_bytes = _al(o)
        off += self._slot_bytes * K
        # right-pair ring (2 slots): seq_head + f64[2] meta + left + right + semantic + tail
        self._o_right = off
        ro = _al(4 * 8)
        self._ro_left = ro; ro += _al(ret_n)
        self._ro_right = ro; ro += _al(ret_n)
        self._ro_sem = ro; ro += _al(sem_n)
        self._ro_tail = ro; ro += 8
        self._right_bytes = _al(ro)
        off += (self._right_bytes * 2) if eyes else 0
        self.total_bytes = off
        if shm is not None:
            self._attach()

    # numpy views over the block — created once; drop them (close()) before shm.close()
    def _attach(self) -> None:
        buf = self.shm.buf
        f8 = lambda o, n: np.frombuffer(buf, np.float64, n, offset=o)
        self.header = f8(self._o_header, _HEADER_N)
        self.ctrl = f8(self._o_ctrl, _CTRL_N)
        self.hits = f8(self._o_hits, 2 + _HITS_CAP * 2)
        h, w, S = self.h, self.w, self.S
        self._slots = []
        for i in range(self.K):
            b = self._o_slot + i * self._slot_bytes
            self._slots.append({
                "seq": f8(b, 1), "meta": f8(b + 8, _META_N),
                "ret": np.frombuffer(buf, np.uint8, h * w * 3, offset=b + self._so_ret).reshape(h, w, 3),
                "dep": np.frombuffer(buf, np.float32, h * w, offset=b + self._so_dep).reshape(h, w),
                "sem": np.frombuffer(buf, np.uint8, h * w, offset=b + self._so_sem).reshape(h, w),
                "hi": np.frombuffer(buf, np.uint8, (S * h) * (S * w) * 3,
                                    offset=b + self._so_hi).reshape(S * h, S * w, 3),
                "tail": f8(b + self._so_tail, 1),
            })
        self._rights = []
        if self.eyes:
            for i in range(2):
                b = self._o_right + i * self._right_bytes
                self._rights.append({
                    "hdr": f8(b, 4),   # [seq_head, sim_time, pad, pad]
                    "left": np.frombuffer(buf, np.uint8, h * w * 3, offset=b + self._ro_left).reshape(h, w, 3),
                    "right": np.frombuffer(buf, np.uint8, h * w * 3, offset=b + self._ro_right).reshape(h, w, 3),
                    "sem": np.frombuffer(buf, np.uint8, h * w, offset=b + self._ro_sem).reshape(h, w),
                    "tail": f8(b + self._ro_tail, 1),
                })

    def close(self) -> None:
        """Release every numpy view so SharedMemory.close() can unmap (exported-pointer guard)."""
        self.header = self.ctrl = self.hits = None
        self._slots = []; self._rights = []

    # ── host side ────────────────────────────────────────────────────────────
    def init_header(self, fps: float, right_every: int, depth_law: tuple) -> None:
        hd = self.header
        hd[H_MAGIC] = _MAGIC; hd[H_W] = self.w; hd[H_H] = self.h; hd[H_S] = self.S
        hd[H_K] = self.K; hd[H_EYES] = 1.0 if self.eyes else 0.0
        hd[H_RIGHT_EVERY] = right_every; hd[H_FPS_TARGET] = fps
        hd[H_WRITE_IDX] = -1.0; hd[H_FRAME_CTR] = 0.0
        _kind, scale, v, hw = depth_law
        hd[H_DL_SCALE] = scale; hd[H_DL_V] = v; hd[H_DL_HWA] = hw[0]; hd[H_DL_HWB] = hw[1]
        hd[H_READY] = 1.0

    def publish(self, ctr: int, meta: "np.ndarray", retina, depth, semantic, frame_hi) -> None:
        """Write a fresh frame into the NEXT slot, then advance write_idx. The reader only ever
        touches write_idx's slot, and the seqlock catches the K-laps-behind straggler."""
        s = self._slots[(int(self.header[H_WRITE_IDX]) + 1) % self.K]
        s["seq"][0] = 0.0                                   # invalid while writing
        s["meta"][:len(meta)] = meta
        s["ret"][:] = retina
        s["dep"][:] = depth
        s["sem"][:] = semantic
        s["hi"][:] = frame_hi
        s["tail"][0] = float(ctr)
        s["seq"][0] = float(ctr)                            # valid — head last
        self.header[H_WRITE_IDX] = (int(self.header[H_WRITE_IDX]) + 1) % self.K
        self.header[H_FRAME_CTR] = float(ctr)

    def publish_right(self, left, right, sem, ctr: int, sim_time: float) -> None:
        r = self._rights[ctr % 2]
        r["hdr"][0] = 0.0
        r["hdr"][1] = sim_time
        r["left"][:] = left; r["right"][:] = right; r["sem"][:] = sem
        r["tail"][0] = float(ctr); r["hdr"][0] = float(ctr)

    def push_hit(self, kinds: int, speed: float) -> None:
        head = int(self.hits[0])
        i = head % _HITS_CAP
        self.hits[2 + i * 2] = float(kinds); self.hits[3 + i * 2] = float(speed)
        self.hits[0] = float(head + 1)                      # count last — reader sees complete rows

    def read_ctrl(self) -> "tuple[float, float, bool]":
        c = self.ctrl
        return float(c[C_STEER]), float(c[C_THROTTLE]), bool(c[C_STOP])

    # ── server side ──────────────────────────────────────────────────────────
    def ready(self) -> bool:
        return self.header is not None and self.header[H_MAGIC] == _MAGIC and self.header[H_READY] == 1.0

    def depth_law(self) -> tuple:
        hd = self.header
        return ("linear", float(hd[H_DL_SCALE]), float(hd[H_DL_V]),
                (float(hd[H_DL_HWA]), float(hd[H_DL_HWB])))

    def latest(self) -> "dict | None":
        """Copy the last COMPLETE slot out (seqlock-checked). ~0.7MB memcpy — ≈0.1ms."""
        for _ in range(4):
            idx = int(self.header[H_WRITE_IDX])
            if idx < 0:
                return None
            s = self._slots[idx]
            seq = float(s["seq"][0])
            if seq <= 0.0:
                continue
            out = {
                "seq": int(seq), "meta": s["meta"].copy(),
                "retina": s["ret"].copy(), "depth": s["dep"].copy(),
                "semantic": s["sem"].copy(), "frame_hi": s["hi"].copy(),
            }
            if float(s["tail"][0]) == seq and float(s["seq"][0]) == seq:
                return out
        return None

    def latest_right(self) -> "dict | None":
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
        out = {"seq": int(seq), "sim_time": float(best["hdr"][1]),
               "left": best["left"].copy(), "right": best["right"].copy(), "sem": best["sem"].copy()}
        return out if float(best["tail"][0]) == seq and float(best["hdr"][0]) == seq else None

    def hits_since(self, last_head: int) -> "tuple[int, bool, float, int]":
        """All crash events past last_head: (new_head, crashed, max_speed, OR-kinds)."""
        head = int(self.hits[0])
        if head <= last_head:
            return head, False, 0.0, 0
        first = max(last_head, head - _HITS_CAP)            # ring overwrote anything older
        kinds, speed = 0, 0.0
        for c in range(first, head):
            i = c % _HITS_CAP
            kinds |= int(self.hits[2 + i * 2]); speed = max(speed, float(self.hits[3 + i * 2]))
        return head, bool(kinds), speed, kinds

    def write_motor(self, steer: float, throttle: float) -> None:
        c = self.ctrl
        c[C_STEER] = float(steer); c[C_THROTTLE] = float(throttle)
        c[C_SEQ] = c[C_SEQ] + 1.0

    def heartbeat(self) -> None:
        import time
        self.ctrl[C_HEARTBEAT] = time.time()

    def request_stop(self) -> None:
        self.ctrl[C_STOP] = 1.0

    def telemetry(self, meta) -> dict:
        """The /state telemetry dict, decoded from slot meta — same keys as DriveWorld.telemetry()."""
        return {
            "lap": int(meta[S_LAP]), "lapClock": round(float(meta[S_LAP_CLOCK]), 2),
            "lastLapTime": round(float(meta[S_LAST_LAP]), 2), "bestLapTime": round(float(meta[S_BEST_LAP]), 2),
            "lapCrashes": int(meta[S_LAP_CRASHES]), "lapReds": int(meta[S_LAP_REDS]),
            "lastLapCrashes": int(meta[S_LAST_LAP_CRASHES]), "lastLapReds": int(meta[S_LAST_LAP_REDS]),
            "speed": round(float(meta[S_SPEED]), 3), "wheel": round(float(meta[S_WHEEL]), 3),
            "carX": round(float(meta[S_CARX]), 3), "offroad": bool(meta[S_OFFROAD]),
            "frac": round(float(meta[S_FRAC]), 4),
            "lightDist": round(float(meta[S_LIGHT_DIST]), 2),
            "lightColor": _LIGHT_NAME.get(float(meta[S_LIGHT_COLOR]), "green"),
        }


# ── the host process ─────────────────────────────────────────────────────────

def _meta_from(world, sim_time: float, nav: float, track_len: float) -> "np.ndarray":
    m = np.zeros(_META_N)
    m[S_SIM_TIME] = sim_time; m[S_NAV] = nav
    m[S_OFFROAD] = 1.0 if world.offroad else 0.0
    m[S_SPEED] = world.speed; m[S_WHEEL] = world.wheel; m[S_CARX] = world.car_x
    m[S_FRAC] = (world.s / track_len) % 1.0
    m[S_LAP] = world.lap; m[S_LAP_CLOCK] = world.lap_clock
    m[S_LAST_LAP] = world.last_lap_time; m[S_BEST_LAP] = world.best_lap_time
    m[S_LAP_CRASHES] = world.lap_crashes; m[S_LAP_REDS] = world.lap_reds
    m[S_LAST_LAP_CRASHES] = world.last_lap_crashes; m[S_LAST_LAP_REDS] = world.last_lap_reds
    m[S_LIGHT_DIST] = world.light_dist
    m[S_LIGHT_COLOR] = _LIGHT_ENUM.get(world.light_color, 0.0)
    return m


def host_main(shm_name: str, cfg: dict) -> None:
    """The world's own loop: step by wall time (ZOH motor) → render → publish, paced to cfg fps.
    Exits on ctrl STOP, or when the server's heartbeat goes stale (orphan protection)."""
    import time
    import traceback
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=shm_name)
    ring = DriveRing(shm, w=cfg["w"], h=cfg["h"], S=cfg.get("render_scale", 2),
                     K=cfg.get("ring_slots", 4), eyes=cfg.get("eyes", False))
    try:
        from process.drive_world import DriveWorld, TRACK_LEN
        world = DriveWorld(w=cfg["w"], h=cfg["h"], track_curv=cfg.get("track"),
                           lights=cfg.get("lights"), seed=cfg.get("seed"),
                           city=cfg.get("city", False), render_scale=cfg.get("render_scale", 2))
        fps = float(cfg.get("fps", 30.0)); rdt = 1.0 / fps
        right_every = max(1, int(cfg.get("right_every", 6)))
        ring.init_header(fps, right_every, world.depth_law())
        ctr = 0
        fps_ema = None
        t_prev = time.perf_counter()
        next_t = t_prev + rdt
        sim_time = 0.0
        hb_grace = time.time() + 30.0                       # let the server boot its sampler
        while True:
            steer, throttle, stop = ring.read_ctrl()
            if stop:
                break
            hb = float(ring.ctrl[C_HEARTBEAT])
            if hb > 0:
                hb_grace = max(hb_grace, hb + 10.0)
            if time.time() > hb_grace:                      # orphaned — the server is gone
                break
            now = time.perf_counter()
            el = now - t_prev; t_prev = now
            dt = min(max(el, 0.25 * rdt), 3.0 * rdt)        # honest wall dt; clamp survives stalls
            world.step(dt, steer=steer, throttle=throttle, driven=True)
            sim_time += dt
            ctr += 1
            if ring.eyes and (ctr % right_every == 0):      # right eye FIRST — the second render
                right = world.render(eye_shift=9.0)         # leaves frame_hi/depth/sem as the LEFT's
                retina = world.render()
                ring.publish_right(retina, right, world.semantic, ctr, sim_time)
            else:
                retina = world.render()
            crashed, spd, kinds = world.take_hits()
            if crashed:
                ring.push_hit(kinds, spd)
            ring.publish(ctr, _meta_from(world, sim_time, world.nav_hint(), TRACK_LEN),
                         retina, world.depth, world.semantic, world.frame_hi)
            el_fps = 1.0 / max(el, 0.25 * rdt)
            fps_ema = el_fps if fps_ema is None else fps_ema * 0.9 + el_fps * 0.1
            ring.header[H_FPS_EMA] = fps_ema
            next_t = max(next_t + rdt, time.perf_counter())  # drift-free pace, no catch-up burst
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
    except Exception:
        try:
            ring.header[H_ERROR] = 1.0
        except Exception:
            pass
        traceback.print_exc()
    finally:
        ring.close()
        shm.close()


if __name__ == "__main__":
    import json
    import sys
    host_main(sys.argv[1], json.loads(sys.argv[2]))
