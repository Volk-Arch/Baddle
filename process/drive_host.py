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
Flask server). This module imports numpy only; the world loads inside host_main. The child exits
on the ctrl STOP flag, or on its own when the server's heartbeat goes stale (orphan protection).

Shared-memory layout (one block, all offsets 8-aligned, all scalars f64 — an aligned 8-byte store
is atomic on x86-64, and every slot is seqlock-guarded anyway):

  header f64[24]   magic · geometry (w,h,S,K) · eyes/right_every · fps · write_idx (last COMPLETE
                   slot) · frame_ctr · host fps EMA · ready/error flags · depth_law numbers
  ctrl   f64[8]    motor seq/steer/throttle · stop flag · server heartbeat (wall ts)
  hits   f64[2+64*2]  crash-event ring: head counter + 64×(kinds, impact_speed) — the world's
                   take_hits() latch is read by the HOST every frame and queued here, so a slow
                   sampler misses nothing (it ORs kinds / maxes speed since its last read)
  slot×K           seq_head · meta f64[32] (sim_time · telemetry) · retina u8 · depth f32 ·
                   semantic u8 · frame_hi u8 · seq_tail   (writer never touches write_idx's slot)
  right×2          eyes mode: a self-consistent stereo PAIR (left+right retina of the SAME pose,
                   + semantic) published every right_every-th frame on its own tiny seqlock ring
"""
from __future__ import annotations

import numpy as np
from utils.swallow import swallowed

_ALIGN = 8


def _al(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


# ── header cells ─────────────────────────────────────────────────────────────
H_MAGIC = 0; H_W = 1; H_H = 2; H_S = 3; H_K = 4; H_EYES = 5; H_RIGHT_EVERY = 6
H_FPS_TARGET = 7; H_WRITE_IDX = 8; H_FRAME_CTR = 9; H_FPS_EMA = 10
H_READY = 11; H_ERROR = 12
H_DL_FOV = 13; H_DL_V = 14; H_DL_EYE_H = 15; H_DL_BASE = 16
H_JPEG_FPS = 17
# ⊗⊗⊗⊗ ЭТИ ПЯТЬ ОБЪЯВЛЕНИЙ БЫЛИ УДАЛЕНЫ ВМЕСТЕ С ПЕРЕЕЗДОМ ДАЛЬНОСТИ (`3bd1a616`), А ИХ
# УПОТРЕБЛЕНИЯ ОСТАЛИСЬ. Пропали `_HEADER_N`, `_CTRL_N` и ВЕСЬ блок ячеек `C_*`; `DriveRing.__init__`
# с тех пор падает `NameError` на первой же строке раскладки. Это значит, что НЕ РАБОТАЛ ни живой
# заезд в CARLA, ни браузерный free-run — то есть весь путь через КОЛЬЦО, неделю.
# ⚠⚠ И почему этого не заметил НИ ОДИН гейт: все ездовые пробы ходят в мир НАПРЯМУЮ
# (`MetaDriveWorld` в `drive_reference_probe`) либо по ЗАПИСЯМ, а кольцо не трогает никто. Тракт,
# у которого нет ни одного прибора, умирает молча — и «работа, которая падает, быстрая» здесь в
# предельной форме: она не падала, её просто не звали.
# ⊙ Числа восстановлены из коммита-предшественника; нынешние ячейки заголовка кончаются на 17
# (`H_JPEG_FPS`), так что 24 держит с запасом, а `H_DL_*` уже переименованы переездом.
_HEADER_N = 24
_MAGIC = 47821.0  # 0xBADD

# ── ctrl cells (субстрат → мир) ──────────────────────────────────────────────
C_SEQ = 0; C_STEER = 1; C_THROTTLE = 2; C_STOP = 3; C_HEARTBEAT = 4
C_FOVEA_CX = 5; C_FOVEA_CY = 6; C_FOVEA_R = 7      # взгляд, которым владеет ТОНКИЙ тик (~16 Гц)
C_VIEW_WANTED = 8
C_REVERSE = 9                                       # 1.0 = субстрат выезжает из тупика задним ходом
C_LOOK = 10                                         # ⊙ ТРЕТИЙ АКТ: куда повёрнут глаз, градусы
# ⊗ C_SWAY снят: стойка головы не имела читателя ни на одном этаже (см. `process/body`)
#                                                     разнос стоек и есть БАЗА параллакса
_CTRL_N = 16

_HITS_CAP = 64

# ── viewer overlay (server → host) + ready JPEG (host → server) ─────────────
# The waves drawn on what the world sees, at the WORLD's fps: the parvo tick serializes the held
# field's trace (isochrone surface, BEV descent + the possibility FAN, movers) into the overlay
# block IN BEV COORDS plus the projection table (t_row/y0/law) — the host projects and paints on
# every fresh frame, EGO-WARPING the trace by the sim time elapsed since the parvo tick (the
# overlay refreshes at ~5.5Hz on a 30fps stream; unwarped it visibly froze between field ticks).
# The viewer chain costs the server zero PIL under its GIL.
_OV_LANE_CAP = 64; _OV_MOV_CAP = 8; _OV_TROW_CAP = 96
_OV_BEV_CAP = 64 * 128 * 3          # BEV cell RGB buffer (current grid 32×64 — headroom ×4)
_JPEG_CAP = 192 * 1024              # 288×512 q72 lands at ~20-40KB
OV_NZ = 0; OV_NX = 1; OV_N_TRAJ = 2
OV_N_L1 = 3; OV_N_L2 = 4; OV_N_L3 = 5; OV_N_L4 = 6
OV_N_MOV = 7; OV_SIM_TIME = 8; OV_FH = 9; OV_Y0 = 10; OV_FW = 11
OV_ZMAX = 12; OV_XMAX = 13
_OV_META_N = 16

# ── slot meta cells ──────────────────────────────────────────────────────────
# ⊗ `S_NAV` СНЯТ 08-28 вместе с полем проходимости: подсказку навигатора читал ровно один
# потребитель — поле, — а её ПОСЛЕДНИЙ вызов был тем самым, который не связывался с сигнатурой
# и три дня валил толстый тик. Номера сдвинуты: слот, который никто не пишет, есть ложь о ширине
# контракта. Доступ везде ПО ИМЕНИ, так что сдвиг виден только здесь.
S_SEQ = 0; S_SIM_TIME = 1; S_OFFROAD = 2; S_SPEED = 3; S_WHEEL = 4
S_CARX = 5; S_FRAC = 6; S_LAP = 7; S_LAP_CLOCK = 8; S_LAST_LAP = 9
S_BEST_LAP = 10; S_LAP_CRASHES = 11; S_LAP_REDS = 12; S_LAST_LAP_CRASHES = 13
S_LAST_LAP_REDS = 14; S_LIGHT_DIST = 15; S_LIGHT_COLOR = 16
# ⊗⊗⊗⊗ ГОРИЗОНТ И КУРС ЕДУТ ПОКАДРОВО, А НЕ В ЗАГОЛОВКЕ, И ДО 08-15 НЕ ЕХАЛИ ВОВСЕ. Кольцевой
# контракт объявлял ЧЕТЫРЕ величины (угол · проектный темп · высота глаза · база), и поле на этом
# пути брало умолчания `0.5`: то есть живой вьюер до сих пор читал дальность от СЕРЕДИНЫ КАДРА —
# ровно тот дефект, чья починка 08-14 дала эталону удары 3.7 → 0.0. Один путь чинён, второй молчал.
# ⊙ В заголовок их класть нельзя: с подвижным глазом обе — величины КАДРА, а не посадки.
S_HORIZON = 17; S_HEADING = 18
# ⊗⊗⊗⊗ ВЕСТИБУЛЯР — ДВАДЦАТЫЙ И ДВАДЦАТЬ ПЕРВЫЙ, И ДО 08-25 ЕГО В КОНТРАКТЕ НЕ БЫЛО ВОВСЕ.
# `feed_video_frame` берёт `g_lat`/`g_lon` умолчанием `0.0`, а кольцевой путь их не передавал ⇒ на
# ВСЯКОМ прогоне через кольцо (в том числе на всей живой CARLA) `_yaw_body = g_lat/v` был
# тождественно НОЛЬ — та самая величина, на которой с 08-18 стои́т ВЕСЬ ПОРЯДОК ТИКА («пока своё
# движение неизвестно, предсказывать нечем»). Внутрипроцессный путь их передаёт (`drive_runner`),
# кольцевой молчал, и различить два пути было нечем: ноль есть законное значение на прямой.
# ⊙ Потребители названы ДО провода и оба живые: `runtime_sensors._feel_load` (прожитая перегрузка →
# `_lived_turn`, `vest_lat`) и `video._intake_frame_step` (`ω = g_lat/v`, свой поворот без картинки).
# ⚠ Оставшиеся оси гироскопа (крен и тангаж) сюда НЕ кладутся: у них потребителя нет, а величина
# без потребителя есть мёртвый провод — они ждут V13 ⑥ целиком (согласие трёх).
S_G_LAT = 19; S_G_LON = 20
# ⊙ РЫСКАНИЕ СВОИМ ЧИСЛОМ, а не делением. У CARLA это ГИРОСКОП (`sensor.other.imu`, полукружные
# каналы), у MetaDrive — своё поле `yaw_rate`. Мерено 08-25 на живой CARLA: гироскоп даёт corr
# **+0.821** с истиной мира при СКО 0.157 рад/с против её 0.158, а деление `g_lat/v` — corr **+0.122**
# при СКО **1.229**, то есть ВОСЕМЬМЕРО шумнее судимой величины.
S_YAW = 21
# ⊗⊗⊗⊗ ВЫСОТА ГЛАЗА ПЕРЕЕХАЛА ИЗ ЗАГОЛОВКА В КАДР. В `init_header` про неё написано «про ПОСАДКУ
# камеры, она за прогон не меняется — потому и в заголовке»; мерено 08-25 на записи: **СКО 63.6 мм
# при размахе 308** (уклон дороги ⊕ подвеска), то есть довод был неверен ровно так же, как для
# горизонта («мир меряет его по первому кадру» — та же ложь, только медленнее).
# ⊙ Заголовок остаётся ПЕРВЫМ объявлением (до кадров его взять неоткуда), кадр его уточняет.
S_EYE_H = 22
# ⊙ Посадка и крен едут СВОИМИ числами, а не восстанавливаются обратным ходом из горизонта:
# горизонт есть СЛЕДСТВИЕ посадки, и выводить причину из следствия значит завести вторую правду.
S_PITCH = 23; S_ROLL = 24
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
        # overlay block (server → host): seq + meta + BEV polylines (descent + 4-lane fan) + BEV
        # cells + movers + the projection table (t_row) + full-retina φ + tail
        self._o_ov = off
        vo = _al((1 + _OV_META_N) * 8)
        self._vo_bev = vo; vo += _al(_OV_BEV_CAP)
        self._vo_btraj = vo; vo += _al(_OV_LANE_CAP * 2 * 8)
        self._vo_lanes = []
        for _ in range(4):
            self._vo_lanes.append(vo); vo += _al(_OV_LANE_CAP * 2 * 8)
        self._vo_mov = vo; vo += _al(_OV_MOV_CAP * 5 * 8)
        self._vo_trow = vo; vo += _al(_OV_TROW_CAP * 4)
        self._vo_phi = vo; vo += _al(h * w * 4)
        self._vo_tail = vo; vo += 8
        self._ov_bytes = _al(vo)
        off += self._ov_bytes
        # JPEG double buffer (host → server): 2 × [seq, len, bytes]
        self._o_jpg = off
        self._jpg_slot_bytes = _al(2 * 8 + _JPEG_CAP)
        off += self._jpg_slot_bytes * 2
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
        b = self._o_ov
        self._ov = {
            "seq": f8(b, 1), "meta": f8(b + 8, _OV_META_N),
            "bev": np.frombuffer(buf, np.uint8, _OV_BEV_CAP, offset=b + self._vo_bev),
            "btraj": f8(b + self._vo_btraj, _OV_LANE_CAP * 2),
            "lanes": [f8(b + o, _OV_LANE_CAP * 2) for o in self._vo_lanes],
            "mov": f8(b + self._vo_mov, _OV_MOV_CAP * 5),
            "trow": np.frombuffer(buf, np.float32, _OV_TROW_CAP, offset=b + self._vo_trow),
            "phi": np.frombuffer(buf, np.float32, h * w, offset=b + self._vo_phi).reshape(h, w),
            "tail": f8(b + self._vo_tail, 1),
        }
        self._jpgs = []
        for i in range(2):
            b = self._o_jpg + i * self._jpg_slot_bytes
            self._jpgs.append({
                "hdr": f8(b, 2),   # [seq, len]
                "buf": np.frombuffer(buf, np.uint8, _JPEG_CAP, offset=b + 16),
            })

    def close(self) -> None:
        """Release every numpy view so SharedMemory.close() can unmap (exported-pointer guard)."""
        self.header = self.ctrl = self.hits = None
        self._slots = []; self._rights = []
        self._ov = None; self._jpgs = []

    # ── host side ────────────────────────────────────────────────────────────
    def init_header(self, fps: float, right_every: int, depth_law: tuple) -> None:
        hd = self.header
        hd[H_MAGIC] = _MAGIC; hd[H_W] = self.w; hd[H_H] = self.h; hd[H_S] = self.S
        hd[H_K] = self.K; hd[H_EYES] = 1.0 if self.eyes else 0.0
        hd[H_RIGHT_EVERY] = right_every; hd[H_FPS_TARGET] = fps
        hd[H_WRITE_IDX] = -1.0; hd[H_FRAME_CTR] = 0.0
        # ⊙ Контракт источника — две величины и обе именованные (08-04). Прежде кольцо несло
        # пять: масштаб закона канала, темп и три числа подогнанной линейки дороги, из них
        # одно — ширина МОЕГО тела. Поле дальность у канала больше не спрашивает, линейка
        # выводится из угла, тело знает себя само.
        # ⊙ ВЫСОТА ГЛАЗА И РАЗНОС ГЛАЗ ЕДУТ ТЕМ ЖЕ КОНТРАКТОМ (08-07): орган глубины строит ими
        # вергенцию и плоскость пола, а живой хост — единственный путь, где мир и субстрат сидят в
        # РАЗНЫХ процессах, то есть разъехаться им проще всего. Обе величины про ПОСАДКУ камеры, она
        # за прогон не меняется — потому и в заголовке, а не в кадре.
        # ⊗ `horizon_frac` сюда НЕ кладётся: мир меряет его по первому кадру, а заголовок пишется до
        # прогона — вышло бы объявление «0.5», то есть ровно та ложь, от которой всё это лечит.
        hd[H_DL_FOV] = float(depth_law["fov_deg"]); hd[H_DL_V] = float(depth_law["v_design"])
        hd[H_DL_EYE_H] = float(depth_law["eye_h"])
        hd[H_DL_BASE] = float(depth_law["baseline"])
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

    def read_ctrl(self) -> "tuple[float, float, bool, bool, float]":
        c = self.ctrl
        return (float(c[C_STEER]), float(c[C_THROTTLE]), bool(c[C_STOP]), bool(c[C_REVERSE]),
                float(c[C_LOOK]))

    # ── server side ──────────────────────────────────────────────────────────
    def ready(self) -> bool:
        return self.header is not None and self.header[H_MAGIC] == _MAGIC and self.header[H_READY] == 1.0

    def depth_law(self, meta=None) -> dict:
        """Контракт кольца. ⚠ ГОРИЗОНТ И КУРС ПРИХОДЯТ ИЗ МЕТЫ КАДРА, а не из заголовка: они
        меняются вместе с позой глаза, и заголовок объявлен один раз за прогон. Без меты они не
        подставляются умолчанием — величина, которой нет, не должна выглядеть как 0.5."""
        hd = self.header
        law = {"fov_deg": float(hd[H_DL_FOV]), "v_design": float(hd[H_DL_V]),
               "eye_h": float(hd[H_DL_EYE_H]), "baseline": float(hd[H_DL_BASE])}
        if meta is not None:
            law["horizon_frac"] = float(meta[S_HORIZON])
            law["heading_frac"] = float(meta[S_HEADING])
            # ⊙ ТЕЛО ЕДЕТ ТЕМ ЖЕ КАДРОМ, что и поза глаза, и по той же причине: обе суть факты
            # ЭТОГО МИГА, и разъехаться с картинкой им нельзя.
            law["g_lat"] = float(meta[S_G_LAT])
            law["g_lon"] = float(meta[S_G_LON])
            law["yaw_rate"] = float(meta[S_YAW])
            law["seat_pitch"] = float(meta[S_PITCH])
            law["roll"] = float(meta[S_ROLL])
            # ⊙ высота КАДРА уточняет высоту ЗАГОЛОВКА; ноль значит «мир её не мерит»
            if float(meta[S_EYE_H]) > 0.1:
                law["eye_h"] = float(meta[S_EYE_H])
        return law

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

    def write_motor(self, steer: float, throttle: float, reverse: bool = False,
                    look: float = 0.0) -> None:
        c = self.ctrl
        c[C_STEER] = float(steer); c[C_THROTTLE] = float(throttle)
        c[C_REVERSE] = 1.0 if reverse else 0.0
        c[C_LOOK] = float(look)
        c[C_SEQ] = c[C_SEQ] + 1.0

    def heartbeat(self) -> None:
        import time
        self.ctrl[C_HEARTBEAT] = time.time()

    def request_stop(self) -> None:
        self.ctrl[C_STOP] = 1.0

    def write_fovea(self, cx: float, cy: float, r: float) -> None:
        c = self.ctrl
        if c is None:
            return
        c[C_FOVEA_CX] = float(cx); c[C_FOVEA_CY] = float(cy); c[C_FOVEA_R] = float(r)

    def set_view_wanted(self) -> None:
        import time
        if self.ctrl is None:                  # a route poking a session that already shut down
            return
        self.ctrl[C_VIEW_WANTED] = time.time()

    def write_overlay(self, bev_traj=None, lanes=None, movers=None, bev_cells=None,
                      phi_full=None, t_row=None, y0: int = 0, fw: int = 0,
                      sim_time: float = 0.0, z_max: float = 8.0, x_max: float = 3.2) -> None:
        """Serialize the held field's viewer trace (server → host), all in BEV coords + the
        projection table (t_row/y0 + the law already in the header) — the host projects and
        ego-warps. phi_full is the full-retina float32 φ (<0 = no data, ≥1e6 = blocked)."""
        ov = self._ov
        ov["seq"][0] = 0.0
        m = ov["meta"]; m[:] = 0.0

        def _fill(view, rows, cap, width):
            n = min(len(rows), cap)
            for i in range(n):
                view[i * width:(i + 1) * width] = [float(v) for v in rows[i][:width]]
            return float(n)
        m[OV_N_TRAJ] = _fill(ov["btraj"], bev_traj or [], _OV_LANE_CAP, 2)
        for k in range(4):
            rows = lanes[k] if lanes and k < len(lanes) else []
            m[OV_N_L1 + k] = _fill(ov["lanes"][k], rows, _OV_LANE_CAP, 2)
        m[OV_N_MOV] = _fill(ov["mov"], movers or [], _OV_MOV_CAP, 5)
        if bev_cells is not None:
            nz, nx = bev_cells.shape[:2]
            m[OV_NZ] = nz; m[OV_NX] = nx
            ov["bev"][:nz * nx * 3] = np.asarray(bev_cells, np.uint8).reshape(-1)
        if t_row is not None:
            tr = np.asarray(t_row, np.float32)[:_OV_TROW_CAP]
            ov["trow"][:len(tr)] = tr
            m[OV_FH] = float(len(tr))
        m[OV_Y0] = float(y0); m[OV_FW] = float(fw)
        m[OV_SIM_TIME] = float(sim_time)
        m[OV_ZMAX] = float(z_max); m[OV_XMAX] = float(x_max)
        if phi_full is not None:
            ov["phi"][:] = phi_full
        else:
            ov["phi"][:] = -1.0
        seq = float(ov["tail"][0]) + 1.0
        ov["tail"][0] = seq; ov["seq"][0] = seq

    # ── host side (viewer) ───────────────────────────────────────────────────
    def view_wanted(self, within_s: float = 2.0) -> bool:
        import time
        return (time.time() - float(self.ctrl[C_VIEW_WANTED])) < within_s

    def read_fovea(self) -> "tuple[float, float, float]":
        c = self.ctrl
        return float(c[C_FOVEA_CX]), float(c[C_FOVEA_CY]), float(c[C_FOVEA_R])

    def read_overlay(self) -> "dict | None":
        ov = self._ov
        for _ in range(3):
            seq = float(ov["seq"][0])
            if seq <= 0.0:
                return None
            m = ov["meta"].copy()
            out = {
                "seq": int(seq), "nz": int(m[OV_NZ]), "nx": int(m[OV_NX]),
                "btraj": ov["btraj"][:int(m[OV_N_TRAJ]) * 2].reshape(-1, 2).copy(),
                "lanes": [ov["lanes"][k][:int(m[OV_N_L1 + k]) * 2].reshape(-1, 2).copy()
                          for k in range(4)],
                "mov": ov["mov"][:int(m[OV_N_MOV]) * 5].reshape(-1, 5).copy(),
                "trow": ov["trow"][:int(m[OV_FH])].copy(),
                "y0": int(m[OV_Y0]), "fw": int(m[OV_FW]),
                "sim_time": float(m[OV_SIM_TIME]),
                "z_max": float(m[OV_ZMAX]), "x_max": float(m[OV_XMAX]),
                "phi": ov["phi"].copy(),
            }
            nz, nx = out["nz"], out["nx"]
            if nz and nx:
                out["bev"] = ov["bev"][:nz * nx * 3].reshape(nz, nx, 3).copy()
            if float(ov["tail"][0]) == seq and float(ov["seq"][0]) == seq:
                return out
        return None

    def write_jpeg(self, data: bytes) -> None:
        if len(data) > _JPEG_CAP:
            return
        # write into the slot the reader is NOT on: the reader always takes the higher seq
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

    def telemetry(self, meta) -> dict:
        """The /state telemetry dict, decoded from slot meta — same keys as MetaDriveWorld.telemetry()."""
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


# ── the viewer painter (host side) ───────────────────────────────────────────

def _draw_pov(frame_hi, fovea, quality: int = 72) -> bytes:
    """Encode the world's fresh frame with ONLY the fovea focus ring on it. The affordance-field waves
    (isochrones, the chosen descent, the possibility fan, the movers' raced futures) all moved to the
    «как понимает» isometric panel — the POV now shows just what the eye SEES plus WHERE it looks (Igor
    2026-07-05: «раз появилась изо-карта, с картинки убрать всё кроме фовеа»)."""
    import io
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame_hi)
    d = ImageDraw.Draw(img)
    cx, cy, r = fovea
    if r > 0:                                              # the round high-acuity focus
        cxp, cyp = cx * img.width, cy * img.height
        rp = r * min(img.width, img.height)
        d.ellipse([cxp - rp, cyp - rp, cxp + rp, cyp + rp], outline=(70, 224, 138), width=2)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _viewer_loop(ring: DriveRing, shared: dict, stop_evt) -> None:
    """The host's encode thread: paint waves on every fresh frame while someone watches, publish
    ready JPEG bytes into the shm double buffer. PIL releases the GIL through its C passes, so the
    world loop next door barely feels it — and the SERVER pays nothing at all."""
    import time
    last_ctr = -1
    fps_ema = None
    while not stop_evt.is_set():
        if not ring.view_wanted():
            time.sleep(0.10)
            continue
        frame = shared.get("frame")
        ctr = shared.get("ctr", -1)
        if frame is None or ctr == last_ctr:
            time.sleep(0.004)
            continue
        t0 = time.perf_counter()
        try:
            ring.write_jpeg(_draw_pov(frame, ring.read_fovea()))
            last_ctr = ctr
        except Exception:
            time.sleep(0.05)
            continue
        el = time.perf_counter() - t0
        fps = 1.0 / max(el, 1.0 / 60.0)
        fps_ema = fps if fps_ema is None else fps_ema * 0.9 + fps * 0.1
        ring.header[H_JPEG_FPS] = fps_ema


# ── the host process ─────────────────────────────────────────────────────────

def _meta_from(world, sim_time: float) -> "np.ndarray":
    m = np.zeros(_META_N)
    m[S_SIM_TIME] = sim_time
    m[S_OFFROAD] = 1.0 if world.offroad else 0.0
    m[S_SPEED] = world.speed; m[S_WHEEL] = world.wheel; m[S_CARX] = world.car_x
    # ⊙ Долю круга объявляет САМ МИР. Прежде она считалась `(s / TRACK_LEN) % 1` — от константы
    # замкнутой аркадной трассы; у маршрута, своего в каждом эпизоде, длину знает его навигация.
    m[S_FRAC] = float(world.route_frac)
    m[S_LAP] = world.lap; m[S_LAP_CLOCK] = world.lap_clock
    m[S_LAST_LAP] = world.last_lap_time; m[S_BEST_LAP] = world.best_lap_time
    m[S_LAP_CRASHES] = world.lap_crashes; m[S_LAP_REDS] = world.lap_reds
    m[S_LAST_LAP_CRASHES] = world.last_lap_crashes; m[S_LAST_LAP_REDS] = world.last_lap_reds
    m[S_LIGHT_DIST] = world.light_dist
    m[S_LIGHT_COLOR] = _LIGHT_ENUM.get(world.light_color, 0.0)
    # ⊙ ПОЗА ГЛАЗА СНИМАЕТСЯ ВМЕСТЕ С КАДРОМ — тем же вызовом, что и у прямого пути (`depth_law`),
    # и потому не может разъехаться с картинкой, которую этот же кадр несёт.
    _hf, _xf = world.eye_pose()
    m[S_HORIZON] = float(_hf); m[S_HEADING] = float(_xf)
    # ⊙ ПРОЖИТАЯ ПЕРЕГРУЗКА — факт ТЕЛА, и она едет тем же кадром, что и картинка, иначе разъедется
    # с ней ровно как разъезжалась поза глаза до 08-14.
    m[S_G_LAT] = float(getattr(world, "g_lat", 0.0))
    m[S_G_LON] = float(getattr(world, "g_lon", 0.0))
    m[S_YAW] = float(getattr(world, "yaw_rate", 0.0))
    _sp = getattr(world, "seat_pitch", None)
    m[S_PITCH] = float(_sp() if callable(_sp) else (_sp or 0.0))
    m[S_ROLL] = float(getattr(world, "roll", 0.0) or 0.0)
    m[S_EYE_H] = float(getattr(world, "eye_h", 0.0) or 0.0)
    return m


def host_main(shm_name: str, cfg: dict) -> None:
    """The world's own loop: step by wall time (ZOH motor) → render → publish, paced to cfg fps.
    Exits on ctrl STOP, or when the server's heartbeat goes stale (orphan protection)."""
    import time
    import traceback
    from multiprocessing import shared_memory
    shm = shared_memory.SharedMemory(name=shm_name)
    ring = DriveRing(shm, w=cfg["w"], h=cfg["h"], S=cfg.get("render_scale", 2),
                     K=cfg.get("ring_slots", 4), eyes=cfg.get("eyes", True))
    try:
        # ⊗ `track_curv` УШЁЛ ВМЕСТЕ С ПЕСОЧНИЦЕЙ. Нарисованная пользователем трасса была её
        # собственной вещью — список кривизн по долям круга, который аркадный рендер и гнул.
        # У MetaDrive карта своя, с полосами, перекрёстками и маршрутом; двойника у «нарисуй
        # кривую» тут нет, и притворяться, что есть, было бы хуже честной потери.
        from process.metadrive_world import MetaDriveWorld
        world = MetaDriveWorld(w=cfg["w"], h=cfg["h"],
                               lights=cfg.get("lights"), seed=cfg.get("seed"),
                               city=cfg.get("city", False),
                               render_scale=cfg.get("render_scale", 1),
                               wall_at=cfg.get("wall_at"))
        fps = float(cfg.get("fps", 30.0)); rdt = 1.0 / fps
        right_every = max(1, int(cfg.get("right_every", 6)))
        ring.init_header(fps, right_every, world.depth_law())
        import threading
        shared: dict = {}
        stop_evt = threading.Event()
        threading.Thread(target=_viewer_loop, args=(ring, shared, stop_evt),
                         name="drive-host-viewer", daemon=True).start()
        ctr = 0
        fps_ema = None
        t_prev = time.perf_counter()
        next_t = t_prev + rdt
        sim_time = 0.0
        hb_grace = time.time() + 30.0                       # let the server boot its sampler
        while True:
            steer, throttle, stop, reverse, look = ring.read_ctrl()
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
            # ⊙ Взгляд — акт, и исполняется он ДО шага: поза применяется немедленно, а картинка
            # приходит со следующим рендером (`eye_act_gate`). Порядок тот же, что у прямого пути.
            world.look(look, 0.0)
            world.step(dt, steer=steer, throttle=throttle, reverse=reverse)
            sim_time += dt
            ctr += 1
            # REVERSE — the substrate is backing out of a dead-end: the eye turns around, so the ring
            # carries the REAR channels (the perception loop reads them like any frame). No stereo behind.
            if reverse:
                retina = world.render(back=True)
                dep_pub, sem_pub, hi_pub = world.depth_back, world.semantic_back, world.frame_hi_back
            elif ring.eyes and (ctr % right_every == 0):    # right eye FIRST — the second render
                right = world.render_right()               # leaves frame_hi/depth/sem as the LEFT's
                retina = world.render()
                ring.publish_right(retina, right, world.semantic, ctr, sim_time)
                dep_pub, sem_pub, hi_pub = world.depth, world.semantic, world.frame_hi
            else:
                retina = world.render()
                dep_pub, sem_pub, hi_pub = world.depth, world.semantic, world.frame_hi
            crashed, spd, kinds = world.take_hits()
            if crashed:
                ring.push_hit(kinds, spd)
            ring.publish(ctr, _meta_from(world, sim_time),
                         retina, dep_pub, sem_pub, hi_pub)
            shared["frame"] = hi_pub                        # render() allocates fresh arrays — the
            shared["ctr"] = ctr                            # viewer thread paints a stable object
            shared["sim"] = sim_time                       # for the overlay's ego-warp
            shared["v_u"] = world.speed * 2.6              # my pace in world u/s (the s-gain)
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
            swallowed()
        traceback.print_exc()
    finally:
        try:
            stop_evt.set()                                  # the viewer thread drops its views first
            time.sleep(0.05)
        except Exception:
            swallowed()
        ring.close()
        shm.close()


if __name__ == "__main__":
    import json
    import sys
    host_main(sys.argv[1], json.loads(sys.argv[2]))
