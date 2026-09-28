"""The drive ring — the shared-memory protocol between the world host and the substrate (numpy only: the host's
interpreter has no torch). The host (`process/carla_host`) publishes every frame of the body's two eyes; the
substrate samples the latest at its own pace and writes motor commands the world holds until the next (zero-order
hold). Frames wait for nobody, except in the judge's world (`waits`): the next tick renders after the eye took the last.

Layout — one block, offsets 8-aligned, scalars f64 (an aligned 8-byte store is atomic on x86-64; slots are
seqlock-guarded): header f64[16] · ctrl f64[16] · hits f64[2+64·2] (crash ring: head + 64×(kinds, impact_speed),
read as OR of kinds / max of speed since the last read) · K frame slots (seq_head · meta f64[16] · left eye u8 ·
seq_tail) · 2 stereo-pair slots (one tick's left ⊕ right; the input is a pair, no mono mode) · 2 JPEG slots. Frames ride as
the engine gives them (`PLANES`), one plain copy each way: the eye takes the colours by the planes where it reads them.
"""
from __future__ import annotations

import numpy as np

_ALIGN = 8


def _al(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


#: слотов кадра в кольце — одно объявление, из которого хост и субстрат строят одну раскладку
RING_SLOTS = 4
#: плоскости кадра в кольце — как их отдаёт движок мира: кадр едет как есть, сплошной копией, и закон источника объявляет их
#:   порядок глазу (`depth_law`), который берёт цвета по нему там же, где их читает. ⊗ До 09-27 хост переставлял плоскости в RGB
#:   выборкой — 17 мс на глаз на кадр 2048, в петле мира
PLANES = "BGRA"

# ── header cells ─────────────────────────────────────────────────────────────
H_MAGIC = 0; H_WRITE_IDX = 1; H_READY = 4    # ячейки 2 и 3 свободны
H_DL_FOV = 5; H_DL_V = 6; H_DL_EYE_H = 7; H_DL_BASE = 8       # закон источника
H_DL_WFOV = 9                                                 # угол широкой камеры, град; 0 — периферии у мира нет
H_DL_NOSE = 10                                                # перёд тела впереди глаза, м; 0 — источник не объявил
H_DL_NECK = 11                                                # как быстро полная тяга поворачивает голову, рад/с; 0 — шеи у тела нет
H_DL_TILT = 12                                                # как быстро полная тяга наклоняет голову к плечу, рад/с; 0 — наклона нет
H_DL_NOD = 13                                                 # как быстро полная тяга кивает головой, рад/с; 0 — кивка нет
_HEADER_N = 16
_MAGIC = 47821.0  # 0xBADD

# ── ctrl cells (субстрат → мир) ──────────────────────────────────────────────
C_REVERSE = 0; C_STEER = 1; C_THROTTLE = 2; C_STOP = 3; C_HEARTBEAT = 4    # 0 — передача: тело пятится само
C_FOVEA_CX = 5; C_FOVEA_CY = 6; C_FOVEA_R = 7      # взгляд, которым владеет тонкий тик
C_VIEW_WANTED = 8
C_TAKEN = 9                                         # кадр (seq), который взял глаз: мир судьи рендерит
C_NECK = 10                                         # тяга мышцы шеи −1…1 (вправо — плюс): тело поворачивает голову само
C_TILT = 11                                         # тяга мышцы наклона головы −1…1 (к правому плечу — плюс): тело держит голову само
C_NOD = 12                                          # тяга мышцы кивка −1…1 (подбородок вниз — плюс): тело держит голову само
#                                                     следующий только после него
_CTRL_N = 16

_HITS_CAP = 64
#: Чем тело коснулось мира — битами порознь: у каждого свой телесный сигнал и свой счёт у судьи. Краска телесного сигнала
#:   не имеет (Игорь 09-18: «краска — не боль»): судье она строка без бара, телу — ничего.
HIT_STATIC = 1; HIT_KERB = 2; HIT_VEHICLE = 4; HIT_PAINT = 8; HIT_WALKER = 16
HIT_PAIN = HIT_STATIC | HIT_KERB | HIT_VEHICLE | HIT_WALKER      # что болит

# ── ready JPEG (host → server) ───────────────────────────────────────────────
# Кадр мира кодирует хост: PIL отпускает GIL на своих C-проходах, петля мира рядом этого почти не
# чувствует, а сервер не платит ничем.
_JPEG_CAP = 2 * 1024 * 1024         # кадр камеры тела 2048×1152 при q72 — вчетверо больше, чем у 1024 (там 100…250 КБ)

# ── slot meta cells ──────────────────────────────────────────────────────────
# Ячейки читаются везде по имени. `S_SPEED` в рантайме не читается — его читает судья (`lived_judge_probe`).
S_SIM_TIME = 0; S_SPEED = 1
# прожитая перегрузка, м/с² (IMU): отолиты ведут скорость между чтениями поля (`Stream._intake`),
#   вестибулярные грани нагрузки (`Vestibular._feel_load`)
S_G_LAT = 2; S_G_LON = 3
# рыскание, рад/с — гироскоп IMU (полукружные каналы); `g_lat/v` в разы шумнее
S_YAW = 4
# высота глаза, м — по кадру: уклон дороги и подвеска меняют её; заголовок держит первое объявление
S_EYE_H = 5
# тангаж, рад/с — гироскоп IMU (второй канал, носом вверх — плюс; судит `carla_body_sense_probe` ①); читает `Stream._intake`
S_PITCH = 6
# поза кузова — тангаж и крен, град., как их отдаёт мир: в рантайме не читается (в законе источника её нет), её читает судья
#   (`lived_judge_probe`: запись своей ноги несёт позу, как запись захвата)
S_POSE_PITCH = 7; S_POSE_ROLL = 15
S_NECK = 10                        # угол шеи, рад (вправо — плюс): где голова стоит на теле — проприоцепция этого кадра
S_DRIVEN = 11                      # тело ВЕЗЁТ УЧИТЕЛЬ (на своей линии): нормы тела проживаются, пока его везёт мир
S_TILT = 12                        # наклон головы на туловище, рад (правое ухо вниз — плюс): проприоцепция этого кадра
S_NOD = 13                         # кивок головы на туловище, рад (подбородок вниз — плюс): проприоцепция этого кадра
S_FOREIGN = 14                     # руль и педаль этого тика в ЧУЖИХ руках (учитель · инструктор): их ход — не тяга рук и ног
S_STEER = 8; S_THROTTLE = 9        # применённый акт этого тика (руки автопилота или своя команда);
                                    #   тонкий путь читает его как акт
_META_N = 16


class DriveRing:
    """Both ends of the protocol — the host writes frames, the server reads them; the ctrl block flows the
    other way. One class, so the layout lives in one place."""

    def __init__(self, shm, w: int, h: int, ww: int = 0, wh: int = 0):
        """`w × h` — кадр острой камеры (оба глаза); `ww × wh` — кадр широкой камеры (периферия тела), 0 — её нет."""
        self.shm = shm
        self.w, self.h, self.K = int(w), int(h), RING_SLOTS
        self.ww, self.wh = int(ww), int(wh)
        K = self.K
        ret_n = h * w * len(PLANES)
        wide_n = self.wh * self.ww * len(PLANES)
        off = 0
        self._o_header = off; off += _al(_HEADER_N * 8)
        self._o_ctrl = off; off += _al(_CTRL_N * 8)
        self._o_hits = off; off += _al((2 + _HITS_CAP * 2) * 8)
        self._o_slot = off
        self._slot_meta = _al((1 + _META_N) * 8)          # seq_head + meta
        o = self._slot_meta
        self._so_ret = o; o += _al(ret_n)
        self._so_tail = o; o += 8
        self._slot_bytes = _al(o)
        off += self._slot_bytes * K
        # pair ring (2 slots): hdr f64[4] (seq_head, sim_time) + left + right + wide (periphery of the same tick) + tail
        self._o_right = off
        ro = _al(4 * 8)
        self._ro_left = ro; ro += _al(ret_n)
        self._ro_right = ro; ro += _al(ret_n)
        self._ro_wide = ro; ro += _al(wide_n)
        self._ro_tail = ro; ro += 8
        self._right_bytes = _al(ro)
        off += self._right_bytes * 2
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
        h, w = self.h, self.w
        self._slots = []
        for i in range(self.K):
            b = self._o_slot + i * self._slot_bytes
            self._slots.append({
                "seq": f8(b, 1), "meta": f8(b + 8, _META_N),
                "ret": np.frombuffer(buf, np.uint8, h * w * len(PLANES), offset=b + self._so_ret).reshape(h, w, len(PLANES)),
                "tail": f8(b + self._so_tail, 1),
            })
        self._rights = []
        for i in range(2):
            b = self._o_right + i * self._right_bytes
            self._rights.append({
                "hdr": f8(b, 4),   # [seq_head, sim_time, pad, pad]
                "left": np.frombuffer(buf, np.uint8, h * w * len(PLANES), offset=b + self._ro_left).reshape(h, w, len(PLANES)),
                "right": np.frombuffer(buf, np.uint8, h * w * len(PLANES), offset=b + self._ro_right).reshape(h, w, len(PLANES)),
                "wide": (np.frombuffer(buf, np.uint8, self.wh * self.ww * len(PLANES), offset=b + self._ro_wide)
                         .reshape(self.wh, self.ww, len(PLANES)) if self.wh * self.ww else None),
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
        """Release every numpy view so SharedMemory.close() can unmap (exported-pointer guard)."""
        self.header = self.ctrl = self.hits = None
        self._slots = []; self._rights = []
        self._jpgs = []

    # ── host side ────────────────────────────────────────────────────────────
    def init_header(self, depth_law: dict) -> None:
        hd = self.header
        hd[H_MAGIC] = _MAGIC
        hd[H_WRITE_IDX] = -1.0
        # закон источника раз за прогон: поле зрения (град), проектный темп (м/с), высота глаза и база глаз (м);
        #   высоту глаза уточняет кадр (`S_EYE_H`)
        hd[H_DL_FOV] = float(depth_law["fov_deg"]); hd[H_DL_V] = float(depth_law["v_design"])
        hd[H_DL_EYE_H] = float(depth_law["eye_h"])
        hd[H_DL_BASE] = float(depth_law["baseline"])
        hd[H_DL_WFOV] = float(depth_law["wide_fov"]) if "wide_fov" in depth_law else 0.0   # мир без периферии — 0
        hd[H_DL_NOSE] = float(depth_law["nose"]) if "nose" in depth_law else 0.0           # геометрия тела, как высота глаза
        hd[H_DL_NECK] = float(depth_law["neck_rate"]) if "neck_rate" in depth_law else 0.0
        hd[H_DL_TILT] = float(depth_law["tilt_rate"]) if "tilt_rate" in depth_law else 0.0
        hd[H_DL_NOD] = float(depth_law["nod_rate"]) if "nod_rate" in depth_law else 0.0
        hd[H_READY] = 1.0

    def publish(self, ctr: int, meta: "np.ndarray", retina) -> None:
        """Write a fresh frame into the NEXT slot, then advance write_idx. The reader only ever
        touches write_idx's slot, and the seqlock catches the K-laps-behind straggler."""
        s = self._slots[(int(self.header[H_WRITE_IDX]) + 1) % self.K]
        s["seq"][0] = 0.0                                   # invalid while writing
        s["meta"][:len(meta)] = meta
        s["ret"][:] = retina
        s["tail"][0] = float(ctr)
        s["seq"][0] = float(ctr)                            # valid — head last
        self.header[H_WRITE_IDX] = (int(self.header[H_WRITE_IDX]) + 1) % self.K

    def publish_pair(self, left, right, wide, ctr: int, sim_time: float) -> None:
        """Пара одного тика ⊕ периферия того же тика (`wide` — None у мира без широкой камеры)."""
        r = self._rights[ctr % 2]
        r["hdr"][0] = 0.0
        r["hdr"][1] = sim_time
        r["left"][:] = left; r["right"][:] = right
        if wide is not None and r["wide"] is not None:
            r["wide"][:] = wide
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
        """Последний кадр, который взял глаз (seq): мир судьи ждёт его, прежде чем тикнуть дальше."""
        return int(self.ctrl[C_TAKEN])

    # ── server side ──────────────────────────────────────────────────────────
    def ready(self) -> bool:
        return self.header is not None and self.header[H_MAGIC] == _MAGIC and self.header[H_READY] == 1.0

    def depth_law(self, meta=None) -> dict:
        """Закон источника: оптика из заголовка (раз за прогон), тело и поза глаза — из меты кадра (меняются с
        каждым кадром). Без меты ключей тела нет: отсутствующая величина умолчанием не подставляется."""
        hd = self.header
        law = {"fov_deg": float(hd[H_DL_FOV]), "v_design": float(hd[H_DL_V]),
               "eye_h": float(hd[H_DL_EYE_H]), "baseline": float(hd[H_DL_BASE]), "planes": PLANES}
        if float(hd[H_DL_WFOV]) > 0.0:
            law["wide_fov"] = float(hd[H_DL_WFOV])     # периферия объявляет свой угол; без неё ключа нет
        if float(hd[H_DL_NOSE]) > 0.0:
            law["nose"] = float(hd[H_DL_NOSE])         # где у тела перёд относительно глаза; без объявления ключа нет
        if meta is not None:
            law["g_lat"] = float(meta[S_G_LAT])
            law["g_lon"] = float(meta[S_G_LON])
            law["yaw_rate"] = float(meta[S_YAW])
            law["pitch_rate"] = float(meta[S_PITCH])
            # время мира кадра: им тело метит свои интегралы, шаг мира берёт их на своём кадре (`Body.take(at)`)
            law["t"] = float(meta[S_SIM_TIME])
            law["steer"] = float(meta[S_STEER])
            law["throttle"] = float(meta[S_THROTTLE])
            law["driven"] = bool(meta[S_DRIVEN])
            law["foreign"] = bool(meta[S_FOREIGN])
            if float(hd[H_DL_NECK]) > 0.0:             # у тела есть шея: где голова стоит на теле и чем шея отвечает полной тяге
                law["neck"], law["neck_rate"] = float(meta[S_NECK]), float(hd[H_DL_NECK])
            if float(hd[H_DL_TILT]) > 0.0:             # голова наклоняется к плечу: насколько наклонена и чем отвечает полной тяге
                law["tilt"], law["tilt_rate"] = float(meta[S_TILT]), float(hd[H_DL_TILT])
            if float(hd[H_DL_NOD]) > 0.0:              # голова кивает: насколько кивнута и чем отвечает полной тяге
                law["nod"], law["nod_rate"] = float(meta[S_NOD]), float(hd[H_DL_NOD])
            # высота кадра уточняет заголовок; ноль — мир её не мерит
            if float(meta[S_EYE_H]) > 0.1:
                law["eye_h"] = float(meta[S_EYE_H])
        return law

    def latest(self) -> "dict | None":
        """Copy the last complete slot out (seqlock-checked, 4 tries); None if none is ready."""
        for _ in range(4):
            idx = int(self.header[H_WRITE_IDX])
            if idx < 0:
                return None
            s = self._slots[idx]
            seq = float(s["seq"][0])
            if seq <= 0.0:
                continue
            out = {"seq": int(seq), "meta": s["meta"].copy(), "retina": s["ret"].copy()}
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
               "left": best["left"].copy(), "right": best["right"].copy(),
               "wide": None if best["wide"] is None else best["wide"].copy()}
        return out if float(best["tail"][0]) == seq and float(best["hdr"][0]) == seq else None

    def hits_since(self, last_head: int) -> "tuple[int, bool, float, int]":
        """All contact events past last_head: (new_head, crashed, max_speed, OR-kinds). `crashed` is pain only
        (`HIT_PAIN`): a crossed solid marking rides in the kinds for the judge and does not hurt."""
        head = int(self.hits[0])
        if head <= last_head:
            return head, False, 0.0, 0
        first = max(last_head, head - _HITS_CAP)            # ring overwrote anything older
        kinds, speed = 0, 0.0
        for c in range(first, head):
            i = c % _HITS_CAP
            kinds |= int(self.hits[2 + i * 2]); speed = max(speed, float(self.hits[3 + i * 2]))
        return head, bool(kinds & HIT_PAIN), speed, kinds

    def write_motor(self, steer: float, throttle: float, reverse: bool, neck: float, tilt: float, nod: float) -> None:
        c = self.ctrl
        c[C_STEER] = float(steer); c[C_THROTTLE] = float(throttle); c[C_REVERSE] = 1.0 if reverse else 0.0
        c[C_NECK] = float(neck); c[C_TILT] = float(tilt); c[C_NOD] = float(nod)

    def heartbeat(self) -> None:
        import time
        self.ctrl[C_HEARTBEAT] = time.time()

    def mark_taken(self, seq: int) -> None:
        """Глаз взял кадр `seq` — миру судьи можно рендерить следующий (`taken`)."""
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
        if self.ctrl is None:                  # a route poking a session that already shut down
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


# ── the viewer painter (host side) ───────────────────────────────────────────

def _draw_pov(frame, fovea, quality: int = 72, planes: str = "RGB") -> bytes:
    """Encode a frame as JPEG with only the fovea ring on it — what the eye sees plus where it looks.
    `fovea` = (cx, cy, r) as fractions of the frame; r ≤ 0 draws no ring; `planes` — the frame's plane order (`PLANES` for
    the ring's frames)."""
    import io
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame if planes == "RGB" else np.ascontiguousarray(frame[..., [planes.index(c) for c in "RGB"]]))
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
    """The host's encode thread: while someone watches, encode every fresh frame with the fovea ring into
    the shm JPEG double buffer."""
    import time
    last_ctr = -1
    while not stop_evt.is_set():
        if not ring.view_wanted():
            time.sleep(0.10)
            continue
        frame = shared["frame"]
        ctr = shared["ctr"]                         # хост пишет кадр раньше номера — до номера кадра нет
        if frame is None or ctr is None or ctr == last_ctr:
            time.sleep(0.004)
            continue
        try:
            ring.write_jpeg(_draw_pov(frame, ring.read_fovea(), planes=PLANES))
            last_ctr = ctr
        except Exception:
            time.sleep(0.05)
            continue


# ── the frame's meta — the world host writes it with every frame ──────────────────

def _meta_from(world, sim_time: float) -> "np.ndarray":
    m = np.zeros(_META_N)
    m[S_SIM_TIME] = sim_time
    m[S_SPEED] = float(world.speed)
    # факты тела едут тем же кадром, что и картинка, иначе разъедутся с ней
    m[S_G_LAT] = float(world.g_lat)
    m[S_G_LON] = float(world.g_lon)
    m[S_YAW] = float(world.yaw_rate)
    m[S_PITCH] = float(world.pitch_rate)
    m[S_POSE_PITCH] = float(world.pose_pitch)
    m[S_POSE_ROLL] = float(world.pose_roll)
    m[S_EYE_H] = float(world.eye_h)
    m[S_STEER] = float(world.steer)
    m[S_THROTTLE] = float(world.throttle)
    m[S_NECK] = float(world.neck)
    m[S_TILT] = float(world.tilt)
    m[S_NOD] = float(world.nod)
    m[S_DRIVEN] = float(world.driven)
    m[S_FOREIGN] = float(world.foreign)
    return m

