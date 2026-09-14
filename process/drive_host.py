"""THE DRIVE RING — the shared-memory protocol between the world host and the substrate (Igor's cadence
principle: the viewer's FPS is not the decision rate). The world host (`process/carla_host`, CARLA's UE5 on
its own interpreter) steps physics, renders the body's two eyes and publishes every frame into the ring;
the substrate (in the server process) samples the LATEST frame at its own pace and writes motor commands
into a control block. The world executes the last command until a new one lands — zero-order hold, the
way a human holds the wheel between decisions. Frames wait for nobody (a real camera), motor latency is
real — except in the judge's world, which renders the next tick only after the eye took the last frame
(`waits`, 09-11, Igor: otherwise the judge measures the time sync, not the substrate). This module imports
numpy only: the host's interpreter has no torch.

⊗ 09-10 (Igor): the MetaDrive world and its host are gone, and the ring no longer carries the world's depth
and semantics nor a render scale — the body has two eyes, not a depth sensor: the eye earns depth from the
pair, the world's labels are not a judge (`vision-laws` §8), and the viewer sees the eye's own frame.

Shared-memory layout (one block, all offsets 8-aligned, all scalars f64 — an aligned 8-byte store
is atomic on x86-64, and every slot is seqlock-guarded anyway):

  header f64[16]   magic · write_idx (last COMPLETE slot) · frame_ctr · host fps EMA · ready flag · the
                   source's law numbers · viewer fps
  ctrl   f64[16]   motor seq/steer/throttle · stop flag · server heartbeat (wall ts) · fovea · view wanted ·
                   the frame the eye took
  hits   f64[2+64*2]  crash-event ring: head counter + 64×(kinds, impact_speed) — the host queues every
                   contact here, so a slow sampler misses nothing (it ORs kinds / maxes speed since its read)
  slot×K           seq_head · meta f64[16] (sim_time · offroad · world speed · the body's channels · pitch/roll ·
                   eye height) · left eye u8 · seq_tail (writer never touches write_idx's slot)
  right×2          the stereo PAIR of ONE tick (left ⊕ right eye) on its own tiny seqlock ring — the input is
                   a pair, there is no mono mode
"""
from __future__ import annotations

import numpy as np

_ALIGN = 8


def _al(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


#: слотов кадра в кольце — ОДНО объявление на обе стороны: хост и субстрат строят одну раскладку из него
RING_SLOTS = 4

# ── header cells ─────────────────────────────────────────────────────────────
H_MAGIC = 0; H_WRITE_IDX = 1; H_FRAME_CTR = 2; H_FPS_EMA = 3; H_READY = 4
H_DL_FOV = 5; H_DL_V = 6; H_DL_EYE_H = 7; H_DL_BASE = 8
H_JPEG_FPS = 9
# ⊗ `H_S` (масштаб рендера) снят 09-10: оба глаза — кадр камеры тела, и зрителю отдаётся он же
# ⊗ геометрия (w · h · K), признак пары, шаг правого глаза, целевой fps и флаг ошибки сняты 09-13: их не читал никто
#   (обе стороны знают w · h из конфига, K объявлен выше, пара — контракт, ошибку хоста видит `proc.poll()`)
# ⊗⊗⊗⊗ ЭТИ ПЯТЬ ОБЪЯВЛЕНИЙ БЫЛИ УДАЛЕНЫ ВМЕСТЕ С ПЕРЕЕЗДОМ ДАЛЬНОСТИ (`3bd1a616`), А ИХ
# УПОТРЕБЛЕНИЯ ОСТАЛИСЬ. Пропали `_HEADER_N`, `_CTRL_N` и ВЕСЬ блок ячеек `C_*`; `DriveRing.__init__`
# с тех пор падает `NameError` на первой же строке раскладки. Это значит, что НЕ РАБОТАЛ ни живой
# заезд в CARLA, ни браузерный free-run — то есть весь путь через КОЛЬЦО, неделю.
# ⚠⚠ И почему этого не заметил НИ ОДИН гейт: все ездовые пробы ходят в мир НАПРЯМУЮ
# (`MetaDriveWorld` в `drive_reference_probe`) либо по ЗАПИСЯМ, а кольцо не трогает никто. Тракт,
# у которого нет ни одного прибора, умирает молча — и «работа, которая падает, быстрая» здесь в
# предельной форме: она не падала, её просто не звали.
# ⊙ Числа восстановлены из коммита-предшественника; нынешние ячейки заголовка кончаются на 9
# (`H_JPEG_FPS`), так что 16 держит с запасом, а `H_DL_*` уже переименованы переездом.
_HEADER_N = 16
_MAGIC = 47821.0  # 0xBADD

# ── ctrl cells (субстрат → мир) ──────────────────────────────────────────────
C_SEQ = 0; C_STEER = 1; C_THROTTLE = 2; C_STOP = 3; C_HEARTBEAT = 4
C_FOVEA_CX = 5; C_FOVEA_CY = 6; C_FOVEA_R = 7      # взгляд, которым владеет ТОНКИЙ тик (~16 Гц)
C_VIEW_WANTED = 8
C_TAKEN = 9                                         # ⊙ кадр, который взял глаз (seq): мир судьи рендерит
#                                                     следующий только после него (09-11)
# ⊗ C_LOOK (поворот глаза, градусы) снят 09-13 с мозжечком: тонкий ход несёт руль и педаль, хост читал его и выбрасывал
# ⊗ C_REVERSE снят 09-10: задний ход субстрата снесён 08-25, бит не поднимал никто, а задний вид хоста
#   жил только ради него (спинальный рефлекс хоста сдаёт назад вслепую — вид ему не нужен)
# ⊗ C_SWAY снят: стойка головы не имела читателя ни на одном этаже (см. `process/body`)
#                                                     разнос стоек и есть БАЗА параллакса
_CTRL_N = 16

_HITS_CAP = 64

# ── ready JPEG (host → server) ───────────────────────────────────────────────
# Кадр мира кодируется СБОКУ ОТ СЕРВЕРА: PIL отпускает GIL на своих C-проходах, поэтому петля мира
# рядом этого почти не чувствует, а сервер не платит ничем.
# ⊗⊗⊗⊗ ЗДЕСЬ ЖИЛ ОВЕРЛЕЙ ВЬЮЕРА, И ОН БЫЛ СЛЕДОМ ПОЛЯ ПРОХОДИМОСТИ: изохроны, спуск по BEV, веер
# возможностей, гонимые фьючерсы движущихся. Поле снесено 08-28 — а у оверлея и ДО ТОГО было НОЛЬ
# писателей и НОЛЬ читателей: `write_overlay`/`read_overlay` не звал никто. Снят вместе со своим
# блоком разделяемой памяти (bev · btraj · четыре полосы · movers · trow · phi на всю сетчатку).
_JPEG_CAP = 768 * 1024              # кадр камеры тела 1024×576 при q72 — ~100…250 КБ

# ── slot meta cells ──────────────────────────────────────────────────────────
# ⊗ `S_NAV` СНЯТ 08-28 вместе с полем проходимости: подсказку навигатора читал ровно один
# потребитель — поле, — а её ПОСЛЕДНИЙ вызов был тем самым, который не связывался с сигнатурой
# и три дня валил толстый тик. Номера сдвинуты: слот, который никто не пишет, есть ложь о ширине
# контракта. Доступ везде ПО ИМЕНИ, так что сдвиг виден только здесь.
# ⊗ Телеметрия зрителя (колесо · x машины · доля маршрута · круги и их часы · светофор) снята 09-13: в рантайме её не
#   читал никто, зритель читает руль из `motor`. `S_SPEED` остаётся — темп мира по позе читает СУДЬЯ
#   (`lived_judge_probe`: высот глаза в секунду / 2.6 — семейство хоста, назад в долю проектной скорости).
# ⊗ Горизонт и курс кадра в долях (`S_HORIZON`/`S_HEADING`) сняты 09-13: горизонт есть СЛЕДСТВИЕ посадки, а посадка
#   едет своим числом (`S_PITCH`); читателя у долей в рантайме не было.
S_SIM_TIME = 0; S_OFFROAD = 1; S_SPEED = 2
# ⊗⊗⊗⊗ ВЕСТИБУЛЯР ДО 08-25 В КОНТРАКТЕ НЕ БЫЛ ВОВСЕ.
# `feed_video_frame` берёт `g_lat`/`g_lon` умолчанием `0.0`, а кольцевой путь их не передавал ⇒ на
# ВСЯКОМ прогоне через кольцо (в том числе на всей живой CARLA) `_yaw_body = g_lat/v` был
# тождественно НОЛЬ — та самая величина, на которой с 08-18 стои́т ВЕСЬ ПОРЯДОК ТИКА («пока своё
# движение неизвестно, предсказывать нечем»). Внутрипроцессный путь их передаёт (`drive_runner`),
# кольцевой молчал, и различить два пути было нечем: ноль есть законное значение на прямой.
# ⊙ Потребители названы ДО провода и живые: `runtime_sensors._feel_load` (прожитая перегрузка, `vest_lat`/`vest_lon`)
# и `Stream._intake` (отолиты ведут скорость тела между чтениями поля).
S_G_LAT = 3; S_G_LON = 4
# ⊙ РЫСКАНИЕ СВОИМ ЧИСЛОМ, а не делением. У CARLA это ГИРОСКОП (`sensor.other.imu`, полукружные
# каналы), у MetaDrive — своё поле `yaw_rate`. Мерено 08-25 на живой CARLA: гироскоп даёт corr
# **+0.821** с истиной мира при СКО 0.157 рад/с против её 0.158, а деление `g_lat/v` — corr **+0.122**
# при СКО **1.229**, то есть ВОСЕМЬМЕРО шумнее судимой величины.
S_YAW = 5
# ⊗⊗⊗⊗ ВЫСОТА ГЛАЗА ПЕРЕЕХАЛА ИЗ ЗАГОЛОВКА В КАДР. В `init_header` про неё написано «про ПОСАДКУ
# камеры, она за прогон не меняется — потому и в заголовке»; мерено 08-25 на записи: **СКО 63.6 мм
# при размахе 308** (уклон дороги ⊕ подвеска), то есть довод был неверен ровно так же, как для
# горизонта («мир меряет его по первому кадру» — та же ложь, только медленнее).
# ⊙ Заголовок остаётся ПЕРВЫМ объявлением (до кадров его взять неоткуда), кадр его уточняет.
S_EYE_H = 6
# ⊙ Посадка и крен едут СВОИМИ числами, а не восстанавливаются обратным ходом из горизонта:
# горизонт есть СЛЕДСТВИЕ посадки, и выводить причину из следствия значит завести вторую правду.
# ⊙ Тангаж и крен КУЗОВА, рад — с позы тела, которую мир и так держит (09-13; прежде слоты стояли честно пустыми):
#   `seat_pitch` = наклон глаза ВНИЗ от своей дороги (= −тангаж UE, тот положителен носом вверх), тот же знак, что у
#   `Recording.seat_pitch`; читает смена посадки в `Stream._intake`. Знак судит `carla_body_sense_probe` ①.
# ⊗ 09-15: КРЕН ЖДЁТ ПОТРЕБИТЕЛЯ. Его читал только вестибулярный слот коры (`_feel_gravity` → `adapters/vestibular`),
#   а коры нет; канал и адаптер живы, органа, который ими чувствует «где низ», сейчас нет.
S_PITCH = 7; S_ROLL = 8
S_STEER = 9; S_THROTTLE = 10       # ⊙ 09-15: ПРИМЕНЁННЫЙ акт — чем на самом деле вели машину этот тик (руки водителя
                                    #   под автопилотом, своя команда при своём руле); читает тонкий путь как акт (40 · 6)
_META_N = 16


class DriveRing:
    """Both ends of the shared-memory protocol — the host WRITES, the server READS; the ctrl block
    flows the other way. One class so the layout lives in exactly one place."""

    def __init__(self, shm, w: int, h: int):
        self.shm = shm
        self.w, self.h, self.K = int(w), int(h), RING_SLOTS
        K = self.K
        ret_n = h * w * 3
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
        # right-pair ring (2 slots): seq_head + f64[2] meta + left + right + tail
        self._o_right = off
        ro = _al(4 * 8)
        self._ro_left = ro; ro += _al(ret_n)
        self._ro_right = ro; ro += _al(ret_n)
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
                "ret": np.frombuffer(buf, np.uint8, h * w * 3, offset=b + self._so_ret).reshape(h, w, 3),
                "tail": f8(b + self._so_tail, 1),
            })
        self._rights = []
        for i in range(2):
            b = self._o_right + i * self._right_bytes
            self._rights.append({
                "hdr": f8(b, 4),   # [seq_head, sim_time, pad, pad]
                "left": np.frombuffer(buf, np.uint8, h * w * 3, offset=b + self._ro_left).reshape(h, w, 3),
                "right": np.frombuffer(buf, np.uint8, h * w * 3, offset=b + self._ro_right).reshape(h, w, 3),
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
        hd[H_WRITE_IDX] = -1.0; hd[H_FRAME_CTR] = 0.0
        # ⊙ Контракт источника — две величины и обе именованные (08-04). Прежде кольцо несло
        # пять: масштаб закона канала, темп и три числа подогнанной линейки дороги, из них
        # одно — ширина МОЕГО тела. Поле дальность у канала больше не спрашивает, линейка
        # выводится из угла, тело знает себя само.
        # ⊙ ВЫСОТА ГЛАЗА И РАЗНОС ГЛАЗ ЕДУТ ТЕМ ЖЕ КОНТРАКТОМ (08-07): орган глубины строит ими
        # вергенцию и плоскость пола, а живой хост — единственный путь, где мир и субстрат сидят в
        # РАЗНЫХ процессах, то есть разъехаться им проще всего. Обе величины про ПОСАДКУ камеры, она
        # за прогон не меняется — потому и в заголовке, а не в кадре (высоту глаза кадр уточняет, `S_EYE_H`).
        # ⊙ Проектный темп — В МЕТРАХ В СЕКУНДУ (`V_DESIGN_MS`): тело живёт в метрах, и его темп честен в одной единице.
        hd[H_DL_FOV] = float(depth_law["fov_deg"]); hd[H_DL_V] = float(depth_law["v_design"])
        hd[H_DL_EYE_H] = float(depth_law["eye_h"])
        hd[H_DL_BASE] = float(depth_law["baseline"])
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
        self.header[H_FRAME_CTR] = float(ctr)

    def publish_right(self, left, right, ctr: int, sim_time: float) -> None:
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
        """Последний кадр, который взял глаз (seq): мир судьи ждёт его, прежде чем тикнуть дальше."""
        return int(self.ctrl[C_TAKEN])

    # ── server side ──────────────────────────────────────────────────────────
    def ready(self) -> bool:
        return self.header is not None and self.header[H_MAGIC] == _MAGIC and self.header[H_READY] == 1.0

    def depth_law(self, meta=None) -> dict:
        """Контракт кольца: оптика из заголовка (объявлена раз за прогон), тело и поза глаза — ИЗ МЕТЫ КАДРА: они
        меняются с каждым кадром. Без меты их нет вовсе — величина, которой нет, не подставляется умолчанием."""
        hd = self.header
        law = {"fov_deg": float(hd[H_DL_FOV]), "v_design": float(hd[H_DL_V]),
               "eye_h": float(hd[H_DL_EYE_H]), "baseline": float(hd[H_DL_BASE])}
        if meta is not None:
            # ⊙ ТЕЛО ЕДЕТ ТЕМ ЖЕ КАДРОМ, что и картинка, и по той же причине: обе суть факты
            # ЭТОГО МИГА, и разъехаться им нельзя.
            law["g_lat"] = float(meta[S_G_LAT])
            law["g_lon"] = float(meta[S_G_LON])
            law["yaw_rate"] = float(meta[S_YAW])
            law["seat_pitch"] = float(meta[S_PITCH])
            law["roll"] = float(meta[S_ROLL])
            # ⊙ ВРЕМЯ МИРА ЭТОГО КАДРА — тот же факт мига (09-11): им тело метит свои интегралы, и шаг мира берёт
            #   их на СВОЁМ кадре (`Body.take(at)`), а не в миг стенки, когда до них дошёл
            law["t"] = float(meta[S_SIM_TIME])
            law["steer"] = float(meta[S_STEER])
            law["throttle"] = float(meta[S_THROTTLE])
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
               "left": best["left"].copy(), "right": best["right"].copy()}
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

def _draw_pov(frame, fovea, quality: int = 72) -> bytes:
    """Encode the world's fresh frame with ONLY the fovea focus ring on it. The field's waves
    (isochrones, the chosen descent, the possibility fan, the movers' raced futures) all moved to the
    «как понимает» isometric panel — the POV now shows just what the eye SEES plus WHERE it looks (Igor
    2026-07-05: «раз появилась изо-карта, с картинки убрать всё кроме фовеа»)."""
    import io
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame)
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
        frame = shared["frame"]
        ctr = shared["ctr"]                         # хост пишет кадр раньше номера — до номера кадра нет
        if frame is None or ctr is None or ctr == last_ctr:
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


# ── the frame's meta — the world host writes it with every frame ──────────────────

def _meta_from(world, sim_time: float) -> "np.ndarray":
    m = np.zeros(_META_N)
    m[S_SIM_TIME] = sim_time
    m[S_OFFROAD] = 1.0 if world.offroad else 0.0
    m[S_SPEED] = float(world.speed)
    # ⊙ ПРОЖИТАЯ ПЕРЕГРУЗКА, ПОСАДКА И КРЕН — факты ТЕЛА, и они едут тем же кадром, что и картинка, иначе разъедутся
    # с ней ровно как разъезжалась поза глаза до 08-14.
    m[S_G_LAT] = float(world.g_lat)
    m[S_G_LON] = float(world.g_lon)
    m[S_YAW] = float(world.yaw_rate)
    m[S_PITCH] = float(world.seat_pitch)
    m[S_ROLL] = float(world.roll)
    m[S_EYE_H] = float(world.eye_h)
    m[S_STEER] = float(world.steer)
    m[S_THROTTLE] = float(world.throttle)
    return m

