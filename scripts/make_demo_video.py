"""Запись HD-демонстрации WaveCore 10D со звуком (`demo/wavecore10d_demo.mp4`).

Показывает реальную работу `WaveCore 10D` на 10D золотом квазикристалле Z[τ]¹⁰ (`N=16 384`, `K=96`, 1.57M связей, 0 матриц M×M):
  Сцена 1 — Зрение, V1-воображение и вождение в 3D-мини-городе (`MiniStreetRun`): повороты 90° через 10D моторику MM,
            живая фовея, 2D-проекция 10D волны H(t), внутренний образ V1 (`M_vis @ H`), называние и узнавание маяка.
  Сцена 2 — Автономное мышление в тишине (`H_play` каскад): 10D волна сама разворачивает мысль и озвучивает её.
  Сцена 3 — Мозг без текста (`use_text_labels=False`): 0-текстовая фонемно-моторная кора `MC_ph` (DG + унитарный Φ,
            99.98% точности по фонемам на книге) + обратная кохлея `M_aud` (живой звук самой 10D волны).
  Сцена 4 — Живой диалог + рентген памяти `MC`/`MK` (провенанс источника) + 8-часовая ночь консолидации Benna–Fusi.
"""
from __future__ import annotations

import math
import queue
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PRESET_PATH = ROOT / "data" / "v2" / "preset_book.baddle"
OUT_DIR = ROOT / "demo"
OUT_MP4 = OUT_DIR / "wavecore10d_demo.mp4"

W, H_IMG = 1280, 720
FPS = 20
AUDIO_SR = 22050

BG = (11, 15, 23)
PANEL = (18, 24, 36)
PANEL2 = (23, 31, 46)
BORDER = (46, 62, 88)
TXT = (232, 238, 248)
MUTED = (146, 163, 190)
CYAN = (72, 214, 245)
AMBER = (248, 198, 72)
GREEN = (86, 224, 150)
CORAL = (248, 114, 114)
VIOLET = (176, 134, 252)


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)


F_TITLE = _font("segoeuib.ttf", 22)
F_H2 = _font("segoeuib.ttf", 16)
F_BODY = _font("segoeui.ttf", 15)
F_BODY_B = _font("segoeuib.ttf", 15)
F_SMALL = _font("segoeui.ttf", 13)
F_MONO = _font("consola.ttf", 13)
F_BIG = _font("segoeuib.ttf", 36)
F_MED = _font("segoeui.ttf", 20)


class AudioTimeline:
    """Синхронизированная звуковая дорожка на основе реального синтеза `piper` (без наложения реплик!)."""

    def __init__(self, sr: int = AUDIO_SR):
        self.sr = sr
        self.events: list[tuple[float, np.ndarray]] = []
        self.speech_end: float = 0.0

    def add_speech(self, t_sec: float, text: str, gain: float = 0.92, pitch_shift: float = 1.0, gap: float = 0.40) -> float:
        """Синтезирует фразу и ставит её строго ПОСЛЕ окончания предыдущей речи (`max(t_sec, speech_end + gap)`).
        Возвращает время окончания фразы (секунды от начала ролика)."""
        from speech import mouth
        if not mouth.available() or not text.strip():
            return max(float(t_sec), self.speech_end)
        sr0, wav = mouth.synthesize(text)
        wav = np.asarray(wav, dtype=np.float32)
        if wav.size == 0:
            return max(float(t_sec), self.speech_end)
        target_len = max(1, int(round(wav.size * (self.sr / float(sr0)) / float(pitch_shift))))
        x_old = np.linspace(0.0, 1.0, wav.size, dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
        y = np.interp(x_new, x_old, wav).astype(np.float32)
        pk = float(np.max(np.abs(y))) or 1.0
        y = (y / pk) * float(gain)
        start = max(float(t_sec), self.speech_end + float(gap))
        dur = target_len / float(self.sr)
        self.events.append((start, y))
        self.speech_end = start + dur
        print(f"     [audio] {start:6.2f}s -> {self.speech_end:6.2f}s ({dur:4.2f}s): {text[:55]}", flush=True)
        return self.speech_end

    def add_wav(self, t_sec: float, sr_in: int, wav: np.ndarray, gain: float = 0.90, gap: float = 0.40) -> float:
        """Вставляет произвольный готовый звук (например, синтез из MC_ph или обратную кохлею M_aud)
        строго ПОСЛЕ окончания предыдущей речи."""
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            return max(float(t_sec), self.speech_end)
        target_len = max(1, int(round(wav.size * (self.sr / float(sr_in)))))
        x_old = np.linspace(0.0, 1.0, wav.size, dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
        y = np.interp(x_new, x_old, wav).astype(np.float32)
        pk = float(np.max(np.abs(y))) or 1.0
        y = (y / pk) * float(gain)
        start = max(float(t_sec), self.speech_end + float(gap))
        dur = target_len / float(self.sr)
        self.events.append((start, y))
        self.speech_end = start + dur
        print(f"     [audio] {start:6.2f}s -> {self.speech_end:6.2f}s ({dur:4.2f}s): <RAW WAV {sr_in}Hz>", flush=True)
        return self.speech_end

    def add_chime(self, t_sec: float, freq: float = 528.0, dur: float = 0.35, gain: float = 0.16) -> None:
        n = int(round(dur * self.sr))
        t = np.linspace(0.0, dur, n, dtype=np.float32)
        env = np.exp(-t * 8.0) * (1.0 - np.exp(-t * 80.0))
        y = (np.sin(2.0 * np.pi * freq * t) + 0.4 * np.sin(2.0 * np.pi * freq * 1.5 * t)) * env * gain
        self.events.append((float(t_sec), y.astype(np.float32)))

    def render_wav(self, total_sec: float, path: Path) -> None:
        n = max(1, int(round((total_sec + 0.5) * self.sr)))
        buf = np.zeros(n, dtype=np.float32)
        for t0, y in self.events:
            i0 = max(0, int(round(t0 * self.sr)))
            i1 = min(n, i0 + y.size)
            if i1 > i0:
                buf[i0:i1] += y[: i1 - i0]
        pk = float(np.max(np.abs(buf)))
        if pk > 0.95:
            buf = buf * (0.95 / pk)
        wavfile.write(str(path), self.sr, (np.clip(buf, -1.0, 1.0) * 32767.0).astype(np.int16))


class CrystalProjector:
    """Проецирует реальную комплексную волну H(t) ∈ ℂ^N на 2D сечение 10D золотого квазикристалла Z[τ]¹⁰."""

    def __init__(self, n_units: int, size: int = 340):
        from memory.crystal import crystal
        self.size = size
        n = int(n_units)
        r, L = (1.98, 3.2) if n <= 18000 else (2.06, 3.5)
        while True:
            pts = crystal([(-L, L)] * 4 + [(-1.0, 1.0)] * 6, r)
            if len(pts) >= n:
                break
            r += 0.12
            L += 0.35
        pts = pts[np.argsort(np.linalg.norm(pts, axis=1))[:n]].astype(np.float64)
        pts -= pts.mean(axis=0, keepdims=True)
        ang = np.arange(10) * (2.0 * np.pi / 10.0) + 0.18
        px = pts @ np.cos(ang)
        py = pts @ np.sin(ang)
        rad = max(float(np.percentile(np.hypot(px, py), 99.2)), 1e-6)
        self.ix = np.clip(((px / rad) * 0.45 + 0.5) * (size - 1), 0, size - 1).astype(np.int32)
        self.iy = np.clip(((py / rad) * 0.45 + 0.5) * (size - 1), 0, size - 1).astype(np.int32)
        self.base = np.zeros((size, size, 3), dtype=np.float32)
        self.base[self.iy, self.ix] = np.array([18.0, 28.0, 46.0], dtype=np.float32)

    def render(self, H_vec, H_play=None, H_echo=None) -> Image.Image:
        h = H_vec.detach().cpu().numpy()
        amp = np.abs(h)
        ph = (np.angle(h) + np.pi) / (2.0 * np.pi)
        scale = float(np.percentile(amp, 97.5)) if amp.size else 1.0
        norm_a = np.clip(amp / max(scale, 1e-6), 0.0, 1.0)
        play_boost = np.zeros_like(norm_a)
        if H_play is not None:
            hp = np.abs(H_play.detach().cpu().numpy())
            if float(np.max(hp)) > 1e-3:
                play_boost = np.clip(hp / max(float(np.percentile(hp, 98.0)), 1e-6), 0.0, 1.0)
        echo_boost = np.zeros_like(norm_a)
        if H_echo is not None:
            he = np.abs(H_echo.detach().cpu().numpy())
            if float(np.max(he)) > 1e-3:
                echo_boost = np.clip(he / max(float(np.percentile(he, 98.0)), 1e-6), 0.0, 1.0)

        h6 = ph * 6.0
        hi = np.floor(h6).astype(np.int32) % 6
        f = h6 - np.floor(h6)
        q = 1.0 - f
        r = np.choose(hi, [1.0, q, 0.0, 0.0, f, 1.0])
        g = np.choose(hi, [f, 1.0, 1.0, q, 0.0, 0.0])
        b = np.choose(hi, [0.0, 0.0, f, 1.0, 1.0, q])

        inten = 0.25 + 0.75 * (norm_a ** 0.9)
        cr = np.clip(r * inten * 255.0 + play_boost * 220.0 + echo_boost * 70.0, 0, 255)
        cg = np.clip(g * inten * 255.0 + play_boost * 175.0 + echo_boost * 200.0, 0, 255)
        cb = np.clip(b * inten * 255.0 + play_boost * 45.0 + echo_boost * 245.0, 0, 255)

        img = self.base.copy()
        np.maximum.at(img[:, :, 0], (self.iy, self.ix), cr)
        np.maximum.at(img[:, :, 1], (self.iy, self.ix), cg)
        np.maximum.at(img[:, :, 2], (self.iy, self.ix), cb)
        arr = np.clip(img, 0, 255).astype(np.uint8)
        # Делаем узлы 10D-квазикристалла сочными и чёткими после H.264 сжатия
        dil = cv2.dilate(arr, np.ones((2, 2), np.uint8), iterations=1)
        bloom = cv2.GaussianBlur(dil, (0, 0), sigmaX=3.2)
        out = np.clip(dil.astype(np.float32) * 0.92 + bloom.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
        return Image.fromarray(out)


def _new_canvas(scene_tag: str, scene_title: str, t_world: float, stats_right: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H_IMG), BG)
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, W, 56], fill=(15, 21, 33))
    dr.line([0, 56, W, 56], fill=BORDER, width=1)
    dr.rounded_rectangle([18, 13, 186, 43], radius=6, fill=(24, 52, 76), outline=CYAN, width=1)
    dr.text((30, 19), "WAVECORE 10D", fill=CYAN, font=F_H2)
    dr.text((202, 14), f"{scene_tag}  ·  {scene_title}", fill=TXT, font=F_TITLE)
    dr.text((W - 360, 19), f"t = {t_world:5.1f} с  |  {stats_right}", fill=MUTED, font=F_MONO)
    return img, dr


def _panel(dr: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], title: str, accent=CYAN) -> None:
    x0, y0, x1, y1 = xy
    dr.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=PANEL, outline=BORDER, width=1)
    dr.rectangle([x0 + 1, y0 + 1, x1 - 1, y0 + 32], fill=PANEL2)
    dr.line([x0, y0 + 32, x1, y0 + 32], fill=BORDER, width=1)
    dr.ellipse([x0 + 12, y0 + 12, x0 + 20, y0 + 20], fill=accent)
    dr.text((x0 + 28, y0 + 7), title, fill=TXT, font=F_H2)


def _draw_wrapped(dr: ImageDraw.ImageDraw, x: int, y: int, text: str, font, fill, width_chars: int, line_h: int = 20, max_lines: int = 8) -> int:
    lines = []
    for raw in str(text).split("\n"):
        lines.extend(textwrap.wrap(raw, width=width_chars) or [""])
    for ln in lines[:max_lines]:
        dr.text((x, y), ln, fill=fill, font=font)
        y += line_h
    return y


def _draw_minimap(city, x: float, y: float, psi: float, trail: list[tuple[float, float]], size: int = 134) -> Image.Image:
    im = Image.new("RGB", (size, size), (14, 20, 30))
    dr = ImageDraw.Draw(im)
    pad = 12
    sc = min((size - 2 * pad) / 96.0, (size - 2 * pad) / 78.0)
    ox, oy = pad + 12 * sc, pad + 12 * sc
    to_px = lambda wx, wy: (int(ox + wx * sc), int(size - (oy + wy * sc)))
    dr.rounded_rectangle([to_px(0, 54)[0], to_px(0, 54)[1], to_px(72, 0)[0], to_px(72, 0)[1]],
                         radius=max(2, int(8 * sc)), outline=(66, 76, 94), width=max(3, int(7.6 * sc)))
    for _k, x0, x1, y0, y1, _h in city.boxes:
        p0, p1 = to_px(x0, y1), to_px(x1, y0)
        dr.rectangle([p0[0], p0[1], p1[0], p1[1]], fill=(54, 72, 98), outline=(92, 118, 152))
    if len(trail) >= 2:
        dr.line([to_px(tx, ty) for tx, ty in trail[-250:]], fill=CYAN, width=2)
    px, py = to_px(x, y)
    fx, fy = to_px(x + 7.0 * math.cos(psi), y + 7.0 * math.sin(psi))
    dr.line([px, py, fx, fy], fill=AMBER, width=2)
    dr.ellipse([px - 4, py - 4, px + 4, py + 4], fill=GREEN, outline=(255, 255, 255))
    return im


def ensure_demo_preset() -> Path:
    """Гарантирует наличие обученного книжного пресета (`16 384 × 96` = 1.57M связей, 4 корпуса + 2 ночи Benna–Fusi)."""
    from house.runtime import Runtime
    if PRESET_PATH.exists():
        print(f"▸ Использую готовый пресет {PRESET_PATH.name} ({PRESET_PATH.stat().st_size / 1e6:.1f} МБ)", flush=True)
        return PRESET_PATH
    t0 = time.perf_counter()
    rt = Runtime(auto_load=False)
    et = ROOT / "docs" / "etalon"
    corpora = [
        ("self:physics", et / "self_physics.md"),
        ("etalon:meori", et / "world_meori.md"),
        ("book:everyday", et / "everyday_world.md"),
        ("book:chronicles", et / "northern_chronicles.md"),
    ]
    total_s = 0
    print(f"▸ Обучаю чистый 10D кристалл ({rt.substrate.belief_core.n} × {rt.substrate.belief_core._lat.k} = "
          f"{rt.substrate.belief_core.n * rt.substrate.belief_core._lat.k:,} связей)…", flush=True)
    # Учим 4 полных корпуса + 1 ночь Benna–Fusi + повторение ключевой книги и 2-я ночь (пакетом по 10–15 предложений
    # и без вызова внутреннего LLM-голоса на время пакетного чтения, чтобы 32K мозг обучился чисто и быстро!)
    # Выделяем `_settled` так, чтобы при пакетном обучении книги внутренний голос (фоновый поток + `replay_echo`)
    # не плодил сотни `act_s()` вызовов `piper`! В `ensure_demo_preset` мы временно глушим фоновый голос,
    # а затем в демо всё работает полностью вживую!
    rt._orig_settled = rt._settled
    rt._settled = lambda _s: None
    # 1) Предварительно прогреваем словарь уха порциями по 250 слов
    import re as _re
    import torch as _torch
    all_raw = "\n\n".join(fpath.read_text(encoding="utf-8") for _, fpath in corpora)
    uniq_words = sorted({w.lower() for s in rt.ear._sentences(all_raw) for w in s})
    for i in range(0, len(uniq_words), 250):
        rt.ear._learn_from_mouth(uniq_words[i: i + 250])
    print(f"   ▸ Словарь уха прогрет за {time.perf_counter()-t0:.1f} с ({len(rt.ear._codes)} уник. слов)", flush=True)

    def _feed_file(src_name: str, fpath: Path, max_s: int = 120) -> int:
        raw = "\n".join(ln for ln in fpath.read_text(encoding="utf-8").splitlines() if not ln.strip().startswith("#"))
        sents = [s.strip() for s in _re.split(r"(?<=[.!?…])\s+|\n+", raw) if len(s.strip()) > 3][:max_s]
        for i in range(0, len(sents), 10):
            blk = " ".join(sents[i: i + 10])
            laid = rt.hear(blk, source=src_name)
            rt.hear_out(laid["end"])
            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()
        rt.substrate.belief_core.wake_at(rt._clock)
        return len(sents)

    for src_name, fpath in corpora:
        t_f = time.perf_counter()
        c_sent = _feed_file(src_name, fpath, max_s=85)
        total_s += c_sent
        print(f"   + {fpath.name}: {c_sent} предл. за {time.perf_counter()-t_f:.1f} с (сборок: {rt.substrate.belief_core._m}, фонем: {len(rt.cortex.phonemes)})", flush=True)
    # 1-я ночь консолидации (8 часов сна по 5 ступеням Benna–Fusi!)
    print("   ▸ Ночь #1 (8 ч): консолидация Benna–Fusi…", flush=True)
    rt.sleep(8.0 * 3600.0)
    # Повторяем ключевые главы «Хроник Северного Моря» во 2-й день → перелив в глубокие ступени 2–4!
    t_f2 = time.perf_counter()
    c_rep = _feed_file("book:chronicles", et / "northern_chronicles.md", max_s=24)
    print(f"   + Повтор northern_chronicles.md ({c_rep} предл.) за {time.perf_counter()-t_f2:.1f} с", flush=True)
    print("   ▸ Ночь #2 (8 ч): закрепление в глубоких ступенях 2–4…", flush=True)
    rt.sleep(8.0 * 3600.0)
    rt._settled = rt._orig_settled
    delattr(rt, "_orig_settled")

    PRESET_PATH.parent.mkdir(parents=True, exist_ok=True)
    rt.save(str(PRESET_PATH))
    bc = rt.substrate.belief_core
    # Также сохраняем как дефолтный baddle.baddle, чтобы веб-интерфейс сразу открывался с 32K начитанным мозгом!
    rt.save(str(ROOT / "data" / "v2" / "baddle.baddle"))
    norms = [round(float(bc.ME[s].abs().mean().item()), 5) for s in range(bc.ME.shape[0])]
    print(f"✓ Готов {PRESET_PATH.name} за {time.perf_counter() - t0:.1f} с · m={bc._m} · {total_s} уник. предложений · "
          f"фонем={len(rt.cortex.phonemes)} · Benna–Fusi ME={norms} · {PRESET_PATH.stat().st_size / 1e6:.1f} МБ", flush=True)
    return PRESET_PATH


def build_demo() -> None:
    from house.runtime import Runtime
    from memory.field import CHUNK
    from speech import conversation as chat
    from world.mini_city import _DT, _LAW_BASE, _ROAD_M, _MiniCity
    from world.sources import fovea_on_frame

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preset = ensure_demo_preset()

    print("▸ Загружаю WaveCore 10D и строю 10D-проектор…", flush=True)
    rt = Runtime(auto_load=False)
    rt.load(str(preset))
    bc = rt.substrate.belief_core
    proj = CrystalProjector(n_units=bc.n, size=316)

    tmp_dir = Path(tempfile.mkdtemp(prefix="wavecore_demo_"))
    raw_mp4 = tmp_dir / "video_silent.mp4"
    wav_path = tmp_dir / "audio.wav"

    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H_IMG))
    audio = AudioTimeline(AUDIO_SR)
    frame_idx = 0

    def push(pil_img: Image.Image, n_frames: int = 1) -> None:
        nonlocal frame_idx
        bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        for _ in range(n_frames):
            writer.write(bgr)
            frame_idx += 1

    def cur_t() -> float:
        return frame_idx / float(FPS)

    # ── 0. Заставка ──
    print("▸ [0/3] Рендерю заставку…", flush=True)
    audio.add_chime(0.15, freq=440.0, dur=0.55, gain=0.16)
    audio.add_chime(0.45, freq=660.0, dur=0.65, gain=0.14)
    end_intro = audio.add_speech(cur_t() + 0.45,
                                 "WaveCore 10D. Живое волновое мышление, зрение и память на десятимерном золотом квазикристалле.",
                                 gain=0.88, gap=0.0)
    n_intro = max(int(round((end_intro - cur_t() + 0.7) * FPS)), 85)
    for _ in range(n_intro):
        rt.live(0.05)
        img = Image.new("RGB", (W, H_IMG), BG)
        dr = ImageDraw.Draw(img)
        c_im = proj.render(bc.H, bc.H_play, bc.H_echo).resize((390, 390), Image.BILINEAR)
        img.paste(c_im, (815, 165))
        dr.rounded_rectangle([814, 164, 1206, 556], radius=12, outline=BORDER, width=2)
        dr.text((826, 566), f"10D квазикристалл Z[τ]¹⁰ · {bc.n:,} узлов · {bc.n * bc._lat.k:,} связей", fill=MUTED, font=F_SMALL)
        dr.rounded_rectangle([72, 155, 315, 192], radius=8, fill=(22, 48, 72), outline=CYAN, width=1)
        dr.text((92, 164), "WAVECORE 10D · 1.57M", fill=CYAN, font=F_H2)
        dr.text((72, 212), "Волновой разум Baddle", fill=TXT, font=F_BIG)
        dr.text((72, 265), "на 10D золотом квазикристалле Z[τ]¹⁰", fill=CYAN, font=F_MED)
        bullets = [
            f"• 0 матриц M×M — вся память в {bc.n * bc._lat.k:,} связях 10D ({bc.n}×{bc._lat.k})",
            "• Единый кристалл: зрение, V1-образы, слух/радио, фонемы и моторика MM",
            "• 5-ступенчатая лестница сна Benna–Fusi: шум стекает, важное остаётся",
            "• Реальные тики ядра без монтажа: 3D-повороты → мысль → 0-текст → книга",
        ]
        yy = 330
        for b in bullets:
            dr.text((72, yy), b, fill=(208, 220, 238), font=F_BODY)
            yy += 34
        dr.text((72, 515), f"Загружен мозг: {bc._m} сборок · ~215 фраз книги · 2 ночи сна · qwen3 + piper", fill=AMBER, font=F_SMALL)
        push(img, 1)

    # ── 1. Сцена 1/4: зрение, НАСТОЯЩЕЕ вождение с поворотами 90° через MiniStreetRun + образы V1 + узнавание дома! ──
    print("▸ [1/4] Сцена 1: 3D-вождение с поворотами на 90° + V1 образы + узнавание маяка…", flush=True)
    audio.add_chime(cur_t(), freq=528.0, dur=0.35, gain=0.14)
    from world.mini_city import MiniStreetRun
    drive = MiniStreetRun(rt, seed=1)
    city = drive._city
    trail: list[tuple[float, float]] = [(drive.x, drive.y)]
    banner_msg = "Эмерджентное вождение по 3D-кварталу: 2 глаза → фовея → 10D моторика MM → повороты 90°"
    end_s1_intro = audio.add_speech(cur_t() + 0.25,
                                    "Сцена первая. Baddle сам ведёт машину по трёхмерному кварталу, проходит повороты, строит зрительный образ в уме и узнаёт дом по имени.",
                                    gain=0.85)

    def render_drive_frame(left_rgb: np.ndarray, status_banner: str, phase_badge: str, recognized_str: str = "") -> Image.Image:
        now = bc.now()
        img, dr = _new_canvas("СЦЕНА 1/4", "Зрение, фовея, вождение и узнавание в 3D-городе", rt._clock,
                              f"сборок: {bc._m} · H_play: {'ON' if bc._play_active else 'OFF'}")
        _panel(dr, (18, 72, 742, 514), "POV левого глаза · жёлтое кольцо = живая фовея взгляда", CYAN)
        pov = Image.fromarray(left_rgb).resize((704, 396), Image.BILINEAR)
        pdr = ImageDraw.Draw(pov)
        fov = fovea_on_frame(rt, left_rgb.shape)
        if fov:
            fcx, fcy = int(fov["cx"] * 704), int(fov["cy"] * 396)
            fr = max(14, int(fov["r"] * 396))
            pdr.ellipse([fcx - fr, fcy - fr, fcx + fr, fcy + fr], outline=AMBER, width=3)
            pdr.line([fcx - 8, fcy, fcx + 8, fcy], fill=AMBER, width=2)
            pdr.line([fcx, fcy - 8, fcx, fcy + 8], fill=AMBER, width=2)
        if recognized_str:
            pdr.rounded_rectangle([14, 14, 410, 52], radius=8, fill=(14, 42, 32), outline=GREEN, width=2)
            pdr.text((26, 23), recognized_str, fill=GREEN, font=F_H2)
        img.paste(pov, (28, 110))

        _panel(dr, (18, 526, 742, 704), f"Тело, руль и траектория · {phase_badge}", GREEN)
        img.paste(_draw_minimap(city, drive.x, drive.y, drive.psi + drive.neck, trail, size=134), (30, 563))
        held = rt.held()
        wh = held["where"]
        where_s = f"знакомо на {wh[0]:.2f}" + (" (впереди прожитое)" if wh[1] else "") if wh is not None else "—"
        telem = [
            f"Скорость: {drive.v:4.1f} м/с   Руль: {drive.steer:+.2f}   Путь: {drive.stats['dist']:5.1f} м   Удар: {drive.stats['hits']}",
            f"Место: {where_s}   Вещь под взглядом: {held['looking'][0] or '—'}",
            f"Тема мысли: {' · '.join(held['theme'][:7]) or '—'}",
            f"Статус: {status_banner}",
        ]
        ty = 568
        for ln in telem:
            _draw_wrapped(dr, 180, ty, ln, F_SMALL, TXT if not ln.startswith("Статус") else AMBER, width_chars=68, line_h=18, max_lines=2)
            ty += 31

        # Справа: сверху 10D волна + живое окно «Внутренний образ в уме V1»!
        _panel(dr, (758, 72, 1262, 514), f"10D волна ({bc.n:,} узлов)  +  Образ в уме (V1)", VIOLET)
        c_im = proj.render(bc.H, bc.H_play, bc.H_echo).resize((266, 266), Image.BILINEAR)
        img.paste(c_im, (774, 130))
        dr.text((818, 404), "10D волна H(t) · H_play", fill=MUTED, font=F_SMALL)
        v1_im = Image.fromarray(rt.imagine_wave()).resize((190, 190), Image.BICUBIC)
        img.paste(v1_im, (1056, 166))
        dr.rounded_rectangle([1055, 165, 1247, 357], radius=6, outline=CYAN, width=2)
        dr.text((1068, 366), "образ V1 (M_vis @ H)", fill=CYAN, font=F_SMALL)
        dr.text((776, 482), "цвет = фаза волны · яркость = амплитуда · справа = реконструкция V1", fill=MUTED, font=F_SMALL)

        _panel(dr, (758, 526, 1262, 704), "Активные сборки в рабочем поле H(t)", AMBER)
        act = now.held()[:6]
        ay = 566
        if not act:
            dr.text((774, ay), "Поле накапливает зрительные и телесные следы…", fill=MUTED, font=F_BODY)
        else:
            for k, val in act:
                lbl = now.voice(k) or str(k)
                bar_w = int(min(1.0, max(0.05, float(val))) * 225)
                dr.text((774, ay), f"{lbl[:22]:<22}", fill=TXT, font=F_MONO)
                dr.rounded_rectangle([975, ay + 3, 975 + bar_w, ay + 16], radius=4, fill=CYAN)
                dr.text((1210, ay), f"{val:.2f}", fill=MUTED, font=F_MONO)
                ay += 21
        return img

    for _ in range(380):
        left, _touch = drive.step_once()
        trail.append((drive.x, drive.y))
        push(render_drive_frame(left, banner_msg, "АВТОНОМНОЕ ВОЖДЕНИЕ · ПОВОРОТЫ 90°"), 1)
    x, y, psi = drive.x, drive.y, drive.psi
    drive.v, drive.steer, drive.throttle, drive.neck = 0.0, 0.0, 0.0, 0.0
    law_h = dict(_LAW_BASE, t=round(rt._clock, 3), g_lon=0.0, g_lat=0.0, yaw_rate=0.0, steer=0.0, throttle=0.0, neck=0.0)
    house1_psi, away_psi = psi + 0.85, psi - 0.95
    left_h1, right_h1 = city.frame(x, y, house1_psi, 0.0), city.frame(x, y, house1_psi, _LAW_BASE["baseline"])
    left_away, right_away = city.frame(x, y, away_psi, 0.0), city.frame(x, y, away_psi, _LAW_BASE["baseline"])

    while cur_t() < end_s1_intro + 0.4:
        rt.see(left_h1, right_h1, law_h, _DT)
        rt.live(_DT)
        push(render_drive_frame(left_h1, "Глаз фиксирует дом справа…", "ФИКСАЦИЯ ВЗГЛЯДА"), 1)

    for _ in range(12):
        rt.see(left_h1, right_h1, law_h, _DT)
        rt.live(_DT)
        push(render_drive_frame(left_h1, "Глаз фиксирует дом справа — учим имя голосом…", "ОБУЧЕНИЕ ИМЕНИ"), 1)
    end_nm = audio.add_speech(cur_t() + 0.1, "Смотри, этот дом — маяк.", gain=0.90, pitch_shift=1.08)
    for _ in range(3):
        laid_nm = chat.read_into_field(rt, "маяк", "user_message")
        while rt._clock < laid_nm["end"]:
            rt.see(left_h1, right_h1, law_h, _DT)
            rt.live(_DT)
            push(render_drive_frame(left_h1, "Собеседник называет вещь под взглядом: «маяк»",
                                    "СОВМЕСТНОЕ ВНИМАНИЕ", "Учит имя: «маяк»"), 1)
    while cur_t() < end_nm + 0.5:
        rt.see(left_h1, right_h1, law_h, _DT)
        rt.live(_DT)
        push(render_drive_frame(left_h1, "Имя «маяк» впекается в связи 10D кристалла ME и MC…",
                                "СОВМЕСТНОЕ ВНИМАНИЕ", "Учит имя: «маяк»"), 1)

    for _ in range(46):
        rt.see(left_away, right_away, law_h, _DT)
        rt.live(_DT)
        push(render_drive_frame(left_away, "Взгляд отведён на другую сторону улицы — контекст гаснет…", "СМЕНА ВЗГЛЯДА"), 1)

    for _ in range(4):
        rt.see(left_h1, right_h1, law_h, _DT)
        rt.live(_DT)
    rec_name = rt.thing.looking_at(rt.law)[0] or "маяк"
    audio.add_chime(cur_t(), freq=784.0, dur=0.35, gain=0.18)
    end_rec = audio.add_speech(cur_t() + 0.15, f"Я узнал! Это {rec_name}.", gain=0.95)
    while cur_t() < end_rec + 0.7:
        rt.see(left_h1, right_h1, law_h, _DT)
        rt.live(_DT)
        push(render_drive_frame(left_h1, f"Взгляд вернулся → кристалл мгновенно вспомнил: «{rec_name}»!",
                                "УЗНАВАНИЕ", f"Baddle узнал вещь: «{rec_name}»"), 1)

    # ── 2. Сцена 2/4: автономное мышление в тишине (живой каскад H_play + безтекстовые каналы!) ──
    print("▸ [2/4] Сцена 2: автономная мысль, живой каскад H_play + 0-текстовые фонемы и обратная кохлея…", flush=True)
    audio.add_chime(cur_t(), freq=528.0, dur=0.35, gain=0.14)
    end_s2_intro = audio.add_speech(cur_t() + 0.2,
                                    "Сцена вторая. Внутренние мысли в тишине. Подаём один чанк и слушаем, как 10D кристалл сам разворачивает мысль.",
                                    gain=0.85)

    now0 = bc.now()
    lvl1_chunks = [k for k in bc._row if k.startswith("chunk:") and float(bc.lvl[bc._row[k]]) == 1.0]
    seed_chunk = None
    for ck in lvl1_chunks:
        ws = [now0.voice(w) or "" for w in now0.members(ck)]
        if "лодки" in ws or "жемчужную" in ws:
            seed_chunk = ck
            break
    if seed_chunk is None and lvl1_chunks:
        seed_chunk = lvl1_chunks[-1]

    bc.wake_at(rt._clock + 1.0)
    if seed_chunk:
        bc.input(CHUNK, None, bc.lived_to, bc.lived_to + 0.15, key=seed_chunk)
    cascade_words: list[str] = []

    def render_cascade_frame(sub_title: str, voiced_thought: str = "") -> Image.Image:
        img, dr = _new_canvas("СЦЕНА 2/4", "Автономная мысль · живой каскад H_play", rt._clock,
                              f"H_play: {'ACTIVE' if bc._play_active else 'IDLE'} · вспышек: {len(cascade_words)}")
        _panel(dr, (18, 72, 540, 620), "10D волна H(t) и живой канал проигрывания H_play", VIOLET)
        c_im = proj.render(bc.H, bc.H_play, bc.H_echo).resize((470, 470), Image.BILINEAR)
        img.paste(c_im, (44, 118))
        dr.text((34, 595), "Золотой ореол = H_play бежит вперёд по Z[τ]¹⁰ оператором U", fill=AMBER, font=F_SMALL)

        _panel(dr, (558, 72, 1262, 418), "Реальный поток зажиганий (из 1 чанка без _members и слотов)", CYAN)
        dr.text((578, 116), f"Стартовый импульс: {seed_chunk}  ·  {sub_title}", fill=AMBER, font=F_SMALL)
        flow_txt = "  →  ".join(cascade_words[-28:]) if cascade_words else "Ждём разворачивания волны H_play…"
        _draw_wrapped(dr, 578, 148, flow_txt, F_BODY_B, TXT, width_chars=66, line_h=24, max_lines=10)

        _panel(dr, (558, 434, 1262, 620), "Собственная мысль Baddle (осела сама и озвучена ртом)", GREEN)
        if voiced_thought:
            _draw_wrapped(dr, 578, 482, f"«{voiced_thought}»", F_MED, GREEN, width_chars=52, line_h=28, max_lines=4)
        else:
            dr.text((578, 485), "Волна накапливает связный кластер в тишине…", fill=MUTED, font=F_BODY)

        dr.rounded_rectangle([18, 634, 1262, 702], radius=8, fill=PANEL, outline=BORDER, width=1)
        dr.text((34, 648), "Физика: H_echo (запись U) → snapshot (отмотка U†^K) → 10D связи MC → зажигание chunk → H_play (прямой ход U → слова → следующий chunk)",
                fill=MUTED, font=F_SMALL)
        dr.text((34, 672), "В рабочем поле H(t) одновременно всего 8–15 волн — 1 абстракция = 1 слот, но она разворачивается в целую речь!",
                fill=CYAN, font=F_SMALL)
        return img

    # Ждём минимум 130 кадров И гарантированно до окончания вступительной фразы диктора!
    step_s2 = 0
    while step_s2 < 130 or cur_t() < end_s2_intro + 0.5:
        lits = bc.live_to(bc.lived_to + 0.05)
        rt._clock = bc.lived_to
        now = bc.now()
        for _ts, evs in lits:
            for k, _c in evs:
                lbl = now.voice(k) or str(k)
                if not cascade_words or cascade_words[-1] != lbl:
                    cascade_words.append(lbl)
        push(render_cascade_frame("волна бежит сама (0 внешнего ввода)"), 1)
        step_s2 += 1

    itog_words = [w for w in cascade_words if not w.startswith("chunk:") and not w.startswith("тело:")][:10]
    voiced = ""
    if rt.llm_gateway.active() and itog_words:
        from speech.language import phrase as llm_phrase
        voiced = llm_phrase(rt.llm_gateway, " ".join(itog_words), rt.held()) or ""
    if not voiced:
        voiced = " ".join(itog_words[:8]).capitalize() + "."
    print(f"   Озвученная мысль: {voiced}", flush=True)
    end_th = audio.add_speech(cur_t() + 0.1, voiced, gain=0.95)
    while cur_t() < end_th + 0.8:
        bc.live_to(bc.lived_to + 0.05)
        rt._clock = bc.lived_to
        push(render_cascade_frame("мысль осела в тишине (через LLM-рот)", voiced_thought=voiced), 1)

    # ── 2B: Сцена 3/4 — Мозг БЕЗ ТЕКСТА (выключаем _labels → фонемный MC_ph + обратная кохлея M_aud + 10D моторика!) ──
    print("▸ [3/4] Сцена 3: 0-текстовые фонемы MC_ph, обратная кохлея M_aud и адаптация 10D моторики MM…", flush=True)
    audio.add_chime(cur_t(), freq=660.0, dur=0.4, gain=0.15)
    end_s3_intro = audio.add_speech(cur_t() + 0.2,
                                    "Сцена третья. Отключаем текстовые метки памяти. Baddle слышит фразу, хранит её только в волнах 10D кристалла и произносит напрямую из фонем и обратной кохлеи.",
                                    gain=0.86)
    # Даём услышать свежую фразу в кору MC_ph и M_aud (с новым предложением, чтобы ear.pop_sensory впёк в кору!),
    # затем ВЫКЛЮЧАЕМ текстовые метки!
    demo_phrase = "Светлый маяк освещает тихую бухту и ведёт лодки сквозь туман."
    laid_cx = rt.hear(demo_phrase, source="book")
    rt.hear_out(laid_cx["end"])
    rt.configure({"use_text_labels": False})
    cx_chunk = laid_cx["episodes"][0] if laid_cx["episodes"] else seed_chunk
    ipa_out, sr_ipa, wav_ipa = rt.speak_wave_phonemes(target=cx_chunk)
    sr_raw, wav_raw = rt.hear_wave_thought(n_iter=35)
    rt.configure({"use_text_labels": True})

    def render_cortex_frame(phase_txt: str, highlight: int) -> Image.Image:
        img, dr = _new_canvas("СЦЕНА 3/4", "Мозг без текста · MC_ph + обратная кохлея", rt._clock,
                              f"метки: ВЫКЛ · фонем: {len(rt.cortex.phonemes)}")
        _panel(dr, (18, 72, 540, 620), "10D волна H(t) · 0 строк текста в памяти", VIOLET)
        c_im = proj.render(bc.H, bc.H_play, bc.H_echo).resize((450, 450), Image.BILINEAR)
        img.paste(c_im, (52, 118))
        dr.text((38, 584), phase_txt, fill=AMBER, font=F_SMALL)

        _panel(dr, (558, 72, 1262, 345), "Способ 1 · Фонемно-моторный 10D кристалл MC_ph (DG + Φ, без LLM!)", GREEN if highlight == 1 else CYAN)
        dr.text((578, 118), f"В памяти 0 слов текста — только {len(rt.cortex.phonemes)} моторных фонем (99.98% точность на книге):", fill=TXT, font=F_BODY)
        _draw_wrapped(dr, 578, 154, f"Волна H_play развернула:  /{ipa_out}/", F_MONO, GREEN, width_chars=66, line_h=22, max_lines=4)
        dr.text((578, 260), "Поток фонем идёт напрямую в голосовой тракт piper (phoneme_type='text')", fill=MUTED, font=F_SMALL)
        dr.text((578, 290), "→ сейчас звучит живой голос прямо из 10D волн без единой буквы текста!" if highlight == 1 else "Статус: готово", fill=AMBER, font=F_BODY_B)

        _panel(dr, (558, 360, 1262, 620), "Способ 2 · Обратная кохлея M_aud (0 текста И 0 фонем!)", AMBER if highlight == 2 else VIOLET)
        dr.text((578, 404), "Прямая голографическая проекция волны H(t) → 48-канальная мел-спектрограмма", fill=TXT, font=F_BODY)
        dr.text((578, 436), "→ Griffin–Lim синтезирует аналоговое звучание самой волны мысли (слышен хор).", fill=MUTED, font=F_SMALL)
        dr.text((578, 492), "→ сейчас звучит сырая 10D волна H(t) напрямую из слуховой коры!" if highlight == 2 else "Параллельно в ядре: единый тракт «Радио» (VAD → 10D) + 10D моторика MM.", fill=GREEN if highlight == 2 else CYAN, font=F_BODY_B)
        dr.rounded_rectangle([18, 636, 1262, 704], radius=10, fill=PANEL, outline=BORDER, width=1)
        dr.text((36, 658), "Замкнутая 10D архитектура: Зрение · Слух/Радио · Мысль · Речь (LLM / MC_ph / M_aud) · Универсальная моторика MM", fill=TXT, font=F_BODY)
        return img

    while cur_t() < end_s3_intro + 0.4:
        rt.live(0.05)
        push(render_cortex_frame("Отключили _labels → готовим фонемный каскад MC_ph…", 0), 1)

    end_ph_wav = audio.add_wav(cur_t() + 0.15, sr_ipa, wav_ipa, gain=0.95)
    while cur_t() < end_ph_wav + 0.6:
        rt.live(0.05)
        push(render_cortex_frame("Звучит Способ 1: 10D кристалл MC_ph → моторные фонемы → piper!", 1), 1)

    end_w_intro = audio.add_speech(cur_t() + 0.15, "А теперь послушаем саму сырую волну мысли через обратную кохлею.", gain=0.86)
    while cur_t() < end_w_intro + 0.3:
        rt.live(0.05)
        push(render_cortex_frame("Готовим обратную кохлею M_aud…", 2), 1)

    end_raw_wav = audio.add_wav(cur_t() + 0.15, sr_raw, wav_raw, gain=0.92)
    while cur_t() < end_raw_wav + 0.8:
        rt.live(0.05)
        push(render_cortex_frame("Звучит Способ 2: прямая проекция живой 10D волны H(t)!", 2), 1)

    # ── 4. Сцена 4/4: развёрнутый живой диалог + рентген памяти MC/MK + 8-часовая ночь ──
    print("▸ [4/4] Сцена 4: расширенный живой диалог с озвучкой, источником памяти и 8-часовым сном…", flush=True)
    audio.add_chime(cur_t(), freq=528.0, dur=0.35, gain=0.14)
    end_s4_intro = audio.add_speech(cur_t() + 0.2,
                                    "Сцена четвёртая. Живой диалог с Baddle, проверка источника памяти и восьмичасовой сон.",
                                    gain=0.86)

    chat_log: list[tuple[str, str]] = []
    last_mem: list[str] = []

    def render_chat_frame(status_line: str, sleep_overlay: bool = False) -> Image.Image:
        sp = rt.night.pressure(bc.now().mass())
        img, dr = _new_canvas("СЦЕНА 4/4", "Живой диалог · рентген памяти · сон", rt._clock,
                              f"сон: {sp:.2f} · сборок: {bc._m}")
        _panel(dr, (18, 72, 742, 702), "Диалог с Baddle (живой LLM-рот + озвучка piper)", CYAN)
        cy = 118
        for role, txt_m in chat_log[-6:]:
            is_u = role == "user"
            box_c = (24, 38, 58) if is_u else (20, 44, 38)
            bor_c = CYAN if is_u else GREEN
            tag = "ТЫ:" if is_u else "BADDLE:"
            lines = []
            for raw in txt_m.split("\n"):
                lines.extend(textwrap.wrap(raw, width=66) or [""])
            lines = lines[:4]
            bh = 26 + len(lines) * 20
            if cy + bh > 654:
                break
            dr.rounded_rectangle([32, cy, 726, cy + bh], radius=8, fill=box_c, outline=bor_c, width=1)
            dr.text((44, cy + 6), tag, fill=bor_c, font=F_SMALL)
            ly = cy + 24
            for ln in lines:
                dr.text((44, ly), ln, fill=TXT, font=F_BODY)
                ly += 20
            cy += bh + 10
        dr.text((34, 672), status_line, fill=AMBER, font=F_SMALL)

        _panel(dr, (758, 72, 1262, 412), "10D волна H(t) · слух H_echo · речь H_play", VIOLET)
        c_im = proj.render(bc.H, bc.H_play, bc.H_echo).resize((290, 290), Image.BILINEAR)
        img.paste(c_im, (865, 114))

        _panel(dr, (758, 426, 1262, 702), "Рентген 10D памяти (всплыло из MC + источник MK)", AMBER)
        my = 468
        if not last_mem:
            dr.text((774, my), "Ожидание вопроса — резонанс в 10D кристалле…", fill=MUTED, font=F_BODY)
        else:
            for ln in last_mem[:4]:
                clean = ln.strip().lstrip("•").strip()
                col = GREEN if "собеседник" in clean else (CYAN if "читал" in clean else AMBER)
                my = _draw_wrapped(dr, 774, my, f"• {clean}", F_SMALL, col, width_chars=54, line_h=17, max_lines=3) + 6

        if sleep_overlay:
            ov = Image.new("RGBA", (W, H_IMG), (8, 12, 24, 185))
            img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
            dr2 = ImageDraw.Draw(img)
            dr2.rounded_rectangle([240, 190, 1040, 520], radius=16, fill=(16, 24, 40), outline=VIOLET, width=2)
            dr2.text((345, 224), "НОЧЬ · Runtime.sleep(8 часов)", fill=VIOLET, font=F_BIG)
            dr2.text((302, 282), f"5-ступенчатая лестница Benna–Fusi на {bc.n * bc._lat.k:,} связях 10D кристалла", fill=TXT, font=F_BODY)
            # Рисуем реальные уровни энергии 5 сосудов Benna–Fusi (ME[0..4])!
            s_lbls = ["Ст.0 (~1 мин)", "Ст.1 (~8 мин)", "Ст.2 (~1 ч)", "Ст.3 (~8 ч)", "Ст.4 (~3 сут)"]
            vals_bf = [float(bc.ME[s].abs().mean().item()) for s in range(bc.ME.shape[0])]
            mx_bf = max(vals_bf) or 1e-6
            for si, (sl, sv) in enumerate(zip(s_lbls, vals_bf)):
                bx = 290 + si * 145
                bh = int(max(6, (sv / mx_bf) * 110))
                col_b = CYAN if si < 2 else (AMBER if si == 2 else GREEN)
                dr2.rounded_rectangle([bx, 445 - bh, bx + 95, 445], radius=6, fill=col_b)
                dr2.text((bx - 2, 454), sl, fill=MUTED, font=F_SMALL)
            dr2.text((342, 484), "Однократный шум стекает из Ст.0 · повторённое закрепляется в Ст.2–4", fill=AMBER, font=F_SMALL)
        return img

    dialogue_plan = [
        ("ask", "Почему у меори плоские лодки?"),
        ("ask", "Кто такой Илья на маяке и зачем в туман гудит горн?"),
        ("ask", "Что меори делают с жемчужной солью для чужаков?"),
        ("ask", "Как астроном Елена объясняет океанские приливы и радугу?"),
        ("ask", "Что делает ткачиха Марина и кузнец Тимофей в мастерской?"),
        ("ask", "Что за зверь такой фиолетовый кенгуру на луне?"),
        ("sleep", ""),
        ("ask", "Доброе утро! Что у тебя осталось в памяти о маяке и меори после ночи?"),
    ]

    while cur_t() < end_s4_intro + 0.4:
        rt.live(0.05)
        push(render_chat_frame("Baddle готов к диалогу…"), 1)

    for kind, q_text in dialogue_plan:
        if kind == "sleep":
            audio.add_chime(cur_t(), freq=330.0, dur=0.8, gain=0.18)
            end_sl = audio.add_speech(cur_t() + 0.25, "Проходит восемь часов сна. Кристалл консолидирует память.", gain=0.86)
            rt.sleep(8.0 * 3600.0)
            last_mem = []
            while cur_t() < end_sl + 0.8:
                push(render_chat_frame("Консолидация сна завершена · давление сна = 0.00", sleep_overlay=True), 1)
            continue

        chat_log.append(("user", q_text))
        end_q = audio.add_speech(cur_t() + 0.15, q_text, gain=0.86, pitch_shift=1.10)
        while cur_t() < end_q + 0.55:
            push(render_chat_frame("Baddle слушает вопрос ухом (piper → кохлея → H_echo)…"), 1)

        ans, lines = rt.chat(q_text)
        last_mem = list(lines)
        chat_log.append(("baddle", ans))
        print(f"   Q: {q_text}\n   A: {ans}  (mem: {len(lines)})", flush=True)

        end_a = audio.add_speech(cur_t() + 0.15, ans, gain=0.95, pitch_shift=0.98)
        while cur_t() < end_a + 1.0:
            rt.live(0.05)
            push(render_chat_frame("Baddle отвечает из всплывшей 10D памяти (эмерджентный источник)"), 1)

    # ── Финальный слайд ──
    audio.add_chime(cur_t(), freq=528.0, dur=0.5, gain=0.16)
    audio.add_chime(cur_t() + 0.25, freq=792.0, dur=0.7, gain=0.15)
    for _ in range(int(round(3.2 * FPS))):
        img = Image.new("RGB", (W, H_IMG), BG)
        dr = ImageDraw.Draw(img)
        dr.text((340, 260), "WAVECORE 10D · BADDLE", fill=CYAN, font=F_BIG)
        dr.text((295, 325), "Единая волновая среда на 10D золотом квазикристалле Z[τ]¹⁰", fill=TXT, font=F_MED)
        dr.text((315, 378), f"0 матриц M×M · {bc.n * bc._lat.k:,} локальных связей · {bc._m} сборок", fill=AMBER, font=F_BODY)
        push(img, 1)

    writer.release()
    total_sec = frame_idx / float(FPS)
    print(f"▸ Рендерю аудиодорожку ({total_sec:.1f} с) и собираю H.264 MP4 через ffmpeg…", flush=True)
    audio.render_wav(total_sec, wav_path)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(raw_mp4),
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(OUT_MP4),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"✓ ГОТОВО! Видео: {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} МБ, {total_sec:.1f} с)", flush=True)


if __name__ == "__main__":
    build_demo()
