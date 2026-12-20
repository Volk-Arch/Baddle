"""Сквозная проверка внедрённой связки Способ 1 + Способ 2 на живом `Runtime` Baddle:
1. Учим Baddle реальным фактам через `rt.hear()`.
2. Насильно стираем ВСЕ текстовые ярлыки `rt.strip_text_labels()` (0 слов текста в мозге!).
3. Проверяем `Now.voice()`, `rt.speak_wave_phonemes()` (Способ 1) и `rt.hear_wave_thought()` (Способ 2).
4. Сохраняем безтекстовый мозг в `.baddle`, загружаем с нуля в новый `Runtime` и проверяем, что оба способа
   работают после рестарта без единой буквы текста!
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from house.runtime import Runtime


def _save_wav(path: Path, sr: int, wav: np.ndarray) -> None:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    pk = float(np.max(np.abs(x))) if x.size else 1.0
    if pk > 1e-6:
        x = x / pk * 0.92
    wavfile.write(str(path), sr, (np.clip(x, -1.0, 1.0) * 32767.0).astype(np.int16))


def verify_radio() -> None:
    # 7) Тест А: Единый потоковый слуховой тракт «Радио» (0 текста! WAV → RadioFeed → SoundStream → 10D кристалл → M_aud)
    from world.radio import RadioFeed
    from speech import mouth
    sr_r, wav_r1 = mouth.synthesize("море шумит у берега.")
    _, wav_r2 = mouth.synthesize("утром горит яркий маяк.")
    radio_wav = np.concatenate([wav_r1, np.zeros(int(0.6 * sr_r), dtype=np.float32), wav_r2])
    with tempfile.TemporaryDirectory(prefix="baddle_radio_") as folder:
        r_path = Path(folder) / "radio_stream.wav"
        _save_wav(r_path, sr_r, radio_wav)
        rt_rad = Runtime()
        feed = RadioFeed(rt_rad, source=str(r_path), chunk_s=2.0, realtime=False, loop=False)
        feed.start()
        feed._thread.join(timeout=30.0)
        st_r = feed.state()
        bc_r = rt_rad.substrate.belief_core
        n_chunks_r = sum(1 for k in bc_r._row if k.startswith("chunk:"))
        episodes = list(rt_rad.substrate.hippocampus.sentences(bc_r))
        assert not st_r["error"] and not st_r["running"] and st_r["events_heard"] >= 2
        assert len(episodes) >= 2 and all(bc_r.now().members(k) for k in episodes)
        sr_rw, wav_rw = rt_rad.hear_wave_thought(bc_r.now().members(episodes[0])[0], n_iter=20)
        print(f"8) Единый тракт «Радио» (0 текста!): событий={st_r['events_heard']}, чанков={n_chunks_r}, "
              f"bc._labels={len(bc_r._labels)}, обратная кохлея={len(wav_rw)/sr_rw:.2f} с", flush=True)
        assert not bc_r._labels and rt_rad.cortex._has_aud and np.any(wav_rw)
        assert all(rt_rad.surface.window(k, energy=True).sum() > 0 for k in rt_rad.surface.outputs)


def main() -> None:
    t0 = time.perf_counter()
    rt = Runtime()
    sents = [
        "Лодки у меори плоские, чтобы скользить по мелководью.",
        "Меори дарят жемчужную соль гостям на прощание.",
        "Утром на маяке зажигают яркий жёлтый фонарь.",
    ]
    for s in sents:
        rt.hear(s, source="book")
        rt.hear_out()

    bc = rt.substrate.belief_core
    print(f"1) Сборок в 10D кристалле: {bc._m}, в коре фонем: {len(rt.cortex.phonemes)}, впечённых волн: {len(rt.cortex._seen_keys)}", flush=True)

    # 2) Стираем весь текст из мозга!
    n_del = rt.strip_text_labels()
    assert len(bc._labels) == 0
    print(f"2) Стёрто текстовых ярлыков bc._labels: {n_del}, осталось: {len(bc._labels)} (0 слов текста!)", flush=True)

    # 3) Проверяем Now.voice() и speak_wave_phonemes() на живых чанках
    chunks = [k for k in bc._row if k.startswith("chunk:")]
    now = bc.now()
    print(f"3) Чанков в памяти: {len(chunks)}", flush=True)
    for ck in chunks[:3]:
        mem_keys = now.members(ck)
        decoded_voices = [now.voice(k) for k in mem_keys]
        ipa, sr, wav = rt.speak_wave_phonemes(ck)
        print(f"   {ck} ({len(mem_keys)} слов) → Now.voice: {decoded_voices[:6]}  |  piper IPA ({len(wav)/sr:.2f} с): {ipa}", flush=True)
        assert ipa and len(wav) > 0

    # 4) Сохраняем в .baddle, загружаем в НОВЫЙ Runtime с нуля и проверяем сохранность БЕЗ ТЕКСТА!
    td = Path(tempfile.mkdtemp(prefix="baddle_cx_"))
    try:
        tmp_path = td / "textless.baddle"
        sv = rt.save(tmp_path)
        print(f"4) Сохранено в .baddle: ok={sv['ok']}, размер={sv['bytes']/1e6:.2f} МБ", flush=True)
        assert sv["ok"]

        rt2 = Runtime()
        ld = rt2.load(tmp_path)
        bc2 = rt2.substrate.belief_core
        print(f"5) Загружено в чистый Runtime: ok={ld['ok']}, err={ld.get('error')}, bc._labels={len(bc2._labels)} (НОЛЬ ТЕКСТА!)", flush=True)
        assert ld["ok"] and len(bc2._labels) == 0
        assert rt2.surface.snapshot() == rt.surface.snapshot()

        # Способ 1 после рестарта:
        out_dir = ROOT / "demo"
        out_dir.mkdir(parents=True, exist_ok=True)
        ipa2, sr2, wav2 = rt2.speak_wave_phonemes(chunks[0])
        assert ipa2 and len(wav2) > 0
        p1 = out_dir / "baddle_live_phoneme_thought.wav"
        _save_wav(p1, sr2, wav2)
        print(f"   ✓ Способ 1 после рестарта ({chunks[0]}): IPA={ipa2!r} ({len(wav2)/sr2:.2f} с) → {p1}", flush=True)

        # Способ 2 после рестарта: обратная кохлея от живой волны слова + суперпозиции 2 слов!
        word_keys = [k for k in bc2._row if k.startswith("слово:")]
        sr_a, wav_a = rt2.hear_wave_thought(wave=word_keys[0])
        sp_a = rt2.cortex.decode_logspec(bc2.Z[bc2._row[word_keys[0]]])
        assert sp_a.max() > 0.2 and len(wav_a) > 0
        p2 = out_dir / "baddle_live_wave_audio.wav"
        _save_wav(p2, sr_a, wav_a)
        print(f"   ✓ Способ 2 после рестарта ({word_keys[0]}): max_spec={sp_a.max():.2f} ({len(wav_a)/sr_a:.2f} с) → {p2}", flush=True)
    finally:
        shutil.rmtree(td, ignore_errors=True)

    # 5) Проверка HTTP API UI (переключатели use_text_labels, speech_mode: llm/phonemes/wave и 2 кнопки WAV)
    import os
    os.environ["BADDLE_AUTO_LOAD"] = "0"
    from api.app import app as flask_app
    from api._core import get_runtime
    client = flask_app.test_client()
    rt_api = get_runtime()
    rt_api.hear("Лодки у меори плоские чтобы скользить по мелководью.", source="book")
    rt_api.hear_out()

    # Сбрасываем к чистому стартовому режиму перед тестом API
    client.post("/api/config", json={"use_text_labels": True, "speech_mode": "llm"})
    r_cfg = client.get("/api/config").get_json()
    assert r_cfg["use_text_labels"] is True and r_cfg["speech_mode"] == "llm"

    r_ph = client.post("/api/config", json={"use_text_labels": False, "speech_mode": "phonemes"}).get_json()
    assert r_ph["use_text_labels"] is False and r_ph["speech_mode"] == "phonemes"

    r_chat_ph = client.post("/api/chat", json={"text": "Почему у меори плоские лодки?"}).get_json()
    assert r_chat_ph["speech_mode"] == "phonemes" and "/" in r_chat_ph["response"]
    print(f"6) API /api/chat (режим phonemes, метки ВЫКЛ): {r_chat_ph['response']}", flush=True)

    r_wav1 = client.post("/api/voice/phoneme_thought", json={})
    assert r_wav1.status_code == 200 and len(r_wav1.data) > 4000
    print(f"   ✓ Кнопка «Фонемы сейчас» (/api/voice/phoneme_thought): {len(r_wav1.data)} байт WAV", flush=True)

    client.post("/api/config", json={"speech_mode": "wave"})
    r_chat_w = client.post("/api/chat", json={"text": "Лодки у меори"}).get_json()
    assert r_chat_w["speech_mode"] == "wave" and "волна" in r_chat_w["response"]
    print(f"   ✓ API /api/chat (режим wave): {r_chat_w['response']}", flush=True)

    r_wav2 = client.post("/api/voice/wave_audio", json={})
    assert r_wav2.status_code == 200 and len(r_wav2.data) > 4000
    print(f"   ✓ Кнопка «Волна H(t)» (/api/voice/wave_audio): {len(r_wav2.data)} байт WAV", flush=True)

    # 6) Живой тест MiniStreetRun (вождение с передачей gear=-1 и саккулусом бордюра)
    from world.mini_city import MiniStreetRun
    run_city = MiniStreetRun(Runtime(), seed=1)
    run_city.start()
    time.sleep(8.0)
    st_city = run_city.state()
    run_city.stop()
    print(f"7) MiniStreetRun (8 с живого вождения): {st_city['stats']}  (ошибки: {st_city.get('error')})", flush=True)
    assert not st_city.get("error") and st_city["stats"]["dist"] > 5.0
    assert np.any(run_city.rt.surface.movement(.05))

    verify_radio()

    # 8) Тест Б: Универсальная 10D моторика `MM` (произвольное 4-канальное тело + ПЕРЕУЧИВАНИЕ при инверсии и поломке!)
    rt_m = Runtime()
    bc_m = rt_m.substrate.belief_core
    rng_m = np.random.default_rng(7)
    cue_A = rng_m.uniform(0.0, 2.0 * np.pi, bc_m.n)
    cue_B = rng_m.uniform(0.0, 2.0 * np.pi, bc_m.n)
    channels_all = ["рука_Л", "рука_П", "нога_Л", "нога_П"]

    # В фазе 1 все 4 конечности двигают (x, y) ВПЛЮС (+0.5 рука_Л + 0.5 рука_П, +0.5 нога_Л + 0.5 нога_П);
    # в фазе 2 ЛОМАЕМ левые И ИНВЕРТИРУЕМ правые (-1.0 рука_П, -1.0 нога_П) →
    # сразу после травмы прежний навык даёт СТРОГИЙ МИНУС (≈ -0.80!), а 10D кристалл сам разворачивает навык в > +0.75!
    def eval_body(pulls: dict[str, float], phase: int) -> tuple[float, float]:
        if phase == 1:
            return 0.5 * (pulls["рука_Л"] + pulls["рука_П"]), 0.5 * (pulls["нога_Л"] + pulls["нога_П"])
        return -1.0 * pulls["рука_П"], -1.0 * pulls["нога_П"]

    def eval_no_noise(phase: int) -> float:
        r = []
        for cue, tgt in ((cue_A, (1.0, 1.0)), (cue_B, (-1.0, -1.0))):
            p = rt_m.motor_step(channels_all, cue=cue, reward=0.0, explore=0.0)
            dx, dy = eval_body(p, phase)
            r.append(0.5 * (dx * tgt[0] + dy * tgt[1]))
        return float(np.mean(r))

    def train_phase(steps: int, phase: int) -> None:
        for s in range(steps):
            cue, tgt = (cue_A, (1.0, 1.0)) if (s % 2 == 0) else (cue_B, (-1.0, -1.0))
            pulls = rt_m.motor_step(channels_all, cue=cue, reward=0.0, explore=0.45)
            dx, dy = eval_body(pulls, phase)
            rew = float(np.clip(0.5 * (dx * tgt[0] + dy * tgt[1]), -1.0, 1.0))
            rt_m.motor_step(channels_all, cue=cue, reward=rew, explore=0.0)

    train_phase(90, phase=1)
    s_phase1 = eval_no_noise(phase=1)
    s_trauma = eval_no_noise(phase=2)      # сразу после поломки левых и инверсии правых (строгий минус!)
    train_phase(180, phase=2)
    s_relearn = eval_no_noise(phase=2)
    print(f"9) 10D Моторика MM (4 конечности → поломка + инверсия): до={s_phase1:+.2f} → травма={s_trauma:+.2f} → "
          f"переучился={s_relearn:+.2f}", flush=True)
    assert s_phase1 > 0.70 and s_trauma < -0.50 and s_relearn > 0.70

    # 9) Тест В: Внутренние визуальные образы V1 (`VisualCortex`: обратная сетчатка `M_vis` + HTTP-эндпоинты для UI!)
    from world.mini_city import _MiniCity, _LAW_BASE
    rt_v = Runtime()
    city_v = _MiniCity(seed=1)
    f_l = city_v.frame(12.0, 0.0, 0.0, 0.0)
    f_r = city_v.frame(12.0, 0.0, 0.0, _LAW_BASE["baseline"])
    law_v = dict(_LAW_BASE, t=0.05, g_lon=0.0, g_lat=0.0, yaw_rate=0.0, steer=0.0, throttle=0.0, neck=0.0)
    for step_v in range(5):
        law_v["t"] = round(0.05 * (step_v + 1), 3)
        rt_v.see(f_l, f_r, law_v, 0.05)
        rt_v.live(0.05)
    img_v1 = rt_v.imagine_wave()
    jpg_v1 = rt_v.imagine_jpeg()
    jpg_cr = rt_v.crystal_jpeg()
    print(f"10) Внутренние визуальные образы V1: следов={len(rt_v.imagery._seen_keys)}, "
          f"образ={img_v1.shape} (яркость={img_v1.mean():.1f}), JPEG V1={len(jpg_v1)} б, JPEG 10D={len(jpg_cr)} б", flush=True)
    assert len(rt_v.imagery._seen_keys) >= 1 and img_v1.mean() > 5.0 and len(jpg_v1) > 800 and len(jpg_cr) > 1500

    # Проверка новых HTTP-эндпоинтов UI (/api/mind/crystal.jpg, /api/mind/imagery.jpg, /api/mind/state)
    r_ms = client.get("/api/mind/state").get_json()
    r_cr = client.get("/api/mind/crystal.jpg")
    r_im = client.get("/api/mind/imagery.jpg")
    assert r_ms["ok"] and r_cr.status_code == 200 and r_im.status_code == 200
    before = rt_api.surface.snapshot()
    body = client.get("/api/mind/body?layout=1").get_json()
    assert len(body["amplitude"]) == len(body["xyz"]) and max(body["amplitude"]) > 0
    assert all(sum(v) > 0 for v in body["outputs"].values())
    wave = client.post("/api/voice/body")
    assert wave.mimetype == "audio/wav" and np.any(np.frombuffer(wave.data[44:], dtype="<i2"))
    assert before == rt_api.surface.snapshot()
    print(f"   ✓ UI API (/api/mind/state, crystal.jpg={len(r_cr.data)} б, imagery.jpg={len(r_im.data)} б) OK", flush=True)

    # Возвращаем дефолт в runtime_config.json
    client.post("/api/config", json={"use_text_labels": True, "speech_mode": "llm"})

    print(f"\n✓ ВСЁ ПРОШЛО на живом Runtime + API Baddle за {time.perf_counter() - t0:.1f} с!")


if __name__ == "__main__":
    main()
