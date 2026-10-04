"""talk_drive_probe — РАЗГОВОР НА ХОДУ (роадмап VI · 23; шаг к демо 45: «органы вместе не жили дольше минуты»).

Один субстрат, два потока, как у сервера с живым миром: тело едет по записи живого мира (кадр за кадром через живой тракт — глаз,
поле, конус, руки и ноги, часы субстрата временем кадра), а рот в это время разговаривает. Мысль, зрение, тело и язык живут
одними часами и одним ядром. Без CARLA; нужен язык (LM Studio) и рот (piper).

Пре-регистрация (10-04, до прогона):
  Б1 тело живёт, пока рот говорит: в каждом ходе разговора мир шагнул хотя бы раз в 2 с стенки хода;
  Б2 тема органа на вопросе «о чём мы говорили?» держит слово ПРЕЖНИХ реплик, не этой (перерегистрировано 10-04: первый
     прогон судил тему по словам всех реплик, а тема держит и слова последней — судья кормился тем, что судил);
  Б3 шаг мира не растёт: p90 стенки кадра в последней трети прогона ≤ 1.5 × p90 первой трети;
  Б4 связка после прогона пишется во временный файл и строго грузится.
Показ, не бар: ответы рта (о чём и что видит), итоги, осевшие между ходами, и что озвучено.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/talk_drive_probe.py   env: RT_SET (запись, по умолчанию
carla_ring_0919) · TD_BOOK_N (сколько предложений книги прочесть до дороги, 120)"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time

os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

THREAD = (
    "привет! ты сейчас едешь?",
    "расскажи, что ты знаешь про мир Меори",
    "а кто такие сольники, чем они живут?",
    "что ты видишь впереди?",
    "почему у меори бывает большой отлив?",
    "о чём мы с тобой говорили?",
    "где ты сейчас едешь?",
    "спасибо, что ты рядом",
)


def main() -> int:
    from house.runtime import Runtime
    from world.record import Recording
    rt = Runtime(auto_load=False)
    if not rt.llm_gateway.active():
        print("⚠ язык не поднят (LM Studio) — прогон без рта не показателен")
        return 1
    rt._parvo_owns_scan = True
    rt._stream()
    rec = Recording(os.environ.get("RT_SET", "carla_ring_0919"))
    t0 = time.perf_counter()
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        n_book = rt.ear.ingest_book(f.read(), source="etalon:meori", max_sentences=int(os.environ.get("TD_BOOK_N", "120")))
    print(f"# книга: {n_book} предложений за {time.perf_counter() - t0:.0f} с · запись {rec.n} кадров по {rec.dt:.3f} с", flush=True)

    walls, stamps, stop = [], [], threading.Event()

    def drive():
        """Тело едет по записи: кадр — через живой тракт, часы субстрата — временем кадра (как `ReplayRun`)."""
        i = 0
        while not stop.is_set():
            k = i % rec.n
            a = time.perf_counter()
            fk = rec.feed_kwargs(k)
            rec.drive(rt._video_stream.body, k)
            rt.wheel.live_frame(False, 0.0, fk["law"], rec.dt, parvo=False)
            rt.feed_video_frame(rec.frame(k), frame_right=fk["frame_right"], depth_law=fk["law"], dt=rec.dt, parvo=True)
            rt.wheel._motor_emit({}, fk["law"])
            rt.live(rec.dt)
            walls.append(time.perf_counter() - a)
            stamps.append(time.perf_counter())
            i += 1

    th = threading.Thread(target=drive, name="drive", daemon=True)
    th.start()
    time.sleep(5.0)                                       # тело тронулось прежде, чем заговорили
    turns, words, recall = [], set(), None
    for n, msg in enumerate(THREAD, 1):
        said = {w.strip(".,!?»«").lower() for w in msg.split() if len(w) > 3}
        a = time.perf_counter()
        n0 = len(walls)
        resp, _rid, _lines = rt.chat(msg, session_id="talk_drive")
        dt = time.perf_counter() - a
        frames = len(walls) - n0
        turns.append((dt, frames))
        print(f"\n[{n}/{len(THREAD)} · {dt:.0f} с · кадров мира за ход {frames}] ты: {msg}\nBADDLE: {(resp or '').strip()[:400]}",
              flush=True)
        print(f"  тема: {' '.join(str(x) for x in (rt._theme or [])) or '—'}", flush=True)
        if msg.startswith("о чём"):
            recall = ({str(x).split(":", 1)[-1].lower() for x in (rt._theme or [])} & words) - said
        words |= said
        if rt._voice_thread is not None:
            rt._voice_thread.join(timeout=120)
    time.sleep(3.0)
    stop.set()
    th.join(timeout=30)

    w = np.asarray(walls, dtype=float)
    third = max(1, w.size // 3)
    p_first, p_last = float(np.percentile(w[:third], 90)), float(np.percentile(w[-third:], 90))
    b1 = all(f >= max(1, int(dt / 2.0)) for dt, f in turns)
    b2 = bool(recall)
    b3 = p_last <= 1.5 * p_first
    tmp = os.path.join(tempfile.gettempdir(), f"baddle_talk_drive_{os.getpid()}.json")
    saved = rt.save(tmp)
    rt2 = Runtime(auto_load=False)
    try:
        rt2._load_from_file(tmp)
        b4 = bool(saved.get("ok")) and rt2._last_save_error is None
    except Exception as e:                                    # строгая связка отказала — бар не пройден, причина вслух
        print(f"  загрузка отказала: {type(e).__name__}: {e}")
        b4 = False
    finally:
        os.remove(tmp)
    print("\n" + "=" * 96)
    print(f"кадров мира {w.size} за {stamps[-1] - stamps[0]:.0f} с стенки · стенка кадра p50 {np.median(w) * 1000:.0f} мс · "
          f"p90 первой трети {p_first * 1000:.0f} мс, последней {p_last * 1000:.0f} мс · узлов ядра "
          f"{rt.substrate.belief_core.n_nodes} · озвучено {len(rt._chat_turns)}")
    print(f"[{'PASS' if b1 else 'FAIL'}] Б1 тело живёт, пока рот говорит: кадров за ход "
          + " · ".join(f"{f} за {dt:.0f} с" for dt, f in turns))
    print(f"[{'PASS' if b2 else 'FAIL'}] Б2 тема на «о чём мы говорили?» держит слово прежних реплик: {sorted(recall or []) or '—'}")
    print(f"[{'PASS' if b3 else 'FAIL'}] Б3 шаг мира не растёт: p90 {p_first * 1000:.0f} → {p_last * 1000:.0f} мс")
    print(f"[{'PASS' if b4 else 'FAIL'}] Б4 связка пишется и строго грузится")
    ok = b1 and b2 and b3 and b4
    print(f"VERDICT 23 разговор на ходу: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
