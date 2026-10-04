"""void_probe — «смотришь в пустоту — мыслишь без зрения» (Игорь 09-15, роадмап 40).

⊙ ЧТО СУДИТСЯ. Поле, прочитавшее мир Меори ртом, получает 200 мигов СЕРОГО кадра (пустой вход: ни поворота, ни хода,
ни вещей) при живом такте. Пустой вход не держит поле — мысль обязана идти сама, как в покое: шагов мысли за 200 мигов
≥ 20 (бар `thought_walk_probe` ⓐ), тема после пустоты держит слова мира (≥ 2 из темы до пустоты), боковое напоминание
поля — внутри мига (граф поля), снаружи его не видно; мысль слышится подписчиком событий.
⊙ ЗАЧЕМ ПУСТОЙ КАДР, А НЕ ОТСУТСТВИЕ КАДРОВ. Без кадров глаз просто не зовётся, и вопрос «двигает ли зрение мысль»
не задан; серый кадр — зрение есть, а видеть нечего: стоячее поле объясняет всё, неожиданность нуль, ямы не роются.
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/void_probe.py
"""
from __future__ import annotations
import os
import sys
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import numpy as np

N_VOID = int(os.environ.get("VOID_N", 200))


def main() -> int:
    from speech import mouth as piper_voice
    if not piper_voice.available():
        print("  [SKIP] рта нет — piper не установлен")
        return 1
    from house.runtime import Runtime
    from house.determinism import pin
    pin()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rt = Runtime(auto_load=False)
    rt.llm_gateway.config.api_url = ""                 # мысль не озвучивается — судим ход, не рот
    with open(os.path.join(root, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        rt.ear.ingest_book(f.read(), source="etalon:meori", max_sentences=200)
    rt.tick(3)
    theme_before = list(rt._theme)
    import queue
    heard_out = queue.Queue()
    rt._event_subscribers.append(heard_out)            # мысль слышится снаружи — как её слышит интерфейс
    grey = np.full((576, 1024, 3), 128, dtype=np.uint8)
    law = {"fov_deg": 90.0, "eye_h": 1.43, "baseline": 0.12, "v_design": 8.3, "seat_pitch": 0.0, "roll": 0.0,
           "g_lon": 0.0, "g_lat": 0.0, "yaw_rate": 0.0}
    for i in range(N_VOID):
        rt.feed_video_frame(grey, frame_right=grey, depth_law=law, dt=0.05, parvo=True)
        rt.tick(1)
    rt.tick(100)                                       # бой, шедший к концу пустоты, закрывается и слышится
    steps = 0
    while not heard_out.empty():
        e = heard_out.get()
        steps += int(e["steps"]) if e.get("kind") == "settled" else 0
    theme_after = list(rt._theme)
    kept = len(set(theme_before) & set(theme_after))
    ok_a, ok_b = steps >= 20, kept >= 2
    print(f"  мир прочитан · тема до пустоты: {theme_before[:8]}")
    print(f"  {N_VOID} серых мигов: шагов мысли {steps} (бар ≥ 20) {'PASS' if ok_a else '**FAIL**'} · "
          f"тема после: {theme_after[:8]} — общих слов {kept} (бар ≥ 2) {'PASS' if ok_b else '**FAIL**'}")
    print("\n=== verdict ===")
    print("  PASS — в пустоту мысль идёт сама" if ok_a and ok_b else "  **FAIL**")
    sys.stdout.flush()
    return 0 if ok_a and ok_b else 1


if __name__ == "__main__":
    code = main()
    os._exit(code)
