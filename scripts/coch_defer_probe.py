"""VERIFY сдвиг coch: ингест ответа БЫСТРЫЙ (coch deferred), досчёт В ПОКОЕ заполняет two-pathway.

Было: coch ~2с/предложение на пути ответа (блокировал). Стало: ingest_text_to_wave кладёт snapshot с
cochlear_phases=None (быстро), а _consolidate_pending_cochlear в run_autonomic при не-present досчитывает.

Проверяем: (1) ингест ответа быстрый + snapshots pending (None); (2) покой досчитывает → list.
Run: python -u scripts/coch_defer_probe.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime
from process.chat import ingest_text_to_wave
from process.autonomic import run_autonomic

ANSWER = ("Сольники собирают жемчужную соль на отмели в ночь большого отлива. "
          "Из неё варят тихий отвар, который снимает жар и дарит спокойный сон. "
          "Поэтому в Меори не боятся лихорадки, пока в домах есть жемчужная соль. "
          "Старший сольник читает небо и знает день, когда сойдутся две луны.")


def _pending(pm):
    return sum(1 for s in pm._snapshots
               if (s.context or {}).get("kind") == "sentence" and (s.context or {}).get("cochlear_phases") is None)


def _filled(pm):
    return sum(1 for s in pm._snapshots
               if (s.context or {}).get("kind") == "sentence"
               and isinstance((s.context or {}).get("cochlear_phases"), list)
               and (s.context or {}).get("cochlear_phases"))


def main():
    rt = Runtime(auto_load=False)
    rt._last_user_activity_ts = time.time()     # present — like a real chat turn
    pm = rt.substrate.phase_memory
    print(f"# encoder: {type(rt.text_encoder).__name__}", flush=True)

    # 1. ИНГЕСТ ОТВЕТА (present) — должен быть БЫСТРЫМ (coch deferred)
    t0 = time.perf_counter()
    ingest_text_to_wave(rt, ANSWER, source="baddle_response")
    dt = time.perf_counter() - t0
    print(f"# ингест ответа ({len(ANSWER)} симв): {dt * 1000:.0f} ms — coch deferred")
    print(f"#   pending coch (None): {_pending(pm)} · filled (list): {_filled(pm)}", flush=True)

    # 2. ПОКОЙ — run_autonomic при не-present досчитывает coch
    rt._last_user_activity_ts = 0.0             # presence lapses — «юзер ушёл», rest
    t0 = time.perf_counter()
    for _ in range(8):
        try:
            run_autonomic(rt)
        except Exception:
            pass
        if _pending(pm) == 0:
            break
    dt = time.perf_counter() - t0
    print(f"\n# после покоя ({dt:.1f}s, run_autonomic×до 8): pending {_pending(pm)} · filled {_filled(pm)}")
    print("# ✓ ответ не ждал coch; two-pathway досчитан в покое" if _filled(pm) > 0
          else "# ✗ досчёт не сработал")


if __name__ == "__main__":
    main()
