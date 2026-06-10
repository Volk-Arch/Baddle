"""tick_storm probe — system2_pressure = busy-TIME fraction, не count.

The bug (2026-06-09, handoff tick_storm): на тёплом субстрате autonomic
LLM-drive стрелял почти каждый тик; каждый qwen-вызов 12-15 s блокировал tick
(12-81 s/tick). Count-pressure (calls/capacity=7 за 60 s) НЕ видел шторм:
медленные вызовы не успевают набрать счётчик (4-5 в окно → 0.6 < 0.87 → не
defer). Канал занят ~100% времени, метрика читает «свободно».

The fix: system2_pressure = Σ(wall-duration LLM-вызовов в окне) / window.
Spans пишутся у единственной воронки (LLMGateway._call_api, finally) → ВСЕ
callers учтены by construction. user_s2_pressure (count/7±2 по user-initiated
лейблам) остаётся отдельной USER-метрикой для capacity_pressure cogload.

Phases:
  1. unit — busy-fraction math на голом CognitionLoad (the storm numbers).
  2. integration — реальный Runtime + slow-stubbed LLM: шторм глушится,
     тики между burst'ами быстрые, user-метрика не шевелится.

Run from repo root:  python scripts/tick_storm_probe.py
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from core.suppression_posterior import MOSTLY_SATURATED
from process.cognition_load import CognitionLoad


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


fails = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global fails
    if not cond:
        fails += 1
    print(f"  [{_ok(cond)}] {label}{(' — ' + detail) if detail else ''}")


# ── 1. unit: the storm numbers ───────────────────────────────────────────────
print("=== 1. busy-fraction math (the 12-s-call storm that count missed) ===")
cl = CognitionLoad(window_seconds=60.0)
# Шторм: вызов по 12 s каждый тик; loop.ts ползёт по 0.2 sim-s (dt при 5 Hz).
ts = 0.0
for i in range(4):
    ts += 0.2
    cl.record_llm_span(ts, 12.0)
p4 = cl.system2_pressure(ts)
old_count_p = min(1.0, cl.llm_calls(ts) / 7)  # что читала старая метрика
check("4×12s calls → busy 0.8", abs(p4 - 0.8) < 1e-9, f"busy={p4:.2f}")
check("old count-metric would read 'free' (the lie)",
      old_count_p < MOSTLY_SATURATED, f"count/cap={old_count_p:.2f} < {MOSTLY_SATURATED:.2f}")
check("4 calls: not yet defer", not cl.should_defer_llm(ts), f"busy={p4:.2f}")
ts += 0.2
cl.record_llm_span(ts, 12.0)
p5 = cl.system2_pressure(ts)
check("5th call → saturated 1.0, defer trips",
      p5 == 1.0 and cl.should_defer_llm(ts), f"busy={p5:.2f}")
check("user_s2_pressure untouched by spans (USER-метрика чиста)",
      cl.user_s2_pressure(ts) == 0.0)
# Decay: spans выходят из окна → канал свободен.
p_after = cl.system2_pressure(ts + 61.0)
check("decays to 0 after the window", p_after == 0.0, f"busy={p_after:.2f}")
# Лейблы (user chat) двигают user-метрику, но НЕ occupancy.
for i in range(8):
    cl.record_system2(ts + 61.0, "chat:llm")
check("8 user labels → user_s2 saturates, busy stays 0",
      cl.user_s2_pressure(ts + 61.0) == 1.0
      and cl.system2_pressure(ts + 61.0) == 0.0)

# ── 2. integration: real Runtime, slow-stubbed LLM ──────────────────────────
print("\n=== 2. Runtime + slow LLM: шторм глушится, тики живут ===")
print("constructing runtime…", flush=True)
from api.runtime import Runtime  # noqa: E402

rt = Runtime(auto_load=False)

SLOW_S = 0.5          # «медленный qwen» в масштабе пробы
WINDOW_SIM = 2.0      # 40 тиков на decay при dt=0.05 (60 s было бы 1200 тиков)
rt.cognition_load = CognitionLoad(window_seconds=WINDOW_SIM)
rt._llm_active = lambda: True  # type: ignore[method-assign]

# Slow-stub НИЖЕ _call_api — реальная воронка (payload→urlopen→parse→finally-
# span) остаётся в деле, проверяем настоящий wiring, не мок контракта.
import process.llm_gateway as _lg  # noqa: E402


class _FakeResp:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self) -> bytes:
        return json.dumps(
            {"choices": [{"message": {"content": "probe-ok"}}]}).encode("utf-8")


def _fake_urlopen(req, timeout=None):
    time.sleep(SLOW_S)
    return _FakeResp()


_real_urlopen = _lg.urllib.request.urlopen
_lg.urllib.request.urlopen = _fake_urlopen

# Детерминированный LLM-drive (urge=1.0) вместо scout'а с его внутренними
# гейтами — пробуем ЦЕНТРАЛЬНЫЙ гейт run_autonomic (should_defer_llm), не
# капризы конкретного драйва.
from process import autonomic as _au  # noqa: E402


def _fire_probe_llm(r) -> None:
    r.llm_gateway.chat("probe", r.substrate, r.loop.state, lang="ru")


_au._drives().append(_au.Drive("probe_llm", lambda r: 1.0, _fire_probe_llm))

N_TICKS = 220
wall: list[float] = []
pressures: list[float] = []
for i in range(N_TICKS):
    t0 = time.monotonic()
    rt.tick(1)
    wall.append(time.monotonic() - t0)
    pressures.append(rt.cognition_load.system2_pressure(rt.loop.ts))

_lg.urllib.request.urlopen = _real_urlopen

slow = [i for i, w in enumerate(wall) if w >= SLOW_S * 0.8]
# Burst-структура: подряд идущие медленные тики.
bursts: list[list[int]] = []
for i in slow:
    if bursts and i == bursts[-1][-1] + 1:
        bursts[-1].append(i)
    else:
        bursts.append([i])
gaps = [bursts[k + 1][0] - bursts[k][-1] for k in range(len(bursts) - 1)]
max_burst = max((len(b) for b in bursts), default=0)
peak_p = max(pressures) if pressures else 0.0

print(f"  тиков: {N_TICKS}, LLM-blocked: {len(slow)}, "
      f"bursts: {len(bursts)} (max len {max_burst}), "
      f"gaps между burst'ами: {gaps[:6]}{'…' if len(gaps) > 6 else ''}")
check("шторм НЕ каждый тик (без фикса было бы ~всё)",
      len(slow) <= N_TICKS * 0.25, f"{len(slow)}/{N_TICKS} blocked")
check("burst ограничен (defer срабатывает в пределах окна)",
      0 < max_burst <= 6, f"max burst {max_burst}")
check("между burst'ами тихий прогон ≥ половины окна (физика дышит)",
      bool(gaps) and min(gaps) >= int(WINDOW_SIM / 0.05 * 0.5),
      f"min gap {min(gaps) if gaps else '—'} тиков (окно {int(WINDOW_SIM / 0.05)})")
check("pressure достигает насыщения в burst'е", peak_p >= MOSTLY_SATURATED,
      f"peak {peak_p:.2f}")
check("после burst'а pressure спадает ниже порога (re-probe возможен)",
      len(bursts) >= 2, f"{len(bursts)} burst'а(ов) — цикл живёт")
check("user_s2_pressure == 0 (автономный шторм не выглядит как юзер)",
      rt.cognition_load.user_s2_pressure(rt.loop.ts) == 0.0)
fast = [w for i, w in enumerate(wall) if i not in set(slow)]
avg_fast = sum(fast) / max(1, len(fast))
check("тики между пробами sub-second", avg_fast < 0.5, f"avg {avg_fast * 1000:.0f} ms")

print(f"\n{'=' * 60}\n{'ALL PASS' if fails == 0 else f'{fails} FAIL(s)'}")
sys.exit(1 if fails else 0)
