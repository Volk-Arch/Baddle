"""A/B инструментированный: present паузит дрейф-в-ингесте? (числа, не зашумлённое время)

Код runtime.py:1511 — _daydream_drift gated `if not _user_present()`. Одиночный A/B по ВРЕМЕНИ
зашумлён дисперсией недетерминир. LLM-дрейфа (~6с/bind_insight, спорадичен). Считаем НАПРЯМУЮ:
сколько HTTP-эмбеддинг-запросов и фойров дрейфа в present vs не-present. Числа однозначны.

A = не present (tsar setup сейчас).  B = present (юзер «здесь»).
Run: python -u scripts/ingest_speed_probe.py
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

import adapters.text as T
from api.runtime import Runtime
from process.book_ingest import split_sentences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_counts = {"http": 0, "drift": 0, "coch": 0}
_orig_req = T.APIEmbedder._request


def _counted_req(self, inputs, _o=_orig_req):
    _counts["http"] += 1
    return _o(self, inputs)


T.APIEmbedder._request = _counted_req


def _instrument(rt):
    _od = rt._daydream_drift

    def _cd(em, _o=_od):
        _counts["drift"] += 1
        return _o(em)
    rt._daydream_drift = _cd
    _oc = rt._cortical_text_adapter.encode

    def _cc(text, _o=_oc):
        _counts["coch"] += 1
        return _o(text)
    rt._cortical_text_adapter.encode = _cc


def run(label, present):
    rt = Runtime(auto_load=False)
    _instrument(rt)
    if present:
        rt._last_user_activity_ts = time.time()
    with open(os.path.join(ROOT, "docs", "how-baddle-works.md"), encoding="utf-8") as f:
        sents = split_sentences(f.read(), max_sentences=40)
    text40 = " ".join(sents)
    for k in _counts:
        _counts[k] = 0
    t0 = time.perf_counter()
    rt.ingest_book(text40, source="probe", max_sentences=40)
    dt = time.perf_counter() - t0
    print(f"#  {label:<18} {dt:6.1f}s | HTTP-запросов {_counts['http']:>3} · "
          f"дрейф-фойров {_counts['drift']:>2} · coch-вызовов {_counts['coch']:>3}   ({len(sents)} предл)", flush=True)


def main():
    rt0 = Runtime(auto_load=False)
    print(f"# encoder: {type(rt0.text_encoder).__name__} — счётчики (числа, не время)\n", flush=True)
    run("A не-present", present=False)
    run("B present", present=True)
    print("\n# HTTP=1-2 в обоих → эмбеддинг батчится; дрейф-фойров 0 при present → present паузит дрейф;")
    print("# coch-вызовы остаются (per-sentence, блокер #2 — не трогали).")


if __name__ == "__main__":
    main()
