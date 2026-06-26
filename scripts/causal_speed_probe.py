"""Почему causal seed (centre_word) замедлил ходы (57→186s) на co-occ из книг?

Подозрение: _rel_vector(w) зовёт node_role(n) для КАЖДОГО соседа n (нормировка на локальный max), а node_role
сам O(соседей²) (_role_over: combinations(nb,2)). Каскад O(nb × nb²). centre_word гоняет role_class(=_rel_vector)
на каждый токен вопроса. На co-occ из книг частые слова имеют большой nb → взрыв. cProfile подтвердит.

Run: python -u scripts/causal_speed_probe.py
"""
from __future__ import annotations
import os, sys, time, cProfile, pstats, io
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
from api.runtime import Runtime
from process.book_ingest import split_sentences

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = "почему у меори бывает большой отлив?"


def main():
    rt = Runtime(auto_load=False)
    rt._last_user_activity_ts = time.time()
    for fn, mx in (("etalon/world_meori.md", 200), ("how-baddle-works.md", 80)):
        with open(os.path.join(ROOT, "docs", fn), encoding="utf-8") as f:
            rt.ingest_book(f.read(), source=fn, max_sentences=mx)
    co = getattr(rt, "_word_cooc", {})
    print(f"# co-occ vocab {len(co)}; max соседей у слова: {max((len(v) for v in co.values()), default=0)}", flush=True)
    enc = rt.text_encoder
    qe = enc.encode(Q)
    from process.open_question import _clean_causal_completion, _centre_word

    # время centre_word + _clean + role_match (ступень-4, подозреваемый O(vocab × node_role))
    from process.role_topology import role_match
    t0 = time.perf_counter(); cw = _centre_word(rt, Q); t_cw = time.perf_counter() - t0
    t0 = time.perf_counter(); _clean_causal_completion(rt, qe, query_text=Q); t_clean = time.perf_counter() - t0
    t0 = time.perf_counter(); rm = role_match(rt, "отлив", k=4); t_rm = time.perf_counter() - t0
    print(f"# centre_word «{cw}»: {t_cw*1000:.0f} ms · _clean: {t_clean*1000:.0f} ms · "
          f"role_match(отлив): {t_rm*1000:.0f} ms → {rm}\n", flush=True)

    pr = cProfile.Profile(); pr.enable()
    for _ in range(3):
        _clean_causal_completion(rt, qe, query_text=Q)
    pr.disable()
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(12)
    print(s.getvalue())


if __name__ == "__main__":
    main()
