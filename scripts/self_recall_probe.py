"""self_recall probe — self-recognition is EMERGENT: recall over ACTIONS, not a stored
self-description.

Igor's framing: «reading a book is a PROCESS — it took an hour, record that somewhere,
then it goes to the LLM on query (search over actions)». The machinery already existed
(action_log + phase signatures + _record_action); it just had no producer at ingest and
no reader in chat. This wires both:
  A. ingest_book records ONE lived action per call — «читал «X»» / «изучал себя: «X»».
  B. the chat prompt gains a PROCESS channel (the third recall channel beside felt and
     semantic): _recent_process_lines surfaces the substrate's recent subject-naming
     actions, so «что ты читал / делал / такое» grounds in what it DID.

Pure view over an existing core store (action_log), no new machinery. No LLM (inspects
the assembled prompt).

Run from repo root:  python scripts/self_recall_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime
from process.analogy import SELF_CORPUS_NODE_TYPE
from process.llm_gateway import _recent_process_lines


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def main() -> None:
    checks: list[bool] = []
    rt = Runtime(auto_load=False)
    if rt.text_encoder is None:
        print("(SKIP — no encoder)")
        return

    print("=== A. ingest records the lived reading ACTION ===")
    n0 = len(rt.action_log.recent(100))
    rt.ingest_book("Конус внимания — геометрия мышления. Чистота резонатора держит "
                   "частоту. Дивергенция и конвергенция — вдох и выдох.",
                   source="self:cone", node_type=SELF_CORPUS_NODE_TYPE)
    rt.ingest_book("Жил-был пожарный. Был сильный пожар, дым ел глаза, было страшно.",
                   source="Бывшие", node_type="book_text")
    acts = [e.action for e in rt.action_log.recent(100)]
    studied = any(a.startswith("изучал себя") and "cone" in a for a in acts)
    read = any(a.startswith("читал") and "Бывшие" in a for a in acts)
    grew = len(rt.action_log.recent(100)) >= n0 + 2
    print(f"   self-physics → «изучал себя: «cone»»:  {_ok(studied)}")
    print(f"   real book   → «читал «Бывшие»»:        {_ok(read)}")
    print(f"   one action per ingest (not per frag): {_ok(grew)}  "
          f"({len(acts)} actions, not hundreds)")
    checks += [studied, read, grew]

    print("\n=== B. _recent_process_lines surfaces them (subject-naming only) ===")
    # An internal bookkeeping action must NOT surface — «what I was doing» ≠ «I replied».
    rt._record_action("respond")
    rt._record_action("intervention:converge")
    lines = _recent_process_lines(rt, limit=5)
    b1 = any("cone" in ln for ln in lines) and any("Бывшие" in ln for ln in lines)
    b2 = not any("respond" in ln or "intervention" in ln for ln in lines)
    print(f"   reading actions surface:              {_ok(b1)}  ({len(lines)} lines)")
    print(f"   internal acts (respond/iv) excluded:  {_ok(b2)}")
    checks += [b1, b2]

    print("\n=== C. live gateway — the PROCESS channel reaches the prompt ===")
    try:
        rt.llm_gateway.chat(
            "что ты читал в последнее время?", rt.substrate, rt.loop.state,
            graph=rt.graph, text_encoder=rt.text_encoder, runtime=rt, lang="ru")
    except Exception:
        pass   # no LLM endpoint — the prompt is captured before the call
    prompt = getattr(rt, "_last_llm_system_prompt", "") or ""
    c1 = "Чем ты занимался" in prompt
    c2 = "cone" in prompt or "Бывшие" in prompt
    print(f"   process header in prompt:             {_ok(c1)}")
    print(f"   the read subjects ground the reply:   {_ok(c2)}")
    checks += [c1, c2]

    print("\n=== D. autonomous acts compose from the emissions feed (kind→verb) ===")
    # Live kinds only — collect() has no "rem" kind (REM products ride pump_thought).
    rt.emissions = lambda **kw: [                      # type: ignore[assignment]
        {"kind": "scout", "text": "связь между конусом и световым конусом СТО", "ts": 1.0},
        {"kind": "pump", "text": "сон про растворение паттерна в шуме", "ts": 2.0},
        {"kind": "chat", "text": "обычная реплика — НЕ действие", "ts": 3.0},
    ]
    lines = _recent_process_lines(rt, limit=8)
    d1 = any("набрёл на мысль" in ln for ln in lines)
    d2 = any("развивал мысль" in ln for ln in lines)
    d3 = not any("обычная реплика" in ln for ln in lines)   # chat kind not a process act
    print(f"   scout → «набрёл на мысль»:            {_ok(d1)}")
    print(f"   pump → «развивал мысль»:              {_ok(d2)}")
    print(f"   chat emission excluded:               {_ok(d3)}")
    checks += [d1, d2, d3]

    print("\n=== E. state episodes — a sustained notable dwell is recorded once ===")
    from process.state_episode import _MIN_DWELL_TICKS, maybe_record_state_episode
    rt2 = Runtime(auto_load=False)
    rt2._smoothed_named_state_proximities = lambda: {"burnout": 0.8, "flow": 0.1}  # type: ignore
    # A brief flicker (< threshold) must NOT record; a sustained dwell records exactly once.
    for i in range(_MIN_DWELL_TICKS + 40):
        rt2.loop.tick_count += 1
        maybe_record_state_episode(rt2)
    eps = [e for e in rt2.action_log.recent(200) if e.subject == "burnout"]
    e1 = len(eps) == 1 and "выгорание" in eps[0].action
    print(f"   sustained burnout → one episode:      {_ok(e1)}  ({[e.action for e in eps]})")
    # And it flows through the SAME process channel (the explicit subject field).
    e2 = any("выгорание" in ln for ln in _recent_process_lines(rt2, limit=8))
    print(f"   episode surfaces in process channel:  {_ok(e2)}")
    # A flicker shorter than the threshold leaves no episode.
    rt3 = Runtime(auto_load=False)
    rt3._smoothed_named_state_proximities = lambda: {"flow": 0.7}  # type: ignore
    for _ in range(_MIN_DWELL_TICKS // 4):
        rt3.loop.tick_count += 1
        maybe_record_state_episode(rt3)
    e3 = not any(e.subject == "flow" for e in rt3.action_log.recent(100))
    print(f"   brief flicker → no episode:           {_ok(e3)}")
    checks += [e1, e2, e3]

    print("\n=== F. temporal recall — «что ты делал вчера» windows actions by wall_ts ===")
    import time as _time
    rt4 = Runtime(auto_load=False)
    day = 86400.0
    now = _time.time()
    # Two reading acts at known wall-clock times: one yesterday, one today.
    rt4.action_log.record(tick=1, ts=1.0, action="читал «вчерашняя книга»",
                          wall_ts=now - day * 1.2)   # ~yesterday
    rt4.action_log.record(tick=2, ts=2.0, action="читал «сегодняшняя книга»",
                          wall_ts=now - 60.0)         # today
    from process.llm_gateway import _recent_process_lines as _proc
    yest = _proc(rt4, user_message="что ты делал вчера?", limit=8)
    today_recency = _proc(rt4, user_message="что ты сейчас читаешь?", limit=8)
    f1 = any("вчерашняя" in ln for ln in yest) and not any("сегодняшняя" in ln for ln in yest)
    f2 = any("сегодняшняя" in ln for ln in today_recency)   # no time word → recency, both
    print(f"   «вчера» → only yesterday's act:       {_ok(f1)}  ({yest})")
    print(f"   no time word → recency (incl today):  {_ok(f2)}")
    # Legacy (unstamped, wall_ts=0) acts excluded from a time window (honest: when unknown).
    rt4.action_log.record(tick=3, ts=3.0, action="читал «без штампа»", wall_ts=0.0)
    f3 = not any("без штампа" in ln for ln in _proc(rt4, user_message="что вчера?", limit=8))
    print(f"   legacy unstamped excluded from window:{_ok(f3)}")
    # Gateway level: a time question over an EMPTY window must SAY so (the honest-empty
    # note), not silently vanish — an absent channel leaves the LLM free to invent a day.
    rt6 = Runtime(auto_load=False)
    try:
        rt6.llm_gateway.chat("что ты делал вчера?", rt6.substrate, rt6.loop.state,
                             graph=rt6.graph, text_encoder=rt6.text_encoder,
                             runtime=rt6, lang="ru")
    except Exception:
        pass
    f4 = "ПУСТО" in (getattr(rt6, "_last_llm_system_prompt", "") or "")
    print(f"   empty time-window → honest-empty note: {_ok(f4)}")
    # Regression (real-corpus catch): subject acts are SPARSE among bookkeeping rows —
    # the newest reading act must surface even when buried under hundreds of respond/
    # intervention rows (recent() is newest-first, NO re-reverse, NO depth cap), and
    # newest-first ordering holds among the subject acts themselves.
    rt7 = Runtime(auto_load=False)
    rt7.action_log.record(tick=1, ts=1.0, action="читал «старая книга»",
                          wall_ts=now - 3600.0, subject="старая книга")
    for i in range(350):
        rt7.action_log.record(tick=2 + i, ts=2.0 + i, action="respond",
                              wall_ts=now - 1800.0)
    rt7.action_log.record(tick=400, ts=400.0, action="читал «новая книга»",
                          wall_ts=now - 60.0, subject="новая книга")
    deep = _proc(rt7, limit=3)
    f5 = (bool(deep) and "новая книга" in deep[0]
          and any("старая книга" in ln for ln in deep))
    print(f"   buried act surfaces, newest first:    {_ok(f5)}  ({deep})")
    checks += [f1, f2, f3, f4, f5]

    print("\n=== G. self-recall — «кто ты» pulls the self-corpus (Q1: name→self-memory) ===")
    from process.llm_gateway import _self_recall_hits
    rt5 = Runtime(auto_load=False)
    for t in ["Baddle — живой волновой субстрат, к которому язык подключён как орган речи.",
              "Субтрактивная диффузия: память это выученные ядра ингибиции, субстрат сэмплирует состояние.",
              "Конус внимания — геометрия мышления; чистота резонатора держит частоту.",
              "Нейрохимия субстрата — ручки динамики: дофамин усиление, серотонин стабильность."]:
        rt5.text_encoder.to_graph_node(rt5.graph, t, node_type=SELF_CORPUS_NODE_TYPE, topic="self")
    # Bars exactly as the gateway derives them from its rag_min_similarity default (0.4):
    # both tied to the ONE calibrated RAG bar (no raw floors in the helper).
    _bars = {"self_ref_bar": 0.4 * 0.4, "retrieve_bar": 0.4}
    by_name = [t for _i,t in _self_recall_hits("baddle, ты здесь?", rt5.substrate, rt5.graph, rt5.text_encoder, **_bars)]
    by_concept = [t for _i,t in _self_recall_hits("что ты такое? опиши себя", rt5.substrate, rt5.graph, rt5.text_encoder, **_bars)]
    by_weather = [t for _i,t in _self_recall_hits("какая сегодня погода в москве?", rt5.substrate, rt5.graph, rt5.text_encoder, **_bars)]
    # THIN-QUERY gate: an in-domain TOPIC question resonates with the physics-flavoured
    # self_concept ABOVE «кто ты?» (measured 0.25 vs 0.21) — but it retrieves its content
    # directly (cone fragment ≥ the RAG bar), so the dedicated self channel must stay
    # silent and let the RAG own the grounding (no identity flavour on topic answers).
    by_topic = [t for _i,t in _self_recall_hits("что такое конус внимания?", rt5.substrate, rt5.graph, rt5.text_encoder, **_bars)]
    # Name-query contract: identity grounds via the dedicated channel (thin query) OR
    # the query retrieves an identity fragment DIRECTLY above the RAG bar (the name in
    # «baddle, ты здесь?» matches the Baddle-description fragment) — the thin-query gate
    # then hands it to the RAG. Either route puts the identity in the prompt.
    _qe = rt5.text_encoder.encode("baddle, ты здесь?")
    _top = rt5.graph.retrieve_similar(_qe, top_k=1, min_similarity=0.0)
    _direct = bool(_top) and float(_top[0][1]) >= 0.4
    g1 = len(by_name) > 0 or _direct
    g2 = len(by_concept) > 0
    g3 = len(by_weather) == 0
    g4 = len(by_topic) == 0
    _route = f"{len(by_name)} lines" if by_name else (
        f"direct retrieve {float(_top[0][1]):.2f}" if _direct else "NEITHER")
    print(f"   «baddle» (name) → identity grounds:   {_ok(g1)}  ({_route})")
    print(f"   «что ты такое» (concept resonance):   {_ok(g2)}  ({len(by_concept)} lines)")
    print(f"   unrelated query → no self-dump:       {_ok(g3)}  ({len(by_weather)} lines)")
    print(f"   topic query → RAG owns it, no self:   {_ok(g4)}  ({len(by_topic)} lines)")
    checks += [g1, g2, g3, g4]

    print(f"\n{'=' * 56}\n{sum(checks)}/{len(checks)} checks passed")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
