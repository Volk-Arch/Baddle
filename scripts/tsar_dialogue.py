"""tsar_dialogue — ONE through-run showcasing everything the substrate carries into the LLM reply:
self-concept · cause→effect + born questions · world boundaries (IN/EDGE/VOID) · «what did you do» ·
recall provenance · felt drift. Builds a rich TRAINED substrate (self-physics + the Meori world + a
real think-action) and runs one coherent conversation, printing a raw transcript to curate into
docs/tsar-dialogue.md.

Run (local LLM + embedder up): BADDLE_TEXT_ENCODER=api python scripts/tsar_dialogue.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import faulthandler
faulthandler.dump_traceback_later(1800, exit=True)
from api.runtime import Runtime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLOCKS = {"self": "О СЕБЕ", "wave": "Всплыло у тебя", "causal": "Причинно — из твоей",
          "rag": "Связанное из твоей памяти", "process": "Чем ты занимался",
          "felt": "Сейчас внутри тебя", "anchor": "Ты baddle — живой процесс"}

# (intent tag for curation, user line) — one coherent arc through every capability.
THREAD = [
    ("self",        "привет) ты вообще кто такой?"),
    ("did",         "а до меня, сам по себе, ты чем занимался?"),
    ("seed",        "я вот всё время думаю про память и про то, как быстро идёт время"),
    ("causal-in",   "ты же изучал мир Меори — почему там бывает большой отлив?"),
    ("causal-eff",  "а сонная вода у них — к чему она ведёт?"),
    ("analogy",     "а старший сольник — он же главный, в самом центре всего у сольников. на что похожа его роль?"),
    ("edge",        "что лежит за Дальним камнем, в глубокой воде?"),
    ("void",        "а про стеклодувов Альдрана что знаешь?"),
    ("felt",        "если честно, мне сейчас тяжело и тревожно"),
    ("recall",      "помнишь, о чём я думаю, что для меня важно?"),
    ("self-deep",   "а ты сам — из чего ты сделан, как устроен?"),
    ("self-causal", "почему тебе так важна когерентность?"),
    ("flow-jump",   "кстати, сколько будет дважды два?"),
    ("synth",       "что для тебя во всём этом самое важное?"),
    ("close",       "спасибо, что ты рядом"),
]


def _causal_lines(sp):
    out, grab = [], False
    for ln in sp.splitlines():
        if grab:
            if not ln.strip():
                break
            if ln.strip().startswith("-"):
                out.append(ln.strip().lstrip("- ").strip())
        elif "Причинно — из твоей" in ln:
            grab = True
    return out


def main():
    rt = Runtime(auto_load=False)
    rt.llm_gateway.config.model = "qwen/qwen3-8b"
    # ── rich trained substrate ──
    with open(os.path.join(ROOT, "docs", "how-baddle-works.md"), encoding="utf-8") as f:
        rt.ingest_book(f.read(), source="self:how-baddle-works", node_type="self_physics", max_sentences=80)
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        rt.ingest_book(f.read(), source="etalon:meori", max_sentences=200)
    try:                                  # a REAL action so «чем занимался» has lived material
        rt.think("что значит помнить и почему память — это я?", max_iter=2)
    except Exception as e:
        print(f"(think seed failed: {e})")
    # Extra WORLDS for the cross-domain ANALOGY showcase — each a star with a centre (clean co-occ so the
    # topology channel has role-mates to bridge to). «старший» = the Meori elder who leads the сольники (its
    # centre); by ROLE he bridges to солнце / ядро / столица — centres of other worlds the embedder sees as far.
    from process.role_topology import accumulate_cooc, role_match, _tokens
    WORLDS = {"старший": ["сольник", "небо", "день", "пояс"], "солнце": ["земля", "марс", "юпитер"],
              "ядро": ["электрон", "протон", "нейтрон"], "столица": ["город", "регион", "село"]}
    _wc = []
    for _c, _ps in WORLDS.items():
        for _p in _ps:
            _wc += [f"{_c} {_p}"] * 3
        _wc.append(f"{_c} " + " ".join(_ps))
        _wc.append(" ".join(_ps))
    accumulate_cooc(rt, _wc)
    for _s in _wc:
        rt.graph.add_node(_s, node_type="user_message", topic="chat")
    print("# setup: self_physics + Meori + 4 миров (аналогия) ingested, think-action seeded\n")

    import numpy as _np
    from process.open_question import _portrait_disruption, _CYCLE_MIN_NODES
    bc = getattr(rt.substrate, "belief_core", None)
    enc = getattr(rt, "text_encoder", None)
    wave_trace = []

    for tag, msg in THREAD:
        # Wave-algebra readout BEFORE the turn accretes it: how foreign is this input to the held
        # working-memory portrait (disruption → a topic-jump осыпает it), and how collected the held
        # thought currently is (cycle_completion). Captures «держит тему / рассыпал / собрался».
        disrupt = None
        if bc is not None and enc is not None and bc.n_nodes >= _CYCLE_MIN_NODES:
            try:
                disrupt = _portrait_disruption(bc, _np.asarray(enc.encode(msg), dtype=float))
            except Exception:
                disrupt = None
        resp, state, _rid, res_lines, _items = rt.chat(msg)
        sp = getattr(rt, "_last_llm_system_prompt", "") or ""
        body = (resp or "").strip()
        born = None
        if "[возник вопрос]" in body:
            body, born = [s.strip() for s in body.split("[возник вопрос]", 1)]
        blocks = [n for n, m in BLOCKS.items() if m in sp]
        aux = (state or {}).get("aux") or []
        felt = f"v{aux[0]:+.2f} a{aux[1]:+.2f} b{aux[2]:+.2f}" if len(aux) >= 3 else "?"
        named = (state or {}).get("named_state", "?")
        # held portrait AFTER the turn — what working memory is holding, how collected, what tone it set
        held = len(bc.held_keys()) if bc is not None else 0
        comp = bc.cycle_completion() if (bc is not None and bc.n_nodes >= _CYCLE_MIN_NODES) else None
        obs = (getattr(rt, "_state_channel_obs", {}) or {}).get("substrate_modulation", {}) or {}
        temp = obs.get("temperature")
        wave_trace.append((tag, held, comp, temp, disrupt))
        print(f"\n### [{tag}] ты: {msg}")
        print(f"BADDLE: {body}")
        if born:
            print(f"↳[возник вопрос]: {born}")
        for ln in (res_lines or [])[:3]:
            print(f"  всплыло: {str(ln).strip()}")
        for c in _causal_lines(sp)[:2]:
            print(f"  причинно: {c}")
        print(f"  _блоки: {', '.join(blocks) or '—'} · felt: {felt} · {named}")
        wm = f"держит {held} конц."
        if disrupt is not None:
            wm += f" · вход-разрыв {disrupt:.2f}" + (" ⚡jump" if disrupt > 0.5 else "")
        if comp is not None:
            wm += f" · собранность {comp:.2f}"
        if temp is not None:
            wm += f" · тон temp {temp:.2f}"
        # FELT flow-break — what now DRIVES the «а это к чему?» question (thread-surprise jolt, _FlowFelt),
        # vs the disrupt above which is theme_fit telemetry of the held portrait. A flow-jump here SHOULD
        # coincide with a born flow-question on a SHARP topic-switch and stay quiet on a coherent arc.
        ff = getattr(rt, "_flow_felt", None)
        if ff is not None and ff.last_s is not None:
            fj = bool(ff.last_bar is not None and ff.last_s > ff.last_bar)
            wm += f" · felt-разрыв {ff.last_s:.2f}" + (f"/{ff.last_bar:.2f}" if ff.last_bar is not None else "")
            wm += " ⚡flow-jump" if fj else ""
        print(f"  ⊙ волна: {wm}")
        # «по форме» — the topology analogy channel: role-bearing input words → same-role concepts in OTHER
        # worlds (orthogonal to the embedder). This is the structural analogue the WAVE hands the LLM.
        try:
            _wcent = set(WORLDS)                        # the clean centres; filters co-occ noise from the prose
            for w in _tokens(msg):
                ms = [m for m, _ in role_match(rt, w, k=4)]
                cross = [m for m in ms if m in _wcent]
                if cross:                               # a CLEAN cross-world bridge (same role, другой мир)
                    print(f"  по форме: {w} ~ {cross} (та же роль, ДРУГОЙ мир — ⟂ эмбеддеру)")
        except Exception:
            pass
        # On the ANALOGY turn — print the FULL system prompt (what the substrate fed the LLM, so it's clear the
        # cross-world bridge came from the WAVE, not invented by the LLM), then let the drift VOICE it itself.
        if tag == "analogy":
            print("\n  ── ЧТО СУБСТРАТ ПОДАЛ В LLM (полный системный промпт) ──")
            for ln in sp.splitlines():
                if ln.rstrip():
                    print(f"  | {ln.rstrip()}")
            rt.substrate.energy = 1.0                  # at rest the drift has bandwidth
            rt._last_question_ts = 0.0                 # showcase: let the drift VOICE it (not cooldown-blocked)
            try:
                rt.cognition_load.reset()              # clear the LLM-budget defer (5 turns loaded it) so it voices
            except Exception:
                pass
            n0 = len(rt.graph.nodes)
            rt._maybe_role_bridge(msg)                 # drift bridges + VOICES the cross-world analogy
            voiced = [n for n in rt.graph.nodes[n0:] if getattr(n, "type", "") == "role_analogy"]
            if voiced:
                print(f"\n  ⚡ baddle (САМ, без подсказки — аналогия по форме): {voiced[-1].text}")
            else:
                print("\n  (дрейф не озвучил на этом прогоне — «по форме» выше показал: волна СВЯЗЬ нашла)")

    # ── wave-algebra trajectory across the arc (working memory holds, frays on the jump, тон follows) ──
    print("\n## ⊙ волновая алгебра по дуге разговора")
    print(f"   {'tag':<12}{'держит':>7}{'разрыв':>8}{'собран':>8}{'тон':>7}")
    for tag, held, comp, temp, disrupt in wave_trace:
        ds = f"{disrupt:.2f}" if disrupt is not None else "  —"
        cs = f"{comp:.2f}" if comp is not None else "  —"
        ts = f"{temp:.2f}" if temp is not None else "  —"
        print(f"   {tag:<12}{held:>7}{ds:>8}{cs:>8}{ts:>7}")


if __name__ == "__main__":
    main()
