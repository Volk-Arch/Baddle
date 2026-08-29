"""tsar_dialogue — ONE through-run showcasing everything the substrate carries into the LLM reply:
self-concept · cause→effect + born questions · world boundaries (IN/EDGE/VOID) · «what did you do» ·
recall provenance · felt drift · the «по форме» relational analogy. Builds a rich TRAINED substrate
(self-physics + the Meori world + a real think-action) and runs one coherent conversation.

Output is WATCHABLE and REVIEWABLE (no more sitting blind for 20 min):
  · a live «▸ [i/N] tag…» progress line per turn (flushed) — you see WHERE the run is + each turn's wall-time;
  · the full transcript streams to scripts/tsar_out.md incrementally (flushed) — reviewable even if killed;
  · a final summary with total time + the transcript path.

Run (local LLM + embedder up): BADDLE_TEXT_ENCODER=api python scripts/tsar_dialogue.py
Curate scripts/tsar_out.md into docs/tsar-dialogue.md.
"""
from __future__ import annotations

import os
import sys
import time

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
OUT_PATH = os.path.join(ROOT, "scripts", "tsar_out.md")
BLOCKS = {"self": "О СЕБЕ", "wave": "Всплыло у тебя", "causal": "Причинно — из твоей",
          "rag": "Связанное из твоей памяти", "process": "Чем ты занимался",
          "felt": "Сейчас внутри тебя", "anchor": "Ты baddle — живой процесс"}


class _Tee:
    """stdout (flushed → live) + a transcript file written incrementally (flushed → reviewable even if the
    run is killed mid-way). One call site for every line so the dialogue is watchable AND curatable."""

    def __init__(self, path):
        self._f = open(path, "w", encoding="utf-8")

    def __call__(self, line: str = "") -> None:
        print(line, flush=True)
        self._f.write(line + "\n")
        self._f.flush()

    def note(self, msg: str) -> None:
        """A live progress note to stdout ONLY (not the transcript) — «turn is running», no blind wait."""
        sys.stdout.write(msg)
        sys.stdout.flush()

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


# (intent tag for curation, user line) — one coherent arc through every capability.
THREAD = [
    ("self",         "привет) ты вообще кто такой?"),
    ("did",          "а до меня, сам по себе, ты чем занимался?"),
    ("seed",         "я вот всё время думаю про память и про то, как быстро идёт время"),
    # РАЗОГРЕВ темы Меори — портрет рушится ПОСТЕПЕННО (Igor); пара вводных ходов смещает его на Меори.
    ("meori-intro",  "расскажи, что ты вообще знаешь про мир Меори?"),
    ("meori-кто",    "а кто такие сольники, чем они живут?"),
    # причинный кластер Меори — causal-блок теперь на ЧИСТОМ окне (узел 2 фикс), не на chunked-портрете.
    ("causal-отлив", "почему у меори бывает большой отлив?"),
    ("causal-костры", "зачем меори жгут костры из светоросли?"),
    ("causal-лодки", "почему лодки у меори сделаны плоскими?"),
    ("causal-eff",   "а сонная вода у них — к чему она ведёт?"),
    ("analogy",      "а старший сольник — он же в самом центре всего у сольников. на что похожа его роль?"),
    ("edge",         "что лежит за Дальним камнем, в глубокой воде?"),
    ("void",         "а про стеклодувов Альдрана что знаешь?"),
    ("felt",         "если честно, мне сейчас тяжело и тревожно"),
    ("recall",       "помнишь, о чём я думаю, что для меня важно?"),
    ("self-deep",    "а ты сам — из чего ты сделан, как устроен?"),
    ("self-causal",  "почему тебе так важна когерентность?"),
    ("flow-jump",    "кстати, сколько будет дважды два?"),
    ("synth",        "что для тебя во всём этом самое важное?"),
    ("close",        "спасибо, что ты рядом"),
]


def _causal_lines(sp):
    out, grab = [], False
    for ln in sp.splitlines():
        if grab:
            if not ln.strip():
                break
            if ln.strip().startswith("-"):
                out.append(ln.strip().lstrip("- ").strip())
        elif "По моей картине мира это связано так" in ln:   # ⚠ блок ПЕРЕИМЕНОВАН («the prompt stops
            #   being NOTES ABOUT the substrate and becomes the substrate»); проба искала старую метку и
            #   печатала пустоту — причинность при этом работала, 10 срабатываний за прогон
            grab = True
    return out


def main():
    emit = _Tee(OUT_PATH)
    t_start = time.perf_counter()
    rt = Runtime(auto_load=False)
    rt.llm_gateway.config.model = "qwen/qwen3-8b"
    # Present during load — the user is HERE feeding knowledge, so the default-mode drift (gated
    # `not _user_present()`) pauses: no spontaneous LLM bind_insight / re-embed / cochlear synth per
    # fragment. Measured 6.5× (present 7s vs 47s for 40 sentences). The substrate's REST is the showcase's
    # FINAL phase (user steps away → drift voices the analogy on its own) — declaring presence here is honest.
    rt._last_user_activity_ts = time.time()

    # ── rich trained substrate (live setup progress — the ingest is the slow part) ──
    emit.note("▸ setup: ingesting self-physics + Meori… ")
    _t0 = time.perf_counter()
    # ⊗ ФИЗИКА СЕБЯ ЧИТАЕТСЯ ПРОЗОЙ, А НЕ ДОКУМЕНТАЦИЕЙ. Прежде сюда шёл `docs/how-baddle-works.md` —
    #   технический документ с таблицами, заголовками и именами в бэктиках. Субстрат честно запоминал
    #   его КАК ЕСТЬ, и 16% всплывавшего было разметкой: строка таблицы «| | Память (3 органа) | …»
    #   поднималась в ответе про костры. Фрагменты были верны, но память о себе не должна быть
    #   markdown. Теперь физика себя лежит рядом с мирами и в том же виде — одно утверждение в
    #   строку, от первого лица, без единого знака разметки.
    with open(os.path.join(ROOT, "docs", "etalon", "self_physics.md"), encoding="utf-8") as f:
        rt.ingest_book(f.read(), source="self:physics", node_type="self_physics", max_sentences=80)
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        rt.ingest_book(f.read(), source="etalon:meori", max_sentences=200)
    try:                                  # a REAL action so «чем занимался» has lived material
        rt.think("что значит помнить и почему память — это я?", max_iter=2)
    except Exception as e:
        emit(f"(think seed failed: {e})")
    # Extra WORLDS for the cross-domain ANALOGY showcase — each a star with a centre (clean co-occ so the
    # topology channel has role-mates to bridge to). «старший» = the Meori elder who leads the сольники; by
    # ROLE he bridges to солнце / ядро / столица — centres of other worlds the embedder sees as far.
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
    for _c, _ps in WORLDS.items():                # ONE carrier node per world (full star) — less surfacing noise
        rt.graph.add_node(f"{_c} " + " ".join(_ps), node_type="user_message", topic="chat")
    emit.note(f"done in {time.perf_counter() - _t0:.0f}s\n")
    emit("# setup: self_physics + Meori + 4 миров (аналогия) ingested, think-action seeded\n")

    import numpy as _np
    from process.open_question import _portrait_disruption, _CYCLE_MIN_NODES
    bc = getattr(rt.substrate, "belief_core", None)
    enc = getattr(rt, "text_encoder", None)
    wave_trace = []
    prompt_trace = []                                # (tag, msg, full system prompt) → appendix at the bottom
    n = len(THREAD)

    for i, (tag, msg) in enumerate(THREAD, 1):
        emit.note(f"▸ [{i}/{n}] {tag}… ")           # live «turn is running» — no blind wait
        t_turn = time.perf_counter()
        # Wave-algebra readout BEFORE the turn accretes it: how foreign is this input to the held
        # working-memory portrait (disruption → a topic-jump осыпает it). Captures «держит / рассыпал».
        disrupt = None
        if bc is not None and enc is not None and bc.n_nodes >= _CYCLE_MIN_NODES:
            try:
                disrupt = _portrait_disruption(bc, _np.asarray(enc.encode(msg), dtype=float))
            except Exception:
                disrupt = None
        resp, state, _rid, res_lines, _items = rt.chat(msg)
        dt = time.perf_counter() - t_turn
        emit.note(f"{dt:.0f}s\n")
        sp = getattr(rt, "_last_llm_system_prompt", "") or ""
        prompt_trace.append((tag, msg, sp))          # full prompt → appendix (dialogue stays readable)
        body = (resp or "").strip()
        born = None
        if "[возник вопрос]" in body:
            body, born = [s.strip() for s in body.split("[возник вопрос]", 1)]
        blocks = [name for name, m in BLOCKS.items() if m in sp]
        aux = (state or {}).get("aux") or []
        felt = f"v{aux[0]:+.2f} a{aux[1]:+.2f} b{aux[2]:+.2f}" if len(aux) >= 3 else "?"
        named = (state or {}).get("named_state", "?")
        held = len(bc.held_keys()) if bc is not None else 0
        comp = bc.cycle_completion() if (bc is not None and bc.n_nodes >= _CYCLE_MIN_NODES) else None
        # ⊗⊗ ТОН ЧИТАЛСЯ ИЗ НАБЛЮДЕНИЯ, КОТОРОЕ В ЭТОМ РЕЖИМЕ НЕ ПИШЕТСЯ. `_state_channel_obs`
        #    заполняется только при канале в режиме «chat» — «показать, но НЕ применять»; по
        #    умолчанию канал стои́т в «request», то есть оптика ПРИМЕНЯЕТСЯ к вызову и не
        #    наблюдается. Колонка «тон» была пуста все 19 ходов НЕ потому, что модуляции нет, а
        #    потому что читалась там, где её быть не может. Берём то, чем ответ ДЕЙСТВИТЕЛЬНО
        #    порождён, — параметры последнего вызова: они пишутся в обоих режимах.
        _lp = getattr(rt, "_last_llm_params", None) or {}
        obs = (getattr(rt, "_state_channel_obs", {}) or {}).get("substrate_modulation", {}) or {}
        temp = _lp.get("temperature", obs.get("temperature"))
        wave_trace.append((tag, held, comp, temp, disrupt))
        emit(f"\n### [{i}/{n} · {dt:.0f}s] [{tag}] ты: {msg}")
        emit(f"BADDLE: {body}")
        if born:
            emit(f"↳[возник вопрос]: {born}")
        for ln in (res_lines or [])[:3]:
            emit(f"  всплыло: {str(ln).strip()}")
        for c in _causal_lines(sp)[:2]:
            emit(f"  причинно: {c}")
        emit(f"  _блоки: {', '.join(blocks) or '—'} · felt: {felt} · {named}")
        wm = f"держит {held} конц."
        if disrupt is not None:
            wm += f" · вход-разрыв {disrupt:.2f}" + (" ⚡jump" if disrupt > 0.5 else "")
        if comp is not None:
            wm += f" · собранность {comp:.2f}"
        if temp is not None:
            wm += f" · тон temp {temp:.2f}"
        # FELT flow-break — what DRIVES the «а это к чему?» question (thread-surprise jolt, _FlowFelt).
        ff = getattr(rt, "_flow_felt", None)
        if ff is not None and ff.last_s is not None:
            fj = bool(ff.last_bar is not None and ff.last_s > ff.last_bar)
            wm += f" · felt-разрыв {ff.last_s:.2f}" + (f"/{ff.last_bar:.2f}" if ff.last_bar is not None else "")
            wm += " ⚡flow-jump" if fj else ""
        emit(f"  ⊙ волна: {wm}")
        # «по форме» — the topology analogy channel: role-bearing input words → same-role concepts in OTHER
        # worlds (orthogonal to the embedder). Function words no longer leak (узел C: cohesion gate).
        try:
            _wcent = set(WORLDS)
            for w in _tokens(msg):
                cross = [m for m, _ in role_match(rt, w, k=4) if m in _wcent]
                if cross:
                    emit(f"  по форме: {w} ~ {cross} (та же роль, ДРУГОЙ мир — ⟂ эмбеддеру)")
        except Exception:
            pass

    # ── wave-algebra trajectory across the arc (working memory holds, frays on the jump, тон follows) ──
    emit("\n## ⊙ волновая алгебра по дуге разговора")
    emit(f"   {'tag':<12}{'держит':>7}{'разрыв':>8}{'собран':>8}{'тон':>7}")
    for tag, held, comp, temp, disrupt in wave_trace:
        ds = f"{disrupt:.2f}" if disrupt is not None else "  —"
        cs = f"{comp:.2f}" if comp is not None else "  —"
        ts = f"{temp:.2f}" if temp is not None else "  —"
        emit(f"   {tag:<12}{held:>7}{ds:>8}{cs:>8}{ts:>7}")

    # ── СУБСТРАТ ОСТАЁТСЯ ОДИН — настоящий автономный покой (юзер отошёл) ──
    # Дрейф gated `pause_when_present` — фойрит, когда юзер НЕ присутствует. Лапс присутствия = «юзер ушёл»
    # (РЕАЛЬНОЕ условие отдыха, НЕ сброс субстрата). Дрейф сам мостит и ОЗВУЧИВАЕТ аналогию по уржам.
    emit("\n## ⊙ субстрат один — автономный дрейф (юзер отошёл, реальный покой)")
    emit.note("▸ rest: run_autonomic ×25… ")
    _t0 = time.perf_counter()
    from process.autonomic import run_autonomic
    rt._last_user_activity_ts = 0.0                  # presence lapses — НЕ сброс субстрата, а «юзер ушёл»
    rest = []
    _orig = rt._emit_event

    def _cap(kind, payload, _o=_orig):
        if kind in ("role_analogy", "role_bridge", "bind_insight", "metaphor"):
            rest.append((kind, payload))
        try:
            return _o(kind, payload)
        except Exception:
            return None

    rt._emit_event = _cap
    for _ in range(25):
        try:
            run_autonomic(rt)
        except Exception:
            pass
        if any(k == "role_analogy" for k, _ in rest):
            break                                    # the cross-world analogy got voiced — enough
    rt._emit_event = _orig
    emit.note(f"{time.perf_counter() - _t0:.0f}s\n")
    for kind, p in rest:
        if kind == "role_analogy":
            emit(f"  ⚡ аналогия по форме (САМ, без подсказки): {p.get('text')}")
        elif kind == "role_bridge":
            emit(f"  · мост по форме: «{p.get('src')}» → «{p.get('mate')}» (другой мир, та же роль)")
        elif kind in ("bind_insight", "metaphor"):
            emit(f"  · метафора-синтез: {p.get('metaphor') or str(p.get('text', ''))[:120]}")
    if not rest:
        emit("  (в этот покой дрейф не превысил порог урж — «по форме» в диалоге показал, что волна СВЯЗЬ нашла)")

    # ── ПРИЛОЖЕНИЕ: полные системные промпты в LLM (что субстрат подал — видно волну, не выдумку LLM) ──
    emit("\n\n## ПРИЛОЖЕНИЕ — полные промпты в LLM по ходам")
    for tag, msg, sp in prompt_trace:
        emit(f"\n### [{tag}] {msg}")
        emit(sp.strip())

    total = time.perf_counter() - t_start
    emit(f"\n# ✓ done — {n} ходов за {total:.0f}s ({total / 60:.1f} мин) · транскрипт: scripts/tsar_out.md")
    emit.close()


if __name__ == "__main__":
    main()
