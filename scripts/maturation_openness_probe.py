"""maturation_openness_probe — young substrate asks a LOT, mature one rarely (Igor 2026-06-16).

The earlier probes ran on the MATURE substrate (_self_scratch, 2653 nodes) — and everything
read flat, because a mature wave closes almost everything by experience. That's not a metric
failure: it IS «few questions when grown». The real, falsifiable axis is the MATURATION CURVE —
the same shape as learned-hearing's «STT share falls»: openness (unmet input → a question) should
be HIGH on a fresh substrate and FALL as memory accrues.

Run on a FRESH substrate (auto_load=False, empty memory = «infant»), feed a varied stream in
stages, and at each stage measure how OPEN the fixed probes are:
  openness = the input finds NO closing resonance — substrate-relative (no outlier clears the
  input's own adaptive bar; an empty/sparse memory closes nothing → fully open).

Prediction (refuted if false): mean openness falls monotonically as the substrate matures;
an alien input stays open (never covered); and once the kitchen cluster is learned, «нож» closes
while it's still young — i.e. the questions taper exactly as memory fills the gaps.

Run: BADDLE_TEXT_ENCODER=api python scripts/maturation_openness_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from adapters.phase_text import TEXT_PHASE_DIM, PhaseTextAdapter
from api.runtime import Runtime
from core.phase_memory import adaptive_resonance_threshold, circular_similarity

print("constructing FRESH substrate (auto_load=False, empty memory = infant)…", flush=True)
rt = Runtime(auto_load=False)
# The infant is NOT in deliberate-learning mode — that user-intent toggle BYPASSES the form gate by design
# («user owns what they feed while studying»), and the machine's runtime_config may have it ON. The passive
# «вопрос ≠ шум» gate is what this probe measures, so pin it off (the form_learnability logic is correct;
# learning_mode just short-circuits it to 1.0).
rt.learning_mode = False
_adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
print(f"  encoder={type(rt.text_encoder).__name__}\n", flush=True)

_cache: dict[str, np.ndarray] = {}


def _enc(text: str) -> np.ndarray:
    if text not in _cache:
        _cache[text] = np.asarray(_adapter.encode(text, rt.text_encoder), dtype=float) % (2 * np.pi)
    return _cache[text]


# A varied life-stream, clustered by topic so probes get covered as it grows.
STREAM = [
    # kitchen / knife / food
    "на кухне лежал острый нож", "я порезал хлеб к завтраку", "мама резала овощи для супа",
    "нож затупился, его надо наточить", "я почистил картошку ножом", "яблоко разрезали на дольки",
    "повар нарезал мясо тонкими ломтиками", "на доске лежали морковь и лук",
    # window / air
    "я открыл окно проветрить комнату", "из окна дул свежий ветер", "форточка была приоткрыта",
    "в комнате стало душно, надо проветрить", "за окном шёл дождь", "окно запотело от холода",
    # recording / device
    "я включил диктофон на лекции", "камера снимала всё вокруг", "разговор записали на телефон",
    "он сохранил запись встречи", "микрофон стоял на столе", "запись получилась чёткой",
    # weather / time
    "сегодня вторник, рабочий день", "небо было ясное и синее", "солнце село за горизонт",
    "наступила прохладная осень", "часы показывали полдень", "утро было туманным",
    # home / objects
    "на полке стояли старые книги", "лампа давала мягкий свет", "кот спал на диване",
    "чайник закипел на плите", "ковёр лежал на полу", "в вазе стояли цветы",
    # work / city
    "завтра встреча с командой", "я писал отчёт весь день", "поезд опоздал на десять минут",
    "в кафе пахло свежим кофе", "по улице ехали машины", "магазин закрылся в восемь",
]
# Triple it with light variation so the stream is long enough to show a curve.
STREAM = STREAM + [s + "." for s in STREAM] + ["вспоминаю: " + s for s in STREAM]

PROBES = [
    ("нож",            "я взял нож"),
    ("нож→яблоко",     "я взял нож чтобы разрезать яблоко"),
    ("запись",         "я включил запись"),
    ("окно",           "я открыл окно"),
    ("факт-вторник",   "сегодня вторник"),
    ("alien",          "брхзщ квырл фұтнг"),
]


def openness(probe_text: str) -> float:
    """1.0 = no closing resonance (open → a question); 0.0 = a substrate-relative outlier closes it."""
    mem = rt.substrate.phase_memory._snapshots
    tp = _enc(probe_text)
    sims = []
    for s in mem:
        ctx = s.context or {}
        if not ctx.get("text"):
            continue
        sp = np.asarray(s.phases, dtype=float)
        if sp.shape[0] == tp.shape[0]:
            sims.append(float(circular_similarity(tp, sp)))
    if len(sims) < 3:
        return 1.0  # nothing to resonate with — fully open (infant)
    sims = np.array(sims)
    bar = adaptive_resonance_threshold(sims)        # mean + 2σ, substrate-relative
    return 0.0 if (sims >= bar).any() and sims.max() >= bar else 1.0


def question(probe_text: str) -> int:
    """Full gate: OPEN (no closing recall) AND readable FORM (not alien) — Igor's «вопрос =
    открытость × форма-своя». Mirrors process.open_question.maybe_note_gap."""
    if openness(probe_text) < 1.0:
        return 0
    try:
        return 1 if rt._form_learnability(probe_text) >= 0.5 else 0
    except Exception:
        return 1


def feed(texts):
    for t in texts:
        rt.char_encoder.absorb(t)              # grow the FORM co-occurrence model
        try:
            rt._absorb_input_surprise(t)       # habituate the running typicality DISTRIBUTION
        except Exception:                      # (_form_typ_*) that form_learnability reads
            pass
        rt.substrate.phase_memory.add(_enc(t), ts=0.0, context={
            "text": t, "source": "life", "valence": 0.0, "state_phases": [0.0] * 7})


STAGES = [0, 12, 30, 60, len(STREAM)]
print(f"{'memory':>7}  " + "  ".join(f"{lbl:>12}" for lbl, _ in PROBES) + f"  {'mean':>6}")
print("-" * 92)
fed = 0
curve = []
for target in STAGES:
    if target > fed:
        feed(STREAM[fed:target])
        fed = target
    vals = [question(txt) for _, txt in PROBES]   # full gate: openness × form
    mean_excl_alien = float(np.mean(vals[:-1]))   # alien excluded from the «maturing» mean
    curve.append(mean_excl_alien)
    print(f"{len(rt.substrate.phase_memory._snapshots):>7}  "
          + "  ".join(f"{v:>12d}" for v in vals) + f"  {mean_excl_alien:>6.2f}")

print("\n  mature form_learnability (the alien gate): "
      + "  ".join(f"{lbl}={rt._form_learnability(txt):.2f}" for lbl, txt in PROBES))

falls = all(curve[i] >= curve[i + 1] for i in range(len(curve) - 1)) and curve[0] > curve[-1]
alien_q = question(PROBES[-1][1])
print(f"  question curve (openness×form, excl. alien): {[round(c, 2) for c in curve]}")
print(f"  [{'PASS' if falls else '**FAIL**'}] questions taper as the substrate matures (young asks more)")
print(f"  [{'PASS' if alien_q == 0 else '**FAIL**'}] alien is NOT a question once form matures (вопрос ≠ шум)")
