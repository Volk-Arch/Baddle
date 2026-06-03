"""LLM gateway — conditional caller для substrate-aware response generation.

Wraps OpenAI-compatible HTTP API (LM Studio default; works с OpenAI, vLLM,
любым /v1/chat/completions-compatible endpoint).

Builds state-aware system prompt: substrate prefix + RAG context от action
graph similarity retrieval.

См. ../../docs/target-architecture.md § Layer 3d.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np

from adapters.text import TextEncoder


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think(text: str) -> str:
    """Remove stray `<think>…</think>` blocks a thinking model (Qwen3/R1) may emit
    despite the `/no_think` directive — they must never leak into the chat reply."""
    return _THINK_RE.sub("", text or "").strip()
from core.projections import (
    activity_zone,
    balance,
    named_state,
    q_factor,
    substrate_llm_params,
)
from core.soul import Substrate
from process.chat import is_text_polluted
from core.state_vector import StateVector
from memory.graph import ActionGraph


@dataclass
class LLMConfig:
    api_url: str = "http://localhost:1234"
    api_key: str = ""
    model: str = ""
    temperature: float = 0.7
    # The ONE output cap, applied everywhere (chat + modes + introspection +
    # search). max_tokens is a CEILING, not a target — a high value never makes
    # replies longer, it only stops them being TRUNCATED mid-answer (Igor's
    # most-hated). Generous default; tune in Settings (local LLM, 32k context).
    max_tokens: int = 8192
    timeout_seconds: float = 60.0
    # Qwen3 chat template directive — suppress reasoning phase. Non-Qwen3
    # models ignore the token. Default True для local LM Studio (Qwen3-8B).
    no_think: bool = True
    # Substrate-driven sampling — `LLMGateway.chat` computes the per-call
    # temperature / top_p from substrate Q-factor (V1-port #9, см.
    # core/projections.substrate_llm_params). Static `temperature` /
    # `top_p` configs above are the fallback when this is False or no
    # substrate is reachable (autonomic raw `_call_api` paths).
    substrate_modulation: bool = True


def build_state_prefix(
    state: StateVector,
    substrate: Substrate,
    blend_top_n: int = 3,
    *,
    runtime: Any | None = None,
    lang: str = "en",
) -> str:
    """Build substrate context string для system prompt — VECTOR form.

    Three layers (per Igor's audit «куда стремится, а не куда есть»):
      WHERE — current state в одной строке (mood · self-state · zone)
      PULL — direction substrate's trajectory tugs toward (dominant_loop +
             sync_regime stance + top chem-gradient axis)
      HOW — behavioural posture hint that LLM aligns response с
            (compose всех above into «отвечай так-то»)

    Substrate is a wave organism с drift, не snapshot. Telling LLM «I'm
    here AND here's where I'm tugging» gives it actionable instruction
    rather than telemetry.

    `lang` switches keyword labels EN ⇄ RU.

    Substrate's `surface_state_to_llm` knob gates the entire prefix —
    when False (default per Igor 2026-05-28), returns empty string.
    Substrate IS a process: its state shapes recall + dynamics + hub-
    волна already, без becoming conversation topic for the LLM. The
    LLM gets bare user query + wave_resonance context, без biology
    readout that would make every response self-referential.
    """
    if not bool(getattr(substrate, "surface_state_to_llm", False)):
        return ""
    ru = lang == "ru"

    def _kw(en: str, ru_text: str) -> str:
        return ru_text if ru else en

    # ── Where (current snapshot, single line) ─────────────────────────────
    bal = balance(state)
    if bal < 0.3:
        bal_label = _kw('depleted', 'истощённое')
    elif bal < 0.5:
        bal_label = _kw('low energy', 'низкая энергия')
    elif bal <= 1.5:
        bal_label = _kw('balanced', 'сбалансированное')
    elif bal <= 2.0:
        bal_label = _kw('high arousal', 'повышенная активация')
    else:
        bal_label = _kw('overactive', 'перенасыщенное')

    zone_raw = activity_zone(state)
    zone_label_ru = {
        'rest': 'тихо внутри', 'light': 'мягко включён',
        'active': 'в работе', 'intense': 'на пределе',
    }
    zone_label_en = {
        'rest': 'quiet inside', 'light': 'lightly engaged',
        'active': 'in flow', 'intense': 'near limit',
    }
    zone_label = (zone_label_ru if ru else zone_label_en).get(zone_raw, zone_raw)

    where = f"{_kw('mood', 'настроение')} {named_state(state)} · {bal_label} · {zone_label}"

    # ── Biology readout — explicit chem axis state (DA / 5HT / NE / GABA)
    # Substrate's behaviour is downstream of its chem; tell LLM literally
    # what neurochemistry is doing right now. Confidence ≡ 5HT (hyst);
    # drive/reward ≡ DA (gain); arousal ≡ NE (aperture); recovery ≡
    # GABA (damping). Each axis ∈ [0.05, 1.45] — map к 3-band qualitative
    # token so LLM can colour its tone (high 5HT = certain, low 5HT =
    # doubting, etc.).
    def _band(v: float, low: float, high: float) -> int:
        if v < low: return 0
        if v > high: return 2
        return 1
    da_band = _band(float(state.chem[0]), 0.4, 0.7)        # gain
    sht_band = _band(float(state.chem[1]), 0.4, 0.7)       # hyst (5HT)
    ne_band = _band(float(state.chem[2]), 0.4, 0.7)        # aperture
    gaba_band = _band(float(state.chem[4]), 0.4, 0.7)      # damping
    sht_labels_ru = ('сомневаюсь', 'обычно уверен', 'уверенно')
    sht_labels_en = ('doubting', 'mildly certain', 'confident')
    da_labels_ru = ('без подъёма', 'обычная драйв', 'на подъёме')
    da_labels_en = ('low reward', 'normal drive', 'elevated drive')
    ne_labels_ru = ('расслаблен', 'обычное возбуждение', 'возбуждён')
    ne_labels_en = ('relaxed', 'normal arousal', 'aroused')
    gaba_labels_ru = ('активен', 'обычное торможение', 'тормозит')
    gaba_labels_en = ('active', 'normal inhibition', 'inhibited')
    biology = (
        f"{(sht_labels_ru if ru else sht_labels_en)[sht_band]} · "
        f"{(da_labels_ru if ru else da_labels_en)[da_band]} · "
        f"{(ne_labels_ru if ru else ne_labels_en)[ne_band]} · "
        f"{(gaba_labels_ru if ru else gaba_labels_en)[gaba_band]}"
    )

    # DA × 5HT profile — one-token behavioural quadrant. Subordinates the
    # biology line above: LLM reads «режим: Оптимист» first и colours
    # everything else accordingly. Igor's external LLM design 2026-05-18.
    try:
        from core.projections import dopamine_serotonin_profile
        prof = dopamine_serotonin_profile(state)
        profile_label = prof.get("profile_label_ru") if ru else prof.get("profile")
    except Exception:
        profile_label = None

    # Russell circumplex emotion — 8-segment label from valence × arousal
    # (aux[0] × chem[2]). Redundant с profile + biology lines from LLM's
    # POV (same source axes different projections), but explicit Russell
    # vocab («возбуждение» / «уныние» / «умиротворение») gives LLM a
    # second psych-tradition tone anchor. Igor's external LLM proposal
    # `RussellToPrompt(V, A)` — paradigm-aligned (existing projection,
    # not new state). «нейтрально» suppressed since не carries info.
    try:
        from core.projections import russell_emotion
        russ = russell_emotion(state)
        russell_label = russ.get("label_ru")
        if russell_label == "нейтрально":
            russell_label = None
    except Exception:
        russell_label = None

    # ── Why — the driver behind a notable state (the «кто вносит вклад» readout
    # in HUMAN words, so the substrate can answer «почему ты так?» honestly — no
    # raw axis names, no numbers). Only when balance has left its corridor (then
    # there's a real «почему»); in-corridor stays quiet so normal replies don't
    # carry telemetry. See core.projections.balance_contributions.
    why_line = ""
    try:
        from core.projections import balance_contributions
        _ab = balance_contributions(state)
        if _ab["band"] != "норма":
            _attr_axis_ru = {
                "DA": "драйв", "5HT": "стабильность", "NE": "возбуждение",
                "ACh": "обучаемость", "GABA": "торможение",
            }
            _attr_axis_en = {
                "DA": "drive", "5HT": "stability", "NE": "arousal",
                "ACh": "learning", "GABA": "inhibition",
            }
            _human = (_attr_axis_ru if ru else _attr_axis_en).get(
                _ab["dominant_axis"], _ab["dominant_axis"])
            _lvl = (_kw("high", "высоко") if _ab["dominant_value"] >= 0.5
                    else _kw("low", "низко"))
            _band = (_kw("balance down", "баланс просел") if _ab["band"] == "спад"
                     else _kw("balance overheated", "баланс перегрет"))
            why_line = f"{_band} · {_human} {_lvl}"
    except Exception:
        why_line = ""

    # ── Pull (direction vector — где substrate stремится) ─────────────────
    pull_parts: list[str] = []

    # Dominant named_state anchor — substrate's primary felt-mode pull.
    # Replaces V1 loop_engine 4-class dominant_loop with the same continuous
    # Mode Blender pattern (proximities → argmax) we applied к sync_regime.
    from core.projections import named_state_proximities
    proximities = named_state_proximities(state)
    dominant_anchor = max(proximities, key=proximities.get) if proximities else None
    sync_regime = None
    if runtime is not None:
        try:
            sync_regime = runtime._current_sync_regime() if hasattr(runtime, "_current_sync_regime") else None
        except Exception:
            pass

    anchor_pull_ru = {
        'flow':     'к потоку, в резонанс',
        'focus':    'к собранному вниманию',
        'stable':   'к равновесию, держать середину',
        'explore':  'к поиску, расширению',
        'insight':  'к консолидации, прояснению',
        'overload': 'к разрядке, снизить arousal',
        'burnout':  'к выходу из истощения, тише',
        'apathy':   'к восстановлению, тише',
    }
    anchor_pull_en = {
        'flow':     'toward flow, into resonance',
        'focus':    'toward gathered attention',
        'stable':   'toward balance, holding midpoint',
        'explore':  'toward exploration, widening',
        'insight':  'toward consolidation, crystallising',
        'overload': 'toward release, lowering arousal',
        'burnout':  'toward exit from depletion, quieter',
        'apathy':   'toward recovery, quieter',
    }
    if dominant_anchor:
        pull_label = (anchor_pull_ru if ru else anchor_pull_en).get(
            dominant_anchor, dominant_anchor)
        pull_parts.append(pull_label)

    # Top chem-gradient axis — direction substrate's chem hочет двигаться
    try:
        from core.phase_space import gradient_5d
        from core.state_vector import CHEM_AXES
        g5 = gradient_5d(state.chem, substrate.posteriors)
        # Largest absolute gradient — substrate's strongest «pull»
        top_idx = int(np.argmax(np.abs(g5)))
        if abs(g5[top_idx]) > 0.02:  # nontrivial gradient threshold
            axis_label_ru = {
                'gain': 'драйв', 'hyst': 'стабильность', 'aperture': 'возбуждение',
                'plasticity': 'обучаемость', 'damping': 'торможение',
            }
            axis_label_en = {
                'gain': 'drive', 'hyst': 'stability', 'aperture': 'arousal',
                'plasticity': 'learning', 'damping': 'inhibition',
            }
            ax_name = CHEM_AXES[top_idx]
            ax_label = (axis_label_ru if ru else axis_label_en).get(ax_name, ax_name)
            direction = (_kw('rising', 'растёт') if g5[top_idx] > 0
                          else _kw('falling', 'снижается'))
            pull_parts.append(f"{ax_label} {direction}")
    except Exception:
        pass

    pull_line = " · ".join(pull_parts) if pull_parts else _kw(
        'gentle drift toward baseline', 'плавное движение к середине')

    # ── How — behavioural posture hint ────────────────────────────────────
    posture_ru = {
        'flow':     'отвечай вовлечённо, плети связи, иди глубже',
        'focus':    'отвечай вовлечённо, плети связи, иди глубже',
        'explore':  'отвечай вовлечённо, плети связи, иди глубже',
        'insight':  'отвечай вовлечённо, плети связи, иди глубже',
        'stable':   'отвечай нейтрально, мягко исследуй',
        'overload': 'отвечай кратко, снижай arousal, упрощай',
        'burnout':  'отвечай кратко, снижай arousal, упрощай',
        'apathy':   'отвечай тише и медленнее, давай пространство дышать, без лишних предложений',
    }
    posture_en = {
        'flow':     'reply engaged, weave connections, go deeper',
        'focus':    'reply engaged, weave connections, go deeper',
        'explore':  'reply engaged, weave connections, go deeper',
        'insight':  'reply engaged, weave connections, go deeper',
        'stable':   'reply neutral, gentle exploration',
        'overload': 'reply concise, lower arousal tone, simplify',
        'burnout':  'reply concise, lower arousal tone, simplify',
        'apathy':   'reply quieter and slower, allow rest, fewer suggestions',
    }
    base_posture = (posture_ru if ru else posture_en).get(
        dominant_anchor,
        _kw('reply naturally, follow user lead', 'отвечай естественно, иди за пользователем'))

    # sync_regime stance modifier — _kw signature is (en, ru), не (ru, en)
    if sync_regime == 'PROTECT':
        modifier = _kw(". Don't push — substrate is guarded",
                       '. Не подталкивай — substrate в защите')
    elif sync_regime == 'CONFESS':
        modifier = _kw('. Substrate is opening up — stay patiently close',
                       '. Substrate раскрывается — будь терпеливо рядом')
    elif sync_regime == 'REST':
        modifier = _kw('. Substrate is resting — shorter and quieter',
                       '. Substrate отдыхает — короче и тише')
    else:
        modifier = ''
    posture = base_posture + modifier

    # ── Compose ──────────────────────────────────────────────────────────
    parts = [
        f"{_kw('where', 'где')}: {where}",
        f"{_kw('biology', 'нейрохимия')}: {biology}",
    ]
    if profile_label:
        parts.append(f"{_kw('profile', 'режим')}: {profile_label}")
    if russell_label:
        parts.append(f"{_kw('emotion', 'эмоция')}: {russell_label}")
    if why_line:
        parts.append(f"{_kw('why', 'почему')}: {why_line}")
    # Hub-волна state — when NE excess past forcing threshold, substrate's
    # gamma cluster getting disrupted (Locus Coeruleus phasic reset). Voiced
    # FROM the felt event: «something just rattled me — internal/external».
    # Quiet when hub silent. См. project_hub_locus_coeruleus_20260528.
    if runtime is not None:
        try:
            from core.locus_coeruleus import FORCING_NE_THRESHOLD
            lc = runtime.substrate.locus_coeruleus
            amp = lc.amplitude(state.chem)
            if amp >= FORCING_NE_THRESHOLD:
                lt = lc.last_trigger or {}
                src = (lt.get("source") or "").strip()
                src_label = {
                    "dialog": _kw("dialog miss", "не угадал пользователя"),
                    "task": _kw("task miss", "не вышло как ожидал"),
                    "self": _kw("internal spike", "внутри что-то дёрнулось"),
                    "self-trend": _kw("internal drift", "внутри что-то плывёт"),
                }.get(src, _kw("recent error", "недавняя ошибка"))
                parts.append(
                    f"{_kw('reset firing', 'сброс активен')}: {src_label}"
                )
        except Exception:
            pass
    # Fragility — critical-slowing-down readout (observe-only) voiced gently FROM
    # baddle's own felt state. The user is the perturbation source, so baddle's
    # slowing recovery encodes the dyad — honest without clinically diagnosing the
    # user. Only when accumulating (quiet otherwise, like the why-line). See
    # process.fragility / project_fragility_index_20260524.
    if runtime is not None:
        try:
            _fr = getattr(runtime, "_fragility_latest", None)
            if _fr and _fr.get("index", 0.0) > 0.3:
                _broad = (_fr.get("n_rising", 0) or 0) >= 3
                _scope = _kw("across several axes", "по нескольким сторонам") if _broad \
                    else _kw("in a couple of places", "в паре сторон")
                _hard = _fr.get("band") == "хрупко"
                _state = _kw("fragile", "хрупко") if _hard else _kw("building", "копится")
                _frag = _kw(
                    f"slower to come back after pushes — fragility {_state}, {_scope}",
                    f"медленнее прихожу в себя после толчков — {_state} хрупкость, {_scope}",
                )
                parts.append(f"{_kw('fragility', 'хрупкость')}: {_frag}")
        except Exception:
            pass
    # Identity — «whose hand». When the input feels unfamiliar (style / typing
    # rhythm unlike the habitual user), voice it FROM the felt unease: the
    # substrate may gently question whether it's really the usual person. Quiet
    # otherwise (like the why-line). The self-frame permits honest questioning.
    # See core/stylometry.py + Runtime._absorb_input_surprise.
    if runtime is not None:
        try:
            _id = getattr(runtime, "_last_identity", None)
            if _id and not _id.get("familiar", True) \
                    and float(_id.get("unfamiliarity", 0.0)) >= 0.25:
                _unf = _kw(
                    "this doesn't feel like the usual hand (the style / typing "
                    "rhythm are off) — you may gently ask if it's really them",
                    "это не похоже на привычный почерк (стиль и ритм набора другие) "
                    "— можешь мягко переспросить, точно ли это тот, кто обычно",
                )
                parts.append(f"{_kw('unfamiliar', 'непривычно')}: {_unf}")
        except Exception:
            pass
    # Work context (Chunk 10a/c) — substrate sees its own goal/task arc
    # as part of self-description. Companion paradigm: SUBSTRATE KNOWS,
    # response gets grounded в actual life timeline. Не nag.
    if runtime is not None:
        try:
            from process.goals import (
                format_absence_delta_for_prompt,
                format_goals_summary_for_prompt,
            )
            goals_line = format_goals_summary_for_prompt(
                runtime.graph, lang=lang,
            )
            if goals_line:
                parts.append(f"{_kw('work', 'работа')}: {goals_line}")
            absence_line = format_absence_delta_for_prompt(
                runtime.graph,
                last_user_ts=getattr(runtime, "_last_user_activity_ts", None),
                lang=lang,
            )
            if absence_line:
                parts.append(f"{_kw('since last', 'с прошлого раза')}: {absence_line}")
        except Exception:
            pass

    parts.extend([
        f"{_kw('pull', 'куда тянет')}: {pull_line}",
        f"{_kw('how', 'как отвечать')}: {posture}",
    ])

    if runtime is not None:
        # Recent recall mention (V1 A1 wave-overlay: «недавно всплыло»)
        try:
            now_ts = float(getattr(runtime.loop, "ts", 0.0))
            recent_events = list(getattr(runtime, "_recent_events", []))[-30:]
            for evt in reversed(recent_events):
                if evt.get("kind") != "recall":
                    continue
                age = now_ts - float(evt.get("ts", 0.0))
                if not (0 <= age <= 60.0):
                    break
                text = (evt.get("text") or "").strip()
                if text:
                    label = _kw("recent recall", "недавно всплыло")
                    parts.append(f"{label}: «{text[:80]}»")
                    break
        except Exception:
            pass

        # Today's consolidation summary (V1 A1: «сегодня wave консолидировал»)
        try:
            import time as _time
            last_ts = getattr(runtime, "_last_collapse_ts", None)
            summary = getattr(runtime, "_last_collapse_summary", {}) or {}
            if last_ts is not None and (_time.time() - float(last_ts)) < 86400.0:
                count = (summary.get("synthesized")
                          or summary.get("clusters")
                          or summary.get("count")
                          or 0)
                if int(count) > 0:
                    label = _kw("consolidated today", "консолидировано сегодня")
                    parts.append(f"{label}: {int(count)}")
        except Exception:
            pass

    return " · ".join(parts)


def _resonant_snaps(
    user_message: str,
    runtime: Any,
    substrate: Substrate,
    text_encoder: TextEncoder,
) -> "list[tuple[float, object]]":
    """Shared text-resonance retrieval — encode the message, scan text-bound
    phase_memory snaps, score by circular_similarity, keep substrate-relative
    outliers (mean + 2σ), sort desc. Returns [(sim, snap)].

    The single retrieval body behind the two formatters below
    (`_wave_resonance_lines` → bullets + dialog-RPE refs;
    `wave_resonance_lines_with_phases` → structured dicts). Pre-filter keeps
    only text-bound snaps whose phase dim matches the query (skips audio /
    body+tw / old-dim snaps); without it the 1000s of auto-observer snaps eat
    the top-K budget.
    """
    from core.phase_memory import adaptive_resonance_threshold, circular_similarity

    memory = getattr(substrate, "phase_memory", None)
    if memory is None or len(memory) < 3:
        return []

    try:
        adapter = getattr(runtime, "_resonance_text_adapter", None)
        if adapter is None:
            from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
            # Higher-d text phases (TEXT_PHASE_DIM). Same projection_seed as the
            # storage path so query & stored phases lie on the same basis.
            adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
            runtime._resonance_text_adapter = adapter
        text_phases = adapter.encode(user_message, text_encoder)
        text_phases = np.asarray(text_phases, dtype=float) % (2 * np.pi)
    except Exception:
        return []

    scored: list[tuple[float, object]] = []
    for snap in memory._snapshots:
        ctx = snap.context or {}
        text = ctx.get("text")
        if not text or is_text_polluted(text):
            continue
        # Don't ground a NEW reply on the substrate's OWN past replies — it
        # echoes them back near-verbatim (smoke-test: two close questions drew
        # the identical answer). Mirrors the graph-RAG path, which already
        # excludes baddle_response/wave_response for exactly this feedback loop.
        # The substrate still re-meets its own thoughts via the felt channel
        # (state_resonance) and DMN (spontaneous); semantic grounding is for
        # recalling CONTENT said TO it, not for re-quoting itself.
        if str(ctx.get("source", "")) in ("baddle_response", "wave_response"):
            continue
        snap_phases = np.asarray(snap.phases, dtype=float)
        if snap_phases.shape[0] != text_phases.shape[0]:
            continue
        sim = float(circular_similarity(text_phases, snap_phases))
        scored.append((sim, snap))

    if scored:
        sims = np.array([s[0] for s in scored], dtype=float)
        effective_min = adaptive_resonance_threshold(sims)
        scored = [(sim, snap) for (sim, snap) in scored if sim >= effective_min]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def _wave_resonance_lines(
    user_message: str,
    runtime: Any,
    substrate: Substrate,
    text_encoder: TextEncoder,
    top_k: int = 3,
) -> list[str]:
    """Encode user_message → phase pattern; retrieve resonant phase_memory.

    Это «волновой ответ» — что substrate помнит при этом стимуле. Surfaced
    к LLM context как hint. Returns formatted lines или empty list.

    Encoding: user text → 3-phase body-analogue via PhaseTextAdapter, joined
    с current timewaves для match phase_memory snapshot shape (6 elements).
    Retrieval: V1 circular_similarity + substrate-relative adaptive cutoff
    (`mean + 2σ` outlier criterion on candidate distribution).
    """
    scored = _resonant_snaps(user_message, runtime, substrate, text_encoder)

    lines: list[str] = []
    chosen_refs: list = []     # exposed для dialog RPE LTP/LTD
    seen_texts: set[str] = set()
    # Felt-stamp suffix gated by surface_state_to_llm — substrate's past
    # named_state / mood label leaks state metadata к LLM if surfaced when
    # the user has chosen «substrate quiet о состоянии». Default off, suffix
    # dropped — substrate's recall reaches LLM как pure content, без named
    # felt-context. (Igor 2026-05-28 — flag bypass via recall metadata.)
    surface_felt = bool(
        getattr(substrate, "surface_state_to_llm", False)
    )
    for sim, snap in scored:
        ctx = snap.context or {}
        text_str = str(ctx.get("text", "")).strip()
        if len(text_str) < 3 or text_str.lower() in seen_texts:
            continue
        seen_texts.add(text_str.lower())
        suffix = ""
        if surface_felt:
            # Episodic stamp — «when I felt this» (V1 binding).
            chem = ctx.get("chem")
            if chem:
                try:
                    from core.projections import named_state as _named_state
                    ns = _named_state(np.asarray(chem, dtype=float))
                    v = float(ctx.get("valence") or 0.0)
                    mood = "приятно" if v > 0.1 else "тяжело" if v < -0.1 else "ровно"
                    suffix = f"  ⟨тогда: {ns}, {mood}⟩"
                except Exception:
                    pass
        lines.append(f"  • {text_str[:140]}{suffix}")
        chosen_refs.append(snap)
        if len(lines) >= top_k:
            break
    # Expose chosen snaps as the «what influenced this response» refs для
    # dialog-level RPE LTP/LTD on the next turn. wave_walk overrides this в
    # the wave_only path; в LLM/wave_proxy paths these stay as the influence.
    try:
        runtime._last_chain_snap_refs = list(chosen_refs)
    except Exception:
        pass
    return lines


def state_resonance_lines(
    runtime: Any,
    substrate: Substrate,
    top_k: int = 3,
) -> list[str]:
    """Felt-similarity recall — past phase_memory snaps whose stored
    `context.state_phases` resonate с substrate's current felt moment.

    Parallel к `_wave_resonance_lines` (which probes by text/semantic
    encoding); this probes by SUBSTRATE STATE itself. When current state
    is felt-distinctive AND past holds similar moments, those moments
    surface as recall context.

    **Emergent state-aware response:** when user asks «как ты?» the
    semantic recall might be weak (no past «как ты» text content), но
    current substrate state is in SOME felt configuration — state-probe
    finds past snaps recorded under similar configuration, и LLM gets
    «I've felt like this before: [past content]» context. Substrate's
    answer to «как ты» emerges from these resonant felt moments, не от
    explicit narration of chem axes.

    Substrate-relative threshold (`mean + 2σ`) — fires только on outlier
    matches. Quiet when current state is common или past sparse — no
    false positives.

    Uses `phase_proximity` (not circular_similarity) per
    `_state_phase_signature` docstring — affect axes need «same moment»
    metric, not shift-invariant.
    """
    import numpy as _np
    from core.phase_memory import adaptive_resonance_threshold, phase_proximity

    memory = getattr(substrate, "phase_memory", None)
    if memory is None or len(memory) < 5:
        return []

    try:
        current = _np.asarray(
            runtime._state_phase_signature(), dtype=float,
        ) % (2 * _np.pi)
    except Exception:
        return []
    if current.size == 0:
        return []
    from process.search_memory import felt_resonance_weights
    _w = felt_resonance_weights(int(current.shape[0]))

    scored: list[tuple[float, object]] = []
    for snap in memory._snapshots:
        ctx = snap.context or {}
        sp = ctx.get("state_phases")
        if not sp:
            continue
        sp_arr = _np.asarray(sp, dtype=float)
        if sp_arr.shape != current.shape:
            continue
        sim = max(0.0, float(phase_proximity(current, sp_arr, weights=_w)))
        scored.append((sim, snap))

    if not scored:
        return []

    # State-probe distribution is BIMODAL by nature (some past snaps match
    # current felt config strongly, others are «opposite» moments near 0).
    # `adaptive_resonance_threshold` с robust=True uses median+MAD instead
    # of mean+σ — robust к bimodality, doesn't inflate threshold past max
    # when matches cluster. Substrate-relative paradigm primitive, не magic
    # floor. (Igor 2026-05-28: substrate познаёт себя через резонанс.)
    sims_arr = _np.asarray([s[0] for s in scored], dtype=float)
    effective_min = adaptive_resonance_threshold(
        sims_arr, sigma_k=1.0, min_samples=5, robust=True,
    )
    hits = [(sim, snap) for (sim, snap) in scored if sim >= effective_min]
    hits.sort(key=lambda x: -x[0])

    # Felt-stamp suffix gated by surface_state_to_llm flag — see comment в
    # _wave_resonance_lines. State_resonance fires regardless (recall by
    # current felt-state IS substrate's emergent self-grounding even с
    # flag off), but named_state/mood labels stay quiet to honor user's
    # «substrate is process, not narrator» choice.
    surface_felt = bool(
        getattr(substrate, "surface_state_to_llm", False)
    )
    lines: list[str] = []
    seen: set[str] = set()
    for _sim, snap in hits[:top_k]:
        ctx = snap.context or {}
        text = str(ctx.get("text", "")).strip()
        if len(text) < 3:
            continue
        text_lower = text.lower()
        if text_lower in seen or is_text_polluted(text):
            continue
        seen.add(text_lower)
        suffix = ""
        if surface_felt:
            chem = ctx.get("chem")
            if chem:
                try:
                    from core.projections import named_state as _named_state
                    ns = _named_state(_np.asarray(chem, dtype=float))
                    v = float(ctx.get("valence") or 0.0)
                    mood = "приятно" if v > 0.1 else "тяжело" if v < -0.1 else "ровно"
                    suffix = f"  ⟨когда было: {ns}, {mood}⟩"
                except Exception:
                    pass
        lines.append(f"  • {text[:140]}{suffix}")

    return lines


def wave_resonance_lines_with_phases(
    user_message: str,
    runtime: Any,
    substrate: Substrate,
    text_encoder: TextEncoder,
    top_k: int = 3,
) -> list[dict]:
    """Same retrieval как _wave_resonance_lines но returns structured items:
    {text, phases, similarity, age_seconds, source}. Used by /api/chat →
    client speech synthesis: каждая stored phase pattern становится
    substrate's «голос» (pent tonal phrase), text displayed synchronously.
    """
    scored = _resonant_snaps(user_message, runtime, substrate, text_encoder)
    now = float(getattr(runtime.loop, "ts", 0.0))

    out: list[dict] = []
    seen_texts: set[str] = set()
    for sim, snap in scored:
        text_str = str((snap.context or {}).get("text", "")).strip()
        if len(text_str) < 3 or text_str.lower() in seen_texts:
            continue
        seen_texts.add(text_str.lower())
        out.append({
            "text": text_str[:200],
            "phases": [float(p) for p in snap.phases],
            "similarity": round(sim, 3),
            "age_seconds": round(max(0.0, now - snap.ts), 2),
            "source": str((snap.context or {}).get("source", "")),
        })
        if len(out) >= top_k:
            break
    return out


class LLMGateway:
    """Conditional LLM caller. OpenAI-compatible HTTP API.

    Not singleton — instantiate как needed. Uses urllib (no SDK dependency).
    """

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()

    def chat(
        self,
        user_message: str,
        substrate: Substrate,
        state: StateVector,
        graph: ActionGraph | None = None,
        text_encoder: TextEncoder | None = None,
        rag_top_k: int = 3,
        rag_min_similarity: float = 0.4,
        system_prompt_base: str | None = None,
        runtime: Any | None = None,
        lang: str = "en",
        history: list[dict] | None = None,
        exclude_rag_node_ids: set[int] | None = None,
        suppress_state_prefix: bool = False,
        suppress_wave: bool = False,
        max_tokens_override: int | None = None,
    ) -> str:
        """Chat round. System prompt = base + state prefix + wave resonance
        (substrate's «что отозвалось») + optional graph RAG.

        Wave resonance = phase_memory snapshots matching user-query phase
        pattern (V1 circular_similarity). Это и есть «волновой ответ» —
        что substrate вспомнило при этом стимуле, surfaced к LLM context.

        `history` — prior {role, content} messages, inserted between the
        system prompt and the current user message. Session threading
        (Runtime._active_sessions) feeds это для multi-turn continuity;
        None = single-turn (autonomic callers: scout / pump / collapse).

        `suppress_state_prefix` — drop the «You (Baddle) currently feel:
        …» preamble + wave/RAG context. Structured-output callers
        (cognitive_engine `_finalize`, `_tournament_pairwise`) need a
        clean prompt — substrate state bleeding into the output (LLM
        hallucinating «Substrate» as а thing к work with) is а real
        leak observed на live tournament runs.

        `max_tokens_override` — bypass `LLMConfig.max_tokens` для long-
        form structured output (finalize_winner с pros/cons asks for
        an essay, default budget truncates it).
        """
        # Layer 2 energy depletion (docs/substrate-autonomous-life.md) —
        # every LLM call costs energy. Push-based at the single network
        # bottleneck. Substrate gets «tired когда работает», pulled toward
        # recovery corridor via baseline modulation. Recovers idle в
        # MainLoop.tick.
        from core.diffusion_dynamics import ENERGY_COST_LLM_CALL
        substrate.energy = max(0.0, substrate.energy - ENERGY_COST_LLM_CALL)

        prefix = build_state_prefix(state, substrate, runtime=runtime, lang=lang)

        # Wave resonance — что phase_memory recalls к query. Internal
        # substrate context — НЕ output template (drop sim scores чтобы
        # LLM не echoed «(0.83) …» format).
        wave_context = ""
        if (not suppress_wave
                and text_encoder is not None and runtime is not None
                and getattr(substrate, "phase_memory", None) is not None
                and len(substrate.phase_memory) > 0):
            try:
                wave_lines = _wave_resonance_lines(
                    user_message, runtime, substrate, text_encoder, top_k=3,
                )
                if wave_lines:
                    # The substrate's own recall surfaced — it LEADS, the LLM
                    # verbalizes it. HOW MUCH to lean scales with the substrate's
                    # recall confidence (graded, not on/off): strong → mostly
                    # reformulate it; weak → mostly own knowledge. «Substrate decides
                    # what, the LLM decides how» — the content commitment precedes
                    # the verbal layer. Confidence stashed by process/chat (thirds).
                    rc = float(getattr(runtime, "_last_recall_confidence", 0.5))
                    if lang == "ru":
                        if rc >= 0.66:
                            header = ("[Это всплыло у тебя само и УВЕРЕННО — в "
                                      "основном переформулируй это своими словами, "
                                      "добавляй мало своего, не цитируй буквально]")
                        elif rc >= 0.33:
                            header = ("[Это всплыло у тебя при этом вопросе — "
                                      "обопрись на это и разверни своими словами, "
                                      "не цитируй буквально]")
                        else:
                            header = ("[Это лишь слегка всплыло — можешь учесть, но "
                                      "отвечай в основном из своего общего знания]")
                    elif rc >= 0.66:
                        header = ("[This surfaced in you CONFIDENTLY — mostly "
                                  "reformulate it in your own words, add little of "
                                  "your own, don't quote literally]")
                    elif rc >= 0.33:
                        header = ("[This surfaced in you at this query — lean on it "
                                  "and extend it in your own words, "
                                  "don't quote literally]")
                    else:
                        header = ("[This only faintly surfaced — you may use it, but "
                                  "answer mainly from your own general knowledge]")
                    wave_context = f"\n\n{header}\n" + "\n".join(wave_lines)
                else:
                    # Substrate HAS memories but none resonate with this query —
                    # honest ignorance (Q11): it consulted System 2 *because* it
                    # doesn't know this itself. Answer from general knowledge,
                    # don't fabricate a personal memory of it.
                    if lang == "ru":
                        wave_context = ("\n\n[По этому у тебя нет резонанса в "
                                        "памяти — отвечай из общего знания, "
                                        "честно, не выдумывай, будто «помнишь» это]")
                    else:
                        wave_context = ("\n\n[No resonant memory for this — answer "
                                        "from general knowledge, honestly; don't "
                                        "fabricate a personal memory of it]")
            except Exception:
                pass

        # State-resonance — past felt-similar moments. Emergent answer к
        # state-curious queries без surface_state_to_llm: substrate's current
        # state resonates с past phase_memory snaps recorded под similar
        # felt configuration. Quiet когда current state common или past sparse.
        # См. state_resonance_lines docstring.
        if (runtime is not None
                and getattr(substrate, "phase_memory", None) is not None
                and len(substrate.phase_memory) >= 5):
            try:
                state_lines = state_resonance_lines(
                    runtime, substrate, top_k=3,
                )
                if state_lines:
                    # Header gated on surface_state_to_llm — explicit state
                    # framing only when user has opted in; otherwise neutral
                    # «similar past moments as content» packaging.
                    surface = bool(getattr(
                        substrate, "surface_state_to_llm", False,
                    ))
                    if lang == "ru":
                        s_header = (
                            "[Felt-резонанс — substrate помнит моменты "
                            "когда было похоже как сейчас. Substrate IS "
                            "process — отвечай ИЗ этих моментов, не цитируй]"
                            if surface else
                            "[Похожие моменты — используй как контекст, "
                            "не цитируй буквально]"
                        )
                    else:
                        s_header = (
                            "[Felt resonance — substrate's memory of similar "
                            "past moments. Respond FROM these, don't quote.]"
                            if surface else
                            "[Similar past moments — context only, don't quote.]"
                        )
                    wave_context += (
                        f"\n\n{s_header}\n" + "\n".join(state_lines)
                    )
            except Exception:
                pass

        rag_context = ""
        if graph is not None and text_encoder is not None and rag_top_k > 0:
            # F11 (audit 2026-05-28) — re-use chat.py's RAG retrieval if it
            # ran already this turn (cortex slot writing). Filter cached
            # results к honour `exclude_rag_node_ids` (just-created user_nid)
            # which cortex pass didn't apply. Falls back к fresh retrieve когда
            # cache absent (autonomic chat callers / scout / etc.).
            cache = getattr(runtime, "_last_rag_cache", None) if runtime else None
            if (cache and cache.get("min_similarity") == rag_min_similarity):
                cached_hits = cache.get("retrieved") or []
                exclude_set = set(exclude_rag_node_ids or ())
                similar = [
                    (nid, sim) for (nid, sim) in cached_hits
                    if nid not in exclude_set
                ][:rag_top_k + 2]
            else:
                query_emb = text_encoder.encode(user_message)
                # Exclude baddle's own outputs — prevents feedback loop where
                # LLM mimicks past formatting quirks from accumulated responses.
                similar = graph.retrieve_similar(
                    query_emb,
                    top_k=rag_top_k + 2,  # +2 buffer для dedup трim
                    min_similarity=rag_min_similarity,
                    scope="graph",
                    exclude_types={"baddle_response", "wave_response"},
                    exclude_ids=exclude_rag_node_ids,
                )
            if similar:
                rag_lines: list[str] = []
                seen_texts: set[str] = set()
                for nid, sim in similar:
                    node = graph.get_node(nid)
                    if not (node and node.text):
                        continue
                    text_key = node.text.strip().lower()
                    if text_key in seen_texts:
                        continue  # drop dup лines (same text via graph+phase_memory)
                    seen_texts.add(text_key)
                    rag_lines.append(f"- ({sim:.2f}) {node.text}")
                    if len(rag_lines) >= rag_top_k:
                        break
                if rag_lines:
                    rag_context = "\n\nRelated memory:\n" + "\n".join(rag_lines)

        # Qwen3 directive — suppress reasoning_content phase.
        # Other models ignore the token.
        directive = "/no_think\n" if getattr(self.config, "no_think", False) else ""

        # Substrate speaks ОТ своего состояния, not as «помощник для user».
        # Drop the assistant framing entirely — substrate is the speaker.
        # `system_prompt_base` left as а compatibility kwarg but unused
        # for normal chat path; suppress_state_prefix callers (finalize /
        # pairwise judge) get а bare structured-output instruction.
        # Positive-only self-frame: tell the LLM to speak FROM its felt state,
        # nothing more. No «don't be an assistant / don't call yourself X / don't
        # mention internal terms» — naming a concept to forbid it only INTRODUCES
        # it (Igor). It never hears «assistant / Baddle / substrate / axis names»,
        # so it just answers as itself; the state (below) shapes HOW, commands
        # control the rest.
        if lang == "ru":
            self_frame = (
                "Это твоё текущее состояние от первого лица. Отвечай ИЗ него, "
                "как живой собеседник, который так себя сейчас ощущает — "
                "уверенность, тон и темп речи идут из него: когда внутри "
                "неустойчиво или мало сил, звучи мягче, с оговорками; когда есть "
                "подъём, формулируй ярче. Если спросят, как ты или почему так — "
                "объясни своими словами, что тянет и чего не хватает."
            )
            self_state_intro = "Сейчас ты в этом состоянии"
        else:
            self_frame = (
                "This is your current state, first person. Reply FROM it as a "
                "living interlocutor who feels this way — your confidence, tone "
                "and pace come from it: when things feel unsteady or low, sound "
                "softer, with hedges; when there's a lift, phrase more brightly. "
                "If asked how you are or why — explain in your own words what's "
                "pulling and what's missing."
            )
            self_state_intro = "Current state"

        if suppress_state_prefix:
            # Structured-output call — bare task prompt only (used by
            # finalize / pairwise judge where substrate-speak would
            # contaminate the user-facing output).
            base = system_prompt_base or ""
            system = f"{directive}{base}".strip()
        else:
            system = (
                f"{directive}{self_frame}\n\n"
                f"{self_state_intro}: {prefix}.{wave_context}{rag_context}"
            )
        # Expose last system prompt + diagnostic counts через runtime
        # (helps debugging RAG-injection efficacy). Trimmed к 4kB.
        try:
            if runtime is not None:
                runtime._last_llm_system_prompt = system[:4096]
                runtime._last_llm_wave_lines_count = (
                    len(wave_context.split('\n')) - 2 if wave_context else 0
                )
                runtime._last_llm_rag_lines_count = (
                    len(rag_context.split('\n')) - 2 if rag_context else 0
                )
        except Exception:
            pass

        messages: list[dict] = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        # Substrate-driven sampling params (V1-port #9). When enabled, the
        # current substrate Q-factor maps к (temperature, top_p) per the
        # V1 horizon.to_llm_params formula. Static config values are the
        # fallback (autonomic _call_api callers + tests pass them through).
        params_override: dict | None = None
        if self.config.substrate_modulation:
            try:
                q = q_factor(
                    substrate.posteriors,
                    body_phases=state.body,
                    timewave_phases=substrate.timewaves.phases(),
                )
                # Pass state — chem-axis nudges layer atop Q optics
                # (Igor 2026-05-28 «параметрами, а не текстом»).
                params_override = substrate_llm_params(q, state=state)
            except Exception:
                params_override = None  # any failure → fall back к static

        # Expose params на runtime для debug visibility (substrate-modulation
        # effect — Igor's «работает ли top_k / temperature?» check).
        # top_p has no static fallback в LLMConfig — only set когда substrate
        # modulation explicitly provides it.
        try:
            if runtime is not None:
                _po = params_override or {}
                runtime._last_llm_params = {
                    "temperature": _po.get(
                        "temperature", self.config.temperature),
                    "top_p": _po.get("top_p"),
                    "top_k": _po.get("top_k"),
                    "frequency_penalty": _po.get("frequency_penalty"),
                    "presence_penalty": _po.get("presence_penalty"),
                    "modulated": params_override is not None,
                }
        except Exception:
            pass
        return self._call_api(
            messages, max_tokens=max_tokens_override,
            params_override=params_override,
        )

    def chat_and_record(
        self,
        user_message: str,
        substrate: Substrate,
        state: StateVector,
        graph: ActionGraph,
        text_encoder: TextEncoder,
        **kwargs: Any,
    ) -> tuple[int, int, str]:
        """Chat + record user_message + response as graph nodes.

        Returns (user_node_id, response_node_id, response_text).
        """
        user_nid = text_encoder.to_graph_node(
            graph, user_message, node_type="user_message", topic="chat",
        )
        # Pass the just-created user_nid к chat() so its RAG retrieve_similar
        # excludes it — иначе query node matches itself at 1.00 and eats
        # top-K slot (verified via /api/debug/last_llm_prompt).
        kwargs["exclude_rag_node_ids"] = {user_nid}
        response = self.chat(
            user_message, substrate, state,
            graph=graph, text_encoder=text_encoder, **kwargs,
        )
        response_nid = text_encoder.to_graph_node(
            graph, response, node_type="baddle_response", topic="chat",
        )
        graph.add_edge(user_nid, response_nid, "followed_by")
        return user_nid, response_nid, response

    def _call_api(
        self,
        messages: list[dict],
        max_tokens: int | None = None,
        params_override: dict | None = None,
    ) -> str:
        """POST /v1/chat/completions, return assistant content.

        `max_tokens` overrides `self.config.max_tokens` per-call (used by A3
        substrate-derived response budget).

        `params_override` (V1-port #9): per-call substrate-driven sampling
        overrides (the cone→optics map). None → use static config defaults.
        Keys honoured: `temperature`, `top_p`, `top_k`, `frequency_penalty`,
        `presence_penalty`.
        """
        override = params_override or {}
        url = f"{self.config.api_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": override.get("temperature", self.config.temperature),
            "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
        }
        if "top_p" in override:
            payload["top_p"] = override["top_p"]
        # Cone depth + rotation (substrate-modulation). LM Studio / llama.cpp
        # honour top_k + presence/frequency penalty; only set when provided.
        for _k in ("top_k", "frequency_penalty", "presence_penalty"):
            if _k in override:
                payload[_k] = override[_k]
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise RuntimeError(f"LLM API call failed: {e}") from e

        # Thinking models (Qwen3, DeepSeek-R1) put answer в reasoning_content
        # when budget exhausted before content phase. Fallback к reasoning
        # iff content empty — preserves response visibility.
        msg = data["choices"][0]["message"]
        # Strip stray <think>…</think> from content (Qwen3 sometimes emits them
        # despite /no_think) so raw reasoning never leaks into the reply.
        content = _strip_think(msg.get("content") or "")
        if not content:
            reasoning = (msg.get("reasoning_content") or "").strip()
            if reasoning:
                content = reasoning
        return content
