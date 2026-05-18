"""LLM gateway — conditional caller для substrate-aware response generation.

Wraps OpenAI-compatible HTTP API (LM Studio default; works с OpenAI, vLLM,
любым /v1/chat/completions-compatible endpoint).

Builds state-aware system prompt: substrate prefix + RAG context от action
graph similarity retrieval.

См. ../../docs/target-architecture.md § Layer 3d.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import numpy as np

from adapters.text import TextEncoder
from core.projections import (
    activity_zone,
    balance,
    named_state,
    q_factor,
    substrate_llm_params,
    target_response_length,
)
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph


@dataclass
class LLMConfig:
    api_url: str = "http://localhost:1234"
    api_key: str = ""
    model: str = ""
    temperature: float = 0.7
    # Thinking models (Qwen3, DeepSeek-R1) burn tokens на reasoning_content
    # before producing final content. 2000 budget гарантирует room для
    # both. Non-thinking models не overrun (typical reply 200-800 tokens).
    max_tokens: int = 2000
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
    """Build substrate context string для system prompt.

    Narrative form — qualitative labels LLM can grok без mental decoding
    of «healthy corridor 0.5-1.5» style numerics. Per Igor's audit:
    «LLM плохо понимает healthy 0.5 — не влияет на ответ».

    Layers: mood (named_state) · self-state (balance band) · energy
    (activity zone) · what stands out (top posteriors как narrative) ·
    time-of-day (morning/day/evening/night вместо «~8h»).

    `lang` switches keyword labels EN ⇄ RU. Numeric values kept в parens
    для precise debugging но не как primary signal.
    """
    ru = lang == "ru"

    def _kw(en: str, ru_text: str) -> str:
        return ru_text if ru else en

    parts: list[str] = []

    # Mood (named_state — already qualitative)
    parts.append(f"{_kw('mood', 'настроение')}: {named_state(state)}")

    # Balance — qualitative band, healthy corridor 0.5-1.5 (DA·NE·ACh / 5HT·GABA).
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
    parts.append(f"{_kw('self-state', 'самочувствие')}: {bal_label} ({bal:.2f})")

    # Energy zone — narrative, не raw label
    zone_raw = activity_zone(state)
    zone_label_ru = {
        'rest': 'отдых, тихое внутри',
        'light': 'мягкая включённость',
        'active': 'активность, в работе',
        'intense': 'высокая нагрузка, на пределе',
    }
    zone_label_en = {
        'rest': 'resting, quiet inside',
        'light': 'lightly engaged',
        'active': 'active, in flow',
        'intense': 'high load, near limit',
    }
    zone_label = (zone_label_ru if ru else zone_label_en).get(zone_raw, zone_raw)
    parts.append(f"{_kw('energy', 'энергия')}: {zone_label}")

    # Top posterior axes как narrative («drive повышен», «burnout около нуля»)
    deviations = sorted(
        ((name, abs(p.mean - 0.5), p.mean)
         for name, p in substrate.posteriors.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    posterior_descs: list[str] = []
    # Friendly chem axis names (paradigm-aligned semantic labels)
    axis_label_ru = {
        'gain': 'драйв', 'hyst': 'стабильность', 'aperture': 'возбуждение',
        'plasticity': 'обучаемость', 'damping': 'торможение',
        'valence': 'эмоциональный тон', 'agency': 'агентность', 'burnout': 'выгорание',
    }
    axis_label_en = {
        'gain': 'drive', 'hyst': 'stability', 'aperture': 'arousal',
        'plasticity': 'learning', 'damping': 'inhibition',
        'valence': 'mood tone', 'agency': 'agency', 'burnout': 'burnout',
    }
    ax_labels = axis_label_ru if ru else axis_label_en
    for name, dev, mean in deviations[:3]:
        if dev < 0.15:
            continue
        label = ax_labels.get(name, name)
        if mean > 0.7:
            tag = _kw('high', 'повышен')
        elif mean > 0.55:
            tag = _kw('above mid', 'выше середины')
        elif mean < 0.3:
            tag = _kw('low', 'понижен')
        elif mean < 0.45:
            tag = _kw('below mid', 'ниже середины')
        else:
            continue
        posterior_descs.append(f"{label} {tag}")
    if posterior_descs:
        parts.append(f"{_kw('stands out', 'выделяется')}: {', '.join(posterior_descs)}")

    # Time-of-day natural label
    import math
    circ_phase = float(substrate.timewaves.phases()[0])
    hour_approx = (circ_phase / (2 * math.pi)) * 24.0
    if 5 <= hour_approx < 11:
        tod_label = _kw('morning', 'утро')
    elif 11 <= hour_approx < 17:
        tod_label = _kw('daytime', 'день')
    elif 17 <= hour_approx < 22:
        tod_label = _kw('evening', 'вечер')
    else:
        tod_label = _kw('night', 'ночь')
    parts.append(f"{_kw('time of day', 'время')}: {tod_label}")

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


def _wave_resonance_lines(
    user_message: str,
    runtime: Any,
    substrate: Substrate,
    text_encoder: TextEncoder,
    top_k: int = 3,
    min_similarity: float = 0.25,
) -> list[str]:
    """Encode user_message → phase pattern; retrieve resonant phase_memory.

    Это «волновой ответ» — что substrate помнит при этом стимуле. Surfaced
    к LLM context как hint. Returns formatted lines или empty list.

    Encoding: user text → 3-phase body-analogue via PhaseTextAdapter, joined
    с current timewaves для match phase_memory snapshot shape (6 elements).
    Retrieval: V1 circular_similarity, min_age 5s (skip just-written).
    """
    from core.phase_memory import circular_similarity

    memory = getattr(substrate, "phase_memory", None)
    if memory is None or len(memory) < 3:
        return []

    try:
        adapter = getattr(runtime, "_resonance_text_adapter", None)
        if adapter is None:
            from adapters.phase_text import PhaseTextAdapter
            # 8-d encoding — wider semantic resolution. Same projection_seed
            # as storage path так чтобы query и stored phases lie на same basis.
            adapter = PhaseTextAdapter(n_phases=8, projection_seed=42)
            runtime._resonance_text_adapter = adapter
        text_phases = adapter.encode(user_message, text_encoder)
        text_phases = np.asarray(text_phases, dtype=float) % (2 * np.pi)
    except Exception:
        return []

    now = float(getattr(runtime.loop, "ts", 0.0))
    # No min_age — chat-time retrieval хочет «associative memory».
    # Retrieve big batch w/o threshold filter; sorting + min_similarity
    # gate applied after. Иначе snapshots без context.text edят top-K и
    # text-bound теряются.
    # Pre-filter text-bound snapshots; sim на first 3 dims (text only —
    # skip timewaves drift). Without pre-filter, auto-observer snapshots
    # (no text, 1000s of them) eat top-K budget and text-bound buried.
    # Without text-only dims, hourly circadian drift erodes matches.
    scored: list[tuple[float, object]] = []
    for snap in memory._snapshots:
        ctx = snap.context or {}
        text = ctx.get("text")
        if not text or _text_polluted(text):
            continue
        snap_phases = np.asarray(snap.phases, dtype=float)
        # Match shape — text-bound entries должны быть 8-d text-encoded
        # (post-restructure). Skip otherwise-shaped (voice 8-d audio,
        # legacy 6-d body+tw — last ones drop через memory clear).
        if snap_phases.shape[0] != 8:
            continue
        sim = float(circular_similarity(text_phases, snap_phases))
        if sim < min_similarity:
            continue
        scored.append((sim, snap))

    scored.sort(key=lambda x: x[0], reverse=True)

    lines: list[str] = []
    seen_texts: set[str] = set()
    for sim, snap in scored:
        text_str = str((snap.context or {}).get("text", "")).strip()
        if len(text_str) < 3 or text_str.lower() in seen_texts:
            continue
        seen_texts.add(text_str.lower())
        lines.append(f"  • {text_str[:140]}")
        if len(lines) >= top_k:
            break
    return lines


def _text_polluted(text: str) -> bool:
    """Reject similarity-prefix leaks. Mirrors Runtime._is_text_polluted."""
    if not text:
        return True
    import re as _re
    return bool(_re.match(r'^\s*\(\d+(\.\d+)?\)', text.strip()))


def wave_resonance_lines_with_phases(
    user_message: str,
    runtime: Any,
    substrate: Substrate,
    text_encoder: TextEncoder,
    top_k: int = 3,
    min_similarity: float = 0.25,
) -> list[dict]:
    """Same retrieval как _wave_resonance_lines но returns structured items:
    {text, phases, similarity, age_seconds, source}. Used by /api/chat →
    client speech synthesis: каждая stored phase pattern становится
    substrate's «голос» (pent tonal phrase), text displayed synchronously.
    """
    from core.phase_memory import circular_similarity

    memory = getattr(substrate, "phase_memory", None)
    if memory is None or len(memory) < 3:
        return []

    try:
        adapter = getattr(runtime, "_resonance_text_adapter", None)
        if adapter is None:
            from adapters.phase_text import PhaseTextAdapter
            # 8-d encoding — wider semantic resolution. Same projection_seed
            # as storage path так чтобы query и stored phases lie на same basis.
            adapter = PhaseTextAdapter(n_phases=8, projection_seed=42)
            runtime._resonance_text_adapter = adapter
        text_phases = adapter.encode(user_message, text_encoder)
        text_phases = np.asarray(text_phases, dtype=float) % (2 * np.pi)
    except Exception:
        return []

    now = float(getattr(runtime.loop, "ts", 0.0))
    scored: list[tuple[float, object]] = []
    for snap in memory._snapshots:
        ctx = snap.context or {}
        text = ctx.get("text")
        if not text or _text_polluted(text):
            continue
        snap_phases = np.asarray(snap.phases, dtype=float)
        # Match shape — text-bound entries должны быть 8-d text-encoded
        # (post-restructure). Skip otherwise-shaped (voice 8-d audio,
        # legacy 6-d body+tw — last ones drop через memory clear).
        if snap_phases.shape[0] != 8:
            continue
        sim = float(circular_similarity(text_phases, snap_phases))
        if sim < min_similarity:
            continue
        scored.append((sim, snap))

    scored.sort(key=lambda x: x[0], reverse=True)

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
        system_prompt_base: str = "You are Baddle, a resonance-aware companion.",
        runtime: Any | None = None,
        lang: str = "en",
        history: list[dict] | None = None,
        exclude_rag_node_ids: set[int] | None = None,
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
        """
        prefix = build_state_prefix(state, substrate, runtime=runtime, lang=lang)

        # Wave resonance — что phase_memory recalls к query. Internal
        # substrate context — НЕ output template (drop sim scores чтобы
        # LLM не echoed «(0.83) …» format).
        wave_context = ""
        if (text_encoder is not None and runtime is not None
                and getattr(substrate, "phase_memory", None) is not None
                and len(substrate.phase_memory) > 0):
            try:
                wave_lines = _wave_resonance_lines(
                    user_message, runtime, substrate, text_encoder,
                    top_k=3, min_similarity=0.4,
                )
                if wave_lines:
                    if lang == "ru":
                        header = ("[В резонансе всплыло — substrate помнит "
                                  "эти моменты при текущем стимуле. "
                                  "Используй как контекст, не цитируй буквально]")
                    else:
                        header = ("[Wave resonance — substrate remembers these "
                                  "при this query. Use as context, "
                                  "don't quote literally]")
                    wave_context = f"\n\n{header}\n" + "\n".join(wave_lines)
            except Exception:
                pass

        rag_context = ""
        if graph is not None and text_encoder is not None and rag_top_k > 0:
            query_emb = text_encoder.encode(user_message)
            # Exclude baddle's own outputs — prevents feedback loop where
            # LLM mimicks past formatting quirks from accumulated responses.
            similar = graph.retrieve_similar(
                query_emb,
                top_k=rag_top_k + 2,  # +2 buffer для dedup трim
                min_similarity=rag_min_similarity,
                scope="graph",
                exclude_types={"baddle_response", "wave_response", "signal"},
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

        # State context — first-person framing, иначе LLM atributes state к
        # user. «Ты ощущаешь / You feel» makes baddle's substrate state
        # explicit as ITS own.
        if lang == "ru":
            state_intro = "Ты (Baddle) сейчас ощущаешь себя так"
        else:
            state_intro = "You (Baddle) currently feel"

        system = (
            f"{directive}{system_prompt_base}\n\n"
            f"{state_intro}: {prefix}.{wave_context}{rag_context}"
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
                params_override = substrate_llm_params(q)
            except Exception:
                params_override = None  # any failure → fall back к static

        # Expose params на runtime для debug visibility (substrate-modulation
        # effect — Igor's «работает ли top_k / temperature?» check).
        # top_p has no static fallback в LLMConfig — only set когда substrate
        # modulation explicitly provides it.
        try:
            if runtime is not None:
                runtime._last_llm_params = {
                    "temperature": (params_override or {}).get(
                        "temperature", self.config.temperature),
                    "top_p": (params_override or {}).get("top_p"),
                    "modulated": params_override is not None,
                }
        except Exception:
            pass
        return self._call_api(
            messages, max_tokens=None, params_override=params_override,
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

        `params_override` (V1-port #9): per-call sampling-param overrides
        for substrate-driven temperature / top_p. None → use static
        config defaults. Keys honoured: `temperature`, `top_p`.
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
        content = (msg.get("content") or "").strip()
        if not content:
            reasoning = (msg.get("reasoning_content") or "").strip()
            if reasoning:
                content = reasoning
        return content
