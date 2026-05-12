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

from adapters.text import TextEncoder
from core.projections import (
    activity_zone,
    balance,
    named_state,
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


def build_state_prefix(
    state: StateVector,
    substrate: Substrate,
    blend_top_n: int = 3,
    *,
    runtime: Any | None = None,
    lang: str = "en",
) -> str:
    """Build substrate context string для system prompt.

    Base lines: named_state, balance, capacity zone, top posteriors,
    time-of-day. With `runtime` — adds V1 wave-overlay extras (Group A1):
    recent recall mention (last 60s), today's consolidation summary (<24h).

    `lang` switches keyword labels EN ⇄ RU. Numeric values + axis names
    stay English (тестов backward-compat). Default `lang="en"` preserves
    existing test_build_state_prefix_*.
    """
    ru = lang == "ru"

    def _kw(en: str, ru_text: str) -> str:
        return ru_text if ru else en

    parts: list[str] = []

    parts.append(f"{_kw('current state', 'состояние')}: {named_state(state)}")
    parts.append(f"{_kw('balance', 'balance')}: {balance(state):.2f}"
                  f" (healthy 0.5-1.5)")
    parts.append(f"{_kw('capacity', 'capacity')}: {activity_zone(state)}")

    # Top posterior axes by mean deviation (numeric, для diagnostic context)
    deviations = sorted(
        ((name, abs(p.mean - 0.5), p.mean)
         for name, p in substrate.posteriors.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    top = deviations[:2]
    if top and top[0][1] > 0.05:
        ax_str = ", ".join(f"{name}={mean:.2f}" for name, _, mean in top)
        parts.append(f"posteriors: {ax_str}")

    # Time-of-day от circadian phase
    import math
    circ_phase = float(substrate.timewaves.phases()[0])
    hour_approx = (circ_phase / (2 * math.pi)) * 24.0
    parts.append(f"time-of-day ~{hour_approx:.0f}h")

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
    ) -> str:
        """Single-turn chat. Returns response text.

        System prompt = base + state prefix + optional RAG memory context.
        When `runtime` provided, prefix gains V1 wave-overlay extras (recent
        recall, today's consolidation) and `max_tokens` is overridden by
        substrate-derived `target_response_length` budget (A3 capacity guard).
        """
        prefix = build_state_prefix(state, substrate, runtime=runtime, lang=lang)

        rag_context = ""
        if graph is not None and text_encoder is not None and rag_top_k > 0:
            query_emb = text_encoder.encode(user_message)
            similar = graph.retrieve_similar(
                query_emb,
                top_k=rag_top_k,
                min_similarity=rag_min_similarity,
                scope="graph",
            )
            if similar:
                rag_lines = []
                for nid, sim in similar:
                    node = graph.get_node(nid)
                    if node and node.text:
                        rag_lines.append(f"- ({sim:.2f}) {node.text}")
                rag_context = "\n\nRelated memory:\n" + "\n".join(rag_lines)

        system = f"{system_prompt_base}\n\n[Substrate: {prefix}]{rag_context}"

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ]

        # No max_tokens override — thinking models (Qwen3, DeepSeek-R1)
        # need full budget for reasoning_content. A3 capacity guard moved
        # to post-truncation via target_response_length при необходимости.
        return self._call_api(messages, max_tokens=None)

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
    ) -> str:
        """POST /v1/chat/completions, return assistant content.

        `max_tokens` overrides `self.config.max_tokens` per-call (used by A3
        substrate-derived response budget).
        """
        url = f"{self.config.api_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
        }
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
