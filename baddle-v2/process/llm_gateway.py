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
from core.projections import balance, named_state
from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph


@dataclass
class LLMConfig:
    api_url: str = "http://localhost:1234"
    api_key: str = ""
    model: str = ""
    temperature: float = 0.7
    max_tokens: int = 500
    timeout_seconds: float = 60.0


def build_state_prefix(
    state: StateVector,
    substrate: Substrate,
    blend_top_n: int = 3,
) -> str:
    """Build substrate context string для system prompt.

    Includes: named_state, balance, mode blend (top-N axes по deviation
    с directional fragments), time-of-day.
    """
    from process.mode_blender import blend, render_blend

    parts: list[str] = []

    parts.append(f"current state: {named_state(state)}")
    parts.append(f"balance: {balance(state):.2f} (healthy 0.5-1.5)")

    # Mode blend (replaces v1 14 discrete modes — continuous amplitude-weighted)
    components = blend(state, top_n=blend_top_n)
    if components:
        parts.append(f"flavor: {render_blend(components)}")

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
    ) -> str:
        """Single-turn chat. Returns response text.

        System prompt = base + state prefix + optional RAG memory context.
        """
        prefix = build_state_prefix(state, substrate)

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

        return self._call_api(messages)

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

    def _call_api(self, messages: list[dict]) -> str:
        """POST /v1/chat/completions, return assistant content."""
        url = f"{self.config.api_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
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

        return data["choices"][0]["message"]["content"]
