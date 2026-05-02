"""LLM client wrapper + prompt templates (W18 closure 2026-05-02).

Внешняя граница к LLM backend (OpenAI-compatible API). Содержимое:

- `api_backend.py` — Flask-aware client (chat completion / embedding /
  settings / models discovery). Used everywhere через `from ..llm.api_backend
  import api_chat_completion / api_get_embedding / get_settings / etc.`
- `prompts.py` — RU/EN prompt template registry. Used через
  `from ..llm.prompts import _p`.

Extracted из src/ корня в W18 ontology mirror closure — LLM как
external dependency layer (parallel `sensors/` для HRV).
"""
