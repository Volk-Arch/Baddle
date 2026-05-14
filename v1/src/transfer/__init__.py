"""Transfer — resonance transfer protocol для onboarding нового юзера.

W16 sub-waves:
  - W16.2 ✅ analogies — sync deficit detector → probe в чате → blend chem
  - W16.5 ✅ refine — LLM reformulation на feedback=rejected с rephrase intent

Concept: «sync deficit → analogy injection». Каждое блокирование синхронизации
(empty content / axis amplitude / phase mismatch / valence drift / physical
strain / dislike) — повод для probe. Юзер отвечает текстом → resonance score
→ blend chem.

См. docs/synchronization.md (concept), docs/foundation.md § Origin question
(motivation), planning/roadmap.md § W16.
"""

from .analogies import (
    pick_analogy,
    apply_response,
    apply_response_async,
    questions_for_deficit,
    QUESTIONS,
    Question,
)
from .refine import (
    pull_resonance_examples,
    refine_via_llm,
    log_refinement,
)

__all__ = [
    "pick_analogy",
    "apply_response",
    "apply_response_async",
    "questions_for_deficit",
    "QUESTIONS",
    "Question",
    "pull_resonance_examples",
    "refine_via_llm",
    "log_refinement",
]
