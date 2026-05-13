# Breathing mode — SUPERSEDED

> 🗺 **STATUS:** V1-specific design spec (refs `src/process/cognitive_loop.py`,
> `UserState.frequency_regime`). V2 архитектура companion paradigm, no
> `cognitive_loop` (continuous SDE main loop вместо).
>
> Original 215-line spec preserved в git history до 2026-05-12. Concept
> остаётся valid (predict suggestion → breathing overlay → outcome scoring),
> но requires re-design под V2:
>
> - frequency_regime → `sync_regime` (FLOW/REST/PROTECT/CONFESS) per
>   `core/projections.sync_regime`
> - cognitive_loop check → wave_event trigger или Generator intervention
> - suggestion mode → Runtime.chat path с substrate-conditional text
> - action_kind taxonomy → graph node + outcome edge (already в V2)
>
> Re-design candidate post V1+V2 merger work. См.
> `project_v1_v2_merger_direction.md`.

---

## Conceptual nugget (preserved)

Дыхание = **ручка настройки несущей частоты организма** via VNS:
- Coherent breathing (5→5) → парасимпатика, длинная волна, ассоциативное
- Box breathing (4-4-4-4) → симпатическая мобилизация, короткая волна
- 4-7-8 → emergency parasympathetic reset

Baddle could propose breathing когда detects mismatch между текущим
substrate state + upcoming task requirements. Action_memory cycle closes:
substrate учится когда suggestions реально снижают sync_error.

См. `docs/resonance-model.md` § «ВНС как переключатель несущей» +
`docs/hrv-design.md` § «ВНС».
