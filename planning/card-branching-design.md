# Card branching — SUPERSEDED

> 🗺 **STATUS:** V1 UI design (built atop V1 card flow + `cognitive_loop`).
> V2 has different UI paradigm — single Assistant pane с substrate avatar,
> chat input, thinking-stream. No card-as-branch-point flow.
>
> Original 335-line spec preserved в git history. Conceptual nugget below
> if revisited under V2.

---

## Conceptual nugget (preserved)

Card-as-branch-point unifies «создание мысли» + «выбор темы» + «ветвление
графа» в один gesture: каждая card — potential branch point, reply inline
→ new graph node с edge к card-node.

**Action Memory observable:** explicit «engage card» vs «ignore card» =
high-frequency signal — substrate учится not only тон response но и
**о чём** предлагать думать. Maps к Layer 4 outcome-driven Hebbian +
phase signature universal (graph nodes already tagged с
`phases_at_creation` 2026-05-13 commit `d335113`).

Re-design candidate post V1+V2 merger. См.
`project_v1_v2_merger_direction.md`.
