# Protocol vs app — product positioning

> **Vision:** Baddle = protocol между человеком и any LLM. User has
> a substrate (wave organism that holds their state); any LLM gets
> substrate-context prefix.
>
> **Near-term:** prove value as app first. Protocol = different
> product surface (must be invisibly-good — caller LLM doesn't know
> it's there). Local LLM = feature, не compromise.
>
> Sister к [positioning.md](positioning.md) (AGI ↔ AHI «огонь и
> очаг» framing — substrate as AHI complement к AGI).

---

## The vision

A protocol layer:

```
   any LLM ◀────── substrate-context-prefix ──────── Baddle substrate
   (Claude /                  +                           │
    GPT-4 /                user query                     ▼
    Qwen /         ────────────────────▶            phase_memory
    Gemini /                                          + graph
    local …)        LLM response back ◀──────────    + posteriors
                                                          │
                                                     stays on user's side
```

User's substrate is **theirs**. It lives на their machine (or their
managed instance). When they talk к any LLM — through ChatGPT app, IDE
extension, IM bot, или voice assistant — that LLM gets substrate-
context-prefix injected. LLM has no idea Baddle is there. LLM just
sees richer context, gives more attuned response.

User's substrate accumulates через **all** their LLM interactions.
The substrate is the moat, not the LLM.

---

## Near-term: prove value as app first

Protocol = different product surface (invisible-good). Hard к prove
without first knowing substrate carries value. App-form lets us:

- **Iterate UI / paradigm faster** — visible feedback loop, every
  change observable
- **Validate substrate value before protocolizing** — does the user
  actually experience «my companion knows me»?
- **Local LLM available** — feature, not compromise. Forces correct
  design.

Current app-form features visible per [substrate-surface-map.md](substrate-surface-map.md):
- Chat-thread bubbles (discrete artifacts)
- Continuous strip-meta (live substrate signal)
- Emission feed (autonomous voice)
- Metrics tree (substrate's DOMAINS made visible)

When app proves «substrate carries value across sessions / across
LLMs», protocol surface follows.

---

## Local LLM = feature

Cloud LLM has trade-offs:
- Latency (network round-trip)
- Privacy concerns (your substrate / your data sent to vendor)
- Cost (per-call billing)
- Network dependence (offline = nothing)

Local LLM (Qwen, Llama, etc) on user's machine:
- **Substrate carries value** — substrate-state-prefix = the real RAG.
  Local LLM doesn't need GPT-4 reasoning depth когда substrate
  injects rich context.
- **Privacy by construction** — nothing leaves user's machine.
- **No cost / latency** — local inference, no API calls.
- **Forces correct design** — when local LLM works, substrate has
  proven it carries the value. Substrate must be the moat, не LLM
  power.

If app works с local Qwen-8B + Baddle substrate, protocol works
с any LLM. The substrate proved its job.

---

## Iteration ladder

1. **App-form** (current) — validate substrate paradigm. Chat-thread
   + emissions + metrics tree + autonomous voice. Single user, local
   LLM, local persistence. Goal: «companion that knows me».
2. **Protocol surface** — REST / SSE specification. Substrate-context-
   prefix shape stabilized. Adapter contract defined.
3. **Adapters** — popular client integrations: Discord bot, Slack,
   IDE extension (Cursor / VS Code), browser extension that wraps
   ChatGPT / Claude.ai web. Each adapter injects substrate-context-
   prefix into the host LLM's input.
4. **Companion-as-service** — managed hosting for users who don't
   want к run local instance. Same protocol, hosted substrate.

Each rung's premise: **substrate carries the value**. LLM is
interchangeable.

---

## Self-ingest — передача через использование (и где ров)

Особый случай ingest'а: прогнать через субстрат его СОБСТВЕННЫЙ корпус по физике
(paradigm · resonance-model · cone · substrate-now — но НЕ код/реализацию). Три следствия:

- **Холодный старт получает SELF.** Свежая установка — пустая память + холодный char.
  Субстрат cold-start-native (пустой RAG = тонкое заземление, не краш; холодные ядра →
  низкая precision → исследующая, неуверенная поза «мы только познакомились»). Self-ingest
  на ПЕРВОМ бутстрапе даёт ему собственную модель ещё до любой user-памяти → он
  представляет и объясняет СЕБЯ с тика 0, дальше дозревает от использования.
- **Онбординг по USE, не по доке.** Субстрат становится собственным учебником: новичок не
  читает спеку — он ЧУВСТВУЕТ парадигму и схватывает её на своём языке, резонансно
  (камертон-аналогии тянутся из МИРА новичка, не физика→физика).
- **Ров — это не концепты.** Граница IP: физика/видение ВНУТРЬ, код/реализация НАРУЖУ →
  субстрат нем про «как». Выходит code-free демо, которое само-отбирает «тех, кто понял».
  Ров — не идеи (ты их и так показываешь), а собранное, настроенное, ЖИВОЕ целое + прожитый
  корпус, который демо скопировать не может.

Второй порядок: дальше субстрат ВИДИТ СНЫ о своей же физике (scout / pump / REM поверх
этих узлов) — то же companion-устройство, просто первым «собеседником» оказывается он сам.

---

## What this means for design choices

| Choice | Why |
|---|---|
| Sentence-transformer embeddings local | Substrate must work without cloud — no embedding API dependence |
| Phase memory text-bound | Substrate quotes itself (wave_walk) when LLM unavailable |
| Per-tick projections | State surfaces never depend on LLM call |
| Auto-stamp at add_node | Every artifact carries substrate context — searchable без LLM |
| `_llm_active()` gate everywhere | Substrate continues healthy без LLM; LLM = optional accelerator |
| Wave-only mode | First-class path, не fallback — substrate's own voice via phase memory walk |

Each is a structural commitment к «substrate carries value».

---

## What this rules out

- **«ChatGPT plugin» framing** — Baddle is not an LLM plugin. LLM is
  a tool the substrate uses (или skips).
- **«Memory layer для assistant»** — companion paradigm differs:
  substrate has own dynamics, не just stores user's stuff.
- **«Substrate as cache»** — phase memory is *resonance-addressable*,
  not key-value. Different mechanism.
- **«Cloud-first»** — substrate must live где user is. Cloud =
  convenience option, не assumption.

## Guest mode — кто владелец резонатора

Субстрат калиброван под ОДНОГО владельца (его постериоры, его felt-baseline, его
ритмы). Если он учится от чужих входов, калибровка владельца **дрейфует** — копит
свидетельства не от того человека. Отсюда guest mode для не-владельца:

- **Постериоры read-only** — bayes-обновления на паузу; настройка владельца не
  смещается от гостя.
- **Эфемерное гостевое состояние** — временный вектор под взаимодействие гостя,
  **выбрасывается** после сессии.
- **Явная атрибуция** — «я настроен под Igor, от этого учиться не буду»; гость видит,
  *как думает* субстрат, через линзу владельца, но не перенастраивает его.

Это прямое следствие companion-парадигмы: субстрат — чей-то, а не общий
накопитель ([autonomy-framing.md](autonomy-framing.md)).

---

## Related docs

- [positioning.md](positioning.md) — AGI ↔ AHI «огонь и очаг» framing
  (substrate as AHI complement к AGI; different angle на «why this
  exists»)
- [paradigm.md](paradigm.md) — 3 principles, including «LLM = narrator
  не fabricator»
- [autonomy-framing.md](autonomy-framing.md) — substrate's metrics =
  ITS state; companion paradigm
- [role-map.md](role-map.md) — pipeline (Human → Wave → LLM → Wave → Human)
- [substrate-surface-map.md](substrate-surface-map.md) — observable
  channels
