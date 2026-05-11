# Резонансный промпт-преset — Слой 5

Chat-фича: LLM tone matches «волну» (короткая / длинная) автоматически
по `frequency_regime`. Делает active inference юзера явным —
substrate-derived, без UI friction.

**Статус:**
- **Variant C (auto-inject)** — ✅ live с 2026-04-30. Substrate-derived
  hints в system prompt, юзер ничего не видит.
- **Variant A (manual preset)** — ❌ removed 2026-05-07. 4 items
  (🔵/🔴/⚪/✏️) дублировали Variant C + добавляли template-fill friction
  (placeholder'ы `[опиши как чувствуется]` юзер обязан был заполнить).
  ⚪ «сброс» имел неправильную семантику — это counter-wave intervention
  (G5 / breathing-mode), не «формат ответа». Defer to wave-overlay G5.

**Где в коде:**
- Backend (Variant C, live): [src/prompts.py](../src/prompts.py)
  `freq_hint_short_wave` / `freq_hint_long_wave`; auto-инжект в
  [src/io/routes/chat.py](../src/io/routes/chat.py) `_fastpath_chat` +
  [src/assistant_exec.py](../src/assistant_exec.py) `execute_deep`.

---

## Идея

Общение = **интерференция двух резонаторов**. Чтобы резонанс случился,
параметры резонаторов должны совпадать. Если юзер в короткой волне
(быстро, по делу) — а LLM отвечает длинным эссе — интерференция
деструктивная, ответ не попадает.

Substrate уже знает «волну» юзера через `rgk.frequency_regime()` ∈
`{long_wave, short_wave, mixed, flat}`. Native подход — substrate
условит system prompt автоматически (Variant C), без UI friction.

## Реализация (Variant C, live)

[src/prompts.py](../src/prompts.py) добавляет два hint-ключа:

```python
"freq_hint_short_wave": "\nЮзер в коротковолновом состоянии (...) — отвечай кратко, конкретно, действенно.",
"freq_hint_long_wave":  "\nЮзер в длинноволновом состоянии (...) — развёрнуто, образно, с аналогиями.",
```

Auto-инжект в system prompt происходит в двух точках:

- [src/io/routes/chat.py](../src/io/routes/chat.py) `_fastpath_chat` —
  быстрый chat-pathway без графа.
- [src/assistant_exec.py](../src/assistant_exec.py) `execute_deep` —
  после chem-state hint (`ns_hint_*`), до tools.

`mixed` / `flat` → no hint (silent fallback). Independent от
named_state — named_state описывает «где» юзер (regions Voronoi),
frequency_regime описывает «с какой скоростью».

## Почему Variant A removed (2026-05-07)

Изначально landed «A + C в комбинации» — 4 preset items в `/` cmd menu
(🔵/🔴/⚪/✏️) pre-fill'или input template'ом + Variant C silent.

После использования — три проблемы:

1. **Дублирование Variant C.** Auto-detect уже даёт LLM «волну» из state.
   Manual preset = explicit override который юзер должен writeать руками.
2. **Template-fill friction.** Placeholder'ы `[опиши как чувствуется]` /
   `[что нужно]` юзер обязан заполнить, иначе literal текст уходит в prompt.
3. **⚪ «сброс» — wrong semantic.** Это counter-wave intervention
   (drown-out reset, breathing-mode, wave-overlay G5), не «формат ответа».
   Defer to wave-overlay G5 как отдельный action.

✏️ «настроить» (5+ полей custom-fill) — UX overkill для chat command.
Юзер если реально хочет custom override — пишет «отвечай списком, кратко»
прямо в чате, LLM понимает.

## Future: explicit override (если приfреться)

Если auto-detect через `frequency_regime` окажется недостаточным
(state-derived hint mismatch'ит юзер intent чаще 10-20% случаев) —
landing'нуть **inline chip** рядом с input: `[🔵 next] [🔴 next]`,
toggle `wave_override` flag для следующего message. Backend overrides
`freq_hint_*` derived. ~1-2ч. Без template-fill friction.

Defer до wave-overlay Phase 4 (A2 mode blending) — там это станет
continuous mixture через named_state proximity, не discrete picker.

## Связь

- [../planning/roadmap.md](../planning/roadmap.md) — задача-индекс.
- [resonance-model.md](resonance-model.md) — теоретическая рамка.
- [hrv-design.md § Frequency regime](hrv-design.md) — auto-detect
  variant зависит от этой классификации.
- [../planning/wave-overlay-spec.md § Group A](../planning/wave-overlay-spec.md) —
  A2 mode blending через named_state proximity (continuous mixture).
- [../planning/breathing-mode.md](../planning/breathing-mode.md) —
  reset gesture (counter-wave intervention) живёт здесь, не в preset menu.
