# Card branching — implementation план

> Концепция: [roadmap.md § 🤔 Open arch #5](roadmap.md) «Card как primitive ветвления графа».
>
> Триггер: W16.2 `analogy_probe` показал что card имеет inline answer flow.
> Generalize → каждая карточка может быть branch point. Ответ юзера = новая
> нода с edge к node-карточке. Унифицирует **создание мысли** + **выбор темы**
> + **ветвление графа** в один gesture.
>
> Status: **черновик**. Pilot ~6-7ч когда appetite. Не блокирует другие waves.

---

## Зачем

Сейчас:

- **Chat input** — единственная точка ветвления. Любая мысль → пишешь в input → execute_mode возможно создаёт граф.
- **Cards** — terminal: render результат, accept/dismiss. Нельзя продолжить структурно.
- **Topic switching** — implicit через embedding-distance в `detect_user_surprise` или scroll history.

С card-as-branch-point:

- **Каждая карточка → потенциальная точка ветвления.** Ответил inline → новая нода с edge к карточке.
- **Topic selection физический.** Кликаешь карточку которая резонирует, отвечаешь там → ветвь оттуда.
- **Choice surface flat → spatial.** Юзер выбирает где продолжить, не пишет «к чему я отвечаю».

Каждый «engage card» / «ignore card» = explicit signal в Action Memory + sync_error feedback. Прайм-директива получает high-frequency observable: не только «угадал ли тон», но и **«угадал ли о чём предложить думать»**.

---

## Что substrate уже даёт

| Primitive | Где | Использование |
|---|---|---|
| Action node с extras=card | `record_action(actor, action_kind, text, extras={card})` | ✅ уже создаёт node для каждой эмитнутой карточки |
| Edges `followed_by` (temporal) | `_graph["edges"]["followed_by"]` | Pattern для нового типа edge |
| `link_chat_continuation` | [graph_logic.py:680](../src/memory/graph_logic.py:680) | Reference impl — добавляет edge между нодами |
| `execute_deep(prev_session_indices=[...])` | [assistant_exec.py:640](../src/assistant_exec.py:640) | Принимает list of node_idx как parent |
| `workspace.add` | [memory/workspace.py:44](../src/memory/workspace.py:44) | Возвращает `new_idx` — это и есть card.node_id |
| `POST /X/answer` pattern | [io/routes/transfer.py](../src/io/routes/transfer.py) | Reference для `/card/branch` |

## Чего нет

| Gap | Решение |
|---|---|
| Edge type `branched_from` | Добавить в `_graph["edges"]` (~5 LOC в graph_logic.py) |
| `workspace.create_branch(parent_idx, text)` helper | ~15 LOC: record_action + edge append |
| Generic `POST /card/branch` route | ~25 LOC в новом `io/routes/branching.py` |
| Cards передают `node_id` в JS | Audit: убедиться что каждый emit'ит `card.node_id = workspace_idx` |
| JS UI: ↳ кнопка + textarea + mode dropdown | ~50-80 LOC в `assistRenderCard` |
| Action_kind `card_branch` для tracking | Добавить в taxonomy (1 строка) |

---

## Поэтапно (pilot для deep_research)

### Шаг 1 — Edge primitive (~30 мин)

[src/memory/graph_logic.py](../src/memory/graph_logic.py) рядом с `link_chat_continuation`:

```python
def link_branch(child_idx: int, parent_idx: int) -> None:
    """Добавить edge child → parent в _graph.edges.branched_from.

    Используется card-as-branch-point: ответ юзера в карточке = новая нода
    с edge к node-карточке. Не temporal (как followed_by) а explicit topic
    branching. Один parent → много children OK (одну карточку могут
    разветвить несколько раз — например morning_briefing → 3 разных вопроса).
    """
    with graph_lock:
        edges = _graph["edges"].setdefault("branched_from", [])
        edges.append([child_idx, parent_idx])
```

### Шаг 2 — Workspace helper (~30 мин)

[src/memory/workspace.py](../src/memory/workspace.py):

```python
def create_branch(parent_node_idx: int, text: str,
                   actor: str = "user",
                   action_kind: str = "card_branch",
                   context: Optional[dict] = None) -> Optional[int]:
    """Создать новую ноду с edge к parent (card-as-branch-point primitive).

    Returns new_idx или None если parent не существует / archived.
    Edge добавляется в _graph.edges.branched_from через link_branch.
    """
    from .graph_logic import _graph, link_branch
    with graph_lock:
        if not (0 <= parent_node_idx < len(_graph["nodes"])):
            return None
        if _graph["nodes"][parent_node_idx].get("scope") == "archived":
            return None
    new_idx = record_action(
        actor=actor, action_kind=action_kind, text=text,
        context=context, extras={"parent_card_idx": parent_node_idx},
        scope="graph",
    )
    link_branch(new_idx, parent_node_idx)
    return new_idx
```

### Шаг 3 — POST /card/branch route (~45 мин)

[src/io/routes/branching.py](../src/io/routes/branching.py) (новый файл):

```python
@assistant_bp.route("/card/branch", methods=["POST"])
def card_branch():
    """Юзер пишет ответ/вопрос ОТ карточки → spawn graph branch.

    Request: {node_id: int, text: str, mode?: str}
    Response: {ok, branch_node_id, response?, mode?}

    Flow:
      1. workspace.create_branch(node_id, text, actor='user') → branch_idx
      2. Если mode задан → execute_mode(text,
            prev_session_indices=[node_id, branch_idx])
      3. Без mode — просто записали ноду (юзер хотел зафиксировать без deep)
    """
    d = request.get_json(force=True) or {}
    node_id = int(d.get("node_id") or -1)
    text = (d.get("text") or "").strip()
    mode = (d.get("mode") or "").strip() or None
    if node_id < 0 or not text:
        return jsonify({"ok": False, "error": "missing node_id or text"}), 400

    from ...memory import workspace
    branch_idx = workspace.create_branch(node_id, text)
    if branch_idx is None:
        return jsonify({"ok": False,
                        "error": "parent node not found / archived"}), 404

    if mode:
        from ...assistant_exec import execute as execute_mode
        result = execute_mode(text, mode_id=mode, lang="ru",
                                prev_session_indices=[node_id, branch_idx])
        return jsonify({"ok": True, "branch_node_id": branch_idx,
                        "response": result, "mode": mode})

    return jsonify({"ok": True, "branch_node_id": branch_idx})
```

Зарегистрировать в [src/io/routes/__init__.py](../src/io/routes/__init__.py).

### Шаг 4 — Cards передают node_id в JS (~30 мин audit)

В [src/process/cognitive_loop.py](../src/process/cognitive_loop.py) `_emit_alert` после `workspace.add` / `record_committed` patch'ить card content с `node_id`:

```python
if sig.accumulating:
    new_idx = workspace.add(...)
else:
    new_idx = workspace.record_committed(...)

# Card-as-branch-point (Open arch #5): каждая карточка получает свой node_id
# для backend lookup при /card/branch.
if "card" in sig.content and isinstance(sig.content["card"], dict):
    sig.content["card"]["node_id"] = new_idx
```

Audit для других card sources (intent_confirm draft cards, deep_research через execute_*) — убедиться что `card.node_id = goal_idx` или эквивалент.

### Шаг 5 — JS contract на cards (~1.5ч)

[static/js/assistant.js](../static/js/assistant.js) добавить helpers + вызывать в каждом `assistRenderCard` branch перед return:

```js
function _attachBranchAction(wrapper, card) {
  if (!card.node_id) return;          // не branchable если нет node_id
  if (card.branchable === false) return;  // explicit opt-out
  if (card.type === 'analogy_probe') return;  // у них уже свой answer flow

  const branchBtn = document.createElement('button');
  branchBtn.className = 'card-branch-btn';
  branchBtn.textContent = '↳ Продолжить отсюда';
  branchBtn.style.cssText = 'margin-top:8px;background:transparent;color:#60a5fa;border:1px solid #1e3a5f;border-radius:6px;padding:4px 10px;font-size:11px;cursor:pointer';
  branchBtn.addEventListener('click', () => _showBranchInput(wrapper, card));
  wrapper.appendChild(branchBtn);
}

function _showBranchInput(wrapper, card) {
  const branchId = 'branch-' + Math.random().toString(36).slice(2, 9);
  const ui = document.createElement('div');
  ui.id = branchId;
  ui.innerHTML = `
    <div style="margin-top:8px;padding:8px;background:#0c1220;border:1px solid #1e3a5f;border-radius:8px">
      <div style="font-size:10px;color:#52525b;margin-bottom:4px">
        ↳ ветвь от: ${_esc(card.title || card.type)}
      </div>
      <textarea data-branch-text rows="2"
                placeholder="Что хочешь спросить/углубить?"
                style="width:100%;background:#18181b;color:#e4e4e7;border:1px solid #27272a;border-radius:6px;padding:6px;font-size:12px;font-family:inherit;resize:vertical;box-sizing:border-box"></textarea>
      <div style="display:flex;gap:6px;margin-top:6px;align-items:center">
        <select data-branch-mode style="background:#18181b;color:#e4e4e7;border:1px solid #27272a;border-radius:4px;padding:3px 6px;font-size:11px;flex:1">
          <option value="">Auto (по тексту)</option>
          <option value="horizon">↓ Углубить</option>
          <option value="tournament">⊕ Альтернативы</option>
          <option value="dispute">⚔ Оспорить</option>
          <option value="">— или просто запись —</option>
        </select>
        <button data-branch-submit
                style="background:#1e40af;color:white;border:none;border-radius:4px;padding:4px 12px;font-size:11px;font-weight:600;cursor:pointer">
          Запустить
        </button>
      </div>
      <div data-branch-result style="margin-top:6px;font-size:10px;color:#52525b;display:none"></div>
    </div>`;
  wrapper.appendChild(ui);

  const submit = ui.querySelector('[data-branch-submit]');
  const ta = ui.querySelector('[data-branch-text]');
  const modeSel = ui.querySelector('[data-branch-mode]');
  const resultEl = ui.querySelector('[data-branch-result]');

  submit.addEventListener('click', async () => {
    const text = (ta.value || '').trim();
    if (text.length < 3) { ta.focus(); return; }
    submit.disabled = true; submit.textContent = '…';
    try {
      const res = await fetch('/card/branch', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          node_id: card.node_id,
          text: text,
          mode: modeSel.value || undefined,
        }),
      });
      const d = await res.json();
      if (d.ok) {
        resultEl.style.display = 'block';
        resultEl.textContent = `✓ branch #${d.branch_node_id}` +
          (d.mode ? ` · mode=${d.mode}` : '');
        if (d.response) {
          // Render response card после branch (deep mode result)
          const container = document.getElementById('assist-messages');
          if (container && typeof assistRenderCard === 'function' && d.response.cards) {
            d.response.cards.forEach(c => container.appendChild(assistRenderCard(c)));
          }
        }
        ta.disabled = true;
        submit.style.display = 'none';
      } else {
        resultEl.style.display = 'block';
        resultEl.style.color = '#f87171';
        resultEl.textContent = '⚠ ' + (d.error || 'failed');
        submit.disabled = false; submit.textContent = 'Запустить';
      }
    } catch (e) {
      resultEl.style.display = 'block';
      resultEl.style.color = '#f87171';
      resultEl.textContent = '⚠ network error';
      submit.disabled = false; submit.textContent = 'Запустить';
    }
  });
}
```

### Шаг 6 — Pilot: deep_research family (~30 мин)

В `assistRenderCard` для `deep_research` / `deep_comparison` / `deep_cluster` перед каждым `return wrapper`:

```js
_attachBranchAction(wrapper, card);
return wrapper;
```

`execute_deep` уже возвращает `nodes_created[0]` = goal_idx. Patch envelope чтобы card response содержал `node_id`:

```python
# В _response_for_mode или where card сборка:
card["node_id"] = goal_idx
```

### Шаг 7 — Tests (~1ч)

`tests/test_card_branching.py`:

- `test_link_branch_appends_edge` — link_branch добавляет [child, parent] в edges
- `test_create_branch_returns_new_idx_with_edge` — create_branch создаёт node + edge
- `test_create_branch_rejects_unknown_parent` — node_id вне range → None
- `test_create_branch_rejects_archived_parent` — scope='archived' → None
- `test_card_branch_route_validates_input` — missing node_id/text → 400
- `test_card_branch_route_invokes_mode` — mode задан → execute_mode вызван с prev_session_indices
- `test_card_branch_route_unknown_node_returns_404`
- `test_card_branch_route_without_mode_just_records` — без mode → response не содержит mode

### Шаг 8 — Browser smoke (~15 мин)

`/horizon кофе vs чай` → deep_research card → ↳ Продолжить → текст «углубись по hypothesis 2», mode=horizon → новая ветка с deep_research на hypothesis 2 + edge `branched_from` к исходному goal.

Verify в `_graph.edges.branched_from` появилась пара `[branch_idx, goal_idx]`.

---

## Что НЕ делать в pilot

- **Не добавлять branch action на каждую card.** Только `deep_research` family (3 типа). После 1-2 нед observation смотрим engagement → расширяем.
- **Не миграция bookmark / intent_confirm / profile_clarify / food_pick.** Их answer-flow уже работает другим путём (modals / decisive buttons). Branching не для них пока не появится use case.
- **Не per-mode UI на карточке.** Один textarea + dropdown generic. Card-specific actions = next iteration.
- **Не trim chat history после branch.** Параллельные ветви видны в feed; навигация по графу — отдельная задача (Lab tab).

---

## Validation (через 1-2 нед observe)

Метрики:

- **Engagement rate** = `branches_created / cards_emitted` для deep_research family
- **Mode distribution** в branches: какие mode'ы юзер выбирает чаще (auto vs horizon vs tournament vs dispute)
- **sync_error дельта** на ветви vs на root — улучшается ли sync на ветке
- **Multi-branch cards** — сколько карточек получают >1 branch (= юзеру понравилась карточка как entry point)

**Acceptance criteria:**

- Engagement ≥30% → расширяем на observation_suggestion + analogy_probe (унификация card answer)
- Engagement 10-30% → оставляем как exotic feature только для deep_research
- Engagement <10% → branch UI не востребован, оставляем как W16.2-style escape valve

---

## Размер

~6-7ч на pilot end-to-end (1 wave-tier session). Backend 1.5ч, frontend 2ч, tests 1ч, audit + smoke 1ч, polish 0.5-1ч.

## Связь

- [roadmap.md § Open arch #5](roadmap.md) — мотивация и architectural framing
- [roadmap.md § W17](roadmap.md) — frontend split. Если W17 делается, разумно сразу включить branch contract в `cards.js`.
- [docs/foundation.md § Origin question](../docs/foundation.md#origin-question--главный-вопрос-проекта) — connects: continuous probing extends W16 onboarding probing
- [docs/synchronization.md](../docs/synchronization.md) — резонансная оптика: card = «рукоятка» резонатора, кликнул = настроил частоту
- [src/transfer/analogies.py](../src/transfer/analogies.py) — W16.2 reference implementation для card answer pattern
