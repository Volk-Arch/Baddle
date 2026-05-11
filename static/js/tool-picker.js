// ── Tool picker + response chip ────────────────────────────────────────
//
// W19 tool-picker frontend layer:
// - `/tools/list` catalog (lazy cached)
// - Chip renderer: «🎯 Распознано: tool · 85% · сменить ▾»
// - Override dropdown с per-category grouping (chat / decision / structured /
//   memory / debug)
// - Per-mode form fill (Q1+Q2 fix — thinking modes показывают form вместо
//   auto-execute, prefill через prefill_args heuristic)
// - Rerun с forced tool после override
// - Graph background sync после picker decision
//
// Зависит от global'ов: _esc / assistAddMsg / _chatStorePush /
// assistRenderCard / _LAST_SESSION* helpers.

// Tool picker chip + override dropdown.
// Cache /tools/list response (tool catalog) — fetched lazily on first chip
// click. Tools fixed at startup, no need for refresh.
let _toolCatalogCache = null;
async function _fetchToolCatalog() {
  if (_toolCatalogCache) return _toolCatalogCache;
  try {
    const r = await fetch('/tools/list');
    _toolCatalogCache = await r.json();
  } catch (e) {
    _toolCatalogCache = { tools: [], categories: [] };
  }
  return _toolCatalogCache;
}

const _CATEGORY_LABELS = {
  command:  '⚡ Команды',
  activity: '🏃 Активности',
  draft:    '📝 Черновики',
  thinking: '🧠 Мышление',
  misc:     '💬 Прочее',
};

function _renderToolChoiceChip(toolChoice, originalText, lang) {
  const container = document.getElementById('assist-messages');
  if (!container) return;
  const wrapper = document.createElement('div');
  wrapper.className = 'tool-choice-chip';
  const conf = toolChoice.confidence != null
    ? ` <span class="tcc-conf">${Math.round(toolChoice.confidence * 100)}%</span>`
    : '';
  wrapper.innerHTML = `
    <span class="tcc-icon">🎯</span>
    <span class="tcc-label">Распознано: <b>${_esc(toolChoice.label || toolChoice.tool)}</b></span>
    ${conf}
    <button class="tcc-change" type="button">сменить ▾</button>
  `;
  const changeBtn = wrapper.querySelector('.tcc-change');
  changeBtn.addEventListener('click', async () => {
    const catalog = await _fetchToolCatalog();
    _openToolPickerDropdown(wrapper, toolChoice, originalText, lang, catalog);
  });
  container.appendChild(wrapper);
  container.scrollTop = container.scrollHeight;
}

function _openToolPickerDropdown(anchor, currentChoice, originalText, lang, catalog) {
  // Remove existing dropdown if any
  const existing = document.querySelector('.tcc-dropdown');
  if (existing) existing.remove();

  const dropdown = document.createElement('div');
  dropdown.className = 'tcc-dropdown';

  // Group tools by category
  const byCategory = {};
  catalog.tools.forEach(t => {
    if (!byCategory[t.category]) byCategory[t.category] = [];
    byCategory[t.category].push(t);
  });

  const order = ['thinking', 'activity', 'draft', 'command', 'misc'];
  let html = '';
  order.forEach(cat => {
    const tools = byCategory[cat];
    if (!tools || !tools.length) return;
    html += `<div class="tcc-group-label">${_CATEGORY_LABELS[cat] || cat}</div>`;
    tools.forEach(t => {
      const active = t.name === currentChoice.tool ? ' tcc-active' : '';
      html += `<button class="tcc-option${active}" data-tool="${_esc(t.name)}" type="button" title="${_esc(t.description)}">${_esc(t.label)}</button>`;
    });
  });
  dropdown.innerHTML = html;

  // Position relative к chip
  anchor.appendChild(dropdown);
  // Click outside → close
  setTimeout(() => {
    const onDocClick = (e) => {
      if (!dropdown.contains(e.target) && !anchor.querySelector('.tcc-change').contains(e.target)) {
        dropdown.remove();
        document.removeEventListener('click', onDocClick);
      }
    };
    document.addEventListener('click', onDocClick);
  }, 0);

  dropdown.querySelectorAll('.tcc-option').forEach(btn => {
    btn.addEventListener('click', async () => {
      const newTool = btn.dataset.tool;
      dropdown.remove();
      await _rerunWithForcedTool(originalText, newTool, lang, anchor);
    });
  });
}

// Tool form panel — Q1+Q2 (todo-22): для thinking tools показываем form
// instead of auto-execute. Form pre-filled из args_prefilled, юзер правит
// и нажимает «Запустить» — /assist forced с structured args.
async function _renderToolForm(toolChoice, prefilled, originalText, lang) {
  const catalog = await _fetchToolCatalog();
  const meta = (catalog.tools || []).find(t => t.name === toolChoice.tool);
  if (!meta || !meta.args_schema || meta.args_schema.length === 0) {
    // Нет form schema — fallback к instant execute (forced).
    _rerunWithForcedTool(originalText, toolChoice.tool, lang, null);
    return;
  }
  const container = document.getElementById('assist-messages');
  if (!container) return;

  // Tie form к предыдущему chip — на dismiss/submit оба fade синхронно.
  // (`:last-of-type` matches by tag, не by class — нужен manual array pop.)
  const allChips = container.querySelectorAll('.tool-choice-chip:not(.tcc-superseded)');
  const associatedChip = allChips.length ? allChips[allChips.length - 1] : null;

  const wrapper = document.createElement('div');
  wrapper.className = 'assist-msg assist-assistant tool-form-panel';
  wrapper.dataset.tool = toolChoice.tool;

  let fieldsHtml = '';
  meta.args_schema.forEach((f, idx) => {
    const val = prefilled[f.name];
    const labelHtml = `<label class="tcf-label">${_esc(f.label)}${f.required ? ' <span class="tcf-req">*</span>' : ''}</label>`;
    if (f.type === 'list') {
      const items = Array.isArray(val) ? val : [];
      const itemsHtml = items.map(v => _renderListItem(_esc(v))).join('');
      const minItems = f.min_items || 0;
      const placeholderItems = items.length < Math.max(minItems, 2)
        ? Array(Math.max(minItems, 2) - items.length).fill('').map(() => _renderListItem('')).join('')
        : '';
      fieldsHtml += `
        <div class="tcf-field" data-field="${_esc(f.name)}" data-type="list" data-min="${minItems}">
          ${labelHtml}
          <div class="tcf-list">${itemsHtml}${placeholderItems}</div>
          <button type="button" class="tcf-add-item">+ ещё</button>
        </div>`;
    } else if (f.type === 'textarea') {
      fieldsHtml += `
        <div class="tcf-field" data-field="${_esc(f.name)}" data-type="textarea">
          ${labelHtml}
          <textarea class="tcf-textarea" placeholder="${_esc(f.placeholder || '')}" rows="2">${_esc(val || '')}</textarea>
        </div>`;
    } else if (f.type === 'number') {
      const numVal = (val !== undefined && val !== null) ? val : (f.default !== undefined ? f.default : '');
      const minAttr = f.min_value != null ? `min="${f.min_value}"` : '';
      const maxAttr = f.max_value != null ? `max="${f.max_value}"` : '';
      const stepAttr = f.step != null ? `step="${f.step}"` : '';
      fieldsHtml += `
        <div class="tcf-field" data-field="${_esc(f.name)}" data-type="number">
          ${labelHtml}
          <input type="number" class="tcf-number" value="${_esc(numVal)}" ${minAttr} ${maxAttr} ${stepAttr}>
        </div>`;
    } else {
      // text default
      fieldsHtml += `
        <div class="tcf-field" data-field="${_esc(f.name)}" data-type="text">
          ${labelHtml}
          <input type="text" class="tcf-input" value="${_esc(val || '')}" placeholder="${_esc(f.placeholder || '')}">
        </div>`;
    }
  });

  wrapper.innerHTML = `
    <div class="tcf-header">
      <span class="tcf-title"><b>${_esc(toolChoice.label)}</b> · заполни и запусти</span>
    </div>
    <div class="tcf-fields">${fieldsHtml}</div>
    <div class="tcf-actions">
      <button type="button" class="activity-btn tcf-cancel">Отмена</button>
      <button type="button" class="activity-btn tcf-skip">Пропустить · запустить как есть</button>
      <button type="button" class="activity-btn activity-btn-primary tcf-run">Запустить</button>
    </div>`;
  container.appendChild(wrapper);
  container.scrollTop = container.scrollHeight;

  // List item add button
  wrapper.querySelectorAll('.tcf-add-item').forEach(btn => {
    btn.addEventListener('click', () => {
      const list = btn.previousElementSibling;
      const node = document.createElement('div');
      node.innerHTML = _renderListItem('');
      list.appendChild(node.firstElementChild);
      const inp = list.lastElementChild.querySelector('input');
      if (inp) inp.focus();
    });
  });
  // List remove buttons
  wrapper.addEventListener('click', (ev) => {
    const rm = ev.target.closest('.tcf-list-remove');
    if (rm) rm.parentElement.remove();
  });

  const _dismiss = () => {
    wrapper.classList.add('tcf-superseded');
    if (associatedChip) {
      associatedChip.classList.add('tcc-superseded');
      setTimeout(() => associatedChip.remove(), 300);
    }
    setTimeout(() => wrapper.remove(), 300);
  };
  wrapper.querySelector('.tcf-cancel').addEventListener('click', _dismiss);
  wrapper.querySelector('.tcf-skip').addEventListener('click', async () => {
    _dismiss();
    await _rerunWithForcedTool(originalText, toolChoice.tool, lang, null);
  });
  wrapper.querySelector('.tcf-run').addEventListener('click', async () => {
    const args = _collectFormArgs(wrapper);
    _dismiss();
    await _rerunWithForcedTool(originalText, toolChoice.tool, lang, null, args);
  });
}

function _renderListItem(escapedValue) {
  return `<div class="tcf-list-item">
    <input type="text" class="tcf-input" value="${escapedValue}">
    <button type="button" class="tcf-list-remove" title="Удалить">×</button>
  </div>`;
}

function _collectFormArgs(formEl) {
  const args = {};
  formEl.querySelectorAll('.tcf-field').forEach(field => {
    const name = field.dataset.field;
    const type = field.dataset.type;
    if (type === 'list') {
      const items = [];
      field.querySelectorAll('.tcf-list-item input').forEach(inp => {
        const v = (inp.value || '').trim();
        if (v) items.push(v);
      });
      args[name] = items;
    } else if (type === 'textarea') {
      args[name] = (field.querySelector('textarea').value || '').trim();
    } else if (type === 'number') {
      const v = field.querySelector('input').value;
      args[name] = v === '' ? null : parseFloat(v);
    } else {
      args[name] = (field.querySelector('input').value || '').trim();
    }
  });
  return args;
}

async function _rerunWithForcedTool(originalText, tool, lang, oldChipEl, args) {
  // Mark old chip as superseded (visual fade)
  if (oldChipEl) oldChipEl.classList.add('tcc-superseded');
  const sendBtn = document.getElementById('assist-send');
  if (sendBtn) sendBtn.disabled = true;
  try {
    const body = {message: originalText, tool: tool, lang: lang};
    if (args && Object.keys(args).length > 0) body.args = args;
    const r = await fetch('/assist', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    _assistShowResponse(d, originalText, lang);
  } catch (e) {
    assistAddMsg('assistant', 'Ошибка повторного запуска: ' + e.message);
  } finally {
    if (sendBtn) sendBtn.disabled = false;
  }
}

function _assistShowResponse(d, originalText, lang) {
  // Tool picker chip — отображает «🎯 Распознано: Исследование» над ответом.
  // Click → dropdown override (POST /assist с forced tool). Skipped для
  // forced случаев (юзер уже сам выбрал mode) и для chat_command (deterministic
  // slash-commands не требуют override).
  if (d.tool_choice && d.tool_choice.matched !== "forced" && !d.chat_command) {
    _renderToolChoiceChip(d.tool_choice, originalText, lang);
  }

  // Awaiting-args preview (Q1+Q2): thinking tool распознан, но ещё не
  // выполнен. Render form под chip, юзер заполняет/правит → submit
  // запускает /assist forced с structured args. Решает «auto-execute
  // wrong heavy mode» trade-off.
  if (d.awaiting_args && d.tool_choice) {
    _renderToolForm(d.tool_choice, d.args_prefilled || {}, originalText, lang);
    return;   // Skip normal rendering — preview only.
  }
  // Skip duplicate text msg когда card самодостаточен:
  //   • d.chat_command — slash-команды (status_briefing с sections внутри)
  //   • d.text пустой — fastpath_activity / fastpath_instance / fastpath_draft
  //     возвращают text="", потому что cards уже несут title+subtitle.
  if (!d.chat_command && d.text) {
    assistAddMsg('assistant', d.text, { mode: d.mode, mode_name: d.mode_name });
  }

  // Update action indicator with last system action (if any)
  if (d.mode_name) _updateNeurochemAction(d.mode, d.mode_name);

  // Cards
  if (d.cards && d.cards.length) {
    const container = document.getElementById('assist-messages');
    d.cards.forEach(card => {
      _chatStorePush({ kind: 'card', card: card });
      const el = assistRenderCard(card);
      container.appendChild(el);
    });
    container.scrollTop = container.scrollHeight;
  }

  // Warnings
  if (d.warnings && d.warnings.length) {
    d.warnings.forEach(w => assistAddWarning(w.text));
  }

  // Update energy/HRV display
  if (d.capacity) _assistCapacity = d.capacity;
  if (d.hrv !== undefined) _assistHRV = d.hrv;
  assistUpdateHeader();

  // Background: add to graph (non-blocking)
  _assistRunGraph(originalText, d.mode, lang).catch(() => {});
}

async function _assistRunGraph(text, mode, lang) {
  // For now: create a goal node in the graph based on the mode
  // This makes the graph reflect what the chat is doing
  try {
    await fetch('/graph/add', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        text: text,
        node_type: 'goal',
        mode: mode,
        lang: lang
      })
    });
  } catch(e) {
    console.warn('[assist] graph add failed:', e);
  }
}
