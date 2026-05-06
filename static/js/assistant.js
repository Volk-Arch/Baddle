// ── Baddle Assistant — chat-first interface ──────────────────────────

// Phase C Шаг 6: _assistEnergy global удалён. Используем _assistCapacity.
// Backend в /assist response отдаёт
// `capacity: {zone, reason[], phys_ok, affect_ok, cogload_ok, cognitive_load_today}`.
let _assistHRV = null;
// _assistAlertsPolling — см. static/js/alerts.js

// ── Chat persistence (server-side) ─────────────────────────────────
// Раньше чат жил в browser localStorage — терялся при смене устройства
// и ломал симметрию с другими персистентными данными (goals/activity/
// state_graph — все на сервере). Сейчас через /assist/chat/* endpoints:
//   GET    /assist/chat/history  → [{kind, ...}, ...]
//   POST   /assist/chat/append   ← одна entry
//   POST   /assist/chat/clear
// Dedup morning briefing'ов живёт на сервере (chat_history._dedup_morning).

// ── Chat persistence + render: см. static/js/chat-display.js
//   _chatStorePush / _chatStoreLoad / _restoreChatHistory / assistAddMsg /
//   assistClearChat / _ORPHAN_INTRO_PATTERNS / _isOrphanIntro

// Debug: прогон всех _check_* в cognitive_loop с force-throttle reset.
// Ответ приходит в чат — останется в истории, можно прокрутить.
async function debugAlertsCheck() {
  const includeHeavy = confirm(
    'Прогнать все 17 background check\'ов?\n\n' +
    'OK — полный прогон (5 тяжёлых через LLM, может занять минуту)\n' +
    'Отмена — быстро, без heavy (pump/scout/deep-research/converge/cross)'
  );
  const url = '/debug/alerts/trigger-all' + (includeHeavy === true ? '?include_heavy=1' : '');
  if (typeof assistAddMsg === 'function') {
    assistAddMsg('assistant', '🧪 Запускаю проверку alerts…' +
                 (includeHeavy ? ' (с heavy)' : ''),
                 { mode_name: 'Debug' });
  }
  try {
    const r = await fetch(url, { method: 'POST' });
    const d = await r.json();
    const s = d.summary || {};
    const lines = [];
    lines.push(`🧪 Alerts harness · ${s.total} check'ов`);
    lines.push(`✓ emitted: ${s.alert_emitted} · silent: ${s.silent_ok} · skipped heavy: ${s.skipped_heavy} · errors: ${s.error}`);
    const emitted = (d.results || []).filter(x => x.status === 'alert_emitted');
    if (emitted.length) {
      lines.push('');
      lines.push('🔔 Сработавшие:');
      emitted.forEach(x => {
        const types = (x.alerts || []).map(a => a.type).join(', ');
        lines.push(`• ${x.name} → ${types}`);
      });
    }
    const errs = (d.results || []).filter(x => x.status === 'error');
    if (errs.length) {
      lines.push('');
      lines.push('⚠ Ошибки:');
      errs.forEach(x => lines.push(`• ${x.name}: ${x.error}`));
    }
    const silent = (d.results || []).filter(x => x.status === 'silent_ok').map(x => x.name);
    if (silent.length) {
      lines.push('');
      lines.push('🤫 Молчали (условия не сошлись): ' + silent.length);
      lines.push('   ' + silent.join(', '));
    }
    const skipped = (d.results || []).filter(x => x.status === 'skipped_heavy').map(x => x.name);
    if (skipped.length) {
      lines.push('');
      lines.push('⏭ Heavy пропущены: ' + skipped.join(', '));
    }
    if (typeof assistAddMsg === 'function') {
      assistAddMsg('assistant', lines.join('\n'), { mode_name: 'Debug' });
    }
  } catch(e) {
    if (typeof assistAddMsg === 'function') {
      assistAddMsg('assistant', `⚠ Harness ошибся: ${e.message}`,
                   { mode_name: 'Ошибка' });
    }
  }
}


// ── Render structured cards: см. static/js/cards.js
//   _renderBriefSection / _wrapBriefCard / _applyBriefSingle /
//   _HIDEABLE_EVENT_TYPES / _isCardHidden / _fetchHideEventKinds /
//   _toggleHideEventKind / _initHideEventCheckboxes / assistRenderCard

function _esc(s) {
  if (s === null || s === undefined) return '';
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

// ── User feedback buttons on cards (FE-5) ──────────────────────────────
// Sends feedback to CognitiveState → DA_phasic + S drift.
// W16.5: на 👎 — modal segmentation «плохой / переформулировать».
async function assistFeedback(kind) {
  try {
    const r = await fetch('/assist/feedback', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ feedback: kind })
    });
    const d = await r.json();
    // Immediate visual hint — refresh neurochem panel
    if (d.ok) {
      fetch('/assist/state').then(r => r.json()).then(_updateNeurochemPanel).catch(()=>{});
    }
    return d;
  } catch(e) {
    console.warn('[feedback] failed:', e);
  }
}

// W16.5: 👎 segmentation handler. Если есть text — спрашиваем юзера
// «плохой ответ или надо переформулировать?». Без text — просто rejected.
async function assistFeedbackOnCard(kind, btn) {
  // Find text from data attr на ближайшем .assist-feedback-row
  const row = btn?.closest?.('.assist-feedback-row');
  const text = row?.dataset?.msgText || '';

  if (kind !== 'rejected' || !text) {
    return assistFeedback(kind);
  }
  // 👎 + есть оригинал → modal segmentation
  _showRejectModal(row, text);
}

function _showRejectModal(row, originalText) {
  // Inline modal под feedback row — два варианта.
  const existing = row.parentElement.querySelector('.fb-reject-modal');
  if (existing) { existing.remove(); }

  const modal = document.createElement('div');
  modal.className = 'fb-reject-modal';
  modal.style.cssText = 'margin-top:8px;padding:10px 12px;background:#1c1010;border:1px solid #7f1d1d;border-radius:8px';
  modal.innerHTML = `
    <div style="font-size:11px;color:#fca5a5;margin-bottom:8px">
      Что не так с ответом?
    </div>
    <div style="display:flex;gap:6px">
      <button data-fb-bad style="flex:1;background:#27272a;color:#e4e4e7;border:1px solid #3f3f46;border-radius:6px;padding:6px 12px;font-size:11px;cursor:pointer">Плохой по сути</button>
      <button data-fb-rephrase style="flex:1;background:#1e3a5f;color:#bfdbfe;border:1px solid #1e40af;border-radius:6px;padding:6px 12px;font-size:11px;cursor:pointer">Надо переформулировать</button>
    </div>
    <div data-fb-result style="margin-top:8px;font-size:10px;color:#52525b;display:none"></div>
  `;
  row.parentElement.appendChild(modal);

  modal.querySelector('[data-fb-bad]').addEventListener('click', async () => {
    modal.remove();
    await assistFeedback('rejected');
  });

  modal.querySelector('[data-fb-rephrase]').addEventListener('click', async () => {
    const btn = modal.querySelector('[data-fb-rephrase]');
    const result = modal.querySelector('[data-fb-result]');
    btn.disabled = true; btn.textContent = 'Перефразирую…';
    result.style.display = 'block';
    result.textContent = 'LLM rewrite через стиль твоих accepted ответов…';
    try {
      const lang = (document.getElementById('lang-select') || {}).value || 'ru';
      const r = await fetch('/feedback/refine', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ original: originalText, lang }),
      });
      const d = await r.json();
      if (d.ok && d.refined) {
        // Render refined как новое сообщение под оригиналом
        const meta = lang === 'ru' ? 'Перефразировано' : 'Rephrased';
        const sub = `↻ на основе ${d.examples_used || 0} accepted examples`;
        assistAddMsg('assistant', d.refined, { mode_name: meta, mode_sub: sub });
        modal.remove();
      } else {
        result.style.color = '#f87171';
        result.textContent = '⚠ ' + (d.error || 'refine failed');
        btn.disabled = false; btn.textContent = 'Надо переформулировать';
      }
    } catch (e) {
      result.style.color = '#f87171';
      result.textContent = '⚠ network error';
      btn.disabled = false; btn.textContent = 'Надо переформулировать';
    }
  });
}

function _feedbackButtons(messageText) {
  // messageText — для W16.5 segmentation. Encoded в data-attr (HTML-escaped).
  // Длинные тексты обрезаем до 4000 chars (DOM attr practical limit).
  const text = (messageText || '').slice(0, 4000);
  const escText = _esc(text).replace(/\n/g, ' ').replace(/\r/g, '');
  return `<div class="assist-feedback-row" data-msg-text="${escText}">
    <button onclick="assistFeedbackOnCard('accepted', this)" class="assist-fb-btn assist-fb-accept" title="Полезно: +DA, S↑">👍</button>
    <button onclick="assistFeedbackOnCard('rejected', this)" class="assist-fb-btn assist-fb-reject" title="Не то: −DA, S↓">👎</button>
    <button onclick="assistFeedbackOnCard('ignored', this)" class="assist-fb-btn" title="Нейтрально">—</button>
  </div>`;
}

// ── Steps rendering (visible thinking) ─────────────────────────────

function assistAddSteps(steps, onComplete) {
  if (!steps || !steps.length) { if (onComplete) onComplete(); return; }
  const container = document.getElementById('assist-messages');
  if (!container) { if (onComplete) onComplete(); return; }

  const stepsDiv = document.createElement('div');
  stepsDiv.style.cssText = 'align-self:flex-start;max-width:85%;padding:10px 14px;border-radius:12px;background:#18181b;border:1px dashed #3f3f46;margin-bottom:12px;font-size:12px;color:#71717a;';
  container.appendChild(stepsDiv);
  container.scrollTop = container.scrollHeight;

  let i = 0;
  function next() {
    if (i >= steps.length) { if (onComplete) onComplete(); return; }
    const step = document.createElement('div');
    step.style.cssText = 'display:flex;align-items:center;gap:6px;padding:2px 0;opacity:0;transition:opacity 0.3s;';
    step.innerHTML = `<span style="color:#10b981;">✓</span> ${_esc(steps[i])}`;
    stepsDiv.appendChild(step);
    requestAnimationFrame(() => { step.style.opacity = '1'; });
    container.scrollTop = container.scrollHeight;
    i++;
    setTimeout(next, 250);
  }
  next();
}

function assistAddWarning(text, persist) {
  // Warnings are ephemeral alerts (energy/coherence state, DMN-инсайт без
  // bridge data, similar_moment, night_cycle digest и пр.) — re-emitted by
  // /assist/alerts polling. Don't persist them; otherwise они accumulate
  // через sessions и спамят на reload.
  //
  // Unified visual: brief-section pattern (todo-22) — consistent с другими
  // card-style alerts. Если text начинается с recognizable emoji — выделяем
  // как title; rest как subtitle. Otherwise — single subtitle line.
  const container = document.getElementById('assist-messages');
  if (!container) return;
  const wrapper = document.createElement('div');
  // Heuristic: первое emoji + слова до ":" как title; остальное как subtitle.
  // Falls back к full text если паттерн «X: Y» не обнаружен.
  const t = (text || '').trim();
  let emoji = '⚠';
  let title = '';
  let subtitle = t;
  // Strip leading emoji если есть
  const emojiMatch = t.match(/^([\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{2700}-\u{27BF}🔗🧠🕰⚡⏰▶◾💡⚠]+)\s*(.*)$/u);
  let body = t;
  if (emojiMatch) {
    emoji = emojiMatch[1];
    body = emojiMatch[2];
  }
  // Try split «Title: Subtitle»
  const colonIdx = body.indexOf(':');
  if (colonIdx > 0 && colonIdx < 60) {
    title = body.substring(0, colonIdx).trim();
    subtitle = body.substring(colonIdx + 1).trim();
  } else {
    title = body;
    subtitle = '';
  }
  _applyBriefSingle(wrapper, {
    emoji: emoji, kind: 'warn',
    title: _esc(title) || '⚠',
    subtitle: subtitle ? _esc(subtitle) : '',
  });
  container.appendChild(wrapper);
  container.scrollTop = container.scrollHeight;
}

// ── Send message ──────────────────────────────────────────────────────

// Last session indices — для manual «↳ Продолжить» button.
// Сохраняется в localStorage чтобы пережить reload. Обнуляется
// когда юзер шлёт без continue (новая тема).
const _LAST_SESSION_KEY = 'baddle.lastSessionIndices';
function _getLastSession() {
  try {
    const raw = localStorage.getItem(_LAST_SESSION_KEY);
    if (!raw) return null;
    const v = JSON.parse(raw);
    return Array.isArray(v) && v.length ? v : null;
  } catch(e) { return null; }
}
function _setLastSession(indices) {
  try {
    if (indices && indices.length) {
      localStorage.setItem(_LAST_SESSION_KEY, JSON.stringify(indices));
    } else {
      localStorage.removeItem(_LAST_SESSION_KEY);
    }
    _updateContinueBtn();
  } catch(e) {}
}
function _updateContinueBtn() {
  const btn = document.getElementById('assist-continue-btn');
  if (!btn) return;
  btn.style.display = _getLastSession() ? '' : 'none';
}

async function assistSend(continueSession) {
  const input = document.getElementById('assist-input');
  if (!input) return;
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  if (input.tagName === 'TEXTAREA') input.style.height = 'auto';

  assistAddMsg('user', text);

  // If a clarifying question is pending, this message is the answer → route it
  if (_pendingAssistQuestion) {
    await _assistSubmitAnswer(text);
    return;
  }

  const sendBtn = document.getElementById('assist-send-btn');
  if (sendBtn) { sendBtn.disabled = true; sendBtn.textContent = '...'; }

  // Show pending indicator
  const container = document.getElementById('assist-messages');
  const pending = document.createElement('div');
  pending.className = 'assist-pending';
  pending.style.cssText = 'align-self:flex-start;max-width:85%;padding:10px 14px;border-radius:12px;background:#18181b;color:#71717a;font-size:13px;margin-bottom:12px;font-style:italic;';
  pending.innerHTML = '<span class="assist-dots">думаю</span>';
  container.appendChild(pending);
  container.scrollTop = container.scrollHeight;

  // Animate dots
  let dots = 0;
  const dotInterval = setInterval(() => {
    dots = (dots + 1) % 4;
    const el = pending.querySelector('.assist-dots');
    if (el) el.textContent = 'думаю' + '.'.repeat(dots);
  }, 400);

  try {
    const lang = (document.getElementById('lang-select') || {}).value || 'ru';
    const body = { message: text, lang: lang };
    // Forced mode — если юзер явно выбрал режим, отправляем его вместо LLM-classify
    if (_forcedMode && _forcedMode !== 'auto') {
      body.mode = _forcedMode;
    }
    // Manual continuity: юзер нажал «↳ Продолжить» — передаём prev indices
    if (continueSession) {
      const prev = _getLastSession();
      if (prev && prev.length) body.prev_session_indices = prev;
    }
    const r = await fetch('/assist', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    });
    const d = await r.json();
    // Сохраняем session_indices для возможного следующего «↳ Продолжить»
    if (d && Array.isArray(d.session_indices)) {
      _setLastSession(d.session_indices);
    }
    // Reset forced mode после отправки — каждый message explicit
    if (_forcedMode && _forcedMode !== 'auto') {
      _setForcedMode('auto', /*silent=*/true);
    }

    // Force-refresh metrics в UI сразу: dopamine/NE/sync_error могли
    // сдвинуться на inject_ne(0.4) + update_from_engagement + deepen
    // update_neurochem. Иначе ждём до 3с на следующий poll → юзер не
    // видит immediate реакции на своё сообщение.
    try {
      fetch('/assist/state').then(r => r.json()).then(_updateNeurochemPanel).catch(()=>{});
    } catch(e) {}

    clearInterval(dotInterval);
    pending.remove();

    if (d.error) {
      assistAddMsg('assistant', 'Ошибка: ' + d.error, { mode: d.mode, mode_name: d.mode_name });
    } else {
      // Show steps with animation
      if (d.steps && d.steps.length) {
        assistAddSteps(d.steps, () => {
          _assistShowResponse(d, text, lang);
        });
      } else {
        _assistShowResponse(d, text, lang);
      }
    }
  } catch(e) {
    clearInterval(dotInterval);
    pending.remove();
    assistAddMsg('assistant', 'Error: ' + e.message);
  } finally {
    if (sendBtn) { sendBtn.disabled = false; sendBtn.textContent = '→'; }
  }
}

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

// ── Ask: system asks a clarifying question (third loop — dialogical) ──

let _pendingAssistQuestion = null;

async function assistAsk() {
  const askBtn = document.getElementById('assist-ask-btn');
  if (askBtn) { askBtn.disabled = true; }
  const lang = (document.getElementById('lang-select') || {}).value || 'ru';
  try {
    const r = await fetch('/graph/assist', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ lang: lang })
    });
    const d = await r.json();
    if (d.error) {
      assistAddMsg('assistant', 'Ошибка: ' + d.error);
      return;
    }
    _pendingAssistQuestion = {
      question: d.question,
      mode: d.mode,
      answer_kind: d.answer_kind,
    };
    // Render as assistant question with kind badge
    const kindLabel = {
      evidence: 'evidence',
      subgoal: 'подцель',
      seed: 'seed',
    }[d.answer_kind] || d.answer_kind;
    assistAddMsg('assistant', '? ' + d.question, {
      mode_name: 'вопрос · ответ → ' + kindLabel
    });
    // Focus input, hint the user what will happen
    const input = document.getElementById('assist-input');
    if (input) {
      input.placeholder = 'Ответь — станет ' + kindLabel + '...';
      input.focus();
    }
  } catch(e) {
    assistAddMsg('assistant', 'Ошибка запроса: ' + e.message);
  } finally {
    if (askBtn) askBtn.disabled = false;
  }
}

async function _assistSubmitAnswer(answer) {
  // If a question is pending, route this message as an answer → node
  if (!_pendingAssistQuestion) return false;
  const pending = _pendingAssistQuestion;
  _pendingAssistQuestion = null;
  const lang = (document.getElementById('lang-select') || {}).value || 'ru';
  try {
    const r = await fetch('/graph/assist', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        lang: lang,
        answer: answer,
        question: pending.question,
        mode: pending.mode,
      })
    });
    const d = await r.json();
    if (d.ok) {
      const kindLabel = { evidence: 'evidence', subgoal: 'подцель', seed: 'seed' }[d.kind] || d.kind;
      let confirm = 'Записал как ' + kindLabel + ' (#' + d.node_idx + ')';
      if (d.kind === 'evidence' && d.prior !== undefined && d.posterior !== undefined) {
        const arrow = d.posterior > d.prior ? '↑' : (d.posterior < d.prior ? '↓' : '=');
        confirm += ` · ${d.relation} → confidence ${Math.round(d.prior*100)}% ${arrow} ${Math.round(d.posterior*100)}%`;
      }
      assistAddMsg('assistant', confirm, { mode_name: 'диалог' });
    } else {
      assistAddMsg('assistant', 'Не удалось записать ответ: ' + (d.error || 'unknown'));
    }
  } catch(e) {
    assistAddMsg('assistant', 'Ошибка: ' + e.message);
  } finally {
    const input = document.getElementById('assist-input');
    if (input) input.placeholder = 'Спроси или поставь задачу...';
  }
  return true;
}

// ── Decompose: split goal into subtasks via /assist/decompose ─────────

async function assistDecomposeUI() {
  const input = document.getElementById('assist-input');
  const text = (input && input.value.trim()) || '';
  if (!text) {
    assistAddMsg('system', 'Введи задачу, которую разбить, и нажми ↯');
    return;
  }
  const btn = document.getElementById('assist-decompose-btn');
  if (btn) btn.disabled = true;
  const lang = (document.getElementById('lang-select') || {}).value || 'ru';
  assistAddMsg('user', text);
  input.value = '';
  if (input.tagName === 'TEXTAREA') input.style.height = 'auto';
  try {
    const r = await fetch('/assist/decompose', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ message: text, lang: lang })
    });
    const d = await r.json();
    if (d.error) {
      assistAddMsg('assistant', 'Ошибка: ' + d.error);
      return;
    }
    assistAddMsg('assistant',
      'Разбил на ' + (d.subgoals || []).length + ' подзадач. Подтвердишь — создам цель.',
      { mode_name: 'декомпозиция' }
    );
    // TD #10: unified через assistRenderCard type='decompose_preview'
    const container = document.getElementById('assist-messages');
    const cardData = {
      type: 'decompose_preview',
      id: 'decomp-' + Date.now(),
      subgoals: d.subgoals || [],
      original: text,
    };
    container.appendChild(assistRenderCard(cardData));
    container.scrollTop = container.scrollHeight;
  } catch(e) {
    assistAddMsg('assistant', 'Ошибка декомпозиции: ' + e.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

// Inline decompose from suggestion card (FE replace of ↯ button)
async function _assistInlineDecompose(btnEl, message) {
  if (!message) return;
  btnEl.disabled = true;
  btnEl.textContent = '...';
  const lang = (document.getElementById('lang-select') || {}).value || 'ru';
  try {
    const r = await fetch('/assist/decompose', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ message: message, lang: lang })
    });
    const d = await r.json();
    if (d.error) { alert('Ошибка: ' + d.error); return; }
    // TD #10: unified через assistRenderCard type='decompose_preview'
    const container = document.getElementById('assist-messages');
    const cardData = {
      type: 'decompose_preview',
      id: 'decomp-' + Date.now(),
      subgoals: d.subgoals || [],
      original: message,
    };
    container.appendChild(assistRenderCard(cardData));
    container.scrollTop = container.scrollHeight;
    // Remove the suggestion card itself
    btnEl.closest('.assist-card').remove();
  } catch(e) {
    alert('Ошибка: ' + e.message);
    btnEl.disabled = false;
    btnEl.textContent = 'Разбить';
  }
}

async function _assistConfirmDecompose(cardId, goalText) {
  const card = document.getElementById(cardId);
  if (!card) return;
  const inputs = card.querySelectorAll('input.decomp-sg');
  const subs = Array.from(inputs).map(i => i.value.trim()).filter(Boolean);
  if (!subs.length) { alert('Нет подзадач'); return; }
  const combined = [goalText, ...subs].join('\n');
  const lang = (document.getElementById('lang-select') || {}).value || 'ru';
  try {
    await fetch('/graph/add', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        text: combined,
        node_type: 'goal',
        mode: 'builder',
        lang: lang,
        threshold: 0.91,
      })
    });
    card.remove();
    assistAddMsg('assistant', 'Создал цель "' + goalText.substring(0, 40) + '" + ' + subs.length + ' подзадач в графе.',
                 { mode_name: 'builder' });
  } catch(e) {
    alert('Ошибка: ' + e.message);
  }
}

// ── Header: energy + HRV display ───────────────────────────────────────

// ── Rolling HRV history for the header chart ─────────────────────────
var _assistHRVHistory = [];
const HRV_HISTORY_LEN = 10;

function assistUpdateHeader() {
  const hrvEl = document.getElementById('assist-hrv-status') || document.getElementById('assist-hrv-value');

  // Phase C: capacity 3-zone indicators (заменили dual-pool energy bars)
  updateCapacityIndicators();

  // HRV status text
  if (hrvEl) {
    if (_assistHRV && _assistHRV.coherence !== null && _assistHRV.coherence !== undefined) {
      const coh = _assistHRV.coherence;
      const rmssd = _assistHRV.rmssd !== undefined && _assistHRV.rmssd !== null ? Math.round(_assistHRV.rmssd) + 'ms' : '';
      hrvEl.textContent = 'coherence ' + coh.toFixed(2) + (rmssd ? ' · RMSSD ' + rmssd : '');
      hrvEl.classList.add('on');

      // Push to rolling history
      _assistHRVHistory.push(coh);
      if (_assistHRVHistory.length > HRV_HISTORY_LEN) _assistHRVHistory.shift();
    } else {
      hrvEl.textContent = 'HRV off';
      hrvEl.classList.remove('on');
    }
  }

  // HRV bar chart
  const chart = document.getElementById('assist-hrv-chart');
  if (chart) {
    if (_assistHRVHistory.length > 0) {
      chart.classList.add('active');
      // Rebuild bars
      chart.innerHTML = '';
      // Pad with zeros if less than HRV_HISTORY_LEN
      const padded = Array(HRV_HISTORY_LEN - _assistHRVHistory.length).fill(0).concat(_assistHRVHistory);
      padded.forEach((v, i) => {
        const bar = document.createElement('div');
        bar.className = 'hrv-bar';
        const h = Math.max(4, Math.min(28, v * 28));
        bar.style.height = h + 'px';
        // Latest is highlighted
        if (i === padded.length - 1) bar.style.background = '#6366f1';
        else bar.style.background = v > 0.6 ? '#10b981' : v > 0.3 ? '#f59e0b' : '#ef4444';
        chart.appendChild(bar);
      });
    } else {
      chart.classList.remove('active');
      chart.innerHTML = '';
    }
  }

  // HRV mini-кнопка (в brand-строке рядом с «HRV off»): ▶ / ⏹, class .running.
  // Старый .assist-hrv-btn удалён — освободил место справа под конус.
  const hrvBtn = document.getElementById('assist-hrv-mini-btn');
  if (hrvBtn) {
    const running = !!(_assistHRV && _assistHRV.coherence !== null && _assistHRV.coherence !== undefined);
    if (running) {
      hrvBtn.textContent = '⏹';
      hrvBtn.title = 'Остановить HRV симулятор';
      hrvBtn.classList.add('running');
    } else {
      hrvBtn.textContent = '▶';
      hrvBtn.title = 'Старт HRV симулятора';
      hrvBtn.classList.remove('running');
    }
  }
}

// ── Neurochem panel polling (v5d) ──────────────────────────────────────


// ── Morning briefing on first open ─────────────────────────────────────

async function assistMorningBriefing() {
  try {
    const lang = (document.getElementById('lang-select') || {}).value || 'ru';
    const r = await fetch('/assist/morning', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ lang: lang })
    });
    const d = await r.json();
    // Rich sections (sleep / recovery / energy / goals / ...) → карточка в стиле
    // mockup. Text остаётся fallback'ом если builder ничего не собрал.
    const sections = Array.isArray(d.sections) ? d.sections : [];
    if (sections.length) {
      renderMorningBriefingCard(sections, d.hour);
    } else if (d.text) {
      assistAddMsg('assistant', d.text, { mode_name: 'утренний брифинг' });
    }
    if (d.capacity) _assistCapacity = d.capacity;
    if (d.hrv !== undefined) _assistHRV = d.hrv;
    assistUpdateHeader();
  } catch(e) {
    console.warn('[assist] morning briefing error:', e);
  }
}

// ── Proactive alerts polling: см. static/js/alerts.js
//   _assistAlertsPolling / _assistLastAlertTypes / assistPollAlerts /
//   assistStartAlertPolling


// ── Briefing food suggestion: «Выбери для меня» → /assist для LLM ──
async function briefingAcceptFood() {
  const lang = (document.getElementById('lang-select') || {}).value || 'ru';
  const msg = lang === 'ru' ? 'что покушать на завтрак' : 'what to eat for breakfast';
  try {
    // Простой путь: отправить через главный /assist endpoint
    const r = await fetch('/assist', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ message: msg, lang }),
    });
    const d = await r.json();
    if (d.text) {
      assistAddMsg('user', msg, { mode_name: '' });
      const metaName = d.mode_name ? String(d.mode_name) : (d.mode || '');
      assistAddMsg('assistant', d.text, { mode_name: metaName });
      if (d.cards) {
        const container = document.getElementById('assist-messages');
        d.cards.forEach(c => {
          const el = assistRenderCard(c);
          container.appendChild(el);
          _chatStorePush({ kind: 'card', card: c });
        });
        container.scrollTop = container.scrollHeight;
      }
    }
  } catch (e) { /* silent */ }
}


// Items list рядом с briefing section (e.g. yesterday recap: ✓ task ⚠ goal).
// Click anywhere в .brief-items → expand summary (через briefingExpandYesterday).
function _briefItemsHtml(items) {
  if (!Array.isArray(items) || !items.length) return '';
  const html = items.map(it => {
    const kind = (it.kind || 'neutral').replace(/[^a-z]/g, '');
    const emoji = _esc(it.emoji || '•');
    const label = _esc(it.label || '');
    const tip = it.tooltip ? ` title="${_esc(it.tooltip)}"` : '';
    return `<span class="brief-item brief-item-${kind}"${tip}>${emoji} ${label}</span>`;
  }).join('');
  return `<div class="brief-items" onclick="briefingExpandYesterday(null, event)" title="нажми для подробного пересказа">${html}</div>`;
}

// Action buttons row для briefing section. Action format — `name:arg1:arg2`,
// `name` lookups в _BRIEF_ACTION_MAP, args передаются handler'у позиционно.
// Click adds .acted на parent .brief-section для visual feedback.
function _briefActionHtml(actions) {
  if (!Array.isArray(actions) || !actions.length) return '';
  return '<div class="brief-actions">' + actions.map(a => {
    const action = a.action || '';
    const [name, ...args] = action.split(':');
    const fn = _BRIEF_ACTION_MAP[name] || 'console.warn';
    const argList = args.length
      ? args.map(s => `'${s.replace(/'/g, "\\'")}'`).join(',')
      : '';
    return `<button class="activity-btn activity-btn-primary" onclick="${fn}(${argList}); this.closest('.brief-section').classList.add('acted')">${_esc(a.label || 'OK')}</button>`;
  }).join('') + '</div>';
}

// «Подробнее» в yesterday card → fetch LLM summary + render into card.
async function briefingExpandYesterday(_arg, ev) {
  // Найти ближайшую section card (все три места рендеринга помечены
  // .brief-section с data-section атрибутом). Расширяем именно ту card
  // в которой нажали кнопку.
  let card = null;
  if (ev && ev.target) {
    const t = ev.target.closest('.brief-section, .briefing-section');
    if (t) card = t;
  }
  if (!card) {
    card = document.querySelector('[data-section="yesterday"]') ||
           Array.from(document.querySelectorAll('.brief-section, .briefing-section'))
             .find(c => /Вчера/.test(c.textContent || ''));
  }
  // Status placeholder
  let host = card ? card.querySelector('.brief-yesterday-summary') : null;
  if (card && !host) {
    host = document.createElement('div');
    host.className = 'brief-yesterday-summary';
    card.appendChild(host);
  }
  if (host) host.textContent = '🤖 анализ…';
  try {
    const r = await fetch('/briefings/yesterday-summary', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ lang: 'ru' }),
    });
    const data = await r.json();
    if (host) {
      if (data.summary) {
        host.textContent = data.summary;
      } else if (data.has_data === false) {
        host.textContent = 'Нет данных за вчера';
      } else {
        host.textContent = 'LLM offline';
      }
    }
  } catch (e) {
    if (host) host.textContent = 'ошибка';
  }
}

function briefingOpenPlan() {
  // plan-panel живёт в sub-page «Задачи» — из чата он в DOM есть, но не
  // виден (родительская sub-page display:none). Сначала переключаемся,
  // потом раскрываем <details>, рендерим и фокусируемся на input.
  try { setBaddleSub('tasks'); } catch(e) {}
  const det = document.getElementById('plan-panel');
  if (!det) return;
  det.open = true;
  try { planRender(); } catch(e) {}
  try { planLinkRefresh(); } catch(e) {}
  setTimeout(() => {
    det.scrollIntoView({block: 'start'});
    const inp = document.getElementById('plan-name');
    if (inp) inp.focus();
  }, 50);
}

// ── Morning briefing: structured sections renderer (mockup-style) ───
function renderMorningBriefingCard(sections, hour) {
  const container = document.getElementById('assist-messages');
  if (!container) return;
  const empty = container.querySelector('.assist-empty');
  if (empty) empty.remove();

  const now = new Date();
  const dateStr = now.toLocaleDateString('ru-RU', { weekday: 'long', day: 'numeric', month: 'long' });

  const sectionsHtml = sections.map((s, idx) => {
    const kind = s.kind || 'neutral';
    // W16.4 — probe section: inline textarea + submit к /analogy/answer
    if (kind === 'probe' && s.question_key) {
      const sId = 'brief-probe-' + idx + '-' + Math.random().toString(36).slice(2, 7);
      return `<div id="${sId}" class="brief-section brief-probe" data-question-key="${_esc(s.question_key)}">
        <span class="brief-emoji">${_esc(s.emoji || '📡')}</span>
        <div class="brief-body" style="flex:1">
          <div class="brief-title">${_esc(s.title || '')}</div>
          ${s.subtitle ? `<div class="brief-subtitle">${_esc(s.subtitle)}</div>` : ''}
          <textarea data-probe-text rows="2"
                    placeholder="Ответь свободно, любыми словами"
                    style="width:100%;margin-top:6px;background:#18181b;color:#e4e4e7;border:1px solid #27272a;border-radius:6px;padding:6px;font-size:12px;font-family:inherit;resize:vertical;box-sizing:border-box"></textarea>
          <div style="display:flex;gap:6px;justify-content:flex-end;margin-top:6px">
            <button data-probe-skip style="background:transparent;color:#71717a;border:1px solid #3f3f46;border-radius:4px;padding:4px 10px;font-size:11px;cursor:pointer">Пропустить</button>
            <button data-probe-submit style="background:#1e40af;color:white;border:none;border-radius:4px;padding:4px 14px;font-size:11px;font-weight:600;cursor:pointer">Ответить</button>
          </div>
          <div data-probe-result style="margin-top:6px;font-size:10px;color:#52525b;display:none"></div>
        </div>
      </div>`;
    }
    return `<div class="brief-section brief-${_esc(kind)}">
      <span class="brief-emoji">${_esc(s.emoji || '•')}</span>
      <div class="brief-body">
        <div class="brief-title">${_esc(s.title || '')}</div>
        ${s.subtitle ? `<div class="brief-subtitle">${_esc(s.subtitle)}</div>` : ''}
        ${_briefItemsHtml(s.items)}
        ${_briefActionHtml(s.actions)}
      </div>
    </div>`;
  }).join('');

  const card = document.createElement('div');
  card.className = 'assist-msg assist-assistant brief-card';
  card.innerHTML = `
    <div class="brief-header">
      <span class="brief-greeting">☀️ Доброе утро</span>
      <span class="brief-date">${_esc(dateStr)}</span>
    </div>
    <div class="brief-sections">${sectionsHtml}</div>`;
  container.appendChild(card);
  container.scrollTop = container.scrollHeight;

  // W16.4 — wire probe sections (post-DOM-insert чтобы querySelector работал)
  card.querySelectorAll('.brief-probe').forEach(probeEl => _wireBriefingProbe(probeEl));

  // Persist в chat history КАК CARD — чтобы не потерять при reload
  _chatStorePush({ kind: 'card', card: { type: 'morning_briefing', sections: sections, hour: hour } });
}

// W16.4 — handler для inline probe в morning briefing (kind="probe" section).
function _wireBriefingProbe(probeEl) {
  const questionKey = probeEl.dataset.questionKey;
  if (!questionKey) return;
  const submit = probeEl.querySelector('[data-probe-submit]');
  const skip = probeEl.querySelector('[data-probe-skip]');
  const ta = probeEl.querySelector('[data-probe-text]');
  const result = probeEl.querySelector('[data-probe-result]');
  if (!submit || !skip || !ta || !result) return;

  skip.addEventListener('click', () => {
    probeEl.style.opacity = '0.5';
    submit.style.display = 'none';
    skip.style.display = 'none';
    ta.disabled = true;
  });

  submit.addEventListener('click', async () => {
    const text = (ta.value || '').trim();
    if (text.length < 3) { ta.focus(); return; }
    submit.disabled = true; submit.textContent = 'Отправляю…';
    try {
      const r = await fetch('/analogy/answer', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({key: questionKey, text}),
      });
      const d = await r.json();
      if (d.ok) {
        const updated = (d.axes_updated || []).join(', ');
        result.style.display = 'block';
        result.textContent = d.accepted
          ? `✓ resonance ${(d.resonance || 0).toFixed(2)} · сдвиг: ${updated || '—'} → ${d.target_state}`
          : `… слабая вовлечённость (resonance ${(d.resonance || 0).toFixed(2)}) — без сдвига`;
        submit.style.display = 'none';
        skip.textContent = 'Закрыть';
        skip.disabled = false;
        ta.disabled = true;
      } else {
        result.style.display = 'block';
        result.style.color = '#f87171';
        result.textContent = '⚠ ' + (d.error || 'failed');
        submit.disabled = false; submit.textContent = 'Ответить';
      }
    } catch (e) {
      result.style.display = 'block';
      result.style.color = '#f87171';
      result.textContent = '⚠ network error';
      submit.disabled = false; submit.textContent = 'Ответить';
    }
  });
}

async function lowEnergyPostpone(goalId, btn) {
  if (!goalId) return;
  try {
    const r = await fetch('/goals/postpone', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: goalId, until: 'tomorrow' })
    });
    const d = await r.json();
    if (btn) {
      const card = btn.closest('div[style*=\"border\"]');
      if (card) card.remove();
    }
    const lang = (document.getElementById('lang-select') || {}).value || 'ru';
    assistAddMsg('assistant',
      lang === 'ru' ? `✓ Перенёс на завтра (${d.postponed_until || ''}).` : `✓ Postponed to tomorrow.`,
      { mode_name: lang === 'ru' ? 'Защита' : 'Guard' });
  } catch (e) { /* silent */ }
}

// ── HRV control: см. static/js/hrv.js
//   _hrvToast / assistHRVToggle / assistHRVStart / assistHRVPoll / assistHRVSimSliders
// (state vars _assistHRV / _assistHRVHistory + chart rendering — пока в этом
// файле, переедут в header.js когда extract'нем header)

// ── Show/hide advanced graph view ──────────────────────────────────────

function assistToggleAdvanced() {
  // TD #8: cfg-chat ref dropped (Lab chat removed). Toggle между assist
  // и graph view — единственные два режима.
  const assistView = document.getElementById('assist-view');
  const graphView = document.getElementById('cfg-graph');
  const btn = document.getElementById('assist-advanced-btn');

  if (!assistView || !graphView) return;

  const showingAdvanced = graphView.style.display !== 'none' && !graphView.classList.contains('hidden');

  if (showingAdvanced) {
    assistView.style.display = '';
    graphView.style.display = 'none';
    graphView.classList.add('hidden');
    if (btn) btn.textContent = '⚙ Advanced';
  } else {
    assistView.style.display = 'none';
    graphView.style.display = '';
    graphView.classList.remove('hidden');
    if (btn) btn.textContent = '💬 Chat';
  }
}

// ── Init on page load ──────────────────────────────────────────────────

async function assistInit() {
  // Bind input enter — Ctrl+Enter = continue, Enter = new
  const input = document.getElementById('assist-input');
  if (input) {
    input.addEventListener('keydown', function(e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        assistSend(e.ctrlKey || e.metaKey);  // Ctrl/Cmd+Enter = continue
      }
    });
  }

  // Continue button visibility — зависит от localStorage
  _updateContinueBtn();

  // Init hide-event-kind checkboxes + cache из server settings — должно
  // завершиться ДО _restoreChatHistory чтобы скрытые cards не появлялись
  // на первом рендере.
  try { await _initHideEventCheckboxes(); } catch (e) { /* silent */ }

  // Restore chat history from server (async fetch)
  await _restoreChatHistory();

  // Status on load
  assistRefreshStatus();

  // Show morning briefing if first open after 6 AM.
  // Дедуп в тот же день делает сервер (chat_history._dedup_morning), так
  // что дополнительный localStorage-флаг не нужен — он остался как
  // cheap cache чтобы не делать лишний /assist/morning запрос.
  const now = new Date();
  const hour = now.getHours();
  const lastBriefing = localStorage.getItem('assist-last-briefing');
  const today = now.toISOString().slice(0, 10);
  if (hour >= 5 && lastBriefing !== today) {
    setTimeout(() => {
      assistMorningBriefing();
      localStorage.setItem('assist-last-briefing', today);
    }, 800);
  }

  // Start alert polling
  assistStartAlertPolling();

  // Start neurochem polling (v5d panel)
  assistStartNeurochemPolling();

}

// ── Activity bar: см. static/js/activity.js
//   activityRefresh / activityStartClick / activityNextClick /
//   activitySubmitInput / activityStopClick / activityRenderTimeline /
//   activityRenderHistory / activityShowEditPopup / activityInit / etc.

// ── Manual mode selector + aperture slider: см. static/js/header.js
//   _forcedMode / _modesCache / _loadModes / _setForcedMode /
//   toggleModeMenu / closeModeMenu / _modeMenuOutsideClick / _modeMenuEsc /
//   _initModes / _apertureLabel / apertureInlineSlide / apertureInlineSave /
//   _apertureInlineInit

// ── Step-deeper actions (power-user operations прямо из чата) ────────
// Каждое assistant-message получает toolbar с 5 операциями: Elaborate,
// SmartDC (сомнение), Pump (мост), Think more, Open-in-Graph. Таргет —
// последние N нод в графе (те что были созданы последним /assist call'ом
// или наибольшие по id).

// Step-deeper actions для ассистент-сообщений. Раньше была горизонтальная
// панель 5 кнопок под каждой карточкой — оверкилл. Теперь одна «⋯» в
// верхнем правом углу, по клику — меню с действиями.
const _STEP_ACTIONS = [
  {act: 'elaborate', label: '🔬 Углубить', desc: 'LLM углубит последнюю мысль → evidence'},
  {act: 'smartdc',   label: '⚖ Сомнение',  desc: 'Pro vs contra + синтез'},
  {act: 'pump',      label: '🔀 Мост',     desc: 'Найти скрытую ось между двумя далёкими нодами'},
  {act: 'more',      label: '➕ Ещё',      desc: 'Сгенерировать N идей на ту же тему'},
  {act: 'graph',     label: '🕸 Graph',    desc: 'Открыть граф в Lab'},
];

function assistAttachStepActions(cardDiv) {
  if (!cardDiv || cardDiv.dataset.stepAttached) return;
  cardDiv.dataset.stepAttached = '1';
  cardDiv.classList.add('has-step-actions');

  const wrap = document.createElement('div');
  wrap.className = 'msg-step-wrap';

  const toggle = document.createElement('button');
  toggle.className = 'msg-step-toggle';
  toggle.setAttribute('aria-label', 'Действия над сообщением');
  toggle.title = 'Углубить / Сомнение / Мост / Ещё / Graph';
  toggle.textContent = '⋯';

  const menu = document.createElement('div');
  menu.className = 'msg-step-menu';
  menu.innerHTML = _STEP_ACTIONS.map(a => `
    <button class="msg-step-item" data-act="${a.act}">
      <span class="msi-label">${_esc(a.label)}</span>
      <span class="msi-desc">${_esc(a.desc)}</span>
    </button>
  `).join('');

  const close = () => { menu.classList.remove('open'); };
  const onOutside = (ev) => {
    if (!wrap.contains(ev.target)) { close(); document.removeEventListener('click', onOutside, true); }
  };

  const positionMenu = () => {
    // Fixed позиционирование — сообщения узкие, absolute-menu внутри
    // wrap вылезал бы за левый край viewport. Считаем координаты
    // относительно toggle и clamp'им в пределы экрана.
    const tr = toggle.getBoundingClientRect();
    const margin = 8;
    const menuW = 240;
    let left = tr.right - menuW;              // правый край меню = правый край toggle
    left = Math.max(margin, Math.min(left, window.innerWidth - menuW - margin));
    menu.style.position = 'fixed';
    menu.style.top = (tr.bottom + 4) + 'px';
    menu.style.left = left + 'px';
    menu.style.right = 'auto';
  };

  toggle.addEventListener('click', (ev) => {
    ev.stopPropagation();
    const willOpen = !menu.classList.contains('open');
    // закрыть другие открытые
    document.querySelectorAll('.msg-step-menu.open').forEach(m => m.classList.remove('open'));
    if (willOpen) {
      positionMenu();
      menu.classList.add('open');
      setTimeout(() => document.addEventListener('click', onOutside, true), 0);
    }
  });

  menu.querySelectorAll('.msg-step-item').forEach(b => {
    b.addEventListener('click', (ev) => {
      ev.stopPropagation();
      close();
      stepAction(b.dataset.act, b);
    });
  });

  wrap.appendChild(toggle);
  wrap.appendChild(menu);
  cardDiv.appendChild(wrap);
}

async function stepAction(action, btn) {
  if (action === 'graph') {
    window.location.href = '/lab';
    return;
  }
  if (btn) { btn.disabled = true; btn.classList.add('busy'); }
  try {
    // Получить текущие ноды
    const g = await (await fetch('/graph/recalc', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}'
    })).json();
    const nodes = g.nodes || [];
    if (!nodes.length) {
      assistAddMsg('system', '⚠ Нет нод в графе — сначала задай вопрос Baddle.');
      return;
    }
    // Последняя нода — обычно самая свежая
    const lastIdx = nodes[nodes.length - 1].id;
    const lastText = (nodes[nodes.length - 1].text || '').slice(0, 50);
    const lang = (document.getElementById('lang-select') || {}).value || 'ru';

    let endpoint, body, label;
    if (action === 'elaborate') {
      endpoint = '/graph/elaborate';
      body = { index: lastIdx, n: 3, lang };
      label = 'Углубить';
    } else if (action === 'smartdc') {
      endpoint = '/graph/smartdc';
      body = { index: lastIdx, lang };
      label = 'Сомнение (SmartDC)';
    } else if (action === 'pump') {
      endpoint = '/graph/pump';
      body = { max_iterations: 2, save: true, lang };
      label = 'Мост';
    } else if (action === 'more') {
      endpoint = '/graph/think';
      const topic = (g.meta && g.meta.topic) || lastText || 'thought';
      body = { topic, n: 3, lang };
      label = 'Ещё идеи';
    } else {
      return;
    }

    // Добавим заглушку-сообщение пока ждём
    const pendingMsg = assistAddMsg('assistant', `⋯ ${label} …`, { mode_name: label });
    const r = await fetch(endpoint, {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    // Replace pending
    if (pendingMsg) pendingMsg.remove();

    // Извлечь результат
    let summary = '';
    let cards = [];
    if (d.error) {
      summary = 'Ошибка: ' + d.error;
    } else if (action === 'elaborate' && d.nodes) {
      const addedCount = (d.nodes || []).filter(n => (n.topic || '') && n.id > lastIdx).length;
      summary = `➕ Добавлено ${addedCount} углублений к «${lastText}»`;
    } else if (action === 'smartdc' && d.result) {
      const res = d.result;
      cards.push({
        type: 'dialectic',
        thesis: res.thesis || res.for || '—',
        antithesis: res.antithesis || res.against || '—',
        synthesis: res.synthesis || '',
        confidence_thesis: res.confidence_thesis,
        confidence_anti: res.confidence_anti,
      });
      summary = '⚖ SmartDC: pro / contra / синтез';
    } else if (action === 'pump' && d.all_bridges && d.all_bridges.length) {
      const b = d.all_bridges[0];
      summary = `🔀 Мост найден: «${(b.text || '').slice(0, 120)}» (quality ${Math.round((b.quality || 0) * 100)}%)`;
    } else if (action === 'more' && d.nodes) {
      const n = Math.max(0, (d.nodes.length || 0) - nodes.length);
      summary = `➕ Сгенерировано ${n} новых идей. Открой 🕸 Graph чтобы посмотреть.`;
    } else {
      summary = 'Готово. Открой 🕸 Graph чтобы увидеть изменения.';
    }
    const m = assistAddMsg('assistant', summary, { mode_name: label });
    if (cards.length) {
      const container = document.getElementById('assist-messages');
      cards.forEach(c => {
        const el = assistRenderCard(c);
        container.appendChild(el);
        _chatStorePush({ kind: 'card', card: c });
      });
      container.scrollTop = container.scrollHeight;
    }
  } catch (e) {
    assistAddMsg('system', 'Ошибка step: ' + e.message);
  } finally {
    if (btn) { btn.disabled = false; btn.classList.remove('busy'); }
  }
}

// ── Chat commands dropdown: см. static/js/chat-commands.js
//   _CHAT_COMMANDS / _renderCmdMenu / _applyChatCommand / toggleCmdMenu /
//   closeCmdMenu / _cmdMenuOutsideClick / _cmdMenuEscHandler

// ── Sub-tabs навигация: см. static/js/sub-tabs.js
//   _baddleSub / _chatUnread / setBaddleSub / _incrChatUnread / _initSubtabs

// Auto-init when DOM ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', function () {
    assistInit(); activityInit(); _initSubtabs(); _initModes(); _apertureInlineInit();
  });
} else {
  assistInit(); activityInit(); _initSubtabs(); _initModes(); _apertureInlineInit();
}



