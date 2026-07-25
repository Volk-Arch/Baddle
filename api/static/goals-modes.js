async function loadBriefing() {
  try {
    const r = await fetch('/api/briefing/morning');
    renderBriefing(await r.json());
  } catch (e) { console.error(e); }
}

function renderBriefing(d) {
  const txt = document.getElementById('briefing-text');
  const regimeEl = document.getElementById('briefing-regime');
  if (!txt) return;
  txt.textContent = (d && d.text) || '—';
  txt.classList.toggle('muted', !d || !d.text);
  if (regimeEl) {
    regimeEl.textContent = d
      ? `${d.regime}${d.skip ? ' · отдых' : ''}` : '—';
  }
}

// Tool catalog (Phase 3f) — utility tools only (search_memory / schedule
// _reminder). Mode-tools (11 thinking modes) live в #modes-list with
// the form-driven entry point. Click chip → prefill keyword-prefix +
// focus chat input. intent_router still auto-routes on free-form text.
async function loadTools() {
  try {
    const r = await fetch('/api/tools');
    const tools = ((await r.json()).tools || []).filter(t => !t.mode_id);
    const list = document.getElementById('tools-list');
    if (!list) return;
    list.innerHTML = tools.map(t => {
      const trigger = (t.keywords && t.keywords[0]) || t.label.toLowerCase();
      // strip leading emoji/symbols from the label — they render крив on Windows (п3)
      const cleanLabel = t.label.replace(/[\p{Extended_Pictographic}\u{2190}-\u{21FF}\u{2B00}-\u{2BFF}\u{25A0}-\u{25FF}\u{2300}-\u{23FF}]/gu, '').trim();
      return `<li class="tool-chip" data-trigger="${escapeHtml(trigger)}"
                  title="${escapeHtml(t.description)}">${escapeHtml(cleanLabel)}</li>`;
    }).join('');
    list.querySelectorAll('.tool-chip').forEach(el => {
      el.addEventListener('click', () => {
        const input = document.getElementById('chat-input');
        if (!input) return;
        const trigger = el.getAttribute('data-trigger') || '';
        input.value = (trigger ? trigger + ' ' : '');
        input.focus();
      });
    });
  } catch (e) { console.error(e); }
}

// ── V1-port thinking modes — chips + dynamic form + auto-detect banner ──

let _modesCache = null;  // {id: mode_descriptor} lookup

async function loadModes() {
  try {
    const r = await fetch('/api/modes');
    const modes = (await r.json()).modes || [];
    _modesCache = Object.fromEntries(modes.map(m => [m.id, m]));
    const list = document.getElementById('modes-list');
    if (!list) return;
    list.innerHTML = modes.map(m => {
      return `<li class="tool-chip mode-chip" data-mode="${escapeHtml(m.id)}"
                  title="${escapeHtml(m.description)}">${escapeHtml(m.label)}</li>`;
    }).join('');
    list.querySelectorAll('.mode-chip').forEach(el => {
      el.addEventListener('click', () => {
        const dd = document.getElementById('modes-dropdown');
        if (dd) dd.hidden = true;  // close dropdown, open the form modal
        openModeForm(el.getAttribute('data-mode'), {});
      });
    });
  } catch (e) { console.error('loadModes', e); }
}

// ── Modes modal — V1-style всплывашка (Igor pt #10) ────────────────────

function openModesModal() {
  const modal = document.getElementById('modes-modal');
  if (!modal) return;
  modal.removeAttribute('hidden');
  // Reset к chip list state — form hidden when modal first opens
  const form = document.getElementById('mode-form');
  if (form) form.hidden = true;
}

function closeModesModal() {
  const modal = document.getElementById('modes-modal');
  if (modal) modal.setAttribute('hidden', '');
}

function openModeForm(modeId, prefilledArgs) {
  const mode = _modesCache && _modesCache[modeId];
  if (!mode) return;
  // Ensure modal open — form lives inside modes-modal now (was в
  // collapsible details panel pre-2026-05-18 V1-style modal redesign).
  openModesModal();
  const form = document.getElementById('mode-form');
  const title = document.getElementById('mode-form-title');
  const intro = document.getElementById('mode-form-intro');
  const fields = document.getElementById('mode-form-fields');
  const status = document.getElementById('mode-form-status');
  if (!form || !title || !intro || !fields || !status) return;
  title.textContent = mode.label;
  intro.textContent = mode.intro || mode.description || '';
  status.textContent = '';
  status.className = 'muted mode-form-status';
  // Build fields per args_schema
  fields.innerHTML = (mode.args_schema || []).map(spec => {
    const reqMark = spec.required ? ' <span class="req">*</span>' : '';
    const id = `mf-${mode.id}-${spec.name}`;
    let inputHtml = '';
    const prefill = prefilledArgs && prefilledArgs[spec.name];
    if (spec.type === 'textarea' || spec.type === 'list') {
      const val = Array.isArray(prefill) ? prefill.join('\n') : (prefill || '');
      const ph = spec.type === 'list'
        ? (spec.placeholder + ' (по одному в строке)') : spec.placeholder;
      inputHtml = `<textarea id="${id}" data-name="${escapeHtml(spec.name)}"
                            data-type="${spec.type}"
                            placeholder="${escapeHtml(ph || '')}">${escapeHtml(val)}</textarea>`;
    } else if (spec.type === 'number') {
      const val = (prefill != null) ? prefill : (spec.default != null ? spec.default : '');
      const min = spec.min_value != null ? ` min="${spec.min_value}"` : '';
      const max = spec.max_value != null ? ` max="${spec.max_value}"` : '';
      inputHtml = `<input type="number" id="${id}" data-name="${escapeHtml(spec.name)}"
                          data-type="number" value="${escapeHtml(String(val))}"
                          placeholder="${escapeHtml(spec.placeholder || '')}"${min}${max}>`;
    } else {
      const val = prefill || '';
      inputHtml = `<input type="text" id="${id}" data-name="${escapeHtml(spec.name)}"
                          data-type="${spec.type}" value="${escapeHtml(val)}"
                          placeholder="${escapeHtml(spec.placeholder || '')}">`;
    }
    return `<div class="mode-form-field">
              <label for="${id}">${escapeHtml(spec.label)}${reqMark}</label>
              ${inputHtml}
            </div>`;
  }).join('');
  form.hidden = false;
  form.dataset.modeId = mode.id;
  // Focus first field
  const firstInput = fields.querySelector('input, textarea');
  if (firstInput) firstInput.focus();
}

function closeModeForm() {
  const form = document.getElementById('mode-form');
  if (form) {
    form.hidden = true;
    form.dataset.modeId = '';
  }
}

function collectModeArgs(modeId) {
  const mode = _modesCache && _modesCache[modeId];
  if (!mode) return {};
  const args = {};
  const fields = document.querySelectorAll('#mode-form-fields [data-name]');
  fields.forEach(el => {
    const name = el.getAttribute('data-name');
    const type = el.getAttribute('data-type');
    const raw = (el.value || '').trim();
    if (!raw) return;
    if (type === 'list') {
      const items = raw.split('\n').map(s => s.trim()).filter(Boolean);
      if (items.length) args[name] = items;
    } else if (type === 'number') {
      const v = parseFloat(raw);
      if (Number.isFinite(v)) args[name] = v;
    } else {
      args[name] = raw;
    }
  });
  return args;
}

async function submitModeForm() {
  const form = document.getElementById('mode-form');
  const status = document.getElementById('mode-form-status');
  if (!form || !status) return;
  const modeId = form.dataset.modeId;
  if (!modeId) return;
  const args = collectModeArgs(modeId);
  // Client-side validation — required fields filled, list fields meet
  // min_items. Mirrors server's missing_required_fields() check; gives
  // immediate feedback before burning an LLM call.
  const mode = _modesCache && _modesCache[modeId];
  if (mode) {
    const missing = [];
    for (const spec of (mode.args_schema || [])) {
      if (!spec.required) continue;
      const v = args[spec.name];
      if (v == null || (typeof v === 'string' && !v.trim())) {
        missing.push(spec.label);
        continue;
      }
      if (Array.isArray(v)) {
        const minItems = spec.min_items || 1;
        const nonEmpty = v.filter(x => x && String(x).trim());
        if (nonEmpty.length < minItems) {
          missing.push(`${spec.label} (≥${minItems})`);
        }
      }
    }
    if (missing.length > 0) {
      status.textContent = `⚠ заполни: ${missing.join(', ')}`;
      status.className = 'muted mode-form-status is-error';
      return;
    }
  }
  status.textContent = '◊ substrate converges...';
  status.className = 'muted mode-form-status is-running';
  try {
    const r = await fetch('/api/think', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({mode_id: modeId, args, max_iter: 50}),
    });
    const j = await r.json();
    if (!r.ok || j.error) {
      status.textContent = '⚠ ' + (j.error || `${r.status} ${r.statusText}`);
      status.className = 'muted mode-form-status is-error';
      return;
    }
    status.textContent = `◊ ${_modesCache[modeId].label} · ${j.iterations} iter · ${j.stop_reason}`;
    status.className = 'muted mode-form-status';
    appendThinkResultToChat(modeId, j);  // instant feedback
    closeModeForm();
    closeModesModal();  // return user к chat after successful fire
    // Refresh chat-thread от server side (canonical baddle_response node
    // created by /api/think persistence) — replaces the instant DOM bubble.
    try { loadChatThread(); } catch (e) {}
  } catch (e) {
    status.textContent = '⚠ ' + (e && e.message || String(e));
    status.className = 'muted mode-form-status is-error';
  }
}

function appendThinkResultToChat(modeId, result) {
  const thread = document.getElementById('chat-thread');
  if (!thread) return;
  const mode = _modesCache && _modesCache[modeId];
  const label = (mode && mode.label) || modeId;
  const header = `◊ ${label} · ${result.iterations} iter · stop:${result.stop_reason} · conf:${result.avg_confidence}`;
  const div = document.createElement('div');
  div.className = 'chat-msg chat-msg-baddle';
  div.innerHTML = `<div class="chat-msg-header">${escapeHtml(header)}</div>
                   <div class="chat-msg-body">${escapeHtml(result.final_text || '')}</div>`;
  thread.appendChild(div);
  thread.scrollTop = thread.scrollHeight;
}

// Form action wiring
document.addEventListener('DOMContentLoaded', () => {
  const submitBtn = document.getElementById('mode-form-submit');
  const cancelBtn = document.getElementById('mode-form-cancel');
  const closeBtn = document.getElementById('mode-form-close');
  if (submitBtn) submitBtn.addEventListener('click', submitModeForm);
  if (cancelBtn) cancelBtn.addEventListener('click', () => {
    closeModeForm();
    closeModesModal();  // cancel goes ALL the way out
  });
  if (closeBtn) closeBtn.addEventListener('click', closeModeForm);  // back к chip list
  // Modal open/close wiring
  const trigger = document.getElementById('modes-trigger');
  const modalClose = document.getElementById('modes-modal-close');
  // Modes dropdown (Igor pt #10) — кнопка раскрывает меню режимов (V1-style),
  // выбор режима → форма в modes-modal (см. loadModes click handler).
  const modesDropdown = document.getElementById('modes-dropdown');
  if (trigger && modesDropdown) {
    trigger.addEventListener('click', (e) => {
      e.stopPropagation();
      modesDropdown.hidden = !modesDropdown.hidden;
    });
    document.addEventListener('click', (e) => {
      if (!modesDropdown.hidden && !modesDropdown.contains(e.target) && e.target !== trigger) {
        modesDropdown.hidden = true;
      }
    });
  }
  if (modalClose) modalClose.addEventListener('click', closeModesModal);
  // Click backdrop к close
  const modalBackdrop = document.querySelector('#modes-modal .modal-backdrop');
  if (modalBackdrop) modalBackdrop.addEventListener('click', closeModesModal);
  // Auto-detection banner wiring — buttons created в HTML, just bind handlers
  const confirmBtn = document.getElementById('mode-detect-confirm');
  const editBtn = document.getElementById('mode-detect-edit');
  const banCancelBtn = document.getElementById('mode-detect-cancel');
  if (confirmBtn) confirmBtn.addEventListener('click', confirmDetectedMode);
  if (editBtn) editBtn.addEventListener('click', editDetectedMode);
  if (banCancelBtn) banCancelBtn.addEventListener('click', cancelDetectedMode);
});

// ── Auto-detection banner state ─────────────────────────────────────────

let _pendingDetect = null;  // {text, mode_id, args, args_schema, label, intro}

function showDetectBanner(intent) {
  const banner = document.getElementById('mode-detect-banner');
  const modeEl = document.getElementById('mode-detect-mode');
  const argsEl = document.getElementById('mode-detect-args');
  const confirmBtn = document.getElementById('mode-detect-confirm');
  const editBtn = document.getElementById('mode-detect-edit');
  if (!banner || !modeEl || !argsEl) return;
  _pendingDetect = intent;
  modeEl.textContent = intent.label || intent.mode_id;
  // Compact args preview
  const argParts = [];
  for (const k of Object.keys(intent.args || {})) {
    const v = intent.args[k];
    if (Array.isArray(v)) argParts.push(`${k}=[${v.length}]`);
    else if (typeof v === 'string' && v) argParts.push(`${k}: ${v.slice(0, 40)}${v.length > 40 ? '...' : ''}`);
  }
  // Ask-when-uncertain — surface missing required fields (substrate
  // refuses к fire с insufficient input; user fills via form).
  const missing = intent.missing_required || [];
  if (missing.length > 0) {
    argsEl.textContent = `· не хватает: ${missing.join(', ')}`;
    if (confirmBtn) {
      confirmBtn.textContent = 'Заполнить';
      confirmBtn.dataset.needsFill = '1';
    }
    if (editBtn) editBtn.hidden = true;  // form is the only path
  } else {
    argsEl.textContent = argParts.length ? '· ' + argParts.join(' · ') : '';
    if (confirmBtn) {
      confirmBtn.textContent = 'Запустить';
      confirmBtn.dataset.needsFill = '0';
    }
    if (editBtn) editBtn.hidden = false;
  }
  banner.hidden = false;
}

function hideDetectBanner() {
  const banner = document.getElementById('mode-detect-banner');
  if (banner) banner.hidden = true;
  _pendingDetect = null;
}

async function confirmDetectedMode() {
  if (!_pendingDetect) return;
  // Ask-when-uncertain — если required fields missing, hijack confirm
  // к open the form instead of firing с garbage args.
  const confirmBtn = document.getElementById('mode-detect-confirm');
  if (confirmBtn && confirmBtn.dataset.needsFill === '1') {
    editDetectedMode();
    return;
  }
  const {mode_id, args} = _pendingDetect;
  hideDetectBanner();
  // Fire /api/think directly with extracted args
  const status = document.getElementById('mode-form-status');
  try {
    const r = await fetch('/api/think', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({mode_id, args, max_iter: 50}),
    });
    const j = await r.json();
    if (r.ok && !j.error) {
      appendThinkResultToChat(mode_id, j);
      try { loadChatThread(); } catch (e) {}
    } else if (status) {
      status.textContent = '⚠ ' + (j.error || r.statusText);
      status.className = 'muted mode-form-status is-error';
    }
  } catch (e) { console.error('confirmDetectedMode', e); }
}

function editDetectedMode() {
  if (!_pendingDetect) return;
  const {mode_id, args} = _pendingDetect;
  hideDetectBanner();
  openModeForm(mode_id, args);
}

function cancelDetectedMode() {
  if (!_pendingDetect) return;
  const text = _pendingDetect.text;
  hideDetectBanner();
  // Fire plain chat — pass prefer_chat to skip server-side mode auto-route
  sendChat(text, {preferChat: true});
}

// Called BEFORE sendChat в chat-form submit. Returns true if banner shown
// (and submit should defer); false if no detect (proceed normal sendChat).
async function maybeShowModeDetectBanner(text) {
  try {
    const r = await fetch('/api/intent', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text}),
    });
    const j = await r.json();
    if (j && j.mode_id) {
      showDetectBanner({...j, text});
      return true;
    }
  } catch (e) { /* fall through к plain chat */ }
  return false;
}

function renderGoals(goals) {
  const meta = document.getElementById('goals-meta');
  const histList = document.getElementById('goals-history-list');
  const histMeta = document.getElementById('goals-history-meta');
  const histDetails = document.getElementById('goals-history');
  const _closedAt = (g) => {
    const raw = g.done_ts || g.missed_ts;
    if (!raw) return 0;
    return typeof raw === 'string' ? Date.parse(raw) : raw * 1000;
  };
  // Substrate's own goals render in their own lane (renderSelfGoals) — keep
  // them out of the user's 3 sections + history.
  renderSelfGoals(goals.filter(g => g.origin === 'substrate'));
  const userGoals = goals.filter(g => g.origin !== 'substrate');
  const active = userGoals.filter(g => g.status === 'active');
  const history = userGoals
    .filter(g => g.status === 'done' || g.status === 'missed')
    .sort((a, b) => _closedAt(b) - _closedAt(a));

  // Split active by kind → 3 lists. Missing kind = oneshot (back-compat).
  const _kindOf = g => g.kind || 'oneshot';
  const sections = {
    oneshot: {el: document.getElementById('goals-list'), empty: '(нет активных целей)'},
    recurring: {el: document.getElementById('recurring-list'), empty: '(нет привычек)'},
    constraint: {el: document.getElementById('constraint-list'), empty: '(нет ограничений)'},
  };
  for (const [kind, sec] of Object.entries(sections)) {
    if (!sec.el) continue;
    const items = active.filter(g => _kindOf(g) === kind);
    sec.el.innerHTML = '';
    if (!items.length) {
      sec.el.innerHTML = `<li class="muted" style="padding:6px">${sec.empty}</li>`;
    } else {
      for (const g of items) sec.el.appendChild(_renderGoalRow(g, true));
    }
  }
  if (meta) meta.textContent = active.length ? `(${active.length} active)` : '';

  // Wire all action buttons across the 3 lists.
  document.querySelectorAll('#goals-panel [data-goal-action]').forEach(btn => {
    btn.addEventListener('click', () => handleGoalAction(
      btn.dataset.goalAction, parseInt(btn.dataset.id, 10),
    ));
  });

  if (histDetails) {
    if (!history.length) {
      histDetails.setAttribute('hidden', '');
    } else {
      histDetails.removeAttribute('hidden');
      if (histMeta) histMeta.textContent = `(${history.length})`;
      histList.innerHTML = '';
      for (const g of history.slice(0, 50)) {
        histList.appendChild(_renderGoalRow(g, false));
      }
    }
  }
}

function _renderGoalRow(g, withActions) {
  const li = document.createElement('li');
  li.className = `goal-item goal-${g.status}`;
  const belief = g.belief || {mean: 0.5};
  const pct = Math.round(belief.mean * 100);
  const barColor = belief.mean > 0.5 ? 'var(--accent)' : 'var(--danger, #e57)';
  const closedRaw = g.done_ts || g.missed_ts;
  let closedStr = '';
  if (closedRaw) {
    const ms = typeof closedRaw === 'string' ? Date.parse(closedRaw) : closedRaw * 1000;
    if (isFinite(ms)) closedStr = `· ${new Date(ms).toLocaleString()}`;
  } else if (g.deadline_ts) {
    closedStr = `· deadline ${new Date(g.deadline_ts * 1000).toLocaleString()}`;
  }
  const statusIcon = g.status === 'done' ? '✓' : g.status === 'missed' ? '✕' : '◯';
  // Capacity verdict badge — active goals only (g.capacity from API)
  let capBadge = '';
  if (g.capacity) {
    capBadge = g.capacity.ok
      ? '<span class="cap-badge cap-ok" title="ёмкости хватает">∋ ok</span>'
      : `<span class="cap-badge cap-block" title="перегруз по контуру ${g.capacity.blocking_contour}">⚠ ${g.capacity.blocking_contour}</span>`;
  }
  // Cognitive strain warning — substrate-aware pre-start signal
  // (V1 task_state_match.py port, 2026-05-15). Surfaces когда task ×
  // state mismatch severity above threshold.
  let strainBadge = '';
  if (g.capacity && g.capacity.strain && g.capacity.strain.warn) {
    const s = g.capacity.strain;
    const reasonsText = (s.reasons || []).join('; ');
    strainBadge = `<span class="cap-badge strain-warn" title="${escapeHtml(reasonsText)}">⚡ strain ${s.severity.toFixed(2)}</span>`;
  }
  // Compact meta — status tag · prediction · capacity · deadline. α/β
  // Bayesian internals dropped (low-signal noise; live в belief.alpha
  // tooltip on prediction%).
  const beliefTooltip = `α=${(belief.alpha||0).toFixed(0)}/β=${(belief.beta||0).toFixed(0)}`;
  const metaLine = [
    `<span class="status-tag ${g.status}">${statusIcon} ${g.status}</span>`,
    `<span title="${beliefTooltip}">${pct}%</span>`,
    capBadge,
    strainBadge,
    closedStr,
  ].filter(Boolean).join(' · ');
  // Power cost bar — 3 contour tracks (phys / affect / cogload), Phase 3e
  const cost = g.cost || {phys: 0, affect: 0, cogload: 0};
  const contourBar = `<div class="contour-bar">${
    ['phys', 'affect', 'cogload'].map(c =>
      `<div class="contour-track" title="${c} cost ${Math.round((cost[c]||0)*100)}%">` +
      `<div class="contour-fill contour-${c}" style="width:${Math.round((cost[c]||0)*100)}%"></div>` +
      `</div>`
    ).join('')
  }</div>`;
  const kind = g.kind || 'oneshot';
  // Kind-specific count badge appended к meta line.
  let kindBadge = '';
  if (kind === 'recurring') {
    const n = g.instance_count || 0;
    const sched = g.schedule ? ` · ${escapeHtml(g.schedule)}` : '';
    kindBadge = `<span class="goal-kind-badge kind-recurring" title="выполнено раз">♻ ${n}${sched}</span>`;
  } else if (kind === 'constraint') {
    const n = g.violation_count || 0;
    const pol = g.polarity === 'prefer' ? 'придерж.' : 'избегать';
    kindBadge = `<span class="goal-kind-badge kind-constraint" title="нарушений: ${n} · ${pol}">⛔ ${n}</span>`;
  }
  const fullMeta = kindBadge ? `${metaLine} · ${kindBadge}` : metaLine;
  const actions = [];
  if (withActions && g.status === 'active') {
    if (kind === 'recurring') {
      actions.push(`<button class="btn-positive" data-goal-action="instance" data-id="${g.id}" title="отметить выполнение">✓ выполнил</button>`);
      actions.push(`<button class="btn-danger" data-goal-action="miss" data-id="${g.id}" title="забросить привычку">✕</button>`);
    } else if (kind === 'constraint') {
      actions.push(`<button class="btn-danger" data-goal-action="violation" data-id="${g.id}" title="отметить нарушение">нарушил</button>`);
      actions.push(`<button data-goal-action="miss" data-id="${g.id}" title="снять ограничение">✕</button>`);
    } else {
      actions.push(`<button class="btn-positive" data-goal-action="complete" data-id="${g.id}">✓</button>`);
      actions.push(`<button class="btn-danger" data-goal-action="miss" data-id="${g.id}">✕</button>`);
    }
  }
  // Constraints don't carry meaningful Power cost — skip contour bar.
  const showContour = kind !== 'constraint';
  li.innerHTML = `
    <div class="gt-text">
      <span class="gt-title">${escapeHtml(g.text)}</span>
      <div class="goal-bar" style="background:linear-gradient(to right, ${barColor} ${pct}%, var(--surface-2, #222) ${pct}%);height:3px;border-radius:2px;margin-top:3px"></div>
      ${showContour ? contourBar : ''}
      <span class="gt-meta">${fullMeta}</span>
    </div>
    <div class="gt-actions">${actions.join('')}</div>`;
  return li;
}

// ── Substrate's own goals — «Цели baddle» lane ────────────────────────────
// Substrate sets + resolves these itself (process/self_goals). Not user-
// actionable: no buttons, no capacity badge. Reuses .goal-item styling.

const SELF_GOAL_KIND_RU = {
  recovery: { emoji: '🩹', label: 'восстановление' },
  arc: { emoji: '🌿', label: 'рост' },
  ride: { emoji: '🏎', label: 'покататься' },
  radio: { emoji: '📻', label: 'послушать' },
  write: { emoji: '✍', label: 'записать мысль' },
};
const SELF_GOAL_ATTRIB_RU = {
  neglect: 'давно не общались',
  depletion: 'нет сил',
  low_valence: 'тяжёлый период',
};

function renderSelfGoals(selfGoals) {
  const list = document.getElementById('self-goals-list');
  const meta = document.getElementById('self-goals-meta');
  if (!list) return;
  const active = selfGoals.filter(g => g.status === 'active');
  const _closedMs = g => {
    const raw = g.done_ts || g.missed_ts;
    if (!raw) return 0;
    return typeof raw === 'string' ? Date.parse(raw) : raw * 1000;
  };
  const resolved = selfGoals
    .filter(g => g.status === 'done' || g.status === 'missed')
    .sort((a, b) => _closedMs(b) - _closedMs(a))
    .slice(0, 3);
  list.innerHTML = '';
  if (!active.length && !resolved.length) {
    list.innerHTML = '<li class="muted" style="padding:6px">baddle пока не ставил себе целей</li>';
  } else {
    for (const g of active) list.appendChild(_renderSelfGoalRow(g, false));
    for (const g of resolved) list.appendChild(_renderSelfGoalRow(g, true));
  }
  if (meta) meta.textContent = active.length ? `(${active.length})` : '';
  // Reveal the panel only when baddle has goals to show (hidden by default —
  // empty baddle-life sections stay out of the «космически просто» tab).
  const panel = document.getElementById('self-goals-panel');
  if (panel) panel.hidden = !(active.length || resolved.length);
}

function _renderSelfGoalRow(g, faded) {
  const li = document.createElement('li');
  li.className = `goal-item goal-${g.status}`;
  if (faded) li.style.opacity = '0.5';
  const k = SELF_GOAL_KIND_RU[g.self_goal_kind] || { emoji: '◊', label: g.self_goal_kind || '' };
  const belief = g.belief || { mean: 0.5 };
  const pct = Math.round(belief.mean * 100);
  const barColor = belief.mean > 0.5 ? 'var(--accent)' : 'var(--danger, #e57)';
  const statusIcon = g.status === 'done' ? '✓' : g.status === 'missed' ? '✕' : '◯';
  const metaBits = [`${k.emoji} ${k.label}`];
  const attrib = g.attribution ? (SELF_GOAL_ATTRIB_RU[g.attribution] || g.attribution) : '';
  if (attrib) metaBits.push(attrib);
  if (g.status === 'active') {
    metaBits.push(`вера ${pct}%`);
  } else {
    metaBits.push(g.status === 'done' ? 'справился' : 'не вышло');
  }
  const showBar = g.status === 'active';
  li.innerHTML = `
    <div class="gt-text">
      <span class="gt-title">${statusIcon} ${escapeHtml(g.text)}</span>
      ${showBar ? `<div class="goal-bar" style="background:linear-gradient(to right, ${barColor} ${pct}%, var(--surface-2, #222) ${pct}%);height:3px;border-radius:2px;margin-top:3px"></div>` : ''}
      <span class="gt-meta">${metaBits.join(' · ')}</span>
    </div>`;
  return li;
}

// ── Change-log — baddle's lived life (read-only; /api/goals/changelog) ──────
async function loadChangelog() {
  try {
    const r = await fetch('/api/goals/changelog?limit=30');
    renderChangelog((await r.json()).entries || []);
  } catch (e) { /* quiet — the change-log is non-critical */ }
}

function _clRel(ts) {
  if (!ts) return '';
  const s = Math.max(0, (Date.now() - ts * 1000) / 1000);
  if (s < 60) return 'только что';
  if (s < 3600) return `${Math.floor(s / 60)} мин назад`;
  if (s < 86400) return `${Math.floor(s / 3600)} ч назад`;
  return `${Math.floor(s / 86400)} дн назад`;
}

function renderChangelog(entries) {
  const list = document.getElementById('changelog-list');
  const meta = document.getElementById('changelog-meta');
  if (!list) return;
  const panel = document.getElementById('changelog-panel');
  if (panel) panel.hidden = !entries.length;   // reveal only when there's a life to show
  list.innerHTML = '';
  if (!entries.length) {
    list.innerHTML = '<li class="muted" style="padding:6px">baddle ещё ничего не делал</li>';
    if (meta) meta.textContent = '';
    return;
  }
  for (const e of entries) {
    const li = document.createElement('li');
    li.style.cssText = 'display:flex;gap:6px;align-items:baseline;padding:3px 4px';
    li.innerHTML =
      `<span style="color:#22d3ee">${escapeHtml(e.icon || '◊')}</span>`
      + `<span style="flex:1">${escapeHtml(e.text || '')}</span>`
      + `<span class="muted" style="font-size:11px;white-space:nowrap">${escapeHtml(_clRel(e.ts))}</span>`;
    list.appendChild(li);
  }
  if (meta) meta.textContent = `(${entries.length})`;
}

// ── Substrate's own week — multi-day inner trajectory + lived-life overlay
const OWNWEEK_LIFE = {
  self_goal_set: '🎯 цель',
  self_goal_resolved: '✓ закрыл',
  mood_recovery: '💚 восстановление',
  plan_proposed: '📋 план',
  user_action: '→ действие',
  briefing: '🌅 briefing',
  rephrase: '↻ переосмыслил',
};

async function loadOwnWeek() {
  try {
    const [tr, ev] = await Promise.all([
      fetch('/api/substrate/daily-trends?days=7'),
      fetch('/api/events/history?days=7'),
    ]);
    renderOwnWeek((await tr.json()).entries || [], (await ev.json()).entries || []);
  } catch (e) { /* quiet — non-critical */ }
}

function renderOwnWeek(entries, eventDays) {
  const body = document.getElementById('ownweek-body');
  const meta = document.getElementById('ownweek-meta');
  if (!body) return;
  const panel = document.getElementById('ownweek-panel');
  if (panel) panel.hidden = !entries.length;   // reveal only when baddle has lived days
  if (!entries.length) {
    body.innerHTML = '<div class="muted" style="padding:6px">baddle ещё не прожил ни дня</div>';
    if (meta) meta.textContent = '';
    return;
  }
  // Per-day lived-life counts (event_compressor cold tier) keyed by date.
  const lifeByDate = {};
  (eventDays || []).forEach(d => { lifeByDate[d.date] = d.events_by_kind || {}; });
  // Trajectory sparkline (reuse the timeline chart — entries carry their own
  // dates, so pass them as the ordering list too).
  let html = renderChemTrends(entries, entries);
  html += '<ul style="list-style:none;padding:0;margin:6px 0 0">';
  for (const e of entries) {
    const en = Math.round((e.energy_mean ?? 0) * 100);
    const val = (e.valence_mean ?? 0).toFixed(2);
    const done = e.completed_count || 0;
    html += `<li style="display:flex;gap:10px;align-items:baseline;padding:2px 4px;font-size:12px">`
      + `<span class="muted" style="min-width:96px">${escapeHtml(formatDayLabel(e.date))}</span>`
      + `<span style="color:#34d399">⚡ ${en}%</span>`
      + `<span style="color:#22d3ee">☻ ${val}</span>`
      + `<span class="muted">✓ ${done}</span></li>`;
    // Lived-life overlay — what baddle did that day (its goals/recovery/etc.).
    const byKind = lifeByDate[e.date] || {};
    const parts = [];
    for (const [k, label] of Object.entries(OWNWEEK_LIFE)) {
      const n = byKind[k] || 0;
      if (n > 0) parts.push(label + (n > 1 ? ' ' + n : ''));
    }
    if (parts.length) {
      html += `<li style="padding:0 4px 5px 106px;font-size:11px;color:#22d3ee;opacity:0.8">`
        + `${escapeHtml(parts.join(' · '))}</li>`;
    }
  }
  html += '</ul>';
  body.innerHTML = html;
  if (meta) meta.textContent = `(${entries.length}д)`;
}

async function handleGoalAction(action, id) {
  try {
    let url;
    if (action === 'complete') url = `/api/goals/${id}/complete`;
    else if (action === 'miss') url = `/api/goals/${id}/miss`;
    else if (action === 'instance') url = `/api/goals/${id}/instance`;
    else if (action === 'violation') url = `/api/goals/${id}/violation`;
    else return;
    await fetch(url, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({}),
    });
    await loadGoalsTasks();
    await refreshState();  // substrate delta applied — reflect in chips
  } catch (e) { console.error(e); }
}

// ── Workspace drafts (Phase 3d) — substrate suggestions awaiting review ──

async function loadDrafts() {
  try {
    const r = await fetch('/api/workspace/pending');
    renderDrafts((await r.json()).drafts || []);
  } catch (e) { console.error(e); }
}

function renderDrafts(drafts) {
  const panel = document.getElementById('drafts-panel');
  const list = document.getElementById('drafts-list');
  const meta = document.getElementById('drafts-meta');
  if (!panel || !list) return;
  if (!drafts.length) {
    panel.setAttribute('hidden', '');
    list.innerHTML = '';
    return;
  }
  panel.removeAttribute('hidden');
  if (meta) meta.textContent = `(${drafts.length}) — подтверди или отклони`;
  list.innerHTML = '';
  for (const d of drafts) {
    const li = document.createElement('li');
    li.className = 'draft-item';
    const reason = d.reason
      ? `<span class="draft-reason">${escapeHtml(d.reason)}</span>` : '';
    li.innerHTML = `
      <div class="draft-text">
        <span class="draft-title">${escapeHtml(d.text || '')}</span>
        ${reason}
      </div>
      <div class="draft-actions">
        <button class="btn-positive" data-draft-action="commit" data-id="${d.id}" title="Подтвердить — добавить в граф">✓</button>
        <button class="btn-danger" data-draft-action="discard" data-id="${d.id}" title="Отклонить">✕</button>
      </div>`;
    list.appendChild(li);
  }
  list.querySelectorAll('[data-draft-action]').forEach(btn => {
    btn.addEventListener('click', () => handleDraftAction(
      btn.dataset.draftAction, parseInt(btn.dataset.id, 10),
    ));
  });
}

async function handleDraftAction(action, id) {
  try {
    let url;
    if (action === 'commit') url = '/api/workspace/commit';
    else if (action === 'discard') url = '/api/workspace/discard';
    else return;
    await fetch(url, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({draft_id: id}),
    });
    await loadDrafts();
  } catch (e) { console.error(e); }
}

// Settings
