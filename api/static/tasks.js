function renderGoalsCapacityStrip(s) {
  // Goals tab — aggregate task-acceptance verdict от per-contour
  // capacity_pressure (phys / affect / cogload). Reads `s.capacity_pressure`
  // (projection — set by `process.state_snapshot._capacity`).
  const verdictEl = document.getElementById('goals-capacity-verdict');
  const detailEl = document.getElementById('goals-capacity-detail');
  if (!verdictEl || !detailEl || !s) return;
  const cap = s.capacity_pressure || {};
  const phys = +cap.phys || 0;
  const affect = +cap.affect || 0;
  const cogload = +cap.cogload || 0;
  const peak = Math.max(phys, affect, cogload);
  let verdict, cls;
  if (peak >= 0.75) {
    verdict = '🔴 BLOCK · overload';
    cls = 'is-block';
  } else if (peak >= 0.5) {
    verdict = '🟡 CAUTION · one contour depleted';
    cls = 'is-caution';
  } else {
    verdict = '🟢 ACCEPT · capacity ok';
    cls = 'is-accept';
  }
  verdictEl.textContent = verdict;
  verdictEl.className = 'capacity-verdict ' + cls;
  detailEl.textContent =
    `phys ${phys.toFixed(2)} · affect ${affect.toFixed(2)} · cogload ${cogload.toFixed(2)}`;
}

async function loadGoalsTasks() {
  try {
    const goalsR = await fetch('/api/goals');
    const goals = (await goalsR.json()).goals || [];
    goalsCache = goals;
    renderGoals(goals);
  } catch (e) { console.error(e); }
  loadTasks();
  loadTasksToday();
  loadActiveTask();
  loadChangelog();
  loadOwnWeek();
}

// ── Tasks (V1 goal/task port — Chunk 7 UI) ────────────────────────────────

let tasksCache = [];

async function loadTasks() {
  try {
    const r = await fetch('/api/tasks?origin=user');
    const tasks = (await r.json()).tasks || [];
    tasksCache = tasks;
    renderTasks(tasks);
    const metaEl = document.getElementById('tasks-meta');
    if (metaEl) {
      const live = tasks.filter(t => !['done', 'abandoned'].includes(t.status));
      const touched = tasks.filter(t => t.touched_today);
      metaEl.textContent = `${live.length} live · ${touched.length} touched today`;
    }
  } catch (e) { console.error(e); }
}

async function loadTasksToday() {
  const listEl = document.getElementById('tasks-today-list');
  if (!listEl) return;
  try {
    const r = await fetch('/api/tasks/select-for-day');
    const d = await r.json();
    const tasks = d.tasks || [];
    if (tasks.length === 0) {
      listEl.textContent = '— (capacity полна или нет live tasks)';
      listEl.classList.add('muted');
    } else {
      listEl.classList.remove('muted');
      listEl.innerHTML = tasks.map(t => {
        const cat = t.category ? ` <span class="muted">[${t.category}]</span>` : '';
        return `<span class="chip" data-task-today="${t.id}">${escapeHtml(t.text)}${cat}</span>`;
      }).join(' ');
    }
  } catch (e) { console.error(e); }
}

function renderTasks(tasks) {
  const list = document.getElementById('tasks-list');
  if (!list) return;
  // Newest-first; sort already done by API but keep visual stable.
  const live = tasks.filter(t => !['done', 'abandoned'].includes(t.status));
  const recent_done = tasks
    .filter(t => ['done', 'abandoned'].includes(t.status))
    .slice(0, 5);
  const items = [...live, ...recent_done];
  if (items.length === 0) {
    list.innerHTML = '<li class="muted">— нет задач</li>';
    return;
  }
  list.innerHTML = items.map(t => renderTaskItem(t)).join('');
  list.querySelectorAll('[data-task-action]').forEach(btn => {
    btn.addEventListener('click', handleTaskAction);
  });
  list.querySelectorAll('[data-plan-edit]').forEach(btn => {
    btn.addEventListener('click', () => openPlanEdit(parseInt(btn.dataset.planEdit, 10)));
  });
}

function renderTaskItem(t) {
  const statusBadge = `<span class="task-status task-status-${t.status}">${t.status}</span>`;
  const cat = t.category
    ? ` <span class="muted">[${escapeHtml(t.category)}]</span>` : '';
  const dl = t.deadline_ts
    ? ` <span class="muted">⏰ ${new Date(t.deadline_ts * 1000).toLocaleDateString()}</span>`
    : '';
  const touched = t.touched_today
    ? ' <span class="chip" title="touched сегодня (switched-away)">↩</span>' : '';
  // Calibration chip (Chunk 7c) — substrate's «~N мин» when ratio known.
  let est = '';
  if (t.effective_minutes_est && t.category_ratio_mean) {
    const r = t.category_ratio_mean.toFixed(2);
    const n = t.category_ratio_count;
    est = ` <span class="chip task-eff" title="substrate ожидает (×${r} калибровка от ${n} задач)">~${t.effective_minutes_est} мин</span>`;
  } else if (t.base_minutes) {
    est = ` <span class="muted">${t.base_minutes} мин</span>`;
  }
  // Category readiness chip — substrate's «готов сейчас» для cat (paradigm
  // decision #4). Shown only when readiness data available.
  let readyTag = '';
  if (t.category_readiness !== undefined && t.category_readiness !== null) {
    const r = t.category_readiness;
    const pct = Math.round(r * 100);
    const hue = Math.round(r * 120);
    readyTag = ` <span class="chip task-readiness" style="color:hsl(${hue}, 70%, 65%);border-color:hsl(${hue}, 55%, 40%)" title="substrate готовность ${pct}% (fuzzy formula + observations)">${pct}%</span>`;
  }
  // Historical 4F tag (Chunk 8e) — substrate помнит похожее состояние.
  let histTag = '';
  if (t.historical_4f) {
    const lbl = t.historical_4f.label;
    const sim = t.historical_4f.similarity;
    const emoji = lbl === 'fight' ? '✊' : lbl === 'flight' ? '🏃' : '🧊';
    histTag = ` <span class="chip task-historical-4f task-h4f-${lbl}" title="substrate помнит ${lbl} в похожем состоянии (sim ${sim})">${emoji}</span>`;
  }
  // Weekend-OK flag — task may be scheduled on weekends.
  const weekendTag = t.weekend_ok
    ? ` <span class="chip" style="font-size:11px" title="можно на выходных">вых</span>` : '';
  // Baddle-suggested task (assertiveness action over the user's world).
  let baddleTag = '';
  if (t.suggested_by === 'baddle') {
    baddleTag = ` <span class="chip" style="color:#22d3ee;border-color:#1a4a55" title="baddle предложил это сам (из твоего состояния)">◊ baddle</span>`;
  }
  let actions = '';
  if (!['done', 'abandoned'].includes(t.status)) {
    if (t.status === 'in_progress') {
      actions += `<button class="btn-positive" data-task-action="complete" data-id="${t.id}" title="завершить">✓</button>`;
      actions += `<button data-task-action="touch" data-id="${t.id}" title="отложить с touched_today">↩</button>`;
      actions += `<button data-task-action="stop" data-id="${t.id}" title="стоп без флага">■</button>`;
    } else {
      actions += `<button data-task-action="start" data-id="${t.id}" title="начать">▶</button>`;
      actions += `<button class="btn-positive" data-task-action="complete" data-id="${t.id}" title="отметить done">✓</button>`;
      actions += `<button data-task-action="defer" data-id="${t.id}" title="отложить">⏸</button>`;
      actions += `<button class="btn-danger" data-task-action="abandon" data-id="${t.id}" title="отказаться">✕</button>`;
    }
  }
  // Multi-day plan rows (baddle split a big task across days по ритму).
  let planRows = '';
  const plan = t.day_plan;
  if (plan && plan.sessions && plan.sessions.length) {
    const adj = plan.user_adjusted ? ' · правлено' : '';
    const head = (plan.fits
      ? `◊ раскидано на ${plan.days} дн`
      : `◊ ${plan.days} дн · ⚠ к сроку не успеть даже так`) + adj
      + ` <button class="icon-btn" data-plan-edit="${t.id}" title="редактировать план" style="font-size:11px;padding:0 4px">✏</button>`;
    const rows = plan.sessions.map(s => {
      const isWknd = (s.label || '').indexOf('выходной') === 0;
      const col = isWknd ? '#c98a8a' : 'var(--text, #ccc)';
      const blocks = (s.blocks && s.blocks.length)
        ? s.blocks.join(' ☕ ') + 'м'
        : `${s.minutes}м`;
      return `<div style="display:flex;gap:8px;justify-content:space-between;color:${col}">`
        + `<span>${s.date.slice(5)} ${s.weekday}</span>`
        + `<span title="блоки фокуса ≤90м, ☕ = перерыв 20м">${blocks}</span>`
        + `<span class="muted">${escapeHtml(s.label || '')}</span></div>`;
    }).join('');
    planRows = `<div class="task-dayplan" style="margin-top:4px;padding-left:8px;`
      + `border-left:2px solid #2a3550;font-size:12px">`
      + `<div class="muted" style="margin-bottom:2px">${head}</div>${rows}</div>`;
  }
  const cls = `task-item task-${t.status}` + (t.touched_today ? ' task-touched' : '');
  return `<li class="${cls}">
    ${statusBadge}
    <span class="task-text">${escapeHtml(t.text)}</span>${cat}${est}${readyTag}${histTag}${dl}${touched}${weekendTag}${baddleTag}
    <span class="task-actions">${actions}</span>
    ${planRows}
  </li>`;
}

async function handleTaskAction(ev) {
  const btn = ev.currentTarget;
  const action = btn.getAttribute('data-task-action');
  const id = btn.getAttribute('data-id');
  if (!action || !id) return;
  const url = `/api/tasks/${id}/${action}`;
  try {
    const r = await fetch(url, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({}),
    });
    await r.json();
  } catch (e) { console.error(e); }
  loadGoalsTasks();
}

const taskAddForm = document.getElementById('task-add-form');
if (taskAddForm) {
  taskAddForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const inp = document.getElementById('task-input');
    const text = (inp?.value || '').trim();
    if (!text) return;
    const body = {text};
    const cat = document.getElementById('task-category')?.value;
    if (cat) body.category = cat;
    const minutes = document.getElementById('task-minutes')?.value;
    if (minutes) body.base_minutes = parseInt(minutes, 10);
    const compl = document.getElementById('task-complexity')?.value;
    if (compl !== undefined && compl !== '') body.complexity = parseFloat(compl);
    const vEl = document.getElementById('task-v');
    const uEl = document.getElementById('task-u');
    const iEl = document.getElementById('task-interest');
    // Send Power inputs only if at least one slider touched (data-touched attr).
    // Simpler heuristic: always send them since they have default values.
    if (vEl) body.v = parseFloat(vEl.value);
    if (uEl) body.u = parseFloat(uEl.value);
    if (iEl) body.interest = parseFloat(iEl.value);
    const wkEl = document.getElementById('task-weekend-ok');
    if (wkEl && wkEl.checked) body.weekend_ok = true;
    try {
      const r = await fetch('/api/tasks', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body),
      });
      const d = await r.json();
      if (d.ok) {
        inp.value = '';
        const minEl = document.getElementById('task-minutes');
        if (minEl) minEl.value = '';
        if (wkEl) wkEl.checked = false;
        loadGoalsTasks();
      }
    } catch (e) { console.error(e); }
  });
}

const tasksTodayRefresh = document.getElementById('tasks-today-refresh');
if (tasksTodayRefresh) {
  tasksTodayRefresh.addEventListener('click', loadTasksToday);
}

// ── Portfolio (план недели) — все задачи по дням, бюджет по ритму ──────────
async function openPortfolio() {
  const modal = document.getElementById('portfolio-modal');
  if (!modal) return;
  modal.hidden = false;
  const body = document.getElementById('portfolio-body');
  const meta = document.getElementById('portfolio-meta');
  if (body) body.innerHTML = '<div class="muted" style="padding:8px">Считаю…</div>';
  try {
    const p = await (await fetch('/api/tasks/portfolio')).json();
    if (meta) {
      meta.textContent = `${p.task_count} задач · ${p.concentrate_reason}`
        + (p.weekend_override ? ' · выходные включены (дедлайн)' : '');
    }
    if (body) body.innerHTML = renderPortfolio(p);
  } catch (e) {
    if (body) body.innerHTML = '<div class="muted">не загрузилось</div>';
    console.error(e);
  }
}

function renderPortfolio(p) {
  const sched = p.schedule || [];
  if (!sched.length) {
    return '<div class="muted" style="padding:8px">Нет задач с оценкой минут для планирования.</div>';
  }
  let html = '';
  for (const d of sched) {
    const isWknd = (d.label || '').indexOf('выходной') === 0;
    const dayCol = isWknd ? '#c98a8a' : 'var(--accent, #22d3ee)';
    const items = d.items.map(it => {
      const blocks = (it.blocks && it.blocks.length)
        ? it.blocks.join(' ☕ ') + 'м'
        : `${it.minutes}м`;
      return `<div style="display:flex;justify-content:space-between;gap:8px;padding-left:10px">`
        + `<span>${escapeHtml(it.text)}</span>`
        + `<span class="muted" title="блоки ≤90м, ☕ = перерыв 20м">${blocks}</span></div>`;
    }).join('');
    html += `<div style="margin-bottom:8px"><div style="color:${dayCol};font-weight:600">`
      + `${d.date.slice(5)} ${d.weekday} · ${(d.total / 60).toFixed(1)}ч `
      + `<span class="muted" style="font-weight:400">${escapeHtml(d.label || '')}</span></div>${items}</div>`;
  }
  if (p.at_risk && p.at_risk.length) {
    const risks = p.at_risk.map(a =>
      `<li>${escapeHtml(a.text)} — остаётся ${a.remaining}м к сроку</li>`).join('');
    html += `<div style="margin-top:8px;color:#c98a8a"><b>⚠ Не успеть к сроку:</b>`
      + `<ul style="margin:4px 0">${risks}</ul></div>`;
  }
  return html;
}

const tasksPortfolioBtn = document.getElementById('tasks-portfolio-btn');
if (tasksPortfolioBtn) tasksPortfolioBtn.addEventListener('click', openPortfolio);

// ── Plan editing (#1) — adjust / remove / move day-plan sessions ───────────
let _planEditTaskId = null;

function openPlanEdit(taskId) {
  const t = (tasksCache || []).find(x => x.id === taskId);
  const modal = document.getElementById('plan-edit-modal');
  if (!t || !modal) return;
  _planEditTaskId = taskId;
  const title = document.getElementById('plan-edit-title');
  if (title) title.textContent = t.text;
  const rows = (t.day_plan && t.day_plan.sessions)
    ? t.day_plan.sessions.map(s => ({ date: s.date, minutes: s.minutes })) : [];
  _renderPlanEditRows(rows);
  modal.hidden = false;
}

function _renderPlanEditRows(rows) {
  const c = document.getElementById('plan-edit-rows');
  if (!c) return;
  c.innerHTML = rows.map((r, i) =>
    `<div style="display:flex;gap:6px;align-items:center;margin-bottom:4px">`
    + `<input type="date" value="${r.date}" data-pe-date="${i}">`
    + `<input type="number" min="0" step="5" value="${r.minutes}" style="width:70px" data-pe-min="${i}">`
    + `<span class="muted">м</span>`
    + `<button type="button" class="icon-btn" data-pe-remove="${i}" title="убрать день">✕</button></div>`
  ).join('') || '<div class="muted">нет сессий — добавь день</div>';
  c.querySelectorAll('[data-pe-remove]').forEach(b => b.addEventListener('click', () => {
    const cur = _collectPlanEditRows();
    cur.splice(parseInt(b.dataset.peRemove, 10), 1);
    _renderPlanEditRows(cur);
  }));
}

function _collectPlanEditRows() {
  const c = document.getElementById('plan-edit-rows');
  if (!c) return [];
  const dates = [...c.querySelectorAll('[data-pe-date]')];
  const mins = [...c.querySelectorAll('[data-pe-min]')];
  return dates.map((d, i) => ({ date: d.value, minutes: parseInt(mins[i].value || '0', 10) }));
}

async function _savePlanEdit() {
  if (_planEditTaskId == null) return;
  const sessions = _collectPlanEditRows().filter(r => r.date && r.minutes > 0);
  try {
    await fetch(`/api/tasks/${_planEditTaskId}/plan`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'set', sessions }),
    });
    document.getElementById('plan-edit-modal').hidden = true;
    loadGoalsTasks();
  } catch (e) { console.error(e); }
}

async function _replanPlanEdit() {
  if (_planEditTaskId == null) return;
  try {
    await fetch(`/api/tasks/${_planEditTaskId}/plan`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'replan' }),
    });
    const r = await (await fetch('/api/tasks?origin=user')).json();
    const t = (r.tasks || []).find(x => x.id === _planEditTaskId);
    const rows = (t && t.day_plan && t.day_plan.sessions)
      ? t.day_plan.sessions.map(s => ({ date: s.date, minutes: s.minutes })) : [];
    _renderPlanEditRows(rows);
  } catch (e) { console.error(e); }
}

document.getElementById('plan-edit-save')?.addEventListener('click', _savePlanEdit);
document.getElementById('plan-edit-replan')?.addEventListener('click', _replanPlanEdit);
document.getElementById('plan-edit-add')?.addEventListener('click', () => {
  const cur = _collectPlanEditRows();
  const last = cur.length ? cur[cur.length - 1].date : new Date().toISOString().slice(0, 10);
  cur.push({ date: last, minutes: 60 });
  _renderPlanEditRows(cur);
});

// ── Task runner (V1 killer feature) — «что делаю сейчас» + live timer ────

let _activeTask = null;        // {id, text, ...} or null
let _activeElapsed = 0;        // server elapsed_seconds at last fetch
let _activeFetchedAt = 0;      // performance.now() at last fetch (ms)

function _fmtTimer(totalSec) {
  const s = Math.max(0, Math.floor(totalSec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const pad = n => String(n).padStart(2, '0');
  return `${pad(h)}:${pad(m)}:${pad(sec)}`;
}

async function loadActiveTask() {
  try {
    const r = await fetch('/api/tasks/active');
    const d = await r.json();
    if (d.task) {
      _activeTask = d.task;
      _activeElapsed = d.elapsed_seconds || 0;
      _activeFetchedAt = performance.now();
    } else {
      _activeTask = null;
    }
    _renderActiveTask();
  } catch (e) { console.error(e); }
}

function _currentElapsed() {
  if (!_activeTask) return 0;
  return _activeElapsed + (performance.now() - _activeFetchedAt) / 1000;
}

function _toggleHidden(id, hide) {
  const el = document.getElementById(id);
  if (el) el.hidden = !!hide;
}

// Chat mini-runner start flow — ▶ play раскрывает инлайн-инпут.
function _chatOpenStart() {
  const input = document.getElementById('chat-active-input');
  if (!input) return;
  _toggleHidden('chat-active-play', true);
  _toggleHidden('chat-active-name', true);
  input.hidden = false;
  input.focus();
}

function _renderActiveTask() {
  const bar = document.getElementById('activity-bar');
  const nameEl = document.getElementById('activity-name');
  const timerEl = document.getElementById('activity-timer');
  const startBtn = document.getElementById('activity-start-btn');
  const nextBtn = document.getElementById('activity-next-btn');
  const finishBtn = document.getElementById('activity-finish-btn');
  const helpBtn = document.getElementById('activity-help-btn');
  const stopBtn = document.getElementById('activity-stop-btn');
  const startInput = document.getElementById('activity-start-input');
  const chatPanel = document.getElementById('chat-active-task');

  const active = !!_activeTask;
  if (bar) bar.classList.toggle('activity-idle', !active);
  if (bar) bar.classList.toggle('activity-running', active);
  // Active-mode buttons.
  if (nextBtn) nextBtn.hidden = !active;
  if (finishBtn) finishBtn.hidden = !active;
  if (helpBtn) helpBtn.hidden = !active;
  if (stopBtn) stopBtn.hidden = !active;
  // Start button: hidden during active (use Следующая instead), unless input open.
  if (startBtn) startBtn.hidden = active || (startInput && !startInput.hidden);

  if (active) {
    if (nameEl) nameEl.textContent = _activeTask.text || '—';
  } else {
    if (nameEl && (!startInput || startInput.hidden)) nameEl.textContent = 'Нет активной задачи';
  }
  // chat mini-runner (Assistant) — всегда видим (V1-style): idle → ▶ play
  // (+ инлайн-инпут); active → name + timer + ⏸ pause / ⏭ next / ⏹ stop.
  if (chatPanel) {
    const cInput = document.getElementById('chat-active-input');
    const inputOpen = !!(cInput && !cInput.hidden);
    const cName = document.getElementById('chat-active-name');
    _toggleHidden('chat-active-play', active || inputOpen);
    _toggleHidden('chat-active-timer', !active);
    _toggleHidden('chat-active-pause', !active);
    _toggleHidden('chat-active-next', !active);
    _toggleHidden('chat-active-stop', !active);
    if (cName) {
      cName.hidden = inputOpen;
      if (active) cName.textContent = _activeTask.text || '—';
      else if (!inputOpen) cName.textContent = 'Нет активной задачи';
    }
  }
  // Timer tick immediate.
  _tickActiveTimer();
}

function _tickActiveTimer() {
  const timerEl = document.getElementById('activity-timer');
  const chatTimer = document.getElementById('chat-active-timer');
  const t = _activeTask ? _fmtTimer(_currentElapsed()) : '00:00:00';
  if (timerEl) timerEl.textContent = t;
  if (chatTimer) chatTimer.textContent = t;
}

// 1Hz live timer — only repaints text, no network.
setInterval(() => { if (_activeTask) _tickActiveTimer(); }, 1000);

// Start flow — reveal input, Enter creates+starts via activity router.
function _openStartInput() {
  const input = document.getElementById('activity-start-input');
  const startBtn = document.getElementById('activity-start-btn');
  const nameEl = document.getElementById('activity-name');
  if (!input) return;
  input.hidden = false;
  if (startBtn) startBtn.hidden = true;
  if (nameEl) nameEl.textContent = '';
  input.focus();
}

async function _activityStart(text) {
  const t = (text || '').trim();
  if (!t) return;
  // Route through activity (intent=start → create/fuzzy-match + start).
  try {
    await fetch('/api/activity', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: t, intent: 'start'}),
    });
  } catch (e) { console.error(e); }
  const input = document.getElementById('activity-start-input');
  if (input) { input.value = ''; input.hidden = true; }
  const cInput = document.getElementById('chat-active-input');
  if (cInput) { cInput.value = ''; cInput.hidden = true; }
  await loadActiveTask();
  loadTasks();
}

async function _activityFinish() {
  if (!_activeTask) return;
  try {
    await fetch(`/api/tasks/${_activeTask.id}/complete`, {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}',
    });
  } catch (e) { console.error(e); }
  await loadActiveTask();
  loadGoalsTasks();
}

async function _activityStop() {
  if (!_activeTask) return;
  try {
    // touch = pause with touched_today flag (V1 «switch» semantic).
    await fetch(`/api/tasks/${_activeTask.id}/touch`, {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}',
    });
  } catch (e) { console.error(e); }
  await loadActiveTask();
  loadGoalsTasks();
}

async function _activityNext() {
  // Finish current, then open start input for the next.
  await _activityFinish();
  _openStartInput();
}

function _activityHelp() {
  if (!_activeTask) return;
  // Jump to Assistant tab + prefill chat with task context.
  const tab = document.querySelector('.tab[data-tab="assistant"]');
  if (tab) tab.click();
  const chatInput = document.getElementById('chat-input');
  if (chatInput) {
    chatInput.value = `Помоги с задачей: «${_activeTask.text}». `;
    chatInput.focus();
  }
}

// Wire activity-bar buttons.
(() => {
  const startBtn = document.getElementById('activity-start-btn');
  const startInput = document.getElementById('activity-start-input');
  const nextBtn = document.getElementById('activity-next-btn');
  const finishBtn = document.getElementById('activity-finish-btn');
  const stopBtn = document.getElementById('activity-stop-btn');
  const helpBtn = document.getElementById('activity-help-btn');
  if (startBtn) startBtn.addEventListener('click', _openStartInput);
  if (startInput) {
    startInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); _activityStart(startInput.value); }
      else if (e.key === 'Escape') { startInput.hidden = true; _renderActiveTask(); }
    });
  }
  if (nextBtn) nextBtn.addEventListener('click', _activityNext);
  if (finishBtn) finishBtn.addEventListener('click', _activityFinish);
  if (stopBtn) stopBtn.addEventListener('click', _activityStop);
  if (helpBtn) helpBtn.addEventListener('click', _activityHelp);
  // chat mini-runner buttons (V1-style): ▶ play→start · ⏸ pause→touch ·
  // ⏭ next→finish+next · ⏹ stop→complete (done).
  const cPlay = document.getElementById('chat-active-play');
  const cInput = document.getElementById('chat-active-input');
  const cPause = document.getElementById('chat-active-pause');
  const cNext = document.getElementById('chat-active-next');
  const cStop = document.getElementById('chat-active-stop');
  if (cPlay) cPlay.addEventListener('click', _chatOpenStart);
  if (cInput) cInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); const v = cInput.value; cInput.value = ''; cInput.hidden = true; _activityStart(v); }
    else if (e.key === 'Escape') { cInput.value = ''; cInput.hidden = true; _renderActiveTask(); }
  });
  if (cPause) cPause.addEventListener('click', _activityStop);
  if (cNext) cNext.addEventListener('click', _activityNext);
  if (cStop) cStop.addEventListener('click', _activityFinish);
})();

// Quick activity input — substrate detects intent (делаю/закончил/пауза)
// и сам fuzzy-matches OR creates task. Single field, no Power inputs.
const activityQuickForm = document.getElementById('activity-quick-form');
if (activityQuickForm) {
  activityQuickForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const inp = document.getElementById('activity-quick-input');
    const status = document.getElementById('activity-quick-status');
    const text = (inp?.value || '').trim();
    if (!text) return;
    inp.disabled = true;
    try {
      const r = await fetch('/api/activity', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text}),
      });
      const d = await r.json();
      if (d.ok) {
        inp.value = '';
        const verb = ({
          start: d.created ? '+ начал' : '▶ продолжил',
          pause: '⏸ пауза',
          done: '✓ закрыл',
        })[d.action] || d.action;
        if (status) {
          status.textContent = `${verb}: ${d.task_text}`;
          setTimeout(() => { if (status) status.textContent = ''; }, 3500);
        }
        loadGoalsTasks();
      } else if (status) {
        status.textContent = `не вышло: ${d.error || d.action}`;
        setTimeout(() => { if (status) status.textContent = ''; }, 3500);
      }
    } catch (err) {
      console.error(err);
    } finally {
      inp.disabled = false;
    }
  });
}

// ── Calibration insights (Chunk 7d/7e/7f) ──────────────────────────────

