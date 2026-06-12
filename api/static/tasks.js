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
    renderTasks(tasks);   // sets #tasks-meta itself (live count · по тяге)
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

// ── Жизнь — redesigned list: Zeigarnik ember + spent-vs-estimate ──────────
let _editingId = null;     // task being inline-edited
let _picking = false;      // "next" flow — list invites a choice
const _LIFE_CATS = ['work', 'health', 'social', 'learning', 'food'];

// Ember style — size + brightness + glow + breath-speed scale with the
// Zeigarnik charge (a strong open loop is a big, bright, fast-breathing ember;
// a faint one a small dim dot). --accent #818cf8 = rgb(129,140,248).
function emberStyle(charge, done) {
  if (done) return 'width:8px;height:8px;background:#3a3a42;box-shadow:none;animation:none';
  const c = Math.max(0, Math.min(1, charge));
  const sz = Math.round(7 + c * 11);
  const a = (0.4 + 0.6 * c).toFixed(2);
  const glow = Math.round(4 + c * 24);
  const ga = (c * 0.85).toFixed(2);
  const speed = (4.6 - c * 2.8).toFixed(1);
  return `width:${sz}px;height:${sz}px;background:rgba(129,140,248,${a});`
    + `box-shadow:0 0 ${glow}px rgba(129,140,248,${ga});animation-duration:${speed}s`;
}

// Segmented-pill control — 3 levels (low/mid/high → 0.2/0.5/0.8), the «on»
// one nearest the current value. Replaces the range sliders.
function _segGroup(field, label, levels, cur) {
  const c = cur != null ? cur : 0.5;
  const near = levels.reduce((a, b) => Math.abs(b[0] - c) < Math.abs(a[0] - c) ? b : a)[0];
  const btns = levels.map(([v, txt]) =>
    `<button type="button" data-v="${v}" class="${v === near ? 'on' : ''}">${txt}</button>`).join('');
  return `<span class="nd-seg" data-field="${field}"><span>${label}</span>${btns}</span>`;
}
function _segValue(container, field) {
  const b = container && container.querySelector(`.nd-seg[data-field="${field}"] button.on`);
  return b ? parseFloat(b.dataset.v) : null;
}

// Manual link of a task to a goal (parent_goal_ids) — pick one or «— к цели»
// to detach. goalsCache is filled by loadGoalsTasks.
function _goalSelect(t) {
  const goals = ((typeof goalsCache !== 'undefined' && goalsCache) || [])
    .filter(g => g.status === 'active');
  if (!goals.length) return '';
  const cur = (t.parent_goal_ids || [])[0];
  const opts = '<option value="">— к цели</option>' + goals.map(g =>
    `<option value="${g.id}" ${String(cur) === String(g.id) ? 'selected' : ''}>${escapeHtml((g.text || '').slice(0, 26))}</option>`).join('');
  return `<select data-ef="goal" title="привязать к цели / отвязать">${opts}</select>`;
}

function _taskEditRow(t) {
  const opts = ['<option value="">—</option>'].concat(
    _LIFE_CATS.map(c => `<option ${c === t.category ? 'selected' : ''}>${c}</option>`)).join('');
  const btn = 'width:34px;height:34px;border-radius:9px;border:1px solid var(--border);background:transparent;cursor:pointer';
  const dlVal = t.deadline_ts ? new Date(t.deadline_ts * 1000).toISOString().slice(0, 16) : '';
  const seg = _segGroup('interest', 'интерес', [[0.2, 'низ'], [0.5, 'сред'], [0.8, 'выс']], t.interest)
    + _segGroup('volume', 'объём', [[0.2, 'мал'], [0.5, 'сред'], [0.8, 'больш']], t.V)
    + _segGroup('uncertainty', 'неясность', [[0.2, 'ясно'], [0.5, 'средне'], [0.8, 'туман']], t.U);
  return `<li class="task" data-id="${t.id}">
    <span class="emberwrap"><span class="ember" style="${emberStyle(t.charge != null ? t.charge : 1, false)}"></span></span>
    <div class="t-edit">
      <input class="e-name" value="${escapeHtml(t.text).replace(/"/g, '&quot;')}" data-ef="name">
      <select data-ef="cat">${opts}</select>
      <input class="e-min" type="number" min="0" value="${t.base_minutes || ''}" data-ef="min" placeholder="мин">
      <input type="datetime-local" value="${dlVal}" data-ef="deadline" title="дедлайн">
      ${seg}
      ${_goalSelect(t)}
      <button data-act="plan" data-id="${t.id}" title="разбить на дни" style="${btn};color:var(--text-muted)">◊</button>
      <button data-act="save" data-id="${t.id}" title="сохранить" style="${btn};color:var(--accent)">✓</button>
      <button data-act="canceledit" title="отмена" style="${btn};color:var(--text-muted)">✕</button>
    </div></li>`;
}

function renderTaskItem(t) {
  if (_editingId === t.id) return _taskEditRow(t);
  const done = ['done', 'abandoned'].includes(t.status);
  const charge = done ? 0 : (t.charge != null ? t.charge : 1);
  const spentMin = Math.round((t.accumulated_seconds || 0) / 60);
  const baseMin = t.base_minutes || 0;
  const over = baseMin && spentMin > baseMin;
  const prog = (spentMin > 0 && baseMin)
    ? `<div class="t-prog" title="потрачено ${spentMin} из ~${baseMin} мин"><i style="width:${Math.min(100, spentMin / baseMin * 100)}%${over ? ';background:var(--accent-warm)' : ''}"></i></div>`
    : '';
  const metaTime = spentMin > 0
    ? `<span class="t-spent">${spentMin}${baseMin ? ' / ' + baseMin : ''} мин</span>`
    : (baseMin ? baseMin + ' мин' : '');
  const uTag = (t.U != null && !done)
    ? `неясность: ${t.U < 0.35 ? 'ясно' : t.U > 0.65 ? 'туман' : 'средне'}` : '';
  const metaParts = [t.category ? escapeHtml(t.category) : '', metaTime, uTag].filter(Boolean).join(' · ');
  const dl = t.deadline_ts
    ? ` · ⏰ ${new Date(t.deadline_ts * 1000).toLocaleDateString()}` : '';
  // Multi-day split indicator (day_plan) — baddle раскидал крупную задачу.
  const plan = t.day_plan;
  const planLine = (plan && plan.sessions && plan.sessions.length)
    ? `<div class="t-plan">◊ ${plan.fits ? 'на ' + plan.days + ' дн' : plan.days + ' дн · к сроку не успеть'}${plan.user_adjusted ? ' · правлено' : ''}</div>`
    : '';
  const pick = _picking && !done;
  return `<li class="task${done ? ' done' : ''}${pick ? ' pickable' : ''}" data-id="${t.id}" ${pick ? 'data-act="pick"' : ''}>
    <span class="emberwrap"><span class="ember" style="${emberStyle(charge, done)}" title="тяга незакрытого: ${Math.round(charge * 100)}%"></span></span>
    <div class="t-body">
      <div class="t-title">${escapeHtml(t.text)}</div>
      ${prog}
      <div class="t-meta">${metaParts}${dl}${done ? ' · сделано' : ''}</div>
      ${planLine}
    </div>
    <div class="t-acts">
      ${done ? '' :
      `<button class="go" data-act="start" data-id="${t.id}" title="начать сейчас">▶</button>
       <button data-act="edit" data-id="${t.id}" title="редактировать">✎</button>
       <button class="ok" data-act="complete" data-id="${t.id}" title="готово">✓</button>
       <button data-act="abandon" data-id="${t.id}" title="убрать">✕</button>`}
    </div></li>`;
}

function renderTasks(tasks) {
  const list = document.getElementById('tasks-list');
  if (!list) return;
  const activeId = _activeTask ? _activeTask.id : null;
  const open = tasks
    .filter(t => !['done', 'abandoned'].includes(t.status) && t.id !== activeId)
    .sort((a, b) => (b.charge || 0) - (a.charge || 0));   // Zeigarnik: the un-closed surfaces
  const doneRecent = tasks
    .filter(t => ['done', 'abandoned'].includes(t.status)).slice(0, 4);
  const metaEl = document.getElementById('tasks-meta');
  if (metaEl) metaEl.textContent = _picking
    ? 'выбери следующую — или начни новую сверху'
    : (open.length ? `${open.length} живых · по тяге` : 'пусто — добавь задачу снизу');
  const panel = document.getElementById('tasks-panel');
  if (panel) panel.classList.toggle('tasks-picking', _picking);
  list.innerHTML = open.map(renderTaskItem).join('') + doneRecent.map(renderTaskItem).join('');
}

// «Сейчас» hero — active task (timer = TOTAL spent) or a start field.
function renderNow() {
  const el = document.getElementById('now-panel');
  if (!el) return;
  if (_pendingProposal) { _renderProposal(el); return; }   // habit-proposal holds the panel
  const a = _activeTask;
  if (a) {
    const baseMin = a.base_minutes ? ` · оценка ${a.base_minutes} мин` : '';
    el.innerHTML = `<div class="now-label">Сейчас</div>
      <div class="now-active">
        <span class="now-pulse"></span>
        <div class="now-task"><div class="ttl">${escapeHtml(a.text)}</div><div class="sub">${a.category ? escapeHtml(a.category) + ' · ' : ''}идёт${baseMin}</div></div>
        <div class="now-timer" id="now-timer" title="всего потрачено (с прошлыми сессиями)">${_fmtTimer(_currentElapsed())}</div>
        <div class="now-acts">
          <button class="icbtn" data-act="now-pause" title="пауза — вернуть в список">⏸</button>
          <button class="icbtn" data-act="now-next" title="следующая — закончить и выбрать новую">⏭</button>
          <button class="icbtn done" data-act="now-finish" title="закончить">✓</button>
        </div>
      </div>`;
  } else {
    el.innerHTML = `<div class="now-label">Сейчас</div>
      <div class="now-idle">
        <input id="now-input" placeholder="Чем занимаешься? Enter → старт" maxlength="200">
        <button class="play" data-act="now-start" title="начать">▶</button>
      </div>
      ${_picking ? '<div class="now-hint">…или выбери из списка снизу — ▶ начнёт её</div>' : ''}`;
    if (_picking) { const i = document.getElementById('now-input'); if (i) setTimeout(() => i.focus(), 0); }
  }
}

async function _lifeTaskAction(id, action) {
  try {
    await fetch(`/api/tasks/${id}/${action}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
    });
  } catch (e) { console.error(e); }
  loadGoalsTasks();
}

async function _lifeStartFromList(id) {
  // Switch: pause the running task (touch), then start the chosen one.
  if (_activeTask && _activeTask.id !== id) {
    try { await fetch(`/api/tasks/${_activeTask.id}/touch`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' }); } catch (e) { /* maybe not in_progress */ }
  }
  _picking = false;
  await _lifeTaskAction(id, 'start');
  loadActiveTask();
}

async function _lifeCreate(text) {
  const v = (text || '').trim();
  if (!v) return;
  const body = { text: v };
  // Pull the optional details if the disclosure is open (progressive ввод).
  const det = document.getElementById('task-details');
  if (det && !det.hidden) {
    const cat = document.getElementById('nd-category')?.value;
    if (cat) body.category = cat;
    const dl = document.getElementById('nd-deadline')?.value;
    if (dl) body.deadline_ts = new Date(dl).getTime() / 1000;
    const mn = document.getElementById('nd-minutes')?.value;
    if (mn) body.base_minutes = parseInt(mn, 10);
    const it = _segValue(det, 'interest'); if (it != null) body.interest = it;
    const vol = _segValue(det, 'volume'); if (vol != null) body.v = vol;
    const u = _segValue(det, 'uncertainty'); if (u != null) body.u = u;
  }
  try {
    await fetch('/api/tasks', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  } catch (e) { console.error(e); }
  const qa = document.getElementById('task-quick-add'); if (qa) qa.value = '';
  if (det) { det.hidden = true; document.getElementById('task-details-toggle')?.classList.remove('is-open'); }
  loadGoalsTasks();
}

async function _lifeSaveEdit(id) {
  const li = document.querySelector(`#tasks-list .task[data-id="${id}"]`);
  if (!li) return;
  const name = li.querySelector('[data-ef="name"]')?.value.trim();
  const cat = li.querySelector('[data-ef="cat"]')?.value || '';
  const minRaw = li.querySelector('[data-ef="min"]')?.value;
  const dlRaw = li.querySelector('[data-ef="deadline"]')?.value;
  const it = _segValue(li, 'interest');
  const vol = _segValue(li, 'volume');
  const u = _segValue(li, 'uncertainty');
  const goalEl = li.querySelector('[data-ef="goal"]');   // null when no goals exist
  const body = {};
  if (name) body.text = name;
  body.category = cat;
  if (minRaw !== '' && minRaw != null) body.base_minutes = parseInt(minRaw, 10);
  body.deadline_ts = dlRaw ? new Date(dlRaw).getTime() / 1000 : null;
  if (it != null) body.interest = it;
  if (vol != null) body.v = vol;
  if (u != null) body.u = u;
  _editingId = null;
  try {
    await fetch(`/api/tasks/${id}/edit`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (goalEl) {   // manual link/unlink to a goal (parent_goal_ids)
      const gid = goalEl.value;
      await fetch(`/api/tasks/${id}/goals`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal_ids: gid ? [parseInt(gid, 10)] : [] }),
      });
    }
  } catch (e) { console.error(e); }
  loadGoalsTasks();
}

// Event delegation — list + now panel share one handler (innerHTML is rebuilt).
(() => {
  const panel = document.getElementById('tasks-panel');
  if (!panel) return;
  panel.addEventListener('click', (e) => {
    const seg = e.target.closest('.nd-seg button');
    if (seg) { const g = seg.closest('.nd-seg'); g.querySelectorAll('button').forEach(b => b.classList.remove('on')); seg.classList.add('on'); return; }
    const el = e.target.closest('[data-act]'); if (!el) return;
    const act = el.dataset.act;
    const id = el.dataset.id ? parseInt(el.dataset.id, 10) : null;
    if (act === 'now-pause') _activityStop();
    else if (act === 'now-finish') _activityFinish();
    else if (act === 'now-next') { _picking = true; _activityNext(); }
    else if (act === 'now-start') { const i = document.getElementById('now-input'); _activityStart(i && i.value); }
    else if (act === 'goal-yes') _confirmGoal(id, el.dataset.kind);
    else if (act === 'goal-no') { _pendingProposal = null; _lifeCreate(_proposeOrigText); }
    else if (act === 'start' || act === 'pick') _lifeStartFromList(id);
    else if (act === 'complete') _lifeTaskAction(id, 'complete');
    else if (act === 'abandon') _lifeTaskAction(id, 'abandon');
    else if (act === 'edit') { _editingId = id; renderTasks(tasksCache); setTimeout(() => { const n = document.querySelector('[data-ef="name"]'); if (n) { n.focus(); n.select(); } }, 0); }
    else if (act === 'save') _lifeSaveEdit(id);
    else if (act === 'canceledit') { _editingId = null; renderTasks(tasksCache); }
    else if (act === 'plan') { if (typeof openPlanEdit === 'function') openPlanEdit(id); }
  });
  panel.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      if (e.target.id === 'now-input') { e.preventDefault(); _activityStart(e.target.value); }
      else if (e.target.id === 'task-quick-add') { e.preventDefault(); _lifeCreate(e.target.value); }
      else if (e.target.dataset.ef) { e.preventDefault(); const li = e.target.closest('.task'); if (li) _lifeSaveEdit(parseInt(li.dataset.id, 10)); }
    } else if (e.key === 'Escape') {
      if (e.target.dataset && e.target.dataset.ef) { _editingId = null; renderTasks(tasksCache); }
      else if (_picking) { _picking = false; renderNow(); renderTasks(tasksCache); }
    }
  });
  // Detail-disclosure (create) — static elements, direct listeners.
  document.getElementById('task-details-toggle')?.addEventListener('click', () => {
    const det = document.getElementById('task-details');
    const btn = document.getElementById('task-details-toggle');
    if (det) { det.hidden = !det.hidden; if (btn) btn.classList.toggle('is-open', !det.hidden); }
  });
  document.getElementById('nd-create')?.addEventListener('click', () => {
    _lifeCreate(document.getElementById('task-quick-add')?.value);
  });
})();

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
  renderNow();   // «Сейчас» hero on the Жизнь tab (the legacy activity-bar below is gone — guards no-op)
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
  const nowTimer = document.getElementById('now-timer');
  const t = _activeTask ? _fmtTimer(_currentElapsed()) : '00:00:00';
  if (timerEl) timerEl.textContent = t;
  if (chatTimer) chatTimer.textContent = t;
  if (nowTimer) nowTimer.textContent = t;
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

let _proposeOrigText = '';
let _pendingProposal = null;   // {habit, origText} while awaiting confirm — holds now-panel

async function _activityStart(text) {
  const t = (text || '').trim();
  if (!t) return;
  // Route through activity (intent=start → create/fuzzy-match + start, OR a
  // recurring-habit proposal the substrate spotted — «обедаю» → «Питание 3×»).
  let res = null;
  try {
    res = await (await fetch('/api/activity', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: t, intent: 'start'}),
    })).json();
  } catch (e) { console.error(e); }
  const input = document.getElementById('activity-start-input');
  if (input) { input.value = ''; input.hidden = true; }
  const cInput = document.getElementById('chat-active-input');
  if (cInput) { cInput.value = ''; cInput.hidden = true; }
  if (res && res.action === 'propose_goal' && res.proposed_goal) {
    _showGoalProposal(res.proposed_goal, t);
    return;   // wait for the user's confirm — nothing counted/created yet
  }
  await loadActiveTask();
  loadTasks();
}

// Substrate proposes recording an action against a goal — a habit instance (+)
// or a constraint violation (−). User confirms. Held in _pendingProposal so the
// per-tick renderNow doesn't overwrite it.
function _showGoalProposal(g, origText) {
  _proposeOrigText = origText;
  _pendingProposal = { goal: g, origText };
  renderNow();
}

function _renderProposal(el) {
  const g = _pendingProposal.goal, origText = _pendingProposal.origText;
  const isViol = g.kind === 'violation';
  const q = isViol
    ? `Отметить нарушение «${escapeHtml(g.text)}»?`
    : `Засчитать «${escapeHtml(origText)}» в «${escapeHtml(g.text)}»?`;
  el.innerHTML = `<div class="now-label">${isViol ? 'Нарушение?' : 'Привычка?'}</div>
    <div class="now-propose">
      <span class="np-q">${q}</span>
      <span class="now-acts">
        <button class="icbtn ${isViol ? '' : 'done'}" data-act="goal-yes" data-id="${g.goal_id}" data-kind="${g.kind}" title="да">✓</button>
        <button class="icbtn" data-act="goal-no" title="нет, это задача">задача</button>
      </span>
    </div>`;
}

async function _confirmGoal(goalId, kind) {
  _pendingProposal = null;
  const ep = kind === 'violation' ? 'violation' : 'instance';
  try {
    await fetch(`/api/goals/${goalId}/${ep}`, {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}',
    });
  } catch (e) { console.error(e); }
  await loadActiveTask();   // renderNow → back to idle/active
  loadGoalsTasks();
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

