// ── Activity bar (ручной трекер «что я сейчас делаю») ───────────────────
//
// Ground-truth слой: каждая задача → event в activity.jsonl + нода
// type=activity в графе. День восстанавливается replay'ем событий.
//
// Содержит:
// - State: _activityTimerInt / _activityStartedAt
// - Helpers: _activityFmt / _activityTick
// - Refresh / category color
// - Start / Next / Submit / StartFromTemplate / Stop
// - Cancel auto-start, ask help, set input visible, bind input
// - Render: timeline (3723), history filter+render (4659+)
// - Edit popup: show / save / delete
// - activityInit (вызывается из bootstrap assistant.js)
//
// Зависит от global'ов: assistAddMsg / assistRenderCard / _chatStorePush /
// _esc, и многих других assistant.js функций.

// ── Activity bar (ручной трекер «что я сейчас делаю») ───────────────────
// Ground-truth слой: каждая задача → event в activity.jsonl + нода type=activity
// в графе. День восстанавливается replay'ем событий.

let _activityTimerInt = null;
let _activityStartedAt = null;  // ms epoch, для локального тикания таймера

function _activityFmt(sec) {
  sec = Math.max(0, Math.floor(sec));
  const h = String(Math.floor(sec / 3600)).padStart(2, '0');
  const m = String(Math.floor((sec % 3600) / 60)).padStart(2, '0');
  const s = String(sec % 60).padStart(2, '0');
  return `${h}:${m}:${s}`;
}

function _activityTick() {
  if (_activityStartedAt == null) return;
  const s = (Date.now() - _activityStartedAt) / 1000;
  const str = _activityFmt(s);
  const el = document.getElementById('activity-timer');
  if (el) el.textContent = str;
  // Мини-панель в chat тоже тикает
  const chatTimer = document.querySelector('#chat-active-task .chat-active-timer');
  if (chatTimer) chatTimer.textContent = str;
}

async function activityRefresh() {
  try {
    const r = await fetch('/activity/active');
    const d = await r.json();
    _renderActivityState(d);
  } catch (e) { /* silent */ }
  // Сегодняшний summary — реже (раз в 30с)
  try {
    const r2 = await fetch('/activity/today');
    const d2 = await r2.json();
    _renderActivitySummary(d2);
  } catch (e) { /* silent */ }
}

function _renderActivitySummary(sum) {
  const el = document.getElementById('activity-today-summary');
  if (!el || !sum) return;
  const hours = sum.total_tracked_h || 0;
  const n = sum.activity_count || 0;
  if (n === 0) {
    el.textContent = '';
    return;
  }
  el.textContent = `сегодня ${hours.toFixed(1)}ч · ${n} задач`;
}

function _renderActivityState(data) {
  const active = (data && data.active) || null;
  const templates = (data && data.templates) || [];

  const statusEl = document.getElementById('activity-status');
  const nameEl   = document.getElementById('activity-name');
  const timerEl  = document.getElementById('activity-timer');
  const inputEl  = document.getElementById('activity-input');
  const startBtn = document.getElementById('activity-start-btn');
  const nextBtn  = document.getElementById('activity-next-btn');
  const stopBtn  = document.getElementById('activity-stop-btn');
  const helpBtn  = document.getElementById('activity-help-btn');

  if (!statusEl) return;

  // Render templates (один раз при каждом refresh — дёшево)
  const tplEl = document.getElementById('activity-templates');
  if (tplEl) {
    tplEl.innerHTML = '';
    templates.forEach(t => {
      const btn = document.createElement('button');
      btn.className = 'activity-template-btn';
      btn.type = 'button';
      btn.textContent = (t.emoji ? t.emoji + ' ' : '') + t.name;
      btn.title = t.category ? `категория: ${t.category}` : '';
      btn.addEventListener('click', () => activityStartFromTemplate(t));
      tplEl.appendChild(btn);
    });
  }

  // Stop local timer
  if (_activityTimerInt) { clearInterval(_activityTimerInt); _activityTimerInt = null; }

  // Мини-панель в chat sub-page
  const chatPanel = document.getElementById('chat-active-task');
  const chatName  = chatPanel && chatPanel.querySelector('.chat-active-name');
  const chatTimer = chatPanel && chatPanel.querySelector('.chat-active-timer');

  if (active) {
    statusEl.classList.remove('activity-status-idle');
    statusEl.classList.add('activity-status-active');
    nameEl.textContent = active.name || '(без названия)';
    _activityStartedAt = (active.started_at || 0) * 1000;
    _activityTick();
    _activityTimerInt = setInterval(_activityTick, 1000);
    if (inputEl) inputEl.style.display = 'none';
    _activitySetInputVisible(false);
    if (startBtn) startBtn.style.display = 'none';
    if (nextBtn) nextBtn.style.display = '';
    if (stopBtn) stopBtn.style.display = '';
    if (helpBtn) helpBtn.style.display = '';
    // Запомним имя активной задачи для help-кнопки
    window._activityActiveName = active.name || '';
    // Chat panel: показать
    if (chatPanel) {
      chatPanel.style.display = 'flex';
      if (chatName) chatName.textContent = active.name || '(без названия)';
    }
  } else {
    statusEl.classList.remove('activity-status-active');
    statusEl.classList.add('activity-status-idle');
    nameEl.textContent = 'Нет активной задачи';
    timerEl.textContent = '00:00:00';
    _activityStartedAt = null;
    if (inputEl) inputEl.style.display = 'none';
    _activitySetInputVisible(false);
    if (startBtn) { startBtn.style.display = ''; startBtn.textContent = '＋ Начать'; }
    if (nextBtn) nextBtn.style.display = 'none';
    if (stopBtn) stopBtn.style.display = 'none';
    if (helpBtn) helpBtn.style.display = 'none';
    window._activityActiveName = '';
    if (chatPanel) chatPanel.style.display = 'none';
  }
}

// Undo auto-start из chat: юзер не хотел трекать
async function activityCancelAutoStart(activityId, btn) {
  if (!activityId) return;
  try {
    await fetch('/activity/stop', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({reason: 'user_cancel'}),
    });
    if (btn) {
      const card = btn.closest('div[style*="0c2a3e"]') || btn.parentElement;
      if (card) card.outerHTML = '<div style="color:#71717a;font-size:11px">× трекер отменён</div>';
    }
    if (typeof activityRefresh === 'function') await activityRefresh();
  } catch (e) { console.warn('[activity] cancel failed:', e); }
}

// Pre-fill ассистента любым запросом (используется help-кнопками везде)
function assistPreFill(text) {
  if (!text) return;
  // Переключиться на sub-page assist/chat
  const assistSubBtn = document.querySelector('[data-sub-page-btn="assist"]')
                    || document.querySelector('[data-sub-page-btn="chat"]');
  if (assistSubBtn) assistSubBtn.click();
  else if (typeof setBaddleSubPage === 'function') setBaddleSubPage('assist');
  // Закрыть открытые модалы
  ['goals-modal', 'profile-modal', 'weekly-modal'].forEach(id => {
    const m = document.getElementById(id);
    if (m && m.style.display !== 'none') m.style.display = 'none';
  });
  setTimeout(() => {
    const inp = document.getElementById('assistant-input')
             || document.querySelector('#baddle-chat-input')
             || document.querySelector('textarea.auto-grow');
    if (inp) {
      inp.value = text;
      inp.focus();
      if (inp.tagName === 'TEXTAREA') {
        inp.style.height = 'auto';
        inp.style.height = inp.scrollHeight + 'px';
      }
    }
  }, 100);
}

// Help из любой точки: спросить ассистента про конкретную тему
function goalAskHelp(text) {
  assistPreFill(`Помоги с «${text}» — что делать?`);
}

// Help из taskplayer — переключение в чат с pre-fill запросом про задачу
function activityAskHelpClick() {
  const name = (window._activityActiveName || '').trim();
  if (!name) {
    // Нет активной задачи — универсальный pre-fill
    assistPreFill('Помоги: ');
    return;
  }
  // Переключиться на sub-page "chat" если в таске/активити
  const chatSubBtn = document.querySelector('[data-sub-page-btn="chat"]');
  if (chatSubBtn) chatSubBtn.click();
  else if (typeof setBaddleSubPage === 'function') setBaddleSubPage('chat');
  // Pre-fill input ассистента контекстом активной задачи
  setTimeout(() => {
    const inp = document.getElementById('assistant-input')
             || document.querySelector('#baddle-chat-input')
             || document.querySelector('textarea.auto-grow');
    if (inp) {
      inp.value = `Помоги с задачей «${name}» — что делать дальше?`;
      inp.focus();
      if (inp.tagName === 'TEXTAREA') {
        inp.style.height = 'auto';
        inp.style.height = inp.scrollHeight + 'px';
      }
    }
  }, 100);
}

function _activitySetInputVisible(visible) {
  // W12 part А: sync autocreate checkbox visibility с input field.
  const label = document.getElementById('activity-autocreate-label');
  if (label) label.style.display = visible ? 'inline-flex' : 'none';
}

function activityStartClick() {
  // Toggle input
  const inputEl = document.getElementById('activity-input');
  const startBtn = document.getElementById('activity-start-btn');
  if (!inputEl) return;
  if (inputEl.style.display === 'none') {
    inputEl.style.display = '';
    inputEl.value = '';
    inputEl.focus();
    _activitySetInputVisible(true);
    if (startBtn) startBtn.textContent = 'OK';
  } else {
    activitySubmitInput();
  }
}

function activityNextClick() {
  const inputEl = document.getElementById('activity-input');
  if (!inputEl) return;
  inputEl.style.display = '';
  inputEl.value = '';
  inputEl.focus();
  inputEl.dataset.mode = 'next';
  _activitySetInputVisible(true);
}

async function activitySubmitInput() {
  const inputEl = document.getElementById('activity-input');
  if (!inputEl) return;
  const name = (inputEl.value || '').trim();
  if (!name) { inputEl.focus(); return; }
  inputEl.value = '';
  inputEl.style.display = 'none';
  _activitySetInputVisible(false);
  delete inputEl.dataset.mode;
  await _activityStartRequest(name, null);
}

async function activityStartFromTemplate(t) {
  if (!t || !t.name) return;
  await _activityStartRequest(t.name, t.category || null);
}

async function _activityStartRequest(name, category) {
  // todo-20 default flip: checkbox checked → auto_create_task=true. Сним
  // чекбокс для break/перерыв если auto-detect не сработал. Backend сам
  // skip'ает auto-create если activity матчит break-heuristic.
  const autoCreateChk = document.getElementById('activity-autocreate-task');
  const autoCreate = autoCreateChk ? autoCreateChk.checked : true;
  try {
    const r = await fetch('/activity/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: name,
        category: category || null,
        auto_create_task: autoCreate,
      })
    });
    const d = await r.json();
    if (d && d.error) {
      assistAddMsg('system', 'Activity start: ' + d.error);
    }
    // W12 part А: notify юзера о task linking/creation
    if (d && d.matched_task_id && typeof assistAddMsg === 'function') {
      assistAddMsg('assistant',
        `📋 Linked к существующей задаче (in_progress)`,
        { mode_name: 'Tasks' });
    }
    if (d && d.auto_created_task_id && typeof assistAddMsg === 'function') {
      assistAddMsg('assistant',
        `📋➕ Добавил в backlog + стартовал`,
        { mode_name: 'Tasks' });
    }
    // Если activity auto-matched recurring цель — уведомим юзера в chat
    if (d && d.matched_recurring) {
      const mr = d.matched_recurring;
      const p = mr.progress || {};
      const done = p.done_today || 0;
      const tpd = p.times_per_day || 0;
      if (typeof assistAddMsg === 'function') {
        assistAddMsg('assistant',
          `♻✓ Засчитал в «${mr.goal_text}» — прогресс ${done}/${tpd} сегодня`);
      }
    }
    // Если activity нарушает constraint — алерт юзеру
    if (d && d.violations && d.violations.length) {
      const vs = d.violations.map(v => `«${v.text}»`).join(', ');
      if (typeof assistAddMsg === 'function') {
        assistAddMsg('assistant', `⚠ Нарушение ограничения: ${vs}`);
      }
    }
    // Re-render tasks-panel если открыт (status changed)
    if (document.getElementById('tasks-panel')?.open && typeof tasksRender === 'function') {
      tasksRender();
    }
  } catch (e) { /* silent */ }
  await activityRefresh();
}

async function activityStopClick() {
  // W12 part А: если активность linked с task — спросить mark as done?
  let active = null;
  try {
    const r = await fetch('/activity/active').then(r => r.json());
    active = r.active;
  } catch (e) { /* silent — fallback на plain stop */ }

  if (active && active.task_id) {
    // Modal: 2 опции — Готово / Не закончил
    const choice = await _askTaskStopChoice(active);
    if (choice === 'cancel') return;
    if (choice === 'done') {
      try {
        await fetch(`/tasks/${active.task_id}/done`, { method: 'POST' });
      } catch (e) { /* silent */ }
    }
    // Reason: manual если done (task закрыта, hook не touch'нет),
    //         day_end если не закончил (hook touch'нет → backlog touched).
    const reason = (choice === 'done') ? 'manual' : 'day_end';
    try {
      await fetch('/activity/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason }),
      });
    } catch (e) { /* silent */ }
    if (document.getElementById('tasks-panel')?.open) tasksRender();
  } else {
    // Plain stop без linked task
    try {
      await fetch('/activity/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reason: 'manual' })
      });
    } catch (e) { /* silent */ }
  }
  await activityRefresh();
}

// W12 part А: 2-button modal для linked task stop. Returns 'done' | 'unfinished' | 'cancel'.
function _askTaskStopChoice(active) {
  return new Promise((resolve) => {
    const overlay = document.createElement('div');
    overlay.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.6);'
      + 'display:flex;align-items:center;justify-content:center;z-index:10000;';
    const modal = document.createElement('div');
    modal.style.cssText = 'background:#1f1f23;color:#e4e4e7;padding:18px 22px;'
      + 'border-radius:10px;max-width:360px;border:1px solid #3f3f46;';
    const taskText = (active.name || '').slice(0, 80);
    modal.innerHTML = `
      <div style="font-size:13px;font-weight:600;margin-bottom:8px">⏹ Остановить активность?</div>
      <div style="font-size:12px;color:#a1a1aa;margin-bottom:14px">«${_esc(taskText)}»</div>
      <div style="display:flex;gap:8px;flex-direction:column">
        <button class="activity-btn activity-btn-primary" data-choice="done">✓ Готово, задача закрыта</button>
        <button class="activity-btn activity-btn-secondary" data-choice="unfinished">⏸ Не закончил, продолжу позже</button>
        <button class="activity-btn" data-choice="cancel" style="margin-top:6px">Отмена</button>
      </div>`;
    overlay.appendChild(modal);
    modal.addEventListener('click', (e) => {
      const c = e.target?.dataset?.choice;
      if (c) {
        document.body.removeChild(overlay);
        resolve(c);
      }
    });
    document.body.appendChild(overlay);
  });
}

function activityBindInput() {
  const inputEl = document.getElementById('activity-input');
  if (!inputEl || inputEl._bound) return;
  inputEl._bound = true;
  inputEl.addEventListener('keydown', function (e) {
    if (e.key === 'Enter') {
      e.preventDefault();
      activitySubmitInput();
    } else if (e.key === 'Escape') {
      e.preventDefault();
      inputEl.value = '';
      inputEl.style.display = 'none';
      _activitySetInputVisible(false);
      const startBtn = document.getElementById('activity-start-btn');
      if (startBtn) startBtn.textContent = '＋ Начать';
    }
  });
}

// ── Timeline: горизонтальная лента 0-24h за сегодня ──────────────────
const _ACTIVITY_CATEGORY_COLOR = {
  work:     '#6366f1',
  food:     '#f59e0b',
  health:   '#10b981',
  social:   '#ec4899',
  learning: '#8b5cf6',
  uncategorized: '#52525b',
};

async function activityRenderTimeline() {
  const svg = document.getElementById('activity-timeline-svg');
  const badge = document.getElementById('activity-timeline-badge');
  if (!svg) return;
  try {
    const r = await fetch('/activity/history?limit=200');
    const d = await r.json();
    const acts = (d.activities || []).slice();
    // Фильтр на сегодня (локальный день)
    const now = new Date();
    const dayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
    const dayEnd = dayStart + 86400;
    const today = acts.filter(a => {
      const s = a.started_at || 0;
      const e = a.stopped_at || (now.getTime() / 1000);
      return e >= dayStart && s <= dayEnd;
    });

    // viewBox: 1440 minutes × 56 height
    svg.innerHTML = '';
    // Вертикальные линии каждые 6 часов (6/12/18)
    [6, 12, 18].forEach(h => {
      const x = h * 60;
      const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      line.setAttribute('x1', x); line.setAttribute('x2', x);
      line.setAttribute('y1', 0); line.setAttribute('y2', 56);
      line.setAttribute('stroke', '#1f1f23');
      line.setAttribute('stroke-width', '1');
      svg.appendChild(line);
    });
    // Сейчас-маркер
    const nowMin = ((now.getTime() / 1000) - dayStart) / 60;
    if (nowMin >= 0 && nowMin <= 1440) {
      const nl = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      nl.setAttribute('x1', nowMin); nl.setAttribute('x2', nowMin);
      nl.setAttribute('y1', 0); nl.setAttribute('y2', 56);
      nl.setAttribute('stroke', '#ef4444');
      nl.setAttribute('stroke-width', '1');
      nl.setAttribute('stroke-dasharray', '3,3');
      svg.appendChild(nl);
    }

    today.forEach(a => {
      const s = Math.max(dayStart, a.started_at || dayStart);
      const e = Math.min(dayEnd, a.stopped_at || (now.getTime() / 1000));
      const x1 = Math.max(0, (s - dayStart) / 60);
      const x2 = Math.min(1440, (e - dayStart) / 60);
      const w = Math.max(1, x2 - x1);
      const color = _ACTIVITY_CATEGORY_COLOR[a.category || 'uncategorized']
                 || _ACTIVITY_CATEGORY_COLOR.uncategorized;
      const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      rect.setAttribute('class', 'tl-block');
      rect.setAttribute('x', x1);
      rect.setAttribute('y', a.status === 'active' ? 6 : 8);
      rect.setAttribute('width', w);
      rect.setAttribute('height', a.status === 'active' ? 44 : 40);
      rect.setAttribute('rx', 3);
      rect.setAttribute('fill', color);
      rect.setAttribute('fill-opacity', a.status === 'active' ? 0.95 : 0.75);
      rect.setAttribute('data-id', a.id);
      const dur = Math.round(((e - s)) / 60);
      const startTime = new Date(s * 1000).toLocaleTimeString('ru-RU', {hour:'2-digit', minute:'2-digit'});
      const title = document.createElementNS('http://www.w3.org/2000/svg', 'title');
      title.textContent = `${a.name} · ${a.category || 'uncategorized'} · ${startTime} · ${dur} мин`;
      rect.appendChild(title);
      rect.addEventListener('click', () => activityShowEditPopup(a));
      svg.appendChild(rect);
    });

    if (badge) {
      const totalMin = today.reduce((acc, a) => {
        const s = Math.max(dayStart, a.started_at || dayStart);
        const e = Math.min(dayEnd, a.stopped_at || (now.getTime() / 1000));
        return acc + Math.max(0, (e - s) / 60);
      }, 0);
      badge.textContent = `· ${today.length} задач · ${(totalMin / 60).toFixed(1)}ч`;
    }
  } catch (e) { /* silent */ }
}

// ── Plan: карта будущего (events + recurring habits) ─────────────────
async function planRender() {
  const host = document.getElementById('plan-list');
  const badge = document.getElementById('plan-badge');
  if (!host) return;
  try {
    // Unified: plans (time-boxed events) + recurring goals (частотные привычки)
    const [planR, recR] = await Promise.all([
      fetch('/plan/today').then(r => r.json()),
      fetch('/goals/recurring').then(r => r.json()).catch(_ => ({recurring:[]})),
    ]);
    const plans = planR.schedule || [];
    const recs = (recR.recurring || []).filter(p => p.active_today !== false);

    // Unified badge counter: plans (todo) + recurring (lagging)
    if (badge) {
      const planTodo = plans.filter(i => !i.done && !i.skipped).length;
      const recLag = recs.filter(p => (p.lag || 0) > 0).length;
      const total = planTodo + recLag;
      badge.textContent = total ? `· ${total}` : '';
    }

    if (!plans.length && !recs.length) {
      host.innerHTML = '<div style="padding:10px;color:#52525b;font-size:11px;text-align:center">Пусто на сегодня. Добавь событие ниже или привычку в 🎯 Цели.</div>';
      return;
    }

    // ─── plans block (time-boxed events) ───
    const now = Date.now() / 1000;
    const plansHtml = plans.map(it => {
      const t = new Date((it.planned_ts || 0) * 1000).toLocaleTimeString('ru-RU', {hour:'2-digit', minute:'2-digit'});
      const cls = it.done ? 'done' : (it.skipped ? 'skipped' : (it.planned_ts && it.planned_ts < now - 3600 ? 'overdue' : ''));
      const badges = [];
      if (it.kind === 'recurring') {
        const streakStr = it.streak > 0 ? `🔥${it.streak}` : '↻';
        badges.push(`<span class="plan-badge plan-badge-${it.streak > 0 ? 'streak' : 'recurring'}">${streakStr}</span>`);
      }
      // Бейдж linked goal
      if (it.goal_id) badges.push(`<span class="plan-badge" style="background:#052e16;color:#86efac" title="связано с привычкой">♻</span>`);
      if (it.category) badges.push(`<span class="plan-badge">${_esc(it.category)}</span>`);
      if (it.expected_difficulty) badges.push(`<span class="plan-badge plan-badge-diff">диф ${it.expected_difficulty}</span>`);
      const forDate = it.for_date || '';
      const actions = (it.done || it.skipped)
        ? ''
        : `<button class="plan-btn done" title="Выполнено" onclick="planCompleteClick('${_esc(it.id)}','${_esc(forDate)}',event)">✓</button>
           <button class="plan-btn skip" title="Пропустить" onclick="planSkipClick('${_esc(it.id)}','${_esc(forDate)}',event)">✕</button>`;
      return `<div class="plan-item ${cls}">
        <span class="plan-time">${t}</span>
        <span class="plan-name">${_esc(it.name || '—')}</span>
        <span class="plan-badges">${badges.join('')}</span>
        <span class="plan-actions">
          ${actions}
          <button class="plan-btn" title="Удалить" onclick="planDeleteClick('${_esc(it.id)}',event)">🗑</button>
        </span>
      </div>`;
    }).join('');

    // ─── recurring goals block (habits без жёсткого времени) ───
    const recsHtml = recs.map(p => {
      let countStr, periodStr;
      if (p.period === 'week') {
        countStr = `${p.done_this_week || 0}/${p.times_per_week || 0}`;
        periodStr = ' /нед';
      } else {
        countStr = `${p.done_today || 0}/${p.times_per_day || 0}`;
        periodStr = ' /день';
      }
      const lag = p.lag || 0;
      const lagMark = lag > 0 ? ` <span style="color:#f59e0b">· отстаёт ${lag}</span>` : '';
      const textAttr = (p.text || '').replace(/'/g, "&#39;");
      return `<div class="plan-item plan-item-habit">
        <span class="plan-time">♻</span>
        <span class="plan-name">${_esc(p.text)}</span>
        <span class="plan-badges">
          <span class="plan-badge" style="background:#052e16;color:#86efac"><b>${countStr}</b>${periodStr}</span>
          ${lagMark}
        </span>
        <span class="plan-actions">
          <button class="plan-btn done" title="+1 выполнил"
            onclick="recurringInstanceFromPlan('${p.goal_id}',event)">+1</button>
          <button class="plan-btn" title="Спросить ассистента"
            onclick="goalAskHelp('${textAttr}')">?</button>
        </span>
      </div>`;
    }).join('');

    // Combined: plans сверху (time-sorted), recurring внизу
    let html = '';
    if (plansHtml) html += plansHtml;
    if (recsHtml) {
      if (plansHtml) html += '<div class="plan-divider">— привычки —</div>';
      html += recsHtml;
    }
    host.innerHTML = html;
  } catch (e) { console.warn('[plan] render failed:', e); }
}

// recurring instance из plan-UI (refresh = и plan-день, и goals-modal)
async function recurringInstanceFromPlan(goalId, ev) {
  if (ev) ev.stopPropagation();
  if (!goalId) return;
  try {
    await fetch('/goals/instance', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({id: goalId, note: 'plan-day UI'}),
    });
    await planRender();
    // goals modal тоже может быть открыт
    if (typeof _refreshGoals === 'function' &&
        document.getElementById('goals-modal') &&
        document.getElementById('goals-modal').style.display !== 'none') {
      await _refreshGoals();
    }
  } catch(e) { console.warn('[plan] +1 failed:', e); }
}

async function planAddNew() {
  const name = (document.getElementById('plan-name').value || '').trim();
  if (!name) return;
  const category = document.getElementById('plan-category').value || null;
  const time = document.getElementById('plan-time').value || '09:00';
  const diff = document.getElementById('plan-difficulty').value;
  const goalLink = (document.getElementById('plan-goal-link')
                     && document.getElementById('plan-goal-link').value) || '';
  const body = { name, category };
  // Plan — time-boxed event. Для recurring-привычек используется 🎯 → Привычки.
  // Если нужно линковать plan к существующей привычке — поле plan-goal-link.
  const today = new Date();
  const [h, m] = time.split(':').map(x => parseInt(x, 10) || 0);
  const ts = new Date(today.getFullYear(), today.getMonth(), today.getDate(), h, m).getTime() / 1000;
  body.ts_start = ts;
  if (diff) body.expected_difficulty = parseInt(diff, 10);
  if (goalLink) body.goal_id = goalLink;
  try {
    await fetch('/plan/add', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(body),
    });
    document.getElementById('plan-name').value = '';
    document.getElementById('plan-difficulty').value = '';
    const glEl = document.getElementById('plan-goal-link');
    if (glEl) glEl.value = '';
    await planRender();
  } catch (e) { /* silent */ }
}

// Populate «привязать к привычке» dropdown активными recurring goals
async function planLinkRefresh() {
  const sel = document.getElementById('plan-goal-link');
  if (!sel) return;
  try {
    const r = await fetch('/goals/recurring').then(r => r.json());
    const items = r.recurring || [];
    // Сохранить выбранное
    const cur = sel.value;
    sel.innerHTML = '<option value="">без привычки</option>';
    items.forEach(p => {
      const opt = document.createElement('option');
      opt.value = p.goal_id;
      opt.textContent = '♻ ' + (p.text || '—').slice(0, 40);
      sel.appendChild(opt);
    });
    if (cur) sel.value = cur;
  } catch (e) { /* silent */ }
}

async function planCompleteClick(id, forDate, ev) {
  if (ev) ev.stopPropagation();
  // Optional: quick prompt for actual difficulty (для surprise feed)
  const diffStr = prompt('Фактическая сложность 1-5 (Enter = не указывать):');
  const body = { id, for_date: forDate || undefined };
  const diff = parseInt(diffStr, 10);
  if (!isNaN(diff) && diff >= 1 && diff <= 5) body.actual_difficulty = diff;
  try {
    const r = await fetch('/plan/complete', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(body),
    }).then(r => r.json());
    // Если plan был linked к recurring — уведомим в chat
    if (r && r.linked_goal) {
      const lg = r.linked_goal;
      const p = lg.progress || {};
      const done = p.period === 'week'
        ? `${p.done_this_week || 0}/${p.times_per_week || 0} /нед`
        : `${p.done_today || 0}/${p.times_per_day || 0} /день`;
      if (typeof assistAddMsg === 'function') {
        assistAddMsg('assistant',
          `♻✓ Plan «${lg.goal_text}» увеличил прогресс привычки — ${done}`);
      }
    }
    await planRender();
  } catch (e) { /* silent */ }
}

async function planSkipClick(id, forDate, ev) {
  if (ev) ev.stopPropagation();
  const reason = prompt('Причина пропуска (опционально):') || '';
  try {
    await fetch('/plan/skip', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ id, for_date: forDate || undefined, reason }),
    });
    await planRender();
  } catch (e) { /* silent */ }
}

// Plan reminder «Начать сейчас» → создаёт activity + complete plan
async function planReminderStart(planId, name, category, forDate, btn) {
  try {
    // Старт activity с тем же name+category
    await fetch('/activity/start', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({name, category: category || null})
    });
    // Отмечаем plan как completed (for_date = сегодня)
    await fetch('/plan/complete', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({id: planId, for_date: forDate || new Date().toISOString().slice(0,10)})
    });
    if (btn) btn.closest('.assist-msg').remove();
    activityRefresh();
    planRender();
  } catch (e) { /* silent */ }
}

async function planDeleteClick(id, ev) {
  if (ev) ev.stopPropagation();
  if (!confirm('Удалить?')) return;
  try {
    await fetch('/plan/delete', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ id }),
    });
    await planRender();
  } catch (e) { /* silent */ }
}

// ── W12 part А: Tasks backlog UI ──────────────────────────────────────

async function tasksRender() {
  const host = document.getElementById('tasks-list');
  const badge = document.getElementById('tasks-badge');
  if (!host) return;
  // Bind power sliders в add form (idempotent через dataset.bound).
  _powerInitAll('#tasks-power-grid');
  try {
    // Backlog (живые) — backlog/scheduled/deferred/in_progress
    const liveStatuses = ['backlog', 'scheduled', 'deferred', 'in_progress'];
    const responses = await Promise.all(liveStatuses.map(s =>
      fetch(`/tasks?status=${s}&limit=200`).then(r => r.json()).catch(_ => ({tasks:[]}))
    ));
    const all = responses.flatMap(r => r.tasks || []);
    // Sort: in_progress first, then deadline urgent, then touched, then created desc
    const now = Date.now() / 1000;
    all.sort((a, b) => {
      const prio = (t) => {
        if (t.status === 'in_progress') return 5;
        if (t.deadline && t.deadline - now < 48 * 3600) return 4;
        if (t.touched_today) return 3;
        if (t.status === 'deferred') return 2;
        if (t.status === 'scheduled') return 1;
        return 0;
      };
      const pa = prio(a), pb = prio(b);
      if (pa !== pb) return pb - pa;
      return (b.created_at || 0) - (a.created_at || 0);
    });

    if (badge) {
      badge.textContent = all.length ? `· ${all.length}` : '';
    }
    if (!all.length) {
      host.innerHTML = '<div style="padding:10px;color:#52525b;font-size:11px;text-align:center">Backlog пуст. Добавь задачу ниже.</div>';
      return;
    }

    const html = all.map(t => {
      const cls = (t.status === 'in_progress') ? 'overdue' :
                  (t.touched_today ? 'streak' : '');
      const badges = [];
      if (t.status === 'in_progress') badges.push('<span class="plan-badge plan-badge-streak">▶ active</span>');
      else if (t.touched_today) badges.push('<span class="plan-badge plan-badge-streak">🔄 touched</span>');
      else if (t.status === 'scheduled') badges.push('<span class="plan-badge">📅 scheduled</span>');
      else if (t.status === 'deferred') badges.push('<span class="plan-badge">⏸ deferred</span>');
      const linkedGoalIds = Array.isArray(t.parent_goal_ids) ? t.parent_goal_ids : [];
      linkedGoalIds.forEach(gid => {
        const goalText = _tasksGoalsCache[gid] || gid;
        badges.push(`<span class="plan-badge" style="background:#052e16;color:#86efac" title="связано с целью: ${_esc(goalText)}">♻ ${_esc(goalText.slice(0,30))}</span>`);
      });
      if (t.category) badges.push(`<span class="plan-badge">${_esc(t.category)}</span>`);
      if (t.estimated_complexity != null) {
        const cmpx = t.estimated_complexity;
        const emoji = cmpx <= 0.3 ? '🟢' : (cmpx <= 0.5 ? '🟡' : '🔴');
        badges.push(`<span class="plan-badge">${emoji} ${cmpx.toFixed(1)}</span>`);
      }
      if (t.estimated_duration_min) badges.push(`<span class="plan-badge">${t.estimated_duration_min}мин</span>`);
      if (t.deadline) {
        const dlMins = Math.round((t.deadline - now) / 60);
        if (dlMins < 60 * 48) {
          const dlText = dlMins < 60 ? `${dlMins}м` : `${Math.round(dlMins/60)}ч`;
          badges.push(`<span class="plan-badge plan-badge-diff">⏰ ${dlText}</span>`);
        }
      }

      // ⚙ — open inline Power inputs editor для post-factum revision
      // (V/U/interest + contours). На rendere показывает текущие values если
      // были заданы; ↺ сбрасывает в auto (= field в backend становится None
      // при clearing? нет — `update_task_estimates` skips None silently, не
      // ставит None обратно. То есть «↺ + сохранить» = no-op. Это OK).
      const editBtn = `<button class="plan-btn skip" title="Power inputs (V/U/interest/contours)" onclick="tasksToggleEstimates('${_esc(t.id)}', event)">⚙</button>`;
      const actions = (t.status === 'in_progress')
        ? `<span style="font-size:11px;color:#52525b">в работе…</span> ${editBtn}`
        : `<button class="plan-btn done" title="Запустить" onclick="tasksStartItem('${_esc(t.id)}', event)">▶</button>
           <button class="plan-btn done" title="Готово" onclick="tasksDoneItem('${_esc(t.id)}', event)">✓</button>
           <button class="plan-btn skip" title="Перенести" onclick="tasksDeferItem('${_esc(t.id)}', event)">⏭</button>
           <button class="plan-btn skip" title="Отменить" onclick="tasksAbandonItem('${_esc(t.id)}', event)">✕</button>
           ${editBtn}`;

      return `<div class="plan-item ${cls}" data-task-id="${_esc(t.id)}">
        <span class="plan-name">${_esc(t.text || '—')}</span>
        <span class="plan-badges">${badges.join('')}</span>
        <span class="plan-actions">${actions}</span>
      </div>`;
    }).join('');
    host.innerHTML = html;
  } catch (e) {
    host.innerHTML = '<div style="color:#ef4444;padding:8px;font-size:11px">Ошибка загрузки backlog</div>';
  }
}

// ── Power inputs sliders (V/U/interest + 3 contours) ──────────────────
// Контракт: cell.classList.contains('auto-mode') === slider untouched (skip
// при submit). Любой touch (input/change) или suggest-fill снимает auto.

function _powerInitSlider(cell) {
  const slider = cell.querySelector('input[type=range]');
  const valSpan = cell.querySelector('.plan-power-val');
  if (!slider || !valSpan) return;
  if (slider.dataset.bound === '1') return;
  slider.dataset.bound = '1';
  const update = (touched) => {
    if (touched) cell.classList.remove('auto-mode');
    valSpan.textContent = cell.classList.contains('auto-mode')
      ? '—' : parseFloat(slider.value).toFixed(2);
  };
  slider.addEventListener('input', () => update(true));
  update(false);
}
function _powerInitAll(rootSel) {
  document.querySelectorAll(rootSel + ' .plan-power-cell').forEach(_powerInitSlider);
}
function _powerReadGrid(rootSel) {
  // Returns {volume?, uncertainty?, interest?, contours?} — только touched
  // sliders. contours включается только если хотя бы один из 3 touched →
  // auto-renormalize в backend `_clamp_contours`.
  const out = {};
  const cont = {};
  let contTouched = 0;
  document.querySelectorAll(rootSel + ' .plan-power-cell').forEach(cell => {
    const slider = cell.querySelector('input[type=range]');
    if (!slider) return;
    const field = cell.dataset.field;
    const isAuto = cell.classList.contains('auto-mode');
    if (cell.classList.contains('plan-power-contour')) {
      if (!isAuto) {
        cont[field] = parseFloat(slider.value);
        contTouched++;
      }
    } else if (!isAuto) {
      out[field] = parseFloat(slider.value);
    }
  });
  if (contTouched > 0) {
    // Заполнить недостающие контуры текущим (auto) значением — backend
    // нормализует sum=1.
    const ALL = ['phys','affect','cogload'];
    ALL.forEach(k => {
      if (!(k in cont)) {
        const cell = document.querySelector(rootSel + ' .plan-power-cell[data-field="' + k + '"]');
        const slider = cell ? cell.querySelector('input[type=range]') : null;
        cont[k] = slider ? parseFloat(slider.value) : 0;
      }
    });
    out.contours = cont;
  }
  return out;
}
function _powerSetGrid(rootSel, vals) {
  // vals: {volume?, uncertainty?, interest?, contours?: {phys, affect, cogload}}.
  // Sets sliders + removes auto-mode для каждого provided field.
  const setCell = (field, value) => {
    if (value == null || isNaN(value)) return;
    const cell = document.querySelector(rootSel + ' .plan-power-cell[data-field="' + field + '"]');
    if (!cell) return;
    const slider = cell.querySelector('input[type=range]');
    if (!slider) return;
    slider.value = String(value);
    cell.classList.remove('auto-mode');
    const valSpan = cell.querySelector('.plan-power-val');
    if (valSpan) valSpan.textContent = parseFloat(slider.value).toFixed(2);
  };
  if (vals.V != null) setCell('volume', vals.V);
  if (vals.U != null) setCell('uncertainty', vals.U);
  if (vals.volume != null) setCell('volume', vals.volume);
  if (vals.uncertainty != null) setCell('uncertainty', vals.uncertainty);
  if (vals.interest != null) setCell('interest', vals.interest);
  if (vals.contours) {
    setCell('phys',    vals.contours.phys);
    setCell('affect',  vals.contours.affect);
    setCell('cogload', vals.contours.cogload);
  }
}
function _powerClearGrid(rootSel) {
  document.querySelectorAll(rootSel + ' .plan-power-cell').forEach(cell => {
    cell.classList.add('auto-mode');
    const valSpan = cell.querySelector('.plan-power-val');
    if (valSpan) valSpan.textContent = '—';
  });
}

async function tasksSuggestPower() {
  const text = (document.getElementById('tasks-text').value || '').trim();
  const msg = document.getElementById('tasks-power-msg');
  if (msg) { msg.className = 'plan-power-msg'; msg.textContent = ''; }
  if (!text) {
    if (msg) { msg.className = 'plan-power-msg error'; msg.textContent = 'нужен текст задачи'; }
    return;
  }
  const category = document.getElementById('tasks-category').value || null;
  if (msg) msg.textContent = '🤖 анализ…';
  try {
    const r = await fetch('/tasks/suggest-power', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ text, category }),
    });
    if (!r.ok) {
      if (msg) { msg.className = 'plan-power-msg error'; msg.textContent = 'нет данных'; }
      return;
    }
    const data = await r.json();
    _powerSetGrid('#tasks-power-grid', data);
    // Pre-select covers (recurring/oneshot) в multi-select goals
    const goalsSel = document.getElementById('tasks-goals');
    if (goalsSel && Array.isArray(data.covers)) {
      const coverSet = new Set(data.covers);
      Array.from(goalsSel.options).forEach(o => {
        if (coverSet.has(o.value)) o.selected = true;
      });
    }
    // Render warnings: covers (info) + violates (warning chip)
    _renderPowerSuggestionChips('#tasks-power-actions-host',
                                  data.covers, data.violates);
    if (msg) {
      msg.className = 'plan-power-msg ok';
      const tip = data.llm_ok ? (data.reason || 'готово')
                              : 'LLM offline — interest/contours из substrate';
      msg.textContent = tip.slice(0, 90);
    }
  } catch (e) {
    if (msg) { msg.className = 'plan-power-msg error'; msg.textContent = 'ошибка'; }
  }
}

// Render covers/violates chips под Power inputs actions row.
// Hostsel — селектор контейнера в котором мы создаём/обновляем .plan-suggest-chips.
function _renderPowerSuggestionChips(hostSel, covers, violates) {
  const actions = document.querySelector(hostSel) ||
                  document.querySelector('.plan-power-details .plan-power-actions');
  if (!actions) return;
  const parent = actions.parentElement;
  if (!parent) return;
  let row = parent.querySelector('.plan-suggest-chips');
  if (row) row.remove();
  const cov = Array.isArray(covers) ? covers : [];
  const vio = Array.isArray(violates) ? violates : [];
  if (!cov.length && !vio.length) return;
  row = document.createElement('div');
  row.className = 'plan-suggest-chips';
  const fmt = (gid, kind) => {
    const text = _tasksGoalsCache[gid] || gid;
    return `<span class="plan-suggest-chip ${kind}" title="${kind === 'cover' ? 'продвигает цель' : 'нарушает constraint'}: ${_esc(text)}">${kind === 'cover' ? '♻' : '⚠'} ${_esc(text.slice(0,30))}</span>`;
  };
  row.innerHTML = cov.map(g => fmt(g, 'cover')).join('') +
                  vio.map(g => fmt(g, 'violate')).join('');
  parent.insertBefore(row, actions.nextSibling);
}

function tasksClearPower() {
  _powerClearGrid('#tasks-power-grid');
  const msg = document.getElementById('tasks-power-msg');
  if (msg) { msg.className = 'plan-power-msg'; msg.textContent = ''; }
  // Снять suggest chips
  const chips = document.querySelector('.plan-power-details .plan-suggest-chips');
  if (chips) chips.remove();
}

async function tasksAddNew() {
  const text = (document.getElementById('tasks-text').value || '').trim();
  if (!text) return;
  _powerInitAll('#tasks-power-grid');  // idempotent — на случай первого add до open details
  const category = document.getElementById('tasks-category').value || null;
  const cmpxStr = document.getElementById('tasks-complexity').value;
  const durationStr = document.getElementById('tasks-duration').value;
  const goalSel = document.getElementById('tasks-goals');
  const goalIds = goalSel
    ? Array.from(goalSel.selectedOptions).map(o => o.value).filter(Boolean)
    : [];
  const body = { text };
  if (category) body.category = category;
  if (cmpxStr) body.estimated_complexity = parseFloat(cmpxStr);
  if (durationStr) {
    const d = parseInt(durationStr, 10);
    if (!isNaN(d) && d > 0) body.estimated_duration_min = d;
  }
  if (goalIds.length) body.parent_goal_ids = goalIds;
  Object.assign(body, _powerReadGrid('#tasks-power-grid'));
  try {
    const r = await fetch('/tasks/add', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(body),
    });
    if (!r.ok) {
      const err = await r.json().catch(_ => ({error:'fail'}));
      alert('Ошибка: ' + (err.error || 'неизвестно'));
      return;
    }
    document.getElementById('tasks-text').value = '';
    document.getElementById('tasks-duration').value = '';
    document.getElementById('tasks-complexity').value = '';
    if (goalSel) Array.from(goalSel.options).forEach(o => o.selected = false);
    tasksClearPower();
    await tasksRender();
  } catch (e) { /* silent */ }
}

// Populate «к целям» multi-select (multi-goal attachment, todo-20).
// Cache в _tasksGoalsCache для resolve goal text → badge в tasksRender.
let _tasksGoalsCache = {};
async function tasksGoalLinkRefresh() {
  const sel = document.getElementById('tasks-goals');
  try {
    const r = await fetch('/goals?status=open&limit=50').then(r => r.json());
    const items = r.goals || [];
    _tasksGoalsCache = {};
    items.forEach(g => {
      _tasksGoalsCache[g.id] = (g.text || '').slice(0, 80);
    });
    if (!sel) return;
    const prevSelected = new Set(
      Array.from(sel.selectedOptions).map(o => o.value)
    );
    sel.innerHTML = '';
    items.forEach(g => {
      const opt = document.createElement('option');
      opt.value = g.id;
      const kindEmoji = (g.kind === 'recurring') ? '♻ '
                     : (g.kind === 'constraint') ? '🚫 ' : '🎯 ';
      opt.textContent = kindEmoji + (g.text || '—').slice(0, 50);
      if (prevSelected.has(g.id)) opt.selected = true;
      sel.appendChild(opt);
    });
  } catch (e) { /* silent */ }
}

// Inline post-factum estimates editor. Toggles row под task с 6 sliders
// + 🤖 Suggest + 💾 Save. Save calls POST /tasks/<id>/estimates.
async function tasksToggleEstimates(id, ev) {
  if (ev) ev.stopPropagation();
  const item = document.querySelector(`.plan-item[data-task-id="${id}"]`);
  if (!item) return;
  const existing = item.nextElementSibling;
  if (existing && existing.classList.contains('plan-estimates-editor')
      && existing.dataset.taskId === id) {
    existing.remove();
    return;
  }
  // Закрыть любой другой open editor (одновременно один)
  document.querySelectorAll('.plan-estimates-editor').forEach(e => e.remove());

  // Получить текущие values из task (для preset sliders).
  let task = null;
  try {
    const r = await fetch(`/tasks?limit=500`).then(r => r.json());
    task = (r.tasks || []).find(t => t.id === id) || null;
  } catch (e) { /* silent */ }

  const gridId = `estimates-grid-${id}`;
  const msgId  = `estimates-msg-${id}`;
  const cell = (field, label, fallback, isCont) => {
    const cls = 'plan-power-cell auto-mode' + (isCont ? ' plan-power-contour' : '');
    const v = (task && task[field] != null) ? task[field]
              : (task && field === 'phys' && task.contours) ? task.contours.phys
              : (task && field === 'affect' && task.contours) ? task.contours.affect
              : (task && field === 'cogload' && task.contours) ? task.contours.cogload
              : fallback;
    const has = (task && (
      (field === 'volume' || field === 'uncertainty' || field === 'interest')
        ? task[field] != null
        : (task.contours != null)
    ));
    return `<label class="${cls}${has ? '' : ''}" data-field="${field}">
      <span class="plan-power-label">${label} <span class="plan-power-val">${has ? parseFloat(v).toFixed(2) : '—'}</span></span>
      <input type="range" min="0" max="1" step="0.05" value="${v}">
    </label>`;
  };

  const goalsId = `estimates-goals-${id}`;
  const linkedSet = new Set(Array.isArray(task?.parent_goal_ids) ? task.parent_goal_ids : []);
  const goalsOptionsHtml = Object.entries(_tasksGoalsCache).map(([gid, text]) =>
    `<option value="${_esc(gid)}"${linkedSet.has(gid) ? ' selected' : ''}>♻ ${_esc(text.slice(0,50))}</option>`
  ).join('');

  const editor = document.createElement('div');
  editor.className = 'plan-estimates-editor';
  editor.dataset.taskId = id;
  editor.innerHTML = `
    <div class="plan-power-grid" id="${gridId}">
      ${cell('volume',      'V',           0.5, false)}
      ${cell('uncertainty', 'U',           0.3, false)}
      ${cell('interest',    'интерес',     0.5, false)}
      ${cell('phys',        '🏃 phys',     0.2, true)}
      ${cell('affect',      '❤ affect',    0.3, true)}
      ${cell('cogload',     '🧠 cog',      0.5, true)}
    </div>
    <div class="plan-estimates-goals-row">
      <label class="plan-estimates-goals-label">Цели:</label>
      <select id="${goalsId}" multiple size="2" title="Ctrl-click для нескольких">
        ${goalsOptionsHtml || '<option value="" disabled>нет открытых целей</option>'}
      </select>
      <button class="plan-btn" onclick="tasksSaveGoals('${id}')">💾 Goals</button>
    </div>
    <div class="plan-power-actions">
      <button class="plan-btn" onclick="tasksSuggestEstimates('${id}')">🤖 Оценить</button>
      <button class="plan-btn done" onclick="tasksSaveEstimates('${id}')">💾 Сохранить</button>
      <button class="plan-btn skip" onclick="tasksToggleEstimates('${id}', event)">×</button>
      <span id="${msgId}" class="plan-power-msg"></span>
    </div>
  `;
  // Если task имел values — снять auto-mode на этих cell'ах.
  item.insertAdjacentElement('afterend', editor);
  if (task) {
    const setIfHas = (field, value) => {
      if (value == null) return;
      const c = editor.querySelector(`.plan-power-cell[data-field="${field}"]`);
      if (c) {
        c.classList.remove('auto-mode');
        const vs = c.querySelector('.plan-power-val');
        if (vs) vs.textContent = parseFloat(value).toFixed(2);
      }
    };
    setIfHas('volume',      task.volume);
    setIfHas('uncertainty', task.uncertainty);
    setIfHas('interest',    task.interest);
    if (task.contours) {
      setIfHas('phys',    task.contours.phys);
      setIfHas('affect',  task.contours.affect);
      setIfHas('cogload', task.contours.cogload);
    }
  }
  _powerInitAll('#' + gridId);
}

async function tasksSaveGoals(id) {
  const sel = document.getElementById(`estimates-goals-${id}`);
  const goal_ids = sel
    ? Array.from(sel.selectedOptions).map(o => o.value).filter(Boolean)
    : [];
  const msg = document.getElementById(`estimates-msg-${id}`);
  try {
    const r = await fetch(`/tasks/${id}/goals`, {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ goal_ids }),
    });
    if (!r.ok) {
      if (msg) { msg.className = 'plan-power-msg error'; msg.textContent = 'ошибка goals'; }
      return;
    }
    if (msg) {
      msg.className = 'plan-power-msg ok';
      msg.textContent = goal_ids.length
        ? `✓ привязано к ${goal_ids.length} целям`
        : '✓ цели отвязаны';
    }
    setTimeout(() => tasksRender(), 400);
  } catch (e) {
    if (msg) { msg.className = 'plan-power-msg error'; msg.textContent = 'ошибка'; }
  }
}

async function tasksSuggestEstimates(id) {
  const editor = document.querySelector(`.plan-estimates-editor[data-task-id="${id}"]`);
  if (!editor) return;
  const item = document.querySelector(`.plan-item[data-task-id="${id}"]`);
  const text = item ? (item.querySelector('.plan-name')?.textContent || '').trim() : '';
  const catBadge = item ? Array.from(item.querySelectorAll('.plan-badge'))
    .map(b => b.textContent.trim())
    .find(t => ['food','work','health','social','learning'].includes(t)) : null;
  const msg = document.getElementById(`estimates-msg-${id}`);
  if (msg) { msg.className = 'plan-power-msg'; msg.textContent = '🤖 анализ…'; }
  try {
    const r = await fetch('/tasks/suggest-power', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ text, category: catBadge || null }),
    });
    if (!r.ok) {
      if (msg) { msg.className = 'plan-power-msg error'; msg.textContent = 'нет данных'; }
      return;
    }
    const data = await r.json();
    _powerSetGrid(`#estimates-grid-${id}`, data);
    // Pre-select covers в editor goals select
    const goalsSel = document.getElementById(`estimates-goals-${id}`);
    if (goalsSel && Array.isArray(data.covers)) {
      const coverSet = new Set(data.covers);
      Array.from(goalsSel.options).forEach(o => {
        if (coverSet.has(o.value)) o.selected = true;
      });
    }
    // Render chips в editor
    const editor = document.querySelector(`.plan-estimates-editor[data-task-id="${id}"]`);
    if (editor) {
      const existing = editor.querySelector('.plan-suggest-chips');
      if (existing) existing.remove();
      const cov = Array.isArray(data.covers) ? data.covers : [];
      const vio = Array.isArray(data.violates) ? data.violates : [];
      if (cov.length || vio.length) {
        const row = document.createElement('div');
        row.className = 'plan-suggest-chips';
        const fmt = (gid, kind) => {
          const text = _tasksGoalsCache[gid] || gid;
          return `<span class="plan-suggest-chip ${kind}">${kind === 'cover' ? '♻' : '⚠'} ${_esc(text.slice(0,30))}</span>`;
        };
        row.innerHTML = cov.map(g => fmt(g, 'cover')).join('') +
                        vio.map(g => fmt(g, 'violate')).join('');
        editor.appendChild(row);
      }
    }
    if (msg) {
      msg.className = 'plan-power-msg ok';
      msg.textContent = (data.llm_ok ? (data.reason || 'готово')
                                     : 'LLM offline').slice(0, 90);
    }
  } catch (e) {
    if (msg) { msg.className = 'plan-power-msg error'; msg.textContent = 'ошибка'; }
  }
}

async function tasksSaveEstimates(id) {
  const body = _powerReadGrid(`#estimates-grid-${id}`);
  const msg = document.getElementById(`estimates-msg-${id}`);
  if (Object.keys(body).length === 0) {
    if (msg) { msg.className = 'plan-power-msg error'; msg.textContent = 'нечего сохранять'; }
    return;
  }
  try {
    const r = await fetch(`/tasks/${id}/estimates`, {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(body),
    });
    if (!r.ok) {
      if (msg) { msg.className = 'plan-power-msg error'; msg.textContent = 'ошибка save'; }
      return;
    }
    if (msg) { msg.className = 'plan-power-msg ok'; msg.textContent = '✓ сохранено'; }
    // Закрыть editor и обновить render через короткую паузу
    setTimeout(() => {
      const editor = document.querySelector(`.plan-estimates-editor[data-task-id="${id}"]`);
      if (editor) editor.remove();
      tasksRender();
    }, 400);
  } catch (e) {
    if (msg) { msg.className = 'plan-power-msg error'; msg.textContent = 'ошибка'; }
  }
}

async function tasksStartItem(id, ev) {
  if (ev) ev.stopPropagation();
  try {
    const r = await fetch(`/tasks/${id}/start`, {method:'POST'});
    if (!r.ok) {
      if (r.status === 409) {
        alert('Задача уже завершена или отменена');
      }
      return;
    }
    // Activity_log auto-стартует — UI обновим
    if (typeof activityRefresh === 'function') activityRefresh();
    await tasksRender();
  } catch (e) { /* silent */ }
}

async function tasksDoneItem(id, ev) {
  if (ev) ev.stopPropagation();
  try {
    await fetch(`/tasks/${id}/done`, {method:'POST'});
    await tasksRender();
  } catch (e) { /* silent */ }
}

async function tasksDeferItem(id, ev) {
  if (ev) ev.stopPropagation();
  // Optional: prompt for new deadline (default = no change)
  try {
    await fetch(`/tasks/${id}/defer`, {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({}),
    });
    await tasksRender();
  } catch (e) { /* silent */ }
}

async function tasksAbandonItem(id, ev) {
  if (ev) ev.stopPropagation();
  if (!confirm('Отменить задачу?')) return;
  try {
    await fetch(`/tasks/${id}/abandon`, {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({}),
    });
    await tasksRender();
  } catch (e) { /* silent */ }
}

// Briefing-card action: «Запустить задачу X» — действие task_start:<id>
async function tasksStartFromBriefing(taskId) {
  if (!taskId) return;
  try {
    const r = await fetch(`/tasks/${taskId}/start`, {method:'POST'});
    if (!r.ok) return;
    if (typeof activityRefresh === 'function') activityRefresh();
    if (document.getElementById('tasks-panel')?.open) await tasksRender();
  } catch (e) { /* silent */ }
}

// Evening retro: handler для estimate-кнопок (W12 part А Phase 3 data prep).
async function retroSetComplexity(taskId, value, btn) {
  if (!taskId) return;
  try {
    await fetch(`/tasks/${taskId}/complexity`, {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({value}),
    });
  } catch (e) { /* silent */ }
  // Удалить весь блок задачи (parent с .activity-btn group) после клика
  if (btn) {
    const block = btn.closest('div[style*="background:#27272a"]');
    if (block) {
      block.style.opacity = '0.5';
      block.innerHTML = `<div style="color:#10b981;font-size:11px">✓ Оценено как ${value}</div>`;
    }
  }
}

// ── History filter by category + days ────────────────────────────────
let _historyFilter = { category: '', days: 30 };
function activityFilterSet(category, days) {
  _historyFilter = { category: category || '', days: days || 30 };
  document.querySelectorAll('.activity-filter-chip').forEach(b => {
    b.classList.toggle('active', (b.dataset.cat || '') === (category || ''));
  });
  activityRenderHistory();
}

// ── History panel: все задачи (не только сегодня) с редактированием ──
async function activityRenderHistory() {
  const host = document.getElementById('activity-history-list');
  const badge = document.getElementById('activity-history-badge');
  if (!host) return;
  try {
    const params = new URLSearchParams();
    params.set('limit', '50');
    if (_historyFilter.category) params.set('category', _historyFilter.category);
    if (_historyFilter.days) params.set('days', String(_historyFilter.days));
    const r = await fetch('/activity/history?' + params.toString());
    const d = await r.json();
    const acts = (d.activities || []);
    if (!acts.length) {
      host.innerHTML = '<div style="padding:10px;color:#52525b;font-size:11px;text-align:center">История пуста</div>';
      if (badge) badge.textContent = '';
      return;
    }
    if (badge) badge.textContent = `· ${acts.length}`;
    host.innerHTML = acts.map(a => {
      const color = _ACTIVITY_CATEGORY_COLOR[a.category || 'uncategorized']
                 || _ACTIVITY_CATEGORY_COLOR.uncategorized;
      const startMs = (a.started_at || 0) * 1000;
      const dateStr = new Date(startMs).toLocaleDateString('ru-RU', {day:'2-digit', month:'2-digit'});
      const timeStr = new Date(startMs).toLocaleTimeString('ru-RU', {hour:'2-digit', minute:'2-digit'});
      const durMin = Math.round(((a.stopped_at || Date.now()/1000) - (a.started_at || 0)) / 60);
      const hours = Math.floor(durMin / 60);
      const mins = durMin % 60;
      const durStr = hours > 0 ? `${hours}ч ${mins}м` : `${mins}м`;
      const isActive = a.status === 'active';
      return `<div class="activity-history-item ${isActive ? 'active' : ''}" data-id="${_esc(a.id)}">
        <span class="hist-dot" style="background:${color}"></span>
        <span class="hist-name">${_esc(a.name || '—')}</span>
        <span class="hist-date">${dateStr} ${timeStr}</span>
        <span class="hist-dur">${durStr}</span>
        <span class="edit-hint">✎</span>
      </div>`;
    }).join('');
    // Wire clicks
    host.querySelectorAll('.activity-history-item').forEach(item => {
      item.addEventListener('click', () => {
        const id = item.dataset.id;
        const a = acts.find(x => x.id === id);
        if (a) activityShowEditPopup(a);
      });
    });
  } catch (e) { /* silent */ }
}

function _toLocalDatetimeInput(ts) {
  if (!ts) return '';
  const d = new Date(ts * 1000);
  const pad = n => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${pad(d.getMonth()+1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
}
function _fromLocalDatetimeInput(str) {
  if (!str) return null;
  const d = new Date(str);
  if (isNaN(d.getTime())) return null;
  return d.getTime() / 1000;
}

function activityShowEditPopup(a) {
  const popup = document.getElementById('activity-edit-popup');
  if (!popup) return;
  popup.style.display = '';
  const cats = ['work','food','health','social','learning','uncategorized'];
  const opts = cats.map(c =>
    `<option value="${c}" ${a.category === c ? 'selected' : ''}>${c}</option>`).join('');
  popup.innerHTML = `
    <div style="margin-bottom:8px;font-weight:500;">Редактировать задачу</div>
    <label>Название <input id="edit-act-name" type="text" value="${_esc(a.name || '')}"></label>
    <label>Категория <select id="edit-act-cat">${opts}</select></label>
    <label>Начало <input id="edit-act-start" type="datetime-local" value="${_toLocalDatetimeInput(a.started_at)}"></label>
    <label>Конец <input id="edit-act-end" type="datetime-local" value="${_toLocalDatetimeInput(a.stopped_at)}"></label>
    <div class="edit-actions">
      <button class="activity-btn activity-btn-primary" onclick="activityEditSave('${a.id}')">Сохранить</button>
      <button class="activity-btn activity-btn-danger" onclick="activityEditDelete('${a.id}')">Удалить</button>
      <button class="activity-btn" onclick="document.getElementById('activity-edit-popup').style.display='none'">Отмена</button>
    </div>
    <div id="edit-act-err" style="color:#ef4444;font-size:11px;margin-top:6px"></div>`;
}

async function activityEditSave(id) {
  const name = (document.getElementById('edit-act-name').value || '').trim();
  const category = document.getElementById('edit-act-cat').value;
  const startStr = document.getElementById('edit-act-start').value;
  const endStr = document.getElementById('edit-act-end').value;
  const started_at = _fromLocalDatetimeInput(startStr);
  const stopped_at = _fromLocalDatetimeInput(endStr);
  if (stopped_at && started_at && stopped_at <= started_at) {
    document.getElementById('edit-act-err').textContent = 'Конец должен быть > начала';
    return;
  }
  const fields = { name, category };
  if (started_at) fields.started_at = started_at;
  if (stopped_at) fields.stopped_at = stopped_at;
  try {
    const r = await fetch('/activity/update', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({id, fields}),
    });
    const d = await r.json();
    if (d.error) {
      document.getElementById('edit-act-err').textContent = d.error;
      return;
    }
    document.getElementById('activity-edit-popup').style.display = 'none';
    activityRenderTimeline();
    activityRenderHistory();
    activityRefresh();
  } catch (e) {
    document.getElementById('edit-act-err').textContent = String(e);
  }
}

async function activityEditDelete(id) {
  if (!confirm('Удалить задачу?')) return;
  try {
    await fetch('/activity/delete', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({id}),
    });
    document.getElementById('activity-edit-popup').style.display = 'none';
    activityRenderTimeline();
    activityRenderHistory();
    activityRefresh();
  } catch (e) { /* silent */ }
}

function activityInit() {
  activityBindInput();
  activityRefresh();
  // Обновление каждые 30с (активная задача + сегодняшний summary)
  setInterval(activityRefresh, 30000);
}
