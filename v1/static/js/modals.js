// ── Modals: profile / goals / weekly / checkin / bookmark ──────────────
//
// Все большие диалоги Baddle UI:
// - Weekly review (assistWeeklyReview / _renderWeeklyDigest / etc.)
// - Profile (profileOpen / Add / Remove / SetContext)
// - Goals (goalsOpen + sub-flows recurring/constraint/intent_confirm/clarify)
// - Daily check-in (openCheckin / saveCheckin)
// - Insight bookmark ⭐ (assistOpenBookmark / assistSaveBookmark)
//
// Зависит от global'ов: _esc / assistAddMsg / _chatStorePush / assistRenderCard /
// _refreshOutcome (если open) и многих helper'ов из cards.js.

//   assistToggleOutcome / assistOutcomeTab / _refreshOutcome / _renderOutcome*

// ── Weekly review modal ─────────────────────────────────────────────

async function assistWeeklyReview() {
  try {
    const r = await fetch('/assist/weekly', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({lang: 'ru'}),
    });
    const d = await r.json();
    document.getElementById('weekly-modal').style.display = 'flex';
    const sum = document.getElementById('weekly-summary');
    if (sum) sum.textContent = d.text || '';
    _renderWeeklyDaily(d.daily_series || []);
    _renderWeeklyModes(d.mode_counts || {});
    _renderWeeklyStreaks(d.streaks || {});
    _renderWeeklyRecommendations(d.recommendations || []);
    _renderWeeklyDigest(d.digest || {});
  } catch(e) { console.warn('[weekly] failed:', e); }
}

function _renderWeeklyDigest(digest) {
  let host = document.getElementById('weekly-digest');
  if (!host) {
    const body = document.querySelector('#weekly-modal .weekly-body') || document.getElementById('weekly-modal');
    if (!body) return;
    host = document.createElement('div');
    host.id = 'weekly-digest';
    host.className = 'weekly-chart-block';
    host.style.cssText = 'margin-top:8px';
    body.appendChild(host);
  }
  if (!digest || Object.keys(digest).length === 0) { host.innerHTML = ''; return; }

  const blocks = [];

  // Habits
  if (digest.habits && !digest.habits.error) {
    const h = digest.habits;
    const rate = h.rate !== null ? Math.round(h.rate * 100) + '%' : '—';
    const topHtml = (h.top || []).map(t => `<li>${_esc(t.name)} <span style="color:#71717a">${t.done}/${t.planned}</span></li>`).join('');
    blocks.push(`<div class="digest-block">
      <div class="digest-title">🔁 Habits · ${h.completed}/${h.planned} · ${rate}</div>
      ${topHtml ? `<ul class="digest-list">${topHtml}</ul>` : ''}
    </div>`);
  }

  // Food
  if (digest.food && !digest.food.error) {
    const f = digest.food;
    const topHtml = (f.top_names || []).slice(0, 5).map(([n, c]) => `<li>${_esc(n)} <span style="color:#71717a">×${c}</span></li>`).join('');
    blocks.push(`<div class="digest-block">
      <div class="digest-title">🍽 Food · ${f.entries} записей · ${f.unique_names} уникальных · ${f.total_minutes}мин</div>
      ${topHtml ? `<ul class="digest-list">${topHtml}</ul>` : '<div style="color:#52525b;font-size:11px">Еду не трекал — попробуй записывать активность «Обед»/«Завтрак»</div>'}
    </div>`);
  }

  // Scout bridges
  if (digest.scout_bridges && digest.scout_bridges.length) {
    const br = digest.scout_bridges.map(b => `<li style="font-size:11px">«${_esc(b.text)}» <span style="color:#71717a">· ${b.source}</span></li>`).join('');
    blocks.push(`<div class="digest-block">
      <div class="digest-title">🌙 Scout нашёл за неделю · ${digest.scout_bridges.length} мостов</div>
      <ul class="digest-list">${br}</ul>
    </div>`);
  }

  // Check-in averages
  if (digest.checkin && digest.checkin.n) {
    const c = digest.checkin;
    blocks.push(`<div class="digest-block">
      <div class="digest-title">📝 Check-in · ${c.n} записей за 7 дней</div>
      <div style="font-size:11px;color:#a1a1aa">
        energy ${c.energy_mean ?? '—'} · focus ${c.focus_mean ?? '—'} · stress ${c.stress_mean ?? '—'} · surprise ${c.surprise_mean ?? '—'}
      </div>
    </div>`);
  }

  // Patterns
  if (digest.patterns && digest.patterns.length) {
    const ps = digest.patterns.map(p => `<li style="font-size:11px">${_esc(p.hint_ru || p.kind)}</li>`).join('');
    blocks.push(`<div class="digest-block">
      <div class="digest-title">💡 Паттерны</div>
      <ul class="digest-list">${ps}</ul>
    </div>`);
  }

  host.innerHTML = `<div class="weekly-chart-title">Дайджест недели</div>${blocks.join('')}`;
}

function _renderWeeklyRecommendations(recs) {
  let host = document.getElementById('weekly-recommendations');
  if (!host) {
    // Inject один раз если ещё нет слота
    const body = document.querySelector('#weekly-modal .weekly-body') || document.getElementById('weekly-modal');
    if (!body) return;
    host = document.createElement('div');
    host.id = 'weekly-recommendations';
    host.className = 'weekly-chart-block';
    host.style.cssText = 'margin-top:8px';
    body.appendChild(host);
  }
  if (!recs.length) { host.innerHTML = ''; return; }
  const items = recs.map(r => {
    const colour = r.kind === 'insufficient_data' ? '#52525b'
                 : r.kind === 'work_heavy'        ? '#f59e0b'
                                                  : '#818cf8';
    return `<div style="padding:10px 12px;background:#1e1b4b;border-left:3px solid ${colour};border-radius:8px;margin-bottom:6px">
              <div style="font-size:10px;color:${colour};font-weight:600;margin-bottom:4px;text-transform:uppercase;">${r.kind.replace('_',' ')}</div>
              <div style="font-size:13px;color:#e4e4e7;">${_esc(r.text || '')}</div>
            </div>`;
  }).join('');
  host.innerHTML = `<div class="weekly-chart-title">Рекомендации</div>${items}`;
}

function assistCloseWeekly(ev) {
  if (ev && ev.target.closest('.weekly-content') && !ev.target.classList.contains('weekly-close')) return;
  document.getElementById('weekly-modal').style.display = 'none';
}

function _renderWeeklyDaily(series) {
  const svg = document.getElementById('weekly-daily-svg');
  if (!svg) return;
  if (!series.length) { svg.innerHTML = ''; return; }
  const W = 360, H = 80, pad = 8;
  const maxV = Math.max(1, ...series.map(s => s.count));
  const barW = (W - 2*pad) / series.length - 4;
  let bars = '';
  series.forEach((s, i) => {
    const x = pad + i * ((W - 2*pad) / series.length) + 2;
    const barH = (s.count / maxV) * (H - 2*pad - 10);
    const y = H - pad - barH;
    const dayLabel = s.date.slice(-2);
    bars += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${barH.toFixed(1)}"
                   fill="${s.count > 0 ? '#6366f1' : '#27272a'}" rx="2"/>`;
    bars += `<text x="${(x + barW/2).toFixed(1)}" y="${H-2}" text-anchor="middle" fill="#71717a" font-size="8">${dayLabel}</text>`;
    if (s.count > 0) {
      bars += `<text x="${(x + barW/2).toFixed(1)}" y="${(y-2).toFixed(1)}" text-anchor="middle" fill="#a5b4fc" font-size="8">${s.count}</text>`;
    }
  });
  svg.innerHTML = bars;
}

function _renderWeeklyModes(counts) {
  const el = document.getElementById('weekly-modes');
  if (!el) return;
  const entries = Object.entries(counts).sort((a,b) => b[1] - a[1]);
  if (!entries.length) { el.innerHTML = '<div style="color:#52525b;font-size:10px">пусто</div>'; return; }
  const max = entries[0][1] || 1;
  el.innerHTML = entries.map(([mode, count]) => {
    const pct = (count / max * 100).toFixed(0);
    return `<div class="weekly-bar-row">
      <span class="weekly-bar-label">${_esc(mode)}</span>
      <span class="weekly-bar-track"><span class="weekly-bar-fill" style="width:${pct}%"></span></span>
      <span class="weekly-bar-value">${count}</span>
    </div>`;
  }).join('');
}

function _renderWeeklyStreaks(streaks) {
  const el = document.getElementById('weekly-streaks');
  if (!el) return;
  const entries = Object.entries(streaks).sort((a,b) => b[1] - a[1]);
  if (!entries.length) { el.innerHTML = '<div style="color:#52525b;font-size:10px">нет привычек</div>'; return; }
  const max = Math.max(1, ...entries.map(e => e[1]));
  el.innerHTML = entries.map(([habit, days]) => {
    const pct = (days / max * 100).toFixed(0);
    const name = habit.length > 20 ? habit.slice(0, 20) + '…' : habit;
    return `<div class="weekly-bar-row">
      <span class="weekly-bar-label">${_esc(name)}</span>
      <span class="weekly-bar-track"><span class="weekly-bar-fill" style="width:${pct}%;background:linear-gradient(90deg,#10b981,#84cc16)"></span></span>
      <span class="weekly-bar-value">${days}d</span>
    </div>`;
  }).join('');
}

// ── Profile modal ────────────────────────────────────────────────────

async function profileOpen() {
  document.getElementById('profile-modal').style.display = 'flex';
  await _refreshProfile();
}

function profileClose(ev) {
  if (ev && ev.target.closest('.weekly-content') && !ev.target.classList.contains('weekly-close')) return;
  document.getElementById('profile-modal').style.display = 'none';
}

async function _refreshProfile() {
  try {
    const r = await fetch('/profile');
    const d = await r.json();
    const body = document.getElementById('profile-body');
    if (!body) return;
    const profile = d.profile || {};
    const cats = d.categories || [];
    const labels = d.labels_ru || {};
    const ctx = profile.context || {};
    // Context block (wake/sleep/profession) — в начале
    const ctxHtml = `<div class="profile-category">
      <div class="profile-cat-title">Контекст</div>
      <div class="profile-add" style="margin-bottom:6px">
        <span style="font-size:11px;color:#a1a1aa;align-self:center;width:95px">Подъём (час)</span>
        <input type="number" min="0" max="23" id="profile-wake-hour" value="${ctx.wake_hour ?? 7}">
        <button onclick="profileSetContext('wake_hour', parseInt(document.getElementById('profile-wake-hour').value))">OK</button>
      </div>
      <div class="profile-add" style="margin-bottom:6px">
        <span style="font-size:11px;color:#a1a1aa;align-self:center;width:95px">Отбой (час)</span>
        <input type="number" min="0" max="23" id="profile-sleep-hour" value="${ctx.sleep_hour ?? 23}">
        <button onclick="profileSetContext('sleep_hour', parseInt(document.getElementById('profile-sleep-hour').value))">OK</button>
      </div>
      <div class="profile-add">
        <span style="font-size:11px;color:#a1a1aa;align-self:center;width:95px">Профессия</span>
        <input type="text" id="profile-profession" value="${_esc(ctx.profession || '')}" placeholder="разработчик, врач, ...">
        <button onclick="profileSetContext('profession', document.getElementById('profile-profession').value)">OK</button>
      </div>
      <div class="profile-add" title="Автоматически запускать HRV-симулятор при старте сервера — не нужно жать «Start HRV» каждое утро">
        <span style="font-size:11px;color:#a1a1aa;align-self:center;width:95px">HRV auto-start</span>
        <label style="display:flex;align-items:center;gap:6px;font-size:11px;color:#a1a1aa">
          <input type="checkbox" id="profile-hrv-autostart" ${ctx.hrv_autostart ? 'checked' : ''}
            onchange="profileSetContext('hrv_autostart', this.checked)">
          при старте процесса
        </label>
      </div>
    </div>`;
    body.innerHTML = ctxHtml + cats.map(cat => {
      const entry = (profile.categories || {})[cat] || {preferences:[], constraints:[]};
      const prefs = entry.preferences || [];
      const cons = entry.constraints || [];
      const prefChips = prefs.map(t => `<span class="profile-chip pref">${_esc(t)}<button class="remove" onclick="profileRemove('${cat}','preferences',${JSON.stringify(t).replace(/'/g,"\\'").replace(/"/g,'&quot;')})">×</button></span>`).join('');
      const consChips = cons.map(t => `<span class="profile-chip constraint">${_esc(t)}<button class="remove" onclick="profileRemove('${cat}','constraints',${JSON.stringify(t).replace(/'/g,"\\'").replace(/"/g,'&quot;')})">×</button></span>`).join('');
      return `<div class="profile-category">
        <div class="profile-cat-title">${_esc(labels[cat] || cat)}</div>
        <div class="profile-kind">
          <div class="profile-kind-label">Нравится</div>
          <div class="profile-items" id="profile-pref-${cat}">${prefChips || '<span style="color:#52525b;font-size:10px">пусто</span>'}</div>
          <div class="profile-add">
            <input type="text" id="profile-input-pref-${cat}" placeholder="добавить что любишь">
            <button onclick="profileAdd('${cat}','preferences')">+</button>
          </div>
        </div>
        <div class="profile-kind">
          <div class="profile-kind-label">Избегаю</div>
          <div class="profile-items" id="profile-cons-${cat}">${consChips || '<span style="color:#52525b;font-size:10px">пусто</span>'}</div>
          <div class="profile-add">
            <input type="text" id="profile-input-cons-${cat}" placeholder="добавить ограничение">
            <button onclick="profileAdd('${cat}','constraints')">+</button>
          </div>
        </div>
      </div>`;
    }).join('');
  } catch(e) { console.warn('[profile] load failed:', e); }
}

async function profileAdd(cat, kind) {
  const inputId = kind === 'preferences' ? `profile-input-pref-${cat}` : `profile-input-cons-${cat}`;
  const input = document.getElementById(inputId);
  if (!input) return;
  const text = input.value.trim();
  if (!text) return;
  try {
    await fetch('/profile/add', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({category: cat, kind, text}),
    });
    input.value = '';
    await _refreshProfile();
  } catch(e) { console.warn('[profile] add failed:', e); }
}

async function profileRemove(cat, kind, text) {
  try {
    await fetch('/profile/remove', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({category: cat, kind, text}),
    });
    await _refreshProfile();
  } catch(e) { console.warn('[profile] remove failed:', e); }
}

async function profileSetContext(key, value) {
  try {
    await fetch('/profile/context', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({key, value}),
    });
    await _refreshProfile();
  } catch(e) { console.warn('[profile] context set failed:', e); }
}

// ── Goals modal ──────────────────────────────────────────────────────

async function goalsOpen() {
  document.getElementById('goals-modal').style.display = 'flex';
  await _refreshGoals();
}

function goalsClose(ev) {
  if (ev && ev.target.closest('.weekly-content') && !ev.target.classList.contains('weekly-close')) return;
  document.getElementById('goals-modal').style.display = 'none';
}

async function _refreshGoals() {
  try {
    const [openR, recR, conR, solvedR, statsR] = await Promise.all([
      fetch('/goals?status=open').then(r => r.json()),
      fetch('/goals/recurring').then(r => r.json()),
      fetch('/goals/constraints').then(r => r.json()),
      fetch('/goals/solved').then(r => r.json()),
      fetch('/goals/stats').then(r => r.json()),
    ]);
    const statsEl = document.getElementById('goals-stats');
    if (statsEl) {
      statsEl.innerHTML = `Всего: <b>${statsR.total || 0}</b> · открыто: <b>${statsR.open || 0}</b> · завершено: <b>${statsR.done || 0}</b> · заброшено: <b>${statsR.abandoned || 0}</b> · completion-rate: <b>${((statsR.completion_rate || 0) * 100).toFixed(0)}%</b>` +
        (statsR.avg_time_to_done_h != null ? ` · avg time: <b>${statsR.avg_time_to_done_h}ч</b>` : '');
    }
    // В «Открытые цели» показываем только kind=oneshot (recurring/constraint — в своих секциях)
    const openEl = document.getElementById('goals-open');
    if (openEl) {
      const items = (openR.goals || []).filter(g => (g.kind || 'oneshot') === 'oneshot');
      openEl.innerHTML = items.length ? items.map(g => {
        const date = g.created_at ? new Date(g.created_at * 1000).toLocaleDateString() : '';
        return `<div class="goals-row status-open">
          <span class="goal-status"></span>
          <span class="goal-text" title="${_esc(g.text)}">${_esc(g.text)}</span>
          <span class="goal-meta">${_esc(g.mode || '?')} · ${date}</span>
          <span class="goal-actions">
            <button onclick="goalComplete('${g.id}')">✓</button>
            <button onclick="goalAbandon('${g.id}')">×</button>
          </span>
        </div>`;
      }).join('') : '<div style="color:#52525b;font-size:10px">нет открытых целей</div>';
    }
    // Recurring (вечные привычки) с прогрессом за сегодня
    const recEl = document.getElementById('goals-recurring');
    if (recEl) {
      const items = recR.recurring || [];
      recEl.innerHTML = items.length ? items.map(p => {
        const lag = p.lag || 0;
        const lagMark = lag > 0 ? ` <span style="color:#f59e0b">· отстаёт ${lag}</span>` : '';
        // Weekly vs daily отображение
        let countStr, periodStr;
        if (p.period === 'week') {
          countStr = `${p.done_this_week || 0}/${p.times_per_week || 0}`;
          periodStr = ' /нед';
        } else {
          countStr = `${p.done_today || 0}/${p.times_per_day || 0}`;
          periodStr = ' /день';
        }
        const activeMark = p.active_today ? '' : ' <span style="color:#52525b">· сегодня не требуется</span>';
        const textAttr = (p.text || '').replace(/'/g, "&#39;");
        return `<div class="goals-row status-open">
          <span class="goal-status">♻</span>
          <span class="goal-text" title="${_esc(p.text)}">${_esc(p.text)}</span>
          <span class="goal-meta"><b>${countStr}</b><span style="color:#52525b">${periodStr}</span>${lagMark}${activeMark}</span>
          <span class="goal-actions">
            <button onclick="recurringInstance('${p.goal_id}')" title="Отметить выполнение">+1</button>
            <button onclick="goalAskHelp('${textAttr}')" title="Спросить про эту привычку">?</button>
            <button onclick="goalAbandon('${p.goal_id}')" title="Удалить">×</button>
          </span>
        </div>`;
      }).join('') : '<div style="color:#52525b;font-size:10px">нет привычек</div>';
    }
    // Constraints
    const conEl = document.getElementById('goals-constraints');
    if (conEl) {
      const items = conR.constraints || [];
      conEl.innerHTML = items.length ? items.map(c => {
        const today = c.violations_today || 0;
        const week = c.violations_7d || 0;
        const clean = today === 0 && week === 0;
        const status = clean ? '<span style="color:#10b981">чисто</span>'
          : (today > 0
            ? `<span style="color:#ef4444">сегодня ${today}</span>`
            : `<span style="color:#f59e0b">за 7д: ${week}</span>`);
        const pol = c.polarity === 'prefer' ? 'предпочитать' : 'избегать';
        const textAttr = (c.text || '').replace(/'/g, "&#39;");
        return `<div class="goals-row status-open">
          <span class="goal-status">⛔</span>
          <span class="goal-text" title="${_esc(c.text)}">${_esc(c.text)}</span>
          <span class="goal-meta">${pol} · ${status}</span>
          <span class="goal-actions">
            <button onclick="constraintViolation('${c.goal_id}')" title="Отметить нарушение">−1</button>
            <button onclick="goalAskHelp('${textAttr}')" title="Спросить как держать это ограничение">?</button>
            <button onclick="goalAbandon('${c.goal_id}')" title="Удалить">×</button>
          </span>
        </div>`;
      }).join('') : '<div style="color:#52525b;font-size:10px">нет ограничений</div>';
    }
    const solvedEl = document.getElementById('goals-solved');
    if (solvedEl) {
      const items = solvedR.solved || [];
      solvedEl.innerHTML = items.length ? items.slice(0, 15).map(s => {
        const date = s.archived_at ? new Date(s.archived_at * 1000).toLocaleDateString() : '';
        return `<div class="goals-row status-done" title="${_esc(s.reason || '')}">
          <span class="goal-status"></span>
          <span class="goal-text">${_esc(s.goal_text || s.snapshot_ref)}</span>
          <span class="goal-meta">${s.nodes_count || 0} нод · ${date}</span>
        </div>`;
      }).join('') : '<div style="color:#52525b;font-size:10px">архив пуст</div>';
    }
  } catch(e) { console.warn('[goals] load failed:', e); }
}

async function goalComplete(id) {
  try {
    await fetch('/goals/complete', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({id, reason: 'manually marked'}),
    });
    await _refreshGoals();
  } catch(e) { console.warn('[goals] complete failed:', e); }
}

async function goalAbandon(id) {
  if (!confirm('Отметить цель как заброшенную?')) return;
  try {
    await fetch('/goals/abandon', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({id, reason: 'manually abandoned'}),
    });
    await _refreshGoals();
  } catch(e) { console.warn('[goals] abandon failed:', e); }
}

// ── Intent confirm (draft cards от intent_router) ──────────────────────

async function intentConfirmAccept(cardEl) {
  try {
    const draftRaw = cardEl.getAttribute('data-draft') || '{}';
    const draft = JSON.parse(draftRaw.replace(/&quot;/g, '"'));
    // 4F fawn detection — observation suggestions vs user-initiated.
    // Card data-source выставлено при render через card.source поле.
    const source = cardEl.getAttribute('data-source') || '';
    const r = await fetch('/goals/confirm-draft', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({draft, source}),
    }).then(r => r.json());
    if (r && r.ok) {
      const label = draft.kind === 'new_recurring' ? 'Привычка создана'
                  : draft.kind === 'new_constraint' ? 'Ограничение создано'
                  : 'Цель создана';
      cardEl.outerHTML = `<div style="padding:10px 14px;background:#052e16;border:1px solid #14532d;border-radius:10px;color:#86efac;font-size:12px;margin-bottom:12px">✓ ${label}</div>`;
      // Если модал целей открыт — обновим
      if (typeof _refreshGoals === 'function' &&
          document.getElementById('goals-modal').style.display !== 'none') {
        await _refreshGoals();
      }
    } else {
      const actions = cardEl.querySelector('.brief-actions, .ic-actions');
      if (actions) {
        actions.insertAdjacentHTML('beforebegin',
          `<div style="color:#fca5a5;font-size:11px">Ошибка: ${r.error || '?'}</div>`);
      }
    }
  } catch(e) { console.warn('[intent] confirm failed:', e); }
}

function intentConfirmEdit(cardEl) {
  // Открываем соответствующий модал с формой и preload'ом текста
  const draftRaw = cardEl.getAttribute('data-draft') || '{}';
  let draft = {};
  try { draft = JSON.parse(draftRaw.replace(/&quot;/g, '"')); } catch(_){}
  if (typeof goalsOpen === 'function') goalsOpen();
  // После открытия модала подставим текст в форму
  setTimeout(() => {
    if (draft.kind === 'new_recurring') {
      recurringShowAddForm();
      const inp = document.getElementById('rec-text');
      if (inp) inp.value = draft.text || '';
      if (draft.schedule && draft.schedule.times_per_day) {
        const tpd = document.getElementById('rec-tpd');
        if (tpd) tpd.value = draft.schedule.times_per_day;
      }
    } else if (draft.kind === 'new_constraint') {
      constraintShowAddForm();
      const inp = document.getElementById('con-text');
      if (inp) inp.value = draft.text || '';
    }
    cardEl.outerHTML = '<div style="color:#a1a1aa;font-size:11px">→ открыл форму для редактирования</div>';
  }, 100);
}

function intentConfirmReject(cardEl) {
  cardEl.outerHTML = '<div style="color:#71717a;font-size:11px">× отменено</div>';
}

// ── Recurring (вечные привычки) ────────────────────────────────────────

function recurringShowAddForm() {
  const f = document.getElementById('goals-recurring-form');
  if (f) f.style.display = 'flex';
  const inp = document.getElementById('rec-text');
  if (inp) inp.focus();
}
function recurringHideAddForm() {
  const f = document.getElementById('goals-recurring-form');
  if (f) f.style.display = 'none';
}
async function recurringSubmit() {
  const text   = (document.getElementById('rec-text').value || '').trim();
  const count  = parseInt(document.getElementById('rec-count').value) || 1;
  const period = document.getElementById('rec-period').value || 'day';
  const cat    = document.getElementById('rec-category').value || null;
  if (!text) return;
  const schedule = period === 'week'
    ? {times_per_week: count}
    : {times_per_day: count};
  try {
    await fetch('/goals/add', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        text, kind: 'recurring', schedule,
        category: cat, mode: 'rhythm',
      }),
    });
    document.getElementById('rec-text').value = '';
    recurringHideAddForm();
    await _refreshGoals();
  } catch(e) { console.warn('[rec] add failed:', e); }
}
async function recurringInstance(id) {
  try {
    await fetch('/goals/instance', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({id, note: ''}),
    });
    await _refreshGoals();
  } catch(e) { console.warn('[rec] instance failed:', e); }
}

// ── Constraints ────────────────────────────────────────────────────────

function constraintShowAddForm() {
  const f = document.getElementById('goals-constraint-form');
  if (f) f.style.display = 'flex';
  const inp = document.getElementById('con-text');
  if (inp) inp.focus();
}
function constraintHideAddForm() {
  const f = document.getElementById('goals-constraint-form');
  if (f) f.style.display = 'none';
}
async function constraintSubmit() {
  const text = (document.getElementById('con-text').value || '').trim();
  const pol  = document.getElementById('con-polarity').value || 'avoid';
  const cat  = document.getElementById('con-category').value || null;
  if (!text) return;
  try {
    await fetch('/goals/add', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        text, kind: 'constraint', polarity: pol,
        category: cat, mode: 'free',
      }),
    });
    document.getElementById('con-text').value = '';
    constraintHideAddForm();
    await _refreshGoals();
  } catch(e) { console.warn('[con] add failed:', e); }
}
async function constraintViolation(id) {
  const note = prompt('Что случилось? (опционально)') || '';
  try {
    await fetch('/goals/violation', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({id, note, detected: 'manual'}),
    });
    await _refreshGoals();
  } catch(e) { console.warn('[con] violation failed:', e); }
}

// ── Profile-clarify card handler (when /assist returns profile_clarify) ──

async function profileClarifySubmit(cardEl) {
  const ta = cardEl.querySelector('textarea');
  const answer = (ta && ta.value || '').trim();
  if (!answer) return;
  const category = cardEl.dataset.category;
  const originalMsg = cardEl.dataset.original || '';
  const btn = cardEl.querySelector('button.activity-btn-primary, button.primary');
  if (btn) { btn.disabled = true; btn.textContent = '...'; }
  try {
    const r = await fetch('/profile/learn', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({category, answer, original_message: originalMsg, lang: 'ru'}),
    });
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    // Показываем what was saved + авто-ретраим original message
    const body = cardEl.querySelector('.brief-body') || cardEl;
    body.innerHTML = `<div class="brief-title">✓ Запомнил: ${(d.added.preferences || []).length} предпочтений, ${(d.added.constraints || []).length} ограничений. Повторяю запрос...</div>`;
    // Повторный assist с тем же message (теперь profile не пустой)
    if (originalMsg) {
      setTimeout(() => {
        const inp = document.getElementById('assist-input');
        if (inp) { inp.value = originalMsg; assistSend(); }
      }, 400);
    }
  } catch(e) {
    if (btn) { btn.disabled = false; btn.textContent = 'Сохранить'; }
    console.warn('[profile] learn failed:', e);
  }
}

function profileClarifyDismiss(cardEl) {
  const body = cardEl.querySelector('.brief-body') || cardEl;
  body.innerHTML = '<div class="brief-title" style="color:#71717a">Пропущено. Можешь заполнить профиль вручную 👤</div>';
}
// ── Daily check-in: ручной subjective-сигнал (когда HRV off) ─────────
async function openCheckin() {
  const modal = document.getElementById('checkin-modal');
  if (!modal) return;
  modal.style.display = 'flex';

  // Предзаполнить последним check-in'ом (если был за 24ч)
  try {
    const r = await fetch('/checkin/latest');
    const d = await r.json();
    const e = d.entry;
    if (e) {
      const setVal = (id, valId, v, def) => {
        const val = (v !== null && v !== undefined) ? v : def;
        const el = document.getElementById(id);
        const vEl = document.getElementById(valId);
        if (el) el.value = val;
        if (vEl) vEl.textContent = val;
      };
      setVal('checkin-energy',  'checkin-energy-val',  e.energy,  60);
      setVal('checkin-focus',   'checkin-focus-val',   e.focus,   60);
      setVal('checkin-stress',  'checkin-stress-val',  e.stress,  40);
      setVal('checkin-expected','checkin-expected-val',e.expected, 0);
      setVal('checkin-reality', 'checkin-reality-val', e.reality,  0);
      const noteEl = document.getElementById('checkin-note');
      if (noteEl) noteEl.value = e.note || '';
    }
  } catch(err) { /* silent */ }

  // История за последние 14 дней
  try {
    const r = await fetch('/checkin/history?days=14');
    const d = await r.json();
    const host = document.getElementById('checkin-history');
    if (host) {
      const items = (d.items || []).slice(0, 10);
      if (!items.length) {
        host.innerHTML = '<div style="color:#52525b;font-size:11px;text-align:center">Нет истории check-in</div>';
      } else {
        const avg = d.averages || {};
        const avgLine = avg.n ? `<div style="margin-bottom:8px;color:#a1a1aa">7-day avg: energy ${avg.energy_mean ?? '—'} · focus ${avg.focus_mean ?? '—'} · stress ${avg.stress_mean ?? '—'} · surprise ${avg.surprise_mean ?? '—'}</div>` : '';
        const lines = items.map(it => {
          const dt = new Date((it.ts || 0) * 1000).toLocaleString('ru-RU', {day:'2-digit', month:'2-digit', hour:'2-digit', minute:'2-digit'});
          const parts = [];
          if (it.energy !== null && it.energy !== undefined) parts.push('E' + it.energy);
          if (it.focus !== null && it.focus !== undefined) parts.push('F' + it.focus);
          if (it.stress !== null && it.stress !== undefined) parts.push('S' + it.stress);
          if (it.expected !== null && it.reality !== null && it.expected !== undefined && it.reality !== undefined) {
            const surprise = it.reality - it.expected;
            parts.push('Δ' + (surprise > 0 ? '+' : '') + surprise);
          }
          return `<div class="checkin-history-item">
            <span>${dt}</span>
            <span>${parts.join(' · ')}</span>
          </div>`;
        }).join('');
        host.innerHTML = avgLine + lines;
      }
    }
  } catch(err) { /* silent */ }
}

function closeCheckin(ev) {
  if (ev && ev.target.closest('.weekly-content') && !ev.target.classList.contains('weekly-close')) return;
  const m = document.getElementById('checkin-modal');
  if (m) m.style.display = 'none';
}

async function saveCheckin() {
  const body = {
    energy:   parseInt(document.getElementById('checkin-energy').value, 10),
    focus:    parseInt(document.getElementById('checkin-focus').value, 10),
    stress:   parseInt(document.getElementById('checkin-stress').value, 10),
    expected: parseInt(document.getElementById('checkin-expected').value, 10),
    reality:  parseInt(document.getElementById('checkin-reality').value, 10),
    note:     (document.getElementById('checkin-note').value || '').trim(),
  };
  try {
    const r = await fetch('/checkin', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (d.ok) {
      closeCheckin();
      // Force refresh neurochem panel — UserState изменился
      try {
        const st = await (await fetch('/assist/state')).json();
        _updateNeurochemPanel(st);
        if (st.user_state?.capacity_zone) {
          // serialize_user() exposes ok fields (single source — derived from
          // pressure inside project("capacity")). Frontend больше не делает
          // own derive из reasons array.
          _assistCapacity = {
            zone: st.user_state.capacity_zone,
            reason: st.user_state.capacity_reason || [],
            phys_ok: st.user_state.capacity_phys_ok,
            affect_ok: st.user_state.capacity_affect_ok,
            cogload_ok: st.user_state.capacity_cogload_ok,
            cognitive_load_today: st.user_state.cognitive_load_today || 0,
          };
        }
        assistUpdateHeader();
      } catch(e) {}
    }
  } catch (e) { /* silent */ }
}

// Map action-id → handler-function-name (for onclick inlining in briefing sections).
// Format: 'name' либо 'name:<arg>' — colon-arg передаётся handler'у как первый
// аргумент (см. _briefActionHtml split). Используется для task_start:<id>.
const _BRIEF_ACTION_MAP = {
  'food_suggest': 'briefingAcceptFood',
  'open_checkin': 'openCheckin',
  'open_plan': 'briefingOpenPlan',
  'task_start': 'tasksStartFromBriefing',
  'yesterday_summary': 'briefingExpandYesterday',
};
// ── Insight bookmark (⭐) ─────────────────────────────────────────────
//
// Открывает modal с textarea + автоматический snapshot текущего state
// (capacity_zone / mode / balance / frequency_regime / named_state).
// POST /assist/bookmark создаёт ноду type="insight_bookmark" в графе.

async function assistOpenBookmark() {
  const modal = document.getElementById('bookmark-modal');
  const ta    = document.getElementById('bookmark-text');
  const prev  = document.getElementById('bookmark-context-preview');
  if (!modal) return;
  modal.style.display = 'flex';
  if (ta) { ta.value = ''; setTimeout(() => ta.focus(), 50); }
  // Сразу подтягиваем context для preview (живой snapshot)
  if (prev) {
    prev.textContent = '· загружаю снимок состояния…';
    try {
      const r = await fetch('/assist/state').then(x => x.json());
      const us = r.user_state || {};
      const cap = us.capacity_zone || '—';
      const mode = us.mode || '—';
      const balance = typeof us.balance === 'number' ? us.balance.toFixed(2) : '—';
      const regime = us.frequency_regime || '—';
      const ns = (us.named_state || {}).label || (us.named_state || {}).key || '—';
      prev.textContent = `📸 zone=${cap} · mode=${mode} · balance=${balance} · regime=${regime} · state=${ns}`;
    } catch (e) {
      prev.textContent = '⚠ state snapshot не доступен';
    }
  }
}

function bookmarkClose(ev) {
  if (ev && ev.target.id !== 'bookmark-modal') return;
  const modal = document.getElementById('bookmark-modal');
  if (modal) modal.style.display = 'none';
}

async function assistSaveBookmark() {
  const ta = document.getElementById('bookmark-text');
  const btn = document.getElementById('bookmark-save-btn');
  const text = (ta?.value || '').trim();
  if (!text) {
    ta?.focus();
    return;
  }
  if (btn) { btn.disabled = true; btn.textContent = 'Сохраняю…'; }
  try {
    const res = await fetch('/assist/bookmark', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text}),
    });
    const data = await res.json();
    if (data.ok) {
      bookmarkClose();
      // Лёгкий toast: flash ✓ на / cmd кнопке (откуда юзер открывал bookmark).
      const cmdBtn = document.getElementById('chat-cmd-btn');
      if (cmdBtn) {
        const orig = cmdBtn.textContent;
        cmdBtn.textContent = '✓';
        cmdBtn.style.color = '#10b981';
        setTimeout(() => {
          cmdBtn.textContent = orig;
          cmdBtn.style.color = '';
        }, 1200);
      }
    } else {
      console.warn('bookmark save failed', data);
    }
  } catch (e) {
    console.warn('bookmark save error', e);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Сохранить'; }
  }
}
