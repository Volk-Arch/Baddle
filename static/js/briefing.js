// ── Morning briefing + briefing card render ──────────────────────────────
//
// /assist/morning endpoint вызывается при первом открытии Baddle UI на
// новый день. Backend builders собирают rich sections (sleep / recovery /
// energy / goals / yesterday recap / probe / 6-observable retro / etc.).
//
// Frontend рендерит как карточку (renderMorningBriefingCard) с brief-section
// pattern. Items / actions через _briefItemsHtml / _briefActionHtml.
// _BRIEF_ACTION_MAP — handler lookup для card actions (defined в modals.js).
//
// Зависит от global'ов: assistAddMsg / _chatStorePush / assistRenderCard /
// _esc / _BRIEF_ACTION_MAP (modals.js).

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
