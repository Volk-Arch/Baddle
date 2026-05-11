// ── Cards rendering ─────────────────────────────────────────────────────
//
// assistRenderCard(card) — главный диспатчер для 28+ типов структурированных
// карточек: brief / observation_suggestion / dialectic / morning_briefing /
// evening_retro / dmn_research_intro / ideas_list / bayesian / energy_warning /
// activity / plan / goal / habit / constraint / bookmark / intent_confirm /
// profile_clarify / food_pick / probe / refine_source / category / capacity /
// и т.д.
//
// Brief-section helpers (single source visual consistency):
//   _renderBriefSection({emoji, kind, title, subtitle, body, actionsHtml})
//   _wrapBriefCard(sectionsHtml) — обёртка для multi-section briefings
//   _applyBriefSingle(wrapper, opts) — flat single-section card (no double wrap)
//
// Hide-by-type: события (activity_started / checkin_submitted / goal_created)
// дублируют data в графе/UI tabs. Юзер скрывает kinds через settings.
//
// Зависит от global'ов: _esc (assistant.js), _chatStorePush (chat-display.js),
// assistAddMsg (chat-display.js), и многих других assistant.js функций
// которые reference'ятся из step-actions / refine / continue / draft flows.

// Brief-section pattern helper — single source для visual consistency.
// kind ∈ {info, warn, alert, highlight, neutral} (см. style.css:.brief-section.brief-*)
//   info=зелёный (positive), warn=оранжевый (caution), alert=красный (danger),
//   highlight=фиолетовый (insight), neutral=серый (informational).
// body = optional middle inner HTML (item lists, custom widgets typа textarea).
// actionsHtml = optional <button> chain; рендерится в .brief-actions.
// Caller обычно делает:
//   wrapper.className = 'assist-msg assist-assistant brief-card';
//   wrapper.innerHTML = _wrapBriefCard(_renderBriefSection({...}));
function _renderBriefSection({emoji, kind, title, subtitle, body, actionsHtml,
                                extraAttrs} = {}) {
  const subtitleHtml = subtitle ? `<div class="brief-subtitle">${subtitle}</div>` : '';
  const bodyHtml = body || '';
  const actsHtml = actionsHtml ? `<div class="brief-actions">${actionsHtml}</div>` : '';
  const attrs = extraAttrs ? ' ' + extraAttrs : '';
  return `<div class="brief-section brief-${kind || 'neutral'}"${attrs}>
    <span class="brief-emoji">${emoji || '•'}</span>
    <div class="brief-body">
      <div class="brief-title">${title || ''}</div>
      ${subtitleHtml}
      ${bodyHtml}
      ${actsHtml}
    </div>
  </div>`;
}

function _wrapBriefCard(sectionsHtml) {
  return `<div class="brief-sections">${sectionsHtml}</div>`;
}

// Flat single-section card: section IS the chat bubble (no double wrap).
// Use для большинства типов — это один notification-shaped блок без обёртки.
// Multi-section briefings (morning_briefing, dialectic, evening_retro,
// dmn_research_intro, ideas_list/bayesian с verified) keep _wrapBriefCard +
// _renderBriefSection composition.
//
// Caller:
//   _applyBriefSingle(wrapper, {emoji, kind, title, subtitle, body, actionsHtml});
// Replaces:
//   wrapper.className = 'assist-msg assist-assistant brief-card';
//   wrapper.innerHTML = _wrapBriefCard(_renderBriefSection({...}));
function _applyBriefSingle(wrapper, opts) {
  const kind = opts.kind || 'neutral';
  wrapper.className = `assist-msg assist-assistant brief-section brief-${kind}`;
  wrapper.style.cssText = '';
  if (opts.id) wrapper.id = opts.id;
  const subtitleHtml = opts.subtitle
    ? `<div class="brief-subtitle">${opts.subtitle}</div>` : '';
  const bodyHtml = opts.body || '';
  const actsHtml = opts.actionsHtml
    ? `<div class="brief-actions">${opts.actionsHtml}</div>` : '';
  wrapper.innerHTML = `<span class="brief-emoji">${opts.emoji || '•'}</span>
    <div class="brief-body">
      <div class="brief-title">${opts.title || ''}</div>
      ${subtitleHtml}
      ${bodyHtml}
      ${actsHtml}
    </div>`;
}

// Hide-by-type: события (activity_started, checkin_submitted, goal_created)
// дублируют data в графе/UI tabs. Юзер скрывает kinds через settings —
// persistится server-side в settings.json (синхронно между устройствами,
// в отличие от localStorage).
const _HIDEABLE_EVENT_TYPES = new Set([
  'activity_started', 'checkin_submitted', 'goal_created',
]);

// In-memory cache hide_event_kinds — fetched once на init, updated on toggle.
let _hideEventKindsCache = null;

function _isCardHidden(card) {
  if (!card || !_HIDEABLE_EVENT_TYPES.has(card.type)) return false;
  if (!Array.isArray(_hideEventKindsCache)) return false;
  return _hideEventKindsCache.includes(card.type);
}

async function _fetchHideEventKinds() {
  try {
    const r = await fetch('/settings');
    const d = await r.json();
    const arr = d.hide_event_kinds;
    _hideEventKindsCache = Array.isArray(arr) ? arr : [];
  } catch (e) {
    _hideEventKindsCache = [];
  }
  return _hideEventKindsCache;
}

async function _toggleHideEventKind(checkbox) {
  const kind = checkbox?.dataset?.hideEventKind;
  if (!kind) return;
  const current = new Set(_hideEventKindsCache || []);
  if (checkbox.checked) {
    current.add(kind);
  } else {
    current.delete(kind);
  }
  const next = [...current];
  _hideEventKindsCache = next;  // optimistic local update
  try {
    await fetch('/settings', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({hide_event_kinds: next}),
    });
  } catch (e) { console.warn('[settings] hide_event_kinds save failed:', e); }
}

async function _initHideEventCheckboxes() {
  const hidden = new Set(await _fetchHideEventKinds());
  document.querySelectorAll('[data-hide-event-kind]').forEach(cb => {
    cb.checked = hidden.has(cb.dataset.hideEventKind);
  });
}

function assistRenderCard(card) {
  // TD: hide-by-type — return empty fragment если юзер скрыл этот kind.
  if (_isCardHidden(card)) {
    return document.createDocumentFragment();
  }
  const wrapper = document.createElement('div');
  wrapper.className = 'assist-card';
  wrapper.style.cssText = 'align-self:stretch;max-width:100%;margin-bottom:12px;';

  if (card.type === 'mode_clarify') {
    // Ask-gate: mode требует ≥N inputs, юзер дал меньше
    _applyBriefSingle(wrapper, {
      emoji: '🎯',
      kind: 'warn',
      title: `Mode «${_esc(card.mode_id || '?')}» · нужно больше вводных`,
      subtitle: _esc(card.question || ''),
      body: `<div class="brief-subtitle" style="margin-top:6px">
        Поле <b>${_esc(card.field || '?')}</b> · дано ${card.have || 0} из ${card.need || 2}.
        Допиши в следующем сообщении — сразу запустим полный режим.
      </div>`,
    });
    return wrapper;
  }

  if (card.type === 'analogy_probe') {
    // W16.2 — sync deficit detector → probe в чате. Юзер пишет ответ в textarea
    // → POST /analogy/answer → blend chem к target_state. См. docs/synchronization.md.
    const cardId = 'analogy-probe-' + Math.random().toString(36).slice(2, 9);
    const deficitLabel = ({
      empty: 'первичный контакт',
      phase: 'фазовый сдвиг',
    }[card.deficit_kind] || (card.deficit_kind || '').replace(/^axis_/, 'ось ').replace(/_/g, ' '));
    _applyBriefSingle(wrapper, {
      id: cardId,
      emoji: '📡',
      kind: 'highlight',
      title: `Resonance probe · ${_esc(deficitLabel)}`,
      subtitle: _esc(card.title || ''),
      body: `<textarea data-probe-text rows="2" placeholder="Ответь свободно, любыми словами"
                style="width:100%;margin-top:8px;background:rgba(0,0,0,0.3);color:#e4e4e7;border:1px solid #3f3f46;border-radius:6px;padding:8px;font-size:12px;font-family:inherit;resize:vertical;box-sizing:border-box"></textarea>
              <div data-probe-result style="margin-top:6px;font-size:10px;color:#52525b;display:none"></div>`,
      actionsHtml: `
        <button class="activity-btn" data-probe-dismiss>Пропустить</button>
        <button class="activity-btn activity-btn-primary" data-probe-submit>Ответить</button>`,
    });
    const submitBtn = wrapper.querySelector('[data-probe-submit]');
    const dismissBtn = wrapper.querySelector('[data-probe-dismiss]');
    const ta = wrapper.querySelector('[data-probe-text]');
    const resultEl = wrapper.querySelector('[data-probe-result]');

    submitBtn.addEventListener('click', async () => {
      const text = (ta.value || '').trim();
      if (text.length < 3) { ta.focus(); return; }
      submitBtn.disabled = true; submitBtn.textContent = 'Отправляю…';
      try {
        const res = await fetch('/analogy/answer', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({key: card.question_key, text}),
        });
        const d = await res.json();
        if (d.ok) {
          // Show тонкий feedback и закрываем card
          const r = (d.resonance || 0).toFixed(2);
          const updated = (d.axes_updated || []).join(', ');
          resultEl.style.display = 'block';
          resultEl.textContent = d.accepted
            ? `✓ resonance ${r} · сдвиг: ${updated || '—'} → ${d.target_state}`
            : `… слабая вовлечённость (resonance ${r}), не достаточно для сдвига`;
          submitBtn.style.display = 'none';
          dismissBtn.textContent = 'Закрыть';
          ta.disabled = true;
        } else {
          resultEl.style.display = 'block';
          resultEl.style.color = '#f87171';
          resultEl.textContent = '⚠ ' + (d.error || 'failed');
          submitBtn.disabled = false;
          submitBtn.textContent = 'Ответить';
        }
      } catch (e) {
        resultEl.style.display = 'block';
        resultEl.style.color = '#f87171';
        resultEl.textContent = '⚠ network error';
        submitBtn.disabled = false;
        submitBtn.textContent = 'Ответить';
      }
    });

    dismissBtn.addEventListener('click', () => {
      const c = document.getElementById(cardId);
      if (c) c.style.display = 'none';
    });

    return wrapper;
  }

  if (card.type === 'deep_comparison') {
    // Comparative deep: opt1 vs opt2 vs opt3 — pro/con + pairwise winner.
    const detail = card.hypothesis_detail || [];
    const pairs = card.pair_dialectics || [];
    const winner = card.winner || null;
    const hypHtml = detail.map(h => {
      const wins = h.score || 0;
      const conf = Math.round((h.confidence || 0.5) * 100);
      const isWinner = winner && winner.idx === h.idx;
      const pro = (h.evidence || []).filter(e => e.polarity === 'pro');
      const con = (h.evidence || []).filter(e => e.polarity === 'con');
      const proHtml = pro.map(e => `<li style="color:#a1a1aa">${_esc(e.text)}</li>`).join('');
      const conHtml = con.map(e => `<li style="color:#a1a1aa">${_esc(e.text)}</li>`).join('');
      return `<div style="padding:10px 12px;background:${isWinner?'#052e16':'#1f1f23'};border-radius:10px;margin-bottom:6px;border-left:3px solid ${isWinner?'#10b981':'#3f3f46'}">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
          <div style="font-size:13px;color:#e4e4e7;font-weight:600">${isWinner?'🏆 ':''}${_esc(h.text)}</div>
          <div style="font-size:10px;color:#71717a">wins ${wins} · conf ${conf}%</div>
        </div>
        ${pro.length ? `<div style="font-size:10px;color:#10b981;margin-top:4px">PRO</div><ul style="margin:2px 0 4px 18px;padding:0;font-size:11px">${proHtml}</ul>` : ''}
        ${con.length ? `<div style="font-size:10px;color:#f59e0b;margin-top:4px">CON</div><ul style="margin:2px 0 4px 18px;padding:0;font-size:11px">${conHtml}</ul>` : ''}
      </div>`;
    }).join('');
    const pairsHtml = pairs.map(p => `
      <div style="padding:6px 10px;background:#27272a;border-radius:6px;font-size:11px;margin-bottom:3px">
        <span style="color:#71717a">${_esc(p.a_text)}</span>
        <span style="color:#52525b;margin:0 6px">vs</span>
        <span style="color:#71717a">${_esc(p.b_text)}</span>
        <span style="color:#10b981;margin-left:8px">→ ${_esc(p.winner_letter || '?')}</span>
        ${p.reason ? `<div style="color:#a1a1aa;font-size:10px;margin-top:2px">${_esc(p.reason)}</div>` : ''}
      </div>`).join('');
    wrapper.className = 'assist-msg assist-assistant brief-card';
    wrapper.style.cssText = '';
    wrapper.innerHTML = `
      <div class="brief-header">
        <div class="brief-greeting">⚔ Deep comparison · ${_esc(card.mode_id || 'tournament')}</div>
        <div class="brief-date">${card.nodes_created || 0} нод · ${detail.length} опций · ${pairs.length} пар</div>
      </div>
      <div>${hypHtml}</div>
      ${pairs.length ? `<div style="margin-top:10px"><div style="font-size:10px;color:#71717a;font-weight:600;margin-bottom:4px">PAIRWISE SMARTDC (${pairs.length} пар)</div>${pairsHtml}</div>` : ''}
      ${winner ? `<div class="brief-section brief-highlight" style="margin-top:10px">
        <span class="brief-emoji">🏆</span>
        <div class="brief-body">
          <div class="brief-title">Winner: ${_esc(winner.text)}</div>
          <div class="brief-subtitle">${winner.score}/${winner.max_score} побед · conf ${Math.round((winner.confidence||0)*100)}%</div>
        </div>
      </div>` : ''}`;
    return wrapper;
  }

  if (card.type === 'deep_cluster') {
    // Cluster deep: для builder/pipeline/cascade/scales — разбиение с поддержкой
    const hypotheses = card.hypotheses || [];
    const traceLen = (card.trace || []).length;
    const items = hypotheses.map((h, i) => `
      <div style="padding:6px 10px;background:#1f1f23;border-left:3px solid #818cf8;border-radius:6px;margin-bottom:4px">
        <span style="color:#818cf8;font-weight:600;margin-right:6px">${i+1}</span>
        <span style="color:#e4e4e7;font-size:12px">${_esc(h)}</span>
      </div>`).join('');
    wrapper.className = 'assist-msg assist-assistant brief-card';
    wrapper.style.cssText = '';
    wrapper.innerHTML = `
      <div class="brief-header">
        <div class="brief-greeting">🧩 Deep cluster · ${_esc(card.mode_id || '?')}</div>
        <div class="brief-date">${card.nodes_created || 0} нод · ${traceLen} шагов</div>
      </div>
      <div style="display:flex;flex-direction:column;gap:0">${items}</div>
      ${card.synthesis ? `<div class="brief-section brief-highlight" style="margin-top:10px">
        <span class="brief-emoji">🔮</span>
        <div class="brief-body">
          <div class="brief-title">Synthesis</div>
          <div class="brief-subtitle">${_esc(card.synthesis)}</div>
        </div>
      </div>` : ''}`;
    return wrapper;
  }

  if (card.type === 'deep_dialectic') {
    // Dialectical deep: dispute/fan — thesis/antithesis c evidence
    wrapper.className = 'assist-msg assist-assistant brief-card';
    wrapper.style.cssText = '';
    wrapper.innerHTML = `
      <div class="brief-header">
        <div class="brief-greeting">⚖ Deep dialectic · ${_esc(card.mode_id || '?')}</div>
        <div class="brief-date">${card.nodes_created || 0} нод</div>
      </div>
      <div style="display:flex;gap:8px;margin-bottom:8px;flex-wrap:wrap">
        <div style="flex:1;min-width:200px;padding:10px 12px;background:#052e16;border-radius:10px;border-left:3px solid #10b981">
          <div style="font-size:10px;color:#10b981;font-weight:600">FOR · conf ${Math.round((card.confidence_thesis || 0)*100)}%</div>
          <div style="font-size:12px;color:#e4e4e7;margin-top:4px">${_esc(card.thesis || '—')}</div>
        </div>
        <div style="flex:1;min-width:200px;padding:10px 12px;background:#1c1917;border-radius:10px;border-left:3px solid #f59e0b">
          <div style="font-size:10px;color:#f59e0b;font-weight:600">AGAINST · conf ${Math.round((card.confidence_anti || 0)*100)}%</div>
          <div style="font-size:12px;color:#e4e4e7;margin-top:4px">${_esc(card.antithesis || '—')}</div>
        </div>
      </div>
      ${card.synthesis ? `<div class="brief-section brief-highlight">
        <span class="brief-emoji">🧩</span>
        <div class="brief-body">
          <div class="brief-title">Synthesis</div>
          <div class="brief-subtitle">${_esc(card.synthesis)}</div>
        </div>
      </div>` : ''}`;
    return wrapper;
  }

  if (card.type === 'deep_research') {
    // Deep-research card: финальный synthesis крупно на виду, trace-шаги
    // свёрнуты в <details> чтобы можно было развернуть для аудита хода мысли.
    const trace = card.trace || [];
    const actionMeta = {
      seed_goal:         { emoji: '🎯', kind: 'highlight' },
      hypotheses:        { emoji: '💭', kind: 'neutral' },
      elaborate:         { emoji: '📖', kind: 'neutral' },
      smartdc:           { emoji: '⚖️', kind: 'highlight' },
      deepen:            { emoji: '🔎', kind: 'neutral' },
      diversity_pump:    { emoji: '🌿', kind: 'neutral' },
      iterate_exit:      { emoji: '✓',  kind: 'info' },
      converged:         { emoji: '🧭', kind: 'info' },       // natural STABLE в infinite
      final_synthesis:   { emoji: '🧩', kind: 'info' },       // finished by max_steps
      final_collapse:    { emoji: '🧩', kind: 'info' },       // backward compat
    };
    // Выделяем финальный шаг (converged / final_synthesis / final_collapse)
    // и показываем его текст на верхнем уровне — это главный ответ юзеру.
    const finalStep = trace.slice().reverse().find(t =>
      t.action === 'converged' || t.action === 'final_synthesis' || t.action === 'final_collapse');
    const finalSynthesis = (finalStep && finalStep.synthesis) || card.synthesis || '';
    const finalDetail = (finalStep && finalStep.detail) || '';
    const innerSteps = finalStep ? trace.filter(t => t !== finalStep) : trace;
    const stepsHtml = innerSteps.map(t => {
      const act = t.action || '?';
      const meta = actionMeta[act] || { emoji: '•', kind: 'neutral' };
      const detail = t.detail || '';
      const err = t.error;
      const kind = err ? 'warn' : meta.kind;
      let subtitle = _esc(detail);
      if (t.texts && t.texts.length) {
        subtitle += '<ul style="margin:4px 0 0 12px;padding:0">'
          + t.texts.map(tx => `<li>${_esc(tx)}</li>`).join('') + '</ul>';
      }
      if (act === 'smartdc' && (t.thesis || t.antithesis || t.synthesis)) {
        subtitle += `<div style="display:flex;gap:6px;margin-top:6px;flex-wrap:wrap">
          <div style="flex:1;min-width:140px;padding:6px 8px;background:#052e16;border-radius:6px">
            <div style="font-size:9px;color:#10b981;font-weight:600">FOR</div>
            <div style="font-size:11px;color:#e4e4e7">${_esc(t.thesis || '')}</div>
          </div>
          <div style="flex:1;min-width:140px;padding:6px 8px;background:#1c1917;border-radius:6px">
            <div style="font-size:9px;color:#f59e0b;font-weight:600">AGAINST</div>
            <div style="font-size:11px;color:#e4e4e7">${_esc(t.antithesis || '')}</div>
          </div>
        </div>`;
        if (t.synthesis) {
          subtitle += `<div style="margin-top:6px;padding:6px 8px;background:#1e1b4b;border-radius:6px">
            <div style="font-size:9px;color:#818cf8;font-weight:600">SYNTHESIS</div>
            <div style="font-size:11px;color:#e4e4e7">${_esc(t.synthesis)}</div>
          </div>`;
        }
      }
      if (err) subtitle += `<div style="color:#ef4444;font-size:10px;margin-top:4px">⚠ ${_esc(err)}</div>`;
      return `<div class="brief-section brief-${kind}">
        <span class="brief-emoji">${meta.emoji}</span>
        <div class="brief-body">
          <div class="brief-title" style="font-size:11px;text-transform:uppercase;letter-spacing:0.3px;color:#a1a1aa">${_esc(act)}</div>
          <div class="brief-subtitle" style="margin-top:4px;font-size:12px;color:#e4e4e7">${subtitle}</div>
        </div>
      </div>`;
    }).join('');

    // Финальный synthesis крупно сверху — главный ответ юзеру.
    // Trace шагов свёрнут в <details>, раскрывается по клику для аудита.
    const finalMeta = finalStep
      ? (actionMeta[finalStep.action] || { emoji: '🧩', kind: 'info' })
      : { emoji: '🔬', kind: 'info' };
    const finalBlock = finalSynthesis
      ? `<div class="brief-section brief-${finalMeta.kind}" style="flex-direction:column;align-items:stretch">
          <div style="display:flex;align-items:baseline;gap:8px;margin-bottom:6px">
            <span class="brief-emoji" style="font-size:18px">${finalMeta.emoji}</span>
            <div class="brief-title" style="flex:1">Финальный синтез</div>
            ${finalDetail ? `<div style="font-size:10px;color:#71717a">${_esc(finalDetail)}</div>` : ''}
          </div>
          <div style="font-size:13px;color:#e4e4e7;line-height:1.6;white-space:pre-wrap">${_esc(finalSynthesis)}</div>
        </div>`
      : '';

    wrapper.className = 'assist-msg assist-assistant brief-card';
    wrapper.style.cssText = '';
    wrapper.innerHTML = `
      <div class="brief-header">
        <div class="brief-greeting">🔬 Deep research</div>
        <div class="brief-date">${card.nodes_created || 0} нод · ${trace.length} шагов</div>
      </div>
      ${finalBlock}
      ${innerSteps.length ? `<details style="margin-top:10px">
        <summary style="cursor:pointer;font-size:11px;color:#71717a;padding:6px 0;user-select:none">
          ▸ Показать ход мысли (${innerSteps.length} ${innerSteps.length === 1 ? 'шаг' : 'шагов'})
        </summary>
        <div class="brief-sections" style="margin-top:8px">${stepsHtml}</div>
      </details>` : ''}
      <div style="margin-top:10px;font-size:10px;color:#52525b;text-align:right">
        Открой 🕸 Graph Lab чтобы увидеть созданные ноды
      </div>`;
    return wrapper;
  }

  if (card.type === 'status_briefing') {
    // Unified sections card (использует brief-* стили) — status, план,
    // food-history, help и т.д. Разницы с morning briefing по стилю нет,
    // просто без header «Доброе утро».
    const sections = card.sections || [];
    const sectionsHtml = sections.map(s => {
      const kind = s.kind || 'neutral';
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
    wrapper.className = 'assist-msg assist-assistant brief-card';
    wrapper.style.cssText = '';
    wrapper.innerHTML = `<div class="brief-sections">${sectionsHtml}</div>`;
    return wrapper;
  }

  if (card.type === 'open_modal') {
    // Chat-command card: «открываю check-in» — UI авто-открывает модал.
    if (card.modal === 'checkin') setTimeout(() => { try { openCheckin(); } catch(e){} }, 200);
    wrapper.remove(); // визуально не показываем — модал сам всплывёт
    return document.createDocumentFragment();
  }

  if (card.type === 'activity_action') {
    // /start /stop chat-command подтверждение — unified brief-section.
    const dur = card.duration_min ? ` · ${card.duration_min} мин` : '';
    const cat = card.category ? ` · ${_esc(card.category)}` : '';
    _applyBriefSingle(wrapper, {
      emoji: card.action === 'started' ? '▶' : '⏹',
      kind: 'info',
      title: `${_esc(card.name || '')}${cat}${dur}`,
    });
    // Trigger UI refresh
    setTimeout(() => { try { activityRefresh(); } catch(e){} }, 100);
    return wrapper;
  }

  if (card.type === 'morning_briefing') {
    // Structured briefing restore from history — делегируем render-функции.
    // Defensive fallback: если sections отсутствуют (старый persisted alert
    // или едж-кейс), но есть card.text — синтезируем single section, чтобы
    // не рендерить пустой brief-card с одним header.
    let sections = card.sections || [];
    if (!sections.length && card.text) {
      sections = [{
        emoji: '☀️',
        title: 'Доброе утро',
        subtitle: card.text,
        kind: 'neutral',
      }];
    }
    const dateStr = new Date().toLocaleDateString('ru-RU',
      { weekday: 'long', day: 'numeric', month: 'long' });
    const sectionsHtml = sections.map(s => {
      const kind = s.kind || 'neutral';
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
    wrapper.className = 'assist-msg assist-assistant brief-card';
    wrapper.style.cssText = '';
    wrapper.innerHTML = `
      <div class="brief-header">
        <span class="brief-greeting">☀️ Доброе утро</span>
        <span class="brief-date">${_esc(dateStr)}</span>
      </div>
      <div class="brief-sections">${sectionsHtml}</div>`;
    return wrapper;
  }

  if (card.type === 'dialectic') {
    const forSection = _renderBriefSection({
      emoji: '➕', kind: 'info', title: 'For', subtitle: _esc(card.thesis || ''),
    });
    const againstSection = _renderBriefSection({
      emoji: '➖', kind: 'warn', title: 'Against', subtitle: _esc(card.antithesis || ''),
    });
    const neutralSection = card.neutral ? _renderBriefSection({
      emoji: '⚖', kind: 'neutral', title: 'Neutral', subtitle: _esc(card.neutral),
    }) : '';
    const synthLabel = `Synthesis${card.confidence ? ` · confidence ${Math.round(card.confidence*100)}%` : ''}`;
    const synthSection = _renderBriefSection({
      emoji: '🔮', kind: 'highlight', title: synthLabel,
      subtitle: _esc(card.synthesis || ''),
      body: _feedbackButtons(card.synthesis),
    });
    wrapper.className = 'assist-msg assist-assistant brief-card';
    wrapper.innerHTML = _wrapBriefCard(
      forSection + againstSection + neutralSection + synthSection
    );
  }
  else if (card.type === 'comparison') {
    const optionsHtml = (card.options || []).map((opt, i) => {
      const isWinner = i === card.winner_idx;
      const star = isWinner ? ' ⭐' : '';
      const bg = isWinner ? 'rgba(67,56,202,0.3)' : 'rgba(0,0,0,0.2)';
      const weight = isWinner ? '600' : '400';
      const color = isWinner ? '#a5b4fc' : '#a1a1aa';
      return `<div style="padding:8px 10px;background:${bg};border-radius:6px;margin-top:4px;font-size:13px;color:${color};font-weight:${weight}">${_esc(opt)}${star}</div>`;
    }).join('');
    const reasonBlock = card.reason
      ? `<div class="brief-subtitle" style="margin-top:8px"><b>Почему:</b> ${_esc(card.reason)}</div>`
      : '';
    const riskBlock = card.risk
      ? `<div class="brief-subtitle" style="margin-top:4px;color:#fbbf24"><b>⚠ Риск:</b> ${_esc(card.risk)}</div>`
      : '';
    const fbHtml = _feedbackButtons([card.reason, card.risk].filter(Boolean).join(' / '));
    _applyBriefSingle(wrapper, {
      emoji: '⚖',
      kind: 'highlight',
      title: 'Сравнение',
      body: optionsHtml + reasonBlock + riskBlock + (fbHtml ? `<div style="margin-top:8px">${fbHtml}</div>` : ''),
    });
  }
  else if (card.type === 'bayesian') {
    const pct = Math.round((card.posterior || card.prior) * 100);
    // Color hint via kind: high posterior=info, low=alert, mid=warn.
    const kind = pct > 70 ? 'info' : pct < 30 ? 'alert' : 'warn';
    const obsHtml = (card.observations && card.observations.length)
      ? card.observations.map(o => `<div style="font-size:12px;color:#a1a1aa;padding:3px 0;">• ${_esc(o)}</div>`).join('')
      : `<div style="font-size:11px;color:#52525b;font-style:italic">Добавь наблюдение чтобы обновить вероятность.</div>`;
    const priorReason = card.prior_reason
      ? `<div style="font-size:11px;color:#71717a;font-style:italic;margin-top:4px">${_esc(card.prior_reason)}</div>`
      : '';
    _applyBriefSingle(wrapper, {
      emoji: `${pct}%`,
      kind: kind,
      title: 'Prior → Posterior',
      subtitle: _esc(card.hypothesis || ''),
      body: priorReason + `<div style="margin-top:8px">${obsHtml}</div>`,
    });
  }
  else if (card.type === 'ideas_list') {
    const ideasHtml = (card.ideas || []).map(i =>
      `<div style="padding:6px 8px;background:rgba(0,0,0,0.2);border-radius:6px;margin-top:4px;font-size:12px;color:#e4e4e7;">${_esc(i)}</div>`
    ).join('');
    let verifiedHtml = '';
    if (card.verified_first && card.verified_first.synthesis) {
      verifiedHtml = _renderBriefSection({
        emoji: '🔮',
        kind: 'highlight',
        title: `Smart DC: «${_esc(card.verified_first.text)}»`,
        subtitle: _esc(card.verified_first.synthesis),
      });
    }
    const fbHtml = _feedbackButtons((card.verified_first && card.verified_first.synthesis)
                                     || (card.ideas || []).join(' / '));
    wrapper.className = 'assist-msg assist-assistant brief-card';
    wrapper.innerHTML = _wrapBriefCard(
      _renderBriefSection({
        emoji: '💭',
        kind: 'neutral',
        title: 'Идеи',
        body: ideasHtml + (fbHtml ? `<div style="margin-top:8px">${fbHtml}</div>` : ''),
      }) + verifiedHtml
    );
  }
  else if (card.type === 'decompose_suggestion') {
    const cta = _esc(card.cta || 'Разбить');
    const hint = _esc(card.hint || 'Разбить на подзадачи?');
    _applyBriefSingle(wrapper, {
      emoji: '↯',
      kind: 'highlight',
      title: hint,
      actionsHtml: `<button class="activity-btn activity-btn-primary"
        onclick="_assistInlineDecompose(this, ${JSON.stringify(card.message || '').replace(/"/g, '&quot;')})">${cta}</button>`,
    });
  }
  else if (card.type === 'intent_confirm') {
    // Draft-confirm карточка: router распознал new_recurring/new_constraint/new_goal,
    // юзер подтверждает (Да), редактирует (Изменить) или отменяет (Нет).
    // Unified brief-section pattern (todo-22): handlers ищут draft через
    // `data-draft` на wrapper (.assist-msg) → они closest('.assist-msg').
    const draft = card.draft || {};
    const draftJson = JSON.stringify(draft).replace(/"/g, '&quot;');
    const title = _esc(card.title || 'Подтверди');
    const desc = _esc(card.description_ru || card.description_en || '');
    const kind = card.kind || 'new_goal';
    const icon = kind === 'new_recurring' ? '♻' : kind === 'new_constraint' ? '⛔' : '🎯';
    const details = [];
    details.push(`<b>${_esc(draft.text || '')}</b>`);
    if (draft.schedule && draft.schedule.times_per_day)
      details.push(`раз в день: ${draft.schedule.times_per_day}`);
    if (draft.polarity)
      details.push(`полярность: ${draft.polarity === 'prefer' ? 'предпочитать' : 'избегать'}`);
    if (draft.mode && draft.mode !== 'horizon')
      details.push(`режим: ${draft.mode}`);
    const source = _esc(card.source || '');
    _applyBriefSingle(wrapper, {
      emoji: icon, kind: 'highlight', title: title,
      subtitle: desc,
      body: `<div class="ic-details" style="margin-top:6px;font-size:12px;color:#cbd5e1">${details.join(' · ')}</div>`,
      actionsHtml: `
        <button class="activity-btn" onclick="intentConfirmReject(this.closest('.assist-msg'))">Нет</button>
        <button class="activity-btn" onclick="intentConfirmEdit(this.closest('.assist-msg'))">Изменить</button>
        <button class="activity-btn activity-btn-primary" onclick="intentConfirmAccept(this.closest('.assist-msg'))">Да, создать</button>`,
    });
    wrapper.dataset.draft = draftJson;
    wrapper.dataset.source = source;
  }
  else if (card.type === 'sync_seeking_msg') {
    // Active sync-seeking: Baddle пишет первым. Tone differentiates:
    //   caring=info(green) / ambient=highlight(violet) / curious=highlight /
    //   reference=warn(amber) / simple=neutral. Все теперь через brief-section
    //   variants — единый visual язык.
    const tone = card.tone || 'simple';
    const toneKind = {
      caring:    'info',
      ambient:   'highlight',
      curious:   'highlight',
      reference: 'warn',
      simple:    'neutral',
    }[tone] || 'neutral';
    const icon = card.icon || '🤲';
    _applyBriefSingle(wrapper, {
      emoji: icon,
      kind: toneKind,
      title: _esc(card.text || ''),
      subtitle: card.hint ? _esc(card.hint) : '',
    });
  }
  else if (card.type === 'bridge') {
    // Scout/DMN bridge card. Source-info («Scout» / «DMN») вписана в title,
    // не отдельным intro div'ом — single visual layer.
    const b = card.bridge || {};
    const lang = card.lang || 'ru';
    const quality = Math.round((b.quality || 0) * 100);
    let ab_html = '';
    if (b.text_a && b.text_b) {
      ab_html = `
        <div style="display:flex;gap:8px;align-items:flex-start;margin-top:6px;flex-wrap:wrap">
          <div style="padding:6px 10px;background:rgba(0,0,0,0.3);border-radius:6px;font-size:12px;flex:1 1 40%;min-width:120px">${_esc(b.text_a)}</div>
          <span style="color:#4338ca;font-size:14px;padding-top:6px">⟶</span>
          <div style="padding:6px 10px;background:rgba(0,0,0,0.3);border-radius:6px;font-size:12px;flex:1 1 40%;min-width:120px">${_esc(b.text_b)}</div>
        </div>`;
    }
    const axisLabel = lang === 'ru' ? 'Скрытая ось' : 'Hidden axis';
    const synth = b.synthesis
      ? `<div style="font-size:12px;color:#cbd5e1;margin-top:8px;font-style:italic;line-height:1.5">${_esc(b.synthesis)}</div>`
      : '';
    const sourceLabel = card.bridge_type === 'scout_bridge'
      ? (lang === 'ru' ? 'Scout-мост' : 'Scout bridge')
      : (lang === 'ru' ? 'DMN-инсайт' : 'DMN insight');
    _applyBriefSingle(wrapper, {
      emoji: '🔗',
      kind: 'highlight',
      title: `${sourceLabel} · quality ${quality}%`,
      subtitle: `${axisLabel}: «${_esc(b.text || '')}»`,
      body: ab_html + synth,
    });
  }
  else if (card.type === 'activity_started') {
    // Chat-event: трекер запущен. Cancel button ДРОПНУТ — task remains
    // active в taskplayer (top of chat) с полноценным stop/switch UI.
    // На restored card cancel был бы misleading (activity уже могла
    // stopped'ить).
    const name = _esc(card.activity_name || '');
    const cat = card.category ? ` · ${_esc(card.category)}` : '';
    const mr = card.matched_recurring;
    const mrLine = mr ? `<div class="brief-subtitle" style="margin-top:4px;color:#86efac">♻✓ ${_esc(mr.goal_text)} — ${(mr.progress || {}).done_today || 0}/${(mr.progress || {}).times_per_day || 0}</div>` : '';
    _applyBriefSingle(wrapper, {
      emoji: '▶',
      kind: 'highlight',
      title: `Трекер запущен: ${name}${cat}`,
      body: mrLine,
    });
  }
  else if (card.type === 'checkin_submitted') {
    // Confirmation card после save check-in. Detail в графе (Action Memory),
    // в чате — компактная запись о факте.
    _applyBriefSingle(wrapper, {
      emoji: '📝',
      kind: 'info',
      title: 'Check-in сохранён',
      subtitle: _esc(card.summary || ''),
    });
  }
  else if (card.type === 'goal_created') {
    // Confirmation card после создания цели/привычки/ограничения.
    const icon = card.icon || '🎯';
    const label = _esc(card.label || 'Создано');
    _applyBriefSingle(wrapper, {
      emoji: icon,
      kind: 'info',
      title: label,
      subtitle: `«${_esc(card.text || '')}»`,
    });
  }
  else if (card.type === 'instance_ack') {
    // Fast-path подтверждение: «✓ засчитал X, прогресс N/M»
    const p = card.progress || {};
    const done = p.done_today || 0;
    const tpd = p.times_per_day || 0;
    const lag = p.lag || 0;
    const lagMark = lag > 0 ? ` · отстаёт ${lag}` : '';
    _applyBriefSingle(wrapper, {
      emoji: '♻✓',
      kind: 'info',
      title: `«${_esc(card.goal_text || '')}»`,
      subtitle: `<b>${done}/${tpd}</b>${lagMark}`,
    });
  }
  else if (card.type === 'constraint_violation') {
    _applyBriefSingle(wrapper, {
      emoji: '⚠',
      kind: 'alert',
      title: _esc(card.text || ''),
    });
  }
  else if (card.type === 'clarify') {
    _applyBriefSingle(wrapper, {
      emoji: '❓',
      kind: 'warn',
      title: 'Уточняю',
      subtitle: _esc(card.question || ''),
      body: `<div class="brief-subtitle" style="margin-top:6px">Ответь — я пойму что ты имел в виду.</div>`,
    });
  }
  else if (card.type === 'profile_clarify') {
    const origAttr = (card.original_message || '').replace(/"/g, '&quot;');
    // Unified brief-section pattern (todo-22): handlers query через
    // closest('.assist-msg') — wrapper.dataset.{category,original} preserved.
    _applyBriefSingle(wrapper, {
      emoji: '👤', kind: 'highlight',
      title: 'Уточнение профиля',
      subtitle: _esc(card.question),
      body: `<textarea class="pc-textarea" placeholder="например: не ем орехи, люблю курицу"
              style="width:100%;margin-top:8px;background:rgba(0,0,0,0.3);color:#e4e4e7;border:1px solid #3f3f46;border-radius:6px;padding:8px;font-size:12px;font-family:inherit;resize:vertical;box-sizing:border-box" rows="2"></textarea>`,
      actionsHtml: `
        <button class="activity-btn" onclick="profileClarifyDismiss(this.closest('.assist-msg'))">Пропустить</button>
        <button class="activity-btn activity-btn-primary" onclick="profileClarifySubmit(this.closest('.assist-msg'))">Сохранить</button>`,
    });
    wrapper.dataset.category = card.category || '';
    wrapper.dataset.original = origAttr;
  }
  else if (card.type === 'habit') {
    // streak number — large emoji equivalent через брифинг pattern.
    _applyBriefSingle(wrapper, {
      emoji: `🔥${card.streak}`,
      kind: 'info',
      title: _esc(card.habit),
      subtitle: _esc(card.message || ''),
    });
  }
  // ── TD #10: alert handlers больше не делают inline createElement —
  // карточки идут через assistRenderCard. Backend alerts передаются как card
  // напрямую (поле type matches), либо обернутый в card-shaped object на JS-стороне.
  else if (card.type === 'plan_reminder') {
    const cat = card.plan_category
      ? ` · <span style="opacity:0.7">${_esc(card.plan_category)}</span>`
      : '';
    _applyBriefSingle(wrapper, {
      emoji: '⏰',
      kind: 'warn',
      title: `Напоминание · через ${card.minutes_before} мин`,
      subtitle: `${_esc(card.plan_name)}${cat}`,
      actionsHtml: `
        <button class="activity-btn activity-btn-primary" onclick="planReminderStart('${_esc(card.plan_id)}','${_esc(card.plan_name)}','${_esc(card.plan_category || '')}','${_esc(card.for_date || '')}',this)">Начать сейчас</button>
        <button class="activity-btn" onclick="planSkipClick('${_esc(card.plan_id)}','${_esc(card.for_date || '')}'); this.closest('.assist-msg').remove()">Пропустить</button>
        <button class="activity-btn" onclick="this.closest('.assist-msg').remove()">Позже</button>`,
    });
  }
  else if (card.type === 'evening_retro') {
    const un = card.unfinished || [];
    const unList = un.length ? un.map(u => {
      const t = u.planned_ts ? new Date(u.planned_ts*1000).toLocaleTimeString('ru-RU', {hour:'2-digit', minute:'2-digit'}) : '';
      return `<div style="padding:6px 8px;background:rgba(0,0,0,0.2);border-radius:6px;margin-top:4px;display:flex;gap:8px;font-size:12px">
        <span style="color:#71717a;min-width:42px">${t}</span>
        <span style="flex:1;color:#e4e4e7">${_esc(u.name)}</span>
        <button class="activity-btn" style="padding:2px 8px" onclick="planSkipClick('${_esc(u.id)}','', event).then(() => this.closest('.assist-msg').querySelector('.retro-refresh')?.click())">пропустить</button>
      </div>`;
    }).join('') : '<div style="color:#86efac;font-size:12px;margin-top:4px">Всё выполнено!</div>';

    const ts = card.task_summary;
    let taskSummaryHtml = '';
    if (ts && (ts.done?.length || ts.touched?.length || ts.deferred?.length)) {
      const renderRow = (label, items, color) => {
        if (!items?.length) return '';
        const list = items.slice(0, 5).map(t =>
          `<span style="display:inline-block;padding:2px 8px;background:rgba(0,0,0,0.3);border-radius:10px;margin:2px;font-size:11px;color:#e4e4e7">${_esc((t.text||'').slice(0,40))}</span>`
        ).join('');
        const more = items.length > 5 ? ` <span style="color:#71717a;font-size:11px">+${items.length-5}</span>` : '';
        return `<div style="margin-bottom:6px"><span style="color:${color};font-size:11px;font-weight:600">${label} (${items.length}):</span> ${list}${more}</div>`;
      };
      taskSummaryHtml = _renderBriefSection({
        emoji: '📋',
        kind: 'highlight',
        title: 'Задачи',
        body: renderRow('Сделано', ts.done, '#10b981')
            + renderRow('Незакончено', ts.touched, '#f59e0b')
            + renderRow('Отложено', ts.deferred, '#71717a'),
      });
    }

    const needing = card.tasks_needing_estimate;
    let estimateSection = '';
    if (needing && needing.length) {
      const items = needing.map(t => `
        <div style="margin-top:6px;padding:6px 8px;background:rgba(0,0,0,0.3);border-radius:6px">
          <div style="color:#e4e4e7;font-size:12px;margin-bottom:4px">${_esc((t.text||'').slice(0,80))}</div>
          <div style="display:flex;gap:4px">
            <button class="activity-btn" style="padding:2px 8px;font-size:11px"
                    onclick="retroSetComplexity('${_esc(t.id)}', 0.2, this)">🟢 легко</button>
            <button class="activity-btn" style="padding:2px 8px;font-size:11px"
                    onclick="retroSetComplexity('${_esc(t.id)}', 0.5, this)">🟡 обычно</button>
            <button class="activity-btn" style="padding:2px 8px;font-size:11px"
                    onclick="retroSetComplexity('${_esc(t.id)}', 0.8, this)">🔴 сложно</button>
          </div>
        </div>`).join('');
      estimateSection = _renderBriefSection({
        emoji: '⏱',
        kind: 'warn',
        title: 'Оцени сложность',
        subtitle: `Без оценки калибровка не работает. ${needing.length} ${needing.length === 1 ? 'задача' : 'задач'} ждут.`,
        body: items,
      });
    }

    const mainSection = _renderBriefSection({
      emoji: '🌙',
      kind: 'highlight',
      title: 'Ретро дня',
      subtitle: _esc(card.text || ''),
      body: unList,
      actionsHtml: `
        <button class="activity-btn activity-btn-primary" onclick="openCheckin()">Открыть check-in</button>
        <button class="activity-btn retro-refresh" style="display:none" onclick="planRender()">refresh</button>
        <button class="activity-btn" onclick="this.closest('.assist-msg').remove()">Позже</button>`,
    });

    wrapper.className = 'assist-msg assist-assistant brief-card';
    wrapper.innerHTML = _wrapBriefCard(mainSection + taskSummaryHtml + estimateSection);
  }
  else if (card.type === 'dmn_research_intro') {
    // Wrapper: intro brief-section + nested deep_research card (recursive
    // render). Inner card получает свой wrapper, intro — отдельная section
    // в этом же brief-card. Synthesis показываем в intro даже если inner
    // card пустой/потерян — backend signal всегда включает synthesis text.
    wrapper.className = 'assist-msg assist-assistant brief-card';
    const synthBlock = card.synthesis
      ? `<div style="margin-top:8px;padding:8px 10px;background:rgba(0,0,0,0.25);border-radius:6px;font-size:13px;color:#e4e4e7;line-height:1.5;white-space:pre-wrap"><span style="font-size:10px;color:#a5b4fc;font-weight:600;text-transform:uppercase;letter-spacing:0.4px">Синтез</span><br>${_esc(card.synthesis)}</div>`
      : '';
    const introHtml = _renderBriefSection({
      emoji: '🧠',
      kind: 'highlight',
      title: 'DMN autonomous research',
      subtitle: `Пока ты не смотрел, я разобрала цель «${_esc(card.goal_text || '')}» — ${card.nodes_created || 0} новых нод за ${card.trace_len || 0} шагов.`,
      body: synthBlock,
    });
    wrapper.innerHTML = _wrapBriefCard(introHtml);
    if (card.inner_card) {
      const innerEl = assistRenderCard(card.inner_card);
      if (innerEl) wrapper.appendChild(innerEl);
    }
  }
  else if (card.type === 'overloaded_state') {
    const pressureText = (typeof card.pressure === 'number')
      ? Math.round(card.pressure * 100) + '/100'
      : '';
    const lang = card.lang || 'ru';
    _applyBriefSingle(wrapper, {
      emoji: '🔴',
      kind: 'alert',
      title: `Overload · ${pressureText}`,
      subtitle: _esc(card.goal_text || ''),
      actionsHtml: `
        <button class="activity-btn activity-btn-primary" onclick="lowEnergyPostpone('${_esc(card.goal_id)}', this)">${lang==='ru'?'Перенести на утро':'Move to morning'}</button>
        <button class="activity-btn" onclick="this.closest('.assist-msg').remove()">${lang==='ru'?'Нет, сейчас':'No, now'}</button>`,
    });
  }
  else if (card.type === 'decompose_preview') {
    const id = card.id || ('decomp-' + Date.now());
    wrapper.id = id;
    const subgoals = card.subgoals || [];
    const origAttr = JSON.stringify(card.original || '').replace(/"/g, '&quot;');
    const inputsHtml = subgoals.map((s, i) => `
      <div style="display:flex;align-items:center;gap:8px;margin-top:4px;">
        <span style="color:#52525b;font-size:11px;">${i+1}.</span>
        <input type="text" value="${_esc(s)}" class="decomp-sg"
          style="flex:1;background:rgba(0,0,0,0.3);border:1px solid #3f3f46;border-radius:6px;
          padding:6px 8px;color:#e4e4e7;font-size:13px;"/>
      </div>`).join('');
    _applyBriefSingle(wrapper, {
      emoji: '↯',
      kind: 'highlight',
      title: 'Декомпозиция',
      body: inputsHtml,
      actionsHtml: `
        <button class="activity-btn activity-btn-primary"
          onclick="_assistConfirmDecompose('${id}', ${origAttr})">Создать цель + подзадачи</button>
        <button class="activity-btn"
          onclick="this.closest('.assist-msg').remove()">Отмена</button>`,
    });
  }
  else {
    wrapper.innerHTML = `<div style="padding:10px;background:#27272a;border-radius:10px;font-size:12px;color:#71717a;">${_esc(JSON.stringify(card))}</div>`;
  }

  return wrapper;
}
