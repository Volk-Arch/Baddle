// ── Baddle Assistant — chat-first interface ──────────────────────────

// Phase C Шаг 6: _assistEnergy global удалён. Используем _assistCapacity.
// Backend в /assist response отдаёт
// `capacity: {zone, reason[], phys_ok, affect_ok, cogload_ok, cognitive_load_today}`.
let _assistCapacity = {
  zone: 'green', reason: [],
  phys_ok: true, affect_ok: true, cogload_ok: true,
  cognitive_load_today: 0.0,
};

const _CAPACITY_REASON_RU = {
  hrv_coherence_low: 'когерентность HRV низкая',
  burnout_high:      'выгорание высокое',
  serotonin_low:     'серотонин низкий',
  dopamine_low:      'мотивация просела',
  cogload_high:      'когнитивная нагрузка высокая',
};

// ── Per-axis sync radar (W16.1) ──────────────────────────────────────────
// Pentagon с 5 chem-осями (DA top, 5HT upper-right, NE lower-right,
// ACh lower-left, GABA upper-left). Каждая axis = отрезок от центра,
// длина пропорциональна |user[axis] - system[axis]|. Большая площадь = больше
// рассинхрон. Static background рисуется один раз при инициализации.
const _RADAR_AXES = [
  { key: 'dopamine_gain',          label: 'DA' },
  { key: 'norepinephrine_aperture', label: 'NE' },
  { key: 'gaba_damping',           label: 'GABA' },
  { key: 'acetylcholine_plasticity', label: 'ACh' },
  { key: 'serotonin_hysteresis',   label: '5HT' },
];
const _RADAR_CX = 60, _RADAR_CY = 60, _RADAR_R = 38;

function _radarPoint(axisIdx, frac) {
  // axisIdx 0..4 → angle (top is 0, clockwise). frac ∈ [0,1] = доля радиуса.
  const angle = -Math.PI / 2 + (axisIdx * 2 * Math.PI / _RADAR_AXES.length);
  return [
    _RADAR_CX + _RADAR_R * frac * Math.cos(angle),
    _RADAR_CY + _RADAR_R * frac * Math.sin(angle),
  ];
}

function _radarPolyPoints(fracs) {
  return fracs.map((f, i) => {
    const [x, y] = _radarPoint(i, f);
    return `${x.toFixed(2)},${y.toFixed(2)}`;
  }).join(' ');
}

let _radarBgInited = false;
function _initRadarBg() {
  if (_radarBgInited) return;
  const svg = document.getElementById('dash-axis-radar');
  if (!svg) return;
  const bgGroup = svg.querySelector('.radar-bg');
  const lblGroup = svg.querySelector('.radar-labels');
  if (!bgGroup || !lblGroup) return;
  // Pentagon at full radius
  const ring1 = _radarPolyPoints([1, 1, 1, 1, 1]);
  const ring050 = _radarPolyPoints([0.5, 0.5, 0.5, 0.5, 0.5]);
  const ring025 = _radarPolyPoints([0.25, 0.25, 0.25, 0.25, 0.25]);
  bgGroup.innerHTML = `
    <polygon class="radar-bg-shape" points="${ring1}"></polygon>
    <polygon class="radar-bg-guide" points="${ring050}"></polygon>
    <polygon class="radar-bg-guide" points="${ring025}"></polygon>
    ${_RADAR_AXES.map((_, i) => {
      const [x, y] = _radarPoint(i, 1);
      return `<line class="radar-axis-line" x1="${_RADAR_CX}" y1="${_RADAR_CY}" x2="${x.toFixed(2)}" y2="${y.toFixed(2)}"></line>`;
    }).join('')}
  `;
  // Labels (чуть дальше vertex'а)
  lblGroup.innerHTML = _RADAR_AXES.map((axis, i) => {
    const [x, y] = _radarPoint(i, 1.22);
    return `<text class="radar-label" x="${x.toFixed(2)}" y="${y.toFixed(2)}">${axis.label}</text>`;
  }).join('');
  _radarBgInited = true;
}

function _renderAxisRadar(wave) {
  _initRadarBg();
  const svg = document.getElementById('dash-axis-radar');
  if (!svg) return;
  const dataPoly = svg.querySelector('.radar-data');
  if (!dataPoly) return;
  if (!wave || !wave.axes) {
    dataPoly.setAttribute('points', _radarPolyPoints([0, 0, 0, 0, 0]));
    return;
  }
  const fracs = _RADAR_AXES.map(axis => {
    const v = wave.axes[axis.key];
    return Math.max(0, Math.min(1, typeof v === 'number' ? v : 0));
  });
  dataPoly.setAttribute('points', _radarPolyPoints(fracs));
  // Tooltip — обновляем values в title (sub-axes показывает каждую)
  const sums = fracs.reduce((a, b) => a + b, 0);
  if (sums > 0.01) {
    const labels = _RADAR_AXES.map((a, i) =>
      `${a.label} ${(fracs[i]).toFixed(2)}`
    ).join(' · ');
    svg.setAttribute('title', `Per-axis расхождение: ${labels}\nDaily история — Outcome 🪞 Spread.`);
  }
}

function _capacityIndicatorTooltip(indKey) {
  // Базовый текст из data-attr (HTML title) + reason если этот контур fail
  const base = {
    phys: 'Физиологический: HRV когерентность + выгорание',
    affect: 'Эмоциональный: серотонин + дофамин',
    cogload: 'Когнитивная нагрузка: tasks + switches + complexity',
  }[indKey] || '';
  const myReasons = (_assistCapacity.reason || []).filter(r => {
    if (indKey === 'phys') return r === 'hrv_coherence_low' || r === 'burnout_high';
    if (indKey === 'affect') return r === 'serotonin_low' || r === 'dopamine_low';
    if (indKey === 'cogload') return r === 'cogload_high';
    return false;
  });
  if (!myReasons.length) return base;
  const ru = myReasons.map(r => _CAPACITY_REASON_RU[r] || r).join(', ');
  return `${base}\n— ${ru}`;
}

function updateCapacityIndicators() {
  const grid = document.getElementById('assist-capacity-grid');
  if (!grid) return;
  // Overall zone class на grid
  grid.classList.remove('zone-yellow', 'zone-red');
  if (_assistCapacity.zone === 'yellow') grid.classList.add('zone-yellow');
  else if (_assistCapacity.zone === 'red') grid.classList.add('zone-red');

  const items = [
    { id: 'capacity-phys',    ok: _assistCapacity.phys_ok,    key: 'phys' },
    { id: 'capacity-affect',  ok: _assistCapacity.affect_ok,  key: 'affect' },
    { id: 'capacity-cogload', ok: _assistCapacity.cogload_ok, key: 'cogload' },
  ];
  for (const item of items) {
    const cell = document.getElementById(item.id);
    if (!cell) continue;
    const icon = cell.querySelector('.capacity-icon');
    if (icon) icon.textContent = item.ok ? '🟢' : '🔴';
    cell.classList.toggle('fail', !item.ok);
    cell.title = _capacityIndicatorTooltip(item.key);
  }
}
let _assistHRV = null;
let _assistAlertsPolling = false;

// ── Chat persistence (server-side) ─────────────────────────────────
// Раньше чат жил в browser localStorage — терялся при смене устройства
// и ломал симметрию с другими персистентными данными (goals/activity/
// state_graph — все на сервере). Сейчас через /assist/chat/* endpoints:
//   GET    /assist/chat/history  → [{kind, ...}, ...]
//   POST   /assist/chat/append   ← одна entry
//   POST   /assist/chat/clear
// Dedup morning briefing'ов живёт на сервере (chat_history._dedup_morning).

// One-time migration: убираем старый localStorage-ключ. Данные не
// переносим — серверная история уже заменила клиентскую.
try {
  if (localStorage.getItem('baddle-chat-history') !== null) {
    localStorage.removeItem('baddle-chat-history');
    console.info('[chat] migrated: cleared legacy localStorage chat-history');
  }
} catch(e) { /* silent */ }

function _chatStorePush(entry) {
  // Fire-and-forget: не ждём response, не блокируем UI-поток.
  fetch('/assist/chat/append', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(entry),
  }).catch(e => console.warn('[chat] append failed:', e));
}

async function _chatStoreLoad() {
  try {
    const r = await fetch('/assist/chat/history');
    const d = await r.json();
    return Array.isArray(d.entries) ? d.entries : [];
  } catch(e) {
    console.warn('[chat] load failed:', e);
    return [];
  }
}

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


async function assistClearChat() {
  if (!confirm('Очистить историю чата?')) return;
  try {
    await fetch('/assist/chat/clear', {method: 'POST'});
  } catch(e) { console.warn('[chat] clear failed:', e); }
  const container = document.getElementById('assist-messages');
  if (container) container.innerHTML = '<div class="assist-empty">Baddle готов. Напиши что угодно — цель, вопрос, гипотезу.</div>';
}

// Intro-строки observation/scout/DMN alert'ов — если следом нет card'а
// (из-за старого бага persistence), intro висит как мусор. Фильтруем.
const _ORPHAN_INTRO_PATTERNS = [
  '💡 Я заметил паттерн',
  '💡 Пока ты не смотрел',
  '💡 While you were away',
  '🔗 DMN-инсайт',
  '🔗 DMN insight',
];

function _isOrphanIntro(entry, next) {
  if (!entry || entry.kind !== 'msg' || entry.role !== 'assistant') return false;
  const content = entry.content || '';
  const matches = _ORPHAN_INTRO_PATTERNS.some(p => content.startsWith(p));
  if (!matches) return false;
  return !(next && next.kind === 'card');
}

async function _restoreChatHistory() {
  const hist = await _chatStoreLoad();
  if (!hist.length) return false;
  const container = document.getElementById('assist-messages');
  if (!container) return false;
  // Clear empty-state placeholder
  const empty = container.querySelector('.assist-empty');
  if (empty) empty.remove();
  // Фильтр сиротских intro (defensive — сервер таких не должен отдавать
  // после всех фиксов, но legacy-записи могут остаться).
  const filtered = hist.filter((e, i) => !_isOrphanIntro(e, hist[i + 1]));
  filtered.forEach(entry => {
    if (entry.kind === 'msg') {
      assistAddMsg(entry.role, entry.content, entry.meta, /*persist=*/false);
    } else if (entry.kind === 'card') {
      const el = assistRenderCard(entry.card);
      container.appendChild(el);
    }
  });
  container.scrollTop = container.scrollHeight;
  return true;
}

// ── Message rendering ──────────────────────────────────────────────────

function assistAddMsg(role, content, meta, persist) {
  if (persist !== false) {
    _chatStorePush({ kind: 'msg', role: role, content: content, meta: meta });
  }
  const container = document.getElementById('assist-messages');
  if (!container) return null;
  // Remove empty-state placeholder on first real message
  const empty = container.querySelector('.assist-empty');
  if (empty) empty.remove();
  const div = document.createElement('div');
  div.className = 'assist-msg assist-' + role;
  div.style.cssText = 'max-width:85%;padding:12px 16px;border-radius:16px;font-size:14px;line-height:1.5;margin-bottom:12px;';

  if (role === 'user') {
    div.style.background = '#4f46e5';
    div.style.color = 'white';
    div.style.alignSelf = 'flex-end';
    div.style.borderBottomRightRadius = '4px';
  } else if (role === 'assistant') {
    div.style.background = '#1f1f23';
    div.style.color = '#e4e4e7';
    div.style.alignSelf = 'flex-start';
    div.style.borderBottomLeftRadius = '4px';
  } else if (role === 'system') {
    div.style.background = '#27272a';
    div.style.color = '#a1a1aa';
    div.style.fontSize = '12px';
    div.style.alignSelf = 'center';
  }

  // Content
  const contentDiv = document.createElement('div');
  contentDiv.style.whiteSpace = 'pre-wrap';
  contentDiv.style.wordBreak = 'break-word';
  contentDiv.textContent = content;
  div.appendChild(contentDiv);

  // Meta (mode badge, energy cost, etc.)
  if (meta) {
    const metaDiv = document.createElement('div');
    metaDiv.style.cssText = 'font-size:11px;color:#52525b;margin-top:6px;display:flex;gap:8px;flex-wrap:wrap;';
    if (meta.mode) {
      const badge = document.createElement('span');
      badge.style.cssText = 'background:#312e81;color:#a5b4fc;padding:2px 8px;border-radius:6px;font-weight:500';
      badge.textContent = meta.mode_name || meta.mode;
      metaDiv.appendChild(badge);
    }
    if (meta.energy_cost) {
      const e = document.createElement('span');
      e.textContent = '⚡ ' + meta.energy_cost;
      metaDiv.appendChild(e);
    }
    if (meta.hrv_note) {
      const h = document.createElement('span');
      h.style.color = '#10b981';
      h.textContent = meta.hrv_note;
      metaDiv.appendChild(h);
    }
    div.appendChild(metaDiv);
  }

  // Step-deeper toolbar: скрыт под кнопкой «⋯» в углу сообщения.
  // Исключаем mode_name'ы у которых graph-step actions бессмысленны
  // (брифинг, команды, intro-карточки наблюдения/DMN/Scout).
  const _noStepModes = new Set([
    'Утро', 'утренний брифинг',
    'Команды', 'Check-in', 'Ошибка',
    'Наблюдение',                // «💡 Я заметил паттерн» intro
    'DMN', 'Scout',              // «🔗 DMN-инсайт», «💡 Пока ты не смотрел»
    'Защита', 'Guard',           // lowEnergyPostpone подтверждения
    'Activity',                  // start/stop/switch трекера
    'Новая цель', 'Новая привычка', 'Новое ограничение',  // ручное создание целей
    'Debug',                                              // /debug/alerts/trigger-all
  ]);
  if (role === 'assistant' && meta && (meta.mode || meta.mode_name)
      && !_noStepModes.has(meta.mode_name)
      && typeof assistAttachStepActions === 'function') {
    assistAttachStepActions(div);
  }

  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
  return div;
}

// ── Render structured cards ─────────────────────────────────────────────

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
        sim_mode: 'embedding',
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

let _neurochemPolling = false;
let _lastCameraState = false;

// Human-readable labels — technical terms stay in tooltips
const _MODE_LABELS = {
  exploration: 'исследует',
  execution: 'фокус',
  recovery: 'восстанавливается',
  integration: 'собирает',
  stabilize: 'стабилизация',
  conflict: 'конфликт',
  protective_freeze: 'защитный режим',
  shift: 'сдвиг',
};
const _ACTION_LABELS = {
  smartdc: 'проверка',
  elaborate: 'углубляю',
  think_toward: 'генерирую',
  collapse: 'объединяю',
  compare: 'сравниваю',
  pump: 'ищу мост',
  stable: 'готово',
  ask: 'спрашиваю',
  synthesize: 'синтез',
  none: '—',
};
const _ORIGIN_LABELS = {
  '1_rest': '◌ покой',
  '1_held': '● в работе',
};

// ── Chip popover: клик по чипу → объяснение + все sibling-состояния ───
// UX-мотив: «исследует» (horizon state), «нейтральное» (Voronoi region),
// «покой» (state_origin), «overload» (activity zone) — 4 разных оси без
// подсказки что вообще может быть. Popup показывает что этот тип
// значит + список всех возможных вариантов с описаниями.

const _HORIZON_STATE_INFO = {
  exploration:       {label: 'исследует', desc: 'Низкая precision, широкий кону с — ищем варианты'},
  execution:         {label: 'фокус',     desc: 'Высокая precision, узкий конус — идём к цели'},
  recovery:          {label: 'восстанавливается', desc: 'NE низкий, DA дрейфует — паузa'},
  integration:       {label: 'собирает',  desc: 'Верифицируем соединения между нодами'},
  stabilize:         {label: 'стабилизация', desc: 'Насыщение — удерживаем достигнутое'},
  conflict:          {label: 'конфликт',  desc: 'Противоречия в графе — требуют разрешения'},
  protective_freeze: {label: 'защитный режим', desc: 'Много отказов — переход в режим охраны'},
  shift:             {label: 'сдвиг',     desc: 'Переход между режимами'},
};

const _ORIGIN_INFO = {
  '1_rest': {label: '◌ покой',    desc: 'Система в фоне, DMN может бродить по графу'},
  '1_held': {label: '● в работе', desc: 'Активный запрос юзера — Horizon держит фокус'},
};

const _NAMED_STATE_INFO = {
  flow:       {label: '🌊 поток',       desc: 'Оптимум: активность ↔ вовлечённость'},
  curiosity:  {label: '🧭 любопытство', desc: 'Ищу новое, низкая усталость'},
  stress:     {label: '⚠ стресс',       desc: 'NE высокий, устойчивость падает'},
  burnout:    {label: '🔥 выгорание',   desc: 'Высокое burnout + низкий DA'},
  apathy:     {label: '💤 апатия',      desc: 'Низкие DA + активность + resolve'},
  meditation: {label: '🧘 медитация',   desc: 'Низкая активность, высокая устойчивость'},
  excitement: {label: '✨ возбуждение', desc: 'Высокая активность + positive'},
  frustration:{label: '😤 раздражение', desc: 'Частые rejects, NE растёт'},
  calm:       {label: '😊 покой',       desc: 'Стабильно, нейтральная валентность'},
  neutral:    {label: '😐 нейтральное', desc: 'Default / недостаточно сигнала'},
};

const _ACTIVITY_ZONE_INFO = {
  recovery:    {label: '🟢 восстановление', desc: 'HRV ok + движения нет — здоровая пауза'},
  stress_rest: {label: '🟡 стресс в покое', desc: 'Низкий HRV при неподвижности — тревога'},
  healthy_load:{label: '🔵 здоровая нагрузка', desc: 'HRV ok + движение — продуктивная активность'},
  overload:    {label: '🔴 перегрузка',     desc: 'Низкий HRV + высокая активность — риск'},
};

let _chipPopupCurrentEl = null;

function _chipPopupClose() {
  const pop = document.getElementById('chip-info-popup');
  if (pop) pop.remove();
  _chipPopupCurrentEl = null;
  document.removeEventListener('click', _chipPopupClickOutside, true);
  document.removeEventListener('keydown', _chipPopupEsc, true);
}
function _chipPopupClickOutside(e) {
  const pop = document.getElementById('chip-info-popup');
  if (!pop) return;
  if (pop.contains(e.target) || (_chipPopupCurrentEl && _chipPopupCurrentEl.contains(e.target))) return;
  _chipPopupClose();
}
function _chipPopupEsc(e) { if (e.key === 'Escape') _chipPopupClose(); }

function _showChipInfo(anchor, title, items, currentKey, extraSection) {
  _chipPopupClose();
  _chipPopupCurrentEl = anchor;
  const pop = document.createElement('div');
  pop.id = 'chip-info-popup';
  pop.className = 'chip-info-popup';
  const entries = Object.entries(items).map(([k, info]) => {
    const isCurr = k === currentKey;
    return `<li class="${isCurr ? 'current' : ''}">
      <span class="chip-info-label">${_esc(info.label)}</span>
      <span class="chip-info-desc">${_esc(info.desc)}</span>
    </li>`;
  }).join('');
  pop.innerHTML = `
    <div class="chip-info-title">${_esc(title)}</div>
    <ul class="chip-info-list">${entries}</ul>
    ${extraSection || ''}
    <div class="chip-info-hint">Esc или клик вне — закрыть</div>`;
  document.body.appendChild(pop);
  // Position под anchor
  const r = anchor.getBoundingClientRect();
  pop.style.top = (r.bottom + window.scrollY + 4) + 'px';
  const left = Math.min(r.left + window.scrollX, window.innerWidth - 320);
  pop.style.left = Math.max(8, left) + 'px';
  setTimeout(() => {
    document.addEventListener('click', _chipPopupClickOutside, true);
    document.addEventListener('keydown', _chipPopupEsc, true);
  }, 10);
}

async function chipInfoHorizonState(el) {
  // В дополнение к 8 horizon states показываем 14 thinking-mode'ов (graph modes)
  let modesHtml = '';
  try {
    const modes = await (await fetch('/modes')).json();
    const lis = modes.map(m => `<li><span class="chip-info-label">${_esc(m.name || m.id)}</span>
      <span class="chip-info-desc">${_esc(m.intro || '')}</span></li>`).join('');
    modesHtml = `<div class="chip-info-title" style="margin-top:10px">Thinking modes (14)</div>
      <ul class="chip-info-list">${lis}</ul>`;
  } catch(e) {}
  const curKey = (el.dataset.stateKey || '').trim();
  _showChipInfo(el, 'Horizon state (внутренний режим)', _HORIZON_STATE_INFO, curKey, modesHtml);
}

function chipInfoOrigin(el) {
  const curKey = (el.dataset.stateKey || '').trim();
  _showChipInfo(el, 'State origin (тонус системы)', _ORIGIN_INFO, curKey);
}

function chipInfoNamedState(el) {
  const curKey = (el.dataset.stateKey || '').trim();
  _showChipInfo(el, 'Named state (Voronoi регион юзера)', _NAMED_STATE_INFO, curKey);
}

function chipInfoActivityZone(el) {
  const curKey = (el.dataset.stateKey || '').trim();
  _showChipInfo(el, 'Activity zone (HRV × движение)', _ACTIVITY_ZONE_INFO, curKey);
}

// RU descriptions для 4F + syndromes — rich tooltips on hover.
const _4F_RU_INFO = {
  fight: {
    label: 'Fight — пробить силой',
    desc: 'Реакция: сосредоточиться, давить через сопротивление, закрыть задачу несмотря на сигналы усталости. Под капотом: внутренние predictions переоценены — система игнорирует sensory feedback. Что Baddle сделает: сохранит focused тон, suggest deep_work (не дробит задачу).',
  },
  flight: {
    label: 'Flight — переключиться',
    desc: 'Реакция: уйти от текущей боли в другой контекст, бросить task, сменить категорию. Под капотом: sensory precision доминирует над внутренней. Что Baddle сделает: легитимизирует переключение, suggest motor activity (отдых через смену контура).',
  },
  freeze: {
    label: 'Freeze — застыть',
    desc: 'Реакция: возвращаться к task снова и снова без прогресса, идеи теряют чёткость, действие не запускается. Под капотом: precision collapse — нет ясного winner среди predictions. Что Baddle сделает: gentle тон, suggest decompose до микро-шага ≤2 минут.',
  },
  fawn: {
    label: 'Fawn — соглашаться',
    desc: 'Реакция: брать дополнительные задачи помочь другим, accept все suggestions immediately, переписывать свои планы под чужие. Под капотом: external/social precision overrides own predictions. Что Baddle сделает: neutral тон, suggest maintain (вернуть фокус на свои приоритеты, не offering compliance).',
  },
};

const _SYNDROME_RU_INFO = {
  hyperarousal: {
    label: 'Hyperarousal — разгон',
    desc: 'Сдвиг параметров ближе к hyperarousal cluster: высокий NE + растущая ACh-пластичность + неустойчивая precision. Признаки: частые переключения, сложно удержать длинный блок. Что помогает: короткие сессии 25-45мин с явными переключениями, notification batching.',
  },
  sensory_lock: {
    label: 'Sensory-lock — залипание',
    desc: 'Сдвиг к sensory-lock cluster: узкая aperture + низкая GABA + высокая ACh. Признаки: один контекст подолгу, плохая переносимость переключений. Что помогает: длинные блоки в одном контексте, минимум switching.',
  },
  internal_dominance: {
    label: 'Internal-precision — внутреннее доминирует',
    desc: 'Сдвиг: внутренние predictions переоценены относительно sensory. Признаки: уверенность в моделях которые расходятся с реальностью. Что помогает: reality-grounding tools — записывай predictions vs outcomes ежедневно.',
  },
  flat_precision: {
    label: 'Flat-precision — всё одинаково',
    desc: 'Сдвиг: precision collapsed на всех axes. Признаки: ничего не выделяется как важное, апатия. Что помогает: behavioral activation — крошечные действия без оценки результата.',
  },
  attention_fragmentation: {
    label: 'Attention-fragmentation — DMN перетягивает',
    desc: 'СДВГ-like signature: сложно переключиться **в фокус** из default mode (mind-wandering). DMN drift доминирует над TPN (task-positive). Под капотом: высокая ACh-пластичность без anchor + неустойчивая aperture + низкая GABA. Что помогает: внешние якоря (явные context boundaries), single-task blocks с timer, accept DMN drift в коротких блоках вместо борьбы с ним. **Note:** точное detection требует time-in-DMN-vs-TPN observable (deferred — roadmap).',
  },
  novelty_alarm: {
    label: 'Novelty-alarm — реакция на неизвестность',
    desc: 'ПТСР-like signature: сильная реакция на любую новую/неизвестную ситуацию. Baseline NE elevated, amplified surprise spike + slow recovery после triggers. Что помогает: predictability buffer — явные ритуалы перед unknown events, explicit pre-warm (предварительный обзор), recovery windows после exposure. **Note:** точное detection требует surprise-amplitude-at-novel + recovery time observables (deferred — roadmap).',
  },
};

const _PRECISION_GENERAL_HELP = (
  'Stress profile показывает где параметры твоей системы сдвинуты. ' +
  '4F — типичные реакции на стресс. Syndrome — направления сдвига. ' +
  'Это **observation tool** — не диагноз. Текст всегда «у тебя сдвиг по X», никогда «у тебя X».'
);

// Precision profile popover (4F + syndrome anchors). Server-fetched —
// показывает personal nearest anchor + proximities + behavior counts.
async function chipInfoPrecisionProfile(el) {
  _chipPopupClose();
  _chipPopupCurrentEl = el;
  const pop = document.createElement('div');
  pop.id = 'chip-info-popup';
  pop.className = 'chip-info-popup';
  pop.innerHTML = '<div class="chip-info-title">🎯 Stress profile</div><div style="padding:10px">загрузка…</div>';
  document.body.appendChild(pop);
  const r = el.getBoundingClientRect();
  pop.style.top = (r.bottom + window.scrollY + 4) + 'px';
  pop.style.left = Math.max(8, Math.min(r.left + window.scrollX, window.innerWidth - 380)) + 'px';
  setTimeout(() => {
    document.addEventListener('click', _chipPopupClickOutside, true);
    document.addEventListener('keydown', _chipPopupEsc, true);
  }, 10);
  await _renderPrecisionPopover(pop);
}

async function _renderPrecisionPopover(pop) {
  try {
    const data = await fetch('/precision/profile').then(r => r.json());
    if (!data.ok) {
      pop.innerHTML = '<div class="chip-info-title">🎯 Stress profile</div><div style="padding:10px">нет данных</div>';
      return;
    }
    const nearest = data.nearest || {};
    const f4 = data['4f_anchor_proximities'] || {};
    const f4b = data['4f_behavior'] || {};
    const samples = data.behavior_samples || 0;
    const dominant = data['4f_dominant'] || '';

    const f4Bar = (key, emoji, label) => {
      const anchorP = (f4[key] || 0) * 100;
      const behaviorP = (f4b[key] || 0) * 100;
      const isDom = key === dominant;
      const info = _4F_RU_INFO[key] || {};
      const tip = `${info.label || label}\n\n${info.desc || ''}\n\nИз chem-state: ${anchorP.toFixed(0)}%${samples >= 5 ? `\nИз behavior: ${behaviorP.toFixed(0)}%` : ''}`;
      return `<div class="precision-4f-row${isDom ? ' dominant' : ''}" title="${_esc(tip)}">
        <span class="precision-4f-label">${emoji} ${label}</span>
        <div class="precision-4f-bar-wrap">
          <div class="precision-4f-bar anchor" style="width:${anchorP.toFixed(0)}%"></div>
          ${samples >= 5 ? `<div class="precision-4f-bar behavior" style="width:${behaviorP.toFixed(0)}%"></div>` : ''}
        </div>
        <span class="precision-4f-pct">${anchorP.toFixed(0)}%</span>
      </div>`;
    };

    const allProx = data.proximities || {};
    const sigAnchors = (data.anchors || []).filter(a => a.category === 'signature');
    const sigRows = sigAnchors.map(a => {
      const p = (allProx[a.key] || 0) * 100;
      const info = _SYNDROME_RU_INFO[a.key] || {};
      const tip = `${info.label || a.label}\n\n${info.desc || a.advice || ''}\n\nProximity: ${p.toFixed(0)}%`;
      return `<div class="precision-sig-row" title="${_esc(tip)}">
        <span>${a.emoji} ${_esc(a.label)}</span>
        <span class="precision-sig-pct">${p.toFixed(0)}%</span>
      </div>`;
    }).join('');

    // Onboarding form when no behavior accumulated yet
    const onboardingHtml = samples === 0 ? `
      <div class="precision-onboarding">
        <div class="precision-onb-title">📝 Расскажи как ты обычно реагируешь</div>
        <div class="precision-onb-q">Когда подходит deadline и стресс растёт — что обычно делаешь?</div>
        <div class="precision-onb-options">
          <button onclick="precisionOnboardingPick('fight')"  title="${_esc(_4F_RU_INFO.fight.desc)}">💪 Сосредотачиваюсь и пробиваю силой</button>
          <button onclick="precisionOnboardingPick('flight')" title="${_esc(_4F_RU_INFO.flight.desc)}">🚪 Переключаюсь на что-то другое</button>
          <button onclick="precisionOnboardingPick('freeze')" title="${_esc(_4F_RU_INFO.freeze.desc)}">🌱 Залипаю, не могу запустить</button>
          <button onclick="precisionOnboardingPick('fawn')"   title="${_esc(_4F_RU_INFO.fawn.desc)}">🛡 Беру доп. задачи помочь</button>
        </div>
        <div class="precision-onb-hint">Это seed — потом реальные действия скорректируют.</div>
      </div>
    ` : '';

    const samplesText = samples >= 5
      ? '<span class="precision-bage-ok">behavior posterior активен</span>'
      : samples > 0
        ? `<span class="precision-bage-pending">прогресс ${samples}/5</span>`
        : '<span class="precision-bage-pending">behavior pending</span>';

    // Primary view: 4 scales (spectra с двумя полюсами). User position
    // на каждой [-1, +1]; balanced=|pos|<0.3. Replaces flat anchor list
    // как primary visualization.
    const scales = data.scales || [];
    const scalesHtml = scales.map(s => {
      const pct = ((s.position + 1) / 2 * 100).toFixed(0);  // [-1,+1] → [0,100]
      const balanced = s.balanced;
      const tipBalanced = balanced
        ? `${s.label}: позиция ${(s.position * 100).toFixed(0)}% — в балансе. ${_esc(s.advice)}`
        : `${s.label}: сдвиг ${(s.position * 100).toFixed(0)}% к ${s.dominant_side === 'right' ? s.right.label : s.left.label}. ${_esc(s.advice)}`;
      return `<div class="precision-scale-row${balanced ? ' balanced' : ''}" title="${_esc(tipBalanced)}">
        <div class="precision-scale-label">${_esc(s.label)}</div>
        <div class="precision-scale-axis">
          <span class="precision-scale-pole left" title="${_esc(s.left.label + '\n\n' + s.left.advice)}">${_esc(s.left.emoji)} ${_esc(s.left.label)}</span>
          <div class="precision-scale-track">
            <div class="precision-scale-mid"></div>
            <div class="precision-scale-indicator${balanced ? ' balanced' : ''}" style="left:${pct}%"></div>
          </div>
          <span class="precision-scale-pole right" title="${_esc(s.right.label + '\n\n' + s.right.advice)}">${_esc(s.right.label)} ${_esc(s.right.emoji)}</span>
        </div>
      </div>`;
    }).join('');

    // Anchor detail — collapsible debug view (Friston-anchor data behind scales)
    const anchorDetailHtml = `
      <details class="precision-detail">
        <summary>Детали (4F + syndrome anchors)</summary>
        <div class="chip-info-section-title">4F responses · ${samplesText}</div>
        ${f4Bar('fight',  '💪', 'Fight (сила)')}
        ${f4Bar('flight', '🚪', 'Flight (побег)')}
        ${f4Bar('freeze', '🌱', 'Freeze (ступор)')}
        ${f4Bar('fawn',   '🛡', 'Fawn (согласие)')}
        <div class="chip-info-section-title">Syndrome shifts</div>
        ${sigRows || '<div style="font-size:10px;color:#71717a;padding:4px 8px">—</div>'}
      </details>`;

    pop.innerHTML = `
      <div class="chip-info-title" title="${_esc(_PRECISION_GENERAL_HELP)}">🎯 Stress profile <span style="font-size:10px;color:#71717a;font-weight:normal">(наведи для пояснений)</span></div>
      <div class="precision-nearest" title="${_esc((nearest.advice || '') + '\n\nЭто ближайший anchor к твоему текущему chem-state. Не диагноз — observation tool.')}">
        <div class="precision-nearest-label">${_esc(nearest.emoji || '•')} ${_esc(nearest.label || '')}</div>
        <div class="precision-nearest-advice">${_esc(nearest.advice || '')}</div>
      </div>
      ${onboardingHtml}
      <div class="chip-info-section-title" title="4 шкалы между крайностями. Indicator показывает баланс — слева/справа/посередине. Hover — что значит каждая крайность + advice.">Шкалы баланса</div>
      ${scalesHtml}
      ${anchorDetailHtml}
      <div class="chip-info-hint">indicator = твоя позиция · по краям полюса · 0 = баланс · Esc закрыть</div>
    `;
  } catch (e) {
    pop.innerHTML = '<div class="chip-info-title">🎯 Stress profile</div><div style="padding:10px">ошибка загрузки</div>';
  }
}

async function precisionOnboardingPick(label) {
  try {
    await fetch('/precision/onboarding', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({label, count: 5}),
    });
    // Re-render popover with updated state
    const pop = document.getElementById('chip-info-popup');
    if (pop) await _renderPrecisionPopover(pop);
  } catch (e) { /* silent */ }
}

async function assistPollNeurochem() {
  if (!_neurochemPolling) return;
  try {
    const r = await fetch('/assist/state');
    const d = await r.json();
    _updateNeurochemPanel(d);
    _updateLmBadge(d.api_health);
  } catch(e) { /* silent */ }
  // Подтягиваем фоновый статус (DMN + heartbeat) — реже, только если dashboard открыт
  if (_baddleSub === 'dashboard') {
    _refreshBackgroundStatus();
  }
  // Also refresh timeline when open (cheaper than fetching /graph/self every time)
  if (_timelineOpen) _refreshTimeline();
  setTimeout(assistPollNeurochem, 3000);
}

async function _refreshBackgroundStatus() {
  try {
    const r = await fetch('/loop/status');
    const st = await r.json();
    const dashBG = document.getElementById('dash-background');
    const dashDMN = document.getElementById('dash-dmn');
    if (!dashBG || !dashDMN) return;

    const dmn = st.dmn || {};
    const hbAge = st.last_heartbeat ? (Date.now()/1000 - st.last_heartbeat) : null;
    const dmnAge = st.last_dmn ? (Date.now()/1000 - st.last_dmn) : null;

    // Main value: DMN status
    if (dmn.eligible_now) {
      dashBG.textContent = 'DMN ready';
      dashBG.style.color = '#10b981';
    } else if (dmnAge !== null && dmnAge < 300) {
      dashBG.textContent = `DMN бодрствовал ${Math.round(dmnAge)}с назад`;
      dashBG.style.color = '#818cf8';
    } else {
      dashBG.textContent = 'DMN ждёт';
      dashBG.style.color = '#a1a1aa';
    }

    // Sub: heartbeat + blocked reason (technical → user-friendly)
    const hb = hbAge !== null ? `heartbeat ${Math.round(hbAge/60)}м назад` : 'heartbeat —';
    const blockedRaw = dmn.blocked_by ? dmn.blocked_by.split(' (')[0] : '';
    const _BLOCK_MAP = {
      'DMN_INTERVAL not elapsed': 'ждёт интервал',
      'PROTECTIVE_FREEZE': 'защитный режим',
      'NE too high': 'возбуждён',
      'user active recently': 'ты был недавно активен',
    };
    const blockedHuman = blockedRaw ? (_BLOCK_MAP[blockedRaw] || blockedRaw) : 'готов';
    dashDMN.textContent = `${hb} · ${blockedHuman}`;
  } catch(e) { /* silent */ }
}

function _updateLmBadge(health) {
  const el = document.getElementById('assist-lm-status');
  if (!el || !health) return;
  const st = health.status;
  el.classList.remove('lm-ok','lm-degraded','lm-offline');
  if (st === 'ok') {
    // Показываем короткое «LM ok» только если раньше был offline/degraded
    if (el.dataset.prev && el.dataset.prev !== 'ok') {
      el.classList.add('lm-ok');
      el.textContent = 'LM ok';
      el.style.display = '';
      setTimeout(() => { if (el.classList.contains('lm-ok')) el.style.display = 'none'; }, 3000);
    } else {
      el.style.display = 'none';
    }
  } else if (st === 'degraded') {
    el.classList.add('lm-degraded');
    el.textContent = `LM degraded (${health.consecutive_failures} fails)`;
    el.title = health.last_error || '';
    el.style.display = '';
  } else if (st === 'offline') {
    el.classList.add('lm-offline');
    el.textContent = '⚠ LM offline';
    el.title = health.last_error || '';
    el.style.display = '';
  } else {
    el.style.display = 'none';
  }
  el.dataset.prev = st;
}

function assistStartNeurochemPolling() {
  if (_neurochemPolling) return;
  _neurochemPolling = true;
  assistPollNeurochem();
}

function _updateNeurochemPanel(metrics) {
  if (!metrics) return;
  const neuro = metrics.neurochem || {};
  const serotonin = neuro.serotonin_hysteresis || 0;
  const norepi    = neuro.norepinephrine_aperture || 0;
  const dopamine  = neuro.dopamine_gain || 0;
  const burnout   = neuro.burnout || 0;

  const setBar = (fillId, valId, value, isBurnout) => {
    const fill = document.getElementById(fillId);
    const val = document.getElementById(valId);
    if (!fill || !val) return;
    const v = typeof value === 'number' ? value : 0;
    fill.style.width = (v * 100).toFixed(0) + '%';
    val.textContent = v.toFixed(2);
    if (isBurnout && v > 0.15) {
      fill.style.background = '#dc2626';  // darker red when over freeze threshold
    }
  };
  setBar('neuro-s-fill',    'neuro-s-val',    serotonin);
  setBar('neuro-ne-fill',   'neuro-ne-val',   norepi);
  setBar('neuro-da-fill',   'neuro-da-val',   dopamine);
  setBar('neuro-burn-fill', 'neuro-burn-val', burnout, true);

  // User-side (symbiosis mirror) — same bars, different source
  const user = metrics.user_state || {};
  setBar('user-da-fill',   'user-da-val',   user.dopamine_gain || 0);
  setBar('user-s-fill',    'user-s-val',    user.serotonin_hysteresis || 0);
  setBar('user-ne-fill',   'user-ne-val',   user.norepinephrine_aperture || 0);
  setBar('user-burn-fill', 'user-burn-val', user.burnout || 0);
  // Agency — 5-я ось (OQ #2), собираем данные пока НЕ в sync_error vector.
  // Default 0.5 = нет данных (planned=0 → не обновлялось).
  setBar('user-agency-fill', 'user-agency-val', typeof user.agency === 'number' ? user.agency : 0.5);

  // Phase D: balance() — резонансный скаляр (DA·NE·ACh)/(5HT·GABA).
  // Corridor [0.5, 1.5] = green; [0.3, 0.5] | [1.5, 2.0] = yellow; иначе red.
  const _balanceColor = (v) => {
    if (v == null || isNaN(v)) return '';
    if (v >= 0.5 && v <= 1.5) return 'green';
    if ((v >= 0.3 && v < 0.5) || (v > 1.5 && v <= 2.0)) return 'yellow';
    return 'red';
  };
  const _setBalanceCell = (valId, cellId, v) => {
    const valEl = document.getElementById(valId);
    const cellEl = document.getElementById(cellId);
    if (!valEl || !cellEl) return;
    if (typeof v !== 'number' || isNaN(v)) {
      valEl.textContent = '—';
      cellEl.classList.remove('green', 'yellow', 'red');
      return;
    }
    valEl.textContent = v.toFixed(2);
    cellEl.classList.remove('green', 'yellow', 'red');
    cellEl.classList.add(_balanceColor(v));
  };
  _setBalanceCell('balance-user-val', 'balance-user',
                   typeof user.balance === 'number' ? user.balance : null);
  _setBalanceCell('balance-system-val', 'balance-system',
                   typeof neuro.balance === 'number' ? neuro.balance : null);

  // Counter-wave bit (Правило 7): R = passive resonance, C = active
  // counter-wave generation (резонатор компенсирует desync >0.15).
  const _setBalanceMode = (id, m) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.remove('r', 'c');
    if (m === 'R' || m === 'C') {
      el.textContent = m;
      el.classList.add(m.toLowerCase());
    } else {
      el.textContent = '';
    }
  };
  _setBalanceMode('balance-user-mode', user.mode);
  _setBalanceMode('balance-system-mode', neuro.mode);

  // Sync indicator: единственная установка — в #dash-sync-regime/#dash-sync-error
  // (ниже, в "Dashboard status strip" блоке). Старый sync-divider удалён.

  // Dopamine phasic arrow (legacy — new dopamine is single scalar, so always hidden)
  const phasicEl = document.getElementById('neuro-da-phasic');
  if (phasicEl) phasicEl.style.display = 'none';

  // Mode badge + freeze animation
  const modeEl = document.getElementById('neuro-mode');
  if (modeEl) {
    const state = metrics.state || 'exploration';
    modeEl.textContent = _MODE_LABELS[state] || state;
    modeEl.title = 'Horizon state: ' + state + ' — клик для полного списка';
    modeEl.dataset.stateKey = state;
    modeEl.classList.toggle('freeze', state === 'protective_freeze');
  }

  // State origin badge
  const originEl = document.getElementById('neuro-origin');
  if (originEl) {
    const origin = neuro.state_origin || '1_rest';
    originEl.textContent = _ORIGIN_LABELS[origin] || origin;
    originEl.title = 'state_origin: ' + origin + ' — клик для описания';
    originEl.dataset.stateKey = origin;
  }

  // Named user-state badge (8-region РГК-карта по chem profile)
  const namedEl = document.getElementById('neuro-user-named');
  if (namedEl && metrics.user_state && metrics.user_state.named_state) {
    const ns = metrics.user_state.named_state;
    // Backend (user_state_map.py) даёт emoji в response напрямую.
    // Fallback на ◯ если key неизвестен (legacy snapshot).
    const em = ns.emoji || '◯';
    namedEl.textContent = `${em} ${(ns.label || ns.key).toLowerCase()}`;
    namedEl.title = (ns.advice || ns.key) + ' — клик для списка всех регионов';
    namedEl.dataset.stateKey = ns.key || 'flow';
  }

  // Sync block в Сihн-card (regime + sync%). Раньше был дубль также в neuro-divider
  // и в status-strip; теперь — единственное место. named_state/horizon показаны
  // в чипах ТЫ-card / BADDLE-card (live-обновляются ниже).
  try {
    const regime = metrics.sync_regime || '—';
    const syncErr = metrics.sync_error;
    const dashSR = document.getElementById('dash-sync-regime');
    const dashSE = document.getElementById('dash-sync-error');
    if (dashSR) dashSR.textContent = regime.toUpperCase();
    if (dashSE) dashSE.textContent = (syncErr !== undefined && syncErr !== null)
      ? `sync ${Math.round((1 - Math.min(1, syncErr)) * 100)}% · err ${syncErr.toFixed(2)}`
      : 'sync —';
    // Per-axis sync radar (W16.1) — pentagon с 5 chem-осями, площадь ∝ desync.
    _renderAxisRadar(metrics.sync_error_wave);
  } catch(e) {}

  // Activity zone badge (HRV × activity — 4 зоны)
  const zoneEl = document.getElementById('neuro-activity-zone');
  if (zoneEl) {
    const az = metrics.user_state?.activity_zone;
    if (az && az.key) {
      zoneEl.style.display = 'inline-block';
      zoneEl.textContent = `${az.emoji || ''} ${(az.label || az.key).toLowerCase()}`;
      zoneEl.title = (az.advice || az.key) + ' — клик для 4 зон';
      zoneEl.dataset.stateKey = az.key;
      zoneEl.className = 'neuro-zone-badge clickable-chip zone-' + az.key;
    } else {
      // HRV не запущен или нет зоны — прячем badge
      zoneEl.style.display = 'none';
    }
  }

  // Camera mode badge + button
  const camBadge = document.getElementById('neuro-camera');
  const camBtn = document.getElementById('neuro-camera-btn');
  const camOn = !!metrics.llm_disabled;
  if (camBadge) camBadge.style.display = camOn ? 'inline-block' : 'none';
  if (camBtn) camBtn.classList.toggle('active', camOn);
  _lastCameraState = camOn;

  // Refresh outcome dashboard if open
  if (_outcomeOpen) _refreshOutcome();
}

// ── Outcome dashboard ───────────────────────────────────────────────
//
// Заменил Sparkline + Sync-график (оба читали state_graph, который
// 90% — heartbeat без chem snapshot, графики были пустые). Outcome
// читает data/prime_directive.jsonl — снапшоты sync_error EMA fast/slow
// раз в час + balance/capacity_zone/frequency_regime/mode (Wave 3 fields).
// Главный валидатор прайм-директивы: trend_verdict через 2 мес use.

let _outcomeOpen = false;
let _outcomeTab = 'sync';   // 'sync' | 'chem' | 'pe'
let _outcomeData = null;     // last fetched payload — для tab switch без повторного fetch

async function assistToggleOutcome() {
  const panel = document.getElementById('outcome-dashboard');
  const btn = document.getElementById('neuro-outcome-btn');
  if (!panel) return;
  _outcomeOpen = panel.style.display === 'none';
  panel.style.display = _outcomeOpen ? 'block' : 'none';
  if (btn) btn.classList.toggle('active', _outcomeOpen);
  if (_outcomeOpen) await _refreshOutcome();
}

function assistOutcomeTab(tab) {
  _outcomeTab = tab;
  document.querySelectorAll('.outcome-tab').forEach(b => {
    b.classList.toggle('active', b.dataset.tab === tab);
  });
  document.querySelectorAll('.outcome-tab-panel').forEach(p => {
    p.style.display = (p.dataset.tabPanel === tab) ? 'block' : 'none';
  });
  // Render — если данные уже загружены, переиспользуем
  if (_outcomeData) _renderOutcomeTab(_outcomeData);
}

const _ZONE_COLORS  = { green: '#10b981', yellow: '#f59e0b', red: '#ef4444' };
const _REGIME_COLORS = { short_wave: '#ef4444', flat: '#a1a1aa', long_wave: '#10b981' };
const _MODE_COLORS  = { R: '#71717a', C: '#fb923c' };
const _VERDICT_LABELS = {
  improving:         { text: 'тренд: улучшение ↘', color: '#10b981' },
  stable:            { text: 'тренд: стабильно',   color: '#a1a1aa' },
  worsening:         { text: 'тренд: ухудшение ↗', color: '#ef4444' },
  insufficient_data: { text: 'мало данных',         color: '#52525b' },
};

function _renderDistBar(elId, counts, colors) {
  const el = document.getElementById(elId);
  if (!el) return;
  const total = Object.values(counts || {}).reduce((s, n) => s + n, 0);
  if (!total) {
    el.innerHTML = '<span class="outcome-dist-empty">нет данных</span>';
    return;
  }
  const segs = Object.entries(counts).map(([k, n]) => {
    const pct = (n / total) * 100;
    const color = colors[k] || '#52525b';
    return `<span class="outcome-dist-seg" style="width:${pct.toFixed(1)}%;background:${color}" title="${_esc(k)} · ${n} (${pct.toFixed(0)}%)">${_esc(k)} ${pct.toFixed(0)}%</span>`;
  }).join('');
  el.innerHTML = segs;
}

async function _refreshOutcome() {
  try {
    const r = await fetch('/assist/prime-directive?window_days=30&daily=1');
    const d = await r.json();
    _outcomeData = d;

    // Header — обновляется один раз, viewable во всех табах
    const meta = document.getElementById('outcome-meta');
    if (meta) {
      const span = (d.days_span || 0).toFixed(1);
      meta.textContent = `· ${d.count || 0} snapshots · ${span}d`;
    }
    const v = document.getElementById('outcome-verdict');
    if (v) {
      const info = _VERDICT_LABELS[d.trend_verdict] || _VERDICT_LABELS.insufficient_data;
      v.textContent = info.text;
      v.style.color = info.color;
    }

    _renderOutcomeTab(d);
  } catch(e) {
    console.warn('outcome refresh failed', e);
  }
}

// Per-tab renderer. Вызывается при первой загрузке и при tab switch
// (без повторного fetch — данные уже в _outcomeData).
function _renderOutcomeTab(d) {
  if (_outcomeTab === 'sync')   return _renderOutcomeSync(d);
  if (_outcomeTab === 'chem')   return _renderOutcomeChem(d);
  if (_outcomeTab === 'spread') return _renderOutcomeSpread(d);
  if (_outcomeTab === 'pe')     return _renderOutcomePE(d);
  if (_outcomeTab === 'calib')  return _renderOutcomeCalib(d);
}

function _renderOutcomeSync(d) {
  // sync_error EMA: daily fast (yellow) и slow (purple)
  const svg = document.getElementById('outcome-sync-svg');
  if (svg) {
    const days = d.daily || [];
    if (!days.length) {
      svg.innerHTML = '<text x="180" y="48" text-anchor="middle" fill="#52525b" font-size="10">нет snapshot\'ов в окне</text>';
    } else {
      const W = 360, H = 90, pad = 6;
      const n = days.length;
      const stepX = n > 1 ? (W - 2*pad) / (n - 1) : 0;
      const maxY = Math.max(0.3, ...days.map(b => Math.max(b.mean_fast || 0, b.mean_slow || 0))) * 1.2;
      const yOf = (val) => pad + (1 - Math.max(0, Math.min(maxY, val || 0)) / maxY) * (H - 2*pad - 12);
      const pts = (key) => days.map((b, i) => `${(pad + i*stepX).toFixed(1)},${yOf(b[key]).toFixed(1)}`).join(' ');
      const threshY = yOf(0.3);
      svg.innerHTML = `
        <line x1="${pad}" x2="${W-pad}" y1="${threshY}" y2="${threshY}"
              stroke="#6366f1" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.5"/>
        <text x="${W-pad-2}" y="${threshY-2}" text-anchor="end" fill="#6366f1"
              font-size="8" opacity="0.7">0.3</text>
        <polyline fill="none" stroke="#a78bfa" stroke-width="1.6" points="${pts('mean_slow')}" opacity="0.95"/>
        <polyline fill="none" stroke="#eab308" stroke-width="1.0" points="${pts('mean_fast')}" opacity="0.7"/>
        <text x="${pad+2}" y="${H-3}" fill="#52525b" font-size="8">${_esc(days[0].date)} ——→ ${_esc(days[n-1].date)}</text>
        <text x="${W-pad-2}" y="${pad+8}" text-anchor="end" fill="#a78bfa" font-size="8">slow EMA</text>
        <text x="${W-pad-2}" y="${pad+18}" text-anchor="end" fill="#eab308" font-size="8" opacity="0.8">fast EMA</text>
      `;
    }
  }
  _renderDistBar('outcome-capacity-bar', d.capacity_zone_counts || {},    _ZONE_COLORS);
  _renderDistBar('outcome-regime-bar',   d.frequency_regime_counts || {}, _REGIME_COLORS);
  _renderDistBar('outcome-mode-bar',     d.mode_user_counts || {},        _MODE_COLORS);
  const stats = document.getElementById('outcome-stats');
  if (stats) {
    const fmt = (v, prec = 3) => (v == null ? '—' : Number(v).toFixed(prec));
    stats.innerHTML = `
      <span><b>sync_error</b> mean ${fmt(d.mean_sync_error)} · slow EMA ${fmt(d.mean_ema_slow, 4)}</span>
      <span class="outcome-stats-sep">·</span>
      <span><b>balance</b> user ${fmt(d.mean_balance_user, 2)} · sys ${fmt(d.mean_balance_system, 2)}</span>
    `;
  }
}

const _CHEM_LINES = [
  { key: 'da_user',   label: 'DA · user',   color: '#10b981', dash: false },
  { key: 's_user',    label: '5HT · user',  color: '#a78bfa', dash: false },
  { key: 'ne_user',   label: 'NE · user',   color: '#f59e0b', dash: false },
  { key: 'ach_user',  label: 'ACh · user',  color: '#06b6d4', dash: false },
  { key: 'gaba_user', label: 'GABA · user', color: '#ec4899', dash: false },
  { key: 'da_sys',    label: 'DA · sys',    color: '#10b981', dash: true },
  { key: 's_sys',     label: '5HT · sys',   color: '#a78bfa', dash: true },
  { key: 'ne_sys',    label: 'NE · sys',    color: '#f59e0b', dash: true },
  { key: 'ach_sys',   label: 'ACh · sys',   color: '#06b6d4', dash: true },
  { key: 'gaba_sys',  label: 'GABA · sys',  color: '#ec4899', dash: true },
];

function _renderOutcomeChem(d) {
  const svg = document.getElementById('outcome-chem-svg');
  const legend = document.getElementById('outcome-chem-legend');
  if (!svg) return;
  const days = d.daily_chem || [];
  if (!days.length) {
    svg.innerHTML = '<text x="180" y="68" text-anchor="middle" fill="#52525b" font-size="10">нет snapshot\'ов с chem полями</text>';
    if (legend) legend.innerHTML = '';
    return;
  }
  const W = 360, H = 130, pad = 6;
  const n = days.length;
  const stepX = n > 1 ? (W - 2*pad) / (n - 1) : 0;
  // Все 5 chem axes в [0, 1] → фикс. шкала
  const yOf = (val) => pad + (1 - Math.max(0, Math.min(1, val || 0))) * (H - 2*pad - 12);
  let body = '';
  // Сетка: 0 / 0.5 / 1.0 horizontal lines
  for (const v of [0, 0.5, 1]) {
    const y = yOf(v);
    body += `<line x1="${pad}" x2="${W-pad}" y1="${y}" y2="${y}" stroke="#27272a" stroke-width="0.4"/>`;
    body += `<text x="${pad-1}" y="${y+3}" text-anchor="end" fill="#3f3f46" font-size="7">${v}</text>`;
  }
  for (const ln of _CHEM_LINES) {
    const pts = days
      .map((b, i) => {
        const v = b['mean_' + ln.key];
        if (v == null) return null;
        return `${(pad + i*stepX).toFixed(1)},${yOf(v).toFixed(1)}`;
      })
      .filter(Boolean)
      .join(' ');
    if (!pts) continue;
    const dashAttr = ln.dash ? ' stroke-dasharray="2,2"' : '';
    body += `<polyline fill="none" stroke="${ln.color}" stroke-width="1.1" points="${pts}"${dashAttr} opacity="0.85"/>`;
  }
  body += `<text x="${pad+2}" y="${H-3}" fill="#52525b" font-size="8">${_esc(days[0].date)} ——→ ${_esc(days[n-1].date)} · solid=user, dashed=system</text>`;
  svg.innerHTML = body;
  if (legend) {
    legend.innerHTML = _CHEM_LINES.slice(0, 5).map(ln =>
      `<span class="outcome-legend-item" style="color:${ln.color}">— ${_esc(ln.label.split(' · ')[0])}</span>`
    ).join('');
  }
}

// Spread tab: 5 chem axes, diff user − system. Цвета те же что в Chem.
const _SPREAD_AXES = [
  { user: 'da_user',   sys: 'da_sys',   label: 'DA',   color: '#10b981' },
  { user: 's_user',    sys: 's_sys',    label: '5HT',  color: '#a78bfa' },
  { user: 'ne_user',   sys: 'ne_sys',   label: 'NE',   color: '#f59e0b' },
  { user: 'ach_user',  sys: 'ach_sys',  label: 'ACh',  color: '#06b6d4' },
  { user: 'gaba_user', sys: 'gaba_sys', label: 'GABA', color: '#ec4899' },
];

function _renderOutcomeSpread(d) {
  const svg = document.getElementById('outcome-spread-svg');
  const legend = document.getElementById('outcome-spread-legend');
  if (!svg) return;
  const days = d.daily_chem || [];
  if (!days.length) {
    svg.innerHTML = '<text x="180" y="68" text-anchor="middle" fill="#52525b" font-size="10">нет snapshot\'ов с chem полями</text>';
    if (legend) legend.innerHTML = '';
    return;
  }
  const W = 360, H = 130, pad = 6;
  const n = days.length;
  const stepX = n > 1 ? (W - 2*pad) / (n - 1) : 0;
  // Шкала фиксирована [-0.5, +0.5] — chem axes в [0,1], так что max diff ±1.0,
  // но 95% случаев укладываются в ±0.5. Если ось вылетает — данные говорят.
  const Y_RANGE = 0.5;
  const yOf = (val) => {
    const v = Math.max(-Y_RANGE, Math.min(Y_RANGE, val || 0));
    // 0 центрируется в середине chart area (между pad и H-pad-12)
    const innerH = H - 2*pad - 12;
    return pad + innerH/2 - (v / Y_RANGE) * (innerH/2);
  };
  let body = '';
  // Сетка: zero-line жирная, ±0.25 / ±0.5 тонкие
  for (const v of [-0.5, -0.25, 0, 0.25, 0.5]) {
    const y = yOf(v);
    const isZero = Math.abs(v) < 1e-6;
    body += `<line x1="${pad}" x2="${W-pad}" y1="${y}" y2="${y}" stroke="${isZero ? '#52525b' : '#27272a'}" stroke-width="${isZero ? 0.8 : 0.4}"/>`;
    body += `<text x="${pad-1}" y="${y+3}" text-anchor="end" fill="#3f3f46" font-size="7">${v >= 0 ? '+' : ''}${v.toFixed(2)}</text>`;
  }
  // Считаем diff per-axis per-day и рисуем линию
  for (const ax of _SPREAD_AXES) {
    const pts = days.map((b, i) => {
      const u = b['mean_' + ax.user];
      const s = b['mean_' + ax.sys];
      if (u == null || s == null) return null;
      return `${(pad + i*stepX).toFixed(1)},${yOf(u - s).toFixed(1)}`;
    }).filter(Boolean).join(' ');
    if (!pts) continue;
    body += `<polyline fill="none" stroke="${ax.color}" stroke-width="1.2" points="${pts}" opacity="0.9"/>`;
  }
  body += `<text x="${pad+2}" y="${H-3}" fill="#52525b" font-size="8">${_esc(days[0].date)} ——→ ${_esc(days[n-1].date)} · 0 = резонанс, +/− = расхождение</text>`;
  svg.innerHTML = body;
  if (legend) {
    legend.innerHTML = _SPREAD_AXES.map(ax =>
      `<span class="outcome-legend-item" style="color:${ax.color}">— ${_esc(ax.label)}</span>`
    ).join('');
  }
}

// Calibration tab: CI band вокруг sync_error_ema_slow daily.
// CI сужается с накоплением data → система калибруется (прайм-директива).

function _renderOutcomeCalib(d) {
  const svg = document.getElementById('outcome-calib-svg');
  const stats = document.getElementById('outcome-calib-stats');
  if (!svg) return;
  const days = d.daily || [];
  if (!days.length) {
    svg.innerHTML = '<text x="180" y="58" text-anchor="middle" fill="#52525b" font-size="10">нет snapshot\'ов в окне</text>';
    if (stats) stats.innerHTML = '';
    return;
  }
  const W = 360, H = 110, pad = 6;
  const n = days.length;
  const stepX = n > 1 ? (W - 2*pad) / (n - 1) : 0;
  // shape ymax: max upper-bound of CI или mean*1.2
  let ymax = 0.3;
  for (const b of days) {
    const v = (b.mean_slow_ci ? b.mean_slow_ci[1] : b.mean_slow) || 0;
    if (v > ymax) ymax = v;
  }
  ymax *= 1.2;
  const yOf = (v) => pad + (1 - Math.max(0, Math.min(ymax, v || 0)) / ymax) * (H - 2*pad - 12);

  // CI band: polygon из upper-bounds (forward) + lower-bounds (reverse)
  const upper = [], lower = [], meanLine = [];
  let nDaysWithCi = 0;
  for (let i = 0; i < n; i++) {
    const b = days[i];
    const x = pad + i * stepX;
    if (b.mean_slow != null) meanLine.push(`${x.toFixed(1)},${yOf(b.mean_slow).toFixed(1)}`);
    if (b.mean_slow_ci) {
      upper.push(`${x.toFixed(1)},${yOf(b.mean_slow_ci[1]).toFixed(1)}`);
      lower.push(`${x.toFixed(1)},${yOf(b.mean_slow_ci[0]).toFixed(1)}`);
      nDaysWithCi++;
    }
  }
  let body = '';
  // 0.3 sync-high threshold
  const threshY = yOf(0.3);
  body += `<line x1="${pad}" x2="${W-pad}" y1="${threshY}" y2="${threshY}"
                 stroke="#6366f1" stroke-width="0.6" stroke-dasharray="3,3" opacity="0.5"/>`;
  body += `<text x="${W-pad-2}" y="${threshY-2}" text-anchor="end" fill="#6366f1"
                 font-size="8" opacity="0.7">0.3 sync</text>`;
  // CI band (purple translucent)
  if (upper.length >= 2) {
    const polyPts = upper.concat(lower.reverse()).join(' ');
    body += `<polygon points="${polyPts}" fill="#a78bfa" fill-opacity="0.18" stroke="none"/>`;
  }
  // Mean line (purple solid)
  if (meanLine.length >= 1) {
    body += `<polyline fill="none" stroke="#a78bfa" stroke-width="1.6"
                       points="${meanLine.join(' ')}" opacity="0.95"/>`;
  }
  body += `<text x="${pad+2}" y="${H-3}" fill="#52525b" font-size="8">${_esc(days[0].date)} ——→ ${_esc(days[n-1].date)} · band = 95% CI</text>`;
  body += `<text x="${W-pad-2}" y="${pad+8}" text-anchor="end" fill="#a78bfa" font-size="8">slow EMA</text>`;
  svg.innerHTML = body;

  // Stats: avg CI width, days with CI, calibration verdict
  if (stats) {
    let widthSum = 0, widthCount = 0;
    for (const b of days) {
      if (b.mean_slow_ci) {
        widthSum += (b.mean_slow_ci[1] - b.mean_slow_ci[0]);
        widthCount++;
      }
    }
    const avgWidth = widthCount ? widthSum / widthCount : null;
    const fmt = (v, p=4) => v == null ? '—' : Number(v).toFixed(p);
    let verdict = '';
    if (nDaysWithCi < 2) {
      verdict = '<span style="color:#52525b">недостаточно данных для calibration verdict</span>';
    } else if (avgWidth != null && avgWidth < 0.05) {
      verdict = '<span style="color:#10b981">CI узкий — калибровка установилась</span>';
    } else if (avgWidth != null && avgWidth < 0.15) {
      verdict = '<span style="color:#a1a1aa">CI средний — калибруется</span>';
    } else {
      verdict = '<span style="color:#fb923c">CI широкий — нужно больше snapshot\'ов</span>';
    }
    stats.innerHTML = `
      <span><b>days with CI</b> ${nDaysWithCi}/${n}</span>
      <span class="outcome-stats-sep">·</span>
      <span><b>avg width</b> ${fmt(avgWidth)}</span>
      <span class="outcome-stats-sep">·</span>
      ${verdict}
    `;
  }
}


const _PE_CHANNELS = [
  { key: 'user_imbalance', label: 'user', color: '#10b981',
    title: '‖user PE_vec‖/√3 — наблюдаемое поведение vs ожидание' },
  { key: 'self_imbalance', label: 'self', color: '#a78bfa',
    title: 'Baddle PE на самой себе (self-prediction error)' },
  { key: 'agency_gap',     label: 'agency', color: '#f59e0b',
    title: '1 − agency: разрыв между сделанным и запланированным' },
  { key: 'hrv_surprise',   label: 'hrv',  color: '#06b6d4',
    title: 'Physical PE: реальный HRV vs Polar baseline' },
];

function _renderOutcomePE(d) {
  // Stacked bar: mean_pe_user/_self/_agency/_hrv
  const bar = document.getElementById('outcome-pe-bar');
  if (bar) {
    const vals = _PE_CHANNELS.map(c => Math.max(0, Number(d['mean_pe_' + c.label] || 0)));
    const total = vals.reduce((s, v) => s + v, 0);
    if (total < 1e-6) {
      bar.innerHTML = '<span class="outcome-dist-empty">все каналы ≈0 (Polar не подключен / нет surprise) — подождать данных</span>';
    } else {
      bar.innerHTML = _PE_CHANNELS.map((c, i) => {
        const pct = (vals[i] / total) * 100;
        return `<span class="outcome-pe-seg" style="width:${pct.toFixed(1)}%;background:${c.color}" title="${c.label} · ${vals[i].toFixed(3)} (${pct.toFixed(0)}%) — ${c.title}">${c.label} ${pct.toFixed(0)}%</span>`;
      }).join('');
    }
  }
  // Daily breakdown — линии 4 каналов по дням
  const svg = document.getElementById('outcome-pe-svg');
  if (svg) {
    const days = d.daily_pe || [];
    if (!days.length) {
      svg.innerHTML = '<text x="180" y="48" text-anchor="middle" fill="#52525b" font-size="10">нет PE snapshot\'ов в окне</text>';
    } else {
      const W = 360, H = 90, pad = 6;
      const n = days.length;
      const stepX = n > 1 ? (W - 2*pad) / (n - 1) : 0;
      const allVals = days.flatMap(b => _PE_CHANNELS.map(c => b['mean_' + c.key] || 0));
      const maxY = Math.max(0.1, ...allVals) * 1.2;
      const yOf = (val) => pad + (1 - Math.max(0, Math.min(maxY, val || 0)) / maxY) * (H - 2*pad - 12);
      let body = '';
      for (const c of _PE_CHANNELS) {
        const pts = days.map((b, i) => {
          const v = b['mean_' + c.key];
          if (v == null) return null;
          return `${(pad + i*stepX).toFixed(1)},${yOf(v).toFixed(1)}`;
        }).filter(Boolean).join(' ');
        if (!pts) continue;
        body += `<polyline fill="none" stroke="${c.color}" stroke-width="1.2" points="${pts}" opacity="0.9"/>`;
      }
      body += `<text x="${pad+2}" y="${H-3}" fill="#52525b" font-size="8">${_esc(days[0].date)} ——→ ${_esc(days[n-1].date)}</text>`;
      svg.innerHTML = body;
    }
  }
  const legend = document.getElementById('outcome-pe-legend');
  if (legend) {
    legend.innerHTML = _PE_CHANNELS.map(c =>
      `<span class="outcome-legend-item" style="color:${c.color}" title="${c.title}">— ${_esc(c.label)}</span>`
    ).join('');
  }
}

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

function _updateNeurochemAction(action, reason) {
  const el = document.getElementById('neuro-action');
  if (!el) return;
  if (!action || action === 'idle' || action === 'none') {
    el.style.display = 'none';
    return;
  }
  el.style.display = 'inline-block';
  el.textContent = _ACTION_LABELS[action] || action;
  el.title = reason || ('action: ' + action);
}

// Timeline toggle + render (FE-2)
let _timelineOpen = false;

async function assistToggleTimeline() {
  const panel = document.getElementById('neuro-timeline');
  const btn = document.getElementById('neuro-timeline-btn');
  if (!panel) return;
  _timelineOpen = panel.style.display === 'none';
  panel.style.display = _timelineOpen ? 'block' : 'none';
  if (btn) btn.classList.toggle('active', _timelineOpen);
  if (_timelineOpen) await _refreshTimeline();
}

async function _refreshTimeline() {
  try {
    const r = await fetch('/graph/self?limit=20&tail=true');
    const d = await r.json();
    const list = document.getElementById('neuro-timeline-list');
    const count = document.getElementById('neuro-timeline-count');
    if (count) count.textContent = d.total || 0;
    if (!list) return;
    if (!d.entries || !d.entries.length) {
      list.innerHTML = '<div style="color:#52525b;font-size:11px">No actions yet — start the chat or Run.</div>';
      return;
    }
    list.innerHTML = d.entries.reverse().map(e => {
      const t = (e.timestamp || '').substring(11, 19);
      const originRaw = e.state_origin || '1_rest';
      const originLabel = originRaw === '1_held' ? '● работа' : '◌ покой';
      const actionLabel = _ACTION_LABELS[e.action] || (e.action || '?');
      const reason = (e.reason || '').substring(0, 60);
      // Дополнительные классы для цветового мазка (state_origin + action)
      const originCls = originRaw === '1_held' ? 'origin-held' : 'origin-rest';
      const actionCls = e.action === 'ask' ? 'action-ask'
                      : e.action === 'stable' ? 'action-stable' : '';
      return `<div class="neuro-timeline-item ${originCls} ${actionCls}" title="${_esc(e.action)} · ${_esc(originRaw)}">
        <span class="neuro-timeline-time">${t}</span>
        <span class="neuro-timeline-action">${_esc(actionLabel)}</span>
        <span class="neuro-timeline-origin ${originRaw === '1_held' ? 'held' : ''}">${originLabel}</span>
        <span class="neuro-timeline-reason">${_esc(reason)}</span>
      </div>`;
    }).join('');
  } catch(e) { /* silent */ }
}

async function assistToggleCamera() {
  const next = !_lastCameraState;
  try {
    await fetch('/assist/camera', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ enabled: next })
    });
    _lastCameraState = next;
    // Immediate refresh
    fetch('/assist/state').then(r => r.json()).then(_updateNeurochemPanel).catch(()=>{});
  } catch(e) {
    console.warn('[camera] toggle failed:', e);
  }
}

// ── Status refresh ─────────────────────────────────────────────────────

async function assistRefreshStatus() {
  try {
    const r = await fetch('/assist/status');
    const d = await r.json();
    if (d.capacity) _assistCapacity = d.capacity;
    if (d.hrv !== undefined) _assistHRV = d.hrv;
    assistUpdateHeader();
  } catch(e) {}
}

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

// ── Proactive alerts polling ───────────────────────────────────────────

let _assistLastAlertTypes = new Set();

async function assistPollAlerts() {
  if (!_assistAlertsPolling) return;
  try {
    const r = await fetch('/assist/alerts');
    const d = await r.json();
    if (d.alerts && d.alerts.length) {
      const lang = (document.getElementById('lang-select') || {}).value || 'ru';
      d.alerts.forEach(a => {
        // Scout/DMN bridges — render as chat message with card
        // Morning briefing — render as primary assistant message
        if (a.type === 'morning_briefing') {
          const key = 'morning_briefing:' + (a.hour || 0) + ':' + new Date().toDateString();
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          // Always unified card. Backend builds fallback section если builders
          // skip; здесь дополнительно — defensive fallback на a.text если
          // sections неожиданно empty.
          let sections = Array.isArray(a.sections) ? a.sections : [];
          if (!sections.length) {
            const text = lang === 'ru' ? (a.text || 'Доброе утро.') : (a.text_en || a.text || 'Good morning.');
            sections = [{
              emoji: '☀️',
              title: lang === 'ru' ? 'Доброе утро' : 'Good morning',
              subtitle: text,
              kind: 'neutral',
            }];
          }
          renderMorningBriefingCard(sections, a.hour);
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }
        // Observation suggestion: система заметила паттерн → предлагает
        // создать recurring/constraint. Используем тот же card type
        // intent_confirm что у router'а — юзер жмёт Да/Изменить/Нет.
        // Card.title («Создать привычку?») + draft.text сами по себе
        // самодостаточны; «💡 Я заметил паттерн» intro был лишним вторым
        // заголовком (drop'нут).
        if (a.type === 'observation_suggestion' && a.card) {
          const draftText = ((a.card.draft || {}).text || '').slice(0, 40);
          const key = 'suggestion:' + draftText;
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const container = document.getElementById('assist-messages');
          if (container && typeof assistRenderCard === 'function') {
            container.appendChild(assistRenderCard(a.card));
            _chatStorePush({ kind: 'card', card: a.card });
            container.scrollTop = container.scrollHeight;
          }
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }
        // W16.2 Analogy probe: sync deficit detector → probe в чате.
        // Card содержит question_key + deficit_kind + target_state_key.
        // Юзер пишет ответ в textarea → POST /analogy/answer → blend chem.
        if (a.type === 'analogy_probe' && a.card) {
          const key = 'analogy:' + (a.card.deficit_kind || '') + ':' + (a.card.question_key || '');
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const container = document.getElementById('assist-messages');
          if (container && typeof assistRenderCard === 'function') {
            container.appendChild(assistRenderCard(a.card));
            _chatStorePush({ kind: 'card', card: a.card });
            container.scrollTop = container.scrollHeight;
          }
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }
        // Active sync-seeking: Baddle пишет первым когда долго молчит +
        // рассинхрон высокий. LLM генерит разный текст каждый раз.
        // Рендерим как карточку с мягким intro (не push-alert).
        if (a.type === 'sync_seeking' && a.text) {
          const key = 'sync_seeking:' + (a.text || '').substring(0, 40);
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const tone = a.tone || 'simple';
          // Иконка зависит от tone
          const icons = {
            caring: '🌿', ambient: '💭', curious: '👀',
            reference: '🔗', simple: '🤲',
          };
          const icon = icons[tone] || '🤲';
          const idleH = Number(a.idle_hours || 0);
          const idleStr = idleH < 1 ? '' :
            (idleH < 24 ? `${Math.round(idleH)}ч` : `${Math.round(idleH/24)}д`);
          const hint = idleStr
            ? (lang === 'ru' ? `Baddle не слышит тебя ${idleStr}` : `Baddle hasn't heard from you in ${idleStr}`)
            : (lang === 'ru' ? 'Baddle ищет контакт' : 'Baddle reaches out');
          // Простая card с soft-tone
          const card = {
            type: 'sync_seeking_msg',
            icon: icon,
            text: a.text,
            hint: hint,
            tone: tone,
          };
          const container = document.getElementById('assist-messages');
          if (container && typeof assistRenderCard === 'function') {
            container.appendChild(assistRenderCard(card));
            _chatStorePush({ kind: 'card', card: card });
            container.scrollTop = container.scrollHeight;
          } else {
            // Fallback — обычное сообщение с mode_name
            assistAddMsg('assistant', `${icon} ${a.text}`,
                         { mode_name: lang === 'ru' ? 'Baddle ищет' : 'Baddle reaches out' });
          }
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }
        if ((a.type === 'scout_bridge' || a.type === 'dmn_bridge') && a.bridge) {
          const b = a.bridge;
          // Валидность bridge.text проверяется на Python-стороне в
          // _check_dmn_continuous — битые bridge'ы сюда не доходят.
          const key = a.type + ':' + (b.text || '').substring(0, 30);
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);

          // Source-info («Scout пока ты не смотрел» / «DMN-инсайт») теперь
          // в title карточки, не отдельным intro div'ом — single visual layer.
          const container = document.getElementById('assist-messages');
          const cardData = {
            type: 'bridge', bridge_type: a.type, bridge: b, lang: lang,
          };
          const el = assistRenderCard(cardData);
          container.appendChild(el);
          _chatStorePush({ kind: 'card', card: cardData });
          container.scrollTop = container.scrollHeight;
          return;
        }

        // Plan reminder: за N минут до события — карточка с «Начать сейчас»
        // (TD #10: unified через assistRenderCard type='plan_reminder')
        if (a.type === 'plan_reminder' && a.plan_id) {
          const key = 'plan_reminder:' + a.plan_id + ':' + (a.for_date || '');
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const container = document.getElementById('assist-messages');
          if (!container) return;
          const empty = container.querySelector('.assist-empty');
          if (empty) empty.remove();
          container.appendChild(assistRenderCard(a));
          _chatStorePush({ kind: 'card', card: a });
          container.scrollTop = container.scrollHeight;
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }

        // Evening retrospective: «Ретро дня» → open check-in + показ unfinished
        // (TD #10: unified через assistRenderCard type='evening_retro')
        if (a.type === 'evening_retro') {
          const key = 'evening_retro:' + new Date().toDateString();
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const container = document.getElementById('assist-messages');
          if (!container) return;
          const empty = container.querySelector('.assist-empty');
          if (empty) empty.remove();
          container.appendChild(assistRenderCard(a));
          _chatStorePush({ kind: 'card', card: a });
          container.scrollTop = container.scrollHeight;
          return;
        }

        // DMN autonomous deep-research: система исследовала open-goal сама
        // (TD #10: unified через assistRenderCard type='dmn_research_intro' —
        // wraps inner deep_research card)
        if (a.type === 'dmn_deep_research') {
          const key = 'dmn_deep:' + (a.goal_id || '') + ':' + new Date().toDateString();
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const container = document.getElementById('assist-messages');
          if (!container) return;
          const empty = container.querySelector('.assist-empty');
          if (empty) empty.remove();
          const cardData = {
            type: 'dmn_research_intro',
            goal_text: a.goal_text,
            nodes_created: a.nodes_created,
            trace_len: a.trace_len,
            synthesis: a.synthesis || '',
            inner_card: a.card || null,
          };
          container.appendChild(assistRenderCard(cardData));
          _chatStorePush({ kind: 'card', card: cardData });
          container.scrollTop = container.scrollHeight;
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }

        // Overloaded-state heavy-decision guard (TD #28: was low_energy_heavy):
        // карточка с кнопкой «Перенести» если signal carries goal_id.
        // (TD #10: unified через assistRenderCard type='overloaded_state')
        if (a.type === 'overloaded_state' && a.goal_id) {
          const key = 'overloaded_state:' + a.goal_id;
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const text = lang === 'ru' ? a.text : (a.text_en || a.text);
          assistAddMsg('assistant', text, { mode_name: lang === 'ru' ? 'Защита' : 'Guard' });
          const container = document.getElementById('assist-messages');
          const cardData = {
            type: 'overloaded_state',
            goal_id: a.goal_id,
            goal_text: a.goal_text,
            pressure: a.pressure,
            lang: lang,
          };
          container.appendChild(assistRenderCard(cardData));
          _chatStorePush({ kind: 'card', card: cardData });
          container.scrollTop = container.scrollHeight;
          return;
        }

        const key = a.type;
        if (_assistLastAlertTypes.has(key)) return;
        _assistLastAlertTypes.add(key);
        const text = lang === 'ru' ? a.text : (a.text_en || a.text);
        assistAddWarning(text);
        if (typeof _incrChatUnread === 'function') _incrChatUnread();
      });
    } else {
      // Reset seen alerts when none active — allows re-alerting later
      // But keep bridge keys forever so they don't repeat
      const bridgeKeys = [..._assistLastAlertTypes].filter(k => k.startsWith('scout_bridge:') || k.startsWith('dmn_bridge:'));
      _assistLastAlertTypes.clear();
      bridgeKeys.forEach(k => _assistLastAlertTypes.add(k));
    }
    if (d.capacity) _assistCapacity = d.capacity;
    if (d.hrv !== undefined) _assistHRV = d.hrv;
    assistUpdateHeader();
  } catch(e) {}

  setTimeout(assistPollAlerts, 30000);  // every 30s
}

function assistStartAlertPolling() {
  if (_assistAlertsPolling) return;
  _assistAlertsPolling = true;
  assistPollAlerts();
}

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

// ── HRV control ────────────────────────────────────────────────────────

function _hrvToast(text, level) {
  // Эфемерный тост в углу (НЕ в чат-историю) — статус старта/остановки
  // HRV не должен жить в chat history, это просто временный индикатор.
  let host = document.getElementById('hrv-toast');
  if (!host) {
    host = document.createElement('div');
    host.id = 'hrv-toast';
    host.style.cssText = 'position:fixed;bottom:16px;left:50%;transform:translateX(-50%);'
      + 'background:#1f1f23;color:#e4e4e7;padding:8px 14px;border-radius:8px;'
      + 'border:1px solid #3f3f46;font-size:12px;z-index:9999;opacity:0;'
      + 'transition:opacity .25s;pointer-events:none';
    document.body.appendChild(host);
  }
  host.textContent = text;
  host.style.borderColor = level === 'ok' ? '#166534' : level === 'err' ? '#7f1d1d' : '#3f3f46';
  host.style.opacity = '1';
  clearTimeout(host._t);
  host._t = setTimeout(() => { host.style.opacity = '0'; }, 2200);
}

async function assistHRVToggle(mode) {
  // Toggle — источник истины /hrv/status (не локальный `_assistHRV` который
  // синхронизируется с задержкой через polling). Второй клик сразу после
  // первого иначе стартовал бы симулятор повторно вместо стопа.
  mode = mode || 'simulator';
  let running = false;
  try {
    const st = await (await fetch('/hrv/status')).json();
    running = !!st.running;
  } catch(e) { /* silent — assume stopped */ }

  const btn = document.getElementById('assist-hrv-mini-btn');
  if (running) {
    try {
      await fetch('/hrv/stop', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    } catch(e) {}
    _assistHRV = null;
    _assistHRVHistory = [];
    // Мгновенно переключаем текст кнопки — не ждём следующего poll'а
    if (btn) { btn.textContent = '▶'; btn.classList.remove('running'); }
    assistUpdateHeader();
    _hrvToast('HRV off', 'info');
    return;
  }
  try {
    const r = await fetch('/hrv/start', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ mode: mode })
    });
    const d = await r.json();
    if (d.ok) {
      _hrvToast('HRV on (' + mode + ')', 'ok');
      if (btn) { btn.textContent = '⏹'; btn.classList.add('running'); }
      setTimeout(assistHRVPoll, 500);
    } else {
      _hrvToast('HRV start failed', 'err');
    }
  } catch(e) {
    _hrvToast('HRV start error', 'err');
  }
}

// Обратная совместимость: старый код (HRV simulator panel «Restart») зовёт assistHRVStart
async function assistHRVStart(mode) {
  mode = mode || 'simulator';
  try {
    const r = await fetch('/hrv/start', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ mode: mode }),
    });
    const d = await r.json();
    if (d.ok) {
      _hrvToast('HRV on (' + mode + ')', 'ok');
      setTimeout(assistHRVPoll, 3000);
    }
  } catch(e) {}
}

async function assistHRVPoll() {
  try {
    const r = await fetch('/hrv/metrics');
    const d = await r.json();
    if (d.baddle_state) {
      _assistHRV = d.baddle_state;
      assistUpdateHeader();
    }
  } catch(e) {}
  // Re-poll if HRV is running
  const sr = await fetch('/hrv/status').then(r => r.json()).catch(() => ({}));
  if (sr && sr.running) {
    setTimeout(assistHRVPoll, 5000);
  }
}

async function assistHRVSimSliders() {
  const hrEl = document.getElementById('sim-hr');
  const cohEl = document.getElementById('sim-coherence');
  const actEl = document.getElementById('sim-activity');
  if (!hrEl || !cohEl) return;
  const body = {
    hr: parseFloat(hrEl.value),
    coherence: parseFloat(cohEl.value),
  };
  if (actEl) body.activity = parseFloat(actEl.value);
  try {
    await fetch('/hrv/simulate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
  } catch(e) {}
}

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

// ── Manual mode selector (как в graph tab, но inline над input) ─────
let _forcedMode = 'auto';
let _modesCache = null;

async function _loadModes() {
  if (_modesCache) return _modesCache;
  try {
    const r = await fetch('/modes');
    _modesCache = await r.json();
  } catch (e) { _modesCache = []; }
  return _modesCache;
}

function _setForcedMode(mode, silent) {
  _forcedMode = mode || 'auto';
  const btn = document.getElementById('mode-chip-btn');
  const name = document.getElementById('mode-chip-name');
  if (!btn || !name) return;
  if (_forcedMode === 'auto') {
    name.textContent = 'auto';
    btn.classList.remove('forced');
  } else {
    // Найти human-readable имя
    const m = (_modesCache || []).find(x => x.id === _forcedMode);
    name.textContent = m ? (m.name || m.id) : _forcedMode;
    btn.classList.add('forced');
  }
  closeModeMenu();
}

async function toggleModeMenu(ev) {
  if (ev) ev.stopPropagation();
  const menu = document.getElementById('mode-chip-menu');
  if (!menu) return;
  if (menu.style.display !== 'none') { closeModeMenu(); return; }
  const modes = await _loadModes();
  // Рендерим
  const items = [
    {id: 'auto', name: 'Авто (LLM classify)', intro: 'Система сама выбирает режим по содержанию'}
  ].concat(modes);
  menu.innerHTML = items.map(m => `
    <button class="mode-menu-item ${m.id === _forcedMode ? 'current' : ''}" data-mode-id="${_esc(m.id)}">
      <span class="mode-name">${_esc(m.name || m.id)}</span>
      <span class="mode-desc">${_esc(m.intro || '')}</span>
    </button>
  `).join('');
  menu.querySelectorAll('.mode-menu-item').forEach(b => {
    b.addEventListener('click', () => _setForcedMode(b.dataset.modeId));
  });
  menu.style.display = 'flex';
  setTimeout(() => {
    document.addEventListener('click', _modeMenuOutsideClick, true);
    document.addEventListener('keydown', _modeMenuEsc, true);
  }, 10);
}
function closeModeMenu() {
  const menu = document.getElementById('mode-chip-menu');
  if (menu) menu.style.display = 'none';
  document.removeEventListener('click', _modeMenuOutsideClick, true);
  document.removeEventListener('keydown', _modeMenuEsc, true);
}
function _modeMenuOutsideClick(ev) {
  const menu = document.getElementById('mode-chip-menu');
  const btn = document.getElementById('mode-chip-btn');
  if (!menu) return;
  if (menu.contains(ev.target) || btn?.contains(ev.target)) return;
  closeModeMenu();
}
function _modeMenuEsc(ev) { if (ev.key === 'Escape') closeModeMenu(); }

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

// ── Chat commands dropdown (slash button) ────────────────────────────
// Список берётся из src/chat_commands.py — синхронизация через обычай.
// autoSubmit=true → отправить сразу (no-arg команды). false → вставить
// в инпут чтобы юзер заполнил аргумент.
// Команды в / меню. `requiresActiveTask: true` — показываем только когда
// есть активная activity (стоп / следующая без задачи бессмысленны).
// `action: 'bookmark'` → открыть bookmark modal (не template-flow).
// 📡 Резонансные пресеты — pre-fill шаблон запроса под несущую волну.
// См. docs/resonance-prompt-preset.md.
const _CHAT_COMMANDS = [
  {icon: '💬', name: 'как я?',         template: 'как я?',     desc: 'Текущее состояние: резерв, нейрохим, задача, план', autoSubmit: true},
  {icon: '📋', name: 'план',            template: 'план',       desc: 'Что у меня на сегодня', autoSubmit: true},
  {icon: '▶', name: 'запусти ...',     template: 'запусти ',   desc: 'Стартовать задачу в трекере', autoSubmit: false},
  {icon: '⏹', name: 'стоп',            template: 'стоп',       desc: 'Остановить текущую задачу', autoSubmit: true, requiresActiveTask: true},
  {icon: '↻', name: 'следующая ...',   template: 'следующая ', desc: 'Переключить на другую задачу', autoSubmit: false, requiresActiveTask: true},
  {icon: '📝', name: 'check-in',       template: 'check-in',   desc: 'Subjective energy/focus/stress', autoSubmit: true},
  {icon: '⭐', name: 'bookmark insight', desc: 'Сохранить мысль + снимок состояния (capacity, mode, balance, regime)', action: 'bookmark'},
  {icon: '🔵', name: '📡 длинная волна',
   template: '[Контекст волны] 🔵 длинная\n[Состояние] [опиши как чувствуется]\n[Запрос] [что нужно]\n[Параметры] медленно, метафоры и аналогии, диалог',
   desc: 'Резонанс: исследовательская — медленный темп, образы', autoSubmit: false},
  {icon: '🔴', name: '📡 короткая волна',
   template: '[Контекст волны] 🔴 короткая\n[Состояние] [опиши как чувствуется]\n[Запрос] [что нужно]\n[Параметры] быстро, факты и шаги, нумерованный список',
   desc: 'Резонанс: действие — быстрый темп, конкретные шаги', autoSubmit: false},
  {icon: '⚪', name: '📡 сброс',
   template: '[Контекст волны] ⚪ сброс\n[Состояние] [опиши как чувствуется]\n[Запрос] [что нужно]\n[Параметры] средний темп, 3-5 bullet\'ов, заземлённый тон',
   desc: 'Резонанс: из стресса/перегруза — выбрать одно главное', autoSubmit: false},
  {icon: '✏️', name: '📡 настроить',
   template: '[Контекст волны] 🔵 / 🔴 / ⚪\n[Состояние] [опиши как чувствуется]\n[Запрос] [что нужно]\n[Параметры]\n  • Темп: медленно / быстро\n  • Глубина: образы / факты\n  • Формат: список / эссе / диалог\n  • Тон: поддерживающий / нейтральный / прямой\n[Якорь] [опционально: ключевая фраза/метафора]',
   desc: 'Резонанс: полный шаблон — темп, глубина, формат, тон', autoSubmit: false},
  {icon: '?',  name: 'help',            template: 'help',       desc: 'Список всех команд', autoSubmit: true},
];

function _renderCmdMenu() {
  const host = document.getElementById('chat-cmd-menu');
  if (!host) return;
  // Перестраиваем каждый раз: список зависит от активной задачи.
  // `стоп` / `следующая` видны только если сейчас что-то трекается.
  const hasActive = !!_activityStartedAt;
  const visible = _CHAT_COMMANDS
    .map((c, i) => ({c, i}))
    .filter(({c}) => !c.requiresActiveTask || hasActive);
  host.innerHTML = visible.map(({c, i}) => `
    <button class="chat-cmd-item" data-cmd-idx="${i}">
      <span class="cmd-icon">${_esc(c.icon)}</span>
      <div class="cmd-body">
        <div class="cmd-name">${_esc(c.name)}</div>
        <div class="cmd-desc">${_esc(c.desc)}</div>
      </div>
    </button>`).join('');
  host.querySelectorAll('.chat-cmd-item').forEach(btn => {
    btn.addEventListener('click', () => {
      const idx = parseInt(btn.dataset.cmdIdx, 10);
      const c = _CHAT_COMMANDS[idx];
      _applyChatCommand(c);
    });
  });
}

function _applyChatCommand(c) {
  if (!c) return;
  closeCmdMenu();
  // Custom action: открыть modal/handler вместо template-flow.
  if (c.action === 'bookmark') {
    try { assistOpenBookmark(); } catch(e){}
    return;
  }
  const inp = document.getElementById('assist-input');
  if (!inp) return;
  inp.value = c.template || '';
  if (c.autoSubmit) {
    // Небольшая задержка чтобы DOM-update + focus прошли
    setTimeout(() => { try { assistSend(); } catch(e){} }, 50);
  } else {
    inp.focus();
    // Курсор в конец (после «запусти » / шаблона)
    const len = inp.value.length;
    inp.setSelectionRange(len, len);
    // Auto-grow textarea если есть resize handler
    try { inp.dispatchEvent(new Event('input', {bubbles: true})); } catch(e){}
  }
}

function toggleCmdMenu(ev) {
  if (ev) ev.stopPropagation();
  const menu = document.getElementById('chat-cmd-menu');
  const btn = document.getElementById('chat-cmd-btn');
  if (!menu) return;
  _renderCmdMenu();
  const open = menu.style.display !== 'none';
  if (open) { closeCmdMenu(); return; }
  menu.style.display = 'flex';
  btn?.classList.add('active');
  setTimeout(() => {
    document.addEventListener('click', _cmdMenuOutsideClick, true);
    document.addEventListener('keydown', _cmdMenuEscHandler, true);
  }, 10);
}
function closeCmdMenu() {
  const menu = document.getElementById('chat-cmd-menu');
  const btn = document.getElementById('chat-cmd-btn');
  if (menu) menu.style.display = 'none';
  btn?.classList.remove('active');
  document.removeEventListener('click', _cmdMenuOutsideClick, true);
  document.removeEventListener('keydown', _cmdMenuEscHandler, true);
}
function _cmdMenuOutsideClick(ev) {
  const menu = document.getElementById('chat-cmd-menu');
  const btn = document.getElementById('chat-cmd-btn');
  if (!menu) return;
  if (menu.contains(ev.target) || btn?.contains(ev.target)) return;
  closeCmdMenu();
}
function _cmdMenuEscHandler(ev) { if (ev.key === 'Escape') closeCmdMenu(); }

// ── Sub-tabs навигация внутри baddle ─────────────────────────────────
let _baddleSub = 'chat';
let _chatUnread = 0;

function setBaddleSub(sub) {
  _baddleSub = sub || 'chat';
  document.querySelectorAll('.baddle-subtab').forEach(b => {
    b.classList.toggle('active', b.dataset.sub === _baddleSub);
  });
  document.querySelectorAll('.baddle-sub-page').forEach(p => {
    p.style.display = p.dataset.subPage === _baddleSub ? '' : 'none';
  });
  // Clear unread badge когда открыли чат
  if (_baddleSub === 'chat') {
    _chatUnread = 0;
    const b = document.getElementById('sub-badge-chat');
    if (b) { b.style.display = 'none'; b.textContent = ''; }
    // Scroll to bottom of messages after tab switch
    setTimeout(() => {
      const m = document.getElementById('assist-messages');
      if (m) m.scrollTop = m.scrollHeight;
    }, 50);
  }
  // Autorefresh контента при переключении
  if (sub === 'tasks') {
    try { activityRefresh(); } catch(e) {}
    try { planRender(); } catch(e) {}
  }
  try { localStorage.setItem('baddle-subtab', _baddleSub); } catch(e) {}
}

function _incrChatUnread() {
  if (_baddleSub === 'chat') return;
  _chatUnread++;
  const b = document.getElementById('sub-badge-chat');
  if (b) { b.style.display = ''; b.textContent = String(_chatUnread); }
}

function _initModes() {
  // Preload modes для mode-chip-menu (всё равно один /modes на init'е)
  _loadModes();
  _setForcedMode('auto', /*silent=*/true);
}

function _initSubtabs() {
  let saved = 'chat';
  try { saved = localStorage.getItem('baddle-subtab') || 'chat'; } catch(e) {}
  setBaddleSub(saved);
  try {
    if (localStorage.getItem('open-graph-after-load') === '1') {
      localStorage.removeItem('open-graph-after-load');
      window.location.href = '/lab';
    }
  } catch(e) {}
}

// Auto-init when DOM ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', function () {
    assistInit(); activityInit(); _initSubtabs(); _initModes(); _apertureInlineInit();
  });
} else {
  assistInit(); activityInit(); _initSubtabs(); _initModes(); _apertureInlineInit();
}


// ── Inline aperture slider (рядом с Mode chip) ───────────────────────
//
// Раньше aperture был спрятан в /settings modal. Теперь visible в чате
// рядом с mode chip — оба про «как глубоко/широко рассуждать»:
//   mode      — preset precision/policy (14 пресетов).
//   aperture  — depth multiplier + format (brief/essay/article) для /deep.
//
// Init подтягивает текущее value через GET /settings; save — через POST
// (тот же endpoint что settings modal, не дублирует state).

function _apertureLabel(v) {
  if (v < 0.25) return '🎯 Фокус (brief)';
  if (v < 0.7)  return '📘 Эссе';
  if (v < 0.9)  return '📖 Статья';
  return '🌐 Панорама';
}

function apertureInlineSlide(v) {
  const lbl = document.getElementById('aperture-inline-label');
  if (lbl) lbl.textContent = _apertureLabel(parseFloat(v));
}

async function apertureInlineSave(v) {
  const value = Math.max(0, Math.min(1, parseFloat(v)));
  try {
    await fetch('/settings', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({deep_aperture: value}),
    });
  } catch (e) {
    console.warn('aperture save failed', e);
  }
}

async function _apertureInlineInit() {
  try {
    const s = await fetch('/settings').then(r => r.json());
    const slider = document.getElementById('aperture-inline-slider');
    const lbl = document.getElementById('aperture-inline-label');
    const v = (typeof s.deep_aperture === 'number') ? s.deep_aperture : 0.5;
    if (slider) slider.value = v;
    if (lbl) lbl.textContent = _apertureLabel(v);
  } catch (e) {
    console.debug('aperture init skipped', e);
  }
}

// Инициализация в общем init flow ниже (см. конец файла).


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

