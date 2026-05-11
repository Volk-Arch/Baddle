// ── Chat display: persistence + restore + render msg ──────────────────
//
// Storage layer для chat-history (server-side через /assist/chat/*).
// localStorage больше не используется — миграция выполняется one-time
// при первом запуске после перехода на server persistence.
//
// Public API:
//   _chatStorePush(entry)  — fire-and-forget push в server log
//   _chatStoreLoad()       — подтянуть entries для restore
//   _restoreChatHistory()  — restore on init с фильтром orphan intro
//   assistAddMsg(role, content, meta, persist)  — render + (optionally) persist
//   assistClearChat()      — очистить history (server + UI)
//
// Зависит от global'ов: assistRenderCard (cards.js когда extract'нем),
// assistAttachStepActions (step actions в assistant.js).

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
