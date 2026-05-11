// ── Chat commands dropdown (slash button) ────────────────────────────
// `/` cmd menu в чате. Список команд берётся из src/chat_commands.py —
// синхронизация через обычай.
//
// Для каждой команды:
//   autoSubmit=true → отправить сразу (no-arg команды)
//   autoSubmit=false → вставить в инпут чтобы юзер заполнил аргумент
//   action: 'bookmark' → открыть modal/handler вместо template-flow
//   requiresActiveTask: true → показываем только когда есть активная activity
//     (стоп / следующая без задачи бессмысленны)
//
// Резонансная адаптация ответа = silent через freq_hint_* в system prompt
// (substrate-derived от rgk.frequency_regime), explicit preset items
// удалены 2026-05-07 — дублировали auto-inject + template-fill friction.
// См. docs/resonance-prompt-preset.md.
//
// Зависит от global'ов: _esc, _activityStartedAt (из assistant.js),
// assistSend, assistOpenBookmark.

const _CHAT_COMMANDS = [
  {icon: '💬', name: 'как я?',         template: 'как я?',     desc: 'Текущее состояние: резерв, нейрохим, задача, план', autoSubmit: true},
  {icon: '📋', name: 'план',            template: 'план',       desc: 'Что у меня на сегодня', autoSubmit: true},
  {icon: '▶', name: 'запусти ...',     template: 'запусти ',   desc: 'Стартовать задачу в трекере', autoSubmit: false},
  {icon: '⏹', name: 'стоп',            template: 'стоп',       desc: 'Остановить текущую задачу', autoSubmit: true, requiresActiveTask: true},
  {icon: '↻', name: 'следующая ...',   template: 'следующая ', desc: 'Переключить на другую задачу', autoSubmit: false, requiresActiveTask: true},
  {icon: '📝', name: 'check-in',       template: 'check-in',   desc: 'Subjective energy/focus/stress', autoSubmit: true},
  {icon: '⭐', name: 'bookmark insight', desc: 'Сохранить мысль + снимок состояния (capacity, mode, balance, regime)', action: 'bookmark'},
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
