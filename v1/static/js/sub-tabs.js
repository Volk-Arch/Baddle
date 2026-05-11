// ── Sub-tabs навигация внутри baddle ─────────────────────────────────
// Bottom-nav для переключения между chat / dashboard / tasks / settings
// внутри Baddle UI (index.html). Persistence через localStorage.
//
// Глобалы (используются также из assistant.js / cards.js / etc.):
//   _baddleSub  — текущая активная sub-page
//   _chatUnread — счётчик непрочитанных сообщений (показывается на chat tab badge)
//
// Зависит от global'ов: activityRefresh, planRender (в assistant.js).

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
