// Лента разговора: реплики из /api/chat-history (набранное и услышанное; осевшая мысль — реплика `settled_thought`), обновляется по SSE.
function renderMarkdown(src) {
  let s = escapeHtml(src || '');
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  s = s.replace(/^\s{0,3}#{1,4}\s+(.+)$/gm, '<strong>$1</strong>');
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  s = s.replace(/^\s*[-*]\s+(.+)$/gm, '<span class="md-bullet">•</span> $1');
  return s;
}

function _tsEpoch(t) {
  if (typeof t === 'number') return t;
  if (!t) return 0;
  const ms = Date.parse(String(t));
  return isNaN(ms) ? 0 : ms / 1000;
}

function _age(ts) {
  const ds = Math.max(0, Date.now() / 1000 - ts);
  if (ds < 45) return 'только что';
  if (ds < 3600) return `${Math.round(ds / 60)} мин`;
  if (ds < 86400) return `${Math.round(ds / 3600)} ч`;
  return `${Math.round(ds / 86400)} д`;
}

async function loadChatThread() {
  const thread = document.getElementById('chat-thread');
  if (!thread) return;
  try {
    const hist = await (await fetch('/api/chat-history?limit=50')).json();
    const items = [];
    for (const m of (hist.messages || [])) {
      items.push({ role: m.role === 'user' ? 'user' : 'baddle', text: m.text || '', ts: _tsEpoch(m.ts),
                   label: m.role === 'user' ? (m.via === 'voice' ? 'ты · голосом' : 'ты')
                                            : (m.via === 'settled_thought' ? 'baddle · сам' : 'baddle') });
    }
    items.sort((a, b) => a.ts - b.ts);
    if (!items.length) {
      thread.innerHTML = '<div class="thread-empty">напиши что-нибудь — baddle слушает</div>';
      return;
    }
    const atBottom = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 60 || thread.scrollHeight <= thread.clientHeight;
    thread.innerHTML = items.map(it =>
      `<div class="thread-bubble role-${it.role}"><span class="bubble-meta">${escapeHtml(it.label)}</span>` +
      `<span class="bubble-age">${_age(it.ts)}</span>` +
      `<span class="bubble-text">${it.role === 'user' ? escapeHtml(it.text) : renderMarkdown(it.text)}</span></div>`).join('');
    if (atBottom) thread.scrollTop = thread.scrollHeight;
  } catch (e) { /* idle */ }
}

eventBus.on('thought', (e) => { loadChatThread(); if (e && e.text) { try { playSubstrateVoice(e.text, { skipIfBusy: true }); } catch (_) {} } });

loadChatThread();
setInterval(loadChatThread, 30000);
refreshLlmStatus();
refreshSaveStatus();
