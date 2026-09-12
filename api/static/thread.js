// Лента разговора: реплики из /api/chat-history ⊕ живые голоса субстрата по SSE (осевшая мысль, услышанное).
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

const _liveVoices = [];          // {kind, text, ts} — голоса субстрата вне реплик (не в графе)
const _VOICE_LABEL = { thought: 'мысль', listen_reply: 'услышал', chunk_named: 'назвал', causal_resolve: 'понял' };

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
                   label: m.role === 'user' ? 'ты' : (m.via === 'settled_thought' ? 'baddle · сам' : 'baddle') });
    }
    for (const v of _liveVoices) {
      if (v.kind === 'thought') continue;       // мысль уже лежит узлом графа — придёт из истории
      items.push({ role: 'emission', text: v.text, ts: v.ts, label: _VOICE_LABEL[v.kind] || v.kind });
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
eventBus.on('listen_reply', (e) => {
  if (e && e.reply) { _liveVoices.push({ kind: 'listen_reply', text: e.reply, ts: Date.now() / 1000 }); loadChatThread(); }
});
eventBus.on('chunk_named', (e) => {
  if (e && e.name) { _liveVoices.push({ kind: 'chunk_named', text: `${e.name} ← ${(e.members || []).join(', ')}`, ts: Date.now() / 1000 }); loadChatThread(); }
});

loadChatThread();
setInterval(loadChatThread, 30000);
refreshState();
refreshLlmStatus();
refreshSaveStatus();
