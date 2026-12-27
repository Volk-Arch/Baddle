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
      items.push({ role: m.role === 'user' ? 'user' : 'baddle', text: m.text || '', ts: m.ts,
                   label: m.role === 'user' ? 'ты' : (m.via === 'settled_thought' ? 'baddle · сам' : 'baddle') });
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

eventBus.on('thought', (e) => {
  loadChatThread();
  if (e?.audio) playCortexAudio(null, { audio: e.audio, skipIfBusy: true });
});

// The projected wave and all three readings come from one locked snapshot.
let expectationLoading = false;
const expectationNumber = new Intl.NumberFormat('ru-RU', {maximumSignificantDigits: 3});
async function refreshExpectation() {
  if (expectationLoading) return;
  expectationLoading = true;
  let sample = null;
  try {
    const reply = await fetch('/api/mind/expectation', {cache: 'no-store'});
    if (reply.ok) sample = await reply.json();
  } catch { /* Clear stale readings while the runtime is unavailable. */ }
  finally { expectationLoading = false; }
  document.querySelectorAll('[data-expectation-image]').forEach(img => {
    if (sample?.image) img.src = sample.image;
    else img.removeAttribute('src');
  });
  document.querySelectorAll('[data-expectation-value]').forEach(el => {
    const value = sample?.[el.dataset.expectationValue];
    if (!Number.isFinite(value)) el.textContent = '—';
    else if (value !== 0 && (Math.abs(value) < .001 || Math.abs(value) >= 10000)) {
      el.textContent = value.toExponential(2).replace('.', ',');
    } else el.textContent = expectationNumber.format(value);
  });
}

// ── Живой 10D рентген (кристалл + внутренний образ V1 + активные сборки) ──
async function refreshMindVisuals() {
  if (document.visibilityState !== 'visible') return;
  const ts = Date.now();
  const cImg = document.getElementById('mind-crystal-img');
  const vImg = document.getElementById('mind-imagery-img');
  const dImg = document.getElementById('drive-imagery-stream');
  if (typeof currentTab === 'undefined' || currentTab === 'assistant') {
    refreshExpectation();
    if (cImg) cImg.src = '/api/mind/crystal.jpg?t=' + ts;
    if (vImg) vImg.src = '/api/mind/imagery.jpg?t=' + ts;
    try {
      const st = await (await fetch('/api/mind/state')).json();
      if (st && st.ok) {
        const meta = document.getElementById('mind-meta-asm');
        if (meta) meta.textContent = `${st.assemblies} сб. · V1: ${st.visual_traces} · сон: ${st.sleep_pressure.toFixed(2)}`;
        const th = document.getElementById('mind-theme-text');
        if (th) th.textContent = (st.theme && st.theme.length) ? st.theme.join(' · ') : '—';
        const bars = document.getElementById('mind-held-bars');
        if (bars) {
          bars.innerHTML = (st.held || []).slice(0, 6).map((it) =>
            `<div class="mh-row"><span class="mh-lbl">${escapeHtml(it.label)}</span>` +
            `<div class="mh-track"><div class="mh-fill" style="width:${Math.min(100, Math.max(4, Math.round(it.val * 100)))}%"></div></div>` +
            `<span class="mh-val">${it.val.toFixed(2)}</span></div>`
          ).join('') || '<div class="muted" style="font-size:11px">покой — поле ждёт стимул</div>';
        }
      }
    } catch (e) { /* idle */ }
  } else if (currentTab === 'drive') {
    refreshExpectation();
    if (dImg) dImg.src = '/api/mind/imagery.jpg?t=' + ts;
  }
}

loadChatThread();
setInterval(loadChatThread, 30000);
refreshLlmStatus();
refreshSaveStatus();
refreshMindVisuals();
setInterval(refreshMindVisuals, 1400);
