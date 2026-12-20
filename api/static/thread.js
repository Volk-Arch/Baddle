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

const bodyMap = document.getElementById('body-map');
const depth = document.getElementById('body-depth');
let layout, slice, busy = false;
function drawBody() {
  if (!layout || !slice) return;
  const c = bodyMap.getContext('2d'), side = bodyMap.width;
  const z = layout.levels[depth.valueAsNumber];
  document.getElementById('body-z').value = 'z = ' + Number(z.toFixed(2));
  const scale = (side / 2 - 20) / layout.levels.at(-1);
  const style = getComputedStyle(bodyMap);
  c.clearRect(0, 0, side, side);
  layout.xyz.forEach(([x, y, level], i) => {
    if (level !== z) return;
    const u = side / 2 + x * scale, v = side / 2 - y * scale;
    const amplitude = Math.sqrt(slice.amplitude[i] / 255);
    c.beginPath();
    c.arc(u, v, 4 + 4 * amplitude, 0, 2 * Math.PI);
    c.fillStyle = style.getPropertyValue('--accent');
    c.globalAlpha = .2 + .8 * amplitude;
    c.fill();
    c.globalAlpha = 1;
    if (layout.ports[i]) {
      c.beginPath(); c.arc(u, v, 10, 0, 2 * Math.PI);
      c.strokeStyle = style.getPropertyValue(layout.ports[i]);
      c.lineWidth = 1.8; c.stroke();
    }
  });
}
async function refreshBody() {
  if (busy || !bodyMap) return;
  busy = true;
  try {
    const response = await fetch('/api/mind/body' + (layout ? '' : '?layout=1'));
    if (!response.ok) throw Error(response.status);
    slice = await response.json();
    if (!layout) {
      const levels = [...new Set(slice.xyz.map(p => p[2]))].sort((a,b) => a-b);
      const ports = {};
      for (const [name, sites] of Object.entries(slice.contacts)) {
        for (const i of sites) ports[i] = name in slice.outputs ? '--accent-warm' : '--accent-2';
      }
      layout = {levels, ports, xyz: slice.xyz};
      depth.max = levels.length - 1;
      depth.value = levels.indexOf(0);
    }
    document.getElementById('body-time').textContent = slice.seconds.toFixed(2) + ' с';
    const show = (key, x) => document.getElementById('body-' + key).value = Number(x.toPrecision(3));
    for (const [key, x] of Object.entries(slice.energy)) show(key, x);
    for (const [key, v] of Object.entries(slice.outputs)) show(key, v.reduce((a,b) => a+b, 0));
    drawBody();
  } catch (err) {
    document.getElementById('body-time').textContent = 'Нет данных';
  } finally { busy = false; }
}
depth.addEventListener('input', drawBody);
document.getElementById('btn-play-body').onclick = () => playCortexAudio('/api/voice/body', {force:true});

// ── Живой 10D рентген (кристалл + внутренний образ V1 + активные сборки) ──
async function refreshMindVisuals() {
  if (document.visibilityState !== 'visible') return;
  const ts = Date.now();
  const cImg = document.getElementById('mind-crystal-img');
  const vImg = document.getElementById('mind-imagery-img');
  const dImg = document.getElementById('drive-imagery-stream');
  if (typeof currentTab === 'undefined' || currentTab === 'assistant') {
    refreshBody();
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
    if (dImg) dImg.src = '/api/mind/imagery.jpg?t=' + ts;
  }
}

loadChatThread();
setInterval(loadChatThread, 30000);
refreshLlmStatus();
refreshSaveStatus();
refreshMindVisuals();
setInterval(refreshMindVisuals, 1400);
