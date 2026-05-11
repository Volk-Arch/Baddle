const CHEM_NAMES = ['gain', 'hyst', 'aperture', 'plasticity', 'damping'];
const AUX_NAMES = ['valence', 'agency', 'burnout'];
const STATE_COLORS = {
  flow: '#22d3ee',
  focus: '#3b82f6',
  stable: '#71717a',
  explore: '#a78bfa',
  overload: '#ef4444',
  apathy: '#52525b',
  burnout: '#7f1d1d',
  insight: '#fbbf24',
};
let autoTickInterval = null;

async function refreshState() {
  try {
    const [stateR, trajR, tlR, thR, seR] = await Promise.all([
      fetch('/api/state'),
      fetch('/api/trajectory?limit=100'),
      fetch('/api/timeline?limit=50'),
      fetch('/api/wave-thoughts?limit=30'),
      fetch('/api/sync-error'),
    ]);
    renderState(await stateR.json());
    renderTrajectory((await trajR.json()).trajectory || []);
    renderTimeline((await tlR.json()).timeline || []);
    renderThoughts((await thR.json()).thoughts || []);
    renderSyncError(await seR.json());
  } catch (e) { console.error(e); }
}

function renderSyncError(se) {
  if (!se) return;
  document.getElementById('sync-F').textContent =
    typeof se.F === 'number' ? se.F.toFixed(3) : '—';
  document.getElementById('sync-pe-mean').textContent =
    typeof se.pe_mean === 'number' ? se.pe_mean.toFixed(3) : '—';
  document.getElementById('sync-balance').textContent =
    typeof se.balance === 'number' ? se.balance.toFixed(3) : '—';

  const pe = se.pe_recent || [];
  if (!pe.length) {
    document.getElementById('sync-pe-line').setAttribute('points', '');
    return;
  }
  const W = 200, H = 40;
  const maxPe = Math.max(0.001, ...pe);
  const points = pe.map((v, i) => {
    const x = (i / Math.max(1, pe.length - 1)) * W;
    const y = H - (v / maxPe) * (H - 4) - 2;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  document.getElementById('sync-pe-line').setAttribute('points', points);
}

function renderThoughts(items) {
  const list = document.getElementById('thoughts-list');
  const meta = document.getElementById('thoughts-meta');
  list.innerHTML = '';
  if (!items.length) {
    list.innerHTML = '<li style="color:#52525b; padding:8px">(no autonomous thoughts yet — try Scout)</li>';
    meta.textContent = '';
    return;
  }
  meta.textContent = `(${items.length})`;
  for (const it of items) {
    const li = document.createElement('li');
    li.className = `thought thought-${it.type}`;
    const extras = it.extras || {};
    let metaParts = [it.type.replace('_', ' ')];
    if (extras.novelty !== undefined) metaParts.push(`novelty ${extras.novelty}`);
    if (extras.pump_step !== undefined) metaParts.push(`step ${extras.pump_step + 1}`);
    if (extras.cluster_size !== undefined) metaParts.push(`cluster ${extras.cluster_size}`);
    li.innerHTML = `
      <div>${escapeHtml(it.text)}</div>
      <div class="thought-meta">${escapeHtml(metaParts.join(' · '))}</div>`;
    list.appendChild(li);
  }
}

function renderTimeline(items) {
  const list = document.getElementById('timeline-list');
  const meta = document.getElementById('timeline-meta');
  list.innerHTML = '';
  if (!items.length) {
    list.innerHTML = '<li style="color:#52525b; padding:8px">(empty)</li>';
    meta.textContent = '';
    return;
  }
  meta.textContent = `(${items.length} entries)`;
  for (const it of items) {
    const li = document.createElement('li');
    const category = it.kind.split(':')[0];
    li.className = `tl-item tl-${category}`;
    const subkind = it.kind.split(':')[1] || it.kind;
    let detail = '';
    if (it.text) detail = it.text;
    else if (it.coherence !== undefined) detail = `coh=${it.coherence.toFixed(2)}`;
    else if (it.urgency !== undefined) detail = `urgency=${it.urgency.toFixed(2)} src=${it.source || '—'}`;
    const tsStr = typeof it.ts === 'number' ? `t=${it.ts.toFixed(1)}` : String(it.ts).slice(11, 19);
    li.innerHTML = `<span class="tl-ts">${tsStr}</span><span class="tl-kind">${subkind}</span><span class="tl-text">${escapeHtml(detail)}</span>`;
    list.appendChild(li);
  }
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
}

function renderTrajectory(traj) {
  if (!traj.length) return;
  const W = 400, H = 120;
  const xs = traj.map((_, i) => (i / Math.max(1, traj.length - 1)) * W);
  const series = {
    balance: traj.map(p => Math.max(0, Math.min(1.5, p.balance / 1.5))),
    coherence: traj.map(p => p.coherence),
    valence: traj.map(p => p.valence),
  };
  function toPoints(values) {
    return values.map((v, i) => `${xs[i].toFixed(1)},${(H - v * H).toFixed(1)}`).join(' ');
  }
  document.getElementById('traj-balance').setAttribute('points', toPoints(series.balance));
  document.getElementById('traj-coherence').setAttribute('points', toPoints(series.coherence));
  document.getElementById('traj-valence').setAttribute('points', toPoints(series.valence));

  // Header sparkline — valence trend (compact view)
  renderHeaderSpark(traj);
}

function renderHeaderSpark(traj) {
  const line = document.getElementById('hdr-spark-line');
  if (!line || !traj.length) return;
  const W = 120, H = 24;
  const recent = traj.slice(-40);  // last 40 ticks
  const points = recent.map((p, i) => {
    const x = (i / Math.max(1, recent.length - 1)) * W;
    const v = Math.max(0, Math.min(1, p.valence));
    const y = H - v * (H - 4) - 2;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  line.setAttribute('points', points);
}

async function loadChatHistory() {
  try {
    const r = await fetch('/api/chat-history?limit=50');
    const d = await r.json();
    const hist = document.getElementById('chat-history');
    hist.innerHTML = '';
    for (const m of d.messages || []) {
      appendChat(m.role, m.text, m.id);
    }
  } catch (e) { console.error(e); }
}

function renderBar(name, val, posterior, klass) {
  const fillWidth = Math.max(0, Math.min(1, val)) * 100;
  const postStr = posterior
    ? `μ=${posterior.mean.toFixed(2)} σ²=${posterior.variance.toFixed(3)} n=${posterior.evidence}`
    : '';
  return `
    <div class="bar">
      <span class="bar-label">${name}</span>
      <div class="bar-track"><div class="bar-fill ${klass}" style="width:${fillWidth}%"></div></div>
      <span class="bar-value">${val.toFixed(2)}</span>
      <span class="bar-posterior">${postStr}</span>
    </div>`;
}

function renderCone(s) {
  // Aperture (idx 2) — wider state → wider cone (apex angle)
  // Map aperture [0,1] → half-angle [10°, 60°]
  const aperture = s.chem[2];
  const halfAngle = 10 + aperture * 50;  // degrees
  const apexY = 20;
  const baseY = 180;
  const height = baseY - apexY;
  const halfBase = height * Math.tan(halfAngle * Math.PI / 180);
  const apexX = 100;
  const points = `${apexX},${apexY} ${apexX - halfBase},${baseY} ${apexX + halfBase},${baseY}`;
  const shape = document.getElementById('cone-shape');
  shape.setAttribute('points', points);
  // Color от named_state
  const color = STATE_COLORS[s.named_state] || '#3b82f6';
  shape.setAttribute('fill', color);
  // Center marker offset by valence (y-shift)
  const valenceY = 100 - (s.aux[0] - 0.5) * 60;  // valence > 0.5 → up
  const cone = document.getElementById('cone-center');
  cone.setAttribute('cy', valenceY);

  document.getElementById('cone-label').textContent =
    `${s.named_state} · aperture ${aperture.toFixed(2)} · valence ${s.aux[0].toFixed(2)}`;
}

function renderState(s) {
  document.getElementById('state-label').textContent =
    `tick ${s.tick} · ${s.named_state} · balance ${s.balance.toFixed(2)}`;

  const hrvFlag = s.hrv_sim_enabled ? `· HRV ${s.hrv_buffer}` : '';
  document.getElementById('counts').textContent =
    `graph: ${s.graph_nodes} · phase mem: ${s.phase_memory} · dispatched: ${s.dispatcher_signals.committed_total} · cw active: ${s.counter_wave_active} ${hrvFlag}`;

  const hrvBtn = document.getElementById('hrv-sim-btn');
  if (hrvBtn) {
    hrvBtn.textContent = s.hrv_sim_enabled ? '■ HRV sim' : '▶ HRV sim';
    hrvBtn.classList.toggle('active', s.hrv_sim_enabled);
  }

  renderCone(s);

  const chem = document.getElementById('chem-bars');
  chem.innerHTML = CHEM_NAMES.map((n, i) => renderBar(n, s.chem[i], s.posteriors[n], '')).join('');

  const aux = document.getElementById('aux-bars');
  aux.innerHTML = AUX_NAMES.map((n, i) => renderBar(n, s.aux[i], s.posteriors[n], 'aux')).join('');

  document.getElementById('flavor-text').textContent = s.flavor || '— (state neutral)';

  const evtList = document.getElementById('events-list');
  evtList.innerHTML = '';
  for (const e of (s.recent_events || []).slice().reverse()) {
    const li = document.createElement('li');
    li.className = `event event-${e.kind}`;
    li.innerHTML = `<span>${e.kind}</span><span>t=${e.ts.toFixed(1)} · coh=${e.coherence.toFixed(2)}</span>`;
    evtList.appendChild(li);
  }
  if (!s.recent_events || !s.recent_events.length) {
    evtList.innerHTML = '<li style="color:#52525b; padding:8px">(no events yet)</li>';
  }
}

async function tick(n) {
  try {
    const r = await fetch('/api/tick', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({n}),
    });
    renderState(await r.json());
    // Refresh trajectory + timeline + thoughts + sync_error после tick
    const [trajR, tlR, thR, seR] = await Promise.all([
      fetch('/api/trajectory?limit=100'),
      fetch('/api/timeline?limit=50'),
      fetch('/api/wave-thoughts?limit=30'),
      fetch('/api/sync-error'),
    ]);
    renderTrajectory((await trajR.json()).trajectory || []);
    renderTimeline((await tlR.json()).timeline || []);
    renderThoughts((await thR.json()).thoughts || []);
    renderSyncError(await seR.json());
  } catch (e) { console.error(e); }
}

async function sendChat(text) {
  try {
    const r = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text}),
    });
    const d = await r.json();
    if (d.error) { appendChat('error', d.error); return; }
    appendChat('baddle', d.response, d.response_id);
    renderState(d.state);
  } catch (e) {
    appendChat('error', e.message);
  }
}

async function pushFeedback(value) {
  try {
    await fetch('/api/feedback', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        source: 'manual',
        kind: 'feedback',
        metrics: {engagement_signal: value},
      }),
    });
    await refreshState();
  } catch (e) { console.error(e); }
}

function appendChat(role, text, nodeId) {
  const hist = document.getElementById('chat-history');
  const div = document.createElement('div');
  div.className = `chat-msg chat-msg-${role}`;
  const prefix = role === 'user' ? '› ' : role === 'baddle' ? '◊ ' : '⚠ ';
  const textSpan = document.createElement('span');
  textSpan.textContent = prefix + text;
  div.appendChild(textSpan);
  if (role === 'baddle' && nodeId !== undefined && nodeId !== null) {
    div.dataset.nodeId = String(nodeId);
    const fb = document.createElement('span');
    fb.className = 'chat-feedback';
    const up = document.createElement('button');
    up.textContent = '👍';
    up.title = 'helpful';
    up.addEventListener('click', () => submitFeedback(nodeId, 'positive', up, down));
    const down = document.createElement('button');
    down.textContent = '👎';
    down.title = 'not helpful';
    down.addEventListener('click', () => submitFeedback(nodeId, 'negative', up, down));
    fb.appendChild(up);
    fb.appendChild(down);
    div.appendChild(fb);
  }
  hist.appendChild(div);
  hist.scrollTop = hist.scrollHeight;
}

async function submitFeedback(nodeId, rating, upBtn, downBtn) {
  try {
    const r = await fetch('/api/chat/feedback', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({node_id: nodeId, rating}),
    });
    const d = await r.json();
    if (d.ok) {
      upBtn.classList.toggle('active-positive', rating === 'positive');
      downBtn.classList.toggle('active-negative', rating === 'negative');
      upBtn.classList.toggle('active-negative', false);
      downBtn.classList.toggle('active-positive', false);
      await refreshState();
    }
  } catch (e) { console.error(e); }
}

// Settings
async function loadConfig() {
  try {
    const r = await fetch('/api/config');
    const d = await r.json();
    document.getElementById('cfg-url').value = d.api_url || '';
    document.getElementById('cfg-model').value = d.model || '';
    document.getElementById('cfg-status').textContent = d.api_key_set ? '(key set)' : '(no key)';
    return d;
  } catch (e) { console.error(e); return null; }
}

async function refreshLlmStatus() {
  const pill = document.getElementById('llm-status');
  if (!pill) return;
  try {
    const r = await fetch('/api/config');
    const d = await r.json();
    const hasUrl = !!d.api_url;
    const dot = pill.querySelector('.status-dot');
    const txt = pill.querySelector('.status-text');
    pill.classList.remove('status-ok', 'status-warn', 'status-err', 'status-unknown');
    if (hasUrl && d.api_key_set) {
      pill.classList.add('status-ok');
      txt.textContent = 'LLM ready';
    } else if (hasUrl) {
      pill.classList.add('status-warn');
      txt.textContent = 'LLM no key';
    } else {
      pill.classList.add('status-err');
      txt.textContent = 'LLM —';
    }
  } catch (e) {
    pill.classList.add('status-err');
  }
}

async function saveConfig() {
  const data = {
    api_url: document.getElementById('cfg-url').value.trim(),
    model: document.getElementById('cfg-model').value.trim(),
  };
  const key = document.getElementById('cfg-key').value.trim();
  if (key) data.api_key = key;
  try {
    const r = await fetch('/api/config', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(data),
    });
    const d = await r.json();
    document.getElementById('cfg-status').textContent = d.api_key_set ? '✓ saved (key set)' : '✓ saved';
    document.getElementById('cfg-key').value = '';
  } catch (e) {
    document.getElementById('cfg-status').textContent = '⚠ ' + e.message;
  }
}

document.getElementById('chat-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const input = document.getElementById('chat-input');
  const text = input.value.trim();
  if (!text) return;
  appendChat('user', text);
  input.value = '';
  sendChat(text);
});

document.getElementById('tick-btn-10').addEventListener('click', () => tick(10));
document.getElementById('tick-btn-100').addEventListener('click', () => tick(100));
document.getElementById('feedback-positive').addEventListener('click', () => pushFeedback(0.9));
document.getElementById('feedback-negative').addEventListener('click', () => pushFeedback(0.1));

document.getElementById('scout-btn').addEventListener('click', async () => {
  const btn = document.getElementById('scout-btn');
  btn.disabled = true;
  btn.textContent = '🔭 …';
  try {
    const r = await fetch('/api/scout', {method: 'POST'});
    const d = await r.json();
    if (d.ok) {
      appendChat('baddle', `[scout · novelty ${d.novelty}] ${d.text}`);
    } else {
      appendChat('error', d.reason || d.error || 'scout returned nothing');
    }
    await refreshState();
  } catch (e) {
    appendChat('error', e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = '🔭 Scout';
  }
});

document.getElementById('hrv-sim-btn').addEventListener('click', async () => {
  const r = await fetch('/api/state');
  const s = await r.json();
  const action = s.hrv_sim_enabled ? 'stop' : 'start';
  await fetch('/api/hrv-sim', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({action}),
  });
  refreshState();
});

function openSettings() {
  const modal = document.getElementById('settings-modal');
  modal.removeAttribute('hidden');
  loadConfig();
}
function closeSettings() {
  document.getElementById('settings-modal').setAttribute('hidden', '');
}
document.getElementById('settings-toggle').addEventListener('click', openSettings);
document.getElementById('settings-close').addEventListener('click', closeSettings);
document.querySelector('#settings-modal .modal-backdrop')
  .addEventListener('click', closeSettings);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeSettings();
});
document.getElementById('cfg-save').addEventListener('click', async () => {
  await saveConfig();
  await refreshLlmStatus();
});

document.getElementById('auto-tick').addEventListener('change', (e) => {
  if (e.target.checked) {
    autoTickInterval = setInterval(() => tick(5), 200);
  } else {
    clearInterval(autoTickInterval);
    autoTickInterval = null;
  }
});

loadChatHistory();
refreshState();
refreshLlmStatus();
