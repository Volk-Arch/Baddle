const CHEM_NAMES = ['gain', 'hyst', 'aperture', 'plasticity', 'damping'];
const AUX_NAMES = ['valence', 'agency', 'burnout'];
let autoTickInterval = null;

async function refreshState() {
  try {
    const r = await fetch('/api/state');
    renderState(await r.json());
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

function renderState(s) {
  document.getElementById('state-label').textContent =
    `tick ${s.tick} · ${s.named_state} · balance ${s.balance.toFixed(2)}`;

  document.getElementById('counts').textContent =
    `graph: ${s.graph_nodes} · phase mem: ${s.phase_memory} · dispatched: ${s.dispatcher_signals.committed_total} · counter-wave active: ${s.counter_wave_active}`;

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
    appendChat('baddle', d.response);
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

function appendChat(role, text) {
  const hist = document.getElementById('chat-history');
  const div = document.createElement('div');
  div.className = `chat-msg chat-msg-${role}`;
  const prefix = role === 'user' ? '› ' : role === 'baddle' ? '◊ ' : '⚠ ';
  div.textContent = prefix + text;
  hist.appendChild(div);
  hist.scrollTop = hist.scrollHeight;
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

document.getElementById('auto-tick').addEventListener('change', (e) => {
  if (e.target.checked) {
    autoTickInterval = setInterval(() => tick(5), 200);
  } else {
    clearInterval(autoTickInterval);
    autoTickInterval = null;
  }
});

refreshState();
