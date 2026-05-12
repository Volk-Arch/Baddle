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
let currentTab = 'assistant';
let goalsCache = [];

let eventFilter = 'all';
let thoughtFilter = 'all';
let lastEventsRaw = [];
let lastThoughtsRaw = [];

function selectTab(name) {
  currentTab = name;
  document.querySelectorAll('.tab').forEach(t =>
    t.classList.toggle('active', t.dataset.tab === name)
  );
  document.querySelectorAll('.tab-content').forEach(c => {
    if (c.dataset.tab === name) c.removeAttribute('hidden');
    else c.setAttribute('hidden', '');
  });
  if (name === 'goals') loadGoalsTasks();
  if (name === 'wave') loadWave();
  if (name === 'metrics') loadMetrics();
}

async function refreshState() {
  try {
    const [stateR, trajR, seR] = await Promise.all([
      fetch('/api/state'),
      fetch('/api/trajectory?limit=100'),
      fetch('/api/sync-error'),
    ]);
    renderState(await stateR.json());
    renderTrajectory((await trajR.json()).trajectory || []);
    renderSyncError(await seR.json());
    if (currentTab === 'goals') await loadGoalsTasks();
  } catch (e) { console.error(e); }
}

function renderSyncError(se) {
  if (!se) return;
  const elF = document.getElementById('sync-F');
  const elPe = document.getElementById('sync-pe-mean');
  const elBal = document.getElementById('sync-balance');
  const elLine = document.getElementById('sync-pe-line');
  if (elF) elF.textContent = typeof se.F === 'number' ? se.F.toFixed(3) : '—';
  if (elPe) elPe.textContent = typeof se.pe_mean === 'number' ? se.pe_mean.toFixed(3) : '—';
  if (elBal) elBal.textContent = typeof se.balance === 'number' ? se.balance.toFixed(3) : '—';
  if (!elLine) return;
  const pe = se.pe_recent || [];
  if (!pe.length) { elLine.setAttribute('points', ''); return; }
  const W = 200, H = 40;
  const maxPe = Math.max(0.001, ...pe);
  const points = pe.map((v, i) => {
    const x = (i / Math.max(1, pe.length - 1)) * W;
    const y = H - (v / maxPe) * (H - 4) - 2;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
  elLine.setAttribute('points', points);
}

function renderThoughts(items) {
  const list = document.getElementById('thoughts-list');
  const meta = document.getElementById('thoughts-meta');
  if (!list) return;  // tab not visible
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
  if (!list) return;  // tab not visible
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
  const tb = document.getElementById('traj-balance');
  const tc = document.getElementById('traj-coherence');
  const tv = document.getElementById('traj-valence');
  if (tb) tb.setAttribute('points', toPoints(series.balance));
  if (tc) tc.setAttribute('points', toPoints(series.coherence));
  if (tv) tv.setAttribute('points', toPoints(series.valence));

  // Phase R+D sparklines в Wave tab
  renderPhaseSparks(traj);
  // Header sparkline — valence trend (compact view)
  renderHeaderSpark(traj);
}

function renderPhaseSparks(traj) {
  const rLine = document.getElementById('phase-R-spark');
  const dLine = document.getElementById('phase-D-spark');
  if (!rLine && !dLine) return;
  const recent = traj.slice(-60);
  const W = 100, H = 24;
  function mkPoints(getter) {
    return recent.map((p, i) => {
      const x = (i / Math.max(1, recent.length - 1)) * W;
      const v = getter(p);
      const y = H - Math.max(0, Math.min(1, v)) * (H - 4) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
  }
  if (rLine) rLine.setAttribute('points', mkPoints(p => p.coherence ?? 0));
  if (dLine) dLine.setAttribute('points', mkPoints(p => p.distinctness ?? 0));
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
  const shape = document.getElementById('cone-shape');
  if (!shape) return;
  // Aperture (chem[2]) → cone half-angle [10°, 60°]
  const aperture = s.chem[2];
  const halfAngle = 10 + aperture * 50;
  const apexY = 20;
  const baseY = 180;
  const height = baseY - apexY;
  const halfBase = height * Math.tan(halfAngle * Math.PI / 180);
  // Valence tilt — apex shifts horizontally (positive valence → right)
  const valence = s.aux[0];
  const apexX = 100 + (valence - 0.5) * 30;
  const points = `${apexX},${apexY} ${100 - halfBase},${baseY} ${100 + halfBase},${baseY}`;
  shape.setAttribute('points', points);

  // Dual-apex pump indicator: when burnout high, show secondary darker cone
  // offset (split feel — substrate overloaded into two attractors)
  const burnout = s.aux[2] || 0;
  const shape2 = document.getElementById('cone-shape-2');
  if (shape2) {
    if (burnout > 0.3) {
      const apex2X = 100 - (valence - 0.5) * 30;
      const points2 = `${apex2X},${apexY} ${100 - halfBase},${baseY} ${100 + halfBase},${baseY}`;
      shape2.setAttribute('points', points2);
      shape2.setAttribute('opacity', Math.min(0.35, burnout * 0.5));
    } else {
      shape2.setAttribute('opacity', '0');
    }
  }

  // Color от named_state
  const color = STATE_COLORS[s.named_state] || '#3b82f6';
  shape.setAttribute('fill', color);
  if (shape2) shape2.setAttribute('fill', color);
  // Aura inherits через currentColor — set svg color; radius modulated by balance
  const aura = document.getElementById('cone-aura');
  if (aura) {
    aura.style.color = color;
    const balanceFactor = Math.min(1.5, Math.max(0.3, s.balance || 0.5));
    aura.setAttribute('r', (60 + balanceFactor * 35).toFixed(1));
  }
  // Center marker: y shifted by valence, x by agency
  const valenceY = 100 - (s.aux[0] - 0.5) * 60;
  const agencyX = 100 + (s.aux[1] - 0.5) * 40;
  const center = document.getElementById('cone-center');
  if (center) {
    center.setAttribute('cy', valenceY);
    center.setAttribute('cx', agencyX);
    center.setAttribute('fill', s.aux[0] > 0.5 ? '#e4e4e7' : '#a1a1aa');
  }

  const label = document.getElementById('cone-label');
  if (label) {
    label.textContent =
      `${s.named_state} · aperture ${aperture.toFixed(2)} · valence ${valence.toFixed(2)}`;
  }
  const meta = document.getElementById('cone-meta');
  if (meta) meta.textContent = `balance ${(s.balance || 0).toFixed(2)}`;
}

// ── W coupling heatmap ──────────────────────────────────────────────

const W_LABELS = [
  'gain', 'hyst', 'aper', 'plast', 'damp',
  'val', 'agen', 'burn',
  'br-c', 'hr-c', 'tp-c', 'br-s', 'hr-s', 'tp-s',
];

async function loadCouplings() {
  try {
    const r = await fetch('/api/couplings');
    const d = await r.json();
    renderWHeatmap(d.w || []);
  } catch (e) { console.error(e); }
}

function renderWHeatmap(W) {
  const cells = document.getElementById('w-cells');
  const labels = document.getElementById('w-labels');
  if (!cells || !W.length) return;
  const N = W.length;
  const M = 240;  // cell area size
  const offset = 30;  // label margin
  const cellSize = M / N;
  // Find max abs для normalization
  let maxAbs = 0.001;
  for (const row of W) for (const v of row) {
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  }
  let cellsHtml = '';
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const v = W[i][j];
      const ratio = Math.max(-1, Math.min(1, v / maxAbs));
      let color;
      if (Math.abs(ratio) < 0.05) {
        color = '#1a1f30';
      } else if (ratio > 0) {
        const a = Math.abs(ratio);
        color = `rgba(52, 211, 153, ${a.toFixed(2)})`;
      } else {
        const a = Math.abs(ratio);
        color = `rgba(248, 113, 113, ${a.toFixed(2)})`;
      }
      const x = offset + j * cellSize;
      const y = offset + i * cellSize;
      cellsHtml += `<rect class="w-cell" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${cellSize.toFixed(2)}" height="${cellSize.toFixed(2)}" fill="${color}"><title>${W_LABELS[i]}↔${W_LABELS[j]}: ${v.toFixed(3)}</title></rect>`;
    }
  }
  cells.innerHTML = cellsHtml;

  if (labels) {
    let labelsHtml = '';
    for (let i = 0; i < N; i++) {
      const cx = offset + i * cellSize + cellSize / 2;
      const cy = offset + i * cellSize + cellSize / 2;
      labelsHtml += `<text x="${(offset - 4).toFixed(1)}" y="${(cy + 3).toFixed(1)}" fill="#71717a" font-size="7" text-anchor="end">${W_LABELS[i]}</text>`;
      labelsHtml += `<text x="${cx.toFixed(1)}" y="${(offset - 4).toFixed(1)}" fill="#71717a" font-size="7" text-anchor="middle">${W_LABELS[i]}</text>`;
    }
    labels.innerHTML = labelsHtml;
  }
}

// ── Neurochem radar pentagon ────────────────────────────────────────

const CHEM_AXIS_NAMES_RADAR = ['DA', '5HT', 'NE', 'ACh', 'GABA'];

function renderNeurochemRadar(s) {
  const userPoly = document.getElementById('radar-user');
  if (!userPoly) return;
  const frame = document.getElementById('radar-frame');
  const mid = document.getElementById('radar-mid');
  const inner = document.getElementById('radar-inner');
  const priorPoly = document.getElementById('radar-prior');
  const labels = document.getElementById('radar-labels');

  const R = 90;  // outer radius
  const N = 5;
  function polyAt(values) {
    return values.map((v, i) => {
      const angle = -Math.PI / 2 + (2 * Math.PI / N) * i;
      const r = v * R;
      const x = Math.cos(angle) * r;
      const y = Math.sin(angle) * r;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
  }

  // Reference frames at 1.0, 0.5, 0.25
  frame.setAttribute('points', polyAt([1, 1, 1, 1, 1]));
  mid.setAttribute('points', polyAt([0.5, 0.5, 0.5, 0.5, 0.5]));
  inner.setAttribute('points', polyAt([0.25, 0.25, 0.25, 0.25, 0.25]));

  const user = (s.chem || []).slice(0, 5);
  userPoly.setAttribute('points', polyAt(user));

  // Posterior means from s.posteriors
  const post = s.posteriors || {};
  const priorVals = [
    post.gain?.mean ?? 0.5,
    post.hyst?.mean ?? 0.5,
    post.aperture?.mean ?? 0.5,
    post.plasticity?.mean ?? 0.5,
    post.damping?.mean ?? 0.5,
  ];
  priorPoly.setAttribute('points', polyAt(priorVals));

  // Labels at outer corners
  if (labels) {
    labels.innerHTML = CHEM_AXIS_NAMES_RADAR.map((name, i) => {
      const angle = -Math.PI / 2 + (2 * Math.PI / N) * i;
      const x = Math.cos(angle) * (R + 14);
      const y = Math.sin(angle) * (R + 14);
      return `<text x="${x.toFixed(1)}" y="${(y + 3).toFixed(1)}" fill="#a1a1aa" font-size="10" text-anchor="middle" font-weight="500">${name}</text>`;
    }).join('');
  }
}

const CHIP_TOOLTIPS = {
  named_state: {
    flow: 'flow — DA·NE high, 5HT·GABA low — sustained engagement',
    focus: 'focus — moderate-high activation, narrowed attention',
    stable: 'stable — baseline, no strong direction',
    explore: 'explore — high plasticity, low hyst, learning mode',
    overload: 'overload — too much activation, capacity exceeded',
    apathy: 'apathy — low activation, low arousal',
    burnout: 'burnout — depleted DA, high 5HT/GABA',
    insight: 'insight — pump/scout consolidation moment',
  },
  activity_zone: {
    rest: 'rest — chem sum < 1.8 (parasympathetic baseline)',
    light: 'light — chem sum 1.8-2.5 (normal awake)',
    active: 'active — chem sum 2.5-3.2 (engaged work)',
    intense: 'intense — chem sum > 3.2 (sustained high arousal)',
  },
  origin: {
    user_input: 'user_input — last update от chat message',
    sensor: 'sensor — last update от sensor reading',
    hrv: 'hrv — last update от HRV stream',
    autonomous: 'autonomous — last update от scout/pump/collapse',
    feedback: 'feedback — last update от user accept/reject',
    decay: 'decay — no input for >60s, drifting',
    init: 'init — system just started',
  },
};

function chipTooltip(category, value) {
  const tt = CHIP_TOOLTIPS[category];
  if (!tt) return value;
  return tt[value] || `${category}: ${value}`;
}

function renderChips(s) {
  const chips = [
    ['chip-named-state', 'named_state', s.named_state],
    ['chip-activity-zone', 'activity_zone', s.activity_zone],
    ['chip-origin', 'origin', s.origin],
    ['chip-horizon', 'horizon', s.horizon],
  ];
  for (const [id, category, value] of chips) {
    const el = document.getElementById(id);
    if (!el || value === undefined) continue;
    el.textContent = value;
    el.title = chipTooltip(category, value);
  }
}

function renderState(s) {
  document.getElementById('state-label').textContent =
    `tick ${s.tick} · ${s.named_state} · balance ${s.balance.toFixed(2)}`;

  renderChips(s);

  const hrvFlag = s.hrv_sim_enabled ? `· HRV ${s.hrv_buffer}` : '';
  document.getElementById('counts').textContent =
    `graph: ${s.graph_nodes} · phase mem: ${s.phase_memory} · dispatched: ${s.dispatcher_signals.committed_total} · cw active: ${s.counter_wave_active} ${hrvFlag}`;

  const hrvBtn = document.getElementById('hrv-sim-btn');
  if (hrvBtn) {
    hrvBtn.textContent = s.hrv_sim_enabled ? '■ HRV sim' : '▶ HRV sim';
    hrvBtn.classList.toggle('active', s.hrv_sim_enabled);
  }

  renderCone(s);
  renderNeurochemRadar(s);

  const chem = document.getElementById('chem-bars');
  if (chem) chem.innerHTML = CHEM_NAMES.map((n, i) => renderBar(n, s.chem[i], s.posteriors[n], '')).join('');

  const aux = document.getElementById('aux-bars');
  if (aux) aux.innerHTML = AUX_NAMES.map((n, i) => renderBar(n, s.aux[i], s.posteriors[n], 'aux')).join('');

  const flav = document.getElementById('flavor-text');
  if (flav) flav.textContent = s.flavor || '— (state neutral)';

  const evtList = document.getElementById('events-list');
  if (evtList) {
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
}

async function tick(n) {
  try {
    const r = await fetch('/api/tick', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({n}),
    });
    renderState(await r.json());
    const [trajR, seR] = await Promise.all([
      fetch('/api/trajectory?limit=200'),
      fetch('/api/sync-error'),
    ]);
    const traj = (await trajR.json()).trajectory || [];
    renderTrajectory(traj);
    renderSyncError(await seR.json());
    // Refresh per-tab content
    if (currentTab === 'wave') loadWave();
    if (currentTab === 'metrics') loadMetrics();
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

// ── Wave tab ─────────────────────────────────────────────────────────

const BODY_PHASE_NAMES = ['breath', 'hr', 'typing'];
const BODY_PHASE_COLORS = ['#22d3ee', '#f87171', '#a78bfa'];

async function loadWave() {
  try {
    const [stateR, thR, tlR, cR, wtR, mtR] = await Promise.all([
      fetch('/api/state'),
      fetch('/api/wave-thoughts?limit=30'),
      fetch('/api/timeline?limit=50'),
      fetch('/api/couplings'),
      fetch('/api/wave/thinking?top_k=5'),
      fetch('/api/memory/timeline?limit=80'),
    ]);
    const stateD = await stateR.json();
    renderCone(stateD);
    renderPhaseCoherence(stateD);
    lastEventsRaw = stateD.recent_events || [];
    renderWaveEvents();
    const th = (await thR.json()).thoughts || [];
    lastThoughtsRaw = th;
    renderThoughts(th);
    renderTimeline((await tlR.json()).timeline || []);
    const cD = await cR.json();
    renderWHeatmap(cD.w || []);
    renderWaveThinking(await wtR.json());
    const mtD = await mtR.json();
    lastMemoryTimeline = mtD.entries || [];
    renderMemoryTimeline();
  } catch (e) { console.error(e); }
}

let lastMemoryTimeline = [];
let memoryFilter = 'all';

function renderMemoryTimeline() {
  const list = document.getElementById('memory-timeline-list');
  const meta = document.getElementById('memory-timeline-meta');
  if (!list) return;
  let entries = lastMemoryTimeline;
  if (memoryFilter !== 'all') {
    entries = entries.filter(e => e.kind === memoryFilter || e.source === memoryFilter);
  }
  if (meta) {
    meta.textContent = `${entries.length} of ${lastMemoryTimeline.length} · newest first`;
  }
  list.innerHTML = '';
  if (!entries.length) {
    const li = document.createElement('li');
    li.className = 'muted';
    li.style.padding = '8px';
    li.textContent = 'no text-bound memory yet';
    list.appendChild(li);
    return;
  }
  for (const e of entries.slice(0, 80)) {
    const li = document.createElement('li');
    li.className = 'memory-row';
    const age = e.age_seconds;
    const ageStr = age < 60 ? `${Math.round(age)}s` :
                    age < 3600 ? `~${Math.round(age / 60)}m` :
                    age < 86400 ? `~${Math.round(age / 3600)}h` :
                    `~${Math.round(age / 86400)}d`;
    const srcCls = e.source === 'user_input' ? 'mem-src-user' :
                    e.source === 'stream' ? 'mem-src-stream' :
                    e.source === 'book' || e.source === 'pushkin' ? 'mem-src-book' : '';
    li.innerHTML = `
      <span class="memory-age">${ageStr}</span>
      <span class="memory-kind">${escapeHtml(e.kind || '?')}</span>
      <span class="memory-text">${escapeHtml(e.text)}</span>
      <span class="memory-source ${srcCls}">${escapeHtml(e.source || '')}</span>
    `;
    list.appendChild(li);
  }
}

function escapeHtml(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c =>
    ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function feedBookText() {
  const textEl = document.getElementById('book-text');
  const sourceEl = document.getElementById('book-source');
  const statusEl = document.getElementById('book-status');
  const text = (textEl?.value || '').trim();
  if (!text) { statusEl.textContent = '⚠ empty text'; return; }
  const source = (sourceEl?.value || '').trim() || 'book';
  statusEl.textContent = 'ingesting...';
  try {
    const r = await fetch('/api/book/feed', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, source}),
    });
    const d = await r.json();
    if (d.ok) {
      statusEl.textContent = `✓ ${d.count} фрагментов из «${d.source}»`;
      textEl.value = '';
      await refreshState();
    } else {
      statusEl.textContent = '⚠ ' + (d.error || 'failed');
    }
  } catch (e) {
    statusEl.textContent = '⚠ ' + e.message;
  }
}

function renderWaveThinking(d) {
  if (!d) return;
  const memSize = document.getElementById('thinking-mem-size');
  if (memSize) memSize.textContent = String(d.memory_size || 0);
  const matchesEl = document.getElementById('thinking-matches');
  if (matchesEl) {
    if (!d.matches || !d.matches.length) {
      matchesEl.innerHTML = '<div class="muted" style="padding:8px">(memory empty или no matches above floor)</div>';
    } else {
      matchesEl.innerHTML = d.matches.map(m => {
        const ageStr = m.age_seconds < 60
          ? `${m.age_seconds.toFixed(1)}s`
          : `${(m.age_seconds / 60).toFixed(1)}m`;
        const simPct = Math.max(0, Math.min(1, m.similarity)) * 100;
        return `
          <div class="resonance-row">
            <span class="resonance-sim">${m.similarity.toFixed(2)}</span>
            <div class="thinking-bar">
              <div class="thinking-bar-fill" style="width:${simPct.toFixed(0)}%"></div>
            </div>
            <span class="resonance-age">age ${ageStr}</span>
            <span class="resonance-context">tick ${m.stored_ts.toFixed(1)}</span>
          </div>`;
      }).join('');
    }
  }
  const textEl = document.getElementById('thinking-text-matches');
  if (textEl) {
    const tm = d.text_matches || [];
    if (!tm.length) {
      textEl.innerHTML = '<div class="muted" style="padding:8px">(нет text-bound resonance — попробуй feed text)</div>';
    } else {
      textEl.innerHTML = tm.map(m => {
        const ageStr = m.age_seconds < 60
          ? `${m.age_seconds.toFixed(1)}s`
          : `${(m.age_seconds / 60).toFixed(1)}m`;
        const simPct = Math.max(0, Math.min(1, m.similarity)) * 100;
        const src = m.source ? `[${escapeHtml(m.source)}]` : '';
        return `
          <div class="text-resonance-row">
            <span class="resonance-sim">${m.similarity.toFixed(2)}</span>
            <div class="text-resonance-content">
              <span class="resonance-text-content">«${escapeHtml(m.text)}»</span>
              <span class="resonance-meta">${src} age ${ageStr}</span>
            </div>
          </div>`;
      }).join('');
    }
  }
  const intvEl = document.getElementById('thinking-interventions');
  if (intvEl) {
    const intvs = d.recent_interventions || [];
    if (!intvs.length) {
      intvEl.innerHTML = '<div class="muted" style="padding:8px">(no recent interventions)</div>';
    } else {
      intvEl.innerHTML = intvs.slice().reverse().map(i => `
        <div class="intv-row">
          <span class="intv-kind">${escapeHtml(i.kind)}</span>
          <span class="intv-urgency">urg ${(i.urgency || 0).toFixed(2)}</span>
          <span class="intv-ts">t=${(i.ts || 0).toFixed(1)}</span>
        </div>`).join('');
    }
  }
}

function renderPhaseCoherence(s) {
  const dots = document.getElementById('phase-dots');
  const meanEl = document.getElementById('phase-mean');
  const Rlabel = document.getElementById('phase-R-label');
  const legend = document.getElementById('phase-legend');
  if (!dots) return;
  dots.innerHTML = '';
  const body = s.body || [];
  let sumX = 0, sumY = 0;
  for (let i = 0; i < body.length; i++) {
    const phi = body[i];
    const x = 90 * Math.cos(phi);
    const y = 90 * Math.sin(phi);
    const color = BODY_PHASE_COLORS[i] || '#fbbf24';
    dots.innerHTML += `<circle class="phase-dot" cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="6" fill="${color}" opacity="0.85"/>`;
    sumX += Math.cos(phi);
    sumY += Math.sin(phi);
  }
  const n = Math.max(1, body.length);
  const meanX = (sumX / n) * 90;
  const meanY = (sumY / n) * 90;
  // Prefer backend-computed R + D (more accurate, includes timewaves если used).
  // Fallback к local sin/cos computation on body alone.
  const R = (typeof s.coherence_R === 'number')
    ? s.coherence_R
    : Math.sqrt((sumX / n) ** 2 + (sumY / n) ** 2);
  const D = (typeof s.distinctness === 'number') ? s.distinctness : 0;
  meanEl.setAttribute('cx', meanX.toFixed(1));
  meanEl.setAttribute('cy', meanY.toFixed(1));
  Rlabel.textContent = `R=${R.toFixed(2)}`;
  document.getElementById('coh-meta').textContent =
    `R=${R.toFixed(2)} · D=${D.toFixed(2)}`;
  // Phase metric tiles
  const Rval = document.getElementById('phase-R-value');
  const Dval = document.getElementById('phase-D-value');
  if (Rval) Rval.textContent = R.toFixed(3);
  if (Dval) Dval.textContent = D.toFixed(3);
  // Legend
  legend.innerHTML = BODY_PHASE_NAMES.map((n, i) =>
    `<span class="legend-item"><span class="dot" style="background:${BODY_PHASE_COLORS[i]}"></span>${n}</span>`
  ).join('');
}

function renderWaveEvents() {
  const list = document.getElementById('events-list');
  const meta = document.getElementById('events-meta');
  if (!list) return;
  const filtered = eventFilter === 'all'
    ? lastEventsRaw
    : lastEventsRaw.filter(e => e.kind === eventFilter);
  meta.textContent = `(${filtered.length})`;
  list.innerHTML = '';
  if (!filtered.length) {
    list.innerHTML = '<li class="muted" style="padding:8px">(no events)</li>';
    return;
  }
  for (const e of filtered.slice().reverse()) {
    const li = document.createElement('li');
    li.className = `event event-${e.kind}`;
    let body = `<span>${e.kind}</span><span>t=${e.ts.toFixed(1)} · coh=${e.coherence.toFixed(2)}</span>`;
    // Recall events surface bound text from PhaseMemory snapshot
    if (e.kind === 'recall' && e.text) {
      const sim = e.similarity ? ` · sim ${Number(e.similarity).toFixed(2)}` : '';
      const src = e.source ? ` · ${escapeHtml(e.source)}` : '';
      body = `
        <div class="event-recall-body">
          <span class="recall-text">«${escapeHtml(e.text)}»</span>
          <span class="recall-meta">t=${e.ts.toFixed(1)} · coh=${e.coherence.toFixed(2)}${sim}${src}</span>
        </div>`;
    }
    li.innerHTML = body;
    list.appendChild(li);
  }
}

function renderThoughtsFiltered() {
  const filtered = thoughtFilter === 'all'
    ? lastThoughtsRaw
    : lastThoughtsRaw.filter(t => t.type === thoughtFilter);
  renderThoughts(filtered);
}

// ── Metrics tab ──────────────────────────────────────────────────────

async function loadMetrics() {
  try {
    const [mR, trajR] = await Promise.all([
      fetch('/api/metrics'),
      fetch('/api/trajectory?limit=200'),
    ]);
    const m = await mR.json();
    const traj = (await trajR.json()).trajectory || [];
    renderMetrics(m, traj);
  } catch (e) { console.error(e); }
}

function renderMetrics(m, traj) {
  // Sync error tiles
  const se = m.sync_error || {};
  const elF = document.getElementById('sync-F');
  const elPe = document.getElementById('sync-pe-mean');
  const elBal = document.getElementById('sync-balance');
  const elTick = document.getElementById('metrics-tick');
  if (elF) elF.textContent = typeof se.F === 'number' ? se.F.toFixed(3) : '—';
  if (elPe) elPe.textContent = typeof se.pe_mean === 'number' ? se.pe_mean.toFixed(3) : '—';
  if (elBal) elBal.textContent = typeof se.balance === 'number' ? se.balance.toFixed(3) : '—';
  if (elTick) elTick.textContent = m.tick_count;

  // V1 dashboard: memory size + last consolidation surface
  const elMem = document.getElementById('metrics-memory');
  if (elMem) elMem.textContent = typeof m.phase_memory_size === 'number' ? m.phase_memory_size : '—';
  const elLC = document.getElementById('metrics-last-collapse');
  const elLCMeta = document.getElementById('metrics-last-collapse-meta');
  if (elLC) {
    if (m.last_collapse && typeof m.last_collapse.age_seconds === 'number') {
      const age = m.last_collapse.age_seconds;
      const ageStr = age < 60 ? `${Math.round(age)}s` :
                      age < 3600 ? `~${Math.round(age / 60)}m` :
                      age < 86400 ? `~${Math.round(age / 3600)}h` :
                      `~${Math.round(age / 86400)}d`;
      elLC.textContent = `${ageStr} ago`;
      if (elLCMeta) {
        const s = m.last_collapse.summary || {};
        elLCMeta.textContent = s.new_synth_count != null
          ? `${s.new_synth_count} synth · thr=${(s.threshold || 0).toFixed(2)}`
          : '';
      }
    } else {
      elLC.textContent = 'never';
      if (elLCMeta) elLCMeta.textContent = '— run Collapse to consolidate';
    }
  }

  // F trend chart
  const fLine = document.getElementById('F-trend-line');
  if (fLine && traj.length) {
    const W = 400, H = 80;
    const Fvals = traj.map(p => p.F).filter(v => typeof v === 'number');
    if (Fvals.length) {
      const minF = Math.min(...Fvals);
      const maxF = Math.max(...Fvals);
      const range = Math.max(0.001, maxF - minF);
      const points = Fvals.map((v, i) => {
        const x = (i / Math.max(1, Fvals.length - 1)) * W;
        const y = H - ((v - minF) / range) * (H - 8) - 4;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(' ');
      fLine.setAttribute('points', points);
    }
  }

  // PE sparkline
  const peLine = document.getElementById('sync-pe-line');
  const pe = se.pe_recent || [];
  if (peLine && pe.length) {
    const W = 400, H = 44;
    const maxPe = Math.max(0.001, ...pe);
    const points = pe.map((v, i) => {
      const x = (i / Math.max(1, pe.length - 1)) * W;
      const y = H - (v / maxPe) * (H - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    peLine.setAttribute('points', points);
  }

  // Posteriors detail
  renderPosteriorsDetail(m.posteriors || {});

  // Goal/task stats
  renderStatTiles('goal-stats-content', formatGoalStats(m.goals || {}));
  renderStatTiles('task-stats-content', formatTaskStats(m.tasks_by_status || {}));

  // Interventions + dispatcher
  const intv = m.interventions_by_kind || {};
  const disp = m.dispatcher_stats || {};
  const rows = [
    ...Object.entries(intv).map(([k, v]) => [`intervention: ${k}`, v]),
    ['dispatcher committed', disp.committed_total || 0],
    ...Object.entries(disp.by_kind || {}).map(([k, v]) => [`  ${k}`, v]),
    ['graph nodes (live)', m.graph_size],
  ];
  renderStatTiles('intv-stats-content', rows);
}

function renderPosteriorsDetail(posteriors) {
  const root = document.getElementById('posteriors-detail');
  if (!root) return;
  root.innerHTML = '';
  for (const [name, p] of Object.entries(posteriors)) {
    const row = document.createElement('div');
    row.className = 'post-row';
    const ciW = (p.ci_upper - p.ci_lower) * 100;
    const ciL = p.ci_lower * 100;
    const meanPos = p.mean * 100;
    const priorPos = p.prior_mean * 100;
    row.innerHTML = `
      <span class="post-name">${name}</span>
      <div class="post-bar">
        <div class="post-bar-ci" style="left:${ciL.toFixed(1)}%; width:${ciW.toFixed(1)}%"></div>
        <div class="post-bar-prior" style="left:${priorPos.toFixed(1)}%"></div>
        <div class="post-bar-mean" style="left:${meanPos.toFixed(1)}%"></div>
      </div>
      <span class="post-numbers">μ=${p.mean.toFixed(2)} σ=${p.sigma.toFixed(2)}</span>
      <span class="post-evidence ${p.is_confident ? 'confident' : ''}">n=${p.evidence_count}</span>`;
    root.appendChild(row);
  }
}

function formatGoalStats(g) {
  const rows = [['Total', g.total || 0]];
  for (const [k, v] of Object.entries(g.by_status || {})) {
    rows.push([`  ${k}`, v]);
  }
  for (const [k, v] of Object.entries(g.by_kind || {})) {
    rows.push([`kind: ${k}`, v]);
  }
  rows.push(['Completion rate', (g.completion_rate || 0).toFixed(2)]);
  return rows;
}

function formatTaskStats(s) {
  const total = Object.values(s).reduce((a, b) => a + b, 0);
  const rows = [['Total', total]];
  for (const [k, v] of Object.entries(s)) {
    rows.push([`  ${k}`, v]);
  }
  return rows;
}

function renderStatTiles(elId, rows) {
  const root = document.getElementById(elId);
  if (!root) return;
  root.innerHTML = rows.map(([label, value]) =>
    `<div class="stat-tile"><span class="stat-label">${escapeHtml(label)}</span><span class="stat-value">${value}</span></div>`
  ).join('');
}

// ── Goals / Tasks / TaskTracker ──────────────────────────────────────

async function loadGoalsTasks() {
  try {
    const [goalsR, tasksR, curR, brR] = await Promise.all([
      fetch('/api/goals'),
      fetch('/api/tasks'),
      fetch('/api/activity/current'),
      fetch('/api/briefings?limit=6'),
    ]);
    const goals = (await goalsR.json()).goals || [];
    const tasks = (await tasksR.json()).tasks || [];
    const current = (await curR.json()).current || null;
    const briefings = (await brR.json()).briefings || [];
    goalsCache = goals;
    renderGoals(goals);
    renderTasks(tasks, goals);
    renderTaskTracker(current, tasks, goals);
    refreshTaskGoalSelector(goals);
    renderBriefings(briefings);
  } catch (e) { console.error(e); }
}

function renderBriefings(items) {
  const root = document.getElementById('briefings-list');
  if (!root) return;
  if (!items.length) {
    root.innerHTML = '<div class="muted" style="padding:8px">No briefings yet — trigger morning/evening manually или подожди circadian phase.</div>';
    return;
  }
  root.innerHTML = items.map(b => {
    const ts = (b.created_at || '').slice(0, 19).replace('T', ' ');
    const cs = b.context_summary || {};
    const summaryBits = [];
    if (cs.completed_tasks) summaryBits.push(`tasks ${cs.completed_tasks}`);
    if (cs.completed_goals) summaryBits.push(`goals ${cs.completed_goals}`);
    if (cs.autonomous_thoughts) summaryBits.push(`thoughts ${cs.autonomous_thoughts}`);
    if (cs.chat_count) summaryBits.push(`chats ${cs.chat_count}`);
    const summary = summaryBits.length ? '· ' + summaryBits.join(' · ') : '';
    return `
      <div class="briefing-card kind-${b.kind}">
        <div class="briefing-header">
          <span class="briefing-kind">${b.kind === 'morning' ? '☀ MORNING' : '🌙 EVENING'}</span>
          <span>${ts}</span>
        </div>
        <div class="briefing-text">${escapeHtml(b.text)}</div>
        ${summary ? `<div class="briefing-summary">${summary}</div>` : ''}
      </div>`;
  }).join('');
}

async function triggerBriefing(kind) {
  const status = document.getElementById('briefing-status');
  if (status) status.textContent = `generating ${kind}...`;
  try {
    const r = await fetch(`/api/briefings/${kind}`, {method: 'POST'});
    const d = await r.json();
    if (d.ok) {
      if (status) status.textContent = '✓ ' + kind + ' brief added';
    } else {
      if (status) status.textContent = '⚠ ' + (d.reason || d.error || 'failed');
    }
    await loadGoalsTasks();
  } catch (e) {
    if (status) status.textContent = '⚠ ' + e.message;
  }
}

function refreshTaskGoalSelector(goals) {
  const sel = document.getElementById('task-goal-select');
  if (!sel) return;
  const openGoals = goals.filter(g => g.status === 'open');
  sel.innerHTML = '<option value="">(no parent)</option>' +
    openGoals.map(g => `<option value="${g.id}">${escapeHtml(g.text).slice(0, 40)}</option>`).join('');
}

function renderGoals(goals) {
  const list = document.getElementById('goals-list');
  const meta = document.getElementById('goals-meta');
  if (!list) return;
  list.innerHTML = '';
  if (meta) meta.textContent = goals.length ? `(${goals.length})` : '';
  if (!goals.length) {
    list.innerHTML = '<li class="muted" style="padding:8px">(нет целей — добавьте через форму выше)</li>';
    return;
  }
  for (const g of goals) {
    const li = document.createElement('li');
    li.className = 'goal-item';
    const meta = [
      `<span class="status-tag ${g.status}">${g.status}</span>`,
      g.kind,
      g.category ? `· ${escapeHtml(g.category)}` : '',
      g.kind === 'recurring' && g.instances ? `· ${g.instances.length}×` : '',
      g.kind === 'constraint' && g.violations ? `· ${g.violations.length} viol` : '',
    ].filter(Boolean).join(' ');
    const actions = [];
    if (g.status === 'open') {
      if (g.kind === 'oneshot') {
        actions.push(`<button class="btn-positive" data-goal-action="complete" data-id="${g.id}">✓</button>`);
      } else if (g.kind === 'recurring') {
        actions.push(`<button data-goal-action="instance" data-id="${g.id}">⌒</button>`);
      } else if (g.kind === 'constraint') {
        actions.push(`<button data-goal-action="violation" data-id="${g.id}">⚠</button>`);
      }
      actions.push(`<button class="btn-danger" data-goal-action="abandon" data-id="${g.id}">✕</button>`);
    }
    li.innerHTML = `
      <div class="gt-text">
        <span class="gt-title">${escapeHtml(g.text)}</span>
        <span class="gt-meta">${meta}</span>
      </div>
      <div class="gt-actions">${actions.join('')}</div>`;
    list.appendChild(li);
  }
  list.querySelectorAll('[data-goal-action]').forEach(btn => {
    btn.addEventListener('click', () => handleGoalAction(
      btn.dataset.goalAction, parseInt(btn.dataset.id, 10),
    ));
  });
}

async function handleGoalAction(action, id) {
  try {
    let url, body = {};
    if (action === 'complete') url = `/api/goals/${id}/complete`;
    else if (action === 'abandon') url = `/api/goals/${id}/abandon`;
    else if (action === 'instance') url = `/api/goals/${id}/instance`;
    else if (action === 'violation') url = `/api/goals/${id}/violation`;
    else return;
    await fetch(url, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    await loadGoalsTasks();
  } catch (e) { console.error(e); }
}

function renderTasks(tasks, goals) {
  const list = document.getElementById('tasks-list');
  const meta = document.getElementById('tasks-meta');
  if (!list) return;
  list.innerHTML = '';
  if (meta) meta.textContent = tasks.length ? `(${tasks.length})` : '';
  if (!tasks.length) {
    list.innerHTML = '<li class="muted" style="padding:8px">(нет задач)</li>';
    return;
  }
  const goalById = new Map(goals.map(g => [g.id, g]));
  for (const t of tasks) {
    const li = document.createElement('li');
    li.className = 'task-item';
    const parentTexts = (t.parent_goal_ids || [])
      .map(gid => goalById.get(gid)?.text)
      .filter(Boolean)
      .map(s => s.slice(0, 30));
    const metaStr = [
      `<span class="status-tag ${t.status}">${t.status}</span>`,
      t.category ? `· ${escapeHtml(t.category)}` : '',
      parentTexts.length ? `· goal: ${escapeHtml(parentTexts.join(', '))}` : '',
      t.touched_today ? '· touched' : '',
    ].filter(Boolean).join(' ');
    const actions = [];
    const terminal = t.status === 'done' || t.status === 'abandoned';
    if (!terminal) {
      if (t.status !== 'in_progress') {
        actions.push(`<button data-task-action="start" data-id="${t.id}">▶</button>`);
      }
      actions.push(`<button class="btn-positive" data-task-action="complete" data-id="${t.id}">✓</button>`);
      if (t.status !== 'deferred') {
        actions.push(`<button data-task-action="defer" data-id="${t.id}">⏸</button>`);
      }
      actions.push(`<button class="btn-danger" data-task-action="abandon" data-id="${t.id}">✕</button>`);
    }
    li.innerHTML = `
      <div class="gt-text">
        <span class="gt-title">${escapeHtml(t.text)}</span>
        <span class="gt-meta">${metaStr}</span>
      </div>
      <div class="gt-actions">${actions.join('')}</div>`;
    list.appendChild(li);
  }
  list.querySelectorAll('[data-task-action]').forEach(btn => {
    btn.addEventListener('click', () => handleTaskAction(
      btn.dataset.taskAction, parseInt(btn.dataset.id, 10),
    ));
  });
}

async function handleTaskAction(action, id) {
  try {
    let url, method = 'POST', body = {};
    if (action === 'start') {
      url = '/api/activity/start';
      body = {task_id: id};
    } else if (action === 'complete') url = `/api/tasks/${id}/complete`;
    else if (action === 'defer') url = `/api/tasks/${id}/defer`;
    else if (action === 'abandon') url = `/api/tasks/${id}/abandon`;
    else return;
    await fetch(url, {
      method, headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    await loadGoalsTasks();
    await refreshState();  // substrate hook on complete updates posteriors
  } catch (e) { console.error(e); }
}

function renderTaskTracker(current, tasks, goals) {
  const cur = document.getElementById('tt-current');
  const actions = document.getElementById('tt-actions');
  const ctx = document.getElementById('tt-goal-context');
  if (!cur || !actions || !ctx) return;
  if (!current) {
    cur.textContent = 'Нет активной задачи. Нажми ▶ на задаче чтобы начать сессию.';
    cur.classList.add('empty');
    actions.innerHTML = '';
    ctx.textContent = '';
    return;
  }
  cur.textContent = '◊ ' + current.text;
  cur.classList.remove('empty');
  // Find linked task — to render parent goals
  const task = tasks.find(t => t.id === current.task_id);
  const goalById = new Map(goals.map(g => [g.id, g]));
  let goalText = '';
  if (task && task.parent_goal_ids && task.parent_goal_ids.length) {
    goalText = '↳ ' + task.parent_goal_ids
      .map(gid => goalById.get(gid)?.text)
      .filter(Boolean)
      .join(' · ');
  }
  ctx.textContent = goalText || '(no linked goals)';

  actions.innerHTML = `
    <button class="btn-positive gt-actions-large" id="tt-complete">✓ Complete</button>
    <button id="tt-next">→ Next</button>
    <button id="tt-pause">⏸ Pause</button>`;
  document.getElementById('tt-complete').addEventListener('click', async () => {
    if (!task) return;
    await fetch(`/api/tasks/${task.id}/complete`, {method: 'POST'});
    await loadGoalsTasks();
    await refreshState();
  });
  document.getElementById('tt-next').addEventListener('click', async () => {
    await fetch(`/api/activity/${current.id}/advance`, {method: 'POST'});
    await loadGoalsTasks();
    await refreshState();
  });
  document.getElementById('tt-pause').addEventListener('click', async () => {
    await fetch(`/api/activity/${current.id}/end`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({reason: 'paused'}),
    });
    await loadGoalsTasks();
  });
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
function _ensureSelectHasOption(sel, value) {
  if (!sel || !value) return;
  const exists = Array.from(sel.options).some(o => o.value === value);
  if (!exists) {
    const opt = document.createElement('option');
    opt.value = value; opt.textContent = value;
    sel.appendChild(opt);
  }
  sel.value = value;
}

async function loadConfig() {
  try {
    const r = await fetch('/api/config');
    const d = await r.json();
    document.getElementById('cfg-url').value = d.api_url || '';
    _ensureSelectHasOption(document.getElementById('cfg-model-select'), d.model || '');
    _ensureSelectHasOption(document.getElementById('cfg-embed-select'), d.embedding_model || '');
    document.getElementById('cfg-status').textContent = d.api_key_set ? '(key set)' : '(no key)';
    return d;
  } catch (e) { console.error(e); return null; }
}

async function loadLlmModels() {
  const url = document.getElementById('cfg-url').value.trim();
  const key = document.getElementById('cfg-key').value.trim();
  const status = document.getElementById('cfg-load-llm-status');
  const sel = document.getElementById('cfg-model-select');
  if (!url) { status.textContent = '⚠ URL required'; return; }
  status.textContent = 'loading...';
  try {
    const r = await fetch('/api/llm/models', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({api_url: url, api_key: key}),
    });
    const d = await r.json();
    if (!d.ok) { status.textContent = '⚠ ' + (d.error || 'failed'); return; }
    const prev = sel.value;
    sel.innerHTML = '<option value="">— pick —</option>';
    for (const m of d.models) {
      const opt = document.createElement('option');
      opt.value = m; opt.textContent = m;
      sel.appendChild(opt);
    }
    if (prev && d.models.includes(prev)) sel.value = prev;
    status.textContent = `✓ ${d.models.length} models`;
  } catch (e) {
    status.textContent = '⚠ ' + e.message;
  }
}

async function loadEmbedPresets() {
  const status = document.getElementById('cfg-load-embed-status');
  const sel = document.getElementById('cfg-embed-select');
  status.textContent = 'loading...';
  try {
    const r = await fetch('/api/embedding/models');
    const d = await r.json();
    const prev = sel.value;
    sel.innerHTML = '<option value="">— pick —</option>';
    for (const m of d.models) {
      const opt = document.createElement('option');
      opt.value = m; opt.textContent = m;
      sel.appendChild(opt);
    }
    if (prev && d.models.includes(prev)) sel.value = prev;
    status.textContent = `✓ ${d.models.length} presets`;
  } catch (e) {
    status.textContent = '⚠ ' + e.message;
  }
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
    model: document.getElementById('cfg-model-select').value,
    embedding_model: document.getElementById('cfg-embed-select').value,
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

// Manual controls removed (auto-tick runs continuously; sensor input via
// real BLE/sensor pipeline; scout/pump/collapse autonomous через DMN +
// circadian triggers). Existing endpoints stay для tests / dev.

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

const loadLlmBtn = document.getElementById('cfg-load-llm');
if (loadLlmBtn) loadLlmBtn.addEventListener('click', loadLlmModels);

const loadEmbedBtn = document.getElementById('cfg-load-embed');
if (loadEmbedBtn) loadEmbedBtn.addEventListener('click', loadEmbedPresets);

const bookFeedBtn = document.getElementById('book-feed-btn');
if (bookFeedBtn) bookFeedBtn.addEventListener('click', feedBookText);

// Background auto-tick lives на server (run.py starts daemon thread).
// UI просто polls /api/state каждые N ms к refresh display.

// Tab nav wiring
document.querySelectorAll('.tab').forEach(btn => {
  btn.addEventListener('click', () => selectTab(btn.dataset.tab));
});

// Event filter buttons
document.querySelectorAll('[data-filter]').forEach(btn => {
  btn.addEventListener('click', () => {
    eventFilter = btn.dataset.filter;
    document.querySelectorAll('[data-filter]').forEach(b =>
      b.classList.toggle('active', b.dataset.filter === eventFilter)
    );
    renderWaveEvents();
  });
});

// Thought filter buttons
document.querySelectorAll('[data-thought-filter]').forEach(btn => {
  btn.addEventListener('click', () => {
    thoughtFilter = btn.dataset.thoughtFilter;
    document.querySelectorAll('[data-thought-filter]').forEach(b =>
      b.classList.toggle('active', b.dataset.thoughtFilter === thoughtFilter)
    );
    renderThoughtsFiltered();
  });
});

// Memory timeline filter buttons (V1 dashboard parity)
document.querySelectorAll('[data-memory-filter]').forEach(btn => {
  btn.addEventListener('click', () => {
    memoryFilter = btn.dataset.memoryFilter;
    document.querySelectorAll('[data-memory-filter]').forEach(b =>
      b.classList.toggle('active', b.dataset.memoryFilter === memoryFilter)
    );
    renderMemoryTimeline();
  });
});

// Goal kind → polarity toggle
const goalKindSelect = document.getElementById('goal-kind-select');
if (goalKindSelect) {
  goalKindSelect.addEventListener('change', () => {
    const pol = document.getElementById('goal-polarity-select');
    if (goalKindSelect.value === 'constraint') pol.removeAttribute('hidden');
    else pol.setAttribute('hidden', '');
  });
}

// Goal add form
const goalAddForm = document.getElementById('goal-add-form');
if (goalAddForm) {
  goalAddForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('goal-input');
    const text = input.value.trim();
    if (!text) return;
    const kind = document.getElementById('goal-kind-select').value;
    const body = {text, kind};
    if (kind === 'constraint') {
      body.polarity = document.getElementById('goal-polarity-select').value;
    }
    const r = await fetch('/api/goals', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (d.ok) {
      input.value = '';
      await loadGoalsTasks();
    }
  });
}

// Briefings buttons
const briefingMorningBtn = document.getElementById('briefing-morning-btn');
if (briefingMorningBtn) {
  briefingMorningBtn.addEventListener('click', () => triggerBriefing('morning'));
}
const briefingEveningBtn = document.getElementById('briefing-evening-btn');
if (briefingEveningBtn) {
  briefingEveningBtn.addEventListener('click', () => triggerBriefing('evening'));
}

// Task add form
const taskAddForm = document.getElementById('task-add-form');
if (taskAddForm) {
  taskAddForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('task-input');
    const text = input.value.trim();
    if (!text) return;
    const goalId = document.getElementById('task-goal-select').value;
    const body = {text};
    if (goalId) body.parent_goal_ids = [parseInt(goalId, 10)];
    const r = await fetch('/api/tasks', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (d.ok) {
      input.value = '';
      await loadGoalsTasks();
    }
  });
}

loadChatHistory();
refreshState();
refreshLlmStatus();

// Poll state every 1s while background tick runs on server.
// Reflects continuous substrate evolution without manual ticks.
setInterval(() => {
  refreshState();
}, 1000);
