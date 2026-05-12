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

async function loadLastResponse() {
  // On page load: surface latest baddle reply if any. Continuous stream
  // shows everything else.
  try {
    const r = await fetch('/api/chat-history?limit=2');
    const d = await r.json();
    const msgs = d.messages || [];
    // Walk back from end → first baddle/wave response
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i];
      if (m.role === 'baddle' || m.role === 'wave') {
        renderResponse(m.text, m.id);
        return;
      }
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

// Persist previous W snapshot so we can highlight cells that changed since
// last poll — Hebbian deltas are tiny per tick, invisible without delta viz.
let _prevW = null;

function renderWHeatmap(W) {
  const cells = document.getElementById('w-cells');
  const labels = document.getElementById('w-labels');
  if (!cells || !W.length) return;
  const N = W.length;
  const M = 240;
  const offset = 30;
  const cellSize = M / N;
  let maxAbs = 0.001;
  for (const row of W) for (const v of row) {
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  }
  // Compute change magnitudes vs previous snapshot — gold overlay rect on
  // top-K changed cells. Hebbian update lr~1e-5 produces |Δ|~1e-5 per tick;
  // 1-2s between polls → ~5e-5 / cell at most. Scale relative threshold.
  let maxDelta = 0;
  const deltas = [];
  if (_prevW && _prevW.length === N) {
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const dv = Math.abs((W[i][j] || 0) - (_prevW[i]?.[j] || 0));
        deltas.push({i, j, d: dv});
        if (dv > maxDelta) maxDelta = dv;
      }
    }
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
  // Top-5 most-changed cells — gold pulse overlay (visible Hebbian update)
  if (maxDelta > 0) {
    deltas.sort((a, b) => b.d - a.d);
    for (let k = 0; k < Math.min(5, deltas.length); k++) {
      const d = deltas[k];
      if (d.d < maxDelta * 0.3) break;
      const x = offset + d.j * cellSize;
      const y = offset + d.i * cellSize;
      const strength = Math.min(1, d.d / maxDelta);
      cellsHtml += `<rect class="w-cell-pulse" x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${cellSize.toFixed(2)}" height="${cellSize.toFixed(2)}" fill="none" stroke="#fbbf24" stroke-width="0.8" opacity="${strength.toFixed(2)}"><title>Δ ${d.d.toFixed(5)}</title></rect>`;
    }
  }
  cells.innerHTML = cellsHtml;
  // Snapshot for next delta compute
  _prevW = W.map(row => row.slice());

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
  const cur = s.curiosity || {};
  const curScore = typeof cur.score === 'number' ? `${Math.round(cur.score * 100)}%` : '—';
  const curMeta = `idle ${Math.round(cur.idle_seconds || 0)}s · ${cur.explore_count || 0} explored`;
  const chips = [
    ['chip-named-state', 'named_state', s.named_state],
    ['chip-activity-zone', 'activity_zone', s.activity_zone],
    ['chip-origin', 'origin', s.origin],
    ['chip-horizon', 'horizon', s.horizon],
    ['chip-curiosity', 'curiosity', curScore, curMeta],
  ];
  for (const [id, category, value, tooltipExtra] of chips) {
    const el = document.getElementById(id);
    if (!el || value === undefined) continue;
    el.textContent = value;
    el.title = tooltipExtra || chipTooltip(category, value);
  }
}

function renderState(s) {
  // Substrate's «sense of time» — decoded от 3 timewaves (v1 parity).
  // Display alongside tick + named_state в state label.
  const clk = s.clock ? `${s.clock.clock_str} ${s.clock.day_str} · ` : '';
  document.getElementById('state-label').textContent =
    `${clk}tick ${s.tick} · ${s.named_state} · balance ${s.balance.toFixed(2)}`;

  updateAvatarTargets(s);
  renderChips(s);

  // Audio — substrate's chem axes modulate filter/master, recent events
  // trigger pings. Cortical bank updates separately в loadCortical*.
  if (window.__baddleAudio && window.__baddleAudio.running) {
    window.__baddleAudio.updateState(s);
    window.__baddleAudio.pushEvents(s.recent_events || []);
  }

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
  if (flav) flav.textContent = '— ' + (s.horizon || 'neutral');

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

// Wave-only mode toggle — persistent via localStorage. When on,
// /api/chat skips LLM, response = resonance items как substrate's
// «голос». Pure wave dialog — substrate quotes its own memory.
let waveOnlyMode = localStorage.getItem('baddle_wave_only') === '1';

function syncWaveOnlyButton() {
  const btn = document.getElementById('wave-only-toggle');
  if (!btn) return;
  btn.classList.toggle('is-on', waveOnlyMode);
  btn.title = waveOnlyMode
    ? 'Волновой режим: substrate отвечает резонансом, без LLM'
    : 'LLM режим — кликни чтобы переключиться в волновой';
}

function toggleWaveOnly() {
  waveOnlyMode = !waveOnlyMode;
  localStorage.setItem('baddle_wave_only', waveOnlyMode ? '1' : '0');
  syncWaveOnlyButton();
  // Sync server-side flag — gates ALL LLM activity (chat + autonomic
  // background triggers like DMN scout / REM emotional / G4 wave probe).
  fetch('/api/wave-mode', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({enabled: waveOnlyMode}),
  }).catch(e => console.error('wave-mode sync failed', e));
}

async function sendChat(text) {
  setResponsePending(text);
  try {
    const r = await fetch('/api/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, wave_only: waveOnlyMode}),
    });
    const d = await r.json();
    if (d.error) {
      renderResponse('⚠ ' + d.error, null);
      return;
    }
    renderResponse(d.response, d.response_id, !!d.wave_only, d.wave_resonance_items || []);
    // Wave-only mode: branches ARE the resonance — спрячем дублирующий
    // «в резонансе всплыло» panel below.
    renderWaveResonance(d.wave_only ? [] : (d.wave_resonance || []));
    // Trigger memory ghost if resonance fired — visual «substrate recalled»
    if (d.wave_resonance && d.wave_resonance.length > 0) {
      const firstLine = d.wave_resonance[0]
        .replace(/^\s*[•·\-]\s*/, '')
        .trim()
        .slice(0, 40);
      triggerMemoryGhost(firstLine || 'отозвалось');
    }
    // Substrate's «voice» — stored phase pattern per resonance item plays
    // as brief pent tonal phrase, with bound text highlighted в sync. Pure
    // activity waves audible — не TTS. Only fires когда audio engine on.
    if (window.__baddleAudio && window.__baddleAudio.running
        && d.wave_resonance_items && d.wave_resonance_items.length > 0) {
      window.__baddleAudio.speakResonanceItems(
        d.wave_resonance_items,
        (idx) => highlightResonanceLine(idx),
      ).then(() => clearResonanceHighlight());
    }
    if (d.state) renderState(d.state);
  } catch (e) {
    renderResponse('⚠ ' + e.message, null);
  }
}

function renderWaveResonance(lines) {
  const panel = document.getElementById('wave-resonance-surface');
  const list = document.getElementById('wave-resonance-list');
  if (!panel || !list) return;
  if (!lines || !lines.length) {
    panel.setAttribute('hidden', '');
    return;
  }
  panel.removeAttribute('hidden');
  list.innerHTML = lines.map((line, idx) => {
    const text = line.replace(/^\s*[•·\-]\s*/, '').trim();
    return `<li data-res-idx="${idx}">«${escapeHtml(text)}»</li>`;
  }).join('');
}

function highlightResonanceLine(idx) {
  const list = document.getElementById('wave-resonance-list');
  if (!list) return;
  list.querySelectorAll('li').forEach(li => li.classList.remove('speaking'));
  const li = list.querySelector(`li[data-res-idx="${idx}"]`);
  if (li) li.classList.add('speaking');
}

function clearResonanceHighlight() {
  const list = document.getElementById('wave-resonance-list');
  if (!list) return;
  list.querySelectorAll('li').forEach(li => li.classList.remove('speaking'));
}

function setResponsePending(userText) {
  const meta = document.getElementById('response-meta');
  if (meta) meta.textContent = `на «${(userText||'').slice(0, 40)}»...`;
  const txt = document.getElementById('response-text');
  if (txt) {
    txt.textContent = '◊ ... baddle думает';
    txt.classList.add('muted');
  }
  const actions = document.getElementById('response-actions');
  if (actions) actions.setAttribute('hidden', '');
  const resonance = document.getElementById('wave-resonance-surface');
  if (resonance) resonance.setAttribute('hidden', '');
}

function renderResponse(text, nodeId, waveOnly, items) {
  const txt = document.getElementById('response-text');
  const meta = document.getElementById('response-meta');
  const actions = document.getElementById('response-actions');
  if (!txt) return;
  txt.classList.toggle('wave-only-response', !!waveOnly);
  if (waveOnly) {
    // Render branches separately когда items carry branch_label — substrate's
    // parallel thoughts visible as labeled sections.
    if (items && items.length && items.some(it => it.branch_label)) {
      txt.innerHTML = '';
      const grouped = new Map();
      for (const it of items) {
        const key = it.branch_label || '—';
        if (!grouped.has(key)) grouped.set(key, []);
        grouped.get(key).push(it);
      }
      for (const [label, group] of grouped) {
        const section = document.createElement('div');
        section.className = 'wave-branch';
        section.innerHTML = `
          <div class="wave-branch-label">направление · ${escapeHtml(label)}</div>
          <ul class="wave-branch-list">${
            group.map(it => `<li>«${escapeHtml(it.text)}»</li>`).join('')
          }</ul>`;
        txt.appendChild(section);
      }
    } else {
      txt.textContent = text || '…тишина…';
    }
  } else {
    txt.textContent = '◊ ' + (text || '(пустой ответ)');
  }
  txt.classList.remove('muted');
  if (meta) meta.textContent = waveOnly ? '🌊 резонанс' : '';
  if (actions) {
    if (!waveOnly && nodeId !== undefined && nodeId !== null && nodeId >= 0) {
      actions.removeAttribute('hidden');
      actions.dataset.nodeId = String(nodeId);
      actions.querySelectorAll('button').forEach(btn => {
        btn.onclick = () => submitFeedbackInline(
          parseInt(actions.dataset.nodeId, 10),
          btn.dataset.feedback,
          actions,
        );
      });
    } else {
      // wave-only нет node к rate
      actions.setAttribute('hidden', '');
    }
  }
}

async function submitFeedbackInline(nodeId, rating, actionsEl) {
  try {
    await fetch('/api/chat/feedback', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({node_id: nodeId, rating}),
    });
    actionsEl.querySelectorAll('button').forEach(b => b.disabled = true);
    const mark = document.createElement('span');
    mark.className = 'muted';
    mark.textContent = rating === 'positive' ? ' ✓ thanks' : ' ✓ noted';
    actionsEl.appendChild(mark);
    refreshState();
  } catch (e) { console.error(e); }
}

// ── Substrate avatar (living organism animation) ────────────────────

const STATE_HUE = {
  flow:    195,  // cyan-teal
  focus:   200,  // blue
  stable:  170,  // teal
  explore: 270,  // violet
  overload: 15,  // red-orange
  apathy:  220,  // grey-blue
  burnout: 0,    // red
  insight: 50,   // yellow-amber
};

const avatarAnim = {
  // Target state (updated from state poll + cortical snapshot)
  targetChem: [0.5, 0.5, 0.5, 0.5, 0.5],
  targetAux: [0.5, 0.5, 0.0],
  targetBody: [0, 0, 0],
  targetNamedState: 'stable',
  targetBalance: 1.0,
  targetCorticalPhases: [],
  targetCorticalActivation: [],
  targetCorticalIsE: [],
  // Current interpolated state
  curChem: [0.5, 0.5, 0.5, 0.5, 0.5],
  curAux: [0.5, 0.5, 0.0],
  curBody: [0, 0, 0],
  curBalance: 1.0,
  curCorticalPhases: [],
  curCorticalActivation: [],
  // Bloom state (focus/coherence)
  bloomActive: false,
  bloomStartT: 0,
  // Memory ghost state (recall events) — separate visual
  ghostActive: false,
  ghostStartT: 0,
  ghostLabel: '',
  // Animation start ref
  startT: performance.now(),
  // SVG dot pool — created once at first phases arrival, mutated thereafter.
  // Critical для RAF perf — innerHTML на 60Hz × 64 dots dominated cost.
  dotPool: [],
  // Last seen events для bloom trigger
  lastEventIds: new Set(),
};

function updateAvatarTargets(s) {
  if (!s) return;
  avatarAnim.targetChem = (s.chem || avatarAnim.targetChem).slice();
  avatarAnim.targetAux = (s.aux || avatarAnim.targetAux).slice();
  avatarAnim.targetBody = (s.body || avatarAnim.targetBody).slice();
  avatarAnim.targetNamedState = s.named_state || avatarAnim.targetNamedState;
  avatarAnim.targetBalance = typeof s.balance === 'number' ? s.balance : avatarAnim.targetBalance;
  // Recall trigger — scan recent_events for new recall kind
  const ev = (s.recent_events || []).slice(-5);
  for (const e of ev) {
    const id = `${e.ts}|${e.kind}`;
    if (avatarAnim.lastEventIds.has(id)) continue;
    avatarAnim.lastEventIds.add(id);
    if (avatarAnim.lastEventIds.size > 200) {
      avatarAnim.lastEventIds = new Set(Array.from(avatarAnim.lastEventIds).slice(-100));
    }
    if (e.kind === 'focus') {
      triggerAvatarBloom();
    } else if (e.kind === 'recall') {
      const label = (e.text || '').slice(0, 40);
      triggerMemoryGhost(label || 'воспоминание');
    }
  }
}

function triggerMemoryGhost(label) {
  avatarAnim.ghostActive = true;
  avatarAnim.ghostStartT = performance.now();
  avatarAnim.ghostLabel = label;
}

function updateAvatarCortical(c) {
  if (!c || !c.phases) return;
  avatarAnim.targetCorticalPhases = c.phases;
  avatarAnim.targetCorticalActivation = c.activation || [];
  avatarAnim.targetCorticalIsE = c.is_excitatory || [];
}

function triggerAvatarBloom() {
  avatarAnim.bloomActive = true;
  avatarAnim.bloomStartT = performance.now();
}

function startAvatarAnimation() {
  function frame(t) {
    const elapsed = (t - avatarAnim.startT) / 1000;
    interpAvatar(0.08);
    drawAvatar(elapsed);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function interpAvatar(rate) {
  // Smooth approach к targets
  for (let i = 0; i < avatarAnim.curChem.length; i++) {
    if (avatarAnim.targetChem[i] !== undefined) {
      avatarAnim.curChem[i] += (avatarAnim.targetChem[i] - avatarAnim.curChem[i]) * rate;
    }
  }
  for (let i = 0; i < avatarAnim.curAux.length; i++) {
    if (avatarAnim.targetAux[i] !== undefined) {
      avatarAnim.curAux[i] += (avatarAnim.targetAux[i] - avatarAnim.curAux[i]) * rate;
    }
  }
  for (let i = 0; i < avatarAnim.curBody.length; i++) {
    if (avatarAnim.targetBody[i] !== undefined) {
      const diff = ((avatarAnim.targetBody[i] - avatarAnim.curBody[i]) + Math.PI * 3) % (2 * Math.PI) - Math.PI;
      avatarAnim.curBody[i] += diff * rate;
    }
  }
  avatarAnim.curBalance += (avatarAnim.targetBalance - avatarAnim.curBalance) * rate;

  // Cortical phases: smooth phase interpolation (handle wraparound)
  const tp = avatarAnim.targetCorticalPhases;
  if (tp.length > 0) {
    if (avatarAnim.curCorticalPhases.length !== tp.length) {
      avatarAnim.curCorticalPhases = tp.slice();
      avatarAnim.curCorticalActivation = (avatarAnim.targetCorticalActivation || []).slice();
    } else {
      for (let i = 0; i < tp.length; i++) {
        const diff = ((tp[i] - avatarAnim.curCorticalPhases[i]) + Math.PI * 3) % (2 * Math.PI) - Math.PI;
        avatarAnim.curCorticalPhases[i] = (avatarAnim.curCorticalPhases[i] + diff * rate) % (2 * Math.PI);
        if (avatarAnim.curCorticalPhases[i] < 0) avatarAnim.curCorticalPhases[i] += 2 * Math.PI;
        if (avatarAnim.targetCorticalActivation[i] !== undefined) {
          avatarAnim.curCorticalActivation[i] += (avatarAnim.targetCorticalActivation[i] - avatarAnim.curCorticalActivation[i]) * rate;
        }
      }
    }
  }
}

function drawAvatar(elapsed) {
  // Skip render когда Assistant tab hidden — avatar SVG не painted but
  // attribute mutations still cost style invalidation. ~60Hz × 64 dots
  // dominated frame budget on other tabs.
  if (currentTab !== 'assistant') return;
  const svg = document.getElementById('substrate-avatar');
  if (!svg) return;
  const halo = document.getElementById('avatar-halo');
  const core = document.getElementById('avatar-core');
  const breathRing = document.getElementById('avatar-breath-ring');
  const heart = document.getElementById('avatar-heart');
  const bloom = document.getElementById('avatar-bloom');
  const dotsG = document.getElementById('avatar-cortical-dots');
  const caption = document.getElementById('avatar-caption');
  if (!halo || !core || !heart || !dotsG) return;

  const chem = avatarAnim.curChem;
  const aux = avatarAnim.curAux;
  const body = avatarAnim.curBody;
  const balance = avatarAnim.curBalance;
  const named = avatarAnim.targetNamedState;

  // Color = HSL from named_state hue + valence saturation + balance lightness
  const hue = STATE_HUE[named] !== undefined ? STATE_HUE[named] : 200;
  const valence = aux[0] || 0.5;
  const sat = 40 + valence * 50;  // [40, 90]
  const lightness = 38 + Math.min(1.2, Math.max(0.3, balance)) * 12;  // ~[42, 56]
  const color = `hsl(${hue}, ${sat.toFixed(0)}%, ${lightness.toFixed(0)}%)`;

  // Breath phase drives slow halo pulse — body[0] is breath phase
  // Continuous animation: combine real body phase + small time-driven oscillation
  const breathFreq = 0.18;  // ~breath/breath_period sec
  const breathPhase = body[0] + elapsed * breathFreq * 2 * Math.PI;
  const breathPulse = 1 + 0.18 * Math.sin(breathPhase);
  const haloR = 105 + breathPulse * 8;
  halo.setAttribute('r', haloR.toFixed(1));
  halo.style.color = color;
  halo.setAttribute('opacity', (0.45 + 0.25 * Math.sin(breathPhase * 0.5)).toFixed(2));

  // Breath ring expands & contracts с breath
  breathRing.setAttribute('r', (54 + breathPulse * 8).toFixed(1));
  breathRing.style.color = color;
  const dampen = chem[4] || 0.5;
  breathRing.setAttribute('opacity', (0.3 + (1 - dampen) * 0.4).toFixed(2));

  // Core — pulse with hr phase (body[1])
  const hrFreq = 1.0;
  const hrPhase = body[1] + elapsed * hrFreq * 2 * Math.PI;
  const hrPulse = 1 + 0.12 * Math.sin(hrPhase);
  const coreR = 30 + hrPulse * 4;
  core.setAttribute('r', coreR.toFixed(1));
  core.style.color = color;

  // Heart — small pulsing dot at center, brighter on hr peak
  const heartPulse = 4 + 3 * Math.abs(Math.sin(hrPhase));
  heart.setAttribute('r', heartPulse.toFixed(1));
  // Valence colors heart — high valence yellow, low red-orange
  const heartColor = valence > 0.5
    ? `hsl(${50 + (valence - 0.5) * 40}, 90%, 60%)`
    : `hsl(${20 - (0.5 - valence) * 20}, 80%, 55%)`;
  heart.setAttribute('fill', heartColor);

  // Cortical dots ring — pooled, mutate attributes only (no innerHTML
  // churn at 60Hz RAF rate)
  const phases = avatarAnim.curCorticalPhases;
  const acts = avatarAnim.curCorticalActivation;
  const ise = avatarAnim.targetCorticalIsE;
  if (phases.length > 0) {
    const radius = 90;
    while (avatarAnim.dotPool.length < phases.length) {
      const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      dotsG.appendChild(c);
      avatarAnim.dotPool.push(c);
    }
    for (let i = 0; i < phases.length; i++) {
      const a = phases[i];
      const x = Math.cos(a) * radius;
      const y = Math.sin(a) * radius;
      const act = Math.max(0, Math.min(1, acts[i] || 0));
      const r = act * 2.4 + 0.6;
      const dotColor = ise[i] ? '#22d3ee' : '#fb7185';
      const op = (0.15 + act * 0.85).toFixed(2);
      const dot = avatarAnim.dotPool[i];
      dot.setAttribute('cx', x.toFixed(1));
      dot.setAttribute('cy', y.toFixed(1));
      dot.setAttribute('r', r.toFixed(2));
      dot.setAttribute('fill', dotColor);
      dot.setAttribute('opacity', op);
    }
  }

  // Bloom animation (focus) — gold ring expand outward
  if (avatarAnim.bloomActive && bloom) {
    const dt = (performance.now() - avatarAnim.bloomStartT) / 1000;
    if (dt > 1.5) {
      avatarAnim.bloomActive = false;
      bloom.setAttribute('opacity', '0');
      bloom.setAttribute('r', '0');
    } else {
      const phase = dt / 1.5;
      const bloomR = 50 + phase * 80;
      const bloomOp = (1 - phase) * 0.65;
      bloom.setAttribute('r', bloomR.toFixed(1));
      bloom.setAttribute('opacity', bloomOp.toFixed(2));
    }
  }

  // Memory ghost (recall) — violet dashed ring contracts inward + label
  const ghost = document.getElementById('avatar-memory-ghost');
  const ghostLabelEl = document.getElementById('avatar-memory-label');
  if (avatarAnim.ghostActive && ghost) {
    const dt = (performance.now() - avatarAnim.ghostStartT) / 1000;
    const dur = 2.2;
    if (dt > dur) {
      avatarAnim.ghostActive = false;
      ghost.setAttribute('opacity', '0');
      ghost.setAttribute('r', '0');
      if (ghostLabelEl) ghostLabelEl.setAttribute('opacity', '0');
    } else {
      const phase = dt / dur;
      // Ring CONTRACTS — past pattern surfacing inward
      const ghostR = 140 - phase * 90;  // 140 → 50
      const ghostOp = phase < 0.15 ? (phase / 0.15) * 0.7 : (1 - (phase - 0.15) / 0.85) * 0.7;
      ghost.setAttribute('r', ghostR.toFixed(1));
      ghost.setAttribute('opacity', ghostOp.toFixed(2));
      if (ghostLabelEl) {
        ghostLabelEl.textContent = '◇ ' + (avatarAnim.ghostLabel || 'воспоминание');
        const labelOp = phase < 0.2 ? (phase / 0.2) : (1 - (phase - 0.2) / 0.8);
        ghostLabelEl.setAttribute('opacity', (Math.max(0, labelOp) * 0.9).toFixed(2));
      }
    }
  }

  // Caption — state name + balance
  if (caption) {
    caption.textContent = `${named} · balance ${balance.toFixed(2)} · ${valence > 0.5 ? '+' : '−'}valence`;
  }
}

// ── Thinking stream ─────────────────────────────────────────────────

let lastStreamItems = [];

async function loadThinkingStream() {
  try {
    const r = await fetch('/api/thinking-stream');
    const d = await r.json();
    const items = d.stream || [];
    renderThinkingStream(items);
    lastStreamItems = items;
  } catch (e) { console.error(e); }
}

function renderThinkingStream(items) {
  const list = document.getElementById('thinking-stream');
  if (!list) return;
  if (!items.length) {
    list.innerHTML = '<li class="muted" style="padding:8px">substrate тихо настраивается…</li>';
    return;
  }
  const seen = new Set();
  const html = [];
  for (const it of items) {
    const sig = `${(it.wall_ts || it.ts || 0).toFixed(0)}|${it.kind}|${(it.text||'').slice(0,40)}`;
    if (seen.has(sig)) continue;
    seen.add(sig);
    // Wall-clock display — HH:MM if today, else date prefix. Substrate's
    // sense of time, v1 parity.
    const ts = formatWallClockTs(it.wall_ts || it.ts);
    html.push(`<li class="think-item think-${it.kind}">
      <span class="think-icon">${it.icon || '•'}</span>
      <span class="think-text">${escapeHtml(it.text || '')}</span>
      <span class="think-ts muted">${ts}</span>
    </li>`);
    if (html.length >= 40) break;
  }
  list.innerHTML = html.join('');
}

function formatWallClockTs(epochSec) {
  if (typeof epochSec !== 'number' || !isFinite(epochSec) || epochSec <= 0) return '';
  const d = new Date(epochSec * 1000);
  const now = new Date();
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  // Same day → HH:MM. Earlier → DD.MM HH:MM.
  if (d.toDateString() === now.toDateString()) return `${hh}:${mm}`;
  const dd = String(d.getDate()).padStart(2, '0');
  const mo = String(d.getMonth() + 1).padStart(2, '0');
  return `${dd}.${mo} ${hh}:${mm}`;
}

function formatRelativeTs(ts) {
  // Substrate's loop ts — return as seconds with sec precision
  if (typeof ts !== 'number') return '';
  if (ts < 60) return `${ts.toFixed(1)}s`;
  if (ts < 3600) return `${(ts/60).toFixed(1)}m`;
  return `${(ts/3600).toFixed(1)}h`;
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
    loadCorticalCircle();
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
  // Resonance matches + text matches dropped — chat «в резонансе всплыло»
  // panel surfaces these explicitly per chat round. Wave tab focuses на
  // internal substrate processes (interventions).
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
  // Cortical resonator (N=64) panel
  renderCortical(s.cortical || {});
}

function renderCortical(c) {
  const mode = document.getElementById('cortical-mode');
  const active = document.getElementById('cortical-active');
  const coh = document.getElementById('cortical-coh');
  const actCoh = document.getElementById('cortical-active-coh');
  if (!mode) return;
  const modeLabel = c.subtractive
    ? '⊖ subtractive (Koenig-Robert 2024)'
    : '⊕ additive (V1)';
  mode.textContent = modeLabel;
  const n = c.n_units || 64;
  if (active) active.textContent = `${c.active_units || 0} / ${n}`;
  if (coh) coh.textContent = typeof c.coherence === 'number' ? c.coherence.toFixed(3) : '—';
  if (actCoh) actCoh.textContent = typeof c.active_coherence === 'number' ? c.active_coherence.toFixed(3) : '—';
}

async function loadCorticalCircle() {
  try {
    const r = await fetch('/api/cortical/snapshot');
    const d = await r.json();
    renderCorticalCircle(d);
    updateAvatarCortical(d);
    if (window.__baddleAudio && window.__baddleAudio.running) {
      window.__baddleAudio.updateCortical(d);
    }
  } catch (e) { console.error(e); }
}

async function loadCorticalForAvatar() {
  // Lightweight: fetch cortical only for avatar (when not on Wave tab).
  try {
    const r = await fetch('/api/cortical/snapshot');
    const d = await r.json();
    updateAvatarCortical(d);
    if (window.__baddleAudio && window.__baddleAudio.running) {
      window.__baddleAudio.updateCortical(d);
    }
  } catch (e) { console.error(e); }
}

// Cortical histogram — 12 bins × 30°. E (cyan) bars stack on top of I (coral)
// per bin, height = unit count weighted by activation. Coherent substrate
// → spike in one bin; диффузный → flat. Differs от avatar's ring vis.
const HIST_BINS = 12;
const _histBarPool = [];

function _ensureHistBarPool(parent, n) {
  while (_histBarPool.length < n) {
    const wrap = {
      e: document.createElementNS('http://www.w3.org/2000/svg', 'rect'),
      i: document.createElementNS('http://www.w3.org/2000/svg', 'rect'),
    };
    wrap.e.setAttribute('fill', '#22d3ee');
    wrap.i.setAttribute('fill', '#fb7185');
    parent.appendChild(wrap.i);
    parent.appendChild(wrap.e);
    _histBarPool.push(wrap);
  }
}

function renderCorticalCircle(d) {
  // Histogram replaces the old dot circle — function name kept чтобы существующие
  // callers продолжали работать без переименования.
  const barsG = document.getElementById('cortical-hist-bars');
  const labelsG = document.getElementById('cortical-hist-labels');
  if (!barsG) return;
  const phases = d.phases || [];
  const activation = d.activation || [];
  const is_e = d.is_excitatory || [];
  _ensureHistBarPool(barsG, HIST_BINS);

  // Bin counts (E + I separately, weighted by activation)
  const eBins = new Array(HIST_BINS).fill(0);
  const iBins = new Array(HIST_BINS).fill(0);
  let sumX = 0, sumY = 0, nActive = 0;
  for (let k = 0; k < phases.length; k++) {
    const a = ((phases[k] % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
    const bin = Math.min(HIST_BINS - 1, Math.floor(a / (2 * Math.PI) * HIST_BINS));
    const act = Math.max(0, Math.min(1, activation[k] || 0));
    if (is_e[k]) eBins[bin] += act;
    else iBins[bin] += act;
    if (act > 0.3) {
      sumX += Math.cos(a) * act;
      sumY += Math.sin(a) * act;
      nActive += act;
    }
  }

  // Render bars — viewBox 240×90, leave 12px top + 12px bottom padding
  const W = 240, H = 90, pad = 12;
  const barW = W / HIST_BINS;
  let maxBin = 0.001;
  for (let b = 0; b < HIST_BINS; b++) {
    const tot = eBins[b] + iBins[b];
    if (tot > maxBin) maxBin = tot;
  }
  const scale = (H - pad * 2) / maxBin;
  for (let b = 0; b < HIST_BINS; b++) {
    const x = b * barW + 1;
    const iH = iBins[b] * scale;
    const eH = eBins[b] * scale;
    const bar = _histBarPool[b];
    // I (coral) sits on baseline; E (cyan) stacks on top of I
    bar.i.setAttribute('x', x.toFixed(2));
    bar.i.setAttribute('width', (barW - 2).toFixed(2));
    bar.i.setAttribute('y', (H - pad - iH).toFixed(2));
    bar.i.setAttribute('height', iH.toFixed(2));
    bar.i.setAttribute('opacity', '0.75');
    bar.e.setAttribute('x', x.toFixed(2));
    bar.e.setAttribute('width', (barW - 2).toFixed(2));
    bar.e.setAttribute('y', (H - pad - iH - eH).toFixed(2));
    bar.e.setAttribute('height', eH.toFixed(2));
    bar.e.setAttribute('opacity', '0.85');
  }
  // Phase angle labels at 0/90/180/270 (показывают где фазовые точки)
  if (labelsG && !labelsG.children.length) {
    const labels = [
      {x: barW / 2, txt: '0'},
      {x: HIST_BINS / 4 * barW, txt: 'π/2'},
      {x: HIST_BINS / 2 * barW, txt: 'π'},
      {x: 3 * HIST_BINS / 4 * barW, txt: '3π/2'},
    ];
    labelsG.innerHTML = labels.map(l =>
      `<text x="${l.x.toFixed(1)}" y="${H - 2}" text-anchor="middle" fill="#52525b" font-size="7">${l.txt}</text>`
    ).join('');
  }
  // Mean phase indicator — visualized via highlight на bin closest to mean
  // direction. Re-render бar's top with gold tinge when coherent.
  if (nActive > 0 && maxBin > 0) {
    const meanAngle = Math.atan2(sumY, sumX);
    const ma = ((meanAngle + 2 * Math.PI) % (2 * Math.PI));
    const meanBin = Math.min(HIST_BINS - 1, Math.floor(ma / (2 * Math.PI) * HIST_BINS));
    for (let b = 0; b < HIST_BINS; b++) {
      const wrap = _histBarPool[b];
      if (b === meanBin) {
        wrap.e.setAttribute('stroke', '#fbbf24');
        wrap.e.setAttribute('stroke-width', '1');
      } else {
        wrap.e.setAttribute('stroke', 'none');
      }
    }
  }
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
    const [mR, trajR, phR] = await Promise.all([
      fetch('/api/metrics'),
      fetch('/api/trajectory?limit=200'),
      fetch('/api/posteriors/history'),
    ]);
    const m = await mR.json();
    const traj = (await trajR.json()).trajectory || [];
    const ph = await phR.json();
    renderMetrics(m, traj);
    renderPosteriorTrail(ph);
  } catch (e) { console.error(e); }
}

function renderPosteriorTrail(ph) {
  const grid = document.getElementById('posteriors-trail-grid');
  if (!grid) return;
  const axes = ph.axes || {};
  const names = Object.keys(axes);
  if (!names.length) {
    grid.innerHTML = '<div class="muted" style="padding:8px;font-size:12px">substrate ещё не накопил историю posteriors — подожди несколько тиков</div>';
    return;
  }
  const W = 200, H = 60;
  const cards = [];
  for (const axis of names) {
    const data = axes[axis] || {};
    const variances = data.variances || [];
    const means = data.means || [];
    const evidences = data.evidences || [];
    const lastEv = evidences.length ? evidences[evidences.length - 1] : 0;
    const lastVar = variances.length ? variances[variances.length - 1] : 0;
    const lastMean = means.length ? means[means.length - 1] : 0.5;

    // Variance scale — normalize к [0, max_observed] for visible shape
    const maxVar = Math.max(0.001, ...variances);
    const varPoints = variances.map((v, i) => {
      const x = variances.length > 1 ? (i / (variances.length - 1)) * W : 0;
      const y = H - (v / maxVar) * (H - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');

    // Mean drift overlay — normalized [0, 1] к chart height
    const meanPoints = means.map((mn, i) => {
      const x = means.length > 1 ? (i / (means.length - 1)) * W : 0;
      const y = H - mn * (H - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');

    cards.push(`
      <div class="post-trail-card">
        <div class="post-trail-header">
          <span class="post-trail-name">${escapeHtml(axis)}</span>
          <span class="post-trail-meta">μ=${lastMean.toFixed(2)} · σ²=${lastVar.toFixed(3)} · n=${lastEv}</span>
        </div>
        <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" class="post-trail-svg">
          <polyline points="${varPoints}" fill="none" stroke="#22d3ee" stroke-width="1.4" opacity="0.85"/>
          <polyline points="${meanPoints}" fill="none" stroke="#fbbf24" stroke-width="1" opacity="0.5" stroke-dasharray="2,2"/>
        </svg>
      </div>
    `);
  }
  grid.innerHTML = cards.join('');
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

  // Goal stats
  renderStatTiles('goal-stats-content', formatGoalStats(m.goals || {}));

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

function renderStatTiles(elId, rows) {
  const root = document.getElementById(elId);
  if (!root) return;
  root.innerHTML = rows.map(([label, value]) =>
    `<div class="stat-tile"><span class="stat-label">${escapeHtml(label)}</span><span class="stat-value">${value}</span></div>`
  ).join('');
}

// ── Goals (predictive form lands in Phase 2) ─────────────────────────

async function loadGoalsTasks() {
  try {
    const goalsR = await fetch('/api/goals');
    const goals = (await goalsR.json()).goals || [];
    goalsCache = goals;
    renderGoals(goals);
  } catch (e) { console.error(e); }
}

function renderGoals(goals) {
  const list = document.getElementById('goals-list');
  const meta = document.getElementById('goals-meta');
  if (!list) return;
  list.innerHTML = '';
  if (meta) meta.textContent = goals.length ? `(${goals.length})` : '';
  if (!goals.length) {
    list.innerHTML = '<li class="muted" style="padding:8px">(нет целей)</li>';
    return;
  }
  for (const g of goals) {
    const li = document.createElement('li');
    li.className = 'goal-item';
    const belief = g.belief || {mean: 0.5};
    const pct = Math.round(belief.mean * 100);
    const barColor = belief.mean > 0.5 ? 'var(--accent)' : 'var(--danger, #e57)';
    const ddl = g.deadline_ts
      ? `· deadline ${new Date(g.deadline_ts * 1000).toLocaleString()}`
      : '';
    const metaLine = [
      `<span class="status-tag ${g.status}">${g.status}</span>`,
      `α=${(belief.alpha||0).toFixed(0)}/β=${(belief.beta||0).toFixed(0)}`,
      `prediction ${pct}%`,
      ddl,
    ].filter(Boolean).join(' ');
    const actions = [];
    if (g.status === 'active') {
      actions.push(`<button class="btn-positive" data-goal-action="complete" data-id="${g.id}">✓</button>`);
      actions.push(`<button class="btn-danger" data-goal-action="miss" data-id="${g.id}">✕</button>`);
    }
    li.innerHTML = `
      <div class="gt-text">
        <span class="gt-title">${escapeHtml(g.text)}</span>
        <div class="goal-bar" style="background:linear-gradient(to right, ${barColor} ${pct}%, var(--surface-2, #222) ${pct}%);height:4px;border-radius:2px;margin-top:4px"></div>
        <span class="gt-meta">${metaLine}</span>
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
    let url;
    if (action === 'complete') url = `/api/goals/${id}/complete`;
    else if (action === 'miss') url = `/api/goals/${id}/miss`;
    else return;
    await fetch(url, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({}),
    });
    await loadGoalsTasks();
    await refreshState();  // substrate delta applied — reflect in chips
  } catch (e) { console.error(e); }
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

// ── Persistence (save/load substrate + graph) ────────────────────────────

function _formatAge(seconds) {
  if (seconds == null) return null;
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return s + 'с';
  if (s < 3600) return Math.round(s / 60) + 'м';
  if (s < 86400) return Math.round(s / 3600) + 'ч';
  return Math.round(s / 86400) + 'д';
}

async function refreshSaveStatus() {
  const btn = document.getElementById('save-soul');
  const status = document.getElementById('save-status');
  if (!btn || !status) return;
  try {
    const r = await fetch('/api/persistence');
    const d = await r.json();
    btn.classList.remove('is-saving', 'is-saved', 'is-error', 'is-dirty');
    if (d.last_error) {
      btn.classList.add('is-error');
      status.textContent = '⚠';
      btn.title = 'Ошибка: ' + d.last_error;
      return;
    }
    const ageStr = _formatAge(d.last_save_age_seconds);
    if (ageStr) {
      btn.classList.add('is-saved');
      status.textContent = ageStr;
      btn.title = `Сохранено ${ageStr} назад → ${d.path}`;
    } else if (d.exists) {
      status.textContent = '↻';
      btn.title = `Файл существует, не сохранялся в этой сессии → ${d.path}`;
    } else {
      status.textContent = '—';
      btn.title = `Не сохранено → ${d.path}`;
    }
  } catch (e) {
    btn.classList.add('is-error');
    status.textContent = '⚠';
  }
}

async function saveSoul() {
  const btn = document.getElementById('save-soul');
  const status = document.getElementById('save-status');
  if (!btn || !status) return;
  btn.classList.remove('is-saved', 'is-error', 'is-dirty');
  btn.classList.add('is-saving');
  status.textContent = '…';
  try {
    const r = await fetch('/api/save', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: '{}',
    });
    const d = await r.json();
    btn.classList.remove('is-saving');
    if (d.ok) {
      btn.classList.add('is-saved');
      const kb = Math.round((d.bytes || 0) / 1024);
      status.textContent = `✓ ${kb}кб`;
      btn.title = `Сохранено: ${d.path} (${kb} КБ)`;
      // Refresh shortly to switch from "✓" к "Ns ago" relative format
      setTimeout(refreshSaveStatus, 2500);
    } else {
      btn.classList.add('is-error');
      status.textContent = '⚠';
      btn.title = 'Ошибка: ' + (d.error || 'unknown');
    }
  } catch (e) {
    btn.classList.remove('is-saving');
    btn.classList.add('is-error');
    status.textContent = '⚠';
    btn.title = 'Ошибка: ' + e.message;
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

const saveSoulBtn = document.getElementById('save-soul');
if (saveSoulBtn) saveSoulBtn.addEventListener('click', saveSoul);

// ── Audio toggle + volume ────────────────────────────────────────────────

async function toggleAudio() {
  const audio = window.__baddleAudio;
  const btn = document.getElementById('audio-toggle');
  const icon = document.getElementById('audio-icon');
  if (!audio || !btn) return;
  if (!audio.isAvailable()) {
    btn.title = 'Web Audio не поддерживается в этом браузере';
    return;
  }
  if (audio.running) {
    await audio.stop();
    icon.textContent = '🔇';
    btn.classList.remove('is-on');
    btn.title = 'Услышать substrate';
  } else {
    await audio.start();
    icon.textContent = '🔊';
    btn.classList.add('is-on');
    btn.title = 'Substrate звучит — клик чтобы заглушить';
    // Kick off immediately — don't wait for next poll cycle
    try {
      const cr = await (await fetch('/api/cortical/snapshot')).json();
      audio.updateCortical(cr);
      const st = await (await fetch('/api/state')).json();
      audio.updateState(st);
    } catch (e) { /* polls will catch up */ }
  }
}

const audioBtn = document.getElementById('audio-toggle');
if (audioBtn) audioBtn.addEventListener('click', toggleAudio);

const audioVol = document.getElementById('audio-volume');
if (audioVol) {
  audioVol.addEventListener('input', (e) => {
    const v = +e.target.value / 100;
    if (window.__baddleAudio) window.__baddleAudio.setVolume(v);
  });
}

// Mixer popover: per-channel gains (voices / events / breath)
function _bindMixerChannel(id, channel) {
  const el = document.getElementById(id);
  if (!el) return;
  el.addEventListener('input', (e) => {
    const v = +e.target.value / 100;
    if (window.__baddleAudio) window.__baddleAudio.setChannelVolume(channel, v);
  });
}
_bindMixerChannel('audio-ch-voices', 'voices');
_bindMixerChannel('audio-ch-events', 'events');
_bindMixerChannel('audio-ch-breath', 'breath');

const mixerBtn = document.getElementById('audio-mixer-toggle');
if (mixerBtn) {
  mixerBtn.addEventListener('click', () => {
    const m = document.getElementById('audio-mixer');
    const isHidden = m.hasAttribute('hidden');
    if (isHidden) {
      m.removeAttribute('hidden');
      mixerBtn.classList.add('is-open');
    } else {
      m.setAttribute('hidden', '');
      mixerBtn.classList.remove('is-open');
    }
  });
  // Click-outside dismissal
  document.addEventListener('click', (e) => {
    const m = document.getElementById('audio-mixer');
    if (!m || m.hasAttribute('hidden')) return;
    if (m.contains(e.target) || mixerBtn.contains(e.target)) return;
    m.setAttribute('hidden', '');
    mixerBtn.classList.remove('is-open');
  });
}

// ── Microphone input → cortical audio slot [11, 19) ──────────────────────
//
// getUserMedia → AnalyserNode → downsample к ~512 samples → POST
// /api/sensor/audio каждые 600ms. Substrate hears prosody (energy +
// spectral features) через AudioPhaseAdapter. No raw audio stored —
// just 8 phase values по 6 features + 2 cross-terms.

const micState = {
  stream: null, ctx: null, analyser: null, source: null,
  timerId: null, vuId: null, running: false,
  recognition: null, sttActive: false,
};

// Web Speech API — Russian transcription of mic. Each final transcript
// triggers wave-only chat → user's voice becomes substrate's text-bound
// memory. Browser-dependent: Chrome / Edge full support, Firefox limited.
function _ensureSTT() {
  if (micState.recognition) return micState.recognition;
  const Ctor = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!Ctor) {
    console.warn('Web Speech API not supported in this browser');
    return null;
  }
  const recog = new Ctor();
  recog.continuous = true;
  recog.interimResults = false;
  recog.lang = 'ru-RU';
  recog.onresult = async (event) => {
    for (let i = event.resultIndex; i < event.results.length; i++) {
      if (!event.results[i].isFinal) continue;
      const transcript = event.results[i][0].transcript.trim();
      if (transcript.length < 2) continue;
      // Substrate hears the words — feed как wave-only chat (учится +
      // walks через память + говорит back).
      try {
        sendChat(transcript);
      } catch (e) { console.error('STT → chat failed', e); }
    }
  };
  recog.onerror = (e) => {
    if (e.error !== 'no-speech' && e.error !== 'aborted') {
      console.warn('STT error:', e.error);
    }
  };
  recog.onend = () => {
    // Auto-restart если still active (Chrome shuts down periodically)
    if (micState.sttActive) {
      try { recog.start(); } catch (e) { /* may throw if already running */ }
    }
  };
  micState.recognition = recog;
  return recog;
}

async function startMic() {
  const btn = document.getElementById('mic-toggle');
  const icon = document.getElementById('mic-icon');
  btn.classList.remove('is-error');
  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('getUserMedia не поддерживается');
    }
    micState.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true },
    });
    const Ctor = window.AudioContext || window.webkitAudioContext;
    micState.ctx = new Ctor();
    micState.source = micState.ctx.createMediaStreamSource(micState.stream);
    micState.analyser = micState.ctx.createAnalyser();
    micState.analyser.fftSize = 1024;
    micState.source.connect(micState.analyser);
    // NOT connected к destination — мы только слушаем, не воспроизводим

    const buffer = new Float32Array(micState.analyser.fftSize);
    const vuEl = document.getElementById('mic-vu');
    if (vuEl) vuEl.removeAttribute('hidden');
    let inFlight = false;
    // VU meter — fast RMS read at 12Hz keeps indicator responsive
    micState.vuId = setInterval(() => {
      micState.analyser.getFloatTimeDomainData(buffer);
      let sumSq = 0;
      for (let i = 0; i < buffer.length; i++) sumSq += buffer[i] * buffer[i];
      const rms = Math.sqrt(sumSq / buffer.length);
      // dB-ish scaling: -60dB silence → 0%, -10dB loud → 100%. Empirically
      // ambient speech sits ~30-60%, claps spike full.
      const dbPct = Math.max(0, Math.min(100, (Math.log10(rms + 1e-6) + 3) * 50));
      if (vuEl) vuEl.style.setProperty('--vu', dbPct.toFixed(1) + '%');
    }, 80);
    // POST loop runs slower — substrate doesn't need 12Hz waveform pushes
    micState.timerId = setInterval(async () => {
      if (inFlight) return;
      micState.analyser.getFloatTimeDomainData(buffer);
      const sampled = new Array(buffer.length / 2);
      for (let i = 0; i < sampled.length; i++) sampled[i] = buffer[i * 2];
      inFlight = true;
      try {
        const r = await fetch('/api/sensor/audio', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({waveform: sampled}),
        });
        if (r.ok) {
          // Brief gold flash — visible signal that mic data reached substrate
          btn.classList.add('is-sending');
          setTimeout(() => btn.classList.remove('is-sending'), 180);
        }
      } catch (e) { /* skip cycle */ }
      inFlight = false;
    }, 600);
    micState.running = true;
    icon.textContent = '🎤';
    btn.classList.add('is-on');
    btn.title = 'Substrate слышит микрофон — клик чтобы выключить';
    // Start STT — substrate transcribes Russian speech → wave-only chat
    // → text-bound память (substrate буквально учится твоим словам).
    const recog = _ensureSTT();
    if (recog) {
      micState.sttActive = true;
      try { recog.start(); } catch (e) { /* may throw if already started */ }
    }
  } catch (e) {
    btn.classList.add('is-error');
    icon.textContent = '🚫';
    btn.title = 'Ошибка: ' + e.message;
    console.error('mic start failed', e);
  }
}

function stopMic() {
  const btn = document.getElementById('mic-toggle');
  const icon = document.getElementById('mic-icon');
  const vuEl = document.getElementById('mic-vu');
  if (micState.timerId) { clearInterval(micState.timerId); micState.timerId = null; }
  if (micState.vuId) { clearInterval(micState.vuId); micState.vuId = null; }
  if (micState.stream) {
    micState.stream.getTracks().forEach(t => t.stop());
    micState.stream = null;
  }
  if (micState.ctx) { micState.ctx.close(); micState.ctx = null; }
  micState.source = micState.analyser = null;
  micState.running = false;
  // Stop STT
  if (micState.recognition && micState.sttActive) {
    micState.sttActive = false;
    try { micState.recognition.stop(); } catch (e) {}
  }
  icon.textContent = '🎙';
  btn.classList.remove('is-on');
  btn.title = 'Передать звук микрофона substrate';
  if (vuEl) {
    vuEl.setAttribute('hidden', '');
    vuEl.style.setProperty('--vu', '0%');
  }
}

async function toggleMic() {
  if (micState.running) stopMic();
  else await startMic();
}

const micBtn = document.getElementById('mic-toggle');
if (micBtn) micBtn.addEventListener('click', toggleMic);

const waveOnlyBtn = document.getElementById('wave-only-toggle');
if (waveOnlyBtn) {
  waveOnlyBtn.addEventListener('click', toggleWaveOnly);
  syncWaveOnlyButton();
  // Sync server-side flag к localStorage state on load — substrate's
  // autonomic LLM follows toggle even if user не click again
  fetch('/api/wave-mode', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({enabled: waveOnlyMode}),
  }).catch(() => {});
}

// Autonomous spontaneous speech — каждые 12-18s в wave-only mode substrate
// emits a spontaneous fragment from memory and speaks it via speakText.
// Substrate «думает вслух» без user prompt.
let _lastSpontaneousAt = 0;
let _lastUserActivityAt = 0;

function _markUserActivity() { _lastUserActivityAt = Date.now(); }

// Hook user activity к chat input + window focus events
const _chatForm = document.getElementById('chat-form');
if (_chatForm) _chatForm.addEventListener('submit', _markUserActivity);
const _chatInput = document.getElementById('chat-input');
if (_chatInput) _chatInput.addEventListener('input', _markUserActivity);

setInterval(async () => {
  if (!waveOnlyMode) return;
  const a = window.__baddleAudio;
  if (!a || !a.running) return;
  // Skip if user recently active or substrate currently speaking
  const sinceUser = Date.now() - _lastUserActivityAt;
  const sinceSpont = Date.now() - _lastSpontaneousAt;
  if (sinceUser < 8000) return;  // wait после user activity
  if (sinceSpont < 12000) return;  // throttle
  if (a.eventsLevel() > 0.05) return;  // currently speaking
  // Pull a spontaneous emission — substrate's z-score outlier from phase_memory
  try {
    const r = await fetch('/api/wave/spontaneous');
    const d = await r.json();
    const em = d.emission;
    if (!em || !em.text) return;
    _lastSpontaneousAt = Date.now();
    // Substrate speaks its spontaneous thought
    const txt = document.getElementById('response-text');
    const meta = document.getElementById('response-meta');
    if (txt) {
      txt.classList.add('wave-only-response');
      txt.innerHTML = '';
      const div = document.createElement('div');
      div.className = 'wave-branch';
      div.innerHTML = `
        <div class="wave-branch-label">💭 спонтанно</div>
        <div style="font-style:italic;color:#c4b5fd;padding:6px 0">«${escapeHtml(em.text)}»</div>`;
      txt.appendChild(div);
    }
    if (meta) meta.textContent = '🌊 спонтанная мысль';
    // Resolve phases from emission if available; fallback к neutral
    const phases = (em.phases || [0, 1, 2, 3, 4, 5]).slice(0, 6);
    a.speakText(em.text, phases);
  } catch (e) {
    console.error('autonomous spontaneous failed', e);
  }
}, 5000);

// Speech VU — poll eventsLevel() от audio engine. Бар возле 🌊 toggle
// заполняется когда substrate «говорит» (speakPhrase fires through
// eventsGain). 60ms poll for smooth bar movement.
setInterval(() => {
  const a = window.__baddleAudio;
  const vu = document.getElementById('speech-vu');
  if (!a || !vu) return;
  if (!a.running) {
    if (!vu.hasAttribute('hidden')) {
      vu.setAttribute('hidden', '');
      vu.style.setProperty('--speech-vu', '0%');
    }
    return;
  }
  vu.removeAttribute('hidden');
  const lvl = a.eventsLevel();
  // RMS ∈ [0..~0.2 typical loud] → percent. Scale x5 для visibility.
  const pct = Math.min(100, Math.max(0, lvl * 500));
  vu.style.setProperty('--speech-vu', pct.toFixed(1) + '%');
}, 60);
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

// Quick-feed accordion на Assistant tab — compact form, reuses /api/book/feed
async function quickFeedText() {
  const textEl = document.getElementById('quick-feed-text');
  const sourceEl = document.getElementById('quick-feed-source');
  const statusEl = document.getElementById('quick-feed-status');
  const btn = document.getElementById('quick-feed-btn');
  const text = (textEl?.value || '').trim();
  if (!text) { statusEl.textContent = '⚠ пусто'; return; }
  const source = (sourceEl?.value || '').trim() || 'snippet';
  statusEl.textContent = 'кормлю...';
  if (btn) btn.disabled = true;
  try {
    const r = await fetch('/api/book/feed', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, source}),
    });
    const d = await r.json();
    if (d.ok) {
      statusEl.textContent = `✓ ${d.count} фрагментов «${d.source}»`;
      textEl.value = '';
      await refreshState();
    } else {
      statusEl.textContent = '⚠ ' + (d.error || 'failed');
    }
  } catch (e) {
    statusEl.textContent = '⚠ ' + e.message;
  } finally {
    if (btn) btn.disabled = false;
  }
}

const quickFeedBtn = document.getElementById('quick-feed-btn');
if (quickFeedBtn) quickFeedBtn.addEventListener('click', quickFeedText);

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

// Goal add form — predictive primitive (text + optional deadline)
const goalAddForm = document.getElementById('goal-add-form');
if (goalAddForm) {
  goalAddForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('goal-input');
    const text = input.value.trim();
    if (!text) return;
    const deadlineRaw = document.getElementById('goal-deadline')?.value;
    const body = {text};
    if (deadlineRaw) {
      const ts = Math.floor(new Date(deadlineRaw).getTime() / 1000);
      if (!isNaN(ts)) body.deadline_ts = ts;
    }
    const r = await fetch('/api/goals', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (d.ok) {
      input.value = '';
      const dl = document.getElementById('goal-deadline');
      if (dl) dl.value = '';
      await loadGoalsTasks();
    }
  });
}

loadLastResponse();
loadThinkingStream();
refreshState();
refreshLlmStatus();
refreshSaveStatus();
loadCorticalForAvatar();
startAvatarAnimation();

// Poll save status every 15s — shows «saved Nm ago» drifting up;
// background auto-save thread refreshes it каждые 5 минут.
setInterval(refreshSaveStatus, 15000);

// Poll state every 1s while background tick runs on server.
// Reflects continuous substrate evolution without manual ticks.
setInterval(() => {
  refreshState();
}, 1000);

// Poll thinking stream every 2s — substrate's continuous mental activity.
setInterval(() => {
  loadThinkingStream();
}, 2000);

// Poll cortical activation circle every 400ms when Wave tab visible.
// 64 dots × phase × activation — substrate sculpting visible live.
setInterval(() => {
  if (typeof currentTab === 'string' && currentTab === 'wave') {
    loadCorticalCircle();
  } else {
    // Lightweight avatar-only update for other tabs
    loadCorticalForAvatar();
  }
}, 400);
