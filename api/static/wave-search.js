const _WAVE_CLUSTER_COLORS = {
  phase_memory: '#1abc9c',
  graph:        '#f1c40f',
  timewaves:    '#9b59b6',
};

function _waveClusterHashAngle(s) {
  let h = 0;
  const str = String(s || '');
  for (let i = 0; i < str.length; i++) {
    h = ((h << 5) - h) + str.charCodeAt(i);
    h |= 0;
  }
  return (Math.abs(h) % 10000) / 10000 * 2 * Math.PI;
}

let _wcSimRAF = null;       // ongoing simulation handle
let _wcNodes = [];          // simulation nodes (positions, velocities, item)
let _wcProbe = '';
let _wcCanvasMetrics = null;

async function runWaveCluster() {
  const probe = (document.getElementById('wave-cluster-probe').value || '').trim();
  const status = document.getElementById('wave-cluster-status');
  if (!probe) {
    status.textContent = 'нужен текст';
    return;
  }
  status.textContent = 'substrate резонирует…';
  let items = [];
  try {
    const r = await fetch(`/api/resonant?q=${encodeURIComponent(probe)}&top_k=18&min_similarity=0.3`);
    const d = await r.json();
    items = d.items || [];
  } catch (e) {
    status.textContent = 'ошибка запроса';
    return;
  }
  _wcProbe = probe;

  // Stop previous simulation
  if (_wcSimRAF !== null) { cancelAnimationFrame(_wcSimRAF); _wcSimRAF = null; }

  if (items.length === 0) {
    _wcNodes = [];
    _renderWaveClusterFrame(items, true);
    status.textContent = `«${probe}» — substrate ещё ничем не резонирует на это`;
    return;
  }

  const canvas = document.getElementById('wave-cluster-canvas');
  const W = canvas.width, H = canvas.height;
  const cx = W / 2, cy = H / 2;
  const Rmax = Math.min(W, H) * 0.42;
  const Rmin = 60;  // closest distance к probe — keep some breathing room
  const N = items.length;

  // Rank-based initial layout — guarantees unique radius per item, even
  // когда similarities are tightly clustered (e.g., all near 1.0).
  // Top-similarity item closest (rank 0); worst farthest (rank N-1).
  _wcNodes = items.map((it, i) => {
    const rank = i;  // items already ranked by similarity
    const targetR = Rmin + (rank / Math.max(1, N - 1)) * (Rmax - Rmin);
    const seed = (it.id !== undefined ? it.id : (it.text || '')) + '|' + i;
    const initAngle = _waveClusterHashAngle(seed);
    return {
      x: cx + targetR * Math.cos(initAngle),
      y: cy + targetR * Math.sin(initAngle),
      vx: 0, vy: 0,
      targetR,
      angleSeed: initAngle,
      item: it,
      sim: Math.max(0, Math.min(1, it.similarity || 0)),
    };
  });

  _wcCanvasMetrics = { cx, cy, W, H, Rmax, Rmin };

  // Force-directed simulation loop. Each frame:
  //   spring(к probe) — pulls toward targetR on a rank-stable radius
  //   coulomb(между items) — pushes items apart so labels don't overlap
  //   damping — settles motion within ~3 sec
  let frame = 0;
  const maxFrames = 240;  // ~4 sec @ 60fps — should settle well before then
  function simStep() {
    if (frame >= maxFrames) {
      _wcSimRAF = null;  // freeze
      _renderWaveClusterFrame(items, false);
      // Final status (sim finished naturally — not interrupted)
      const strong = items.filter(it => (it.similarity||0) > 0.7).length;
      const statusEl = document.getElementById('wave-cluster-status');
      if (statusEl && _wcProbe) {
        statusEl.textContent = `${items.length} resonant items · ${strong} strong · settled`;
      }
      return;
    }
    // Forces
    for (const n of _wcNodes) {
      // Spring toward target radius from probe (kept on its rank ring)
      const dx = n.x - cx, dy = n.y - cy;
      const r = Math.sqrt(dx * dx + dy * dy) || 1e-6;
      const radialDelta = n.targetR - r;
      const ux = dx / r, uy = dy / r;
      // Pull/push along radial axis (k_radial)
      const kRadial = 0.04;
      n.vx += -ux * radialDelta * -kRadial;
      n.vy += -uy * radialDelta * -kRadial;
      // Coulomb repulsion от other items
      for (const m of _wcNodes) {
        if (m === n) continue;
        const ddx = n.x - m.x, ddy = n.y - m.y;
        const d2 = ddx * ddx + ddy * ddy + 1e-3;
        const d = Math.sqrt(d2);
        const repel = 1800 / d2;  // tuned к spread ~50px between items
        n.vx += (ddx / d) * repel;
        n.vy += (ddy / d) * repel;
      }
    }
    // Damping + integrate
    for (const n of _wcNodes) {
      n.vx *= 0.82;
      n.vy *= 0.82;
      n.x += n.vx * 0.16;
      n.y += n.vy * 0.16;
      // Keep within canvas + min-distance к probe
      const dx = n.x - cx, dy = n.y - cy;
      const r = Math.sqrt(dx * dx + dy * dy);
      if (r < Rmin * 0.6) {
        const a = Math.atan2(dy, dx);
        n.x = cx + Rmin * 0.6 * Math.cos(a);
        n.y = cy + Rmin * 0.6 * Math.sin(a);
        n.vx *= 0.3; n.vy *= 0.3;
      }
      // Bounds
      n.x = Math.max(20, Math.min(W - 20, n.x));
      n.y = Math.max(20, Math.min(H - 20, n.y));
    }
    _renderWaveClusterFrame(items, false);
    frame++;
    _wcSimRAF = requestAnimationFrame(simStep);
  }
  _wcSimRAF = requestAnimationFrame(simStep);
  // Initial status — final set deterministically by simStep on finish.
  status.textContent = `${items.length} resonant items · ${items.filter(it => (it.similarity||0) > 0.7).length} strong · settling…`;
}

function _renderWaveClusterFrame(items, isEmpty) {
  const canvas = document.getElementById('wave-cluster-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const cx = W / 2, cy = H / 2;
  ctx.clearRect(0, 0, W, H);

  // Background — concentric guides
  ctx.strokeStyle = '#1a1f30';
  ctx.lineWidth = 0.5;
  for (const frac of [0.15, 0.28, 0.42]) {
    ctx.beginPath();
    ctx.arc(cx, cy, Math.min(W, H) * frac, 0, 2 * Math.PI);
    ctx.stroke();
  }

  if (isEmpty) {
    ctx.fillStyle = '#cfe2ff';
    ctx.font = '14px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(_wcProbe, cx, cy);
    return;
  }

  // Edges first (under dots)
  for (const n of _wcNodes) {
    const alpha = n.sim * 0.65 + 0.08;
    ctx.strokeStyle = `rgba(99, 160, 245, ${alpha})`;
    ctx.lineWidth = n.sim * 2.2 + 0.4;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(n.x, n.y);
    ctx.stroke();
  }

  // Items as colored dots с labels
  for (const n of _wcNodes) {
    const color = _WAVE_CLUSTER_COLORS[n.item.source] || '#9ab';
    const dotR = 5 + n.sim * 10;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(n.x, n.y, dotR, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.35)';
    ctx.lineWidth = 0.6;
    ctx.stroke();
    // Text snippet under dot
    const text = (n.item.text || n.item.kind || '').toString().slice(0, 36);
    ctx.fillStyle = '#cfe2ff';
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(text, n.x, n.y + dotR + 13);
    // Similarity % above dot
    ctx.fillStyle = color;
    ctx.font = '10px ui-monospace, monospace';
    ctx.fillText((n.sim * 100).toFixed(0) + '%', n.x, n.y - dotR - 4);
  }

  // Probe in center on top
  ctx.fillStyle = '#fff';
  ctx.beginPath();
  ctx.arc(cx, cy, 10, 0, 2 * Math.PI);
  ctx.fill();
  ctx.strokeStyle = 'rgba(255,255,255,0.5)';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(cx, cy, 18, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.fillStyle = '#fff';
  ctx.font = 'bold 14px ui-monospace, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(_wcProbe, cx, cy + 36);
}

// Wire UI
const _wcGoBtn = document.getElementById('wave-cluster-go');
if (_wcGoBtn) _wcGoBtn.addEventListener('click', runWaveCluster);
const _wcInput = document.getElementById('wave-cluster-probe');
if (_wcInput) _wcInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') runWaveCluster();
});

// Узлы можно таскать (Igor #5). Map screen→canvas coords, grab nearest node.
(() => {
  const cv = document.getElementById('wave-cluster-canvas');
  if (!cv) return;
  let drag = null;
  const pos = (e) => {
    const r = cv.getBoundingClientRect();
    return { x: (e.clientX - r.left) * (cv.width / r.width),
             y: (e.clientY - r.top) * (cv.height / r.height) };
  };
  cv.addEventListener('mousedown', (e) => {
    const p = pos(e);
    let best = null, bestD = 1e9;
    for (const n of _wcNodes) {
      const d = Math.hypot(n.x - p.x, n.y - p.y);
      if (d < bestD) { bestD = d; best = n; }
    }
    if (best && bestD < 28) { drag = best; cv.style.cursor = 'grabbing'; }
  });
  window.addEventListener('mousemove', (e) => {
    if (!drag) return;
    const p = pos(e);
    drag.x = p.x; drag.y = p.y; drag.vx = 0; drag.vy = 0;
    if (_wcSimRAF === null) _renderWaveClusterFrame([], false);  // re-render если sim застыл
  });
  window.addEventListener('mouseup', () => {
    if (drag) { drag = null; cv.style.cursor = 'grab'; }
  });
})();

// ── Probe-set validation diagnostic ────────────────────────────────────
// Runs canonical probes against /api/validate_resonance, renders table:
// probe · hits · top-1 sim · top-K snippets. Substrate's «coverage» в
// semantic space visible at glance.

async function runProbeValidation() {
  const status = document.getElementById('probe-validate-status');
  const wrap = document.getElementById('probe-validate-results');
  status.textContent = 'Substrate отвечает на 8 probes...';
  wrap.style.display = 'block';
  wrap.innerHTML = '<div class="muted" style="padding:8px">Querying…</div>';
  try {
    const r = await fetch('/api/validate_resonance?top_k=5&min_similarity=0.3');
    const d = await r.json();
    const overall = d.overall || {};
    const probes = d.probes || [];
    const empty = overall.empty_probes || 0;
    const summary = `${overall.total_hits || 0} hits across ${overall.probe_count || 0} probes · ${empty} empty · phase_memory: ${overall.phase_memory_size || 0} · graph: ${overall.graph_node_count || 0}`;
    status.textContent = summary;
    const rows = probes.map(p => {
      const top = p.items && p.items[0];
      const topSim = top ? (top.similarity * 100).toFixed(0) + '%' : '—';
      const topText = top ? _escapeHtml((top.text || '').slice(0, 80)) : '<span class="muted">пусто</span>';
      const concept = _escapeHtml(p.concept || '');
      const itemList = (p.items || []).slice(0, 5).map(it => {
        const sim = (it.similarity * 100).toFixed(0);
        const txt = _escapeHtml((it.text || '').slice(0, 60));
        const src = _escapeHtml(it.source || '');
        return `<div style="padding:2px 0;font-size:10px"><span style="color:#63a0f5">${sim}%</span> <span class="muted">${src}</span> ${txt}</div>`;
      }).join('') || '<div class="muted" style="font-size:10px;padding:2px 0">нет hits</div>';
      return `<div style="padding:8px 4px;border-bottom:1px solid #1f2630">
        <div style="display:flex;gap:10px;align-items:center;font-size:12px;margin-bottom:4px">
          <strong style="color:#cfe2ff;min-width:80px">${_escapeHtml(p.probe)}</strong>
          <span class="muted" style="font-size:10px">${concept}</span>
          <span style="margin-left:auto;color:#63a0f5">${topSim}</span>
          <span class="muted" style="font-size:10px">${p.count} hits · ${p.above_70}@70%+</span>
        </div>
        <div style="padding-left:14px">${itemList}</div>
      </div>`;
    }).join('');
    wrap.innerHTML = rows || '<div class="muted" style="padding:8px">нет результатов</div>';
  } catch (e) {
    status.textContent = 'ошибка';
    wrap.innerHTML = '<div class="muted" style="padding:8px">request failed</div>';
  }
}

const _probeBtn = document.getElementById('probe-validate-btn');
if (_probeBtn) _probeBtn.addEventListener('click', runProbeValidation);

// ── Wave-search surface ────────────────────────────────────────────────
// Click any substrate chip (sync_regime / named_state / activity_zone /
// dominant_loop) → modal showing artifacts resonant с current state.
// Uses existing /api/resonant endpoint (probe = current phase signature
// when no `q` provided). «Дай мне всё что я был в этом mood».

async function openWaveSearch() {
  const modal = document.getElementById('wave-search-modal');
  if (!modal) return;
  modal.removeAttribute('hidden');
  const stateLabel = document.getElementById('wave-search-state-label');
  const body = document.getElementById('wave-search-body');
  body.innerHTML = '<div class="muted" style="padding:12px">Substrate ищет резонанс…</div>';
  // Show current state context — helps user understand «what mood we're querying»
  try {
    const s = await fetch('/api/state').then(r => r.json());
    const parts = [];
    if (s.named_state) parts.push(s.named_state);
    if (s.sync_regime) parts.push(s.sync_regime);
    if (s.activity_zone) parts.push(s.activity_zone);
    stateLabel.textContent = parts.join(' · ');
  } catch (e) { stateLabel.textContent = ''; }
  // Fetch resonant items — lower min_similarity so cold-start substrate
  // surfaces something even при empty memory
  try {
    const r = await fetch('/api/resonant?top_k=15&min_similarity=0.4');
    const d = await r.json();
    _renderWaveSearchItems(d.items || []);
  } catch (e) {
    body.innerHTML = '<div class="muted" style="padding:12px">Ошибка запроса</div>';
  }
}

function closeWaveSearch() {
  const modal = document.getElementById('wave-search-modal');
  if (modal) modal.setAttribute('hidden', '');
}

function _renderWaveSearchItems(items) {
  const body = document.getElementById('wave-search-body');
  if (!items || items.length === 0) {
    body.innerHTML = '<div class="muted" style="padding:12px">'
      + 'Пока тихо — substrate ещё не накопил резонирующих фрагментов '
      + 'в этом state. Попиши, скорми книгу — back в этом mood увидишь след.'
      + '</div>';
    return;
  }
  const rows = items.map(it => {
    const sim = ((it.similarity || 0) * 100).toFixed(0);
    const kind = it.kind || '';
    const source = it.source || '';
    const text = (it.text || it.content || '').toString().slice(0, 280);
    const ageDays = it.age_seconds ? (it.age_seconds / 86400).toFixed(1) + 'd' : '';
    return `<div style="padding:10px 4px;border-bottom:1px solid #1f2630">
      <div style="display:flex;gap:10px;align-items:center;margin-bottom:6px;font-size:11px">
        <span style="color:#63a0f5;font-weight:600">${sim}%</span>
        ${kind ? `<span class="muted">${kind}</span>` : ''}
        ${source ? `<span class="muted">·  ${source}</span>` : ''}
        ${ageDays ? `<span class="muted">·  ${ageDays}</span>` : ''}
      </div>
      <div style="font-size:13px;line-height:1.4;color:#cfe2ff">${_escapeHtml(text) || '<span class="muted">(нет текста)</span>'}</div>
    </div>`;
  }).join('');
  body.innerHTML = rows;
}

function _escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// Wire chip + close click handlers
['chip-sync-regime', 'chip-named-state', 'chip-activity-zone', 'chip-dominant-loop'].forEach(id => {
  const el = document.getElementById(id);
  if (el) {
    el.style.cursor = 'pointer';
    el.title = (el.title ? el.title + ' · ' : '') + 'клик: резонансный поиск';
    el.addEventListener('click', openWaveSearch);
  }
});
const _wsCloseBtn = document.getElementById('wave-search-close');
if (_wsCloseBtn) _wsCloseBtn.addEventListener('click', closeWaveSearch);
const _wsBackdrop = document.querySelector('#wave-search-modal .modal-backdrop');
if (_wsBackdrop) _wsBackdrop.addEventListener('click', closeWaveSearch);

