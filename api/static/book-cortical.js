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
  // Wave SPEED by channel (Igor 2026-07-17) — «осело» (slow) vs «движется» (thinking); слух/мышление/визуал
  // show WHAT moves and WHERE. flow = coherent but moving; settled = the thought dozrela.
  const ch = document.getElementById('cortical-channels');
  if (ch) {
    const chans = c.channels || {};
    const spd = typeof c.speed === 'number' ? c.speed.toFixed(2) : '—';
    const state = c.moving ? '⚡ движется' : '● осело';
    const parts = ['слух', 'мышление', 'визуал']
      .map(k => `${k} ${typeof chans[k] === 'number' ? chans[k].toFixed(1) : '—'}`);
    ch.textContent = `${state} (${spd}) · ` + parts.join(' · ');
  }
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

// ── Metrics tab ──────────────────────────────────────────────────────

