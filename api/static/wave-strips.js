function _bandBalance(b) {
  if (b == null) return 'is-mid';
  if (b < 0.3) return 'is-depleted';
  if (b < 0.5) return 'is-low';
  if (b <= 1.5) return 'is-good';
  if (b <= 2.0) return 'is-high';
  return 'is-depleted';  // overactive — red
}
function _bandValence(v) {
  // v is centered (-0.5..+0.5)
  if (v == null) return 'is-mid';
  if (v < -0.2) return 'is-depleted';
  if (v < -0.05) return 'is-low';
  if (v <= 0.05) return 'is-mid';
  if (v <= 0.25) return 'is-good';
  return 'is-high';
}
function _bandCoherence(c) {
  if (c == null) return 'is-mid';
  if (c < 0.3) return 'is-depleted';   // scattered
  if (c < 0.5) return 'is-low';
  if (c < 0.75) return 'is-good';
  return 'is-high';                     // locked
}
function _renderStripStateChip(elId, label, value, bandClass) {
  const el = document.getElementById(elId);
  if (!el) return;
  // value can be number OR pre-formatted string (e.g. «>99» clipped)
  const txt = typeof value === 'number' ? value.toFixed(2) : String(value);
  el.textContent = `${label} ${txt}`;
  el.className = 'chip chip-state ' + bandClass;
}

function _capacityDotClass(v) {
  if (typeof v !== 'number') return '';
  if (v >= 0.75) return 'is-block';   // red — overload
  if (v >= 0.5)  return 'is-warn';    // yellow
  return 'is-ok';                      // green
}
function _renderCapacityDots(pressure) {
  const root = document.getElementById('chip-capacity');
  if (!root || !pressure) return;
  for (const cap of ['phys', 'affect', 'cogload']) {
    const dot = root.querySelector(`.cap-dot[data-cap="${cap}"]`);
    if (!dot) continue;
    const v = +pressure[cap] || 0;
    dot.className = 'cap-dot ' + _capacityDotClass(v);
    dot.setAttribute('title',
      `${cap} ${v.toFixed(2)} — ${v >= 0.75 ? 'overload' : v >= 0.5 ? 'depleted' : 'ok'}`);
  }
}

// ── Thinking stream ─────────────────────────────────────────────────

let _streamLastSig = '';

function _streamItemSig(it) {
  return `${(it.wall_ts || it.ts || 0).toFixed(0)}|${it.kind}|${(it.text || '').slice(0, 40)}`;
}

async function loadThinkingStream() {
  try {
    const r = await fetch('/api/thinking-stream');
    const d = await r.json();
    const items = d.stream || [];
    renderThinkingStream(items);
  } catch (e) { console.error(e); }
}

function renderThinkingStream(items) {
  const list = document.getElementById('thinking-stream');
  if (!list) return;
  if (!items.length) {
    if (_streamLastSig !== '__empty__') {
      list.innerHTML = '<li class="muted" style="padding:8px">substrate тихо настраивается…</li>';
      _streamLastSig = '__empty__';
    }
    return;
  }
  // Deduplicate by signature, cap к 40 items
  const seen = new Set();
  const filtered = [];
  for (const it of items) {
    const sig = _streamItemSig(it);
    if (seen.has(sig)) continue;
    seen.add(sig);
    filtered.push(it);
    if (filtered.length >= 40) break;
  }
  // Composite signature — only re-render when content actually changed.
  // Prevents flicker / DOM thrash on poll cycles where data is identical.
  const composite = filtered.map(_streamItemSig).join(';');
  if (composite === _streamLastSig) return;
  _streamLastSig = composite;
  list.innerHTML = filtered.map(it => {
    const ts = formatWallClockTs(it.wall_ts || it.ts);
    return `<li class="think-item think-${it.kind}">
      <span class="think-icon">${it.icon || '•'}</span>
      <span class="think-text">${escapeHtml(it.text || '')}</span>
      <span class="think-ts muted">${ts}</span>
    </li>`;
  }).join('');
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
    const [stateR, cR, mtR, conR] = await Promise.all([
      fetch('/api/state'),
      fetch('/api/couplings'),
      fetch('/api/memory/timeline?limit=80'),
      fetch('/api/memory/constellation'),
    ]);
    const stateD = await stateR.json();
    renderCone(stateD);
    renderRussell(stateD);
    renderPhaseCoherence(stateD);
    const cD = await cR.json();
    renderWHeatmap(cD.w || []);
    const mtD = await mtR.json();
    lastMemoryTimeline = mtD.entries || [];
    renderMemoryTimeline();
    const conD = await conR.json();
    renderConstellation(conD.points || []);
    loadCorticalCircle();
  } catch (e) { console.error(e); }
}

// ── Memory constellation — 2D PCA projection of text-bound phase memory ──
// Substrate's semantic landscape. Каждая точка = одна snapshot. Color от
// source (book/user/sentence/etc), radius от weight (reinforcement count),
// hover показывает text.
function renderConstellation(points) {
  const g = document.getElementById('constellation-points');
  const meta = document.getElementById('memory-constellation-meta');
  const hover = document.getElementById('constellation-hover');
  if (!g) return;
  if (meta) meta.textContent = `${points.length} entries · PCA 2D · hover для текста`;
  if (!points.length) {
    g.innerHTML = '<text x="0" y="0" text-anchor="middle" fill="#52525b" font-size="8">пусто — накорми книгой 📖</text>';
    return;
  }
  // Source → color. Distinct sources get sequentially assigned palette
  // entries — guarantees no collisions when ≤ palette.length sources.
  const knownColors = {
    'book': '#fbbf24',
    'user_message': '#6db3f2',
    'baddle_response': '#a78bfa',
    'stream': '#22d3ee',
    'sentence': '#c4b5fd',
    'snippet': '#fde047',
  };
  const palette = ['#34d399', '#f472b6', '#fb923c', '#facc15', '#ef4444', '#10b981', '#06b6d4', '#8b5cf6', '#eab308', '#f97316'];
  const sourceMap = {};
  let paletteIdx = 0;
  const srcColor = (src) => {
    if (knownColors[src]) return knownColors[src];
    if (!src) return '#71717a';
    if (sourceMap[src]) return sourceMap[src];
    const color = palette[paletteIdx % palette.length];
    sourceMap[src] = color;
    paletteIdx++;
    return color;
  };
  const scaledR = (w) => 1.2 + Math.log(Math.max(1, w)) * 1.5;
  const html = points.map((p, i) => {
    const r = scaledR(p.weight);
    const color = srcColor(p.source);
    // Scale [-1,1] coords к viewport ±100 (with small inset)
    const x = (p.x * 95).toFixed(1);
    const y = (p.y * 95).toFixed(1);
    const text = escapeHtml(p.text);
    return `<circle cx="${x}" cy="${y}" r="${r.toFixed(1)}" fill="${color}" opacity="0.7"
              data-text="${text}" data-source="${escapeHtml(p.source)}" data-weight="${p.weight}"/>`;
  }).join('');
  g.innerHTML = html;
  // Wire hover handlers — HTML overlay div below SVG
  g.querySelectorAll('circle').forEach(c => {
    c.addEventListener('mouseenter', () => {
      if (hover) {
        const t = c.dataset.text;
        const s = c.dataset.source;
        const w = c.dataset.weight;
        hover.textContent = `«${t}» · ${s} · ×${w}`;
        hover.classList.add('active');
      }
      c.setAttribute('opacity', '1');
      c.setAttribute('stroke', '#fff');
      c.setAttribute('stroke-width', '0.5');
    });
    c.addEventListener('mouseleave', () => {
      if (hover) {
        hover.textContent = 'наведи на точку';
        hover.classList.remove('active');
      }
      c.setAttribute('opacity', '0.7');
      c.setAttribute('stroke', 'none');
    });
  });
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
    const w = e.weight || 1;
    const wCls = w >= 5 ? 'memory-weight-strong' :
                 w >= 2 ? 'memory-weight-mid' : 'memory-weight-weak';
    li.innerHTML = `
      <span class="memory-age">${ageStr}</span>
      <span class="memory-weight ${wCls}" title="усиление через повторы">×${w.toFixed(0)}</span>
      <span class="memory-kind">${escapeHtml(e.kind || '?')}</span>
      <span class="memory-text">${escapeHtml(e.text)}</span>
      <span class="memory-source ${srcCls}">${escapeHtml(e.source || '')}</span>
    `;
    list.appendChild(li);
  }
}

