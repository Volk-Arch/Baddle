// ── Context Menu ──

// ── Keyboard shortcuts ──
document.addEventListener('keydown', function(e) {
  if (mode !== 'graph') return;
  // Don't intercept when typing in inputs
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;

  if ((e.ctrlKey || e.metaKey) && e.key === 'z') {
    e.preventDefault();
    graphUndo();
  } else if (e.key === 'Delete' || e.key === 'Backspace') {
    if (graphSelectedNode >= 0) {
      e.preventDefault();
      graphRemoveThought(graphSelectedNode);
      graphSelectedNode = -1;
      graphShowDetail(-1);
    }
  } else if (e.key === 'Escape') {
    graphDetailClose();
    graphHideContextMenu();
  }
});

function graphUpdateThoughtsList() {
  const div = document.getElementById('graph-thoughts');
  const nodes = graphData.nodes;
  if (!nodes.length) {
    div.innerHTML = '<span style="color:#b4b2ad;font-size:12px;">Thoughts will appear here...</span>';
    return;
  }
  const nodeCluster = new Array(nodes.length).fill(-1);
  const clusterColors = graphClusterColors;
  (graphData.clusters || []).forEach((cl, ci) => cl.forEach(idx => { nodeCluster[idx] = ci; }));

  // Sort indices by cluster (clustered first, then unclustered)
  const sorted = nodes.map((_, i) => i);
  sorted.sort((a, b) => {
    const ca = nodeCluster[a], cb = nodeCluster[b];
    if (ca === cb) return a - b;
    if (ca < 0) return 1;
    if (cb < 0) return -1;
    return ca - cb;
  });

  div.innerHTML = sorted.map(i => {
    const t = nodes[i].text;
    const nodeType = nodes[i].type || 'thought';
    const ci = nodeCluster[i];
    const dot = ci >= 0
      ? '<span style="color:' + clusterColors[ci % clusterColors.length] + '">&#9679;</span> '
      : '<span style="color:#64748b">&#9675;</span> ';
    const del = '<span onclick="event.stopPropagation();graphRemoveThought(' + i + ')" style="cursor:pointer;color:#64748b;margin-left:6px;font-size:12px" title="Remove">&times;</span>';
    let html = '<div data-thought-idx="' + i + '" onclick="graphSelectFromList(' + i + ')" '
      + 'class="mb-2 text-sm" style="display:flex;align-items:baseline;cursor:pointer;padding:2px 4px;border-radius:4px;color:#37352f" '
      + 'onmouseover="this.style.background=\'#e8f4fd\'" onmouseout="graphHighlightListItem(this,' + i + ')">'
      + '<span style="flex:1">' + dot + '<span style="color:#64748b;font-size:10px;margin-right:4px">#' + i + '</span>'
      + (nodeType !== 'thought' ? '<span style="color:' + ({hypothesis:'#a78bfa',evidence:'#06b6d4',fact:'#10b981',question:'#f59e0b',goal:'#f43f5e',action:'#f97316',outcome:'#22c55e',synthesis:'#8b5cf6'}[nodeType]||'#64748b') + ';font-size:9px;margin-right:3px">[' + nodeType[0].toUpperCase() + ']</span>' : '')
      + t + '</span>' + del + '</div>';

    // Subgoals display for goal nodes
    const subs = nodes[i].subgoals;
    if (nodeType === 'goal' && subs && subs.length > 0) {
      html += '<div style="padding-left:24px;margin-bottom:4px">';
      subs.forEach((si, idx) => {
        const sn = nodes[si];
        if (!sn) return;
        const conf = sn.confidence || 0.5;
        const done = conf >= 0.8;
        const icon = done ? '<span style="color:#10b981">&#10003;</span>' : '<span style="color:#9ca3af">&#9675;</span>';
        html += '<div style="font-size:11px;color:#64748b;padding:1px 0">'
          + icon + ' <span style="color:' + (done ? '#10b981' : '#37352f') + '">' + sn.text + '</span>'
          + '<span style="color:#9ca3af;font-size:9px;margin-left:4px">' + Math.round(conf * 100) + '%</span>'
          + '</div>';
      });
      html += '</div>';
    }
    return html;
  }).join('');
  // AutoSave after every graph mutation
  graphAutoSave();
}

function graphSelectFromList(idx) {
  graphSelectedNode = idx;
  graphRenderSvg();
  graphShowDetail(idx);
  graphHighlightClusterInList(idx);
  // Scroll node into view if needed
  if (graphNodePositions[idx]) {
    const p = graphNodePositions[idx];
    // TODO: could scroll SVG viewBox to node
  }
}

function graphHighlightClusterInList(idx) {
  const cl = (graphData.clusters || []).find(c => c.includes(idx));
  const div = document.getElementById('graph-thoughts');
  div.querySelectorAll('[data-thought-idx]').forEach(el => {
    const i = parseInt(el.dataset.thoughtIdx);
    if (i === idx) {
      el.style.background = '#e8f4fd';
    } else if (cl && cl.includes(i)) {
      el.style.background = '';
    } else {
      el.style.background = '';
    }
  });
}

function graphHighlightListItem(el, idx) {
  // On mouseout, restore cluster highlight if node is selected
  if (graphSelectedNode >= 0) {
    graphHighlightClusterInList(graphSelectedNode);
  } else {
    el.style.background = '';
  }
}

function graphGetParams() {
  const threshold = parseFloat(document.getElementById('graph-threshold').value) || 0.91;
  const lang = document.getElementById('lang-select').value;
  const temp = parseFloat(document.getElementById('graph-temp').value);
  const top_k = parseInt(document.getElementById('graph-topk').value) || 40;
  const seed = parseInt(document.getElementById('graph-seed').value);
  const maxtok_think = parseInt(document.getElementById('graph-maxtok-think').value) || 60;
  const maxtok_expand = parseInt(document.getElementById('graph-maxtok-expand').value) || 120;
  const maxtok_elaborate = parseInt(document.getElementById('graph-maxtok-elaborate').value) || 120;
  const novelty_threshold = parseFloat(document.getElementById('graph-novelty-threshold').value) || 0.92;
  return { threshold, lang, temp, top_k, seed, maxtok_think, maxtok_expand, maxtok_elaborate, novelty_threshold };
}

function graphToggleCollapsePanel() {
  const panel = document.getElementById('graph-collapse-panel');
  const isOpen = panel.style.display !== 'none';
  if (isOpen) { panel.style.display = 'none'; return; }

  const list = document.getElementById('graph-collapse-list');
  const clusters = graphData.clusters || [];
  let html = '';

  // Section 1: Manual selection (if any)
  if (graphManualCollapseMode && graphManualCollapseSet.size > 0) {
    const selCount = graphManualCollapseSet.size;
    // Capture indices now so button works even if set changes later
    const capturedIndices = JSON.stringify([...graphManualCollapseSet]);
    html += '<div style="margin-bottom:8px">'
      + '<div style="color:#facc15;font-size:10px;font-weight:bold;margin-bottom:4px">Selected (' + selCount + ')</div>'
      + '<button onclick="graphDoManualCollapseFrom(' + capturedIndices + ');document.getElementById(\'graph-collapse-panel\').style.display=\'none\'" '
      + 'class="px-3 py-1 bg-emerald-700 hover:bg-emerald-600 text-white text-xs rounded w-full">Collapse ' + selCount + ' selected \u2192 Studio</button>'
      + '</div>';
  }

  // Section 2: Auto-clusters
  if (clusters.length > 0) {
    html += '<div style="color:#10b981;font-size:10px;font-weight:bold;margin-bottom:4px">Clusters</div>';
    clusters.forEach((cl, ci) => {
      const color = graphClusterColors[ci % graphClusterColors.length];
      const texts = cl.slice(0, 3).map(i => graphData.nodes[i] ? '#' + i + ' ' + graphData.nodes[i].text.slice(0, 30) : '').join(', ');
      html += '<button onclick="graphCollapse(' + ci + ');document.getElementById(\'graph-collapse-panel\').style.display=\'none\'" '
        + 'style="display:block;width:100%;text-align:left;padding:4px 8px;margin-bottom:2px;background:' + color + '15;border:1px solid ' + color + '40;border-radius:4px;color:#37352f;font-size:11px;cursor:pointer" '
        + 'onmouseover="this.style.background=\'' + color + '30\'" onmouseout="this.style.background=\'' + color + '15\'">'
        + '<span style="color:' + color + ';font-weight:bold">Cluster ' + (ci+1) + '</span> (' + cl.length + ' nodes) '
        + '<span style="color:#64748b">' + texts + '...</span>'
        + '</button>';
    });
  }

  // No clusters and no selection
  if (!html) {
    html = '<div style="color:#64748b;font-size:11px">No clusters or selection. Use Select All or generate more thoughts.</div>';
  }

  list.innerHTML = html;
  panel.style.display = '';

  // Close on outside click
  setTimeout(() => document.addEventListener('click', function handler(e) {
    if (!panel.contains(e.target) && !e.target.closest('#graph-btn-collapse-main')) {
      panel.style.display = 'none';
      document.removeEventListener('click', handler);
    }
  }), 0);
}

function graphToggleManualSelect() {
  graphManualCollapseMode = !graphManualCollapseMode;
  graphManualCollapseSet.clear();
  const btn = document.getElementById('graph-btn-manual-select');
  const actions = document.getElementById('graph-selection-actions');
  if (graphManualCollapseMode) {
    btn.style.background = '#b45309';
    btn.textContent = 'Cancel';
  } else {
    btn.style.background = '';
    btn.textContent = 'Select';
    actions.style.display = 'none';
  }
  graphRenderSvg();
}

function graphSelectAll() {
  graphManualCollapseMode = true;
  graphManualCollapseSet.clear();
  (graphData.nodes || []).forEach((node, i) => {
    if (node.depth === -1) return; // skip topic roots
    graphManualCollapseSet.add(i);
  });
  const btn = document.getElementById('graph-btn-manual-select');
  btn.style.background = '#b45309';
  btn.textContent = '\u2702 Cancel';
  document.getElementById('graph-selection-actions').style.display = '';
  document.getElementById('graph-collapse-count').textContent = graphManualCollapseSet.size;
  graphRenderSvg();
}

// TD #8: graphSendToChat dropped вместе с Lab chat. Если понадобится снова —
// redirect к main chat (templates/index.html sub-tab) с pre-filled context.

async function graphDoManualCollapse() {
  if (graphManualCollapseSet.size < 2) { alert('Select at least 2 nodes'); return; }
  graphDoManualCollapseFrom([...graphManualCollapseSet]);
}

function graphDoManualCollapseFrom(cluster) {
  if (!cluster || cluster.length < 2) { alert('Select at least 2 nodes'); return; }
  const ideas = cluster.map(i => graphData.nodes[i]?.text).filter(Boolean);
  graphManualCollapseMode = false;
  graphManualCollapseSet.clear();
  document.getElementById('graph-btn-manual-select').style.background = '';
  document.getElementById('graph-btn-manual-select').textContent = '\u2702 Select';
  document.getElementById('graph-selection-actions').style.display = 'none';

  openStudio('collapse_preview', { ideas, cluster });
}

function graphToggleFlow() {
  graphFlowMode = !graphFlowMode;
  const btn = document.getElementById('graph-btn-flow');
  if (graphFlowMode) {
    btn.style.background = '#0369a1';
    btn.onmouseover = function() { this.style.background='#0284c7'; };
    btn.onmouseout = function() { this.style.background='#0369a1'; };
  } else {
    btn.style.background = '';
    btn.onmouseover = null;
    btn.onmouseout = null;
  }
  // Reset positions so layout recalculates from scratch
  graphNodePositions = [];
  graphDrawSvg();
}


function graphToggleLinkMode() {
  graphLinkMode = !graphLinkMode;
  const btn = document.getElementById('graph-btn-link');
  if (graphLinkMode) {
    btn.style.background = '#7c3aed';
    btn.onmouseover = function() { this.style.background='#6d28d9'; };
    btn.onmouseout = function() { this.style.background='#7c3aed'; };
  } else {
    btn.style.background = '';
    btn.onmouseover = null;
    btn.onmouseout = null;
    graphSelectedNode = -1;
    graphRenderSvg();
  }
}


let _recalcTimer = null;
async function graphRecalcEdges() {
  if (!graphData.nodes.length) return;
  clearTimeout(_recalcTimer);
  _recalcTimer = setTimeout(async () => {
    const r = await fetch('/graph/recalc', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ ...graphGetParams() })
    });
    const d = await r.json();
    if (d.error) return;
    graphUpdateView(d);
    graphUpdateCollapseButtons();
  }, 300);
}

async function graphNodeClick(i) {
  // Manual collapse mode — toggle selection
  if (graphManualCollapseMode) {
    const nodeDepth = (graphData.nodes[i] && graphData.nodes[i].depth);
    if (nodeDepth === -1) return;  // can't collapse topic root
    if (graphManualCollapseSet.has(i)) {
      graphManualCollapseSet.delete(i);
    } else {
      graphManualCollapseSet.add(i);
    }
    document.getElementById('graph-collapse-count').textContent = graphManualCollapseSet.size;
    graphRenderSvg();
    return;
  }
  // Pump mode: second click → find bridge
  if (_pumpSourceIdx >= 0 && _pumpSourceIdx !== i) {
    graphPumpTo(i);
    return;
  }
  if (!graphLinkMode || graphSelectedNode === -1 || graphSelectedNode === i) {
    // Select / deselect node
    graphSelectedNode = graphSelectedNode === i ? -1 : i;
    graphRenderSvg();
    graphShowDetail(graphSelectedNode);
    graphHighlightClusterInList(graphSelectedNode);
    return;
  }
  // Link mode: second click — toggle edge between selected and this node
  const a = graphSelectedNode;
  const b = i;
  graphSelectedNode = -1;
  graphShowDetail(-1);
  const r = await fetch('/graph/link', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ a, b, ...graphGetParams() })
  });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }
  graphSaveUndo();
  graphUpdateView(d);
}


async function graphThink() {
  const topic = document.getElementById('graph-topic').value.trim();
  if (!topic) return;
  const n = parseInt(document.getElementById('graph-n').value) || 6;

  const thinkBtn = document.getElementById('graph-btn-think-top') || document.getElementById('graph-btn-think');
  if (thinkBtn) { thinkBtn.disabled = true; thinkBtn.textContent = 'Thinking...'; }

  const r = await fetch('/graph/think', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ topic, n, existing: graphData.nodes, ...graphGetParams() })
  });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }

  graphSaveUndo();
  graphData = d;
  if (d.hub_nodes) d.hub_nodes.forEach(i => graphHubNodes.add(i));
  if (d.directed_edges) graphDirectedEdges = d.directed_edges;
  graphDrawSvg();
  graphUpdateThoughtsList();

  if (thinkBtn) { thinkBtn.disabled = false; thinkBtn.textContent = 'Think'; }

  graphUpdateCollapseButtons();
  document.getElementById('graph-actions-bar').style.display = '';
}

function graphUpdateCollapseButtons() {
  // Update badge and disabled state on Collapse button
  const badge = document.getElementById('graph-collapse-badge');
  const collapseBtn = document.getElementById('graph-btn-collapse-main');
  const clusters = graphData.clusters || [];
  const hasSelection = graphManualCollapseMode && graphManualCollapseSet.size > 0;
  if (clusters.length > 0 || hasSelection) {
    badge.textContent = hasSelection ? graphManualCollapseSet.size : clusters.length;
    badge.style.display = '';
    if (collapseBtn) { collapseBtn.disabled = false; collapseBtn.style.opacity = '1'; }
  } else {
    badge.style.display = 'none';
    if (collapseBtn) { collapseBtn.disabled = true; collapseBtn.style.opacity = '0.4'; }
  }
  // Keep hidden span for backward compat
  const span = document.getElementById('graph-collapse-btns');
  span.innerHTML = '';
}

function graphCollapse(clusterIdx) {
  const clusters = graphData.clusters || [];
  if (clusterIdx >= clusters.length) return;
  const cluster = clusters[clusterIdx];
  const ideas = cluster.map(i => graphData.nodes[i]?.text).filter(Boolean);
  openStudio('collapse_preview', { ideas, cluster });
}

async function graphAddThought() {
  const input = document.getElementById('graph-topic');
  const text = input.value.trim();
  if (!text) return;
  let addType = document.getElementById('graph-add-type').value;
  // If no goal exists yet and mode needs one, auto-set type to goal
  const hasGoal = graphData.nodes && graphData.nodes.some(n => n.type === 'goal');
  const currentMode = document.getElementById('graph-mode-select').value || 'free';
  const needsGoal = currentMode !== 'free' && currentMode !== 'scout';
  if (!hasGoal && needsGoal && addType === 'auto') addType = 'goal';
  const body = { text, node_type: addType, ...graphGetParams() };
  if (addType === 'goal') body.mode = document.getElementById('graph-mode-select').value || 'horizon';
  const r = await fetch('/graph/add', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }
  graphSaveUndo();
  graphUpdateView(d);
}

async function graphToGraphAdd() {
  const input = document.getElementById('graph-topic-top');
  const text = input ? input.value.trim() : '';
  if (!text) return;
  const r = await fetch('/graph/add', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ text, ...graphGetParams() })
  });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }
  graphSaveUndo();
  graphUpdateView(d);
}

async function graphRemoveThought(i) {
  const r = await fetch('/graph/remove', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ index: i, ...graphGetParams() })
  });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }
  graphSaveUndo();
  if (i < graphNodePositions.length) graphNodePositions.splice(i, 1);
  graphUpdateView(d);
}



  const node = graphData.nodes[idx];
  if (!node) return;
  const params = graphGetParams();
  const hp = await _getHorizonParams();
  if (hp.temperature) params.temp = hp.temperature;
  if (hp.top_k) params.top_k = hp.top_k;
  if (hp.novelty_threshold) params.novelty_threshold = hp.novelty_threshold;
  graphSaveUndo();
  const res = await fetch('/graph/think', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ topic: node.text, n: 5, source_idx: idx, existing: graphData.nodes, ...params })
  });
  const d = await res.json();
  if (!d.error) graphUpdateView(d);
}

// ── Pump (Накачка) ──
let _pumpSourceIdx = -1;

function graphPumpStart(idx) {
  _pumpSourceIdx = idx;
  const node = graphData.nodes[idx];
  // Visual hint
  const bar = document.getElementById('graph-actions-bar');
  if (bar) {
    let hint = document.getElementById('pump-hint');
    if (!hint) {
      hint = document.createElement('div');
      hint.id = 'pump-hint';
      hint.style.cssText = 'color:#f59e0b;font-size:12px;padding:4px 12px;background:#fff;border:1px solid #f59e0b;border-radius:4px;cursor:pointer;';
      hint.onclick = function() { _pumpSourceIdx = -1; this.remove(); };
      bar.prepend(hint);
    }
    hint.textContent = '🔗 Pump: click second node (click here to cancel) — source: #' + idx + ' ' + (node ? node.text.slice(0, 30) : '') + '...';
  }
}

async function graphPumpTo(targetIdx) {
  if (_pumpSourceIdx < 0 || _pumpSourceIdx === targetIdx) return;
  const sourceIdx = _pumpSourceIdx;
  _pumpSourceIdx = -1;
  const hint = document.getElementById('pump-hint');
  if (hint) hint.textContent = '🔗 Pump: searching...';

  try {
    const params = graphGetParams();
    const res = await fetch('/graph/pump', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ node_a: sourceIdx, node_b: targetIdx, max_iterations: 3, ...params })
    });
    const d = await res.json();

    if (hint) hint.remove();

    // Show result in detail panel
    const panel = document.getElementById('graph-detail');
    panel.style.display = '';
    const view = document.getElementById('graph-detail-view');

    if (d.error) {
      view.innerHTML = '<div style="color:#ef4444;font-weight:bold;margin-bottom:4px">🔗 Pump — no bridge found</div>'
        + '<div style="color:#9ca3af;font-size:12px">' + d.error + '</div>';
      return;
    }

    const bridges = d.all_bridges || [];
    let html = '<div style="color:#f59e0b;font-weight:bold;margin-bottom:8px">🔗 Pump — ' + bridges.length + ' bridges (verified)</div>';

    // Store bridges data for save access
    window._pumpBridges = bridges;
    window._pumpSource = sourceIdx;
    window._pumpTarget = targetIdx;

    bridges.forEach((b, i) => {
      const qualPct = ((b.quality || 0) * 100).toFixed(0);
      const leanStr = b.lean !== undefined ? (b.lean > 0.05 ? '→thesis' : b.lean < -0.05 ? '→anti' : '≈balanced') : '';
      const tensionStr = b.tension !== undefined ? (b.tension < 0.6 ? 'deep' : b.tension > 0.8 ? 'trivial' : 'moderate') : '';
      const qualColor = qualPct > 50 ? '#10b981' : qualPct > 30 ? '#f59e0b' : '#ef4444';

      html += '<div style="padding:8px;margin-bottom:6px;background:' + (i === 0 ? '#fef3c7' : '#f8fafc') + ';border-radius:4px;border:1px solid ' + (i === 0 ? '#f59e0b' : '#e2e8f0') + '">'
        + '<div style="color:#37352f;font-size:13px;font-weight:500;margin-bottom:4px">' + b.text + '</div>'
        + '<div style="color:#9ca3af;font-size:10px;margin-bottom:2px">'
        + '<span style="color:' + qualColor + ';font-weight:bold">quality=' + qualPct + '%</span>'
        + (leanStr ? ' · ' + leanStr : '')
        + (tensionStr ? ' · ' + tensionStr : '')
        + (b.dc_confidence ? ' · DC=' + (b.dc_confidence * 100).toFixed(0) + '%' : '')
        + '</div>';

      // Expandable thesis/antithesis
      if (b.thesis || b.antithesis) {
        html += '<div style="margin-bottom:4px">'
          + '<a style="color:#9ca3af;font-size:10px;cursor:pointer;text-decoration:underline" '
          + 'onclick="var d=this.nextElementSibling;d.style.display=d.style.display===\'none\'?\'block\':\'none\'">thesis / antithesis</a>'
          + '<div style="display:none;margin-top:4px;padding:6px;background:#f1f5f9;border-radius:4px;font-size:11px">';
        if (b.thesis) {
          html += '<div style="margin-bottom:4px"><span style="color:#10b981;font-weight:bold">FOR:</span> ' + b.thesis + '</div>';
        }
        if (b.antithesis) {
          html += '<div style="margin-bottom:4px"><span style="color:#ef4444;font-weight:bold">AGAINST:</span> ' + b.antithesis + '</div>';
        }
        if (b.neutral) {
          html += '<div><span style="color:#64748b;font-weight:bold">NEUTRAL:</span> ' + b.neutral + '</div>';
        }
        html += '</div></div>';
      }

      if (b.synthesis) {
        html += '<div style="color:#64748b;font-size:11px;margin-bottom:4px;font-style:italic">'
          + b.synthesis + '</div>';
      }

      html += '<div style="display:flex;gap:4px;margin-top:4px">'
        + '<button onclick="graphPumpSave(' + i + ', \'bridge\', this)" '
        + 'class="px-2 py-0.5 bg-emerald-700 hover:bg-emerald-600 text-white text-xs rounded" title="Save short bridge text">Save bridge</button>';
      if (b.synthesis) {
        html += '<button onclick="graphPumpSave(' + i + ', \'synthesis\', this)" '
          + 'class="px-2 py-0.5 bg-blue-700 hover:bg-blue-600 text-white text-xs rounded" title="Save full synthesis">Save synthesis</button>';
      }
      html += '</div></div>';
    });

    html += '<div style="color:#9ca3af;font-size:10px;margin-top:4px">Iterations: ' + d.iterations + ' · Clouds: A=' + (d.cloud_a||[]).length + ' B=' + (d.cloud_b||[]).length + '</div>';
    view.innerHTML = html;

  } catch(e) {
    if (hint) hint.remove();
    console.error('Pump error:', e);
  }
}

async function graphPumpSave(bridgeIdx, saveType, btnEl) {
  const bridges = window._pumpBridges;
  const sourceIdx = window._pumpSource;
  const targetIdx = window._pumpTarget;
  if (!bridges || bridgeIdx >= bridges.length) return;

  const b = bridges[bridgeIdx];
  const text = saveType === 'synthesis' ? b.synthesis : b.text;
  const confidence = b.quality || 0.5;

  const params = graphGetParams();
  graphSaveUndo();
  const r = await fetch('/graph/add', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ text: text, node_type: 'hypothesis', ...params })
  });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }
  graphUpdateView(d);
  const newIdx = graphData.nodes.length - 1;
  // Set confidence
  await fetch('/graph/confidence', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ index: newIdx, value: confidence })
  }).catch(() => {});
  // Link to both source nodes
  await fetch('/graph/link', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ a: newIdx, b: sourceIdx, ...params })
  }).then(r => r.json()).then(d2 => { if (!d2.error) graphUpdateView(d2); }).catch(() => {});
  await fetch('/graph/link', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ a: newIdx, b: targetIdx, ...params })
  }).then(r => r.json()).then(d2 => { if (!d2.error) graphUpdateView(d2); }).catch(() => {});

  // Mark saved visually but keep panel open
  if (btnEl) {
    btnEl.textContent = 'Saved ✓';
    btnEl.disabled = true;
    btnEl.style.opacity = '0.5';
  }
}

async function graphPumpVerify(bridgeText, sourceIdx, targetIdx) {
  const nodeA = graphData.nodes[sourceIdx];
  const nodeB = graphData.nodes[targetIdx];
  if (!nodeA || !nodeB) return;

  const view = document.getElementById('graph-detail-view');
  view.innerHTML = '<div style="color:#f59e0b">⏳ Verifying bridge...</div>';

  const hp = await _getHorizonParams();
  const res = await fetch('/graph/smartdc', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      index: sourceIdx,
      lang: document.getElementById('lang-select').value,
      temp: hp.temperature || 0.7,
      top_k: hp.top_k || 40,
      seed: -1,
      threshold: parseFloat(document.getElementById('graph-threshold').value) || 0.91,
      // Override statement with bridge context
      pump_context: {
        bridge: bridgeText,
        node_a: nodeA.text,
        node_b: nodeB.text,
      }
    })
  });
  const d = await res.json();
  if (d.error) { view.innerHTML = '<div style="color:#ef4444">Error: ' + d.error + '</div>'; return; }

  let html = '<div style="color:#f59e0b;font-weight:bold;margin-bottom:8px">⚡ Bridge Verification</div>';
  html += '<div style="color:#9ca3af;font-size:11px;margin-bottom:6px">A: ' + nodeA.text.slice(0, 50) + ' · B: ' + nodeB.text.slice(0, 50) + '</div>';
  html += '<div style="background:#fef3c7;padding:6px 8px;border-radius:4px;margin-bottom:8px;font-weight:500">' + bridgeText + '</div>';
  if (d.poles) {
    d.poles.forEach(p => {
      const color = p.role === 'thesis' ? '#10b981' : p.role === 'antithesis' ? '#ef4444' : '#64748b';
      html += '<div style="margin-bottom:6px"><span style="color:' + color + ';font-size:11px;font-weight:bold">' + p.role.toUpperCase() + '</span><div style="color:#37352f;font-size:12px">' + p.text + '</div></div>';
    });
  }
  if (d.synthesis) {
    html += '<div style="border-top:1px solid #e2e8f0;padding-top:6px;margin-top:6px"><span style="color:#f59e0b;font-size:11px;font-weight:bold">SYNTHESIS (conf: ' + (d.confidence * 100).toFixed(0) + '%)</span><div style="color:#37352f;font-size:12px">' + d.synthesis + '</div></div>';
  }
  // Store for save
  window._pumpBridges = [{ text: bridgeText, synthesis: d.synthesis || '', quality: d.confidence || 0.5 }];
  window._pumpSource = sourceIdx;
  window._pumpTarget = targetIdx;
  html += '<div style="display:flex;gap:4px;margin-top:8px">'
    + '<button onclick="graphPumpSave(0, \'bridge\', this)" class="px-3 py-1 bg-emerald-700 hover:bg-emerald-600 text-white text-xs rounded">Save bridge</button>'
    + (d.synthesis ? '<button onclick="graphPumpSave(0, \'synthesis\', this)" class="px-3 py-1 bg-blue-700 hover:bg-blue-600 text-white text-xs rounded">Save synthesis</button>' : '')
    + '</div>';
  view.innerHTML = html;
}

function onGraphModeChange() {
  const sel = document.getElementById('graph-mode-select');
  const mode = window._graphModes && window._graphModes[sel.value];
  if (!mode) return;

  // Update description line
  const desc = document.getElementById('graph-mode-description');
  if (desc) {
    const parts = [];
    if (mode.primitive) parts.push('логика: ' + mode.primitive.toUpperCase());
    if (mode.strategy) parts.push('стратегия: ' + mode.strategy);
    const goals = mode.goals_count === 0 ? '0' : mode.goals_count === 1 ? '1' : '2+';
    parts.push('целей: ' + goals);
    const stopMap = {
      'finite': 'цель достигнута', 'repeatable': 'цикл → snapshot',
      'open': 'исчерпание новизны'
    };
    if (mode.goal_type && stopMap[mode.goal_type]) parts.push('стоп: ' + stopMap[mode.goal_type]);
    desc.textContent = parts.join(' · ');
  }

  // Set hidden type selector
  const typeSel = document.getElementById('graph-add-type-top');
  if (typeSel) {
    typeSel.value = (mode.goals_count === 1 || mode.goals_count === '2+') ? 'goal' : 'auto';
    const hidden = document.getElementById('graph-add-type');
    if (hidden) hidden.value = typeSel.value;
  }

  // Rebuild input area
  const container = document.getElementById('graph-mode-input');
  if (!container) return;
  const lang = document.getElementById('lang-select').value;
  const ph = (lang === 'ru' ? mode.placeholder : mode.placeholder_en) || mode.placeholder || 'Topic / Goal...';

  const isMulti = mode.goals_count === '2+';
  const addType = (mode.goals_count === 1 || isMulti) ? 'goal' : 'auto';
  const typeLabel = addType === 'goal' ? 'goal' : 'thought';

  if (mode.primitive === 'bayes') {
    // Bayesian mode: hypothesis + evidence inputs
    container.innerHTML =
      '<div style="display:flex;gap:6px;align-items:center;margin-bottom:6px">'
      + '<input id="graph-topic-top" type="text" placeholder="' + ph + '" style="flex:1" class="modal-input">'
      + '<span style="color:var(--text-tertiary);font-size:10px">hypothesis</span>'
      + '<label style="color:var(--text-tertiary);font-size:11px;display:flex;align-items:center;gap:4px">prior <input id="bayes-prior" type="number" value="0.5" min="0.01" max="0.99" step="0.05" style="width:55px;padding:3px" class="modal-input"></label>'
      + '<button onclick="_bayesEstimatePrior()" class="btn-secondary" style="padding:5px 10px;font-size:11px;color:#6366f1;border-color:#6366f1" title="LLM оценит начальную вероятность">Оценить</button>'
      + '<button onclick="_bayesAddHypothesis()" class="btn-secondary" style="padding:5px 14px;font-size:12px">+ Гипотеза</button>'
      + '</div>'
      + '<div id="bayes-evidence-area" style="display:none;border-top:1px solid var(--border);padding-top:6px">'
      + '<div style="color:var(--text-tertiary);font-size:11px;margin-bottom:4px">Добавь наблюдения — каждое обновит вероятность:</div>'
      + '<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap">'
      + '<input id="bayes-evidence-text" type="text" placeholder="Наблюдение..." style="flex:1;min-width:150px" class="modal-input">'
      + '<select id="bayes-relation" class="modal-select" style="width:auto;padding:3px 6px;font-size:11px">'
      + '<option value="supports">подтверждает</option><option value="contradicts">опровергает</option></select>'
      + '<label style="color:var(--text-tertiary);font-size:11px;display:flex;align-items:center;gap:4px">сила <input id="bayes-strength" type="number" value="0.7" min="0.1" max="0.99" step="0.05" style="width:50px;padding:3px" class="modal-input"></label>'
      + '<button onclick="_bayesAddEvidence()" class="btn-secondary" style="padding:5px 10px;font-size:11px">+ Добавить</button>'
      + '<button onclick="_bayesEstimate()" class="btn-secondary" style="padding:5px 10px;font-size:11px;color:#6366f1;border-color:#6366f1" title="LLM оценит relation и силу">Оценить</button>'
      + '</div>'
      + '<div style="display:flex;gap:6px;margin-top:6px">'
      + '<button onclick="_bayesSuggest()" class="btn-secondary" style="padding:4px 10px;font-size:11px;color:#059669;border-color:#059669" title="LLM предложит какие наблюдения искать">Подсказать наблюдения</button>'
      + '</div>'
      + '<div id="bayes-posterior" style="margin-top:6px;font-size:13px;font-weight:600;color:var(--accent)"></div>'
      + '<div id="bayes-llm-result" style="margin-top:4px;font-size:12px;color:var(--text-primary)"></div>'
      + '</div>';
  } else if (isMulti) {
    // Multi-goal: separate input fields with + button
    const fieldLabel = mode.fields && mode.fields[0] || 'goals';
    const itemName = fieldLabel === 'options' ? 'Вариант' : fieldLabel === 'positions' ? 'Позиция' : 'Подзадача';
    container.innerHTML =
      '<div style="display:flex;gap:6px;align-items:center;margin-bottom:4px">'
      + '<input id="graph-topic-top" type="text" placeholder="' + ph.split(':')[0] + '" style="flex:1" class="modal-input">'
      + '<span style="color:var(--text-tertiary);font-size:10px">' + typeLabel + '</span>'
      + '</div>'
      + '<div id="graph-subgoals-list"></div>'
      + '<div style="display:flex;gap:6px;align-items:center;margin-top:4px">'
      + '<button onclick="_addSubgoalField()" class="btn-secondary" style="padding:3px 10px;font-size:11px">+ ' + itemName + '</button>'
      + '<span style="flex:1"></span>'
      + '<button onclick="_submitMultiGoal()" class="btn-secondary" style="padding:5px 14px;font-size:12px">+ Add</button>'
      + '</div>';
    // Add 2 initial subgoal fields
    _addSubgoalField();
    _addSubgoalField();
  } else {
    // Single input (free, scout, focus modes)
    container.innerHTML =
      '<div style="display:flex;gap:6px;align-items:center">'
      + '<textarea id="graph-topic-top" class="auto-grow" placeholder="' + ph + '" style="flex:1;min-width:200px;" rows="1"></textarea>'
      + '<span style="color:var(--text-tertiary);font-size:10px">' + typeLabel + '</span>'
      + '<button onclick="document.getElementById(\'graph-topic\').value=document.getElementById(\'graph-topic-top\').value;'
      + 'document.getElementById(\'graph-add-type\').value=document.getElementById(\'graph-add-type-top\').value;graphAddThought()"'
      + ' class="btn-secondary" style="padding:5px 14px;font-size:12px">+ Add</button>'
      + '</div>';
  }
}

function _addSubgoalField() {
  const list = document.getElementById('graph-subgoals-list');
  if (!list) return;
  const num = list.children.length + 1;
  const div = document.createElement('div');
  div.style.cssText = 'display:flex;gap:6px;align-items:center;margin-bottom:3px';
  div.innerHTML =
    '<span style="color:var(--text-tertiary);font-size:11px;min-width:16px">' + num + '.</span>'
    + '<input type="text" class="subgoal-input modal-input" placeholder="..." style="flex:1">'
    + '<button onclick="this.parentElement.remove()" style="background:none;border:none;color:var(--text-tertiary);cursor:pointer;font-size:14px">&times;</button>';
  list.appendChild(div);
  div.querySelector('input').focus();
}

function _submitMultiGoal() {
  const title = document.getElementById('graph-topic-top');
  const inputs = document.querySelectorAll('.subgoal-input');
  const lines = [];
  if (title && title.value.trim()) lines.push(title.value.trim());
  inputs.forEach(inp => { if (inp.value.trim()) lines.push(inp.value.trim()); });
  if (lines.length === 0) return;

  // Join with newlines and submit as single text
  document.getElementById('graph-topic').value = lines.join('\n');
  document.getElementById('graph-add-type').value = 'goal';
  document.getElementById('graph-add-type-top').value = 'goal';
  graphAddThought();

  // Keep fields for reference — don't clear
}

function graphReset() {
  if (!confirm('Reset graph? This cannot be undone.')) return;
  fetch('/graph/reset', { method: 'POST' });
  // Delete autosave
  fetch('/graph/delete', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({name: '_autosave'}) }).catch(() => {});
  graphData = { nodes: [], edges: [], clusters: [] };
  graphSelectedNode = -1;
  graphLinkMode = false;
  graphFlowMode = false;
  graphManualCollapseMode = false;
  graphManualCollapseSet.clear();
  _graphCurrentSaveName = '';
  const flowBtn = document.getElementById('graph-btn-flow');
  if (flowBtn) { flowBtn.style.background = ''; flowBtn.onmouseover = null; flowBtn.onmouseout = null; }
  graphZoom = 1; graphPanX = 0; graphPanY = 0;
  const linkBtn = document.getElementById('graph-btn-link');
  if (linkBtn) { linkBtn.style.background = ''; linkBtn.onmouseover = null; linkBtn.onmouseout = null; }
  graphNodePositions = [];
  graphUndoStack = [];
  graphCollapsedNodes = new Set();
  graphHubNodes = new Set();
  graphDirectedEdges = [];
  if (graphSimTimer) { cancelAnimationFrame(graphSimTimer); graphSimTimer = null; }
  document.getElementById('graph-svg').innerHTML = '';
  document.getElementById('graph-thoughts').innerHTML =
    '<span style="color:#b4b2ad;font-size:12px;">Thoughts will appear here...</span>';
  document.getElementById('graph-collapse-btns').innerHTML = '';
  document.getElementById('graph-collapse-panel').style.display = 'none';
  document.getElementById('graph-detail').style.display = 'none';
  document.getElementById('graph-btn-undo').style.display = 'none';
  document.getElementById('graph-actions-bar').style.display = 'none';
  document.getElementById('graph-topic').value = '';
  document.getElementById('graph-topic-top').value = '';
}



