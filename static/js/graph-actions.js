// ── Graph actions: thoughts list + manual ops + node click + add/remove ─
//
// Содержит:
// - Thoughts list (правая панель): graphUpdateThoughtsList /
//   graphSelectFromList / graphHighlightClusterInList / graphHighlightListItem
// - Params: graphGetParams (общий helper для всех граф-actions)
// - Manual operations: graphToggleCollapsePanel / graphToggleManualSelect /
//   graphSelectAll / graphDoManualCollapse / graphDoManualCollapseFrom
// - Mode toggles: graphToggleFlow / graphToggleLinkMode
// - Recalc + node click: graphRecalcEdges (debounced) / graphNodeClick
// - Generation: graphThink / graphAddThought / graphToGraphAdd
// - Cluster / removal: graphCollapse / graphUpdateCollapseButtons /
//   graphRemoveThought
//
// Зависит от global'ов: graphData / graphSelectedNode / graphSaveUndo /
// graphUpdateView / graphRenderSvg / graphShowDetail / _esc.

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


async function graphBrainstorm(idx) {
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
