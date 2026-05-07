// ── Save / Load / Export / Import / Autosave ──────────────────────────
//
// Persistence слой для графа:
// - graphExport / graphImport — local file (JSON download / file input)
// - graphSave / graphLoadList / graphLoadByName / graphDeleteByName —
//   server-side через /graph/save endpoints
// - _graphBuildSaveState / _graphRestoreState — serialize/deserialize
// - graphAutoSave / graphCheckAutosave — periodic autosave + restore
//
// State: _graphCurrentSaveName / _autoSaveTimer
//
// Зависит от global'ов: graphData / graphNodePositions / graphCollapsedNodes /
// graphHubNodes / graphDirectedEdges / graphUpdateView / _esc.

function graphExport() {
  const state = {
    topic: document.getElementById('graph-topic').value,
    nodes: graphData.nodes,
    edges: graphData.edges,
    clusters: graphData.clusters,
    positions: graphNodePositions,
    collapsed: [...graphCollapsedNodes],
    hubs: [...graphHubNodes],
    directed: graphDirectedEdges,
    manual_links: graphData.manual_links || [],
    manual_unlinks: graphData.manual_unlinks || [],
    threshold: parseFloat(document.getElementById('graph-threshold').value),
  };
  const blob = new Blob([JSON.stringify(state, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  const topic = state.topic.slice(0, 30).replace(/[^a-zA-Z\u0430-\u044F\u0410-\u042F0-9 ]/g, '').trim().replace(/\s+/g, '_') || 'graph';
  a.download = `baddle_${topic}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
}

function graphImport(event) {
  const file = event.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = async function(e) {
    try {
      const state = JSON.parse(e.target.result);
      if (!state.nodes || !Array.isArray(state.nodes)) {
        alert('Invalid graph file'); return;
      }
      // Restore topic and settings
      document.getElementById('graph-topic').value = state.topic || '';
      document.getElementById('graph-topic-top').value = state.topic || '';
      if (state.threshold) document.getElementById('graph-threshold').value = state.threshold;

      // Sync state to backend
      const r = await fetch('/graph/sync', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          nodes: state.nodes,
          edges: state.edges || [],
          clusters: state.clusters || [],
          topic: state.topic || '',
          threshold: state.threshold || 0.91,
          manual_links: state.manual_links || [],
          manual_unlinks: state.manual_unlinks || [],
          directed_edges: state.directed || [],
          hub_nodes: state.hubs || [],
        })
      });
      const d = await r.json();
      if (d.error) { alert(d.error); return; }

      // Restore frontend state
      graphData = d;
      graphNodePositions = state.positions || [];
      graphCollapsedNodes = new Set(state.collapsed || []);
      graphHubNodes = new Set(state.hubs || []);
      graphDirectedEdges = state.directed || [];
      graphUndoStack = [];

      // Ensure positions exist for all nodes
      while (graphNodePositions.length < graphData.nodes.length) {
        graphNodePositions.push({x: Math.random() * 600 + 50, y: Math.random() * 400 + 50, vx: 0, vy: 0});
      }

      document.getElementById('graph-actions-bar').style.display = '';
      document.getElementById('graph-btn-undo').style.display = 'none';
      graphRenderSvg();
      graphUpdateThoughtsList();
      graphUpdateCollapseButtons();
    } catch (err) {
      alert('Error loading graph: ' + err.message);
    }
  };
  reader.readAsText(file);
  event.target.value = '';  // reset file input
}

async function graphBrainstorm(idx) {
// --------------- Server Save / Load / AutoSave ---------------

function _graphBuildSaveState() {
  return {
    topic: document.getElementById('graph-topic').value,
    nodes: graphData.nodes,
    edges: graphData.edges,
    clusters: graphData.clusters,
    positions: graphNodePositions,
    collapsed: [...graphCollapsedNodes],
    hubs: [...graphHubNodes],
    directed: graphDirectedEdges,
    manual_links: graphData.manual_links || [],
    manual_unlinks: graphData.manual_unlinks || [],
    threshold: parseFloat(document.getElementById('graph-threshold').value),
  };
}

let _graphCurrentSaveName = '';

function graphSave() {
  if (!graphData.nodes || !graphData.nodes.length) {
    alert('Nothing to save — graph is empty'); return;
  }
  const topic = document.getElementById('graph-topic').value || '';
  const defaultName = _graphCurrentSaveName || topic.slice(0, 40).replace(/[^\w\u0400-\u04FF\s-]/g, '').trim().replace(/\s+/g, '_') || 'untitled';
  const name = prompt('Save graph as:', defaultName);
  if (!name) return;

  const state = _graphBuildSaveState();
  state.name = name;
  fetch('/graph/save', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(state)
  }).then(r => r.json()).then(d => {
    if (d.error) { alert(d.error); return; }
    _graphCurrentSaveName = d.name;
    console.log('[save] saved as', d.name);
  }).catch(e => alert('Save error: ' + e.message));
}

function graphLoadList() {
  fetch('/graph/list').then(r => r.json()).then(d => {
    const graphs = d.graphs || [];
    const panel = document.getElementById('graph-load-panel-top') || document.getElementById('graph-load-panel');
    if (!panel) return;
    panel.innerHTML = '<div style="color:var(--text-primary);font-size:12px;font-weight:600;margin-bottom:8px">Load graph</div>';

    if (!graphs.length) {
      panel.innerHTML += '<div style="color:var(--text-secondary);font-size:11px;padding:8px 0">No saved graphs yet</div>';
    } else {
      graphs.forEach(g => {
        const modified = new Date(g.modified * 1000).toLocaleString();
        const isAuto = g.name === '_autosave';
        const label = isAuto ? '(autosave)' : g.name;
        const div = document.createElement('div');
        div.style.cssText = 'padding:6px 8px;cursor:pointer;border-radius:4px;margin-bottom:2px;display:flex;justify-content:space-between;align-items:center';
        div.onmouseover = () => div.style.background = '#e8f4fd';
        div.onmouseout = () => div.style.background = '';
        div.innerHTML = '<div>'
          + '<div style="font-size:12px;color:var(--text-primary)">' + label + '</div>'
          + '<div style="font-size:10px;color:var(--text-secondary)">' + (g.topic || '') + ' &middot; ' + g.nodes_count + ' nodes &middot; ' + modified + '</div>'
          + '</div>'
          + '<div style="display:flex;gap:4px">'
          + '<button onclick="event.stopPropagation();graphLoadByName(\'' + g.name + '\')" class="btn-action" style="font-size:10px;padding:2px 8px">Load</button>'
          + (isAuto ? '' : '<button onclick="event.stopPropagation();graphDeleteByName(\'' + g.name + '\')" class="btn-action" style="font-size:10px;padding:2px 8px;color:#dc2626;border-color:#dc2626">&#10005;</button>')
          + '</div>';
        panel.appendChild(div);
      });
    }

    // Footer: Import/Export file buttons
    const footer = document.createElement('div');
    footer.style.cssText = 'border-top:1px solid var(--border);margin-top:8px;padding-top:8px;display:flex;gap:6px';
    footer.innerHTML = '<button onclick="document.getElementById(\'graph-import-file-top\').click();this.closest(\'[id^=graph-load-panel]\').style.display=\'none\'" class="btn-action" style="font-size:10px;padding:3px 10px">Import file</button>'
      + '<button onclick="graphExport();this.closest(\'[id^=graph-load-panel]\').style.display=\'none\'" class="btn-action" style="font-size:10px;padding:3px 10px">Export file</button>';
    panel.appendChild(footer);
    panel.style.display = '';

    // Close on outside click
    setTimeout(() => document.addEventListener('click', function handler(e) {
      if (!panel.contains(e.target)) {
        panel.style.display = 'none';
        document.removeEventListener('click', handler);
      }
    }), 10);
  });
}

function graphLoadByName(name) {
  fetch('/graph/load', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name})
  }).then(r => r.json()).then(d => {
    if (d.error) { alert(d.error); return; }
    const state = d.data;
    _graphRestoreState(state);
    _graphCurrentSaveName = name === '_autosave' ? '' : name;
    // Hide load panel
    const panel = document.getElementById('graph-load-panel-top') || document.getElementById('graph-load-panel');
    if (panel) panel.style.display = 'none';
  }).catch(e => alert('Load error: ' + e.message));
}

function graphDeleteByName(name) {
  if (!confirm('Delete graph "' + name + '"?')) return;
  fetch('/graph/delete', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name})
  }).then(r => r.json()).then(d => {
    if (d.ok) graphLoadList(); // refresh list
    else alert(d.error || 'Delete failed');
  });
}

async function _graphRestoreState(state) {
  document.getElementById('graph-topic').value = state.topic || '';
  document.getElementById('graph-topic-top').value = state.topic || '';
  if (state.threshold) document.getElementById('graph-threshold').value = state.threshold;

  const r = await fetch('/graph/sync', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      nodes: state.nodes,
      edges: state.edges || [],
      clusters: state.clusters || [],
      topic: state.topic || '',
      threshold: state.threshold || 0.91,
      manual_links: state.manual_links || [],
      manual_unlinks: state.manual_unlinks || [],
      directed_edges: state.directed || [],
      hub_nodes: state.hubs || [],
    })
  });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }

  graphData = d;
  graphNodePositions = state.positions || [];
  graphCollapsedNodes = new Set(state.collapsed || []);
  graphHubNodes = new Set(state.hubs || []);
  graphDirectedEdges = state.directed || [];
  graphUndoStack = [];

  while (graphNodePositions.length < graphData.nodes.length) {
    graphNodePositions.push({x: Math.random() * 600 + 50, y: Math.random() * 400 + 50, vx: 0, vy: 0});
  }

  document.getElementById('graph-actions-bar').style.display = '';
  document.getElementById('graph-btn-undo').style.display = 'none';
  graphRenderSvg();
  graphUpdateThoughtsList();
  graphUpdateCollapseButtons();
}

// AutoSave — debounced, saves after every mutation
let _autoSaveTimer = null;
function graphAutoSave() {
  if (!graphData.nodes || !graphData.nodes.length) return;
  if (_autoSaveTimer) clearTimeout(_autoSaveTimer);
  _autoSaveTimer = setTimeout(() => {
    const state = _graphBuildSaveState();
    state.name = '_autosave';
    fetch('/graph/save', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(state)
    }).catch(() => {}); // silent
  }, 2000);
}

// Check for autosave on startup.
// Silent restore: если _autosave есть и основной граф **пустой**, грузим
// его. Если граф уже имеет ноды — не трогаем, _autosave это legacy-дубль.
function graphCheckAutosave() {
  fetch('/graph/list').then(r => r.json()).then(d => {
    const graphs = d.graphs || [];
    const autosave = graphs.find(g => g.name === '_autosave');
    if (!autosave || !autosave.nodes_count) return;
    // Workspace уже загружен (в Lab сам render) — пропускаем если есть ноды.
    const currentNodes = (window.graphData && graphData.nodes && graphData.nodes.length) || 0;
    if (currentNodes > 0) return;
    graphLoadByName('_autosave');
  }).catch(() => {});
}

// Call on page load (after a small delay to let UI initialize)
setTimeout(graphCheckAutosave, 800);
