// ── Graph rendering core ──────────────────────────────────────────────
//
// Layout + SVG render для графа в Lab. Содержит:
//
// State (top): graphData / graphSelectedNode / graphLinkMode /
//   graphManualCollapseMode / graphManualCollapseSet / graphFlowMode /
//   graphZoom / graphPanX/Y / graphNodePositions / graphDragIdx /
//   graphDragOffset / graphSimTimer / graphUndoStack / GRAPH_MAX_UNDO /
//   graphCollapsedNodes / graphHubNodes / graphDirectedEdges /
//   graphLastW/H
//
// Undo: graphSaveUndo / graphUndo (~50 LOC stack ops)
//
// Layout: graphRecalcLayout / graphUpdateView / graphGetDimensions /
//   graphInitPositions / FLOW_COL_WIDTH/START / _flowColX /
//   graphRunFlowLayout / graphRunFreeLayout (~250 LOC force-directed)
//
// Hull (cluster outlines): graphConvexHull / graphExpandHull
//
// Render: graphApplyViewBox / graphRenderSvg / graphDrawSvg (~560 LOC) —
//   главный SVG draw + interactive bindings (drag / pan / zoom / context
//   menu through IIFE).

// ── Graph thinking ────────────────────────────────────────────────────────

// Close detail dropdown menus on outside click
document.addEventListener('click', function(e) {
  if (!e.target.closest('.detail-dropdown')) {
    document.querySelectorAll('.detail-dropdown > div:last-child').forEach(d => d.style.display = 'none');
  }
});

const graphClusterColors = ['#10b981', '#3b82f6', '#8b5cf6', '#ef4444', '#06b6d4', '#ec4899', '#84cc16', '#f97316'];
let graphData = { nodes: [], edges: [], clusters: [] };
let graphSelectedNode = -1;
let graphLinkMode = false;  // toggle for manual linking
let graphManualCollapseMode = false;
let graphManualCollapseSet = new Set();
let graphFlowMode = false;  // directed flow layout
let graphZoom = 1;
let graphPanX = 0, graphPanY = 0;
let graphNodePositions = [];  // {x, y, vx, vy, fixed} per node
let graphDragIdx = -1;
let graphDragOffset = { x: 0, y: 0 };
let graphSimTimer = null;
let graphUndoStack = [];  // [{data, positions, collapsed}]
const GRAPH_MAX_UNDO = 20;
let graphCollapsedNodes = new Set();  // indices of nodes created by collapse
let graphHubNodes = new Set();       // indices of nodes used as elaborate source
let graphDirectedEdges = [];         // [[from, to], ...] — elaborate edges

let graphLastW = 0, graphLastH = 0;

function graphSaveUndo() {
  graphUndoStack.push({
    data: JSON.parse(JSON.stringify(graphData)),
    positions: JSON.parse(JSON.stringify(graphNodePositions)),
    collapsed: new Set(graphCollapsedNodes),
    hubs: new Set(graphHubNodes),
    directed: JSON.parse(JSON.stringify(graphDirectedEdges))
  });
  if (graphUndoStack.length > GRAPH_MAX_UNDO) graphUndoStack.shift();
  document.getElementById('graph-btn-undo').style.display = '';
}

async function graphUndo() {
  if (!graphUndoStack.length) return;
  const state = graphUndoStack.pop();
  graphNodePositions = state.positions;
  graphCollapsedNodes = state.collapsed || new Set();
  graphHubNodes = state.hubs || new Set();
  graphDirectedEdges = state.directed || [];
  graphSelectedNode = -1;
  // Sync backend state with full undo data
  const syncData = {
    nodes: state.data.nodes,
    edges: state.data.edges || [],
    clusters: state.data.clusters || [],
    manual_links: state.data.manual_links || [],
    manual_unlinks: state.data.manual_unlinks || [],
    directed_edges: state.directed || [],
    hub_nodes: [...(state.hubs || [])],
    ...graphGetParams()
  };
  const r = await fetch('/graph/sync', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(syncData)
  });
  const d = await r.json();
  if (d.error) {
    graphData = state.data;
  } else {
    graphData = d;
    if (d.hub_nodes) { graphHubNodes = new Set(); d.hub_nodes.forEach(i => graphHubNodes.add(i)); }
    if (d.directed_edges) graphDirectedEdges = d.directed_edges;
  }
  graphRenderSvg();
  graphUpdateThoughtsList();
  graphUpdateCollapseButtons();
  graphShowDetail(-1);
  if (!graphUndoStack.length) document.getElementById('graph-btn-undo').style.display = 'none';
}

function graphRecalcLayout() {
  graphNodePositions = [];  // force fresh positions
  graphDrawSvg();
}

// Update graph data + render without moving nodes (just redraw edges/clusters)
function graphUpdateView(d) {
  graphData = d;
  // Track hub nodes and traps from backend
  if (d.hub_nodes) d.hub_nodes.forEach(i => graphHubNodes.add(i));
  if (d.directed_edges) graphDirectedEdges = d.directed_edges;
  _graphTraps = d.traps || [];
  graphData._alpha_beta = d.alpha_beta || {};
  graphInitPositions();  // add positions for new nodes only
  graphRenderSvg();
  graphUpdateThoughtsList();
  graphUpdateCollapseButtons();
  document.getElementById('graph-actions-bar').style.display = graphData.nodes.length ? '' : 'none';
  // Check for weak hypotheses (confidence < 0.4) — suggest verification
  const weakNodes = (d.nodes || []).filter(n => n.depth >= 0 && n.confidence < 0.4);
  if (weakNodes.length > 0) {
    const names = weakNodes.map(n => '#' + n.id + ' "' + n.text.slice(0, 30) + '..."').join(', ');
    console.log('[smartdc trigger] Weak nodes detected:', names);
    // Show subtle notification
    const bar = document.getElementById('graph-actions-bar');
    let hint = document.getElementById('graph-weak-hint');
    if (!hint) {
      hint = document.createElement('div');
      hint.id = 'graph-weak-hint';
      hint.style.cssText = 'color:#facc15;font-size:11px;padding:4px 8px;cursor:pointer;';
      hint.onclick = function() {
        // Select first weak node
        const idx = weakNodes[0].id;
        graphSelectedNode = idx;
        graphRenderSvg();
        graphShowDetail(idx);
        this.style.display = 'none';
      };
      bar.appendChild(hint);
    }
    hint.textContent = '\u26A0 ' + weakNodes.length + ' weak hypothesis' + (weakNodes.length > 1 ? 'es' : '') + ' \u2014 click to verify';
    hint.style.display = '';
  } else {
    const hint = document.getElementById('graph-weak-hint');
    if (hint) hint.style.display = 'none';
  }
}

function graphGetDimensions() {
  const svg = document.getElementById('graph-svg');
  return { W: svg.clientWidth || 500, H: parseInt(svg.getAttribute('height')) || 520 };
}

function graphInitPositions() {
  const { W, H } = graphGetDimensions();
  const n = graphData.nodes.length;
  const old = graphNodePositions;
  const positions = [];

  for (let i = 0; i < n; i++) {
    if (i < old.length && old[i]) {
      positions.push({ x: old[i].x, y: old[i].y, vx: 0, vy: 0, fixed: old[i].fixed });
    } else {
      let nx, ny;
      if (graphFlowMode) {
        const d = (graphData.nodes[i] && graphData.nodes[i].depth) || 0;
        nx = _flowColX(d);
        ny = H / 2 + (Math.random() - 0.5) * H * 0.5;
      } else {
        // Check if this node has a parent (directed edge)
        let parentIdx = -1;
        graphDirectedEdges.forEach(([from, to]) => { if (to === i) parentIdx = from; });
        if (parentIdx >= 0 && parentIdx < positions.length) {
          const px = positions[parentIdx].x, py = positions[parentIdx].y;
          const dx = px - W/2, dy = py - H/2;
          const dist = Math.sqrt(dx*dx + dy*dy) || 1;
          const spread = 50 + Math.random() * 30;
          nx = px + (dx/dist) * spread + (Math.random()-0.5) * 30;
          ny = py + (dy/dist) * spread + (Math.random()-0.5) * 30;
        } else {
          const angle = (2 * Math.PI * i / Math.max(n, 1)) - Math.PI / 2;
          const R = Math.min(W, H) * 0.35;
          nx = W/2 + R * Math.cos(angle) + (Math.random()-0.5) * 20;
          ny = H/2 + R * Math.sin(angle) + (Math.random()-0.5) * 20;
        }
      }
      positions.push({ x: nx, y: ny, vx: 0, vy: 0, fixed: false });
    }
  }
  graphNodePositions = positions.slice(0, n);
  graphLastW = W; graphLastH = H;
}

// Flow layout constants
const FLOW_COL_WIDTH = 280;
const FLOW_COL_START = 120;
function _flowColX(depth) {
  if (depth === -1) return 40;  // topic root far left
  return FLOW_COL_START + depth * FLOW_COL_WIDTH;
}

// ── Flow layout: deterministic column placement ──
function graphRunFlowLayout() {
  const { W, H } = graphGetDimensions();
  const nodes = graphNodePositions;
  const n = nodes.length;
  if (n === 0) return;
  const pad = 25;

  // 1. Set X to column, keep existing Y for fixed nodes
  for (let i = 0; i < n; i++) {
    if (!nodes[i].fixed) {
      const nodeDepth = (graphData.nodes[i] && graphData.nodes[i].depth) || 0;
      nodes[i].x = _flowColX(nodeDepth);
    }
  }

  // 2. Build parent map from directed edges
  const parentOf = new Array(n).fill(-1);
  graphDirectedEdges.forEach(([from, to]) => { if (to < n) parentOf[to] = from; });

  // 3. Group by depth column
  const byDepth = {};
  for (let i = 0; i < n; i++) {
    const d = (graphData.nodes[i] && graphData.nodes[i].depth) || 0;
    if (!byDepth[d]) byDepth[d] = [];
    byDepth[d].push(i);
  }

  // 4. Place nodes in each column — children near their parent's Y
  Object.keys(byDepth).sort((a,b) => a - b).forEach(dStr => {
    const col = byDepth[dStr];
    // Sort by parent Y so children cluster near parent
    col.sort((a, b) => {
      const pa = parentOf[a] >= 0 && nodes[parentOf[a]] ? nodes[parentOf[a]].y : H/2;
      const pb = parentOf[b] >= 0 && nodes[parentOf[b]] ? nodes[parentOf[b]].y : H/2;
      return pa - pb;
    });
    const spacing = Math.max(75, (H - 2*pad) / (col.length + 1));
    const startY = pad + (H - 2*pad - spacing * (col.length - 1)) / 2;
    col.forEach((idx, j) => {
      if (!nodes[idx].fixed) {
        const parentY = parentOf[idx] >= 0 && nodes[parentOf[idx]] ? nodes[parentOf[idx]].y : null;
        // Blend between even distribution and parent proximity
        const evenY = startY + j * spacing;
        nodes[idx].y = parentY !== null ? parentY * 0.4 + evenY * 0.6 : evenY;
      }
    });
  });

  // 5. Vertical collision resolution within same column
  const minGap = 85;
  for (let pass = 0; pass < 5; pass++) {
    Object.values(byDepth).forEach(col => {
      col.sort((a, b) => nodes[a].y - nodes[b].y);
      for (let j = 1; j < col.length; j++) {
        const prev = col[j-1], curr = col[j];
        const gap = nodes[curr].y - nodes[prev].y;
        if (gap < minGap) {
          const push = (minGap - gap) / 2;
          if (!nodes[prev].fixed) nodes[prev].y -= push;
          if (!nodes[curr].fixed) nodes[curr].y += push;
        }
      }
    });
  }

  // 6. Clamp to bounds
  for (let i = 0; i < n; i++) {
    nodes[i].y = Math.max(pad, Math.min(H - pad, nodes[i].y));
  }
}

// ── Free layout: fan/radial placement ──
function graphRunFreeLayout(iterations) {
  const { W, H } = graphGetDimensions();
  const nodes = graphNodePositions;
  const n = nodes.length;
  if (n === 0) return;
  const cx = W / 2, cy = H / 2;
  const pad = 40;

  // Build clusters and unclustered list
  const nodeCluster = new Array(n).fill(-1);
  const clusters = graphData.clusters || [];
  clusters.forEach((cl, ci) => cl.forEach(idx => { if (idx < n) nodeCluster[idx] = ci; }));
  const unclustered = [];
  for (let i = 0; i < n; i++) if (nodeCluster[i] < 0) unclustered.push(i);

  // Each cluster + unclustered group gets a sector
  const groups = clusters.map(cl => [...cl]);
  if (unclustered.length) groups.push(unclustered);
  const totalGroups = groups.length;
  if (totalGroups === 0) return;

  const maxR = Math.min(W/2 - pad, H/2 - pad);

  groups.forEach((group, gi) => {
    // Sector angle range for this group
    const sectorStart = (2 * Math.PI * gi / totalGroups) - Math.PI / 2;
    const sectorEnd = (2 * Math.PI * (gi + 1) / totalGroups) - Math.PI / 2;
    const sectorMid = (sectorStart + sectorEnd) / 2;
    const sectorSpan = sectorEnd - sectorStart;

    if (group.length === 1) {
      const idx = group[0];
      if (!nodes[idx].fixed) {
        const r = maxR * 0.6;
        nodes[idx].x = cx + r * Math.cos(sectorMid);
        nodes[idx].y = cy + r * Math.sin(sectorMid);
      }
    } else {
      // Spread nodes within sector at varying radii
      group.forEach((idx, j) => {
        if (nodes[idx].fixed) return;
        const t = (j + 0.5) / group.length;  // 0..1 within group
        const angle = sectorStart + sectorSpan * 0.15 + t * sectorSpan * 0.7;
        // Alternate between inner and outer radius to avoid overlap
        const ringOffset = (j % 2 === 0) ? 0.5 : 0.8;
        const r = maxR * (0.3 + ringOffset * 0.5);
        nodes[idx].x = cx + r * Math.cos(angle);
        nodes[idx].y = cy + r * Math.sin(angle);
      });
    }
  });

  // Clamp to bounds
  for (let i = 0; i < n; i++) {
    nodes[i].x = Math.max(pad, Math.min(W-pad, nodes[i].x));
    nodes[i].y = Math.max(pad, Math.min(H-pad, nodes[i].y));
  }
}

function graphConvexHull(points) {
  // Graham scan for convex hull
  if (points.length < 3) return points;
  points = points.slice().sort((a, b) => a.x - b.x || a.y - b.y);
  const cross = (O, A, B) => (A.x - O.x) * (B.y - O.y) - (A.y - O.y) * (B.x - O.x);
  const lower = [];
  for (const p of points) { while (lower.length >= 2 && cross(lower[lower.length-2], lower[lower.length-1], p) <= 0) lower.pop(); lower.push(p); }
  const upper = [];
  for (const p of points.reverse()) { while (upper.length >= 2 && cross(upper[upper.length-2], upper[upper.length-1], p) <= 0) upper.pop(); upper.push(p); }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

function graphExpandHull(hull, pad) {
  // Expand hull outward by pad pixels
  const cx = hull.reduce((s, p) => s + p.x, 0) / hull.length;
  const cy = hull.reduce((s, p) => s + p.y, 0) / hull.length;
  return hull.map(p => {
    const dx = p.x - cx, dy = p.y - cy;
    const dist = Math.sqrt(dx*dx + dy*dy) || 1;
    return { x: p.x + (dx/dist) * pad, y: p.y + (dy/dist) * pad };
  });
}

function graphApplyViewBox() {
  const svg = document.getElementById('graph-svg');
  const W = svg.clientWidth || 500;
  const H = parseInt(svg.getAttribute('height')) || 520;
  const vw = W / graphZoom, vh = H / graphZoom;
  svg.setAttribute('viewBox', `${graphPanX} ${graphPanY} ${vw} ${vh}`);
}

function graphRenderSvg() {
  const svg = document.getElementById('graph-svg');
  svg.innerHTML = '';
  graphApplyViewBox();
  const nodes = graphData.nodes;
  const positions = graphNodePositions;
  if (!nodes.length || !positions.length) return;

  // Precompute degree per node (для node-size-by-degree)
  window._graphDegree = new Array(nodes.length).fill(0);
  (graphData.edges || []).forEach(e => {
    if (typeof e.from === 'number') window._graphDegree[e.from]++;
    if (typeof e.to === 'number') window._graphDegree[e.to]++;
  });
  (graphData.directed_edges || []).forEach(pair => {
    if (Array.isArray(pair) && pair.length === 2) {
      window._graphDegree[pair[0]]++;
      window._graphDegree[pair[1]]++;
    }
  });

  const nodeCluster = new Array(nodes.length).fill(-1);
  (graphData.clusters || []).forEach((cl, ci) => cl.forEach(idx => { nodeCluster[idx] = ci; }));
  const clusterColors = graphClusterColors;
  const depths = nodes.map(n => n.depth || 0);
  const maxDepth = Math.max(0, ...depths);

  // Draw cluster hulls
  (graphData.clusters || []).forEach((cl, ci) => {
    const pts = cl.map(idx => positions[idx]).filter(Boolean);
    if (pts.length < 2) return;
    const color = clusterColors[ci % clusterColors.length];
    if (pts.length === 2) {
      // Just a line between two points
      const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      line.setAttribute('x1', pts[0].x); line.setAttribute('y1', pts[0].y);
      line.setAttribute('x2', pts[1].x); line.setAttribute('y2', pts[1].y);
      line.setAttribute('stroke', color); line.setAttribute('stroke-width', 20);
      line.setAttribute('stroke-opacity', 0.08); line.setAttribute('stroke-linecap', 'round');
      svg.appendChild(line);
    } else {
      const hull = graphExpandHull(graphConvexHull(pts), 25);
      const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
      path.setAttribute('d', 'M' + hull.map(p => p.x+','+p.y).join('L') + 'Z');
      path.setAttribute('fill', color); path.setAttribute('fill-opacity', '0.07');
      path.setAttribute('stroke', color); path.setAttribute('stroke-opacity', '0.15');
      path.setAttribute('stroke-width', '1');
      path.style.pointerEvents = 'none';
      svg.appendChild(path);
    }
  });

  // Arrowhead marker for directed edges
  const defs = document.createElementNS('http://www.w3.org/2000/svg', 'defs');
  const marker = document.createElementNS('http://www.w3.org/2000/svg', 'marker');
  marker.setAttribute('id', 'arrowhead'); marker.setAttribute('markerWidth', '8');
  marker.setAttribute('markerHeight', '6'); marker.setAttribute('refX', '8');
  marker.setAttribute('refY', '3'); marker.setAttribute('orient', 'auto');
  const arrow = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
  arrow.setAttribute('points', '0 0, 8 3, 0 6'); arrow.setAttribute('fill', '#c4b5fd');
  marker.appendChild(arrow); defs.appendChild(marker); svg.appendChild(defs);

  // Build directed edge lookup: "from,to" → true
  const directedSet = new Set();
  graphDirectedEdges.forEach(([a, b]) => directedSet.add(a + ',' + b));

  // Walk path edge set for highlighting
  const walkEdgeSet = new Set();
  if (_graphWalkPath && _graphWalkPath.length > 1) {
    for (let wi = 0; wi < _graphWalkPath.length - 1; wi++) {
      walkEdgeSet.add(_graphWalkPath[wi] + ',' + _graphWalkPath[wi+1]);
      walkEdgeSet.add(_graphWalkPath[wi+1] + ',' + _graphWalkPath[wi]);
    }
  }

  // Draw edges — color by similarity strength
  graphData.edges.forEach(e => {
    const a = positions[e.from], b = positions[e.to];
    if (!a || !b) return;
    // Check if this edge is directed (elaborate)
    const isDirected = directedSet.has(e.from + ',' + e.to) || directedSet.has(e.to + ',' + e.from);
    const dirFrom = directedSet.has(e.from + ',' + e.to) ? e.from : (directedSet.has(e.to + ',' + e.from) ? e.to : -1);

    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    // For directed edges, shorten line to not overlap node
    let x1 = a.x, y1 = a.y, x2 = b.x, y2 = b.y;
    if (isDirected) {
      const target = dirFrom === e.from ? b : a;
      const source = dirFrom === e.from ? a : b;
      const dx = target.x - source.x, dy = target.y - source.y;
      const dist = Math.sqrt(dx*dx + dy*dy) || 1;
      x1 = source.x; y1 = source.y;
      x2 = target.x - (dx/dist) * 12; y2 = target.y - (dy/dist) * 12;
    }
    line.setAttribute('x1', x1); line.setAttribute('y1', y1);
    line.setAttribute('x2', x2); line.setAttribute('y2', y2);

    if (e.relation === 'supports') {
      line.setAttribute('stroke', '#10b981');
      line.setAttribute('stroke-width', 2);
      line.setAttribute('stroke-opacity', 0.7);
      line.setAttribute('marker-end', 'url(#arrowhead)');
    } else if (e.relation === 'contradicts') {
      line.setAttribute('stroke', '#ef4444');
      line.setAttribute('stroke-width', 2);
      line.setAttribute('stroke-opacity', 0.7);
      line.setAttribute('stroke-dasharray', '6,3');
      line.setAttribute('marker-end', 'url(#arrowhead)');
    } else if (isDirected) {
      line.setAttribute('stroke', '#c4b5fd');
      line.setAttribute('stroke-width', 2);
      line.setAttribute('stroke-opacity', 0.7);
      line.setAttribute('marker-end', 'url(#arrowhead)');
    } else if (e.manual) {
      line.setAttribute('stroke', '#a78bfa');
      line.setAttribute('stroke-width', 2);
      line.setAttribute('stroke-opacity', 0.8);
      line.setAttribute('stroke-dasharray', '6,3');
    } else {
      const tp = Math.max(0, Math.min(1, e.tp || e.weight || 0));
      line.setAttribute('stroke', '#94a3b8');
      line.setAttribute('stroke-width', 1 + tp * 5);
      line.setAttribute('stroke-opacity', 0.3 + tp * 0.6);
    }
    // Walk path override: bright green
    const isWalkEdge = walkEdgeSet.has(e.from + ',' + e.to);
    if (isWalkEdge) {
      line.setAttribute('stroke', '#10b981');
      line.setAttribute('stroke-width', 4);
      line.setAttribute('stroke-opacity', 0.9);
    }
    // Edge title for native browser tooltip on hover
    const tpVal = (e.tp || 0).toFixed(2);
    const tpRev = (e.tp_rev || 0).toFixed(2);
    const wVal = (e.weight || 0).toFixed(2);
    const title = document.createElementNS('http://www.w3.org/2000/svg', 'title');
    const rel = e.relation || 'similarity';
    title.textContent = '#' + e.from + '\u2192#' + e.to + ': P=' + tpVal + '  |  #' + e.to + '\u2192#' + e.from + ': P=' + tpRev + '  |  sim=' + wVal + '  |  ' + rel;
    line.appendChild(title);
    line.style.pointerEvents = 'stroke';
    svg.appendChild(line);
  });

  // Draw directed edges that are NOT covered by similarity edges
  const edgeSet = new Set();
  graphData.edges.forEach(e => { edgeSet.add(e.from+','+e.to); edgeSet.add(e.to+','+e.from); });
  graphDirectedEdges.forEach(([from, to]) => {
    if (edgeSet.has(from+','+to)) return;  // already drawn above
    const a = positions[from], b = positions[to];
    if (!a || !b) return;
    const dx = b.x - a.x, dy = b.y - a.y;
    const dist = Math.sqrt(dx*dx + dy*dy) || 1;
    const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
    line.setAttribute('x1', a.x); line.setAttribute('y1', a.y);
    line.setAttribute('x2', b.x - (dx/dist) * 12); line.setAttribute('y2', b.y - (dy/dist) * 12);
    line.setAttribute('stroke', '#fbbf24');
    line.setAttribute('stroke-width', 1.5);
    line.setAttribute('stroke-opacity', 0.5);
    line.setAttribute('stroke-dasharray', '4,4');
    line.setAttribute('marker-end', 'url(#arrowhead)');
    svg.appendChild(line);
  });

  // In flow mode, detect dead-end nodes (no outgoing directed edges)
  const hasChildren = new Set();
  if (graphFlowMode) {
    graphDirectedEdges.forEach(([from, to]) => hasChildren.add(from));
  }

  // Draw nodes
  positions.forEach((p, i) => {
    if (!p) return;
    const ci = nodeCluster[i];
    const color = ci >= 0 ? clusterColors[ci % clusterColors.length] : '#64748b';
    const isSelected = i === graphSelectedNode;
    const isCollapsed = graphCollapsedNodes.has(i);
    const isHub = graphHubNodes.has(i);
    const nodeDepth = (graphData.nodes[i] && graphData.nodes[i].depth);
    const isTopicRoot = nodeDepth === -1;
    const isDeadEnd = graphFlowMode && !hasChildren.has(i) && nodeDepth > 0;
    const isCollapseSelected = graphManualCollapseMode && graphManualCollapseSet.has(i);

    // Hub halo (drawn behind the node)
    if (isHub && !isCollapsed) {
      const halo = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      halo.setAttribute('cx', p.x); halo.setAttribute('cy', p.y);
      halo.setAttribute('r', 18);
      halo.setAttribute('fill', 'none');
      halo.setAttribute('stroke', '#c4b5fd');
      halo.setAttribute('stroke-width', 2);
      halo.setAttribute('stroke-opacity', 0.4);
      halo.setAttribute('stroke-dasharray', '4,3');
      halo.style.pointerEvents = 'none';
      svg.appendChild(halo);
    }

    // Trap indicator (red dashed ring)
    const isTrap = _graphTraps && _graphTraps.includes(i);
    if (isTrap && !isCollapsed && !isTopicRoot) {
      const trap = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      trap.setAttribute('cx', p.x); trap.setAttribute('cy', p.y);
      trap.setAttribute('r', 16);
      trap.setAttribute('fill', 'none');
      trap.setAttribute('stroke', '#ef4444');
      trap.setAttribute('stroke-width', 2);
      trap.setAttribute('stroke-opacity', 0.7);
      trap.setAttribute('stroke-dasharray', '3,3');
      trap.style.pointerEvents = 'none';
      svg.appendChild(trap);
    }

    // Walk path highlight
    const isOnWalkPath = _graphWalkPath && _graphWalkPath.includes(i);

    // Confidence border (grey=low → blue=medium → green=high)
    const nodeConf = (graphData.nodes[i] && graphData.nodes[i].confidence != null) ? graphData.nodes[i].confidence : 0.5;
    let confColor;
    if (isCollapseSelected) {
      confColor = '#f43f5e';
    } else if (isTopicRoot) {
      confColor = '#e2e8f0';
    } else if (nodeConf < 0.33) {
      // Low: grey → blue
      const t = nodeConf / 0.33;
      confColor = `rgb(${Math.round(148 - t * 88)},${Math.round(163 - t * 33)},${Math.round(184 + t * 71)})`;
    } else if (nodeConf < 0.66) {
      // Medium: blue → teal
      const t = (nodeConf - 0.33) / 0.33;
      confColor = `rgb(${Math.round(60 - t * 44)},${Math.round(130 + t * 53)},${Math.round(255 - t * 124)})`;
    } else {
      // High: teal → green
      const t = (nodeConf - 0.66) / 0.34;
      confColor = `rgb(${Math.round(16 + t * 0)},${Math.round(183 + t * 2)},${Math.round(131 - t * 2)})`;
    }

    if (isTopicRoot) {
      // Topic root: diamond shape
      const size = isSelected ? 18 : 16;
      const diamond = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
      diamond.setAttribute('points',
        `${p.x},${p.y-size} ${p.x+size},${p.y} ${p.x},${p.y+size} ${p.x-size},${p.y}`);
      diamond.setAttribute('fill', '#f59e0b');
      diamond.setAttribute('stroke', isSelected ? '#facc15' : '#fbbf24');
      diamond.setAttribute('stroke-width', isSelected ? 3 : 2);
      diamond.style.cursor = 'pointer';
      diamond.dataset.nodeIdx = i;
      svg.appendChild(diamond);
    } else if (isCollapsed) {
      // Collapsed nodes: rounded rectangle (diamond-like)
      const size = isSelected ? 16 : 13;
      const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      rect.setAttribute('x', p.x - size); rect.setAttribute('y', p.y - size);
      rect.setAttribute('width', size * 2); rect.setAttribute('height', size * 2);
      rect.setAttribute('rx', 4); rect.setAttribute('ry', 4);
      rect.setAttribute('fill', color);
      rect.setAttribute('stroke', isSelected ? '#facc15' : confColor);
      rect.setAttribute('stroke-width', isSelected ? 3 : (isCollapseSelected ? 3 : 1.5));
      rect.style.cursor = 'pointer';
      if (isDeadEnd) rect.setAttribute('opacity', 0.45);
      rect.dataset.nodeIdx = i;
      svg.appendChild(rect);
    } else {
      // Normal nodes: circle (with type-specific styling)
      const nodeType = (graphData.nodes[i] && graphData.nodes[i].type) || 'thought';
      const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      circle.setAttribute('cx', p.x); circle.setAttribute('cy', p.y);
      // Size by degree — хабы (много связей) визуально крупнее. Base 8,
      // +0.6 за edge, max 16. Selected всегда 14.
      const deg = (window._graphDegree && window._graphDegree[i]) || 0;
      const degBoost = Math.min(8, deg * 0.6);
      const baseR = isSelected ? 14 : (ci >= 0 ? 11 : 8);
      circle.setAttribute('r', isSelected ? 14 : Math.round(baseR + degBoost));
      circle.setAttribute('fill', color);
      let strokeColor = isSelected ? '#facc15' : (isOnWalkPath ? '#10b981' : confColor);
      let strokeWidth = isSelected ? 3 : (isOnWalkPath ? 3 : (isCollapseSelected ? 3 : 1.5));
      // Type-specific visuals
      if (nodeType === 'hypothesis') {
        circle.setAttribute('stroke-dasharray', '4,2');
        if (!isSelected) strokeColor = '#a78bfa'; // purple dashed for hypothesis
      } else if (nodeType === 'evidence') {
        if (!isSelected) strokeColor = '#06b6d4'; // cyan for evidence
        strokeWidth = isSelected ? 3 : 2.5;
      } else if (nodeType === 'fact') {
        if (!isSelected) strokeColor = '#10b981'; // green solid for fact
        strokeWidth = isSelected ? 3 : 2.5;
      } else if (nodeType === 'question') {
        circle.setAttribute('stroke-dasharray', '6,3');
        if (!isSelected) strokeColor = '#f59e0b'; // amber dashed for question
      } else if (nodeType === 'goal') {
        if (!isSelected) strokeColor = '#f43f5e'; // rose for goal (point B)
        strokeWidth = isSelected ? 3 : 3;
        circle.setAttribute('stroke-dasharray', '8,2');
      } else if (nodeType === 'action') {
        // Action Memory: orange. Оттенок по actor (baddle — солид, user — dashed).
        // Fill более насыщенный если action закрыт outcome'ом.
        const node = graphData.nodes[i] || {};
        const actor = node.actor || 'baddle';
        const closed = !!node.closed;
        if (!isSelected) strokeColor = '#f97316'; // orange
        strokeWidth = isSelected ? 3 : (closed ? 2.5 : 2);
        if (actor === 'user') circle.setAttribute('stroke-dasharray', '3,3');
        if (!closed) circle.setAttribute('opacity', 0.65); // open — более блеклый
      } else if (nodeType === 'outcome') {
        // Action Memory outcome: зелёный/красный по знаку delta_sync_error.
        // Negative delta = sync_error упал = good (зелёный).
        const node = graphData.nodes[i] || {};
        const delta = Number(node.delta_sync_error || 0);
        if (!isSelected) {
          if (delta < -0.02) strokeColor = '#22c55e';      // green — good
          else if (delta > 0.02) strokeColor = '#ef4444';   // red — bad
          else strokeColor = '#64748b';                       // gray — neutral
        }
        strokeWidth = isSelected ? 3 : 2.5;
      } else if (nodeType === 'activity') {
        // Activity timeplayer-node: цвет по activity_category, кольцо-индикатор done
        const node = graphData.nodes[i] || {};
        const catColors = {
          work: '#6366f1', food: '#f59e0b', health: '#10b981',
          social: '#ec4899', learning: '#8b5cf6',
        };
        const actFill = catColors[node.activity_category] || '#52525b';
        circle.setAttribute('fill', actFill);
        if (!isSelected) strokeColor = node.activity_done ? '#166534' : '#ef4444';
        strokeWidth = isSelected ? 3 : 2;
        if (!node.activity_done) circle.setAttribute('stroke-dasharray', '3,2');
      }
      circle.setAttribute('stroke', strokeColor);
      circle.setAttribute('stroke-width', strokeWidth);
      circle.style.cursor = 'pointer';
      if (isDeadEnd) circle.setAttribute('opacity', 0.45);
      circle.dataset.nodeIdx = i;
      svg.appendChild(circle);
    }

    // Label
    const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    const fontSize = (isCollapsed || isTopicRoot) ? 12 : 11;
    label.setAttribute('fill', isTopicRoot ? '#fbbf24' : '#94a3b8');
    label.setAttribute('font-size', fontSize);
    if (isCollapsed || isTopicRoot) label.setAttribute('font-weight', 'bold');
    label.style.pointerEvents = 'none';
    if (isDeadEnd) label.setAttribute('opacity', 0.45);

    if (graphFlowMode) {
      // Flow mode: text to the right of node, up to 2 lines
      const nodeR = isCollapsed ? 16 : (isSelected ? 14 : 11);
      const lx = p.x + nodeR + 6;
      label.setAttribute('text-anchor', 'start');
      const maxChars = 35;
      const text = nodes[i].text;
      if (text.length <= maxChars) {
        label.setAttribute('x', lx);
        label.setAttribute('y', p.y + 4);
        label.textContent = text;
      } else {
        // Word-wrap into 2 lines
        const words = text.split(/\s+/);
        let line1 = '', line2 = '';
        for (const w of words) {
          if (!line1 || (line1 + ' ' + w).length <= maxChars) {
            line1 = line1 ? line1 + ' ' + w : w;
          } else {
            line2 = line2 ? line2 + ' ' + w : w;
          }
        }
        if (line2.length > maxChars) line2 = line2.slice(0, maxChars - 3) + '...';
        const t1 = document.createElementNS('http://www.w3.org/2000/svg', 'tspan');
        t1.setAttribute('x', lx); t1.setAttribute('dy', '0');
        t1.textContent = line1;
        const t2 = document.createElementNS('http://www.w3.org/2000/svg', 'tspan');
        t2.setAttribute('x', lx); t2.setAttribute('dy', String(fontSize + 2));
        t2.textContent = line2;
        label.appendChild(t1); label.appendChild(t2);
        label.setAttribute('y', p.y - 2);
      }
    } else {
      // Free mode: text above node, single line
      label.setAttribute('x', p.x);
      label.setAttribute('y', p.y - (isCollapsed ? 20 : 16));
      label.setAttribute('text-anchor', 'middle');
      const maxLen = 25;
      const short = nodes[i].text.length > maxLen ? nodes[i].text.slice(0, maxLen - 1) + '...' : nodes[i].text;
      label.textContent = short;
    }
    svg.appendChild(label);
  });

  // (Topic diamonds are now real nodes — no pseudo-rendering needed)

  // Tooltip element (reused)
  let tooltip = document.getElementById('graph-tooltip');
  if (!tooltip) {
    tooltip = document.createElement('div');
    tooltip.id = 'graph-tooltip';
    tooltip.style.cssText = 'position:absolute;background:#f7f6f3;border:1px solid #e0ddd8;color:#37352f;padding:6px 10px;border-radius:2px;font-size:12px;max-width:300px;pointer-events:none;display:none;z-index:50;white-space:pre-wrap;word-wrap:break-word;box-shadow:0 2px 8px rgba(0,0,0,0.12);';
    document.getElementById('graph-svg-wrap').appendChild(tooltip);
  }
}

function graphDrawSvg(gentle) {
  graphInitPositions();
  if (graphFlowMode) {
    graphRunFlowLayout();
    graphRenderSvg();
    if (graphSimTimer) cancelAnimationFrame(graphSimTimer);
    graphSimTimer = null;
    return;
  }
  // Free mode: deterministic radial layout
  graphRunFreeLayout();
  graphRenderSvg();
  if (graphSimTimer) cancelAnimationFrame(graphSimTimer);
  graphSimTimer = null;
}

// ── Drag, Tooltip, Context Menu, Keyboard ─────────────────────────────────
(function initGraphInteractions() {
  const svg = document.getElementById('graph-svg');
  if (!svg) return;
  let dragMoved = false;
  let graphPanning = false;
  let graphPanStart = { mx: 0, my: 0, px: 0, py: 0 };

  function getNodeTarget(e) {
    if (!e.target.closest) return null;
    return e.target.closest('[data-node-idx]');
  }

  function getSvgPoint(e) {
    const rect = svg.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    // Convert screen coords to SVG coords accounting for viewBox zoom/pan
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const W = svg.clientWidth || 500;
    const H = parseInt(svg.getAttribute('height')) || 520;
    return { x: graphPanX + px / graphZoom, y: graphPanY + py / graphZoom };
  }

  function onDown(e) {
    const target = getNodeTarget(e);
    if (!target) {
      // Background drag → pan
      if (e.target === svg || e.target.closest('svg') === svg) {
        e.preventDefault();
        graphPanning = true;
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const clientY = e.touches ? e.touches[0].clientY : e.clientY;
        graphPanStart = { mx: clientX, my: clientY, px: graphPanX, py: graphPanY };
      }
      return;
    }
    const idx = parseInt(target.dataset.nodeIdx);
    if (isNaN(idx) || idx < 0 || idx >= graphNodePositions.length) return;
    e.preventDefault();
    graphDragIdx = idx;
    dragMoved = false;
    const pt = getSvgPoint(e);
    graphDragOffset.x = graphNodePositions[idx].x - pt.x;
    graphDragOffset.y = graphNodePositions[idx].y - pt.y;
    graphNodePositions[idx].fixed = true;
  }

  function onMove(e) {
    if (graphPanning) {
      e.preventDefault();
      const clientX = e.touches ? e.touches[0].clientX : e.clientX;
      const clientY = e.touches ? e.touches[0].clientY : e.clientY;
      graphPanX = graphPanStart.px - (clientX - graphPanStart.mx) / graphZoom;
      graphPanY = graphPanStart.py - (clientY - graphPanStart.my) / graphZoom;
      graphApplyViewBox();
      return;
    }
    if (graphDragIdx < 0) return;
    e.preventDefault();
    dragMoved = true;
    const pt = getSvgPoint(e);
    const node = graphNodePositions[graphDragIdx];
    node.x = pt.x + graphDragOffset.x;
    node.y = pt.y + graphDragOffset.y;
    graphRenderSvg();
  }

  function onUp(e) {
    if (graphPanning) { graphPanning = false; return; }
    if (graphDragIdx < 0) return;
    const idx = graphDragIdx;
    graphDragIdx = -1;
    graphNodePositions[idx].fixed = false;
    if (!dragMoved) {
      graphNodeClick(idx);
    }
  }

  svg.addEventListener('mousedown', onDown);
  svg.addEventListener('touchstart', onDown, { passive: false });
  window.addEventListener('mousemove', onMove);
  window.addEventListener('touchmove', onMove, { passive: false });
  window.addEventListener('mouseup', onUp);
  window.addEventListener('touchend', onUp);

  // ── Zoom on scroll wheel ──
  svg.addEventListener('wheel', function(e) {
    e.preventDefault();
    const rect = svg.getBoundingClientRect();
    const W = svg.clientWidth || 500;
    const H = parseInt(svg.getAttribute('height')) || 520;
    // Mouse position in SVG coords before zoom
    const mx = graphPanX + (e.clientX - rect.left) / graphZoom;
    const my = graphPanY + (e.clientY - rect.top) / graphZoom;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const newZoom = Math.max(0.2, Math.min(10, graphZoom * factor));
    // Adjust pan so point under cursor stays fixed
    graphPanX = mx - (e.clientX - rect.left) / newZoom;
    graphPanY = my - (e.clientY - rect.top) / newZoom;
    graphZoom = newZoom;
    graphApplyViewBox();
  }, { passive: false });

  // ── Tooltip on hover ──
  svg.addEventListener('mousemove', function(e) {
    const target = getNodeTarget(e);
    const tooltip = document.getElementById('graph-tooltip');
    if (!tooltip) return;
    if (target && graphDragIdx < 0 && !graphPanning) {
      const idx = parseInt(target.dataset.nodeIdx);
      if (idx >= 0 && idx < graphData.nodes.length) {
        const node = graphData.nodes[idx];
        const entData = (node && node.entropy) || {};
        const avg = (entData.avg || 0).toFixed(2);
        const unc = ((entData.unc || 0) * 100).toFixed(0);
        tooltip.textContent = node.text + (entData.avg ? '\n[ent: ' + avg + '  unc: ' + unc + '%]' : '');
        const rect = svg.getBoundingClientRect();
        tooltip.style.left = (e.clientX - rect.left + 15) + 'px';
        tooltip.style.top = (e.clientY - rect.top - 10) + 'px';
        tooltip.style.display = '';
        return;
      }
    }
    tooltip.style.display = 'none';
  });
  svg.addEventListener('mouseleave', function() {
    const tooltip = document.getElementById('graph-tooltip');
    if (tooltip) tooltip.style.display = 'none';
  });

  // ── Context menu ──
  svg.addEventListener('contextmenu', function(e) {
    const target = getNodeTarget(e);
    if (!target) return;
    e.preventDefault();
    const idx = parseInt(target.dataset.nodeIdx);
    if (isNaN(idx) || idx < 0 || idx >= graphData.nodes.length) return;
    graphSelectedNode = idx;
    graphRenderSvg();
    graphShowDetail(idx);
    graphShowContextMenu(e, idx);
  });
})();

