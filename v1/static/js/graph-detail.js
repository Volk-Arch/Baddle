// ── Node detail panel (right side) + context menu + Smart DC ──────────
//
// Detail panel живёт справа от SVG; открывается при click на ноду.
// Содержит: text edit, confidence slider, expand / elaborate / smart DC.
//
// Context menu (right-click) + graphAsk (LLM «спросить ещё раз»).
//
// Smart DC (Deep Cognition): pro vs contra рассуждение → synthesis +
// confidence. graphSmartDCDeepen / Apply / Add — result handlers.
//
// State: _graphPrevSelected — для clear-on-deselect highlight
//
// Зависит от global'ов: graphData / graphSelectedNode / graphSaveUndo /
// graphUpdateView / graphRenderSvg / graphGetParams / _esc.

function graphShowContextMenu(e, idx) {
  let menu = document.getElementById('graph-context-menu');
  if (!menu) {
    menu = document.createElement('div');
    menu.id = 'graph-context-menu';
    menu.style.cssText = 'position:fixed;background:#f7f6f3;border:1px solid #e0ddd8;border-radius:2px;padding:4px 0;z-index:100;min-width:140px;box-shadow:0 2px 8px rgba(0,0,0,0.12);';
    document.body.appendChild(menu);
  }
  const node = graphData.nodes[idx] || {};
  const nodeType = node.type || 'thought';

  const groups = [
    { label: 'Generative', icon: '💡', items: [
      { label: 'Brainstorm', action: 'graphBrainstorm(' + idx + ')' },
      { label: 'Expand', action: 'openStudio("expand_preview")' },
      { label: 'Elaborate', action: 'openStudio("elaborate_preview")' },
    ]},
    { label: 'Verification', icon: '⚡', items: [
      { label: 'Smart DC', action: 'graphSmartDC()' },
      { label: 'Ask', action: 'graphAsk(' + idx + ')' },
    ]},
    { label: 'Structural', icon: '✎', items: [
      { label: 'Rephrase', action: 'openStudio("rephrase")' },
      { label: 'Edit', action: 'graphDetailEdit()' },
    ]},
    { label: 'Navigation', icon: '🔍', items: [
      { label: 'Walk', action: 'graphWalk()' },
      { label: 'Pump to...', action: 'graphPumpStart(' + idx + ')' },
    ]},
  ];

  const itemStyle = 'padding:3px 16px 3px 24px;cursor:pointer;color:#37352f;font-size:13px;';
  const hoverIn = "this.style.background='#e8f4fd'";
  const hoverOut = "this.style.background=''";

  let html = '';
  groups.forEach((g, gi) => {
    if (gi > 0) html += '<div style="border-top:1px solid #e0ddd8;margin:2px 0"></div>';
    html += '<div style="padding:3px 16px;color:#9ca3af;font-size:10px;font-weight:600;letter-spacing:0.5px">' + g.icon + ' ' + g.label.toUpperCase() + '</div>';
    g.items.forEach(item => {
      if (item.show === false) return;
      html += '<div onclick="' + item.action + ';graphHideContextMenu()" style="' + itemStyle + '" onmouseover="' + hoverIn + '" onmouseout="' + hoverOut + '">' + item.label + '</div>';
    });
  });

  // Type & Delete
  html += '<div style="border-top:1px solid #e0ddd8;margin:2px 0"></div>';
  const types = ['hypothesis', 'fact', 'question'];
  types.forEach(t => {
    if (t !== nodeType) {
      html += '<div onclick="graphSetNodeType(&quot;' + t + '&quot;);graphHideContextMenu()" style="' + itemStyle + '" onmouseover="' + hoverIn + '" onmouseout="' + hoverOut + '">Type: ' + t + '</div>';
    }
  });
  html += '<div style="border-top:1px solid #e0ddd8;margin:2px 0"></div>';
  html += '<div onclick="graphRemoveThought(' + idx + ');graphHideContextMenu()" style="' + itemStyle + 'color:#ef4444;" onmouseover="' + hoverIn + '" onmouseout="' + hoverOut + '">✕ Delete</div>';

  menu.innerHTML = html;
  menu.style.left = e.clientX + 'px';
  menu.style.top = e.clientY + 'px';
  menu.style.display = '';
  // Close on click outside
  setTimeout(() => document.addEventListener('click', graphHideContextMenu, { once: true }), 0);
}

function graphHideContextMenu() {
  const menu = document.getElementById('graph-context-menu');
  if (menu) menu.style.display = 'none';
}

let _graphPrevSelected = -1;
function graphShowDetail(idx) {
  const panel = document.getElementById('graph-detail');
  if (idx < 0 || idx >= graphData.nodes.length) {
    panel.style.display = 'none';
    _graphPrevSelected = -1;
    return;
  }
  // Hebb: strengthen edge between previous and current selection
  if (_graphPrevSelected >= 0 && _graphPrevSelected !== idx) {
    fetch('/graph/navigate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({from: _graphPrevSelected, to: idx})
    }).catch(() => {});
  }
  _graphPrevSelected = idx;
  panel.style.display = '';
  const node = graphData.nodes[idx];
  const text = node.text;
  const entData = (node && node.entropy) || {};
  const detailView = document.getElementById('graph-detail-view');
  detailView.textContent = text;
  document.getElementById('graph-detail-edit-wrap').style.display = 'none';
  document.getElementById('graph-detail-view').style.display = '';
  document.getElementById('graph-detail-edit-btn').textContent = 'Edit';
  // Confidence slider
  const conf = (node && node.confidence != null) ? node.confidence : 0.5;
  const slider = document.getElementById('graph-detail-conf-slider');
  slider.value = Math.round(conf * 100);
  document.getElementById('graph-detail-conf-value').textContent = Math.round(conf * 100) + '%';
  slider.dataset.nodeIdx = idx;
  // Node type selector
  const typeSelect = document.getElementById('graph-detail-type');
  typeSelect.value = node.type || 'thought';
  // Show α/β for hypothesis nodes
  let abDiv = document.getElementById('graph-detail-ab');
  if (!abDiv) {
    abDiv = document.createElement('div');
    abDiv.id = 'graph-detail-ab';
    abDiv.style.cssText = 'font-size:11px;margin-bottom:4px;';
    document.getElementById('graph-detail-confidence').after(abDiv);
  }
  const ab = (graphData._alpha_beta || {})[String(idx)];
  if (node.type === 'hypothesis' && ab) {
    const total = ab.alpha + ab.beta;
    const aPct = total > 0 ? Math.round(ab.alpha / total * 100) : 50;
    const bPct = 100 - aPct;
    abDiv.innerHTML = '<span style="color:#10b981">\u03B1=' + ab.alpha.toFixed(1) + ' (' + aPct + '%)</span>'
      + ' <span style="color:#64748b">|</span> '
      + '<span style="color:#ef4444">\u03B2=' + ab.beta.toFixed(1) + ' (' + bPct + '%)</span>'
      + ' <span style="color:#64748b">| evidence: ' + ab.evidence.length + '</span>'
      + '<div style="height:4px;background:#f0efeb;border-radius:2px;margin-top:2px;display:flex">'
      + '<div style="height:4px;background:#10b981;width:' + aPct + '%;border-radius:2px 0 0 2px"></div>'
      + '<div style="height:4px;background:#ef4444;width:' + bPct + '%;border-radius:0 2px 2px 0"></div>'
      + '</div>';
    // "What changes the mind?" — list evidence sorted by strength
    if (ab.evidence.length > 0) {
      const sorted = [...ab.evidence].sort((a, b) => b.strength - a.strength);
      abDiv.innerHTML += '<div style="margin-top:4px;color:#64748b;font-size:10px">Evidence (strongest first):</div>';
      sorted.forEach(ev => {
        const evNode = graphData.nodes[ev.idx];
        const evText = evNode ? evNode.text.slice(0, 60) : '?';
        const evColor = ev.relation === 'supports' ? '#10b981' : '#ef4444';
        const evSign = ev.relation === 'supports' ? '\u2713' : '\u2717';
        abDiv.innerHTML += '<div onclick="graphSelectFromList(' + ev.idx + ')" style="cursor:pointer;font-size:10px;color:#9ca3af;padding:1px 0" '
          + 'onmouseover="this.style.color=\'#37352f\'" onmouseout="this.style.color=\'#9ca3af\'">'
          + '<span style="color:' + evColor + '">' + evSign + ' ' + ev.strength.toFixed(1) + '</span> '
          + '#' + ev.idx + ' ' + evText + '...</div>';
      });
    }
    abDiv.style.display = '';
  } else {
    abDiv.style.display = 'none';
  }
  // Color dot by cluster
  const nodeClusterArr = new Array(graphData.nodes.length).fill(-1);
  (graphData.clusters || []).forEach((cl, ci) => cl.forEach(j => { nodeClusterArr[j] = ci; }));
  const ci = nodeClusterArr[idx];
  const color = ci >= 0 ? graphClusterColors[ci % graphClusterColors.length] : '#64748b';
  document.getElementById('graph-detail-dot').style.color = color;
  // Show source (parent) if this node was created via expand/elaborate
  const sourceDiv = document.getElementById('graph-detail-source');
  const sourceText = document.getElementById('graph-detail-source-text');
  let parentIdx = -1;
  graphDirectedEdges.forEach(([from, to]) => { if (to === idx) parentIdx = from; });
  if (parentIdx >= 0 && parentIdx < graphData.nodes.length) {
    const pt = graphData.nodes[parentIdx].text;
    sourceText.textContent = pt;
    sourceDiv.style.display = '';
  } else {
    sourceDiv.style.display = 'none';
  }
  // Show connected edges with tp values
  let edgesHtml = '';
  const edges = graphData.edges || [];
  const connEdges = edges.filter(e => e.from === idx || e.to === idx);
  if (connEdges.length) {
    edgesHtml = '<details style="margin-top:8px;border-top:1px solid #e0ddd8;padding-top:6px">'
      + '<summary style="color:#64748b;font-size:11px;cursor:pointer;user-select:none">Edges (' + connEdges.length + ')</summary>';
    connEdges.forEach(e => {
      const other = e.from === idx ? e.to : e.from;
      const tp = e.from === idx ? (e.tp || 0) : (e.tp_rev || 0);
      const otherText = (graphData.nodes[other] && graphData.nodes[other].text || '').slice(0, 50);
      const barWidth = Math.round(tp * 100);
      edgesHtml += '<div onclick="graphSelectFromList(' + other + ')" style="font-size:11px;color:#9ca3af;padding:2px 0;cursor:pointer" '
        + 'onmouseover="this.style.color=\'#37352f\'" onmouseout="this.style.color=\'#9ca3af\'">'
        + '<span style="color:#10b981;font-weight:bold;width:35px;display:inline-block">P=' + tp.toFixed(2) + '</span> '
        + '<span style="color:#64748b">#' + other + '</span> ' + otherText + '...'
        + '<div style="height:2px;background:#f0efeb;margin-top:1px;border-radius:1px">'
        + '<div style="height:2px;background:#10b981;width:' + barWidth + '%;border-radius:1px"></div></div>'
        + '</div>';
    });
    edgesHtml += '</details>';
  }
  // Timestamp info
  let timeHtml = '';
  const created = node.created_at;
  const accessed = node.last_accessed;
  if (created) {
    const fmt = (iso) => {
      try { const d = new Date(iso); return d.toLocaleString(); } catch(e) { return iso; }
    };
    timeHtml = '<div style="margin-top:6px;font-size:10px;color:#64748b">'
      + 'Created: ' + fmt(created);
    if (accessed && accessed !== created) {
      timeHtml += ' | Last: ' + fmt(accessed);
    }
    timeHtml += '</div>';
  }
  // Append timestamp + edges to detail view
  document.getElementById('graph-detail-view').insertAdjacentHTML('beforeend', timeHtml + edgesHtml);
}

// При загрузке Lab — если в localStorage стоит lab-focus-node
// (поставлен из Baddle cross-search), фокусируемся на этой ноде.
// Lab не грузит граф автоматически при открытии, поэтому сами дёргаем
// /graph/recalc чтобы graphData заполнился перед focus.
(function labFocusFromStorage() {
  if (window.location.pathname !== '/lab') return;
  let idx = null;
  try { idx = localStorage.getItem('lab-focus-node'); } catch(e) { return; }
  if (idx === null || idx === undefined) return;
  idx = parseInt(idx, 10);
  if (!isFinite(idx) || idx < 0) { localStorage.removeItem('lab-focus-node'); return; }

  const doFocus = () => {
    try {
      localStorage.removeItem('lab-focus-node');
      graphSelectFromList(idx);
    } catch(e) { /* silent */ }
  };

  const ensureLoadedAndFocus = async () => {
    // Если graphData уже есть и содержит ноду — focus сразу
    if (window.graphData && graphData.nodes && graphData.nodes[idx]) {
      return doFocus();
    }
    // Иначе дёргаем /graph/recalc чтобы Lab подтянул граф
    try {
      const r = await fetch('/graph/recalc', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(typeof graphGetParams === 'function' ? graphGetParams() : {})
      });
      const d = await r.json();
      if (d && !d.error && typeof graphUpdateView === 'function') {
        graphUpdateView(d);
        setTimeout(doFocus, 200);
      }
    } catch(e) { /* silent */ }
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => setTimeout(ensureLoadedAndFocus, 400));
  } else {
    setTimeout(ensureLoadedAndFocus, 400);
  }
})();

// TD #8: graphDetailToChat dropped — Lab chat removed.

function graphConfidencePreview(val) {
  document.getElementById('graph-detail-conf-value').textContent = val + '%';
}
// Save confidence on slider change (fires when slider is released with new value)
document.addEventListener('DOMContentLoaded', () => {
  // Sync topic-top → hidden topic field
  const topicTop = document.getElementById('graph-topic-top');
  const topicHidden = document.getElementById('graph-topic');
  if (topicTop && topicHidden) {
    topicTop.addEventListener('input', () => { topicHidden.value = topicTop.value; });
    // Also sync add-type
    const typeTop = document.getElementById('graph-add-type-top');
    const typeHidden = document.getElementById('graph-add-type');
    if (typeTop && typeHidden) {
      typeTop.addEventListener('change', () => { typeHidden.value = typeTop.value; });
    }
  }

  // Load thinking modes into selector
  window._graphModes = {};
  fetch('/modes').then(r => r.json()).then(modes => {
    const sel = document.getElementById('graph-mode-select');
    if (!sel) return;
    modes.forEach(m => {
      window._graphModes[m.id] = m;
      const opt = document.createElement('option');
      opt.value = m.id;
      // Name with short example in parentheses
      const examples = {
        'free': '— ручной режим', 'scout': '— просто блуждать',
        'vector': '— например "написать статью"', 'rhythm': '— например "зарядка каждый день"',
        'horizon': '— например "разобраться в квантовой физике"',
        'builder': '— например "подготовить презентацию"', 'pipeline': '— например "рецепт торта"',
        'cascade': '— например "список дел на неделю"', 'scales': '— например "работа / семья / здоровье"',
        'race': '— например "найти подарок"', 'fan': '— например "идеи для стартапа"',
        'tournament': '— например "какую машину купить"', 'dispute': '— например "ИИ заменит программистов?"',
        'bayes': '— например "вероятность дождя"',
      };
      opt.textContent = m.name + (examples[m.id] ? ' ' + examples[m.id] : '');
      sel.appendChild(opt);
    });
    sel.value = 'free';
    onGraphModeChange();
  }).catch(() => {});

  // Check model availability on startup
  fetch('/settings').then(r => r.json()).then(async s => {
    if (!s.api_url || !s.api_model) return; // handled by auto-open settings
    try {
      const mr = await fetch('/settings/models', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({api_url: s.api_url, api_key: s.api_key || ''})
      });
      const md = await mr.json();
      const available = md.models || [];
      const warnings = [];
      if (s.api_model && !available.includes(s.api_model)) {
        warnings.push('Main model "' + s.api_model + '" not available');
      }
      if (s.embedding_model && !available.includes(s.embedding_model)) {
        warnings.push('Embedding model "' + s.embedding_model + '" not available');
      }
      if (warnings.length) {
        const bar = document.getElementById('graph-actions-bar') || document.body;
        const warn = document.createElement('div');
        warn.style.cssText = 'color:#facc15;font-size:12px;padding:6px 12px;background:#ffffff;border:1px solid #facc15;border-radius:2px;margin:4px;cursor:pointer;';
        warn.textContent = '\u26A0 ' + warnings.join('. ') + ' \u2014 click to open Settings';
        warn.onclick = function() { openSettings(); this.remove(); };
        bar.prepend(warn);
      }
    } catch(e) {}
  }).catch(e => console.error('startup settings check error:', e));

  const slider = document.getElementById('graph-detail-conf-slider');
  if (slider) {
    slider.addEventListener('change', async () => {
      const idx = parseInt(slider.dataset.nodeIdx);
      const value = parseInt(slider.value) / 100;
      if (isNaN(idx) || idx < 0) return;
      // Update local data immediately
      if (graphData.nodes[idx]) graphData.nodes[idx].confidence = value;
      // Send to backend
      await fetch('/graph/confidence', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({index: idx, value: value})
      });
      // Re-render to update node color
      graphRenderSvg();
    });
  }
});

// ── Smart DC ──
async function _getHorizonParams() {
  try {
    const r = await fetch('/graph/horizon-params');
    return await r.json();
  } catch(e) { return {}; }
}

async function graphSmartDC() {
  const idx = graphSelectedNode;
  if (idx < 0) return;
  const btn = document.getElementById('graph-dc-btn');
  btn.disabled = true; btn.textContent = '\u23F3 Verifying...';
  const hp = await _getHorizonParams();
  try {
    const res = await fetch('/graph/smartdc', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        index: idx,
        lang: document.getElementById('lang-select').value,
        temp: hp.temperature || parseFloat(document.getElementById('graph-temp').value) || 0.9,
        top_k: hp.top_k || parseInt(document.getElementById('graph-topk').value) || 40,
        seed: parseInt(document.getElementById('graph-seed').value) || -1,
        threshold: parseFloat(document.getElementById('graph-threshold').value) || 0.91
      })
    });
    const d = await res.json();
    if (d.error) { alert(d.error); return; }

    const detailView = document.getElementById('graph-detail-view');
    let html = '<div style="border-top:1px solid #e0ddd8;margin-top:8px;padding-top:8px">';
    html += '<div style="color:#facc15;font-weight:bold;margin-bottom:6px">\u26A1 Smart DC \u2014 Dialectical Verification</div>';

    // Three poles
    const poleColors = {thesis: '#10b981', antithesis: '#ef4444', neutral: '#64748b'};
    const poleLabels = {thesis: '\u2713 Thesis (FOR)', antithesis: '\u2717 Antithesis (AGAINST)', neutral: '\u25CB Neutral'};
    d.poles.forEach(p => {
      html += '<div style="margin-bottom:6px;padding:6px;background:#f0efeb;border-radius:4px;border-left:3px solid ' + poleColors[p.role] + '">'
        + '<div style="font-size:10px;color:' + poleColors[p.role] + ';font-weight:bold;margin-bottom:2px">' + poleLabels[p.role] + '</div>'
        + '<div style="font-size:12px;color:#37352f">' + p.text + '</div>'
        + '</div>';
    });

    // Synthesis
    html += '<div style="margin-top:8px;padding:8px;background:#e8f4fd;border-radius:4px;border:1px solid #facc15">'
      + '<div style="font-size:10px;color:#facc15;font-weight:bold;margin-bottom:2px">\u2295 SYNTHESIS (confidence: ' + (d.confidence * 100).toFixed(0) + '%' + (d.centroid_distance >= 0 ? ', centroid: ' + d.centroid_distance : '') + ')</div>'
      + '<div style="font-size:12px;color:#37352f">' + d.synthesis + '</div>'
      + '</div>';

    // Action buttons
    html += '<div style="margin-top:8px;display:flex;gap:8px;flex-wrap:wrap">'
      + '<button onclick="graphSmartDCApply(' + d.original_idx + ',\'' + d.synthesis.replace(/'/g, "\\'").replace(/\n/g, "\\n") + '\',' + d.confidence + ')" '
      + 'class="px-3 py-1 bg-emerald-700 hover:bg-emerald-600 text-white text-xs rounded">\u2713 Accept (replace node)</button>'
      + '<button onclick="graphSmartDCAdd(\'' + d.synthesis.replace(/'/g, "\\'").replace(/\n/g, "\\n") + '\',' + d.confidence + ',' + d.original_idx + ')" '
      + 'class="px-3 py-1 bg-blue-700 hover:bg-blue-600 text-white text-xs rounded">+ Add as new node</button>';
    // Recursion: if confidence < 0.8, offer to deepen
    if (d.confidence < 0.8) {
      html += '<button onclick="graphSmartDCDeepen(' + d.original_idx + ',\'' + d.synthesis.replace(/'/g, "\\'").replace(/\n/g, "\\n") + '\')" '
        + 'class="px-3 py-1 bg-yellow-700 hover:bg-yellow-600 text-white text-xs rounded" '
        + 'title="Confidence ' + (d.confidence * 100).toFixed(0) + '% < 80% \u2014 run another Smart DC cycle on the synthesis">'
        + '\u21BB Deepen (' + (d.confidence * 100).toFixed(0) + '% < 80%)</button>';
    }
    html += '</div>';

    html += '</div>';
    detailView.insertAdjacentHTML('beforeend', html);
  } catch(e) {
    console.error('SmartDC error:', e);
  }
  btn.disabled = false; btn.textContent = '\u26A1 Verify';
}



function graphSmartDCDeepen(originalIdx, synthesisText) {
  // Replace node text with current synthesis, then run Smart DC again
  const node = graphData.nodes[originalIdx];
  if (!node) return;
  node.text = synthesisText;
  // Run Smart DC on the updated node
  graphSelectedNode = originalIdx;
  graphSmartDC();
}

function graphSmartDCApply(idx, synthesis, confidence) {
  // Replace node text and update confidence
  const node = graphData.nodes[idx];
  if (!node) return;
  node.text = synthesis;
  node.confidence = confidence;
  // Sync to backend
  fetch('/graph/sync', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      nodes: graphData.nodes,
      edges_data: {
        manual_links: [],
        manual_unlinks: [],
        directed: graphDirectedEdges,
      }
    })
  }).then(() => {
    graphRenderSvg();
    graphUpdateThoughtsList();
    graphShowDetail(idx);
  }).catch(e => console.error('smartdc accept error:', e));
}

function graphSmartDCAdd(synthesis, confidence, parentIdx) {
  // Add synthesis as new child node
  fetch('/graph/studio/apply-child', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      index: parentIdx,
      text: synthesis,
      type: 'elaborate',
      threshold: parseFloat(document.getElementById('graph-threshold').value) || 0.91
    })
  }).then(r => r.json()).then(d => {
    graphUpdateView(d);
    graphShowDetail(d.nodes.length - 1);
  }).catch(e => console.error('smartdc add error:', e));
}

function graphDetailClose() {
  graphSelectedNode = -1;
  _graphWalkPath = null;
  document.getElementById('graph-detail').style.display = 'none';
  graphRenderSvg();
  document.getElementById('graph-thoughts').querySelectorAll('div').forEach(d => { d.style.background = ''; });
}

// ── Random Walk ──
let _graphWalkPath = null;
let _graphTraps = [];

async function graphWalk() {
  const idx = graphSelectedNode;
  if (idx < 0) return;
  const btn = document.getElementById('graph-walk-btn');
  btn.disabled = true; btn.textContent = '...';
  try {
    const res = await fetch('/graph/walk', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        start: idx, steps: 5, runs: 50,
        threshold: parseFloat(document.getElementById('graph-threshold').value) || 0.91
      })
    });
    const d = await res.json();
    _graphWalkPath = d.path || [];
    graphRenderSvg();
    // Show endpoints in detail view
    const detailView = document.getElementById('graph-detail-view');
    let html = '<div style="color:#10b981;font-weight:bold;margin-bottom:4px">Walk: ' + d.steps + ' steps, ' + d.runs + ' runs</div>';
    html += '<div style="font-size:12px;color:#94a3b8;margin-bottom:6px">Most likely path: ' + _graphWalkPath.map(i => '#' + i).join(' \u2192 ') + '</div>';
    if (d.endpoints && d.endpoints.length) {
      html += '<div style="font-size:12px;color:#37352f;margin-bottom:4px">Top endpoints:</div>';
      d.endpoints.forEach(ep => {
        html += '<div style="font-size:11px;color:#9ca3af;padding:2px 0">'
          + '<span style="color:#10b981;font-weight:bold">' + ep.pct + '%</span> \u2192 '
          + '<span style="cursor:pointer;text-decoration:underline" onclick="graphSelectFromList(' + ep.idx + ')">#' + ep.idx + '</span> '
          + ep.text + '</div>';
      });
    }
    detailView.innerHTML = html;
  } catch(e) {
    console.error('Walk error:', e);
  }
  btn.disabled = false; btn.textContent = '\uD83D\uDEB6 Walk';
}

function graphDetailEdit() {
  const idx = graphSelectedNode;
  if (idx < 0) return;
  const view = document.getElementById('graph-detail-view');
  const wrap = document.getElementById('graph-detail-edit-wrap');
  const btn = document.getElementById('graph-detail-edit-btn');
  if (wrap.style.display === 'none') {
    document.getElementById('graph-detail-textarea').value = graphData.nodes[idx].text;
    wrap.style.display = 'flex';
    view.style.display = 'none';
    btn.textContent = 'Cancel';
  } else {
    wrap.style.display = 'none';
    view.style.display = '';
    btn.textContent = 'Edit';
  }
}

async function graphDetailSave() {
  const idx = graphSelectedNode;
  if (idx < 0) return;
  const newText = document.getElementById('graph-detail-textarea').value.trim();
  if (!newText) return;
  graphSaveUndo();
  // Update via backend: remove old, add new, then reselect
  const r1 = await fetch('/graph/remove', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ index: idx, ...graphGetParams() })
  });
  const d1 = await r1.json();
  if (d1.error) { alert(d1.error); return; }
  if (idx < graphNodePositions.length) graphNodePositions.splice(idx, 1);

  const r2 = await fetch('/graph/add', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ text: newText, ...graphGetParams() })
  });
  const d2 = await r2.json();
  if (d2.error) { alert(d2.error); return; }
  graphSelectedNode = d2.nodes.length - 1;
  graphUpdateView(d2);
  graphShowDetail(graphSelectedNode);
}

async function graphDetailExpand() {
  // Generate child ideas branching from this thought
  const idx = graphSelectedNode;
  if (idx < 0) return;
  const thought = graphData.nodes[idx].text;
  const btn = document.querySelector('[onclick*="graphDetailExpand"]');
  btn.disabled = true; btn.textContent = '...';
  const r = await fetch('/graph/expand', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ index: idx, n: 3, ...graphGetParams() })
  });
  const d = await r.json();
  btn.disabled = false; btn.textContent = '\u261E Expand';
  if (d.error) { alert(d.error); return; }
  graphSaveUndo();
  graphUpdateView(d);
}

function graphDetailElaborate() {
  // Show input for direction, then send
  const wrap = document.getElementById('graph-detail-elaborate-wrap');
  const input = document.getElementById('graph-detail-elaborate-input');
  if (wrap.style.display === 'none') {
    wrap.style.display = 'flex';
    input.value = '';
    input.focus();
  } else {
    wrap.style.display = 'none';
  }
}

async function graphDetailElaborateSend() {
  const idx = graphSelectedNode;
  if (idx < 0) return;
  const direction = document.getElementById('graph-detail-elaborate-input').value.trim();
  document.getElementById('graph-detail-elaborate-wrap').style.display = 'none';
  const r = await fetch('/graph/elaborate', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ index: idx, n: 3, direction, ...graphGetParams() })
  });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }
  graphSaveUndo();
  graphUpdateView(d);
}
async function graphAsk(idx) {
  const node = graphData.nodes[idx];
  if (!node) return;
  const params = graphGetParams();
  const res = await fetch('/graph/studio/generate', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      mode: 'freeform', index: idx, text: node.text,
      instruction: 'Idea: ' + node.text + '\n\nGenerate ONE probing question that challenges this idea or reveals a hidden assumption. Just the question, nothing else.',
      temp: 0.9, top_k: 40, max_tokens: 1000,
      lang: document.getElementById('lang-select').value,
    })
  });
  const d = await res.json();
  if (d.variants && d.variants.length > 0) {
    graphSaveUndo();
    const r2 = await fetch('/graph/studio/apply-child', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ index: idx, text: d.variants[0].text, type: 'elaborate', ...params })
    });
    const d2 = await r2.json();
    if (!d2.error) {
      graphUpdateView(d2);
      const qIdx = graphData.nodes.length - 1;
      fetch('/graph/set-type', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({index: qIdx, type: 'question'})
      }).catch(() => {});
      if (graphData.nodes[qIdx]) graphData.nodes[qIdx].type = 'question';
      graphDrawSvg();
      graphShowDetail(qIdx);
    }
  }
}
