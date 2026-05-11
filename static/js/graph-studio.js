// ── Generation Studio — universal modal ───────────────────────────────
//
// Универсальное модальное окно для rephrase / elaborate / expand /
// collapse операций над node'ами графа. LLM генерирует N вариантов,
// юзер выбирает понравившийся → apply (заменяет node text или
// добавляет новые ноды).
//
// State:
//   studioMode — current mode ('rephrase' / 'collapse' / 'elaborate' / 'expand')
//   studioNodeIdx — target node
//   studioVariants — generated alternatives
//   studioCollapseData — context для collapse mode
//
// Зависит от global'ов: graphData / graphUpdateView / graphGetParams /
// _esc.

// ═══════════════════════════════════════════════════════════════════════════
// Generation Studio — universal modal for rephrase/elaborate/expand/collapse
// ═══════════════════════════════════════════════════════════════════════════

let studioMode = 'rephrase';
let studioNodeIdx = -1;
let studioVariants = [];
let studioCollapseData = null;

function openStudio(mode, opts) {
  opts = opts || {};
  studioMode = mode;
  studioNodeIdx = (typeof opts.index === 'number') ? opts.index : graphSelectedNode;
  studioVariants = [];
  studioCollapseData = opts.cluster ? opts : null;

  document.getElementById('studio-variants').innerHTML = '<span class="text-neutral-500 text-sm">Click Generate to create variants...</span>';
  document.getElementById('studio-apply-btn').disabled = true;
  document.getElementById('studio-apply-btn').style.opacity = '0.5';

  // For collapse, set source before _studioUpdatePlaceholder
  if (mode === 'collapse_preview' && opts.ideas) {
    document.getElementById('studio-source').textContent = opts.ideas.map((t, i) => `${i + 1}. ${t}`).join('\n');
  }

  // Filter available modes based on context
  const sel = document.getElementById('studio-mode-select');
  const isCollapse = (mode === 'collapse_preview');
  sel.querySelectorAll('option').forEach(opt => {
    if (isCollapse) {
      opt.hidden = (opt.value !== 'collapse_preview' && opt.value !== 'freeform');
    } else {
      opt.hidden = (opt.value === 'collapse_preview');
    }
  });
  sel.value = mode;
  _studioUpdatePlaceholder(mode);

  document.getElementById('studio-instruction').value = opts.instruction || '';
  document.getElementById('studio-modal').style.display = 'flex';
  document.getElementById('studio-instruction').focus();
}

function _studioUpdatePlaceholder(mode) {
  const source = document.getElementById('studio-source');
  const instruction = document.getElementById('studio-instruction');

  if (mode === 'rephrase') {
    source.textContent = (graphData.nodes[studioNodeIdx] && graphData.nodes[studioNodeIdx].text) || '';
    instruction.placeholder = 'Instruction: "make shorter", "translate to English", "add specifics"...';
  } else if (mode === 'elaborate_preview') {
    source.textContent = (graphData.nodes[studioNodeIdx] && graphData.nodes[studioNodeIdx].text) || '';
    instruction.placeholder = 'Direction to elaborate...';
  } else if (mode === 'expand_preview') {
    source.textContent = (graphData.nodes[studioNodeIdx] && graphData.nodes[studioNodeIdx].text) || '';
    instruction.placeholder = 'Focus for branching...';
  } else if (mode === 'collapse_preview') {
    // source already set by openStudio for collapse
    instruction.placeholder = 'Collapse instruction...';
  } else if (mode === 'ask') {
    source.textContent = (graphData.nodes[studioNodeIdx] && graphData.nodes[studioNodeIdx].text) || '';
    instruction.placeholder = 'What kind of question? (leave empty for auto)';
  } else {
    source.textContent = (graphData.nodes[studioNodeIdx] && graphData.nodes[studioNodeIdx].text) || '';
    instruction.placeholder = 'Instruction...';
  }
  studioMode = mode;
}

function studioSwitchMode(newMode) {
  studioVariants = [];
  _studioUpdatePlaceholder(newMode);
  document.getElementById('studio-variants').innerHTML = '<span class="text-neutral-500 text-sm">Click Generate to create variants...</span>';
  document.getElementById('studio-apply-btn').disabled = true;
  document.getElementById('studio-apply-btn').style.opacity = '0.5';
}


function closeStudio() {
  document.getElementById('studio-modal').style.display = 'none';
  studioVariants = [];
}

async function studioGenerate() {
  const instruction = document.getElementById('studio-instruction').value.trim();
  const temp = parseFloat(document.getElementById('studio-temp').value) || 0.9;
  const topK = parseInt(document.getElementById('studio-topk').value) || 40;
  const maxTok = parseInt(document.getElementById('studio-maxtok').value) || 1000;
  const count = parseInt(document.getElementById('studio-count').value) || 1;
  const genBtn = document.getElementById('studio-gen-btn');

  const body = {
    mode: studioMode,
    source_text: (graphData.nodes[studioNodeIdx] && graphData.nodes[studioNodeIdx].text) || '',
    instruction,
    temp, top_k: topK, max_tokens: maxTok,
    lang: document.getElementById('lang-select') ? document.getElementById('lang-select').value : 'en',
  };

  // For collapse, pass ideas
  if (studioMode === 'collapse_preview') {
    body.ideas = document.getElementById('studio-source').textContent.split('\n').map(l => l.replace(/^\d+\.\s*/, ''));
  }
  // Ask mode → freeform with question instruction + source context
  if (studioMode === 'ask') {
    body.mode = 'freeform';
    body.index = studioNodeIdx;
    body.text = body.source_text;
    const askPrompt = body.instruction || 'Generate ONE probing question that challenges this idea or reveals a hidden assumption. Just the question, nothing else.';
    body.instruction = 'Idea: ' + body.source_text + '\n\n' + askPrompt;
  }

  genBtn.disabled = true;

  try {
    for (let i = 0; i < count; i++) {
      genBtn.textContent = count > 1 ? `Generating ${i + 1}/${count}...` : 'Generating...';
      const r = await fetch('/graph/studio/generate', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body)
      });
      const d = await r.json();
      console.log('[studio] response:', d);
      if (d.error) { alert(d.error); break; }
      if (!d.text || !d.text.trim()) { continue; }  // skip empty, try next

      studioVariants.push(d);
      renderStudioVariants();
    }
  } finally {
    genBtn.disabled = false;
    genBtn.textContent = '+ Generate';
  }
}

function renderStudioVariants() {
  const div = document.getElementById('studio-variants');
  const applyBtn = document.getElementById('studio-apply-btn');
  if (!studioVariants.length) {
    div.innerHTML = '<span class="text-neutral-500 text-sm">No variants yet...</span>';
    applyBtn.disabled = true;
    return;
  }

  div.innerHTML = studioVariants.map((v, i) => {
    const selected = (v._selected) ? 'border-amber-500' : 'border-neutral-300';
    const entStr = v.entropy ? ` <span class="text-neutral-500">(ent: ${(v.entropy.avg || 0).toFixed(2)})</span>` : '';
    return `<div class="p-3 border ${selected} rounded cursor-pointer hover:border-neutral-500 transition-colors"
                 onclick="studioSelectVariant(${i})" style="background:#ffffff;">
              <div class="text-neutral-700 text-sm whitespace-pre-wrap">${v.text}</div>
              <div class="text-xs text-neutral-500 mt-1">Variant ${i + 1}${entStr}</div>
            </div>`;
  }).join('');

  const selectedCount = studioVariants.filter(v => v._selected).length;
  applyBtn.disabled = !selectedCount;
  applyBtn.style.opacity = selectedCount ? '1' : '0.5';
  applyBtn.textContent = selectedCount > 1 ? `Accept (${selectedCount})` : 'Accept';
}

function studioSelectVariant(idx) {
  // Rephrase: single select (radio). Others: multi-select (toggle).
  if (studioMode === 'rephrase') {
    studioVariants.forEach((v, i) => v._selected = (i === idx));
  } else {
    studioVariants[idx]._selected = !studioVariants[idx]._selected;
  }
  renderStudioVariants();
}

async function studioApply() {
  const selected = studioVariants.find(v => v._selected);
  const anySelected = studioVariants.some(v => v._selected);
  if (!anySelected) return;

  if (studioMode === 'rephrase') {
    if (!selected) return;
    // Apply rephrase: replace node text
    const r = await fetch('/graph/studio/apply-rephrase', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ index: studioNodeIdx, text: selected.text, ...graphGetParams() })
    });
    const d = await r.json();
    if (d.error) { alert(d.error); return; }
    graphSaveUndo();
    graphData = d;
    if (d.hub_nodes) d.hub_nodes.forEach(i => graphHubNodes.add(i));
    if (d.directed_edges) graphDirectedEdges = d.directed_edges;
    graphRenderSvg();
    graphUpdateThoughtsList();
    graphShowDetail(studioNodeIdx);
  } else if (studioMode === 'collapse_preview' && studioCollapseData) {
    // Apply collapse: use the existing collapse endpoint with the selected text as override
    const cluster = studioCollapseData.cluster || [];
    const body = { cluster, collapse_mode: 'short', ...graphGetParams() };
    body.collapse_override = selected.text;  // pre-generated text
    const r = await fetch('/graph/collapse', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    });
    const d = await r.json();
    if (d.error) { alert(d.error); return; }
    graphSaveUndo();
    // Update positions: remove collapsed, add new at centroid
    const removedSet = new Set(cluster);
    let cx = 0, cy = 0, cnt = 0;
    cluster.forEach(idx => {
      if (idx < graphNodePositions.length) {
        cx += graphNodePositions[idx].x;
        cy += graphNodePositions[idx].y;
        cnt++;
      }
    });
    if (cnt) { cx /= cnt; cy /= cnt; }
    [...removedSet].sort((a, b) => b - a).forEach(idx => {
      if (idx < graphNodePositions.length) graphNodePositions.splice(idx, 1);
    });
    graphNodePositions.push({ x: cx || 250, y: cy || 225, vx: 0, vy: 0, fixed: false });
    // Remap collapsed node markers
    const newCollapsed = new Set();
    graphCollapsedNodes.forEach(ci => {
      if (removedSet.has(ci)) return;
      let newIdx = ci;
      for (const r of [...removedSet].sort((a,b) => a-b)) { if (r < ci) newIdx--; }
      newCollapsed.add(newIdx);
    });
    newCollapsed.add(d.nodes.length - 1);
    graphCollapsedNodes = newCollapsed;
    graphData = d;
    if (d.hub_nodes) d.hub_nodes.forEach(i => graphHubNodes.add(i));
    if (d.directed_edges) graphDirectedEdges = d.directed_edges;
    graphRenderSvg();
    graphUpdateThoughtsList();
    graphUpdateCollapseButtons();
    const newIdx = d.nodes.length - 1;
    if (newIdx >= 0) graphSelectFromList(newIdx);
  } else if (studioMode === 'elaborate_preview' && studioNodeIdx >= 0) {
    // Add all selected as elaborations — linked to parent with directed edge
    const allSelected = studioVariants.filter(v => v._selected);
    graphSaveUndo();
    for (const sel of allSelected) {
      const r = await fetch('/graph/studio/apply-child', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ index: studioNodeIdx, text: sel.text, type: 'elaborate', ...graphGetParams() })
      });
      const d = await r.json();
      if (d.error) { alert(d.error); continue; }
      graphData = d;
      if (d.hub_nodes) d.hub_nodes.forEach(i => graphHubNodes.add(i));
      if (d.directed_edges) graphDirectedEdges = d.directed_edges;
    }
    graphDrawSvg(true);
    graphUpdateThoughtsList();
  } else if (studioMode === 'expand_preview' && studioNodeIdx >= 0) {
    // Add all selected as expansions — linked to parent with directed edge
    const allSelected = studioVariants.filter(v => v._selected);
    graphSaveUndo();
    for (const sel of allSelected) {
      const r = await fetch('/graph/studio/apply-child', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ index: studioNodeIdx, text: sel.text, type: 'expand', ...graphGetParams() })
      });
      const d = await r.json();
      if (d.error) { alert(d.error); continue; }
      graphData = d;
      if (d.hub_nodes) d.hub_nodes.forEach(i => graphHubNodes.add(i));
      if (d.directed_edges) graphDirectedEdges = d.directed_edges;
    }
    graphDrawSvg(true);
    graphUpdateThoughtsList();
  } else if (studioMode === 'ask' && studioNodeIdx >= 0) {
    // Add all selected as question nodes linked to parent
    const allSelected = studioVariants.filter(v => v._selected);
    graphSaveUndo();
    for (const sel of allSelected) {
      const r = await fetch('/graph/studio/apply-child', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ index: studioNodeIdx, text: sel.text, type: 'elaborate', ...graphGetParams() })
      });
      const d = await r.json();
      if (d.error) { alert(d.error); continue; }
      graphData = d;
      if (d.hub_nodes) d.hub_nodes.forEach(i => graphHubNodes.add(i));
      if (d.directed_edges) graphDirectedEdges = d.directed_edges;
      // Set type to question
      const qIdx = graphData.nodes.length - 1;
      fetch('/graph/set-type', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({index: qIdx, type: 'question'})
      }).catch(() => {});
      if (graphData.nodes[qIdx]) graphData.nodes[qIdx].type = 'question';
    }
    graphDrawSvg(true);
    graphUpdateThoughtsList();
  } else {
    // Freeform and others: add all selected as unlinked thoughts
    const allSelected = studioVariants.filter(v => v._selected);
    graphSaveUndo();
    for (const sel of allSelected) {
      const r = await fetch('/graph/add', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ text: sel.text, ...graphGetParams() })
      });
      const d = await r.json();
      if (d.error) { alert(d.error); continue; }
      graphData = d;
      if (d.hub_nodes) d.hub_nodes.forEach(i => graphHubNodes.add(i));
      if (d.directed_edges) graphDirectedEdges = d.directed_edges;
    }
    graphDrawSvg(true);
    graphUpdateThoughtsList();
  }
  closeStudio();
}

// Init UI state
setMode('graph');
