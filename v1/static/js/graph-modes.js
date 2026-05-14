// ── Graph mode selector + multi-goal + reset ─────────────────────────
//
// 14 graph modes (think / horizon / dialectic / etc.) — onGraphModeChange
// рендерит mode-specific UI (input fields, params). Multi-goal добавляет
// отдельные subgoal fields. graphReset очищает граф полностью.
//
// Зависит от global'ов: graphData / graphUpdateView / window._graphModes
// (загружается через modes.js).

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



