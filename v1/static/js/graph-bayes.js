// ── Bayesian mode (graph) ──────────────────────────────────────────────
//
// Bayesian-режим графа: явные hypothesis узлы + evidence узлы которые
// эти гипотезы updatе'ят через likelihood ratio.
//
// State: _bayesHypIdx — текущая выбранная гипотеза (-1 = none)
// API:
//   _bayesAddHypothesis  — создать новую hypothesis с prior
//   _bayesAddEvidence    — добавить evidence к текущей hypothesis
//   _bayesEstimatePrior  — LLM оценка prior probability для новой H
//   _bayesEstimate       — LLM оценка posterior после evidence
//   _bayesSuggest        — LLM предлагает next evidence для testable H
//   graphSetNodeType        — node type override (thought / hypothesis / fact / question)
//   graphShowAddEvidence    — открыть форму evidence для hypothesis
//   graphSubmitEvidence     — submit evidence для конкретной hypothesis
//
// Зависит от global'ов: graphGetParams / graphData / graphUpdateView /
// graphSelectedNode / _esc.

// ── Bayesian mode ────────────────────────────────────────────────────────
var _bayesHypIdx = -1;

async function _bayesAddHypothesis() {
  const input = document.getElementById('graph-topic-top');
  const text = input ? input.value.trim() : '';
  if (!text) return;
  const prior = parseFloat(document.getElementById('bayes-prior').value) || 0.5;
  const params = graphGetParams();
  const r = await fetch('/graph/add', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ text: text, node_type: 'hypothesis', ...params })
  });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }
  graphSaveUndo();
  graphUpdateView(d);
  _bayesHypIdx = graphData.nodes.length - 1;
  // Set initial confidence = prior
  await fetch('/graph/confidence', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ index: _bayesHypIdx, value: prior })
  }).catch(() => {});
  // Show evidence area
  document.getElementById('bayes-evidence-area').style.display = '';
  document.getElementById('bayes-posterior').textContent = 'P(H) = ' + (prior * 100).toFixed(0) + '%';
}

async function _bayesAddEvidence() {
  if (_bayesHypIdx < 0) return;
  const text = document.getElementById('bayes-evidence-text').value.trim();
  if (!text) return;
  const relation = document.getElementById('bayes-relation').value;
  const strength = parseFloat(document.getElementById('bayes-strength').value) || 0.7;
  const params = graphGetParams();
  const r = await fetch('/graph/add-evidence', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ hypothesis: _bayesHypIdx, text: text, relation: relation, strength: strength, ...params })
  });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }
  graphSaveUndo();
  graphUpdateView(d);
  // Show updated posterior
  const bu = d.bayes_update;
  if (bu) {
    const pct = (bu.posterior * 100).toFixed(0);
    const color = bu.posterior > 0.7 ? '#10b981' : bu.posterior < 0.3 ? '#ef4444' : '#f59e0b';
    document.getElementById('bayes-posterior').innerHTML =
      '<span style="color:' + color + ';font-size:16px">P(H) = ' + pct + '%</span>'
      + ' <span style="color:var(--text-tertiary);font-size:11px">(было ' + (bu.prior * 100).toFixed(0) + '% → стало ' + pct + '%)</span>';
  }
  // Keep evidence text for reference
}

async function _bayesEstimatePrior() {
  const input = document.getElementById('graph-topic-top');
  const text = input ? input.value.trim() : '';
  if (!text) { alert('Введи гипотезу'); return; }
  const resultDiv = document.getElementById('bayes-llm-result') || document.getElementById('graph-mode-description');
  resultDiv.innerHTML = '<span style="color:var(--text-tertiary)">Оцениваю prior...</span>';
  const params = graphGetParams();
  const r = await fetch('/graph/bayes-estimate-prior', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ hypothesis: text, lang: params.lang || 'ru', temp: 0.3, top_k: 40 })
  });
  const d = await r.json();
  if (d.error) { resultDiv.textContent = d.error; return; }
  document.getElementById('bayes-prior').value = d.prior;
  resultDiv.innerHTML = '<span style="color:#6366f1">Prior: ' + (d.prior * 100).toFixed(0) + '%</span>'
    + (d.why ? ' — <span style="color:var(--text-tertiary)">' + d.why + '</span>' : '');
}

async function _bayesEstimate() {
  if (_bayesHypIdx < 0) return;
  const hyp = graphData.nodes[_bayesHypIdx];
  const obs = document.getElementById('bayes-evidence-text').value.trim();
  if (!obs || !hyp) return;
  const resultDiv = document.getElementById('bayes-llm-result');
  resultDiv.innerHTML = '<span style="color:var(--text-tertiary)">Оцениваю...</span>';
  const params = graphGetParams();
  const r = await fetch('/graph/bayes-estimate', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ hypothesis: hyp.text, observation: obs, lang: params.lang || 'ru', temp: 0.3, top_k: 40 })
  });
  const d = await r.json();
  if (d.error) { resultDiv.textContent = d.error; return; }
  // Auto-fill relation and strength
  document.getElementById('bayes-relation').value = d.relation;
  document.getElementById('bayes-strength').value = d.strength;
  const relLabel = d.relation === 'supports' ? 'подтверждает' : 'опровергает';
  resultDiv.innerHTML = '<span style="color:#6366f1">' + relLabel + ', сила ' + d.strength + '</span>'
    + (d.why ? ' — <span style="color:var(--text-tertiary)">' + d.why + '</span>' : '');
}

async function _bayesSuggest() {
  if (_bayesHypIdx < 0) return;
  const hyp = graphData.nodes[_bayesHypIdx];
  if (!hyp) return;
  const resultDiv = document.getElementById('bayes-llm-result');
  resultDiv.innerHTML = '<span style="color:var(--text-tertiary)">Думаю...</span>';
  // Collect existing evidence texts
  const existing = graphData.nodes
    .filter(n => n.evidence_target === _bayesHypIdx)
    .map(n => n.text);
  const params = graphGetParams();
  const r = await fetch('/graph/bayes-suggest', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ hypothesis: hyp.text, existing: existing, lang: params.lang || 'ru', temp: 0.7, top_k: 40 })
  });
  const d = await r.json();
  if (d.error) { resultDiv.textContent = d.error; return; }
  resultDiv.innerHTML = '<div style="color:#059669;font-weight:500;margin-bottom:2px">Что проверить:</div>'
    + '<div style="white-space:pre-wrap;color:var(--text-primary);font-size:11px">' + d.suggestions + '</div>';
}

function graphSetNodeType(nodeType) {
  const idx = graphSelectedNode;
  if (idx < 0) return;
  fetch('/graph/set-type', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({index: idx, type: nodeType})
  }).then(r => r.json()).then(d => {
    if (d.ok) {
      graphData.nodes[idx].type = nodeType;
      document.getElementById('graph-add-evidence-btn').style.display =
        (nodeType === 'hypothesis') ? '' : 'none';
      graphRenderSvg();
      graphUpdateThoughtsList();
    }
  }).catch(e => console.error('set-type error:', e));
}

function graphShowAddEvidence() {
  const idx = graphSelectedNode;
  if (idx < 0) return;
  const detailView = document.getElementById('graph-detail-view');
  // Check if evidence form already shown
  if (document.getElementById('graph-evidence-form')) return;
  const html = '<div id="graph-evidence-form" style="margin-top:8px;border-top:1px solid #2eaadc;padding-top:8px">'
    + '<div style="color:#06b6d4;font-weight:bold;font-size:11px;margin-bottom:4px">+ Add Evidence (Bayesian update)</div>'
    + '<input id="graph-evidence-text" type="text" placeholder="Evidence text..." '
    + 'class="w-full px-2 py-1 bg-neutral-100 text-white text-xs rounded border border-neutral-300 mb-2">'
    + '<div class="flex items-center gap-3 mb-2">'
    + '<label class="text-xs text-neutral-400">Relation:</label>'
    + '<select id="graph-evidence-relation" class="text-xs bg-neutral-100 text-neutral-600 border border-neutral-300 rounded px-1">'
    + '<option value="supports">Supports \u2713</option>'
    + '<option value="contradicts">Contradicts \u2717</option>'
    + '</select>'
    + '<label class="text-xs text-neutral-400">Strength:</label>'
    + '<input id="graph-evidence-strength" type="range" min="10" max="99" value="70" step="1" '
    + 'class="w-16 h-1 accent-cyan-500" oninput="document.getElementById(\'graph-evidence-str-val\').textContent=this.value+\'%\'">'
    + '<span id="graph-evidence-str-val" class="text-xs text-neutral-600">70%</span>'
    + '</div>'
    + '<button onclick="graphSubmitEvidence(' + idx + ')" class="px-3 py-1 bg-cyan-700 hover:bg-cyan-600 text-white text-xs rounded">Apply Evidence</button>'
    + '</div>';
  detailView.insertAdjacentHTML('beforeend', html);
}

function graphSubmitEvidence(hypIdx) {
  const text = document.getElementById('graph-evidence-text').value.trim();
  if (!text) return;
  const relation = document.getElementById('graph-evidence-relation').value;
  const strength = parseInt(document.getElementById('graph-evidence-strength').value) / 100;
  fetch('/graph/add-evidence', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      hypothesis: hypIdx,
      text: text,
      relation: relation,
      strength: strength,
      threshold: parseFloat(document.getElementById('graph-threshold').value) || 0.91
    })
  }).then(r => r.json()).then(d => {
    if (d.error) { alert(d.error); return; }
    graphUpdateView(d);
    // Show Bayes update result
    if (d.bayes_update) {
      const bu = d.bayes_update;
      const detailView = document.getElementById('graph-detail-view');
      const resultHtml = '<div style="color:#06b6d4;font-size:11px;margin-top:4px">'
        + 'Bayes: ' + (bu.prior * 100).toFixed(0) + '% \u2192 ' + (bu.posterior * 100).toFixed(0) + '% '
        + '(' + bu.relation + ')</div>';
      detailView.insertAdjacentHTML('beforeend', resultHtml);
    }
    graphShowDetail(hypIdx);
  }).catch(e => console.error('add-evidence error:', e));
}
