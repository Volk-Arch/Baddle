// ── Auto-run / Tick orchestration + run overlay ───────────────────────
//
// «Run» button orchestrates auto-tick chain: expand → smartDC → pump →
// collapse → repeat until stable. С overlay (sparkline + step counter +
// horizon metrics + cone visualization).
//
// State: _autoRunning / _autoRunLog / _autoRunAbort / _autoRunSparkline
//
// Public entry: graphAutoRun (~360 LOC main loop)
// Helpers: _updateRunOverlay (sparkline + cone) / _autoFetch / 6
//   per-action handlers (_autoRunSmartDC / Elaborate / Think / Collapse /
//   Pump / Compare).
// graphRenderCone — overlay cone visualization (precision/state/gamma).
//
// Зависит от global'ов: graphData / graphSelectedNode / graphGetParams /
// graphUpdateView / _esc.

// ── Auto-think (tick) ──
let _autoRunning = false;
let _autoRunLog = [];
let _autoRunAbort = null;

async function graphAutoRun() {
  if (_autoRunning) {
    _autoRunning = false;
    if (_autoRunAbort) _autoRunAbort.abort();
    const _rb = document.getElementById('graph-btn-autorun');
    _rb.textContent = 'Run';
    _rb.style.background = '#6d28d9';
    _rb.style.borderColor = '#6d28d9';
    return;
  }
  // Check if goal exists — adapt prompt to mode
  const currentMode = document.getElementById('graph-mode-select').value || 'free';
  const modeCfg = window._graphModes && window._graphModes[currentMode];
  const goalsCount = modeCfg ? modeCfg.goals_count : 0;
  const hasGoal = graphData.nodes && graphData.nodes.some(n => n.type === 'goal');

  if (!hasGoal && goalsCount && goalsCount !== 0) {
    // Mode requires a goal — use mode placeholder as prompt
    const lang = document.getElementById('lang-select').value;
    const ph = (lang === 'ru' ? modeCfg.placeholder : modeCfg.placeholder_en) || 'Goal?';
    const extra = goalsCount === '2+' ? (lang === 'ru' ? '\n(одна строка = одна подзадача)' : '\n(one line = one subgoal)') : '';
    const goalText = prompt(ph + extra);
    if (!goalText || !goalText.trim()) return;
    const r = await fetch('/graph/add', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ text: goalText.trim(), node_type: 'goal', mode: currentMode, ...graphGetParams() })
    });
    const d = await r.json();
    if (!d.error) {
      graphSaveUndo();
      graphUpdateView(d);
    }
  }
  // goalsCount === 0 (free/scout) — no goal needed, proceed

  // Bayesian mode: Run = suggest observations instead of autorun
  if (currentMode === 'bayes') {
    if (_bayesHypIdx >= 0) {
      await _bayesSuggest();
    } else {
      alert('Сначала добавь гипотезу');
    }
    return;
  }

  _autoRunning = true;
  _autoRunAbort = new AbortController();
  _autoRunLog = [];
  _autoRunExhausted = 0;
  _autoRunSparkline = [];
  document.getElementById('graph-run-overlay').style.display = '';
  const btn = document.getElementById('graph-btn-autorun');
  btn.textContent = 'Stop';
  btn.style.background = '#991b1b';
  btn.style.borderColor = '#991b1b';

  const infinite = document.getElementById('graph-autorun-infinite').checked;
  const collapseAt = parseInt(document.getElementById('graph-autorun-steps').value) || 50;
  const hardStop = infinite ? Infinity : collapseAt * 2;
  for (let step = 0; step < hardStop && _autoRunning; step++) {
    const forceCollapse = !infinite && step >= collapseAt;
    // 1. Get tick suggestion
    let res, d;
    try {
      res = await fetch('/graph/tick', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          threshold: parseFloat(document.getElementById('graph-threshold').value) || 0.91,
              stable_threshold: parseFloat(document.getElementById('graph-stable-threshold').value) || 0.8,
          min_hyp: parseInt(document.getElementById('graph-min-hyp').value) || 5,
          max_meta: parseInt(document.getElementById('graph-meta-rounds').value) || 2,
          force_collapse: forceCollapse,
        }),
        signal: _autoRunAbort.signal,
      });
      d = await res.json();
    } catch(e) {
      if (e.name === 'AbortError') { _autoRunLog.push({step: step + 1, action: 'STOPPED', reason: 'User stopped'}); break; }
      throw e;
    }
    _autoRunLog.push({step: step + 1, action: d.action, reason: d.reason});

    // Live metrics overlay
    _updateRunOverlay(step + 1, d.phase || d.action, d.horizon_metrics);

    // Cognitive cone: dual cones when tick emits pump
    try {
      const hm = d.horizon_metrics || {};
      if (d.action === 'pump') {
        graphRenderCone({
          precision: hm.precision, state: hm.state,
          gamma_eff: hm.gamma_eff || hm.gamma, pump: true,
        });
      }
    } catch(e) {}

    if (d.action === 'none' || d.action === 'stable') {
      _autoRunLog.push({step: step + 1, action: 'STABLE', reason: d.reason});
      break;
    }

    // Pause-on-question (v2): tick asks user for clarification
    if (d.action === 'ask') {
      _autoRunLog.push({step: step + 1, action: 'ASK', reason: d.reason});
      console.log('[autorun] Pause-on-question: system asks user');
      // Fire /graph/assist to generate the question
      try {
        const lang = (document.getElementById('lang-select') || {}).value || 'ru';
        const qres = await fetch('/graph/assist', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ lang: lang }),
        });
        const qd = await qres.json();
        if (qd.question) {
          _autoRunLog.push({step: step + 1, action: 'QUESTION', reason: qd.question});
          // Surface in UI — show the question prominently and pause autorun
          alert('Baddle спрашивает:\n\n' + qd.question + '\n\n(Ответ добавится как ' + qd.answer_kind + ')');
          // Stop autorun — user needs to answer via chat
          _autoRunLog.push({step: step + 1, action: 'PAUSED', reason: 'Waiting for user answer'});
        }
      } catch(e) {
        console.warn('[autorun] /graph/assist failed:', e);
      }
      break;  // stop autorun, resume on next user input
    }

    // 2. Execute action automatically
    const targetIdx = Array.isArray(d.target) ? d.target[0] : d.target;
    if (targetIdx !== undefined) {
      graphSelectedNode = targetIdx;
    }

    const hp = d.horizon_params || {};  // dynamic temp/top_k from Horizon
    try {
      if (d.action === 'smartdc') {
        await _autoRunSmartDC(targetIdx, hp);
      } else if (d.action === 'elaborate') {
        await _autoRunElaborate(targetIdx, hp);
      } else if (d.action === 'think_toward') {
        await _autoRunThink(hp);
      } else if (d.action === 'collapse') {
        await _autoRunCollapse(d.target);
      } else if (d.action === 'pump') {
        await _autoRunPump(d.target, hp);
      } else if (d.action === 'compare') {
        await _autoRunCompare(d.target, hp);
        _autoRunLog.push({step: step + 1, action: 'XOR_DECIDED', reason: 'Comparison complete'});
        break;  // XOR decided — stop autorun
      }
    } catch(e) {
      if (e.name === 'AbortError') { _autoRunLog.push({step: step + 1, action: 'STOPPED', reason: 'User stopped'}); break; }
      console.error('AutoRun action error:', e);
      _autoRunLog.push({step: step + 1, action: 'ERROR', reason: e.message});
      break;
    }

    // 3. Update UI + auto-layout
    graphDrawSvg();  // full layout recalc, not just render
    graphUpdateThoughtsList();

    // 3.5 Check model exhaustion — natural convergence
    if (_autoRunExhausted >= 3) {
      _autoRunLog.push({step: step + 1, action: 'EXHAUSTED', reason: 'Model ran out of novel ideas. Converging.'});
      console.log('[autorun] model exhausted — stopping explore, final synthesis');
      break;
    }

    // 4. Small delay for visibility
    await new Promise(r => setTimeout(r, 500));
  }

  _autoRunning = false;
  btn.textContent = 'Run';
  btn.style.background = '#6d28d9';
  btn.style.borderColor = '#6d28d9';
  // Update overlay to show final state
  const _ov = document.getElementById('graph-run-overlay');
  if (_ov) {
    document.getElementById('graph-run-status').textContent = '✓ Complete';
    document.getElementById('graph-run-status').style.color = '#10b981';
    // Keep visible for 10s then hide
    setTimeout(() => { _ov.style.display = 'none'; }, 10000);
  }

  // Final summary — pyramidal batch synthesis
  try {
    const outputFormat = document.getElementById('graph-output-format').value;
    if (outputFormat !== 'none') {
      // Final summary selection criteria:
      // 1. Only hypothesis/thought nodes (not evidence, not goal)
      // 2. Prefer collapse-synthesized nodes (they already contain child ideas)
      // 3. Exclude source nodes that were collapsed into a synthesis
      // 4. Sort by confidence descending — best material first
      const stableThreshold = parseFloat(document.getElementById('graph-stable-threshold').value) || 0.8;
      const directed = graphData.directed_edges || [];
      // Find nodes that are collapse-sources (have directed edge TO a higher-depth node)
      const collapsedInto = new Set();
      for (const [from, to] of directed) {
        const fromN = graphData.nodes[from];
        const toN = graphData.nodes[to];
        if (fromN && toN && toN.depth > fromN.depth) {
          collapsedInto.add(from); // 'from' was collapsed into 'to'
        }
      }
      const allNodes = graphData.nodes
        .filter(n => n.depth >= 0
          && n.type !== 'goal'
          && n.type !== 'evidence'
          && !collapsedInto.has(n.id))
        .sort((a, b) => (b.confidence || 0.5) - (a.confidence || 0.5));
      const indices = allNodes.map(n => n.id);
      if (indices.length >= 2) {
        const goalNode = graphData.nodes.find(n => n.type === 'goal');
        const goalText = goalNode ? goalNode.text : '';
        const params = graphGetParams();

        const BATCH_SIZE = 5;
        let sectionIndices = [];
        const essayTokens = parseInt(document.getElementById('graph-essay-tokens').value) || 6000;

        const batchedEssay = document.getElementById('graph-autorun-batched').checked;
        if (outputFormat === 'essay' && batchedEssay && indices.length > BATCH_SIZE) {
          // Pyramidal: split into batches → collapse each into a section → final essay from sections
          const batches = [];
          for (let i = 0; i < indices.length; i += BATCH_SIZE) {
            batches.push(indices.slice(i, i + BATCH_SIZE));
          }
          _autoRunLog.push({step: _autoRunLog.length + 1, action: 'FINAL_SECTIONS', reason: `${batches.length} batches of ~${BATCH_SIZE} from ${indices.length} nodes`});

          // Phase 1: collapse each batch into a section
          for (let b = 0; b < batches.length; b++) {
            const batch = batches[b];
            console.log(`[autorun] final section ${b+1}/${batches.length}: nodes ${batch.join(',')}`);
            const secRes = await _autoFetch('/graph/collapse', {
              method: 'POST',
              headers: {'Content-Type': 'application/json'},
              body: JSON.stringify({
                cluster: batch,
                mode: 'long',
                no_merge: true,
                custom_max_tokens: 1500,
                collapse_prompt: (goalText ? 'Goal: ' + goalText + '\n' : '') + 'Write a detailed section covering these ideas. Include reasoning and examples.',
                ...params
              })
            });
            const secD = await secRes.json();
            if (!secD.error) {
              graphUpdateView(secD);
              const secIdx = graphData.nodes.length - 1;
              sectionIndices.push(secIdx);
              graphDrawSvg();
              graphUpdateThoughtsList();
            }
          }

          // Phase 2: final essay from sections
          if (sectionIndices.length >= 2) {
            _autoRunLog.push({step: _autoRunLog.length + 1, action: 'FINAL_ESSAY', reason: `essay from ${sectionIndices.length} sections`});
            const essayRes = await _autoFetch('/graph/collapse', {
              method: 'POST',
              headers: {'Content-Type': 'application/json'},
              body: JSON.stringify({
                cluster: sectionIndices,
                mode: 'long',
                no_merge: true,
                custom_max_tokens: essayTokens,
                collapse_prompt: (goalText ? 'Goal: ' + goalText + '\n\n' : '')
                  + 'Combine these sections into a comprehensive essay. Add an introduction and conclusion. Maintain all arguments and details from each section.',
                ...params
              })
            });
            const essayD = await essayRes.json();
            if (!essayD.error) {
              graphUpdateView(essayD);
              const essayIdx = graphData.nodes.length - 1;
              if (goalNode) {
                await _autoFetch('/graph/link', {
                  method: 'POST',
                  headers: {'Content-Type': 'application/json'},
                  body: JSON.stringify({ a: essayIdx, b: goalNode.id, ...params })
                }).then(r => r.json()).then(d3 => { if (!d3.error) graphUpdateView(d3); }).catch(() => {});
              }
            }
          }
        } else {
          // Non-essay or small graph: single collapse (as before)
          _autoRunLog.push({step: _autoRunLog.length + 1, action: 'FINAL_SUMMARY', reason: outputFormat + ' from ' + indices.length + ' nodes'});
          const formatPrompts = {
            essay: 'Write a comprehensive essay. Include ALL ideas as sections with reasoning. Add a conclusion. Do NOT repeat the introduction or restate the title.',
            brief: 'Write a brief summary in 3-5 sentences capturing the key findings.',
            list: 'Write a structured list of key points with brief explanations for each.',
          };
          const colRes = await _autoFetch('/graph/collapse', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
              cluster: indices,
              mode: outputFormat === 'essay' ? 'long' : 'short',
              no_merge: true,
              custom_max_tokens: outputFormat === 'essay' ? essayTokens : 1500,
              collapse_prompt: (goalText ? 'Goal: ' + goalText + '\n\n' : '') + formatPrompts[outputFormat],
              ...params
            })
          });
          const d2 = await colRes.json();
          if (!d2.error) {
            graphUpdateView(d2);
            const summaryIdx = graphData.nodes.length - 1;
            if (goalNode) {
              await _autoFetch('/graph/link', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ a: summaryIdx, b: goalNode.id, ...params })
              }).then(r => r.json()).then(d3 => { if (!d3.error) graphUpdateView(d3); }).catch(() => {});
            }
          }
        }

        graphDrawSvg();
        graphUpdateThoughtsList();
      }
    }
  } catch(e) {
    if (e.name !== 'AbortError') console.error('Final summary error:', e);
  }
  _autoRunAbort = null;

  // Show log
  const panel = document.getElementById('graph-detail');
  panel.style.display = '';
  document.getElementById('graph-detail-view').innerHTML =
    '<div style="color:#a78bfa;font-weight:bold;margin-bottom:6px">\uD83D\uDD04 Auto-run complete (' + _autoRunLog.length + ' steps)</div>'
    + _autoRunLog.map(l =>
      '<div style="font-size:11px;color:#9ca3af">'
      + '<span style="color:#64748b">#' + l.step + '</span> '
      + '<span style="color:' + ({smartdc:'#facc15',elaborate:'#a78bfa',expand:'#3b82f6',collapse:'#10b981',think_toward:'#3b82f6',elaborate_toward:'#a78bfa',STABLE:'#10b981',ERROR:'#ef4444'}[l.action]||'#64748b') + '">' + l.action + '</span> '
      + l.reason
      + '</div>'
    ).join('');
}

// ── Cognitive cone viz (FE-3, v5b) ──

/**
 * Render cognitive cone into #graph-cone-viz.
 *
 * Single cone: apex at top, opens downward (wide horizon) or narrows (focus).
 *   - Half-angle scaled from (1 − precision): high precision → narrow cone.
 *   - Fill color by state: exploration=indigo, execution=green, freeze=red, etc.
 *   - Inner circle = γ_eff as sensitivity ring.
 *
 * Dual cones (Pump): two apexes facing each other, overlap zone highlighted.
 *
 * @param {object} opts
 *   precision: 0..1
 *   state:    "exploration"|"execution"|"recovery"|"integration"|"stabilize"|"conflict"|"protective_freeze"
 *   gamma_eff: γ·S for sensitivity ring
 *   pump:     true|false — render two cones (for Pump action)
 */
function graphRenderCone(opts = {}) {
  const svg = document.getElementById('graph-cone-viz');
  if (!svg) return;
  const w = 180, h = 180;
  const precision = typeof opts.precision === 'number' ? opts.precision : 0.5;
  const state = opts.state || 'exploration';
  const gammaEff = typeof opts.gamma_eff === 'number' ? opts.gamma_eff : 1.2;
  const pump = !!opts.pump;

  // Half-angle from precision — narrow when focused, wide when exploring
  const halfAngleDeg = 10 + (1 - precision) * 50;  // 10° at p=1, 60° at p=0

  // State → color map
  const stateColors = {
    exploration:       { stroke: '#6366f1', fill: 'rgba(99,102,241,0.12)' },
    execution:         { stroke: '#10b981', fill: 'rgba(16,185,129,0.12)' },
    recovery:          { stroke: '#f59e0b', fill: 'rgba(245,158,11,0.12)' },
    integration:       { stroke: '#8b5cf6', fill: 'rgba(139,92,246,0.12)' },
    stabilize:         { stroke: '#06b6d4', fill: 'rgba(6,182,212,0.12)' },
    conflict:          { stroke: '#ef4444', fill: 'rgba(239,68,68,0.15)' },
    protective_freeze: { stroke: '#dc2626', fill: 'rgba(220,38,38,0.25)' },
  };
  const c = stateColors[state] || stateColors.exploration;

  // Clear
  while (svg.firstChild) svg.removeChild(svg.firstChild);

  const NS = 'http://www.w3.org/2000/svg';

  function conePath(apexX, apexY, dirX, dirY, length, halfAngle) {
    // apex = point, dir = unit vector outward, halfAngle in radians
    const dx = dirX, dy = dirY;
    // Perpendicular
    const px = -dy, py = dx;
    const baseCx = apexX + dx * length;
    const baseCy = apexY + dy * length;
    const spread = length * Math.tan(halfAngle);
    const leftX = baseCx + px * spread, leftY = baseCy + py * spread;
    const rightX = baseCx - px * spread, rightY = baseCy - py * spread;
    return `M${apexX},${apexY} L${leftX},${leftY} L${rightX},${rightY} Z`;
  }

  function makeEl(tag, attrs = {}) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }

  // Background subtle
  svg.appendChild(makeEl('rect', {
    x: 0, y: 0, width: w, height: h,
    fill: 'rgba(255,255,255,0.5)', rx: 8,
  }));

  const rad = halfAngleDeg * Math.PI / 180;

  if (pump) {
    // Two cones facing each other horizontally
    const apex1 = [w * 0.18, h / 2];
    const apex2 = [w * 0.82, h / 2];
    const coneLen = w * 0.55;

    svg.appendChild(makeEl('path', {
      d: conePath(apex1[0], apex1[1], 1, 0, coneLen, rad),
      fill: c.fill, stroke: c.stroke, 'stroke-width': 1.5,
    }));
    svg.appendChild(makeEl('path', {
      d: conePath(apex2[0], apex2[1], -1, 0, coneLen, rad),
      fill: c.fill, stroke: c.stroke, 'stroke-width': 1.5,
    }));
    // Apex markers
    svg.appendChild(makeEl('circle', { cx: apex1[0], cy: apex1[1], r: 4, fill: c.stroke }));
    svg.appendChild(makeEl('circle', { cx: apex2[0], cy: apex2[1], r: 4, fill: c.stroke }));
    // Overlap zone — diamond in middle where cones meet
    const overlapW = Math.max(10, coneLen * Math.tan(rad));
    const cx = w / 2, cy = h / 2;
    svg.appendChild(makeEl('path', {
      d: `M${cx - overlapW / 2},${cy} L${cx},${cy - overlapW / 2} L${cx + overlapW / 2},${cy} L${cx},${cy + overlapW / 2} Z`,
      fill: 'rgba(16,185,129,0.25)', stroke: '#10b981', 'stroke-width': 1, 'stroke-dasharray': '3,2',
    }));
    // Label
    const label = makeEl('text', {
      x: w / 2, y: h - 8, 'text-anchor': 'middle',
      fill: c.stroke, 'font-size': 10, 'font-weight': 600,
    });
    label.textContent = 'ищу мост · зона пересечения';
    const tt = makeEl('title');
    tt.textContent = 'Pump: двойной конус. Зона в середине = где могут встретиться далёкие идеи.';
    label.appendChild(tt);
    svg.appendChild(label);
  } else {
    // Single cone pointing down from apex at top
    const apex = [w / 2, 20];
    const coneLen = h * 0.65;
    svg.appendChild(makeEl('path', {
      d: conePath(apex[0], apex[1], 0, 1, coneLen, rad),
      fill: c.fill, stroke: c.stroke, 'stroke-width': 1.5,
    }));
    svg.appendChild(makeEl('circle', { cx: apex[0], cy: apex[1], r: 5, fill: c.stroke }));
    // γ_eff sensitivity ring at ~40% down
    const ringY = apex[1] + coneLen * 0.4;
    const ringR = Math.max(6, gammaEff * 5);
    svg.appendChild(makeEl('circle', {
      cx: apex[0], cy: ringY, r: ringR,
      fill: 'none', stroke: c.stroke, 'stroke-width': 0.8,
      'stroke-dasharray': '2,2', opacity: 0.6,
    }));
    // State label (human-readable, tech in tooltip via <title>)
    const stateLabels = {
      exploration: 'исследует', execution: 'фокус', recovery: 'восстанавливается',
      integration: 'собирает', stabilize: 'стабилизация', conflict: 'конфликт',
      protective_freeze: 'защита',
    };
    const widthPct = Math.round((1 - precision) * 100);
    const label = makeEl('text', {
      x: w / 2, y: h - 8, 'text-anchor': 'middle',
      fill: c.stroke, 'font-size': 10, 'font-weight': 600,
    });
    label.textContent = (stateLabels[state] || state) + ` · ширина ${widthPct}%`;
    const titleEl = makeEl('title');
    titleEl.textContent = `${state} · Π=${precision.toFixed(2)} · γ_eff=${gammaEff.toFixed(2)}`;
    label.appendChild(titleEl);
    svg.appendChild(label);
  }
}

// Initial render with defaults
if (typeof window !== 'undefined') {
  window.addEventListener('DOMContentLoaded', () => {
    try { graphRenderCone({ precision: 0.4, state: 'exploration', gamma_eff: 1.2 }); } catch(e) {}
  });
}

// ── Run overlay: live convergence metrics ──
let _autoRunSparkline = [];

function _updateRunOverlay(step, phase, horizonMetrics) {
  const stableThreshold = parseFloat(document.getElementById('graph-stable-threshold').value) || 0.8;
  const nodes = graphData.nodes || [];
  const hyps = nodes.filter(n => (n.type === 'hypothesis' || n.type === 'thought') && n.depth >= 0);
  const verified = hyps.filter(n => n.confidence >= stableThreshold);
  const allActive = nodes.filter(n => n.depth >= 0 && n.type !== 'evidence' && n.type !== 'goal');
  const avgConf = allActive.length > 0 ? allActive.reduce((s, n) => s + (n.confidence || 0.5), 0) / allActive.length : 0;
  const ratio = hyps.length > 0 ? verified.length / hyps.length : 0;

  document.getElementById('graph-run-step').textContent = step;
  document.getElementById('graph-run-phase').textContent = phase;
  document.getElementById('graph-run-hyps').textContent = hyps.length;
  document.getElementById('graph-run-verified').textContent = verified.length;

  // Horizon metrics
  const hm = horizonMetrics || {};
  const precisionStr = hm.precision !== undefined ? ` Π=${hm.precision}` : '';
  const stateStr = hm.state ? ` ${hm.state.toUpperCase()}` : '';
  document.getElementById('graph-run-avg').textContent = Math.round(avgConf * 100) + '%' + precisionStr;
  document.getElementById('graph-run-status').textContent = phase === 'synthesize' ? '✓ Converged' : '⟳' + stateStr;
  document.getElementById('graph-run-status').style.color = phase === 'synthesize' ? '#10b981' : '#6d28d9';

  // Render cognitive cone (FE-3)
  try {
    graphRenderCone({
      precision: hm.precision,
      state: hm.state || 'exploration',
      gamma_eff: hm.gamma_eff || hm.gamma,
      pump: phase === 'generate' && (hm.tick_engine === 'nand' || false),
    });
  } catch(e) { /* silent */ }

  // Sparkline: track verified ratio over time
  _autoRunSparkline.push(ratio);
  const canvas = document.getElementById('graph-run-sparkline');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const data = _autoRunSparkline;
  if (data.length < 2) return;

  // Grid line at 100%
  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 0.5;
  ctx.beginPath();
  ctx.moveTo(0, 2); ctx.lineTo(w, 2);
  ctx.stroke();

  // Curve
  ctx.strokeStyle = '#10b981';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  const step_w = w / Math.max(data.length - 1, 1);
  for (let i = 0; i < data.length; i++) {
    const x = i * step_w;
    const y = h - data[i] * (h - 4) - 2;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Fill under curve
  ctx.lineTo((data.length - 1) * step_w, h);
  ctx.lineTo(0, h);
  ctx.closePath();
  ctx.fillStyle = 'rgba(16,185,129,0.1)';
  ctx.fill();
}

// Fetch wrapper for autorun — adds AbortController signal
function _autoFetch(url, opts = {}) {
  if (_autoRunAbort) opts.signal = _autoRunAbort.signal;
  return fetch(url, opts);
}

async function _autoRunSmartDC(idx, hp) {
  const node = graphData.nodes[idx];
  const evidenceContext = [];
  if (node && graphData.nodes) {
    for (const n of graphData.nodes) {
      if (n.type === 'evidence' && n.evidence_target === idx) {
        evidenceContext.push((n.evidence_relation === 'contradicts' ? '[-] ' : '[+] ') + n.text);
      }
    }
  }
  const res = await _autoFetch('/graph/smartdc', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      index: idx,
      lang: document.getElementById('lang-select').value,
      temp: hp.temperature || parseFloat(document.getElementById('graph-temp').value) || 0.9,
      top_k: hp.top_k || parseInt(document.getElementById('graph-topk').value) || 40,
      seed: parseInt(document.getElementById('graph-seed').value) || -1,
      threshold: parseFloat(document.getElementById('graph-threshold').value) || 0.91,
      evidence_context: evidenceContext.length > 0 ? evidenceContext : undefined,
    })
  });
  const d = await res.json();
  if (d.synthesis) {
    // Autorun: always replace in place — no new nodes, just update text + confidence
    graphData.nodes[idx].text = d.synthesis;
    graphData.nodes[idx].confidence = d.confidence;
    const r3 = await _autoFetch('/graph/studio/apply-rephrase', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        index: idx, text: d.synthesis, ...graphGetParams()
      })
    });
    const d3 = await r3.json();
    if (!d3.error) graphUpdateView(d3);
    await _autoFetch('/graph/confidence', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({index: idx, value: d.confidence})
    }).catch(() => {});
    // Send horizon feedback: surprise = 1 - confidence
    await _autoFetch('/graph/horizon-feedback', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        surprise: 1 - (d.confidence || 0.5),
        gradient: d.confidence >= 0.8 ? 1 : d.confidence < 0.5 ? -1 : 0,
        phase: 'doubt',
      })
    }).catch(() => {});
  }
}

async function _autoRunElaborate(idx, hp) {
  const params = graphGetParams();
  if (hp && hp.temperature) params.temp = hp.temperature;
  if (hp && hp.top_k) params.top_k = hp.top_k;
  const res = await _autoFetch('/graph/elaborate', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ index: idx, n: 2, ...params })
  });
  const d = await res.json();
  if (!d.error) graphUpdateView(d);
}


async function _autoRunThink(hp) {
  const params = graphGetParams();
  if (hp && hp.temperature) params.temp = hp.temperature;
  if (hp && hp.top_k) params.top_k = hp.top_k;
  if (hp && hp.novelty_threshold) params.novelty_threshold = hp.novelty_threshold;
  const goalNode = graphData.nodes.find(n => n.type === 'goal');
  if (!goalNode) { console.log('[autorun] No goal node for Think'); return; }
  const res = await _autoFetch('/graph/think', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ topic: goalNode.text, n: 10, source_idx: goalNode.id, existing: graphData.nodes, ...params })
  });
  const d = await res.json();
  if (!d.error) {
    graphUpdateView(d);
    // Track model exhaustion: if mostly duplicates, signal to stop exploring
    if (d.duplicates_skipped > 0 && d.new_count <= 1) {
      _autoRunExhausted = (_autoRunExhausted || 0) + 1;
      console.log(`[autorun] model exhaustion: ${d.duplicates_skipped} rejected, ${d.new_count} new (streak: ${_autoRunExhausted})`);
    } else {
      _autoRunExhausted = 0;
    }
  }
}

async function _autoRunCollapse(indices) {
  const params = graphGetParams();
  // Autorun merge always removes originals — no_merge would cause infinite growth
  const res = await _autoFetch('/graph/collapse', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ cluster: indices, mode: 'short', no_merge: false, ...params })
  });
  const d = await res.json();
  if (!d.error) {
    graphUpdateView(d);
    const newIdx = graphData.nodes.length - 1;
    graphSelectedNode = newIdx;
    graphDrawSvg();
    graphUpdateThoughtsList();
  }
}

async function _autoRunPump(pair, hp) {
  if (!pair || pair.length < 2) return;
  const params = graphGetParams();
  const res = await _autoFetch('/graph/pump', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ node_a: pair[0], node_b: pair[1], max_iterations: 2, ...params })
  });
  const d = await res.json();
  if (d.error) {
    console.log('[autorun pump] no bridge:', d.error);
    return;
  }
  // Save best bridge as node
  const bridges = d.all_bridges || [];
  if (bridges.length > 0) {
    const best = bridges[0];
    const text = best.synthesis || best.text;
    const addRes = await _autoFetch('/graph/add', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ text: text, node_type: 'hypothesis', ...params })
    });
    const addD = await addRes.json();
    if (!addD.error) {
      graphUpdateView(addD);
      const newIdx = graphData.nodes.length - 1;
      // Link to both sources
      await _autoFetch('/graph/link', { method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ a: newIdx, b: pair[0], ...params }) }).then(r => r.json()).then(d2 => { if (!d2.error) graphUpdateView(d2); }).catch(() => {});
      await _autoFetch('/graph/link', { method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ a: newIdx, b: pair[1], ...params }) }).then(r => r.json()).then(d2 => { if (!d2.error) graphUpdateView(d2); }).catch(() => {});
      console.log('[autorun pump] bridge saved:', best.text.substring(0, 40), 'quality:', best.quality);
    }
  }
}


async function _autoRunCompare(indices, hp) {
  if (!indices || indices.length < 2) return;
  const params = graphGetParams();
  const res = await _autoFetch('/graph/compare', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ indices: indices, lang: params.lang || 'ru', temp: hp.temperature || 0.5, top_k: hp.top_k || 40 })
  });
  const d = await res.json();
  if (d.error) { console.log('[autorun compare] error:', d.error); return; }

  // Log result
  console.log('[autorun compare]', d.result);
  _autoRunLog.push({step: _autoRunLog.length + 1, action: 'COMPARE', reason: d.result});

  // Boost winner confidence
  if (d.winner_idx !== null && d.winner_idx !== undefined) {
    await _autoFetch('/graph/confidence', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ index: d.winner_idx, value: 0.95 })
    }).catch(() => {});
    console.log('[autorun compare] winner: #' + d.winner_idx);
  }
}
