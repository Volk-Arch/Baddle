// ── Wave thoughts panel — background mind feed (sub-tab) ────────────
//
// Что wave думает прямо сейчас — emissions, continuous resonance
// (sub-threshold), recall history, W matrix activity. Auto-refresh каждые
// 4 sec когда sub-tab active. Не invasive в чат.
//
// Зависит от global'ов:
//   _baddleSub — текущая sub-page (из sub-tabs.js)

let _waveThoughtsTimer = null;

function escapeHtmlWaveTh(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function _waveAge(seconds) {
  if (seconds == null) return '';
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return s + 's';
  if (s < 3600) return Math.round(s / 60) + 'm';
  if (s < 86400) return Math.round(s / 3600) + 'h';
  return Math.round(s / 86400) + 'd';
}

function _waveKindEmoji(kind) {
  return ({
    focus:      '⊕',
    dissonance: '✗',
    recall:     '↺',
  })[kind] || '◦';
}

function _waveSourceEmoji(source) {
  return ({
    user:            '🗣',
    assistant:       '🤖',
    feedback:        '👍',
    thinking_action: '🧠',
    consolidation:   '💤',
    event:           '📌',
    chem_state:      '🧪',
  })[source] || '🔹';
}

async function waveThoughtsRefresh() {
  if (_baddleSub !== 'wave') return;  // только когда sub-tab active
  try {
    const r = await fetch('/wave/thoughts').then(x => x.json());
    const status = document.getElementById('wave-thoughts-status');

    if (!r.initialized) {
      if (status) status.textContent = 'wave engine не активен (отправь сообщение в чат)';
      return;
    }

    if (status) status.innerHTML = `<span style="color:#6fcf97">● live</span> · refresh 4s · tick ${r.tick}`;

    // State grid
    const setText = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setText('wave-th-coh',  (r.coherence || 0).toFixed(3));
    setText('wave-th-dist', (r.distinctness || 0).toFixed(3));
    setText('wave-th-tick', r.tick);
    setText('wave-th-mem',  r.memory_size);
    setText('wave-th-tod',  r.tod_label);
    setText('wave-th-win',  (r.w_in_norm || 0).toFixed(2));
    setText('wave-th-wint', (r.w_internal_norm || 0).toFixed(2));

    const lastEl = document.getElementById('wave-th-last');
    if (lastEl) {
      if (r.last_emission) {
        lastEl.innerHTML = `${_waveKindEmoji(r.last_emission.kind)} <strong>${r.last_emission.kind}</strong> tick ${r.last_emission.tick} · ${escapeHtmlWaveTh(r.last_emission.note || '')}`;
      } else {
        lastEl.textContent = '—';
      }
    }

    // Continuous resonance — top matches
    const contEl = document.getElementById('wave-th-continuous');
    if (contEl) {
      if (r.continuous_resonance && r.continuous_resonance.length > 0) {
        contEl.innerHTML = r.continuous_resonance.slice(0, 5).map(it => {
          const src = _waveSourceEmoji(it.source || it.kind);
          const sim = (it.similarity || 0).toFixed(2);
          return `<div style="display:grid;grid-template-columns:20px 1fr 50px;gap:6px;align-items:baseline">`
               + `<span>${src}</span>`
               + `<span style="color:#d0d4dc">${escapeHtmlWaveTh(it.word || '—')}</span>`
               + `<span style="font-variant-numeric:tabular-nums;text-align:right">sim ${sim}</span>`
               + `</div>`;
        }).join('');
      } else {
        contEl.innerHTML = '<em>memory ещё пуста</em>';
      }
    }

    // Recent emissions feed
    const evEl = document.getElementById('wave-th-events');
    if (evEl) {
      if (r.recent_events && r.recent_events.length > 0) {
        const reversed = [...r.recent_events].reverse();
        evEl.innerHTML = reversed.map(e => {
          const emoji = _waveKindEmoji(e.kind);
          const kindClr = ({
            focus:      '#6fcf97',
            dissonance: '#eb5757',
            recall:     '#9b88e8',
          })[e.kind] || '#7b828e';
          return `<div style="display:grid;grid-template-columns:18px 50px 1fr;gap:6px;align-items:baseline">`
               + `<span style="color:${kindClr}">${emoji}</span>`
               + `<span style="color:${kindClr};font-size:10px;text-transform:uppercase">${e.kind}</span>`
               + `<span><span style="color:#7b828e">tick ${e.tick}</span> ${escapeHtmlWaveTh(e.note || '')}</span>`
               + `</div>`;
        }).join('');
      } else {
        evEl.innerHTML = '<em>пока тихо</em>';
      }
    }

    // Recall events specifically
    const recEl = document.getElementById('wave-th-recalls');
    if (recEl) {
      if (r.recent_recalls && r.recent_recalls.length > 0) {
        const reversed = [...r.recent_recalls].reverse();
        recEl.innerHTML = reversed.map(e => {
          return `<div>↺ <span style="color:#7b828e">tick ${e.tick}</span> ${escapeHtmlWaveTh(e.note)}</div>`;
        }).join('');
      } else {
        recEl.innerHTML = '<em>пока ничего не всплывало</em>';
      }
    }
  } catch (e) {
    const status = document.getElementById('wave-thoughts-status');
    if (status) status.innerHTML = '<span style="color:#eb5757">⚠ ошибка fetch</span>';
    console.warn('waveThoughtsRefresh failed', e);
  }
}

function _waveThoughtsTimerEnsure() {
  if (_waveThoughtsTimer != null) return;
  _waveThoughtsTimer = setInterval(() => {
    if (_baddleSub === 'wave') waveThoughtsRefresh();
  }, 4000);
}

// ── Rollout playground — «что если я скажу X?» ──────────────────────

// ── Reset + Manual spontaneous (demo command parity) ────────────────

async function waveResetSession() {
  if (!confirm('Сбросить wave session? Memory + events будут очищены (saved state на disk preserved).')) return;
  try {
    const r = await fetch('/wave/reset', { method: 'POST' }).then(x => x.json());
    if (r.ok) {
      const status = document.getElementById('wave-thoughts-status');
      if (status) {
        const pre = r.pre_reset || {};
        status.innerHTML = `<span style="color:#eb5757">✓ reset (lost ${pre.memory_entries||0} entries, ${pre.events_total||0} events, ${pre.tick||0} ticks)</span>`;
      }
      setTimeout(waveThoughtsRefresh, 1500);
    } else {
      alert('Reset failed: ' + (r.error || 'unknown'));
    }
  } catch (e) {
    alert('Reset failed: ' + e.message);
  }
}

async function waveTriggerSpontaneous() {
  try {
    const r = await fetch('/wave/spontaneous-now', { method: 'POST' }).then(x => x.json());
    const status = document.getElementById('wave-thoughts-status');
    if (r.ok && r.event) {
      if (status) status.innerHTML = `<span style="color:#9b88e8">↺ ${escapeHtmlWaveTh(r.event.note)}</span>`;
    } else if (r.ok) {
      if (status) status.innerHTML = '<span style="color:#7b828e">— no strong resonance (z≤2σ)</span>';
    } else {
      if (status) status.innerHTML = '<span style="color:#eb5757">⚠ ' + (r.error || 'failed') + '</span>';
    }
    setTimeout(waveThoughtsRefresh, 1500);
  } catch (e) {
    console.warn('spontaneous trigger failed', e);
  }
}

async function waveRollout() {
  const textEl = document.getElementById('wave-rollout-text');
  const afterEl = document.getElementById('wave-rollout-after');
  const statusEl = document.getElementById('wave-rollout-status');
  const resultEl = document.getElementById('wave-rollout-result');
  const summaryEl = document.getElementById('wave-rollout-summary');
  const text = (textEl?.value || '').trim();
  const ticksAfter = Math.max(0, Math.min(200, parseInt(afterEl?.value || '20')));
  if (!text) {
    if (statusEl) statusEl.innerHTML = '<span style="color:#eb5757">введи текст</span>';
    return;
  }
  if (statusEl) statusEl.innerHTML = '<em>симулирую…</em>';
  try {
    const r = await fetch('/wave/rollout', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text, ticks_after: ticksAfter}),
    }).then(x => x.json());
    if (!r.ok) {
      if (statusEl) statusEl.innerHTML = '<span style="color:#eb5757">⚠ ' + (r.error || 'failed') + '</span>';
      return;
    }
    const res = r.result;
    if (statusEl) statusEl.innerHTML = '<span style="color:#6fcf97">✓ done</span>';
    if (resultEl) resultEl.style.display = '';

    // Render trajectory chart — R + D over n_ticks
    const svg = document.getElementById('wave-rollout-chart');
    if (svg) {
      const w = 300, h = 80;
      const trajR = res.trajectory_R || [];
      const trajD = res.trajectory_D || [];
      const n = trajR.length;
      if (n === 0) {
        svg.innerHTML = '<text x="10" y="40" fill="#7b828e" font-size="11">empty trajectory</text>';
      } else {
        const allVals = [...trajR, ...trajD, res.starting_R, res.starting_D];
        const minV = Math.min(...allVals, 0);
        const maxV = Math.max(...allVals, 1);
        const rng = maxV - minV || 1;
        const step = w / Math.max(n - 1, 1);
        const path = (vals, color) => {
          let d = '';
          vals.forEach((v, i) => {
            const x = i * step;
            const y = h - ((v - minV) / rng) * (h - 6) - 3;
            d += (i === 0 ? 'M' : 'L') + x.toFixed(1) + ',' + y.toFixed(1) + ' ';
          });
          return `<path d="${d}" stroke="${color}" stroke-width="1.5" fill="none" stroke-linejoin="round"/>`;
        };
        // Starting baseline horizontal line
        const baselineY = h - ((res.starting_R - minV) / rng) * (h - 6) - 3;
        svg.innerHTML = `
          <line x1="0" y1="${baselineY}" x2="${w}" y2="${baselineY}" stroke="#3a3f4a" stroke-dasharray="2,3" stroke-width="0.5"/>
          ${path(trajR, '#6db3f2')}
          ${path(trajD, '#f2c46d')}
          <text x="4" y="12" fill="#6db3f2" font-size="9">R</text>
          <text x="4" y="22" fill="#f2c46d" font-size="9">D</text>
        `;
      }
    }
    if (summaryEl) {
      const dR = (res.final_R - res.starting_R);
      const sign = dR >= 0 ? '+' : '';
      const eventStr = res.events_emitted > 0
        ? ` · emissions: ${res.event_kinds.join(', ')}`
        : '';
      summaryEl.innerHTML = `${res.n_ticks} ticks · ΔR ${sign}${dR.toFixed(3)} (${res.starting_R.toFixed(2)}→${res.final_R.toFixed(2)}) · ΔD ${(res.final_D - res.starting_D).toFixed(3)}${eventStr}`;
    }
  } catch (e) {
    if (statusEl) statusEl.innerHTML = '<span style="color:#eb5757">⚠ ' + e.message + '</span>';
  }
}

// Hook в setBaddleSub — autorefresh при переключении на 'wave' tab
(function _waveThoughtsHookSubtab() {
  const orig = window.setBaddleSub;
  if (typeof orig !== 'function') return;
  window.setBaddleSub = function(sub) {
    orig(sub);
    if (sub === 'wave') {
      waveThoughtsRefresh();
      _waveThoughtsTimerEnsure();
    }
  };
})();
