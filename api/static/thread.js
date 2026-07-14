let _analogyRephrase = false;

function openAnalogyModal({rephrase = false, target = '', contextLabel = ''} = {}) {
  const modal = document.getElementById('analogy-modal');
  if (!modal) return;
  _analogyRephrase = rephrase;
  const input = document.getElementById('analogy-input');
  const anchor = document.getElementById('analogy-anchor');
  const ctx = document.getElementById('analogy-context');
  const statusEl = document.getElementById('analogy-status');
  const explEl = document.getElementById('analogy-explanation');
  const forksEl = document.getElementById('analogy-forks');
  if (input) { input.value = target || ''; input.toggleAttribute('hidden', !!rephrase); }
  if (anchor) anchor.value = '';
  if (statusEl) statusEl.textContent = '';
  if (explEl) explEl.textContent = '';
  if (forksEl) forksEl.innerHTML = '';
  if (ctx) {
    if (contextLabel) { ctx.textContent = contextLabel; ctx.removeAttribute('hidden'); }
    else { ctx.textContent = ''; ctx.setAttribute('hidden', ''); }
  }
  modal.removeAttribute('hidden');
  if (rephrase && anchor) anchor.focus();
  else if (input) input.focus();
}

async function submitAnalogy() {
  const input = document.getElementById('analogy-input');
  const anchorEl = document.getElementById('analogy-anchor');
  const statusEl = document.getElementById('analogy-status');
  const explEl = document.getElementById('analogy-explanation');
  const forksEl = document.getElementById('analogy-forks');
  const target = (input?.value || '').trim();
  const anchor = (anchorEl?.value || '').trim();
  if (!target) return;
  statusEl.textContent = 'настраиваю камертон...';
  explEl.textContent = '';
  forksEl.innerHTML = '';
  try {
    const r = await fetch('/api/analogy', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({target, anchor, lang: 'ru', rephrase: _analogyRephrase}),
    });
    const d = await r.json();
    if (!d.ok) { statusEl.textContent = '⚠ ' + (d.error || 'failed'); return; }
    const forks = d.forks || [];
    if (!forks.length) {
      statusEl.textContent = anchor
        ? `◊ в теме «${anchor}» substrate пока не знает достаточно — попробуй другую опору или оставь пусто`
        : '◊ substrate пока не знает достаточно твоего мира, чтобы это связать';
      return;
    }
    if (d.explanation) {
      statusEl.textContent = '';
      explEl.textContent = d.explanation;
    } else if (d.reason === 'llm_offline') {
      statusEl.textContent = '◊ LLM офлайн — вот что срезонировало из твоего:';
    } else {
      statusEl.textContent = '';
    }
    for (const f of forks) {
      const li = document.createElement('li');
      const pct = Math.round((f.resonance || 0) * 100);
      const fam = Math.round((f.familiarity || 0) * 100);
      li.innerHTML = `<div>${escapeHtml(f.text)}</div>` +
        `<div class="muted" style="font-size:11px">камертон · резонанс ${pct}% · знаком ${fam}%</div>`;
      forksEl.appendChild(li);
    }
  } catch (e) {
    statusEl.textContent = '⚠ ' + e.message;
  }
}
const analogyForm = document.getElementById('analogy-form');
if (analogyForm) {
  analogyForm.addEventListener('submit', (e) => { e.preventDefault(); submitAnalogy(); });
}
// Toolbar «🎚 Аналогия» — standalone mode (target = the concept you type).
const analogyToolbarBtn = document.querySelector('[data-open-modal="analogy-modal"]');
if (analogyToolbarBtn) {
  analogyToolbarBtn.addEventListener('click', () => openAnalogyModal({rephrase: false}));
}
// Per-reply «объясни иначе» in chat — delegation (bubbles rebuilt via innerHTML).
// Re-explains the reply via known nodes; empty anchor = auto, typed = manual domain.
const chatThreadEl = document.getElementById('chat-thread');
if (chatThreadEl) {
  chatThreadEl.addEventListener('click', (e) => {
    const btn = e.target.closest('.bubble-analogy');
    if (!btn) return;
    const bubble = btn.closest('.thread-bubble');
    const textEl = bubble && bubble.querySelector('.bubble-text');
    const reply = textEl ? textEl.textContent.trim() : '';
    if (!reply) return;
    openAnalogyModal({
      rephrase: true,
      target: reply,
      contextLabel: 'Перефразирую ответ — оставь опору пустой (подберу сам) или впиши свою тему',
    });
  });
  // 👍/👎 — steer the node's Beta belief (like → α, dislike → β). One stance
  // per card: clicking the opposite un-votes the first.
  chatThreadEl.addEventListener('click', async (e) => {
    const btn = e.target.closest('.bubble-like, .bubble-dislike');
    if (!btn) return;
    const nodeId = btn.getAttribute('data-node-id');
    if (nodeId == null) return;
    const vote = btn.classList.contains('bubble-like') ? 1 : -1;
    btn.classList.add('is-voted');
    const sib = btn.parentElement && btn.parentElement.querySelector(
      vote > 0 ? '.bubble-dislike' : '.bubble-like');
    if (sib) sib.classList.remove('is-voted');
    try {
      await fetch('/api/node/feedback', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({node_id: Number(nodeId), vote}),
      });
    } catch (err) { /* best-effort */ }
  });
  // Card-as-branch-point — «↳ продолжить» on a card → inline reply that
  // threads a chat turn FROM that node (a branched_from edge in the graph).
  chatThreadEl.addEventListener('click', (e) => {
    const btn = e.target.closest('.bubble-branch');
    if (!btn) return;
    const nodeId = parseInt(btn.getAttribute('data-node-id'), 10);
    if (isNaN(nodeId)) return;
    const bubble = btn.closest('.thread-bubble');
    if (!bubble || bubble.querySelector('.branch-input')) return;  // already open
    _showBranchInput(bubble, nodeId);
  });
  // «◊ срезонировало» — toggle the card's resonant neighbourhood panel.
  chatThreadEl.addEventListener('click', (e) => {
    const btn = e.target.closest('.bubble-resonance');
    if (!btn) return;
    const nodeId = parseInt(btn.getAttribute('data-node-id'), 10);
    if (isNaN(nodeId)) return;
    const bubble = btn.closest('.thread-bubble');
    if (!bubble) return;
    const existing = bubble.querySelector('.card-resonance');
    if (existing) { existing.remove(); _openCardPanels.resonance.delete(nodeId); return; }
    _openCardPanels.resonance.add(nodeId);
    _showCardResonance(bubble, nodeId);
  });
  // «промпт» — toggle the card's prompt-inspector panel (что ушло в LLM).
  chatThreadEl.addEventListener('click', (e) => {
    const btn = e.target.closest('.bubble-prompt');
    if (!btn) return;
    const nodeId = parseInt(btn.getAttribute('data-node-id'), 10);
    if (isNaN(nodeId)) return;
    const bubble = btn.closest('.thread-bubble');
    if (!bubble) return;
    const existing = bubble.querySelector('.card-prompt');
    if (existing) { existing.remove(); _openCardPanels.prompt.delete(nodeId); return; }
    _openCardPanels.prompt.add(nodeId);
    _showCardPrompt(bubble, nodeId);
  });
  // «↳» on a resonant item → continue (branch) FROM that resonant node.
  chatThreadEl.addEventListener('click', (e) => {
    const cont = e.target.closest('.reson-continue');
    if (!cont) return;
    const rnid = parseInt(cont.getAttribute('data-node-id'), 10);
    if (isNaN(rnid)) return;
    const row = cont.closest('.reson-row');
    if (row && !row.querySelector('.branch-input')) _showBranchInput(row, rnid);
  });
  // 🧵 → open the thread view (the «отдельный чат» / ветвь графа).
  chatThreadEl.addEventListener('click', (e) => {
    const btn = e.target.closest('.bubble-thread');
    if (!btn) return;
    const nid = parseInt(btn.getAttribute('data-node-id'), 10);
    if (!isNaN(nid)) _openThreadView(nid);
  });
}

async function _openThreadView(nodeId) {
  const modal = document.getElementById('thread-modal');
  const body = document.getElementById('thread-body');
  const meta = document.getElementById('thread-meta-label');
  if (!modal || !body) return;
  body.innerHTML = '<div class="muted" style="font-size:12px">загружаю тред…</div>';
  modal.removeAttribute('hidden');
  try {
    const r = await fetch('/api/card/thread', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({node_id: nodeId}),
    });
    const d = await r.json();
    if (!d.ok) { body.innerHTML = `<div class="muted">⚠ ${escapeHtml(d.error || 'failed')}</div>`; return; }
    const nodes = d.nodes || [];
    if (meta) meta.textContent = `${nodes.length} узлов · ветвь от #${d.root_id}`;
    if (!nodes.length) { body.innerHTML = '<div class="muted">тред пуст</div>'; return; }
    body.innerHTML = nodes.map(n => {
      const pad = 6 + (n.depth || 0) * 16;
      const color = n.role === 'user' ? 'var(--accent-2,#22d3ee)'
        : (n.role === 'baddle' ? '#fde047' : 'var(--text-muted,#a1a1aa)');
      const label = n.role === 'user' ? 'ты' : (n.role === 'baddle' ? '◊ baddle' : '◊');
      const focal = (n.id === d.focal_id) ? 'box-shadow:0 0 0 1px rgba(34,211,238,0.55);' : '';
      return `<div style="margin:4px 0 4px ${pad}px;padding:5px 8px;border-left:2px solid ${color};background:var(--bg-elev-1);border-radius:6px;${focal}">` +
        `<div style="font-size:10px;color:${color}">${label}</div>` +
        `<div style="font-size:12px;white-space:pre-wrap">${escapeHtml(n.text)}</div>` +
        `</div>`;
    }).join('');
  } catch (e) {
    body.innerHTML = `<div class="muted">⚠ ${escapeHtml(e.message)}</div>`;
  }
}

// Открытые панели карточек переживают перерисовку треда: loadChatThread
// переписывает innerHTML целиком на каждый poll/SSE. Сеты хранят node id
// раскрытых панелей; перед перерисовкой их ЖИВЫЕ элементы снимаются, после —
// возвращаются на место тем же узлом (без повторного fetch: рефетч с
// плейсхолдером мigал панель каждый poll — Igor: «то скрывается, то
// появляется»). См. _savedPanels в loadChatThread.
const _openCardPanels = { prompt: new Set(), resonance: new Set() };

// Prompt inspector — что РЕАЛЬНО ушло в LLM за этим ответом: полный system-
// промпт (все каналы grounding: identity / О СЕБЕ / felt / всплыло / RAG /
// процесс — как есть), для think-ответа цепочка итераций. Транзиентный ring
// на сервере (~60 последних) — старые карточки честно говорят «не сохранён».
async function _showCardPrompt(bubble, nodeId) {
  const panel = document.createElement('div');
  panel.className = 'card-prompt';
  panel.style.cssText = 'margin-top:6px;padding:6px 8px;border-left:2px solid #6366f1;background:var(--bg-elev-1);border-radius:6px;max-height:340px;overflow:auto';
  panel.innerHTML = '<div class="muted" style="font-size:11px">⌬ промпт…</div>';
  bubble.appendChild(panel);
  try {
    const r = await fetch(`/api/chat/prompt/${nodeId}`);
    const d = await r.json();
    if (!d.ok) {
      panel.innerHTML = `<div class="muted" style="font-size:11px">⚠ ${escapeHtml(d.error || 'не сохранён')}</div>`;
      return;
    }
    const prompts = d.prompts || [];
    const many = prompts.length > 1;
    panel.innerHTML = `<div class="muted" style="font-size:11px;margin-bottom:4px">⌬ ${many ? `цепочка мышления — ${prompts.length} запрос(ов)` : 'что ушло в LLM'}:</div>`;
    prompts.forEach((p, i) => {
      const block = document.createElement('div');
      block.style.cssText = 'margin-top:6px';
      const head = many ? `<div class="muted" style="font-size:10px;margin-bottom:2px">— запрос ${i + 1} —</div>` : '';
      block.innerHTML = head +
        `<pre style="white-space:pre-wrap;font-size:10.5px;line-height:1.45;margin:0;color:#a5b4fc;font-family:ui-monospace,monospace">${escapeHtml(p.system || '')}</pre>` +
        (p.user ? `<div style="font-size:10.5px;margin-top:4px;color:#e4e4e7"><span class="muted">user:</span> ${escapeHtml(p.user)}</div>` : '');
      panel.appendChild(block);
    });
  } catch (e) {
    panel.innerHTML = `<div class="muted" style="font-size:11px">⚠ ${escapeHtml(e.message || String(e))}</div>`;
  }
}

async function _showCardResonance(bubble, nodeId) {
  const panel = document.createElement('div');
  panel.className = 'card-resonance';
  panel.style.cssText = 'margin-top:6px;padding:6px 8px;border-left:2px solid var(--border-strong,#3f3f46);background:var(--bg-elev-1);border-radius:6px';
  panel.innerHTML = '<div class="muted" style="font-size:11px">◊ что срезонировало…</div>';
  bubble.appendChild(panel);
  try {
    const r = await fetch('/api/card/resonance', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({node_id: nodeId, top_k: 5}),
    });
    const d = await r.json();
    if (!d.ok) {
      panel.innerHTML = `<div class="muted" style="font-size:11px">⚠ ${escapeHtml(d.error || 'failed')}</div>`;
      return;
    }
    const items = d.items || [];
    if (!items.length) {
      panel.innerHTML = '<div class="muted" style="font-size:11px">◊ пока ничего не срезонировало</div>';
      return;
    }
    panel.innerHTML = '<div class="muted" style="font-size:11px;margin-bottom:4px">◊ срезонировало — продолжить отсюда:</div>';
    for (const it of items) {
      const row = document.createElement('div');
      row.className = 'reson-row';
      row.style.cssText = 'display:flex;gap:6px;align-items:flex-start;margin-top:4px';
      const pct = Math.round((it.similarity || 0) * 100);
      row.innerHTML =
        `<button type="button" class="reson-continue" data-node-id="${it.node_id}" title="продолжить отсюда" style="background:none;border:none;color:#60a5fa;cursor:pointer;font-size:12px;padding:0;line-height:1.4">↳</button>` +
        `<span style="flex:1;font-size:12px">${escapeHtml(it.text.slice(0, 140))} <span class="muted" style="font-size:10px">· ${pct}%</span></span>`;
      panel.appendChild(row);
    }
  } catch (e) {
    panel.innerHTML = `<div class="muted" style="font-size:11px">⚠ ${escapeHtml(e.message)}</div>`;
  }
}

function _showBranchInput(bubble, nodeId) {
  const ui = document.createElement('div');
  ui.className = 'branch-input';
  ui.style.cssText = 'margin-top:6px;display:flex;gap:6px;align-items:flex-start';
  ui.style.flexWrap = 'wrap';
  ui.innerHTML =
    '<textarea rows="2" placeholder="продолжить отсюда — что спросить / углубить?" ' +
    'style="flex:1 1 100%;background:var(--bg-elev-1);color:var(--text);border:1px solid var(--border);' +
    'border-radius:6px;padding:5px;font-size:12px;font-family:inherit;resize:vertical;box-sizing:border-box"></textarea>' +
    '<select class="branch-mode" title="режим продолжения" ' +
    'style="flex:1 1 auto;background:var(--bg-elev-1);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:4px;font-size:11px">' +
    '<option value="">↩ ответ (чат)</option>' +
    '<option value="horizon">↓ углубить</option>' +
    '<option value="tournament">⊕ альтернативы</option>' +
    '<option value="dispute">⚔ оспорить</option>' +
    '</select>' +
    '<button type="button" class="branch-send" title="ветвь от этой карточки (Ctrl/Cmd+Enter)" ' +
    'style="background:var(--accent,#2563eb);color:#fff;border:none;border-radius:6px;padding:5px 10px;font-size:12px;cursor:pointer">↳</button>';
  bubble.appendChild(ui);
  const ta = ui.querySelector('textarea');
  const send = ui.querySelector('.branch-send');
  ta.focus();
  const submit = async () => {
    const text = (ta.value || '').trim();
    if (text.length < 2) { ta.focus(); return; }
    const mode = (ui.querySelector('.branch-mode') || {}).value || undefined;
    send.disabled = true; send.textContent = '…';
    try {
      const r = await fetch('/api/card/branch', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({node_id: nodeId, text, mode}),
      });
      const d = await r.json();
      if (d.ok) {
        ui.remove();                                   // unblocks the 30s refresh
        if (typeof loadChatThread === 'function') await loadChatThread();
      } else {
        send.disabled = false; send.textContent = '↳';
        ta.style.borderColor = '#f87171';
      }
    } catch (e) {
      send.disabled = false; send.textContent = '↳';
      ta.style.borderColor = '#f87171';
    }
  };
  send.addEventListener('click', submit);
  ta.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); submit(); }
  });
}

// Memory timeline filter buttons (V1 dashboard parity)
document.querySelectorAll('[data-memory-filter]').forEach(btn => {
  btn.addEventListener('click', () => {
    memoryFilter = btn.dataset.memoryFilter;
    document.querySelectorAll('[data-memory-filter]').forEach(b =>
      b.classList.toggle('active', b.dataset.memoryFilter === memoryFilter)
    );
    renderMemoryTimeline();
  });
});

// Morning briefing refresh (Phase 3g)
const briefingRefresh = document.getElementById('briefing-refresh');
if (briefingRefresh) briefingRefresh.addEventListener('click', loadBriefing);

// Goal add form — predictive primitive (text + optional deadline)
const goalAddForm = document.getElementById('goal-add-form');
if (goalAddForm) {
  goalAddForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('goal-input');
    const text = input.value.trim();
    if (!text) return;
    const deadlineRaw = document.getElementById('goal-deadline')?.value;
    const body = {text};
    if (deadlineRaw) {
      const ts = Math.floor(new Date(deadlineRaw).getTime() / 1000);
      if (!isNaN(ts)) body.deadline_ts = ts;
    }
    // Power vector (Phase 3e) — V/U/interest sliders
    const vEl = document.getElementById('goal-v');
    const uEl = document.getElementById('goal-u');
    const iEl = document.getElementById('goal-interest');
    if (vEl) body.v = parseFloat(vEl.value);
    if (uEl) body.u = parseFloat(uEl.value);
    if (iEl) body.interest = parseFloat(iEl.value);
    const cat = document.getElementById('goal-category')?.value;
    if (cat) body.category = cat;
    const r = await fetch('/api/goals', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    if (d.ok) {
      input.value = '';
      const dl = document.getElementById('goal-deadline');
      if (dl) dl.value = '';
      await loadGoalsTasks();
    }
  });
}

// Recurring (привычка) add form.
const recurringAddForm = document.getElementById('recurring-add-form');
if (recurringAddForm) {
  recurringAddForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('recurring-input');
    const text = (input?.value || '').trim();
    if (!text) return;
    const body = {text, kind: 'recurring'};
    const cat = document.getElementById('recurring-category')?.value;
    if (cat) body.category = cat;
    const sched = document.getElementById('recurring-schedule')?.value.trim();
    if (sched) body.schedule = sched;
    const r = await fetch('/api/goals', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    if ((await r.json()).ok) {
      input.value = '';
      const sc = document.getElementById('recurring-schedule');
      if (sc) sc.value = '';
      await loadGoalsTasks();
    }
  });
}

// Constraint (ограничение) add form.
const constraintAddForm = document.getElementById('constraint-add-form');
if (constraintAddForm) {
  constraintAddForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('constraint-input');
    const text = (input?.value || '').trim();
    if (!text) return;
    const body = {text, kind: 'constraint'};
    const cat = document.getElementById('constraint-category')?.value;
    if (cat) body.category = cat;
    const pol = document.getElementById('constraint-polarity')?.value;
    if (pol) body.polarity = pol;
    const r = await fetch('/api/goals', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
    if ((await r.json()).ok) {
      input.value = '';
      await loadGoalsTasks();
    }
  });
}

// Idea cultivation (candidate J) — drop a raw idea, baddle develops it via
// hybrid_think; result lands as a workspace draft for review.
const ideaForm = document.getElementById('idea-form');
if (ideaForm) {
  ideaForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const input = document.getElementById('idea-input');
    const status = document.getElementById('idea-status');
    const text = (input?.value || '').trim();
    if (!text) return;
    if (status) status.textContent = '…развиваю — substrate думает (поток в Drafts)';
    input.disabled = true;
    try {
      const r = await fetch('/api/idea', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text}),
      });
      const d = await r.json();
      if (d.error) {
        if (status) status.textContent = `ошибка: ${d.error}`;
      } else {
        input.value = '';
        const preview = (d.final_text || '').slice(0, 140);
        if (status) {
          status.textContent = d.draft_id !== null
            ? `развёрнуто (${d.iterations} итераций · ${d.stop_reason}) → черновик #${d.draft_id} в Assistant`
            : `не сошлось (${d.iterations} итераций · ${d.stop_reason}) — substrate тих, попробуй позже`;
        }
        await loadIdeaPool();
        if (typeof loadDrafts === 'function') await loadDrafts();
      }
    } catch (err) {
      if (status) status.textContent = `ошибка: ${err.message || err}`;
    } finally {
      input.disabled = false;
    }
  });
}

async function loadIdeaPool() {
  const list = document.getElementById('ideas-list');
  if (!list) return;
  try {
    const r = await fetch('/api/idea/pool');
    const d = await r.json();
    const ideas = d.ideas || [];
    if (!ideas.length) {
      list.innerHTML = '<li class="muted" style="font-size:12px">пока пусто — брось идею выше</li>';
      return;
    }
    list.innerHTML = ideas.slice().reverse().map((it) => {
      const tag = it.pending ? '⏳ pending' : (it.draft_id !== null && it.draft_id !== undefined ? `→ draft #${it.draft_id}` : '— cultivation failed');
      return `<li class="idea-row"><span class="idea-text">${escapeHtml(it.text || '')}</span>` +
             `<span class="muted idea-tag">${tag}</span></li>`;
    }).join('');
  } catch (e) { /* idle */ }
}

// § Emission feed — substrate's outward voice (proactive surface).
// Client-side last-seen cursor (localStorage) marks read; «new» badge on
// items whose ts > cursor. Front page of Assistant tab per roadmap.
const EMISSIONS_LS_KEY = 'baddle_emissions_last_seen';
// kind=chat dropped — chat replies render как role=baddle bubbles в the
// thread (canonical surface), not as emissions.
const EMISSION_KIND_META = {
  antenna:      {emoji: '👁',  label: 'antenna',     hint: 'long-period observation'},
  briefing:     {emoji: '🌅', label: 'briefing',    hint: 'утренний / вечерний'},
  analogy_probe:{emoji: '🎚', label: 'камертон',    hint: 'тянется к тебе через знакомое'},
  reach_out:    {emoji: '🎚', label: 'окликнул',    hint: 'на дефиците тянется к тебе через знакомое'},
  stuck:        {emoji: '🧩', label: 'застряли',    hint: 'мы буксуем — зову подумать вместе'},
  finding:      {emoji: '🎁', label: 'находка',     hint: 'своя мысль срезонировала с твоей целью'},
  life:         {emoji: '◊',  label: 'жизнь',       hint: 'своя цель · план · действие'},
  spontaneous:  {emoji: '✨', label: 'spontaneous', hint: 'z-score outlier recall'},
  scout:        {emoji: '🧭', label: 'scout',       hint: 'adjacent thought'},
  pump:         {emoji: '💧', label: 'pump',        hint: 'iterative elaboration'},
  collapse:     {emoji: '🔮', label: 'collapse',    hint: 'consolidation synthesis'},
  rem:          {emoji: '💤', label: 'REM',         hint: 'nightly creative pump'},
  idea:         {emoji: '🌱', label: 'idea',        hint: 'pool seed'},
  draft:        {emoji: '📋', label: 'draft',       hint: 'pending review'},
};

function _emissionsLastSeen() {
  try {
    const v = localStorage.getItem(EMISSIONS_LS_KEY);
    return v ? parseFloat(v) : 0;
  } catch (e) { return 0; }
}

function _emissionsMarkSeen(ts) {
  try { localStorage.setItem(EMISSIONS_LS_KEY, String(ts)); }
  catch (e) {}
}

function _formatEmissionAge(ts) {
  const now = Date.now() / 1000;
  const age = Math.max(0, now - ts);
  if (age < 60) return `${Math.floor(age)}с`;
  if (age < 3600) return `${Math.floor(age / 60)}м`;
  if (age < 86400) return `${Math.floor(age / 3600)}ч`;
  return `${Math.floor(age / 86400)}д`;
}

// Collapse consecutive scout emissions — the substrate fires many in a row, which
// floods the feed (Igor). Show only the NEWEST of a run; hide the rest behind a
// «↑ ещё N scout» toggle. Expanded runs are remembered (keyed by the run's first
// node id) so the 1s poll re-render doesn't re-collapse what the user opened.
const _expandedScoutRuns = new Set();

function _collapseScoutRuns(thread) {
  const bubbles = Array.from(thread.children).filter(
    el => el.classList && el.classList.contains('thread-bubble'));
  let i = 0;
  while (i < bubbles.length) {
    if (bubbles[i].dataset.kind === 'scout') {
      let j = i;
      while (j + 1 < bubbles.length && bubbles[j + 1].dataset.kind === 'scout') j++;
      const run = bubbles.slice(i, j + 1);
      if (run.length >= 2) {
        const hidden = run.slice(0, -1);                    // keep the newest, hide the rest
        const key = run[0].dataset.nodeId || ('sr' + i);
        const expanded = _expandedScoutRuns.has(key);
        hidden.forEach(b => { b.dataset.run = key; b.classList.toggle('emission-collapsed', !expanded); });
        const toggle = document.createElement('button');
        toggle.className = 'scout-run-toggle';
        toggle.type = 'button';
        toggle.dataset.run = key;
        toggle.textContent = expanded
          ? `свернуть ${hidden.length} scout ↑` : `↑ ещё ${hidden.length} scout`;
        run[0].parentNode.insertBefore(toggle, run[0]);
      }
      i = j + 1;
    } else i++;
  }
}

// One delegated listener (added once) — toggle a run open/closed + remember it.
document.addEventListener('click', (e) => {
  const t = e.target.closest && e.target.closest('.scout-run-toggle');
  if (!t) return;
  const key = t.dataset.run;
  if (_expandedScoutRuns.has(key)) _expandedScoutRuns.delete(key);
  else _expandedScoutRuns.add(key);
  const expanded = _expandedScoutRuns.has(key);
  const hidden = document.querySelectorAll(`.thread-bubble[data-run="${key}"]`);
  hidden.forEach(b => b.classList.toggle('emission-collapsed', !expanded));
  t.textContent = expanded
    ? `свернуть ${hidden.length} scout ↑` : `↑ ещё ${hidden.length} scout`;
});

// Recall log — substrate's узнавания (past text re-surfaces when current
// cortical phase pattern matches stored signature). Feeds от `wave_event`
// SSE с event_kind='recall'. Capped к last RECALL_MAX. Init loads any
// recent recalls already in state.recent_events buffer.
const _recallHistory = [];
const _RECALL_MAX = 50;

function _pushRecall(e) {
  if (!e || !e.text) return;
  _recallHistory.unshift({
    ts: e.loop_ts || (Date.now() / 1000),
    text: String(e.text),
    source: String(e.source || ''),
    coherence: e.coherence,
    similarity: e.similarity,
    isFresh: true,
  });
  if (_recallHistory.length > _RECALL_MAX) _recallHistory.length = _RECALL_MAX;
  renderRecallList();
  // Drop is-fresh after fade window so it doesn't accumulate.
  setTimeout(() => {
    for (const r of _recallHistory) r.isFresh = false;
  }, 4000);
}

function renderRecallList() {
  const list = document.getElementById('recall-list');
  const meta = document.getElementById('recall-meta');
  if (!list) return;
  if (!_recallHistory.length) {
    list.innerHTML = '<li class="muted" style="font-size:12px;padding:6px 0">пока тишина — substrate не узнал ничего</li>';
    if (meta) meta.textContent = 'past text re-surfaces при phase-match — узнавания, не мысли';
    return;
  }
  if (meta) meta.textContent = `${_recallHistory.length} узнаваний`;
  list.innerHTML = _recallHistory.map(r => {
    const age = _formatEmissionAge(r.ts);
    const src = r.source || '';
    let sourceTag, sourceCls;
    if (src === 'user_message') {
      sourceTag = '🧍 ты'; sourceCls = 'is-user';
    } else if (src.startsWith('baddle') || src.startsWith('wave')) {
      sourceTag = '◊ baddle'; sourceCls = 'is-baddle';
    } else {
      sourceTag = src || '·'; sourceCls = '';
    }
    const simStr = (r.similarity != null && !isNaN(r.similarity))
      ? Number(r.similarity).toFixed(2) : '';
    const rowCls = ['recall-row'];
    if (r.isFresh) rowCls.push('is-fresh');
    return `<li class="${rowCls.join(' ')}">
      <span class="recall-time">${age}</span>
      <span class="recall-source ${sourceCls}">${sourceTag}</span>
      <span class="recall-text" title="coh ${r.coherence != null ? Number(r.coherence).toFixed(2) : '?'}">«${escapeHtml(r.text)}»</span>
      <span class="recall-sim">${simStr}</span>
    </li>`;
  }).join('');
}

async function loadRecallHistory() {
  // Init pass — pick up recalls already в state.recent_events buffer.
  // Subsequent recalls added live via eventBus wave_event hook.
  try {
    const r = await fetch('/api/state');
    const d = await r.json();
    const recent = d.recent_events || [];
    const recalls = recent.filter(e => e.kind === 'recall' && e.text);
    // recent_events is oldest-first; newest goes to top of recall log.
    recalls.reverse();
    _recallHistory.length = 0;
    for (const e of recalls.slice(0, _RECALL_MAX)) {
      _recallHistory.push({
        ts: e.ts || (Date.now() / 1000),
        text: e.text || '',
        source: e.source || '',
        coherence: e.coherence,
        similarity: e.similarity,
        isFresh: false,
      });
    }
    renderRecallList();
  } catch (e) { /* idle */ }
}

// Minimal SAFE markdown for substrate replies (полировка E). Escapes the raw
// text first, then applies a small subset (code / bold / italic / headers /
// links / bullets) — since the source is already escaped, no raw HTML can be
// injected. White-space:pre-wrap on .bubble-text keeps line breaks.
function renderMarkdown(src) {
  let s = escapeHtml(src || '');
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  s = s.replace(/(^|[^\w])_([^_\n]+)_/g, '$1<em>$2</em>');
  s = s.replace(/^\s{0,3}#{1,4}\s+(.+)$/gm, '<strong>$1</strong>');
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  s = s.replace(/^\s*[-*]\s+(.+)$/gm, '<span class="md-bullet">•</span> $1');
  return s;
}

async function loadChatThread() {
  // Chat-thread bubble layout (Assistant chunk A). Merges /api/chat-history
  // (user + baddle turns) с /api/emissions (non-chat autonomous emissions)
  // в one timeline sorted by ts ascending. Long convergence answers fit
  // naturally в bubbles; emissions interspersed at their actual ts (не в
  // parallel digest).
  const thread = document.getElementById('chat-thread');
  const metaEl = document.getElementById('thread-meta');
  if (!thread) return;
  // Only a live branch-input (user is typing INTO the thread) pauses the
  // refresh. Open prompt/resonance panels survive the rebuild as LIVE
  // elements (detach → re-append below) — re-fetching them per poll made
  // the panel blink («то скрывается, то появляется»).
  if (thread.querySelector('.branch-input')) return;
  try {
    const [histR, emR, edgesR] = await Promise.all([
      fetch('/api/chat-history?limit=50'),
      fetch('/api/emissions?limit=50'),
      fetch('/api/threads/edges'),
    ]);
    const hist = await histR.json();
    const em = await emR.json();
    // Thread structure → per-card child-count + has-parent for the 🧵 chip.
    const edgesData = await edgesR.json().catch(() => ({edges: []}));
    const _childCount = {};
    const _hasParent = {};
    for (const pair of (edgesData.edges || [])) {
      _childCount[pair[0]] = (_childCount[pair[0]] || 0) + 1;
      _hasParent[pair[1]] = true;
    }
    const messages = hist.messages || [];
    // kind=chat emissions are baddle_response/wave_response nodes —
    // already в chat-history as role=baddle. Dedup by dropping them
    // here (chat-history is the canonical surface для chat turns).
    const emissions = (em.emissions || []).filter(e => e.kind !== 'chat');

    // Normalize ts to epoch seconds. /api/chat-history returns ISO string
    // (graph node created_at); /api/emissions returns float epoch. Merge
    // needs one scale.
    const _tsEpoch = (t) => {
      if (typeof t === 'number') return t;
      if (!t) return 0;
      const ms = Date.parse(String(t));
      return isNaN(ms) ? 0 : ms / 1000;
    };

    const items = [];
    for (const m of messages) {
      items.push({
        role: m.role === 'user' ? 'user' : 'baddle',
        text: m.text || '',
        ts: _tsEpoch(m.ts),
        id: (m.id != null ? m.id : null),       // graph node id → branchable
      });
    }
    for (const e of emissions) {
      items.push({
        role: 'emission',
        kind: e.kind,
        text: e.text || '',
        ts: _tsEpoch(e.ts),
        id: (e.ref_id != null ? e.ref_id : null), // graph-node emissions branchable
      });
    }
    items.sort((a, b) => a.ts - b.ts);
    if (window.audioCh) window.audioCh.speakThoughts(items.filter(i => i.role === 'emission'));

    if (!items.length) {
      thread.innerHTML = '<div class="thread-empty">ритм только настраивается. напиши что-то — baddle подхватит твою волну</div>';
      if (metaEl) metaEl.textContent = '';
      return;
    }

    // Preserve scroll position if user scrolled up; stick to bottom otherwise.
    const atBottom = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 60
                     || thread.scrollHeight <= thread.clientHeight;

    const lastSeen = _emissionsLastSeen();
    let newEmissionCount = 0;

    // Detach open card panels BEFORE the innerHTML wipe — the live element
    // (already-fetched content, scroll position) is re-appended after the
    // rebuild. No refetch → no «⌬ промпт…» placeholder blink per poll.
    const _savedPanels = new Map();
    for (const kind of Object.keys(_openCardPanels)) {
      for (const id of _openCardPanels[kind]) {
        const btn = thread.querySelector(`.bubble-${kind}[data-node-id="${id}"]`);
        const bubble = btn && btn.closest('.thread-bubble');
        const panel = bubble && bubble.querySelector(`.card-${kind}`);
        if (panel) _savedPanels.set(`${kind}:${id}`, panel);
      }
    }

    thread.innerHTML = items.map(it => {
      const cls = ['thread-bubble', `role-${it.role}`];
      let metaLabel = '';
      if (it.role === 'user') {
        metaLabel = 'ты';
      } else if (it.role === 'baddle') {
        metaLabel = 'baddle';
      } else {
        const km = EMISSION_KIND_META[it.kind] || {emoji: '·', label: it.kind, hint: ''};
        metaLabel = km.label;   // иконки/эмодзи убраны (Igor п3)
        if (it.ts > lastSeen) { cls.push('is-new'); newEmissionCount++; }
      }
      const age = _formatEmissionAge(it.ts);
      // «объясни иначе» on EVERY substrate card (chat replies + emissions
      // scout/pump/idea/камертон), not just chat replies — re-explains the
      // card via the user's own known nodes (tuning fork). User cards excluded
      // (their words need no re-explaining). Delegated click handler below.
      const analogyBtn = it.role !== 'user'
        ? `<button class="bubble-analogy bubble-action" type="button" title="объясни иначе — через то, что я уже знаю">иначе</button>`
        : '';
      // Card-as-branch-point — reply FROM this card → a branch in the graph.
      // Branchable when the bubble carries a graph node id (baddle turns +
      // graph-node emissions: scout/pump/collapse/idea).
      const branchBtn = (it.id != null && it.role !== 'user')
        ? `<button class="bubble-branch bubble-action" type="button" data-node-id="${it.id}" title="продолжить отсюда — ответ ветвится от этой карточки">продолжить</button>`
        : '';
      // «◊ срезонировало» — the card's resonant neighbourhood as continuation
      // offers (без reply → куда продолжить). Same branchable bubbles.
      const resonanceBtn = (it.id != null && it.role !== 'user')
        ? `<button class="bubble-resonance bubble-action" type="button" data-node-id="${it.id}" title="что срезонировало — куда продолжить">срезонировало</button>`
        : '';
      // «промпт» — что реально ушло в LLM за этой карточкой (полный system-
      // промпт; для think — цепочка итераций). И на ответах, и на эмиссиях
      // (scout/pump — gateway-воронка мапит их ноды тоже; Igor: «не видно
      // кнопки на карточках скаут»). Старые карточки честно 404-ят.
      const promptBtn = (it.id != null && it.role !== 'user')
        ? `<button class="bubble-prompt bubble-action" type="button" data-node-id="${it.id}" title="что ушло в LLM — промпт этой карточки (для think — цепочка)">промпт</button>`
        : '';
      // 🧵 — this card is part of a thread (has continuations or a parent).
      // Click → the thread view (the «отдельный чат» / «↑ к родителю»).
      const _tn = (it.id != null) ? (_childCount[it.id] || 0) : 0;
      const _inThread = (it.id != null) && (_tn > 0 || _hasParent[it.id]);
      const threadBtn = _inThread
        ? `<button class="bubble-thread bubble-action" type="button" data-node-id="${it.id}" title="открыть тред — ветвь графа">тред${_tn > 0 ? ' ' + _tn : ''}</button>`
        : '';
      // 👍/👎 — direct the substrate toward your thinking: like raises the
      // node's Beta belief, dislike sinks it (the node fades from grounding,
      // analogy tuning-forks, and scout reuse — «помечена, перестаёт юзаться»).
      const feedbackBtns = (it.id != null && it.role !== 'user')
        ? `<button class="bubble-like bubble-action" type="button" data-node-id="${it.id}" title="ближе к твоему мышлению — усилить ноду">👍</button><button class="bubble-dislike bubble-action" type="button" data-node-id="${it.id}" title="не туда — приглушить ноду (реже в выводах / аналогиях / скауте)">👎</button>`
        : '';
      // Footer-only action row: any non-empty buttons render as a footer
      // strip below the text. Header keeps meta + age inline.
      const footerBtns = [analogyBtn, branchBtn, resonanceBtn, promptBtn, threadBtn, feedbackBtns].filter(Boolean).join('');
      const footer = footerBtns
        ? `<div class="bubble-footer">${footerBtns}</div>` : '';
      return `<div class="${cls.join(' ')}" data-kind="${it.kind || ''}" data-node-id="${it.id != null ? it.id : ''}">
        <span class="bubble-meta">${escapeHtml(metaLabel)}</span><span class="bubble-age">${age}</span><span class="bubble-text">${it.role === 'user' ? escapeHtml(it.text) : renderMarkdown(it.text)}</span>${footer}
      </div>`;
    }).join('');

    // Re-attach открытые панели («промпт» / «срезонировало»): the LIVE
    // detached element moves back (no fetch, no blink); fresh fetch only
    // if it somehow vanished. Карточка ушла из ленты → забываем id.
    for (const [kind, ids] of Object.entries(_openCardPanels)) {
      for (const id of Array.from(ids)) {
        const btn = thread.querySelector(`.bubble-${kind}[data-node-id="${id}"]`);
        const bubble = btn && btn.closest('.thread-bubble');
        if (!bubble) { ids.delete(id); continue; }
        const saved = _savedPanels.get(`${kind}:${id}`);
        if (saved) bubble.appendChild(saved);
        else if (kind === 'prompt') _showCardPrompt(bubble, id);
        else _showCardResonance(bubble, id);
      }
    }

    _collapseScoutRuns(thread);   // fold consecutive scout runs → newest + «ещё N»

    if (metaEl) {
      metaEl.textContent = `${items.length} в timeline`;
    }
    // Restore visible unread counter (Igor's «раньше был счетчик
    // непрочитанных»). Badge in section header — bright when > 0.
    const badge = document.getElementById('unread-badge');
    if (badge) {
      if (newEmissionCount > 0) {
        badge.textContent = String(newEmissionCount);
        badge.removeAttribute('hidden');
      } else {
        badge.setAttribute('hidden', '');
      }
    }

    if (atBottom) {
      thread.scrollTop = thread.scrollHeight;
    }
  } catch (e) { /* idle */ }
}

const emissionsMarkSeenBtn = document.getElementById('emissions-mark-seen');
if (emissionsMarkSeenBtn) {
  emissionsMarkSeenBtn.addEventListener('click', () => {
    _emissionsMarkSeen(Date.now() / 1000);
    loadChatThread();
  });
}

loadThinkingStream();
loadDrafts();
loadIdeaPool();
loadChatThread();
loadRecallHistory();
loadTools();   // tool chips под input на Assistant tab
loadModes();   // V1-port thinking modes — explicit chips + form (chunk 2)
// Periodically refresh chat-thread (every 30s) — surfaces new turns +
// autonomous emissions without a hard reload. Event-driven refresh hooks
// below catch faster paths.
setInterval(loadChatThread, 30000);
refreshState();
refreshLlmStatus();
refreshSaveStatus();
loadCorticalForAvatar();
startAvatarAnimation();
// Task runner — initial active-task load + 10s safety poll (resyncs server
// elapsed; the 1Hz timer extrapolates between polls).
loadActiveTask();
setInterval(loadActiveTask, 10000);

// Poll save status every 15s — shows «saved Nm ago» drifting up;
// background auto-save thread refreshes it каждые 5 минут.
setInterval(refreshSaveStatus, 15000);

// Poll state every 1s while background tick runs on server.
// Reflects continuous substrate evolution without manual ticks.
// While the SERVER DRIVE runs, the loop owns the GIL — the state trio
// (/api/state + /api/trajectory + /api/sync-error) is the heaviest poller
// in the app, so it drops to 1/5 rate for the ride (chem chips still move,
// just lazily; the drive tab has its own light 2Hz gauges).
setInterval(() => {
  if (document.hidden) return;                          // tab backgrounded — nothing to refresh
  try {
    if (typeof srvState !== 'undefined' && srvState.on) {
      window._stateSkip = ((window._stateSkip || 0) + 1) % 5;
      if (window._stateSkip) return;
    }
  } catch (e) { /* srvState not loaded yet */ }
  refreshState();
}, 1000);

// Presence — when the tab returns to the foreground after being away a while, tell
// the substrate the user walked up (a sign BEFORE they type). After a real absence
// this lets it greet FIRST. The coarse 1-min wall-clock filter just avoids spamming
// on quick tab-flips; the backend gates the actual arming on its own neglect onset.
let _tabHiddenSince = 0;
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    _tabHiddenSince = Date.now();
  } else if (_tabHiddenSince && Date.now() - _tabHiddenSince > 60000) {
    fetch('/api/presence', { method: 'POST' }).catch(() => {});
    _tabHiddenSince = 0;
  }
});

// Presence toggle (settings tab) — manual «кто рядом» control for testing the
// proactive greet without leaving: here = I'm back (return after absence → may greet
// first), away = nobody (neglect grows), other = someone-not-me (registered, no greet).
(function initPresenceToggle() {
  // Inline segment now lives in the brand-hover popup (no separate cur/pop button).
  const seg = document.getElementById('presence-seg');
  if (!seg) return;
  seg.addEventListener('click', (e) => {
    const btn = e.target.closest('.presence-btn');
    if (!btn) return;
    const state = btn.dataset.presence;
    seg.querySelectorAll('.presence-btn').forEach((b) => b.classList.toggle('is-active', b === btn));
    fetch('/api/presence', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ state }),
    }).catch(() => {});
  });
})();

// Thinking stream — primarily event-driven (SSE events trigger immediate
// refresh). Slow safety poll каждые 8s catches edge cases (initial load,
// missed events, reconnect race).
setInterval(() => {
  loadThinkingStream();
}, 8000);

// Refresh thinking stream on substrate events — appears in UI within tick
// of firing вместо ждать poll cycle. THROTTLED: a burst of events (e.g. many
// wave_events per second) must not storm /api/thinking-stream — fetch on the
// first, then coalesce the rest into one trailing refresh per 500ms (max ~2/s).
let _tsThrottle = false;
function _refreshThinkingThrottled() {
  if (_tsThrottle) { _tsThrottle = 'pending'; return; }
  _tsThrottle = true;
  loadThinkingStream();
  setTimeout(() => {
    const wasPending = _tsThrottle === 'pending';
    _tsThrottle = false;
    if (wasPending) _refreshThinkingThrottled();   // one catch-up for events during the cooldown
  }, 500);
}
eventBus.on('wave_event', () => _refreshThinkingThrottled());
eventBus.on('intervention', () => _refreshThinkingThrottled());
eventBus.on('spontaneous', () => _refreshThinkingThrottled());

// Chat-thread refresh on emission-firing events — thread picks up new
// autonomous voice within a tick (без ждать 30s poll). Each handler also
// keeps its own subsystem refresh (loadThinkingStream / loadDrafts) so
// chunk A is purely additive.
eventBus.on('spontaneous', () => loadChatThread());
eventBus.on('biological_antenna', () => loadChatThread());
eventBus.on('think_complete', () => loadChatThread());
eventBus.on('idea_cultivated', () => loadChatThread());
// Listening turn-taking — the substrate replied to HEARD speech from what it
// stirred (no STT). Show the reply in the thread and SPEAK it (voice↔voice).
eventBus.on('listen_reply', (e) => {
  loadChatThread();
  try { if (e && e.text) playSubstrateVoice(e.text); } catch (err) {}
});

// Substrate-strip live status (Assistant chunk B). Three event sources
// drive «о чём думает» — think_iteration (convergence в процессе),
// think_complete (сошёлся), spontaneous (резонанс). Each updates the
// shared _threadActivity timeline; updateThreadStatus reads the most
// recent активity within its window и emits the line.
eventBus.on('think_iteration', (e) => {
  _threadActivity.lastThinkIteration = Date.now();
  _threadActivity.lastIterCount = (e && (e.iteration ?? e.iter ?? 0)) || 0;
});
eventBus.on('think_complete', () => {
  _threadActivity.lastThinkComplete = Date.now();
});
eventBus.on('spontaneous', (em) => {
  _threadActivity.lastSpontaneous = Date.now();
  _threadActivity.lastSpontaneousText = (em && em.text) ? String(em.text) : '';
});
// Wave-recall — cortical resonator's recall event (coherence-driven,
// distinct mechanism от spontaneous z-score path). Surfaces twice:
//   - strip-meta flash «◊ резонанс: «text»» (5s) — moment-of-recognition
//   - recall-panel collapsed log — durable scrollable history of
//     узнаваний since session start
// Both = recognition events, NOT generated thoughts (which live в chat-
// thread). См. `project_wave_discretized_ui_20260515` option 3.
eventBus.on('wave_event', (e) => {
  if (e && e.event_kind === 'recall' && e.text) {
    _threadActivity.lastWaveRecall = Date.now();
    _threadActivity.lastWaveRecallText = String(e.text);
    _pushRecall(e);
  }
});

// Workspace drafts — substrate stages an observation as a user-approvable
// draft. Event-driven (workspace_draft SSE); slow safety poll catches the
// initial-load race + missed events.
eventBus.on('workspace_draft', () => { loadDrafts(); loadChatThread(); });
setInterval(() => { loadDrafts(); }, 20000);

// Poll cortical activation circle every 800ms when its tab is visible. 64 dots × phase ×
// activation — substrate sculpting visible live. PAUSED when the browser tab is hidden
// (nothing to draw) and slowed from 400→800ms — it was the top request consumer (2.5/s).
setInterval(() => {
  if (document.hidden) return;                          // tab backgrounded — don't poll at all
  try {
    if (typeof srvState !== 'undefined' && srvState.on && currentTab !== 'metrics') {
      window._avSkip = ((window._avSkip || 0) + 1) % 5;
      if (window._avSkip) return;
    }
  } catch (e) { /* not loaded yet */ }
  if (typeof currentTab === 'string' && currentTab === 'metrics') {
    loadCorticalCircle();
  } else {
    // Lightweight avatar-only update for other tabs
    loadCorticalForAvatar();
  }
}, 800);

// ── Typing-rate sensor ─────────────────────────────────────────────────
// Keystrokes feed body[2] phase oscillator via POST /api/sensor/keystroke.
// Buffer events client-side, flush ~500ms — backend stays cheap, no per-
// stroke HTTP. Password inputs excluded (chars carry pattern info).
