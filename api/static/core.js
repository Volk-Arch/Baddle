const NAMED_STATE_RU = {
  flow: 'поток', stable: 'ровно', focus: 'фокус', explore: 'поиск',
  overload: 'перегрузка', apathy: 'апатия', burnout: 'выгорание', insight: 'озарение',
};

function escapeHtml(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function _set(id, text) { const el = document.getElementById(id); if (el) el.textContent = text; }

// Один снимок состояния → шапка: часы, состояние, чувствование.
function renderState(s) {
  if (!s) return;
  const clock = s.clock && s.clock.clock_str;
  _set('state-label', `${clock || ''} · tick ${s.tick != null ? s.tick : '—'}`);
  const named = s.named_state || '—';
  const nameEl = document.getElementById('strip-state-name');
  if (nameEl) {
    nameEl.textContent = NAMED_STATE_RU[named] || named;
    nameEl.className = 'strip-state-name chip-named state-' + named;
  }
  const focusEl = document.getElementById('focus-chip');
  if (focusEl) { focusEl.textContent = s.belief_core && s.belief_core.moving ? 'мысль движется' : 'слушаю'; focusEl.removeAttribute('hidden'); }
  const bio = s.bio || {};
  if (typeof bio.breath_hz === 'number') _set('bp-br', `${(bio.breath_hz * 60).toFixed(0)} /мин`);
  if (typeof bio.hr_hz === 'number') _set('bp-hr', `${(bio.hr_hz * 60).toFixed(0)} уд`);
  const aux = s.aux || [];
  if (aux.length >= 3) { _set('bp-val', (+aux[0]).toFixed(2)); _set('bp-bo', (+aux[2]).toFixed(2)); }
  if (s.chem && s.chem.length >= 3) _set('bp-aro', (+s.chem[2]).toFixed(2));
  const mem = s.memory || {};
  _set('bp-mem', `${mem.belief_nodes || 0} узлов · ${mem.phase_memory || 0} снимков · ${mem.things || 0} вещей · ${mem.places || 0} мест`);
  const th = s.thoughts || [];
  const tr = document.getElementById('iv-stream');
  if (tr) tr.textContent = th.length ? th.map(t => (t.itog || []).join(' · ')).join('  →  ') : '';
}

let currentTab = 'assistant';
function selectTab(name) {
  currentTab = name;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === name));
  document.querySelectorAll('.tab-content').forEach(c => c.toggleAttribute('hidden', c.dataset.tab !== name));
}

// «Действия» — субстрат занят одним делом: глаз или радио; панельные поллеры гейтятся видимостью.
let currentAct = (() => { try { return localStorage.getItem('baddleAct') || 'eye'; } catch (e) { return 'eye'; } })();
function selectAct(name) {
  if (name === 'drive' || name === 'vision') name = 'eye';
  currentAct = name;
  try { localStorage.setItem('baddleAct', name); } catch (e) {}
  document.querySelectorAll('#act-bar .act-btn').forEach(b => b.classList.toggle('active', b.dataset.act === name));
  document.querySelectorAll('.act-panel').forEach(p => p.toggleAttribute('hidden', p.dataset.act !== name));
  const eye = document.getElementById('eye-shared');
  if (eye) eye.toggleAttribute('hidden', name === 'radio');
}
document.querySelectorAll('#act-bar .act-btn').forEach(b => b.addEventListener('click', () => selectAct(b.dataset.act)));
selectAct(currentAct);   // старое имя из localStorage (drive/vision) сводится к «eye»; панель красится без клика

async function refreshState() {
  try {
    const [stateR, trajR] = await Promise.all([fetch('/api/state'), fetch('/api/trajectory?limit=100')]);
    renderState(await stateR.json());
    renderTrajectory((await trajR.json()).trajectory || []);
  } catch (e) { console.error(e); }
}

function _smoothSeries(vals, window = 5) {
  if (!Array.isArray(vals) || vals.length <= window) return vals;
  const out = vals.slice();
  for (let i = 0; i < vals.length; i++) {
    const start = Math.max(0, i - Math.floor(window / 2));
    const end = Math.min(vals.length, i + Math.ceil(window / 2) + 1);
    let sum = 0, n = 0;
    for (let j = start; j < end; j++) if (typeof vals[j] === 'number') { sum += vals[j]; n++; }
    out[i] = n > 0 ? sum / n : vals[i];
  }
  return out;
}

// Искра шапки — валентность за последние 40 тактов.
function renderTrajectory(traj) {
  const line = document.getElementById('hdr-spark-line');
  if (!line || !traj.length) return;
  const W = 120, H = 24;
  const recent = _smoothSeries(traj.slice(-40).map(p => Math.max(0, Math.min(1, (p.valence + 1) / 2))));
  line.setAttribute('points', recent.map((v, i) =>
    `${((i / Math.max(1, recent.length - 1)) * W).toFixed(1)},${(H - v * (H - 4) - 2).toFixed(1)}`).join(' '));
}
