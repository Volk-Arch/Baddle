function _ensureSelectHasOption(sel, value) {
  if (!sel || !value) return;
  if (!Array.from(sel.options).some(o => o.value === value)) {
    const opt = document.createElement('option');
    opt.value = value; opt.textContent = value;
    sel.appendChild(opt);
  }
  sel.value = value;
}

async function loadConfig() {
  try {
    const d = await (await fetch('/api/config')).json();
    document.getElementById('cfg-url').value = d.api_url || '';
    _ensureSelectHasOption(document.getElementById('cfg-model-select'), d.model || '');
    document.getElementById('cfg-status').textContent = d.api_key_set ? '(key set)' : '(no key)';
    const mtEl = document.getElementById('cfg-max-tokens');
    if (mtEl && d.max_tokens != null) mtEl.value = d.max_tokens;
    const nameEl = document.getElementById('cfg-self-name');
    if (nameEl && typeof d.name === 'string') nameEl.value = d.name;
    syncMindControls(d);
    return d;
  } catch (e) { console.error(e); return null; }
}

function syncMindControls(d) {
  if (!d) return;
  const cb = document.getElementById('toggle-text-labels');
  const hint = document.getElementById('labels-mode-hint');
  const pill = document.getElementById('mind-status');
  const useLabels = d.use_text_labels !== false;
  const mode = d.speech_mode || 'llm';
  if (cb) cb.checked = useLabels;
  if (hint) hint.textContent = useLabels ? `вкл (${d.labels_count || 0} ярл.)` : `ВЫКЛ — чистый 10D (${d.cortex_phonemes || 0} фонем)`;
  document.querySelectorAll('.mind-mode-btn').forEach((b) => {
    b.classList.toggle('is-active', b.dataset.mode === mode);
  });
  if (pill) {
    const modeTxt = { llm: 'LLM', phonemes: 'фонемы MC_ph', wave: 'волна H(t)' }[mode] || mode;
    pill.querySelector('.status-text').textContent = `10D · ${useLabels ? 'метки' : 'без текста'} · ${modeTxt}`;
    pill.classList.toggle('status-ok', !useLabels || mode !== 'llm');
  }
}

async function updateMindSettings(patch) {
  try {
    const d = await (await fetch('/api/config', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    })).json();
    syncMindControls(d);
  } catch (e) { console.error(e); }
}

(() => {
  const cb = document.getElementById('toggle-text-labels');
  if (cb) cb.addEventListener('change', () => updateMindSettings({ use_text_labels: cb.checked }));
  document.querySelectorAll('.mind-mode-btn').forEach((b) => {
    b.addEventListener('click', () => updateMindSettings({ speech_mode: b.dataset.mode }));
  });
  const bp = document.getElementById('btn-play-phonemes');
  if (bp) bp.addEventListener('click', () => playCortexAudio('/api/voice/phoneme_thought', { force: true }));
  const bw = document.getElementById('btn-play-wave');
  if (bw) bw.addEventListener('click', () => playCortexAudio('/api/voice/wave_audio', { force: true }));
  const rStart = document.getElementById('radio-start-btn');
  const rStop = document.getElementById('radio-stop-btn');
  const rStatus = document.getElementById('radio-status');
  if (rStart) rStart.addEventListener('click', async () => {
    const src = (document.getElementById('radio-source') || {}).value || '';
    if (!src.trim()) { if (rStatus) rStatus.textContent = '⚠ укажи URL или путь к файлу'; return; }
    if (rStatus) rStatus.textContent = 'подключаю…';
    try {
      const d = await (await fetch('/api/radio/start', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({source: src.trim(), continuous: document.getElementById("radio-continuous").checked}) })).json();
      if (rStatus) rStatus.textContent = d.ok ? '📻 радио играет прямо в ухо 10D' : ('⚠ ' + (d.error || 'ошибка'));
    } catch (e) { if (rStatus) rStatus.textContent = '⚠ ' + e.message; }
  });
  if (rStop) rStop.addEventListener('click', async () => {
    try {
      const d = await (await fetch('/api/radio/stop', { method: 'POST' })).json();
      if (rStatus) rStatus.textContent = `■ остановлено (${d.continuous ? "зёрен" : "событий"}: ${d.events_heard || 0})`;
    } catch (e) { if (rStatus) rStatus.textContent = '⚠ ' + e.message; }
  });
})();

// Своё «Я»: имя — то, на что откликается (якорь личности в промпте). ⊗ 09-16: поле «чем ты себя ощущаешь»
// снято — строка хранилась и никуда не входила (поведение идёт из оптики и поля, не из текста).
(() => {
  const nameEl = document.getElementById('cfg-self-name');
  const saveBtn = document.getElementById('cfg-identity-save');
  const status = document.getElementById('cfg-identity-status');
  if (!nameEl || !saveBtn) return;
  saveBtn.addEventListener('click', async () => {
    try {
      await fetch('/api/config', { method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({name: nameEl.value.trim()}) });
      if (status) status.textContent = '✓ сохранено';
    } catch (e) { if (status) status.textContent = '⚠ ' + (e && e.message || e); }
  });
})();

async function loadLlmModels() {
  const url = document.getElementById('cfg-url').value.trim();
  const key = document.getElementById('cfg-key').value.trim();
  const status = document.getElementById('cfg-load-llm-status');
  const sel = document.getElementById('cfg-model-select');
  if (!url) { status.textContent = '⚠ URL required'; return; }
  status.textContent = 'loading...';
  try {
    const d = await (await fetch('/api/llm/models', { method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({api_url: url, api_key: key}) })).json();
    if (!d.ok) { status.textContent = '⚠ ' + (d.error || 'failed'); return; }
    const prev = sel.value;
    sel.innerHTML = '<option value="">— pick —</option>';
    for (const m of d.models) { const opt = document.createElement('option'); opt.value = m; opt.textContent = m; sel.appendChild(opt); }
    if (prev && d.models.includes(prev)) sel.value = prev;
    status.textContent = '✓ loaded';
  } catch (e) { status.textContent = '⚠ ' + e.message; }
}

async function refreshLlmStatus() {
  const pill = document.getElementById('llm-status');
  if (!pill) return;
  try {
    const d = await (await fetch('/api/config')).json();
    syncMindControls(d);
    const txt = pill.querySelector('.status-text');
    pill.classList.remove('status-ok', 'status-warn', 'status-err', 'status-unknown');
    const local = /localhost|127\.0\.0\.1/.test(d.api_url || '');
    if (d.api_url && (d.api_key_set || local)) { pill.classList.add('status-ok'); if (txt) txt.textContent = 'LLM ready'; }
    else if (d.api_url) { pill.classList.add('status-warn'); if (txt) txt.textContent = 'LLM no key'; }
    else { pill.classList.add('status-err'); if (txt) txt.textContent = 'LLM —'; }
  } catch (e) { pill.classList.add('status-err'); }
}

async function refreshSaveStatus() {
  const btn = document.getElementById('save-soul');
  const status = document.getElementById('save-status');
  if (!btn || !status) return;
  try {
    const d = await (await fetch('/api/persistence')).json();
    renderSessions(d);
    btn.classList.remove('is-error');
    if (d.last_error) { btn.classList.add('is-error'); status.textContent = '⚠'; btn.title = 'Ошибка: ' + d.last_error; return; }
    if (d.last_save_age_seconds != null) { status.textContent = '✓'; btn.title = `Сохранено в этой сессии → ${d.path}`; }
    else if (d.exists) { status.textContent = '↻'; btn.title = `Файл существует, не сохранялся в этой сессии → ${d.path}`; }
    else { status.textContent = '—'; btn.title = `Не сохранено → ${d.path}`; }
  } catch (e) { btn.classList.add('is-error'); status.textContent = '⚠'; }
}

async function saveSoul() {
  const btn = document.getElementById('save-soul');
  const status = document.getElementById('save-status');
  if (!btn || !status) return;
  btn.classList.remove('is-error');
  status.textContent = '…';
  try {
    const d = await (await fetch('/api/save', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}' })).json();
    if (d.ok) {
      status.textContent = '✓';
      btn.title = `Сохранено: ${d.path}`;
      setTimeout(refreshSaveStatus, 2500);
    } else { btn.classList.add('is-error'); status.textContent = '⚠'; btn.title = 'Ошибка: ' + (d.error || 'unknown'); }
  } catch (e) { btn.classList.add('is-error'); status.textContent = '⚠'; btn.title = 'Ошибка: ' + e.message; }
}

// Сессии — переключение сохранённых бандлов на лету.
let _sessionDir = '';
function _dirOf(p) { return (p || '').replace(/[^/\\]+$/, ''); }

function renderSessions(d) {
  const wrap = document.getElementById('session-list');
  if (!wrap) return;
  _sessionDir = _dirOf(d && d.path);
  const bundles = (d && d.bundles) || [];
  wrap.innerHTML = '';
  if (!bundles.length) { wrap.innerHTML = '<span class="muted" style="font-size:12px">нет сохранённых сессий</span>'; return; }
  bundles.forEach(b => {
    const row = document.createElement('div');
    row.style.cssText = 'display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 8px;border-radius:8px;border:1px solid var(--border);' +
      (b.active ? 'background:var(--bg-elev);border-color:var(--accent)' : '');
    const name = document.createElement('span');
    name.style.cssText = 'font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap';
    name.textContent = b.name;
    name.title = b.path;
    const btn = document.createElement('button');
    btn.className = 'util-btn'; btn.type = 'button'; btn.style.flexShrink = '0';
    btn.textContent = b.active ? 'активна' : 'Загрузить';
    btn.disabled = !!b.active;
    if (!b.active) btn.addEventListener('click', () => loadSession(b.path, b.name));
    row.appendChild(name); row.appendChild(btn); wrap.appendChild(row);
  });
}

async function loadSession(path, name) {
  if (!confirm(`Загрузить сессию «${name}»?\nНесохранённое текущее состояние будет заменено.`)) return;
  try {
    const d = await (await fetch('/api/load', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ path }) })).json();
    if (d && d.ok) refreshSaveStatus(); else alert('Не удалось загрузить: ' + ((d && d.error) || 'unknown'));
  } catch (e) { alert('Ошибка загрузки: ' + e.message); }
}

async function saveAsSession() {
  const inp = document.getElementById('session-name');
  let name = ((inp && inp.value) || '').trim().replace(/\.(json|baddle|npz)$/i, '');
  name = name.replace(/[^\wА-Яа-яЁё \-]+/g, '').replace(/\s+/g, '_');
  if (!name) { alert('Введи имя сессии'); return; }
  try {
    const d = await (await fetch('/api/save', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ path: _sessionDir + name + '.baddle' }) })).json();
    if (d && d.ok) { if (inp) inp.value = ''; refreshSaveStatus(); } else alert('Не удалось сохранить: ' + ((d && d.error) || 'unknown'));
  } catch (e) { alert('Ошибка: ' + e.message); }
}

(function initSessionSaveAs() {
  const b = document.getElementById('session-saveas-btn');
  if (b) b.addEventListener('click', saveAsSession);
  const inp = document.getElementById('session-name');
  if (inp) inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); saveAsSession(); } });
})();

async function saveConfig() {
  const data = { api_url: document.getElementById('cfg-url').value.trim() };
  const _model = document.getElementById('cfg-model-select').value;
  if (_model) data.model = _model;
  const mt = parseInt(document.getElementById('cfg-max-tokens').value, 10);
  if (!isNaN(mt)) data.max_tokens = mt;
  const key = document.getElementById('cfg-key').value.trim();
  if (key) data.api_key = key;
  try {
    const d = await (await fetch('/api/config', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data) })).json();
    document.getElementById('cfg-status').textContent = d.api_key_set ? '✓ saved (key set)' : '✓ saved';
    document.getElementById('cfg-key').value = '';
  } catch (e) { document.getElementById('cfg-status').textContent = '⚠ ' + e.message; }
}

const _cfgSaveBtn = document.getElementById('cfg-save');
if (_cfgSaveBtn) _cfgSaveBtn.addEventListener('click', async () => { await saveConfig(); await refreshLlmStatus(); });

document.getElementById('chat-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const input = document.getElementById('chat-input');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  sendChat(text);
});
