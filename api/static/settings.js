function _ensureSelectHasOption(sel, value) {
  if (!sel || !value) return;
  const exists = Array.from(sel.options).some(o => o.value === value);
  if (!exists) {
    const opt = document.createElement('option');
    opt.value = value; opt.textContent = value;
    sel.appendChild(opt);
  }
  sel.value = value;
}

async function loadConfig() {
  try {
    const r = await fetch('/api/config');
    const d = await r.json();
    document.getElementById('cfg-url').value = d.api_url || '';
    _ensureSelectHasOption(document.getElementById('cfg-model-select'), d.model || '');
    _ensureSelectHasOption(document.getElementById('cfg-embed-select'), d.embedding_model || '');
    document.getElementById('cfg-status').textContent = d.api_key_set ? '(key set)' : '(no key)';
    const mtEl = document.getElementById('cfg-max-tokens');
    if (mtEl && d.max_tokens != null) mtEl.value = d.max_tokens;
    const aEl = document.getElementById('cfg-assertiveness');
    if (aEl && d.assertiveness !== undefined && d.assertiveness !== null) {
      aEl.value = d.assertiveness;
      const v = document.getElementById('cfg-assertiveness-val');
      if (v) v.textContent = parseFloat(d.assertiveness).toFixed(2);
    }
    const sEl = document.getElementById('cfg-surface-state');
    if (sEl && d.surface_state_to_llm !== undefined) {
      sEl.checked = !!d.surface_state_to_llm;
    }
    if (d.state_channels) {
      const cm = {felt_cue: 'cfg-chan-felt', form_context: 'cfg-chan-form',
                  substrate_modulation: 'cfg-chan-mod'};
      for (const k in cm) {
        const el = document.getElementById(cm[k]);
        if (el && d.state_channels[k]) el.value = d.state_channels[k];
      }
    }
    const lEl = document.getElementById('cfg-learning-mode');
    if (lEl && d.learning_mode !== undefined) {
      lEl.checked = !!d.learning_mode;
    }
    const ventralEl = document.getElementById('cfg-use-ventral');
    if (ventralEl && d.use_ventral !== undefined) {
      ventralEl.checked = !!d.use_ventral;
    }
    const asEl = document.getElementById('cfg-associativity');
    if (asEl && d.associativity !== undefined) {
      asEl.value = d.associativity;
      const av = document.getElementById('cfg-associativity-val');
      if (av) av.textContent = parseFloat(d.associativity).toFixed(2);
    }
    const pcEl = document.getElementById('cfg-proactive-cadence');
    if (pcEl && d.proactive_cadence !== undefined) {
      pcEl.value = d.proactive_cadence;
      const pv = document.getElementById('cfg-proactive-cadence-val');
      if (pv) pv.textContent = parseFloat(d.proactive_cadence).toFixed(2);
    }
    const vEl = document.getElementById('cfg-voice');
    if (vEl && d.voice) {
      // grey out neural voices that aren't installed (route falls back to formant)
      if (Array.isArray(d.voices_available)) {
        Array.from(vEl.options).forEach(o => {
          o.disabled = (o.value !== 'formant' && !d.voices_available.includes(o.value));
        });
      }
      vEl.value = d.voice;
    }
    return d;
  } catch (e) { console.error(e); return null; }
}

// Identity — «Своё Я»: set the name + self-concept, and optionally WARM it into the wave
// (imprint) so the name becomes a felt-bound part of the self, not just a prompt string.
(() => {
  const nameEl = document.getElementById('cfg-self-name');
  const conceptEl = document.getElementById('cfg-self-concept');
  const saveBtn = document.getElementById('cfg-identity-save');
  const imprintBtn = document.getElementById('cfg-identity-imprint');
  const status = document.getElementById('cfg-identity-status');
  if (!nameEl || !conceptEl) return;
  const _default = status ? status.textContent : '';
  // Populate from /api/config (loadConfig also runs, but fetch directly so the fields
  // fill even if loadConfig's selector set lacks them).
  fetch('/api/config').then(r => r.json()).then(d => {
    if (typeof d.name === 'string') nameEl.value = d.name;
    if (typeof d.self_concept === 'string') conceptEl.value = d.self_concept;
  }).catch(() => {});
  async function save() {
    const body = {name: nameEl.value.trim(), self_concept: conceptEl.value.trim()};
    try {
      await fetch('/api/config', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body),
      });
      if (status) status.textContent = '✓ сохранено (живёт строкой в промпте). «Впечатать» прогреет через волну.';
    } catch (e) { if (status) status.textContent = '⚠ ' + (e && e.message || e); }
  }
  if (saveBtn) saveBtn.addEventListener('click', save);
  if (imprintBtn) imprintBtn.addEventListener('click', async () => {
    await save();
    imprintBtn.disabled = true;
    if (status) status.textContent = '… проживаю «меня зовут…» через волну';
    try {
      const r = await fetch('/api/identity/imprint', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({repetitions: 6}),
      });
      const d = await r.json();
      if (status) status.textContent = d.ok
        ? `✓ впечатано: «${d.name}» прожито в волне (${d.laid} следов) — теперь это felt-часть себя.`
        : ('⚠ ' + (d.error || 'не удалось'));
    } catch (e) {
      if (status) status.textContent = '⚠ ' + (e && e.message || e);
    } finally {
      imprintBtn.disabled = false;
    }
  });
})();

// Starter persona — cold-start posture picker. Populate the dropdown from the
// catalogue, show the focused option's blurb, and seed on «Задать».
(() => {
  const sel = document.getElementById('cfg-persona');
  const btn = document.getElementById('cfg-persona-btn');
  const blurb = document.getElementById('cfg-persona-blurb');
  if (!sel || !btn) return;
  const _blurbs = {};
  const _defaultBlurb = blurb ? blurb.textContent : '';
  fetch('/api/personas').then(r => r.json()).then(d => {
    for (const p of (d.personas || [])) {
      const opt = document.createElement('option');
      opt.value = p.id; opt.textContent = p.label;
      sel.appendChild(opt);
      _blurbs[p.id] = p.blurb;
    }
  }).catch(() => {});
  sel.addEventListener('change', () => {
    if (blurb) blurb.textContent = _blurbs[sel.value] || _defaultBlurb;
  });
  btn.addEventListener('click', async () => {
    if (!sel.value) { if (blurb) blurb.textContent = 'выбери позу (или оставь «чистый лист»).'; return; }
    btn.disabled = true;
    try {
      const r = await fetch('/api/persona', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({id: sel.value}),
      });
      const d = await r.json();
      if (blurb) {
        blurb.textContent = d.ok
          ? (d.was_cold ? '✓ поза задана на холодном субстрате — лен проявится за пару минут тиков.'
                        : '✓ поза подмешана, но субстрат уже тёплый — прожитое перевесит лен.')
          : ('⚠ ' + (d.error || 'не удалось'));
      }
    } catch (e) {
      if (blurb) blurb.textContent = '⚠ ' + (e && e.message || String(e));
    } finally {
      btn.disabled = false;
    }
  });
})();

// Assertiveness slider — POST on change (character knob; voice volume).
const _cfgAssertiveness = document.getElementById('cfg-assertiveness');
if (_cfgAssertiveness) {
  const _aVal = document.getElementById('cfg-assertiveness-val');
  _cfgAssertiveness.addEventListener('input', () => {
    if (_aVal) _aVal.textContent = parseFloat(_cfgAssertiveness.value).toFixed(2);
  });
  _cfgAssertiveness.addEventListener('change', async () => {
    const v = parseFloat(_cfgAssertiveness.value);
    // The POST response carries the server-resolved voice verdict (`voice_speaks`,
    // process/self_goals.voice_level) — the ladder lives in ONE place, JS never
    // mirrors the numeric floor.
    let voiceSpeaks = false;
    try {
      const r = await fetch('/api/config', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({assertiveness: v}),
      });
      const d = await r.json();
      voiceSpeaks = !!d.voice_speaks;
    } catch (e) { console.error(e); }
    // The Authority dial reaching past the app window (notify.js): the moment you
    // dial it to speak/argue, ask for OS-notification permission ONCE — so the
    // substrate's proactive voice can reach you when the tab is hidden. Dialing
    // back down silences it again (notify.js gates every poll on the live verdict).
    if (typeof window.baddleNotifySetVoiceSpeaks === 'function') {
      window.baddleNotifySetVoiceSpeaks(voiceSpeaks);
    }
    if (voiceSpeaks && 'Notification' in window && Notification.permission === 'default') {
      try { await Notification.requestPermission(); } catch (e) {}
    }
  });
}

// Surface-state toggle — controls whether substrate's chem/biology lines
// land в LLM prompt. Off (default) → substrate IS process, не narrator.
const _cfgSurfaceState = document.getElementById('cfg-surface-state');
if (_cfgSurfaceState) {
  _cfgSurfaceState.addEventListener('change', async () => {
    try {
      await fetch('/api/config', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({surface_state_to_llm: !!_cfgSurfaceState.checked}),
      });
    } catch (e) { console.error(e); }
  });
}

// State→LLM per-channel routing (request/chat/off) — substrate.state_channels. «chat»/«off» keep the
// channel out of the LLM call; «chat» also surfaces its would-be value in the reply for observation.
function _postStateChannels() {
  const cm = {felt_cue: 'cfg-chan-felt', form_context: 'cfg-chan-form',
              substrate_modulation: 'cfg-chan-mod'};
  const sc = {};
  for (const k in cm) { const el = document.getElementById(cm[k]); if (el) sc[k] = el.value; }
  return fetch('/api/config', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({state_channels: sc}),
  }).catch(e => console.error(e));
}
['cfg-chan-felt', 'cfg-chan-form', 'cfg-chan-mod'].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener('change', _postStateChannels);
});

// Learning-mode toggle — tonic user intent that bypasses the S1 form gate, so
// unfamiliar input is engaged deeply (rewarded + escalated + encoded) instead of
// warmed up passively. User-driven, so noise can't self-open the gate.
const _cfgLearningMode = document.getElementById('cfg-learning-mode');
if (_cfgLearningMode) {
  _cfgLearningMode.addEventListener('change', async () => {
    try {
      await fetch('/api/config', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({learning_mode: !!_cfgLearningMode.checked}),
      });
    } catch (e) { console.error(e); }
  });
}

// DINOv2 ventral toggle — opt-in FINE category (cat≠yarn) at ~58ms/frame; OFF keeps vision
// purely WAVE (tracking carries identity, coarse class is enough for the live stream).
const _cfgUseVentral = document.getElementById('cfg-use-ventral');
if (_cfgUseVentral) {
  _cfgUseVentral.addEventListener('change', async () => {
    try {
      await fetch('/api/config', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({use_ventral: !!_cfgUseVentral.checked}),
      });
    } catch (e) { console.error(e); }
  });
}

// Associativity slider — latent-inhibition / openness trait → the spontaneous
// salience gate (dreamy ↔ focused). NOT a rate dial: firing rate still emerges
// from chem + rest. POST on change; live label on input.
const _cfgAssoc = document.getElementById('cfg-associativity');
if (_cfgAssoc) {
  const _asVal = document.getElementById('cfg-associativity-val');
  _cfgAssoc.addEventListener('input', () => {
    if (_asVal) _asVal.textContent = parseFloat(_cfgAssoc.value).toFixed(2);
  });
  _cfgAssoc.addEventListener('change', async () => {
    try {
      await fetch('/api/config', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({associativity: parseFloat(_cfgAssoc.value)}),
      });
    } catch (e) { console.error(e); }
  });
}

// Proactive cadence slider — how eagerly the proactive voices fire (scales their
// cooldowns server-side: greet / «мы застряли» / finding / retrospection). POST on
// change; live label on input.
const _cfgCadence = document.getElementById('cfg-proactive-cadence');
if (_cfgCadence) {
  const _cVal = document.getElementById('cfg-proactive-cadence-val');
  _cfgCadence.addEventListener('input', () => {
    if (_cVal) _cVal.textContent = parseFloat(_cfgCadence.value).toFixed(2);
  });
  _cfgCadence.addEventListener('change', async () => {
    try {
      await fetch('/api/config', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({proactive_cadence: parseFloat(_cfgCadence.value)}),
      });
    } catch (e) { console.error(e); }
  });
}

// Voice select — which engine speaks the OUT voice (Piper neural ruslan/irina, or
// the perceptual formant synth). Prosody (pitch/tempo) always comes from substrate
// state regardless of engine. POST on change.
const _cfgVoice = document.getElementById('cfg-voice');
if (_cfgVoice) {
  // Route through audioCh so the hero popup's voice segment stays in sync.
  _cfgVoice.addEventListener('change', () => {
    if (window.audioCh) window.audioCh.set({voice: _cfgVoice.value});
  });
}

async function loadLlmModels() {
  const url = document.getElementById('cfg-url').value.trim();
  const key = document.getElementById('cfg-key').value.trim();
  const status = document.getElementById('cfg-load-llm-status');
  const sel = document.getElementById('cfg-model-select');
  if (!url) { status.textContent = '⚠ URL required'; return; }
  status.textContent = 'loading...';
  try {
    const r = await fetch('/api/llm/models', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({api_url: url, api_key: key}),
    });
    const d = await r.json();
    if (!d.ok) { status.textContent = '⚠ ' + (d.error || 'failed'); return; }
    const prev = sel.value;
    sel.innerHTML = '<option value="">— pick —</option>';
    for (const m of d.models) {
      const opt = document.createElement('option');
      opt.value = m; opt.textContent = m;
      sel.appendChild(opt);
    }
    if (prev && d.models.includes(prev)) sel.value = prev;
    status.textContent = `✓ ${d.models.length} models`;
  } catch (e) {
    status.textContent = '⚠ ' + e.message;
  }
}

async function loadEmbedPresets() {
  const status = document.getElementById('cfg-load-embed-status');
  const sel = document.getElementById('cfg-embed-select');
  status.textContent = 'loading...';
  try {
    const r = await fetch('/api/embedding/models');
    const d = await r.json();
    const prev = sel.value;
    sel.innerHTML = '<option value="">— pick —</option>';
    for (const m of d.models) {
      const opt = document.createElement('option');
      opt.value = m; opt.textContent = m;
      sel.appendChild(opt);
    }
    if (prev && d.models.includes(prev)) sel.value = prev;
    status.textContent = `✓ ${d.models.length} presets`;
  } catch (e) {
    status.textContent = '⚠ ' + e.message;
  }
}

async function refreshLlmStatus() {
  const pill = document.getElementById('llm-status');
  if (!pill) return;
  try {
    const r = await fetch('/api/config');
    const d = await r.json();
    const hasUrl = !!d.api_url;
    const dot = pill.querySelector('.status-dot');
    const txt = pill.querySelector('.status-text');
    pill.classList.remove('status-ok', 'status-warn', 'status-err', 'status-unknown');
    if (hasUrl && d.api_key_set) {
      pill.classList.add('status-ok');
      txt.textContent = 'LLM ready';
    } else if (hasUrl) {
      pill.classList.add('status-warn');
      txt.textContent = 'LLM no key';
    } else {
      pill.classList.add('status-err');
      txt.textContent = 'LLM —';
    }
  } catch (e) {
    pill.classList.add('status-err');
  }
}

// ── Persistence (save/load substrate + graph) ────────────────────────────

function _formatAge(seconds) {
  if (seconds == null) return null;
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return s + 'с';
  if (s < 3600) return Math.round(s / 60) + 'м';
  if (s < 86400) return Math.round(s / 3600) + 'ч';
  return Math.round(s / 86400) + 'д';
}

async function refreshSaveStatus() {
  const btn = document.getElementById('save-soul');
  const status = document.getElementById('save-status');
  if (!btn || !status) return;
  try {
    const r = await fetch('/api/persistence');
    const d = await r.json();
    renderSessions(d);
    btn.classList.remove('is-saving', 'is-saved', 'is-error', 'is-dirty');
    if (d.last_error) {
      btn.classList.add('is-error');
      status.textContent = '⚠';
      btn.title = 'Ошибка: ' + d.last_error;
      return;
    }
    const ageStr = _formatAge(d.last_save_age_seconds);
    if (ageStr) {
      btn.classList.add('is-saved');
      status.textContent = ageStr;
      btn.title = `Сохранено ${ageStr} назад → ${d.path}`;
    } else if (d.exists) {
      status.textContent = '↻';
      btn.title = `Файл существует, не сохранялся в этой сессии → ${d.path}`;
    } else {
      status.textContent = '—';
      btn.title = `Не сохранено → ${d.path}`;
    }
  } catch (e) {
    btn.classList.add('is-error');
    status.textContent = '⚠';
  }
}

async function saveSoul() {
  const btn = document.getElementById('save-soul');
  const status = document.getElementById('save-status');
  if (!btn || !status) return;
  btn.classList.remove('is-saved', 'is-error', 'is-dirty');
  btn.classList.add('is-saving');
  status.textContent = '…';
  try {
    const r = await fetch('/api/save', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: '{}',
    });
    const d = await r.json();
    btn.classList.remove('is-saving');
    if (d.ok) {
      btn.classList.add('is-saved');
      const kb = Math.round((d.bytes || 0) / 1024);
      status.textContent = `✓ ${kb}кб`;
      btn.title = `Сохранено: ${d.path} (${kb} КБ)`;
      // Refresh shortly to switch from "✓" к "Ns ago" relative format
      setTimeout(refreshSaveStatus, 2500);
    } else {
      btn.classList.add('is-error');
      status.textContent = '⚠';
      btn.title = 'Ошибка: ' + (d.error || 'unknown');
    }
  } catch (e) {
    btn.classList.remove('is-saving');
    btn.classList.add('is-error');
    status.textContent = '⚠';
    btn.title = 'Ошибка: ' + e.message;
  }
}

// ── Session switcher (Igor 2026-06-09) — hot-swap saved bundles via the
// existing /api/load + /api/save (no process restart). «Загрузить» switches the
// active session (data_path follows the loaded bundle); «Сохранить как» is a
// named snapshot of the current state. Encoder stays a launch-time choice.
let _sessionDir = '';
function _dirOf(p) { return (p || '').replace(/[^/\\]+$/, ''); }

function renderSessions(d) {
  const wrap = document.getElementById('session-list');
  if (!wrap) return;
  _sessionDir = _dirOf(d && d.path);
  const bundles = (d && d.bundles) || [];
  wrap.innerHTML = '';
  if (!bundles.length) {
    wrap.innerHTML = '<span class="muted" style="font-size:12px">нет сохранённых сессий</span>';
    return;
  }
  bundles.forEach(b => {
    const kb = Math.round((b.bytes || 0) / 1024);
    const row = document.createElement('div');
    row.style.cssText =
      'display:flex;align-items:center;justify-content:space-between;gap:8px;' +
      'padding:6px 8px;border-radius:8px;border:1px solid var(--border);' +
      (b.active ? 'background:var(--bg-elev);border-color:var(--accent)' : '');
    const name = document.createElement('span');
    name.style.cssText = 'font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap';
    name.textContent = b.active ? `${b.name} · активна` : b.name;
    name.title = `${b.path} (${kb} КБ)`;
    const btn = document.createElement('button');
    btn.className = 'util-btn';
    btn.type = 'button';
    btn.style.flexShrink = '0';
    btn.textContent = b.active ? `${kb}кб` : 'Загрузить';
    btn.disabled = !!b.active;
    if (!b.active) btn.addEventListener('click', () => loadSession(b.path, b.name));
    row.appendChild(name);
    row.appendChild(btn);
    wrap.appendChild(row);
  });
}

async function loadSession(path, name) {
  if (!confirm(`Загрузить сессию «${name}»?\nНесохранённое текущее состояние будет заменено.`)) return;
  try {
    const r = await fetch('/api/load', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    });
    const d = await r.json();
    if (d && d.ok) { refreshSaveStatus(); }
    else alert('Не удалось загрузить: ' + ((d && d.error) || 'unknown'));
  } catch (e) { alert('Ошибка загрузки: ' + e.message); }
}

async function saveAsSession() {
  const inp = document.getElementById('session-name');
  let name = ((inp && inp.value) || '').trim().replace(/\.json$/i, '');
  name = name.replace(/[^\wА-Яа-яЁё \-]+/g, '').replace(/\s+/g, '_');
  if (!name) { alert('Введи имя сессии'); return; }
  try {
    const r = await fetch('/api/save', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: _sessionDir + name + '.json' }),
    });
    const d = await r.json();
    if (d && d.ok) { if (inp) inp.value = ''; refreshSaveStatus(); }
    else alert('Не удалось сохранить: ' + ((d && d.error) || 'unknown'));
  } catch (e) { alert('Ошибка: ' + e.message); }
}

(function initSessionSaveAs() {
  const b = document.getElementById('session-saveas-btn');
  if (b) b.addEventListener('click', saveAsSession);
  const inp = document.getElementById('session-name');
  if (inp) inp.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); saveAsSession(); }
  });
})();

async function saveConfig() {
  const data = {
    api_url: document.getElementById('cfg-url').value.trim(),
  };
  // Don't send an empty model / embedder — that would WIPE the current one
  // server-side. Send only what's actually selected (Igor: save «не работал»).
  const _model = document.getElementById('cfg-model-select').value;
  if (_model) data.model = _model;
  const _emb = document.getElementById('cfg-embed-select').value;
  if (_emb) data.embedding_model = _emb;
  const mt = parseInt(document.getElementById('cfg-max-tokens').value, 10);
  if (!isNaN(mt)) data.max_tokens = mt;
  const key = document.getElementById('cfg-key').value.trim();
  if (key) data.api_key = key;
  try {
    const r = await fetch('/api/config', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(data),
    });
    const d = await r.json();
    document.getElementById('cfg-status').textContent = d.api_key_set ? '✓ saved (key set)' : '✓ saved';
    document.getElementById('cfg-key').value = '';
  } catch (e) {
    document.getElementById('cfg-status').textContent = '⚠ ' + e.message;
  }
}

document.getElementById('chat-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const input = document.getElementById('chat-input');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  // Tool-search (toggle in the режимы dropdown). ON → auto-detect a thinking mode
  // and confirm via the banner before firing (Запустить → /api/think · Изменить →
  // prefilled form · Просто чат → plain). OFF → modes only launched manually from
  // the dropdown. Either way /api/chat carries prefer_chat, so the SERVER never
  // surprise-runs a cycle («на привет целое исследование») — detection is the
  // frontend's job, gated by the toggle.
  if (_toolSearchOn) {
    const detected = await maybeShowModeDetectBanner(text);
    if (detected) return;
  }
  sendChat(text, { preferChat: true });
});

// Tool-search toggle (in the режимы dropdown) — reflect + persist the choice.
(function initToolSearchToggle() {
  const t = document.getElementById('toolsearch-toggle');
  if (!t) return;
  t.checked = _toolSearchOn;
  t.addEventListener('change', () => {
    _toolSearchOn = t.checked;
    try { localStorage.setItem('toolSearch', _toolSearchOn ? '1' : '0'); } catch (e) {}
  });
})();

// Manual controls removed (auto-tick runs continuously; sensor input via
// real BLE/sensor pipeline; scout/pump/collapse autonomous через DMN +
// circadian triggers). Existing endpoints stay для tests / dev.

// Settings — теперь вкладка (Igor pt #1), не модалка. loadConfig() запускается
// при открытии вкладки (см. selectTab). 👁 engineer-toggle убран: инструментарий
// (sparkline/LLM/counts/audio/mic/wave) всегда виден в Settings tab.

// ── Wave cluster viz ───────────────────────────────────────────────────
// User probe text → /api/resonant → radial cluster: probe at center,
// items orbital by (1 - similarity). Angle от content hash for stable
// per-item position. Edges encode similarity strength. Color от source.

