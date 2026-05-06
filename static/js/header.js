// ── Header controls + assistUpdateHeader ─────────────────────────────
//
// Header-level UI: mode chip + aperture inline + HRV chart + capacity
// indicators rerender. assistUpdateHeader вызывается из polling loop
// (alerts.js / neurochem-panel.js) после каждого state pull.
//
// Зависит от global'ов: _esc / updateCapacityIndicators (neurochem-panel).

let _assistHRV = null;

// ── Manual mode selector (как в graph tab, но inline над input) ─────
let _forcedMode = 'auto';
let _modesCache = null;

async function _loadModes() {
  if (_modesCache) return _modesCache;
  try {
    const r = await fetch('/modes');
    _modesCache = await r.json();
  } catch (e) { _modesCache = []; }
  return _modesCache;
}

function _setForcedMode(mode, silent) {
  _forcedMode = mode || 'auto';
  const btn = document.getElementById('mode-chip-btn');
  const name = document.getElementById('mode-chip-name');
  if (!btn || !name) return;
  if (_forcedMode === 'auto') {
    name.textContent = 'auto';
    btn.classList.remove('forced');
  } else {
    // Найти human-readable имя
    const m = (_modesCache || []).find(x => x.id === _forcedMode);
    name.textContent = m ? (m.name || m.id) : _forcedMode;
    btn.classList.add('forced');
  }
  closeModeMenu();
}

async function toggleModeMenu(ev) {
  if (ev) ev.stopPropagation();
  const menu = document.getElementById('mode-chip-menu');
  if (!menu) return;
  if (menu.style.display !== 'none') { closeModeMenu(); return; }
  const modes = await _loadModes();
  // Рендерим
  const items = [
    {id: 'auto', name: 'Авто (LLM classify)', intro: 'Система сама выбирает режим по содержанию'}
  ].concat(modes);
  menu.innerHTML = items.map(m => `
    <button class="mode-menu-item ${m.id === _forcedMode ? 'current' : ''}" data-mode-id="${_esc(m.id)}">
      <span class="mode-name">${_esc(m.name || m.id)}</span>
      <span class="mode-desc">${_esc(m.intro || '')}</span>
    </button>
  `).join('');
  menu.querySelectorAll('.mode-menu-item').forEach(b => {
    b.addEventListener('click', () => _setForcedMode(b.dataset.modeId));
  });
  menu.style.display = 'flex';
  setTimeout(() => {
    document.addEventListener('click', _modeMenuOutsideClick, true);
    document.addEventListener('keydown', _modeMenuEsc, true);
  }, 10);
}
function closeModeMenu() {
  const menu = document.getElementById('mode-chip-menu');
  if (menu) menu.style.display = 'none';
  document.removeEventListener('click', _modeMenuOutsideClick, true);
  document.removeEventListener('keydown', _modeMenuEsc, true);
}
function _modeMenuOutsideClick(ev) {
  const menu = document.getElementById('mode-chip-menu');
  const btn = document.getElementById('mode-chip-btn');
  if (!menu) return;
  if (menu.contains(ev.target) || btn?.contains(ev.target)) return;
  closeModeMenu();
}
function _modeMenuEsc(ev) { if (ev.key === 'Escape') closeModeMenu(); }

function _initModes() {
  // Preload modes для mode-chip-menu (всё равно один /modes на init'е)
  _loadModes();
  _setForcedMode('auto', /*silent=*/true);
}

// ── Inline aperture slider (рядом с Mode chip) ───────────────────────
//
// Раньше aperture был спрятан в /settings modal. Теперь visible в чате
// рядом с mode chip — оба про «как глубоко/широко рассуждать»:
//   mode      — preset precision/policy (14 пресетов).
//   aperture  — depth multiplier + format (brief/essay/article) для /deep.
//
// Init подтягивает текущее value через GET /settings; save — через POST
// (тот же endpoint что settings modal, не дублирует state).

function _apertureLabel(v) {
  if (v < 0.25) return '🎯 Фокус (brief)';
  if (v < 0.7)  return '📘 Эссе';
  if (v < 0.9)  return '📖 Статья';
  return '🌐 Панорама';
}

function apertureInlineSlide(v) {
  const lbl = document.getElementById('aperture-inline-label');
  if (lbl) lbl.textContent = _apertureLabel(parseFloat(v));
}

async function apertureInlineSave(v) {
  const value = Math.max(0, Math.min(1, parseFloat(v)));
  try {
    await fetch('/settings', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({deep_aperture: value}),
    });
  } catch (e) {
    console.warn('aperture save failed', e);
  }
}

async function _apertureInlineInit() {
  try {
    const s = await fetch('/settings').then(r => r.json());
    const slider = document.getElementById('aperture-inline-slider');
    const lbl = document.getElementById('aperture-inline-label');
    const v = (typeof s.deep_aperture === 'number') ? s.deep_aperture : 0.5;
    if (slider) slider.value = v;
    if (lbl) lbl.textContent = _apertureLabel(v);
  } catch (e) {
    console.debug('aperture init skipped', e);
  }
}


// ── Header: energy + HRV display ───────────────────────────────────────

// ── Rolling HRV history for the header chart ─────────────────────────
var _assistHRVHistory = [];
const HRV_HISTORY_LEN = 10;

function assistUpdateHeader() {
  const hrvEl = document.getElementById('assist-hrv-status') || document.getElementById('assist-hrv-value');

  // Phase C: capacity 3-zone indicators (заменили dual-pool energy bars)
  updateCapacityIndicators();

  // HRV status text
  if (hrvEl) {
    if (_assistHRV && _assistHRV.coherence !== null && _assistHRV.coherence !== undefined) {
      const coh = _assistHRV.coherence;
      const rmssd = _assistHRV.rmssd !== undefined && _assistHRV.rmssd !== null ? Math.round(_assistHRV.rmssd) + 'ms' : '';
      hrvEl.textContent = 'coherence ' + coh.toFixed(2) + (rmssd ? ' · RMSSD ' + rmssd : '');
      hrvEl.classList.add('on');

      // Push to rolling history
      _assistHRVHistory.push(coh);
      if (_assistHRVHistory.length > HRV_HISTORY_LEN) _assistHRVHistory.shift();
    } else {
      hrvEl.textContent = 'HRV off';
      hrvEl.classList.remove('on');
    }
  }

  // HRV bar chart
  const chart = document.getElementById('assist-hrv-chart');
  if (chart) {
    if (_assistHRVHistory.length > 0) {
      chart.classList.add('active');
      // Rebuild bars
      chart.innerHTML = '';
      // Pad with zeros if less than HRV_HISTORY_LEN
      const padded = Array(HRV_HISTORY_LEN - _assistHRVHistory.length).fill(0).concat(_assistHRVHistory);
      padded.forEach((v, i) => {
        const bar = document.createElement('div');
        bar.className = 'hrv-bar';
        const h = Math.max(4, Math.min(28, v * 28));
        bar.style.height = h + 'px';
        // Latest is highlighted
        if (i === padded.length - 1) bar.style.background = '#6366f1';
        else bar.style.background = v > 0.6 ? '#10b981' : v > 0.3 ? '#f59e0b' : '#ef4444';
        chart.appendChild(bar);
      });
    } else {
      chart.classList.remove('active');
      chart.innerHTML = '';
    }
  }

  // HRV mini-кнопка (в brand-строке рядом с «HRV off»): ▶ / ⏹, class .running.
  // Старый .assist-hrv-btn удалён — освободил место справа под конус.
  const hrvBtn = document.getElementById('assist-hrv-mini-btn');
  if (hrvBtn) {
    const running = !!(_assistHRV && _assistHRV.coherence !== null && _assistHRV.coherence !== undefined);
    if (running) {
      hrvBtn.textContent = '⏹';
      hrvBtn.title = 'Остановить HRV симулятор';
      hrvBtn.classList.add('running');
    } else {
      hrvBtn.textContent = '▶';
      hrvBtn.title = 'Старт HRV симулятора';
      hrvBtn.classList.remove('running');
    }
  }
}
