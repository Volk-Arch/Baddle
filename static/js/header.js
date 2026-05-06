// ── Header controls: mode chip + aperture inline ────────────────────
//
// Header-level UI controls которые живут рядом с input:
// - **Mode chip** (👁 mode-chip-btn) → меню 14 mode preset'ов с auto fallback
// - **Aperture inline slider** (рядом с mode chip) → depth/format multiplier
//   для /deep (brief / essay / article / panorama)
//
// Note: assistUpdateHeader (HRV chart + dashboard sync) пока в assistant.js —
// tightly coupled с _assistHRV state vars. Переедет когда state можно будет
// отделить чисто.
//
// Зависит от global'ов: _esc (assistant.js).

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
