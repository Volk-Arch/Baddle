// ── HRV control ────────────────────────────────────────────────────────
// Кнопки старта/стопа симулятора + Polar adapter, polling /hrv/metrics,
// эфемерный toast-индикатор. Source of truth = /hrv/status (не локальный
// `_assistHRV` — он синхронизируется с задержкой через polling).
//
// Зависит от global'ов: _assistHRV / _assistHRVHistory (state vars в
// assistant.js), assistUpdateHeader (header re-render).
//
// Note: HRV chart rendering сейчас живёт внутри assistUpdateHeader в
// assistant.js (вокруг линий 2150-2200) — tightly coupled с header.
// Когда extract'нем header.js — chart переедет туда.

function _hrvToast(text, level) {
  // Эфемерный тост в углу (НЕ в чат-историю) — статус старта/остановки
  // HRV не должен жить в chat history, это просто временный индикатор.
  let host = document.getElementById('hrv-toast');
  if (!host) {
    host = document.createElement('div');
    host.id = 'hrv-toast';
    host.style.cssText = 'position:fixed;bottom:16px;left:50%;transform:translateX(-50%);'
      + 'background:#1f1f23;color:#e4e4e7;padding:8px 14px;border-radius:8px;'
      + 'border:1px solid #3f3f46;font-size:12px;z-index:9999;opacity:0;'
      + 'transition:opacity .25s;pointer-events:none';
    document.body.appendChild(host);
  }
  host.textContent = text;
  host.style.borderColor = level === 'ok' ? '#166534' : level === 'err' ? '#7f1d1d' : '#3f3f46';
  host.style.opacity = '1';
  clearTimeout(host._t);
  host._t = setTimeout(() => { host.style.opacity = '0'; }, 2200);
}

async function assistHRVToggle(mode) {
  // Toggle — источник истины /hrv/status (не локальный `_assistHRV` который
  // синхронизируется с задержкой через polling). Второй клик сразу после
  // первого иначе стартовал бы симулятор повторно вместо стопа.
  mode = mode || 'simulator';
  let running = false;
  try {
    const st = await (await fetch('/hrv/status')).json();
    running = !!st.running;
  } catch(e) { /* silent — assume stopped */ }

  const btn = document.getElementById('assist-hrv-mini-btn');
  if (running) {
    try {
      await fetch('/hrv/stop', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    } catch(e) {}
    _assistHRV = null;
    _assistHRVHistory = [];
    // Мгновенно переключаем текст кнопки — не ждём следующего poll'а
    if (btn) { btn.textContent = '▶'; btn.classList.remove('running'); }
    assistUpdateHeader();
    _hrvToast('HRV off', 'info');
    return;
  }
  try {
    const r = await fetch('/hrv/start', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ mode: mode })
    });
    const d = await r.json();
    if (d.ok) {
      _hrvToast('HRV on (' + mode + ')', 'ok');
      if (btn) { btn.textContent = '⏹'; btn.classList.add('running'); }
      setTimeout(assistHRVPoll, 500);
    } else {
      _hrvToast('HRV start failed', 'err');
    }
  } catch(e) {
    _hrvToast('HRV start error', 'err');
  }
}

// Обратная совместимость: старый код (HRV simulator panel «Restart») зовёт assistHRVStart
async function assistHRVStart(mode) {
  mode = mode || 'simulator';
  try {
    const r = await fetch('/hrv/start', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ mode: mode }),
    });
    const d = await r.json();
    if (d.ok) {
      _hrvToast('HRV on (' + mode + ')', 'ok');
      setTimeout(assistHRVPoll, 3000);
    }
  } catch(e) {}
}

async function assistHRVPoll() {
  try {
    const r = await fetch('/hrv/metrics');
    const d = await r.json();
    if (d.baddle_state) {
      _assistHRV = d.baddle_state;
      assistUpdateHeader();
    }
  } catch(e) {}
  // Re-poll if HRV is running
  const sr = await fetch('/hrv/status').then(r => r.json()).catch(() => ({}));
  if (sr && sr.running) {
    setTimeout(assistHRVPoll, 5000);
  }
}

async function assistHRVSimSliders() {
  const hrEl = document.getElementById('sim-hr');
  const cohEl = document.getElementById('sim-coherence');
  const actEl = document.getElementById('sim-activity');
  if (!hrEl || !cohEl) return;
  const body = {
    hr: parseFloat(hrEl.value),
    coherence: parseFloat(cohEl.value),
  };
  if (actEl) body.activity = parseFloat(actEl.value);
  try {
    await fetch('/hrv/simulate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body),
    });
  } catch(e) {}
}
