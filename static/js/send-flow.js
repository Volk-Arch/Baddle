// ── Send message + Q&A + decompose ──────────────────────────────────────
//
// Главный flow юзер → backend → render:
// - assistSend(continueSession) — POST /assist + render response (text +
//   cards + tool chip + steps live progress)
// - Last session indices через localStorage (manual «↳ Продолжить»)
// - assistAsk / _assistSubmitAnswer — clarifying-question loop (третий цикл,
//   диалогический)
// - assistDecomposeUI / _assistInlineDecompose / _assistConfirmDecompose —
//   builder mode: цель → подзадачи в графе
//
// Зависит от global'ов: _esc / assistAddMsg / _chatStorePush /
// assistRenderCard / _renderToolChoiceChip / _assistShowResponse / etc.

// ── Send message ──────────────────────────────────────────────────────

// Last session indices — для manual «↳ Продолжить» button.
// Сохраняется в localStorage чтобы пережить reload. Обнуляется
// когда юзер шлёт без continue (новая тема).
const _LAST_SESSION_KEY = 'baddle.lastSessionIndices';
function _getLastSession() {
  try {
    const raw = localStorage.getItem(_LAST_SESSION_KEY);
    if (!raw) return null;
    const v = JSON.parse(raw);
    return Array.isArray(v) && v.length ? v : null;
  } catch(e) { return null; }
}
function _setLastSession(indices) {
  try {
    if (indices && indices.length) {
      localStorage.setItem(_LAST_SESSION_KEY, JSON.stringify(indices));
    } else {
      localStorage.removeItem(_LAST_SESSION_KEY);
    }
    _updateContinueBtn();
  } catch(e) {}
}
function _updateContinueBtn() {
  const btn = document.getElementById('assist-continue-btn');
  if (!btn) return;
  btn.style.display = _getLastSession() ? '' : 'none';
}

async function assistSend(continueSession) {
  const input = document.getElementById('assist-input');
  if (!input) return;
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  if (input.tagName === 'TEXTAREA') input.style.height = 'auto';

  assistAddMsg('user', text);

  // If a clarifying question is pending, this message is the answer → route it
  if (_pendingAssistQuestion) {
    await _assistSubmitAnswer(text);
    return;
  }

  const sendBtn = document.getElementById('assist-send-btn');
  if (sendBtn) { sendBtn.disabled = true; sendBtn.textContent = '...'; }

  // Show pending indicator
  const container = document.getElementById('assist-messages');
  const pending = document.createElement('div');
  pending.className = 'assist-pending';
  pending.style.cssText = 'align-self:flex-start;max-width:85%;padding:10px 14px;border-radius:12px;background:#18181b;color:#71717a;font-size:13px;margin-bottom:12px;font-style:italic;';
  pending.innerHTML = '<span class="assist-dots">думаю</span>';
  container.appendChild(pending);
  container.scrollTop = container.scrollHeight;

  // Animate dots
  let dots = 0;
  const dotInterval = setInterval(() => {
    dots = (dots + 1) % 4;
    const el = pending.querySelector('.assist-dots');
    if (el) el.textContent = 'думаю' + '.'.repeat(dots);
  }, 400);

  try {
    const lang = (document.getElementById('lang-select') || {}).value || 'ru';
    const body = { message: text, lang: lang };
    // Forced mode — если юзер явно выбрал режим, отправляем его вместо LLM-classify
    if (_forcedMode && _forcedMode !== 'auto') {
      body.mode = _forcedMode;
    }
    // Manual continuity: юзер нажал «↳ Продолжить» — передаём prev indices
    if (continueSession) {
      const prev = _getLastSession();
      if (prev && prev.length) body.prev_session_indices = prev;
    }
    const r = await fetch('/assist', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    });
    const d = await r.json();
    // Сохраняем session_indices для возможного следующего «↳ Продолжить»
    if (d && Array.isArray(d.session_indices)) {
      _setLastSession(d.session_indices);
    }
    // Reset forced mode после отправки — каждый message explicit
    if (_forcedMode && _forcedMode !== 'auto') {
      _setForcedMode('auto', /*silent=*/true);
    }

    // Force-refresh metrics в UI сразу: dopamine/NE/sync_error могли
    // сдвинуться на inject_ne(0.4) + update_from_engagement + deepen
    // update_neurochem. Иначе ждём до 3с на следующий poll → юзер не
    // видит immediate реакции на своё сообщение.
    try {
      fetch('/assist/state').then(r => r.json()).then(_updateNeurochemPanel).catch(()=>{});
    } catch(e) {}

    clearInterval(dotInterval);
    pending.remove();

    if (d.error) {
      assistAddMsg('assistant', 'Ошибка: ' + d.error, { mode: d.mode, mode_name: d.mode_name });
    } else {
      // Show steps with animation
      if (d.steps && d.steps.length) {
        assistAddSteps(d.steps, () => {
          _assistShowResponse(d, text, lang);
        });
      } else {
        _assistShowResponse(d, text, lang);
      }
    }
  } catch(e) {
    clearInterval(dotInterval);
    pending.remove();
    assistAddMsg('assistant', 'Error: ' + e.message);
  } finally {
    if (sendBtn) { sendBtn.disabled = false; sendBtn.textContent = '→'; }
  }
}


// ── Ask: system asks a clarifying question (third loop — dialogical) ──

let _pendingAssistQuestion = null;

async function assistAsk() {
  const askBtn = document.getElementById('assist-ask-btn');
  if (askBtn) { askBtn.disabled = true; }
  const lang = (document.getElementById('lang-select') || {}).value || 'ru';
  try {
    const r = await fetch('/graph/assist', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ lang: lang })
    });
    const d = await r.json();
    if (d.error) {
      assistAddMsg('assistant', 'Ошибка: ' + d.error);
      return;
    }
    _pendingAssistQuestion = {
      question: d.question,
      mode: d.mode,
      answer_kind: d.answer_kind,
    };
    // Render as assistant question with kind badge
    const kindLabel = {
      evidence: 'evidence',
      subgoal: 'подцель',
      seed: 'seed',
    }[d.answer_kind] || d.answer_kind;
    assistAddMsg('assistant', '? ' + d.question, {
      mode_name: 'вопрос · ответ → ' + kindLabel
    });
    // Focus input, hint the user what will happen
    const input = document.getElementById('assist-input');
    if (input) {
      input.placeholder = 'Ответь — станет ' + kindLabel + '...';
      input.focus();
    }
  } catch(e) {
    assistAddMsg('assistant', 'Ошибка запроса: ' + e.message);
  } finally {
    if (askBtn) askBtn.disabled = false;
  }
}

async function _assistSubmitAnswer(answer) {
  // If a question is pending, route this message as an answer → node
  if (!_pendingAssistQuestion) return false;
  const pending = _pendingAssistQuestion;
  _pendingAssistQuestion = null;
  const lang = (document.getElementById('lang-select') || {}).value || 'ru';
  try {
    const r = await fetch('/graph/assist', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        lang: lang,
        answer: answer,
        question: pending.question,
        mode: pending.mode,
      })
    });
    const d = await r.json();
    if (d.ok) {
      const kindLabel = { evidence: 'evidence', subgoal: 'подцель', seed: 'seed' }[d.kind] || d.kind;
      let confirm = 'Записал как ' + kindLabel + ' (#' + d.node_idx + ')';
      if (d.kind === 'evidence' && d.prior !== undefined && d.posterior !== undefined) {
        const arrow = d.posterior > d.prior ? '↑' : (d.posterior < d.prior ? '↓' : '=');
        confirm += ` · ${d.relation} → confidence ${Math.round(d.prior*100)}% ${arrow} ${Math.round(d.posterior*100)}%`;
      }
      assistAddMsg('assistant', confirm, { mode_name: 'диалог' });
    } else {
      assistAddMsg('assistant', 'Не удалось записать ответ: ' + (d.error || 'unknown'));
    }
  } catch(e) {
    assistAddMsg('assistant', 'Ошибка: ' + e.message);
  } finally {
    const input = document.getElementById('assist-input');
    if (input) input.placeholder = 'Спроси или поставь задачу...';
  }
  return true;
}

// ── Decompose: split goal into subtasks via /assist/decompose ─────────

async function assistDecomposeUI() {
  const input = document.getElementById('assist-input');
  const text = (input && input.value.trim()) || '';
  if (!text) {
    assistAddMsg('system', 'Введи задачу, которую разбить, и нажми ↯');
    return;
  }
  const btn = document.getElementById('assist-decompose-btn');
  if (btn) btn.disabled = true;
  const lang = (document.getElementById('lang-select') || {}).value || 'ru';
  assistAddMsg('user', text);
  input.value = '';
  if (input.tagName === 'TEXTAREA') input.style.height = 'auto';
  try {
    const r = await fetch('/assist/decompose', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ message: text, lang: lang })
    });
    const d = await r.json();
    if (d.error) {
      assistAddMsg('assistant', 'Ошибка: ' + d.error);
      return;
    }
    assistAddMsg('assistant',
      'Разбил на ' + (d.subgoals || []).length + ' подзадач. Подтвердишь — создам цель.',
      { mode_name: 'декомпозиция' }
    );
    // TD #10: unified через assistRenderCard type='decompose_preview'
    const container = document.getElementById('assist-messages');
    const cardData = {
      type: 'decompose_preview',
      id: 'decomp-' + Date.now(),
      subgoals: d.subgoals || [],
      original: text,
    };
    container.appendChild(assistRenderCard(cardData));
    container.scrollTop = container.scrollHeight;
  } catch(e) {
    assistAddMsg('assistant', 'Ошибка декомпозиции: ' + e.message);
  } finally {
    if (btn) btn.disabled = false;
  }
}

// Inline decompose from suggestion card (FE replace of ↯ button)
async function _assistInlineDecompose(btnEl, message) {
  if (!message) return;
  btnEl.disabled = true;
  btnEl.textContent = '...';
  const lang = (document.getElementById('lang-select') || {}).value || 'ru';
  try {
    const r = await fetch('/assist/decompose', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ message: message, lang: lang })
    });
    const d = await r.json();
    if (d.error) { alert('Ошибка: ' + d.error); return; }
    // TD #10: unified через assistRenderCard type='decompose_preview'
    const container = document.getElementById('assist-messages');
    const cardData = {
      type: 'decompose_preview',
      id: 'decomp-' + Date.now(),
      subgoals: d.subgoals || [],
      original: message,
    };
    container.appendChild(assistRenderCard(cardData));
    container.scrollTop = container.scrollHeight;
    // Remove the suggestion card itself
    btnEl.closest('.assist-card').remove();
  } catch(e) {
    alert('Ошибка: ' + e.message);
    btnEl.disabled = false;
    btnEl.textContent = 'Разбить';
  }
}

async function _assistConfirmDecompose(cardId, goalText) {
  const card = document.getElementById(cardId);
  if (!card) return;
  const inputs = card.querySelectorAll('input.decomp-sg');
  const subs = Array.from(inputs).map(i => i.value.trim()).filter(Boolean);
  if (!subs.length) { alert('Нет подзадач'); return; }
  const combined = [goalText, ...subs].join('\n');
  const lang = (document.getElementById('lang-select') || {}).value || 'ru';
  try {
    await fetch('/graph/add', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        text: combined,
        node_type: 'goal',
        mode: 'builder',
        lang: lang,
        threshold: 0.91,
      })
    });
    card.remove();
    assistAddMsg('assistant', 'Создал цель "' + goalText.substring(0, 40) + '" + ' + subs.length + ' подзадач в графе.',
                 { mode_name: 'builder' });
  } catch(e) {
    alert('Ошибка: ' + e.message);
  }
}
