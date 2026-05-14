// ── User feedback buttons on cards (FE-5) ──────────────────────────────
//
// Sends feedback (👍/👎) to CognitiveState → DA_phasic + S drift.
// W16.5: на 👎 — modal segmentation «плохой / переформулировать».
// Plus assistAddSteps (live progress for /deep) и assistAddWarning
// (orange-pill alerts через brief-section pattern).
//
// Зависит от global'ов: _esc / assistAddMsg / _chatStorePush.

// ── User feedback buttons on cards (FE-5) ──────────────────────────────
// Sends feedback to CognitiveState → DA_phasic + S drift.
// W16.5: на 👎 — modal segmentation «плохой / переформулировать».
async function assistFeedback(kind) {
  try {
    const r = await fetch('/assist/feedback', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ feedback: kind })
    });
    const d = await r.json();
    // Immediate visual hint — refresh neurochem panel
    if (d.ok) {
      fetch('/assist/state').then(r => r.json()).then(_updateNeurochemPanel).catch(()=>{});
    }
    return d;
  } catch(e) {
    console.warn('[feedback] failed:', e);
  }
}

// W16.5: 👎 segmentation handler. Если есть text — спрашиваем юзера
// «плохой ответ или надо переформулировать?». Без text — просто rejected.
async function assistFeedbackOnCard(kind, btn) {
  // Find text from data attr на ближайшем .assist-feedback-row
  const row = btn?.closest?.('.assist-feedback-row');
  const text = row?.dataset?.msgText || '';

  if (kind !== 'rejected' || !text) {
    return assistFeedback(kind);
  }
  // 👎 + есть оригинал → modal segmentation
  _showRejectModal(row, text);
}

function _showRejectModal(row, originalText) {
  // Inline modal под feedback row — два варианта.
  const existing = row.parentElement.querySelector('.fb-reject-modal');
  if (existing) { existing.remove(); }

  const modal = document.createElement('div');
  modal.className = 'fb-reject-modal';
  modal.style.cssText = 'margin-top:8px;padding:10px 12px;background:#1c1010;border:1px solid #7f1d1d;border-radius:8px';
  modal.innerHTML = `
    <div style="font-size:11px;color:#fca5a5;margin-bottom:8px">
      Что не так с ответом?
    </div>
    <div style="display:flex;gap:6px">
      <button data-fb-bad style="flex:1;background:#27272a;color:#e4e4e7;border:1px solid #3f3f46;border-radius:6px;padding:6px 12px;font-size:11px;cursor:pointer">Плохой по сути</button>
      <button data-fb-rephrase style="flex:1;background:#1e3a5f;color:#bfdbfe;border:1px solid #1e40af;border-radius:6px;padding:6px 12px;font-size:11px;cursor:pointer">Надо переформулировать</button>
    </div>
    <div data-fb-result style="margin-top:8px;font-size:10px;color:#52525b;display:none"></div>
  `;
  row.parentElement.appendChild(modal);

  modal.querySelector('[data-fb-bad]').addEventListener('click', async () => {
    modal.remove();
    await assistFeedback('rejected');
  });

  modal.querySelector('[data-fb-rephrase]').addEventListener('click', async () => {
    const btn = modal.querySelector('[data-fb-rephrase]');
    const result = modal.querySelector('[data-fb-result]');
    btn.disabled = true; btn.textContent = 'Перефразирую…';
    result.style.display = 'block';
    result.textContent = 'LLM rewrite через стиль твоих accepted ответов…';
    try {
      const lang = (document.getElementById('lang-select') || {}).value || 'ru';
      const r = await fetch('/feedback/refine', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ original: originalText, lang }),
      });
      const d = await r.json();
      if (d.ok && d.refined) {
        // Render refined как новое сообщение под оригиналом
        const meta = lang === 'ru' ? 'Перефразировано' : 'Rephrased';
        const sub = `↻ на основе ${d.examples_used || 0} accepted examples`;
        assistAddMsg('assistant', d.refined, { mode_name: meta, mode_sub: sub });
        modal.remove();
      } else {
        result.style.color = '#f87171';
        result.textContent = '⚠ ' + (d.error || 'refine failed');
        btn.disabled = false; btn.textContent = 'Надо переформулировать';
      }
    } catch (e) {
      result.style.color = '#f87171';
      result.textContent = '⚠ network error';
      btn.disabled = false; btn.textContent = 'Надо переформулировать';
    }
  });
}

function _feedbackButtons(messageText) {
  // messageText — для W16.5 segmentation. Encoded в data-attr (HTML-escaped).
  // Длинные тексты обрезаем до 4000 chars (DOM attr practical limit).
  const text = (messageText || '').slice(0, 4000);
  const escText = _esc(text).replace(/\n/g, ' ').replace(/\r/g, '');
  return `<div class="assist-feedback-row" data-msg-text="${escText}">
    <button onclick="assistFeedbackOnCard('accepted', this)" class="assist-fb-btn assist-fb-accept" title="Полезно: +DA, S↑">👍</button>
    <button onclick="assistFeedbackOnCard('rejected', this)" class="assist-fb-btn assist-fb-reject" title="Не то: −DA, S↓">👎</button>
    <button onclick="assistFeedbackOnCard('ignored', this)" class="assist-fb-btn" title="Нейтрально">—</button>
  </div>`;
}

// ── Steps rendering (visible thinking) ─────────────────────────────

function assistAddSteps(steps, onComplete) {
  if (!steps || !steps.length) { if (onComplete) onComplete(); return; }
  const container = document.getElementById('assist-messages');
  if (!container) { if (onComplete) onComplete(); return; }

  const stepsDiv = document.createElement('div');
  stepsDiv.style.cssText = 'align-self:flex-start;max-width:85%;padding:10px 14px;border-radius:12px;background:#18181b;border:1px dashed #3f3f46;margin-bottom:12px;font-size:12px;color:#71717a;';
  container.appendChild(stepsDiv);
  container.scrollTop = container.scrollHeight;

  let i = 0;
  function next() {
    if (i >= steps.length) { if (onComplete) onComplete(); return; }
    const step = document.createElement('div');
    step.style.cssText = 'display:flex;align-items:center;gap:6px;padding:2px 0;opacity:0;transition:opacity 0.3s;';
    step.innerHTML = `<span style="color:#10b981;">✓</span> ${_esc(steps[i])}`;
    stepsDiv.appendChild(step);
    requestAnimationFrame(() => { step.style.opacity = '1'; });
    container.scrollTop = container.scrollHeight;
    i++;
    setTimeout(next, 250);
  }
  next();
}

function assistAddWarning(text, persist) {
  // Warnings are ephemeral alerts (energy/coherence state, DMN-инсайт без
  // bridge data, similar_moment, night_cycle digest и пр.) — re-emitted by
  // /assist/alerts polling. Don't persist them; otherwise они accumulate
  // через sessions и спамят на reload.
  //
  // Unified visual: brief-section pattern (todo-22) — consistent с другими
  // card-style alerts. Если text начинается с recognizable emoji — выделяем
  // как title; rest как subtitle. Otherwise — single subtitle line.
  const container = document.getElementById('assist-messages');
  if (!container) return;
  const wrapper = document.createElement('div');
  // Heuristic: первое emoji + слова до ":" как title; остальное как subtitle.
  // Falls back к full text если паттерн «X: Y» не обнаружен.
  const t = (text || '').trim();
  let emoji = '⚠';
  let title = '';
  let subtitle = t;
  // Strip leading emoji если есть
  const emojiMatch = t.match(/^([\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{2700}-\u{27BF}🔗🧠🕰⚡⏰▶◾💡⚠]+)\s*(.*)$/u);
  let body = t;
  if (emojiMatch) {
    emoji = emojiMatch[1];
    body = emojiMatch[2];
  }
  // Try split «Title: Subtitle»
  const colonIdx = body.indexOf(':');
  if (colonIdx > 0 && colonIdx < 60) {
    title = body.substring(0, colonIdx).trim();
    subtitle = body.substring(colonIdx + 1).trim();
  } else {
    title = body;
    subtitle = '';
  }
  _applyBriefSingle(wrapper, {
    emoji: emoji, kind: 'warn',
    title: _esc(title) || '⚠',
    subtitle: subtitle ? _esc(subtitle) : '',
  });
  container.appendChild(wrapper);
  container.scrollTop = container.scrollHeight;
}
