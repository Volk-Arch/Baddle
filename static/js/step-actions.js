// ── Step-deeper actions (power-user operations прямо из чата) ────────
//
// Каждое assistant-message получает toolbar с 5 операциями: Elaborate,
// SmartDC (сомнение), Pump (мост), Think more, Open-in-Graph. Таргет —
// последние N нод в графе (те что были созданы последним /assist call'ом
// или наибольшие по id).
//
// Раньше была горизонтальная панель 5 кнопок под каждой карточкой —
// оверкилл. Теперь одна «⋯» в верхнем правом углу, по клику — меню
// с действиями.
//
// Зависит от global'ов: _esc / assistAddMsg / _chatStorePush /
// assistRenderCard / _renderToolChoiceChip (tool-picker.js).

// ── Step-deeper actions (power-user operations прямо из чата) ────────
// Каждое assistant-message получает toolbar с 5 операциями: Elaborate,
// SmartDC (сомнение), Pump (мост), Think more, Open-in-Graph. Таргет —
// последние N нод в графе (те что были созданы последним /assist call'ом
// или наибольшие по id).

// Step-deeper actions для ассистент-сообщений. Раньше была горизонтальная
// панель 5 кнопок под каждой карточкой — оверкилл. Теперь одна «⋯» в
// верхнем правом углу, по клику — меню с действиями.
const _STEP_ACTIONS = [
  {act: 'elaborate', label: '🔬 Углубить', desc: 'LLM углубит последнюю мысль → evidence'},
  {act: 'smartdc',   label: '⚖ Сомнение',  desc: 'Pro vs contra + синтез'},
  {act: 'pump',      label: '🔀 Мост',     desc: 'Найти скрытую ось между двумя далёкими нодами'},
  {act: 'more',      label: '➕ Ещё',      desc: 'Сгенерировать N идей на ту же тему'},
  {act: 'graph',     label: '🕸 Graph',    desc: 'Открыть граф в Lab'},
];

function assistAttachStepActions(cardDiv) {
  if (!cardDiv || cardDiv.dataset.stepAttached) return;
  cardDiv.dataset.stepAttached = '1';
  cardDiv.classList.add('has-step-actions');

  const wrap = document.createElement('div');
  wrap.className = 'msg-step-wrap';

  const toggle = document.createElement('button');
  toggle.className = 'msg-step-toggle';
  toggle.setAttribute('aria-label', 'Действия над сообщением');
  toggle.title = 'Углубить / Сомнение / Мост / Ещё / Graph';
  toggle.textContent = '⋯';

  const menu = document.createElement('div');
  menu.className = 'msg-step-menu';
  menu.innerHTML = _STEP_ACTIONS.map(a => `
    <button class="msg-step-item" data-act="${a.act}">
      <span class="msi-label">${_esc(a.label)}</span>
      <span class="msi-desc">${_esc(a.desc)}</span>
    </button>
  `).join('');

  const close = () => { menu.classList.remove('open'); };
  const onOutside = (ev) => {
    if (!wrap.contains(ev.target)) { close(); document.removeEventListener('click', onOutside, true); }
  };

  const positionMenu = () => {
    // Fixed позиционирование — сообщения узкие, absolute-menu внутри
    // wrap вылезал бы за левый край viewport. Считаем координаты
    // относительно toggle и clamp'им в пределы экрана.
    const tr = toggle.getBoundingClientRect();
    const margin = 8;
    const menuW = 240;
    let left = tr.right - menuW;              // правый край меню = правый край toggle
    left = Math.max(margin, Math.min(left, window.innerWidth - menuW - margin));
    menu.style.position = 'fixed';
    menu.style.top = (tr.bottom + 4) + 'px';
    menu.style.left = left + 'px';
    menu.style.right = 'auto';
  };

  toggle.addEventListener('click', (ev) => {
    ev.stopPropagation();
    const willOpen = !menu.classList.contains('open');
    // закрыть другие открытые
    document.querySelectorAll('.msg-step-menu.open').forEach(m => m.classList.remove('open'));
    if (willOpen) {
      positionMenu();
      menu.classList.add('open');
      setTimeout(() => document.addEventListener('click', onOutside, true), 0);
    }
  });

  menu.querySelectorAll('.msg-step-item').forEach(b => {
    b.addEventListener('click', (ev) => {
      ev.stopPropagation();
      close();
      stepAction(b.dataset.act, b);
    });
  });

  wrap.appendChild(toggle);
  wrap.appendChild(menu);
  cardDiv.appendChild(wrap);
}

async function stepAction(action, btn) {
  if (action === 'graph') {
    window.location.href = '/lab';
    return;
  }
  if (btn) { btn.disabled = true; btn.classList.add('busy'); }
  try {
    // Получить текущие ноды
    const g = await (await fetch('/graph/recalc', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}'
    })).json();
    const nodes = g.nodes || [];
    if (!nodes.length) {
      assistAddMsg('system', '⚠ Нет нод в графе — сначала задай вопрос Baddle.');
      return;
    }
    // Последняя нода — обычно самая свежая
    const lastIdx = nodes[nodes.length - 1].id;
    const lastText = (nodes[nodes.length - 1].text || '').slice(0, 50);
    const lang = (document.getElementById('lang-select') || {}).value || 'ru';

    let endpoint, body, label;
    if (action === 'elaborate') {
      endpoint = '/graph/elaborate';
      body = { index: lastIdx, n: 3, lang };
      label = 'Углубить';
    } else if (action === 'smartdc') {
      endpoint = '/graph/smartdc';
      body = { index: lastIdx, lang };
      label = 'Сомнение (SmartDC)';
    } else if (action === 'pump') {
      endpoint = '/graph/pump';
      body = { max_iterations: 2, save: true, lang };
      label = 'Мост';
    } else if (action === 'more') {
      endpoint = '/graph/think';
      const topic = (g.meta && g.meta.topic) || lastText || 'thought';
      body = { topic, n: 3, lang };
      label = 'Ещё идеи';
    } else {
      return;
    }

    // Добавим заглушку-сообщение пока ждём
    const pendingMsg = assistAddMsg('assistant', `⋯ ${label} …`, { mode_name: label });
    const r = await fetch(endpoint, {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(body),
    });
    const d = await r.json();
    // Replace pending
    if (pendingMsg) pendingMsg.remove();

    // Извлечь результат
    let summary = '';
    let cards = [];
    if (d.error) {
      summary = 'Ошибка: ' + d.error;
    } else if (action === 'elaborate' && d.nodes) {
      const addedCount = (d.nodes || []).filter(n => (n.topic || '') && n.id > lastIdx).length;
      summary = `➕ Добавлено ${addedCount} углублений к «${lastText}»`;
    } else if (action === 'smartdc' && d.result) {
      const res = d.result;
      cards.push({
        type: 'dialectic',
        thesis: res.thesis || res.for || '—',
        antithesis: res.antithesis || res.against || '—',
        synthesis: res.synthesis || '',
        confidence_thesis: res.confidence_thesis,
        confidence_anti: res.confidence_anti,
      });
      summary = '⚖ SmartDC: pro / contra / синтез';
    } else if (action === 'pump' && d.all_bridges && d.all_bridges.length) {
      const b = d.all_bridges[0];
      summary = `🔀 Мост найден: «${(b.text || '').slice(0, 120)}» (quality ${Math.round((b.quality || 0) * 100)}%)`;
    } else if (action === 'more' && d.nodes) {
      const n = Math.max(0, (d.nodes.length || 0) - nodes.length);
      summary = `➕ Сгенерировано ${n} новых идей. Открой 🕸 Graph чтобы посмотреть.`;
    } else {
      summary = 'Готово. Открой 🕸 Graph чтобы увидеть изменения.';
    }
    const m = assistAddMsg('assistant', summary, { mode_name: label });
    if (cards.length) {
      const container = document.getElementById('assist-messages');
      cards.forEach(c => {
        const el = assistRenderCard(c);
        container.appendChild(el);
        _chatStorePush({ kind: 'card', card: c });
      });
      container.scrollTop = container.scrollHeight;
    }
  } catch (e) {
    assistAddMsg('system', 'Ошибка step: ' + e.message);
  } finally {
    if (btn) { btn.disabled = false; btn.classList.remove('busy'); }
  }
}

// ── Chat commands dropdown: см. static/js/chat-commands.js
//   _CHAT_COMMANDS / _renderCmdMenu / _applyChatCommand / toggleCmdMenu /
//   closeCmdMenu / _cmdMenuOutsideClick / _cmdMenuEscHandler

// ── Sub-tabs навигация: см. static/js/sub-tabs.js
//   _baddleSub / _chatUnread / setBaddleSub / _incrChatUnread / _initSubtabs

// Auto-init when DOM ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', function () {
    assistInit(); activityInit(); _initSubtabs(); _initModes(); _apertureInlineInit();
  });
} else {
  assistInit(); activityInit(); _initSubtabs(); _initModes(); _apertureInlineInit();
}



