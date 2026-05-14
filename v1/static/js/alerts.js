// ── Proactive alerts polling ───────────────────────────────────────────
//
// `/assist/alerts` polled каждые 30s — backend ставит signals в очередь
// (cognitive_loop heartbeat detectors). Рендерит каждый тип в правильную
// форму (card / warning / message с tone).
//
// Поддерживаемые типы:
//   morning_briefing   — карточка с sections (renderMorningBriefingCard)
//   observation_suggestion — intent_confirm card flow
//   analogy_probe      — W16.2 sync deficit probe
//   sync_seeking       — Baddle пишет первым (low sync, idle)
//   scout_bridge / dmn_bridge — DMN/scout мосты между нодами
//   plan_reminder      — за N минут до события
//   evening_retro      — ретро дня + check-in
//   dmn_deep_research  — autonomous deep-research result
//   overloaded_state   — heavy-decision guard (TD #28)
//   fallback           — assistAddWarning (orange-pill)
//
// Дедуп через `_assistLastAlertTypes` Set: type-key (varies per-type)
// добавляется при первом render, чистится когда alerts пустые (кроме
// bridge-keys которые сохраняются forever — bridges не должны re-alert).
//
// Зависит от global'ов: assistAddMsg / assistAddWarning / assistRenderCard /
// _chatStorePush / _incrChatUnread / renderMorningBriefingCard /
// assistUpdateHeader / _assistCapacity / _assistHRV.

let _assistAlertsPolling = false;
let _assistLastAlertTypes = new Set();

async function assistPollAlerts() {
  if (!_assistAlertsPolling) return;
  try {
    const r = await fetch('/assist/alerts');
    const d = await r.json();
    if (d.alerts && d.alerts.length) {
      const lang = (document.getElementById('lang-select') || {}).value || 'ru';
      d.alerts.forEach(a => {
        // Scout/DMN bridges — render as chat message with card
        // Morning briefing — render as primary assistant message
        if (a.type === 'morning_briefing') {
          const key = 'morning_briefing:' + (a.hour || 0) + ':' + new Date().toDateString();
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          // Always unified card. Backend builds fallback section если builders
          // skip; здесь дополнительно — defensive fallback на a.text если
          // sections неожиданно empty.
          let sections = Array.isArray(a.sections) ? a.sections : [];
          if (!sections.length) {
            const text = lang === 'ru' ? (a.text || 'Доброе утро.') : (a.text_en || a.text || 'Good morning.');
            sections = [{
              emoji: '☀️',
              title: lang === 'ru' ? 'Доброе утро' : 'Good morning',
              subtitle: text,
              kind: 'neutral',
            }];
          }
          renderMorningBriefingCard(sections, a.hour);
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }
        // Observation suggestion: система заметила паттерн → предлагает
        // создать recurring/constraint. Используем тот же card type
        // intent_confirm что у router'а — юзер жмёт Да/Изменить/Нет.
        // Card.title («Создать привычку?») + draft.text сами по себе
        // самодостаточны; «💡 Я заметил паттерн» intro был лишним вторым
        // заголовком (drop'нут).
        if (a.type === 'observation_suggestion' && a.card) {
          const draftText = ((a.card.draft || {}).text || '').slice(0, 40);
          const key = 'suggestion:' + draftText;
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const container = document.getElementById('assist-messages');
          if (container && typeof assistRenderCard === 'function') {
            container.appendChild(assistRenderCard(a.card));
            _chatStorePush({ kind: 'card', card: a.card });
            container.scrollTop = container.scrollHeight;
          }
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }
        // W16.2 Analogy probe: sync deficit detector → probe в чате.
        // Card содержит question_key + deficit_kind + target_state_key.
        // Юзер пишет ответ в textarea → POST /analogy/answer → blend chem.
        if (a.type === 'analogy_probe' && a.card) {
          const key = 'analogy:' + (a.card.deficit_kind || '') + ':' + (a.card.question_key || '');
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const container = document.getElementById('assist-messages');
          if (container && typeof assistRenderCard === 'function') {
            container.appendChild(assistRenderCard(a.card));
            _chatStorePush({ kind: 'card', card: a.card });
            container.scrollTop = container.scrollHeight;
          }
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }
        // Active sync-seeking: Baddle пишет первым когда долго молчит +
        // рассинхрон высокий. LLM генерит разный текст каждый раз.
        // Рендерим как карточку с мягким intro (не push-alert).
        if (a.type === 'sync_seeking' && a.text) {
          const key = 'sync_seeking:' + (a.text || '').substring(0, 40);
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const tone = a.tone || 'simple';
          // Иконка зависит от tone
          const icons = {
            caring: '🌿', ambient: '💭', curious: '👀',
            reference: '🔗', simple: '🤲',
          };
          const icon = icons[tone] || '🤲';
          const idleH = Number(a.idle_hours || 0);
          const idleStr = idleH < 1 ? '' :
            (idleH < 24 ? `${Math.round(idleH)}ч` : `${Math.round(idleH/24)}д`);
          const hint = idleStr
            ? (lang === 'ru' ? `Baddle не слышит тебя ${idleStr}` : `Baddle hasn't heard from you in ${idleStr}`)
            : (lang === 'ru' ? 'Baddle ищет контакт' : 'Baddle reaches out');
          // Простая card с soft-tone
          const card = {
            type: 'sync_seeking_msg',
            icon: icon,
            text: a.text,
            hint: hint,
            tone: tone,
          };
          const container = document.getElementById('assist-messages');
          if (container && typeof assistRenderCard === 'function') {
            container.appendChild(assistRenderCard(card));
            _chatStorePush({ kind: 'card', card: card });
            container.scrollTop = container.scrollHeight;
          } else {
            // Fallback — обычное сообщение с mode_name
            assistAddMsg('assistant', `${icon} ${a.text}`,
                         { mode_name: lang === 'ru' ? 'Baddle ищет' : 'Baddle reaches out' });
          }
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }
        if ((a.type === 'scout_bridge' || a.type === 'dmn_bridge') && a.bridge) {
          const b = a.bridge;
          // Валидность bridge.text проверяется на Python-стороне в
          // _check_dmn_continuous — битые bridge'ы сюда не доходят.
          const key = a.type + ':' + (b.text || '').substring(0, 30);
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);

          // Source-info («Scout пока ты не смотрел» / «DMN-инсайт») теперь
          // в title карточки, не отдельным intro div'ом — single visual layer.
          const container = document.getElementById('assist-messages');
          const cardData = {
            type: 'bridge', bridge_type: a.type, bridge: b, lang: lang,
          };
          const el = assistRenderCard(cardData);
          container.appendChild(el);
          _chatStorePush({ kind: 'card', card: cardData });
          container.scrollTop = container.scrollHeight;
          return;
        }

        // Plan reminder: за N минут до события — карточка с «Начать сейчас»
        // (TD #10: unified через assistRenderCard type='plan_reminder')
        if (a.type === 'plan_reminder' && a.plan_id) {
          const key = 'plan_reminder:' + a.plan_id + ':' + (a.for_date || '');
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const container = document.getElementById('assist-messages');
          if (!container) return;
          const empty = container.querySelector('.assist-empty');
          if (empty) empty.remove();
          container.appendChild(assistRenderCard(a));
          _chatStorePush({ kind: 'card', card: a });
          container.scrollTop = container.scrollHeight;
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }

        // Evening retrospective: «Ретро дня» → open check-in + показ unfinished
        // (TD #10: unified через assistRenderCard type='evening_retro')
        if (a.type === 'evening_retro') {
          const key = 'evening_retro:' + new Date().toDateString();
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const container = document.getElementById('assist-messages');
          if (!container) return;
          const empty = container.querySelector('.assist-empty');
          if (empty) empty.remove();
          container.appendChild(assistRenderCard(a));
          _chatStorePush({ kind: 'card', card: a });
          container.scrollTop = container.scrollHeight;
          return;
        }

        // DMN autonomous deep-research: система исследовала open-goal сама
        // (TD #10: unified через assistRenderCard type='dmn_research_intro' —
        // wraps inner deep_research card)
        if (a.type === 'dmn_deep_research') {
          const key = 'dmn_deep:' + (a.goal_id || '') + ':' + new Date().toDateString();
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const container = document.getElementById('assist-messages');
          if (!container) return;
          const empty = container.querySelector('.assist-empty');
          if (empty) empty.remove();
          const cardData = {
            type: 'dmn_research_intro',
            goal_text: a.goal_text,
            nodes_created: a.nodes_created,
            trace_len: a.trace_len,
            synthesis: a.synthesis || '',
            inner_card: a.card || null,
          };
          container.appendChild(assistRenderCard(cardData));
          _chatStorePush({ kind: 'card', card: cardData });
          container.scrollTop = container.scrollHeight;
          if (typeof _incrChatUnread === 'function') _incrChatUnread();
          return;
        }

        // Overloaded-state heavy-decision guard (TD #28: was low_energy_heavy):
        // карточка с кнопкой «Перенести» если signal carries goal_id.
        // (TD #10: unified через assistRenderCard type='overloaded_state')
        if (a.type === 'overloaded_state' && a.goal_id) {
          const key = 'overloaded_state:' + a.goal_id;
          if (_assistLastAlertTypes.has(key)) return;
          _assistLastAlertTypes.add(key);
          const text = lang === 'ru' ? a.text : (a.text_en || a.text);
          assistAddMsg('assistant', text, { mode_name: lang === 'ru' ? 'Защита' : 'Guard' });
          const container = document.getElementById('assist-messages');
          const cardData = {
            type: 'overloaded_state',
            goal_id: a.goal_id,
            goal_text: a.goal_text,
            pressure: a.pressure,
            lang: lang,
          };
          container.appendChild(assistRenderCard(cardData));
          _chatStorePush({ kind: 'card', card: cardData });
          container.scrollTop = container.scrollHeight;
          return;
        }

        const key = a.type;
        if (_assistLastAlertTypes.has(key)) return;
        _assistLastAlertTypes.add(key);
        const text = lang === 'ru' ? a.text : (a.text_en || a.text);
        assistAddWarning(text);
        if (typeof _incrChatUnread === 'function') _incrChatUnread();
      });
    } else {
      // Reset seen alerts when none active — allows re-alerting later
      // But keep bridge keys forever so they don't repeat
      const bridgeKeys = [..._assistLastAlertTypes].filter(k => k.startsWith('scout_bridge:') || k.startsWith('dmn_bridge:'));
      _assistLastAlertTypes.clear();
      bridgeKeys.forEach(k => _assistLastAlertTypes.add(k));
    }
    if (d.capacity) _assistCapacity = d.capacity;
    if (d.hrv !== undefined) _assistHRV = d.hrv;
    assistUpdateHeader();
  } catch(e) {}

  setTimeout(assistPollAlerts, 30000);  // every 30s
}

function assistStartAlertPolling() {
  if (_assistAlertsPolling) return;
  _assistAlertsPolling = true;
  assistPollAlerts();
}
