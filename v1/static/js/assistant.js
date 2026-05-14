// ── Baddle Assistant — chat-first interface ──────────────────────────

// Phase C Шаг 6: _assistEnergy global удалён. Используем _assistCapacity.
// Backend в /assist response отдаёт
// `capacity: {zone, reason[], phys_ok, affect_ok, cogload_ok, cognitive_load_today}`.
// _assistAlertsPolling — см. static/js/alerts.js

// ── Chat persistence (server-side) ─────────────────────────────────
// Раньше чат жил в browser localStorage — терялся при смене устройства
// и ломал симметрию с другими персистентными данными (goals/activity/
// state_graph — все на сервере). Сейчас через /assist/chat/* endpoints:
//   GET    /assist/chat/history  → [{kind, ...}, ...]
//   POST   /assist/chat/append   ← одна entry
//   POST   /assist/chat/clear
// Dedup morning briefing'ов живёт на сервере (chat_history._dedup_morning).

// ── Chat persistence + render: см. static/js/chat-display.js
//   _chatStorePush / _chatStoreLoad / _restoreChatHistory / assistAddMsg /
//   assistClearChat / _ORPHAN_INTRO_PATTERNS / _isOrphanIntro

// Debug: прогон всех _check_* в cognitive_loop с force-throttle reset.
// Ответ приходит в чат — останется в истории, можно прокрутить.
async function debugAlertsCheck() {
  const includeHeavy = confirm(
    'Прогнать все 17 background check\'ов?\n\n' +
    'OK — полный прогон (5 тяжёлых через LLM, может занять минуту)\n' +
    'Отмена — быстро, без heavy (pump/scout/deep-research/converge/cross)'
  );
  const url = '/debug/alerts/trigger-all' + (includeHeavy === true ? '?include_heavy=1' : '');
  if (typeof assistAddMsg === 'function') {
    assistAddMsg('assistant', '🧪 Запускаю проверку alerts…' +
                 (includeHeavy ? ' (с heavy)' : ''),
                 { mode_name: 'Debug' });
  }
  try {
    const r = await fetch(url, { method: 'POST' });
    const d = await r.json();
    const s = d.summary || {};
    const lines = [];
    lines.push(`🧪 Alerts harness · ${s.total} check'ов`);
    lines.push(`✓ emitted: ${s.alert_emitted} · silent: ${s.silent_ok} · skipped heavy: ${s.skipped_heavy} · errors: ${s.error}`);
    const emitted = (d.results || []).filter(x => x.status === 'alert_emitted');
    if (emitted.length) {
      lines.push('');
      lines.push('🔔 Сработавшие:');
      emitted.forEach(x => {
        const types = (x.alerts || []).map(a => a.type).join(', ');
        lines.push(`• ${x.name} → ${types}`);
      });
    }
    const errs = (d.results || []).filter(x => x.status === 'error');
    if (errs.length) {
      lines.push('');
      lines.push('⚠ Ошибки:');
      errs.forEach(x => lines.push(`• ${x.name}: ${x.error}`));
    }
    const silent = (d.results || []).filter(x => x.status === 'silent_ok').map(x => x.name);
    if (silent.length) {
      lines.push('');
      lines.push('🤫 Молчали (условия не сошлись): ' + silent.length);
      lines.push('   ' + silent.join(', '));
    }
    const skipped = (d.results || []).filter(x => x.status === 'skipped_heavy').map(x => x.name);
    if (skipped.length) {
      lines.push('');
      lines.push('⏭ Heavy пропущены: ' + skipped.join(', '));
    }
    if (typeof assistAddMsg === 'function') {
      assistAddMsg('assistant', lines.join('\n'), { mode_name: 'Debug' });
    }
  } catch(e) {
    if (typeof assistAddMsg === 'function') {
      assistAddMsg('assistant', `⚠ Harness ошибся: ${e.message}`,
                   { mode_name: 'Ошибка' });
    }
  }
}


// ── Render structured cards: см. static/js/cards.js
//   _renderBriefSection / _wrapBriefCard / _applyBriefSingle /
//   _HIDEABLE_EVENT_TYPES / _isCardHidden / _fetchHideEventKinds /
//   _toggleHideEventKind / _initHideEventCheckboxes / assistRenderCard

// _esc — см. static/js/shared.js (используется и Baddle, и Lab)

// ── Neurochem panel polling (v5d) ──────────────────────────────────────



async function lowEnergyPostpone(goalId, btn) {
  if (!goalId) return;
  try {
    const r = await fetch('/goals/postpone', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: goalId, until: 'tomorrow' })
    });
    const d = await r.json();
    if (btn) {
      const card = btn.closest('div[style*=\"border\"]');
      if (card) card.remove();
    }
    const lang = (document.getElementById('lang-select') || {}).value || 'ru';
    assistAddMsg('assistant',
      lang === 'ru' ? `✓ Перенёс на завтра (${d.postponed_until || ''}).` : `✓ Postponed to tomorrow.`,
      { mode_name: lang === 'ru' ? 'Защита' : 'Guard' });
  } catch (e) { /* silent */ }
}

// ── HRV control: см. static/js/hrv.js
//   _hrvToast / assistHRVToggle / assistHRVStart / assistHRVPoll / assistHRVSimSliders
// (state vars _assistHRV / _assistHRVHistory + chart rendering — пока в этом
// файле, переедут в header.js когда extract'нем header)

// ── Show/hide advanced graph view ──────────────────────────────────────

function assistToggleAdvanced() {
  // TD #8: cfg-chat ref dropped (Lab chat removed). Toggle между assist
  // и graph view — единственные два режима.
  const assistView = document.getElementById('assist-view');
  const graphView = document.getElementById('cfg-graph');
  const btn = document.getElementById('assist-advanced-btn');

  if (!assistView || !graphView) return;

  const showingAdvanced = graphView.style.display !== 'none' && !graphView.classList.contains('hidden');

  if (showingAdvanced) {
    assistView.style.display = '';
    graphView.style.display = 'none';
    graphView.classList.add('hidden');
    if (btn) btn.textContent = '⚙ Advanced';
  } else {
    assistView.style.display = 'none';
    graphView.style.display = '';
    graphView.classList.remove('hidden');
    if (btn) btn.textContent = '💬 Chat';
  }
}

// ── Init on page load ──────────────────────────────────────────────────

async function assistInit() {
  // Bind input enter — Ctrl+Enter = continue, Enter = new
  const input = document.getElementById('assist-input');
  if (input) {
    input.addEventListener('keydown', function(e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        assistSend(e.ctrlKey || e.metaKey);  // Ctrl/Cmd+Enter = continue
      }
    });
  }

  // Continue button visibility — зависит от localStorage
  _updateContinueBtn();

  // Init hide-event-kind checkboxes + cache из server settings — должно
  // завершиться ДО _restoreChatHistory чтобы скрытые cards не появлялись
  // на первом рендере.
  try { await _initHideEventCheckboxes(); } catch (e) { /* silent */ }

  // Restore chat history from server (async fetch)
  await _restoreChatHistory();

  // Status on load
  assistRefreshStatus();

  // Show morning briefing if first open after 6 AM.
  // Дедуп в тот же день делает сервер (chat_history._dedup_morning), так
  // что дополнительный localStorage-флаг не нужен — он остался как
  // cheap cache чтобы не делать лишний /assist/morning запрос.
  const now = new Date();
  const hour = now.getHours();
  const lastBriefing = localStorage.getItem('assist-last-briefing');
  const today = now.toISOString().slice(0, 10);
  if (hour >= 5 && lastBriefing !== today) {
    setTimeout(() => {
      assistMorningBriefing();
      localStorage.setItem('assist-last-briefing', today);
    }, 800);
  }

  // Start alert polling
  assistStartAlertPolling();

  // Start neurochem polling (v5d panel)
  assistStartNeurochemPolling();

}

// ── Activity bar: см. static/js/activity.js
//   activityRefresh / activityStartClick / activityNextClick /
//   activitySubmitInput / activityStopClick / activityRenderTimeline /
//   activityRenderHistory / activityShowEditPopup / activityInit / etc.

// ── Manual mode selector + aperture slider: см. static/js/header.js
//   _forcedMode / _modesCache / _loadModes / _setForcedMode /
//   toggleModeMenu / closeModeMenu / _modeMenuOutsideClick / _modeMenuEsc /
//   _initModes / _apertureLabel / apertureInlineSlide / apertureInlineSave /
//   _apertureInlineInit

// ── Step-deeper actions: см. static/js/step-actions.js
//   _STEP_ACTIONS / assistAttachStepActions / stepAction

// Auto-init when DOM ready
if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', function () {
    assistInit(); activityInit(); _initSubtabs(); _initModes(); _apertureInlineInit();
  });
} else {
  assistInit(); activityInit(); _initSubtabs(); _initModes(); _apertureInlineInit();
}

