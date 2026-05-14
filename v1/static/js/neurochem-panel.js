// ── Neurochem panel ─────────────────────────────────────────────────────
//
// Главный live-view substrate state в Baddle UI:
// - Radar: 5-axis (DA/5HT/NE/ACh/GABA) sync_error_wave projection
// - Capacity grid: 3 индикатора (phys/affect/cogload) + reasons
// - Chips: named_state / activity_zone / origin / horizon_state /
//   precision_profile (4F + syndrome anchors) — клик открывает popover
// - Timeline: neuro-timeline (action history с tone)
// - Camera mode: toggle silent observation (no LLM calls)
// - LM badge: API / model status indicator
// - Polling: /assist/state раз в 30s + background status raз в 5min
//
// Все label / info constants для chips popovers тоже здесь
// (_MODE_LABELS, _ACTION_LABELS, _ORIGIN_INFO, _NAMED_STATE_INFO, etc.)

let _assistCapacity = {
  zone: 'green', reason: [],
  phys_ok: true, affect_ok: true, cogload_ok: true,
  cognitive_load_today: 0.0,
};

const _CAPACITY_REASON_RU = {
  hrv_coherence_low: 'когерентность HRV низкая',
  burnout_high:      'выгорание высокое',
  serotonin_low:     'серотонин низкий',
  dopamine_low:      'мотивация просела',
  cogload_high:      'когнитивная нагрузка высокая',
};

// ── Per-axis sync radar (W16.1) ──────────────────────────────────────────
// Pentagon с 5 chem-осями (DA top, 5HT upper-right, NE lower-right,
// ACh lower-left, GABA upper-left). Каждая axis = отрезок от центра,
// длина пропорциональна |user[axis] - system[axis]|. Большая площадь = больше
// рассинхрон. Static background рисуется один раз при инициализации.
const _RADAR_AXES = [
  { key: 'dopamine_gain',          label: 'DA' },
  { key: 'norepinephrine_aperture', label: 'NE' },
  { key: 'gaba_damping',           label: 'GABA' },
  { key: 'acetylcholine_plasticity', label: 'ACh' },
  { key: 'serotonin_hysteresis',   label: '5HT' },
];
const _RADAR_CX = 60, _RADAR_CY = 60, _RADAR_R = 38;

function _radarPoint(axisIdx, frac) {
  // axisIdx 0..4 → angle (top is 0, clockwise). frac ∈ [0,1] = доля радиуса.
  const angle = -Math.PI / 2 + (axisIdx * 2 * Math.PI / _RADAR_AXES.length);
  return [
    _RADAR_CX + _RADAR_R * frac * Math.cos(angle),
    _RADAR_CY + _RADAR_R * frac * Math.sin(angle),
  ];
}

function _radarPolyPoints(fracs) {
  return fracs.map((f, i) => {
    const [x, y] = _radarPoint(i, f);
    return `${x.toFixed(2)},${y.toFixed(2)}`;
  }).join(' ');
}

let _radarBgInited = false;
function _initRadarBg() {
  if (_radarBgInited) return;
  const svg = document.getElementById('dash-axis-radar');
  if (!svg) return;
  const bgGroup = svg.querySelector('.radar-bg');
  const lblGroup = svg.querySelector('.radar-labels');
  if (!bgGroup || !lblGroup) return;
  // Pentagon at full radius
  const ring1 = _radarPolyPoints([1, 1, 1, 1, 1]);
  const ring050 = _radarPolyPoints([0.5, 0.5, 0.5, 0.5, 0.5]);
  const ring025 = _radarPolyPoints([0.25, 0.25, 0.25, 0.25, 0.25]);
  bgGroup.innerHTML = `
    <polygon class="radar-bg-shape" points="${ring1}"></polygon>
    <polygon class="radar-bg-guide" points="${ring050}"></polygon>
    <polygon class="radar-bg-guide" points="${ring025}"></polygon>
    ${_RADAR_AXES.map((_, i) => {
      const [x, y] = _radarPoint(i, 1);
      return `<line class="radar-axis-line" x1="${_RADAR_CX}" y1="${_RADAR_CY}" x2="${x.toFixed(2)}" y2="${y.toFixed(2)}"></line>`;
    }).join('')}
  `;
  // Labels (чуть дальше vertex'а)
  lblGroup.innerHTML = _RADAR_AXES.map((axis, i) => {
    const [x, y] = _radarPoint(i, 1.22);
    return `<text class="radar-label" x="${x.toFixed(2)}" y="${y.toFixed(2)}">${axis.label}</text>`;
  }).join('');
  _radarBgInited = true;
}

function _renderAxisRadar(wave) {
  _initRadarBg();
  const svg = document.getElementById('dash-axis-radar');
  if (!svg) return;
  const dataPoly = svg.querySelector('.radar-data');
  if (!dataPoly) return;
  if (!wave || !wave.axes) {
    dataPoly.setAttribute('points', _radarPolyPoints([0, 0, 0, 0, 0]));
    return;
  }
  const fracs = _RADAR_AXES.map(axis => {
    const v = wave.axes[axis.key];
    return Math.max(0, Math.min(1, typeof v === 'number' ? v : 0));
  });
  dataPoly.setAttribute('points', _radarPolyPoints(fracs));
  // Tooltip — обновляем values в title (sub-axes показывает каждую)
  const sums = fracs.reduce((a, b) => a + b, 0);
  if (sums > 0.01) {
    const labels = _RADAR_AXES.map((a, i) =>
      `${a.label} ${(fracs[i]).toFixed(2)}`
    ).join(' · ');
    svg.setAttribute('title', `Per-axis расхождение: ${labels}\nDaily история — Outcome 🪞 Spread.`);
  }
}

function _capacityIndicatorTooltip(indKey) {
  // Базовый текст из data-attr (HTML title) + reason если этот контур fail
  const base = {
    phys: 'Физиологический: HRV когерентность + выгорание',
    affect: 'Эмоциональный: серотонин + дофамин',
    cogload: 'Когнитивная нагрузка: tasks + switches + complexity',
  }[indKey] || '';
  const myReasons = (_assistCapacity.reason || []).filter(r => {
    if (indKey === 'phys') return r === 'hrv_coherence_low' || r === 'burnout_high';
    if (indKey === 'affect') return r === 'serotonin_low' || r === 'dopamine_low';
    if (indKey === 'cogload') return r === 'cogload_high';
    return false;
  });
  if (!myReasons.length) return base;
  const ru = myReasons.map(r => _CAPACITY_REASON_RU[r] || r).join(', ');
  return `${base}\n— ${ru}`;
}

function updateCapacityIndicators() {
  const grid = document.getElementById('assist-capacity-grid');
  if (!grid) return;
  // Overall zone class на grid
  grid.classList.remove('zone-yellow', 'zone-red');
  if (_assistCapacity.zone === 'yellow') grid.classList.add('zone-yellow');
  else if (_assistCapacity.zone === 'red') grid.classList.add('zone-red');

  const items = [
    { id: 'capacity-phys',    ok: _assistCapacity.phys_ok,    key: 'phys' },
    { id: 'capacity-affect',  ok: _assistCapacity.affect_ok,  key: 'affect' },
    { id: 'capacity-cogload', ok: _assistCapacity.cogload_ok, key: 'cogload' },
  ];
  for (const item of items) {
    const cell = document.getElementById(item.id);
    if (!cell) continue;
    const icon = cell.querySelector('.capacity-icon');
    if (icon) icon.textContent = item.ok ? '🟢' : '🔴';
    cell.classList.toggle('fail', !item.ok);
    cell.title = _capacityIndicatorTooltip(item.key);
  }
}
let _neurochemPolling = false;
let _lastCameraState = false;

// Human-readable labels — technical terms stay in tooltips
const _MODE_LABELS = {
  exploration: 'исследует',
  execution: 'фокус',
  recovery: 'восстанавливается',
  integration: 'собирает',
  stabilize: 'стабилизация',
  conflict: 'конфликт',
  protective_freeze: 'защитный режим',
  shift: 'сдвиг',
};
const _ACTION_LABELS = {
  smartdc: 'проверка',
  elaborate: 'углубляю',
  think_toward: 'генерирую',
  collapse: 'объединяю',
  compare: 'сравниваю',
  pump: 'ищу мост',
  stable: 'готово',
  ask: 'спрашиваю',
  synthesize: 'синтез',
  none: '—',
};
const _ORIGIN_LABELS = {
  '1_rest': '◌ покой',
  '1_held': '● в работе',
};

// ── Chip popover: клик по чипу → объяснение + все sibling-состояния ───
// UX-мотив: «исследует» (horizon state), «нейтральное» (Voronoi region),
// «покой» (state_origin), «overload» (activity zone) — 4 разных оси без
// подсказки что вообще может быть. Popup показывает что этот тип
// значит + список всех возможных вариантов с описаниями.

const _HORIZON_STATE_INFO = {
  exploration:       {label: 'исследует', desc: 'Низкая precision, широкий кону с — ищем варианты'},
  execution:         {label: 'фокус',     desc: 'Высокая precision, узкий конус — идём к цели'},
  recovery:          {label: 'восстанавливается', desc: 'NE низкий, DA дрейфует — паузa'},
  integration:       {label: 'собирает',  desc: 'Верифицируем соединения между нодами'},
  stabilize:         {label: 'стабилизация', desc: 'Насыщение — удерживаем достигнутое'},
  conflict:          {label: 'конфликт',  desc: 'Противоречия в графе — требуют разрешения'},
  protective_freeze: {label: 'защитный режим', desc: 'Много отказов — переход в режим охраны'},
  shift:             {label: 'сдвиг',     desc: 'Переход между режимами'},
};

const _ORIGIN_INFO = {
  '1_rest': {label: '◌ покой',    desc: 'Система в фоне, DMN может бродить по графу'},
  '1_held': {label: '● в работе', desc: 'Активный запрос юзера — Horizon держит фокус'},
};

const _NAMED_STATE_INFO = {
  flow:       {label: '🌊 поток',       desc: 'Оптимум: активность ↔ вовлечённость'},
  curiosity:  {label: '🧭 любопытство', desc: 'Ищу новое, низкая усталость'},
  stress:     {label: '⚠ стресс',       desc: 'NE высокий, устойчивость падает'},
  burnout:    {label: '🔥 выгорание',   desc: 'Высокое burnout + низкий DA'},
  apathy:     {label: '💤 апатия',      desc: 'Низкие DA + активность + resolve'},
  meditation: {label: '🧘 медитация',   desc: 'Низкая активность, высокая устойчивость'},
  excitement: {label: '✨ возбуждение', desc: 'Высокая активность + positive'},
  frustration:{label: '😤 раздражение', desc: 'Частые rejects, NE растёт'},
  calm:       {label: '😊 покой',       desc: 'Стабильно, нейтральная валентность'},
  neutral:    {label: '😐 нейтральное', desc: 'Default / недостаточно сигнала'},
};

const _ACTIVITY_ZONE_INFO = {
  recovery:    {label: '🟢 восстановление', desc: 'HRV ok + движения нет — здоровая пауза'},
  stress_rest: {label: '🟡 стресс в покое', desc: 'Низкий HRV при неподвижности — тревога'},
  healthy_load:{label: '🔵 здоровая нагрузка', desc: 'HRV ok + движение — продуктивная активность'},
  overload:    {label: '🔴 перегрузка',     desc: 'Низкий HRV + высокая активность — риск'},
};

let _chipPopupCurrentEl = null;

function _chipPopupClose() {
  const pop = document.getElementById('chip-info-popup');
  if (pop) pop.remove();
  _chipPopupCurrentEl = null;
  document.removeEventListener('click', _chipPopupClickOutside, true);
  document.removeEventListener('keydown', _chipPopupEsc, true);
}
function _chipPopupClickOutside(e) {
  const pop = document.getElementById('chip-info-popup');
  if (!pop) return;
  if (pop.contains(e.target) || (_chipPopupCurrentEl && _chipPopupCurrentEl.contains(e.target))) return;
  _chipPopupClose();
}
function _chipPopupEsc(e) { if (e.key === 'Escape') _chipPopupClose(); }

function _showChipInfo(anchor, title, items, currentKey, extraSection) {
  _chipPopupClose();
  _chipPopupCurrentEl = anchor;
  const pop = document.createElement('div');
  pop.id = 'chip-info-popup';
  pop.className = 'chip-info-popup';
  const entries = Object.entries(items).map(([k, info]) => {
    const isCurr = k === currentKey;
    return `<li class="${isCurr ? 'current' : ''}">
      <span class="chip-info-label">${_esc(info.label)}</span>
      <span class="chip-info-desc">${_esc(info.desc)}</span>
    </li>`;
  }).join('');
  pop.innerHTML = `
    <div class="chip-info-title">${_esc(title)}</div>
    <ul class="chip-info-list">${entries}</ul>
    ${extraSection || ''}
    <div class="chip-info-hint">Esc или клик вне — закрыть</div>`;
  document.body.appendChild(pop);
  // Position под anchor
  const r = anchor.getBoundingClientRect();
  pop.style.top = (r.bottom + window.scrollY + 4) + 'px';
  const left = Math.min(r.left + window.scrollX, window.innerWidth - 320);
  pop.style.left = Math.max(8, left) + 'px';
  setTimeout(() => {
    document.addEventListener('click', _chipPopupClickOutside, true);
    document.addEventListener('keydown', _chipPopupEsc, true);
  }, 10);
}

async function chipInfoHorizonState(el) {
  // В дополнение к 8 horizon states показываем 14 thinking-mode'ов (graph modes)
  let modesHtml = '';
  try {
    const modes = await (await fetch('/modes')).json();
    const lis = modes.map(m => `<li><span class="chip-info-label">${_esc(m.name || m.id)}</span>
      <span class="chip-info-desc">${_esc(m.intro || '')}</span></li>`).join('');
    modesHtml = `<div class="chip-info-title" style="margin-top:10px">Thinking modes (14)</div>
      <ul class="chip-info-list">${lis}</ul>`;
  } catch(e) {}
  const curKey = (el.dataset.stateKey || '').trim();
  _showChipInfo(el, 'Horizon state (внутренний режим)', _HORIZON_STATE_INFO, curKey, modesHtml);
}

function chipInfoOrigin(el) {
  const curKey = (el.dataset.stateKey || '').trim();
  _showChipInfo(el, 'State origin (тонус системы)', _ORIGIN_INFO, curKey);
}

function chipInfoNamedState(el) {
  const curKey = (el.dataset.stateKey || '').trim();
  _showChipInfo(el, 'Named state (Voronoi регион юзера)', _NAMED_STATE_INFO, curKey);
}

function chipInfoActivityZone(el) {
  const curKey = (el.dataset.stateKey || '').trim();
  _showChipInfo(el, 'Activity zone (HRV × движение)', _ACTIVITY_ZONE_INFO, curKey);
}

// RU descriptions для 4F + syndromes — rich tooltips on hover.
const _4F_RU_INFO = {
  fight: {
    label: 'Fight — пробить силой',
    desc: 'Реакция: сосредоточиться, давить через сопротивление, закрыть задачу несмотря на сигналы усталости. Под капотом: внутренние predictions переоценены — система игнорирует sensory feedback. Что Baddle сделает: сохранит focused тон, suggest deep_work (не дробит задачу).',
  },
  flight: {
    label: 'Flight — переключиться',
    desc: 'Реакция: уйти от текущей боли в другой контекст, бросить task, сменить категорию. Под капотом: sensory precision доминирует над внутренней. Что Baddle сделает: легитимизирует переключение, suggest motor activity (отдых через смену контура).',
  },
  freeze: {
    label: 'Freeze — застыть',
    desc: 'Реакция: возвращаться к task снова и снова без прогресса, идеи теряют чёткость, действие не запускается. Под капотом: precision collapse — нет ясного winner среди predictions. Что Baddle сделает: gentle тон, suggest decompose до микро-шага ≤2 минут.',
  },
  fawn: {
    label: 'Fawn — соглашаться',
    desc: 'Реакция: брать дополнительные задачи помочь другим, accept все suggestions immediately, переписывать свои планы под чужие. Под капотом: external/social precision overrides own predictions. Что Baddle сделает: neutral тон, suggest maintain (вернуть фокус на свои приоритеты, не offering compliance).',
  },
};

const _SYNDROME_RU_INFO = {
  hyperarousal: {
    label: 'Hyperarousal — разгон',
    desc: 'Сдвиг параметров ближе к hyperarousal cluster: высокий NE + растущая ACh-пластичность + неустойчивая precision. Признаки: частые переключения, сложно удержать длинный блок. Что помогает: короткие сессии 25-45мин с явными переключениями, notification batching.',
  },
  sensory_lock: {
    label: 'Sensory-lock — залипание',
    desc: 'Сдвиг к sensory-lock cluster: узкая aperture + низкая GABA + высокая ACh. Признаки: один контекст подолгу, плохая переносимость переключений. Что помогает: длинные блоки в одном контексте, минимум switching.',
  },
  internal_dominance: {
    label: 'Internal-precision — внутреннее доминирует',
    desc: 'Сдвиг: внутренние predictions переоценены относительно sensory. Признаки: уверенность в моделях которые расходятся с реальностью. Что помогает: reality-grounding tools — записывай predictions vs outcomes ежедневно.',
  },
  flat_precision: {
    label: 'Flat-precision — всё одинаково',
    desc: 'Сдвиг: precision collapsed на всех axes. Признаки: ничего не выделяется как важное, апатия. Что помогает: behavioral activation — крошечные действия без оценки результата.',
  },
  attention_fragmentation: {
    label: 'Attention-fragmentation — DMN перетягивает',
    desc: 'СДВГ-like signature: сложно переключиться **в фокус** из default mode (mind-wandering). DMN drift доминирует над TPN (task-positive). Под капотом: высокая ACh-пластичность без anchor + неустойчивая aperture + низкая GABA. Что помогает: внешние якоря (явные context boundaries), single-task blocks с timer, accept DMN drift в коротких блоках вместо борьбы с ним. **Note:** точное detection требует time-in-DMN-vs-TPN observable (deferred — roadmap).',
  },
  novelty_alarm: {
    label: 'Novelty-alarm — реакция на неизвестность',
    desc: 'ПТСР-like signature: сильная реакция на любую новую/неизвестную ситуацию. Baseline NE elevated, amplified surprise spike + slow recovery после triggers. Что помогает: predictability buffer — явные ритуалы перед unknown events, explicit pre-warm (предварительный обзор), recovery windows после exposure. **Note:** точное detection требует surprise-amplitude-at-novel + recovery time observables (deferred — roadmap).',
  },
};

const _PRECISION_GENERAL_HELP = (
  'Stress profile показывает где параметры твоей системы сдвинуты. ' +
  '4F — типичные реакции на стресс. Syndrome — направления сдвига. ' +
  'Это **observation tool** — не диагноз. Текст всегда «у тебя сдвиг по X», никогда «у тебя X».'
);

// Precision profile popover (4F + syndrome anchors). Server-fetched —
// показывает personal nearest anchor + proximities + behavior counts.
async function chipInfoPrecisionProfile(el) {
  _chipPopupClose();
  _chipPopupCurrentEl = el;
  const pop = document.createElement('div');
  pop.id = 'chip-info-popup';
  pop.className = 'chip-info-popup';
  pop.innerHTML = '<div class="chip-info-title">🎯 Stress profile</div><div style="padding:10px">загрузка…</div>';
  document.body.appendChild(pop);
  const r = el.getBoundingClientRect();
  pop.style.top = (r.bottom + window.scrollY + 4) + 'px';
  pop.style.left = Math.max(8, Math.min(r.left + window.scrollX, window.innerWidth - 380)) + 'px';
  setTimeout(() => {
    document.addEventListener('click', _chipPopupClickOutside, true);
    document.addEventListener('keydown', _chipPopupEsc, true);
  }, 10);
  await _renderPrecisionPopover(pop);
}

async function _renderPrecisionPopover(pop) {
  try {
    const data = await fetch('/precision/profile').then(r => r.json());
    if (!data.ok) {
      pop.innerHTML = '<div class="chip-info-title">🎯 Stress profile</div><div style="padding:10px">нет данных</div>';
      return;
    }
    const nearest = data.nearest || {};
    const f4 = data['4f_anchor_proximities'] || {};
    const f4b = data['4f_behavior'] || {};
    const samples = data.behavior_samples || 0;
    const dominant = data['4f_dominant'] || '';

    const f4Bar = (key, emoji, label) => {
      const anchorP = (f4[key] || 0) * 100;
      const behaviorP = (f4b[key] || 0) * 100;
      const isDom = key === dominant;
      const info = _4F_RU_INFO[key] || {};
      const tip = `${info.label || label}\n\n${info.desc || ''}\n\nИз chem-state: ${anchorP.toFixed(0)}%${samples >= 5 ? `\nИз behavior: ${behaviorP.toFixed(0)}%` : ''}`;
      return `<div class="precision-4f-row${isDom ? ' dominant' : ''}" title="${_esc(tip)}">
        <span class="precision-4f-label">${emoji} ${label}</span>
        <div class="precision-4f-bar-wrap">
          <div class="precision-4f-bar anchor" style="width:${anchorP.toFixed(0)}%"></div>
          ${samples >= 5 ? `<div class="precision-4f-bar behavior" style="width:${behaviorP.toFixed(0)}%"></div>` : ''}
        </div>
        <span class="precision-4f-pct">${anchorP.toFixed(0)}%</span>
      </div>`;
    };

    const allProx = data.proximities || {};
    const sigAnchors = (data.anchors || []).filter(a => a.category === 'signature');
    const sigRows = sigAnchors.map(a => {
      const p = (allProx[a.key] || 0) * 100;
      const info = _SYNDROME_RU_INFO[a.key] || {};
      const tip = `${info.label || a.label}\n\n${info.desc || a.advice || ''}\n\nProximity: ${p.toFixed(0)}%`;
      return `<div class="precision-sig-row" title="${_esc(tip)}">
        <span>${a.emoji} ${_esc(a.label)}</span>
        <span class="precision-sig-pct">${p.toFixed(0)}%</span>
      </div>`;
    }).join('');

    // Onboarding form when no behavior accumulated yet
    const onboardingHtml = samples === 0 ? `
      <div class="precision-onboarding">
        <div class="precision-onb-title">📝 Расскажи как ты обычно реагируешь</div>
        <div class="precision-onb-q">Когда подходит deadline и стресс растёт — что обычно делаешь?</div>
        <div class="precision-onb-options">
          <button onclick="precisionOnboardingPick('fight')"  title="${_esc(_4F_RU_INFO.fight.desc)}">💪 Сосредотачиваюсь и пробиваю силой</button>
          <button onclick="precisionOnboardingPick('flight')" title="${_esc(_4F_RU_INFO.flight.desc)}">🚪 Переключаюсь на что-то другое</button>
          <button onclick="precisionOnboardingPick('freeze')" title="${_esc(_4F_RU_INFO.freeze.desc)}">🌱 Залипаю, не могу запустить</button>
          <button onclick="precisionOnboardingPick('fawn')"   title="${_esc(_4F_RU_INFO.fawn.desc)}">🛡 Беру доп. задачи помочь</button>
        </div>
        <div class="precision-onb-hint">Это seed — потом реальные действия скорректируют.</div>
      </div>
    ` : '';

    const samplesText = samples >= 5
      ? '<span class="precision-bage-ok">behavior posterior активен</span>'
      : samples > 0
        ? `<span class="precision-bage-pending">прогресс ${samples}/5</span>`
        : '<span class="precision-bage-pending">behavior pending</span>';

    // Primary view: 4 scales (spectra с двумя полюсами). User position
    // на каждой [-1, +1]; balanced=|pos|<0.3. Replaces flat anchor list
    // как primary visualization.
    const scales = data.scales || [];
    const scalesHtml = scales.map(s => {
      const pct = ((s.position + 1) / 2 * 100).toFixed(0);  // [-1,+1] → [0,100]
      const balanced = s.balanced;
      const tipBalanced = balanced
        ? `${s.label}: позиция ${(s.position * 100).toFixed(0)}% — в балансе. ${_esc(s.advice)}`
        : `${s.label}: сдвиг ${(s.position * 100).toFixed(0)}% к ${s.dominant_side === 'right' ? s.right.label : s.left.label}. ${_esc(s.advice)}`;
      return `<div class="precision-scale-row${balanced ? ' balanced' : ''}" title="${_esc(tipBalanced)}">
        <div class="precision-scale-label">${_esc(s.label)}</div>
        <div class="precision-scale-axis">
          <span class="precision-scale-pole left" title="${_esc(s.left.label + '\n\n' + s.left.advice)}">${_esc(s.left.emoji)} ${_esc(s.left.label)}</span>
          <div class="precision-scale-track">
            <div class="precision-scale-mid"></div>
            <div class="precision-scale-indicator${balanced ? ' balanced' : ''}" style="left:${pct}%"></div>
          </div>
          <span class="precision-scale-pole right" title="${_esc(s.right.label + '\n\n' + s.right.advice)}">${_esc(s.right.label)} ${_esc(s.right.emoji)}</span>
        </div>
      </div>`;
    }).join('');

    // Anchor detail — collapsible debug view (Friston-anchor data behind scales)
    const anchorDetailHtml = `
      <details class="precision-detail">
        <summary>Детали (4F + syndrome anchors)</summary>
        <div class="chip-info-section-title">4F responses · ${samplesText}</div>
        ${f4Bar('fight',  '💪', 'Fight (сила)')}
        ${f4Bar('flight', '🚪', 'Flight (побег)')}
        ${f4Bar('freeze', '🌱', 'Freeze (ступор)')}
        ${f4Bar('fawn',   '🛡', 'Fawn (согласие)')}
        <div class="chip-info-section-title">Syndrome shifts</div>
        ${sigRows || '<div style="font-size:10px;color:#71717a;padding:4px 8px">—</div>'}
      </details>`;

    pop.innerHTML = `
      <div class="chip-info-title" title="${_esc(_PRECISION_GENERAL_HELP)}">🎯 Stress profile <span style="font-size:10px;color:#71717a;font-weight:normal">(наведи для пояснений)</span></div>
      <div class="precision-nearest" title="${_esc((nearest.advice || '') + '\n\nЭто ближайший anchor к твоему текущему chem-state. Не диагноз — observation tool.')}">
        <div class="precision-nearest-label">${_esc(nearest.emoji || '•')} ${_esc(nearest.label || '')}</div>
        <div class="precision-nearest-advice">${_esc(nearest.advice || '')}</div>
      </div>
      ${onboardingHtml}
      <div class="chip-info-section-title" title="4 шкалы между крайностями. Indicator показывает баланс — слева/справа/посередине. Hover — что значит каждая крайность + advice.">Шкалы баланса</div>
      ${scalesHtml}
      ${anchorDetailHtml}
      <div class="chip-info-hint">indicator = твоя позиция · по краям полюса · 0 = баланс · Esc закрыть</div>
    `;
  } catch (e) {
    pop.innerHTML = '<div class="chip-info-title">🎯 Stress profile</div><div style="padding:10px">ошибка загрузки</div>';
  }
}

async function precisionOnboardingPick(label) {
  try {
    await fetch('/precision/onboarding', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({label, count: 5}),
    });
    // Re-render popover with updated state
    const pop = document.getElementById('chip-info-popup');
    if (pop) await _renderPrecisionPopover(pop);
  } catch (e) { /* silent */ }
}

async function assistPollNeurochem() {
  if (!_neurochemPolling) return;
  try {
    const r = await fetch('/assist/state');
    const d = await r.json();
    _updateNeurochemPanel(d);
    _updateLmBadge(d.api_health);
  } catch(e) { /* silent */ }
  // Подтягиваем фоновый статус (DMN + heartbeat) — реже, только если dashboard открыт
  if (_baddleSub === 'dashboard') {
    _refreshBackgroundStatus();
  }
  // Also refresh timeline when open (cheaper than fetching /graph/self every time)
  if (_timelineOpen) _refreshTimeline();
  setTimeout(assistPollNeurochem, 3000);
}

async function _refreshBackgroundStatus() {
  try {
    const r = await fetch('/loop/status');
    const st = await r.json();
    const dashBG = document.getElementById('dash-background');
    const dashDMN = document.getElementById('dash-dmn');
    if (!dashBG || !dashDMN) return;

    const dmn = st.dmn || {};
    const hbAge = st.last_heartbeat ? (Date.now()/1000 - st.last_heartbeat) : null;
    const dmnAge = st.last_dmn ? (Date.now()/1000 - st.last_dmn) : null;

    // Main value: DMN status
    if (dmn.eligible_now) {
      dashBG.textContent = 'DMN ready';
      dashBG.style.color = '#10b981';
    } else if (dmnAge !== null && dmnAge < 300) {
      dashBG.textContent = `DMN бодрствовал ${Math.round(dmnAge)}с назад`;
      dashBG.style.color = '#818cf8';
    } else {
      dashBG.textContent = 'DMN ждёт';
      dashBG.style.color = '#a1a1aa';
    }

    // Sub: heartbeat + blocked reason (technical → user-friendly)
    const hb = hbAge !== null ? `heartbeat ${Math.round(hbAge/60)}м назад` : 'heartbeat —';
    const blockedRaw = dmn.blocked_by ? dmn.blocked_by.split(' (')[0] : '';
    const _BLOCK_MAP = {
      'DMN_INTERVAL not elapsed': 'ждёт интервал',
      'PROTECTIVE_FREEZE': 'защитный режим',
      'NE too high': 'возбуждён',
      'user active recently': 'ты был недавно активен',
    };
    const blockedHuman = blockedRaw ? (_BLOCK_MAP[blockedRaw] || blockedRaw) : 'готов';
    dashDMN.textContent = `${hb} · ${blockedHuman}`;
  } catch(e) { /* silent */ }
}

function _updateLmBadge(health) {
  const el = document.getElementById('assist-lm-status');
  if (!el || !health) return;
  const st = health.status;
  el.classList.remove('lm-ok','lm-degraded','lm-offline');
  if (st === 'ok') {
    // Показываем короткое «LM ok» только если раньше был offline/degraded
    if (el.dataset.prev && el.dataset.prev !== 'ok') {
      el.classList.add('lm-ok');
      el.textContent = 'LM ok';
      el.style.display = '';
      setTimeout(() => { if (el.classList.contains('lm-ok')) el.style.display = 'none'; }, 3000);
    } else {
      el.style.display = 'none';
    }
  } else if (st === 'degraded') {
    el.classList.add('lm-degraded');
    el.textContent = `LM degraded (${health.consecutive_failures} fails)`;
    el.title = health.last_error || '';
    el.style.display = '';
  } else if (st === 'offline') {
    el.classList.add('lm-offline');
    el.textContent = '⚠ LM offline';
    el.title = health.last_error || '';
    el.style.display = '';
  } else {
    el.style.display = 'none';
  }
  el.dataset.prev = st;
}

function assistStartNeurochemPolling() {
  if (_neurochemPolling) return;
  _neurochemPolling = true;
  assistPollNeurochem();
}

function _updateNeurochemPanel(metrics) {
  if (!metrics) return;
  const neuro = metrics.neurochem || {};
  const serotonin = neuro.serotonin_hysteresis || 0;
  const norepi    = neuro.norepinephrine_aperture || 0;
  const dopamine  = neuro.dopamine_gain || 0;
  const burnout   = neuro.burnout || 0;

  const setBar = (fillId, valId, value, isBurnout) => {
    const fill = document.getElementById(fillId);
    const val = document.getElementById(valId);
    if (!fill || !val) return;
    const v = typeof value === 'number' ? value : 0;
    fill.style.width = (v * 100).toFixed(0) + '%';
    val.textContent = v.toFixed(2);
    if (isBurnout && v > 0.15) {
      fill.style.background = '#dc2626';  // darker red when over freeze threshold
    }
  };
  setBar('neuro-s-fill',    'neuro-s-val',    serotonin);
  setBar('neuro-ne-fill',   'neuro-ne-val',   norepi);
  setBar('neuro-da-fill',   'neuro-da-val',   dopamine);
  setBar('neuro-burn-fill', 'neuro-burn-val', burnout, true);

  // User-side (symbiosis mirror) — same bars, different source
  const user = metrics.user_state || {};
  setBar('user-da-fill',   'user-da-val',   user.dopamine_gain || 0);
  setBar('user-s-fill',    'user-s-val',    user.serotonin_hysteresis || 0);
  setBar('user-ne-fill',   'user-ne-val',   user.norepinephrine_aperture || 0);
  setBar('user-burn-fill', 'user-burn-val', user.burnout || 0);
  // Agency — 5-я ось (OQ #2), собираем данные пока НЕ в sync_error vector.
  // Default 0.5 = нет данных (planned=0 → не обновлялось).
  setBar('user-agency-fill', 'user-agency-val', typeof user.agency === 'number' ? user.agency : 0.5);

  // Phase D: balance() — резонансный скаляр (DA·NE·ACh)/(5HT·GABA).
  // Corridor [0.5, 1.5] = green; [0.3, 0.5] | [1.5, 2.0] = yellow; иначе red.
  const _balanceColor = (v) => {
    if (v == null || isNaN(v)) return '';
    if (v >= 0.5 && v <= 1.5) return 'green';
    if ((v >= 0.3 && v < 0.5) || (v > 1.5 && v <= 2.0)) return 'yellow';
    return 'red';
  };
  const _setBalanceCell = (valId, cellId, v) => {
    const valEl = document.getElementById(valId);
    const cellEl = document.getElementById(cellId);
    if (!valEl || !cellEl) return;
    if (typeof v !== 'number' || isNaN(v)) {
      valEl.textContent = '—';
      cellEl.classList.remove('green', 'yellow', 'red');
      return;
    }
    valEl.textContent = v.toFixed(2);
    cellEl.classList.remove('green', 'yellow', 'red');
    cellEl.classList.add(_balanceColor(v));
  };
  _setBalanceCell('balance-user-val', 'balance-user',
                   typeof user.balance === 'number' ? user.balance : null);
  _setBalanceCell('balance-system-val', 'balance-system',
                   typeof neuro.balance === 'number' ? neuro.balance : null);

  // Counter-wave bit (Правило 7): R = passive resonance, C = active
  // counter-wave generation (резонатор компенсирует desync >0.15).
  const _setBalanceMode = (id, m) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.remove('r', 'c');
    if (m === 'R' || m === 'C') {
      el.textContent = m;
      el.classList.add(m.toLowerCase());
    } else {
      el.textContent = '';
    }
  };
  _setBalanceMode('balance-user-mode', user.mode);
  _setBalanceMode('balance-system-mode', neuro.mode);

  // Sync indicator: единственная установка — в #dash-sync-regime/#dash-sync-error
  // (ниже, в "Dashboard status strip" блоке). Старый sync-divider удалён.

  // Dopamine phasic arrow (legacy — new dopamine is single scalar, so always hidden)
  const phasicEl = document.getElementById('neuro-da-phasic');
  if (phasicEl) phasicEl.style.display = 'none';

  // Mode badge + freeze animation
  const modeEl = document.getElementById('neuro-mode');
  if (modeEl) {
    const state = metrics.state || 'exploration';
    modeEl.textContent = _MODE_LABELS[state] || state;
    modeEl.title = 'Horizon state: ' + state + ' — клик для полного списка';
    modeEl.dataset.stateKey = state;
    modeEl.classList.toggle('freeze', state === 'protective_freeze');
  }

  // State origin badge
  const originEl = document.getElementById('neuro-origin');
  if (originEl) {
    const origin = neuro.state_origin || '1_rest';
    originEl.textContent = _ORIGIN_LABELS[origin] || origin;
    originEl.title = 'state_origin: ' + origin + ' — клик для описания';
    originEl.dataset.stateKey = origin;
  }

  // Named user-state badge (8-region РГК-карта по chem profile)
  const namedEl = document.getElementById('neuro-user-named');
  if (namedEl && metrics.user_state && metrics.user_state.named_state) {
    const ns = metrics.user_state.named_state;
    // Backend (user_state_map.py) даёт emoji в response напрямую.
    // Fallback на ◯ если key неизвестен (legacy snapshot).
    const em = ns.emoji || '◯';
    namedEl.textContent = `${em} ${(ns.label || ns.key).toLowerCase()}`;
    namedEl.title = (ns.advice || ns.key) + ' — клик для списка всех регионов';
    namedEl.dataset.stateKey = ns.key || 'flow';
  }

  // Sync block в Сihн-card (regime + sync%). Раньше был дубль также в neuro-divider
  // и в status-strip; теперь — единственное место. named_state/horizon показаны
  // в чипах ТЫ-card / BADDLE-card (live-обновляются ниже).
  try {
    const regime = metrics.sync_regime || '—';
    const syncErr = metrics.sync_error;
    const dashSR = document.getElementById('dash-sync-regime');
    const dashSE = document.getElementById('dash-sync-error');
    if (dashSR) dashSR.textContent = regime.toUpperCase();
    if (dashSE) dashSE.textContent = (syncErr !== undefined && syncErr !== null)
      ? `sync ${Math.round((1 - Math.min(1, syncErr)) * 100)}% · err ${syncErr.toFixed(2)}`
      : 'sync —';
    // Per-axis sync radar (W16.1) — pentagon с 5 chem-осями, площадь ∝ desync.
    _renderAxisRadar(metrics.sync_error_wave);
  } catch(e) {}

  // Activity zone badge (HRV × activity — 4 зоны)
  const zoneEl = document.getElementById('neuro-activity-zone');
  if (zoneEl) {
    const az = metrics.user_state?.activity_zone;
    if (az && az.key) {
      zoneEl.style.display = 'inline-block';
      zoneEl.textContent = `${az.emoji || ''} ${(az.label || az.key).toLowerCase()}`;
      zoneEl.title = (az.advice || az.key) + ' — клик для 4 зон';
      zoneEl.dataset.stateKey = az.key;
      zoneEl.className = 'neuro-zone-badge clickable-chip zone-' + az.key;
    } else {
      // HRV не запущен или нет зоны — прячем badge
      zoneEl.style.display = 'none';
    }
  }

  // Camera mode badge + button
  const camBadge = document.getElementById('neuro-camera');
  const camBtn = document.getElementById('neuro-camera-btn');
  const camOn = !!metrics.llm_disabled;
  if (camBadge) camBadge.style.display = camOn ? 'inline-block' : 'none';
  if (camBtn) camBtn.classList.toggle('active', camOn);
  _lastCameraState = camOn;

  // Refresh outcome dashboard if open
  if (_outcomeOpen) _refreshOutcome();
}

function _updateNeurochemAction(action, reason) {
  const el = document.getElementById('neuro-action');
  if (!el) return;
  if (!action || action === 'idle' || action === 'none') {
    el.style.display = 'none';
    return;
  }
  el.style.display = 'inline-block';
  el.textContent = _ACTION_LABELS[action] || action;
  el.title = reason || ('action: ' + action);
}

// Timeline toggle + render (FE-2)
let _timelineOpen = false;

async function assistToggleTimeline() {
  const panel = document.getElementById('neuro-timeline');
  const btn = document.getElementById('neuro-timeline-btn');
  if (!panel) return;
  _timelineOpen = panel.style.display === 'none';
  panel.style.display = _timelineOpen ? 'block' : 'none';
  if (btn) btn.classList.toggle('active', _timelineOpen);
  if (_timelineOpen) await _refreshTimeline();
}

async function _refreshTimeline() {
  try {
    const r = await fetch('/graph/self?limit=20&tail=true');
    const d = await r.json();
    const list = document.getElementById('neuro-timeline-list');
    const count = document.getElementById('neuro-timeline-count');
    if (count) count.textContent = d.total || 0;
    if (!list) return;
    if (!d.entries || !d.entries.length) {
      list.innerHTML = '<div style="color:#52525b;font-size:11px">No actions yet — start the chat or Run.</div>';
      return;
    }
    list.innerHTML = d.entries.reverse().map(e => {
      const t = (e.timestamp || '').substring(11, 19);
      const originRaw = e.state_origin || '1_rest';
      const originLabel = originRaw === '1_held' ? '● работа' : '◌ покой';
      const actionLabel = _ACTION_LABELS[e.action] || (e.action || '?');
      const reason = (e.reason || '').substring(0, 60);
      // Дополнительные классы для цветового мазка (state_origin + action)
      const originCls = originRaw === '1_held' ? 'origin-held' : 'origin-rest';
      const actionCls = e.action === 'ask' ? 'action-ask'
                      : e.action === 'stable' ? 'action-stable' : '';
      return `<div class="neuro-timeline-item ${originCls} ${actionCls}" title="${_esc(e.action)} · ${_esc(originRaw)}">
        <span class="neuro-timeline-time">${t}</span>
        <span class="neuro-timeline-action">${_esc(actionLabel)}</span>
        <span class="neuro-timeline-origin ${originRaw === '1_held' ? 'held' : ''}">${originLabel}</span>
        <span class="neuro-timeline-reason">${_esc(reason)}</span>
      </div>`;
    }).join('');
  } catch(e) { /* silent */ }
}

async function assistToggleCamera() {
  const next = !_lastCameraState;
  try {
    await fetch('/assist/camera', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ enabled: next })
    });
    _lastCameraState = next;
    // Immediate refresh
    fetch('/assist/state').then(r => r.json()).then(_updateNeurochemPanel).catch(()=>{});
  } catch(e) {
    console.warn('[camera] toggle failed:', e);
  }
}

// ── Status refresh ─────────────────────────────────────────────────────

async function assistRefreshStatus() {
  try {
    const r = await fetch('/assist/status');
    const d = await r.json();
    if (d.capacity) _assistCapacity = d.capacity;
    if (d.hrv !== undefined) _assistHRV = d.hrv;
    assistUpdateHeader();
  } catch(e) {}
}
