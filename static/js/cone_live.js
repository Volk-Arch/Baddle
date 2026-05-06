// Cone live-renderer — каскад зеркал: ТЫ ↔ BADDLE side-by-side.
// Three targets:
//   #baddle-cone-svg + #baddle-cone-label                — mini-viz в Baddle header
//   #dash-cone-svg + #dash-cone-state + sub              — Baddle конус в dashboard
//   #dash-user-cone-svg + #dash-user-cone-state          — User конус в dashboard
//
// Poll /assist/state каждые 700мс → tween текущих значений к целевым через
// requestAnimationFrame.
//
// Baddle side (precision-driven): precision → (halfAngle + length) плавно;
// pump → плавно раздвигаем apex'ы от центра к краям (single → dual);
// thinking !== idle → CSS pulse на wrapper; bridge-found → overlap-зона.
//
// User side (aperture+frequency-driven): NE aperture → halfAngle (узкий
// laser-focus / широкий explore); frequency_regime → длина horizon
// (long_wave → длинный, short_wave → короткий); named_state → цвет.
// Single cone always — у user нет cognitive_loop dual modes.

(function() {
  const NS = 'http://www.w3.org/2000/svg';

  // ── Baddle target/cur ────────────────────────────────────────────────
  const target = {
    precision: 0.5,
    state: 'exploration',
    thinking: 'idle',
    pumpT: 0,          // 0..1 — сила раздвижения apex'ов (single=0, dual=1)
    freeze: false,
    gamma: 1.0,
    syncRegime: null,
    syncErr: 0.5,      // sync_error для resonance overlap visualization
  };
  const cur = { ...target };

  // ── User target/cur (каскад зеркал, левая сторона) ──────────────────
  const targetUser = {
    aperture: 0.5,    // NE — ширина внимания (0..1)
    frequency: 0.5,   // derived из frequency_regime → длина horizon (0..1)
    state: 'stable',  // named_state.key (РГК-карта 8 регионов)
    label: '—',       // named_state.label с emoji
    gamma: 1.0,       // user balance() — модулирует apex glow
    freeze: false,    // burnout > 0.7 → визуальный freeze
    valence: 0.0,     // -1..1 — orientation: + смотрит вверх, − ниже
  };
  const curUser = { ...targetUser };

  // frequency_regime → length factor (0..1, scales horizon depth).
  const FREQUENCY_LENGTH = {
    long_wave: 0.9,
    mixed:     0.6,
    flat:      0.5,
    short_wave: 0.25,
  };

  const STATE_COLORS = {
    exploration:       { stroke: '#818cf8', fill: 'rgba(129,140,248,0.18)' },
    execution:         { stroke: '#10b981', fill: 'rgba(16,185,129,0.18)' },
    recovery:          { stroke: '#f59e0b', fill: 'rgba(245,158,11,0.18)' },
    integration:       { stroke: '#a78bfa', fill: 'rgba(167,139,250,0.18)' },
    stabilize:         { stroke: '#06b6d4', fill: 'rgba(6,182,212,0.18)' },
    conflict:          { stroke: '#ef4444', fill: 'rgba(239,68,68,0.22)' },
    protective_freeze: { stroke: '#dc2626', fill: 'rgba(220,38,38,0.32)' },
  };

  // 8 регионов РГК-карты (см. src/substrate/user_state_map.py).
  // Цвет ↔ emoji у каждого региона:
  //   🔵 flow → синий, 🟢 stable → зелёный, 🟠 focus → оранжевый,
  //   🟡 explore → жёлтый, 🔴 overload → красный, ⚫ apathy → серый,
  //   ⚪ burnout → светло-серый, ✨ insight → фиолетовый.
  const USER_STATE_COLORS = {
    flow:     { stroke: '#3b82f6', fill: 'rgba(59,130,246,0.18)' },
    stable:   { stroke: '#10b981', fill: 'rgba(16,185,129,0.16)' },
    focus:    { stroke: '#f59e0b', fill: 'rgba(245,158,11,0.18)' },
    explore:  { stroke: '#fbbf24', fill: 'rgba(251,191,36,0.18)' },
    overload: { stroke: '#ef4444', fill: 'rgba(239,68,68,0.22)' },
    apathy:   { stroke: '#6b7280', fill: 'rgba(107,114,128,0.18)' },
    burnout:  { stroke: '#9ca3af', fill: 'rgba(156,163,175,0.18)' },
    insight:  { stroke: '#a78bfa', fill: 'rgba(167,139,250,0.22)' },
  };

  const STATE_LABELS_RU = {
    exploration:       'исследует',
    execution:         'действует',
    recovery:          'восстановление',
    integration:       'собирает',
    stabilize:         'стабилизирует',
    conflict:          'противоречия',
    protective_freeze: 'защита',
  };

  const THINKING_LABELS_RU = {
    idle:       null,            // не показываем отдельно
    pump:       'ищет мост',
    elaborate:  'углубляет',
    smartdc:    'проверяет',
    scout:      'бродит ночью',
    synthesize: 'собирает итог',
    think:      'думает',
  };

  function mkEl(tag, attrs) {
    const e = document.createElementNS(NS, tag);
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }

  // Конус от apex в направлении (dirX,dirY), длина `length`, половина
  // угла раствора `halfAngleRad`. Возвращает path d-строку треугольника.
  function conePath(apexX, apexY, dirX, dirY, length, halfAngleRad) {
    const baseCx = apexX + dirX * length;
    const baseCy = apexY + dirY * length;
    const px = -dirY, py = dirX;
    const spread = length * Math.tan(halfAngleRad);
    const leftX = baseCx + px * spread, leftY = baseCy + py * spread;
    const rightX = baseCx - px * spread, rightY = baseCy - py * spread;
    return `M${apexX},${apexY} L${leftX},${leftY} L${rightX},${rightY} Z`;
  }

  // Baddle-side shape: precision → (halfAngleDeg, length).
  // Низкая precision = широкий + короткий, высокая = узкий + длинный.
  function shapeFromPrecision(p, maxLength, maxSpread) {
    const halfAngleDeg = 10 + (1 - p) * 42;     // 10°..52°
    const halfAngleRad = halfAngleDeg * Math.PI / 180;
    const tanA = Math.tan(halfAngleRad);
    const wantLength = maxLength * (0.55 + p * 0.37);
    const capByWidth = maxSpread / tanA;
    return { halfAngleRad, length: Math.min(wantLength, capByWidth) };
  }

  // User-side shape: aperture (NE) → halfAngle, frequency → length.
  // Ширина внимания и горизонт развязаны — у юзера это два разных сигнала
  // (NE даёт focus/explore, frequency_regime — длинный/короткий ритм).
  function shapeFromAperture(aperture, frequency, maxLength, maxSpread) {
    const a = Math.max(0, Math.min(1, aperture));
    const f = Math.max(0, Math.min(1, frequency));
    const halfAngleDeg = 8 + a * 44;             // 8°..52°
    const halfAngleRad = halfAngleDeg * Math.PI / 180;
    const tanA = Math.tan(halfAngleRad);
    const wantLength = maxLength * (0.45 + f * 0.45);
    const capByWidth = maxSpread / tanA;
    return { halfAngleRad, length: Math.min(wantLength, capByWidth) };
  }

  function ensureGradient(svg, color, key) {
    const gradId = `cone-grad-${key}-${svg.id || 'x'}`;
    const existing = svg.querySelector(`#${gradId}`);
    if (existing) existing.remove();
    let defs = svg.querySelector('defs');
    if (!defs) { defs = mkEl('defs'); svg.appendChild(defs); }
    const grad = mkEl('linearGradient', {
      id: gradId, gradientUnits: 'objectBoundingBox',
      x1: '0.5', y1: '0', x2: '0.5', y2: '1',
    });
    grad.appendChild(mkEl('stop', {offset: '0%', 'stop-color': color.stroke, 'stop-opacity': '0.9'}));
    grad.appendChild(mkEl('stop', {offset: '50%', 'stop-color': color.stroke, 'stop-opacity': '0.25'}));
    grad.appendChild(mkEl('stop', {offset: '100%', 'stop-color': color.stroke, 'stop-opacity': '0.05'}));
    defs.appendChild(grad);
    return `url(#${gradId})`;
  }

  // src — текущее состояние (cur или curUser); palette — STATE_COLORS
  // или USER_STATE_COLORS; useAperture=true → shape из (aperture, frequency),
  // false → из precision.
  function renderCone(svg, size, src, palette, useAperture) {
    if (!svg) return;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const fallbackKey = Object.keys(palette)[0];
    const color = palette[src.state] || palette[fallbackKey];
    const cx = size / 2, cy = size / 2;
    const pumpT = Math.max(0, Math.min(1, src.pumpT || 0));

    const margin = size * 0.08;
    const innerW = size - 2 * margin;

    const maxLength = innerW * (pumpT > 0.5 ? 0.55 : 0.82);
    const maxSpread = innerW * 0.36;
    const shape = useAperture
      ? shapeFromAperture(src.aperture, src.frequency, maxLength, maxSpread)
      : shapeFromPrecision(src.precision, maxLength, maxSpread);

    const apexDist = innerW * 0.42 * pumpT;
    // Valence orientation (user cone only): positive valence → apex выше
    // (открытая поза, вверх-смотрящий cone); negative → apex ниже
    // (droopy/closed). Subtle ±0.06×size shift, lerped плавно.
    const valShift = useAperture
      ? -(src.valence || 0) * size * 0.06
      : 0;
    const apexY = cy + (1 - pumpT) * (-size * 0.22) + valShift;

    const apex1 = [cx - apexDist, apexY];
    const apex2 = [cx + apexDist, apexY];
    const dirLen = Math.hypot(pumpT, 1 - pumpT) || 1;
    const dir1 = [pumpT / dirLen, (1 - pumpT) / dirLen];
    const dir2 = [-pumpT / dirLen, (1 - pumpT) / dirLen];

    const fillUrl = ensureGradient(svg, color, src.state);

    svg.appendChild(mkEl('path', {
      d: conePath(apex1[0], apex1[1], dir1[0], dir1[1], shape.length, shape.halfAngleRad),
      fill: fillUrl, stroke: color.stroke, 'stroke-width': 1.2,
      'stroke-linejoin': 'round', 'stroke-linecap': 'round',
    }));
    if (pumpT > 0.05) {
      svg.appendChild(mkEl('path', {
        d: conePath(apex2[0], apex2[1], dir2[0], dir2[1], shape.length, shape.halfAngleRad),
        fill: fillUrl, stroke: color.stroke, 'stroke-width': 1.2,
        'stroke-linejoin': 'round', 'stroke-linecap': 'round',
      }));
    }

    const dotR = Math.max(2, Math.min(size * 0.06, 2 + (src.gamma || 1) * 2));
    svg.appendChild(mkEl('circle', {
      cx: apex1[0], cy: apex1[1], r: dotR,
      fill: color.stroke,
      style: `filter: drop-shadow(0 0 ${dotR * 1.5}px ${color.stroke});`,
    }));
    if (pumpT > 0.05) {
      svg.appendChild(mkEl('circle', {
        cx: apex2[0], cy: apex2[1], r: dotR,
        fill: color.stroke,
        style: `filter: drop-shadow(0 0 ${dotR * 1.5}px ${color.stroke});`,
      }));
    }

    if (pumpT > 0.3) {
      const alpha = Math.pow(pumpT, 1.5);
      const overlapR = shape.length * Math.tan(shape.halfAngleRad) * 0.55 * alpha;
      const diamond = mkEl('path', {
        d: `M${cx - overlapR},${cy} L${cx},${cy - overlapR} L${cx + overlapR},${cy} L${cx},${cy + overlapR} Z`,
        fill: `rgba(16,185,129,${0.55 * alpha})`,
        stroke: '#10b981', 'stroke-width': 1.2,
        style: `filter: drop-shadow(0 0 ${6 * alpha}px rgba(16,185,129,0.95));`,
      });
      svg.appendChild(diamond);
    }
  }

  function applyWrapperClasses() {
    // Baddle side: header mini-viz (.baddle-cone-wrap) + dashboard side
    // (.cone-side-baddle). Класс thinking/pump/freeze живёт здесь.
    const baddleWrap = document.querySelector('.baddle-cone-wrap');
    const baddleSide = document.querySelector('.cone-side-baddle');
    const isPumping = cur.pumpT > 0.4;
    [baddleWrap, baddleSide].forEach(w => {
      if (!w) return;
      w.classList.toggle('thinking', cur.thinking && cur.thinking !== 'idle');
      w.classList.toggle('pump', isPumping);
      w.classList.toggle('freeze', cur.freeze);
    });
    const baddleLabel = document.getElementById('baddle-cone-label');
    if (baddleLabel) {
      const tl = THINKING_LABELS_RU[cur.thinking];
      baddleLabel.textContent = tl || STATE_LABELS_RU[cur.state] || cur.state;
    }
    const dashState = document.getElementById('dash-cone-state');
    if (dashState) {
      const tl = THINKING_LABELS_RU[cur.thinking];
      dashState.textContent = tl ? `${tl}…` : (STATE_LABELS_RU[cur.state] || cur.state);
    }
    const dashSub = document.getElementById('dash-cone-sub');
    if (dashSub) {
      dashSub.textContent = `precision ${cur.precision.toFixed(2)} · γ ${cur.gamma.toFixed(2)}`
        + (cur.syncRegime ? ` · sync ${cur.syncRegime}` : '');
    }

    // User side: visual freeze для overload/burnout.
    const userSide = document.querySelector('.cone-side-user');
    if (userSide) {
      userSide.classList.toggle('freeze', curUser.freeze);
    }
    const userState = document.getElementById('dash-user-cone-state');
    if (userState) {
      userState.textContent = curUser.label || curUser.state || '—';
    }

    // Resonance overlap: translate cone-sides по sync_error. Negative gap
    // CSS не поддерживается, поэтому используем translateX:
    //   se=0.0 (perfect resonance) → user→+30, baddle→-30 → cones overlap
    //   se=0.5 → no shift (default gap)
    //   se=1.0 (max dissonance) → user→-30, baddle→+30 → wider apart
    const userSideEl = document.querySelector('.cone-side-user');
    const baddleSideEl = document.querySelector('.cone-side-baddle');
    if (userSideEl && baddleSideEl) {
      const se = Math.max(0, Math.min(1, cur.syncErr || 0.5));
      const offset = (0.5 - se) * 60;  // positive: resonance; negative: dissonance
      userSideEl.style.transform = `translateX(${offset}px)`;
      baddleSideEl.style.transform = `translateX(${-offset}px)`;
    }
  }

  function tickFrame() {
    // Lerp к target — плавная интерполяция на каждом кадре.
    const aSlow = 0.08;
    const aFast = 0.14;
    cur.precision += (target.precision - cur.precision) * aSlow;
    cur.gamma += (target.gamma - cur.gamma) * aSlow;
    cur.pumpT += (target.pumpT - cur.pumpT) * aFast;
    cur.syncErr += (target.syncErr - cur.syncErr) * aSlow;
    cur.state = target.state;
    cur.thinking = target.thinking;
    cur.freeze = target.freeze;
    cur.syncRegime = target.syncRegime;

    // User-side lerp (тот же slow tempo — естественное «дыхание» состояния).
    curUser.aperture += (targetUser.aperture - curUser.aperture) * aSlow;
    curUser.frequency += (targetUser.frequency - curUser.frequency) * aSlow;
    curUser.gamma += (targetUser.gamma - curUser.gamma) * aSlow;
    curUser.valence += (targetUser.valence - curUser.valence) * aSlow;
    curUser.state = targetUser.state;
    curUser.label = targetUser.label;
    curUser.freeze = targetUser.freeze;

    renderCone(document.getElementById('baddle-cone-svg'), 80, cur, STATE_COLORS, false);
    renderCone(document.getElementById('dash-cone-svg'), 200, cur, STATE_COLORS, false);
    renderCone(document.getElementById('dash-user-cone-svg'), 200, curUser, USER_STATE_COLORS, true);
    // В /lab — тот же Baddle конус.
    const labSvg = document.getElementById('graph-cone-viz');
    if (labSvg) {
      if (!labSvg.getAttribute('viewBox')) {
        labSvg.setAttribute('viewBox', '0 0 180 180');
      }
      renderCone(labSvg, 180, cur, STATE_COLORS, false);
    }
    applyWrapperClasses();
    requestAnimationFrame(tickFrame);
  }

  // Adaptive poll: быстрый когда идёт видимая работа, медленный в idle.
  const POLL_FAST_MS = 700;
  const POLL_SLOW_MS = 3000;
  let _pollTimer = null;
  let _pollMode = 'fast';

  function _frequencyToLength(regime) {
    return FREQUENCY_LENGTH[regime] !== undefined ? FREQUENCY_LENGTH[regime] : 0.5;
  }

  async function pollState() {
    let newMode = 'fast';
    try {
      const r = await fetch('/assist/state');
      const d = await r.json();
      target.precision = typeof d.effective_precision === 'number'
        ? d.effective_precision : (d.precision || 0.5);
      target.state = d.state || 'exploration';
      target.gamma = (d.neurochem && d.neurochem.gamma) || d.gamma || 1.0;
      target.syncRegime = d.sync_regime || null;
      target.syncErr = typeof d.sync_error === 'number' ? d.sync_error : 0.5;
      target.freeze = !!(d.neurochem && d.neurochem.freeze_active);
      const t = d.thinking || {};
      target.thinking = t.kind || 'idle';
      const isPump = target.thinking === 'pump' || target.state === 'integration';
      target.pumpT = isPump ? 1 : 0;

      // ── User cone — каскад зеркал. Берём из d.user_state. ──
      const us = d.user_state || {};
      const named = us.named_state || {};
      targetUser.aperture = typeof us.norepinephrine_aperture === 'number'
        ? us.norepinephrine_aperture : 0.5;
      targetUser.frequency = _frequencyToLength(us.frequency_regime);
      targetUser.state = named.key || 'stable';
      targetUser.label = named.label
        ? (named.emoji ? `${named.emoji} ${named.label}` : named.label)
        : '—';
      targetUser.gamma = typeof us.balance === 'number'
        ? Math.max(0.4, Math.min(2.0, us.balance)) : 1.0;
      targetUser.valence = typeof us.valence === 'number'
        ? Math.max(-1, Math.min(1, us.valence)) : 0;
      // Burnout high → визуальный freeze для user-сайда.
      targetUser.freeze = typeof us.burnout === 'number' && us.burnout > 0.7;

      const isActive = target.thinking && target.thinking !== 'idle';
      newMode = (isActive || target.freeze) ? 'fast' : 'slow';
    } catch(e) { /* silent — сервер может дышать */ }

    if (newMode !== _pollMode) {
      _pollMode = newMode;
      if (_pollTimer) clearTimeout(_pollTimer);
      const delay = newMode === 'fast' ? POLL_FAST_MS : POLL_SLOW_MS;
      _pollTimer = setTimeout(pollState, delay);
    } else {
      const delay = newMode === 'fast' ? POLL_FAST_MS : POLL_SLOW_MS;
      _pollTimer = setTimeout(pollState, delay);
    }
  }

  function startConeLive() {
    const hasTarget = document.getElementById('baddle-cone-svg')
                   || document.getElementById('dash-cone-svg')
                   || document.getElementById('dash-user-cone-svg')
                   || document.getElementById('graph-cone-viz');
    if (!hasTarget) return;
    pollState();
    requestAnimationFrame(tickFrame);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', startConeLive);
  } else {
    startConeLive();
  }
})();
