// Cone live-renderer — single Baddle resonator cone.
//
// Под single-resonator companion paradigm: один cone рендерит Baddle's
// resonator state через две facets. Shape берётся от input-driven facet
// (aperture/frequency observations); color от 8-region РГК map
// (named_state); cognitive state и thinking — secondary labels.
//
// Refactored from cascade зеркал dual rendering 2026-05-11 (Wave 5 UI).
// См. docs/wave-paradigm.md § Single resonator architecture.
//
// Render targets:
//   #baddle-cone-svg + #baddle-cone-label       — header mini-viz
//   #dash-cone-svg + #dash-cone-state + sub     — dashboard cone
//   #graph-cone-viz                              — Lab view
//
// Poll /assist/state каждые 700мс → tween к target through requestAnimationFrame.
//
// Baddle dynamics:
//   pump → раздвигаем apex'ы от центра (single → dual cognitive mode)
//   thinking !== idle → CSS pulse на wrapper
//   bridge-found → overlap-зона (зелёный diamond)

(function() {
  const NS = 'http://www.w3.org/2000/svg';

  // ── Single cone state — Baddle's resonator ───────────────────────────
  const target = {
    // Input-driven facet — cone shape inputs
    aperture: 0.5,            // NE — width of attention
    frequency: 0.5,           // derived from frequency_regime → length factor
    valence: 0.0,             // [-1, 1] — apex Y orientation

    // 8-region РГК map — primary color
    state: 'stable',          // named_state.key
    label: '—',               // named_state.label с emoji

    // Intrinsic facet — cognitive state (secondary label)
    cognitive_state: 'exploration',
    thinking: 'idle',

    // Resonator dynamics
    pumpT: 0,                 // 0..1 — сила раздвижения apex'ов (single=0, dual=1)
    freeze: false,            // burnout / overload visual freeze
    gamma: 1.0,               // balance() — apex glow modulator
  };
  const cur = { ...target };

  const FREQUENCY_LENGTH = {
    long_wave: 0.9,
    mixed:     0.6,
    flat:      0.5,
    short_wave: 0.25,
  };

  // 8-region РГК map (см. src/substrate/user_state_map.py).
  // Цвет ↔ emoji у каждого региона:
  //   🔵 flow → синий, 🟢 stable → зелёный, 🟠 focus → оранжевый,
  //   🟡 explore → жёлтый, 🔴 overload → красный, ⚫ apathy → серый,
  //   ⚪ burnout → светло-серый, ✨ insight → фиолетовый.
  const STATE_COLORS = {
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
    idle:       null,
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

  // Single cone shape — aperture (NE) controls halfAngle, frequency
  // controls length. Aperture и frequency развязаны — NE даёт focus/explore,
  // frequency_regime — длинный/короткий ритм.
  function shapeFromObservations(aperture, frequency, maxLength, maxSpread) {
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

  function renderCone(svg, size, src) {
    if (!svg) return;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const color = STATE_COLORS[src.state] || STATE_COLORS.stable;
    const cx = size / 2, cy = size / 2;
    const pumpT = Math.max(0, Math.min(1, src.pumpT || 0));

    const margin = size * 0.08;
    const innerW = size - 2 * margin;
    const maxLength = innerW * (pumpT > 0.5 ? 0.55 : 0.82);
    const maxSpread = innerW * 0.36;
    const shape = shapeFromObservations(src.aperture, src.frequency, maxLength, maxSpread);

    const apexDist = innerW * 0.42 * pumpT;
    // Valence orientation: positive valence → apex выше (открытая поза);
    // negative → apex ниже (closed/droopy). Subtle ±0.06×size shift.
    const valShift = -(src.valence || 0) * size * 0.06;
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
    const baddleWrap = document.querySelector('.baddle-cone-wrap');
    const baddleSide = document.querySelector('.cone-side-baddle');
    const isPumping = cur.pumpT > 0.4;
    [baddleWrap, baddleSide].forEach(w => {
      if (!w) return;
      w.classList.toggle('thinking', cur.thinking && cur.thinking !== 'idle');
      w.classList.toggle('pump', isPumping);
      w.classList.toggle('freeze', cur.freeze);
    });

    // Header label — show 8-region state или thinking action
    const baddleLabel = document.getElementById('baddle-cone-label');
    if (baddleLabel) {
      const tl = THINKING_LABELS_RU[cur.thinking];
      baddleLabel.textContent = tl || cur.label || cur.state;
    }

    // Dashboard state — show 8-region state name с emoji
    const dashState = document.getElementById('dash-cone-state');
    if (dashState) {
      const tl = THINKING_LABELS_RU[cur.thinking];
      dashState.textContent = tl ? `${tl}…` : (cur.label || cur.state);
    }

    // Sub-text — cognitive state + gamma (intrinsic facet info)
    const dashSub = document.getElementById('dash-cone-sub');
    if (dashSub) {
      const cogLabel = STATE_LABELS_RU[cur.cognitive_state] || cur.cognitive_state;
      dashSub.textContent = `${cogLabel} · γ ${cur.gamma.toFixed(2)}`;
    }
  }

  function tickFrame() {
    // Lerp к target — плавная интерполяция на каждом кадре.
    const aSlow = 0.08;
    const aFast = 0.14;
    cur.aperture += (target.aperture - cur.aperture) * aSlow;
    cur.frequency += (target.frequency - cur.frequency) * aSlow;
    cur.gamma += (target.gamma - cur.gamma) * aSlow;
    cur.valence += (target.valence - cur.valence) * aSlow;
    cur.pumpT += (target.pumpT - cur.pumpT) * aFast;
    cur.state = target.state;
    cur.label = target.label;
    cur.cognitive_state = target.cognitive_state;
    cur.thinking = target.thinking;
    cur.freeze = target.freeze;

    renderCone(document.getElementById('baddle-cone-svg'), 80, cur);
    renderCone(document.getElementById('dash-cone-svg'), 200, cur);
    const labSvg = document.getElementById('graph-cone-viz');
    if (labSvg) {
      if (!labSvg.getAttribute('viewBox')) {
        labSvg.setAttribute('viewBox', '0 0 180 180');
      }
      renderCone(labSvg, 180, cur);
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

      // Intrinsic facet — cognitive state, thinking, pump dynamics
      target.cognitive_state = d.state || 'exploration';
      const t = d.thinking || {};
      target.thinking = t.kind || 'idle';
      const isPump = target.thinking === 'pump' || target.cognitive_state === 'integration';
      target.pumpT = isPump ? 1 : 0;
      target.gamma = (d.neurochem && d.neurochem.gamma) || d.gamma || 1.0;
      target.freeze = !!(d.neurochem && d.neurochem.freeze_active);

      // Input-driven facet observations → cone shape + named_state color
      const us = d.user_state || {};
      const named = us.named_state || {};
      target.aperture = typeof us.norepinephrine_aperture === 'number'
        ? us.norepinephrine_aperture : 0.5;
      target.frequency = _frequencyToLength(us.frequency_regime);
      target.state = named.key || 'stable';
      target.label = named.label
        ? (named.emoji ? `${named.emoji} ${named.label}` : named.label)
        : '—';
      target.valence = typeof us.valence === 'number'
        ? Math.max(-1, Math.min(1, us.valence)) : 0;

      // Burnout high → visual freeze override
      if (typeof us.burnout === 'number' && us.burnout > 0.7) {
        target.freeze = true;
      }
      // Balance() — apex glow modulator
      if (typeof us.balance === 'number') {
        target.gamma = Math.max(0.4, Math.min(2.0, us.balance));
      }

      const isActive = target.thinking && target.thinking !== 'idle';
      newMode = (isActive || target.freeze) ? 'fast' : 'slow';
    } catch(e) { /* silent — сервер может дышать */ }

    if (_pollTimer) clearTimeout(_pollTimer);
    const delay = newMode === 'fast' ? POLL_FAST_MS : POLL_SLOW_MS;
    _pollTimer = setTimeout(pollState, delay);
    _pollMode = newMode;
  }

  function startConeLive() {
    const hasTarget = document.getElementById('baddle-cone-svg')
                   || document.getElementById('dash-cone-svg')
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
