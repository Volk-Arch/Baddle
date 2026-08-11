const STATE_HUE = {
  flow:    195,  // cyan-teal
  focus:   200,  // blue
  stable:  170,  // teal
  explore: 270,  // violet
  overload: 15,  // red-orange
  apathy:  220,  // grey-blue
  burnout: 0,    // red
  insight: 50,   // yellow-amber
};

const avatarAnim = {
  // Target state (updated from state poll + cortical snapshot)
  targetChem: [0.5, 0.5, 0.5, 0.5, 0.5],
  targetAux: [0, 0, 0.0],   // valence/agency neutral = 0 (∈[-1,1]); burnout 0
  targetBody: [0, 0, 0],
  targetNamedState: 'stable',
  targetBalance: 1.0,
  targetCorticalPhases: [],
  targetCorticalActivation: [],
  targetCorticalIsE: [],
  // Current interpolated state
  curChem: [0.5, 0.5, 0.5, 0.5, 0.5],
  curAux: [0, 0, 0.0],
  curBody: [0, 0, 0],
  curBalance: 1.0,
  curCoherence: 0.0,
  // Конус — настоящая оптика субстрата (q_factor = глубина выборки,
  // aperture_radians = серверная апертура по NE). Питают луч жука.
  targetQ: 0.5, curQ: 0.5,
  targetAperture: Math.PI / 4, curAperture: Math.PI / 4,
  curCapacityPressure: {phys: 0, affect: 0, cogload: 0},
  lastFullState: null,
  curCorticalPhases: [],
  curCorticalActivation: [],
  // Bloom state (focus/coherence)
  bloomActive: false,
  bloomStartT: 0,
  // Memory ghost state (recall events) — separate visual
  ghostActive: false,
  ghostStartT: 0,
  ghostLabel: '',
  // Animation start ref
  startT: performance.now(),
  // SVG dot pool — created once at first phases arrival, mutated thereafter.
  // Critical для RAF perf — innerHTML на 60Hz × 64 dots dominated cost.
  dotPool: [],
  // Last seen events для bloom trigger
  lastEventIds: new Set(),
};

function updateAvatarTargets(s) {
  if (!s) return;
  avatarAnim.targetChem = (s.chem || avatarAnim.targetChem).slice();
  avatarAnim.targetAux = (s.aux || avatarAnim.targetAux).slice();
  avatarAnim.targetBody = (s.body || avatarAnim.targetBody).slice();
  avatarAnim.targetNamedState = s.named_state || avatarAnim.targetNamedState;
  avatarAnim.targetBalance = typeof s.balance === 'number' ? s.balance : avatarAnim.targetBalance;
  if (typeof s.coherence_R === 'number') avatarAnim.curCoherence = s.coherence_R;
  // Оптика конуса — q_cone (острота ОТНОСИТЕЛЬНО своей) + aperture_radians (ширина, NE).
  // ⊗ 08-11: тут стоял АБСОЛЮТНЫЙ q_factor, а он живёт в нижних 4% шкалы (0.009-0.041) —
  // конус не дышал. Это второй заход: до него длину вели coherence_R (прибит к ~1), то есть
  // меняли одну константу на другую. Метрика по-прежнему показывает АБСОЛЮТНЫЙ q_factor.
  // Снапшот их уже считает (state_snapshot._named) — жук теперь дышит ими.
  if (typeof s.q_cone === 'number') avatarAnim.targetQ = s.q_cone;
  else if (typeof s.q_factor === 'number') avatarAnim.targetQ = s.q_factor;
  if (typeof s.aperture_radians === 'number') avatarAnim.targetAperture = s.aperture_radians;
  // Поток сознания — DMN-блуждание (spontaneous rate × focus). Жук пульсирует им.
  if (s.consciousness) avatarAnim.consciousness = s.consciousness;
  if (s.capacity_pressure) avatarAnim.curCapacityPressure = s.capacity_pressure;
  // Living bio-rhythm — the avatar beats/breathes at the substrate's chem-modulated
  // rate (aroused → faster). EXPRESSED rate only (tick ≠ heartbeat).
  if (s.bio) {
    if (typeof s.bio.hr_hz === 'number') avatarAnim.hrHz = s.bio.hr_hz;
    if (typeof s.bio.breath_hz === 'number') avatarAnim.breathHz = s.bio.breath_hz;
  }
  // Snapshot for modal
  avatarAnim.lastFullState = s;
  // Recall trigger — scan recent_events for new recall kind
  const ev = (s.recent_events || []).slice(-5);
  for (const e of ev) {
    const id = `${e.ts}|${e.kind}`;
    if (avatarAnim.lastEventIds.has(id)) continue;
    avatarAnim.lastEventIds.add(id);
    if (avatarAnim.lastEventIds.size > 200) {
      avatarAnim.lastEventIds = new Set(Array.from(avatarAnim.lastEventIds).slice(-100));
    }
    if (e.kind === 'focus') {
      triggerAvatarBloom();
    } else if (e.kind === 'recall') {
      const label = (e.text || '').slice(0, 40);
      triggerMemoryGhost(label || 'воспоминание');
      // Surface the recall in the listening line (strip-meta), not as avatar text.
      _threadActivity.lastSpontaneous = Date.now();
      _threadActivity.lastSpontaneousText = label || 'воспоминание';
    }
  }
}

function triggerMemoryGhost(label) {
  avatarAnim.ghostActive = true;
  avatarAnim.ghostStartT = performance.now();
  avatarAnim.ghostLabel = label;
}

function updateAvatarCortical(c) {
  if (!c || !c.phases) return;
  avatarAnim.targetCorticalPhases = c.phases;
  avatarAnim.targetCorticalActivation = c.activation || [];
  avatarAnim.targetCorticalIsE = c.is_excitatory || [];
}

function triggerAvatarBloom() {
  avatarAnim.bloomActive = true;
  avatarAnim.bloomStartT = performance.now();
}

function triggerAvatarChatRipple(direction = 'in') {
  // 'in' = user → substrate (cyan), 'out' = substrate → user (gold)
  avatarAnim.chatRippleActive = true;
  avatarAnim.chatRippleStartT = performance.now();
  avatarAnim.chatRippleColor = direction === 'out' ? '#fcd34d' : '#7dd3fc';
}

function startAvatarAnimation() {
  function frame(t) {
    // Avatar SVG renderer (drawAvatar) retired — the beetle replaced it
    // (#substrate-avatar removed). interpAvatar still smooths avatarAnim, which
    // the beetle reads; the voice spectrum stays.
    interpAvatar(0.08);
    try { drawVoiceSpectrum(); } catch (e) { /* non-critical */ }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

function interpAvatar(rate) {
  // Smooth approach к targets
  for (let i = 0; i < avatarAnim.curChem.length; i++) {
    if (avatarAnim.targetChem[i] !== undefined) {
      avatarAnim.curChem[i] += (avatarAnim.targetChem[i] - avatarAnim.curChem[i]) * rate;
    }
  }
  for (let i = 0; i < avatarAnim.curAux.length; i++) {
    if (avatarAnim.targetAux[i] !== undefined) {
      avatarAnim.curAux[i] += (avatarAnim.targetAux[i] - avatarAnim.curAux[i]) * rate;
    }
  }
  for (let i = 0; i < avatarAnim.curBody.length; i++) {
    if (avatarAnim.targetBody[i] !== undefined) {
      const diff = ((avatarAnim.targetBody[i] - avatarAnim.curBody[i]) + Math.PI * 3) % (2 * Math.PI) - Math.PI;
      avatarAnim.curBody[i] += diff * rate;
    }
  }
  avatarAnim.curBalance += (avatarAnim.targetBalance - avatarAnim.curBalance) * rate;
  avatarAnim.curQ += (avatarAnim.targetQ - avatarAnim.curQ) * rate;
  avatarAnim.curAperture += (avatarAnim.targetAperture - avatarAnim.curAperture) * rate;

  // Cortical phases: smooth phase interpolation (handle wraparound)
  const tp = avatarAnim.targetCorticalPhases;
  if (tp.length > 0) {
    if (avatarAnim.curCorticalPhases.length !== tp.length) {
      avatarAnim.curCorticalPhases = tp.slice();
      avatarAnim.curCorticalActivation = (avatarAnim.targetCorticalActivation || []).slice();
    } else {
      for (let i = 0; i < tp.length; i++) {
        const diff = ((tp[i] - avatarAnim.curCorticalPhases[i]) + Math.PI * 3) % (2 * Math.PI) - Math.PI;
        avatarAnim.curCorticalPhases[i] = (avatarAnim.curCorticalPhases[i] + diff * rate) % (2 * Math.PI);
        if (avatarAnim.curCorticalPhases[i] < 0) avatarAnim.curCorticalPhases[i] += 2 * Math.PI;
        if (avatarAnim.targetCorticalActivation[i] !== undefined) {
          avatarAnim.curCorticalActivation[i] += (avatarAnim.targetCorticalActivation[i] - avatarAnim.curCorticalActivation[i]) * rate;
        }
      }
    }
  }
}


// Band classifiers — colored pill ranges.
