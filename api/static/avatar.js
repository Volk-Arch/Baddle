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
  targetAux: [0.5, 0.5, 0.0],
  targetBody: [0, 0, 0],
  targetNamedState: 'stable',
  targetBalance: 1.0,
  targetCorticalPhases: [],
  targetCorticalActivation: [],
  targetCorticalIsE: [],
  // Current interpolated state
  curChem: [0.5, 0.5, 0.5, 0.5, 0.5],
  curAux: [0.5, 0.5, 0.0],
  curBody: [0, 0, 0],
  curBalance: 1.0,
  curCoherence: 0.0,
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
    const elapsed = (t - avatarAnim.startT) / 1000;
    interpAvatar(0.08);
    drawAvatar(elapsed);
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

function drawAvatar(elapsed) {
  // Skip render когда Assistant tab hidden — avatar SVG не painted but
  // attribute mutations still cost style invalidation. ~60Hz × 64 dots
  // dominated frame budget on other tabs.
  if (currentTab !== 'assistant') return;
  const svg = document.getElementById('substrate-avatar');
  if (!svg) return;
  const halo = document.getElementById('avatar-halo');
  const core = document.getElementById('avatar-core');
  const breathRing = document.getElementById('avatar-breath-ring');
  const heart = document.getElementById('avatar-heart');
  const bloom = document.getElementById('avatar-bloom');
  const dotsG = document.getElementById('avatar-cortical-dots');
  const caption = document.getElementById('avatar-caption');
  if (!halo || !core || !heart || !dotsG) return;

  const chem = avatarAnim.curChem;
  const aux = avatarAnim.curAux;
  const body = avatarAnim.curBody;
  const balance = avatarAnim.curBalance;
  const named = avatarAnim.targetNamedState;

  // Color = HSL from named_state hue + valence saturation + balance lightness
  const hue = STATE_HUE[named] !== undefined ? STATE_HUE[named] : 200;
  const valence = aux[0] || 0.5;
  const sat = 40 + valence * 50;  // [40, 90]
  const lightness = 38 + Math.min(1.2, Math.max(0.3, balance)) * 12;  // ~[42, 56]
  const color = `hsl(${hue}, ${sat.toFixed(0)}%, ${lightness.toFixed(0)}%)`;

  // Living bio-rhythm — beat + breath advance at the substrate's chem-modulated
  // rate (avatarAnim.hrHz / breathHz from s.bio). Accumulate phase per frame so a
  // rate change never jumps (only future increments change). Anchored on the real
  // body phase (body[0] breath · body[1] hr).
  const _dtBio = Math.max(0, elapsed - (avatarAnim._lastBioElapsed ?? elapsed));
  avatarAnim._lastBioElapsed = elapsed;
  // Breath pacer overrides the rate to the coherence-breathing rhythm (~6/min);
  // otherwise the living chem-modulated rate.
  const breathFreq = _breathPacer ? 0.1 : (avatarAnim.breathHz || 0.18);
  const hrFreq = avatarAnim.hrHz || 1.0;
  avatarAnim.breathPhaseAcc = (avatarAnim.breathPhaseAcc || 0) + breathFreq * _dtBio * 2 * Math.PI;
  avatarAnim.hrPhaseAcc = (avatarAnim.hrPhaseAcc || 0) + hrFreq * _dtBio * 2 * Math.PI;
  const breathPhase = body[0] + avatarAnim.breathPhaseAcc;
  const breathPulse = 1 + 0.18 * Math.sin(breathPhase);
  const haloR = 105 + breathPulse * 8;
  halo.setAttribute('r', haloR.toFixed(1));
  halo.style.color = color;
  halo.setAttribute('opacity', (0.45 + 0.25 * Math.sin(breathPhase * 0.5)).toFixed(2));

  // Breath ring — the visible «breathing line»: a DEEP, clear expand/contract
  // (deeper during the pacer). breathOsc ∈ [−1,1]; inhale = wider + brighter.
  const breathOsc = Math.sin(breathPhase);
  const breathAmp = _breathPacer ? 17 : 12;          // radius swing ~24px / ~34px paced
  breathRing.setAttribute('r', (60 + breathOsc * breathAmp).toFixed(1));
  breathRing.style.color = color;
  const dampen = chem[4] || 0.5;
  const breathGlow = 0.42 + (0.5 + 0.5 * breathOsc) * (0.35 + (1 - dampen) * 0.18);
  breathRing.setAttribute('opacity', Math.min(0.95, breathGlow).toFixed(2));

  // Core — pulse with hr phase (body[1]) at the living heart rate.
  const hrPhase = body[1] + avatarAnim.hrPhaseAcc;
  const hrPulse = 1 + 0.14 * Math.sin(hrPhase);
  const coreR = 38 + hrPulse * 6;
  core.setAttribute('r', coreR.toFixed(1));
  core.style.color = color;

  // Heart — pulsing core dot, bigger & brighter on hr peak (chunk B+
  // tuning — substrate's «пульсирующее сердце» as primary affordance)
  const heartPulse = 8 + 5 * Math.abs(Math.sin(hrPhase));
  heart.setAttribute('r', heartPulse.toFixed(1));
  // Valence colors heart — high valence yellow, low red-orange
  const heartColor = valence > 0.5
    ? `hsl(${50 + (valence - 0.5) * 40}, 90%, 60%)`
    : `hsl(${20 - (0.5 - valence) * 20}, 80%, 55%)`;
  heart.setAttribute('fill', heartColor);

  // Cortical dots ring — pooled, mutate attributes only (no innerHTML
  // churn at 60Hz RAF rate)
  const phases = avatarAnim.curCorticalPhases;
  const acts = avatarAnim.curCorticalActivation;
  const ise = avatarAnim.targetCorticalIsE;
  if (phases.length > 0) {
    const radius = 90;
    while (avatarAnim.dotPool.length < phases.length) {
      const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      dotsG.appendChild(c);
      avatarAnim.dotPool.push(c);
    }
    for (let i = 0; i < phases.length; i++) {
      const a = phases[i];
      const x = Math.cos(a) * radius;
      const y = Math.sin(a) * radius;
      const act = Math.max(0, Math.min(1, acts[i] || 0));
      const r = act * 2.4 + 0.6;
      const dotColor = ise[i] ? '#22d3ee' : '#fb7185';
      const op = (0.15 + act * 0.85).toFixed(2);
      const dot = avatarAnim.dotPool[i];
      dot.setAttribute('cx', x.toFixed(1));
      dot.setAttribute('cy', y.toFixed(1));
      dot.setAttribute('r', r.toFixed(2));
      dot.setAttribute('fill', dotColor);
      dot.setAttribute('opacity', op);
    }
  }

  // Typing-rate ring — body[2] phase oscillation, visible пропорционально
  // recent typing activity. Continuously animated; intensity gated by
  // _phaseVelocity-style EMA of typing rate (proxied via body[2] motion).
  const typingRing = document.getElementById('avatar-typing-ring');
  if (typingRing) {
    const typingPhase = body[2] + elapsed * 0.8 * 2 * Math.PI;
    const typingPulse = 1 + 0.18 * Math.sin(typingPhase);
    // Visible only когда body[2] phase actually advancing (substrate has
    // recent typing). Use sin(2·phase) к get a positive proxy of «motion».
    const typingMotion = Math.abs(Math.sin(body[2] * 2));
    // Higher floor + stronger gain — readable at small avatar size
    const opacity = 0.35 + typingMotion * 0.55;
    typingRing.setAttribute('r', (78 + typingPulse * 8).toFixed(1));
    typingRing.setAttribute('opacity', opacity.toFixed(2));
    typingRing.setAttribute('stroke-width', '2.2');
  }

  // Chat ripple — fires from sendChat / chat response. Cyan ring
  // expanding outward, fading. Substrate's «I heard you» wave.
  const chatRipple = document.getElementById('avatar-chat-ripple');
  if (chatRipple && avatarAnim.chatRippleActive) {
    const dt = (performance.now() - avatarAnim.chatRippleStartT) / 1000;
    const dur = 1.3;
    if (dt > dur) {
      avatarAnim.chatRippleActive = false;
      chatRipple.setAttribute('opacity', '0');
      chatRipple.setAttribute('r', '0');
    } else {
      const phase = dt / dur;
      // ViewBox is -130..+130 — cap max radius к stay visible at any avatar size
      const rippleR = 40 + phase * 80;       // 40 → 120 max (within viewBox)
      const rippleOp = (1 - phase) * 0.85;   // brighter to read at small sizes
      chatRipple.setAttribute('r', rippleR.toFixed(1));
      chatRipple.setAttribute('opacity', rippleOp.toFixed(2));
      // Stroke also scales for visibility at small avatar
      chatRipple.setAttribute('stroke-width', (3.5 - phase * 1.5).toFixed(1));
      // Direction-encoded color: cyan для user→substrate, gold для substrate→user
      chatRipple.setAttribute('stroke', avatarAnim.chatRippleColor || '#7dd3fc');
    }
  }

  // Bloom animation (focus) — gold ring expand outward
  if (avatarAnim.bloomActive && bloom) {
    const dt = (performance.now() - avatarAnim.bloomStartT) / 1000;
    if (dt > 1.5) {
      avatarAnim.bloomActive = false;
      bloom.setAttribute('opacity', '0');
      bloom.setAttribute('r', '0');
    } else {
      const phase = dt / 1.5;
      const bloomR = 50 + phase * 80;
      const bloomOp = (1 - phase) * 0.65;
      bloom.setAttribute('r', bloomR.toFixed(1));
      bloom.setAttribute('opacity', bloomOp.toFixed(2));
    }
  }

  // Memory ghost (recall) — violet dashed ring contracts inward + label
  const ghost = document.getElementById('avatar-memory-ghost');
  const ghostLabelEl = document.getElementById('avatar-memory-label');
  if (avatarAnim.ghostActive && ghost) {
    const dt = (performance.now() - avatarAnim.ghostStartT) / 1000;
    const dur = 2.2;
    if (dt > dur) {
      avatarAnim.ghostActive = false;
      ghost.setAttribute('opacity', '0');
      ghost.setAttribute('r', '0');
      if (ghostLabelEl) ghostLabelEl.setAttribute('opacity', '0');
    } else {
      const phase = dt / dur;
      // Ring CONTRACTS — past pattern surfacing inward
      const ghostR = 140 - phase * 90;  // 140 → 50
      const ghostOp = phase < 0.15 ? (phase / 0.15) * 0.7 : (1 - (phase - 0.15) / 0.85) * 0.7;
      ghost.setAttribute('r', ghostR.toFixed(1));
      ghost.setAttribute('opacity', ghostOp.toFixed(2));
      // Recall text lives in the listening line now (strip-meta), not floating
      // on the avatar — keep only the subtle violet ring blip here.
      if (ghostLabelEl) ghostLabelEl.setAttribute('opacity', '0');
    }
  }

}

// Band classifiers — colored pill ranges.
