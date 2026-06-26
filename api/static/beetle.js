// Beetle hero — canvas creature driven by the REAL substrate state.
//
// Ported from api/static/beetle-prototype.html, but with the simulation
// (random pick()/STATES drift) stripped out. The beetle reads the SAME
// smoothed `avatarAnim.cur*` that updateAvatarTargets()/interpAvatar()
// already drive from /api/state every poll — one source of truth, no second
// state machine (prod-integration landmine #1). The old SVG avatar and the
// beetle are two renderers of the same interpolated state.
//
// Field mapping (verified against state_snapshot.py + substrate.js):
//   hue   ← STATE_COLORS[named_state]          (core.js table)
//   val   ← aux[0]         (valence, Russell axis — already −1..1)
//   aro   ← (chem[2]−0.05)/1.40  (NE → arousal, Russell axis)
//   coh   ← coherence_R    (Kuramoto body order — glow/halo)
//   q     ← q_factor       (добротность = ГЛУБИНА выборки → длина конуса)
//   apert ← aperture_radians (серверная апертура, NE → ширина конуса)
//   heart ← bio.hr_hz      (living beat rate)
//   breath← bio.breath_hz  (breath ring)
//   walk  ← 1−burnout(aux[2])  (road speed; overload → rest/stop)
//   think ← recall / think_iteration events (thought-constellation flare)
(function () {
  const sc = document.getElementById('beetle-scene');
  if (!sc) return;
  const ctx = sc.getContext('2d');
  let W = 0, H = 0, DPR = 1;
  function resize() {
    const r = sc.getBoundingClientRect();
    if (!r.width || !r.height) { W = 0; return; }
    DPR = window.devicePixelRatio || 1;
    sc.width = r.width * DPR; sc.height = r.height * DPR;
    W = r.width; H = r.height;
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  }
  addEventListener('resize', resize);

  // ── color helpers (from prototype) ──
  const hexRgb = h => { const n = parseInt(h.slice(1), 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; };
  const toHex = r => '#' + r.map(v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('');
  const lerp = (a, b, t) => a + (b - a) * t;
  const lerpHex = (h1, h2, t) => { const a = hexRgb(h1), b = hexRgb(h2); return toHex([0, 1, 2].map(i => lerp(a[i], b[i], t))); };
  const rgba = (h, a) => { const [r, g, b] = hexRgb(h); return `rgba(${r},${g},${b},${a})`; };
  const clamp01 = v => Math.max(0, Math.min(1, v));
  const MIN_CHROMA = '#6366f1';
  // States that read as low-chroma (grey moods) — under-glow with min-chroma indigo.
  const LOW_CHROMA = new Set(['stable', 'apathy', 'burnout']);
  // Walk speed by named_state (Igor п2): explore/insight живо, focus размеренно,
  // stable медленно, apathy/burnout еле тащится, overload — стоп (отдых).
  const WALK_BY_STATE = { flow: 0.95, focus: 0.55, insight: 1.15, explore: 1.4, stable: 0.38, overload: 0, apathy: 0.18, burnout: 0.12 };

  function heart(c, x, y, s, col) {
    c.save(); c.translate(x, y); c.scale(s, s); c.beginPath();
    c.moveTo(0, 2.2); c.bezierCurveTo(0, .6, -1.1, -.9, -2.6, -.9); c.bezierCurveTo(-5, -.9, -5, 2, -5, 2);
    c.bezierCurveTo(-5, 3.8, -2.8, 5.6, 0, 7.4); c.bezierCurveTo(2.8, 5.6, 5, 3.8, 5, 2);
    c.bezierCurveTo(5, 2, 5, -.9, 2.6, -.9); c.bezierCurveTo(1.1, -.9, 0, .6, 0, 2.2);
    c.closePath(); c.fillStyle = col; c.fill(); c.restore();
  }

  // ── beetle-local animation phases (NOT substrate state — render bookkeeping) ──
  const B = {
    hueCur: '#3b82f6', hrPhase: 0, brPhase: 0, think: 0,
    walkPh: 0, roadOff: 0, blinkT: 0, eyeOpen: 1, last: 0, heartHover: false,
    russellT: 0, heroTrail: [], lastRecallTs: 0, thBx: 0, thBy: 0,
  };
  const etrail = []; let etrailT = 0;
  const motes = [];
  // Fractional coords (0..1 of the hero) so they live across the WHOLE scene,
  // INDEPENDENT of the beetle (Igor п3,4). Slow drift, wrap at edges.
  for (let i = 0; i < 34; i++) motes.push({ x: Math.random(), y: Math.random(), vx: (Math.random() - .5) * 0.00016, vy: (Math.random() - .5) * 0.00016, ph: Math.random() * 6.28, text: '', lit: 0 });
  try { window.__beetleMotes = motes; } catch (e) { /* debug hook */ }
  let beetle = { x: 0, y: 0, r: 0 };

  const $ = id => document.getElementById(id);

  // Read the smoothed substrate state the avatar already interpolates.
  function readState() {
    const a = (typeof avatarAnim !== 'undefined') ? avatarAnim : null;
    if (!a) return { named: 'stable', hue: '#3b82f6', val: 0, aro: 0, aro01: .5, coh: .6, q: .5, apert: Math.PI / 4, burnout: 0, hrHz: 1, brHz: .18 };
    const named = a.targetNamedState || 'stable';
    const chem = a.curChem || [.5, .5, .5, .5, .5];
    const aux = a.curAux || [0, 0, 0];   // valence/agency neutral = 0 (∈[-1,1])
    const hue = (typeof STATE_COLORS !== 'undefined' && STATE_COLORS[named]) || '#3b82f6';
    const aro01 = clamp01(((chem[2] ?? .5) - 0.05) / 1.40);
    return {
      named, hue,
      val: Math.max(-1, Math.min(1, aux[0] ?? 0)),
      aro: aro01 * 2 - 1,
      aro01,
      coh: clamp01(a.curCoherence ?? .6),
      q: clamp01(a.curQ ?? .5),
      apert: a.curAperture ?? Math.PI / 4,
      burnout: clamp01(aux[2] ?? 0),
      hrHz: a.hrHz || 1.0,
      brHz: a.breathHz || 0.18,
      stream: a.consciousness || null,   // DMN wander: {intensity, focus, active, n}
    };
  }

  // Thought flare — fed by the same recall/think signals the avatar uses.
  function thinkSignal() {
    const now = Date.now();
    const a = (typeof avatarAnim !== 'undefined') ? avatarAnim : {};
    const ta = (typeof _threadActivity !== 'undefined') ? _threadActivity : {};
    if (a.ghostActive) return true;                              // recall ghost active
    if ((now - (ta.lastThinkIteration || 0)) < 2500) return true; // LLM converging
    if ((now - (ta.lastWaveRecall || 0)) < 3000) return true;     // cortical recall
    if ((now - (ta.lastSpontaneous || 0)) < 3000) return true;    // spontaneous surfacing
    return false;
  }

  // ── hero state panel — the REAL substrate state (named_state), not invented
  // thinking-modes. Current state shown large; the 8-state list reveals on
  // hover (CSS). Active item = current named_state. ──
  let _heroStateKey = '';
  function renderHeroState(named, val, aro) {
    const csub = `${val >= 0 ? 'приятно' : 'неприятно'} · ${aro >= 0 ? 'возбуждён' : 'спокоен'}`;
    const key = named + '|' + csub;
    if (key === _heroStateKey) return;         // churn guard — text changes rarely
    _heroStateKey = key;
    const hue = (typeof STATE_COLORS !== 'undefined' && STATE_COLORS[named]) || '#3b82f6';
    const ru = (typeof NAMED_STATE_RU !== 'undefined' && NAMED_STATE_RU[named]) || named;
    const cur = $('hero-mode-cur'); if (cur) { cur.textContent = ru; cur.style.color = hue; }
    const sub = $('hero-mode-sub'); if (sub) sub.textContent = csub;
    const list = $('hero-mode-list');
    if (list) list.querySelectorAll('li').forEach(li => {
      const on = li.dataset.s === named;
      li.classList.toggle('on', on);
      li.style.color = on ? hue : '';
      const d = li.querySelector('.d'); if (d) d.style.background = on ? hue : '';
    });
  }

  function frame(t) {
    requestAnimationFrame(frame);
    // Only paint on the Assistant tab (hero lives there) — saves the whole
    // render budget elsewhere. Keep `last` fresh so dt never jumps on return.
    if (typeof currentTab !== 'undefined' && currentTab !== 'assistant') { B.last = t; return; }
    if (!W) resize();
    if (!W) { B.last = t; return; }
    const dt = Math.min(50, t - (B.last || t)); B.last = t;

    const S = readState();
    const low = LOW_CHROMA.has(S.named);
    B.hueCur = lerpHex(B.hueCur, S.hue, 1 - Math.pow(.0008, dt / 1000) * .9);
    const hue = low ? lerpHex(B.hueCur, MIN_CHROMA, .35) : B.hueCur;
    const HL = lerpHex(hue, '#ffffff', .6), DK = lerpHex(hue, '#000000', .52);
    const val = S.val, aro = S.aro, coh = S.coh, q = S.q, apert = S.apert;

    // living beat / breath — accumulate phase at the substrate's expressed rate
    B.hrPhase += (S.hrHz) * dt / 1000 * 2 * Math.PI;
    B.brPhase += (S.brHz) * dt / 1000 * 2 * Math.PI;
    const beat = Math.sin(B.hrPhase), breath = Math.sin(B.brPhase);

    // Созвездие мыслей: discrete-вспышка на recall/think (→1), а ПОТОК сознания
    // (DMN-блуждание) держит непрерывный baseline яркости — на прожитом субстрате
    // тлеет всегда, на холодном гаснет (нечем блуждать). NE тут ни при чём. Поток
    // ГЕЙТИТСЯ ясностью субстрата (clarity = R×distinctness): при распаде/схлопывании
    // (хаос/гиперсинхрония) созвездие гаснет, даже если мысли всплывали — нет связной
    // основы, чтобы держать сознание (IIT-условие).
    if (thinkSignal()) B.think = 1;
    const clarityGate = (S.stream && typeof S.stream.clarity === 'number')
      ? Math.min(1, S.stream.clarity / 0.25) : 1;
    const streamFloor = (S.stream && S.stream.active)
      ? (S.stream.intensity || 0) * 0.6 * clarityGate : 0;
    B.think = Math.max(streamFloor, B.think - dt / 650);

    // road speed ← named_state (Igor п2); burnout (aux[2]) further slows the gait.
    const baseWalk = (WALK_BY_STATE[S.named] != null) ? WALK_BY_STATE[S.named] : 0.5;
    const walkRate = baseWalk * (1 - S.burnout * 0.5);

    const scale = Math.min(W, H);
    const speed = walkRate * (0.7 + 0.3 * Math.sin(t / 3500));
    B.walkPh += speed * dt * 0.012; B.roadOff = (B.roadOff + speed * dt * 0.07) % 48;
    const moving = Math.min(1, speed * 1.6), bob = Math.sin(B.walkPh * 2) * 4 * moving;
    const bRx = scale * 0.132, bRy = scale * 0.102, bx = W * 0.17, roadY = H * 0.88, by = roadY - bRy - 10 + bob;
    beetle = { x: bx, y: by, r: bRx * 1.2 };

    ctx.clearRect(0, 0, W, H);
    let g = ctx.createRadialGradient(bx, by, 0, bx, by, scale * 0.75); g.addColorStop(0, rgba(hue, low ? .06 : .11)); g.addColorStop(1, 'transparent'); ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);

    // ── road (extends right; the path ahead) ──
    ctx.save();
    const horY = roadY - H * 0.16;
    let hgrad = ctx.createLinearGradient(0, horY - 26, 0, roadY + 4); hgrad.addColorStop(0, 'transparent'); hgrad.addColorStop(.7, rgba(hue, .05)); hgrad.addColorStop(1, rgba(hue, .16));
    ctx.fillStyle = hgrad; ctx.fillRect(0, horY - 26, W, roadY - horY + 30);
    ctx.strokeStyle = rgba(hue, .18); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, horY); ctx.lineTo(W, horY); ctx.stroke();
    for (let i = 0; i < 28; i++) { const sx = ((i * 137.5) % W), sy = horY - ((i * 47.3) % 40) - 5; ctx.globalAlpha = .12 + ((i * 7) % 5) / 16; ctx.fillStyle = HL; ctx.fillRect(sx, sy, 1.6, 1.6); } ctx.globalAlpha = 1;
    ctx.strokeStyle = rgba(hue, .10); for (let i = 1; i <= 4; i++) { const ry = roadY - (i * i) * 5; ctx.beginPath(); ctx.moveTo(0, ry); ctx.lineTo(W, ry); ctx.stroke(); }
    let rg = ctx.createLinearGradient(0, roadY - 2, 0, roadY + 44); rg.addColorStop(0, rgba(hue, .13)); rg.addColorStop(1, 'transparent'); ctx.fillStyle = rg; ctx.fillRect(0, roadY - 2, W, 46);
    ctx.strokeStyle = rgba(hue, .32); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(0, roadY); ctx.lineTo(W, roadY); ctx.stroke();
    // road = surface + near edge only — centre dashes removed (Igor п1).
    ctx.restore();

    // ── CONE from the eye — forward-right, lighting the road ahead ──
    const headX = bx + bRx * 0.84, headY = by - bRy * 0.24, eyeR = scale * 0.042;
    const eyes = [[headX - bRx * 0.04, headY - bRy * 0.06]];
    // Конус = НАСТОЯЩАЯ оптика субстрата (Igor: «множество параметров конуса,
    // а анимация хромает»). Было: длина ← coherence_R — на тёплом субстрате
    // прибит к ~1 (vitals P3: в покое 1.0) → конус не дышал; ширина ← голый
    // arousal. Стало: длина ← q_factor («добротность Q определяет ГЛУБИНУ
    // выборки» — та же Q, что ведёт temperature/top_p оптики), ширина ←
    // aperture_radians — серверная апертура (выше NE = острее и УЖЕ конус;
    // её докстринг всегда обещал «UI maps к visual cone width»). Полный угол
    // π/12..π/2 → половинный 7.5°..45° (6× ход), длина 0.45..1.30 (~3× ход).
    const gl = Math.min(W * 0.55, scale * (0.45 + q * 0.85));
    const half = Math.max(0.05, apert / 2);
    const litX = headX + Math.cos(0.30) * gl, litY = roadY;
    let lp = ctx.createRadialGradient(litX, litY, 0, litX, litY, gl * 0.5); lp.addColorStop(0, rgba(HL, .22)); lp.addColorStop(1, 'transparent');
    ctx.fillStyle = lp; ctx.save(); ctx.translate(litX, litY); ctx.scale(1, .26); ctx.beginPath(); ctx.arc(0, 0, gl * 0.5, 0, 6.28); ctx.fill(); ctx.restore();
    for (const e of eyes) {
      const dir = 0.30;
      ctx.save(); ctx.globalAlpha = .55 * B.eyeOpen; let cg = ctx.createRadialGradient(e[0], e[1], 0, e[0], e[1], gl); cg.addColorStop(0, rgba(hue, .5)); cg.addColorStop(.5, rgba(hue, .12)); cg.addColorStop(1, 'transparent'); ctx.fillStyle = cg;
      ctx.beginPath(); ctx.moveTo(e[0], e[1]); ctx.lineTo(e[0] + Math.cos(dir - half) * gl, e[1] + Math.sin(dir - half) * gl); ctx.lineTo(e[0] + Math.cos(dir + half) * gl, e[1] + Math.sin(dir + half) * gl); ctx.closePath(); ctx.fill(); ctx.restore();
    }

    // ── shadow + legs (side walk) ──
    ctx.fillStyle = 'rgba(0,0,0,.34)'; ctx.beginPath(); ctx.ellipse(bx + bRx * 0.1, roadY + 3, bRx * 1.05 - bob * 0.5, 8, 0, 0, 6.28); ctx.fill();
    ctx.strokeStyle = DK; ctx.lineWidth = 4.2; ctx.lineCap = 'round';
    for (let l = 0; l < 4; l++) { const ph = B.walkPh * 2 + l * 1.7; const hipX = bx - bRx * 0.5 + l * bRx * 0.4, hipY = by + bRy * 0.55; const lift = Math.max(0, Math.sin(ph)) * bRx * 0.16 * moving; const footX = hipX + bRx * 0.12 + (-Math.cos(ph)) * bRx * 0.18 * moving, footY = roadY - lift; ctx.beginPath(); ctx.moveTo(hipX, hipY); ctx.quadraticCurveTo(hipX + bRx * 0.08, hipY + 10, footX, footY); ctx.stroke(); }

    // ── body (side, facing right) ──
    ctx.save(); ctx.shadowColor = hue; ctx.shadowBlur = 22; let bgr = ctx.createRadialGradient(bx - bRx * 0.3, by - bRy * 0.5, bRx * 0.1, bx, by, bRx * 1.2); bgr.addColorStop(0, HL); bgr.addColorStop(.5, hue); bgr.addColorStop(1, DK);
    ctx.fillStyle = bgr; ctx.beginPath(); ctx.ellipse(bx, by, bRx, bRy, 0, 0, 6.28); ctx.fill(); ctx.restore();
    ctx.strokeStyle = rgba(DK, .6); ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(bx - bRx * 0.7, by - bRy * 0.2); ctx.quadraticCurveTo(bx, by - bRy * 0.9, bx + bRx * 0.6, by - bRy * 0.2); ctx.stroke();
    ctx.fillStyle = rgba(DK, .4); for (const sp of [[-.4, -.1, .14], [.05, -.3, .12], [-.1, .25, .1]]) { ctx.beginPath(); ctx.ellipse(bx + sp[0] * bRx, by + sp[1] * bRy, bRx * sp[2], bRx * sp[2], 0, 0, 6.28); ctx.fill(); }
    // head (front-right) + heart inside body
    ctx.save(); ctx.shadowColor = hue; ctx.shadowBlur = 14; ctx.fillStyle = hue; ctx.beginPath(); ctx.ellipse(headX, headY + bRy * 0.3, bRx * 0.42, bRy * 0.6, 0, 0, 6.28); ctx.fill(); ctx.restore();
    const hs = (1 + (beat * .5 + .5) * 0.22 + B.think * 0.25);
    const heartY = by - bRy * 0.16;   // повыше + меньше (п5) — не выпирает снизу
    ctx.strokeStyle = rgba('#fb7185', .4 + (breath * .5 + .5) * .3); ctx.lineWidth = 1.3; ctx.setLineDash([3, 6]); ctx.beginPath(); ctx.arc(bx - bRx * 0.06, heartY, bRx * 0.4 + breath * 3, 0, 6.28); ctx.stroke(); ctx.setLineDash([]);
    // heart-core = a simple pulsing circle (Igor: нативнее для жука, не валентинка)
    const heartR = bRx * 0.2 * hs;
    ctx.save(); ctx.shadowColor = '#fb7185'; ctx.shadowBlur = 16; ctx.fillStyle = '#fb7185'; ctx.beginPath(); ctx.arc(bx - bRx * 0.06, heartY, heartR, 0, 6.28); ctx.fill(); ctx.restore();
    ctx.fillStyle = '#fecaca'; ctx.beginPath(); ctx.arc(bx - bRx * 0.06, heartY, heartR * 0.52, 0, 6.28); ctx.fill();
    // antennae (forward-up)
    ctx.strokeStyle = hue; ctx.lineWidth = 2.2; for (let a = 0; a < 2; a++) { const sway = Math.sin(t / 620 + a) * 5; ctx.beginPath(); ctx.moveTo(headX + bRx * 0.2, headY - bRy * 0.2 - a * 4); ctx.quadraticCurveTo(headX + bRx * 0.7, headY - bRy * 1.1, headX + bRx * 1.0 + sway, headY - bRy * 1.5 - a * 6); ctx.stroke(); ctx.fillStyle = HL; ctx.beginPath(); ctx.arc(headX + bRx * 1.0 + sway, headY - bRy * 1.5 - a * 6, 3, 0, 6.28); ctx.fill(); }
    // eye (one, side profile) + glint + blink
    B.blinkT -= dt; if (B.blinkT < 0) { B.blinkT = 2400 + Math.random() * 2800; B.eyeOpen = .06; } B.eyeOpen = lerp(B.eyeOpen, 1, .16);
    for (const e of eyes) {
      ctx.fillStyle = '#fafafa'; ctx.beginPath(); ctx.ellipse(e[0], e[1], eyeR, eyeR * B.eyeOpen, 0, 0, 6.28); ctx.fill();
      const pup = eyeR * (0.55 + (aro * .5 + .5) * 0.18); ctx.fillStyle = lerpHex('#0a0a0f', hue, .45); ctx.beginPath(); ctx.ellipse(e[0] + eyeR * 0.34, e[1], pup, pup * B.eyeOpen, 0, 0, 6.28); ctx.fill();
      ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(e[0] + eyeR * 0.05, e[1] - eyeR * 0.32, eyeR * 0.22, 0, 6.28); ctx.fill();
    }
    // mouth — a gentle smile when valence is positive, flat/down when low
    ctx.strokeStyle = rgba(DK, .55); ctx.lineWidth = 1.8; ctx.lineCap = 'round';
    const smile = 0.12 + clamp01(val * .5 + .5) * 0.5;
    ctx.beginPath(); ctx.arc(headX - bRx * 0.07, headY + bRy * 0.04, bRx * 0.16, smile * Math.PI, (smile + 0.5) * Math.PI); ctx.stroke();

    // ── background motes — seeded across the WHOLE hero, drifting INDEPENDENTLY
    // of the beetle (Igor п3,4). A recall lights one → it carries the text (hover
    // → tooltip). Fractional coords × W,H so they fill the scene, not the beetle. ──
    const ta2 = (typeof _threadActivity !== 'undefined') ? _threadActivity : {};
    const recallText = ta2.lastWaveRecallText || ta2.lastSpontaneousText || '';
    const recallTs = Math.max(ta2.lastWaveRecall || 0, ta2.lastSpontaneous || 0);
    if (recallText && recallTs && recallTs !== B.lastRecallTs) {
      B.lastRecallTs = recallTs;
      let dim = motes[0]; for (const m of motes) if ((m.lit || 0) < (dim.lit || 0)) dim = m;
      dim.text = recallText; dim.lit = 1;
    }
    for (const m of motes) {
      m.lit = Math.max(0, (m.lit || 0) - dt / 5000);     // slow fade ~5s
      m.x += m.vx * dt; m.y += m.vy * dt;
      if (m.x < 0) m.x += 1; else if (m.x > 1) m.x -= 1;  // wrap around the hero
      if (m.y < 0) m.y += 1; else if (m.y > 1) m.y -= 1;
    }
    ctx.save();
    for (let i = 0; i < motes.length; i++) for (let j = i + 1; j < motes.length; j++) {
      const ax = motes[i].x * W, ay = motes[i].y * H, bX = motes[j].x * W, bY = motes[j].y * H;
      const d = Math.hypot(ax - bX, ay - bY);
      if (d < 72) { ctx.strokeStyle = rgba(hue, (1 - d / 72) * (.05 + B.think * .12)); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bX, bY); ctx.stroke(); }
    }
    for (const m of motes) {
      const mx2 = m.x * W, my2 = m.y * H;
      const br = .12 + B.think * .22 + (Math.sin(t / 900 + m.ph) * .5 + .5) * .16 + (m.lit || 0) * .7;
      ctx.fillStyle = rgba(hue, Math.min(1, br));
      ctx.beginPath(); ctx.arc(mx2, my2, 1.1 + br * 2.0 + (m.lit || 0) * 1.8, 0, 6.28); ctx.fill();
      if (m.lit > 0.05) { ctx.save(); ctx.globalAlpha = m.lit * 0.5; ctx.strokeStyle = rgba(HL, .6); ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(mx2, my2, 6 + m.lit * 3, 0, 6.28); ctx.stroke(); ctx.restore(); }
    }
    ctx.restore();

    // ── hero emotion (Russell) — the SAME single renderer as the Wave panel,
    // fed the SMOOTHED avatarAnim at ~10/s for a fluid dot (one source of truth). ──
    if (typeof drawRussellInto === 'function' && (t - B.russellT) > 100) {
      B.russellT = t;
      const hg = $('russell-dynamic-hero');
      const a = (typeof avatarAnim !== 'undefined') ? avatarAnim : null;
      if (hg && a) drawRussellInto(hg, (a.curAux || [])[0], (a.curChem || [])[2], a.targetNamedState, B.heroTrail);
    }
    renderHeroState(S.named, val, aro);

    // ── heart popover (rich felt-core readout, like the old avatar) ──
    if (B.heartHover) {
      const set = (id, v) => { const el = $(id); if (el) el.textContent = v; };
      const brEl = $('bp-breath'); if (brEl) brEl.style.width = (40 + (breath * .5 + .5) * 55) + '%';
      set('bp-br', Math.round(S.brHz * 60) + ' /мин');
      set('bp-hr', Math.round(S.hrHz * 60) + ' уд');
      set('bp-val', (val >= 0 ? '+' : '') + val.toFixed(2));
      set('bp-aro', S.aro01.toFixed(2));
      set('bp-bo', S.burnout.toFixed(2));
      // поток сознания — DMN-блуждание (бар = интенсивность × ясность-гейт; z = фокус).
      // clarity = R×distinctness: при распаде/схлопывании субстрата (IIT-патология)
      // маркер гаснет «несвязно», даже если мысли всплывали — нет связной основы.
      const si = S.stream;
      const cl = (si && typeof si.clarity === 'number') ? Math.min(1, si.clarity / 0.25) : 1;
      const sbar = $('bp-stream-bar'); if (sbar) sbar.style.width = Math.round((si && si.intensity || 0) * cl * 100) + '%';
      let slabel = '—';
      if (si) {
        if (cl < 0.3) slabel = 'несвязно';            // substrate can't hold it (chaos/collapse)
        else if (!si.active) slabel = 'тихо';
        else if (si.intensity > 0.6) slabel = `ясный · z${(si.focus || 0).toFixed(1)}`;
        else if (si.intensity > 0.2) slabel = `течёт · z${(si.focus || 0).toFixed(1)}`;
        else slabel = `редкий · z${(si.focus || 0).toFixed(1)}`;
      }
      set('bp-stream', slabel);
      // форма мысли (мета — вторая когерентность над траекторией R): clarity —
      // мгновение, форма — над окном. ритмично / по кругу / расфокус / ровно.
      set('bp-form', (si && si.form) ? si.form : '—');
      // всплывшие узнавания — последние тексты из того же _recallHistory, что
      // питает вкладку Журнал (view существующего store, не отдельный буфер).
      // Иначе текст виден только по hover на мотыльке — эфемерно.
      const rc = $('bhp-recalls');
      if (rc && typeof _recallHistory !== 'undefined') {
        const recent = _recallHistory.slice(0, 5);
        rc.innerHTML = recent.length
          ? '<div class="bhp-recalls-ttl">всплыло</div>' + recent.map(r =>
              `<div class="bhp-recall">«${escapeHtml(String(r.text).slice(0, 72))}»</div>`).join('')
          : '';
      }
    }
  }
  requestAnimationFrame(frame);

  // heart hover — popover follows the cursor while over the beetle body
  sc.addEventListener('mousemove', e => {
    const r = sc.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const d = Math.hypot(mx - beetle.x, my - beetle.y);
    B.heartHover = d < beetle.r;
    const pop = $('beetle-heartpop');
    if (pop) {
      pop.classList.toggle('show', B.heartHover);
      if (B.heartHover) {
        pop.style.left = Math.min(window.innerWidth - 230, e.clientX + 18) + 'px';
        pop.style.top = (e.clientY - 30) + 'px';
      }
    }
    // thought-mote hover → its recalled text (only lit motes carry one)
    const tip = $('beetle-thought-tip');
    if (tip) {
      let hit = null;
      for (const m of motes) {
        if (!m.text || (m.lit || 0) < 0.05) continue;
        if (Math.hypot(mx - m.x * W, my - m.y * H) < 14) { hit = m; break; }
      }
      if (hit) {
        tip.textContent = hit.text;
        tip.classList.add('show');
        tip.style.left = Math.min(window.innerWidth - 260, e.clientX + 16) + 'px';
        tip.style.top = Math.max(8, e.clientY - 34) + 'px';
      } else { tip.classList.remove('show'); }
    }
  });
  sc.addEventListener('mouseleave', () => {
    B.heartHover = false;
    const pop = $('beetle-heartpop'); if (pop) pop.classList.remove('show');
    const tip = $('beetle-thought-tip'); if (tip) tip.classList.remove('show');
  });

  // Re-measure whenever the canvas resizes — including the 0-size → real-size
  // transition when the Assistant tab is re-shown (display:none → block). More
  // robust than patching selectTab.
  if (typeof ResizeObserver !== 'undefined') {
    try { new ResizeObserver(resize).observe(sc); } catch (e) { /* non-critical */ }
  }
})();
