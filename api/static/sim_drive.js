// POV driving simulator — a synthetic first-person road that streams frames into the SAME visual
// path as the camera (/api/sensor/video). Шаг 1 моторной арки: субстрат СМОТРИТ на вождение —
// весь глаз уже работает (саккады, egomotion-сдвиг grid, looming-startle на приближении, followed_by
// «прямая→поворот»). Машину ведёт человек стрелками или авто-круз; волна пока лишь наблюдает.
// Субстрат = 0 правок (весь код тут, во фронте). Моторный ВЫХОД (волна сама рулит) — это шаг 2.
(function (global) {
  'use strict';

  function createDriveSim(w, h) {
    const canvas = document.createElement('canvas');          // left eye (the mono / primary stream)
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d');
    const canvasR = document.createElement('canvas');         // right eye (only drawn when stereo is on)
    canvasR.width = w; canvasR.height = h;
    const ctxR = canvasR.getContext('2d');
    const PARALLAX = 9;                                        // px shift of the NEAREST rows between eyes (disparity)

    const st = {
      s: 0,            // distance travelled — drives optical flow + the curvature schedule
      speed: 0.55,     // forward speed (eased toward throttle target)
      carX: 0,         // lateral offset from lane centre [-1.3..1.3], |x|>0.92 = off the road
      steer: 0,        // steering command [-1..1]
      throttle: 0,     // pedal [-1..1]
      auto: true,      // auto-cruise follows the road; any arrow hands control to the human
      crash: 0,        // crash-flash timer (s)
      offroad: false,  // currently off the road
      stereo: false,   // also render the right eye (parallax → disparity) when on
      autopilot: false, // the SUBSTRATE drives — extSteer/extThrottle come from its motor command
      extSteer: 0, extThrottle: 0,
      light: 'green', lightTimer: 0, lineDist: 1.4, ranRed: false,   // traffic light + stop line (a learned hazard)
      keys: {},
    };

    // the track — gentle S-curves, plus a slow gate that occasionally opens onto a tight hairpin, so
    // «прямая», «плавный поворот» and «крутой поворот» all recur (the substrate learns the followed_by
    // transition between them, and a sharp bend drives a louder egomotion/looming signal).
    function curvatureAt(s) {
      const base = 0.55 * Math.sin(s * 0.33) + 0.30 * Math.sin(s * 0.107 + 1.3);
      const gate = Math.sin(s * 0.045 + 0.6);             // slow window opener
      const sharp = gate > 0.72 ? 1.15 * Math.sin(s * 0.8) : 0;   // occasional tight bends
      return Math.max(-1.6, Math.min(1.6, base + sharp));
    }

    function step(dt) {
      // read the keyboard (set by key() below)
      st.steer = (st.keys.r ? 1 : 0) - (st.keys.l ? 1 : 0);
      st.throttle = (st.keys.u ? 1 : 0) - (st.keys.d ? 1 : 0);
      const anyKey = st.keys.l || st.keys.r || st.keys.u || st.keys.d;
      if (st.autopilot && !anyKey) {                     // the SUBSTRATE drives — its motor command steers
        st.steer = st.extSteer || 0; st.throttle = st.extThrottle || 0; st.auto = false;
      }

      const curv = curvatureAt(st.s);
      const targetSpeed = st.auto ? 0.62 : Math.max(0.12, 0.6 + st.throttle * 0.42);
      st.speed += (targetSpeed - st.speed) * Math.min(1, dt * 2.2);
      st.s += st.speed * dt * 2.6;                       // travel → optical flow

      // the bend pushes the car outward (centrifugal); steering counters it. Auto-cruise steers
      // into the curve to hold the lane; the human overrides with arrows.
      const steerCmd = st.auto ? curv * 0.52 : st.steer;
      st.carX += (curv * 0.95 - steerCmd * 1.5) * dt;
      st.carX = Math.max(-1.3, Math.min(1.3, st.carX));

      // off-road → a crash flash + the car scrubs back toward the tarmac (bounced off the verge)
      st.offroad = Math.abs(st.carX) > 0.92;
      if (st.offroad && st.crash <= 0) st.crash = 0.45;
      if (st.crash > 0) { st.crash -= dt; if (st.offroad) st.carX *= 0.9; }

      // TRAFFIC LIGHT — cycles red/green; a stop line approaches; crossing it on RED is a damaging event.
      // The world punishes it (like a crash), but the light is a LEARNED object: the substrate sees the red
      // view + the toll and learns красный = урон itself — there is no «if red» rule inside the substrate.
      st.lightTimer += dt;
      if (st.lightTimer > 3.4) { st.light = st.light === 'red' ? 'green' : 'red'; st.lightTimer = 0; }
      st.ranRed = false;
      st.lineDist -= st.speed * dt * 0.4;
      if (st.lineDist <= 0) {
        if (st.light === 'red') { st.ranRed = true; st.crash = Math.max(st.crash, 0.45); }   // ran a red → damage
        st.lineDist = 1.4 + Math.random() * 0.8;
      }

      render(curv, ctx, 0);                              // left eye — the primary/mono stream
      if (st.stereo) render(curv, ctxR, PARALLAX);       // right eye — near rows shifted → disparity
      return st;
    }

    function quad(tctx, ax, ay, bx, by, cx_, cy, dx, dy) {
      tctx.beginPath(); tctx.moveTo(ax, ay); tctx.lineTo(bx, by);
      tctx.lineTo(cx_, cy); tctx.lineTo(dx, dy); tctx.closePath(); tctx.fill();
    }

    // Draw the POV road into `tctx`. eyeShift = horizontal parallax of the NEAREST rows (px): 0 for the
    // left/mono eye, +PARALLAX for the right. Far rows (t→0) don't move, near rows (t→1) shift most, so the
    // left/right pair carries a real depth-gradient of disparity (far≈0, near≈PARALLAX) for block-matching.
    function render(curv, tctx, eyeShift) {
      const W = canvas.width, H = canvas.height, hor = Math.round(H * 0.42);
      // sky
      const g = tctx.createLinearGradient(0, 0, 0, hor);
      g.addColorStop(0, '#243050'); g.addColorStop(1, '#7382a0');
      tctx.fillStyle = g; tctx.fillRect(0, 0, W, hor);
      // ground
      tctx.fillStyle = '#31402c'; tctx.fillRect(0, hor, W, H - hor);

      const vanX = W / 2 + curv * W * 0.18;              // vanishing point bends with the curve
      const carBX = W / 2 - st.carX * W * 0.42;          // my offset slides the road base sideways
      const cx = (t) => vanX + (carBX - vanX) * t - eyeShift * t;   // parallax: near rows shift, horizon fixed
      const hw = (t) => (W * 0.012) + (W * 0.46 - W * 0.012) * t;   // road half-width: horizon → bottom

      // asphalt slab
      tctx.fillStyle = '#3b3e45';
      tctx.beginPath();
      tctx.moveTo(cx(0) - hw(0), hor); tctx.lineTo(cx(0) + hw(0), hor);
      tctx.lineTo(cx(1) + hw(1), H); tctx.lineTo(cx(1) - hw(1), H);
      tctx.closePath(); tctx.fill();

      // depth bands — edge rumble strips + centre dashes; the phase runs with st.s so the markings
      // stream TOWARD the viewer (forward optical flow the egomotion/looming detectors pick up).
      const N = 24;
      for (let i = 0; i < N; i++) {
        const t0 = i / N, t1 = (i + 1) / N;
        const y0 = hor + (H - hor) * t0, y1 = hor + (H - hor) * t1;
        const d0 = t0 * t0;                              // ease → denser near the horizon
        // rumble strips (alternating red/white) on both verges = the «walls»
        const rum = ((d0 * 9 + st.s * 1.5) | 0) % 2;
        tctx.fillStyle = rum ? '#cdd2d8' : '#b23b3b';
        const lo0 = hw(t0) * 0.12 + 1.4, lo1 = hw(t1) * 0.12 + 1.7;
        quad(tctx, cx(t0) - hw(t0), y0, cx(t0) - hw(t0) - lo0, y0, cx(t1) - hw(t1) - lo1, y1, cx(t1) - hw(t1), y1);
        quad(tctx, cx(t0) + hw(t0), y0, cx(t0) + hw(t0) + lo0, y0, cx(t1) + hw(t1) + lo1, y1, cx(t1) + hw(t1), y1);
        // centre dashes
        if (((d0 * 11 + st.s * 1.9) | 0) % 2) {
          tctx.fillStyle = '#e8e2c0';
          const cw0 = Math.max(0.6, hw(t0) * 0.05), cw1 = Math.max(0.9, hw(t1) * 0.05);
          quad(tctx, cx(t0) - cw0, y0, cx(t0) + cw0, y0, cx(t1) + cw1, y1, cx(t1) - cw1, y1);
        }
      }

      // TRAFFIC LIGHT lamp (top-centre, big & bright → visible in chroma → the view key) + the stop line
      const lampR = Math.max(5, W * 0.045);
      tctx.beginPath(); tctx.arc(W * 0.5, hor * 0.52, lampR, 0, Math.PI * 2);
      tctx.fillStyle = st.light === 'red' ? '#ee2f2f' : '#33e047'; tctx.fill();
      tctx.strokeStyle = '#101114'; tctx.lineWidth = 2; tctx.stroke();
      if (st.lineDist < 1.0) {                            // stop line — a white transverse bar at its depth
        const t = 1 - st.lineDist;
        const ly = hor + (H - hor) * t;
        tctx.fillStyle = '#eef0f2';
        tctx.fillRect(cx(t) - hw(t), ly - Math.max(1, 2 * t), hw(t) * 2, Math.max(1.5, 4 * t));
      }

      // crash flash — off-road hit or ran-a-red
      if (st.crash > 0) {
        tctx.fillStyle = 'rgba(210,40,40,' + Math.min(0.55, st.crash) + ')';
        tctx.fillRect(0, 0, W, H);
      }
    }

    // keyboard — arrows drive; any arrow flips out of auto-cruise, releasing all returns to auto.
    function key(e) {
      const down = e.type === 'keydown';
      switch (e.key) {
        case 'ArrowLeft': st.keys.l = down; break;
        case 'ArrowRight': st.keys.r = down; break;
        case 'ArrowUp': st.keys.u = down; break;
        case 'ArrowDown': st.keys.d = down; break;
        default: return;
      }
      e.preventDefault();
      st.auto = !(st.keys.l || st.keys.r || st.keys.u || st.keys.d);
    }

    return { canvas, canvasR, step, key, state: st };
  }

  global.createDriveSim = createDriveSim;
})(window);
