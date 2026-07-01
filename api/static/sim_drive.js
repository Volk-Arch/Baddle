// POV driving simulator — a synthetic first-person road that streams frames into the SAME visual
// path as the camera (/api/sensor/video). Шаг 1 моторной арки: субстрат СМОТРИТ на вождение —
// весь глаз уже работает (саккады, egomotion-сдвиг grid, looming-startle на приближении, followed_by
// «прямая→поворот»). Машину ведёт человек стрелками или авто-круз; волна пока лишь наблюдает.
// Субстрат = 0 правок (весь код тут, во фронте). Моторный ВЫХОД (волна сама рулит) — это шаг 2.
(function (global) {
  'use strict';

  function createDriveSim(w, h) {
    const canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d');

    const st = {
      s: 0,            // distance travelled — drives optical flow + the curvature schedule
      speed: 0.55,     // forward speed (eased toward throttle target)
      carX: 0,         // lateral offset from lane centre [-1.3..1.3], |x|>0.92 = off the road
      steer: 0,        // steering command [-1..1]
      throttle: 0,     // pedal [-1..1]
      auto: true,      // auto-cruise follows the road; any arrow hands control to the human
      crash: 0,        // crash-flash timer (s)
      offroad: false,  // currently off the road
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

      render(curv);
      return st;
    }

    function quad(ax, ay, bx, by, cx_, cy, dx, dy) {
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by);
      ctx.lineTo(cx_, cy); ctx.lineTo(dx, dy); ctx.closePath(); ctx.fill();
    }

    function render(curv) {
      const W = canvas.width, H = canvas.height, hor = Math.round(H * 0.42);
      // sky
      const g = ctx.createLinearGradient(0, 0, 0, hor);
      g.addColorStop(0, '#243050'); g.addColorStop(1, '#7382a0');
      ctx.fillStyle = g; ctx.fillRect(0, 0, W, hor);
      // ground
      ctx.fillStyle = '#31402c'; ctx.fillRect(0, hor, W, H - hor);

      const vanX = W / 2 + curv * W * 0.18;              // vanishing point bends with the curve
      const carBX = W / 2 - st.carX * W * 0.42;          // my offset slides the road base sideways
      const topHW = W * 0.012, botHW = W * 0.46;         // road half-width: horizon → bottom
      const cx = (t) => vanX + (carBX - vanX) * t;       // road centre at depth-param t (0=horizon,1=near)
      const hw = (t) => topHW + (botHW - topHW) * t;

      // asphalt slab
      ctx.fillStyle = '#3b3e45';
      ctx.beginPath();
      ctx.moveTo(cx(0) - hw(0), hor); ctx.lineTo(cx(0) + hw(0), hor);
      ctx.lineTo(cx(1) + hw(1), H); ctx.lineTo(cx(1) - hw(1), H);
      ctx.closePath(); ctx.fill();

      // depth bands — edge rumble strips + centre dashes; the phase runs with st.s so the markings
      // stream TOWARD the viewer (forward optical flow the egomotion/looming detectors pick up).
      const N = 24;
      for (let i = 0; i < N; i++) {
        const t0 = i / N, t1 = (i + 1) / N;
        const y0 = hor + (H - hor) * t0, y1 = hor + (H - hor) * t1;
        const d0 = t0 * t0;                              // ease → denser near the horizon
        // rumble strips (alternating red/white) on both verges = the «walls»
        const rum = ((d0 * 9 + st.s * 1.5) | 0) % 2;
        ctx.fillStyle = rum ? '#cdd2d8' : '#b23b3b';
        const lo0 = hw(t0) * 0.12 + 1.4, lo1 = hw(t1) * 0.12 + 1.7;
        quad(cx(t0) - hw(t0), y0, cx(t0) - hw(t0) - lo0, y0, cx(t1) - hw(t1) - lo1, y1, cx(t1) - hw(t1), y1);
        quad(cx(t0) + hw(t0), y0, cx(t0) + hw(t0) + lo0, y0, cx(t1) + hw(t1) + lo1, y1, cx(t1) + hw(t1), y1);
        // centre dashes
        if (((d0 * 11 + st.s * 1.9) | 0) % 2) {
          ctx.fillStyle = '#e8e2c0';
          const cw0 = Math.max(0.6, hw(t0) * 0.05), cw1 = Math.max(0.9, hw(t1) * 0.05);
          quad(cx(t0) - cw0, y0, cx(t0) + cw0, y0, cx(t1) + cw1, y1, cx(t1) - cw1, y1);
        }
      }

      // crash flash — off-road hit
      if (st.crash > 0) {
        ctx.fillStyle = 'rgba(210,40,40,' + Math.min(0.55, st.crash) + ')';
        ctx.fillRect(0, 0, W, H);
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

    return { canvas, step, key, state: st };
  }

  global.createDriveSim = createDriveSim;
})(window);
