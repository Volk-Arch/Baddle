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
      driven: false,   // is anyone actually at the wheel (substrate or keys); else the car idles straight
      crash: 0,        // crash-flash timer (s)
      offroad: false,  // currently off the road
      stereo: false,   // also render the right eye (parallax → disparity) when on
      autopilot: false, // the SUBSTRATE drives — extSteer/extThrottle come from its motor command
      extSteer: 0, extThrottle: 0,
      lightDist: 2.0, lightColor: 'green', ranRed: false,   // traffic light as an APPROACHING object (learned hazard)
      oncomingDist: 3.0, hitOncoming: false,                // oncoming car on the left lane (approaching hazard)
      heading: 0, lap: 0,                                    // heading = the car's actual course (yaw); completed laps
      wheel: 0, yawRate: 0,                                  // force-driven wheel angle · yaw-rate (carries mass/inertia)
      keys: {},
    };

    // the TRACK — a CLOSED CIRCUIT that loops every TRACK_LEN of travel (s mod TRACK_LEN), a
    // Sochi-Autodrom-inspired sequence of straights and corners. The tight ones must be BRAKED for:
    // a fast entry washes carX wide (heading can't cancel a big curv at speed), so «прямая → тормоз →
    // поворот» is a real driving task the substrate learns, not a shove. curv sign: + right, − left.
    // Control points in lap-fraction [0,1) → linearly interpolated → curvature varies smoothly.
    const TRACK_LEN = 52;
    const NODES = [
      [0.00, 0.00], [0.09, 0.00],          // start / finish straight
      [0.13, 0.85], [0.17, 0.30],          // T1  — right, lift off
      [0.22, -1.20], [0.31, -0.55],        // T2  — long left hairpin (heavy brake, the Sochi T3 signature)
      [0.38, 0.00], [0.50, 0.00],          // back straight
      [0.54, 0.72], [0.60, -0.66],         // T3-T4 — right → left esses
      [0.66, 0.46], [0.72, 0.00],          // T5 kink → short straight
      [0.80, -0.95], [0.86, 0.58],         // T6 left, T7 right
      [0.93, 0.00], [1.00, 0.00],          // onto the start straight — closes the loop
    ];
    let userTrackCurv = null, userMapPts = null;    // a user-drawn track: curvature samples (drive) + outline points (map); null → Sochi

    function curvatureAt(s) {
      const f = (((s / TRACK_LEN) % 1) + 1) % 1;          // lap fraction [0,1)
      if (userTrackCurv) {                                // drive the track the USER drew
        const N = userTrackCurv.length;
        return userTrackCurv[Math.min(N - 1, Math.max(0, Math.floor(f * N)))];
      }
      let i = 0;
      while (i < NODES.length - 1 && NODES[i + 1][0] <= f) i++;
      const a = NODES[i], b = NODES[Math.min(i + 1, NODES.length - 1)];
      const u = Math.max(0, Math.min(1, (f - a[0]) / ((b[0] - a[0]) || 1)));
      return a[1] + (b[1] - a[1]) * u;                     // smooth blend between control points
    }

    // Build a track from a user-drawn top-down outline (canvas points): resample by arc-length, take the
    // signed heading-change per step as curvature. «Нарисуй трассу — субстрат поедет по ней.»
    function setTrack(pts) {
      st.lapClock = 0; st._prevLap = 0; st.lastLapTime = 0; st.bestLapTime = 0;   // new track → restart the lap timer,
      st.lapCrashes = 0; st.lapReds = 0; st.lastLapCrashes = 0; st.lastLapReds = 0; // best time and the incident tallies
      if (!pts || pts.length < 4) { userTrackCurv = null; userMapPts = null; buildTrackPath(); return false; }
      const N = 120;
      // CLOSE the ring before resampling: a track is a CIRCUIT, so the join (last drawn point → first) is a real
      // segment. Without it, resample stopped at (N−1)/N and the whole closing segment went unsampled → the map-dot
      // LEAPT ~12px at the seam (idx N−1→N), which read as «точка прыгает / перескок в начало» (Igor). Verified via
      // the [track] DOT JUMP telemetry: appending the start point makes arc-length uniform ALL the way round.
      const P = pts.slice();
      if (Math.hypot(P[0][0] - P[P.length - 1][0], P[0][1] - P[P.length - 1][1]) > 0.5) P.push(P[0].slice());
      const seg = []; let total = 0;
      for (let i = 1; i < P.length; i++) { const d = Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]); seg.push(d); total += d; }
      if (total < 1) { userTrackCurv = null; userMapPts = null; buildTrackPath(); return false; }
      const step = total / N, rs = [P[0].slice()]; let si = 0, sacc = 0;
      for (let n = 1; n < N; n++) {
        const target = n * step;
        while (si < seg.length - 1 && sacc + seg[si] < target) { sacc += seg[si]; si++; }
        const t = Math.max(0, Math.min(1, (target - sacc) / (seg[si] || 1)));
        rs.push([P[si][0] + (P[si + 1][0] - P[si][0]) * t, P[si][1] + (P[si + 1][1] - P[si][1]) * t]);
      }
      const raw = new Array(N).fill(0);
      for (let i = 0; i < N; i++) {                        // WRAP indices so the curvature closes the loop too
        const pm = rs[(i - 1 + N) % N], pc = rs[i], pn = rs[(i + 1) % N];
        const h1 = Math.atan2(pc[1] - pm[1], pc[0] - pm[0]);
        const h2 = Math.atan2(pn[1] - pc[1], pn[0] - pc[0]);
        let dh = h2 - h1; while (dh > Math.PI) dh -= 2 * Math.PI; while (dh < -Math.PI) dh += 2 * Math.PI;
        raw[i] = dh * 9;                                   // NO sign flip: world heading = draw-heading + 90° (a
        //                                                   CONSTANT offset from canvas y-down), so dΘ_world = dΘ_draw.
        //                                                   curv then matches the drawn outline (the map) AND the POV
        //                                                   bend. Verified 11/11 on a CW oval: map right → curv right →
        //                                                   POV bends right → steer right. (The earlier −dh over-
        //                                                   corrected: map & POV disagreed — Igor «карта лево, руль вправо».)
      }
      const sm = new Array(N).fill(0);                     // light wrap-smooth (win 2) — tames jitter, keeps corners
      for (let i = 0; i < N; i++) { let a = 0; for (let k = -2; k <= 2; k++) a += raw[(i + k + N) % N]; sm[i] = Math.max(-1.4, Math.min(1.4, a / 5)); }
      userTrackCurv = sm;                                  // N curvature samples (wrap-smoothed → closes the loop too)
      userMapPts = rs.concat([rs[0].slice()]);             // CLOSE the outline: resample stops at (N−1)/N, so append the
      buildTrackPath(); return true;                       // start point back — otherwise the map showed a one-segment gap
    }

    // top-down OUTLINE of the circuit — integrate curvature → heading → an (x,y) path. Feeds the mini-map.
    // REBUILT whenever the track changes (setTrack) so a drawn track shows on the map too.
    let trackPath = null;
    function buildTrackPath() {
      let pts;
      if (userMapPts) {                                   // a drawn track → the map IS the outline (closed, fits) — no
        pts = userMapPts.map((p) => ({ x: p[0], y: p[1] }));   // integral drift, no crop, the car dot loops smoothly
      } else {                                            // the built-in Sochi track → integrate curvature → path
        // CLOSE the projection. The schedule's net turn is −36°, not the −360° a circuit needs (NODES
        // were tuned for the POV feel, not global closure) — a raw integral drew an OPEN sliver whose
        // legs overlap, and at the lap wrap the dot LEAPT across it (Igor: «перескок сверху вниз, где
        // разворот почти 180»). Add the uniform closing curvature c so the outline closes EXACTLY:
        // the map is a closed PROJECTION of the curvature schedule; physics is road-relative, untouched.
        const GAIN = 0.14, STEP = 0.4;
        let net = 0;
        for (let s = 0; s < TRACK_LEN; s += STEP) net += curvatureAt(s) * STEP * GAIN;
        const c = (-2 * Math.PI - net) / (TRACK_LEN * GAIN);
        pts = []; let x = 0, y = 0, hd = 0;
        for (let s = 0; s <= TRACK_LEN + 0.01; s += STEP) { hd += (curvatureAt(s) + c) * STEP * GAIN; x += Math.sin(hd) * STEP; y -= Math.cos(hd) * STEP; pts.push({ x, y }); }
        const gx = pts[pts.length - 1].x - pts[0].x, gy = pts[pts.length - 1].y - pts[0].y;
        for (let i = 0; i < pts.length; i++) {            // heading closure ≠ position closure: smear the residual
          const u = i / (pts.length - 1);                 // drift evenly along the lap (loop-closure relaxation) so
          pts[i].x -= gx * u; pts[i].y -= gy * u;         // first == last EXACTLY — the dot glides through the seam
        }
      }
      let minx = Infinity, maxx = -Infinity, miny = Infinity, maxy = -Infinity;
      for (const p of pts) { minx = Math.min(minx, p.x); maxx = Math.max(maxx, p.x); miny = Math.min(miny, p.y); maxy = Math.max(maxy, p.y); }
      trackPath = { pts, minx, maxx, miny, maxy };
    }
    buildTrackPath();

    function drawMap(mctx, W, H) {
      const pad = 12, tp = trackPath;
      const sc = Math.min((W - 2 * pad) / (tp.maxx - tp.minx || 1), (H - 2 * pad) / (tp.maxy - tp.miny || 1));
      const ox = (W - (tp.maxx - tp.minx) * sc) / 2, oy = (H - (tp.maxy - tp.miny) * sc) / 2;
      const X = (p) => ox + (p.x - tp.minx) * sc, Y = (p) => oy + (p.y - tp.miny) * sc;
      mctx.clearRect(0, 0, W, H);
      mctx.strokeStyle = '#3a3d48'; mctx.lineWidth = 5; mctx.lineJoin = 'round'; mctx.lineCap = 'round';
      mctx.beginPath();
      tp.pts.forEach((p, i) => { const xx = X(p), yy = Y(p); i ? mctx.lineTo(xx, yy) : mctx.moveTo(xx, yy); });
      mctx.closePath();                                    // a track is a CIRCUIT — join the last point back to the first
      mctx.stroke();
      const f = (((st.s / TRACK_LEN) % 1) + 1) % 1;        // the car at the current lap fraction
      const L = tp.pts.length, fp = f * L, i0 = Math.floor(fp) % L, i1 = (i0 + 1) % L, fr = fp - Math.floor(fp);
      const cp = { x: tp.pts[i0].x + (tp.pts[i1].x - tp.pts[i0].x) * fr,   // INTERPOLATE between outline points (+wrap)
                   y: tp.pts[i0].y + (tp.pts[i1].y - tp.pts[i0].y) * fr }; // so the dot glides — no floor-index leap
      mctx.fillStyle = st.crash > 0 ? '#e0503c' : '#46e08a';
      mctx.beginPath(); mctx.arc(X(cp), Y(cp), 4.5, 0, Math.PI * 2); mctx.fill();
    }

    function step(dt) {
      // read the keyboard (set by key() below)
      st.steer = (st.keys.r ? 1 : 0) - (st.keys.l ? 1 : 0);
      st.throttle = (st.keys.u ? 1 : 0) - (st.keys.d ? 1 : 0);
      const anyKey = st.keys.l || st.keys.r || st.keys.u || st.keys.d;
      st.driven = anyKey || st.autopilot;                // someone is actually at the wheel (keys OR substrate)
      if (st.autopilot && !anyKey) {                     // the SUBSTRATE drives — its motor command steers
        st.steer = st.extSteer || 0; st.throttle = st.extThrottle || 0;
      }

      // integrate physics in FIXED sub-steps (~16ms) so the car holds the line at ANY frame rate —
      // a slow frame (large dt) would otherwise over-integrate heading/carX and wash off the road.
      // Input is read once (above); render happens once (below); only the physics is sub-stepped.
      const sub = Math.max(1, Math.ceil(dt / 0.018));
      let curv = 0;
      for (let k = 0; k < sub; k++) curv = stepPhysics(dt / sub);

      render(curv, ctx, 0);                              // left eye — the primary/mono stream
      if (st.stereo) render(curv, ctxR, PARALLAX);       // right eye — near rows shifted → disparity

      // LAP TIMING — one lap = a full TRACK_LEN of travel. Accumulate REAL dt; on a lap rollover bank the
      // last time and the best. The UI reads st.lapClock/lastLapTime/bestLapTime (surfaced under the map).
      st.lapClock = (st.lapClock || 0) + dt;
      if (st.lap > (st._prevLap || 0)) {
        st.lastLapTime = st.lapClock;
        st.bestLapTime = st.bestLapTime ? Math.min(st.bestLapTime, st.lapClock) : st.lapClock;
        st.lastLapCrashes = st.lapCrashes || 0;    // bank this lap's incident tallies (collisions + red-runs),
        st.lastLapReds = st.lapReds || 0;          // then reset for the new lap (counters bumped in stepPhysics)
        st.lapClock = 0; st.lapCrashes = 0; st.lapReds = 0;
      }
      st._prevLap = st.lap;

      // ── DEBUG telemetry (Igor «залогируй кривизну/руль/координаты по секторам и увидишь») ────────────
      // TEMPORARY probe for (a) the map↔POV left/right desync (#2) and (b) the map-dot «перескок» (#3).
      // Open DevTools console while driving a DRAWN track. curv R/L = which way the road bends (by heading),
      // mapDir° = the dot's on-screen heading, steer = wheel cmd, carX = lane offset. A DOT JUMP line = the
      // dot leapt between frames (the перескок) with the f/index it jumped across. Remove once diagnosed.
      if (userTrackCurv && trackPath && trackPath.pts.length) {
        const L = trackPath.pts.length;
        const f = (((st.s / TRACK_LEN) % 1) + 1) % 1;
        const fp = f * L, idx = Math.floor(fp) % L, i1 = (idx + 1) % L, fr = fp - Math.floor(fp);
        const cp = { x: trackPath.pts[idx].x + (trackPath.pts[i1].x - trackPath.pts[idx].x) * fr,   // same smooth
                     y: trackPath.pts[idx].y + (trackPath.pts[i1].y - trackPath.pts[idx].y) * fr }; // interp as drawMap
        if (st._dbgXY) {                                  // per-FRAME jump watch (#3 «точка прыгает»)
          const jmp = Math.hypot(cp.x - st._dbgXY.x, cp.y - st._dbgXY.y);
          if (jmp > 6) console.warn(`[track] DOT JUMP ${jmp.toFixed(0)}u  f ${st._dbgF.toFixed(3)}→${f.toFixed(3)}  idx ${st._dbgIdx}→${idx}  [${st._dbgXY.x.toFixed(0)},${st._dbgXY.y.toFixed(0)}]→[${cp.x.toFixed(0)},${cp.y.toFixed(0)}]`);
        }
        st._dbgXY = { x: cp.x, y: cp.y }; st._dbgF = f; st._dbgIdx = idx;
        const sec = Math.floor(f * 16);                  // per-SECTOR curvature/steer log (#2 desync)
        if (sec !== st._dbgSec) {
          st._dbgSec = sec;
          const pp = trackPath.pts[(idx - 1 + L) % L];
          const dir = Math.round(Math.atan2(cp.y - pp.y, cp.x - pp.x) * 57.3);
          console.log(`[track] sec ${String(sec).padStart(2)} f=${f.toFixed(2)} curv=${curv > 0.05 ? 'R' : curv < -0.05 ? 'L' : '·'}${curv.toFixed(2)} steer=${st.steer.toFixed(2)} carX=${st.carX.toFixed(2)} mapDir=${dir}° xy=[${cp.x.toFixed(0)},${cp.y.toFixed(0)}]`);
        }
      }
      return st;
    }

    // Physics events (ranRed / hitOncoming) live ONE sub-step (~16ms), but the stream loop samples the
    // state only when it SENDS a frame (~180ms+, slower when the server lags) — unlatched, the toll
    // reached the substrate ~2% of the time, so «красный = урон» never actually got its lesson (audit
    // 2026-07-02). Latch every hit (bit per kind + impact speed) until the stream loop reads & clears it.
    function _latchHit(kind) {                             // 0 off-road · 1 ran-red · 2 oncoming
      st.hitLatch = (st.hitLatch || 0) | (1 << kind);
      st.hitLatchSpeed = Math.max(st.hitLatchSpeed || 0, st.speed);   // speed AT impact, not at capture
    }

    // ONE physics sub-step (dt already sub-divided). Decays are dt-scaled (^(dt/0.016)) so the result
    // is identical at 60fps and frame-rate independent below it. Returns the current curvature to render.
    function stepPhysics(dt) {
      const curv = curvatureAt(st.s);
      // NO phantom auto-driver: with nobody at the wheel (substrate off + no keys) the car just idles
      // straight and slows — it does NOT steer itself round the track (Igor: «кто-то управляет странно»).
      // Switch on «субстрат рулит» or steer with the arrows. When driven, the throttle rules the speed.
      const targetSpeed = st.driven ? Math.max(0.0, 0.55 + st.throttle * 0.45)
                                    : 0.30;              // unmanned → a slow idle roll (will run wide in a bend)
      st.speed += (targetSpeed - st.speed) * Math.min(1, dt * 1.8);   // engine inertia — eases toward target
      st.s += st.speed * dt * 2.6;                       // travel → optical flow
      st.lap = Math.floor(st.s / TRACK_LEN);             // completed laps of the closed circuit

      // STEERING BY FORCE, not angle (Igor): the command is a TORQUE on the wheel, and the car is a weighty
      // BODY. Applied force turns the wheel; a self-centring caster returns it when force eases — so RELEASING
      // the force straightens the car ITSELF («приложил усилие — повернул, отпустил — едет прямо»). The wheel
      // yaws the car through its MASS (yaw-rate carries inertia), so a jittery command (saccade-driven steer)
      // does NOT saw the car — the mass filters it. THAT is what kills «мотает» — the physics, not damping the
      // command. Верифицировано (physics_proto): ±1 flip-flop force → |carX|≈0.03; release from a turn self-straightens.
      const force = st.steer;                            // command = FORCE on the wheel (substrate / keys / 0)
      st.wheel += force * 3.0 * dt - st.wheel * 3.3 * dt;   // force turns the wheel; caster self-centres it toward 0
      st.wheel = Math.max(-1, Math.min(1, st.wheel));
      const grip = 0.55 + 0.45 * Math.min(1.4, st.speed);  // tyres load with speed → more turn-in authority
      st.yawRate += (st.wheel * 2.0 * grip - st.yawRate) * Math.min(1, dt * 4.5);   // weighty: yaw-rate LAGS (mass)
      st.heading += st.yawRate * dt;
      st.heading -= st.heading * 1.15 * st.speed * dt;   // self-aligning tyre torque: at speed the course straightens
      st.heading = Math.max(-1.1, Math.min(1.1, st.heading));
      st.carX += (st.heading * 1.4 - curv * 0.6) * st.speed * dt;   // travels along heading; the bend washes it outward
      st.carX = Math.max(-1.4, Math.min(1.4, st.carX));

      // off-road → a crash flash + the car scrubs back toward the tarmac (bounced off the verge)
      st.offroad = Math.abs(st.carX) > 0.92;
      if (st.offroad && st.crash <= 0) { st.crash = 0.45; st.lapCrashes = (st.lapCrashes || 0) + 1; _latchHit(0); }   // new off-road hit
      if (st.crash > 0) { st.crash -= dt; if (st.offroad) st.carX *= Math.pow(0.9, dt / 0.016); }

      // TRAFFIC LIGHT — cycles red/green; a stop line approaches; crossing it on RED is a damaging event.
      // The world punishes it (like a crash), but the light is a LEARNED object: the substrate sees the red
      // view + the toll and learns красный = урон itself — there is no «if red» rule inside the substrate.
      // the light is an APPROACHING object: far ahead → nears → we pass it. Its colour is fixed on approach
      // (you see it coming and decide). No light present (far) = clear road = green. Passing on RED = damage.
      st.ranRed = false;
      if (st.userLights && st.userLights.length) {          // lights the USER placed on the track (by lap fraction)
        const f = (((st.s / TRACK_LEN) % 1) + 1) % 1;
        const pf = st._prevLightF == null ? f : st._prevLightF; st._prevLightF = f;
        for (const L of st.userLights) {                    // crossed a RED one this step → damage (learned toll)
          const crossed = pf <= f ? (L.frac > pf && L.frac <= f) : (L.frac > pf || L.frac <= f);
          if (crossed && L.color === 'red') { st.ranRed = true; st.crash = Math.max(st.crash, 0.45); st.lapReds = (st.lapReds || 0) + 1; _latchHit(1); }
        }
        let nd = 9, nc = 'green';                            // nearest light AHEAD drives the approach render
        for (const L of st.userLights) { const d = ((L.frac - f) % 1 + 1) % 1; if (d < nd) { nd = d; nc = L.color; } }
        st.lightDist = nd * 8; st.lightColor = nc;           // lap-fraction ahead → render's lightDist units
      } else {
        st.lightDist -= st.speed * dt * 0.32;
        if (st.lightDist <= 0) {
          if (st.lightColor === 'red') { st.ranRed = true; st.crash = Math.max(st.crash, 0.45); st.lapReds = (st.lapReds || 0) + 1; _latchHit(1); }   // ran a red
          st.lightDist = 1.7 + Math.random() * 1.4;                    // next light, far ahead
          st.lightColor = Math.random() < 0.45 ? 'red' : 'green';      // its colour, fixed for this approach
        }
      }

      // ONCOMING traffic — a car nearing on the LEFT lane. Crossing the centre into it (carX < −0.35) as it
      // arrives is a collision (looming → magno startle). Same learned-hazard pattern: keep right, or pay.
      st.hitOncoming = false;
      st.oncomingDist -= (st.speed + 0.4) * dt * 0.3;               // closing speed (both cars moving)
      if (st.oncomingDist <= 0) {
        if (st.carX < -0.35) { st.hitOncoming = true; st.crash = Math.max(st.crash, 0.5); st.lapCrashes = (st.lapCrashes || 0) + 1; _latchHit(2); }   // hit
        st.oncomingDist = 2.5 + Math.random() * 2.2;
      }
      return curv;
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

      const carBX = W / 2 - st.carX * W * 0.42;          // my lateral position on the lane = the road base, in front of me
      const bend = curv * W * 0.5;                        // how far the road has curved away by the horizon
      // road CENTRE at depth t (0=horizon, 1=bottom): the road runs STRAIGHT ahead at the base (right in front of the
      // car) and BENDS away with depth NON-linearly (∝(1−t)²) — near rows almost straight, far rows curve to the side.
      // THAT reads as a real corner. The old version leaned the WHOLE road off a shoved vanishing point, so a bend
      // looked like the road sliding sideways, not curving (Igor: «уходит вправо сильно, отрисовка неверная»).
      const cx = (t) => carBX + bend * (1 - t) * (1 - t) - eyeShift * t;
      const vanX = cx(0);                                // vanishing point = the road centre at the horizon (light approach)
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
        // centre — DOUBLE SOLID yellow (разметка: do-not-cross into the oncoming lane; a safety line).
        // Bright and a touch thicker so it reads clearly at the coarse retina resolution.
        tctx.fillStyle = '#f2cf28';
        const cw0 = Math.max(0.7, hw(t0) * 0.045), cw1 = Math.max(1.0, hw(t1) * 0.045);
        const g0 = hw(t0) * 0.06 + 0.9, g1 = hw(t1) * 0.06 + 1.1;
        quad(tctx, cx(t0) - g0 - cw0, y0, cx(t0) - g0, y0, cx(t1) - g1, y1, cx(t1) - g1 - cw1, y1);
        quad(tctx, cx(t0) + g0, y0, cx(t0) + g0 + cw0, y0, cx(t1) + g1 + cw1, y1, cx(t1) + g1, y1);
      }

      // TRAFFIC LIGHT — an APPROACHING object: visible only when near enough (else clear road), growing and
      // descending toward the road with perspective, its colour in chroma → the view key. Passing it on red hurts.
      if (st.lightDist < 1.3) {
        const t = Math.max(0, 1 - st.lightDist / 1.3);   // 0 far → 1 upon us (approach)
        const lampR = Math.max(2, W * 0.01 + W * 0.055 * t * t);   // grows as it nears
        const lx = vanX + (W * 0.5 - vanX) * t;          // drifts from over the vanishing point toward centre
        const ly = hor * 0.3 + (hor * 0.72) * t;         // descends from high/far toward the road
        tctx.beginPath(); tctx.arc(lx, ly, lampR, 0, Math.PI * 2);
        tctx.fillStyle = st.lightColor === 'red' ? '#ee2f2f' : '#33e047'; tctx.fill();
        tctx.strokeStyle = '#101114'; tctx.lineWidth = 1.5; tctx.stroke();
        if (t > 0.55) {                                  // stop line appears as we get close
          const lt = (t - 0.55) / 0.45;
          const ly2 = hor + (H - hor) * lt;
          tctx.fillStyle = '#eef0f2';
          tctx.fillRect(cx(lt) - hw(lt), ly2 - 2, hw(lt) * 2, Math.max(1.5, 4 * lt));
        }
      }

      // ONCOMING car — a MODELLED car on the LEFT lane, growing as it nears (looming). A trapezoid body
      // (roof narrower than the sill → a 3-D read), a dark-red cabin, a windscreen and, once close,
      // headlights: a distinct coloured/shaped view the substrate learns to fear when carX drifts left.
      if (st.oncomingDist < 1.15) {
        const t = Math.max(0, 1 - st.oncomingDist / 1.15);
        const ox = cx(t) - hw(t) * 0.5, oy = hor + (H - hor) * t;
        const ow = Math.max(5, hw(t) * 0.5 * t + 3), oh = ow * 0.72;
        const topW = ow * 0.66;                          // roof narrower than the sill → perspective volume
        tctx.fillStyle = '#20222c';                      // body (trapezoid, sill wider than roof)
        quad(tctx, ox - topW / 2, oy - oh, ox + topW / 2, oy - oh, ox + ow / 2, oy, ox - ow / 2, oy);
        tctx.fillStyle = '#7d1f22';                      // dark-red cabin (its distinct colour)
        tctx.fillRect(ox - topW / 2, oy - oh, topW, oh * 0.34);
        tctx.fillStyle = '#0e1016';                      // windscreen
        tctx.fillRect(ox - topW * 0.4, oy - oh * 0.62, topW * 0.8, oh * 0.28);
        if (t > 0.5) {                                   // headlights once close enough to matter
          const hr = Math.max(1, ow * 0.1);
          tctx.fillStyle = '#ffe9a6';
          tctx.beginPath(); tctx.arc(ox - ow * 0.28, oy - oh * 0.12, hr, 0, Math.PI * 2); tctx.fill();
          tctx.beginPath(); tctx.arc(ox + ow * 0.28, oy - oh * 0.12, hr, 0, Math.PI * 2); tctx.fill();
        }
      }

      // crash flash — off-road hit / ran-a-red / oncoming hit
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
    }

    function setLights(list) { st.userLights = list || []; st._prevLightF = null; }   // user-placed lights (by lap fraction)
    return { canvas, canvasR, step, key, state: st, drawMap, setTrack, setLights, curvAt: curvatureAt };
  }

  global.createDriveSim = createDriveSim;
})(window);
