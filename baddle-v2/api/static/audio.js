/**
 * Baddle audio — substrate's actual phase field → additive synthesis.
 *
 * 64 cortical_resonator units = 64 oscillators (E voices 220-440 Hz,
 * I voices 110-220 Hz). Phase position на круге → semitone offset
 * within unit's octave. Activation → gain. Chem axes modulate filter +
 * envelope + master amp. body[0] breath = slow LFO на master gain.
 *
 * Wave events (focus/dissonance/recall/spontaneous) trigger transient
 * effects: bell ping для recall, bright flash для focus, beat freq для
 * dissonance, gentle chime для spontaneous.
 *
 * Driven externally — `audio.updateCortical(snap)` / `updateState(s)` /
 * `pushEvents(evts)` called от existing poll loops в main.js. No own
 * fetches — minimum coupling.
 */

class BaddleAudio {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.filter = null;
    this.breathLFO = null;
    this.breathLFOGain = null;
    this.units = [];  // [{osc, gain}] × 64
    this.running = false;
    this.masterVolume = 0.25;
    this._lastEventTs = -Infinity;
    this._lastChem = null;
    this._unitTimbres = [];  // 'sine' | 'triangle' per unit, set on init
  }

  isAvailable() {
    return typeof AudioContext !== 'undefined'
      || typeof webkitAudioContext !== 'undefined';
  }

  async start() {
    if (this.running) return;
    if (this.ctx === null) {
      const Ctor = window.AudioContext || window.webkitAudioContext;
      this.ctx = new Ctor();
      this._buildGraph();
    } else {
      await this.ctx.resume();
    }
    // Ramp master in
    const now = this.ctx.currentTime;
    this.master.gain.cancelScheduledValues(now);
    this.master.gain.setValueAtTime(this.master.gain.value, now);
    this.master.gain.linearRampToValueAtTime(this.masterVolume, now + 0.6);
    this.running = true;
  }

  async stop() {
    if (!this.running || this.ctx === null) return;
    const now = this.ctx.currentTime;
    this.master.gain.cancelScheduledValues(now);
    this.master.gain.setValueAtTime(this.master.gain.value, now);
    this.master.gain.linearRampToValueAtTime(0.0, now + 0.5);
    this.running = false;
  }

  setVolume(v) {
    this.masterVolume = Math.max(0, Math.min(1, +v));
    if (this.running && this.ctx) {
      const now = this.ctx.currentTime;
      this.master.gain.cancelScheduledValues(now);
      this.master.gain.setValueAtTime(this.master.gain.value, now);
      this.master.gain.linearRampToValueAtTime(this.masterVolume, now + 0.2);
    }
  }

  _buildGraph() {
    const ctx = this.ctx;
    // Master output chain: 64 voices → master gain → low-pass filter → speakers
    this.master = ctx.createGain();
    this.master.gain.value = 0.0;
    this.filter = ctx.createBiquadFilter();
    this.filter.type = 'lowpass';
    this.filter.frequency.value = 2000;  // mod by DA
    this.filter.Q.value = 0.7;
    this.master.connect(this.filter).connect(ctx.destination);

    // Breath LFO — slow sine ~0.2 Hz modulating master gain
    this.breathLFO = ctx.createOscillator();
    this.breathLFO.type = 'sine';
    this.breathLFO.frequency.value = 0.2;
    this.breathLFOGain = ctx.createGain();
    this.breathLFOGain.gain.value = 0.0;  // amount, mod by ACh
    this.breathLFO.connect(this.breathLFOGain);
    this.breathLFOGain.connect(this.master.gain);
    this.breathLFO.start();

    // 64 oscillator bank. Initial freq spread так чтобы тишина при init
    // была мягкой shimmer, не silence + abrupt awake.
    for (let i = 0; i < 64; i++) {
      const osc = ctx.createOscillator();
      // E units (Dale's law от cortical_resonator) sine, I triangle.
      // Initial guess — first 20% E, rest I (subtractive paradigm default).
      // Real is_excitatory comes от cortical snapshot.
      const isE = (i / 64) < 0.2;
      osc.type = isE ? 'sine' : 'triangle';
      this._unitTimbres.push(osc.type);
      const baseFreq = isE ? 220 : 110;
      osc.frequency.value = baseFreq * (1 + 0.05 * (i / 64));  // slight detune
      const gain = ctx.createGain();
      gain.gain.value = 0;
      osc.connect(gain).connect(this.master);
      osc.start();
      this.units.push({ osc, gain });
    }
  }

  /**
   * Map a unit's phase ∈ [0, 2π] и activation ∈ [0, 1] → frequency + gain.
   * Phase → semitone within unit's octave (12 semitones / 2π).
   * Substrate's coherent state → all units cluster в semitones, audible chord.
   * Incoherent → spread, dissonant cluster.
   */
  updateCortical(snap) {
    if (!this.running || !this.ctx || !snap || !snap.phases) return;
    const phases = snap.phases;
    const activation = snap.activation || [];
    const isExcitatory = snap.is_excitatory || [];
    const now = this.ctx.currentTime;
    const n = Math.min(phases.length, this.units.length);

    for (let i = 0; i < n; i++) {
      const phase = phases[i];
      const act = activation[i] !== undefined ? activation[i] : 0.5;
      const isE = isExcitatory[i] !== undefined ? !!isExcitatory[i] : (i < 13);

      // Refresh timbre if Dale's law role changed (init guess → actual)
      const targetType = isE ? 'sine' : 'triangle';
      if (this._unitTimbres[i] !== targetType) {
        this.units[i].osc.type = targetType;
        this._unitTimbres[i] = targetType;
      }

      // Phase → semitone в octave. Multiply E base by 2^(phase/2π)
      // covers exactly one octave; I base same. E pitched higher → bright
      // top, I pitched lower → ground.
      const baseFreq = isE ? 220 : 110;
      const freq = baseFreq * Math.pow(2, phase / (2 * Math.PI));

      // Perceptual gain — squared activation; /48 (E)/24 (I) normalizes
      // sum-of-active-voices к ≤ master без clipping. I bass weighted heavier.
      const norm = isE ? 48 : 24;
      const targetGain = (act * act) / norm;

      // Smooth — setTargetAtTime с small τ (≤ poll interval) prevents clicks
      this.units[i].osc.frequency.setTargetAtTime(freq, now, 0.05);
      this.units[i].gain.gain.setTargetAtTime(targetGain, now, 0.08);
    }
  }

  /**
   * State snapshot → chem-axis modulation params.
   * chem = [DA, 5HT, NE, ACh, GABA] (см. core/state_vector.CHEM_AXES).
   * Body phases reserved для future expansion (hr kick, typing tick).
   */
  updateState(state) {
    if (!this.running || !this.ctx || !state) return;
    const chem = state.chem || [];
    if (chem.length < 5) return;
    const [da, serotonin, ne, ach, gaba] = chem;
    this._lastChem = chem;
    const now = this.ctx.currentTime;

    // DA (gain axis) → filter cutoff. Low DA = muted, high DA = bright.
    const cutoff = 400 + Math.max(0, Math.min(1, da)) * 5600;
    this.filter.frequency.setTargetAtTime(cutoff, now, 0.4);

    // GABA (damping) → master amplitude scale. High GABA = quieter substrate.
    const dampScale = 1.0 - 0.6 * Math.max(0, Math.min(1, gaba));
    const targetMaster = this.masterVolume * dampScale;
    this.master.gain.setTargetAtTime(targetMaster, now, 0.5);

    // ACh (plasticity) → breath LFO depth. High ACh = breath rocking
    // master gain visibly (substrate's breath audible). Low ACh = steady.
    const breathDepth = 0.05 + 0.25 * Math.max(0, Math.min(1, ach));
    this.breathLFOGain.gain.setTargetAtTime(breathDepth, now, 0.5);
  }

  /**
   * Wave events array (from state.recent_events). Filters к events
   * unseen since last call by ts; triggers transient sounds для каждого.
   * Idempotent — multiple calls в same poll cycle do not double-trigger.
   */
  pushEvents(events) {
    if (!this.running || !this.ctx || !events || !events.length) return;
    let newestTs = this._lastEventTs;
    for (const e of events) {
      const ts = +e.ts;
      if (!isFinite(ts) || ts <= this._lastEventTs) continue;
      newestTs = Math.max(newestTs, ts);
      this._triggerEvent(e);
    }
    this._lastEventTs = newestTs;
  }

  _triggerEvent(e) {
    const kind = String(e.kind || '');
    if (kind === 'recall') {
      this._bell(880);  // crisp top — substrate «вспомнило»
    } else if (kind === 'focus') {
      this._brightFlash();  // chord swell
    } else if (kind === 'dissonance') {
      this._beat();  // two slightly detuned tones, audible beat
    } else if (kind === 'spontaneous') {
      this._gentleChime();  // soft sine ping mid-range
    }
  }

  _bell(freq) {
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.value = freq;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(0.25, now + 0.005);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 1.4);
    osc.connect(gain).connect(this.master);
    osc.start(now);
    osc.stop(now + 1.5);
  }

  _brightFlash() {
    const ctx = this.ctx;
    const now = ctx.currentTime;
    // Brief boost across E voices (top half) — bright chord swell
    for (let i = 0; i < this.units.length; i++) {
      const isE = this._unitTimbres[i] === 'sine';
      if (!isE) continue;
      const g = this.units[i].gain.gain;
      const cur = g.value;
      g.cancelScheduledValues(now);
      g.setValueAtTime(cur, now);
      g.linearRampToValueAtTime(Math.min(0.04, cur + 0.025), now + 0.05);
      g.linearRampToValueAtTime(cur, now + 0.4);
    }
  }

  _beat() {
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const f1 = 220;
    const f2 = 226;  // 6 Hz beat
    for (const f of [f1, f2]) {
      const osc = ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = f;
      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0, now);
      gain.gain.linearRampToValueAtTime(0.12, now + 0.02);
      gain.gain.linearRampToValueAtTime(0, now + 0.6);
      osc.connect(gain).connect(this.master);
      osc.start(now);
      osc.stop(now + 0.65);
    }
  }

  _gentleChime() {
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.value = 528;  // mid bell
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(0.08, now + 0.05);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 1.0);
    osc.connect(gain).connect(this.master);
    osc.start(now);
    osc.stop(now + 1.1);
  }
}

window.__baddleAudio = new BaddleAudio();
