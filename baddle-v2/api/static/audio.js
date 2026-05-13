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

// Pentatonic minor scale в semitones (root, m3, P4, P5, m7). Constrains
// substrate's voices к pleasant cluster — no tritone / major-7 dissonance
// regardless of phase distribution. Without this 64 phases produce horror-
// movie alien chorus.
const PENTATONIC_SEMITONES = [0, 3, 5, 7, 10];

// Russian phoneme formant table — approximate F1/F2/F3 для vowels & voiced
// consonants, noise center frequencies для fricatives/stops. Durations
// in seconds. Voice synthesis: sawtooth carrier at F0 (pitch) → parallel
// bandpass filters at F1/F2/F3 → mix. Voiceless: white noise → bandpass
// at noise center.
const RUSSIAN_FORMANTS = {
  // Vowels — full formants
  'а': {F: [700, 1100, 2500], type: 'vowel', dur: 0.11},
  'я': {F: [500, 1700, 2500], type: 'vowel', dur: 0.11},
  'о': {F: [500, 800, 2500],  type: 'vowel', dur: 0.11},
  'ё': {F: [400, 1000, 2500], type: 'vowel', dur: 0.11},
  'у': {F: [300, 600, 2500],  type: 'vowel', dur: 0.11},
  'ю': {F: [300, 800, 2500],  type: 'vowel', dur: 0.11},
  'э': {F: [500, 1700, 2500], type: 'vowel', dur: 0.11},
  'е': {F: [400, 2000, 2500], type: 'vowel', dur: 0.11},
  'и': {F: [300, 2300, 3000], type: 'vowel', dur: 0.11},
  'ы': {F: [350, 1500, 2500], type: 'vowel', dur: 0.11},
  // Sonorants — voiced, longer чтобы Russian consonant clusters breathed.
  // «звёзды» = з-в-ё-з-д-ы — должно быть narrative weight на consonants,
  // не sprint через vowels (что и звучало Chinese-monotonic).
  'м': {F: [250, 1000, 2200], type: 'sonorant', dur: 0.09},
  'н': {F: [250, 1700, 2700], type: 'sonorant', dur: 0.09},
  'л': {F: [350, 1100, 2700], type: 'sonorant', dur: 0.09},
  'р': {F: [400, 1300, 2700], type: 'sonorant', dur: 0.08},
  'й': {F: [300, 2200, 3000], type: 'sonorant', dur: 0.06},
  // Voiced consonants — formants с tone
  'в': {F: [200, 1000, 2200], type: 'voiced', dur: 0.05},
  'б': {F: [200, 1000, 2200], type: 'voiced', dur: 0.04},
  'д': {F: [200, 1700, 2500], type: 'voiced', dur: 0.04},
  'г': {F: [200, 1000, 2300], type: 'voiced', dur: 0.04},
  'з': {F: [200, 4000, 5000], type: 'voiced', dur: 0.06},
  'ж': {F: [200, 1500, 2500], type: 'voiced', dur: 0.06},
  // Voiceless — noise burst, no F0 tone
  'п': {noiseCenter: 800,  type: 'stop',      dur: 0.04, gap: 0.02},
  'т': {noiseCenter: 4000, type: 'stop',      dur: 0.04, gap: 0.02},
  'к': {noiseCenter: 2500, type: 'stop',      dur: 0.04, gap: 0.02},
  'с': {noiseCenter: 6000, type: 'fricative', dur: 0.08},
  'ш': {noiseCenter: 3000, type: 'fricative', dur: 0.09},
  'щ': {noiseCenter: 4000, type: 'fricative', dur: 0.10},
  'ц': {noiseCenter: 5000, type: 'affricate', dur: 0.06},
  'ч': {noiseCenter: 3500, type: 'affricate', dur: 0.06},
  'ф': {noiseCenter: 1500, type: 'fricative', dur: 0.07},
  'х': {noiseCenter: 1500, type: 'fricative', dur: 0.06},
  // Soft/hard sign — brief silence
  'ь': {type: 'silence', dur: 0.02},
  'ъ': {type: 'silence', dur: 0.02},
  ' ': {type: 'silence', dur: 0.10},
  ',': {type: 'silence', dur: 0.10},
  '.': {type: 'silence', dur: 0.20},
  '!': {type: 'silence', dur: 0.20},
  '?': {type: 'silence', dur: 0.20},
};

function quantizePentatonic(phase) {
  // Map phase ∈ [0, 2π] → nearest semitone в pentatonic scale × octaves
  // covered. Range covers 2 octaves so substrate spans some musical interval.
  const semitoneFloat = (phase / (2 * Math.PI)) * 24;  // 2 octaves
  const octave = Math.floor(semitoneFloat / 12);
  const within = semitoneFloat - octave * 12;
  // Snap к closest pentatonic note
  let best = PENTATONIC_SEMITONES[0];
  let bestDist = Math.abs(within - best);
  for (const s of PENTATONIC_SEMITONES) {
    const d = Math.abs(within - s);
    if (d < bestDist) { bestDist = d; best = s; }
  }
  return octave * 12 + best;
}

class BaddleAudio {
  constructor() {
    this.ctx = null;
    this.master = null;
    this.filter = null;
    this.voicesGain = null;   // 64 cortical voices — main organ
    this.eventsGain = null;   // bells / flashes / beats (transients)
    this.breathLFO = null;
    this.breathLFOGain = null;
    this.units = [];  // [{osc, gain}] × 64
    this.running = false;
    // Master + per-channel gains (0..1). Default voices loudest, events
    // softer (already loud transients), breath moderate.
    this.masterVolume = 0.20;
    this.channelVolumes = { voices: 0.45, events: 0.85, breath: 0.5 };
    this._lastEventTs = -Infinity;
    this._lastChem = null;
    this._unitTimbres = [];
    this.activationGate = 0.30;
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
    // Output chain: per-channel gains → master → biquad → speakers.
    // voices = 64 oscillators, events = transient bell/flash/beat/chime,
    // breath LFO modulates voicesGain.gain only (events стабильно).
    this.master = ctx.createGain();
    this.master.gain.value = 0.0;
    this.filter = ctx.createBiquadFilter();
    this.filter.type = 'lowpass';
    this.filter.frequency.value = 2000;  // mod by DA
    this.filter.Q.value = 0.7;
    this.master.connect(this.filter).connect(ctx.destination);

    this.voicesGain = ctx.createGain();
    this.voicesGain.gain.value = this.channelVolumes.voices;
    this.voicesGain.connect(this.master);

    this.eventsGain = ctx.createGain();
    this.eventsGain.gain.value = this.channelVolumes.events;
    this.eventsGain.connect(this.master);
    // AnalyserNode tap on eventsGain — UI meter polls eventsLevel() to see
    // когда substrate «говорит» (speech sequence emits через eventsGain).
    this.eventsAnalyser = ctx.createAnalyser();
    this.eventsAnalyser.fftSize = 512;
    this.eventsGain.connect(this.eventsAnalyser);
    this._eventsLevelBuf = new Float32Array(this.eventsAnalyser.fftSize);

    // Breath LFO — slow sine ~0.2 Hz modulating voices channel only
    // (transient events не должны прыгать с breath rhythm)
    this.breathLFO = ctx.createOscillator();
    this.breathLFO.type = 'sine';
    this.breathLFO.frequency.value = 0.2;
    this.breathLFOGain = ctx.createGain();
    this.breathLFOGain.gain.value = 0.0;  // depth, set от channelVolumes.breath × ACh
    this.breathLFO.connect(this.breathLFOGain);
    this.breathLFOGain.connect(this.voicesGain.gain);
    this.breathLFO.start();

    // 64 oscillator bank. Lower octaves (E 165-330 Hz / I 82-165 Hz) +
    // pentatonic quantize keeps cluster warm и tonal regardless of phase
    // distribution.
    for (let i = 0; i < 64; i++) {
      const osc = ctx.createOscillator();
      // E units sine, I triangle (Dale's law от cortical_resonator).
      // Initial guess — first 20% E, rest I (subtractive paradigm default).
      const isE = (i / 64) < 0.2;
      osc.type = isE ? 'sine' : 'triangle';
      this._unitTimbres.push(osc.type);
      const baseFreq = isE ? 165 : 82;
      osc.frequency.value = baseFreq * (1 + 0.05 * (i / 64));
      const gain = ctx.createGain();
      gain.gain.value = 0;
      osc.connect(gain).connect(this.voicesGain);
      osc.start();
      this.units.push({ osc, gain });
    }
  }

  /**
   * RMS level on eventsGain output ∈ [0, 1] (0 = silent, 1 = clipping).
   * UI polls для visualizing когда substrate говорит. Returns 0 если
   * audio engine off.
   */
  eventsLevel() {
    if (!this.running || !this.eventsAnalyser) return 0;
    this.eventsAnalyser.getFloatTimeDomainData(this._eventsLevelBuf);
    let sumSq = 0;
    for (let i = 0; i < this._eventsLevelBuf.length; i++) {
      sumSq += this._eventsLevelBuf[i] * this._eventsLevelBuf[i];
    }
    return Math.sqrt(sumSq / this._eventsLevelBuf.length);
  }

  setChannelVolume(channel, v) {
    v = Math.max(0, Math.min(1, +v));
    this.channelVolumes[channel] = v;
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    if (channel === 'voices' && this.voicesGain) {
      this.voicesGain.gain.setTargetAtTime(v, now, 0.15);
    } else if (channel === 'events' && this.eventsGain) {
      this.eventsGain.gain.setTargetAtTime(v, now, 0.15);
    }
    // breath updates через updateState (depth = channelVolumes.breath × ACh)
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

      // Phase → pentatonic semitone в 2-octave range. E sits на верхней
      // октаве (165-660 Hz), I на нижней (82-330 Hz). Quantize кладёт
      // частоту на ближайшую ноту minor pent — кластер из 64 голосов
      // всегда звучит музыкально, без horror-chorus dissonance.
      const baseFreq = isE ? 165 : 82;
      const semitone = quantizePentatonic(phase);
      const freq = baseFreq * Math.pow(2, semitone / 12);

      // Gate — silent units (activation ниже gate) не звучат. Substrate
      // surfacing только active cluster, не constant 64-voice wash.
      let targetGain = 0;
      if (act >= this.activationGate) {
        const aboveGate = (act - this.activationGate) / (1 - this.activationGate);
        const norm = isE ? 32 : 18;  // I weighted heavier (warm bass)
        targetGain = (aboveGate * aboveGate) / norm;
      }

      // Slower smoothing → fewer glissando swoops, calmer evolution
      this.units[i].osc.frequency.setTargetAtTime(freq, now, 0.18);
      this.units[i].gain.gain.setTargetAtTime(targetGain, now, 0.20);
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

    // ACh (plasticity) → breath LFO depth scaled by user channel slider.
    // Substrate's breath rocks voices gain — substrate visibly breathes.
    const breathBase = 0.08 + 0.30 * Math.max(0, Math.min(1, ach));
    const breathDepth = breathBase * Math.max(0, Math.min(1, this.channelVolumes.breath));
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
    // Recall bell disabled — speakText surfaces actual memory text instead,
    // bell ping был redundant + busy при flood of wave-observer recalls.
    if (kind === 'focus') {
      this._brightFlash();
    } else if (kind === 'dissonance') {
      this._beat();
    } else if (kind === 'spontaneous') {
      this._gentleChime();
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
    gain.gain.linearRampToValueAtTime(0.12, now + 0.01);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 1.8);
    osc.connect(gain).connect(this.eventsGain);
    osc.start(now);
    osc.stop(now + 1.9);
  }

  _brightFlash() {
    const ctx = this.ctx;
    const now = ctx.currentTime;
    // Brief boost across E voices — gentle chord swell
    for (let i = 0; i < this.units.length; i++) {
      const isE = this._unitTimbres[i] === 'sine';
      if (!isE) continue;
      const g = this.units[i].gain.gain;
      const cur = g.value;
      g.cancelScheduledValues(now);
      g.setValueAtTime(cur, now);
      g.linearRampToValueAtTime(cur + 0.015, now + 0.1);
      g.linearRampToValueAtTime(cur, now + 0.7);
    }
  }

  _beat() {
    // Dissonance — single low warble, не «horror dual-detuned» pair.
    // Single oscillator с slow frequency mod feels uncertain, not threatening.
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.value = 165;
    osc.frequency.linearRampToValueAtTime(155, now + 0.4);
    osc.frequency.linearRampToValueAtTime(165, now + 0.8);
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(0.06, now + 0.08);
    gain.gain.linearRampToValueAtTime(0, now + 0.85);
    osc.connect(gain).connect(this.eventsGain);
    osc.start(now);
    osc.stop(now + 0.9);
  }

  _gentleChime() {
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.value = 392;  // G4 — pentatonic-friendly mid bell
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(0.05, now + 0.05);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 1.4);
    osc.connect(gain).connect(this.eventsGain);
    osc.start(now);
    osc.stop(now + 1.5);
  }

  /**
   * Speak a stored phase pattern — substrate's «голос».
   *
   * Vocal timbre via sawtooth (rich harmonics) → BiquadFilter bandpass
   * (~800 Hz, Q=6) shapes spectrum к approx F1 formant region — vowel-like
   * resonance. Sawtooth core mixed с sine sub (octave down, warm body) +
   * sine 2nd harmonic (overtone shimmer). 5 Hz vibrato 1.5% depth animates.
   *
   * Это не TTS — substrate's stored activity wave audible через formant filter.
   */
  speakPhrase(phases, opts) {
    if (!this.running || !this.ctx || !phases || !phases.length) {
      return Promise.resolve();
    }
    const ctx = this.ctx;
    const startAt = ctx.currentTime + 0.02;
    const noteSpacing = (opts && opts.noteSpacing) || 0.14;
    const noteDuration = (opts && opts.noteDuration) || 0.5;
    const baseFreq = (opts && opts.baseFreq) || 110;  // A2
    const peakGain = (opts && opts.peakGain) || 0.20;
    // Per-phrase formant — different vowel character каждый phrase
    // (rotates через 4 vowel-ish formant centers for variety)
    const formants = [800, 1100, 600, 1400];
    const formantCenter = formants[Math.floor(Math.random() * formants.length)];
    // Layer stack — sawtooth filter'd (voice) + sine sub + sine harmonic
    const layers = [
      { type: 'sawtooth', ratio: 1, gain: 1.0, filtered: true },
      { type: 'sine',     ratio: 0.5, gain: 0.5, filtered: false },  // sub
      { type: 'sine',     ratio: 2, gain: 0.18, filtered: false },   // shimmer
    ];
    for (let i = 0; i < phases.length; i++) {
      const semitone = quantizePentatonic(+phases[i] || 0);
      const freq = baseFreq * Math.pow(2, semitone / 12);
      const onset = startAt + i * noteSpacing;
      const off = onset + noteDuration;
      for (const layer of layers) {
        const osc = ctx.createOscillator();
        osc.type = layer.type;
        osc.frequency.value = freq * layer.ratio;
        // Vibrato — 5 Hz LFO modulates pitch
        const vibratoLFO = ctx.createOscillator();
        vibratoLFO.frequency.value = 5;
        const vibratoDepth = ctx.createGain();
        vibratoDepth.gain.value = freq * layer.ratio * 0.015;
        vibratoLFO.connect(vibratoDepth).connect(osc.frequency);
        const gain = ctx.createGain();
        gain.gain.setValueAtTime(0, onset);
        gain.gain.linearRampToValueAtTime(peakGain * layer.gain, onset + 0.03);
        gain.gain.exponentialRampToValueAtTime(0.001, off);
        // Filter sawtooth через bandpass — formant shaping. Lower Q (3 vs 6)
        // softens resonance ring — less «horror echo», more vowel-warm.
        if (layer.filtered) {
          const bp = ctx.createBiquadFilter();
          bp.type = 'bandpass';
          bp.frequency.value = formantCenter;
          bp.Q.value = 3;
          osc.connect(bp).connect(gain).connect(this.eventsGain);
        } else {
          osc.connect(gain).connect(this.eventsGain);
        }
        osc.start(onset);
        vibratoLFO.start(onset);
        osc.stop(off + 0.05);
        vibratoLFO.stop(off + 0.05);
      }
    }
    const totalSec = phases.length * noteSpacing + noteDuration;
    return new Promise(resolve => setTimeout(resolve, totalSec * 1000));
  }

  /**
   * Synthesize one phoneme via formant filter model. Vowels & sonorants:
   * sawtooth at F0 (pitch) → parallel bandpass(F1, F2, F3) → mix. Voiceless:
   * white noise → bandpass(center) → envelope.
   *
   * Returns end time (sec) for chaining next phoneme.
   */
  _synthPhoneme(char, startAt, F0, opts) {
    const ctx = this.ctx;
    const data = RUSSIAN_FORMANTS[char];
    if (!data) return startAt;  // unknown char — skip
    // 2.0× по умолчанию — slower speech, vowels sustain
    const baseDurScale = (opts && opts.durScale ? opts.durScale : 2.0);
    const dur = baseDurScale * data.dur;
    const out = this.eventsGain;

    if (data.type === 'silence') {
      return startAt + dur;
    }

    if (data.F) {
      // **Real voice synthesis architecture**: sawtooth glottal source →
      // cascade of peaking biquad filters (one per formant). Peaking
      // filters boost a band around F1/F2/F3 by dB gain, leaving others
      // pass through. Cascaded gives natural vowel timbre.
      // Sawtooth at F0 имеет богатый harmonic spectrum — formant filters
      // emphasize specific harmonics, как vocal tract физически делает.
      const peak = (opts && opts.peak) ? opts.peak : 0.30;
      const attack = data.type === 'sonorant' ? 0.025 : 0.035;
      const release = Math.min(0.10, dur * 0.55);

      // Vibrato applied к source pitch
      const vibrato = ctx.createOscillator();
      vibrato.frequency.value = 5;
      const vibratoBus = ctx.createGain();
      vibratoBus.gain.value = 2.5;
      vibrato.connect(vibratoBus);
      const jitterF0 = F0 + (Math.random() - 0.5) * 6;

      // Glottal source — sawtooth at F0 (rich harmonics)
      const source = ctx.createOscillator();
      source.type = 'sawtooth';
      source.frequency.value = jitterF0;
      vibratoBus.connect(source.frequency);

      // Pre-emphasis lowpass — kill highs above 4kHz (вокальный tract
      // не передаёт so much above)
      const preLP = ctx.createBiquadFilter();
      preLP.type = 'lowpass';
      preLP.frequency.value = 4500;
      preLP.Q.value = 0.5;

      // Cascade of peaking filters — формант peaks на F1/F2/F3
      // dB gains: F1 dominant (vowel character), F2 secondary, F3 sheen
      const formantQ = [4, 5, 6];
      const formantDB = [22, 18, 12];
      const filters = [];
      for (let i = 0; i < data.F.length; i++) {
        const f = ctx.createBiquadFilter();
        f.type = 'peaking';
        f.frequency.value = data.F[i];
        f.Q.value = formantQ[i] || 5;
        f.gain.value = formantDB[i] || 10;
        filters.push(f);
      }

      // Envelope
      const envelope = ctx.createGain();
      envelope.gain.setValueAtTime(0, startAt);
      envelope.gain.linearRampToValueAtTime(peak, startAt + attack);
      envelope.gain.setValueAtTime(peak, startAt + dur - release);
      envelope.gain.linearRampToValueAtTime(0, startAt + dur);

      // Wire cascade: source → preLP → F1 → F2 → F3 → envelope → out
      let node = source;
      node = node.connect(preLP);
      for (const f of filters) {
        node = node.connect(f);
      }
      node.connect(envelope).connect(out);

      // Breath noise floor — adds organic «vocal cord» texture
      const noiseLen = Math.max(1, Math.floor(ctx.sampleRate * dur));
      const noiseBuf = ctx.createBuffer(1, noiseLen, ctx.sampleRate);
      const noiseCh = noiseBuf.getChannelData(0);
      for (let i = 0; i < noiseLen; i++) noiseCh[i] = (Math.random() - 0.5) * 0.5;
      const noiseSrc = ctx.createBufferSource();
      noiseSrc.buffer = noiseBuf;
      const noiseFilter = ctx.createBiquadFilter();
      noiseFilter.type = 'bandpass';
      noiseFilter.frequency.value = 1000;
      noiseFilter.Q.value = 0.5;
      const noiseGain = ctx.createGain();
      noiseGain.gain.setValueAtTime(0, startAt);
      noiseGain.gain.linearRampToValueAtTime(peak * 0.05, startAt + attack);
      noiseGain.gain.setValueAtTime(peak * 0.05, startAt + dur - release);
      noiseGain.gain.linearRampToValueAtTime(0, startAt + dur);
      noiseSrc.connect(noiseFilter).connect(noiseGain).connect(out);
      noiseSrc.start(startAt);
      noiseSrc.stop(startAt + dur + 0.02);

      vibrato.start(startAt);
      vibrato.stop(startAt + dur + 0.05);
      source.start(startAt);
      source.stop(startAt + dur + 0.05);
      return startAt + dur;
    }

    if (data.noiseCenter !== undefined) {
      // Voiceless — white noise burst через bandpass
      const sampleCount = Math.max(1, Math.floor(ctx.sampleRate * dur));
      const buffer = ctx.createBuffer(1, sampleCount, ctx.sampleRate);
      const channel = buffer.getChannelData(0);
      for (let i = 0; i < sampleCount; i++) channel[i] = Math.random() * 2 - 1;
      const noise = ctx.createBufferSource();
      noise.buffer = buffer;
      const bp = ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.value = data.noiseCenter;
      bp.Q.value = 3;
      const envelope = ctx.createGain();
      const peak = (opts && opts.peak) ? opts.peak * 0.7 : 0.13;
      const gapBefore = data.gap || 0;  // brief silence before stops
      const onset = startAt + gapBefore;
      envelope.gain.setValueAtTime(0, onset);
      envelope.gain.linearRampToValueAtTime(peak, onset + 0.005);
      envelope.gain.linearRampToValueAtTime(0, onset + dur);
      noise.connect(bp).connect(envelope).connect(out);
      noise.start(onset);
      noise.stop(onset + dur + 0.01);
      return startAt + dur + gapBefore;
    }
    return startAt + dur;
  }

  /**
   * Speak text как Russian phoneme sequence. Substrate's «голос» pronounces
   * actual words via formant synthesis. Stored phases drive pitch contour
   * (F0 modulation over phrase) + tempo. Chem axes modulate brightness.
   */
  speakText(text, phases, opts) {
    if (!this.running || !this.ctx || !text) return Promise.resolve();
    const ctx = this.ctx;
    const out = this.eventsGain;
    const baseF0 = (opts && opts.baseF0) || 130;
    const maxChars = (opts && opts.maxChars) || 50;
    // Clean: strip markdown, collapse spaces, truncate
    let clean = String(text).toLowerCase()
      .replace(/[*_#>«»"`~()\[\]{}]/g, ' ')
      .replace(/[—–-]/g, ' ')
      .replace(/\s+/g, ' ').trim();
    if (clean.length > maxChars) {
      const cut = clean.substring(0, maxChars);
      const lastDot = Math.max(
        cut.lastIndexOf('.'), cut.lastIndexOf('!'), cut.lastIndexOf('?'),
      );
      const lastSpace = cut.lastIndexOf(' ');
      clean = cut.substring(
        0,
        lastDot > maxChars / 2 ? lastDot + 1 :
          (lastSpace > 0 ? lastSpace : cut.length),
      );
    }
    const chars = clean.split('');
    if (!chars.length) return Promise.resolve();

    const phaseArr = (phases && phases.length) ? phases : [0];
    const tempo = (opts && opts.tempo) || 1.0;
    const peak = (opts && opts.peak) || 0.30;

    const startT = ctx.currentTime + 0.05;

    // ── Persistent voice channel — ONE sawtooth + ONE filter cascade,
    // formant frequencies scheduled с linearRampToValueAtTime between
    // phonemes. Это даёт gliding transitions — vowels связываются в слова.
    const source = ctx.createOscillator();
    source.type = 'sawtooth';
    source.frequency.setValueAtTime(baseF0, startT);

    const vibrato = ctx.createOscillator();
    vibrato.frequency.value = 5;
    const vibratoBus = ctx.createGain();
    vibratoBus.gain.value = 2.5;
    vibrato.connect(vibratoBus).connect(source.frequency);

    const preLP = ctx.createBiquadFilter();
    preLP.type = 'lowpass';
    preLP.frequency.value = 4500;
    preLP.Q.value = 0.5;

    // Three peaking formant filters
    const formants = [];
    const initialF = [700, 1200, 2500];  // neutral schwa-like start
    const formantQ = [4, 5, 6];
    const formantDB = [22, 18, 12];
    for (let i = 0; i < 3; i++) {
      const f = ctx.createBiquadFilter();
      f.type = 'peaking';
      f.frequency.setValueAtTime(initialF[i], startT);
      f.Q.value = formantQ[i];
      f.gain.value = formantDB[i];
      formants.push(f);
    }

    const env = ctx.createGain();
    env.gain.setValueAtTime(0, startT);

    // Wire cascade
    source.connect(preLP).connect(formants[0])
          .connect(formants[1]).connect(formants[2])
          .connect(env).connect(out);

    // Walk phonemes — schedule formant + envelope + F0 ramps
    let cursor = startT + 0.005;
    let pIdx = 0;
    const transitionDur = 0.080;  // 80ms glide — overlap между phonemes
    const consonantNoiseSources = [];  // overlay для voiceless

    // Precompute total phrase length чтобы знать когда делать sentence-end fall
    let estimatedTotalDur = 0;
    for (const ch of chars) {
      const d = RUSSIAN_FORMANTS[ch];
      if (!d) continue;
      estimatedTotalDur += (d.dur * 1.5) / tempo;
    }
    const sentenceFallStart = cursor + estimatedTotalDur - 0.20;

    for (const ch of chars) {
      const data = RUSSIAN_FORMANTS[ch];
      if (!data) { pIdx++; continue; }
      const dur = (data.dur * 2.0) / tempo;
      // Phase-modulated F0 contour — ±5 Hz only (Russian flat intonation,
      // не tonal). Per-phoneme variations были too much, sounded Chinese.
      const phaseFrac = phaseArr[pIdx % phaseArr.length] / (2 * Math.PI);
      const F0target = baseF0 + (phaseFrac - 0.5) * 10;
      source.frequency.linearRampToValueAtTime(F0target, cursor + transitionDur);

      if (data.type === 'silence') {
        env.gain.linearRampToValueAtTime(0, cursor + 0.020);
        env.gain.setValueAtTime(0, cursor + dur);
        cursor += dur;
        pIdx++;
        continue;
      }

      if (data.F) {
        // Voiced — ramp formants к phoneme's targets. Envelope stays high
        // (continuous carrier — wave не дробится между phonemes).
        for (let i = 0; i < 3; i++) {
          formants[i].frequency.linearRampToValueAtTime(
            data.F[i], cursor + transitionDur,
          );
        }
        // Только initial ramp up если первая phoneme; иначе hold peak
        env.gain.linearRampToValueAtTime(peak, cursor + 0.030);
      } else if (data.noiseCenter !== undefined) {
        // Voiceless — carrier continues at peak, noise overlay added
        // на top. Wave не обрывается; consonant character — burst spectrum.
        const gapBefore = data.gap || 0;
        const onset = cursor + gapBefore;

        const noiseLen = Math.max(1, Math.floor(ctx.sampleRate * dur));
        const noiseBuf = ctx.createBuffer(1, noiseLen, ctx.sampleRate);
        const ch_buf = noiseBuf.getChannelData(0);
        for (let i = 0; i < noiseLen; i++) ch_buf[i] = Math.random() * 2 - 1;
        const noise = ctx.createBufferSource();
        noise.buffer = noiseBuf;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.value = data.noiseCenter;
        bp.Q.value = 3;
        const nGain = ctx.createGain();
        nGain.gain.setValueAtTime(0, onset);
        nGain.gain.linearRampToValueAtTime(peak * 0.45, onset + 0.005);
        nGain.gain.linearRampToValueAtTime(0, onset + dur);
        noise.connect(bp).connect(nGain).connect(out);
        noise.start(onset);
        noise.stop(onset + dur + 0.02);
        consonantNoiseSources.push(noise);
        // Carrier continues — do NOT drop env. Continuous wave underlies
        // through consonant; perceptually noise is the «attack» on top.
      }
      cursor += dur;
      pIdx++;
    }

    // Sentence-end pitch fall (Russian statement intonation drop)
    if (cursor > startT + 0.25) {
      source.frequency.linearRampToValueAtTime(
        baseF0 - 15, cursor + 0.05,
      );
    }
    // Final fade out
    env.gain.linearRampToValueAtTime(0, cursor + 0.10);

    source.start(startT);
    vibrato.start(startT);
    const endT = cursor + 0.12;
    source.stop(endT);
    vibrato.stop(endT);

    const totalSec = endT - ctx.currentTime;
    return new Promise(
      resolve => setTimeout(resolve, Math.max(50, totalSec * 1000 + 50)),
    );
  }

  /**
   * Duck voices channel during sequence — bring drone к 30% of normal so
   * speech audible above it. Restore on completion.
   */
  _duckVoices(targetRatio) {
    if (!this.voicesGain || !this.ctx) return null;
    const now = this.ctx.currentTime;
    const baseGain = this.channelVolumes.voices || 0.7;
    this.voicesGain.gain.cancelScheduledValues(now);
    this.voicesGain.gain.setValueAtTime(this.voicesGain.gain.value, now);
    this.voicesGain.gain.linearRampToValueAtTime(
      baseGain * targetRatio, now + 0.25,
    );
    return baseGain;
  }

  _unduckVoices(baseGain) {
    if (!this.voicesGain || !this.ctx || baseGain == null) return;
    const now = this.ctx.currentTime;
    this.voicesGain.gain.cancelScheduledValues(now);
    this.voicesGain.gain.setValueAtTime(this.voicesGain.gain.value, now);
    this.voicesGain.gain.linearRampToValueAtTime(baseGain, now + 0.5);
  }

  /**
   * Sequence multiple resonance items — each item gets a speakPhrase,
   * spaced с gap. Branch transitions get a longer pause (700ms vs 220ms).
   * Drone ducks к 30% during sequence — speech audible above hum.
   */
  async speakResonanceItems(items, onItemStart) {
    if (!items || !items.length) return;
    const baseGain = this._duckVoices(0.25);
    try {
      let prevBranch = null;
      for (let i = 0; i < items.length; i++) {
        const currentBranch = items[i].branch_label;
        if (prevBranch !== null && currentBranch !== prevBranch) {
          await new Promise(r => setTimeout(r, 700));  // branch break
        }
        if (onItemStart) {
          try { onItemStart(i); } catch (e) {}
        }
        const phases = items[i].phases || [];
        const text = items[i].text || '';
        const source = items[i].source || '';
        // Voice memories (source="voice") — no semantic text, just stored
        // phase pattern. Play through speakPhrase (pent melody) — substrate
        // «echoes» recalled wave fragment без TTS.
        // Text-bound memories — phoneme formant synth pronounces words.
        if (source === 'voice') {
          await this.speakPhrase(phases);
        } else if (text && text.trim().length > 0) {
          await this.speakText(text, phases);
        } else {
          await this.speakPhrase(phases);
        }
        await new Promise(r => setTimeout(r, 300));
        prevBranch = currentBranch;
      }
    } finally {
      this._unduckVoices(baseGain);
    }
  }
}

window.__baddleAudio = new BaddleAudio();
