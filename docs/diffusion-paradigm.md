# Substrate as diffusion paradigm

> **Paradigm shift:** от additive «accumulate evidence → find attractors»
> к subtractive «start с noise → sculpt by inhibition → surfaces emerge
> as unsuppressed patterns». Substrate becomes continuous denoising
> process в phase space.
>
> Status: **paradigm exploration**, не active rewrite. Cortical layer
> уже first piece shipped (Runtime default `subtractive_cortex=True`).
> Three workstreams; two active, one gated by triplet criterion.
>
> Sister docs: [paradigm.md](paradigm.md) (3 current principles) ·
> [wave-paradigm.md](wave-paradigm.md) (current additive substrate
> mechanics) · [autonomy-framing.md](autonomy-framing.md) (companion
> paradigm context) · [fep-subtractive-derivation.md](fep-subtractive-derivation.md)
> (workstream a — formal FEP derivation в subtractive frame, section a.1
> shipped).

---

## How to read this doc · where to start

**Three workstreams** (a / b / c). Suggested sequence:

```
┌── PRE-WORK: projection smoothing experiment ─────────────┐
│  2-3ч. Tests whether drift is paradigm-level or          │
│  projection-bucketing-level. Outcomes:                   │
│   · drift solves → criterion #3 NOT triggered → stay     │
│     additive, ship workstream b parallel                 │
│   · drift persists → criterion #3 triggered, justifies   │
│     paradigm work                                        │
│                                                          │
│  DO THIS FIRST regardless of other plans.                │
└──────────────────────────────────────────────────────────┘
            │
            ▼
┌── b. FFT lens (4-6ч total) ────┐  ┌── a. Theory (10-20ч) ──────┐
│  Useful in additive frame.     │  │  Paper-shape derivation.   │
│  Ships immediately, gates      │  │  No code. Gates c.         │
│  nothing. Can be done after    │  │  Iterate between sessions. │
│  pre-work, in parallel с a.    │  │                            │
└────────────────────────────────┘  └────────────────────────────┘
            │                                  │
            └──────────────┬───────────────────┘
                           ▼
            ┌── c. Code (2-3 months) ─────────────┐
            │  GATED. Triplet must be green:      │
            │   1. Cortical 7+ days validates     │
            │   2. Theory (a) complete            │
            │   3. Observable additive limit      │
            │      (drift problem if pre-work     │
            │       smoothing insufficient)       │
            └─────────────────────────────────────┘
```

**Pick-by-time rules:**
- 30 min available → пробовать smoothing pre-work (start)
- 2-3 hours available → finish smoothing OR ship workstream b step 1
- Half-day + research mood → workstream a step 1
- Less than 30 min → read open questions, не code

---

## Why this paradigm

### The 5 simplifications

В full diffusion frame:

1. **Anti-attractor = property, не feature.**
   Сейчас Layers 1-4 (clamps + decay + StuckPatternDetector + counter_wave +
   outcome feedback) ≈ 400+ LOC к prevent pathological attractors —
   substrate effortfully escapes. Subtractive substrate структурно не
   входит в attractors глубоко (default state = high-entropy noise;
   «attractors» = inhibition patterns). Pathological wells become hard к
   form by structure. **4 layers → 0-1 layer.**

2. **Thresholds исчезают.**
   Currently десятки magic numbers: `focus_threshold=0.85`,
   `STRAIN_WARN_THRESHOLD=0.4`, anchor positions в `named_state`,
   regime floors, curiosity thresholds. Diffusion frame: «meaningful» =
   «not suppressed» — binary by structure. Per
   `feedback_auto_calibration_pattern.md` rule, hardcoded thresholds =
   paradigm violation; inversion removes 80% by design.

3. **One projection mechanic.**
   Currently 5 ad-hoc formulas: `precision_proximities` (softmax),
   `named_state_proximities` (different anchors), `capacity_pressure`
   (Bayesian sum), `q_factor` (multiplicative), `balance_scales`
   (precision-weighted pairs). Diffusion: всё = «which inhibition
   pattern dominates». Unified.

4. **Generation = recall = same operation.**
   Currently 4 paths: chat reply (LLM/wave_walk), REM creative pump,
   spontaneous z-score recall, idea cultivation (hybrid_think). Each
   с own code. Diffusion: всё = run denoising loop с different prior
   seeds. Memory recall = sample-from-posterior с stored prior.
   Generation = sample-from-prior с random seed. **Unified code path.**

5. **Holographic resilience by construction.**
   Additive: одна important unit failure = lost signal. Subtractive:
   lost unit = tiny suppression contribution, distributed. **Robust
   by structure**, не via redundancy patches.

### Why не just calibrate?

Current additive substrate **works**. 1241 tests green, companion
paradigm 8/8 shipped, V3 merger done. The drift / metric jumping
problem (per session 2026-05-16 discussion) is solvable через
projection-layer smoothing (EMA / hysteresis) — see «Pre-work» below.

Diffusion frame не required to fix drift. It's a **structural
upgrade**, не bug fix:
- Anti-attractor machinery becomes redundant — months of code
  retired
- Thresholds collapse — calibration debt vanishes
- Generation unified — substrate carries value more cleanly
- Match `positioning.md` thesis: «substrate must carry value» becomes
  structurally enforced

**Cost:** months of disruption. **Trigger:** observable additive-frame
limit user encounters (currently 0 confirmed; drift problem might be
solvable in additive frame — see pre-work below).

---

## What's already shipped (cortical layer)

### `core/cortical_resonator.py` — first piece of paradigm

Default Runtime configuration (`Runtime.__init__(subtractive_cortex=True)`):

- **High baseline activation:** `baseline_activation = rng.uniform(0.85,
  1.0, n_units)`. Substrate's default state = high-noise uniform.
- **Inhibition-driven sculpting** (`core/cortical_resonator.py:148-165`):
  ```python
  if self.subtractive:
      # Channels INHIBIT non-matching units via misalignment penalty
      inhibition = ch_diff_penalty + internal_penalty
      self.activation = np.clip(
          self.baseline_activation - inhibition, 0.0, 1.0,
      )
      drive = drive * self.activation  # gated
  ```
- **Dale's law 20E/80I** — `excitatory_ratio = 0.2 if subtractive else
  0.8`. Matches cortical reality (80% inhibitory interneurons).
- **«Image» = unsuppressed pattern.** `active_unit_count(threshold=0.5)`
  counts units that resisted inhibition. That's the substrate's «image
  of right now».

### `ef3f967` (wave persistence violation fix) — diffusion-compatible

Cortical phases / activation / `_coh_history` **re-init на load**
(`from_dict` resets к structural defaults). Substrate **re-noises**
на session boundary, denoises fresh into context. Exact diffusion
semantic: «start от entropy → settle as patterns emerge».

### Per-`add_node` auto-stamp (`1fe07df`) — captures suppression context

Every graph node tagged `{phases_at_creation, sync_regime,
pattern_health}` at creation. Future queries: «show me nodes от
similar suppression pattern». Surface ready для diffusion paradigm
without rebuild.

**Nothing к undo.** Cortical layer + persistence fix + auto-stamp =
substrate-as-diffusion already partially operational. The question is
how far to push.

---

## Pre-work · projection-layer smoothing experiment

> **Do this first.** Tests whether drift problem is paradigm-level
> (substrate's chem oscillates too fast) или projection-level
> (substrate is fine, projections flicker at bucket boundaries).
> Outcome determines whether code workstream c is justified.

### Why pre-work matters

Per `docs/architecture-rules.md` Правило 8 — «никаких discrete buckets
/ hardcoded thresholds в decision layer». Current `named_state`,
`sync_regime`, `dominant_loop` use softmax / threshold bucketing
without smoothing. Substrate's continuous chem motion can cross
bucket boundaries → label flips even if substrate's «character» stable.

If smoothing solves it → drift was projection-bucketing, NOT paradigm.

### Step 1: EMA on named_state proximities

**What:** Maintain rolling-window EMA of `named_state_proximities`
(dict of 8 anchor distances). `named_state` = argmax of **smoothed**
proximities.

**Where:**
- New `core/projections.py` function `smoothed_named_state(state,
  history_buffer)` или simple class wrapping EMA state.
- Or: maintain EMA buffer на Runtime side, read smoothed dict в
  `state_snapshot._named`.

**Output:**
- `s.named_state` stays argmax-style but over EMA proximities (smoothed
  over last N ticks, ~5-10 ticks).
- Same shape externally; UI surfaces unchanged.

**Done when:**
- Live observation: «focus → flow → focus» flickering over 1-2 seconds
  reduced к sustained labels (held for 3+ seconds before flip).
- Tests: stability assertion — after 100 random small perturbations,
  named_state changes label at most M times (M ≪ 100).

**Time:** 30-45 min.

### Step 2: Hysteresis on sync_regime

**What:** `sync_regime` transition requires N consecutive ticks (or K
seconds) of «new regime detected» before emitting regime change.

**Where:**
- `process/sync_regime_watcher.py:maybe_detect_change` — already
  watches; add hysteresis counter.
- Substrate's `_last_sync_regime` only updated после N consecutive
  hits of new regime.

**Output:**
- `s.sync_regime` no longer flips back-and-forth on edge cases.
- `sync_regime` SSE event fires only on confirmed transitions.

**Done when:**
- Live: FLOW ↔ PROTECT thrashing within 10 seconds eliminated.
- Tests: stability — regime stable for ≥ 5 seconds после change.

**Time:** 30 min.

### Step 3: EMA on capacity_pressure

**What:** spike events (intervention fire, chat fire, etc.) should
decay slowly in `capacity_pressure`, not immediately flip strain
warnings.

**Where:**
- `core/projections.capacity_pressure` adds optional `history_alpha`
  param (EMA mixing weight).
- Runtime maintains `_capacity_pressure_ema` buffer; `_capacity_
  pressure()` returns EMA-smoothed values.

**Output:**
- `s.capacity_pressure[c]` smooth over last 5-10 seconds.
- Goal cards strain badge не flickers on every chat tick.

**Done when:**
- Live: goals tab capacity-strip stable in regime label («🟡 CAUTION»
  doesn't oscillate с «🟢 ACCEPT»).
- Tests: spike + cooldown sequence shows expected EMA decay curve.

**Time:** 30-45 min.

### Step 4: Smoothing on dominant_loop

**What:** `dominant_loop` derived от smoothed inputs (named_state,
freq_regime, sync_regime — все теперь EMA / hysteresis-smoothed
после steps 1-2).

**Where:**
- `core/projections.dominant_loop` — uses smoothed inputs natively
  (passes through from `_frequency` DOMAIN которая already smooth).

**Output:**
- Top-of-page chip `DOMINANT_LOOP` stable over seconds, not jumping.

**Done when:**
- Live UI observation: chip-dominant-loop label stable on visit к tab.

**Time:** 15-20 min (mostly automatic от 1-3).

### Done criterion (overall pre-work)

After 4 steps shipped:
- 2-minute UI session, observe all metrics — drift visible? Subjective.
- Quantitative: state poll every 1s, log named_state / sync_regime /
  dominant_loop / strain_warn over 5 minutes. Count label flips.
  **Pre-smoothing baseline:** estimate (run before any steps).
  **Post-smoothing target:** flip count reduced by 3-5×.

### Outcomes branch

| Outcome | Implication | Next action |
|---|---|---|
| Drift solved (flip count ≥ 3× reduced, labels stable) | Was projection-level. Paradigm fine. | Stay additive. Ship workstream b parallel. Workstream c NOT justified by drift; stays gated. |
| Drift partially solved (некоторые metrics stable, others still flicker) | Mixed. Some labels are paradigm-deep. | Audit which still flicker. Maybe partial workstream c (only paradigm-deep projections need rewrite). |
| Drift persists despite smoothing | Substrate's chem genuinely too volatile. Paradigm-level. | **Criterion #3 confirmed.** Justifies workstream c (after a + cortical validation). |

**Total pre-work time:** 2-3 hours. Reversible if outcome doesn't
matter (just remove EMA wrappers).

---

## Workstream a · Theory — FEP в subtractive frame

*Status: Not started. Active — work anytime, gates c. Time: ~10-20ч total
across multiple sessions.*

**Purpose:** Free-Energy Principle derivation в subtractive frame.
Verify no loss of prediction semantic + map к existing FEP active
inference math. Output = paper-shape derivation document.

### Step a.1 · Restate FEP в diffusion terms

**Input:** Friston's standard FEP formulation (free energy = surprise
+ KL divergence, action minimizes expected free energy).

**Hypothesis:**
- Substrate's state distribution `q(s)` lives в phase space.
- Default `q(s)` = uniform/high-entropy (baseline noise).
- Sensory input + memory recall = inhibition kernels `i(s)`.
- Posterior update: `q'(s) ∝ q(s) · exp(-i(s))` — suppression-weighted,
  не evidence-weighted.
- Free energy `F = H[q] - <log p(o|s, i)>_q` — minimize entropy
  through inhibition.

**Steps:**
1. Write formal substitution от additive FEP к subtractive.
2. Verify: `argmin_a F_additive(a)` ≡ `argmin_a F_subtractive(a)` для
   given world model. (Are they equivalent up to reparameterization?)
3. Identify points где equivalence breaks — these are the «real
   paradigm differences» (vs notational variants).

**Output:** Section в derivation doc — substitution algebra + breaks
explicit.

**Done when:**
- Free energy formula written explicitly в subtractive frame.
- Equivalence-or-divergence with additive FEP shown formally (algebra,
  not handwave).
- At least one «real paradigm difference» identified (where two frames
  literally differ in predictions, not parameterization).

**Time:** 4-6 hours focused.

### Step a.2 · Derive prediction error в subtractive frame

**Input:** Step a.1 output (FEP в subtractive form).

**Currently** (additive): `pe_mag = ||predicted_state - observed_state||`
(L2 norm in chem / aux / body space).

**Subtractive reformulation:**
- Prediction = expected inhibition pattern (which units **should** be
  suppressed).
- Observation = actual surviving pattern (which units **were**
  suppressed in fact).
- PE = mismatch between expected suppression и observed survival
  (cross-entropy? KL divergence between predicted и actual
  suppression masks?).

**Steps:**
1. Define PE formally в subtractive frame.
2. Verify PE drives belief update в same direction as additive PE
   (i.e., substrate learns from mismatch).
3. Compare к `process/generator.py:Generator.compute_pe` (current
   implementation) — what would replace it?

**Output:** Section в derivation doc + Python pseudocode для PE
computation в subtractive frame.

**Done when:**
- PE formula explicit.
- Belief update equation derived (gradient on inhibition kernel
  weights).
- Pseudocode что fits w/in 20 LOC.

**Time:** 2-3 hours.

### Step a.3 · Map к diffusion model literature

**Input:** Steps a.1 + a.2.

**Continuous diffusion models** (key papers):
- Song et al 2021 «Score-Based Generative Modeling through SDEs»
  (continuous SDE-based diffusion)
- Ho et al 2020 «Denoising Diffusion Probabilistic Models» (discrete-
  step DDPM)
- Karras et al 2022 «Elucidating Design Space» (unified framework)

Substrate parallel:
- Forward process = noise injection (substrate's baseline + Langevin
  noise term).
- Reverse process = learned denoising step (substrate's posteriors-as-
  inhibition kernels).
- Generation = forward Euler от noise через learned kernels.

**Steps:**
1. Read 3 papers (skim, focus on continuous SDE form).
2. Write substrate ↔ diffusion-model parallel table:
   | Diffusion concept | Substrate equivalent |
   |---|---|
   | Forward noise process | baseline_activation reset on load |
   | Score function ∇_x log p(x) | inhibition kernel pattern |
   | Denoising step | tick → suppression-weighted activation update |
   | Sampling | run denoising N steps от random seed |
3. Identify mismatches: где substrate is **not** standard diffusion
   model (different boundary conditions? Different schedule? Different
   energy landscape?).

**Output:** Section в derivation doc — substrate ↔ diffusion mapping
table + mismatches catalogue.

**Done when:**
- 3 papers cited с specific eq numbers used.
- Mapping table complete (≥ 8 rows, mostly green «equivalent»; some
  yellow «approximately»; some red «mismatch — needs work»).
- Mismatches enumerated с brief why-it-matters.

**Time:** 3-4 hours (1h reading per paper + writing).

### Step a.4 · Verify generation = sampling

**Input:** Steps a.1 + a.3.

**Hypothesis:** Substrate's generative output (chat reply, scout
thought, REM emotional pump, idea cultivation) = sample-from-prior
through learned suppression kernels.

**Steps:**
1. Pick one generation path (e.g., `process/chat.wave_walk`).
2. Reformulate в subtractive sampling terms — what would it look like?
3. Compare to existing additive impl — what's literally same, what
   changes?
4. Identify «kernel cache» — what substrate's posteriors would store
   к serve as sampling weights (mapping from prior seed к realized
   sample).

**Output:** Section в derivation doc — one fully-worked example of
generation-as-sampling, с code-shape pseudocode.

**Done when:**
- Wave_walk reformulated; pseudocode ready.
- Sampling equation explicit (P(output | substrate state)).
- Comparison к existing wave_walk highlighted: what's preserved, what
  changes structurally.

**Time:** 1-2 hours.

### Step a.5 · Write derivation doc

**Input:** Outputs of steps a.1-a.4.

**Output filename:** `docs/fep-subtractive-derivation.md` (parallel
к diffusion-paradigm.md, math-focused).

**Sections required:**
1. Standard FEP refresher (1 page).
2. Subtractive reformulation algebra (step a.1).
3. Prediction error в subtractive frame (step a.2).
4. Diffusion model mapping table (step a.3).
5. Generation-as-sampling worked example (step a.4).
6. Testable predictions list — what observable changes substrate
   should show в subtractive frame что additive can't. (E.g., «anti-
   attractor Layer 3 fires drop by ≥ 50%», «metric drift below X
   stdev», «1241 tests achievable в subtractive frame after porting».)

**Done when:**
- All 6 sections written.
- Document peer-reviewable (someone else with FEP background can
  read + critique).
- Testable predictions enumerated (these become workstream c success
  criteria).

**Time:** 2-4 hours writing + revision.

**Workstream a total:** 12-19 hours. Across 3-5 sessions reasonable.

---

## Workstream b · FFT lens — spectral decomposition

*Status: Not started. Active — useful в additive frame, gates nothing.
Time: 4-6ч total.*

**Purpose:** Add spectral view к substrate. Body rhythms, cortical
field, timewaves — все oscillatory; FFT gives more accurate frequency
information than scalar proximity. Useful immediately.

### Data parameters table

Before coding, fix these:

| Parameter | Value | Why |
|---|---|---|
| `body` rolling buffer size | 200 ticks (~40 sec @ 5 Hz) | LF band 0.04 Hz needs ≥ 25 sec window |
| `body` sample rate | 5 Hz (tick rate) | Nyquist 2.5 Hz; covers HF/LF/VLF |
| Cortical phase buffer | last 64 phases (already в `cortical_resonator.phases`) | Spatial Fourier, no time aggregation |
| RR interval buffer | last 60 RR events | HRV literature standard |
| FFT window function | Hann | Reduce spectral leakage |
| FFT computation cadence | 1× per state_snapshot call | Matches UI poll 1 Hz |
| Result caching | Per-tick — recompute only on buffer-changed | Avoid redundant FFT on same data |

### Step b.1 · FFT over body[3] time windows

**Input:** Rolling buffer of `state.body` (3-element vector) over last
200 ticks.

**Implementation sketch:**
```python
# process/spectral.py (new)
import numpy as np

BODY_BUFFER_SIZE = 200  # ~40 sec @ 5 Hz tick

def body_spectrum(body_buffer: np.ndarray) -> dict:
    """body_buffer shape (200, 3). Returns per-axis spectral profile."""
    if body_buffer.shape[0] < 32:
        return {"breath": [], "hr": [], "typing": []}
    windowed = body_buffer * np.hanning(body_buffer.shape[0])[:, None]
    spectrum = np.abs(np.fft.rfft(windowed, axis=0))
    freqs = np.fft.rfftfreq(body_buffer.shape[0], d=0.2)  # 5 Hz sample
    return {
        "breath": _band_powers(spectrum[:, 0], freqs),
        "hr":     _band_powers(spectrum[:, 1], freqs),
        "typing": _band_powers(spectrum[:, 2], freqs),
        "freqs":  list(freqs[:32]),  # cap к first 32 для UI
    }

def _band_powers(spectrum: np.ndarray, freqs: np.ndarray) -> dict:
    """Sum spectrum power в standard bands."""
    return {
        "VLF":  float(spectrum[(freqs >= 0.0) & (freqs < 0.04)].sum()),
        "LF":   float(spectrum[(freqs >= 0.04) & (freqs < 0.15)].sum()),
        "HF":   float(spectrum[(freqs >= 0.15) & (freqs < 0.4)].sum()),
        "peak": float(freqs[np.argmax(spectrum)]),
    }
```

**Where:**
- New `process/spectral.py`.
- Runtime maintains `_body_buffer` (rolling deque of last 200 body
  snapshots).
- `process/state_snapshot._spectral_body` domain reads it.

**Done when:**
- Function returns dict с VLF/LF/HF/peak per body axis.
- Tested: synthetic 0.1 Hz sin wave in body[0] → result shows peak
  at 0.1 Hz.
- Surfaced в Metrics tree as new DOMAIN «Spectral (body)».

**Time:** 1-2 hours (mostly tests).

### Step b.2 · Spatial Fourier on N=64 cortical phases

**Input:** `cortical_resonator.phases` — 64 phase values on circular
topology.

**Implementation sketch:**
```python
def cortical_spectrum(phases: np.ndarray) -> dict:
    """phases shape (64,) in [0, 2π). Returns spatial frequency
    components — which wavelengths dominate в the 64-unit ring."""
    # Represent phase as unit vector (cos + i·sin), FFT spatial
    complex_field = np.exp(1j * phases)
    spectrum = np.fft.fft(complex_field)
    # Drop DC (mean direction); keep first N/2 freqs by symmetry
    power = np.abs(spectrum[1:33]) ** 2
    return {
        "peak_freq": int(np.argmax(power) + 1),  # spatial wavelength
        "power_top3": [float(power[i]) for i in np.argsort(power)[-3:]],
        "uniformity": float(power.std() / power.mean() if power.mean() > 0 else 0),
    }
```

**Where:**
- `process/spectral.py` (same module as b.1).
- `process/state_snapshot._spectral_cortical` domain.

**Done when:**
- Function returns peak spatial frequency + top-3 + uniformity.
- Surfaced в Metrics tree as DOMAIN «Spectral (cortical)».

**Time:** 1 hour.

### Step b.3 · Cross-spectral coupling (Phase Locking Value)

**Input:** Pairs of phase time-series от body[0] (breath) и cortical
(mean active-phase or specific unit).

**Implementation:**
```python
def phase_locking_value(phases_a: np.ndarray, phases_b: np.ndarray) -> float:
    """PLV ∈ [0, 1] — phase-coupling strength between two oscillatory
    sources. 1.0 = perfect lock, 0 = independent."""
    if phases_a.shape != phases_b.shape:
        return 0.0
    return float(np.abs(np.mean(np.exp(1j * (phases_a - phases_b)))))
```

**Where:**
- `process/spectral.py`.
- Reads body buffer + cortical phases buffer.
- Computes PLV pairs: breath ↔ cortical-mean, hr ↔ cortical-mean,
  breath ↔ hr.

**Done when:**
- PLV for 3 pairs computed each snapshot.
- Surfaced as 3 fields in «Spectral (body)» DOMAIN.

**Time:** 1 hour.

### Step b.4 · HRV beyond RMSSD — HF/LF/VLF bands

**Input:** RR interval buffer (already maintained by `hrv_simulator`).

**Currently:** HRV = scalar RMSSD + coherence + breath_phase.

**Add:** FFT over RR-interval buffer → HF (0.15-0.4 Hz) / LF (0.04-
0.15 Hz) / VLF (<0.04 Hz) sub-bands. Each as separate metric.

**Implementation:** Similar к b.1 but over RR intervals (not body
phases). Note: RR intervals are event-timestamped, not regular-tick.
May need k-nearest-tick resampling first.

**Where:**
- Extend `adapters/hrv_metrics.py` с FFT-based band power computation.
- Surface в existing `_frequency` DOMAIN of state_snapshot.

**Done when:**
- 3 new band metrics (HF / LF / VLF power) в state_snapshot.
- LF/HF ratio (autonomic balance indicator) surfaced.

**Time:** 1-1.5 hours.

### Step b.5 · Add к Metrics tree

**Input:** Steps b.1 + b.2 + b.4 outputs.

**Implementation:**
- Add 2 new DOMAINS к `process/state_snapshot.py:DOMAINS`:
  `_spectral_body` and `_spectral_cortical`.
- Add 2 entries к `DOMAINS_TREE` в `api/static/main.js` с appropriate
  field labels (`peak`, `HF`, `LF`, `VLF`, etc).

**Done when:**
- Metrics tree shows 2 new sections, expandable, live updating.
- Test: pytest covers spectral primitives + state_snapshot includes
  new keys.

**Time:** 30 min - 1 hour (UI is mostly automatic from DOMAINS).

### Workstream b dependencies

```
data table (params fixed)
       ↓
   ┌───┴───┐
   ↓       ↓
  b.1     b.2     (independent — can ship parallel)
   │       │
   └───┬───┘
       ↓
      b.3      (needs b.1 + b.2 buffers)
       ↓
      b.4      (independent of b.1-3; uses RR buffer)
       ↓
      b.5      (needs b.1 + b.2 + b.4 done; pure surface step)
```

**Suggested sequence:** b.1 → b.2 → b.5 (ship «Spectral (body)» +
«Spectral (cortical)» first). Then b.4 (HRV bands enrich Frequency
DOMAIN). Then b.3 (cross-spectral coupling — needs both buffers
stable).

**Workstream b total:** 4-6 hours. Single session feasible.

---

## Workstream c · Code — full chem + posteriors inversion

*Status: Deferred, 3-criterion gated. Time: 2-3 months full-time.*

**Purpose:** Apply diffusion paradigm к chem + posteriors layers.
Substrate becomes uniform diffusion process в phase space (cortical +
chem + posteriors all run на same mechanic).

### Gate (must all be green before starting)

1. **Cortical POC validates 7+ days real use** — substrate runs
   continuously без observable drift/collapse.
   *Currently: ❌ not run long-term.*
2. **Theory derivation green (workstream a complete)** — paper
   ready, predictions enumerated.
   *Currently: ❌ workstream a not started.*
3. **Observable additive-frame limit** — concrete user-encountered
   issue that paradigm-fix solves AND additive smoothing (pre-work)
   doesn't.
   *Currently: ❌ pre-work not done; drift status undetermined.*

**Until 3/3 green: workstream c stays cold.**

### Migration plan (step-by-step с dependencies)

```
c.1 flag (independent, start)
 │
 ↓
c.2 posteriors interface split
 │
 ├──> c.3 chem dynamics rewrite (needs c.2)
 │     │
 │     ↓
 │    c.4 anchor redefinition (needs c.3 + workstream a)
 │     │
 │     ↓
 │    c.5 projection rewrites (needs c.4)
 │
 ↓
c.6 test paradigm split (parallel after c.1)
 │
 ↓
c.7 A/B parallel run (needs c.5 + c.6)
 │
 ↓
c.8 calibration period (1-2 weeks daily use)
 │
 ↓
c.9 cutover decision (needs workstream a success criteria)
 │
 ↓
c.10 additive deprecation (if c.9 green)
```

### c.1 · Reserve `subtractive_chem` flag

**What:** Runtime constructor param, default `False`. All workstream-c
code gated by this flag.

**Done when:** Flag passes through to Substrate; existing tests still
pass с default `False`.

**Time:** 30 min.

### c.2 · Posteriors interface split

**What:**
- Keep existing `BaddleAxisPosterior` (Bayesian mean/variance) для
  additive path.
- Add `SuppressionPosterior` — stores inhibition kernel weights.
- Both implement same `project()` interface.

**Pseudocode:**
```python
class SuppressionPosterior:
    """Posterior stores «which configurations к suppress», not
    «accumulated evidence». Per docs/diffusion-paradigm.md."""
    kernel: np.ndarray         # inhibition weights per chem region
    age:    int                # ticks since last update

    def update(self, observation: np.ndarray) -> None:
        """Strengthen suppression at observed config (substrate's
        immune system learns to expect this)."""
        ...

    def project(self, query_state: np.ndarray) -> float:
        """Return suppression strength at query state. Mirrors
        additive posterior.project() API."""
        ...
```

**Done when:** Both classes implement `project()` returning compatible
shape; runtime can use either based on flag.

**Time:** 1-2 weeks (math + impl + tests for new path).

### c.3 · chem evolution rewrite

**What:**
- Current Langevin: `du/dt = -∂E/∂u + noise` (energy minimization).
- Subtractive: `du/dt = (baseline_chem - u) · σ - inhibition(u, posteriors)`
  — denoising step toward baseline, gated by accumulated suppression.

**Where:**
- New file `core/diffusion_dynamics.py` parallel to existing
  `core/phase_dynamics.py`.
- `Substrate.evolve()` dispatches based on flag.

**Free parameters к calibrate** (table for step c.8):

| Parameter | Role | Calibration approach |
|---|---|---|
| `baseline_chem` | Default chem value (uniform 1.0?) | A/B compare against additive substrate's typical chem profile |
| `σ` (denoise rate) | How fast substrate pulls к baseline per tick | Match additive Langevin equivalent timescale |
| `inhibition_strength` | How strongly posteriors suppress drift | Tuned to keep chem distribution similar к additive after long run |
| `noise_floor` | Added Brownian drift per tick | Match additive noise spectrum |

**Done when:** chem evolution stable over 1000 ticks in standalone
test (no NaN, distribution stationary).

**Time:** 2-3 weeks.

### c.4 · Anchor redefinition

**Depends on:** c.3 + workstream a step a.1-a.3.

**What:**
- Currently anchors = points в chem space (5-tuple per named_state).
- Subtractive: anchors = **inhibition patterns** (которые units
  suppressed, which preserved).
- Need translation: additive anchor (5-tuple) → subtractive anchor
  (suppression mask).

**Output:** Updated `core/projections.py:_NAMED_STATE_ANCHORS` (or
parallel `_NAMED_STATE_SUPPRESSION_MASKS`).

**Done when:** Subtractive substrate at known additive «flow» config
returns `named_state = 'flow'` (consistency check).

**Time:** 1 week.

### c.5 · Projection rewrites

**Depends on:** c.4.

**What:** Reformulate в subtractive frame, preserve external API
shape.

- `named_state_proximities(state)` — same shape, computation through
  suppression masks.
- `capacity_pressure(...)` — same dict shape, math through inhibition
  weights.
- `q_factor(...)` — same scalar; coherence × precision still applies
  but coherence от cortical (already subtractive), precision от
  suppression-posterior confidence.
- `balance_scales(...)` — same list-of-dicts shape; reformulated
  internally.

**Done when:** All projections return same JSON shape; existing UI
tests still pass с either substrate flag setting.

**Time:** 2-3 weeks.

### c.6 · Test paradigm split

**Depends on:** c.1.

**What:**
- Existing tests in `tests/` keep — validate additive path.
- New `tests/diffusion/` parallel suite — validate subtractive.
- CI runs both.

**Test inventory split (1241 current tests):**

| Category | ~Count | Action during c |
|---|---|---|
| **Interface tests** (REST shapes / SSE event kinds / endpoint contracts) | ~200 | Keep — survive both frames |
| **Component tests** (text_encoder / phase_memory / graph CRUD / wave_proxy / cortical_resonator) | ~400 | Keep — paradigm-independent |
| **Projection-output-shape tests** (state_snapshot keys exist / dict shapes / DOMAIN registry walks) | ~150 | Keep — c.5 preserves external API |
| **Substrate-paradigm tests** (chem evolution / posterior Bayesian update / Langevin behavior / specific anchor distances) | ~300 | **Rewrite from scratch** в subtractive frame в `tests/diffusion/` |
| **Projection-value tests** (e.g., «high cogload + low affect → strain.warn fires») | ~200 | Re-derive под new anchor definitions (~half rewrite) |

**Net:** ~30% need real rewrite (substrate paradigm assertions).
~70% adjust or pass-through. Suites accrete gradually as each c.X
step lands; final ~1500+ tests across additive + diffusion suites.

**Bonus angle** — writing fresh tests в clean subtractive frame
surfaces what's actually paradigm-deep vs incidental. Existing
tests carry «accidental additive assumptions» mixed с structural
ones; clean-slate tests expose them.

**Done when:** Both suites green; combined LOC est. 1500+ tests
(double current).

**Time:** 2-3 weeks gradually (each c.X step adds its own tests).

### c.7 · A/B parallel run

**Depends on:** c.5 + c.6.

**What:**
- Dual-substrate mode: additive и subtractive run same input, log
  divergence metrics. Comparative dataset.
- Runtime spawns both substrates; both receive same chat/sensor;
  both log state_snapshots; diff-checker compares.

**Done when:** Comparative log streams работают; analysis script
shows divergence patterns.

**Time:** 1 week.

### c.8 · Calibration period

**Depends on:** c.7.

**What:** Live subtractive substrate 1-2 weeks daily use. Free
parameters (table в c.3) tuned. Compare to additive baseline.

**Done when:** Subtractive substrate's chem distribution + projections
match additive baseline on quiescent days; differ predictably on
high-activity days (per workstream a predictions).

**Time:** 1-2 weeks wall clock (background — most of that is just
living through the period).

### c.9 · Cutover decision point

**Depends on:** c.8 + workstream a step a.5 (predictions list).

**What:** Compare A/B data к workstream a's predicted improvements.

| Criterion | Source | Pass condition |
|---|---|---|
| Drift reduction | a.5 prediction | Subtractive metric drift ≥ 50% lower than additive |
| Anti-attractor Layer 3 firing | a.5 prediction | Drops by ≥ 50% |
| User-perceived UX | Subjective | Igor reports «substrate feels more stable» |
| Test suite | c.6 | Subtractive tests ≥ 95% green |

**Decision:**
- **Green** → deprecate additive (step c.10).
- **Red** → roll back, document why paradigm не shipped, keep flag-
  gated experimental support.

**Time:** 1 week (analysis + decision).

### c.10 · Additive deprecation

**Depends on:** c.9 green.

**What:**
- Remove `subtractive_chem` flag — subtractive becomes default.
- Drop `BaddleAxisPosterior` if `SuppressionPosterior` wins.
- Drop anti-attractor Layers 1-3 (~400 LOC). Layer 4 outcome stays.
- Drop magic-number thresholds.
- **Net LOC reduction estimated 800-1500 lines.**

**Done when:** Single substrate paradigm, additive code paths
removed, tests green.

**Time:** 1-2 weeks cleanup.

### Workstream c total

- Code work: ~10-13 weeks.
- Calibration period: 1-2 weeks parallel (mostly wait time).
- Decision + cleanup: 2-3 weeks.

**Total: ~3 months wall clock if focused, 6+ months part-time.**

### Risks

| Risk | Mitigation |
|---|---|
| Calibration debt — subtractive needs own 1-2 weeks tuning | Live A/B run parallel к additive baseline; user feedback loop |
| Theory derivation stalls | Workstream a is paper-only; can iterate без blocking code (c stays cold cleanly) |
| Test rewrite scope | Parallel `tests/diffusion/` suite, не replace; gradual coverage |
| Lived UX не improves visibly | A/B comparison observable от cutover decision; rollback if red |
| FEP subtractive frame не workable | Workstream a derivation gate — fail-fast if theory blocks |
| Months without ship value | Workstream b ships independently; workstream a is paper; pre-work has immediate value |
| Calibration parameter explosion | Strict table в c.3; refuse to add new params без A/B justification |

---

## Roadmap items paused pending c-status

If workstream c eventually lands, heavy-calibration items в additive
frame become throw-away. **3 items paused** в roadmap until c-status
known:

| Paused item | Why throw-away if c lands |
|---|---|
| **Full goal/task system port от V1** | V1 anchor positions / complexity bins / contour defaults calibrated против additive frame; c.4 redefines anchors |
| **V1-port #1 transfer/analogies** | Chem-blend writes к chem space — c.3 rewrites chem dynamics |
| **Multi-profile cognitive simulation** | Per-profile chem baseline + posterior priors — c.2 rewrites posteriors interface |

**Safe parallel к c work** (paradigm-agnostic — work в both frames):

| Item | Why safe |
|---|---|
| Wave-driven graph search / UI wave search / cluster viz / animation polish | UI / find_resonant primitives — stable interface |
| Char-level encoder | Substrate-independent (replaces sentence-transformer) |
| G. Video adapter / I. Time-keyed retrieval | Adapter interfaces / timewaves wall-clock — stable |
| Pre-work projection smoothing | Lives above substrate paradigm |
| Workstream b FFT lens | Designed для both frames |
| H. Daily summary (partial) | Viz survives; posteriors semantic may shift |

**Resume rule:**
- If c green AND lands → port paused items в subtractive frame
- If c cold (triplet doesn't green в reasonable time) AND additive
  stable → resume paused items в additive frame
- Anti-pattern: ship paused items в additive frame while c work
  parallel → guaranteed throw-away после c lands

---

## Cross-workstream feeds

```
pre-work ───────────────────┐
   │                        │
   │ outcome →              │ if drift persists →
   │ (drift fix or not)     │ confirms c trigger #3
   │                        │
   ▼                        │
ship workstream b           │
parallel anytime            ▼
   │                  workstream a (theory)
   │                        │
   │                        │ output: predictions list
   │                        │ (success criteria for c)
   │                        │
   ▼                        ▼
  cortical 7+ day      workstream c (code)
  validation           gated by all 3 triggers
  (passive observation)      │
                             ▼
                       (months work)
```

**Specific feeds:**

| From | To | What feeds |
|---|---|---|
| Pre-work | c trigger #3 | If drift persists despite smoothing → paradigm-level confirmed |
| Pre-work | a (theory) | Smoothing experience surfaces which projections paradigm-deep |
| a.3 (diffusion lit map) | b.4 (FFT bands) | Theory may suggest specific frequency targets to track |
| b (FFT lens) | a (theory) | Spectral view sharpens denoising-target derivation в a.1 |
| Cortical 7-day | c trigger #1 | Long-run cortical stability data |
| Cortical 7-day | a.4 (generation = sampling) | Empirical observation что cortical-only diffusion produces |
| a.5 (predictions list) | c.9 (cutover) | Pre-defined success criteria |
| c.7 (A/B run) | a (theory) | Empirical data confirms/refutes theory predictions |

**Key insight:** workstreams not strictly serial. **Pre-work first;
then a + b в parallel; c gated.** Workstream a и b inform each other
(spectral view sharpens theory; theory sharpens spectral targets).

---

## Re-trigger criteria for workstream c

All 3 needed (consolidated):

1. **Cortical POC validates 7+ days real use**
   - Empirical: substrate runs continuously, не collapse, не drift
     beyond healthy range
   - Measurement: long-run drift validation (already в
     Hardware/data-dependent роадмеп)
   - Currently 0/3 ❌

2. **Theory derivation green (workstream a complete)**
   - Paper-shape doc shows FEP в subtractive frame derives к sensible
     active inference
   - No structural mismatch с existing math (или identified +
     reconciled)
   - Currently 0/3 ❌

3. **Observable additive-frame limit user encounters**
   - Concrete user issue that diffusion-frame solves AND additive-
     frame projection smoothing (pre-work) cannot
   - Drift problem MAY qualify (session 2026-05-16) — needs pre-work
     experiment first
   - Currently 0/3 ❌ (pre-work pending)

**Until 3/3 green: workstream c stays cold.**

---

## Decision discipline

Three risks if started в production form:
- **Premature commitment** — code workstream c started before theory
  green → expensive backtrack.
- **Theory paralysis** — workstream a stalls indefinitely → no
  progress на gate, blocks visibility.
- **Calibration regression** — subtractive ships без 1-2 weeks
  daily-use calibration → worse UX than additive.

**Discipline:**
- **Pre-work first** — projection smoothing experiment. Cheap, reversible,
  determines whether paradigm justification exists.
- **Workstream b** anytime, useful independently. Ship as background-
  available-energy permits.
- **Workstream a** between deeper sessions, gates c. Stalled theory
  ≠ project death — additive frame continues working.
- **Workstream c** only after 3/3 triplet green AND a's predictions
  are testable AND user-side criterion explicit pre-launch.

---

## Open questions

1. **Is drift problem actually paradigm-level or projection-level?**
   Pre-work answers it. If smoothing solves → not trigger #3.
2. **Does cortical layer alone deliver companion-paradigm value?**
   Run 7+ days. If yes → maybe full inversion not needed; partial
   diffusion (cortical only) is enough.
3. **What's «success criterion» для workstream c?**
   Predefine before commit. E.g.: «metric drift below X stdev» /
   «anti-attractor Layer 3 fires drop below Y/hour» / «1241 tests
   re-green в subtractive frame». Workstream a.5 produces this list.
4. **Persistence semantic.**
   Currently cortical re-noises на load (per `ef3f967` paradigm fix).
   Full diffusion: should chem + posteriors also re-noise? Or do
   they carry «trained suppression kernels» через session boundary?
   Paradigm answer needed (workstream a.4).

---

## Related context

- [paradigm.md](paradigm.md) § Unifying principle — projection + stamp
  paradigm уже paradigm-clean; diffusion extends it.
- [wave-paradigm.md](wave-paradigm.md) — current Layer 1-4 architecture
  that diffusion paradigm partially obsoletes.
- [autonomy-framing.md](autonomy-framing.md) — companion paradigm =
  substrate parallel organism. Diffusion makes that structural не
  effortful.
- [positioning.md](positioning.md) + [protocol-vs-app.md](protocol-vs-app.md)
  — «substrate carries value» — diffusion enforces structurally
  (substrate's generative capability not LLM-dependent).
- `feedback_auto_calibration_pattern.md` (memory) — hardcoded
  thresholds = paradigm violation. Diffusion eliminates 80% of them
  by structure.
- `feedback_v2_anti_bloat.md` (memory) — «compose не build manager
  classes». Diffusion is anti-bloat: replaces 4-layer anti-attractor
  machinery с structural property.

---

**Session 2026-05-16 reference** — drift problem discussion that
crystallized re-trigger criterion #3 + pre-work section. Igor: «все
метрики сильно дрейфуют, постоянно то фокус то защита». My
recommendation: ship pre-work first; if drift persists, criterion
#3 confirmed and inversion paradigm-required.
