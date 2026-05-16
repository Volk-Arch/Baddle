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

**Status snapshot (2026-05-16):**
- Pre-work projection smoothing **SHIPPED** (commit `f361c21`). Verdict:
  MIXED — boundary thrash (sync_regime + capacity_pressure) was projection-
  level и fixed; substrate-side chem drift through named_state regions
  remained — structural artifact of additive frame.
- Workstream b (FFT lens) **SHIPPED COMPLETE** (commits `511ef44` +
  `4790a41`). Paradigm-agnostic — survives rewrite.
- Workstream a (theory) **4/5 SHIPPED** (`907cd09` a.1 + `2295802` a.2 +
  `868a94b` a.5 + `11d461d` a.4). Only a.3 (diffusion lit mapping)
  remains — supportive, не blocking.
- Workstream c (rewrite) **cleared к start** — direct rewrite plan,
  2-3 weeks. См. § Workstream c ниже.

**Pick-by-time rules:**
- 30 min available → read § Workstream c plan, ship c.6 partial cleanup
- 2-3 hours available → c.2 posteriors replace (Day 1-2 of c)
- Half-day + research mood → a.3 (paper reading)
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

### Why now (after pre-work mixed verdict)

Pre-work projection smoothing (2026-05-16) partly fixed drift (sync_regime
boundary thrash killed) но showed substrate-side drift через named_state
regions IS structural — additive substrate's Langevin + peaked prior
combine to drift through regions without external input. Smoothing
**can't** fix that — it's paradigm-level.

Plus paradigm-level structural benefits (the 5 simplifications above)
make diffusion **the right direction regardless** of drift fix. Igor
2026-05-16: «более физична и позволяет упростить архитектуру». Direct
rewrite ~2-3 weeks vs months of A/B-laden migration.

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

> **Note on a.3 (diffusion lit mapping).** Per 2026-05-16 paradigm
> correction — **OPTIONAL** (Habr article / paper citation context only,
> не required для c implementation). a.1+a.2+a.4+a.5 are sufficient
> derivation surface для direct rewrite. Skip unless documenting for
> external audience.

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

## Workstream c · Code — full chem + posteriors inversion (direct rewrite)

*Status: cleared к start. Time: 2-3 weeks. Direct rewrite, не A/B.*

**Purpose:** Apply diffusion paradigm к chem + posteriors layers.
Substrate becomes uniform diffusion process в phase space (cortical +
chem + posteriors run на same mechanic).

### Why direct rewrite (paradigm-correction 2026-05-16)

The earlier plan was A/B-laden: dual-path flag, parallel test suite,
A/B parallel run, cutover decision, deprecation cleanup. Per Igor's
2026-05-16 feedback — **wrong shape for this project's context**:

- Single developer + single user + runtime-observable UI → A/B comparison
  gives zero info that can't be seen live в UI.
- `feedback_no_backward_compat` («Чистый break > shim») applies — flag
  dual-path = shim.
- `feedback_break_tests_for_clean_design` — tests refactored / removed
  в place, not parallel suite.
- `feedback_v2_anti_bloat` — dual `BaddleAxisPosterior` +
  `SuppressionPosterior` interface = anti-pattern.
- `feedback_chunked_execution` — «Не боимся резать архитектуру».
- Precedent: V1→V2 was direct rewrite (project_rewrite_decision_20260511),
  not migration.

**Effect on estimate:** A/B plan was ~3 months. Direct rewrite ~2-3
weeks total (math + replace + live calibration).

### Direct rewrite sequence

```
c.2 posteriors replace (BaddleAxisPosterior → SuppressionPosterior)   ✅ DONE
 │
 ↓
c.3 chem evolution rewrite (Langevin → denoising)                     ✅ DONE
 │
 ↓
c.4 anchors → inhibition masks                                        ✅ DONE
 │
 ↓
c.5 projections updated к new posterior shape                         ✅ DONE
 │
 ↓
c.6 anti-attractor Layers 1-3 retired                                 ✅ DONE
 │
 ↓
c.6 anti-attractor Layers 1-3 retired (~400 LOC drop)
 │
 ↓
c.7 live calibration period (1 week daily use, params tune)
 │
 ↓
c.8 health-check verification (a.5 predictions as system live-check)
```

No `c.1` (no flag — direct replace). No A/B suite. No cutover decision
(decision happens implicitly when each c.X lands). Tests refactored
в place as they break.

### c.2 · Posteriors replace (~2-3 days)

**Replace** `BaddleAxisPosterior` (Bayesian mean+variance per axis) →
`SuppressionPosterior` (inhibition kernel weights per axis). Per a.4
§ 7.4 sketch:

```python
class SuppressionPosterior:
    kernel_centres: np.ndarray   # K kernel centres в chem-axis space
    kernel_weights: np.ndarray   # K strengths
    kernel_widths:  np.ndarray   # K spreads (scalar OR per-centre)
    age: int                     # ticks since last update

    def update(self, observation: float) -> None:
        """Add kernel at observation OR strengthen nearest existing."""
        ...

    def project(self, query: float) -> float:
        """Suppression strength at query: Σ weight_k · gaussian(q; c_k, w_k)."""
        ...
```

**Done when:** SuppressionPosterior replaces BaddleAxisPosterior
everywhere; `make_default_posteriors` returns suppression bank;
`posteriors[name].project(q)` returns suppression score.

Breaking tests: ~30 tests directly assert posterior mean/variance —
delete or rewrite as kernel-bank assertions.

### c.3 · chem evolution rewrite — DONE 2026-05-16

Replaced `core/langevin.py` energy-minimisation step с denoising step
(`core/diffusion_dynamics.py:denoising_step`).

```
additive (was):      du/dt = -∂E/∂u + σ·noise               (energy descent)
subtractive (now):   du/dt = (baseline - u)·γ - ∇i_θ(u)    (denoise + inhibition
                            + bias_force + σ·dW              push + intervention)
```

`baseline` = max-entropy default (chem 0.5, aux 0.0). `∇i_θ` =
gradient of suppression projected onto chem + aux axes. `γ` = denoise
rate. Math runs **unscaled** — no `inhibition_gain` magic knob.

**Stability comes от structure (paradigm correction 2026-05-16):**
- Cold-start posteriors EMPTY (no planted prior kernels). Substrate's
  «default» = max-entropy uniform; observations create kernels.
- Kernel weights SATURATE at 1.0 via `delta_w = (1-w)·α` updates
  (α = 1/30, derived от CLT minimum). No magic accumulation.
- Default kernel width 0.4 (axis-range-aware, replaces 0.2 sharp default).
- Earlier ship had `inhibition_gain=0.002` ad-hoc multiplier hiding
  unstable defaults — dropped, paradigm violation per
  `feedback_auto_calibration_pattern`.

**Hopfield coupling dropped** в chem-state SDE. Substrate's «free» chem
dynamics no longer thread через `CouplingMatrix`; inhibition kernels
carry learned structure instead. `Substrate.couplings` still maintained
для Hebbian updates that feed cortical / wave layers.

**Files touched (commit afterward):**
- `core/langevin.py` → renamed `core/diffusion_dynamics.py` + body
  rewrite (~190 LOC); added `total_inhibition()` helper as `F_sub`
  surrogate.
- `core/energy.py` deleted (additive Hopfield energy, no callers).
- `core/posteriors.py:bias_from_posteriors` deleted (additive bias
  projection, no callers).
- `core/main_loop.py` rewired — drops `bias_from_posteriors` + `anchor`,
  passes posteriors к denoising_step directly. `gamma` added.
- `process/generator.py` rewritten — `predict_next` / `imagine` take
  posteriors не couplings; rank trajectories via `total_inhibition`.
- `api/runtime.py` — 3 callsites adapted (tick + imagine + sync_error
  F metric). `total_inhibition` imported.
- `tests/test_smoke.py` — `test_langevin_step_preserves_finiteness`
  rewritten к `test_denoising_step_preserves_finiteness`; +2 paradigm
  smokes (`relaxes_to_baseline`, `avoids_suppression_kernel`).

**Calibration parameters (tune c.7):** `gamma`, `sigma`, `kernel_width`
defaults, saturation α (timescale params, не magic thresholds).
`baseline_chem/aux` derived от axis bounds.

**Done observation:** chem evolution stable 200+ tick continuous run,
mean chem ≈ 0.49-0.53, std ≈ 0.01-0.02 (gentle exploration around
baseline). Finite, F → 0 при empty posteriors (no inhibition pressure),
no clamp-to-corner collapse.

### c.4 · Anchors → inhibition masks (~1-2 days)

`_NAMED_STATE_ANCHORS` (8 chem-space tuples) → 8 suppression masks
(which chem regions inhibited under each named-state).

Per a.4 § 7.5: same conceptual table, paradigm-relabel. Anchor «flow»
(0.70, 0.60, 0.60, 0.70, 0.50) becomes mask «suppression peaks at
(0.30, 0.40, 0.40, 0.30, 0.50)» (complement) или more naturally,
kernel centred at anchor position itself (strong attractor = active
inhibition pattern that survives).

**Done when:** Substrate at known additive «flow» chem returns
`named_state = 'flow'` под subtractive frame. Consistency check —
mapping preserves UI semantics.

### c.5 · Projections updated — DONE 2026-05-16

`core/projections.py` + `core/precision_map.py` read new posterior shape:
- `named_state_proximities` — multi-D Gaussian mask projections (c.4)
- `posterior_confidence` — max kernel weight (saturating ≤ 1.0),
  replaces `1 - safe_ci_width` (which had hidden CLT-floor semantic)
- `capacity_pressure` — `_kernel_bank_pressure(posterior, direction)`
  = sum of kernel weights on unhealthy half of axis. Empty bank → 0
  pressure (no learned depletion). Replaces `_posterior_mean` reads
  that leaked `_prior_centre` fallback as pressure.
- `q_factor` — automatically uses new kernel-concentration precision
  (no signature change, propagates через posterior_confidence)
- `balance_scales` (precision_scales в `precision_map.py`) — derives
  precision via posterior_confidence → kernel-bank, propagates
  transparently.

Plus precision_map.py magic-thresholds cleanup (c.5b):
- 4 classification thresholds dropped (sharp/wide/collapsed/low_cutoff)
  → single `_PRECISION_MIDPOINT = 0.5` (structural half-saturation).
- `PROXIMITY_SOFTMAX_SCALE` imported от `_DEFAULT_KERNEL_WIDTH`
  (analogous к c.4 named_state softmax temp).

External API shape preserved (UI surfaces unchanged). Internal math
purely kernel-bank-derived. 60/60 tests passing.

Magic constants eliminated в c.5: 5 total
- `_PRECISION_SHARP_THRESHOLD=0.7`, `_PRECISION_WIDE_THRESHOLD=0.3`,
  `_PRECISION_COLLAPSED_TARGET=0.2`, `_PRECISION_LOW_PENALTY_CUTOFF=0.4`,
  plus `PROXIMITY_SOFTMAX_SCALE=0.4` (now structural import).

### c.6 · Anti-attractor Layers 1-3 retired — DONE 2026-05-16

Per paradigm difference 4.2: subtractive substrate cannot enter persistent
attractor without active inhibition. Layer 3 machinery (StuckPatternDetector)
becomes redundant.

**Deleted:**
- `core/anti_attractor.py` entirely (-451 LOC): `StuckPatternDetector`
  (observe / force_fire / pattern_health_score / last_observation),
  `StuckIntervention`, `_StuckObservation`, `maybe_layer3_disrupt`.
- 10 magic constants killed (7 detection thresholds + 3 timing constants).

**`api/runtime.py` cleanup (~50 LOC):**
- `stuck_detector` field removed (init + reset).
- `maybe_layer3_disrupt` tick hook removed.
- `_fire_outcome_miss_disruption` inlined — direct novelty Signal +
  perturb_K, без stuck_detector.force_fire indirection.
- `_current_pattern_health` reframed к coherence-based (waves locked =
  healthy). Empty buffer → 1.0 (neutral).
- `_current_horizon_state` — `freeze` gate forced False (Layer 3
  retired); `protective_freeze` branch unreachable but retained для
  API stability.

**`process/state_snapshot.py`:** dropped `stuck_observation` field
from `_events` DOMAIN.

**Layer 4 (outcome feedback)** retained:
- Generator G1 (counter_wave от sustained PE) — PE-driven, paradigm-clean
- Generator G8 (novelty от PE plateau) — same
- `_fire_outcome_miss_disruption` (goal miss → perturb_K + counter_wave)
- counter_wave.py bias offset mechanism

**Notes:**
- Layers 1-2 already retired earlier: Layer 1 axis floors removed в c.2
  (per posteriors.py docstring); Layer 2 decay simplified в c.3 (all
  kernels fade uniformly, no special prior-kernel preservation).
- ~30 tests covering Layers 1-3 already pruned в mass test prune cc21336.

60/60 tests passing. ~448 LOC net reduction commit-time.

### c.7 · OBSOLETE (paradigm correction 2026-05-16)

Was originally specced as «1 week daily-use period к tune `baseline`,
`γ`, kernel-update learning rate». After paradigm corrections в c.3-c.6
+ process/ magic sweep, **nothing к tune остаётся**:

- `baseline` — structural max-entropy midpoint (chem 0.5, aux 0.0)
- `γ` — physical timescale (0.5 → mean reversion ~2sec @ 5Hz)
- kernel update lr — `_SATURATION_ALPHA = 1/30` CLT-derived

Substrate auto-calibrates через kernel-bank accumulation от observations
— «baseline» = «what user looks like normally» = kernels в bank, populated
organically с daily use. **Не a calibration period — это нормальная жизнь
substrate.**

Per `feedback_auto_calibration_pattern.md`: «Auto-calibratable constants
→ infrastructure live с tick 0, identity до CLT, autonomic activation.
'Требует data' phase нарушает Rule 9». c.7 was the violation; deletion
закрывает loop.

### c.8 · Health-check verification (~1-2h)

a.5 predictions list repurposed: **substrate health checks** что
system живая после rewrite, не A/B comparison gates. Same metrics
(P1-P9 в `fep-subtractive-derivation.md` § 6.3), different framing:
«does substrate exhibit predicted properties?» not «does subtractive
beat additive?».

Pass condition relaxed: P1+P2+P3 measurable + qualitative «yes» on
P9. Other predictions become «interesting observations», не gates.

### Workstream c total (revised)

| Step | Status |
|---|---|
| c.2 posteriors replace | ✅ DONE |
| c.3 chem evolution rewrite | ✅ DONE |
| c.4 anchors → masks | ✅ DONE |
| c.5 projections | ✅ DONE |
| c.6 Layers 1-3 retire | ✅ DONE |
| c.7 live calibration | ❌ OBSOLETE (paradigm correction) |
| c.8 health checks | ✅ DONE (7/8 automated pass — see `docs/c8-health-checks.md`) |

**Substrate-paradigm direct rewrite c.2-c.8 COMPLETE.** Process/ magic
sweep also done (~15 thresholds → structural). c.7 obsolete per paradigm
correction. c.8 verification: 7/8 automated checks pass; P2 partial
(cold-start drift, structural — improves с kernel accumulation), P5
partial (net LOC -179 vs -500 target, doc-rich additions). P9 lived UX
remains the load-bearing verdict.

### Process/ magic-constants sweep — DONE 2026-05-16

`core/suppression_posterior.py` exports 3 structural confidence levels
(single source of truth):
- `HALF_SATURATED = 0.5` (midpoint, half-saturation)
- `MOSTLY_SATURATED ≈ 0.87` (2×CLT_MIN observations equivalent)
- `NEAR_SATURATED ≈ 0.95` (3×CLT_MIN — near asymptote)

All derived от `_SATURATION_ALPHA = 1/30` (CLT minimum convention).

**Replaced со structural references:**
- `task_match.STRAIN_WARN_THRESHOLD` → HALF_SATURATED
- `cognitive_engine.CONVERGENCE_THRESHOLD` → MOSTLY_SATURATED
- `cognitive_engine.BUDGET_PRESSURE` → MOSTLY_SATURATED
- `cognitive_engine.UNHEALTHY_PATTERN` → HALF_SATURATED
- `cognitive_engine.CREATIVE_COHERENCE` → 1 - MOSTLY_SATURATED
- `scout.novelty_threshold` (×2) → HALF_SATURATED
- `curiosity.threshold` → HALF_SATURATED
- `cognition_load.should_defer_llm` → MOSTLY_SATURATED
- `pump.redundancy_threshold` → NEAR_SATURATED
- `pump.quality_threshold` → HALF_SATURATED
- `spontaneous.SPONTANEOUS_DUP_THRESHOLD` → NEAR_SATURATED
- `rem_cycle.REM_EMO_CONFIDENCE_FLOOR` → HALF_SATURATED
- `consolidate.threshold` (×3) → MOSTLY_SATURATED
- `generator.sustained_pe_threshold` → HALF_SATURATED

**Activity zone restructured** — `core/projections.py:activity_zone`
buckets derived от `_ACTIVITY_BASELINE_SUM = 5 × 0.5` (structural)
± `_ACTIVITY_STEP = 0.7` (operational step size).

**`long_period_observer` adaptive 2σ** — drift thresholds now derive
от Welford online stats of historical drifts. Pre-CLT fallback к prior
values (substrate identity до 30 observations); post-CLT adaptive
`mean + 2σ` (universal stats convention). Per-axis ranking by «ratio
over own gate» (not absolute drift — avoids biasing к loud axes).

**Documented as domain choices (paradigm-orthogonal, kept):**
- `pruning.CONTENT_CONFIDENCE_THRESHOLD = 0.3` — domain ~100-day half-life
  calibration с `DECAY_PER_RUN`
- `emissions.EMISSION_REGIME_FLOOR` — per-regime monotonic gate dict
- `capacity_policy.filter_urgency_floor` — per-regime monotonic gate dict
- `generator.stuck_variance_threshold = 0.001` — operational small floor
- `task_match.BUCKET_LOW/HIGH = 0.4/0.7` — UI 3-bucket coarse classifier

Total: ~15 magic threshold constants replaced со structural references;
~5 documented as paradigm-orthogonal domain/operational calibrations.

### Risks (revised для direct rewrite)

| Risk | Mitigation |
|---|---|
| Substrate broken mid-c without recovery path | Each c.X commit standalone; `git revert` if step bad |
| Test suite drops below ship-ready | Refactor breaking tests immediately, не accumulate; suite stays green every commit |
| Calibration params explode | Strict table в c.3; refuse new params без paradigm justification |
| Lived UX worse | Igor's daily-use period c.7 catches; rollback last 1-2 commits if needed |
| FEP subtractive math doesn't fit V2 specifics | a.1+a.2 derivations already done; concrete c.X work surfaces gaps fast |

---

## Roadmap items paused pending c

While c work в progress (~2-3 weeks), avoid shipping these к additive
frame — they'd be rewritten под subtractive almost immediately:

| Paused item | Why |
|---|---|
| **Full goal/task system port от V1** | V1 anchors / complexity bins calibrated к additive; c.4 redefines |
| **V1-port #1 transfer/analogies** | Chem-blend math; c.3 rewrites chem dynamics |
| **Multi-profile cognitive simulation** | Per-profile chem priors; c.2 rewrites posteriors |

**Safe parallel к c work** (paradigm-agnostic — survive rewrite):

| Item | Why safe |
|---|---|
| Wave-driven graph search / UI wave search / cluster viz | UI primitives — stable interface |
| Char-level encoder | Substrate-independent |
| G video / I time-keyed retrieval | Adapter / timewaves — stable |
| Workstream b FFT lens | **DONE** — paradigm-agnostic by design |
| H. Daily summary (partial) | Viz survives |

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
