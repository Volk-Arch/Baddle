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
> paradigm context).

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

Current additive substrate **work**. 1241 tests green, companion
paradigm 8/8 shipped, V3 merger done. The drift / metric jumping
problem (per session 2026-05-16 discussion) is solvable через
projection-layer smoothing (EMA / hysteresis) — see «Path 1 vs Path 2»
в roadmap entry.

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
solvable in additive frame).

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

## Three workstreams

### a. Theory — FEP в subtractive frame *(Active, gates c)*

**Purpose:** Free-Energy Principle derivation в subtractive frame.
Verify no loss of prediction semantic + map к existing FEP active
inference math. Output = paper-shape derivation document.

**Status:** Not started.

**Steps:**

1. **Restate FEP в diffusion terms.**
   Standard FEP: organism minimizes free energy `F = -log p(o|m) +
   D_KL[q(s) || p(s|o,m)]`. Active inference: actions chosen к
   minimize expected free energy.

   Subtractive reformulation hypothesis:
   - Substrate's state distribution `q(s)` lives в phase space
   - Default `q(s)` = uniform/high-entropy (baseline noise)
   - Sensory input + memory recall = inhibition kernels `i(s)`
   - Posterior update: `q'(s) ∝ q(s) · exp(-i(s))` — suppression-
     weighted, не evidence-weighted
   - Free energy `F = H[q] - <log p(o|s, i)>_q` — minimize entropy
     through inhibition

2. **Derive prediction error в subtractive frame.**
   Currently `pe_mag` = `||predicted - observed||`. Subtractive:
   prediction = high-suppression patterns; observation = which
   patterns persisted. PE = mismatch between expected suppression
   и actual suppression depth.

3. **Map к diffusion model literature.**
   Continuous diffusion models (Song et al, Ho et al) use forward
   noising + reverse denoising trained на data. Substrate's
   posteriors = learned «reverse step» (denoise inhibition kernel).
   Verify analogy holds или identify mismatch.

4. **Verify generation = sampling.**
   Generate text / thought = run reverse diffusion от random seed
   через learned suppression kernels. Compare к existing `wave_walk`
   (which is approximation в additive frame).

5. **Write derivation doc** (`docs/fep-subtractive-derivation.md`):
   - Free energy formula в subtractive frame
   - Active inference reformulation
   - Connections к diffusion model literature
   - List of testable predictions (что subtractive substrate
     должен показывать что additive не делает)

**Deliverable:** Paper-shape markdown в `docs/`. Не code.

**Effort:** ~10-20 hours math + writing. Can be done independently
between sessions; gates code workstream c.

---

### b. FFT lens — spectral decomposition *(Active, useful в additive frame)*

**Purpose:** Add spectral view к substrate. Body rhythms, cortical
field, timewaves — все oscillatory; FFT gives more accurate
frequency information than scalar proximity. Useful **immediately**,
gates nothing.

**Status:** Not started.

**Steps:**

1. **FFT over `body[3]` time windows.**
   - Maintain rolling buffer of body phases (last N ticks).
   - On each tick, `numpy.fft.fft` over buffer → spectral signature.
   - Surface как `state_snapshot['spectral']` DOMAIN.

2. **Spatial Fourier on N=64 cortical phases.**
   - cortical_resonator.phases — 64 units на circular topology.
   - `np.fft.fft` over phase values → which spatial frequencies
     dominate.
   - Surface как `state_snapshot['cortical_spectrum']` field.

3. **Cross-spectral coupling.**
   - Compute coherence between body[0]=breath spectrum и cortical
     spectrum dominant frequencies.
   - Surface как «phase locking value» (PLV) — neuroscience standard.

4. **HRV beyond RMSSD.**
   - Currently HRV = scalar RMSSD + coherence + breath_phase.
   - FFT over RR-interval buffer → HF (0.15-0.4 Hz) / LF (0.04-0.15
     Hz) / VLF (<0.04 Hz) sub-bands.
   - Each as separate metric, surfaced в HRV DOMAIN.

5. **Add к Metrics tree.**
   - 2 new DOMAINS: «Spectral (body)» + «Spectral (cortical)».
   - FFT computed once per snapshot, cached.

**Deliverable:**
- `process/spectral.py` (new) — FFT projections.
- 2 new DOMAINS в `process/state_snapshot.py`.
- UI rendering в Metrics tree (automatic — DOMAINS-driven).
- Tests verifying spectral primitives.

**Effort:** ~4-6 hours. Composes existing primitives. No paradigm
change yet.

**Value:**
- Useful **immediately** в additive frame for diagnostics.
- Gates code workstream c — needed for diffusion math.
- Independent — can ship anytime.

---

### c. Code — full chem + posteriors inversion *(Deferred, 3-criterion gated)*

**Purpose:** Apply diffusion paradigm к chem + posteriors layers.
Substrate becomes uniform diffusion process в phase space (cortical +
chem + posteriors all run на same mechanic).

**Status:** Gated. Triggers required:
1. **Cortical POC validates 7+ days real use** — substrate runs
   continuously without observable drift/collapse. (Currently не run
   long-term.)
2. **Theory derivation green** — workstream a complete.
3. **Observable additive-frame limit** — concrete user-encountered
   issue that paradigm-fix solves. Drift problem MAY qualify
   (depends on whether projection smoothing fixes it).

**Effort estimate:** 2-3 months full-time equivalent.

**Migration plan (step-by-step):**

1. **Reserve `subtractive_chem` flag** на Runtime constructor (default
   False — additive path preserved). All new code gated through это.

2. **Posteriors interface split.**
   - Keep existing `BaddleAxisPosterior` (Bayesian mean/variance)
     для additive path.
   - Add `SuppressionPosterior` — stores inhibition kernel weights
     (which configurations к suppress).
   - Both implement same `project()` interface; chem layer reads
     whichever matches flag.

3. **chem evolution rewrite.**
   - Current Langevin: `du/dt = -∂E/∂u + noise` — energy minimization.
   - Subtractive: `du/dt = baseline - inhibition(u, posteriors)` —
     denoising step. Baseline towards 1.0; inhibition pulls к 0.
   - New file `core/diffusion_dynamics.py` parallel к existing
     `core/phase_dynamics.py` (cortical уже subtractive there).

4. **Anchor redefinition.**
   - Currently anchors = points в chem space (5-tuple per
     named_state).
   - Subtractive: anchors = **inhibition patterns** (которые units
     suppressed, which preserved). Different shape.
   - Translation table additive → subtractive anchors derived.

5. **Projection rewrites.**
   - `named_state_proximities` reformulated.
   - `capacity_pressure` reformulated.
   - `q_factor` reformulated.
   - `balance_scales` reformulated.
   - **All keep same output shape** (UI surfaces stable). Just math
     internals change.

6. **Test paradigm split.**
   - Existing tests in `tests/` keep — validate additive path.
   - New `tests/diffusion/` parallel suite — validate subtractive.
   - CI runs both.

7. **A/B parallel run.**
   - Single Runtime can host either substrate config.
   - Optional: dual-substrate mode — additive и subtractive run
     same input, log divergence metrics. Comparative dataset.

8. **Calibration period.**
   - Live subtractive substrate 1-2 weeks daily use.
   - Anchor positions, baseline activation, suppression strengths —
     tuned.
   - Compare to additive baseline на same period.

9. **Cutover decision point.**
   - Observable improvement criteria predefined в workstream a (paper).
   - If green: deprecate additive code path.
   - If red: roll back, document why paradigm не shipped.

10. **Additive deprecation.**
    - Remove `subtractive_chem` flag.
    - Drop `BaddleAxisPosterior` if SuppressionPosterior wins.
    - Drop anti-attractor Layers 1-3 (Layer 4 outcome stays).
    - Remove ~400 LOC of structural anti-attractor machinery.
    - Drop dozens of magic-number thresholds.
    - Net LOC reduction estimated 800-1500 lines.

**Risks:**

| Risk | Mitigation |
|---|---|
| Calibration debt — subtractive needs own 1-2 weeks tuning | Live A/B run parallel to additive baseline; user feedback loop |
| Theory derivation stalls | Workstream a is paper-only; can iterate без blocking code |
| Test rewrite scope | Parallel `tests/diffusion/` suite, не replace; gradual coverage |
| Lived UX не improves visibly | A/B comparison observable от cutover decision; rollback if red |
| FEP subtractive frame не workable | Workstream a derivation gate — fail-fast if theory blocks |
| Months without ship value | Workstream b ships independently; workstream a is paper |

---

## Re-trigger criteria for workstream c

All 3 needed:

1. **Cortical POC validates 7+ days real use**
   - Empirical: substrate runs continuously, не collapse, не drift
     beyond healthy range
   - Measurement: long-run drift validation (already в Hardware/
     data-dependent роадмеп)
   - Currently 0/3

2. **Theory derivation green (workstream a complete)**
   - Paper-shape doc shows FEP в subtractive frame derives к sensible
     active inference
   - No structural mismatch с existing math (или identified +
     reconciled)
   - Currently 0/3

3. **Observable additive-frame limit user encounters**
   - Concrete user issue that diffusion-frame solves AND additive-
     frame projection smoothing cannot
   - Drift problem MAY qualify (per session 2026-05-16) — needs
     projection-smoothing-first test
   - Currently 0/3 (drift problem assessment pending)

**Until 3/3 green: workstream c stays cold.**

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

## Decision discipline

Three risks if started в production form:
- **Premature commitment** — code workstream c started before theory
  green → expensive backtrack.
- **Theory paralysis** — workstream a stalls indefinitely → no
  progress на gate, blocks visibility.
- **Calibration regression** — subtractive ships без 1-2 weeks
  daily-use calibration → worse UX than additive.

**Discipline:**
- Workstream **a** anytime, gates c. Stalled theory ≠ project death
  — additive frame continues working.
- Workstream **b** anytime, useful independently.
- Workstream **c** only after 3/3 triplet green AND a's predictions
  are testable AND user-side criterion explicit pre-launch.

---

## Open questions

1. **Is drift problem actually paradigm-level or projection-level?**
   Need: projection-smoothing experiment (EMA / hysteresis on
   `named_state` / `sync_regime`). If solves drift → не trigger #3.
2. **Does cortical layer alone deliver companion-paradigm value?**
   Run 7+ days. If yes → maybe full inversion not needed; partial
   diffusion (cortical only) is enough.
3. **What's «success criterion» для workstream c?**
   Predefine before commit. Е.g.: «metric drift below X stdev» /
   «anti-attractor Layer 3 fires drop below Y/hour» / «1241 tests
   re-green в subtractive frame».
4. **Persistence semantic.**
   Currently cortical re-noises на load (per `ef3f967` paradigm fix).
   Full diffusion: should chem + posteriors also re-noise? Or do
   they carry «trained suppression kernels» через session boundary?
   Paradigm answer needed.

---

**Session 2026-05-16 reference** — drift problem discussion that
crystallized re-trigger criterion #3. Igor: «все метрики сильно
дрейфуют, постоянно то фокус то защита». My recommendation: ship
projection-layer smoothing first; if drift persists, criterion #3
green AND inversion paradigm-required.
