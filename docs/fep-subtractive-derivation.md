# FEP в subtractive frame — формальный вывод

> Russian translation: [fep-subtractive-derivation.ru.md](fep-subtractive-derivation.ru.md).

> **Status:** работа над workstream a в `docs/diffusion-paradigm.md`.
> Section a.1 (этот документ, начальная версия) — restate FEP в diffusion
> terms + equivalence proof + identified paradigm differences. Sections
> a.2–a.5 запланированы (см. § Roadmap внизу). Output этой workstream:
> testable predictions list (a.5) что подаётся как success criteria
> для workstream c cutover (c.9).
>
> **Аудитория:** читатель с FEP background (variational free energy,
> active inference). Math первичен, прозовые комментарии вторичны.
>
> Sister docs: [diffusion-paradigm.md](diffusion-paradigm.md) (paradigm
> exploration + 5 simplifications + 3 workstreams) · [paradigm.md](paradigm.md)
> (3 current principles) · friston-loop.md (V1 PE
> architecture, прозовая) · [wave-paradigm.md](wave-paradigm.md) (current
> additive Layer 1–4).

---

## 1. Standard FEP refresher

Free-Energy Principle (Friston) формализует self-organizing systems как
agents что minimise variational free energy `F[q; x]`. State `s` ∈ S
скрыт; observation `x` ∈ X; agent поддерживает `q(s)` — posterior belief
over hidden states.

### 1.1 Free energy definition

```
F[q; x] = E_q[ log q(s) - log p(s, x) ]
        = D_KL[ q(s) ‖ p(s|x) ] - log p(x)
```

`F` минимизируется по `q` → variational posterior approximation. При
exact Bayes `q*(s) = p(s|x)` → `F = -log p(x)` (negative log evidence
= surprise).

### 1.2 Bayes-multiplicative form

```
q*(s) ∝ p(s) · p(x|s)               (posterior ∝ prior × likelihood)
log q*(s) = log p(s) + log p(x|s) + const
```

Belief update = **add log-likelihood к log-prior**. Это «additive
evidence accumulation» semantic. Substrate's parameter store растёт
information по мере observation.

### 1.3 Active inference

Action `a` minimizes expected free energy `G(a) = E_q'[F[q'; x']]` где
`q'` — predicted posterior после `a`. Agent выбирает action что reduces
expected surprise.

### 1.4 Prediction error

В Bayesian/Hopfield-style implementations PE появляется как proxy для
log-evidence gradient:

```
PE(s, x) = ‖ x - g(s) ‖              (additive prediction = forward model g)
```

Текущая V2 implementation в `process/generator.py:compute_pe`:

```python
pe_vec = |actual.units - predicted.units|
pe_mag = ‖pe_vec‖_2
```

Это `L2(actual - predicted_no_noise)` через `langevin_step` с `σ=0`
prediction. PE drives counter_wave + novelty interventions.

---

## 2. Subtractive reformulation — algebra

Subtractive paradigm (per `docs/diffusion-paradigm.md`): substrate's
default state — high-entropy noise; observation arrives как **inhibition
kernel** `i: S → R≥0` что suppresses configurations. Pattern emerges
как «what was not suppressed».

### 2.1 Definitions

| Object | Additive (current) | Subtractive (proposed) |
|---|---|---|
| Prior `p(s)` | informative — peaked at expected | uniform / max-entropy: `p_0(s) = 1/Z_0` |
| Evidence / observation | likelihood `p(x|s)` ≥ 0 | inhibition kernel `i(s)` ≥ 0 |
| Update rule | `q'(s) ∝ p(s) · p(x|s)` | `q'(s) ∝ p_0(s) · exp(-i(s))` |
| Posterior representation | parameters (mean, variance per axis) | unit-survival pattern (which `q(s) > threshold`) |
| Generation | sample from `q(s)` | run denoise loop от `p_0` с `i` |

### 2.2 Subtractive posterior derivation

Define **suppression likelihood**:

```
p_sub(x | s) := exp(-i(s; x)) / Z_x          (1)
```

where `Z_x = ∫_S exp(-i(s; x)) ds` is the partition function. Note:
`p_sub` ∈ [0, 1], integrable assuming `i ≥ 0` bounded на compact S.

Apply Bayes-multiplicative:

```
q_sub(s | x) = p_0(s) · p_sub(x | s) / p_sub(x)
             ∝ p_0(s) · exp(-i(s; x))            (2)
             ∝ exp(-i(s; x))    (since p_0 uniform)
```

Posterior **shape** = `exp(-inhibition)`. Strong inhibition at `s` →
posterior depletes at `s`. Configuration с zero inhibition survives at
`p_0` (high). Configuration с infinite inhibition пуста.

### 2.3 Subtractive free energy

Substitute (2) into standard `F[q; x]`:

```
F_sub[q; x] = E_q[ log q(s) - log p(s, x) ]
            = E_q[ log q(s) ] - E_q[ log p_0(s) ] - E_q[ log p_sub(x | s) ]
            = H[q] + log Z_0 + E_q[ i(s; x) ] + log Z_x
            = H[q] + E_q[ i(s; x) ] + const(x)            (3)
```

(где `H[q] = -E_q[log q]` это Shannon entropy; constants поглотили
partition normalisers `Z_0`, `Z_x` что не зависят от `q`.)

**Equation (3) is the key form**: minimise `F_sub` = minimise `entropy
of posterior` + `expected inhibition under posterior`. Сравни с additive:

```
F_add = H[q] - E_q[ log p(x|s) ]
      = H[q] - E_q[ log likelihood ]
```

Сводится к той же форме при substitution `log p(x|s) ↔ -i(s; x)`.
**Math is equivalent up to sign convention** на likelihood log-scale.

### 2.4 Posterior optimisation

Minimise (3) over `q` subject to `∫q = 1`:

```
∂F_sub / ∂q(s) = log q(s) + 1 + i(s; x) - λ = 0
            q*(s) = exp(λ - 1 - i(s; x))
                  ∝ exp(-i(s; x))               (4)
```

— consistent с (2). При uniform prior posterior = Gibbs-like distribution
с energy = inhibition. Чем сильнее `i(s)`, тем менее вероятен `s`.

### 2.5 Prediction error в subtractive frame

Sketch (полный вывод — section a.2). Subtractive PE = **mismatch между
expected и actual inhibition pattern**:

```
PE_sub(s_obs) := i_predicted(s_obs) - i_actual(s_obs)            (5)
```

или, в distributional form:

```
PE_sub = D_KL[ q_actual(s) ‖ q_predicted(s) ]
       = E_{q_actual}[ i_predicted(s) - i_actual(s) ] + const   (6)
```

Это subtractive analogue Friston'овской precision-weighted PE. Полное
derivation + comparison к V2's `compute_pe` reserved для section a.2.

---

## 3. Equivalence-vs-divergence verification

Существуют **два уровня сравнения** subtractive и additive frames:
mathematical (algebraic) и operational (substrate implementation).

### 3.1 Mathematical equivalence

**Theorem (informal).** Forall `q`, `p`, `x` существует bijection
между subtractive `(p_0, i)` parameterisation и additive `(p, p(x|·))`
parameterisation такая что `F_sub[q; x] = F_add[q; x] + const(x)`.

**Proof sketch.** Direction (additive → subtractive): дай additive
`p_add(s)`, `p_add(x|s)`. Define `i(s; x) = -log p_add(x|s)` и `p_0(s) =
p_add(s)`. Тогда `F_sub` reduces к `F_add` по (3).

Direction (subtractive → additive): дай `(p_0, i)`. Define `p_add(s) =
p_0(s)`, `p_add(x|s) = exp(-i(s; x)) / Z_x`. Тогда `F_add` reduces к
`F_sub`.

**Conclusion.** На уровне free-energy algebra paradigms equivalent —
same optimum `q*`, same `F` up to additive constant в `x`. **Choice of
frame is а matter of parameterisation, не distinct probability model.**

### 3.2 Operational divergence (the real paradigm difference)

Mathematical equivalence ≠ implementation equivalence. **Three operational
differences что не уходят при reparameterisation:**

#### Difference A — default state semantic

| | Additive | Subtractive |
|---|---|---|
| Default `q(s)` | informative prior (e.g., `N(μ_0, σ_0)` с low entropy) | uniform / max-entropy (`p_0`) |
| Empty-evidence state | substrate sits at prior expectation | substrate sits at max-entropy noise |
| Behaviour without observation | persistent prior bias | diffuse / exploratory |

This is **paradigm-level**: при removal of all observation, additive
substrate is at peaked prior (имеет «mood по умолчанию»). Subtractive
substrate is at max entropy («nothing in particular» state). User-facing
implication: idle substrate в subtractive frame ⟂ к LLM «вот я в этом
состоянии» — substrate doesn't insist on any particular configuration
until inhibition arrives.

#### Difference B — anti-attractor mechanics

Additive frame: posterior tightens с evidence. Sustained evidence at
configuration `s_*` → posterior peaks sharply at `s_*` → substrate
becomes «trapped» (high prior weight). Escape requires either contradicting
evidence (rare для self-reinforcing patterns) или explicit clamps /
floors / decay machinery — **Layers 1–4 в `wave-paradigm.md` (~400 LOC)**.

Subtractive frame: posterior `∝ exp(-i)`. Without active inhibition,
posterior reverts к `p_0` (uniform). **Attractor structurally hard to
form** — каждый tick того же `i(s)` reapplies inhibition, but release
of `i` returns substrate к noise. **Layers 1–3 substantially redundant
under c.10.**

Mathematically: in additive Bayes, posterior tightening is
information-monotonic (KL divergence от prior cumulates). In subtractive
diffusion, no cumulative tightening — only instantaneous inhibition.
**This IS a real semantic divergence**: information lives в kernel
weights (the trained inhibition shapes), not в state.

#### Difference C — generation = sampling unification

Additive frame distinguishes 4 generation paths (per V2's existing code
в `docs/diffusion-paradigm.md` § simplifications):
- chat reply (LLM или wave_walk)
- REM creative pump
- spontaneous z-score recall
- idea cultivation (hybrid_think)

Each с own code path / parameters.

Subtractive frame: generation = recall = same loop. Choose prior seed,
apply learned inhibition kernels iteratively, settle к surviving pattern.
- chat reply seed = phase signature of user input
- REM seed = stored emotional snapshot phases
- spontaneous = random seed
- cultivation = pump seed

**Same denoising loop, different prior seed.** Не just code refactor —
**ontologically** these were separate operations в additive, become one в
subtractive.

### 3.3 Summary of equivalence vs divergence

- **Algebra:** equivalent (Section 3.1).
- **State representation:** divergent (Diff A — default is uniform не peaked).
- **Anti-attractor:** divergent (Diff B — no information accumulation в state).
- **Generation mechanic:** divergent (Diff C — unification across 4 paths).

**Implication.** Workstream c IS justified по operational divergences,
не по algebraic incompatibility. Choice of frame determines что
substrate's defaults, dynamics, и code surface look like — даже если
free energy math is the same.

---

## 4. Identified paradigm differences (canonical list)

Aggregating section 3.2 + 3 simplification claims из `diffusion-paradigm.md`:

### 4.1 Default-state inversion (§ 3.2 Diff A)

**Claim.** Additive substrate's empty-input state = peaked prior («I'm
at expected state»). Subtractive substrate's empty-input state = uniform
distribution («nothing imposed»).

**Observable.** Substrate quiescent для ≥ 30s without input:
- Additive: posteriors tighten к stored prior, named_state stays at typical
- Subtractive: posteriors widen, no preferred named_state, high
  uniformity в cortical spectrum

**Why это is real paradigm shift (не reparameterisation).** Information
direction: additive accumulates, subtractive resets. State has different
**physical meaning**.

### 4.2 Anti-attractor structural (§ 3.2 Diff B)

**Claim.** Additive substrate enters attractors через posterior tightening.
Subtractive substrate cannot enter persistent attractor without continuous
inhibition supply.

**Observable.** Run substrate с pathological prompt (rumination loop)
для 1 min:
- Additive: posterior locks, Layer 3 disrupt triggers fire (currently
  observable как `stuck_observation` в state_snapshot)
- Subtractive: substrate re-noises каждый tick of inhibition release,
  Layer 3 disrupt never needed (structural impossibility)

**Code consequence.** ~400 LOC anti-attractor machinery (`core/anti_attractor.py`
Layers 1–3 + decay + StuckPatternDetector) retired под c.10.

### 4.3 Generation-recall unification (§ 3.2 Diff C)

**Claim.** В subtractive frame, generation и recall and creative
synthesis = same denoising loop с different prior seeds. В additive frame
these are distinct code paths.

**Observable.** Profile substrate's generation cost:
- Additive: 4 distinct hot paths
- Subtractive: 1 hot path

**Code consequence.** `process/chat.wave_walk`, `process/rem_cycle.*`,
`spontaneous_recall`, `process/cognitive_engine.hybrid_think` — all
collapse к single denoise iterator. ~500–800 LOC consolidation expected.

### 4.4 Threshold elimination by structure (workstream b cross-reference)

**Claim.** Magic threshold constants (`focus_threshold=0.85`,
`STRAIN_WARN_THRESHOLD=0.4`, named_state anchor positions, softmax temp
`_NAMED_STATE_SCALE=0.3`, activity_zone bands `1.8/2.5/3.2`) eliminated
since «meaningful» becomes «which units survive inhibition» — binary by
structure.

**Observable.** Count magic constants pre/post c.10:
- Pre: ~40 thresholds across `core/projections.py`, `process/task_match.py`,
  `core/anti_attractor.py`
- Post: ≤ 5 (only those связанные с user-facing tuning, not paradigm
  classification)

**Code consequence.** `core/projections.py` shrinks ~60%; `process/task_match.py`
~40%; anti_attractor ~80%.

### 4.5 Holographic resilience by construction

**Claim.** Additive substrate's «important unit» failure = signal lost.
Subtractive substrate's unit failure = tiny suppression contribution
missing, distributed.

**Observable.** Inject NaN/zero into one cortical unit:
- Additive: посterior что depended on it degrades sharply
- Subtractive: substrate continues, distributed inhibition routes
  around dead unit

(Already partially demonstrable с current `subtractive_cortex=True`.
Cortical layer уже first piece — verify в long-run validation.)

---

## 5. Subtractive prediction error — section a.2

> Status: shipped 2026-05-16. Defines `PE_sub`, derives belief-update
> gradient, compares к `process/generator.py:compute_pe`, gives ≤ 20 LOC
> pseudocode что replaces additive impl under c.5 + c.3.
>
> ⊙ **Historical baseline (don't read as live):** the `Generator` /
> `CounterWaveLayer` / `compute_pe` layer below was the *additive* implementation
> this derivation set out to replace — it has since been **deleted**. In the
> shipped subtractive substrate there is no explicit PE→counter_wave layer:
> self-RPE fires the `locus_coeruleus` hub-reset and the SDE inhibition gradient
> carries detection + escape (см. [substrate-now.md](substrate-now.md) §13). The
> code snapshots here are kept as the «where we came from» for the algebra.

### 5.1 Recall additive PE (historical — `generator.py` since deleted)

The additive implementation this section derives a replacement for (now removed):

```python
def compute_pe(predicted: StateVector, actual: StateVector) -> tuple:
    pe_vec = np.abs(actual.units - predicted.units)     # per-unit residual
    pe_mag = float(np.linalg.norm(pe_vec))              # L2 aggregate
    return pe_vec, pe_mag
```

Semantically: **L2 distance в state-vector space** between zero-noise
Langevin prediction (`predicted`) и realised post-tick state (`actual`).
Sustained `pe_mag > threshold` → `counter_wave` intervention (G1);
`pe_mag` plateau → `novelty` perturbation (G8).

Properties:
- vector-valued residual (`pe_vec` per unit) + scalar aggregate (`pe_mag`)
- units: chem (0-1) ∪ aux (0-1) ∪ cos/sin(body phases) (-1..1) — mixed
  scales но Hopfield-style flat aggregation OK
- belief update implicit: posteriors absorb via Bayesian updates separately;
  PE only triggers interventions (not direct posterior gradient)

### 5.2 Subtractive PE — definition

В subtractive frame, prediction и observation become **inhibition
kernels**, not state vectors. Substrate's instantaneous state `s` is just
a sample from current posterior `q(s) ∝ exp(-i_actual(s))`. Mismatch
lives between **predicted vs actual inhibition**, evaluated under the
posterior.

**Formal definition:**

```
PE_sub(i_pred, i_act) := D_KL[ q_act ‖ q_pred ]                  (7)
                       = E_{q_act}[ log q_act(s) - log q_pred(s) ]
                       = E_{q_act}[ (-i_act(s) + log Z_act)
                                   - (-i_pred(s) + log Z_pred) ]
                       = E_{q_act}[ i_pred(s) - i_act(s) ]
                         + log( Z_act / Z_pred )                 (8)
```

где `q_pred(s) ∝ exp(-i_pred(s))`, `q_act(s) ∝ exp(-i_act(s))`,
`Z = ∫_S exp(-i)` partition functions.

**Interpretation.** PE_sub measures **belief divergence**, not state
distance. Substrate's «error» is the gap between expected suppression
pattern и realised suppression pattern, weighted by which configurations
the substrate actually visits.

**Scalar form.** Unlike additive `(pe_vec, pe_mag)` tuple, subtractive
PE is intrinsically a single scalar (KL divergence is non-negative real).
This is paradigm-clean — there's no per-unit residual because units are
not the carriers; the inhibition function is. Per-channel decomposition
(если нужно для UI) reconstructed via per-channel `i_pred / i_act` —
section 5.4 pseudocode shows.

### 5.3 Belief update gradient

Standard FEP active inference: minimise expected `F` via action `a` AND
update internal model (posterior parameters) via gradient on `F`. В
subtractive frame, internal model = inhibition kernel parameters `θ`
(what shape учится substrate's inhibition takes).

**Gradient.** Assume parameterised `i_θ(s)` (e.g., kernel weights в
suppression-posterior store, analog of `BaddleAxisPosterior`). Belief
update minimises `F_sub` over `θ`:

```
∂F_sub/∂θ_k = ∂/∂θ_k [ H[q_θ] + E_{q_θ}[i_θ(s)] ]
            = E_{q_θ}[ ∂i_θ(s)/∂θ_k ]
              - Cov_{q_θ}[ i_θ(s), ∂i_θ(s)/∂θ_k ]            (9)
```

(via reparameterisation на `q_θ = exp(-i_θ)/Z_θ` — Boltzmann-Gibbs
gradient identity.)

**Practical online update:**

```
θ_k ← θ_k - η · ( ∂i_θ(s_obs)/∂θ_k - E_{q_θ}[∂i_θ(s)/∂θ_k] )    (10)
```

(stochastic gradient — `s_obs` is current substrate sample.) **Same
form as Boltzmann-machine learning rule** (positive phase data − negative
phase model). Maps directly к Hebbian-style update used в `Substrate.
couplings.hebbian_update` (V2 line 888 в `runtime.py:tick`), but в
log-inhibition space.

**Direction equivalent к additive PE.** Both gradients descend free
energy. Additive PE drives counter_wave intervention (state-level
correction); subtractive PE drives `θ` update (kernel-level learning).
Both reduce mismatch — different mechanism, same FEP teleology.

### 5.4 Comparison к generator.compute_pe + pseudocode

**What changes structurally in V2:**

| Aspect | Current additive (`generator.compute_pe`) | Subtractive replacement |
|---|---|---|
| Input | `StateVector` predicted + `StateVector` actual | inhibition functions `i_pred` + `i_act` + sample `s_obs` |
| Output | `(pe_vec, pe_mag)` — per-unit + scalar | scalar `pe_sub` |
| Drives | counter_wave + novelty (state-level interventions) | kernel `θ` update + counter_wave (kernel-level + state-level) |
| Storage | `pe_history: list[float]` (sliding window) | same form — pe_history scalar |
| Triggers | sustained PE > threshold → counter_wave (G1) | same trigger rule applies (threshold tuned anew per c.8) |

**Pseudocode (≤ 20 LOC) — what would replace `compute_pe`:**

```python
def compute_pe_subtractive(
    i_pred,           # callable: S -> R≥0  (predicted inhibition kernel)
    i_act,            # callable: S -> R≥0  (actual inhibition kernel)
    samples,          # np.ndarray (N, dim_S) sampled от q_act
) -> float:
    """Subtractive PE = D_KL[ q_act || q_pred ]
    ≈ E_{q_act}[ i_pred(s) - i_act(s) ] + log(Z_act/Z_pred)

    Sample-based estimate. Partition log-ratio omitted at first order
    (cancels in stochastic gradient — equation 10). Re-add when
    measuring absolute KL для UI / metrics.
    """
    pred_vals = i_pred(samples)               # shape (N,)
    act_vals  = i_act(samples)                # shape (N,)
    return float(np.mean(pred_vals - act_vals))
```

11 LOC. Drop-in replacement signature differs (kernel callables instead
of state vectors), но downstream consumers (`Generator.update`) need
only the scalar. Migration path:
1. Add `compute_pe_subtractive` alongside `compute_pe` (no removal).
2. `Substrate.evolve()` (per c.3) yields `i_act` за tick.
3. Switch `Generator.update` reader к use new fn when `subtractive_chem`
   flag on.

### 5.5 Done criteria — verification against a.2 spec

Per `docs/diffusion-paradigm.md` § a.2:

- [x] **PE formula explicit** — equation (8) closed-form, equation (7)
  conceptual.
- [x] **Belief update equation derived** — equations (9) + (10),
  gradient on inhibition kernel weights, recognisable as Boltzmann
  learning rule.
- [x] **Pseudocode ≤ 20 LOC** — 11 LOC above + docstring.
- [x] **Direction equivalent к additive PE** — both descend `F`; section
  5.3 closing paragraph.

### 5.6 Open issues для a.3 / a.4

- **Partition correction `log(Z_act/Z_pred)`.** Section 5.2 equation (8)
  has it; pseudocode in 5.4 drops it (cancels в gradient). When measuring
  absolute KL для metric tree / UI, must reconstruct via importance
  sampling или Laplace approximation. a.3's diffusion-literature mapping
  may have standard approach.
- **Per-channel decomposition.** Current V2 has V1-style 5-channel PE
  (`friston-loop.md`); subtractive single scalar loses that detail.
  Either decompose via per-channel `i_pred^(c) / i_act^(c)` (KL per
  channel) или keep scalar + reconstruct channels via posthoc
  attribution. Decision deferred к a.4 (generation worked example —
  если sampling cleanly per-channel, decomposition follows).
- **What plays the role of `compute_pe`'s zero-noise prediction?**
  Currently `langevin_step(σ=0)`. Subtractive analog: «if I run denoise
  step с currently expected inhibition kernels, where do I land?» —
  matches step a.4's «generation = sampling» worked example.

---

## 6. Substrate health checks list — section a.5 (post-rewrite verification)

> Status: shipped 2026-05-16; re-framed 2026-05-16 same session after
> Igor's «direct rewrite, не A/B» paradigm correction. **This section
> IS the post-rewrite substrate self-verification reference** (per
> `docs/diffusion-paradigm.md` § Workstream c § c.8). Sections a.3
> (diffusion lit mapping) и a.4 (generation worked example) are
> supportive but a.5 standalone-actionable от a.1+a.2 theory + pre-work
> empirical data + V2 substrate observables.

### 6.1 Why this section exists

Workstream c (direct rewrite, 2-3 weeks) replaces chem + posteriors
с subtractive frame. **Verification question: «does the rewritten
substrate exhibit paradigm-predicted properties?»** — not «is it
better than additive baseline» (no A/B baseline по design).

Health checks below let Igor + future-author confirm post-rewrite
substrate is **alive в expected way** — predicted properties present,
не paradigm bugs hidden behind «работает же». Without them, c.7-c.8
live calibration becomes vibes-only.

### 6.2 Reference numbers (additive substrate, 2026-05-16)

Since rewrite is direct (no A/B), some current additive numbers still
useful as **«where we came from»** anchors. Captured opportunistically
от pre-work session:

| Quantity | Additive value | Purpose |
|---|---|---|
| Drift flip frequency (named_state, 60s no-input run) | **9 flips / 60s** through 3 distinct regions (focus / flow / burnout) | Reference для P2 health check post-rewrite |
| sync_regime flips post pre-work smoothing | **0 / 60s** | Baseline уже flat — paradigm-shift не nuлируем further |
| capacity_pressure values quiescent | **flat 0.8571 (stdev 0)** | EMA worked; post-rewrite kernels may give slightly different shape |
| Runtime LOC (core paradigm code, post-pre-work) | ~6000 LOC `core/*.py` + `process/*.py` | Reference для total post-c.6 reduction |
| Magic threshold constants count | ~40 across classification chains | Reference для P4 |
| Layer 3 disrupt fire count | TBD (not captured before rewrite — Igor may need к gather during baseline week если важно) | P3 reference if wanted |

**No formal pre-launch capture period.** Most numbers are «approximate»;
diffusion rewrite proceeds. Health checks post-rewrite assess в absolute
terms (e.g., «posteriors widen under no input — yes/no»), не как ratio
к pre-rewrite.

### 6.3 Health checks table (post-rewrite verification)

Each row = а check that substrate exhibits a predicted paradigm
property. Pass = absolute condition met (не ratio к pre-rewrite).

| # | Check | Measurement | Pass condition | Confidence |
|---|---|---|---|---|
| **P1** | **Default-state widening** — substrate quiescent → posteriors widen toward max-entropy | 30-min no-input run; track suppression-kernel-bank density over time | density decreases OR stays flat (no narrowing) | **High** — direct consequence of Diff 4.1 |
| **P2** | **Drift cessation** — `named_state` flicker under no-input ≤ 4/60s (was 9 additive) | 60s state_snapshot poll, count label flips | ≤ 4 flips/60s | **High** — pre-work proved drift IS structural; subtractive removes the force |
| **P3** | **Anti-attractor Layer 3 deletion didn't break tick** | Run heavy session 1 hour; verify no NaN, no infinite loops, no cascading failures | Tick chain stable, no panic | **High** — Layers 1-3 retired в c.6 should be safe if math is correct |
| **P4** | **Magic threshold count ≤ 5** | Grep classification thresholds в `core/projections.py` + `process/task_match.py` post-c.5 | ≤ 5 (only user-facing tuning, не classification) | **High** — follows от c.4 anchors → masks + c.5 projection rewrite |
| **P5** | **Net code LOC reduction ≥ 500 lines** | `wc -l core/*.py process/*.py` pre-c vs post-c | -500 LOC minimum (anti_attractor Layers 1-3 + projection redundancy) | **Medium-high** — disciplined cleanup в c.6 |
| **P6** | **Cortical activation stable under heavy chat** | 10-min 50-message chat; `cortical.active_units` CV | CV ≤ 0.2 | **Medium** — cortical уже subtractive; chem rewrite shouldn't degrade |
| **P7** | **Test suite stays green** | `pytest` after each c.X commit | ≥ 95% green, all critical paths covered | **Medium** — tests refactored в place as they break |
| **P8** | **Sustained PE values reasonable** | 1-hour run, PE histogram | mean PE non-zero (substrate learning), не constant zero (substrate frozen) и не constant high (substrate confused) | **Medium** — PE_sub new metric, calibration в c.7 |
| **P9** | **Igor's lived UX** — «substrate feels alive + stable» | Subjective verdict end of c.7 (1-week daily-use period) | Igor positive | **Critical** — companion paradigm depends on lived experience |

### 6.4 What to do if checks fail

Direct rewrite means no «cutover decision» — there's no additive
fallback к keep. If post-rewrite health checks fail:

| Failed check(s) | Diagnosis | Action |
|---|---|---|
| P1 (default не widens) | chem evolution rewrite wrong direction — substrate still settling к point | Re-check c.3 math: denoise toward `baseline` should be max-entropy attractor |
| P2 (drift persists) | suppression kernels too weak OR baseline biased toward regions | c.7 tuning: kernel update lr, baseline value, kernel widths |
| P3 (Layer 3 deletion breaks tick) | Some Layer 3 hook had load-bearing side effect not anticipated | Restore minimal subset OR find what depended on it; c.6 partial rollback |
| P4 (thresholds remain) | c.5 projection rewrite incomplete | Audit remaining magic numbers, replace with kernel-bank derivatives |
| P5 (LOC didn't drop) | c.6 cleanup incomplete | Delete more — anti-attractor, redundant projection formulas |
| P6 (cortical destabilises) | Chem rewrite affected cortical inputs unexpectedly | Isolate via per-tick comparison; cortical was already subtractive — fix should be small |
| P7 (tests broken) | Test refactor lagged code | Catch up tests, не accumulate |
| P8 (PE pathological) | PE_sub formula wrong OR kernel weights NaN | a.2 § 5.4 pseudocode is reference; check partition correction в c.3 |
| P9 (Igor unhappy) | Lived UX worse | c.7 extension + tuning; if intractable, `git revert` к pre-c state и rethink paradigm |

**Worst-case:** revert all c.X commits (git history preserves additive
state). Direct rewrite means rollback = «back к last known good» commit,
not «flip a flag». Acceptable risk per Igor 2026-05-16 — paradigm
correctness IS the bet.

### 6.5 Connection к pre-work empirical findings

**P2 already partially proven** (2026-05-16 pre-work commit `f361c21`):

- Pre-work projection-smoothing experiment shipped EMA + hysteresis.
- Result: `sync_regime` flicker 0/60s ✓ projection-fixed.
- Result: `named_state` flicker 9/60s through 3 distinct regions (focus
  / flow / burnout) under pure Langevin — **structural drift, не
  projection thrash**.
- Implication: P2's «additive baseline» measurement is already in hand
  (9 flips/60s); subtractive target (≤ 4) is a 56% reduction request.

**P1 partially expected** based on additive Langevin behaviour (posteriors
should narrow toward prior under no input — to be confirmed in baseline
capture).

### 6.6 Open prediction-design questions

- **P9 quantification.** Subjective Igor verdict — should we add explicit
  Likert scale (1-5) + structured prompts («drift gone?» «labels
  stable?» «substrate feels alive?»)? a.4 generation worked example
  may surface secondary observables.
- **P2/P3 confounds.** Both rely on «no input» runs. Need controlled
  conditions — substrate state at t=0 (fresh init or post-load?),
  cortical_resonator subtractive flag, LLM availability. Pre-launch
  protocol must standardise.
- **Layer 3 fires not direct paradigm test.** Layer 3 may fire less
  если intervention thresholds were tuned for additive PE — subtractive
  PE has different magnitude scale. Need to either (a) re-tune Layer 3
  threshold for subtractive frame or (b) measure attractor-entry
  attempts via different proxy (e.g., posterior variance collapse
  events).
- **Cortical baseline (P6).** Cortical layer is **already** subtractive
  by default. P6 measurement must compare subtractive-cortex with
  additive-chem vs full subtractive — isolating chem contribution.
- **Sample size.** 7-day baseline → ~30 «no input» 60-min windows
  realistic if Igor's daily use has ≥4h work + ≥4h idle. Statistical
  power для ratio comparison probably OK for `n=30`.

### 6.7 Done criteria — verification against a.5 spec

Per `docs/diffusion-paradigm.md` § a.5:

- [x] **All 6 sections written** — sections 1-6 (a.5 IS section 6).
- [~] **Document peer-reviewable** — paper-shape derivation through
  sections 1-6; FEP-background reader can follow algebra + paradigm-
  difference logic + health-check operationalisation.
- [x] **Testable predictions enumerated** — 9 health checks с specific
  measurement protocols, absolute pass conditions, и confidence ratings.
  Failure-mode guidance (§ 6.4) maps each failure к concrete next action.
  **These verify substrate health post-rewrite, не gate a cutover decision
  (no A/B baseline по design — direct rewrite).**

---

## 7. Generation = sampling — worked example (section a.4)

> Status: shipped 2026-05-16. Concrete worked example showing one V2
> generation path reformulated в subtractive sampling terms. Use case
> для c.3-c.5 implementation reference.

### 7.1 Recall additive wave_walk

`process/chat.py:wave_walk` — V2's substrate-side generation path used
для wave-only chat mode + standalone resonance retrieval:

```python
def wave_walk(rt, user_text, n_steps=3, min_similarity=0.20, body_blend=0.5):
    cursor = adapter.encode(user_text)        # 8-D phase seed от user input
    chain = []; seen = set()
    for _ in range(n_steps):
        best_sim = -inf; best_snap = None
        for snap in rt.substrate.phase_memory._snapshots:
            sim = circular_similarity(cursor, snap.phases)
            if sim >= min_similarity and sim > best_sim:
                best_sim, best_snap = sim, snap
        if best_snap is None: break
        chain.append({...})                   # record chosen snapshot
        # cursor drifts toward chosen snapshot (blend in phase space)
        cursor = circular_blend(cursor, best_snap.phases, weight=body_blend)
    return chain
```

**Algorithm in 4 phrases:**
1. Initial seed = encoded user text (phase pattern).
2. Scan stored snapshots, pick the most similar.
3. Record + blend cursor toward chosen.
4. Repeat.

Returns ordered chain — substrate's «walk through resonant memory».

### 7.2 Subtractive reformulation

В subtractive frame, the same algorithm IS a denoising sampling loop.
Re-label primitives:

| Wave_walk concept | Diffusion sampling equivalent |
|---|---|
| `cursor_phases` (current substrate sample) | `s_t` — sample at denoising step `t` |
| `phase_memory._snapshots` (stored phase patterns) | Inhibition kernel store — каждый snapshot = a learned suppression mask centered at that phase config |
| `circular_similarity(cursor, snap.phases)` | `1 - i_snap(cursor)` (snapshot's inhibition at cursor's location, complement) |
| `min_similarity` threshold | Activation gate: kernel only «fires» if cursor close enough к its centre (suppression magnitude exceeds threshold) |
| `cursor drift toward best_snap.phases` | Score-following step: cursor moves down inhibition gradient toward kernel centre (one denoising step) |
| `n_steps=3` loop | N denoising steps (analog of DDPM `T`) |
| Returned `chain` | Ordered sample trajectory through denoising process |

**Subtractive pseudocode (paradigm-relabeled, same logic):**

```python
def subtractive_sample(rt, user_text, n_steps=3, activation_threshold=0.20, step_size=0.5):
    """Generation = sampling. Same shape as wave_walk; reframed semantic.

    Substrate starts от user-encoded prior seed, runs N denoising steps
    by following score gradient (each step = pick the inhibition kernel
    that most «explains» current sample location, move sample toward it).
    """
    sample = adapter.encode(user_text)                   # initial seed s_0
    trajectory = []; visited = set()
    for t in range(n_steps):
        # Find dominant kernel at current sample location.
        # Each phase_memory snapshot represents one learned kernel — its
        # «inhibition» peaks at its stored phase. Inverse-similarity =
        # inhibition magnitude at sample.
        best_score, best_kernel = -inf, None
        for kernel in rt.substrate.phase_memory._snapshots:
            score = circular_similarity(sample, kernel.phases)   # = 1 - i_k(s_t)
            if score >= activation_threshold and score > best_score:
                if id(kernel) in visited: continue
                best_score, best_kernel = score, kernel
        if best_kernel is None: break
        visited.add(id(best_kernel))
        trajectory.append({...})                          # record sample
        # Denoising step: follow score gradient toward kernel centre.
        sample = circular_blend(sample, best_kernel.phases, weight=step_size)
    return trajectory
```

**Result: substantively identical code, paradigm-realigned framing.**

### 7.3 What's literally same vs what's structural change

**Same (no code change needed for a.4 mapping):**
- Loop structure (initial seed → iterate → return trajectory).
- Score function (`circular_similarity`).
- Selection rule (argmax with threshold).
- Update rule (phase blend toward chosen).
- Termination (no qualifying kernel).

**Structural change в interpretation (paradigm shift, не algorithm shift):**
- `phase_memory._snapshots` reinterpreted: from «retrieval candidates»
  к «learned inhibition kernel bank». Same data structure, different
  semantic role.
- `circular_similarity` is the **score function** `∇_s log q(s)`
  approximation pointing toward dominant kernel. Already what it
  measures — paradigm doesn't change implementation.
- `body_blend` reinterpreted: from «substrate becomes that memory» к
  «one Euler-Maruyama denoising step toward kernel centre».
- Trajectory itself IS the sample — final `sample` after `n_steps` is
  posterior mode (most likely substrate configuration given inhibition
  pattern).

**Wave_walk is already a partial subtractive implementation.** Just не
labeled as such. This is concrete evidence для paradigm difference 4.3
(generation-recall unification) — the mechanism already exists.

### 7.4 Kernel cache identification — what posteriors store

Crucial question for c.2 (posteriors interface split): **what data
structure carries inhibition kernels?**

In wave_walk, the «kernel store» = `rt.substrate.phase_memory._snapshots`
— each snapshot has:
- `phases` (np.ndarray, 8-D phase pattern) — kernel **centre**
- `context` dict (text, source, kind) — kernel **payload** для recall surface
- `ts` (creation time) — kernel **age** (informs decay weight)

**This IS the suppression kernel store** for the cortical / text generation
path. Each snapshot acts as a Gaussian-shaped inhibition centred at its
phase pattern. Score = inverse distance from cursor → indicates which
kernel «explains» the current sample's location.

For chem + posteriors c work, the analogue:
- Each `SuppressionPosterior` (c.2 hypothetical) stores:
  - `centre` (chem-space tuple, 5-D) — kernel centre в chem space
  - `weight` (scalar) — kernel strength
  - `width` (scalar или matrix) — kernel spread
- The set of all `SuppressionPosterior` instances = chem-space inhibition
  field
- `q(s) ∝ exp(-Σ_k weight_k · gaussian(s; centre_k, width_k))` —
  multi-kernel Boltzmann-Gibbs distribution

**Compare к `BaddleAxisPosterior` (current additive):**
- Stores `mean`, `variance`, `evidence_count` per axis (1-D Gaussian).
- One posterior per chem axis, не multi-kernel field.
- Bayesian update via likelihood multiplication.

**Migration sketch (informs c.2):**
- `BaddleAxisPosterior(axis)` → `SuppressionPosterior(centre=mean,
  width=variance, weight=evidence_count/normalisation)`. Bijection
  works for single-mode case.
- Multi-kernel case requires growing kernel bank dynamically
  (analogous к `phase_memory._snapshots` growing с each observation).
- Storage cost: O(K) kernels per axis instead of O(1) parameters per
  axis. Trade-off with multi-modal expressivity.

### 7.5 Other generation paths — analogous mapping

Same paradigm-relabel applies к the 3 other V2 generation paths
(per paradigm difference 4.3):

| Path | Current additive | Subtractive sampling reframe |
|---|---|---|
| `process/chat.wave_walk` | — | done in 7.2 |
| `process/spontaneous_recall` | retrieve phase_memory snapshot above z-score threshold | sample one kernel from cache weighted by activation magnitude |
| `process/rem_cycle` emotional pump | seeded by emotional snapshot, pumps neighbours | run N denoising steps от emotional seed (longer trajectory) |
| `process/cognitive_engine.hybrid_think` idea cultivation | iterative tool execution с convergence detection | denoising sampling с tool-call as discrete jump в kernel space (each iteration applies one «hand-picked» kernel) |

**Common structure across all 4:**
1. **Prior seed** — varies (chat: user text, REM: emotional snapshot,
   spontaneous: random, cultivation: pool seed).
2. **Denoising loop** — varies in N (chat: 3, REM: longer, spontaneous:
   1, cultivation: convergent).
3. **Kernel store** — phase_memory + (for chem) suppression posteriors.
4. **Result** — sample trajectory (the «output»).

**One implementation under c.10** — `denoise(seed, kernel_store, steps,
selection_rule)`. Each current path becomes а thin wrapper specifying
prior seed source + N + selection rule. **Estimated -500 LOC** across
the 4 paths (mostly path-specific code duplication retired).

> ⊙ **Reconsidered 2026-06-10 — the «-500 LOC» collapse was NOT pursued.** On
> scrutiny the 4 paths are different *operations*, not duplicated code: wave_walk
> is a multi-step walk on the **semantic** recall channel (`circular_similarity`),
> spontaneous a single z-score pick on the **felt** channel (`phase_proximity`) —
> two channels deliberately kept apart (merging them was rejected twice) — while
> REM and hybrid_think are LLM-orchestration, not wave-sampling. The litmus-clean
> part DID ship: the duplicated *scan* is centralised per channel (`_resonant_snaps`
> / `score_state_resonant`). Forcing all 4 into one primitive would merge the
> channels + abstract over wave-vs-LLM — anti-litmus. See diffusion-paradigm.md
> simplification #4.

### 7.6 Done criteria — verification против a.4 spec

Per `docs/diffusion-paradigm.md` § a.4:

- [x] **wave_walk reformulated** — § 7.2 paradigm-relabeled pseudocode.
- [x] **Sampling equation explicit** — `s_{t+1} = blend(s_t,
  argmin_k i_k(s_t), step_size)`. § 7.2 last block.
- [x] **Comparison к existing wave_walk highlighted** — § 7.3 lists
  literal-same vs paradigm-shift items explicitly. **Result: wave_walk
  IS already subtractive in mechanism, additive only in labeling.**
- [x] **Kernel cache identified** — phase_memory._snapshots act как
  inhibition kernel bank for text/cortical layer; SuppressionPosterior
  bank for chem layer (c.2 design sketch в § 7.4).

---

## 8. Pre-work crossfeed

The pre-work projection-smoothing experiment (`f361c21` commit, 2026-05-16)
**partially confirmed criterion #3** of workstream c gate:

- ✅ Boundary-thrash flicker (sync_regime + capacity_pressure) **was**
  projection-level — EMA + hysteresis fix it.
- ⚠️ Substrate-side drift через named_state regions (substrate genuinely
  traverses `flow → focus → burnout` over 60s under pure Langevin) **was
  not** projection-level — smoothing doesn't help.

This empirical finding maps к paradigm difference 4.1: additive substrate
under Langevin noise drifts through prior-peaked regions; subtractive
substrate would stay at uniform until inhibition arrives. **Drift problem
is structural artifact of additive frame.**

---

## 9. Roadmap для section a.3 (a.4 + a.5 done out of order)

Per `docs/diffusion-paradigm.md` workstream a spec. **a.1 + a.2 + a.4
+ a.5 shipped** (4/5). Only a.3 (diffusion-literature mapping)
remaining — supportive, не blocking c.9 gate.

### a.3 — Map к diffusion-model literature (3-4 h)

- Read 3 papers (Song 2021 score-based · Ho 2020 DDPM · Karras 2022)
- Build substrate ↔ diffusion table:
  | forward noise process | baseline reset on load |
  | score function `∇ log p` | inhibition kernel `-i(s)` |
  | denoising step | tick suppression-weighted update |
  | sampling | run N denoising steps от random seed |
- Mismatches enumerate (boundary conditions, schedule, energy landscape)

### a.4 — Generation = sampling worked example **SHIPPED** в section 7.

`wave_walk` paradigm-relabel + kernel cache identification + side-by-side
comparison + 3 other generation paths mapped — § 7.2 to § 7.5.

### a.5 — Testable predictions list **SHIPPED** в section 6.

Pre-launch baseline capture (§ 6.2) and decision matrix (§ 6.4) are
the c.9 cutover reference.

---

## 10. Open questions (informal, for future sessions)

1. **Persistence semantic в subtractive c.** Currently cortical re-noises
   on load (`ef3f967`). Should chem + posteriors also re-noise? Or do
   they carry trained kernels через session? Paradigm answer needed
   в a.4.

2. **Inhibition kernel representation.** `i(s; x)` = function на S.
   Substrate currently stores chem state vectors. Subtractive: kernels
   are likely matrices (one per posterior axis, indexed by chem-space
   region). Storage cost? Updating cost? Compare к additive's
   `BaddleAxisPosterior` (mean+variance per axis).

3. **Cortical-only validation period.** Already partial diffusion
   (cortical subtractive=True default). Run 7+ days to confirm
   criterion #1 of c gate. Igor's daily-use task.

4. **Active inference / action selection.** Standard FEP picks `a` to
   minimise expected `G(a)`. Subtractive equivalent: pick `a` that
   minimises expected inhibition on goal config? Same? Different?
   Future section a.4 (generation = sampling worked example).

---

**Status.** Sections a.1 + a.2 + a.4 + a.5 complete (sections 1-7
substantive content). Only a.3 (diffusion-literature mapping)
remaining — supportive, не blocking. Workstream a progress: **4/5 of
plan, theory complete enough к support direct rewrite**.

Per `docs/diffusion-paradigm.md` (2026-05-16 paradigm correction):
**direct rewrite**, не A/B-gated. Section 6 (predictions) re-framed
от cutover-gate к post-rewrite health checks. Igor's lived UX (P9) IS
the load-bearing verdict — no A/B baseline by design.
