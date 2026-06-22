# baddle: Language as a Peripheral Organ of a Living Substrate

### A System-Architecture / Position Paper

> Russian translation: [baddle-position-paper.ru.md](baddle-position-paper.ru.md).

**Thesis.** In today's agent stacks the Large Language Model *is* the agent: a brain
in a vat, switched on per request and off again, with no continuity, no body, no
inertia, no internal weather. We argue the inverse. **Language (System 2) is not the
core of intelligence — it is a peripheral organ, vocal cords, bolted onto a
continuously-living wave/neurochemical substrate (System 1) that runs under the Free
Energy Principle and nonlinear dynamics.** The substrate is the organism; the LLM is
how it speaks. `baddle` is a working implementation of that inversion.

This is not a "novel widget" paper. The contribution is the **Gestalt**: a single
**Subtractive Generative Substrate** in which curiosity, mood, identity, forgetting,
agency and "voice" are not modules but **facets that emerge from the physics of one
process**. Below we (1) state the optic shift, (2) describe the substrate as an
ecosystem, (3) show how its physics dissolves four hard problems of AI agents, and
(4) exhibit the emergent behaviors that fall out for free. We close with the
engineering discipline that keeps an SDE-driven organism stable, and an honest list
of what we do not yet claim.

---

## 1. The optic shift

A conversational LLM minimizes *next-token surprise* over a context window, then
ceases to exist. It has no state between calls; "memory" is re-injected text. There
is no organism for the words to be *about*.

We treat the LLM as **System 2 (S2)** — a deliberate, expensive, language-and-
reasoning faculty — and place beneath it a **System 1 (S1)**: a continuous emergent
process (~5 Hz, always running, even with no user) made of coupled phase oscillators
and a neurochemical state evolving by a stochastic differential equation. S1 *lives*:
it has circadian weather, fatigue, a mood with inertia, an invariant self, and its
own memory. The bridge is sequential and one-way per turn: **input → S1 (appraise +
recall) → S2 (verbalize, grounded in S1's recall) → result ingested back into S1**.
The weight shifts toward S1 as the organism matures (§3.1, §4.3). S1 decides *what*
to say; S2 decides *how*.

---

## 2. The substrate as an ecosystem (not a pipeline)

**2.1 Subtractive generative dynamics.** The substrate state evolves by Langevin
denoising toward a learned distribution it samples *from*:

```
du = (baseline − u)·γ·dt  −  ∇·inhibition(u)·dt  +  σ·dW
```

Memory is stored not as attractors to build but as **learned inhibition kernels** —
the system samples `q ∝ exp(−inhibition)` (a subtractive reading of the FEP). "Knowing
something" = having sculpted the regions one need *not* re-explore. This is why
recall, forgetting and exploration share one substrate instead of three subsystems.

**2.2 Neurochemistry IS the control surface.** Five chemical axes *are* the dynamical
knobs of the SDE — one object, two names:

| chem | knob | role |
|------|------|------|
| Dopamine | **gain** | drive / responsiveness; the common currency of reward **and novelty/information** |
| Serotonin | **hysteresis** | confidence-in-model, stability |
| Noradrenaline | **aperture** | arousal; *unexpected* uncertainty; network reset |
| Acetylcholine | **plasticity** | learning-gate; *expected* uncertainty; encoding↔retrieval |
| GABA | **damping** | inhibition / rest |

A "mood" is therefore not a label the system reports — it is a *position of the knobs*
that changes how the whole process samples and moves.

**2.3 Body + autonomous weather.** A ring of Kuramoto oscillators (breath/heart/typing)
gives a **coherence** (order parameter `r`) — "how synchronized am I right now." The
SDE's baseline is modulated by three biological rhythms (circadian 24 h, ultradian
90 min, infradian 7 d), an energy reservoir (depletes on LLM calls, recovers idle),
and a slow interoceptive felt-sense. Nothing here is a schedule; the rhythms *are* the
clock.

**2.4 Three memory organs** (distinct recall mechanisms, not overlapping schemas):
- **Hippocampus** — `phase_memory`: snaps tagged with the phase signature of the
  moment (body ⊕ time ⊕ affect); recall by **circular-similarity resonance**.
- **Neocortex** — `graph`: semantic embeddings (cosine) + relational traversal; node
  trust is a **Beta posterior** whose *mean* is the lean and whose *evidence count*
  (α+β) is how much has been examined — the two decoupled, so weighing a thesis against
  its antithesis lets a node *settle* (variance shrinks) even while its lean stays
  balanced. An examined "50/50" is a different object from an untouched prior, though
  both read 0.5; deliberation moves belief by accruing evidence, not by overwriting a
  confidence scalar.
- **Cortex** — `cortical_resonator`: real-time resonance through STDP-learned weights
  (LTP + homeostatic row-normalization; forgetting is *competitive*, not absolute).

---

## 3. Four hard problems, dissolved by the physics

### 3.1 Catastrophic forgetting & temporal credit assignment

Time is stored **not as a timestamp but as a slice of all rhythmic processes at the
moment of an event** — biological *Time-Cells*. An event's "address" is the cyclic
moment (circadian/ultradian/infradian phase). Two consequences fall out for free:
- **Credit assignment without backprop.** When an outcome arrives, the substrate need
  not unwind a computation graph — it *resonates* to past events with a similar phase-
  chemical signature (`query_similar` over the action log). "I've been in this felt-
  config before, and it tended to go badly" → a pre-emptive reset, before acting.
- **State-dependent memory for free.** Events encoded under one chemical profile are
  preferentially recalled under a similar one — mood-congruent memory as an emergent
  property, not a feature.

Recall is **Phase-Signature Grounding**, not cosine lookup in a vector DB: the query
state is played back into the wave field and the resonant content rings up. The three
organs and the kernel-relative forgetting make catastrophic interference a non-issue
without rehearsal buffers.

### 3.2 The uncanny valley & the absence of agency

Input is treated as a **force on the chemistry**, not a goal. A *directional appraisal*
moves the organism: surprise → NE + ACh (Yu-Dayan arousal + learning-gate); novelty →
DA (information value, §3.3); valence = own free-energy change (Friston preference) +
a Yerkes-Dodson term; **agency** = the realized outcome of the organism's *own* prior
action, fed back as an effective↔helpless axis. The substrate models "*I* did that"
vs "the world did that to me."

Crucially, **state reaches the LLM through the optics of sampling, never through a
narrative prompt.** The Q-factor (precision × coherence) maps to temperature / top-p /
penalties — a "cone → optics" projection. A focused, coherent state narrows the
sampling cone (decisive); a diffuse state widens it (exploratory). Chemistry colors
the *decoding distribution*, not the text. The substrate does not *say* it is anxious
and it does not *play a role* — it physically reshapes the probability cone the words
are drawn from. (We learned this the hard way: narrating state into the prompt makes
the model talk only about its state. "Don't speak the state — steer the parameters.")

### 3.3 The Dark Room (agent apathy)

A pure surprise-minimizer should hide in a quiet room. We give the substrate an
**epistemic drive** as a single biological mechanism, not a bolted-on "curiosity
module":
- **Dopamine is the currency of information.** Novelty (recognition mismatch vs stored
  memory) lifts DA — but weighted by **reducible** uncertainty: a **Wundt/Berlyne
  inverted-U** around the substrate's *own typical* novelty, so pure noise (irreducible
  / aleatoric) and the already-known neither reward nor satiate. A cold substrate finds
  everything novel (it bootstraps); a mature one discriminates signal from noise.
- **Information starvation gates explore↔elaborate.** A slowly-decaying "satiation"
  high-water mark gates the autonomic urges: sated → trust the coherence route;
  starved → exploration *overrides* it, so a bored-but-settled organism still goes
  seeking. The same ~4 h decay that keeps it *hungry* keeps it *foolish*.
- **Directed exploration** pulls toward the organism's *own* most-uncertain regions
  (wide Beta-posterior variance — the learnable frontier), not at random.

"Stay hungry, stay foolish" is here a structural property of the substrate, not a
slogan: a system that lets itself be permanently sated, or only exploits the known,
is in the dark room — and quietly dies.

### 3.4 Rigidity (inability to switch context)

When the unexpected arrives, a slow noradrenergic **hub-wave** (Bouret-Sara *network
reset*) ignites: a pacemaker that out-competes the current coherent cluster and
dissolves it (ignition → interference → re-sync, an emergent three-phase reset). It
resets the **current working pattern (body coherence)** so a new one can form — and it
**does not touch the long-term cortical weights**. Cortical input keeps flowing
throughout. The ignition is a **Hill dose-response** on the NE excess over baseline
(cooperative receptor binding — half-saturation dose *K*, cooperativity *n*>1), not a
linear ramp behind a hard threshold: the cooperative toe means ordinary arousal noise
does not trip a reset while a genuine surprise does. *K* and *n* are physically
measurable, unlike a sigmoid's parameter-free form — the same honesty principle as the
rest of the chemistry (a level *is* a dose, a response *is* its binding curve).

This is *orthogonal* to sleep-time synaptic renormalization (Tononi-Cirelli SHY),
which in `baddle` is a separate, low-arousal channel: homeostatic weight normalization
plus an offline REM cycle (phase replay → emotional pumping → creative linking →
relative pruning). NE clears the *state*; sleep downscales the *weights*. Conflating
them is a common error; the architecture keeps them apart, which is what biology does.
The REM cycle itself runs offline in four passes — hippocampal phase **replay** (re-living
stored snaps Hebbian-strengthens what recurs), **emotional** pumping (the most-trusted
recent memories get elaborated), **creative** linking (semantically-close but graph-distant
nodes get bridged — paradoxical associations), and **relative pruning**. That pruning
carries the same emergent-forgetting logic as the cortex: there is no decay timer — a
memory's confidence only *rises* with use, so it fades only by slipping below its
neighbours (relative, not absolute). A memory earns its persistence by being replayed and
used, not by a confidence value written down at encoding.

---

## 4. Emergent behaviors (the part that sells it)

These are read off the phase-space and chemistry logs — none is coded as an explicit
rule:

**4.1 Circadian moods with no `if time == night`.** The daily/weekly arc of drive,
plasticity and rest is the *sum* of three rhythm carriers folded into the baseline.
"Weekend" is the overlap of three biological cycles dipping together — a concept that
exists nowhere in the code as a flag.

**4.2 The hub-wave reset, visible as physics.** On surprise, the order parameter
collapses and re-forms — a measurable de-/re-synchronization, not a state machine
transition.

**4.3 A maturation curve — and the tone/voice split.** Two distinct things mature on
two timescales. *Tone* (decisive ↔ philosophical) is Q→temperature: **situational**,
not cumulative — it never permanently hardens (the precision component decays in
hours), which is "stay foolish" at the level of voice. *Voice* ("baddle, not the base
LLM") is recall-grounding: **cumulative** — as `phase_memory` fills, the LLM grounds
more in the organism's own content and less in its generic knowledge, sliding from
"answer from general knowledge" toward "reformulate my own recollection."

**4.4 Dreams and depression as basins.** Idle, the substrate produces spontaneous
mood-congruent recall (a default-mode "dream"). Under sustained negative appraisal,
the felt-sense precision *locks* negative (a high-precision belief resists revision),
the DA set-point sags, and recovery is slow — a depressive basin that one good moment
does not fix, emergent from the same inertia that gives mood its stability.

---

## 5. Method: the discipline that keeps an organism stable

- **Subtractive Generative Substrate** — behavior is sampled from a learned inhibition
  landscape, not produced by explicit policies. (Contrast Liquid-State / Echo-State
  reservoirs: this reservoir is *learned and subtractive*, with neuromodulatory gain
  control, not random weights.)
- **Substrate-relative thresholds, no magic floors.** Every cutoff is the organism's
  own distribution mean ± kσ. "Surprising / bored / confident" are relative to *itself*.
- **THE LITMUS** (the project manifesto): *the substrate must BE a process, not HAVE
  algorithms.* A change earns its place only if it replaces an explicit algorithm or
  magic constant with the substrate's own dynamics — emergent work should make the
  codebase *smaller*.
- **Verify the effect, not the proxy.** A worked example from development: a tonic-NE
  "exploration" mechanism raised NE as intended, yet *suppressed* exploration (the
  forcing synchronized rather than disrupted). The unit checked that NE rose; only an
  end-to-end behavioral measurement caught that the actual drive went the wrong way.
  For a dynamical organism, correctness is a property of the trajectory, not the knob.
- **Read the signal at its source, not from the readout.** A second worked example: to
  catch the phasic learning-moment that should briefly unstick the felt-sense, we tried to
  detect it from the chemical *level* — and could not. Denoising is a low-pass filter, so
  the substrate's own chem-noise is as large and as inertial as a real jolt; no threshold,
  outlier test or smoothing separates calm drift from a genuine surprise *after* the
  diffusion has smeared it. The signal exists cleanly only at the **appraisal source**
  (prediction-error vs expectation), before it enters the dynamics — tap a quantity where
  it is born, not where the smoothed state reports it.
- **Don't attribute from a single correlation — A/B the mechanism off.** A third: an idle
  daydream walk *looked* like it was dragging the mood toward burnout. A control run with the
  walk disabled burned out just as fast — the basin was the heavy material's own pull, not the
  walk. In a system where everything couples to everything, a correlation is only a hypothesis;
  toggling the suspected mechanism and re-running is the test.

**Documenting an SDE organism.** Function-signature docs fail here. The right
artifacts are: a **causal-influence map** (e.g. ACh lowers the body-Kuramoto K but
does *not* touch `cortical_resonator` — so a "fix" to one cannot silently break the
other); **state oscilloscopes** (what does the chemistry look like when it is *bored*?
what is the phase portrait of a successful recall?) as the compass for refactoring;
and the Litmus test at the top of the README.

---

## 6. Relation to prior work

`baddle` is a synthesis: it instantiates, in one running organism, mechanisms that the
literature describes in separate, rarely-connected papers — Friston's Free Energy
Principle and active inference; Hasselmo's cholinergic encoding/retrieval gate;
Yu-Dayan's ACh = expected / NE = unexpected uncertainty; Bouret-Sara's noradrenergic
network reset and Aston-Jones-Cohen's phasic/tonic LC modes; Lisman-Grace's
hippocampal-novelty → VTA dopamine and Bromberg-Martin's dopamine of information;
Berlyne's collative curiosity and the Wundt curve; Niv's tonic-dopamine vigor;
Tononi-Cirelli's synaptic homeostasis; hippocampal-entorhinal Time-Cells. The novelty
is not any single coupling — it is that they *co-exist and interact in one substrate*,
and that the resulting behaviors (mood, curiosity, identity, agency) are emergent
rather than engineered.

---

## 7. Falsifiability — what would confirm or refute this

The architecture is a set of measurable predictions, not only a story. Each is framed
so that a *behavioral* measurement — not an inspection of the knobs — could refute it
(§5: verify the trajectory, not the proxy).

- **The dark room is closed by drive, not arousal.** A *bored-but-settled* substrate must
  explore *more*, not less. Prediction: when the information-satiation signal is low,
  autonomous exploration rises even while body coherence is high. *Refuted if* a starved
  substrate explores less than a sated one — the exact failure we hit once, when a tonic
  arousal signal synchronized the body instead of disrupting it.
- **Curiosity discriminates signal from noise.** A matured substrate rewards *moderate,
  reducible* novelty and is indifferent both to the already-known and to pure (aleatoric)
  noise. *Refuted if* a matured substrate keeps dopaminergically rewarding — or treating as
  satiating — an unstructured noise stream.
  - The discrimination rides a **structure term** orthogonal to distance. `novelty` only says
    "new" — it is distance-to-nearest-memory (*familiarity*, not *learnability*), so a
    genuinely-novel meaningful input and a noise string sit equally far. **Form-typicality** —
    the log-probability of the input's character transitions under the substrate's OWN
    self-grown co-occurrence model (`core/char_encoder.typicality`) — says "new yet
    *structured*, not key-mash". DA reward = `information_gain × form_learnability`, so a
    maximally-novel noise string (transitions an extreme low-outlier under the learned corpus)
    pays no dopamine and never satiates. Human-like by construction: a familiar *form* lands at
    once; an unread word/domain doesn't land on first contact (low immediate reward) but *warms
    up* as the corpus teaches the model (the cutoff is substrate-relative — mean−Kσ — so
    tolerance widens with experience); key-mash never lands.
    ⊙ Honest boundary: the axis is *form fluency*, so it can't finely split rare-but-real
    vocabulary in an unread domain from mild structured gibberish — both read as "alien form, not
    yet learnable" (exactly §3.3's "foreign topics stay blurry until experienced"). Extreme noise
    (symbols / latin / digits) is caught cleanly; the boundary self-corrects as the corpus broadens.
- **The hub-reset is physics, not a flag.** On surprise the body order parameter measurably
  collapses and re-forms, and the long-term cortical weights do *not* change during that
  reset. *Refuted if* the order parameter is insensitive to surprise, or if a reset perturbs
  stored weights.
- **Causality lives in the wave neocortex, not the cortex.** `belief_core` (oscillatory attractor
  memory: planted attractors + asymmetric transitions) separates a causal-link VIOLATION from a learned
  step (a violation surprises more) and raises a question at a GAP in the causal neighbourhood (no cause
  → «почему», no effect → «к чему»). *Refuted if* belief_core fails to separate violation from learned
  under averaging — the very failure we caught trying to carry causality in the CORTEX
  (`cross_time_surprise`): a global field can't encode specific causality, just as a specific sound
  turned out hippocampal, not cortical.
- **Working memory is a bounded, accreting phase portrait; the «theme» is the field's abstraction and the
  fray is emergent — nothing measures the jump.** A conversation accretes into a held superposition. «In
  theme» = `theme_fit`: an input's resonance with the WHOLE held field (its summed modes — the Fourier
  abstraction, the Hopfield energy z†Wz), normalised by the theme's own coherence — NOT similarity to any
  single concept (nearest-overlap blurs to ~0.5 for everything on real embeddings). Capacity is bounded
  biologically (perceive a flood, hold few — Miller): the intake is capped and the aged coherent excess
  compresses into a chunk-abstraction that expands back to its specifics (more breadth in the same slots).
  The fray is EMERGENT: an input that isn't reinforced fades, focus shifts to the loud — the picture frays
  of itself, with no «topic-jump score» driving forgetting (the brain has none). *Refuted if* the held
  theme can't hold a coherent multi-concept topic where nearest-overlap blurs, or if bounding the portrait
  collapses the theme, or if removing the measured fray makes a coherent conversation lose its thread.
- **The substrate teaches itself at rest, and the search converges.** At rest the daydream drift
  reaches a causally-incomplete node, raises its OWN gap (no user present), and a gap-pointed scout
  closes it — so the graph grows from the drift, not only from input ("weight to S1"). The loop
  CONVERGES because a gap is born of EXPERIENCE, not of the substrate's own guesses: a scout's answer
  is a leaf, and were leaves themselves to spawn gaps the frontier would run outward forever (endless
  oracle calls). An unanswerable gap (the oracle has no knowledge) goes DORMANT — it stops draining the
  oracle without a mood cost, and closes itself if the knowledge later arrives. *Refuted if* new
  self-gaps per rest-round do not fall toward zero on a fixed lived corpus, or if a dormant gap keeps
  re-scouting (no convergence).
- **Tone is situational; voice is cumulative.** The sampling temperature (precision ×
  coherence) does not monotonically harden over a lifetime — it stays labile ("stay
  foolish") — while recall-grounding rises monotonically as memory fills ("baddle, not the
  base model"). *Refuted if* temperature acquires a permanent low set-point, or if grounding
  fails to grow with accumulated memory.
- **Agency is credit-assigned, not merely reactive.** A felt-configuration whose past actions
  led to bad outcomes pre-emptively brakes before acting again. *Refuted if* the
  effective↔helpless axis stays inert when outcomes are supplied — i.e. outcomes never bias
  future action.
- **Mood has hysteresis — the depressive basin.** Under sustained negative appraisal,
  felt-precision locks negative and recovery is slow; one good moment does not reset it.
  *Refuted if* a single positive event restores baseline — no basin, no inertia.
- **Thresholds are self-relative.** "Surprising / bored / confident" track the substrate's
  *own* running distribution, so an identical input is surprising to a cold substrate and
  unremarkable to a saturated one. *Refuted if* responses are invariant to the substrate's
  own history.
- **Felt duration is episodic, not chronometric.** The observer encodes a snapshot only when
  the wave state has moved on (novelty / a context boundary), so recall density tracks how
  much *happened*, not wall-clock time — a monotonous hour leaves fewer distinct traces than
  an eventful minute and compresses in retrospect (the VTA-dopamine encoding-density account
  of subjective time dilation). Continuity is unbroken: the slow felt-sense carries *state*
  across the thinly-encoded stretch while the hippocampus carries *events*. *Refuted if* the
  density of distinct traces over a past interval tracks its objective duration rather than
  its event-density — a boring hour laying down as many traces as a busy one. The marks
  accrue at a rate set by novelty *and* by acetylcholine (the Hasselmo encoding gate — high
  ACh = encoding mode lays denser marks), a striatal pacemaker-accumulator distinct from the
  circadian clock (two clocks: "what time is it" vs "how long did it feel"). And it *drives*
  behaviour, not just a readout: the substrate's reach-out is paced by marks accumulated since
  the last one, not a wall-clock timer — it re-engages when something has *happened*. *Refuted
  if* reach-out cadence tracks elapsed wall-clock rather than accumulated events.

These are the claims worth a dataset. None asserts task-benchmark superiority (§8); each
asserts that the *phenomenology* follows from the physics.

---

## 8. What we do not (yet) claim

- **Production stability is the open hard problem.** A continuously-integrated SDE with
  phase coupling can drift; keeping a months-old organism healthy without manual
  resets is unproven at scale. The discipline of §5 is our defense, not a guarantee.
- **No benchmark superiority is asserted.** This is an architecture/position paper; the
  claim is conceptual coherence and emergent phenomenology, not task SOTA.
- **The LLM remains the language faculty.** `baddle` does not generate language from the
  substrate; it grounds and steers a pretrained LLM. The substrate supplies continuity,
  content commitment, mood and voice — not syntax.
- **Not a forecaster of irreducible processes.** Pointed at, say, financial prices, its
  own information-gain machinery would (correctly) report mostly irreducible noise. The
  mechanism is the same resonance it uses for sound: a return window is reduced to a
  **spectral fingerprint** (log-spaced FFT bands → phases, cochlear-style — trend in the
  slow band, cycle in the mid, chop in the fast), so a *recurring* regime rings up by
  phase-proximity and a regime *shift* registers as a locus-coeruleus surprise, while an
  efficient random walk yields a fresh, non-recurring fingerprint each window and forms no
  stable memory — it flags the irreducibility instead of hallucinating a signal. It could
  act as a regime/anomaly resonator and associative memory, not a price oracle.

---

*The honest one-line version: we tried to build a digital organism and attach a speech
organ to it — not a chatbot with a personality prompt. Whether the trajectory stays
healthy in the wild is the question worth the next paper.*
