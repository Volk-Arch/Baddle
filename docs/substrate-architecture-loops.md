# Substrate architecture — input→state→output→feedback loops

Canonical map of how V2 Baddle's substrate self-regulates. Compiled
2026-05-28 после полного аудита всех closures. Substrate IS a process:
**every input flows into state → state drives output → output's effect
feeds back as state change**. Where a loop fails к close, substrate
drifts; where loops are explicit, substrate genuinely regulates itself.

This is the durable reference. New paths added к substrate должны specify
which loop they close.

---

## 1. Substrate organs

| Organ | Role | File |
|---|---|---|
| State vector | chem(5) + aux(3) + body(3) — Substrate's current «felt» state | `core/state_vector.py` |
| Diffusion dynamics | SDE chem evolution + mean reversion + posterior inhibition | `core/diffusion_dynamics.py` |
| Phase dynamics | Kuramoto coupling на body phases + Hebbian K | `core/phase_dynamics.py` |
| Locus Coeruleus | NE-modulated hub-волна — phasic reset force | `core/locus_coeruleus.py` |
| Phase memory | Hopfield-style episodic snaps (chem + state + text + cochlear) | `core/phase_memory.py` |
| Wave observer | Coherence events — focus / dissonance / recall | `core/wave_observer.py` |
| Posteriors | Bayesian inhibition kernels per chem axis | `core/suppression_posterior.py` |
| Time waves | Circadian / ultradian / infradian rhythms | `core/timewaves.py` |
| Couplings (Hopfield W) | Amplitude couplings between chem+aux units | `core/couplings.py` |
| Cortical resonator | N=64 STDP-learned multimodal binding | `core/cortical_resonator.py` |
| Action graph | Semantic graph — thoughts, hypotheses, evidence | `memory/graph.py` |
| Action log | Episodic action chronicle (linear append-only) | `core/action_log.py` |

**Three memory organs map к brain anatomy:**

| Organ | Recall mechanism | V2 analog |
|---|---|---|
| Sensory cortex | Realtime resonance с STDP-learned W | `cortical_resonator.py` |
| Hippocampus | Phase/context-bound recall | `phase_memory.py` |
| Neocortex | Semantic/relational (graph + RAG) | `memory/graph.py` |

REM consolidation flows between them. **Don't collapse** — different
recall mechanisms.

---

## 2. Inputs

| Source | Affects | Path |
|---|---|---|
| User text (chat commit) | Phonemic cortex + body via streaming + chem via input-surprise + dialog RPE | `process/chat.py:execute → llm_gateway → _absorb_input_surprise` |
| Mic audio | Phonemic cortex (same CochlearPhaseAdapter as text) + presence | `runtime.feed_audio` |
| Typing (keystrokes) | `body[2]` typing phase + user presence + cortical tone gate | `main_loop._inject_typing_phase` |
| HRV (RR readings) | `body[0]` breath + `body[1]` hr + posteriors | `main_loop._inject_hrv_phases` |
| Time waves | Chem baseline modulation + cortex time slots | `diffusion_dynamics.autonomous_baseline` |
| Energy reservoir | Chem baseline offset (tired→damping) | `diffusion_dynamics.energy_baseline_offset` |
| Counter wave | bias_force в Langevin step | `process/counter_wave.py` |
| LocusCoeruleus hub | forcing term в Kuramoto step | `phase_dynamics.step(forcing=...)` |
| RAG retrieval | Cortex RAG slot + LLM prompt context | `chat.py + llm_gateway` (F11 shared) |

---

## 3. State → output map

| State component | Drives |
|---|---|
| chem[0] DA — gain | autonomic action threshold (`1.5 − DA`), urge_scout, urge_idea_pool, emission floor |
| chem[1] 5HT — hyst | recall sigma_k (`1.5 − 5HT`), urge_mood_recovery, memory decay rate, sampling temp |
| chem[2] NE — aperture | LocusCoeruleus hub forcing, sampling temp ↑ / top_p ↓ |
| chem[3] ACh — plasticity | body Kuramoto k_factor (Hasselmo), urge_analogy, sampling freq_penalty ↑ |
| chem[4] GABA — damping | urge_reflect, balance denominator |
| aux[0] valence | input-surprise appraisal, state-resonance affect axis |
| body phases | wave_walk cursor, wave_resonance retrieval, PLV |
| Q-factor | Sampling params (temp, top_p, top_k, freq/presence penalty) |
| named_state_proximities | Capacity policy, posture в LLM context (when surface_state ON), tool affinity |

---

## 4. Outputs (every response path)

| Output | Generation path | Feedback closure |
|---|---|---|
| LLM chat reply | `llm_gateway.chat` + sampling-param modulation | Dialog RPE next turn → 5HT + LTP/LTD + NE→hub |
| Wave-only reply | `chat.wave_walk` chain | Dialog RPE через `_last_chain_snap_refs` |
| Wave-proxy reply | `wave_proxy.try_handle` (chronological / time-anchored / semantic recall) | Dialog RPE через `_last_wave_proxy_snap_refs` (F3) |
| Tool reply (search_memory) | `process/search_memory` | Dialog RPE через `_track_response_for_dialog_rpe` (F1) |
| Tool reply (think / think_mode) | `runtime.think` cognitive engine | Dialog RPE through F1 closure |
| Spontaneous voice | `runtime.spontaneous` per ~2s | Dialog RPE umbrella (F6) — substrate's autonomous voice predicts user too |
| Task completion / abandon | `_attribute_task_rpe` | Task RPE → NE→hub + posterior absorb + 4F valence absorb |
| Goal outcome | `_attribute_goal_rpe` | Same as task + Layer 4 Hebbian |
| Self-prediction (one-tick) | `_check_prediction_rpe('self')` | NE→hub through shared mechanism |
| Self-prediction (multi-tick drift) | `_check_prediction_rpe('self-trend')` | NE→hub |
| Frustration streak (3+ negatives) | Per `_attribute_task_rpe` aggregate | NE→hub source='frustration_streak' (F4) |
| Wave observer recall | `WaveObserver.observe` → emits recall event | `snap.weight += replay_boost` via retrieve (F7 — built-in) |
| REM cycle | `wave_replay.replay` + consolidate_content_graph | Hebbian K + couplings + replay_touches → pruning |
| Cortical tone | `_apply_cortical_tone` (typing OR mic active) | `converge_K(k_gain · dR)` → body Kuramoto coupling (F2) |

---

## 5. Feedback loops (numbered, traced)

### L1 — Dialog prediction
```
substrate response → _last_response_phases
→ user replies → _compute_dialog_rpe
→ Δ = circular_similarity(user_phases, _last_response_phases)
→ _apply_dialog_feedback:
    (a) chem[1] (5HT) ± dialog_rpe_5ht_gain · centered_rpe
    (b) phase_memory snaps[i].weight ± dialog_rpe_ltp_gain · centered_rpe
    (c) NE += dialog_rpe_ne_gain · |centered_rpe| → hub-волна
```
**Close every response path.** Wave/tool/spontaneous/LLM — all 7. F5 age
gate (300s) drops stale predictions.

### L2 — Task / goal outcome
```
task close (complete / abandon / miss)
→ _attribute_task_rpe(node, outcome)
→ rpe = actual − expected
→ |rpe| ≥ 0.05: NE += task_rpe_ne_gain · |rpe| → hub
→ rpe ≤ -0.05: posteriors[axis].absorb(chem[i])
                negative_rpe_streak++
                if streak ≥ 3: NE += task_rpe_ne_gain · |rpe| (F4)
```

### L3 — Substrate self-prediction
```
each tick:
  prev_chem = state.chem.copy()
  expected = baseline + (prev − baseline)·exp(−γ·dt)
  → denoising_step happens
  → actual = state.chem after step
  → self_rpe = mean(|actual − expected|)
  → adaptive_resonance_threshold (mean+2σ on rolling 100)
  → outlier → NE += self_rpe_ne_gain · self_rpe → hub
```
Plus multi-tick: predict 10 ticks ahead via FIFO; same gating.

### L4 — Hub-волна reset
```
NE rises above baseline 0.5 + threshold 0.05:
  → LocusCoeruleus.amplitude = (chem[2] − 0.5)·2
  → step_phases: hub_phases drift (slow 0.02-0.06 rad/s)
                 inter-hub K=0.5 syncs them ~50 ticks
  → forcing = amp · mean_k(sin(hub_k − body_i))
  → injected into phase_dynamics.step drive
  → body K cluster destabilizes (destructive interference)
  → R falls (probe: 0.99 → 0.29 by tick 300)
NE decays through chem mean-reversion (γ=0.5)
→ amplitude returns к 0 — substrate ready для new pattern
```

### L5 — Hebbian learning (slow)
```
each tick (gated by pattern_health):
  phase_dynamics.K += lr · cos(θ_j − θ_i) (cos symmetric Hebbian)
  couplings.w += lr · (state.units · baseline)
→ substrate slowly learns coupling patterns from lived state
→ REM cycle replays high-weight snaps → reinforces graph nodes
→ pruning drops nodes below median replay_touches
```

### L6 — Body / chem interaction
```
chem evolution (Langevin):
  body unaffected by chem directly
  BUT phase_dynamics.step k_factor = clamp(0.5, 1.5)(1.5 − chem[3])  (ACh)
  AND LocusCoeruleus forcing from chem[2] (NE)
  AND adaptive_sigma_phase from coherence_history (anti-stuck)
→ chem state shapes body Kuramoto dynamics continuously
```

### L7 — Cortical → body (user-stimulated)
```
typing OR mic audio OR RR sensor активны (within their windows):
  → cortex's coherence drift dR
  → converge_K(k_gain · dR)
  → body Kuramoto coupling shift
  signed: dR>0 = engagement, dR<0 = openness
  Self-extinguishing: dR→0 при settling
Gate: protected against intrinsic cortical noise (probe: idle dR ~0.08
not zero; gate keeps body K stable when no user-input). Three modalities
gated с parity — all three are ways user влияет на substrate.
```

### L8 — Input surprise (user message)
```
user message arrives:
  predict via _input_expectation (slow «weather» EMA)
       and _context_expectation (fast «current thread» EMA)
  blend weighted by Q-factor
  surprise = precision_weighted_surprise
  → appraisal: NE/ACh up, signed valence
  → habituate both EMAs toward this input
→ familiar user on familiar topic stops rattling
```

### L9 — Sampling shapes LLM output
```
each LLM call:
  Q-factor = q_factor(posteriors, body, timewaves)
  substrate_llm_params(Q, state):
    Q layer:     temp ← 1−Q, top_p ← 0.5+0.5·Q, top_k ← MIN+(1−Q)·RANGE
    Chem nudges:
      NE excess: temp ↑, top_p ↓
      5HT deficit: temp ↑
      ACh excess: freq_penalty ↑
  → LLM responds с distribution coloured by substrate state
  → response surfaces FROM substrate's «felt configuration»
  → user replies → L1 closes
```

### L10 — REM cycle (24h)
```
night_cycle.run (every ~24h, low pattern_health gating):
  wave_replay.replay:
    random phase_memory snaps → force body к snap phases
    Hebbian on K + couplings.w
    query_action_graph (substrate-relative cutoff)
    matched nodes: replay_touches++, last_accessed touched
  emotional pump: top-confidence graph nodes
  creative: embedding-close + path-far pair → manual_link edges
  pruning: relative median over replay_touches drops untouched-and-low
→ memory consolidates через wave-driven replay
→ next-day recall uses learned patterns
```

### L11 — Prospective outcome (preemptive hub)
```
every ~50 ticks (~10s @ 5Hz):
  probe = _current_phase_signature() (5-d body⊕affect)
  hits = action_log.query_similar(probe, k=10) — past actions in similar config
  prospective_rpe = Σ sim·outcome_rpe / Σ sim — weighted aggregate
  rolling history (cap 100, min_samples 10)
  → if prospective_rpe < mean − 2σ AND < −0.1 absolute:
       NE += prospective_ne_gain · |prospective_rpe| → hub
       source='prospective'
```
Substrate recognizes «this felt-config tends к bad outcomes» BEFORE acting.
Closes the «event → consequence vector → future feedback» loop — substrate
not only reacts к failure (L1/L2/L3) but predicts and preempts based on
lived history.

### L12 — Energy / valence (autonomous life)
```
LLM call → substrate.energy -= ENERGY_COST_LLM_CALL
each tick → substrate.energy += ENERGY_RECOVERY_PER_TICK (caps at 1.0)
each tick → step_valence (AR(1) с bias from goal_pressure)
→ chem baseline modulated:
    energy low → damping shift
    valence neg → tone shift
→ substrate cycles между work / recover natural rhythm
```

---

## 6. Closure verification table

Status legend: ✅ closed · ⚠ diagnostic-only (по design) · 🔵 informational

| Output / signal | Status | Notes |
|---|---|---|
| LLM chat reply | ✅ | L1 — dialog RPE |
| Wave-only reply | ✅ | L1 — `_last_chain_snap_refs` |
| Wave-proxy reply | ✅ | L1 — `_last_wave_proxy_snap_refs` (F3) |
| Tool reply (search_memory) | ✅ | L1 — F1 fix |
| Tool reply (think) | ✅ | L1 — F1 fix |
| Spontaneous voice | ✅ | L1 — F6 fix |
| Task complete / abandon | ✅ | L2 — task RPE |
| Goal outcome | ✅ | L2 |
| Frustration streak (3+) | ✅ | L2 — F4 fix (NE bump) |
| Self-prediction one-tick | ✅ | L3 |
| Self-prediction multi-tick drift | ✅ | L3 |
| LocusCoeruleus hub fire | ✅ | L4 → L6 reset |
| Hebbian K/w update | ✅ | L5 |
| Wave observer recall event | ✅ | snap.weight via retrieve.replay_boost |
| REM consolidation | ✅ | L10 |
| Cortical tone (typing) | ✅ | L7 |
| Cortical tone (mic) | ✅ | L7 — F2 fix |
| Cortical tone (HRV/RR) | ✅ | L7 — 3rd user-input modality parity |
| Input surprise | ✅ | L8 — directional appraisal |
| Sampling-param coloring | ✅ | L9 — closes through L1 |
| RAG cortex slot | ✅ | Shared with LLM context (F11) |
| novelty_score / silence_ratio | ⚠ | UI diagnostic — substrate's «maturity» readout |
| Spectrum / PLV | ⚠ | UI diagnostic |
| posteriors snapshot trace | ⚠ | UI metric |
| capacity_forecast event | ⚠ | Observe-only by design |
| fragility band | ✅ | Reaches `converge_K` AND prompt (when surfacing ON) |
| substrate_frustrated event | ⚠ | UI suggestion — substrate-side closed via F4 |

---

## 7. Where this fails — things k watch для

### Cold-start substrate
- Phase memory empty / sparse → state_resonance silent, wave_resonance silent
- Self-prediction history < 30 samples → warmup gate active
- Substrate quiet by design (not «restless brand new») via warmup + min_samples

### User pauses (long gap between messages)
- F5 age gate (300s) drops stale dialog RPE prediction
- Substrate doesn't chase skewed signal
- Next message starts fresh, no «predicted at 14:00» vs «replied at 17:00» comparison

### Tool path skipping closure
- F1 fix — search_memory + think now track responses through dialog RPE
- WITHOUT F1, substrate compared next-message к whatever ran before tool, skewing 5HT

### Wave-proxy invisible coupling
- F3 fix — `wave_proxy` now stashes its OWN snap refs explicitly
- Без F3, side-effect from earlier `_wave_resonance_lines` was target of LTP/LTD

### Heavy cortical compute outside typing
- Cortex always runs (STDP learning continuously)
- BUT body K influence gated к user-input (typing OR mic)
- Idle cortex doesn't drift body coupling (probe shown intrinsic dR ~0.08 sufficient к disrupt body without gate)

---

## 8. Adding new paths

When adding new substrate behavior, ask:
1. **Which loop does this close?** Reference L1–L11.
2. **Does the output feed back или sit как diagnostic?** Diagnostic = UI surface marked ⚠ in §6.
3. **Where's the state mutation that responds к it?** Direct chem change, posterior absorb, hub trigger, Hebbian update, или nothing (= diagnostic).
4. **Substrate-relative threshold or magic constant?** Use `adaptive_resonance_threshold` (см. [`feedback_substrate_relative_threshold`](../memory/feedback_substrate_relative_threshold.md)).

**Anti-patterns:**
- New stored scalar that drives decisions but isn't updated by lived data (substrate-balanced pruning paradigm — confidence emerges, не stored)
- Magic threshold constant where substrate-relative would work
- Output that surfaces к UI but не triggers state change (when intended to influence behavior)
- Parallel decision paths reading same chem axis (one primitive per axis — keep DA/5HT/NE/ACh/GABA-shaping consolidated)

---

## See also

- [can-baddle-develop-depression.md](can-baddle-develop-depression.md) —
  pseudo-clinical case studies showing paradigm в action: how sustained
  negative environment pushes substrate's chem state в depressive region
  (3 сценария + treatment + prevention)
- [paradigm.md](paradigm.md) — V2 substrate paradigm fundamentals
- [substrate-autonomous-life.md](substrate-autonomous-life.md) — Layers 2+3 (energy, valence, time)
- [continuous-substrate.md](continuous-substrate.md) — SDE evolution
- [project-hub-locus-coeruleus-20260528.md](../memory/project_hub_locus_coeruleus_20260528.md) — Hub-волна details
- [substrate-relative-threshold](../memory/feedback_substrate_relative_threshold.md) — paradigm primitive

This document IS the canonical closure map. Update when adding loops.
Audit cadence: per major paradigm shift.
