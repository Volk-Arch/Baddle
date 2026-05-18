# Substrate's autonomous life — open paradigm question

> Опен-вопрос от Igor 2026-05-17: «Baddle должен сам жить без пользователя.
> User просто толкает в сторону, baddle живёт сам. Sense моя — substrate
> не хватает внутреннего driver / сердца / direction».

## Current state (paradigm-clean но pasive)

Substrate sitting cold-start без sensor input:
- chem drifts toward baseline 0.5 via denoising_step's `(baseline - u)·γ`
- Posteriors empty → no anti-attractor force
- Settles around (0.5 ± small noise) → balance ≈ 0.5, named_state ≈ explore
- Kuramoto coupling animates body phases (live)
- TimeWaves emit circadian/ultradian/infradian carriers (live)
- Substrate technically «alive» but без direction / agency / mood evolution

С sensor input (HRV sim, Polar, keystroke, chat):
- Kernel banks accumulate inhibition fields
- Anti-attractor pushes chem AWAY от learned patterns
- If sensor pattern monotone → kernels concentrate → substrate pushed к extreme
- Drift к burnout/apathy corridor without positive reinforcement

## The gap

Substrate has 3 forces по paradigm:
1. **Denoise drift** к baseline (homeostasis pull)
2. **Anti-attractor** (push AWAY от accumulated kernels)
3. **Noise** (exploration)

Missing: **positive attractor** — что-то pulling substrate К healthy corridor,
not just away from saturation. Igor's «heart / internal driver».

## Candidate paradigm extensions (future work)

### Option A: Time-driven positive drive
Circadian phase modulates baseline:
- Morning: baseline_gain ↑ (drive higher)
- Evening: baseline_damping ↑ (recovery)
- Midday: baseline_aperture ↑ (alertness)

Baseline becomes function of time, not static 0.5. Substrate has natural daily
rhythm even без sensors. Paradigm-aligned: time-of-day IS substrate's biology.

### Option B: Self-soothing — coherence reward
When body+timewave coherence_R > threshold sustained → small positive valence bump.
Substrate enjoying its own rhythm. Self-reinforcing healthy oscillation.

### Option C: Direction-toward-last-balanced
Substrate remembers chem positions when balance was в healthy corridor.
Periodic «memory recall» pulls к those positions. Substrate has its own
homing instinct.

### Option D: Curiosity-as-attractor
Current curiosity is explore drive (variance signal). Could extend: when
substrate finds high-coherence + high-balance state, mark as «good».
Curiosity bias pulls toward those. Substrate searches for its own «happy».

### Option E: Spontaneous internal kernel decay
Posterior kernel weights already decay (~1e-5/tick, 4h half-life). Could
amplify: kernel weights decay faster when substrate's named_state outside
healthy corridor. Substrate self-corrects through forgetting.

## Practical interim fix (shipped 2026-05-17)

Substrate's chem clip widened to interior margin `[0.05, 1.45]` (was `[0,
1.5]`). Substrate stays «alive» в every axis — none pinned к absolute zero.
Prevents degenerate states like damping=0 → balance formula divide-by-tiny
→ millions. Paradigm-aligned: «substrate is alive» becomes structural, not
emergent.

Balance formula denominator floor 0.01 (was 1e-6). Max balance ≈ 80 in
extreme cases (was millions). Display readable.

## Open для discussion

Which approach (A-E) aligns с paradigm? Or combination? Igor's «heart»
metaphor suggests единая центральная reference, не distributed signals.
Could be:
- TimeWaves' circadian phase as «heart» — beats substrate's day
- Coherence_R history as «steady pulse» — substrate's vitality signal
- Or new construct: «soul anchor» — substrate's preferred chem position,
  drift slowly toward it

Until paradigm decision: substrate is technically alive but mostly drifts.
Real Polar data (when wired) provides diversity that prevents kernel
saturation — closest к «healthy without explicit driver».
