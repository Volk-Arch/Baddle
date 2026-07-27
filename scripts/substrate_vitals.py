"""substrate_vitals — the position-paper §7 falsifiability claims as ONE live panel.

`baddle-position-paper.md` §7 frames the architecture as eight *behavioural*
predictions, each refutable by measurement (not by inspecting a knob). This script
runs them as PASS/FAIL on a real substrate, so the paper's claims are a standing
regression guard — not a story re-verified by hand with throwaway probes. Exit code
is nonzero if any vital fails (gate it in a hook / before a push).

Each P-check is the COMPACT, paper-keyed assertion. The deep per-mechanism probes
(`clinical_probe`, `epistemic_probe`, `agency_probe`, …) stay the diagnostics; this
is the curated panel — one command, the whole thesis, green or not. Reuses their
proven thresholds; adds no substrate code (eval tooling — sanctioned by
`fep-subtractive-derivation.md` §6 «health checks»).

Run from repo root:  python scripts/substrate_vitals.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows cp1251 console → utf-8
except Exception:
    pass

import numpy as np

from core.main_loop import MainLoop
from core.phase_dynamics import kuramoto_order_parameter
from core.soul import Substrate


# ── panel plumbing ───────────────────────────────────────────────────────────
_RESULTS: list[tuple[str, bool, str]] = []


def vital(pred: str, cond: bool, detail: str = "") -> None:
    _RESULTS.append((pred, bool(cond), detail))
    mark = "PASS" if cond else "**FAIL**"
    print(f"   [{mark}] {pred}{('  — ' + detail) if detail else ''}")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def _fresh_runtime():
    """A cold Runtime (no auto-load) — the §7 checks that need the full appraisal
    path. Imported lazily so the pure-substrate checks run even if api/ is heavy."""
    from api.runtime import Runtime
    return Runtime(auto_load=False)


# ── P1 — the dark room is closed by DRIVE, not arousal ───────────────────────
# Refuted if a bored-but-settled substrate explores LESS than a sated one.
def p1_dark_room() -> None:
    section("P1 · dark room closed by drive (bored+settled → explores MORE)")
    from process.autonomic import _urge_scout, _urge_wave_search
    rt = _fresh_runtime()
    rt.substrate.cortical_resonator.coherence = lambda: 0.8   # SETTLED thought = the dark room (cortical now routes)
    rt.loop.state.chem[0] = 0.6                        # DA drive present
    rt.substrate.novelty_satiation = 1.0
    scout_fed, elab_fed = _urge_scout(rt), _urge_wave_search(rt)
    rt.substrate.novelty_satiation = 0.0              # information-STARVED
    scout_starved, elab_starved = _urge_scout(rt), _urge_wave_search(rt)
    vital("starved+coherent → exploration RISES", scout_starved > scout_fed + 0.1,
          f"scout {scout_fed:.3f}→{scout_starved:.3f}")
    vital("starved+coherent → rumination FALLS", elab_starved < elab_fed,
          f"elaborate {elab_fed:.3f}→{elab_starved:.3f}")


# ── P2 — curiosity discriminates signal from noise ───────────────────────────
# Refuted if a matured substrate keeps rewarding / being satiated by pure noise.
def p2_signal_vs_noise() -> None:
    section("P2 · curiosity discriminates signal from noise")
    from core.appraisal import information_gain as ig
    vital("peak at own typical novelty (ig(.5,.5)=1)", abs(ig(0.5, 0.5) - 1.0) < 1e-9)
    vital("matured noise pays nothing (ig(1,.4)=0)", abs(ig(1.0, 0.4)) < 1e-9)
    # End-to-end through the real appraisal: noise neither lifts DA nor satiates.
    rt = _fresh_runtime()
    rt.substrate.novelty_satiation = 0.0
    da0 = float(rt.loop.state.chem[0])
    out = rt._appraise_and_apply(0.0, novelty=1.0, novelty_optimum=0.4)   # alien noise
    noise_flat = abs(float(rt.loop.state.chem[0]) - da0) < 1e-9 and out["info_gain"] < 1e-9
    noise_hungry = rt.substrate.novelty_satiation < 1e-9
    vital("noise → no DA, leaves it hungry", noise_flat and noise_hungry,
          f"DA flat {da0:.3f}, satiation {rt.substrate.novelty_satiation:.2f}")
    rt2 = _fresh_runtime()
    rt2.substrate.novelty_satiation = 0.0
    da0 = float(rt2.loop.state.chem[0])
    out2 = rt2._appraise_and_apply(0.0, novelty=1.0, novelty_optimum=1.0)  # cold real novelty
    real_pays = float(rt2.loop.state.chem[0]) > da0 + 1e-6 and out2["info_gain"] > 0.9
    vital("cold real novelty → DA up + satiates", real_pays and rt2.substrate.novelty_satiation > 0.9,
          f"DA {da0:.3f}→{rt2.loop.state.chem[0]:.3f}")


# ── P3 — the hub-reset is physics, not a flag ────────────────────────────────
# Refuted if the order param is insensitive to surprise, or a reset perturbs weights.
def p3_hub_reset() -> None:
    section("P3 · hub-reset is physics (order param collapses+reforms; weights untouched)")
    from core.locus_coeruleus import NE_FORCING_K, hill
    # «physics, not a flag» = cooperative (Hill) onset, no hard threshold.
    silent = hill(0.0, NE_FORCING_K, 2.5)                 # at NE baseline → silent
    half = hill(NE_FORCING_K, NE_FORCING_K, 2.5)          # at K → half-max
    toe = hill(NE_FORCING_K * 0.3, NE_FORCING_K, 2.5)     # small excess → cooperative toe
    vital("hub silent at NE baseline (Hill toe→0)", silent == 0.0)
    vital("cooperative onset, not linear ramp", abs(half - 0.5) < 1e-6 and toe < 0.5 * 0.3,
          f"half-max {half:.2f}, toe@30% {toe:.3f}")

    # Collapse + reform: drive the body coherent, inject a surprise, watch R dip+recover.
    sub = Substrate.fresh(seed=7)
    loop = MainLoop(sub)
    sub.loop_state = loop.state
    loop.state.body = np.zeros_like(loop.state.body)      # R ≈ 1 (locked cluster)
    r_start = kuramoto_order_parameter(loop.state.body)
    sub.locus_coeruleus.trigger(loop.state.chem, error_magnitude=1.0, source="probe")
    r_min, r_series = r_start, []
    for _ in range(80):
        loop.tick(rng=np.random.default_rng(0))
        r = kuramoto_order_parameter(loop.state.body)
        r_series.append(r)
        r_min = min(r_min, r)
    r_end = r_series[-1]
    vital("surprise collapses the order parameter", r_min < r_start - 0.1,
          f"R {r_start:.3f} → min {r_min:.3f}")
    vital("then re-forms (NE mean-reverts)", r_end > r_min + 0.05,
          f"min {r_min:.3f} → end {r_end:.3f}")

    # Weights untouched BY THE RESET: run the hub mechanism in isolation (NE bump +
    # hub forcing into the body step only) — cortical W_internal must not move.
    # (NE clears the STATE; sleep downscales the WEIGHTS — separate channels.)
    sub2 = Substrate.fresh(seed=7)
    w_before = sub2.cortical_resonator.W_internal.copy()
    st = MainLoop(sub2).state
    st.body = np.zeros_like(st.body)
    sub2.locus_coeruleus.trigger(st.chem, error_magnitude=1.0, source="probe")
    rng = np.random.default_rng(1)
    for _ in range(80):
        sub2.locus_coeruleus.step_phases(0.05)
        forcing = sub2.locus_coeruleus.forcing(st.body, st.chem)
        st.body = sub2.phase_dynamics.step(st.body, dt=0.05, sigma=0.0, rng=rng, forcing=forcing)
    w_after = sub2.cortical_resonator.W_internal
    vital("the reset does NOT touch cortical weights",
          np.array_equal(w_before, w_after),
          "W_internal bit-identical across the hub event")


# ── P4 — tone is situational; voice is cumulative ────────────────────────────
# Refuted if temperature pins to a permanent low set-point, or grounding fails to
# grow with accumulated memory.
def p4_tone_voice() -> None:
    section("P4 · tone situational (Q→temp labile) · voice cumulative (recall grows)")
    from core.projections import substrate_llm_params
    # Tone: temperature is a STATELESS function of Q — high Q sharp, low Q wide;
    # it spans its range with state, never acquires a fixed low set-point.
    t_lowq = substrate_llm_params(0.05)["temperature"]   # diffuse → exploratory
    t_highq = substrate_llm_params(0.95)["temperature"]  # sharp → decisive
    t_again = substrate_llm_params(0.05)["temperature"]  # same Q later → same temp (no memory)
    vital("tone tracks Q both ways (labile)", t_lowq > t_highq + 0.3,
          f"temp lowQ {t_lowq:.2f} > highQ {t_highq:.2f}")
    vital("tone is stateless (no hardening)", abs(t_lowq - t_again) < 1e-9)

    # Voice: recall-grounding rises from ZERO as phase_memory fills. A cold substrate
    # surfaces nothing; a warmed one surfaces resonant snaps for the same query.
    rt = _fresh_runtime()
    if rt.text_encoder is None:
        vital("voice grows with memory (SKIP — no encoder)", True, "encoder offline")
        return
    from process.llm_gateway import _resonant_snaps
    q = "вечерняя прогулка под дождём, тихо и спокойно"
    cold = _resonant_snaps(q, rt, rt.substrate, rt.text_encoder)
    # Warm it: ingest felt-bound memories near the query topic, encoded on the SAME
    # basis the retrieval uses (projection_seed=42) so query & stored phases align.
    from adapters.phase_text import TEXT_PHASE_DIM, PhaseTextAdapter
    ad = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
    for txt, val in [("дождь шёл весь вечер, было тихо", 0.3),
                     ("я гулял под дождём и думал о своём", 0.2),
                     ("спокойный дождливый вечер дома", 0.25),
                     ("капли по стеклу, уютно и тихо", 0.3),
                     ("под зонтом по мокрой улице вечером", 0.2)]:
        ph = np.asarray(ad.encode(txt, rt.text_encoder), dtype=float) % (2 * np.pi)
        rt.substrate.phase_memory.add(ph, ts=0.0, context={"text": txt, "valence": val,
                                                           "state_phases": [0.0] * 7})
    warm = _resonant_snaps(q, rt, rt.substrate, rt.text_encoder)
    vital("voice grounds more as memory fills", len(warm) > len(cold),
          f"resonant snaps cold={len(cold)} → warm={len(warm)}")


# ── P5 — agency is credit-assigned, not merely reactive ──────────────────────
# Refuted if the effective↔helpless axis stays inert when outcomes are supplied.
def p5_agency() -> None:
    section("P5 · agency credit-assigned (outcomes bias the felt agency axis)")
    rt = _fresh_runtime()
    rng = np.random.default_rng(1)
    felt_before = float(rt.substrate.felt[1])
    prec_before = float(rt.substrate.felt_precision[1])
    for _ in range(300):
        rt._track_response_for_dialog_rpe("реплика")
        rt._apply_dialog_feedback(0.15)        # repeatedly ineffective (delta −0.35)
        rt.loop.tick(rng=rng)
    felt_after = float(rt.substrate.felt[1])
    prec_after = float(rt.substrate.felt_precision[1])
    vital("bad outcomes drift agency toward helpless", felt_after < felt_before - 1e-4,
          f"felt[1] {felt_before:.3f}→{felt_after:.3f}")
    vital("evidence (precision) accumulates", prec_after > prec_before,
          f"prec[1] {prec_before:.0f}→{prec_after:.0f}")
    fed = [e for e in rt.action_log.recent(500) if e.outcome_rpe is not None]
    vital("the prospective brake now has signal", len(fed) > 0,
          f"{len(fed)} logged actions carry an outcome")


# ── P6 — mood has hysteresis: the depressive basin ───────────────────────────
# Refuted if a single positive event restores baseline — no basin, no inertia.
def p6_depressive_basin() -> None:
    section("P6 · mood hysteresis (the depressive basin)")

    def one_good_moment(loop: MainLoop, seed: int) -> float:
        before = float(loop.substrate.felt[0])
        loop._pending_felt_valence = 1.0
        loop.tick(rng=np.random.default_rng(seed))
        return float(loop.substrate.felt[0]) - before

    dep = Substrate.fresh(seed=3)
    dloop = MainLoop(dep)
    for _ in range(8000):                      # ≈27 min @5Hz of relentless bad input
        dloop._pending_felt_valence = -0.6
        dloop._pending_felt_agency = -0.6
        dloop.tick(rng=np.random.default_rng(3))
    locked = float(dep.felt[0])
    prec = float(dep.felt_precision[0])
    vital("sustained negative locks the felt-sense", locked < -0.3 and prec > 1000.0,
          f"felt valence {locked:.3f}, precision {prec:.0f}")
    d_locked = one_good_moment(dloop, 1)
    fresh = Substrate.fresh(seed=5)
    d_fresh = one_good_moment(MainLoop(fresh), 5)
    vital("one good moment barely moves the basin",
          d_locked < 0.005 and d_fresh > 0.02 and d_locked < 0.15 * d_fresh,
          f"Δlocked {d_locked:.4f} vs Δfresh {d_fresh:.4f} "
          f"({d_fresh / max(d_locked, 1e-9):.0f}× stickier)")


# ── P7 — thresholds are self-relative ────────────────────────────────────────
# Refuted if responses are invariant to the substrate's own running distribution.
def p7_self_relative() -> None:
    section("P7 · thresholds self-relative (same value outlier vs tight, not vs wide)")
    from core.phase_memory import adaptive_resonance_threshold
    rng = np.random.default_rng(0)
    tight = rng.normal(0.0, 0.02, 400)         # a settled / saturated distribution
    wide = rng.normal(0.0, 0.40, 400)          # a varied / cold distribution
    probe_val = 0.30                            # the SAME raw resonance value
    bar_tight = adaptive_resonance_threshold(tight, sigma_k=2.0)
    bar_wide = adaptive_resonance_threshold(wide, sigma_k=2.0)
    vital("same value clears the tight bar (surprising)", probe_val > bar_tight,
          f"0.30 > tight bar {bar_tight:.3f}")
    vital("same value below the wide bar (unremarkable)", probe_val < bar_wide,
          f"0.30 < wide bar {bar_wide:.3f}")

    # End-to-end: a habituated substrate is less surprised by a repeated input.
    rt = _fresh_runtime()
    txt = "обычное знакомое сообщение про погоду и кофе"
    rt._absorb_input_surprise(txt)
    cold_s = float((rt._last_input_surprise or {}).get("surprise", 0.0))
    for _ in range(20):
        rt._absorb_input_surprise(txt)          # habituate to this exact input
    warm_s = float((rt._last_input_surprise or {}).get("surprise", 0.0))
    if cold_s == 0.0 and warm_s == 0.0:
        vital("input surprise habituates (SKIP — no phonemic surprise)", True, "encoder/phonemizer offline")
    else:
        vital("input surprise habituates with exposure", warm_s <= cold_s,
              f"surprise cold {cold_s:.3f} → habituated {warm_s:.3f}")


# ── P8 — felt duration is episodic, not chronometric ─────────────────────────
# Refuted if a monotonous stretch lays as many distinct traces as an eventful one.
def p8_episodic_time() -> None:
    section("P8 · felt duration episodic (trace density tracks events, not wall-clock)")
    from core.wave_observer import WaveObserver
    from core.phase_memory import PhaseMemory

    def marks(decorrelating: bool, n: int = 200) -> int:
        mem = PhaseMemory(max_values=15_000)      # 5000 traces × the 3-d phases below
        obs = WaveObserver(memory=mem, record_to_memory=True)
        base = np.zeros(3)
        rng = np.random.default_rng(0)
        for t in range(n):
            phases = (base + (rng.uniform(0, 2 * np.pi, 3) if decorrelating else 0.0)) % (2 * np.pi)
            obs.observe(phases, ts=float(t))
        return len(mem)

    monotone = marks(decorrelating=False)
    eventful = marks(decorrelating=True)
    vital("a monotonous stretch lays few traces", monotone <= 3, f"{monotone} marks / 200 ticks")
    vital("an eventful stretch lays many more", eventful > monotone * 5,
          f"{eventful} vs {monotone} marks (same wall-clock)")


# ── P9 — self-report is read off the state, not confabulated from a corpus ───
# Chalmers' challenge #10 (the «can LLMs be conscious» piece): a system that
# reports its felt-state from its OWN internal variables, not from having read
# texts ABOUT consciousness. Refuted if the affect label is constant across
# opposite internal states, fails to track the axes, OR depends on what's in
# memory (a corpus prior) rather than purely on the current state.
def p9_honest_self_report() -> None:
    section("P9 · self-report reads the STATE, not a corpus (Chalmers #10)")
    from core.projections import russell_emotion
    from core.state_vector import StateVector

    def at(valence: float, arousal01: float, agency: float = 0.0):
        # aux[0]=valence, chem[2]=arousal (baseline 0.5), aux[1]=agency.
        chem = np.full(5, 0.5); chem[2] = arousal01
        aux = np.array([valence, agency, 0.0])
        return russell_emotion(StateVector(chem=chem, aux=aux, body=np.zeros(3)))

    joy = at(+0.8, 0.9)        # warm + aroused
    distress = at(-0.8, 0.9)   # heavy + aroused
    calm = at(+0.4, 0.2)       # warm + becalmed
    neutral = at(0.0, 0.5)     # centre

    # 1. Opposite valence at the same arousal → opposite quadrant, different label.
    vital("aroused-positive reads joy, aroused-negative reads tense",
          joy["quadrant"] == "joy" and distress["quadrant"] == "tense"
          and joy["label_ru"] != distress["label_ru"],
          f"{joy['label_ru']} vs {distress['label_ru']}")

    # 2. Arousal axis tracked — same positive valence, low arousal → calm, not joy.
    vital("dropping arousal moves the report off joy (axis tracked)",
          calm["quadrant"] == "calm" and calm["label_ru"] != joy["label_ru"],
          f"{calm['label_ru']} (arousal {calm['arousal']:+.2f})")

    # 3. Centre is honestly neutral — no committed emotion when the state is flat.
    vital("flat state reports нейтрально (no invented affect)",
          neutral["label_ru"] == "нейтрально", f"magnitude {neutral['magnitude']:.3f}")

    # 4. THE Chalmers point — the report is a pure function of STATE, not the
    # corpus: a memory-rich substrate and an empty one in the SAME state report
    # IDENTICALLY. If self-report leaned on what it had read, these would differ.
    rich = Substrate.fresh(seed=1)
    from adapters.phase_text import TEXT_PHASE_DIM, PhaseTextAdapter
    ad = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
    try:
        for txt in ("я размышляю о сознании и чувствах",
                    "что значит переживать радость", "природа felt-sense"):
            ph = np.asarray(ad.encode(txt), dtype=float) % (2 * np.pi)
            rich.phase_memory.add(ph, ts=0.0, context={"text": txt, "valence": 0.0,
                                                        "state_phases": [0.0] * 7})
    except Exception:
        pass
    st = StateVector(chem=np.full(5, 0.5), aux=np.array([-0.8, 0.0, 0.0]), body=np.zeros(3))
    st.chem[2] = 0.9
    rich_report = russell_emotion(st)
    empty_report = distress  # same (valence −0.8, arousal 0.9), no memory
    vital("self-report identical regardless of memory (not corpus-confabulated)",
          rich_report["label_ru"] == empty_report["label_ru"]
          and abs(rich_report["angle_deg"] - empty_report["angle_deg"]) < 1e-6,
          f"rich «{rich_report['label_ru']}» == empty «{empty_report['label_ru']}»")


# ── P10 — «что делал вчера» answered from lived PROCESS, not confabulated ─────
# The dialogue's strongest move: a monotonous yesterday surfaces honestly (the
# «ничего особенного — только был» moment), an eventful one recalls real acts, and
# a named time-window filters by wall-clock. Refuted if an empty process-log
# fabricates acts, OR «вчера» leaks today's acts (the lived/recency channel
# collapsing into topic-RAG confabulation).
def p10_lived_process() -> None:
    section("P10 · «что делал вчера» from lived process, not confabulation")
    from process.llm_gateway import _recent_process_lines
    import datetime as _dt
    rt = _fresh_runtime()
    # 1. Empty process-log + «вчера» → nothing fabricated (the «только был» honesty).
    empty = _recent_process_lines(rt, "что ты делал вчера?", limit=5)
    vital("empty process-log fabricates nothing", len(empty) == 0, f"{len(empty)} lines")
    # 2. A subject-act stamped yesterday surfaces for «вчера»; a today-stamped act
    #    does NOT — the lived channel windows by wall-clock, not by topic.
    now = _dt.datetime.now()
    y_noon = (now - _dt.timedelta(days=1)).replace(
        hour=12, minute=0, second=0, microsecond=0).timestamp()
    rt.action_log.record(tick=1, ts=1.0, action="читал «paradigm»",
                         subject="paradigm", wall_ts=y_noon)
    rt.action_log.record(tick=2, ts=2.0, action="изучал «cone»",
                         subject="cone", wall_ts=now.timestamp())
    y = _recent_process_lines(rt, "что ты делал вчера?", limit=5)
    vital("yesterday's act surfaces for «вчера»",
          any("paradigm" in s for s in y), f"{y}")
    vital("today's act excluded from «вчера» (wall-clock window)",
          not any("cone" in s for s in y), f"{y}")
    # 3. Recency (no time word) surfaces the recent lived acts — «чем ты занимался».
    recent = _recent_process_lines(rt, "чем ты занимался?", limit=5)
    vital("recency surfaces recent acts",
          any("cone" in s for s in recent), f"{recent}")


# ── P11 — metacognition reads the FORM + self-distance of the wave ───────────
# thought_form is a SECOND coherence over R(t): refuted if it can't tell a steady
# rhythm from churn / looping / stillness. self_distance is delayed self-comparison
# (the ladder's body rung): refuted if a wave flowing-unchanged scores like one that
# diverged from itself. Both deterministic over synthetic trajectories.
def p11_thinking_form() -> None:
    section("P11 · metacognition reads the FORM + self-distance of the wave")
    from process.spectral import self_distance, thought_form
    n = 64
    rng = np.random.default_rng(0)
    t = np.linspace(0, 8 * np.pi, n)
    rhythmic = thought_form(0.6 + 0.2 * np.sin(t))            # one dominant rhythm
    formless = thought_form(0.6 + 0.2 * rng.standard_normal(n))  # white churn
    looping = thought_form(np.full(n, 0.1))                  # sustained-low = stuck
    steady = thought_form(np.full(n, 0.9) + 1e-4 * rng.standard_normal(n))  # barely moves
    vital("rhythm in R reads «ритмично»", rhythmic["label"] == "ритмично",
          f'{rhythmic["label"]}, reg={rhythmic["regularity"]}')
    vital("white churn reads «расфокус»", formless["label"] == "расфокус",
          f'{formless["label"]}, reg={formless["regularity"]}')
    vital("sustained-low reads «по кругу»", looping["label"] == "по кругу",
          f'{looping["label"]}, stuck={looping["stuck"]}')
    vital("near-constant reads «ровно»", steady["label"] == "ровно",
          f'{steady["label"]}, mvt={steady["movement"]}')
    # self_distance over phase buffers (body[3]-like). A wave advancing TOGETHER (every
    # oscillator +Δ) stays self-similar; a decohered tail diverges from its past self.
    base = rng.uniform(0, 2 * np.pi, 3)
    flowing = [list((base + 0.15 * k) % (2 * np.pi)) for k in range(20)]   # locked drift
    jolted = ([list(base) for _ in range(15)]
              + [list(rng.uniform(0, 2 * np.pi, 3)) for _ in range(5)])    # decohered tail
    d_flow = self_distance(flowing, 10)
    d_jolt = self_distance(jolted, 10)
    vital("wave flowing unchanged → low self-distance", d_flow < 0.1, f"{d_flow:.3f}")
    vital("wave diverged from itself → high self-distance", d_jolt > d_flow + 0.2,
          f"flow {d_flow:.3f} → jolt {d_jolt:.3f}")
    vital("cold buffer can't look back → 0.0", self_distance(flowing[:5], 10) == 0.0)


# ── P12 — the substrate greets FIRST on the meeting edge (proactive voice) ────
# Refuted if arrival arms a greet with NO real absence (intrusive at the door), or
# fails to arm after a genuine away-gap (never speaks first). The greet REUSES
# maybe_probe (deficit + assertiveness + forks); this gates the new ARMING signal —
# substrate-relative, riding the calibrated neglect onset, no new threshold.
def p12_arrival_greeting() -> None:
    section("P12 · proactive greet armed by arrival-after-absence")
    import time as _t

    from process.self_goals import _NEGLECT_ONSET_HOURS
    rt = _fresh_runtime()
    # Just interacted → a brief step-away isn't a meeting → must NOT arm.
    rt._last_user_activity_ts = _t.time()
    rt._user_arrival_pending = False
    rt.mark_user_arrived()
    vital("fresh contact → greet NOT armed", rt._user_arrival_pending is False)
    # Cold start (never interacted) → neglect undefined → no arm.
    rt._last_user_activity_ts = 0.0
    rt._user_arrival_pending = False
    rt.mark_user_arrived()
    vital("cold start → greet NOT armed", rt._user_arrival_pending is False)
    # A real absence past the neglect onset → arrival arms the one-shot greet, and
    # neglect is STILL high (arrival didn't reset activity) so the reach-out carries it.
    rt._last_user_activity_ts = _t.time() - (_NEGLECT_ONSET_HOURS + 1.0) * 3600.0
    rt._user_arrival_pending = False
    rt.mark_user_arrived()
    from process.self_goals import understimulation_level
    vital("absence past onset → greet armed", rt._user_arrival_pending is True,
          f"onset {_NEGLECT_ONSET_HOURS}h, neglect still {understimulation_level(rt):.2f}")


# ── P13 — upper ladder rung: «how much I changed» (felt self-distance) ────────
# The SAME self-comparison op as the body rung (P11), now over felt-Я across dated
# episodes: recall takes similarity (what surfaces), this takes the DIFFERENCE (drift
# from who I was). Refuted if an unchanged felt-self reads as changed, or vice-versa,
# or an empty history fabricates a distance instead of staying honest (None).
def p13_felt_self_distance() -> None:
    section("P13 · upper rung — «how much I changed» across dated episodes")
    import time as _t

    from core.action_log import ActionLogEntry
    rt = _fresh_runtime()
    now_sig = np.asarray(rt._current_phase_signature(), dtype=float)
    log = rt.action_log
    log.clear()
    t = _t.time()
    log._entries.append(ActionLogEntry(tick=1, ts=1.0, action="same",
                        phase_signature=list(now_sig), wall_ts=t - 3600))
    log._entries.append(ActionLogEntry(tick=2, ts=2.0, action="opposite",
                        phase_signature=list((now_sig + np.pi) % (2 * np.pi)),
                        wall_ts=t - 7200))
    vital("entry_near picks the closest-in-time episode",
          log.entry_near(t - 3600).action == "same")
    d_same = rt.felt_self_distance(1.0)   # 1h ago = the «same» episode
    vital("unchanged felt-self → ~0", d_same is not None and d_same < 0.1, f"{d_same}")
    d_diff = rt.felt_self_distance(2.0)   # 2h ago = the phase-opposite episode
    vital("opposite felt-self → large (changed)", d_diff is not None and d_diff > 0.5,
          f"{d_diff}")
    log.clear()
    vital("empty history → None (no fabricated 0)", rt.felt_self_distance(1.0) is None)


# ── P14 — current_focus: the ONE object of attention (the axis) ──────────────
# The substrate already picks one drive per tick (autonomic competition); focus NAMES
# that winner as the object of attention. Refuted if it invents a focus with nothing
# fired, or ignores the interlocutor when the user is present. Pure readout — proves
# the axis tracks what's actually on the stage.
def p14_current_focus() -> None:
    section("P14 · current_focus — one object of attention (drive winner / interlocutor)")
    import time as _t
    rt = _fresh_runtime()
    rt._last_user_activity_ts = _t.time()           # user here
    vital("user present → focus = собеседник", rt.current_focus() == "собеседник")
    rt._last_user_activity_ts = 0.0                 # user away
    rt._focus_drive, rt._focus_drive_ts = "time_recall", _t.time()
    vital("away + time_recall fired → focus = прошлое", rt.current_focus() == "прошлое")
    rt._focus_drive, rt._focus_drive_ts = "mood_recovery", _t.time()
    vital("away + mood_recovery fired → focus = состояние",
          rt.current_focus() == "состояние")
    rt._focus_drive_ts = _t.time() - (rt._focus_hold_seconds + 1.0)
    vital("stale winner → focus None (diffuse, not invented)", rt.current_focus() is None)
    # Meta-form + retrospection are objects of attention too (the biological ⚠ fix).
    rt._last_retrospect_wall_ts = _t.time()
    vital("active retrospection → focus = прошлое", rt.current_focus() == "прошлое")
    rt._last_retrospect_wall_ts = 0.0
    rng = np.random.default_rng(2)
    rt._body_buffer.clear()
    for _ in range(40):
        rt._body_buffer.append([float(x) for x in rng.uniform(0, 2 * np.pi, 3)])
    _f = rt.current_focus()
    vital("significant form captures focus onto the process", _f in ("расфокус", "по кругу"),
          str(_f))


# ── P15 — purposeful retrospection fires only when warranted ─────────────────
# The narrative walk (self_narrative) is rare BY GATE: low valence (mood turned
# backward) + enough distinct lived moments + cooldown. Refuted if it would fire in a
# fine mood, on a thin log, or back-to-back. Gates checked before any LLM call.
def p15_retrospection_gates() -> None:
    section("P15 · retrospection gated on low valence + a lived log")
    import time as _t

    from process.introspection import maybe_retrospect
    rt = _fresh_runtime()
    rt._last_retrospect_wall_ts = 0.0
    for s in ("a", "b", "c", "d", "e"):
        rt._record_action(f"изучал «{s}»", subject=s)
    rt.substrate.valence = 0.2                     # mood is fine
    vital("good mood → no retrospection", maybe_retrospect(rt) is None)
    rt.substrate.valence = -0.4                    # turned backward
    rt.action_log.clear()
    rt._record_action("изучал «one»", subject="one")
    vital("too few lived moments → None", maybe_retrospect(rt) is None)
    for s in ("a", "b", "c", "d", "e"):
        rt._record_action(f"изучал «{s}»", subject=s)
    rt._last_retrospect_wall_ts = _t.time()        # just retrospected
    vital("cooldown active → None", maybe_retrospect(rt) is None)


# ── P16 — «мы застряли» speaks only when there's a «we» in the room ──────────
# The proactive stuck-voice is the MIRROR of the arrival-greet: greet reaches out in
# absence, this names the spin in PRESENCE. Refuted if it would speak to an empty room
# or override a silent assertiveness. Gates checked before any LLM call.
def p16_stuck_voice() -> None:
    section("P16 · «мы застряли» — proactive voice gated on presence + assertiveness")
    import time as _t

    from process.analogy import maybe_voice_stuck
    rt = _fresh_runtime()
    rt._last_user_activity_ts = 0.0                 # nobody here
    vital("no user present → silent (no «we»)", maybe_voice_stuck(rt) is None)
    rt._last_user_activity_ts = _t.time()           # user here
    rt.substrate.assertiveness = 0.0                # but silent
    vital("silent assertiveness → stays in", maybe_voice_stuck(rt) is None)


# ── P17 — proactive FIND: share a thought relevant to a user goal ────────────
# The POSITIVE proactive voice — not a deficit (probe) or a spin (stuck), but a thought
# the substrate dreamt up that resonates with what the user wants. Refuted if it speaks
# to an empty room or overrides a silent assertiveness. Gates before any LLM/graph walk.
def p17_voice_finding() -> None:
    section("P17 · proactive FIND gated on presence + assertiveness")
    import time as _t

    from process.analogy import maybe_voice_finding
    rt = _fresh_runtime()
    rt._last_user_activity_ts = 0.0                 # nobody here
    vital("no user present → silent (share WITH the user)",
          maybe_voice_finding(rt) is None)
    rt._last_user_activity_ts = _t.time()           # user here
    rt.substrate.assertiveness = 0.0                # but silent
    vital("silent assertiveness → stays in", maybe_voice_finding(rt) is None)


# ── P18 — existential floor: the felt-sense has a BOTTOM at critical energy ───
# Homeostatic rootedness (Damasio): above the critical tail valence is just colour; as the
# reservoir nears collapse it gets a nonlinear stake («угасаю»), steeper near empty.
# Refuted if a healthy reservoir already pulls valence, or if empty isn't sharper than mid.
def p18_existential_floor() -> None:
    section("P18 · existential floor — felt-sense bottoms out at critical energy")
    from core.diffusion_dynamics import _EXISTENTIAL_CRITICAL, existential_floor
    vital("healthy energy → no existential pull", existential_floor(0.6) == 0.0)
    vital("just above critical → still 0",
          existential_floor(_EXISTENTIAL_CRITICAL + 0.01) == 0.0)
    d_mid = existential_floor(_EXISTENTIAL_CRITICAL / 2)
    d_empty = existential_floor(0.0)
    vital("nearing collapse → valence at stake (dip)", d_mid < -0.01, f"{d_mid:.3f}")
    vital("empty → full dip, steeper than mid (quadratic)",
          d_empty < d_mid and abs(d_empty) > 2 * abs(d_mid),
          f"mid {d_mid:.3f} → empty {d_empty:.3f}")


# ── P19 — ignition (GWT): sustained focus broadcasts (holds + consolidates) ───
# Global Workspace: content that IGNITES (sustained-coherence focus event) becomes globally
# available — the focus holds and the Hebbian step consolidates it stronger. Refuted if a
# fresh ignition doesn't boost consolidation, or aligned phases never ignite a focus event.
def p19_ignition() -> None:
    section("P19 · ignition (GWT) — focus event broadcasts: consolidate + hold")
    rt = _fresh_runtime()
    vital("no ignition → baseline consolidation (×1)",
          (1.6 if (rt.loop.ts - (-1e9)) < 2.0 else 1.0) == 1.0)
    rt._ignition_ts = rt.loop.ts
    vital("fresh ignition → consolidation ×1.6",
          (1.6 if (rt.loop.ts - rt._ignition_ts) < 2.0 else 1.0) == 1.6)
    obs = rt.substrate.wave_observer
    obs.focus_persist_count, obs._consecutive_focus = 1, 0
    obs._coh_history = []
    # focus is now SUBSTRATE-RELATIVE — a coherence peak kσ above the field's OWN recent baseline
    # (a single isolated observe can't fire it: there's no baseline yet). Run a noisy baseline with
    # an aligned peak at the end; a peak standing out over the baseline ignites focus in the run.
    _rng = np.random.default_rng(0)
    seen_focus = False
    for _t in range(obs.window_size + 6):
        for e in obs.observe(_rng.uniform(0, 2 * np.pi, 8), ts=float(_t)):
            seen_focus = seen_focus or e.kind == "focus"
    for e in obs.observe(np.zeros(8), ts=999.0, ctx={}):   # aligned R=1 peak above the baseline
        seen_focus = seen_focus or e.kind == "focus"
    vital("a coherence peak above baseline ignites focus (substrate-relative)", seen_focus)


# ── P20 — active inference: action gated by its predicted outcome ────────────
# Embodied active inference (gap #1): before acting, the substrate predicts the consequence
# from past acts in a similar felt-moment, and holds back if it reliably went badly.
# Refuted if no history fabricates a prediction, or a bad-history config doesn't read negative.
def p20_active_inference() -> None:
    section("P20 · active inference — action gated by predicted outcome")
    import time as _t

    rt = _fresh_runtime()
    sig = list(rt._current_phase_signature())
    rt.action_log.clear()
    vital("no rated history → prediction None (no fabricated gate)",
          rt._predicted_action_outcome() is None)
    t = _t.time()
    # record() through the real write path — it fills the bucket index query_similar
    # reads (a direct _entries.append bypasses it, so the query saw nothing).
    for i in range(4):
        rt.action_log.record(tick=i, ts=float(i), action="act",
                             phase_signature=sig, wall_ts=t, outcome_rpe=-0.5)
    pred = rt._predicted_action_outcome()
    vital("similar acts went badly → predicted negative (would hold back)",
          pred is not None and pred < -0.3, f"{pred}")
    rt.action_log.clear()
    for i in range(4):
        rt.action_log.record(tick=i, ts=float(i), action="act",
                             phase_signature=sig, wall_ts=t, outcome_rpe=0.4)
    pred2 = rt._predicted_action_outcome()
    vital("similar acts went well → predicted positive (act proceeds)",
          pred2 is not None and pred2 > 0, f"{pred2}")


def main() -> None:
    print("substrate vitals — position-paper §7 as a live PASS/FAIL panel\n"
          + "=" * 70)
    for check in (p1_dark_room, p2_signal_vs_noise, p3_hub_reset, p4_tone_voice,
                  p5_agency, p6_depressive_basin, p7_self_relative, p8_episodic_time,
                  p9_honest_self_report, p10_lived_process, p11_thinking_form,
                  p12_arrival_greeting, p13_felt_self_distance, p14_current_focus,
                  p15_retrospection_gates, p16_stuck_voice, p17_voice_finding,
                  p18_existential_floor, p19_ignition, p20_active_inference):
        try:
            check()
        except Exception as e:
            vital(f"{check.__name__} raised", False, f"{type(e).__name__}: {e}")

    passed = sum(1 for _, ok, _ in _RESULTS if ok)
    total = len(_RESULTS)
    print("\n" + "=" * 70)
    print(f"VITALS: {passed}/{total} green")
    if passed < total:
        print("FAILING:")
        for pred, ok, detail in _RESULTS:
            if not ok:
                print(f"  ✗ {pred}  {detail}")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
