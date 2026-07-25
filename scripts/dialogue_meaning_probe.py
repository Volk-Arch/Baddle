"""Can the substrate be surprised by a change of SUBJECT? (Igor 2026-07-14)

`_absorb_input_surprise` has always claimed that «a topic jump rattles it». It could not. Its two
standing expectations lived on the PHONEMIC code — «как звучит» — built on the whole-clip cochlea,
which the hearing work proved blind to content. Measured on that channel:

    «привет как дела»  ~  «квантовая хромодинамика разрушила мой отпуск»  →  proximity 1.000

i.e. IDENTICAL. The substrate was predicting the SOUND of the next turn. No amount of threshold
tuning could have produced surprise at a change of subject, because a subject was never expected.

This probe holds the fix to four demands:

  A. BLINDNESS, shown — on the phonemic channel, far-apart meanings are indistinguishable; on the
     semantic one they are not. (The reason the change was necessary, stated as a measurement.)
  B. A TOPIC JUMP SURPRISES — after a thread is established, an off-topic turn produces more
     surprise than one that stays on it.
  C. HABITUATION — keep talking about the same thing and it stops rattling: the expectation learns.
  D. NO EXPLOSION — surprise stays in the substrate's ordinary range and the arousal it drives
     doesn't saturate the chemistry (this is a CALIBRATION change; a fix that floods NE would be a
     regression dressed as an improvement).

Run:  .venv/Scripts/python.exe -u scripts/dialogue_meaning_probe.py   (needs a live embedder)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.runtime import Runtime  # noqa: E402
from core.phase_memory import phase_proximity  # noqa: E402

RESULTS: list = []

THREAD = [
    "давай поговорим про двигатель внутреннего сгорания",
    "меня интересует как работает поршень и коленвал",
    "а какая степень сжатия у дизеля",
]
ON_TOPIC = "а что происходит с клапанами на такте выпуска"
OFF_TOPIC = "вчера кот уронил горшок с фиалкой и я расстроился"


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def _surprise_for(follow_up: str) -> tuple:
    """Run the same thread, then one follow-up; return (surprise, prox_context, NE moved)."""
    rt = Runtime()
    for t in THREAD:
        rt._absorb_input_surprise(t)
    ne_before = float(rt.loop.state.chem[2])
    rt._absorb_input_surprise(follow_up)
    s = rt._last_input_surprise
    ne_after = float(rt.loop.state.chem[2])
    return (float(s["surprise"]), float(s["prox_context"]), ne_after - ne_before)


def main() -> None:
    print("=== Is the substrate surprised by a change of SUBJECT? ===\n")

    print("=== A. why this was necessary — the phonemic channel cannot see meaning ===")
    rt = Runtime()
    pairs = [(THREAD[0], ON_TOPIC), (THREAD[0], OFF_TOPIC)]
    for a, b in pairs:
        ph_a = np.asarray(rt._cortical_text_adapter.encode(a), float) % (2 * np.pi)
        ph_b = np.asarray(rt._cortical_text_adapter.encode(b), float) % (2 * np.pi)
        se_a = rt._expectation_phases(a)
        se_b = rt._expectation_phases(b)
        print(f"   phonemic {phase_proximity(ph_a, ph_b):+.3f}   semantic "
              f"{phase_proximity(se_a, se_b):+.3f}   «{b[:34]}…»")
    phon_on = phase_proximity(
        np.asarray(rt._cortical_text_adapter.encode(THREAD[0]), float) % (2 * np.pi),
        np.asarray(rt._cortical_text_adapter.encode(ON_TOPIC), float) % (2 * np.pi))
    phon_off = phase_proximity(
        np.asarray(rt._cortical_text_adapter.encode(THREAD[0]), float) % (2 * np.pi),
        np.asarray(rt._cortical_text_adapter.encode(OFF_TOPIC), float) % (2 * np.pi))
    sem_on = phase_proximity(rt._expectation_phases(THREAD[0]), rt._expectation_phases(ON_TOPIC))
    sem_off = phase_proximity(rt._expectation_phases(THREAD[0]), rt._expectation_phases(OFF_TOPIC))
    # Worse than blind: on the phonemic channel the OFF-topic line reads as the CLOSER one (it happens
    # to share a sound profile), so an expectation built there doesn't merely miss a topic jump — it
    # gets the sign backwards, and would be calmest exactly when the subject changes.
    check("the PHONEMIC code does not track meaning (the off-topic line even reads CLOSER)",
          phon_on <= phon_off, f"on-topic {phon_on:+.3f} ≤ off-topic {phon_off:+.3f}")
    check("the SEMANTIC code puts the on-topic line nearer, as it must",
          sem_on > sem_off, f"on {sem_on:.3f} > off {sem_off:.3f}")

    print("\n=== B. a topic JUMP surprises more than staying on topic ===")
    s_on, ctx_on, ne_on = _surprise_for(ON_TOPIC)
    s_off, ctx_off, ne_off = _surprise_for(OFF_TOPIC)
    print(f"   staying on topic : surprise={s_on:.4f}  prox_context={ctx_on:+.3f}  ΔNE={ne_on:+.4f}")
    print(f"   changing subject : surprise={s_off:.4f}  prox_context={ctx_off:+.3f}  ΔNE={ne_off:+.4f}")
    check("an off-topic turn surprises MORE than an on-topic one", s_off > s_on,
          f"{s_off:.4f} > {s_on:.4f}")
    check("…and it lands further from the thread", ctx_off < ctx_on,
          f"prox_context {ctx_off:+.3f} < {ctx_on:+.3f}")

    print("\n=== C. habituation — the same subject stops rattling ===")
    rt2 = Runtime()
    firsts = []
    for t in THREAD:
        rt2._absorb_input_surprise(t)
        firsts.append(float(rt2._last_input_surprise["surprise"]))
    for _ in range(4):                       # keep talking about the same thing
        rt2._absorb_input_surprise(ON_TOPIC)
    settled = float(rt2._last_input_surprise["surprise"])
    print(f"   surprise over the thread: {[round(f, 4) for f in firsts]} → settled {settled:.4f}")
    check("staying on one subject habituates the expectation", settled <= max(firsts) + 1e-9,
          f"settled {settled:.4f} ≤ peak {max(firsts):.4f}")

    print("\n=== D. calibration — this must not flood the chemistry ===")
    check("surprise stays a fraction, not a saturation", 0.0 <= s_off < 0.5,
          f"off-topic surprise={s_off:.4f}")
    check("the arousal it drives is a nudge, not a shove", abs(ne_off) < 0.25,
          f"ΔNE={ne_off:+.4f}")

    print("\n" + "=" * 64)
    print(f"DIALOGUE MEANING: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
