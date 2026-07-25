"""amygdala_probe — is conditioning ALREADY there? «этот вид → больно» in one pairing.

The amygdala's headline property is CONDITIONING: a sight that once coincided with pain comes to
evoke fear on its own, without the pain repeating. By the code the substrate should already do this:
a frame SEEN while charged is stamped as a hippocampal episode (visual signature ⊕ how I felt), and a
later frame RESONATES with it and re-fires its affect (`_evoked_affect`, runtime_sensors feed_image
§Lived-vs-seen). This probe measures it live.

  A. cold — before any pairing, sight B is not charged → _evoked_affect flat;
  B. pairing — drive felt NEGATIVE (a pain state) and SEE B in it → B's episode is stamped charged;
  C. conditioned — B alone, felt recovered to neutral, now re-evokes NEGATIVE affect → fear w/o pain;
  D. specific — the OTHER sight A stays flat (fear is bound to B, not «any sight»).

Vision goes through feed_image (the tract that runs _evoked_affect + stamps the episode); the loop is
ticked so felt/aux actually move. `_evoked_affect` is intercepted to read (valence, intensity) direct.

Run:  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/amygdala_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402

RESULTS: list = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def pattern(seed: int, h: int = 96, w: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.random((h // 8, w // 8, 3)).astype(np.float32)
    img = np.repeat(np.repeat(base, 8, 0), 8, 1)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def main():
    print("=== amygdala: is «этот вид → больно» already there (one pairing)? ===\n")
    rt = Runtime(auto_load=False)
    rng = np.random.default_rng(0)

    orig = rt._evoked_affect
    box = {"last": (0.0, 0.0)}

    def cap(phases):
        v, i = orig(phases)
        box["last"] = (float(v), float(i))
        return v, i
    rt._evoked_affect = cap

    A, B = pattern(1), pattern(2)

    def see(frame):
        box["last"] = (0.0, 0.0)
        rt.feed_image(frame)
        return box["last"]

    def tick():
        rt.loop.tick(dt=0.2, rng=rng)

    def felt_valence():
        return float(rt.substrate.felt[0])

    mem0 = len(getattr(rt.substrate, "phase_memory", []) or [])

    # A. COLD — B not charged
    see(A); tick(); see(B); tick()
    v_b0, i_b0 = see(B); tick()
    print(f"   cold:        B evoked=({v_b0:+.2f}, int {i_b0:.2f})  felt {felt_valence():+.2f}")

    # B. PAIRING — drive felt into a PAIN state, then SEE B in it
    for _ in range(40):
        rt._appraise_and_apply(1.0)                       # startle (as a crash does)
        rt.loop._pending_felt_valence = -0.9              # the pain — negative valence evidence
        tick()
    v_pain = felt_valence()
    see(B)                                                # B seen WHILE it hurts → charged episode
    tick()
    mem1 = len(getattr(rt.substrate, "phase_memory", []) or [])
    print(f"   pairing:     felt driven to {v_pain:+.2f}, saw B in it · phase_memory {mem0}→{mem1}")

    # recover felt to neutral so the test reads RE-EVOCATION, not the lingering mood
    for _ in range(60):
        rt.loop._pending_felt_valence = 0.15
        tick()
    print(f"   recovered:   felt {felt_valence():+.2f}")

    # C/D. TEST — each sight alone, no pain
    v_bt, i_bt = see(B); tick()
    v_at, i_at = see(A); tick()
    print(f"   conditioned: B evoked=({v_bt:+.2f}, int {i_bt:.2f})   A evoked=({v_at:+.2f}, int {i_at:.2f})\n")

    check("A. cold — B not charged before the pairing", i_b0 < 0.05, f"B int {i_b0:.2f}")
    check("B. one pairing stamps an episode", mem1 > mem0, f"{mem0}→{mem1}")
    check("C. conditioned — B alone (felt neutral) re-evokes NEGATIVE affect (fear w/o pain)",
          v_bt < -0.02 and i_bt > 0.05, f"B evoked ({v_bt:+.2f}, int {i_bt:.2f})")
    check("D. specific — A stays flatter/less-negative than B",
          i_at < i_bt or v_at > v_bt + 0.02, f"A ({v_at:+.2f}, {i_at:.2f}) vs B ({v_bt:+.2f}, {i_bt:.2f})")

    print("\n" + "=" * 64)
    print(f"AMYGDALA CONDITIONING: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
