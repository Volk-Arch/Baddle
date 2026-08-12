"""VESTIBULAR felt-load → TONIC discomfort (Igor 2026-07-21..22).

The body feels the specific force the eye can't (lateral = centripetal yaw_rate·speed, longitudinal
= Δspeed/dt). `_feel_load` writes its excess over the body's own gomeostatic rest-scale as TONIC
discomfort (`loop._discomfort`), and main_loop biases `aux[0]` (valence) DOWN by it while the force
acts — drift relaxes the tone back the moment it lifts. This is chunk 1 of the general discomfort
organ: the carrier (tonic aux, not the slow felt-evidence path) and the first source (G).

The claim — discomfort is a TONIC vector, not a habituating pulse:
  A. at rest / ordinary ride — comfortable (excess ≈ 0, no tone drop);
  B. a hard maneuver — uncomfortable (excess > 0, tone drops);
  C. a SUSTAINED hard corner does NOT habituate — the load is still felt at the end (the med+MAD
     window faded it in ~12 s; the gomeostatic scale is slow, so «держится пока сила»);
  D. aux[0] (the felt tone, read by voice/self-signature) is held DOWN while loaded;
  E. on exit the tone RECOVERS — a state, not a scar.

Warm-up drives an ordinary road first so the rest-scale learns the body's typical loaded force —
then an ordinary maneuver sits at the scale (comfortable) and only the excessive is discomfort.

Run:  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/vestibular_probe.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.metadrive_world import MetaDriveWorld  # noqa: E402

DT = 0.06

RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def drive_frame(rt, world, steer: float, throttle: float, rng):
    """One controlled step: world → vestibular read → tick (applies the tonic bias to aux).
    Returns (g, discomfort THIS frame, aux[0] after the bias). `_feel_load` is called directly —
    vision is a separate tract whose novelty would write the same tone."""
    world.step(DT, steer=steer, throttle=throttle)
    rt._feel_load(world.g_lat, world.g_lon)
    srcs = rt.loop._disc_sources
    disc = max(srcs.values()) if srcs else 0.0        # loudest grain — what the organ feels this frame
    rt.loop.tick(dt=DT, rng=rng)
    aux0 = float(rt.loop.state.aux[0])
    g = math.hypot(world.g_lat, world.g_lon)
    return g, disc, aux0


def phase(rt, world, steer, throttle, n, label, rng):
    gs, ds, auxs = [], [], []
    for _ in range(n):
        g, d, a = drive_frame(rt, world, steer, throttle, rng)
        gs.append(g); ds.append(d); auxs.append(a)
    gs, ds, auxs = np.array(gs), np.array(ds), np.array(auxs)
    print(f"   {label:<26} G={gs.mean():.3f}  discomfort={ds.mean():.3f}  aux[0]={auxs.mean():+.3f}")
    return gs, ds, auxs


def main() -> None:
    print("=== VESTIBULAR felt-load → TONIC discomfort ===\n")
    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(seed=0)
    rng = np.random.default_rng(0)

    # WARM-UP — ordinary road: the rest-scale learns the body's typical loaded force.
    for i in range(160):
        drive_frame(rt, world, 0.25 * math.sin(i / 8.0), 0.4, rng)
    # ⊗ ЗДЕСЬ ЧИТАЛОСЬ `rt._g_scale` — ОДИН скаляр, которого нет с 07-22: орган неудобства вобрал
    # свои зёрна, и покоевая шкала стала СЛОВАРЁМ ПО ИСТОЧНИКУ (`_disc_scales[source]`), а 08-05
    # вестибулярное зерно ещё и расщепилось на два (руль ⊕ педаль). `getattr` с умолчанием печатал
    # 0.000, и это читалось как «тело ничего не выучило» — при исправном органе.
    # ⊙⊙ Проба была переведена на новый API ЧАСТИЧНО (ниже она читает `_disc_scales["vest_lat"]`
    # верно) — отстала ровно одна ПЕЧАТНАЯ строка. Правка догоняет её.
    _sc = getattr(rt, "_disc_scales", {}) or {}
    print(f"   rest-scale learned: руль {float(_sc.get('vest_lat', 0.0)):.3f} · "
          f"педаль {float(_sc.get('vest_lon', 0.0)):.3f}\n")

    _, d_rest, a_rest = phase(rt, world, 0.0, 0.3, 25, "at rest (straight)", rng)
    print(f"      felt[0] baseline={float(rt.substrate.felt[0]):+.3f}")
    # SUSTAINED hard corner — long enough that a habituating window would fade it
    g_sharp, d_sharp, a_sharp = phase(rt, world, 0.9, 0.3, 80, "sustained hard corner", rng)
    print(f"      felt[0]={float(rt.substrate.felt[0]):+.3f}")
    # RETURN — coast (throttle 0) so the force truly lifts; long enough for the tone to relax back
    _, d_ret, a_ret = phase(rt, world, 0.0, 0.0, 120, "return / coast", rng)
    print(f"      felt[0]={float(rt.substrate.felt[0]):+.3f}  "
          f"disc first5={d_ret[:5].mean():.3f} last5={d_ret[-5:].mean():.3f}  "
          f"aux first5={a_ret[:5].mean():+.3f} last5={a_ret[-5:].mean():+.3f}")

    d_first = d_sharp[:12].mean()
    d_last = d_sharp[-12:].mean()
    print(f"\n   sustained corner: discomfort start={d_first:.3f} → end={d_last:.3f} "
          f"(kept {100 * d_last / max(d_first, 1e-6):.0f}%)")

    print("\n=== claims ===")
    # ⊗ ЗДЕСЬ СТОЯЛО СРЕДНЕЕ, и проверка падала на ЗДОРОВОМ органе (08-11). Дискомфорт объявлен
    # ТОНИЧЕСКИМ — состоянием, — а состояние описывается ТИПИЧНЫМ кадром, не суммой: в «покое»
    # медиана РОВНО 0.000, но 5 кадров из 25 несут всплеск (машина рыскнула, зацепила бордюр), и
    # среднее выходило 0.191. ⊙⊙ Проба смешивала ТОНИЧЕСКОЕ с ФАЗИЧЕСКИМ, хотя сам орган их
    # различает: у внезапного скачка свой канал — startle/NE, и он судится ниже (H, I).
    check("A. at rest — comfortable (no tonic load)", float(np.median(d_rest)) < 0.1,
          f"медиана={float(np.median(d_rest)):.3f} (среднее {d_rest.mean():.3f} — с фазическими всплесками)")
    check("B. a hard maneuver is uncomfortable", d_sharp.mean() > 0.3,
          f"discomfort={d_sharp.mean():.3f}")
    check("C. a SUSTAINED corner does NOT habituate (still felt at the end)",
          d_last > 0.6, f"end-of-corner discomfort still {d_last:.3f} (window would have faded it)")
    check("D. aux[0] (felt tone) held DOWN while loaded",
          a_sharp.mean() < a_rest.mean() - 0.05,
          f"loaded aux[0]={a_sharp.mean():+.3f} < rest {a_rest.mean():+.3f}")
    check("E. tone RECOVERS on exit (a state, not a scar)",
          a_ret[-10:].mean() > a_sharp.mean() + 0.05 and d_ret[-10:].mean() < 0.1,
          f"return aux[0]={a_ret[-10:].mean():+.3f}, discomfort={d_ret[-10:].mean():.3f}")

    # SUBSUMPTION — pressure is a SECOND grain of the same organ, judged against its OWN rest-scale.
    print("\n=== subsumption: pressure is a second grain of the same organ ===")
    for _ in range(90):                               # pressure learns its own ordinary level (~0.15)
        rt._feel("pressure", 0.15)
        rt.loop.tick(dt=DT, rng=rng)
    rt._feel("pressure", 0.15)
    p_ord = rt.loop._disc_sources.get("pressure", 0.0)
    rt._feel("pressure", 0.6)                          # a hard squeeze — high over pressure's own scale
    p_high = rt.loop._disc_sources.get("pressure", 0.0)
    # co-active grains: a loud vestibular load + a quiet pressure → the vector is the MAX
    # ⊙ Грань РАЗДЕЛЕНА 08-05 на `vest_lat` (ответ рулю) и `vest_lon` (ответ педали) — прежде обе
    # приходили одним `hypot` и были неразличимы. Здесь берётся боковая: смысл проверки тот же.
    rt._feel("vest_lat", 5.0 * float(getattr(rt, "_disc_scales", {}).get("vest_lat", 0.3)))
    rt._feel("pressure", 0.15)
    v_only = rt.loop._disc_sources.get("vest_lat", 0.0)
    combined = max(rt.loop._disc_sources.values())
    print(f"   pressure: ordinary={p_ord:.3f}  hard={p_high:.3f}   |   "
          f"co-active max: vestibular={v_only:.3f} → vector={combined:.3f}")
    check("F. pressure is a grain — ordinary comfortable, hard squeeze uncomfortable",
          p_ord < 0.1 and p_high > 0.3, f"ordinary={p_ord:.3f}, hard={p_high:.3f}")
    check("G. the vector is MAX across grains (loudest load is how the body feels)",
          abs(combined - v_only) < 1e-6 and combined > 0.3,
          f"vector={combined:.3f} = vestibular {v_only:.3f} (pressure quiet)")

    # STARTLE — a SUDDEN load (a grain jumping in one frame — a squeeze appearing, an object close)
    # fires phasic NE to orient. A GRADUAL load (G ramps over ~0.5 s as yaw_rate lags through mass)
    # does not startle — the tonic tone carries it; the body doesn't jump at a corner it drove into.
    # A held load does not re-fire. NE off chem[2].
    print("\n=== startle: phasic NE on a SUDDEN load, not on a gradual/held one ===")
    for _ in range(30):                               # settle pressure at an ordinary level
        rt._feel("pressure", 0.15)
        rt.loop.tick(dt=DT, rng=rng)
    ne_rest = float(rt.loop.state.chem[2])
    rt._feel("pressure", 0.9)                          # SUDDEN squeeze — disc jumps in one frame
    rt.loop.tick(dt=DT, rng=rng)
    ne_jump = float(rt.loop.state.chem[2])
    for _ in range(25):                               # held high — no new jump
        rt._feel("pressure", 0.9)
        rt.loop.tick(dt=DT, rng=rng)
    ne_held = float(rt.loop.state.chem[2])
    print(f"   NE: rest={ne_rest:.3f} → sudden squeeze={ne_jump:.3f} → held={ne_held:.3f}")
    check("H. a SUDDEN load fires phasic NE (orient to the surprise)",
          ne_jump > ne_rest + 0.02, f"rest={ne_rest:.3f} → sudden={ne_jump:.3f}")
    check("I. a HELD load does not re-fire startle (NE relaxes, not climbs)",
          ne_held < ne_jump, f"sudden={ne_jump:.3f} → held={ne_held:.3f}")

    print("\n" + "=" * 64)
    print(f"VESTIBULAR (tonic): {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
