"""live_drive_talk_probe — ЖИВОЙ заезд под новым взглядом, и держит ли субстрат сцену, пока «говорит».

Взгляд стал удерживаемым состоянием (07-27): он СТОИТ и уходит саккадой, а не пересчитывается argmax'ом
каждый кадр. Взгляд кормит руль, поэтому единственный честный гейт для этой правки — живой заезд, а не
запись. Плюс вопрос Игоря про суперпозицию: «есть машина спереди, дальше красный светофор, сбоку едет
машина, и при этом с тобой говорит жена» — держится ли это всё разом.

Мерено на записи заранее: поле аффордансов строится 80/80 кадров и разговор его не трогает (машина
спереди и сбоку живут БЫСТРОЙ половиной, не взглядом), а именованное узнавание во время разговора падает
почти в ноль. Здесь то же самое проверяется вживую и с рулём:

  · едет ли вообще — кадры идут, руль шевелится, аварий нет;
  · СТОИТ ли взгляд (доля кадров без движения) — то, что дала правка;
  · держится ли сцена ОДНОВРЕМЕННО: поле аффордансов · предметы · концепты в уме;
  · и то же самое, пока субстрат «разговаривает» (в уме удерживаются концепты).

⚠⚠ ЧТО ЭТА ПРОБА НЕ ДОКАЗЫВАЕТ. Субстрат здесь ХОЛОДНЫЙ (`auto_load=False`): ни выученной моторики,
ни знакомого маршрута. Мерено A/B со старым взглядом на 60 с: газ снят 80% времени у старого и 96% у
нового, скорость около нуля в обоих — то есть машина почти СТОИТ, и «ноль аварий» на ней ничего не
значит. Правку взгляда это сравнение оправдывает (удержание 22% → 67%, руль не сломан), но как гейт
ВОЖДЕНИЯ заезд не состоится, пока не загружен прогретый снапшот — вождение закрывалось на нём.

Нужен поднятый CARLA: Carla2/CarlaUnreal.exe -quality-level=Low -RenderOffScreen -world-port=2000
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/live_drive_talk_probe.py
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

SECONDS = float(os.environ.get("DRIVE_S", 45))


def main():
    from api.runtime import Runtime
    from process.drive_runner import FreeRun
    from core.belief_core import BeliefCore

    rt = Runtime(auto_load=False)
    run = FreeRun(rt, frame_dt=0.18, thin_dt=0.06,
                  world_kw={"engine": "carla10", "carla_port": 2000, "spawn": None},
                  fps=20.0, render_scale=2)
    rt._drive_run = run
    run.start()
    t0 = time.time()
    while time.time() - t0 < 60 and not (run.running and int(getattr(run, "frames", 0)) > 3):
        if getattr(run, "error", False):
            print(f"[drive] host error · frames={getattr(run, 'frames', 0)}")
            run.stop()
            return 1
        time.sleep(1.0)
    if not run.running:
        print("[drive] не поднялся")
        run.stop()
        return 1
    print(f"[drive] пошёл · frames={getattr(run, 'frames', 0)} за {time.time() - t0:.0f}s", flush=True)

    bc = rt.substrate.belief_core
    # разговор ЧЕРЕДУЕТСЯ окнами по 20 с — так одно и то же поведение попадает в оба режима, а не
    # «первая половина заезда против второй» (там разные куски города, и сравнивать было бы нечего)
    rows, prev_gaze = [], None
    t1 = time.time()
    while time.time() - t1 < SECONDS:
        talking = int((time.time() - t1) // 20) % 2 == 1
        if talking:                                   # «жена говорит» — в уме держатся концепты
            for j in range(4):
                k = f"разговор{j}"
                if k not in bc._nodes:
                    bc.plant_node(k, np.linspace(j, j + 6.0, bc.n) % (2 * np.pi))
                bc._hold[k] = 1.0
        vs = getattr(rt, "_video_stream", None)
        g = getattr(vs, "_gaze", None)
        mot = getattr(run, "motor", None) or {}
        rows.append({
            "talk": talking,
            "moved": int(prev_gaze is not None and g != prev_gaze),
            "field": int(getattr(vs, "_last_field", None) is not None),
            "objs": len(getattr(getattr(rt, "_thing_views", None), "_hold", None) or []),
            "mind": float(getattr(BeliefCore, "MIND_HOLD", 0.0) or 0.0),
            # …и САМ АКТ: газ и руль. Разговор не должен снимать торможение — это и есть вопрос
            # «тормозит ли, пока говорит», ради которого заезд длиннее и режимы чередуются.
            "throttle": float(mot.get("throttle", 0.0) or 0.0),
            "steer": abs(float(mot.get("steer", 0.0) or 0.0)),
        })
        prev_gaze = g
        time.sleep(0.2)
    frames = int(getattr(run, "frames", 0))
    crashes = int(getattr(run, "crashes", 0) or 0)
    run.stop()

    def part(flag):
        r = [x for x in rows if x["talk"] is flag]
        if not r:
            return None
        return {
            "n": len(r),
            "стоит": 1.0 - float(np.mean([x["moved"] for x in r])),
            "поле": float(np.mean([x["field"] for x in r])),
            "предметов": float(np.mean([x["objs"] for x in r])),
            "ум": float(np.median([x["mind"] for x in r])),
            "газ": float(np.mean([x["throttle"] for x in r])),
            "стоял": float(np.mean([1.0 if x["throttle"] <= 0.02 else 0.0 for x in r])),
        }

    print(f"\n=== живой заезд {SECONDS:.0f}s · кадров {frames} · аварий {crashes} ===")
    print(f"{'режим':>12} {'взгляд СТОИТ':>14} {'поле аффорд.':>14} {'предметов':>11} {'ум держит':>11}"
          f" {'газ':>10} {'газ снят':>12}")
    for flag, label in ((False, "молча"), (True, "разговор")):
        p = part(flag)
        if p:
            print(f"{label:>12} {p['стоит']:>13.0%} {p['поле']:>13.0%} {p['предметов']:>11.2f} "
                  f"{p['ум']:>11.2f} {p['газ']:>10.2f} {p['стоял']:>12.0%}")
    print("\n⊙ Сцена держится БЫСТРОЙ половиной: поле аффордансов строится независимо от взгляда и от")
    print("  разговора — машина спереди и сбоку живут там. Взгляд один, и это верно: фовеа одна.")
    return 0 if frames > 10 else 1


if __name__ == "__main__":
    sys.exit(main())
