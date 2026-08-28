"""ПРОТОТИП ПОЛЯ НА МОДАХ, В УГЛАХ — без метров, без дальности, без моих вычислений над входом.

## РАМКА

Прежняя стройка считала дальность и геометрию земли СНАРУЖИ и подавала решателю скаляр. Здесь поле
живёт там же, где живёт глаз — В УГЛАХ:

    ПОНИЖЕНИЕ клетки  =  «как далеко впереди»   монотонно по земле, и монотонности ДОСТАТОЧНО
    АЗИМУТ клетки     =  «насколько вбок»
    ЦЕНА клетки       =  её СОБСТВЕННАЯ мода (Σ|z| по ориентациям), делённая на свою же медиану

Ни метров, ни диспаритета, ни tan-геометрии: клетка кладёт СВОЁ, туда, куда САМА смотрит. Фронт
идёт снизу (близко) вверх (далеко) — и «куда можно ехать» есть азимут, докуда он дошёл сильнее.

⚠ Монотонности достаточно ИМЕННО потому, что поле спрашивает СРАВНЕНИЕ («какое направление
свободнее»), а не величину. Метры понадобились бы только вердикту, которого поле не выносит.

## СОПЕРНИКИ

    ПРЯМО              постоянный азимут — корреляция ноль ПО ПОСТРОЕНИЮ, и это честно
    ЦЕНТР ЭНЕРГИИ      азимут центра тяжести мод БЕЗ фронта: вдруг решатель не нужен вовсе

⚠ Руль ведёт МИР (`nav_hint`), чтобы машина оставалась НА дороге; кадры с `offroad` выбрасываются.
Прежний прогон этого не делал, машина съехала, и разброс дороги вышел −44…+1.1° — вопрос не был задан.

## ⊗ ЧТО ПОКАЗАЛ ПЕРВЫЙ ПРОГОН — ТРИ РАЗНЫЕ БОЛЕЗНИ, И НИ ОДНА НЕ ПРО РАМКУ

    ФРОНТ на модах        corr = nan  ⇒ argmax ОДИН И ТОТ ЖЕ на всех кадрах: фронт ВЫРОЖДЕН,
                          и разбираться надо с ним, а не с рамкой
    центр энергии         corr = 0.006 — то есть сырая мода направления не несёт вовсе
    судья                 разброс дороги −31.2…+1.1° при медиане |азимут| 0.75° И ПРИ `offroad`
                          False ⇒ МОЯ ИСТИНА САМА НЕНАДЁЖНА: видимая дорога в нижней трети уезжает
                          вбок на повороте, и центр её пикселей не есть «куда ехать»

⚠⚠ **СУДЬЮ Я НЕ ПРОВЕРИЛ ПЕРЕД ТЕМ, КАК ИМ СУДИТЬ.** Это тот же класс, что «спрашивай не что судья
мерит, а ТЕМ ЖЕ ЛИ ПУТЁМ»: центр дорожных пикселей — мой выдуманный прокси, и он гуляет на 30°.
⇒ прежде следующей редакции поля надо завести ЧЕСТНУЮ истину «куда ехать» (у мира она есть: своя
траектория вперёд), иначе всякий следующий прогон снова окажется нечитаемым.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/angular_field_probe.py [кадров]
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np                                                       # noqa: E402
from utils.determinism import pin                                        # noqa: E402
pin()
from adapters.eye import Eye, focal_px                                   # noqa: E402
from process.affordance_field import wave_field                          # noqa: E402
from process.metadrive_world import MetaDriveWorld                       # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 90
NB_DOWN, NB_AZ = 24, 48          # сетка В УГЛАХ: понижение × азимут


def road_azimuth(w, law, f, hw):
    sem = np.asarray(w.semantic)
    h, wd = hw
    m = np.isin(sem[int(h * 0.66):, :], (1, 2))
    if not m.any():
        return None
    cx = float(np.argwhere(m)[:, 1].mean())
    return float(np.arctan((cx - wd * float(law["heading_frac"])) / max(f, 1e-9)))


def main():
    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    eye = Eye()
    rng = np.random.default_rng(5)
    aim_f, aim_e, tru = [], [], []
    jit = 0.0
    for _ in range(N):
        jit = float(np.clip(0.85 * jit + rng.normal(0.0, 0.06), -0.15, 0.15))
        w.step(0.06, steer=float(np.clip(2.0 * w.nav_hint() + jit, -1, 1)), throttle=0.35)
        if bool(w.offroad):
            continue
        L = w.render()
        law = w.depth_law()
        f = focal_px(float(law["fov_deg"]), L.shape[1])
        t = road_azimuth(w, law, f, L.shape[:2])
        if t is None:
            continue
        s = eye.look(eye.frames(L), fov_deg=float(law["fov_deg"]))
        sal = np.asarray(s.salience, float)
        ca, sa = np.cos(s.alpha), np.sin(s.alpha)
        ecc = np.asarray(s.ecc, float)[:, None]
        thy_h = np.arctan((0.5 - float(law["horizon_frac"])) * L.shape[0] / f)
        thx_h = np.arctan((float(law["heading_frac"]) - 0.5) * L.shape[1] / f)
        down = thy_h - (s.gaze[1] + ecc * sa[None, :])
        azim = (s.gaze[0] + ecc * ca[None, :]) - thx_h
        ok = np.asarray(s.seen, bool) & (down > 0.02) & (np.abs(azim) < np.radians(35.0))
        if ok.sum() < 30:
            continue
        # ── сетка В УГЛАХ, и в неё кладётся СОБСТВЕННАЯ мода клетки ──
        d_edge = np.linspace(0.02, float(down[ok].max()), NB_DOWN + 1)
        a_edge = np.linspace(-np.radians(35.0), np.radians(35.0), NB_AZ + 1)
        iy = np.clip(np.digitize(down, d_edge) - 1, 0, NB_DOWN - 1)
        ix = np.clip(np.digitize(azim, a_edge) - 1, 0, NB_AZ - 1)
        ab, cnt = np.zeros((NB_DOWN, NB_AZ)), np.zeros((NB_DOWN, NB_AZ))
        np.add.at(ab, (iy[ok], ix[ok]), sal[ok])
        np.add.at(cnt, (iy[ok], ix[ok]), 1.0)
        ab = np.where(cnt > 0, ab / np.maximum(cnt, 1.0), 0.0)
        med = np.median(ab[ab > 0]) or 1.0
        ab = ab / med                                    # СУБСТРАТ-ОТНОСИТЕЛЬНО, числом не объявлено
        # ── фронт идёт от БЛИЗКОГО (большое понижение, нижняя строка) к далёкому ──
        az_c = 0.5 * (a_edge[1:] + a_edge[:-1])
        dn_c = 0.5 * (d_edge[1:] + d_edge[:-1])
        x = np.tile(az_c, (NB_DOWN, 1))                  # «вбок» в РАДИАНАХ
        z = 1.0 / np.tan(np.maximum(dn_c, 1e-3))         # ⊙ монотонная ось «дальше», не метры
        src = np.zeros(ab.shape, bool)
        src[0, :] = True
        psi = np.abs(wave_field(x * z[:, None], z, ab, src, k=1.0, down=False))
        row = psi[NB_DOWN // 2, :]
        aim_f.append(float(az_c[int(np.argmax(row))]) if row.max() > 0 else 0.0)
        wgt = ab[NB_DOWN // 2:, :].sum(axis=0)           # соперник: центр тяжести мод БЕЗ фронта
        aim_e.append(float((az_c * wgt).sum() / max(wgt.sum(), 1e-9)))
        tru.append(t)
    t = np.asarray(tru)
    print("=" * 78)
    print(f"ПОЛЕ НА МОДАХ, В УГЛАХ — {len(t)} кадров НА ДОРОГЕ, сетка {NB_DOWN}×{NB_AZ}")
    print(f"  разброс дороги {np.degrees(t.min()):+.1f}…{np.degrees(t.max()):+.1f}°, "
          f"медиана |азимут| {np.degrees(np.median(np.abs(t))):.2f}°")
    print(f"  {'читатель':<34}{'corr с дорогой':>16}")
    for nm, v in (("ФРОНТ на модах, в углах", aim_f), ("соперник: центр энергии, без фронта", aim_e)):
        a = np.asarray(v)
        c = float(np.corrcoef(a, t)[0, 1]) if a.std() > 1e-12 else float("nan")
        print(f"  {nm:<34}{c:>16.3f}")
    print(f"  {'соперник: ПРЯМО (постоянный)':<34}{0.0:>16.3f}")
    print("-" * 78)
    cf = float(np.corrcoef(np.asarray(aim_f), t)[0, 1]) if np.std(aim_f) > 1e-12 else float("nan")
    ce = float(np.corrcoef(np.asarray(aim_e), t)[0, 1]) if np.std(aim_e) > 1e-12 else float("nan")
    print("  ВЕРДИКТ:", ("ПОЛЕ НА МОДАХ ВЕДЁТ, и решатель нужен" if cf > 0.3 and cf > ce + 0.05 else
                         ("ВЕДЁТ, но фронт не нужен — центр энергии не хуже" if ce > 0.3 else
                          "НЕ ВЕДЁТ — угловая форма бита не несёт")))
    print("=" * 78)


if __name__ == "__main__":
    main()
