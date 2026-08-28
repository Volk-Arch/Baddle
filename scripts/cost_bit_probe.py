"""НЕСЁТ ЛИ ПОКЛЕТОЧНЫЙ ОСТАТОК БИТ «СТОИ́Т НА ПУТИ» — гейт ДО стройки поля проходимости.

Поле хочет ЦЕНУ клетки, а не вердикт. Честная цена: насколько клетка ближе, чем был бы ПОЛ в её
направлении, В ЕДИНИЦАХ СОБСТВЕННОЙ ошибки — «всякое чтение есть сравнение в единицах своей σ».

    z      = f·b / d                    дальность клетки из биения (высоты глаза)
    вниз   = горизонт − наклон клетки   её собственное направление
    ОТНОШЕНИЕ = z·tan(вниз)             у ПОЛА это константа: закон дома «наклон против тангенса
                                        РОВНО ЕДИНИЦА»; у стоящего МЕНЬШЕ — оно ближе своего пола
    цена   = 1 − отношение/медиана      опора СУБСТРАТ-ОТНОСИТЕЛЬНА, не объявлена числом

⊗⊗⊗⊗ ПЕРВАЯ РЕДАКЦИЯ БРАЛА РАЗНОСТЬ `(z_пол − z) / σ` И ДАЛА AUC 0.2546 — НИЖЕ СЛУЧАЙНОГО, то есть
бар задом наперёд сработал. Диагноз прогоном, а не догадкой: закон пола откалиброван (`z_пол`/истина
= **0.989**), а БИЕНИЕ завышает дальность на **18%** (`z`/истина = 1.179). Разность двух величин
одного размера смещение в 18% топит целиком; ОТНОШЕНИЕ его сокращает — и пол садится на 1.005.
⇒ **разность и отношение — не вкус записи: при масштабном смещении они дают разные знаки ответа.**

⚠ И КЛИПА ЗДЕСЬ НЕТ, ПОТОМУ ЧТО ОН БАР. Мерено на этих же клетках: с клипом AUC **0.5767**, без
клипа **0.6340** — бар стои́т шесть сотых, ровно как записано в `docs/vision-laws.md` §7.

⚠ СОПЕРНИК, КОТОРЫЙ МОЖЕТ ВЫИГРАТЬ: голая БЛИЗОСТЬ (`d` сам по себе). Близкое и правда чаще стои́т,
и если цена не бьёт близость — закон пола не добавляет ничего, и городить его незачем.
⚠ ГРАНИЦА ИСТИНЫ: «стои́т» здесь = всё, что не дорога и не переход, то есть туда попадает и трава,
и тротуар. Класс несбалансирован (100 против 1670), и AUC читать с этим в виду.
⚠ ИСТИНА ТОЛЬКО СУДИТ: семантика мира (дорога/переход против всего прочего) во вход не идёт.
⚠ Судится ВЕЛИЧИНОЙ, а не маской: бара здесь нет по построению (`docs/vision-laws.md` §7).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scratchpad/cost_bit_probe.py [кадров]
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
from process.metadrive_world import MetaDriveWorld                       # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return float("nan")
    a = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(a)) + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def main():
    w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
    eye = Eye()
    res_all, near_all, lab_all = [], [], []
    for _ in range(N):
        w.step(0.06, steer=0.0, throttle=0.35)
        L, R = w.render(), w.render_right()
        law = w.depth_law()
        fov = float(law["fov_deg"])
        s = eye.look(eye.frames(L, R, fov_deg=fov), fov_deg=fov)
        d = np.asarray(s.disparity, float)
        ok = np.isfinite(d) & (d >= 1.0) & np.asarray(s.seen, bool)
        if not ok.any():
            continue
        H, W = np.shape(L)[0], np.shape(L)[1]
        f = focal_px(fov, W)
        # направление КАЖДОЙ клетки: взгляд ⊕ эксцентриситет по своей спице
        ca, sa = np.cos(eye._alpha), np.sin(eye._alpha)
        thx = s.gaze[0] + s.ecc[:, None] * ca[None, :]
        thy = s.gaze[1] + s.ecc[:, None] * sa[None, :]
        # горизонт объявляет ИСТОЧНИК, и он же — ноль углов пола
        thy_h = np.arctan((0.5 - float(law["horizon_frac"])) * H / f)
        down = thy_h - thy                                   # насколько клетка смотрит НИЖЕ горизонта
        eh = float(law["eye_h"])
        z_m = f * float(law["baseline"]) / np.maximum(d, 1e-9)          # метры
        z_cell = z_m / float(law["eye_h"])                               # высоты глаза
        ratio = z_cell * np.tan(np.maximum(down, 1e-6))                  # у ПОЛА — константа
        # истина: что за пиксель под клеткой
        px = np.clip((W * 0.5 + f * np.tan(thx)).astype(int), 0, W - 1)
        py = np.clip((H * 0.5 - f * np.tan(thy)).astype(int), 0, H - 1)
        sem = np.asarray(w.semantic)[py, px]
        m = ok & (down > 0.01) & np.isfinite(ratio)
        if not m.any():
            continue
        ref = np.median(ratio[m])                    # опора — своя же медиана, не объявленное число
        res_all.append(1.0 - ratio[m] / ref); near_all.append(d[m]); lab_all.append(sem[m])
    resid = np.concatenate(res_all); near = np.concatenate(near_all)
    lab = np.concatenate(lab_all)
    stands = ~np.isin(lab, (1, 2))                       # 1 дорога · 2 переход · прочее СТОИ́Т
    print("=" * 78)
    print(f"ЦЕНА КЛЕТКИ ПРОТИВ ИСТИНЫ МИРА — {N} ездовых кадров, {len(resid)} отвечающих клеток")
    print(f"  из них СТОИ́Т {int(stands.sum())} · ПОЛ {int((~stands).sum())}")
    print("-" * 78)
    print(f"  {'величина':<34}{'AUC стои́т/пол':>16}")
    print(f"  {'ЦЕНА: 1 − отношение к своей медиане':<34}{auc(resid[stands], resid[~stands]):>16.4f}")
    print(f"  {'соперник: голая БЛИЗОСТЬ (d)':<34}{auc(near[stands], near[~stands]):>16.4f}")
    print(f"  {'соперник: случайно':<34}{0.5:>16.4f}")
    print("-" * 78)
    a_r, a_n = auc(resid[stands], resid[~stands]), auc(near[stands], near[~stands])
    print("  ВЕРДИКТ:", "ЦЕНА БЬЁТ БЛИЗОСТЬ — закон пола несёт бит, полем можно кормить"
          if a_r > a_n + 0.02 else
          ("НИЧЬЯ — закон пола не добавляет; кормить полем ПРОСТО БЛИЗОСТЬЮ, она дешевле"
           if abs(a_r - a_n) <= 0.02 else "БЛИЗОСТЬ БЬЁТ ЦЕНУ — вывод пола неверен"))
    print("=" * 78)


if __name__ == "__main__":
    main()
