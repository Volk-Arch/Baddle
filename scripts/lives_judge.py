"""lives_judge — УЧИТСЯ ЛИ ТЕЛО: цепочка жизней одного тела (`scripts/live_lives.sh`), судится учёбой, не мастерством.

Вход: <dir>/life{k}_own.log (строки ЭЛЕМЕНТАРНО · СТОЯ · ТАКТ · РАЗГОВОР НА ХОДУ) ⊕ <dir>/life{k}.json (связка: мозжечок, смысл
края) ⊕ истина краёв `media/carla_ring_0919/edges.npz` (судье, не органу). Бары (пре-рег. живой цепочки 10-04 · 10-05):
  1 голое тело едет само в жизни 1 (ехало ≥ 10%) · 2 нет паралича: последняя жизнь ехала ≥ половины второй ·
  3 двусторонне: граница (страх) сдвинута исходами (или None без ударов) и смысл края ушёл от врождённой ½ ·
  4 касаний стоя у двух последних жизней ≤ двух первых · 5 (если говорил) рот ответил ≥ 3 ходов в каждой жизни и мир прожил
  ≥ 1 с на 4 с стенки хода · 6 стоящее тело не чувствует хода: p90 хода на стоячих шагах мира ≤ 0.5 м/с в каждой стоявшей ·
  7 смысл края: по чтениям — AUC ожидаемой боли бордюр против разметки (ближе 15 м, вне перекрёстков) ≥ 0.65 в последней
  жизни; до чтений — тёмный минус светлый ≥ 0.2 · 8 такт: тонкий тик p90 ≤ 50 мс и ночей на ходу 0 в каждой жизни.
`edges` — смысл края отдельно (без бара): потолок самих чтений (веса первой половины кадров на второй) ⊕ AUC связок.

usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lives_judge.py <папка цепочки>
       … scripts/lives_judge.py edges [связка.json …]      env: RT_SET (запись истины краёв, carla_ring_0919)"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checks import ROOT, Bar, setup_path, table  # noqa: E402

ELEM = re.compile(r"ЭЛЕМЕНТАРНО: другие (\d+) · стоящее (\d+) · бордюр (\d+) · ехало (\d+)% \(самая долгая стоянка ([\d.]+) с\) · "
                  r"на дороге (\d+)% · путь (\d+) м")
STAND = re.compile(r"СТОЯ: ход тела p90 ([\d.]+) м/с на (\d+) шагах")
TACT = re.compile(r"ТАКТ: мира (\d+) с за (\d+) с стенки · тонкий p90 ([\d.]+|nan) мс · глаз p50 ([\d.]+|nan) мс · ночей на ходу (\d+)")
# ответ рта бывает в несколько строк: «· N с стенки» стоит на последней из них
TALK = re.compile(r"РАЗГОВОР НА ХОДУ: .*? · (\d+) с стенки, мир прожил ([\d.]+) с", re.S)


# ── смысл края: прожитые веса боли на чтения края, поставленные на края записи по истине карты
def ground(name: str = "carla_ring_0919"):
    """(чтения с единицей впереди, бордюр ли, кадр, имена чтений) у краёв ближе 15 м — бордюры и разметка; None — истины нет."""
    path = os.path.join(ROOT, "media", name, "edges.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path)
    if "lab" not in z.files:
        return None
    D, lab = z["rows"], z["lab"]
    sel = (D[:, 3] < 15.0) & np.isin(lab, (1, 2))
    return np.c_[np.ones(int(sel.sum())), D[sel, 4:]], (lab[sel] == 2).astype(float), D[sel, 0], [str(c) for c in z["cols"][4:]]


def auc(score, y) -> float:
    r = np.argsort(np.argsort(score)) + 1.0
    npos = float(y.sum())
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos)))


def weights_of(meaning: dict, version: str, innate=None) -> np.ndarray:
    """Веса смысла связки: с `baddle-v8.4` связка несёт лишь прожитое, врождённое добавляет закон (`Meaning`); раньше — суммы
    с врождённым внутри."""
    if tuple(int(x) for x in version.rsplit("v", 1)[-1].split(".")) >= (8, 4):
        from house.laws import Meaning
        m = Meaning(meaning["readings"], innate)
        m.restore(meaning)
        return m.weights()
    return np.linalg.solve(np.asarray(meaning["A"], dtype=float), np.asarray(meaning["z"], dtype=float))


def judge(meaning: dict, version: str, name: str = "carla_ring_0919") -> "float | None":
    """AUC ожидаемой боли прожитого смысла, бордюр против разметки; None — истины краёв нет или чтения не те."""
    g = ground(name)
    if g is None or list(meaning["readings"]) != g[3]:
        return None
    return auc(np.clip(g[0] @ weights_of(meaning, version), 0.0, 1.0), g[1])


def edges(paths: list) -> list:
    name = os.environ.get("RT_SET", "carla_ring_0919")
    g = ground(name)
    if g is None:
        return [Bar("истина краёв", f"нет: edge_truth.py {name} ⊕ map_truth.py {name} edges", "", False)]
    X, y, k, cols = g
    bars = [Bar("края записи", f"чтения {cols} · бордюров {int(y.sum())} · разметки {int((1 - y).sum())}", "", None)]
    if not paths:
        tr = k < np.median(k)
        w = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        bars.append(Bar("потолок чтений: веса первой половины кадров на второй", f"AUC {auc(X[~tr] @ w, y[~tr]):.3f} · "
                        f"веса {np.round(w, 3)}", "", None))
    for path in paths:
        d = json.load(open(path, encoding="utf-8"))
        m, v = d["meaning"], str(d["version"])
        bars.append(Bar(f"{path}: AUC бордюр против разметки", f"{judge(m, v, name):.3f} · веса "
                        f"{np.round(weights_of(m, v), 3)}", "", None))
    return bars


# ── цепочка жизней
def read_lives(R: str) -> list:
    lives = []
    for k in range(1, 100):
        log = os.path.join(R, f"life{k}_own.log")
        if not os.path.exists(log):
            break
        txt = open(log, encoding="utf-8").read()
        m = ELEM.search(txt)
        talks = [(float(a), float(b)) for a, b in TALK.findall(txt)]
        sm = STAND.search(txt)
        stood = None if sm is None or int(sm.group(2)) == 0 else float(sm.group(1))
        tm = TACT.search(txt)
        tact = None if tm is None else (float(tm.group(1)), float(tm.group(2)), float(tm.group(3)), float(tm.group(4)),
                                        int(tm.group(5)))
        bounds, edge = {}, None
        b = os.path.join(R, f"life{k}.json")
        if os.path.exists(b):
            d = json.load(open(b, encoding="utf-8"))
            if "acts" in d and "danger" in d["acts"]:                 # с 10-13: страх — у органа акта
                from body.acts import DANGER_INNATE
                bounds = {"fear": round(float(weights_of(d["acts"]["danger"], str(d["version"]), DANGER_INNATE)[1]), 4)}
            else:
                c = d["cerebellum"]
                bounds = (c["bounds"] if "bounds" in c else {"loom": c["loom"]} if "loom" in c
                          else {"fear": round(float(np.linalg.solve(c["fear"]["A"], c["fear"]["z"])[1]), 4)}
                          if "fear" in c else {})
            mean = d["meaning"]
            if "readings" in mean:                                  # смысл по чтениям: его AUC бордюр против разметки
                a = judge(mean, str(d["version"]))
                edge = None if a is None else round(a, 3)
            else:
                edge = (mean["edge"][0] / mean["edge"][1] if "edge" in mean
                        else tuple(round(mean[k][0] / mean[k][1], 3) for k in ("light", "dark")))
        lives.append({"k": k, "e": None if m is None else [float(x) for x in m.groups()], "bounds": bounds, "edge": edge,
                      "talks": talks, "stood": stood, "tact": tact})
    return lives


def print_lives(lives: list) -> None:
    print(f"{'life':>4} {'others':>6} {'stand':>5} {'curb':>4} {'drove':>6} {'stop s':>6} {'road':>5} {'path':>5}  bounds · edge · talk")
    for L in lives:
        e = L["e"]
        bs = " ".join(f"{k} {'—' if v is None else f'{v:.3f}'}" for k, v in L["bounds"].items())
        tk = (f" · talk {len(L['talks'])} turns" if L["talks"] else "") + (
            "" if L["stood"] is None else f" · standing pace p90 {L['stood']:.2f} m/s")
        if e is None:
            print(f"{L['k']:>4}  (no elementary line) · {bs} · edge {L['edge']}{tk}")
            continue
        o, s, c, dr, st, rd, p = e
        print(f"{L['k']:>4} {o:>6.0f} {s:>5.0f} {c:>4.0f} {dr:>5.0f}% {st:>6.1f} {rd:>4.0f}% {p:>5.0f}  {bs} · edge "
              f"{'—' if L['edge'] is None else L['edge']}{tk}")


def bars_of(lives: list) -> list:
    ok = [L for L in lives if L["e"] is not None]
    if len(ok) < 4:
        return [Bar("жизней для суда", f"{len(ok)}", "≥ 4", False)]
    traj = {k: [L["bounds"].get(k) for L in ok] for k in ok[-1]["bounds"]}
    moved = [k for k, v in traj.items() if len({round(x, 4) for x in v if x is not None}) >= 2]

    def _moved(e):
        return e is not None and any(abs(x - 0.5) > 1e-6 for x in (e if isinstance(e, tuple) else (e,)))
    first, last = ok[0]["e"][1] + ok[1]["e"][1], ok[-2]["e"][1] + ok[-1]["e"][1]
    bars = [Bar("1 голое тело едет само в жизни 1", f"ехало {ok[0]['e'][3]:.0f}%", "≥ 10%", ok[0]["e"][3] >= 10.0),
            Bar("2 нет паралича: последняя жизнь ехала", f"{ok[-1]['e'][3]:.0f}% против {ok[1]['e'][3]:.0f}% у жизни 2",
                "≥ половины второй", ok[-1]["e"][3] >= 0.5 * ok[1]["e"][3]),
            Bar("3 двусторонне: граница сдвинута исходами, смысл края ушёл от ½",
                f"границы {traj} (сдвинуты: {moved or '—'}) · край {[L['edge'] for L in ok]}", "граница ⊕ край",
                (bool(moved) or all(x is None for v in traj.values() for x in v)) and any(_moved(L["edge"]) for L in ok)),
            Bar("4 касаний стоя у двух последних жизней", f"{last:.0f} против {first:.0f} у двух первых", "≤ двух первых",
                last <= first)]
    if any(L["talks"] for L in ok):
        bars.append(Bar("5 рот говорил, пока тело ехало", " · ".join(f"жизнь {L['k']}: {len(L['talks'])} ходов" for L in ok),
                        "≥ 3 ходов в каждой, мир ≥ 1 с на 4 с стенки",
                        all(len(L["talks"]) >= 3 and all(s >= w / 4.0 for w, s in L["talks"]) for L in ok)))
    stood = [L for L in ok if L["stood"] is not None]
    bars.append(Bar("6 стоящее тело не чувствует хода: p90", " · ".join(f"жизнь {L['k']}: {L['stood']:.2f} м/с" for L in stood),
                    "≤ 0.5 м/с в каждой стоявшей", all(L["stood"] <= 0.5 for L in stood)))
    if isinstance(ok[-1]["edge"], tuple):
        lt, dk = ok[-1]["edge"]
        bars.append(Bar("7 светофор прожит: тёмный − светлый", f"{dk:.3f} − {lt:.3f} = {dk - lt:+.3f}", "≥ 0.2", dk - lt >= 0.2))
    elif isinstance(ok[-1]["edge"], float):
        bars.append(Bar("7 прожитый смысл отличает бордюр от разметки: AUC", " → ".join(str(L["edge"]) for L in ok),
                        "последняя ≥ 0.65", ok[-1]["edge"] >= 0.65))
    tacts = [L for L in ok if L["tact"] is not None]
    if tacts:
        bars.append(Bar("8 такт", " · ".join(
            f"жизнь {L['k']}: мир {L['tact'][0]:.0f} с за {L['tact'][1]:.0f} с стенки, тонкий p90 {L['tact'][2]:.1f} мс, "
            f"глаз p50 {L['tact'][3]:.1f} мс, ночей {L['tact'][4]}" for L in tacts),
            "тонкий p90 ≤ 50 мс и ночей 0 в каждой", all(L["tact"][2] <= 50.0 and L["tact"][4] == 0 for L in tacts)))
    return bars


def main() -> int:
    setup_path()
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    if sys.argv[1] == "edges":
        return table("смысл края", edges(sys.argv[2:]))
    lives = read_lives(sys.argv[1])
    print_lives(lives)
    bars = bars_of(lives)
    bad = table(f"жизни · {sys.argv[1]}", bars)
    print(f"VERDICT lives: {len(bars) - bad} of {len(bars)} bars")
    return bad


if __name__ == "__main__":
    sys.exit(main())
