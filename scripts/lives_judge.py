"""lives_judge — DOES THE BODY LEARN: a chain of lives of one body (`scripts/live_lives.sh`), judged by learning, not skill
(Igor 10-03: «требовать от голой системы управление человеком странно»). Per life: the elementary line, what the body learned
(fear — its weight on looming, since 10-04 night; before, the boundaries of looming and flow — and the edge's meaning) and, if
the mouth talked while it drove, the turns.

Bars (the live chain's pre-registration, 10-04):
  1 the bare body moves by itself in life 1 (drove ≥ 10%);
  2 no paralysis: the last life drove ≥ half of life 2's;
  3 two-sided: a boundary (since 10-04 night: fear) moved by outcomes (or stayed None without hits), the edge's meaning moved
    from its innate ½;
  4 standing touches of the last two lives ≤ the first two;
  5 (if talked) the mouth answered ≥ 3 turns in every life, and the world lived ≥ 1 s per 4 s of turn wall time;
  6 the standing body does not feel itself going (roadmap 78): the body's pace on the world's standing steps p90 ≤ 0.5 m/s in
    every life that stood (pre-registered 10-04 with the pace by the otoliths' gravity model);
  7 the edge's meaning tells kerb from marking: before 10-04 night — in the last life the dark edge's meaning exceeds the
    light's by ≥ 0.2 (live35); since the meaning by readings (bundle v6.6) — the lived meaning's AUC kerb against marking on the
    ring's edges by the world's map (`edge_meaning_judge`) ≥ 0.65 in the last life (pre-registered 10-04, live36);
  8 the tact (roadmap III · 6, pre-registered 10-05): the thin tick p90 ≤ 50 ms and no night while the body lives the world, in
    every life.

usage: .venv/Scripts/python.exe scripts/lives_judge.py <results dir>"""
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
ELEM = re.compile(r"ЭЛЕМЕНТАРНО: другие (\d+) · стоящее (\d+) · бордюр (\d+) · ехало (\d+)% \(самая долгая стоянка ([\d.]+) с\) · "
                  r"на дороге (\d+)% · путь (\d+) м")
STAND = re.compile(r"СТОЯ: ход тела p90 ([\d.]+) м/с на (\d+) шагах")
TACT = re.compile(r"ТАКТ: мира (\d+) с за (\d+) с стенки · тонкий p90 ([\d.]+|nan) мс · глаз p50 ([\d.]+|nan) мс · ночей на ходу (\d+)")
# ответ рта бывает в несколько строк: «· N с стенки» стоит на последней из них
TALK = re.compile(r"РАЗГОВОР НА ХОДУ: .*? · (\d+) с стенки, мир прожил ([\d.]+) с", re.S)


def main() -> int:
    R = sys.argv[1]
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
            c = d["cerebellum"]
            bounds = (c["bounds"] if "bounds" in c else {"loom": c["loom"]} if "loom" in c
                      else {"fear": round(float(__import__("numpy").linalg.solve(c["fear"]["A"], c["fear"]["z"])[1]), 4)}
                      if "fear" in c else {})
            mean = d["meaning"]
            if "readings" in mean:                                  # the meaning by readings: its AUC kerb vs marking
                from edge_meaning_judge import judge
                a = judge(mean)
                edge = None if a is None else round(a, 3)
            else:
                edge = (mean["edge"][0] / mean["edge"][1] if "edge" in mean
                        else tuple(round(mean[k][0] / mean[k][1], 3) for k in ("light", "dark")))
        lives.append({"k": k, "e": None if m is None else [float(x) for x in m.groups()], "bounds": bounds, "edge": edge,
                      "talks": talks, "stood": stood, "tact": tact})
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
    ok = [L for L in lives if L["e"] is not None]
    if len(ok) < 4:
        print(f"VERDICT lives: {len(ok)} judged lives — too few")
        return 1
    b1 = ok[0]["e"][3] >= 10.0
    b2 = ok[-1]["e"][3] >= 0.5 * ok[1]["e"][3]
    traj = {k: [L["bounds"].get(k) for L in ok] for k in ok[-1]["bounds"]}
    moved = [k for k, v in traj.items() if len({round(x, 4) for x in v if x is not None}) >= 2]
    def _moved(e):
        return e is not None and any(abs(x - 0.5) > 1e-6 for x in (e if isinstance(e, tuple) else (e,)))
    b3 = (bool(moved) or all(x is None for v in traj.values() for x in v)) and any(_moved(L["edge"]) for L in ok)
    first, last = ok[0]["e"][1] + ok[1]["e"][1], ok[-2]["e"][1] + ok[-1]["e"][1]
    b4 = last <= first
    print(f"[{'PASS' if b1 else 'FAIL'}] 1 the bare body moves in life 1 (drove {ok[0]['e'][3]:.0f}% ≥ 10%)")
    print(f"[{'PASS' if b2 else 'FAIL'}] 2 no paralysis (last life drove {ok[-1]['e'][3]:.0f}% ≥ half of life 2's {ok[1]['e'][3]:.0f}%)")
    print(f"[{'PASS' if b3 else 'FAIL'}] 3 two-sided: boundaries {traj} (moved: {moved or '—'}) · edge "
          f"{[L['edge'] for L in ok]}")
    print(f"[{'PASS' if b4 else 'FAIL'}] 4 standing touches of the last two lives {last:.0f} ≤ the first two {first:.0f}")
    bars = [b1, b2, b3, b4]
    if any(L["talks"] for L in ok):
        b5 = all(len(L["talks"]) >= 3 and all(s >= w / 4.0 for w, s in L["talks"]) for L in ok)
        print(f"[{'PASS' if b5 else 'FAIL'}] 5 the mouth talked while the body drove: "
              + " · ".join(f"life {L['k']}: {len(L['talks'])} turns" for L in ok))
        bars.append(b5)
    stood = [L for L in ok if L["stood"] is not None]
    b6 = all(L["stood"] <= 0.5 for L in stood)
    print(f"[{'PASS' if b6 else 'FAIL'}] 6 the standing body does not feel itself going: "
          + " · ".join(f"life {L['k']}: {L['stood']:.2f} m/s" for L in stood))
    bars.append(b6)
    if isinstance(ok[-1]["edge"], tuple):
        lt, dk = ok[-1]["edge"]
        b7 = dk - lt >= 0.2
        print(f"[{'PASS' if b7 else 'FAIL'}] 7 the traffic light is lived: dark {dk:.3f} − light {lt:.3f} = {dk - lt:+.3f} (≥ 0.2)")
        bars.append(b7)
    elif isinstance(ok[-1]["edge"], float):
        b7 = ok[-1]["edge"] >= 0.65
        print(f"[{'PASS' if b7 else 'FAIL'}] 7 the lived meaning tells kerb from marking: AUC "
              f"{' → '.join(str(L['edge']) for L in ok)} (last ≥ 0.65)")
        bars.append(b7)
    tacts = [L for L in ok if L["tact"] is not None]
    if tacts:
        b8 = all(L["tact"][2] <= 50.0 and L["tact"][4] == 0 for L in tacts)
        print(f"[{'PASS' if b8 else 'FAIL'}] 8 the tact: " + " · ".join(
            f"life {L['k']}: world {L['tact'][0]:.0f} s in {L['tact'][1]:.0f} s wall, thin p90 {L['tact'][2]:.1f} ms, "
            f"eye p50 {L['tact'][3]:.1f} ms, nights {L['tact'][4]}" for L in tacts))
        bars.append(b8)
    print(f"VERDICT lives: {sum(bars)} of {len(bars)} bars")
    return 0 if all(bars) else 1


if __name__ == "__main__":
    sys.exit(main())
