"""name_laps_probe — НАЗВАННОЕ НА ПРОШЛОМ КРУГЕ НАЗВАНО СВОИМ СЛОВОМ: учитель слов на записи, рот судится позой (роадмап V · 10 · 60).

Запись нескольких кругов (`RT_SET`, по умолчанию `carla_live20`: три круга квартала) идёт живым трактом, `label` нет нигде.
УЧИТЕЛЬ СЛОВ — только на нулевом круге: глаз продержал один живой файл ≥ 3 кадров подряд (медиана удержания), файл не
назван, с прошлого называния пройдено ≥ 30 м — сказано одно слово из списка (каждое раз), как одно слово собеседника
(`chat.read_into_field(…, "user_message")` — совместное внимание, `ThingFloor.name_attended`). На следующих кругах каждый кадр,
где глаз держит файл, судится истиной позы против ВСЕХ удержанных взглядов нулевого круга (поза ≤ 3 м, курс ≤ 30°,
направление в голове ≤ 7° — истина прежнего `record_things`): рядом с взглядом на НАЗВАННЫЙ файл — его слово; только с
неназванными — «знакомое»; ни с чем — «новое». Что говорит рот — `ThingFloor.looking_at` на этом кадре.

Бары (пре-рег. 09-22): R1 — на нулевом круге после называния рот говорит слово файла на ≥ 90% следующих взглядов, пока глаз
держит тот же файл (непрерывность) · R2 — на следующих кругах на взглядах в названное своё слово звучит чаще чужого (бар
ступени 10). Рядом без бара: молчание на названном, что знакомость сказала бы без своих ворот (самое знакомое слово — своё
ли), и сколько раз рот называет знакомое неназванное и новое (ложное имя). Мерено 09-22 на `carla_live20`: R1 145 из 149
(97%), R2 своё 17 · чужое 0 · молчит 178 из 195 (второй круг — 0 из 64); без ворот своё самое знакомое на 62 из 195;
ложных имён 5 из 1277.

    RT_SET=carla_live20 PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/name_laps_probe.py      (~5 мин ⊕ рот на слова)
"""
import os
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("RT_SET", "carla_live20")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
from utils.recording import POSE_COLS, open_set  # noqa: E402

#: слова учителя — простые существительные, каждое на одну вещь
WORDS = ("дом", "сад", "лес", "мост", "угол", "двор", "куст", "столб", "забор", "окно", "дверь", "крыша", "фонарь",
         "стена", "арка", "башня", "клён", "липа", "пруд", "холм")
HOLD = 3                 # кадров удержания одного файла, прежде чем учитель скажет слово (медиана удержания на записи)
SPACING_M = 30.0         # пути между называниями — названные вещи не соседи друг другу
NEAR_M, NEAR_YAW_DEG, NEAR_RAD = 3.0, 30.0, np.radians(7.0)    # истина «та же вещь»: поза, курс, направление в голове


def main() -> int:
    rec = open_set()
    if rec is None or rec.poses is None:
        print(f"  [SKIP] no recording with poses in media/{os.environ['RT_SET']}")
        return 1
    import process.chat as chat
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.tick(5)
    rt._parvo_owns_scan = True
    times = rec.t[:rec.n] if rec.t is not None else np.arange(rec.n) * rec.dt
    P = rec.poses
    ix, iy, iyaw, ilap = (POSE_COLS.index(c) for c in ("x", "y", "yaw", "lap"))
    named: dict = {}              # файл → слово
    lap0 = []                     # (x, y, курс°, направление x, y, файл) каждого удержанного взгляда нулевого круга
    cont: dict = {}               # файл → что рот говорил на следующих взглядах, пока глаз его держал
    judged = []                   # (круг, истина, слово истины, что сказал рот, самое знакомое без ворот, его знакомость, своя)
    run_w, run_n, last_xy, path = None, 0, None, 0.0
    t0 = time.time()
    print(f"{rec.name}: {rec.n} кадров · шаг {rec.dt:.4f} с", flush=True)
    for i in range(rec.n):
        fk = rec.feed_kwargs(i)
        vs = getattr(rt, "_video_stream", None)
        if vs is not None:
            rec.drive(vs.body, i)
        rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], frame_wide=fk["frame_wide"],
                            depth_law=fk["law"], dt=rec.dt, parvo=True)
        rt.live(float(times[i] - times[i - 1]) if i else 0.0)
        x, y, yaw, lap = float(P[i, ix]), float(P[i, iy]), float(P[i, iyaw]), int(P[i, ilap])
        if last_xy is not None:
            path += float(np.hypot(x - last_xy[0], y - last_xy[1]))
        last_xy = (x, y)
        w = rt._gaze_hold["well"]
        t = rt.thing._things
        run_n = run_n + 1 if (w is not None and w == run_w) else (1 if w is not None else 0)
        run_w = w
        if i % 400 == 0:
            print(f"  кадр {i}/{rec.n} · {time.time() - t0:.0f} с", flush=True)
        if w is None or t is None:
            continue
        ax, ay = float(t.where[w, 0]), float(t.where[w, 1])
        said = rt.thing.looking_at()
        if lap == 0:
            lap0.append((x, y, yaw, ax, ay, int(w)))
            if w in named:
                cont[w].append(said)
            elif run_n >= HOLD and len(named) < len(WORDS) and path >= SPACING_M and rt.thing._attended() == w:
                word = WORDS[len(named)]
                chat.read_into_field(rt, word, "user_message")
                named[w], cont[w], path = word, [], 0.0
                print(f"  круг 0, кадр {i}: t{w} назван «{word}» · шестерёнка {rt.thing.thing_word(f't{w}')} · "
                      f"направление ({np.degrees(ax):+.1f}°, {np.degrees(ay):+.1f}°)", flush=True)
            continue
        L0 = np.array(lap0)
        near = ((np.hypot(L0[:, 0] - x, L0[:, 1] - y) <= NEAR_M)
                & (np.abs((L0[:, 2] - yaw + 180.0) % 360.0 - 180.0) < NEAR_YAW_DEG))
        dd = np.hypot(L0[:, 3] - ax, L0[:, 4] - ay)
        near &= dd <= NEAR_RAD
        kind, truth = "new", None
        if near.any():
            kind = "known"
            nm = [(float(dd[k]), named[int(L0[k, 5])]) for k in np.flatnonzero(near) if int(L0[k, 5]) in named]
            if nm:
                kind, truth = "named", min(nm)[1]
        fam = rt.thing._familiar()
        fams = {}
        if fam.words:
            a = fam._active(rt._gaze_hold["view"], learn=False)
            fams = {wd: float(1.0 - b[a].mean()) for wd, b in fam.words.items()}
        top = max(fams, key=fams.get) if fams else None
        judged.append((lap, kind, truth, said, top, fams.get(top, 0.0), fams.get(truth, 0.0) if truth else 0.0))
    out = os.path.join(tempfile.gettempdir(), f"baddle_name_laps_{rec.name}_{os.getpid()}.npy")
    np.save(out, np.array(judged, dtype=object), allow_pickle=True)
    print(f"сырьё: {out} · стенка {time.time() - t0:.0f} с")
    return 0 if report(named, cont, judged, rt.thing._familiar()) else 1


def report(named: dict, cont: dict, judged: list, fam) -> bool:
    print("=" * 100)
    print(f"названо на нулевом круге: {len(named)} · знакомость: слов {len(fam.words)}, прожито видов {fam._n}, норма "
          f"подтверждённого {'прожита' if fam._sure.lived else 'не прожита'}")
    tot = sum(len(v) for v in cont.values())
    hit = sum(sum(1 for s in v if s == named[w]) for w, v in cont.items())
    r1 = tot > 0 and hit >= 0.9 * tot
    print(f"   [{'PASS' if r1 else 'FAIL'}] R1 непрерывность на нулевом круге: {hit} из {tot} следующих взглядов "
          f"({hit / max(1, tot):.0%}, бар ≥ 90%) — " + ", ".join(
              f"{named[w]} {sum(1 for s in v if s == named[w])}/{len(v)}" for w, v in cont.items()))
    rows = [j for j in judged if j[1] == "named"]
    own = sum(1 for j in rows if j[3] == j[2])
    foreign = sum(1 for j in rows if j[3] is not None and j[3] != j[2])
    r2 = own > foreign
    print(f"   [{'PASS' if r2 else 'FAIL'}] R2 на следующих кругах, взгляды в названное: {len(rows)} → своё {own} · чужое "
          f"{foreign} · молчит {len(rows) - own - foreign} (бар: своё > чужого)")
    for L in sorted({j[0] for j in rows}):
        rl = [j for j in rows if j[0] == L]
        o = sum(1 for j in rl if j[3] == j[2])
        f = sum(1 for j in rl if j[3] is not None and j[3] != j[2])
        print(f"      круг {L}: {len(rl)} → своё {o} · чужое {f} · молчит {len(rl) - o - f}")
    by_word: dict = {}
    for j in rows:
        by_word.setdefault(j[2], []).append(j[3])
    print("      по словам (своё/чужое/молчит): " + ", ".join(
        f"{wd} {sum(1 for s in v if s == wd)}/{sum(1 for s in v if s is not None and s != wd)}/"
        f"{sum(1 for s in v if s is None)}" for wd, v in sorted(by_word.items())))
    if rows:
        print(f"      без ворот знакомости самое знакомое слово — своё на {sum(1 for j in rows if j[4] == j[2])} из {len(rows)}; "
              f"знакомость своему p50 {np.median([j[6] for j in rows]):.3f} · самому знакомому p50 "
              f"{np.median([j[5] for j in rows]):.3f}")
    for kind, name in (("known", "знакомое неназванное"), ("new", "новое")):
        rk = [j for j in judged if j[1] == kind]
        spoke = sum(1 for j in rk if j[3] is not None)
        print(f"   {name}: {len(rk)} взглядов · рот называет словом {spoke} ({spoke / max(1, len(rk)):.0%}) — ложное имя")
    print("=" * 100)
    return r1 and r2


if __name__ == "__main__":
    sys.exit(main())
