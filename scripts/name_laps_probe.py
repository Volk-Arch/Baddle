"""name_laps_probe — НАЗВАННОЕ НА ПРОШЛОМ КРУГЕ НАЗВАНО СВОИМ СЛОВОМ, В ЛЮБОЙ ЕГО ФОРМЕ: зрение ⊕ звук ⊕ мысль разом
(роадмап V · 10 · 60 · VI · 39).

Запись кругов (`RT_SET`, по умолчанию `carla_live2048`: два круга квартала) идёт живым трактом, `label` нет нигде. УЧИТЕЛЬ
ГОВОРИТ, а не пишет: слово звучит ртом piper и входит УХОМ (сегменты, своё узнавание, учитель меток — транскрипт сказанного,
`LearnedHearing.listen`), дальше речью в поле (`chat.read_into_field`; одно слово, пока глаз держит живой файл, — совместное
внимание, `ThingFloor.name_attended`). У каждого слова четыре формы. На нулевом круге: глаз продержал один живой файл ≥ 3 кадров
подряд, файл не назван, с прошлого называния пройдено ≥ 30 м — звучит ПЕРВАЯ форма; глаз держит тот же файл ещё ≥ 3 кадров —
звучит ВТОРАЯ (мир свидетельствует непрерывностью файла). На первом круге каждый кадр, где глаз держит файл, судится истиной
позы против всех удержанных взглядов нулевого круга (поза ≤ 3 м, курс ≤ 30°, направление в голове ≤ 7°): рядом с названным —
его слово, только с неназванными — «знакомое», ни с чем — «новое»; первый взгляд в названное на первом круге учитель отвечает
ТРЕТЬЕЙ формой. Четвёртая не звучит никогда — её в конце читает поле одним звуком. Что говорит
рот — `ThingFloor.looking_at`; своё — любая форма своего слова. Мысль идёт сама всё это время (миги мира). `NL_NIGHT=1` — между
нулевым и первым кругом тело спит (`run_rem_cycle`: индекс гиппокампа проигрывается коре — тождества и имена, 10-05).

Бары: R1 (пре-рег. 09-22) — на нулевом круге после называния рот говорит своё слово на ≥ 90% следующих взглядов, пока глаз
держит тот же файл · R2 (пре-рег. 09-22) — на следующем круге во взглядах в названное своё слово звучит чаще чужого. Пре-рег.
10-04 (`scratchpad/q1004f/PLAN.md`, до прогона): F2 — форма первого круга легла в имя нулевого в ≥ 0.6 случаев · F3 —
неслышанная форма читается к имени своего слова с точностью ≥ 0.8 · ложных имён ≤ 1% · мысль ходит (шагов > 0), тема — голосом
имён; после первого прогона, до второго: F2′ — вторая форма тому же держимому файлу легла в имя первой в ≥ 0.9 случаев. Мерено 09-22 на `carla_live20` (до волн, слово — текстом): R1 145 из 149, R2 своё 17 · чужое 0 · молчит 178 из 195.

    RT_SET=carla_live2048 PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/name_laps_probe.py      (~5 мин ⊕ рот на слова)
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
os.environ.setdefault("RT_SET", "carla_live2048")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from house.determinism import pin  # noqa: E402

pin()
from world.record import POSE_COLS, open_set  # noqa: E402

#: слова учителя — существительные, каждое на одну вещь; четыре формы: называние на нулевом круге · тому же файлу, пока глаз
#:   его ещё держит · первый взгляд на первом круге · не звучит никогда
FORMS = {"дом": ("дом", "дома", "дому", "домом"), "сад": ("сад", "сада", "саду", "садом"),
         "лес": ("лес", "леса", "лесу", "лесом"), "мост": ("мост", "моста", "мосту", "мостом"),
         "угол": ("угол", "угла", "углу", "углом"), "двор": ("двор", "двора", "двору", "двором"),
         "куст": ("куст", "куста", "кусту", "кустом"), "столб": ("столб", "столба", "столбу", "столбом"),
         "забор": ("забор", "забора", "забору", "забором"), "окно": ("окно", "окна", "окну", "окном"),
         "дверь": ("дверь", "двери", "дверям", "дверью"), "крыша": ("крыша", "крыши", "крыше", "крышей"),
         "фонарь": ("фонарь", "фонаря", "фонарю", "фонарём"), "стена": ("стена", "стены", "стене", "стеной"),
         "арка": ("арка", "арки", "арке", "аркой"), "башня": ("башня", "башни", "башне", "башней"),
         "клён": ("клён", "клёна", "клёну", "клёном"), "липа": ("липа", "липы", "липе", "липой"),
         "пруд": ("пруд", "пруда", "пруду", "прудом"), "холм": ("холм", "холма", "холму", "холмом")}
WORDS = tuple(FORMS)
LEMMA = {f: lm for lm, fs in FORMS.items() for f in fs}          # судья — и только судья — знает, чья форма
HOLD = 3                 # кадров удержания одного файла, прежде чем учитель скажет слово (медиана удержания на записи)
SPACING_M = 30.0         # пути между называниями — названные вещи не соседи друг другу
NEAR_M, NEAR_YAW_DEG, NEAR_RAD = 3.0, 30.0, np.radians(7.0)    # истина «та же вещь»: поза, курс, направление в голове


def speak(rt, chat, word: str) -> str:
    """Учитель ГОВОРИТ: рот piper → звук → ухо (сегменты, своё узнавание; учитель меток — транскрипт сказанного) → речью в
    поле. → что ухо услышало."""
    from speech.mouth import synthesize
    _sr, wav = synthesize(word)
    heard = rt.ear.hearing.listen(np.asarray(wav, dtype=float), teacher=lambda _w: word)["text"]
    if heard:
        chat.read_into_field(rt, heard, "user_message")
    return heard


def main() -> int:
    rec = open_set()
    if rec is None or rec.poses is None:
        print(f"  [SKIP] no recording with poses in media/{os.environ['RT_SET']}")
        return 1
    import speech.conversation as chat
    from house.runtime import Runtime
    from house.laws import MERGE_K
    from house.laws import OUT_OF_ORDINARY
    rt = Runtime(auto_load=False)
    rt.llm_gateway.config.api_url = ""                    # рот-язык не зовётся: судится поле, мысль и называние
    import queue
    heard_out = queue.Queue()
    rt._event_subscribers.append(heard_out)               # мысль слышится снаружи — как её слышит интерфейс
    rt.tick(5)
    rt._parvo_owns_scan = True
    bc = rt.substrate.belief_core
    thought = [0]

    def listen_out():
        while not heard_out.empty():
            e = heard_out.get()
            if e.get("kind") == "settled":
                thought[0] += int(e["steps"])
    times = rec.t[:rec.n] if rec.t is not None else np.arange(rec.n) * rec.dt
    P = rec.poses
    ix, iy, iyaw, ilap = (POSE_COLS.index(c) for c in ("x", "y", "yaw", "lap"))
    named: dict = {}              # файл → слово (лемма)
    name0: dict = {}              # слово → имя, легшее при нулевом круге
    lap0 = []                     # (x, y, курс°, направление x, y, файл) каждого удержанного взгляда нулевого круга
    cont: dict = {}               # файл → что рот говорил на следующих взглядах, пока глаз его держал
    judged = []                   # (круг, истина, слово истины, лемма сказанного, лемма самого знакомого, его знакомость)
    retaught: dict = {}           # слово → (что рот сказал ДО формы первого круга, легла ли она в имя нулевого, куда легла)
    held2: dict = {}              # файл → кадров, что глаз держит его после называния; вторая форма звучит на HOLD-м
    second: dict = {}             # слово → легла ли вторая форма (тому же файлу) в имя первой
    run_w, run_n, last_xy, path = None, 0, None, 0.0
    night = os.environ.get("NL_NIGHT") == "1"                # спит ли тело между кругами
    slept = None
    t0 = time.time()
    print(f"{rec.name}: {rec.n} кадров · шаг {rec.dt:.4f} с", flush=True)
    for i in range(rec.n):
        fk = rec.feed_kwargs(i)
        vs = getattr(rt, "_video_stream", None)
        if vs is not None:
            rec.drive(vs.body, i)
        rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"],
                            depth_law=fk["law"], dt=rec.dt, parvo=True)
        rt.live(float(times[i] - times[i - 1]) if i else 0.0)
        x, y, yaw, lap = float(P[i, ix]), float(P[i, iy]), float(P[i, iyaw]), int(P[i, ilap])
        if night and lap >= 1 and slept is None:
            from memory.night import run_rem_cycle
            with rt._core:
                slept = run_rem_cycle(rt.substrate, runtime=rt)
            print(f"  ночь перед кругом 1: {slept.get('replay')} · гиппокамп {slept.get('hippocampus')}", flush=True)
        if last_xy is not None:
            path += float(np.hypot(x - last_xy[0], y - last_xy[1]))
        last_xy = (x, y)
        w = rt.gaze.hold["well"]
        t = rt.thing._things
        run_n = run_n + 1 if (w is not None and w == run_w) else (1 if w is not None else 0)
        run_w = w
        listen_out()
        if i % 400 == 0:
            print(f"  кадр {i}/{rec.n} · {time.time() - t0:.0f} с · мысль {thought[0]} шагов", flush=True)
        if w is None or t is None:
            continue
        ax, ay = float(t.where[w, 0]), float(t.where[w, 1])
        said = rt.thing.looking_at()[0]
        if lap == 0:
            lap0.append((x, y, yaw, ax, ay, int(w)))
            if w in named:
                cont[w].append(LEMMA.get(said))
                word = named[w]
                held2[w] = held2.get(w, 0) + (1 if run_n > 1 else 0)
                if word not in second and held2[w] >= HOLD and rt.thing._attended() == w:
                    heard = speak(rt, chat, FORMS[word][1])
                    m = bc.word_at(rt.ear.wave(FORMS[word][1]))
                    lex = bc.lexeme_of(m) if m is not None else None
                    second[word] = lex is not None and lex == name0.get(word)
                    print(f"  круг 0, кадр {i}: t{w} ещё держится — «{FORMS[word][1]}» (ухо: «{heard}») → имя {lex} "
                          f"(имя первой {name0.get(word)})", flush=True)
            elif run_n >= HOLD and len(named) < len(WORDS) and path >= SPACING_M and rt.thing._attended() == w:
                word = WORDS[len(named)]
                heard = speak(rt, chat, FORMS[word][0])
                named[w], cont[w], path = word, [], 0.0
                name0[word] = rt.thing.thing_word(f"t{w}")[0]
                print(f"  круг 0, кадр {i}: t{w} назван «{FORMS[word][0]}» (ухо: «{heard}») · имя {name0[word]} · "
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
        if kind == "named" and truth not in retaught:
            before = LEMMA.get(said)
            # два свидетеля до второй формы: к какому имени она выступает звуком (бар слияния) и чьей памяти знаком вид
            snd = bc.lexeme_read(rt.ear.wave(FORMS[truth][2]), sigma_k=MERGE_K)[0]
            seen = rt.gaze.hold["name"]
            heard = speak(rt, chat, FORMS[truth][2])
            m = bc.word_at(rt.ear.wave(FORMS[truth][2]))
            lex = bc.lexeme_of(m) if m is not None else None
            retaught[truth] = (before, lex is not None and lex == name0.get(truth), lex)
            print(f"  круг {lap}, кадр {i}: «{truth}» — рот до второй формы «{said}»; звук → «{bc.label(snd) if snd else '—'}», "
                  f"вид → «{bc.label(seen) if seen else '—'}»; учитель «{FORMS[truth][2]}» (ухо: «{heard}») → имя {lex} "
                  f"(имя первой {name0.get(truth)})", flush=True)
            continue
        fam = rt.thing._familiar()
        top, topf, _u = fam.recognise(fam.cells(rt.gaze.hold["view"]), float("-inf"))   # кора без глубины покоя
        judged.append((lap, kind, truth, LEMMA.get(said), LEMMA.get(bc.label(top)) if top else None, topf))
    # третья форма не звучала никогда: поле читает её одним звуком к имени
    f3 = []
    for word in set(named.values()):
        nm, sc = bc.lexeme_read(rt.ear.wave(FORMS[word][3]), sigma_k=OUT_OF_ORDINARY)
        f3.append((word, FORMS[word][3], LEMMA.get(bc.label(nm)) if nm else None, sc))
    out = os.path.join(tempfile.gettempdir(), f"baddle_name_laps_{rec.name}_{os.getpid()}.npy")
    np.save(out, np.array(judged, dtype=object), allow_pickle=True)
    print(f"сырьё: {out} · стенка {time.time() - t0:.0f} с")
    listen_out()
    return 0 if report(rt, named, cont, judged, retaught, f3, second, thought[0]) else 1


def report(rt, named: dict, cont: dict, judged: list, retaught: dict, f3: list, second: dict, steps: int) -> bool:
    bc = rt.substrate.belief_core
    fam = rt.thing._familiar()
    print("=" * 100)
    print(f"названо на нулевом круге: {len(named)} · имён в поле {len(bc.to_dict()['names'])} · тождеств коры {fam.n_units}, "
          f"прожито видов {fam._n} · эпизодов вещей в индексе {len(rt.substrate.hippocampus.of('thing'))} · "
          f"порог рта {rt.mouth.bar():.3f} (исходов: правых {len(rt.mouth.right)}, неправых {len(rt.mouth.wrong)})")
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
    print(f"   [{'PASS' if r2 else 'FAIL'}] R2 на следующем круге, взгляды в названное: {len(rows)} → своё (любая форма) {own} · "
          f"чужое {foreign} · молчит {len(rows) - own - foreign} (бар: своё > чужого)")
    by_word: dict = {}
    for j in rows:
        by_word.setdefault(j[2], []).append(j[3])
    print("      по словам (своё/чужое/молчит): " + ", ".join(
        f"{wd} {sum(1 for s in v if s == wd)}/{sum(1 for s in v if s is not None and s != wd)}/"
        f"{sum(1 for s in v if s is None)}" for wd, v in sorted(by_word.items())))
    if rows:
        print(f"      кора без глубины покоя (имя самого знакомого тождества) — своё на {sum(1 for j in rows if j[4] == j[2])} "
              f"из {len(rows)}; знакомость p50 {np.median([j[5] for j in rows]):.3f}")
    j2 = sum(1 for v in second.values() if v)
    f2p = bool(second) and j2 >= 0.9 * len(second)
    print(f"   [{'PASS' if f2p else 'FAIL'}] F2′ вторая форма тому же держимому файлу легла в имя первой: {j2} из {len(second)} "
          f"(бар ≥ 0.9)")
    joined = sum(1 for v in retaught.values() if v[1])
    f2 = bool(retaught) and joined >= 0.6 * len(retaught)
    print(f"   [{'PASS' if f2 else 'FAIL'}] F2 форма первого круга легла в имя нулевого: {joined} из {len(retaught)} (бар ≥ 0.6) · "
          f"рот до неё назвал своё {sum(1 for w, v in retaught.items() if v[0] == w)} из {len(retaught)}")
    ans = [r for r in f3 if r[2] is not None]
    good = sum(1 for r in ans if r[2] == r[0])
    f3ok = bool(ans) and good >= 0.8 * len(ans)
    print(f"   [{'PASS' if f3ok else 'FAIL'}] F3 неслышанная форма одним звуком: ответил {len(ans)} из {len(f3)} · своё {good} "
          f"(точность {good / max(1, len(ans)):.2f}, бар ≥ 0.8; полнота {good / max(1, len(f3)):.2f}) — " +
          ", ".join(f"{f}→{a or '—'}" for _w, f, a, _s in sorted(f3)))
    false_n = 0
    looks = 0
    for kind, name in (("known", "знакомое неназванное"), ("new", "новое")):
        rk = [j for j in judged if j[1] == kind]
        spoke = sum(1 for j in rk if j[3] is not None)
        false_n += spoke
        looks += len(rk)
        print(f"   {name}: {len(rk)} взглядов · рот называет словом {spoke} ({spoke / max(1, len(rk)):.0%}) — ложное имя")
    fz = false_n <= 0.01 * max(1, looks)
    print(f"   [{'PASS' if fz else 'FAIL'}] ложных имён {false_n} из {looks} (бар ≤ 1%)")
    walk = steps > 0
    print(f"   [{'PASS' if walk else 'FAIL'}] мысль шла сама: {steps} шагов в закрытых боях · тема «{', '.join(rt._theme[:8])}»")
    print("=" * 100)
    return r1 and r2 and f2p and f2 and f3ok and fz and walk


if __name__ == "__main__":
    sys.exit(main())
