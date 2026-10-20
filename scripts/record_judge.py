"""record_judge — один проход записи судит многое. Режимы через запятую; names ⊕ lived одной записи — ОДИН проход, прочие —
свой; проходы порознь — дочерними процессами по очереди. «·» — печать без бара; код выхода — число непрошедших баров.
  names  — учитель на круге 0 называет вещь под глазом (раз на 30 м пути); истина — ЛИНИЯ ВЗГЛЯДА называния (глаз в 3 м от
           луча, до 30 м позади якоря, курс и высота взгляда в 7°), не хранилища органа. R1 слово держится на взгляде, в
           который сказано (≥ 90% слов) · мощность R2 ≥ 10 эпизодов · ≥ 50 м · R2 на круге 1 своё > чужого по эпизодам и по
           метрам позы · F2′ вторая форма тому же взгляду (фиксации называния) в имя первой ≥ 0.9 · F2 форма круга 1 в имя
           круга 0 ≥ 0.6 · F3 неслышанная форма, точность ≥ 0.8 · ложных имён ≤ 1% метров без истины · мысль шла (шагов > 0);
           учитель ждёт взгляд — фиксацию глаза (саккады считает судья копией скачка `Gaze.now`), не хранилище органа;
           свидетель каждого решения тождества вещи (`meet` популяции вещей) — печать (контекст: клетка места · нет,
           вспомнено издалека). Запись carla_live2048, NL_NIGHT=1 — навязанная ночь между кругами (`NIGHT_S`); нужен
           рот piper; names ⊕ lived одной записи — один проход
  places — пере-рег. 10-15, клетки места: круг 1 → ночь → связка → загрузка → круг 2: из видов круга 2 с клеткой круга 1
           рядом (3 м · 30°) узнанная клетка рождена в 3 м и 30° ≥ 85%, чужая ≤ 5% · стоя ≥ 1 с видов ≤ ⌈пройдено⌉, смен
           клетки ≤ видов (оба круга) · круг 2: «знакомое» ≥ 50% видов — не судится, предмет снят: знакомость места
           градуирована (печать — медиана и доля выше ½) (carla_live2048)
  lived  — судья Ⓓ `lived_judge_probe.judge_d`: ⓪ одни часы ≥ 99% · ① чтение поворота < фовеи · ② курс ±5% · ③ полосы
           масштаба ±8% · ④ объяснено на ходу ≥ 0.60 (S7 двух глаз) · ⑤ файл живёт дольше метки — не судится, предмет снят (10-15) ·
           ⑥ петля · ⑦ что впереди (клетками места, пере-рег. 10-15) · виды места по кругам — печать (carla_live2048)
  arcs   — дуга рук по истине карты (media/<запись>/arcs.npz), первый круг и дальше порознь: ① в изгибах не короче прямой
           в ≥ 80% и медиана ≥ 0.8 учителя · ② на прямых ≥ 0.9 хода учителя в ≥ 90% (carla_ring_0919; RA_WARM=<запись>)
  tact   — стенка парво-мига по стадиям (cuda sync на границах): глаз p50 ≤ 50 мс (роадмап III; carla_pair120_1002; TC_N)
  talk   — разговор на ходу: Б1 мир шагает раз в 2 с хода · Б2 тема держит слово прежних реплик · Б3 p90 кадра к концу
           ≤ 1.5× начала · Б4 связка пишется и строго грузится (нужны язык LM Studio и рот; без pin; TD_BOOK_N)
env: RT_SET (иначе запись режима) · N_FRAMES · DRIVE_RNG · NL_NIGHT · RA_WARM · TC_N · TD_BOOK_N
usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/record_judge.py names,lived
"""
from __future__ import annotations

import contextlib
import io
import os
import pickle
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checks import NIGHT_S, NOON_S, ROOT, Bar, mouth, pin, runtime, setup_path, table  # noqa: E402

setup_path()
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np  # noqa: E402

if {m for a in sys.argv[1:] for m in a.split(",") if m} != {"talk"}:
    pin()                    # прежний судья разговора не пинил: час суток стены, cudnn по таймингам — talk живёт так же
from memory.field import THING, WORD  # noqa: E402
from world.record import POSE_COLS, open_set  # noqa: E402

#: режим → (запись по умолчанию, подача); подачей «live» (кадр ⊕ часы субстрата) режимы одной записи делят проход
#:   судьи тела — на записях, начатых с покоя (тело просыпается стоя; постоянного хода отолит не чувствует)
MODES = {"names": ("carla_live2048", "live"), "lived": ("carla_live2048", "live"),
         "places": ("carla_live2048", "places"), "arcs": ("carla_live2048", "arcs"),
         "tact": ("carla_pair120_1002", "tact"), "talk": ("tjunc0929_own", "talk")}
IX, IY, IYAW, ILAP, ISPEED, IYR = (POSE_COLS.index(c) for c in ("x", "y", "yaw", "lap", "speed", "yaw_rate"))


def quiet(f, *a):
    """Помощник судьи, который печатает сам: → (его ответ, его строки) — строки идут в таблицу без бара."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = f(*a)
    return out, [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]


def truth_of(rec, now):
    """Истина судьи на читаемом кадре: (x, y, курс°, круг) позы записи."""
    P = rec.poses
    return lambda: (float(P[now["i"], IX]), float(P[now["i"], IY]), float(P[now["i"], IYAW]), int(P[now["i"], ILAP]))


def born():
    """Свежий дом судьи записи: часы мира записи — полдень прибора (`NOON_S`; у записи суток нет)."""
    from house.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.night.entrain(NOON_S)
    return rt


def ride(rt, rec, frames, now, watch=()) -> float:
    """ОДИН ПРОХОД записи: кадр через дверь, как живьём (`replay`: тонкий такт, глаз, часы) → каждый судья смотрит. →
    стенка, с."""
    from world.sources import replay
    t0 = time.time()
    for i in frames:
        now["t"], now["i"] = float(rec.t[i]), i
        replay(rt, rec, i)
        for w in watch:
            w(i)
        if i % 400 == 0:
            print(f"  кадр {i}/{rec.n} · {time.time() - t0:.0f} с", flush=True)
    return time.time() - t0


# ── names: учитель говорит формы слова, рот судится линией взгляда называния ─────────────────────────────────────────────
#: четыре формы: называние на круге 0 · тому же взгляду, пока глаз его держит · первый взгляд на круге 1 · не звучит никогда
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
HOLD = 3                 # кадров одной фиксации, прежде чем учитель скажет слово (на обоих кругах)
SPACING_M = 30.0         # пути между называниями; подход по линии взгляда называния — до него же
#: истина «тот же взгляд»: до луча называния, за якорем по лучу; направление и высота взгляда
NEAR_M, NEAR_RAD = 3.0, np.radians(7.0)
FAR_M = 50.0             # свидетель `see()`: вещь, вырытая дальше, — издалека (печать)


def runs_of(keyed, gap: int = HOLD) -> list:
    """Подряд одна метка: `keyed` — (строка, метка | None) по порядку → [(метка, [строки])]; до `gap` строк без метки внутри
    сшиваются, другая метка рвёт."""
    out, cur, idx, holes = [], None, [], 0
    for k, t in keyed:
        if t is None:
            if cur is not None:
                holes += 1
                if holes > gap:
                    out.append((cur, idx))
                    cur, idx, holes = None, [], 0
            continue
        if t == cur:
            idx.append(k)
        else:
            if cur is not None:
                out.append((cur, idx))
            cur, idx = t, [k]
        holes = 0
    if cur is not None:
        out.append((cur, idx))
    return out


def verdict(said, X) -> str:
    """Своё — `X` звучит чаще самой частой чужой лексемы; иначе чужое, если звучит что-то; иначе молчит."""
    from collections import Counter
    c = Counter(s for s in said if s is not None)
    foreign = max((n for s, n in c.items() if s != X), default=0)
    return "own" if c[X] > foreign else ("foreign" if c else "silent")


class Names:
    """Учитель говорит слово — оно звучит полю целиком (`read_into_field`), мир ждёт, пока прозвучит; мысль слышится
    событиями. Истина — ЛИНИЯ ВЗГЛЯДА называния: референт слова — то, на чём стоял глаз, пока слово звучало (совместное
    внимание — Baldwin 1991; Yu & Smith 2012); глаз на той же линии, глядящий так же, видит то же вдоль неё (параллакс
    далёкого ∝ смещение / даль²) — подход до шага учителя есть тот же взгляд. Хранилищ органа судья не читает."""

    def __init__(self, rt, rec, now):
        import queue
        import speech.conversation as chat
        self.rt, self.rec, self.chat = rt, rec, chat
        self.heard_out = queue.Queue()
        rt.subscribe(self.heard_out)
        rt.live(1.0)
        self.bc = rt.substrate.belief_core
        self.thought = 0
        # по СЛОВУ: кадр и фиксация называния, имя круга 0, удержание второй формы, её итог, форма круга 1 и её кадр
        self.word_at, self.word_fix, self.name0, self.held2, self.second = {}, {}, {}, {}, {}
        self.retaught, self.retaught_at = {}, {}
        self.named_fix = {}                      # фиксация называния → слово, только круг 0
        self.run_fix, self.run_n, self.last_xy = None, 0, None
        self.path = 0.0                          # путь позы с последнего называния
        self.anchors = None                      # слово → якоря (x, y, курс взгляда, высота, глаз в голове) круга 0
        self.speaking = False
        self.dug, self.decisions, self.rows = {}, [], []
        self.night = os.environ.get("NL_NIGHT") == "1"
        self.slept = None
        orig, P = self.bc.meet, rec.poses

        def meet(area, *a, **kw):
            # свидетель каждого решения тождества вещи — встречи популяции вещей (`BeliefCore.meet`: начало входа вида):
            #   контекст (клетка места, где тело · нет), новая ли вещь и как далеко от места, где её рыли, вынудило ли слово
            #   учителя
            key = orig(area, *a, **kw)
            if area != THING:
                return key
            i = int(now["i"])
            xy = (float(P[i, IX]), float(P[i, IY]))
            new = key not in self.dug
            if new:
                self.dug[key] = xy
            far = None if new else float(np.hypot(xy[0] - self.dug[key][0], xy[1] - self.dug[key][1]))
            self.decisions.append((i, int(P[i, ILAP]), "клетка" if rt.place.where() is not None else "нет", new, far,
                                   self.speaking))
            return key
        self.bc.meet = meet
        # фиксация — счёт саккад глазом трекера: копия скачка, что отдаёт взгляд (`Gaze.now`), судье; у органа счёта нет
        self.fix, look = 0, rt.gaze.now

        def now_(*a, **kw):
            out = look(*a, **kw)
            self.fix += int(out[2])
            return out
        rt.gaze.now = now_

    def listen_out(self) -> None:
        while not self.heard_out.empty():
            e = self.heard_out.get()
            if e["kind"] == "settled":
                self.thought += len(e["path"])

    def speak(self, word: str) -> str:
        self.speaking = True
        self.chat.read_into_field(self.rt, word, "user_message")
        self.rt.hear_out()
        self.speaking = False
        return word

    def name_of(self, form: str):
        """Имя, в которое легла форма, — лексема её слова (слово — волна формы, узнанная средой законом тождества; только
        чтение) | None."""
        m = self.bc.recall(WORD, self.bc.project(self.rt.ear.code(form)), 0)[0]
        return self.bc.lexeme_of(m) if m is not None else None

    def frame(self, i: int) -> None:
        rt, bc, P = self.rt, self.bc, self.rec.poses
        x, y, yaw, lap = float(P[i, IX]), float(P[i, IY]), float(P[i, IYAW]), int(P[i, ILAP])
        law = self.rec.law_at(i)
        if self.night and lap >= 1 and self.slept is None:
            self.slept = rt.sleep(NIGHT_S)
            print(f"  ночь перед кругом 1 ({NIGHT_S / 3600.0:.0f} ч): давление сна {self.slept['pressure'][0]:.3f} → "
                  f"{self.slept['pressure'][1]:.3f} · узлов среды {self.slept['nodes']}", flush=True)
            self.run_fix, self.run_n, self.named_fix = None, 0, {}
        step = 0.0 if self.last_xy is None else float(np.hypot(x - self.last_xy[0], y - self.last_xy[1]))
        self.last_xy = (x, y)
        self.path += step
        eye, fix = rt.gaze.eye, self.fix
        # курс CARLA — по часовой (вправо), голова — вправо +: складываются; луч в осях позы — (cos b, sin b)
        b = np.nan if eye is None else np.radians(yaw) + (law["neck"] if "neck" in law else 0.0) + float(eye[0])
        e = np.nan if eye is None else float(eye[1])
        gx = np.nan if eye is None else float(eye[0])
        # «тот же взгляд» — истина судьи: фиксация глаза (счёт саккад взгляда), не хранилище органа; вещь, которую глаз ведёт
        #   (`driven`), — печать
        w = bc.driven(THING)
        self.run_n = self.run_n + 1 if (eye is not None and fix == self.run_fix) else (1 if eye is not None else 0)
        self.run_fix = fix
        self.listen_out()
        said = LEMMA.get(rt.thing.looking_at(rt.law)[0])
        self.rows.append((i, lap, x, y, b, e, step, said, fix, eye is not None, gx))   # до всякой речи учителя в кадре
        if lap == 0:
            if fix in self.named_fix:
                word = self.named_fix[fix]
                self.held2[word] += 1
                if self.held2[word] >= HOLD and word not in self.second:
                    heard = self.speak(FORMS[word][1])
                    lex = self.name_of(FORMS[word][1])
                    self.second[word] = lex is not None and lex == self.name0[word]
                    print(f"  круг 0, кадр {i}: взгляд {fix} держится (глаз ведёт {w}) — «{FORMS[word][1]}» (ухо «{heard}») "
                          f"→ {lex} (первой {self.name0[word]})", flush=True)
            elif self.run_n >= HOLD and len(self.word_at) < len(WORDS) and self.path >= SPACING_M:
                word = WORDS[len(self.word_at)]
                heard = self.speak(FORMS[word][0])
                self.word_at[word], self.word_fix[word], self.named_fix[fix], self.held2[word] = i, fix, word, 0
                self.name0[word] = self.name_of(FORMS[word][0])
                self.path = 0.0
                print(f"  круг 0, кадр {i}: взгляд {fix} (глаз ведёт {w}) назван «{FORMS[word][0]}» (ухо «{heard}») · имя "
                      f"{self.name0[word]}", flush=True)
            return
        if self.anchors is None:
            self.anchors = {wd: np.array([r[2:6] + (r[10],) for r in self.rows
                                          if r[1] == 0 and r[8] == self.word_fix[wd] and r[9]]).reshape(-1, 5)
                            for wd in self.word_at}
        t = self.truth(x, y, b, e)
        # учитель на круге 1 ждёт, как на круге 0: глаз держит взгляд HOLD кадров (пере-рег. 10-08 — прежде форма звучала на
        #   первом же кадре, 50 мс: рот не успевал назвать, называние картинки у человека ~600 мс — Indefrey & Levelt 2004)
        if t is not None and t not in self.retaught and self.run_n >= HOLD:
            # свидетель до формы: чьей памяти знаком вид
            seen = None if w is None else rt.thing.thing_word(w)[0]
            heard = self.speak(FORMS[t][2])
            lex = self.name_of(FORMS[t][2])
            self.retaught[t] = (said, lex is not None and lex == self.name0[t], lex)
            self.retaught_at[t] = i
            print(f"  круг {lap}, кадр {i}: «{t}» — рот до формы «{said}»; "
                  f"вид → «{bc.label(seen) if seen else '—'}»; «{FORMS[t][2]}» (ухо «{heard}») → {lex} "
                  f"(первой {self.name0[t]})", flush=True)

    def _match(self, x, y, b, e) -> "tuple | None":
        """Истина линии взгляда → (слово, якорь, расхождение курса) | None: глаз ближе `NEAR_M` к лучу называния, от шага
        учителя позади якоря до `NEAR_M` впереди, курс и высота взгляда в `NEAR_RAD`; из подошедших слов — ближайшее курсом."""
        if not np.isfinite(b) or not self.anchors:
            return None
        best = None
        for word, A in self.anchors.items():
            if not A.size:
                continue
            ux, uy = np.cos(A[:, 2]), np.sin(A[:, 2])
            dx, dy = x - A[:, 0], y - A[:, 1]
            along = dx * ux + dy * uy
            perp = np.abs(ux * dy - uy * dx)
            db = np.abs((b - A[:, 2] + np.pi) % (2.0 * np.pi) - np.pi)
            de = np.abs(e - A[:, 3])
            ok = (perp <= NEAR_M) & (along >= -SPACING_M) & (along <= NEAR_M) & (db <= NEAR_RAD) & (de <= NEAR_RAD)
            if ok.any():
                j = int(np.flatnonzero(ok)[np.argmin(db[ok])])
                if best is None or db[j] < best[2]:
                    best = (word, j, float(db[j]))
        return best

    def truth(self, x, y, b, e) -> "str | None":
        m = self._match(x, y, b, e)
        return None if m is None else m[0]

    def bars(self) -> list:
        rt, bc, rows = self.rt, self.bc, self.rows
        word_at, retaught, second = self.word_at, self.retaught, self.second
        # четвёртая форма не звучала никогда: организм СЛЫШИТ её вне сцены, и ответ — его выход: имя, чьё присутствие в
        #   держимом мыслью поднялось на звук сильнее всех (вызванный ответ: держимое до и после звука; мысль блуждает и без
        #   звука). Порядок — порядок называния: ухо кодирует несказанное, привыкая к своему голосу, и код формы зависит от
        #   прочих (⊗ порядок `set` — хэш-сид процесса). Перед каждой формой мир живёт, пока вход слова или вещи держит
        #   среду (`driven`): форма, услышанная, пока глаз ведёт вещь, — это называние совместным вниманием, не чтение (⊗ 10-20:
        #   «углом» → «дом»{«домом»} — форма легла в имя вещи под глазом); не смолк за минуту мира — чтение не судится. ⊗ 10-18 чтение сразу за словом учителя (контекст
        #   его имени) · ⊗ 10-19 чтение законом тождества вне сцены (`lexeme_of_sound` — ветка, которой жил лишь судья)
        dt = float(self.rec.t[1] - self.rec.t[0])

        def quiet_down() -> float:
            q = 0.0
            while (bc.driven(WORD) is not None or bc.driven(THING) is not None) and q < 60.0:
                rt.live(dt)
                q += dt
            return q

        def names_held() -> dict:
            return {k: x for k, x in bc.window() if str(k).startswith("имя:")}

        quiet, silent, f3 = 0.0, True, []
        for word in word_at:
            quiet = max(quiet, quiet_down())
            silent = silent and bc.driven(WORD) is None and bc.driven(THING) is None
            before = names_held()
            self.speak(FORMS[word][3])
            after = names_held()
            rise = {k: x - (before[k] if k in before else 0.0) for k, x in after.items()}
            nm = max(rise, key=rise.get) if rise and max(rise.values()) > 0.0 else None
            forms = ([bc.label(bc._key_at[int(r)]) for r in (bc.C[bc._row[nm]] > 0).nonzero().flatten().tolist()]
                     if nm else [])
            f3.append((word, FORMS[word][3], LEMMA.get(bc.label(nm)) if nm else None, "/".join(f for f in forms if f)))
        stem = os.path.join(tempfile.gettempdir(), f"baddle_record_judge_names_{self.rec.name}_{os.getpid()}")
        np.save(stem + "_rows.npy", np.array(rows, dtype=object), allow_pickle=True)
        np.save(stem + "_see.npy", np.array(self.decisions, dtype=object), allow_pickle=True)
        self.listen_out()
        things = sum(1 for k in bc._row if str(k).startswith("вещь:"))
        B = [Bar("названо · имён · вещей среды · взглядов",
                 f"{len(word_at)} · {sum(1 for k in bc._row if str(k).startswith('имя:'))} · {things} · "
                 f"{sum(1 for r in rows if r[9])} · сырьё {stem}_rows.npy · {stem}_see.npy", "", None)]
        L1 = [k for k, r in enumerate(rows) if r[1] >= 1]
        M = {k: self._match(*rows[k][2:6]) for k in L1}
        T = {k: None if M[k] is None else M[k][0] for k in L1}
        anchors = {} if self.anchors is None else self.anchors
        B.append(Bar("   якорей по словам (строк фиксации называния с глазом)",
                     ", ".join(f"{wd} {anchors[wd].shape[0] if wd in anchors else '—'}" for wd in word_at) or "—", "", None))
        # знак глаза в курсе: якорь вне оси держит истину лишь при верном знаке
        five = np.radians(5.0)
        off = [wd for wd, A in anchors.items() if A.size and bool((np.abs(A[:, 4]) > five).any())]
        m_off = sum(1 for k in L1 if M[k] is not None and abs(float(anchors[M[k][0]][M[k][1], 4])) > five)
        B.append(Bar("   якоря вне оси |глаз| > 5°: слов · совпадений круга 1 вне оси", f"{len(off)} · {m_off}", "", None))
        # R1: слово держится на взгляде, в который сказано — кадры той же фиксации после слова, приговор как у эпизода
        r1 = {wd: [r[7] for r in rows if r[1] == 0 and r[8] == self.word_fix[wd] and r[0] > word_at[wd]] for wd in word_at}
        r1 = {wd: s for wd, s in r1.items() if s}
        own1 = [wd for wd, s in r1.items() if verdict(s, wd) == "own"]
        fo, ft = sum(sum(1 for s in v if s == wd) for wd, v in r1.items()), sum(len(v) for v in r1.values())
        B.append(Bar("R1 круг 0: слово держится на взгляде, в который сказано",
                     f"слов {len(own1)} из {len(r1)} · кадров {fo}/{ft} — " + ", ".join(
                         f"{wd} {sum(1 for s in v if s == wd)}/{len(v)}" for wd, v in r1.items())
                     + (f" · без строк: {', '.join(wd for wd in word_at if wd not in r1)}" if len(r1) < len(word_at) else ""),
                     "≥ 90% слов", bool(r1) and len(own1) >= 0.9 * len(r1)))
        # R2: эпизоды одной истины (до HOLD строк без неё сшиваются) и метры позы — стоянка весит ~0
        eps = runs_of([(k, T[k]) for k in L1])
        vd = [verdict([rows[k][7] for k in idx], X) for X, idx in eps]
        named_m = sum(rows[k][6] for k in L1 if T[k] is not None)
        power = len(eps) >= 10 and named_m >= 50.0
        B.append(Bar("мощность R2: эпизодов · метров", f"{len(eps)} · {named_m:.0f} м (строк {sum(1 for k in L1 if T[k])})",
                     "≥ 10 · ≥ 50 м", power))
        n_own, n_for = vd.count("own"), vd.count("foreign")
        B.append(Bar("R2 круг 1, эпизоды линии взгляда: своё · чужое · молчит",
                     f"{n_own} · {n_for} · {vd.count('silent')} из {len(eps)}", "своё > чужого",
                     n_own > n_for if power else None))
        m_own = sum(rows[k][6] for k in L1 if T[k] is not None and rows[k][7] == T[k])
        m_for = sum(rows[k][6] for k in L1 if T[k] is not None and rows[k][7] not in (None, T[k]))
        B.append(Bar("R2 по метрам позы: своё · чужое · молчит",
                     f"{m_own:.1f} · {m_for:.1f} · {named_m - m_own - m_for:.1f} м", "своё > чужого",
                     m_own > m_for if power else None))

        def split(pairs) -> str:
            return f"{pairs.count('own')}/{pairs.count('foreign')}/{pairs.count('silent')}"
        by = {wd: [v for (X, _idx), v in zip(eps, vd) if X == wd] for wd in word_at}
        B.append(Bar("   по словам, эпизоды своё/чужое/молчит", ", ".join(
            f"{wd} {split(v)}" for wd, v in by.items() if v) or "—", "", None))
        after = {wd: [] for wd in self.retaught_at}
        for X, idx in eps:
            tail = [rows[k][7] for k in idx if X in after and rows[k][0] >= self.retaught_at[X]]
            if tail:
                after[X].append(verdict(tail, X))
        after = {wd: v for wd, v in after.items() if v}
        B.append(Bar("   после формы круга 1, эпизоды своё/чужое/молчит",
                     ", ".join(f"{wd} {split(v)}" for wd, v in after.items()) or "—", "", None))
        j2 = sum(1 for v in second.values() if v)
        B.append(Bar("F2′ вторая форма тому же взгляду — в имя первой", f"{j2} из {len(second)}", "≥ 0.9",
                     bool(second) and j2 >= 0.9 * len(second)))
        joined = sum(1 for v in retaught.values() if v[1])
        B.append(Bar("F2 форма круга 1 — в имя круга 0",
                     f"{joined} из {len(retaught)} · рот до неё назвал своё "
                     f"{sum(1 for wd, v in retaught.items() if v[0] == wd)}", "≥ 0.6",
                     bool(retaught) and joined >= 0.6 * len(retaught)))
        ans = [r for r in f3 if r[2] is not None]
        good = sum(1 for r in ans if r[2] == r[0])
        B.append(Bar("F3 неслышанная форма: имя, поднятое звуком",
                     f"{good / max(1, len(ans)):.2f} (ответил {len(ans)} из {len(f3)}, своё {good}, полнота "
                     f"{good / max(1, len(f3)):.2f}; тишина перед чтением {quiet:.1f} с) — "
                     + ", ".join(f"{f}→{a or '—'}" + (f"{{{s}}}" if a and a != w else "") for w, f, a, s in sorted(f3)),
                     "≥ 0.8", (bool(ans) and good >= 0.8 * len(ans)) if silent else None))
        # ложные имена: строка без истины с глазом, рот звучит X дальше шага учителя от всех якорей X
        A0 = np.array([r[2:6] for r in rows if r[1] == 0 and r[9]]).reshape(-1, 4)

        def near_anchor(k, X) -> bool:
            A = anchors[X] if X in anchors else np.zeros((0, 5))
            return bool((np.hypot(A[:, 0] - rows[k][2], A[:, 1] - rows[k][3]) <= SPACING_M).any())
        none = [k for k in L1 if rows[k][9] and T[k] is None]
        none_m = sum(rows[k][6] for k in none)
        false = [k for k in none if rows[k][7] is not None and not near_anchor(k, rows[k][7])]
        aside = [k for k in none if rows[k][7] is not None and near_anchor(k, rows[k][7])]
        false_m = sum(rows[k][6] for k in false)
        fs = set(false)
        n_feps = len(runs_of([(k, rows[k][7] if k in fs else None) for k in L1]))
        B.append(Bar("ложных имён: метров позы без истины",
                     f"{false_m:.1f} из {none_m:.0f} м ({false_m / max(none_m, 1e-9):.1%}) · кадров {len(false)} из "
                     f"{len(none)} · эпизодов {n_feps}", "≤ 1%", false_m <= 0.01 * none_m))
        B.append(Bar("   своё слово в стороне (в шаге учителя от якоря, вне линии)",
                     f"кадров {len(aside)} · {sum(rows[k][6] for k in aside):.1f} м", "", None))

        def known(k) -> bool:
            r = rows[k]
            if not A0.size:
                return False
            db = np.abs((r[4] - A0[:, 2] + np.pi) % (2.0 * np.pi) - np.pi)
            return bool(((np.hypot(A0[:, 0] - r[2], A0[:, 1] - r[3]) <= NEAR_M) & (db <= NEAR_RAD)
                         & (np.abs(r[5] - A0[:, 3]) <= NEAR_RAD)).any())
        kn = {k: known(k) for k in none}
        for flag, name in ((True, "знакомое неназванное"), (False, "новое")):
            ks = [k for k in none if kn[k] == flag]
            sp = [k for k in ks if rows[k][7] is not None]
            B.append(Bar(f"   {name}: рот называет словом", f"кадров {len(sp)} из {len(ks)} · "
                         f"{sum(rows[k][6] for k in sp):.1f} из {sum(rows[k][6] for k in ks):.0f} м", "", None))
        B.append(Bar("мысль шла сама: шагов в закрытых боях", f"{self.thought} · тема «{', '.join(rt.theme()[:8])}»",
                     "> 0", self.thought > 0))
        # свидетель встреч вещи (`meet`): где решалось, какой контекст, откуда вспомнено (сцены — клеток, читающих вид, —
        #   у места больше нет: клетка — сборка среды)
        D = self.decisions
        rec_ = [d for d in D if not d[3]]
        far = [d for d in rec_ if d[4] > FAR_M]
        B.append(Bar("свидетель встреч вещи (meet): решений · новых · вспомнено",
                     f"{len(D)} · {len(D) - len(rec_)} · {len(rec_)}", "", None))
        B.append(Bar("   контекст: клетка · нет", " · ".join(str(sum(1 for d in D if d[2] == s)) for s in ("клетка", "нет")),
                     "", None))
        B.append(Bar(f"   вспомнено издалека (> {FAR_M:.0f} м): всего · клетка/нет · словом",
                     f"{len(far)} · " + "/".join(str(sum(1 for d in far if d[2] == s)) for s in ("клетка", "нет"))
                     + f" · {sum(1 for d in far if d[5])}", "", None))
        return B


# ── lived: судья Ⓓ живого тракта на записи ───────────────────────────────────────────────────────────────────────────
class Lived:
    """Обёртки шага мира и места — `lived_judge_probe.record_steps` · `record_places`; суд — `judge_d`."""

    def __init__(self, rt, rec, now):
        from scripts.lived_judge_probe import record_places, record_steps
        self.rec = rec
        self.steps = record_steps(rt, lambda: now["t"])
        self.places = record_places(rt, truth_of(rec, now))
        self.wall = float("nan")                                   # стенка прохода — её ставит проход (`ride`)

    def bars(self) -> list:
        from scripts.lived_judge_probe import judge_d, pose_rows, report_d, report_places
        rec, wall = self.rec, self.wall
        times, p = rec.t[:rec.n], rec.poses[:rec.n]
        log = os.path.join(tempfile.gettempdir(), f"baddle_record_judge_pose_{rec.name}_{os.getpid()}.csv")
        # лог позы вида хоста (`world/carla_host`, 19 столбцов): ctr · t · x · y · курс · g_lat · рыскание · полоса (у записи
        #   нет) · ход м/с — столбец записи; прочее судье записи не нужно
        L = np.full((rec.n, 19), np.nan)
        L[:, 0], L[:, 1] = np.arange(rec.n), times
        L[:, 2:7] = p[:, [POSE_COLS.index(c) for c in ("x", "y", "yaw", "g_lat", "yaw_rate")]]
        L[:, 11] = p[:, POSE_COLS.index("speed")]
        np.savetxt(log, L, delimiter=",", fmt=["%d", "%.4f", "%.3f", "%.3f", "%.3f", "%.4f", "%.4f"] + ["%.3f"] * 4
                   + ["%.4f"] * 8)
        with open(log[:-4] + "_steps.pkl", "wb") as f:
            pickle.dump(self.steps, f)
        with open(log[:-4] + "_places.pkl", "wb") as f:
            pickle.dump(self.places, f)
        d = judge_d(self.steps, pose_rows(log))
        d["raw"] = log
        d["run"] = {"error": None, "world_s": float(times[-1] - times[0]), "wall_s": wall}
        B = lived_bars(d)
        old, _ = quiet(report_d, d)
        if old != all(b.ok is not False for b in B):                 # прибор сверяет себя с судьёй, которого повторяет
            B.append(Bar("прибор: вердикт report_d против баров", f"report_d {old}", "совпадают", False))
        return B + [Bar("места", ln, "", None) for ln in quiet(report_places, self.places)[1]]


def lived_bars(d) -> list:
    """Бары `report_d` над словарём `judge_d` — те же величины и пороги."""
    if d.get("n", 0) < 10:
        return [Bar("шагов мира с кадром", str(d.get("n", 0)), "≥ 10", False)]
    r = d.get("run") or {}
    B = [Bar("шагов мира · выброшено у аварий · поворотных · ход",
             f"{d['n']} · {d['dropped']:.0%} · {d['n_turn']} · {d['move_s']:.0f} с", "", None),
         Bar("прогон", f"мира {r.get('world_s', 0.0):.0f} с за {r.get('wall_s', 0.0):.0f} с стенки · ошибка "
             f"{r.get('error') or 'нет'} · сырьё {d.get('raw', '—')}", "", None),
         Bar("длины шагов мира", " · ".join(f"{v} с {s:.0%}" for v, s in d.get("steps_dt", [])), "", None),
         Bar("путь по скорости поворота (> 3 м/с)", " · ".join(
             f"{lo}…{hi if hi < 999 else ''}°/с {x:.3f} (n {n})" for lo, hi, n, x in d.get("bands", [])) or "—", "", None),
         Bar("путь по скорости хода", " · ".join(
             f"{lo}…{hi if hi < 999 else ''} м/с {x:.3f} (n {n})" for lo, hi, n, x in d.get("vbands", [])) or "—", "", None)]
    if d["n_turn"] < 30 or d["move_s"] < 60.0:
        return B + [Bar("мощность: шагов поворота · хода", f"{d['n_turn']} · {d['move_s']:.0f} с", "≥ 30 · ≥ 60 с", False)]
    B.append(Bar("⓪ одни часы: время шага = интервалу кадров до 1 мс", f"{d['clock_t']:.1%}", "≥ 99%", d["clock_t"] >= 0.99))
    B.append(Bar("   каналы шага против позы, поворот ≥ 10°/с",
                 f"медиана {d.get('clock_yaw', float('nan')):.3f}° (p90 {d.get('clock_yaw_p90', float('nan')):.2f}°, "
                 f"n {d.get('n_turn10', 0)})", "", None))
    B.append(Bar("① чтение поворота поля против позы",
                 f"{d['read_err']:.3f}° (p90 {d['read_p90']:.2f}°; истинный {d['true_turn']:.2f}°/шаг; невязка органа "
                 f"{d['act']:.3f}°)", f"< фовеи {d['fovea']:.2f}°", d["read_err"] < d["fovea"]))
    B.append(Bar("② курс тела против позы: наклон по секундным окнам", f"{d['heading']:.3f}", "1 ± 5%",
                 abs(d["heading"] - 1.0) <= 0.05))
    lv = d.get("level", float("nan"))
    tb = [(lo, hi, x / lv) for lo, hi, n, x in d.get("bands", []) if n >= 100]
    vb = [(lo, hi, x / lv) for lo, hi, n, x in d.get("vbands", []) if n >= 100]
    B.append(Bar("③ масштаб одинаков: полосы к уровню хода", "поворот " + " · ".join(
        f"{lo}…{hi if hi < 999 else ''}°/с {x:.3f}" for lo, hi, x in tb) + " · скорость " + " · ".join(
        f"{lo}…{hi if hi < 999 else ''} м/с {x:.3f}" for lo, hi, x in vb),
        "±8%; полоса ≥ 100 шагов; ≥ 3 полос поворота, ≥ 2 скорости",
        len(tb) >= 3 and len(vb) >= 2 and all(abs(x - 1.0) <= 0.08 for _lo, _hi, x in tb + vb)))
    B.append(Bar("   уровень пути к позе · за минуту", f"{lv:.3f} · " + (" · ".join(
        f"{b:.0f}/{g:.0f} м ({b / g:.2f})" for b, g in d["minutes"]) or "полных минут хода нет"), "", None))
    B.append(Bar("④ объяснено на ходу (всё)", f"{d['explained_moving']:.3f} ({d['explained_all']:.3f})", "≥ 0.60",
                 d["explained_moving"] >= 0.60))
    lo_ = d.get("loom")
    if lo_ is not None and lo_["read"] == lo_["read"]:
        B.append(Bar("   набегание на ходу: прочитано·набегает·p50·p90·земля",
                     f"{lo_['read']:.0%} · {lo_['nonzero']:.0%} · {lo_['p50']:.2f} · {lo_['p90']:.2f} 1/с · "
                     f"{lo_['ground_per_v']:.3f} 1/м", "", None))
    rm = d.get("rings_moving")
    if rm is not None and np.isfinite(rm).any():
        B.append(Bar("   кольца на ходу: фовея/окрестность/периферия",
                     f"{rm[0]:.3f}/{rm[1]:.3f}/{rm[2]:.3f}" + (" · по скорости " + " · ".join(
                         f"{lo}…{hi if hi < 999 else ''} м/с {x[0]:.2f}/{x[1]:.2f}/{x[2]:.2f} (n {n})"
                         for lo, hi, n, x in d.get("rings_vbands", [])) if d.get("rings_vbands") else ""), "", None))
    B.append(Bar("⑤ объектный файл живёт дольше метки осмотра", "не судится — предмет снят (10-15: вещь — присутствие в "
                 "среде, осмотр — слой торможения возврата)", "", None))
    laps = d.get("laps") or []
    if len(laps) >= 2:
        later = [lp["dug"] for lp in laps[1:]]
        B.append(Bar("⑥ петля: клеток на ≥ 2 кругах · клеток рождено за круг",
                     f"{d.get('multi')} · " + " · ".join(str(lp["dug"]) for lp in laps),
                     "≥ ¼ клеток первого; круг после первого ≤ трети клеток первого (пере-рег. 10-15)",
                     (d.get("multi") or 0) >= laps[0]["dug"] / 4.0 and all(n <= laps[0]["dug"] / 3.0 for n in later)))
        for lp in laps:
            B.append(Bar(f"   круг {lp['k']}: клеток · видов узнано прежними · невязка · путь к уровню",
                         f"{lp['cells']} · {lp['old']:.0%} · {lp['back']:.1f} м ({lp['back'] / max(lp['true'], 1e-9):.1%}) · "
                         f"{lp['body'] / max(lp['true'], 1e-9) / d['level']:.3f}", "", None))
    else:
        B.append(Bar("⑥ петля", f"полных кругов {len(laps)} — не судится", "", None))
    ah = d.get("ahead") or {}
    if ah.get("asked", 0) >= 5:
        B.append(Bar("⑦ что впереди: названа клетка следующего вида",
                     f"{ah['hit']:.0%} из {ah['asked']} узнанных видов (молчал {ah['silent']}) · случай {ah['rnd']:.1%}",
                     "> 0.3 и > 3× случая", ah["hit"] > max(0.3, 3.0 * ah["rnd"])))
    else:
        B.append(Bar("⑦ что впереди", f"узнанных видов после первого круга {ah.get('asked', 0)} — не судится", "", None))
    return B


def live_pass(rec, modes: list) -> list:
    """names ⊕ lived одним проходом: кадр ⊕ часы субстрата временем кадра."""
    out = []
    if "names" in modes and not mouth():
        out.append(("names", [Bar("names", "рта нет — пропущено", "", None)]))
        modes = [m for m in modes if m != "names"]
    if not modes:
        return out
    if rec is None:
        return out + [(m, [Bar("запись", "нет", "есть", False)]) for m in modes]
    rt = runtime() if "names" in modes else born()     # рот-язык не зовётся: судится поле, мысль и называние
    now = {"t": float("nan"), "i": 0}
    judges = {m: (Names if m == "names" else Lived)(rt, rec, now) for m in sorted(modes, key=lambda m: m != "names")}
    print(f"{rec.name}: {rec.n} кадров · шаг {np.median(np.diff(rec.t[:rec.n])):.4f} с · {'⊕'.join(modes)}", flush=True)
    wall = ride(rt, rec, range(rec.n), now, watch=[j.frame for j in judges.values() if hasattr(j, "frame")])
    for j in judges.values():
        j.wall = wall
    return out + [(m, j.bars()) for m, j in judges.items()]


# ── places: круг 1 → ночь → связка → загрузка → круг 2 ──────────────────────────────────────────────────────────────────
def place_calls(rt, now) -> list:
    """Каждый миг места (`PlaceFloor.moment`) строкой: кадр · клеток, что судья видел, до и после (сколько рождено) · клетка,
    где тело (`where`), до и после · пройдено · знакомость вида после (градуированная; None — места нет) · был ли вид
    (встреча популяции мест — `PlaceEyes`)."""
    from scripts.lived_judge_probe import PlaceEyes
    log, pl, eyes = [], rt.place, PlaceEyes(rt)
    _pm = pl.moment

    def moment(f, walked, surprise):
        n0, h0, v0 = len(eyes.num), pl.where(), eyes.views
        out = _pm(f, walked, surprise)
        wi = pl.where_am_i()
        log.append((int(now["i"]), n0, len(eyes.num), h0, pl.where(), float(walked),
                    None if wi is None else float(wi[0]), eyes.views != v0))
        return out
    pl.moment = moment
    return log


def standing(log, rec, frames, name: str) -> Bar:
    """Стоянки записи в проходе (ход < 0.05 м/с подряд ≥ 1 с её времени): часы места — ход, не часы глаза: ВИДОВ места
    не больше ⌈пройденного⌉ (ползучесть одометрии — тело), клетка, где тело, меняется лишь видом (пере-рег. после прогона
    10-15: «смен 0» спорил с часами места — вид, положенный стоя на новой земле, законно меняет клетку); пройденное — ИСТИНА
    позы записи в высотах глаза (пере-рег. 10-16: счёт хода самого органа — канал подсудимого, фантомный ход его проходил);
    счёт органа и клеток — печать."""
    sp, fr = rec.poses[:, ISPEED], list(frames)
    spans, a = [], None
    for i in fr + [None]:
        if i is not None and sp[i] < 0.05:
            a = i if a is None else a
            z = i
            continue
        if a is not None and rec.t[z] - rec.t[a] >= 1.0:
            spans.append((a, z))
        a = None
    out = []
    for a, z in spans:
        calls = [c for c in log if a <= c[0] <= z]
        before = [c for c in log if c[0] < a]
        w0 = before[-1][5] if before else (calls[0][5] if calls else 0.0)
        organ = calls[-1][5] - w0 if calls else 0.0
        xy = rec.poses[a:z + 1][:, [IX, IY]]
        true = float(np.hypot(*np.diff(xy, axis=0).T).sum()) / float(rec.law_at(a)["eye_h"])
        out.append((a, z, sum(1 for c in calls if c[7]), sum(1 for c in calls if c[3] != c[4]), true, organ,
                    sum(c[2] - c[1] for c in calls)))
    return Bar(f"{name}: стоя ≥ 1 с: видов ≤ ⌈пройдено⌉ · смен клетки ≤ видов",
               f"стоянок {len(out)} — " + (", ".join(f"{a}…{z}: видов {v} · смен {ch} · пройдено {g:.2f} (органом {o:.2f})"
                                                    f" · клеток {nb}" for a, z, v, ch, g, o, nb in out) or "—"), "в каждой",
               all(v <= int(np.ceil(g)) and ch <= v for _a, _z, v, ch, g, _o, _nb in out))


def places_pass(rec) -> list:
    """Места через ночь и связку — ПЕРЕ-РЕГ. 10-15, клетки места (ям нет): круг 1 → навязанная ночь (`NIGHT_S`) → связка →
    строгая загрузка → круг 2 с покоя. Посылка баров — 92 % и 2 % (попадание · чужая) на круге с меткой lap 1 записи
    carla_live2048. Бары: ЗРЕНИЕ ПОМНИТ — из видов круга 2, у которых рядом (3 м · 30°) родилась клетка круга 1, узнанная
    клетка рождена в 3 м и 30° от тела ≥ 85 %, чужая (узнана, рождена дальше) ≤ 5 % · стоя ≥ 1 с видов ≤ ⌈пройдено⌉, смен
    клетки ≤ видов (оба круга). «Знакомое» ≥ 50 % видов круга 2 — не судится, предмет снят (знакомость места градуирована):
    печать — медиана и доля видов выше ½. Печать: клетки и узлы среды после круга 1, ночи и загрузки."""
    from house.runtime import Runtime
    from scripts.lived_judge_probe import place_cells, record_places, report_places
    if rec is None:
        return [Bar("запись", "нет", "есть", False)]
    laps = rec.poses[:, ILAP].astype(int)
    end1 = int(np.flatnonzero(laps >= 1)[0]) if (laps >= 1).any() else rec.n // 3
    end2 = int(np.flatnonzero(laps >= 2)[0]) if (laps >= 2).any() else min(rec.n, 2 * end1)
    now = {"t": float("nan"), "i": 0}
    truth = truth_of(rec, now)
    rt = born()
    diag1 = record_places(rt, truth)
    log1 = place_calls(rt, now)
    print(f"{rec.name}: круг 1 — кадры 0…{end1}", flush=True)
    ride(rt, rec, range(0, end1), now)
    n1 = len(place_cells(rt))
    B = [Bar("после круга 1: клеток · рождено · узлов среды",
             f"{n1} · {len(diag1.true_pose)} · {int(rt.substrate.belief_core.live.sum())}", "", None)]
    summ = rt.sleep(NIGHT_S)
    B.append(Bar("ночь: давление сна · клеток · ушло клеток · узлов среды",
                 f"{summ['pressure'][0]:.3f} → {summ['pressure'][1]:.3f} · {len(place_cells(rt))} · "
                 f"{n1 - len(place_cells(rt))} · {summ['nodes']}", "", None))
    path = os.path.join(tempfile.gettempdir(), f"baddle_record_judge_places_{os.getpid()}.json")
    r = rt.save(path)
    B.append(Bar("связка", f"{r['ok']} {'' if r['ok'] else r['error']} · {os.path.getsize(path) // 1024} КБ · {path}", "",
                 None))
    rt2 = Runtime(data_path=path, auto_load=True)                 # другой процесс памяти: строгая связка
    rt2.night.entrain(NOON_S)
    cells2 = place_cells(rt2)
    B.append(Bar("загружено: клеток · узлов среды", f"{len(cells2)} · {int(rt2.substrate.belief_core.live.sum())}", "", None))
    blind = [c for c in cells2 if c not in diag1.true_pose]
    if blind:
        B.append(Bar("⚠ истина клеток после загрузки", f"без позы {len(blind)} из {len(cells2)} клеток — диагноз круга 2 слеп",
                     "", None))
    diag2 = record_places(rt2, truth, seed=diag1.true_pose)      # ключи клеток переживают связку — истина из круга 1
    log2 = place_calls(rt2, now)
    # загруженное тело — новое: просыпается стоя, и круг 2 идёт с первого кадра, где мир стоит (на ходу проснуться верно нельзя)
    s2 = end1 + int(np.flatnonzero(rec.poses[end1:end2, ISPEED] < 0.05)[0])
    print(f"  круг 2 — кадры {s2}…{end2}: тело просыпается стоя", flush=True)
    ride(rt2, rec, range(s2, end2), now)
    cls, lines = quiet(report_places, diag2)
    c = cls[1] if 1 in cls else {"hit": 0, "wrong": 0, "new": 0, "judged": 0}
    J = c["judged"]
    B += [Bar("места", ln, "", None) for ln in lines]
    B.append(Bar("ЗРЕНИЕ ПОМНИТ: круг 2 узнанная клетка рождена в 3 м и 30° · чужая",
                 f"{c['hit']} · {c['wrong']} из {J} судимых видов ({c['hit'] / max(J, 1):.0%} · {c['wrong'] / max(J, 1):.0%}; "
                 f"новое {c['new']})", "≥ 85% · ≤ 5%", J > 0 and c["hit"] >= 0.85 * J and c["wrong"] <= 0.05 * J))
    B.append(standing(log1, rec, range(0, end1), "круг 1"))
    B.append(standing(log2, rec, range(s2, end2), "круг 2"))
    fam = np.asarray([e[6] for e in log2 if e[7] and e[6] is not None], dtype=float)
    B.append(Bar("круг 2: «знакомое» — не судится, предмет снят (знакомость градуирована)",
                 f"видов {fam.size} · знакомость p50 {np.median(fam) if fam.size else float('nan'):.2f} · выше ½ "
                 f"{float((fam > 0.5).mean()) if fam.size else float('nan'):.0%}", "", None))
    return B


# ── arcs: дуга рук против истины карты ──────────────────────────────────────────────────────────────────────────────
CAP_M = 30.0


def arcs_pass(rec) -> list:
    ap = os.path.join(rec.dir, "arcs.npz") if rec is not None else "—"
    if rec is None or not os.path.exists(ap):
        return [Bar("arcs", f"нет истины карты {ap} — сперва scripts/map_truth.py (окружение CARLA)", "", None)]
    arcs = np.load(ap)
    kap, lab, junc, body = arcs["kappas"], arcs["lab"], arcs["junc"], arcs["body"]
    at = {int(i): n for n, i in enumerate(arcs["idx"])}
    bad = (lab != 1) & ~((lab == 0) & junc)                       # «ничего» внутри перекрёстка — неизвестность, не край
    free = np.minimum(np.where(bad.any(axis=2), bad.argmax(axis=2), lab.shape[2]).astype(float), CAP_M)   # кадр × дуга, м
    rt = born()
    B = []
    warm_set = os.environ.get("RA_WARM", "")
    if warm_set:
        from scripts.lived_judge_probe import forget_places
        from world.record import Recording
        warm = Recording(warm_set)
        ride(rt, warm, range(warm.n), {"t": float("nan"), "i": 0})
        forget_places(rt)                                          # мест тело не помнит; прожитое мышц и исхода остаётся
        B.append(Bar("тело прожило другую запись, память мест стёрта", f"{warm_set} ({warm.t[warm.n - 1] - warm.t[0]:.0f} с)", "", None))
    lap = rec.poses[:, ILAP]
    rows = []

    def judge(i: int) -> None:
        v = float(rec.poses[i, ISPEED])
        if i not in at or v <= 2.0 or body[at[i], 0] > 0.5:
            return
        kt = float(rec.poses[i, IYR]) / v
        hor = rt.path.horizon()
        # дуга рук — копия команды органа: руль × ответ мышцы руля (на записи руки не на руле — ответ врождённый); 1/высота
        #   глаза → 1/м у прибора
        arc = rt.acts.arc(None) / float(rec.law_at(i)["eye_h"])
        rows.append((float(lap[i]), kt, arc, at[i], float(hor)))
    print(f"{rec.name}: {rec.n} кадров · руки против истины карты", flush=True)
    ride(rt, rec, range(rec.n), {"t": float("nan"), "i": 0}, watch=[judge])
    r = np.array(rows)
    if r.shape[0] < 200:
        return B + [Bar("судимых кадров", str(r.shape[0]), "≥ 200", False)]
    F = free[r[:, 3].astype(int)]
    kt, arc = r[:, 1], r[:, 2]

    def fr(a):
        """Свободный ход по карте на дуге `a` (1/м) каждого кадра, м."""
        return np.array([np.interp(x, kap, f) for x, f in zip(a, F)])
    f0, ft, fa = fr(0.0 * kt), fr(kt), fr(arc)
    first = r[:, 0] == r[:, 0].min()
    for name, m in (("первый круг (ведёт вид)", first), ("дальше (тело как есть)", ~first)):
        tn, st = m & (f0 < CAP_M), m & (np.abs(kt) < 0.003)          # поворот карты: прямая сходит с дороги до CAP_M
        if tn.sum() < 30 or st.sum() < 30:
            B.append(Bar(name, f"поворотов {int(tn.sum())}, прямых {int(st.sum())} — мало кадров, не судится", "", None))
            continue
        own = fr(arc - np.median(arc[st]))                           # ответ изгибу — дуга против своей на прямых
        a1 = float(np.mean(own[tn] > f0[tn]))
        a1t = float(np.mean(fr(kt - np.median(kt[st]))[tn] > f0[tn]))   # учитель тем же прибором — контроль карты
        gt = float(np.mean(ft[tn] - f0[tn]))                          # прибавка хода учителя над прямой
        if a1t < 0.8 or not gt > 0.0:
            B.append(Bar(name, f"учитель тем же прибором {a1t:.0%}, его прибавка {gt:.2f} м — карта прибору на этой записи "
                         "не отвечает, не судится", "", None))
            continue
        b1 = float(np.mean(own[tn] - f0[tn]) / gt)
        s1 = float(np.mean(fa[st] >= 0.9 * ft[st]))
        B += [Bar(f"① {name}: в поворотах карты ответ руля уводит дальше прямой",
                  f"{a1:.0%} из {int(tn.sum())} (учитель {a1t:.0%})", "≥ 80%", a1 >= 0.8),
              Bar(f"① {name}: прибавка хода над прямой к учительской",
                  f"{b1:.2f} (горизонт {np.nanmedian(r[m, 4]):.0f} высот глаза)", "≥ 0.8", b1 >= 0.8),
              Bar(f"② {name}: на прямых держит ≥ 0.9 хода учителя", f"{s1:.0%} из {int(st.sum())}", "≥ 90%", s1 >= 0.9)]
    return B


# ── tact: стенка парво-мига по стадиям ──────────────────────────────────────────────────────────────────────────────
def tact_pass(rec) -> list:
    import torch
    if rec is None:
        return [Bar("запись", "нет", "есть", False)]
    N = int(os.environ.get("TC_N", 120))
    rt = born()
    T: dict = {}

    def wrap(obj, name, label):
        """Стадия под синхронизацией видеокарты на обеих границах — её время ложится туда, где потрачено; стадии нет — отказ
        вслух (молча выпавшая стадия врала бы такт)."""
        f = getattr(obj, name)

        def g(*a, **k):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = f(*a, **k)
            torch.cuda.synchronize()
            T.setdefault(label, []).append(time.perf_counter() - t0)
            return out
        setattr(obj, name, g)
    v = rt.vision
    for name, label in (("eye_frame", "раскладка (пара → октавы)"), ("see", "зрение мига (⊃ раскладка): взгляд ⊕ поле ⊕ путь ⊕ вид")):
        wrap(v, name, label)
    import house.moment as hm
    wrap(hm, "memory", "память (вещь ⊕ место)")
    wrap(rt.path, "read", "   из шага поля: путь тела")
    wrap(rt.acts, "moment", "acts.moment")
    wrap(rt.gaze, "next", "куда смотреть дальше (gaze.next)")
    times = rec.t[:rec.n]
    tot, thin, fl, fr = [], [], None, None
    for i in range(min(N, rec.n)):
        fk = rec.feed_kwargs(i)
        law = fk["law"]
        fl = np.array(rec.frames[i])
        fr = None if fk["frame_right"] is None else np.array(fk["frame_right"])
        dt = float(times[i] - times[i - 1]) if i else 0.0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rt.thin(dict(law), False, dt)
        rt.live(dt)
        thin.append(time.perf_counter() - t0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rt.see(fl, fr, dict(law), dt)
        torch.cuda.synchronize()
        tot.append(time.perf_counter() - t0)
    B = [Bar("запись · кадр · пара · кадров (первые 20 не в счёт)",
             f"{rec.name} · {None if fl is None else fl.shape} · {fr is not None} · {len(tot)}", "", None)]
    for k, vv in T.items():
        a = np.asarray(vv[20:]) * 1e3
        if a.size:
            B.append(Bar(k, f"p50 {np.median(a):.1f} мс · p90 {np.percentile(a, 90):.1f}", "", None))
    b = np.asarray(thin[20:]) * 1e3
    if b.size:
        B.append(Bar("тонкий тик ⊕ часы субстрата", f"p50 {np.median(b):.1f} мс · p90 {np.percentile(b, 90):.1f}", "", None))
    a = np.asarray(tot[20:]) * 1e3
    if not a.size:
        return B + [Bar("глаз p50: парво-миг целиком", f"кадров после 20-го {a.size}", "≤ 50 мс", False)]
    p50 = float(np.median(a))
    return B + [Bar("глаз p50: парво-миг целиком", f"{p50:.1f} мс · p90 {np.percentile(a, 90):.1f}", "≤ 50 мс", p50 <= 50.0)]


# ── talk: разговор на ходу ──────────────────────────────────────────────────────────────────────────────────────────
THREAD = ("привет! ты сейчас едешь?", "расскажи, что ты знаешь про мир Меори", "а кто такие сольники, чем они живут?",
          "что ты видишь впереди?", "почему у меори бывает большой отлив?", "о чём мы с тобой говорили?",
          "где ты сейчас едешь?", "спасибо, что ты рядом")


def talk_pass(rec) -> list:
    """Один субстрат, два потока: тело едет по записи (кадр ⊕ руль ⊕ часы субстрата), рот в это время разговаривает."""
    import threading
    from house.runtime import Runtime
    if not mouth():
        return [Bar("talk", "рта нет — пропущено", "", None)]
    rt = Runtime(auto_load=False)
    if not rt.llm_gateway.active():
        return [Bar("talk", "языка нет (LM Studio) — пропущено", "", None)]
    if rec is None:
        return [Bar("запись", "нет", "есть", False)]
    t0 = time.perf_counter()
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        n_book = rt.hear(f.read(), source="etalon:meori", max_sentences=int(os.environ.get("TD_BOOK_N", "120")))["sentences"]
    rt.hear_out()                                         # книга звучит своё время мира, прежде чем тело поедет
    B = [Bar("книга · запись", f"{n_book} предложений, рот ⊕ звучание за {time.perf_counter() - t0:.0f} с стенки · "
             f"{rec.name} {rec.n} кадров", "", None)]
    walls, stamps, stop = [], [], threading.Event()

    def drive():
        from world.sources import replay
        i = 0
        while not stop.is_set():
            a = time.perf_counter()
            replay(rt, rec, i % rec.n)                     # повтор записи — время назад: тело просыпается стоя
            walls.append(time.perf_counter() - a)
            stamps.append(time.perf_counter())
            i += 1

    th = threading.Thread(target=drive, name="drive", daemon=True)
    rt.drive_run = th                                     # часы держит езда: реплика ждёт, пока прозвучит
    th.start()
    time.sleep(5.0)                                       # тело тронулось прежде, чем заговорили
    turns, words, recall = [], set(), None
    for n, msg in enumerate(THREAD, 1):
        said = {w.strip(".,!?»«").lower() for w in msg.split() if len(w) > 3}
        a = time.perf_counter()
        n0 = len(walls)
        resp, _rid, _lines = rt.chat(msg)
        dt = time.perf_counter() - a
        turns.append((dt, len(walls) - n0))
        print(f"\n[{n}/{len(THREAD)} · {dt:.0f} с · кадров за ход {turns[-1][1]}] ты: {msg}\nBADDLE: "
              f"{(resp or '').strip()[:400]}\n  тема: {' '.join(str(x) for x in (rt.theme() or [])) or '—'}", flush=True)
        if msg.startswith("о чём"):
            recall = ({str(x).split(":", 1)[-1].lower() for x in (rt.theme() or [])} & words) - said
        words |= said
        if rt.voice_thread is not None:
            rt.voice_thread.join(timeout=120)
    time.sleep(3.0)
    stop.set()
    th.join(timeout=30)
    rt.drive_run = None
    w = np.asarray(walls, dtype=float)
    third = max(1, w.size // 3)
    p_first, p_last = float(np.percentile(w[:third], 90)), float(np.percentile(w[-third:], 90))
    tmp = os.path.join(tempfile.gettempdir(), f"baddle_record_judge_talk_{os.getpid()}.json")
    saved = rt.save(tmp)
    rt2 = Runtime(auto_load=False)
    why = ""
    try:
        rt2._load_from_file(tmp)
        b4 = bool(saved.get("ok")) and rt2._last_save_error is None
    except Exception as e:                                    # строгая связка отказала — бар не пройден, причина вслух
        why, b4 = f"{type(e).__name__}: {e}", False
    finally:
        os.remove(tmp)
    return B + [
        Bar("кадров мира · стенка кадра p50 · узлов ядра · озвучено",
            f"{w.size} за {stamps[-1] - stamps[0]:.0f} с · {np.median(w) * 1000:.0f} мс · "
            f"{int(rt.substrate.belief_core.live.sum())} · {len(rt.talk.turns)}", "", None),
        Bar("Б1 тело живёт, пока рот говорит: кадров за ход", " · ".join(f"{f} за {dt:.0f} с" for dt, f in turns),
            "≥ 1 на 2 с хода", all(f >= max(1, int(dt / 2.0)) for dt, f in turns)),
        Bar("Б2 тема на «о чём мы говорили?» — слово прежних реплик", ", ".join(sorted(recall or [])) or "—", "есть",
            bool(recall)),
        Bar("Б3 шаг мира не растёт: p90 первой трети → последней", f"{p_first * 1000:.0f} → {p_last * 1000:.0f} мс",
            "≤ 1.5×", p_last <= 1.5 * p_first),
        Bar("Б4 связка пишется и строго грузится", why or str(saved.get("ok")), "да", b4)]


# ── проходы ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def passes(modes: list) -> list:
    """Режимы → проходы: подача «live» одной записи — один проход; остальные — каждый свой."""
    out: dict = {}
    for m in modes:
        rset = os.environ.get("RT_SET") or MODES[m][0]
        out.setdefault((rset, "live") if MODES[m][1] == "live" else (rset, m), []).append(m)
    return [(key[0], ms) for key, ms in out.items()]


def run_pass(rset: str, modes: list) -> list:
    """→ [(режим, бары)]."""
    rec = open_set(rset, int(os.environ["N_FRAMES"]) if os.environ.get("N_FRAMES") else None)
    if modes[0] in ("names", "lived"):
        return live_pass(rec, modes)
    run = {"places": places_pass, "arcs": arcs_pass, "tact": tact_pass, "talk": talk_pass}[modes[0]]
    return [(modes[0], run(rec))]


def main() -> int:
    modes = [m for a in sys.argv[1:] for m in a.split(",") if m]
    if not modes or any(m not in MODES for m in modes):
        print(__doc__)
        return 2
    t0, todo = time.time(), passes(modes)
    bad = 0
    if len(todo) > 1:                                            # проходы порознь — каждый в своём процессе, по очереди
        for (rset, ms) in todo:
            env = dict(os.environ, RT_SET=rset)
            bad += subprocess.run([sys.executable, os.path.abspath(__file__), ",".join(ms)], env=env).returncode
        print(f"\nИТОГ {','.join(modes)}: {'ВСЁ ПРОШЛО' if not bad else f'НЕ ПРОШЛО: {bad}'} · {time.time() - t0:.0f} с")
        return bad
    (rset, ms), = todo
    for mode, bars in run_pass(rset, ms):
        bad += table(f"{mode} · {rset}", bars)
    print(f"\n{','.join(ms)}: {'ВСЁ ПРОШЛО' if not bad else f'НЕ ПРОШЛО: {bad}'} · {time.time() - t0:.0f} с")
    return bad


if __name__ == "__main__":
    sys.exit(main())
