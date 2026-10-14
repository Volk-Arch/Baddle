"""record_judge — один проход записи судит многое. Режимы через запятую; names ⊕ lived одной записи — ОДИН проход, прочие —
свой; проходы порознь — дочерними процессами по очереди. «·» — печать без бара; код выхода — число непрошедших баров.
  names  — R1 рот держит своё слово на ≥ 90% следующих взглядов файла · R2 на круге 1 своё > чужого · F2′ вторая форма
           тому же файлу в имя первой ≥ 0.9 · F2 форма круга 1 в имя круга 0 ≥ 0.6 · F3 неслышанная форма, точность ≥ 0.8 ·
           ложных имён ≤ 1% · мысль шла (шагов > 0). Запись carla_live2048, NL_NIGHT=1 — ночь между кругами; нужен рот piper
  places — круг 1 → ночь → связка → загрузка → круг 2: попадание ≥ 50% стартов с прежней ямой рядом, чужих ≤ 1 (carla_live2048)
  lived  — судья Ⓓ `lived_judge_probe.judge_d`: ⓪ одни часы ≥ 99% · ① чтение поворота < фовеи · ② курс ±5% · ③ полосы
           масштаба ±8% · ④ объяснено на ходу ≥ 0.67 · ⑤ файл живёт дольше метки · ⑥ петля · ⑦ что впереди (carla_ring_0919)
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
from checks import ROOT, Bar, mouth, runtime, setup_path, table  # noqa: E402

setup_path()
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np  # noqa: E402

from house.determinism import pin  # noqa: E402

if {m for a in sys.argv[1:] for m in a.split(",") if m} != {"talk"}:
    pin()                    # прежний судья разговора не пинил: час суток стены, шум рта, cudnn по таймингам — talk живёт так же
from world.record import POSE_COLS, open_set  # noqa: E402

#: режим → (запись по умолчанию, подача); подачей «live» (кадр ⊕ часы субстрата) режимы одной записи делят проход
MODES = {"names": ("carla_live2048", "live"), "lived": ("carla_ring_0919", "live"),
         "places": ("carla_live2048", "still"), "arcs": ("carla_ring_0919", "wheel"),
         "tact": ("carla_pair120_1002", "tact"), "talk": ("carla_ring_0919", "talk")}
IX, IY, IYAW, ILAP = (POSE_COLS.index(c) for c in ("x", "y", "yaw", "lap"))


def quiet(f, *a):
    """Помощник судьи, который печатает сам: → (его ответ, его строки) — строки идут в таблицу без бара."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = f(*a)
    return out, [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]


def clock(rec) -> np.ndarray:
    return rec.t[:rec.n] if rec.t is not None else np.arange(rec.n) * rec.dt


def truth_of(rec, now):
    """Истина судьи на читаемом кадре: (x, y, курс°, круг) позы записи."""
    P = rec.poses
    return lambda: (float(P[now["i"], IX]), float(P[now["i"], IY]), float(P[now["i"], IYAW]), int(P[now["i"], ILAP]))


def feed(rt, rec, i, wheel: bool = False) -> None:
    """Кадр записи живым трактом: каналы и отолиты → (руль говорит свою команду; мир ему не подчинён) → парво-миг."""
    fk = rec.feed_kwargs(i)
    rec.drive(rt.body, i)
    import house.moment as hm
    if wheel:
        hm.lived_moment(rt, fk["law"], rec.dt, False)   # запись касаний не несёт
    rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], depth_law=fk["law"], dt=rec.dt, parvo=True)
    if wheel:
        hm.motor_moment(rt, fk["law"], rec.dt)


def ride(rt, rec, frames, now, live: bool, wheel: bool = False, watch=()) -> float:
    """ОДИН ПРОХОД записи: кадр → (часы субстрата временем мира) → каждый судья смотрит. → стенка, с."""
    times, t0 = clock(rec), time.time()
    for i in frames:
        now["t"], now["i"] = float(times[i]), i
        feed(rt, rec, i, wheel)
        if live:
            rt.live(float(times[i] - times[i - 1]) if i else 0.0)
        for w in watch:
            w(i)
        if i % 400 == 0:
            print(f"  кадр {i}/{rec.n} · {time.time() - t0:.0f} с", flush=True)
    return time.time() - t0


# ── names: учитель говорит формы слова, рот судится истиной позы ────────────────────────────────────────────────────────
#: четыре формы: называние на круге 0 · тому же файлу, пока глаз его держит · первый взгляд на круге 1 · не звучит никогда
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
HOLD = 3                 # кадров удержания одного файла, прежде чем учитель скажет слово (на обоих кругах)
SPACING_M = 30.0         # пути между называниями
NEAR_M, NEAR_YAW_DEG, NEAR_RAD = 3.0, 30.0, np.radians(7.0)    # истина «та же вещь»: поза, курс, направление в голове


class Names:
    """Учитель говорит слово — оно звучит полю целиком (`read_into_field`), мир ждёт, пока прозвучит; мысль слышится
    событиями."""

    def __init__(self, rt, rec, now):
        import queue
        import speech.conversation as chat
        self.rt, self.rec, self.chat = rt, rec, chat
        self.heard_out = queue.Queue()
        rt.subscribe(self.heard_out)
        rt.live(1.0)
        self.bc = rt.substrate.belief_core
        self.thought = 0
        self.named, self.name0, self.lap0, self.cont = {}, {}, [], {}
        self.judged, self.retaught, self.held2, self.second = [], {}, {}, {}
        self.run_w, self.run_n, self.last_xy, self.path = None, 0, None, 0.0
        self.night = os.environ.get("NL_NIGHT") == "1"
        self.slept = None

    def listen_out(self) -> None:
        while not self.heard_out.empty():
            e = self.heard_out.get()
            if e.get("kind") == "settled":
                self.thought += int(e["steps"])

    def speak(self, word: str) -> str:
        self.chat.read_into_field(self.rt, word, "user_message")
        self.rt.hear_out()
        return word

    def name_of(self, form: str):
        m = self.bc.word_at(self.rt.ear.wave(form))
        return self.bc.lexeme_of(m) if m is not None else None

    def frame(self, i: int) -> None:
        from house.laws import MERGE_K
        rt, bc, P = self.rt, self.bc, self.rec.poses
        x, y, yaw, lap = float(P[i, IX]), float(P[i, IY]), float(P[i, IYAW]), int(P[i, ILAP])
        if self.night and lap >= 1 and self.slept is None:
            with rt._core:
                self.slept = rt.sleep()
            print(f"  ночь перед кругом 1: {self.slept.get('replay')} · гиппокамп {self.slept.get('hippocampus')}", flush=True)
        if self.last_xy is not None:
            self.path += float(np.hypot(x - self.last_xy[0], y - self.last_xy[1]))
        self.last_xy = (x, y)
        w = rt.thing.attended(rt.gaze.fixation)
        t = rt.thing._things
        self.run_n = self.run_n + 1 if (w is not None and w == self.run_w) else (1 if w is not None else 0)
        self.run_w = w
        self.listen_out()
        if w is None or t is None:
            return
        ax, ay = float(t.where[w, 0]), float(t.where[w, 1])
        said = rt.thing.looking_at(rt.gaze.fixation, rt.law)[0]
        if lap == 0:
            self.lap0.append((x, y, yaw, ax, ay, int(w)))
            if w in self.named:
                self.cont[w].append(LEMMA.get(said))
                word = self.named[w]
                self.held2[w] = self.held2.get(w, 0) + (1 if self.run_n > 1 else 0)
                if word not in self.second and self.held2[w] >= HOLD and rt.thing._alive(w) == w:
                    heard = self.speak(FORMS[word][1])
                    lex = self.name_of(FORMS[word][1])
                    self.second[word] = lex is not None and lex == self.name0.get(word)
                    print(f"  круг 0, кадр {i}: t{w} держится — «{FORMS[word][1]}» (ухо «{heard}») → {lex} "
                          f"(первой {self.name0.get(word)})", flush=True)
            elif (self.run_n >= HOLD and len(self.named) < len(WORDS) and self.path >= SPACING_M
                  and rt.thing._alive(w) == w):
                word = WORDS[len(self.named)]
                heard = self.speak(FORMS[word][0])
                self.named[w], self.cont[w], self.path = word, [], 0.0
                self.name0[word] = rt.thing.thing_word(f"t{w}")[0]
                print(f"  круг 0, кадр {i}: t{w} назван «{FORMS[word][0]}» (ухо «{heard}») · имя {self.name0[word]}",
                      flush=True)
            return
        L0 = np.array(self.lap0)
        near = ((np.hypot(L0[:, 0] - x, L0[:, 1] - y) <= NEAR_M)
                & (np.abs((L0[:, 2] - yaw + 180.0) % 360.0 - 180.0) < NEAR_YAW_DEG))
        dd = np.hypot(L0[:, 3] - ax, L0[:, 4] - ay)
        near &= dd <= NEAR_RAD
        kind, truth = "new", None
        if near.any():
            kind = "known"
            nm = [(float(dd[k]), self.named[int(L0[k, 5])]) for k in np.flatnonzero(near) if int(L0[k, 5]) in self.named]
            if nm:
                kind, truth = "named", min(nm)[1]
        # учитель на круге 1 ждёт, как на круге 0: глаз держит файл HOLD кадров (пере-рег. 10-08 — прежде форма звучала на
        #   первом же кадре, 50 мс: рот не успевал назвать, называние картинки у человека ~600 мс — Indefrey & Levelt 2004)
        if kind == "named" and truth not in self.retaught and self.run_n >= HOLD and rt.thing._alive(w) == w:
            before = LEMMA.get(said)
            # два свидетеля до формы: к какому имени она выступает звуком и чьей памяти знаком вид
            snd = bc.lexeme_read(rt.ear.wave(FORMS[truth][2]), sigma_k=MERGE_K)[0]
            seen = rt.thing.thing_word(f"t{w}")[0]
            heard = self.speak(FORMS[truth][2])
            lex = self.name_of(FORMS[truth][2])
            self.retaught[truth] = (before, lex is not None and lex == self.name0.get(truth), lex)
            print(f"  круг {lap}, кадр {i}: «{truth}» — рот до формы «{said}»; звук → «{bc.label(snd) if snd else '—'}», "
                  f"вид → «{bc.label(seen) if seen else '—'}»; «{FORMS[truth][2]}» (ухо «{heard}») → {lex} "
                  f"(первой {self.name0.get(truth)})", flush=True)
            return
        top = rt.thing.thing_word(f"t{w}")[0]                                   # имя вещи среды, держит ли его среда
        self.judged.append((lap, kind, truth, LEMMA.get(said), LEMMA.get(bc.label(top)) if top else None, 0.0))

    def bars(self) -> list:
        from house.laws import OUT_OF_ORDINARY
        rt, bc = self.rt, self.bc
        named, cont, judged, retaught, second = self.named, self.cont, self.judged, self.retaught, self.second
        # четвёртая форма не звучала никогда: поле читает её одним звуком к имени. Порядок — порядок называния: ухо
        #   кодирует несказанное, привыкая к своему голосу (`_learn_from_mouth`), и код формы зависит от прочих, сказанных
        #   до неё (⊗ у прежнего судьи имён — порядок `set`, то есть хэш-сид процесса: F3 плавал от процесса к процессу)
        f3 = []
        for word in dict.fromkeys(named.values()):
            nm, sc = bc.lexeme_read(rt.ear.wave(FORMS[word][3]), sigma_k=OUT_OF_ORDINARY)
            f3.append((word, FORMS[word][3], LEMMA.get(bc.label(nm)) if nm else None, sc))
        raw = os.path.join(tempfile.gettempdir(), f"baddle_record_judge_names_{self.rec.name}_{os.getpid()}.npy")
        np.save(raw, np.array(judged, dtype=object), allow_pickle=True)
        self.listen_out()
        things = sum(1 for k in bc._row if str(k).startswith("вещь:"))
        B = [Bar("названо · имён · вещей среды · видов",
                 f"{len(named)} · {sum(1 for k in bc._row if str(k).startswith('имя:'))} · {things} · {rt.thing._n} · "
                 f"сырьё {raw}", "", None)]
        tot = sum(len(v) for v in cont.values())
        hit = sum(sum(1 for s in v if s == named[w]) for w, v in cont.items())
        B.append(Bar("R1 круг 0: своё слово на следующих взглядах файла",
                     f"{hit} из {tot} ({hit / max(1, tot):.0%}) — " + ", ".join(
                         f"{named[w]} {sum(1 for s in v if s == named[w])}/{len(v)}" for w, v in cont.items()),
                     "≥ 90%", tot > 0 and hit >= 0.9 * tot))
        rows = [j for j in judged if j[1] == "named"]
        own = sum(1 for j in rows if j[3] == j[2])
        foreign = sum(1 for j in rows if j[3] is not None and j[3] != j[2])
        B.append(Bar("R2 круг 1, взгляды в названное: своё · чужое · молчит",
                     f"{own} · {foreign} · {len(rows) - own - foreign} из {len(rows)}", "своё > чужого", own > foreign))
        by_word: dict = {}
        for j in rows:
            by_word.setdefault(j[2], []).append(j[3])
        B.append(Bar("   по словам своё/чужое/молчит", ", ".join(
            f"{wd} {sum(1 for s in v if s == wd)}/{sum(1 for s in v if s is not None and s != wd)}/"
            f"{sum(1 for s in v if s is None)}" for wd, v in sorted(by_word.items())) or "—", "", None))
        if rows:
            B.append(Bar("   имя вещи среды (держит ли среда — неважно): своё",
                         f"{sum(1 for j in rows if j[4] == j[2])} из {len(rows)}", "", None))
        j2 = sum(1 for v in second.values() if v)
        B.append(Bar("F2′ вторая форма тому же файлу — в имя первой", f"{j2} из {len(second)}", "≥ 0.9",
                     bool(second) and j2 >= 0.9 * len(second)))
        joined = sum(1 for v in retaught.values() if v[1])
        B.append(Bar("F2 форма круга 1 — в имя круга 0",
                     f"{joined} из {len(retaught)} · рот до неё назвал своё "
                     f"{sum(1 for w, v in retaught.items() if v[0] == w)}", "≥ 0.6",
                     bool(retaught) and joined >= 0.6 * len(retaught)))
        ans = [r for r in f3 if r[2] is not None]
        good = sum(1 for r in ans if r[2] == r[0])
        B.append(Bar("F3 неслышанная форма одним звуком: точность",
                     f"{good / max(1, len(ans)):.2f} (ответил {len(ans)} из {len(f3)}, своё {good}, полнота "
                     f"{good / max(1, len(f3)):.2f}) — " + ", ".join(f"{f}→{a or '—'}" for _w, f, a, _s in sorted(f3)),
                     "≥ 0.8", bool(ans) and good >= 0.8 * len(ans)))
        false_n = looks = 0
        for kind, name in (("known", "знакомое неназванное"), ("new", "новое")):
            rk = [j for j in judged if j[1] == kind]
            spoke = sum(1 for j in rk if j[3] is not None)
            false_n += spoke
            looks += len(rk)
            B.append(Bar(f"   {name}: рот называет словом", f"{spoke} из {len(rk)} ({spoke / max(1, len(rk)):.0%})", "", None))
        B.append(Bar("ложных имён", f"{false_n} из {looks}", "≤ 1%", false_n <= 0.01 * max(1, looks)))
        B.append(Bar("мысль шла сама: шагов в закрытых боях", f"{self.thought} · тема «{', '.join(rt.theme()[:8])}»",
                     "> 0", self.thought > 0))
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
        from scripts.lived_judge_probe import judge_d, report_d, report_places
        rec, wall = self.rec, self.wall
        times, p = clock(rec), rec.poses[:rec.n]
        log = os.path.join(tempfile.gettempdir(), f"baddle_record_judge_pose_{rec.name}_{os.getpid()}.csv")
        cols = [POSE_COLS.index(c) for c in ("x", "y", "yaw", "g_lat", "yaw_rate")]
        np.savetxt(log, np.column_stack([np.arange(rec.n), times, p[:, cols]]), delimiter=",",
                   fmt=["%d", "%.4f", "%.3f", "%.3f", "%.3f", "%.4f", "%.4f"])
        with open(log[:-4] + "_steps.pkl", "wb") as f:
            pickle.dump(self.steps, f)
        with open(log[:-4] + "_places.pkl", "wb") as f:
            pickle.dump(self.places, f)
        d = judge_d(self.steps, log)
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
    B.append(Bar("④ объяснено на ходу (всё)", f"{d['explained_moving']:.3f} ({d['explained_all']:.3f})", "≥ 0.67",
                 d["explained_moving"] >= 0.67))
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
    (fs, nfs), (ms, nms) = d["file_life_standing"], d["mark_life_standing"]
    B.append(Bar("⑤ объектный файл живёт дольше метки осмотра (шагов)",
                 f"{d['file_life']:.0f} (n {d['n_files']}) против {d['mark_life']:.0f} (n {d['n_marks']}); стоя {fs:.0f} "
                 f"(n {nfs}) против {ms:.0f} (n {nms})", "файл > метки, и стоя при n ≥ 10",
                 d["file_life"] > d["mark_life"] and (min(nfs, nms) < 10 or fs > ms)))
    laps = d.get("laps") or []
    if len(laps) >= 2:
        later = [lp["dug"] for lp in laps[1:]]
        B.append(Bar("⑥ петля: мест на ≥ 2 кругах · ям за круг",
                     f"{d.get('multi')} · " + " · ".join(str(lp["dug"]) for lp in laps),
                     "≥ 4; круг после первого ≤ трети ям первого",
                     (d.get("multi") or 0) >= 4 and all(n <= laps[0]["dug"] / 3.0 for n in later)))
        for lp in laps:
            B.append(Bar(f"   круг {lp['k']}: мест · в прежних · невязка · путь к уровню",
                         f"{lp['wells']} · {lp['old']:.0%} · {lp['back']:.1f} м ({lp['back'] / max(lp['true'], 1e-9):.1%}) · "
                         f"{lp['body'] / max(lp['true'], 1e-9) / d['level']:.3f}", "", None))
    else:
        B.append(Bar("⑥ петля", f"полных кругов {len(laps)} — не судится", "", None))
    ah = d.get("ahead") or {}
    if ah.get("asked", 0) >= 5:
        B.append(Bar("⑦ что впереди: названа следующая яма",
                     f"{ah['hit']:.0%} из {ah['asked']} входов (молчал {ah['silent']}) · случай {ah['rnd']:.0%}",
                     "> 0.3 и > 3× случая", ah["hit"] > max(0.3, 3.0 * ah["rnd"])))
    else:
        B.append(Bar("⑦ что впереди", f"входов после первого круга {ah.get('asked', 0)} — не судится", "", None))
    return B


def live_pass(rec, modes: list) -> list:
    """names ⊕ lived одним проходом: кадр ⊕ часы субстрата временем кадра."""
    out = []
    if "names" in modes and not mouth():
        out.append(("names", [Bar("names", "рта нет — пропущено", "", None)]))
        modes = [m for m in modes if m != "names"]
    if not modes:
        return out
    if rec is None or rec.poses is None:
        return out + [(m, [Bar("запись с позами", "нет", "есть", False)]) for m in modes]
    if "names" in modes:
        rt = runtime()                                   # рот-язык не зовётся: судится поле, мысль и называние
    else:
        from house.runtime import Runtime
        rt = Runtime(auto_load=False)
    now = {"t": float("nan"), "i": 0}
    judges = {m: (Names if m == "names" else Lived)(rt, rec, now) for m in sorted(modes, key=lambda m: m != "names")}
    print(f"{rec.name}: {rec.n} кадров · шаг {rec.dt:.4f} с · {'⊕'.join(modes)}", flush=True)
    wall = ride(rt, rec, range(rec.n), now, live=True, watch=[j.frame for j in judges.values() if hasattr(j, "frame")])
    for j in judges.values():
        j.wall = wall
    return out + [(m, j.bars()) for m, j in judges.items()]


# ── places: круг 1 → ночь → связка → загрузка → круг 2 ──────────────────────────────────────────────────────────────────
def places_pass(rec) -> list:
    from house.runtime import Runtime
    from scripts.lived_judge_probe import record_places, report_places
    if rec is None or rec.poses is None:
        return [Bar("запись с позами", "нет", "есть", False)]
    laps = rec.poses[:, ILAP].astype(int)
    end1 = int(np.flatnonzero(laps >= 1)[0]) if (laps >= 1).any() else rec.n // 3
    end2 = int(np.flatnonzero(laps >= 2)[0]) if (laps >= 2).any() else min(rec.n, 2 * end1)
    now = {"t": float("nan"), "i": 0}
    truth = truth_of(rec, now)
    rt = Runtime(auto_load=False)
    diag1 = record_places(rt, truth)
    print(f"{rec.name}: круг 1 — кадры 0…{end1}", flush=True)
    ride(rt, rec, range(0, end1), now, live=False)
    pf = rt.place._places
    B = [Bar("после круга 1: мест · видов · узлов ядра",
             f"{pf.n_wells} · {pf.n} · {rt.substrate.belief_core.n_nodes}", "", None)]
    summ = rt.sleep()
    B.append(Bar("ночь: вера · мест · видов", f"{summ.get('belief')} · {rt.place._places.n_wells} · {rt.place._places.n}",
                 "", None))
    path = os.path.join(tempfile.gettempdir(), f"baddle_record_judge_places_{os.getpid()}.json")
    r = rt.save(path)
    B.append(Bar("связка", f"{r['ok']} {r.get('error') or ''} · {os.path.getsize(path) // 1024} КБ · {path}", "", None))
    rt2 = Runtime(data_path=path, auto_load=True)                 # другой процесс памяти: строгая связка
    pf2 = rt2.place._places
    B.append(Bar("загружено: мест · видов · узлов ядра", f"{pf2.n_wells if pf2 else 0} · {pf2.n if pf2 else 0} · "
                 f"{rt2.substrate.belief_core.n_nodes}", "", None))
    if pf2 is None or pf2.n != len(diag1.true_pose):
        B.append(Bar("⚠ истина видов после загрузки", f"видов {pf2.n if pf2 else 0} против {len(diag1.true_pose)} вырытых "
                     "— диагноз круга 2 слеп", "", None))
    diag2 = record_places(rt2, truth, seed=diag1.true_pose)      # виды загружены по порядку — их истина из первого круга
    print(f"  круг 2 — кадры {end1}…{end2}", flush=True)
    ride(rt2, rec, range(end1, end2), now, live=False)
    cls, lines = quiet(report_places, diag2)
    cls = cls.get(1, {"hit": 0, "same": 0, "refused": 0, "wrong": 0, "new": 0})
    n = sum(cls.values())
    old = n - cls["new"]
    share = cls["hit"] / max(old, 1)
    B += [Bar("места", ln, "", None) for ln in lines]
    B.append(Bar("ЗРЕНИЕ ПОМНИТ: попадание в прежних рядом · чужих",
                 f"{cls['hit']} из {old} ({100 * share:.0f}%) · {cls['wrong']} (стартов {n} · прежнее {cls['same']} · "
                 f"отказ {cls['refused']})", "≥ 50% · ≤ 1", old > 0 and share >= 0.5 and cls["wrong"] <= 1))
    return B


# ── arcs: дуга рук против истины карты ──────────────────────────────────────────────────────────────────────────────
CAP_M = 30.0


def arcs_pass(rec) -> list:
    from house.runtime import Runtime
    from world import record as R
    ap = os.path.join(rec.dir, "arcs.npz") if rec is not None else "—"
    if rec is None or not os.path.exists(ap):
        return [Bar("arcs", f"нет истины карты {ap} — сперва scripts/map_truth.py (окружение CARLA)", "", None)]
    arcs = np.load(ap)
    kap, lab, junc, body = arcs["kappas"], arcs["lab"], arcs["junc"], arcs["body"]
    at = {int(i): n for n, i in enumerate(arcs["idx"])}
    bad = (lab != 1) & ~((lab == 0) & junc)                       # «ничего» внутри перекрёстка — неизвестность, не край
    free = np.minimum(np.where(bad.any(axis=2), bad.argmax(axis=2), lab.shape[2]).astype(float), CAP_M)   # кадр × дуга, м
    rt = Runtime(auto_load=False)
    B = []
    warm_set = os.environ.get("RA_WARM", "")
    if warm_set:
        from memory.places import PlaceFloor
        from world.record import Recording
        warm = Recording(warm_set)
        for i in range(warm.n):
            feed(rt, warm, i, wheel=True)
        rt.place = PlaceFloor(rt)                                  # мест тело не помнит; прожитое мышц и исхода остаётся
        B.append(Bar("тело прожило другую запись, память мест стёрта", f"{warm_set} ({warm.n * warm.dt:.0f} с)", "", None))
    lap = rec.poses[:, R.POSE_COLS.index("lap")]
    rows = []

    def judge(i: int) -> None:
        v = float(rec.poses[i, R._POSE_SPEED])
        if i not in at or v <= 2.0 or body[at[i], 0] > 0.5:
            return
        kt = float(rec.poses[i, R._POSE_YAW_RATE]) / v
        hor = rt.path.horizon()
        # дуга рук — копия команды органа: руль × свой ответ руля (на записи руки не на руле — ответ врождённый, 2/горизонт);
        #   1/высота глаза → 1/м у прибора
        arc = rt.acts.arc(None, hor) / float(rec.law_at(i)["eye_h"])
        rows.append((float(lap[i]), kt, arc, at[i], float("nan") if hor is None else float(hor)))
    print(f"{rec.name}: {rec.n} кадров · руки против истины карты", flush=True)
    ride(rt, rec, range(rec.n), {"t": float("nan"), "i": 0}, live=False, wheel=True, watch=[judge])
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
        b1 = float(np.mean(own[tn] - f0[tn]) / max(np.mean(ft[tn] - f0[tn]), 1e-9))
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
    from house.runtime import Runtime
    if rec is None or rec.t is None:
        return [Bar("запись со временем мира", "нет", "есть", False)]
    N = int(os.environ.get("TC_N", 120))
    rt = Runtime(auto_load=False)
    T: dict = {}

    def wrap(obj, name, label):
        """Стадия под синхронизацией видеокарты на обеих границах — её время ложится туда, где потрачено."""
        if obj is None or not hasattr(obj, name):
            return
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
    for name, label in (("eye_frame", "раскладка (пара → октавы)"), ("look", "взгляд (первый, целиком)"),
                        ("world_step", "шаг поля ⊕ взгляд ⊕ путь")):
        wrap(v, name, label)
    import house.moment as hm
    wrap(hm, "memory", "память (вещь ⊕ место)")
    wrap(rt.path, "read", "   из шага поля: путь тела")
    wrap(getattr(rt, "acts", None), "moment", "acts.moment")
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
        rt.feed_video_frame(None, depth_law=dict(law), dt=dt)
        rt.live(dt)
        thin.append(time.perf_counter() - t0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rt.feed_video_frame(fl, frame_right=fr, depth_law=dict(law), dt=dt, parvo=True)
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
        i = 0
        while not stop.is_set():
            k = i % rec.n
            a = time.perf_counter()
            feed(rt, rec, k, wheel=True)
            rt.live(rec.dt)
            walls.append(time.perf_counter() - a)
            stamps.append(time.perf_counter())
            i += 1

    th = threading.Thread(target=drive, name="drive", daemon=True)
    rt.clock_owner = th                                   # часы держит езда: реплика ждёт, пока прозвучит
    th.start()
    time.sleep(5.0)                                       # тело тронулось прежде, чем заговорили
    turns, words, recall = [], set(), None
    for n, msg in enumerate(THREAD, 1):
        said = {w.strip(".,!?»«").lower() for w in msg.split() if len(w) > 3}
        a = time.perf_counter()
        n0 = len(walls)
        resp, _rid, _lines = rt.chat(msg, session_id="talk_drive")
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
    rt.clock_owner = None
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
            f"{rt.substrate.belief_core.n_nodes} · {len(rt.talk.turns)}", "", None),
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
    rec = open_set(rset)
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
