"""converge — СХОДИТСЯ ЛИ ЗНАНИЕ (Игорь 10-27: «конечно сходимая — организм надёжная машина, но может долго учиться»):
тождество Уорда для учёбы. Шесть кругов одного мира, учитель лишь на круге 0, перед каждым следующим кругом — навязанная ночь
(`Runtime.sleep`, `NIGHT_S`); три особи (сиды среды 42 · 1 · 2) живут одним миром. Знание сходится, если оно — функция мира,
а не траектории и не особи: строение перестаёт расти, ответы рта у разных особей совпадают, ошибок не прибавляется. Мысль
сходиться не обязана — блуждает. Два мира:
  ИМЕНА — мир имён в волнах (`checks.names.World`, сид 1), судья играет глаз; траектория — своя на каждом круге (порядок
          вещей в месте, сколько раз и сколько кадров глаз держит каждую — от сида круга, одна у всех особей);
  УЛИЦА — квартал настоящим глазом (`checks.vision.Street`, сид 1): тело едет кругами, взгляд — свой у каждой особи; свет и
          полоса — по кругу.
Ответ — слово, которое рот говорит в большинстве взглядов на вещь за круг (`looking_at`), иначе молчание; строение —
сборки вещей и мест в связке (`Substrate.to_dict`; лабильные — вне): прибор читает выходы и связку, не внутренности среды.
Бары (пре-рег. 10-27), в каждом мире: ⓐ строение на плато — сборок вещей ⊕ мест после кругов 4 и 5 не больше, чем после
круга 3, на 5 % · ⓑ особи согласны — один ответ у всех трёх на ≥ 90 % вещей, что видели все на круге 5 · ⓒ своё на каждом
круге ≥ 1 — в ≥ половине встреч с названными, на круге 5 не меньше, чем на круге 1 · ⓓ ложных ≤ 1 % взглядов на неназванные
на каждом круге · ⓔ место на круге 5 — ИМЕНА: тело в клетке круга 0 того же места мира в ≥ 7 из 8 визитов; УЛИЦА: узнанная
клетка рождена в 3 м от тела в ≥ 85 % видов, дальше — ≤ 5 %. Пере-рег. ⓓ 10-28 (Игорь: «лес на любых деревьях —
нормально»): рот говорит, чьё имя (`looking_at`: вещи — припоминанием, рода — знакомостью); ложное — имя вещи на
неназванной или имя рода не её рода (род — род вещи мира имён, семья фасада улицы); имя рода её рода — верно, печать.
Печать по кругам: сборки вещей ⊕ мест, своё, ложные (родом), место, ответов, сменившихся с прошлого круга.
"""
from __future__ import annotations

import gc
from collections import Counter

import numpy as np

from checks import NIGHT_S, Bar, mouth, runtime

LAPS = 6
SEEDS = (42, 1, 2)                   # особи: сид среды
WORLD_SEED = 1
NEAR_M = 3.0                         # клетка улицы своя — рождена не дальше от тела


def _built(rt) -> dict:
    """Строение по связке: сборок вещей и мест, лабильные — вне."""
    bc = rt.substrate.belief_core.to_dict()
    tagged = set(bc["tagged"])
    keys = [k for k in bc["nodes"] if k not in tagged]
    return {"вещь": sum(1 for k in keys if k.startswith("вещь:")), "место": sum(1 for k in keys if k.startswith("место:"))}


def _answer(said) -> "str | None":
    """Слово большинства взглядов; нет большинства — молчание."""
    top = Counter(s for s in said if s).most_common(1)
    return top[0][0] if top and 2 * top[0][1] > len(said) else None


def _names(seed: int) -> list:
    """ИМЕНА: шесть кругов особью `seed`. → по кругу {own, named_enc, false, looks_unnamed, place_ok, visits, answers,
    built}."""
    import speech.conversation as chat
    from checks import pin
    from checks.names import D, DT, PER, PLACES, STILL, TRANSIT_FRAMES, World
    from house.laws import HALF_SATURATED
    from house.moment import memory
    from memory.places import PlaceFloor
    pin()
    rt = runtime(seed)
    rt._frame_dt = DT                                              # судья — глаз: кадр держит увиденное своё время
    rt.live(1.0)
    world = World(WORLD_SEED, PlaceFloor.layout_width())
    born_at: dict = {}                                             # клетка места → (место мира, круг) рождения — истина судьи
    laps = []

    def frame(view, at, saccade, p, event, lap, walk=True):
        """Кадр судьи (как `checks.names`): тело прошло полвысоты глаза, память мига, мир живёт кадр."""
        rt.body.walked += 0.5 if walk else 0.0
        memory(rt, {"view": np.zeros(D) if view is None else view, "at": (0.0, 0.0) if at is None else at,
                    "saccade": saccade, "field": STILL, "layout": world.layout(p),
                    "surprise": HALF_SATURATED if event else 0.0})
        rt.live(DT)
        here = rt.place.where()
        if here is not None and here not in born_at:
            born_at[here] = (p, lap)

    for lap in range(LAPS):
        if lap:
            rt.sleep(NIGHT_S)
        way = np.random.default_rng(1000 * WORLD_SEED + lap)      # траектория круга — одна у всех особей
        out = {"own": 0, "named_enc": 0, "false": 0, "kind": 0, "looks_unnamed": 0, "place_ok": 0, "visits": 0,
               "answers": {}}
        for p in range(PLACES):
            frame(None, None, False, p, True, lap)                 # граница места: событие мира
            for _ in range(TRANSIT_FRAMES - 1):
                frame(None, None, False, p, False, lap)
            idx = [p * PER + j for j in range(PER)]
            said = {i: [] for i in idx}
            taught = set()
            for _round in range(int(way.integers(1, 4))):
                for i in way.permutation(idx).tolist():
                    th = world.things[i]
                    n = int(way.integers(2, 7))
                    for f in range(n):
                        frame(world.view(i, lap), th["at"], f == 0, p, False, lap)
                        if lap == 0 and f == n - 1 and "word" in th and i not in taught:
                            taught.add(i)
                            laid = chat.read_into_field(rt, th["word"], "user_message")
                            while rt._clock < laid["end"]:            # учитель говорит, пока глаз держит вещь
                                frame(world.view(i, lap), th["at"], False, p, False, lap, walk=False)
                        if lap:
                            said[i].append(rt.thing.looking_at(rt.law))
            if not lap:
                continue
            cur = rt.place.where()
            out["visits"] += 1
            out["place_ok"] += int(cur is not None and cur in born_at and born_at[cur] == (p, 0))
            for i in idx:
                word, words = world.things[i].get("word"), [s for s, _az, _item in said[i] if s]
                out["answers"][i] = _answer([s for s, _az, _item in said[i]])
                if word is not None:
                    out["named_enc"] += 1
                    out["own"] += int(word in words)
                else:
                    out["looks_unnamed"] += len(said[i])
                    kin = [not item and world.kind_of(s) == world.things[i]["kind"] for s, _az, item in said[i] if s]
                    out["kind"] += sum(kin)
                    out["false"] += len(kin) - sum(kin)
        out["built"] = _built(rt)
        laps.append(out)
    return laps


def _street(seed: int) -> list:
    """УЛИЦА: шесть кругов квартала настоящим глазом особью `seed` (как `checks.vision._life`, круги — с ночью). → по кругу
    {own, named_enc, false, looks_unnamed, place_own, place_far, place_n, answers, built}."""
    import speech.conversation as chat
    from checks import pin
    from checks.vision import ACC, DT, HOLD, LAP_LANE, LAP_SUN, LAW, SPEED, STAND_S, Camera, Street, hit
    pin()
    rt = runtime(seed)
    world = Street(WORLD_SEED)
    cam = Camera(world)
    words = world.houses.word
    owner = {w: h for h, w in words.items()}                       # слово → дом, чьё оно (истина судьи)
    fix = [0]
    look = rt.gaze.now

    def now_(*a, **kw):
        out = look(*a, **kw)
        fix[0] += int(out[2])
        return out
    rt.gaze.now = now_
    run = {"fix": None, "n": 0, "truth": None}
    taught, psi_prev, t, k, s, v = {}, None, 0.0, 0, 0.0, 0.0
    born_at: dict = {}                                             # клетка места → (x, y) рождения — истина судьи
    laps = []
    for lap in range(LAPS):
        if lap:
            rt.sleep(NIGHT_S)
        light, sun = LAP_SUN[lap % len(LAP_SUN)]
        lane = LAP_LANE[lap % len(LAP_LANE)]
        out = {"own": 0, "named_enc": 0, "false": 0, "kind": 0, "looks_unnamed": 0, "place_own": 0, "place_far": 0,
               "place_n": 0}
        seen, enc = {}, {}
        while int(s // world.lap_m) == lap:
            a = 0.0 if t < STAND_S or v >= SPEED else ACC
            v = min(SPEED, v + a * DT)
            x, y, psi = world.pose(s, lane)
            yaw_rate = 0.0 if psi_prev is None else ((psi - psi_prev + np.pi) % (2 * np.pi) - np.pi) / DT
            psi_prev = psi
            law = dict(LAW, g_lon=a, g_lat=v * yaw_rate, yaw_rate=yaw_rate, t=t)
            left = cam.frame(x, y, psi, 0.0, world.boxes, light, sun, seed * 1_000_003 + 2 * k)
            right = cam.frame(x, y, psi, LAW["baseline"], world.boxes, light, sun, seed * 1_000_003 + 2 * k + 1)
            rt.thin(law, False, DT)
            rt.see(left, right, law, DT)
            rt.live(DT)
            eye, truth = rt.gaze.eye, None
            if eye is not None:
                fx, fy, rx, ry = np.cos(psi), np.sin(psi), -np.sin(psi), np.cos(psi)
                ta, te = np.tan(float(eye[0])), np.tan(float(eye[1]))
                _t, idx = hit(world.boxes, np.array([x, y, LAW["eye_h"]]), np.array([fx + ta * rx, fy + ta * ry, te]))
                truth = int(idx[0]) if idx[0] >= 0 else None
            if fix[0] == run["fix"] and truth == run["truth"]:
                run["n"] += 1
            else:
                run.update(fix=fix[0], n=1, truth=truth)
            here = rt.place.where()
            if here is not None:
                if here not in born_at:
                    born_at[here] = (x, y, lap)
                elif lap:
                    bx, by, blap = born_at[here]
                    if blap < lap:                                 # узнана клетка прежнего круга
                        out["place_n"] += 1
                        near = float(np.hypot(x - bx, y - by)) <= NEAR_M
                        out["place_own"] += int(near)
                        out["place_far"] += int(not near)
            said, _az, item = rt.thing.looking_at(rt.law)
            if lap == 0 and truth in words and truth not in taught and run["n"] >= HOLD:
                chat.read_into_field(rt, words[truth], "user_message")
                rt.hear_out()
                taught[truth] = k
            if lap and truth is not None:
                seen.setdefault(truth, []).append(said)
                if truth in taught:
                    enc.setdefault((fix[0], truth), []).append(said)
                else:
                    out["looks_unnamed"] += 1
                    if said is not None:
                        kin = not item and said in owner and int(world.houses.fam[owner[said]]) == int(world.houses.fam[truth])
                        out["kind"] += int(kin)
                        out["false"] += int(not kin)
            s += v * DT
            t += DT
            k += 1
        for (_f, h), said in enc.items():
            if len(said) >= HOLD:
                out["named_enc"] += 1
                out["own"] += int(words[h] in said)
        out["answers"] = {h: _answer(said) for h, said in seen.items()}
        out["built"] = _built(rt)
        laps.append(out)
    return laps


def _bars(title: str, res: dict, place) -> list:
    bars = []
    for s, L in res.items():
        rows = " · ".join(f"{o['built']['вещь']}+{o['built']['место']}" for o in L)
        own = " · ".join(f"{o['own']}/{o['named_enc']}" for o in L[1:])
        false = " · ".join(f"{o['false']}/{o['looks_unnamed']} ({o['kind']})" for o in L[1:])
        moved = " · ".join(str(sum(1 for i, a in o["answers"].items() if i in q["answers"] and q["answers"][i] != a))
                           for q, o in zip(L[1:], L[2:]))
        bars += [Bar(f"{title} · особь {s}: вещей+мест по кругам 0…5", rows, "", None),
                 Bar(f"{title} · особь {s}: круги 1…5 — своё | ложных (родом) | место", f"{own}  |  {false}  |  "
                     + " · ".join(place(o)[0] for o in L[1:]), "", None),
                 Bar(f"{title} · особь {s}: ответов сменилось с прошлого круга (2…5)", moved, "", None)]
    total = {s: [o["built"]["вещь"] + o["built"]["место"] for o in L] for s, L in res.items()}
    plateau = all(max(t[4], t[5]) <= 1.05 * t[3] for t in total.values())
    last = [L[-1]["answers"] for L in res.values()]
    common = [i for i in last[0] if all(i in a for a in last[1:])]
    agree = sum(1 for i in common if all(a[i] == last[0][i] for a in last[1:]))
    own_ok = all(o["own"] >= 0.5 * o["named_enc"] and o["named_enc"] > 0 for L in res.values() for o in L[1:]) and \
        all(L[-1]["own"] >= L[1]["own"] for L in res.values())
    false_ok = all(o["false"] <= 0.01 * max(1, o["looks_unnamed"]) for L in res.values() for o in L[1:])
    return bars + [
        Bar(f"{title} ⓐ строение на плато: после кругов 4, 5 не больше круга 3 на 5 %",
            " · ".join(f"{t[3]}→{t[4]}→{t[5]}" for t in total.values()), "≤ 1.05× везде", plateau),
        Bar(f"{title} ⓑ особи согласны на круге 5 (один ответ у всех)", f"{agree}/{len(common)}", "≥ 90 %",
            len(common) > 0 and agree >= 0.9 * len(common)),
        Bar(f"{title} ⓒ своё ≥ ½ встреч на каждом круге, круг 5 ≥ круга 1",
            " · ".join(f"{L[1]['own']}→{L[-1]['own']}" for L in res.values()), "везде", own_ok),
        Bar(f"{title} ⓓ ложных ≤ 1 % взглядов на неназванные на каждом круге",
            " · ".join(str(max(o["false"] for o in L[1:])) for L in res.values()), "везде", false_ok),
        Bar(f"{title} ⓔ место круга 5", " · ".join(place(L[-1])[0] for L in res.values()), place(None)[0],
            all(place(L[-1])[1] for L in res.values()))]


def _names_place(o):
    if o is None:
        return "≥ 7/8 везде", None
    return f"{o['place_ok']}/{o['visits']}", o["place_ok"] >= 7


def _street_place(o):
    if o is None:
        return "своя ≥ 85 %, чужая ≤ 5 % везде", None
    n = max(1, o["place_n"])
    return (f"{o['place_own'] / n:.0%}/{o['place_far'] / n:.0%} из {o['place_n']}",
            o["place_n"] > 0 and o["place_own"] >= 0.85 * n and o["place_far"] <= 0.05 * n)


def run(ctx) -> list:
    if not mouth():
        return [Bar("сходимость знания", "рта нет — пропущено", "", None)]
    bars = []
    for title, life, place in (("имена", _names, _names_place), ("улица", _street, _street_place)):
        res = {}
        for s in SEEDS:
            res[s] = life(s)
            gc.collect()
        bars += _bars(title, res, place)
    return bars
