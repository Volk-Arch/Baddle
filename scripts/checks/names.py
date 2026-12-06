"""Имена в волнах — вещи и места без симулятора (Игорь 10-13: «гнать чисто в волну без симулятора и проверять, куда что
скатывается и узнаётся»). Судья играет глаз, взгляд и ход тела: кладёт виды вещей и раскладки мест в тот же тракт мига, что
и зрение, — память мига дома (`house.moment.memory`: вид — вещам `ThingFloor.moment`, раскладка — местам `PlaceFloor.moment`
на их часах, ход — пройденное тела `Body.walked`); учитель говорит слово речью (`read_into_field`), пока глаз держит вещь
кадрами; рот читается `looking_at`. Истина — по построению мира, а не позой записи: хаоса взгляда и узкой истины судьи записи
здесь нет. Вид — вход судьи своей ширины (`D`): закон памяти от ширины вида не зависит.
Мир (сид): маршрут из 8 мест, в каждом 3 вещи разных родов, всякий род — в трёх местах (двери похожи); вещь названа своим
словом, род — лишь сходство вида. Вид = общий фон ⊕ род ⊕ свой ⊕ ракурс визита ⊕ шум кадра; сходство за вычетом фона: в
визите 0.9 · та же вещь через круг 0.6 · другой экземпляр рода 0.35 · другой род 0 (пре-рег. 10-13). Место = общий фон
улицы ⊕ своё ⊕ шум кадра (своё через круг 0.96 · чужое 0.40). Визит: каждую вещь глаз берёт двумя фиксациями по кругу (саккада
прочь и назад, 0.4 с); переход между местами — 2 с с событием мира на первом кадре (вид вещи кончается).
Круг 0: учитель называет 12 вещей из 24, пока глаз держит вещь. Ночь — навязанная (`Runtime.sleep`, `NIGHT_S`) — или нет.
Круг 1: учителя нет.
Бары (роадмап V · 10, пре-рег. 10-13): ⓐ на круге 1 рот называет своё в ≥ половине встреч с названными вещами · ⓑ ложных
имён ≤ 1 % взглядов на неназванные · ⓒ ночь не прибавляет ложных ни на одном из трёх сидов. Пере-рег. 10-28 (Игорь: «лес
на любых деревьях — нормально»): рот говорит, чьё имя (`looking_at`: вещи — припоминанием, рода — знакомостью); ложное —
имя вещи на неназванной или имя рода не её рода; имя рода её рода — верный ответ (печать «родом»); чужое — имя другой
вещи на названной. Печать: сколько встреч круга 1 глаз ни на чём (`looking_at` без
азимута), где тело по органу места (клетка, рождённая на круге 0 в том же месте мира), сходство видов. Всё — по выходам
(пере-рег. 10-23: ключи среды — своя · чужая · новая вещь — не судятся).
"""
from __future__ import annotations

import gc
from types import SimpleNamespace

import numpy as np

from checks import NIGHT_S, Bar, mouth, runtime

PLACES, PER, KINDS, D = 8, 3, 8, 1024
WORDS = ("дом", "сад", "лес", "мост", "угол", "двор", "куст", "столб", "забор", "окно", "дверь", "крыша")
#: веса вида за вычетом фона (сумма квадратов 1): род · свой · ракурс визита · шум кадра — пре-рег. 10-13
W_KIND, W_OWN, W_VISIT, W_FRAME = np.sqrt(0.35), np.sqrt(0.25), np.sqrt(0.30), np.sqrt(0.10)
FIX_FRAMES, TRANSIT_FRAMES, DT = 4, 40, 0.05
#: стоячее поле мира судьи: мир неподвижен — держимое не едет
STILL = SimpleNamespace(shift_at=np.zeros_like)


class World:
    """Маршрут, вещи и их виды, раскладки мест — всё от сида."""

    def __init__(self, seed: int, width: int):
        self.rng = np.random.default_rng(seed)
        g = lambda n: self.rng.standard_normal(n) / np.sqrt(n)      # noqa: E731 — единичный в среднем
        self.bg = g(D)
        self.kind = [g(D) for _ in range(KINDS)]
        self.things = []                                           # (место, род, своё, направление, слово | None)
        for p in range(PLACES):
            for j, off in enumerate((0, 3, 5)):
                self.things.append({"place": p, "kind": (p + off) % KINDS, "own": g(D),
                                    "at": (0.3 * (j - 1), 0.0)})
        named = [p * PER for p in range(PLACES)] + [p * PER + 1 for p in range(0, PLACES, 2)]
        for i, w in zip(named, WORDS):
            self.things[i]["word"] = w
        self.half = width // 2
        self.street = (g(self.half), g(width - self.half))
        self.place = [(g(self.half), g(width - self.half)) for _ in range(PLACES)]
        self.visit = {}

    def view(self, i: int, lap: int) -> np.ndarray:
        th = self.things[i]
        if (i, lap) not in self.visit:
            self.visit[(i, lap)] = self.rng.standard_normal(D) / np.sqrt(D)
        noise = self.rng.standard_normal(D) / np.sqrt(D)
        return self.bg + W_KIND * self.kind[th["kind"]] + W_OWN * th["own"] + W_VISIT * self.visit[(i, lap)] + W_FRAME * noise

    def kind_of(self, word: str) -> "int | None":
        """Род вещи, чьё это слово (истина судьи); не слово учителя — None."""
        return next((th["kind"] for th in self.things if "word" in th and th["word"] == word), None)

    def layout(self, p: int) -> np.ndarray:
        def unit(v):
            return v / max(float(np.linalg.norm(v)), 1e-12)
        halves = []
        for k in (0, 1):
            n = self.place[p][k].shape[0]
            halves.append(unit(self.street[k] + 1.2 * self.place[p][k] + 0.3 * self.rng.standard_normal(n) / np.sqrt(n)))
        return np.concatenate(halves)


def _life(seed: int, night: bool) -> dict:
    """Два круга одного мира; круг 1 судится. → счёт встреч и взглядов."""
    import speech.conversation as chat
    from checks import pin
    from house.laws import HALF_SATURATED
    from house.moment import memory
    from memory.places import PlaceFloor
    pin()
    rt = runtime()
    rt._frame_dt = DT                                              # судья — глаз: кадр держит увиденное своё время
    rt.live(1.0)
    world = World(seed, PlaceFloor.layout_width())
    out = {"own": 0, "named_enc": 0, "foreign_enc": 0, "false": 0, "kind": 0, "looks_unnamed": 0, "blind": 0,
           "place_ok": 0, "visits": 0}
    born_at: dict = {}                                             # клетка места → (место мира, круг), где родилась (истина судьи)
    now_lap = [0]

    def frame(view, at, saccade, p, event, walk=True):
        """Кадр судьи: тело прошло полвысоты глаза (стоит, пока учитель говорит), память мига (`house.moment.memory`), мир
        живёт кадр — входы мига начались."""
        rt.body.walked += 0.5 if walk else 0.0
        # переход между местами судьи — неожиданность из ряда вон, не разрыв (меньше `TORN`)
        memory(rt, {"view": np.zeros(D) if view is None else view, "at": (0.0, 0.0) if at is None else at,
                    "saccade": saccade, "field": STILL, "layout": world.layout(p),
                    "surprise": HALF_SATURATED if event else 0.0})
        rt.live(DT)
        here = rt.place.where()
        if here is not None and here not in born_at:               # клетка, которой судья ещё не видел, — рождена здесь
            born_at[here] = (p, now_lap[0])

    for lap in (0, 1):
        now_lap[0] = lap
        if lap == 1 and night:
            rt.sleep(NIGHT_S)
        for p in range(PLACES):
            frame(None, None, False, p, True)                      # граница места: событие мира
            for _ in range(TRANSIT_FRAMES - 1):
                frame(None, None, False, p, False)
            idx = [p * PER + j for j in range(PER)]
            said = {i: [] for i in idx}
            for _round in (0, 1):
                for i in idx:
                    th = world.things[i]
                    for f in range(FIX_FRAMES):
                        frame(world.view(i, lap), th["at"], f == 0, p, False)
                        if lap == 0 and _round == 0 and f == FIX_FRAMES - 1 and "word" in th:
                            laid = chat.read_into_field(rt, th["word"], "user_message")
                            while rt._clock < laid["end"]:                 # учитель говорит, пока глаз держит вещь
                                frame(world.view(i, lap), th["at"], False, p, False, walk=False)
                        if lap == 1:
                            said[i].append(rt.thing.looking_at(rt.law))
            cur = rt.place.where()                                 # клетка, где тело по органу места в конце визита
            if lap == 1:
                out["visits"] += 1                                 # тело в клетке, рождённой на круге 0 в том же месте мира
                out["place_ok"] += int(cur is not None and cur in born_at and born_at[cur] == (p, 0))
            for i in idx:
                if lap == 0:
                    continue
                out["blind"] += int(said[i][-1][1] is None)            # глаз ни на чём в конце фиксаций
                word = world.things[i].get("word")
                words = [s for s, _az, _item in said[i] if s]
                if word is not None:
                    out["named_enc"] += 1
                    out["own"] += int(word in words)
                    out["foreign_enc"] += int(any(s != word for s, _az, item in said[i] if s and item))
                else:
                    out["looks_unnamed"] += len(said[i])
                    kin = [not item and world.kind_of(s) == world.things[i]["kind"] for s, _az, item in said[i] if s]
                    out["kind"] += sum(kin)
                    out["false"] += len(kin) - sum(kin)
    return out


def _cosines(seed: int) -> str:
    """Сходство видов за вычетом фона — проверка мира, не органа."""
    from memory.places import PlaceFloor
    w = World(seed, PlaceFloor.layout_width())

    def c(a, b):
        a, b = a - w.bg, b - w.bg
        return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    same_visit = c(w.view(0, 0), w.view(0, 0))
    across = c(w.view(0, 0), w.view(0, 1))
    sibling = next(i for i in range(1, len(w.things)) if w.things[i]["kind"] == w.things[0]["kind"])
    kin = c(w.view(0, 0), w.view(sibling, 0))
    other = c(w.view(0, 0), w.view(1, 0))
    return f"в визите {same_visit:.2f} · через круг {across:.2f} · экземпляр рода {kin:.2f} · другой род {other:.2f}"


def run(ctx) -> list:
    if not mouth():
        return [Bar("имена в волнах", "рта нет — пропущено", "", None)]
    bars = [Bar("мир: сходство видов (сид 1)", _cosines(1), "", None)]
    res = {}
    for s in (1, 2, 3):
        for n in (False, True):
            res[(s, n)] = _life(s, n)
            gc.collect()
    for (s, n), r in res.items():
        bars.append(Bar(f"сид {s} {'с ночью' if n else 'без ночи'}",
                        f"своё {r['own']}/{r['named_enc']} встреч · чужое имя {r['foreign_enc']} · ложных {r['false']}/"
                        f"{r['looks_unnamed']} взглядов · родом {r['kind']} · встреч круга 1, где глаз ни на чём, {r['blind']} · "
                        f"место узнано "
                        f"{r['place_ok']}/{r['visits']}", "", None))
    own = all(r["own"] >= 0.5 * r["named_enc"] for r in res.values())
    false = all(r["false"] <= 0.01 * max(1, r["looks_unnamed"]) for r in res.values())
    night = all(res[(s, True)]["false"] <= res[(s, False)]["false"] for s in (1, 2, 3))
    return bars + [Bar("ⓐ круг 1: своё в ≥ половине встреч с названными",
                       " · ".join(f"{r['own']}/{r['named_enc']}" for r in res.values()), "≥ ½ везде", own),
                   Bar("ⓑ ложных имён на неназванных",
                       " · ".join(f"{r['false']}/{r['looks_unnamed']}" for r in res.values()), "≤ 1% везде", false),
                   Bar("ⓒ ночь не прибавляет ложных", " · ".join(
                       f"сид {s}: {res[(s, False)]['false']} → {res[(s, True)]['false']}" for s in (1, 2, 3)),
                       "с ночью ≤ без ночи", night)]
