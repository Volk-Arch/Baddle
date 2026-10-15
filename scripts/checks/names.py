"""Имена в волнах — вещи и места без симулятора (Игорь 10-13: «гнать чисто в волну без симулятора и проверять, куда что
скатывается и узнаётся»). Судья играет глаз и взгляд: кладёт виды вещей и раскладки мест в тот же тракт мига, что и зрение
(`ThingFloor.moment` → `ThingFloor.attend` → `PlaceFloor.moment`; файлы едут `ThingFloor.carry`), учитель говорит слово речью (`read_into_field`), рот читается `looking_at`. Истина — по
построению мира, а не позой записи: хаоса взгляда и узкой истины судьи записи здесь нет.
Мир (сид): маршрут из 8 мест, в каждом 3 вещи разных родов, всякий род — в трёх местах (двери похожи); вещь названа своим
словом, род — лишь сходство вида. Вид = общий фон ⊕ род ⊕ свой ⊕ ракурс визита ⊕ шум кадра; сходство за вычетом фона: в
визите 0.9 · та же вещь через круг 0.6 · другой экземпляр рода 0.35 · другой род 0 (пре-рег. 10-13). Место = общий фон
улицы ⊕ своё ⊕ шум кадра (своё через круг 0.96 · чужое 0.40). Визит: каждую вещь глаз берёт двумя фиксациями по кругу (саккада
прочь и назад, 0.4 с — тот же файл); переход между местами — 2 с с событием мира на первом кадре (файлы гаснут).
Круг 0: учитель называет 12 вещей из 24, пока глаз держит вещь. Ночь — или нет. Круг 1: учителя нет.
Бары (роадмап V · 10, пре-рег. 10-13): ⓐ на круге 1 рот называет своё в ≥ половине встреч с названными вещами · ⓑ ложных
имён ≤ 1 % взглядов на неназванные · ⓒ ночь не прибавляет ложных ни на одном из трёх сидов. Печать: куда скатилась встреча
круга 1 (своя яма · чужая · новая), где тело по органу места, сходство видов, как они легли в периринальной волне.
"""
from __future__ import annotations

import gc

import numpy as np

from checks import Bar, mouth, pinned, runtime

PLACES, PER, KINDS, D = 8, 3, 8, 1024
WORDS = ("дом", "сад", "лес", "мост", "угол", "двор", "куст", "столб", "забор", "окно", "дверь", "крыша")
#: веса вида за вычетом фона (сумма квадратов 1): род · свой · ракурс визита · шум кадра — пре-рег. 10-13
W_KIND, W_OWN, W_VISIT, W_FRAME = np.sqrt(0.35), np.sqrt(0.25), np.sqrt(0.30), np.sqrt(0.10)
FIX_FRAMES, TRANSIT_FRAMES, DT = 4, 40, 0.05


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
    from memory.places import PlaceFloor
    pin()
    rt = runtime()
    rt.live(1.0)
    bc = rt.substrate.belief_core
    world = World(seed, PlaceFloor.layout_width())
    bc.prepare(D)
    thing = rt.thing
    walked = [0.0]
    out = {"own": 0, "named_enc": 0, "foreign_enc": 0, "false": 0, "looks_unnamed": 0, "settled": {}, "place_ok": 0,
           "visits": 0, "key0": {}}
    born_at: dict = {}                                             # клетка места → (место мира, круг), где родилась (истина судьи)
    now_lap = [0]

    def frame(view, at, saccade, p, event):
        walked[0] += 0.5
        with rt._core:
            w = thing.moment(view, None if at is None else (at[0], at[1], 0.05), saccade, rt.place.where(), rt.gaze.fixation)
            # переход между местами судьи — неожиданность из ряда вон, не разрыв (меньше `TORN`)
            n0 = rt.place._cells.next
            rt.place.moment(world.layout(p), walked[0], HALF_SATURATED if event else 0.0, rt._clock)
            for cid in range(n0, rt.place._cells.next):
                born_at[cid] = (p, now_lap[0])
        thing.carry(lambda wh: np.zeros_like(wh), DT, rt.gaze.fixation)
        rt.live(DT)
        return w

    for lap in (0, 1):
        now_lap[0] = lap
        if lap == 1 and night:
            with rt._core:
                rt.sleep()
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
                        w = frame(world.view(i, lap), th["at"], f == 0, p, False)
                        if lap == 0 and _round == 0 and f == FIX_FRAMES - 1 and "word" in th:
                            thing.attend(w, world.view(i, lap), rt.gaze.fixation)
                            chat.read_into_field(rt, th["word"], "user_message")
                            rt.hear_out()
                        if lap == 1:
                            said[i].append(thing.looking_at(rt.gaze.fixation, rt.law)[0])
            cur = rt.place.where()[0]                              # клетка, где тело по органу места в конце визита
            if lap == 1:
                out["visits"] += 1
                wi = rt.place.where_am_i()                         # узнана клетка круга 0 того же места мира
                out["place_ok"] += int(cur is not None and wi is not None and bool(wi[0]) and cur in born_at
                                       and born_at[cur] == (p, 0))
            for i in idx:
                w = thing._things.at_well(world.things[i]["at"])      # сон сменяет хранилище файлов — читать заново
                key = thing._of[w] if w is not None and w in thing._of else None
                if lap == 0:
                    out["key0"][i] = key
                    continue
                k0 = out["key0"][i]
                where = ("нет" if key is None else "своя" if key == k0 else
                         "новая" if key not in out["key0"].values() else "чужая")
                out["settled"][where] = out["settled"].get(where, 0) + 1
                word = world.things[i].get("word")
                words = [s for s in said[i] if s]
                if word is not None:
                    out["named_enc"] += 1
                    out["own"] += int(word in words)
                    out["foreign_enc"] += int(any(s != word for s in words))
                else:
                    out["looks_unnamed"] += len(said[i])
                    out["false"] += len(words)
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
    with pinned():                                     # ручки `pin` — только на эту секцию
        bars = [Bar("мир: сходство видов (сид 1)", _cosines(1), "", None)]
        res = {}
        for s in (1, 2, 3):
            for n in (False, True):
                res[(s, n)] = _life(s, n)
                gc.collect()
        for (s, n), r in res.items():
            st = r["settled"]
            bars.append(Bar(f"сид {s} {'с ночью' if n else 'без ночи'}",
                            f"своё {r['own']}/{r['named_enc']} встреч · чужое имя {r['foreign_enc']} · ложных {r['false']}/"
                            f"{r['looks_unnamed']} взглядов · встречи круга 1: своя яма {st.get('своя', 0)}, чужая "
                            f"{st.get('чужая', 0)}, новая {st.get('новая', 0)}, не осмотрена {st.get('нет', 0)} · место узнано {r['place_ok']}/{r['visits']}",
                            "", None))
        own = all(r["own"] >= 0.5 * r["named_enc"] for r in res.values())
        false = all(r["false"] <= 0.01 * max(1, r["looks_unnamed"]) for r in res.values())
        night = all(res[(s, True)]["false"] <= res[(s, False)]["false"] for s in (1, 2, 3))
        bars += [Bar("ⓐ круг 1: своё в ≥ половине встреч с названными",
                     " · ".join(f"{r['own']}/{r['named_enc']}" for r in res.values()), "≥ ½ везде", own),
                 Bar("ⓑ ложных имён на неназванных",
                     " · ".join(f"{r['false']}/{r['looks_unnamed']}" for r in res.values()), "≤ 1% везде", false),
                 Bar("ⓒ ночь не прибавляет ложных", " · ".join(
                     f"сид {s}: {res[(s, False)]['false']} → {res[(s, True)]['false']}" for s in (1, 2, 3)),
                     "с ночью ≤ без ночи", night)]
        return bars
