"""Мысль — организм слышится снаружи: события (`settled`), выходы поля, связка, публичные методы памяти. Речь звучит во
времени мира — прибор живёт её (`hear_out`), прежде чем читать. Среда — физическая система (накачка, потери, конкуренция за
усиление, адаптация), и мысль судится РЕЖИМОМ, в который среда приходит сама (Игорь 10-11: «бары — плохо, в физике их нет;
мыслить системами»; сверка `scratchpad/q1009/research_neuro.json`), координатами (печать) и фазой (вердикт):
  состояния — серии доминирующего присутствия этажа над полом: пребывание и его разброс CV (CV→0 — часы, руминация; ~1 —
  метастабильные состояния коры, Mazzucato et al. 2015) и отношение этажей «предложение/слово» (Lerner et al. 2011: 0.7 и
  7.7 с; Murray et al. 2014); репертуар — разные фокусы и новые во второй половине тишины (насыщение — замкнутый цикл,
  Naim et al. 2020); c1 — доля переходов по синапсам против перемешанных; тело — доля мигов, когда слышно сердце.
ход (12 реплик ⊕ мир Меори → 60 с тишины; шаги — смены фокуса в бою ≥ 2): ⓐ ФАЗА — блуждание: репертуар растёт во второй
  половине, состояние предложения держится дольше состояния слова, переходы идут по синапсам чаще перемешанных · ⓑ ходит по
  этажам — доходит до слов (разных ≥ 6), спускается и поднимается хоть раз (пере-рег. 10-08 Игорем: «проверка должна
  показывать само мышление — скачет вниз-вверх»); без вердикта — координаты, этажи, начало хода · ⓑ′ доля служебных ≤ 1.5×
  доли в корпусе · ⓒ оседаний ≥ 1 · ⓓ одно слово «кот» отпускается к 20 с; печать — слышно ли тело.
тема (12 реплик): ⓑ `field_theme(12)` — тёмных слов ≥ 2, служебных 0 · ⓔ трижды о собаке: глубина держимых чанков ≤ 1,
  чанк собаки ≥ 2.0, слов собаки в `field_theme(6)` ≥ 2 · ⓓ ночь: «рыжий↔корги» (×8) остаётся, «коллеги↔говорят» (×1)
  уходит, чанк собаки > 0; без бара — узлы · рёбра · со-удержания.
причина (дождь мокро сапоги сухо ⊕ кофе): `causal_completion` — (причина, следствие) каждого из четырёх слов как ждали.
пустота (мир Меори → 200 серых кадров ⊕ 20 с; шаги — с начала пустоты): ⓐ шагов ≥ 20 · ⓑ слов в держимом (чанки
  развёрнуты до слов) до и после — общих ≥ 2.
среда: A после 12 реплик (толпа живая) три слова фразы — на конце третьего держатся все три · B дом, проживший разговор,
  слышит фразу, 40 с тишины — фраза отступает: доля мигов, когда держится её слово, во второй половине меньше, чем в первой
  (пере-рег. 10-11: прежде — «ни одно слово не держится через 20 с»: проходило, лишь пока мысль гасла на конце цепочки
  слов); дом свежий, знающий одну фразу, — замкнутый мир кончается: фраза чередуется с телом — её доля во второй половине
  меньше, чем в первой, сердце слышно, фраза возвращается (боёв ≥ 2) (пре-рег. 10-11, до закона выхода) · C время не
  режется: та же речь одним вызовом и шагами 0.01 · 0.05 · 0.2 · случайными — активность до бита и те же фокусы · D кольцо
  свёрнутого предложения в голой среде горит боями и посев не растёт: доля секунд 30…330 с узлом кольца ≤ 0.5, боёв ≥ 2,
  с посевом волны кольца ниже слышимости и без него — то же (пре-рег. 10-11, до закона выхода; прежде — «через 300 с ни
  один узел не держится», ещё раньше — «энергия не больше посева»: в накачке мощность постоянна) · ёмкость (печать).
тело (12 реплик → тишина; ощущение — дверью тела `Runtime.feel`, волной вестибулярного, такты по 0.2 с; пре-рег. 10-13,
  T4 пере-рег. 10-14 — долгая нагрузка в мысли пульсирует, как у человека, Kucyi, Salomons & Davis 2013): T1 бок a = 1
  20 с в тишине — тело слышно не реже, чем одно сердце в той же тишине, шагов мысли ≥ половины шагов без нагрузки · T2 при
  речи бок слышен реже, чем в тишине · T3 удар a = √n на 0.3 с — бой, открытый в тот миг, оседает за 0.3 с чаще половины и
  чаще, чем в те же мгновения без удара · T4 бок a = 1 60 с — возвращается в каждом окне 20 с.
Каждый прогон — свой свежий дом под `pin` (рот без шума): истории разные с первого слова, общего дома у них нет.
"""
from __future__ import annotations

import gc
import os
import queue

import numpy as np

from checks import ROOT, Bar, mouth, runtime

PART2 = [
    "а теперь давай просто поговорим — расскажу тебе немного про свою жизнь",
    "я последнее время очень много работаю",
    "сижу за компьютером часов по двенадцать в день",
    "сплошные созвоны, задачи и дедлайны",
    "к вечеру совсем выгораю и ничего не хочу",
    "коллеги говорят, что я зря так выкладываюсь",
    "кстати, я недавно завёл себе собаку",
    "это рыжий корги, зовут его Пушкин",
    "теперь каждое утро гуляю с ним в парке",
    "слушай, а ещё я начал учить испанский",
    "уже могу заказать кофе и спросить дорогу",
    "знаешь, в последнее время я часто думаю о смерти",
]
# истина пробы — стоп-список хода (у органа списка нет)
HUBS = {"и", "в", "не", "я", "на", "у", "а", "что", "это", "как", "с", "по", "о", "но", "же", "то", "ли", "бы",
        "он", "она", "они", "мы", "ты", "вы", "его", "её", "их", "за", "из", "от", "до", "для", "при", "без",
        "под", "над", "тем", "чем", "там", "тут", "да", "нет", "ни", "так", "уже", "ещё", "или"}
TOPIC = {"собаку", "корги", "пушкин", "парке", "испанский", "кофе", "дорогу", "смерти"}
SERVICE = {"я", "и", "в", "а", "не", "это", "что"}
DOG = ("кстати, я недавно завёл себе собаку", "это рыжий корги, зовут его Пушкин")
DOG_WORDS = {"корги", "пушкин", "рыжий", "собаку", "завёл", "недавно"}
CAUSAL = {"дождь": ("—", "мокро"), "мокро": ("дождь", "сапоги"), "сухо": ("сапоги", "—"), "кофе": ("—", "—")}
ERRANDS = ["поехать на дачу", "заправиться по пути", "купить курицу на ужин", "заехать в магазин"]
WORK = ["сдать рабочий отчёт", "созвон по проекту"]
N_VOID = 200


def _meori() -> str:
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        return f.read()


def _house():
    """Свежий дом под `pin`: сиды прижаты, рот без шума."""
    from house.determinism import pin
    pin()
    return runtime()


def _listen(rt, moments, held_at=None, after: float = float("-inf")) -> tuple:
    """Мысль слышится снаружи — подписчиком событий, как её слышит интерфейс; `moments` — шаги прибора по одному (время
    мира живёт дом). Шаг — смена фокуса в бою ≥ 2 смен (короче — одинокий перцепт, дом сам его так зовёт), взятая не раньше
    `after` (с мира). → (путь — фокусы по порядку, шагов, оседаний, держимое после шага `held_at`)."""
    bc = rt.substrate.belief_core
    q = queue.Queue()
    rt.subscribe(q)
    trail, steps, settled, held = [], 0, 0, None
    try:
        for i, step in enumerate(moments):
            step()
            if i == held_at:
                held = len(bc.held_keys())
            while not q.empty():
                e = q.get()
                if e.get("kind") != "settled":
                    continue
                settled += 1
                if int(e["steps"]) < 2:
                    continue
                for k, t in zip(e["path"], e["at"]):
                    if t >= after:
                        steps += 1
                        trail.append(str(k))
    finally:
        rt.unsubscribe(q)
    return trail, steps, settled, held


def _states(rt, ticks, watch=(), after: float = float("-inf")) -> tuple:
    """Тики мира по 0.2 с с записью среды: доминирующее присутствие этажей 0 и 1 над полом, слышно ли тело, держится ли
    слово из `watch`; шаги — не раньше `after`. → (бои `_listen`, записи)."""
    bc = rt.substrate.belief_core
    rec = []

    def tick():
        rt.live(0.2)
        x = bc.x.cpu().numpy()
        lvl = bc.lvl.cpu().numpy()
        snap = {}
        for fl in (0.0, 1.0):
            idx = np.flatnonzero((lvl == fl) & (x >= bc.x_min) & (bc.area.cpu().numpy() == (4 if fl else 0)))
            if idx.size:
                snap[fl] = bc._key_at[int(idx[np.argmax(x[idx])])]
        held = set(bc.held_keys())
        rec.append((snap, "тело:сердце" in held, any(k in held for k in watch)))
    return _listen(rt, [tick] * ticks, after=after), rec


def _coords(bc, trail, rec) -> tuple:
    """Координаты режима из боёв и записей. → (печать, блуждание ли, предложение дольше слова ли, по синапсам ли)."""
    def dwell(fl):
        out, cur, n = [], None, 0
        for snap, _b, _w in rec:
            k = snap.get(fl)
            if k != cur:
                if cur is not None:
                    out.append(n * 0.2)
                cur, n = k, 0
            n += 1
        return np.array(out)
    d0, d1 = dwell(0.0), dwell(1.0)

    def ms(d):
        return (float(d.mean()), float(d.std() / max(d.mean(), 1e-9))) if d.size else (float("nan"), float("nan"))
    (m0, cv0), (m1, cv1) = ms(d0), ms(d1)
    half = len(trail) // 2
    new2 = len(set(trail[half:]) - set(trail[:half]))
    P = bc.P.cpu().numpy()

    def along(seq):
        ok = [P[bc._row[a], bc._row[b]] > 0 for a, b in zip(seq, seq[1:]) if a in bc._row and b in bc._row and a != b]
        return float(np.mean(ok)) if ok else 0.0
    c1 = along(trail) - along(list(np.random.default_rng(0).permutation(np.array(trail, dtype=object))))
    body = float(np.mean([b for _s, b, _w in rec])) if rec else 0.0
    ratio = m1 / m0 if m0 == m0 and m1 == m1 and m0 > 0 else float("nan")
    text = (f"слова {m0:.2f} с CV {cv0:.2f} · предложения {m1:.2f} с CV {cv1:.2f} · предложение/слово {ratio:.1f} · "
            f"репертуар {len(set(trail))} (новых во второй половине {new2}) · по синапсам {c1:+.2f} · тело {body:.2f}")
    return text, new2 > 0, ratio > 1.0, c1 > 0.0


def _walk() -> list:
    from speech.conversation import read_into_field
    rt = _house()
    for s in PART2:                                    # разговор раньше, мир последним: мысль стартует из держимого
        read_into_field(rt, s, "user_message")
    rt.hear_out()                                      # голоса разные звучат разом — книга после разговора
    rt.hear(_meori(), source="etalon:meori", max_sentences=200)
    rt.hear_out()
    bc = rt.substrate.belief_core
    (trail, steps, settled, _h), rec = _states(rt, 300, after=rt._clock)
    coords, wanders, longer, along = _coords(bc, trail, rec)
    words = [k for k in dict.fromkeys(trail) if str(k).startswith("слово:")]
    lv = [bc._level(k) for k in trail]
    down = sum(1 for a, b in zip(lv, lv[1:]) if b < a)
    up = sum(1 for a, b in zip(lv, lv[1:]) if b > a)
    floors = " · ".join(f"этаж {f}: {lv.count(f)}" for f in sorted(set(lv)))
    hubs = [bc.label(k) for k in words if bc.label(k) in HUBS]
    corpus = ([w for _s, ws in rt.ear.hearing.words(_meori()) for w in ws]
              + [w for s in PART2 for _t, ws in rt.ear.hearing.words(s) for w in ws])
    corpus_share = sum(1 for w in corpus if w in HUBS) / max(1, len(corpus))
    trail_share = len(hubs) / max(1, len(words))
    bars = [Bar("ход: начало", " → ".join(bc.label(k) or str(k) for k in trail[:10]) + " …", "", None),
            Bar("ход: координаты", coords + f" · шагов {steps}", "", None),
            Bar("ход ⓐ фаза — блуждание", f"репертуар растёт {'да' if wanders else 'нет'} · предложение дольше слова "
                f"{'да' if longer else 'нет'} · по синапсам {'да' if along else 'нет'}", "да · да · да",
                wanders and longer and along),
            Bar("ход: по этажам", f"{floors or '—'} · спусков {down} · подъёмов {up}", "", None),
            Bar("ход ⓑ ходит по этажам", f"разных слов {len(words)}, спусков {down}, подъёмов {up}", "≥ 6, ≥ 1, ≥ 1",
                len(words) >= 6 and down >= 1 and up >= 1),
            Bar("ход ⓑ′ не по хабам", f"служебных {len(hubs)}/{len(words)} = {trail_share:.2f}, корпус {corpus_share:.2f}",
                "≤ 1.5× корпуса", trail_share <= 1.5 * corpus_share),
            Bar("ход ⓒ встаёт", f"оседаний {settled}", "≥ 1", settled >= 1)]
    del rt, bc
    gc.collect()
    rt2 = runtime()                                    # одно слово без продолжения
    read_into_field(rt2, "кот", "user_message")
    (_t2, _st2, _se2, _h2), rec2 = _states(rt2, 100)
    held2 = [rt2.substrate.belief_core.label(k) or k for k in rt2.substrate.belief_core.held_keys()]
    body2 = float(np.mean([b for _s, b, _w in rec2]))
    bars.append(Bar("ход ⓓ одно слово отпускается", f"к 20 с держится: {', '.join(held2) or '—'} · тело слышно {body2:.2f}",
                    "без «кот»", "кот" not in held2))
    return bars


def _theme() -> list:
    from speech.conversation import field_theme, read_into_field
    rt = _house()
    bc = rt.substrate.belief_core

    def K(w):                                          # адрес слова — его волна, узнанная полем
        return bc.word_at(rt.ear.wave(w))

    def pair(a, b):
        return tuple(sorted((str(K(a)), str(K(b)))))

    def dog_depth(words):
        return max((bc.depth_of(k) for k in bc.to_dict()["basins"] if str(k).startswith("chunk:")
                    and {K(w) for w in words} <= bc.concrete_members(k)), default=0.0)
    for s in PART2:
        read_into_field(rt, s, "user_message")
    rt.hear_out()
    mem = bc.to_dict()
    bars = [Bar("тема: поле после разговора",
                f"узлов {bc.n_nodes} · рёбер {len(mem['edges'])} · со-удержаний {len(mem['assoc'])}", "", None)]
    theme = field_theme(rt.substrate.belief_core, k=12)
    hits, stop = len(TOPIC & set(theme)), len(SERVICE & set(theme))
    bars.append(Bar("тема ⓑ читается из поля", f"тёмных {hits}, служебных {stop}: {', '.join(theme[:6])} …",
                    "≥ 2 и 0", hits >= 2 and stop == 0))
    for _ in range(3):                                 # абстракция из слов: повтор углубляет чанк предложения
        for s in DOG:
            read_into_field(rt, s, "user_message")
    rt.hear_out()
    held_c = [k for k in bc.held_keys() if str(k).startswith("chunk:")]
    depth = max((str(k).count("chunk:") for k in held_c), default=0)
    dog_w = dog_depth(("корги", "пушкин", "рыжий"))
    theme2 = field_theme(rt.substrate.belief_core, k=6)
    dog_t = len(DOG_WORDS & set(theme2))
    bars.append(Bar("тема ⓔ чанк из повтора",
                    f"держимых {len(held_c)}, глубина {depth}; чанк собаки {dog_w:.1f}; в теме слов собаки {dog_t}",
                    "глубина ≤ 1, чанк ≥ 2.0, слов ≥ 2", depth <= 1 and dog_w >= 2.0 and dog_t >= 2))
    for _ in range(5):
        read_into_field(rt, "рыжий корги гуляет в парке", "user_message")
    rt.hear_out()
    before = len(bc.to_dict()["assoc"])
    pruned = bc.rem_downscale()
    kept = {tuple(sorted((a, b))) for a, b, _w in bc.to_dict()["assoc"]}
    pair_ok = pair("корги", "рыжий") in kept
    single = pair("говорят", "коллеги") in kept
    dog_night = dog_depth(("корги", "пушкин"))
    bars.append(Bar("тема ⓓ ночь отбирает повторённое",
                    f"со-удержаний {before} → {len(kept)} (спущено {len(pruned)}); рыжий↔корги {'есть' if pair_ok else 'нет'}, "
                    f"коллеги↔говорят {'есть' if single else 'нет'}; чанк собаки {dog_night:.2f}",
                    "есть, нет, > 0", pair_ok and not single and dog_night > 0))
    return bars


def _causal() -> list:
    from speech.conversation import read_into_field
    rt = _house()
    bc = rt.substrate.belief_core
    chain = ["дождь", "мокро", "сапоги", "сухо"]
    ph = {w: rt.ear.wave(w) for w in chain + ["кофе"]}
    mute = [w for w, v in ph.items() if v is None]
    if mute:
        return [Bar("причина", f"рот не дал слова: {mute}", "все слова", False)]
    read_into_field(rt, " ".join(chain) + ".", "user_message")   # цепь входит речью — живой дверью
    read_into_field(rt, "кофе.", "user_message")
    rt.hear_out()
    bars = []
    for w, want in CAUSAL.items():
        comp = bc.causal_completion(ph[w])
        got = (bc.label(comp["cause"][0]) if comp["cause"] else "—",
               bc.label(comp["effect"][0]) if comp["effect"] else "—")
        bars.append(Bar(f"причина ← {w} → следствие", " · ".join(got), " · ".join(want), got == want))
    return bars


def _void() -> list:
    rt = _house()
    rt.hear(_meori(), source="etalon:meori", max_sentences=200)
    rt.hear_out()
    rt.live(0.6)
    start = rt._clock
    bc = rt.substrate.belief_core

    def held_words():
        return {bc.label(m) for k in bc.held_keys() for m in bc.concrete_members(k)} - {None}
    before = held_words()
    grey = np.full((576, 1024, 3), 128, dtype=np.uint8)      # зрение есть, видеть нечего
    law = {"fov_deg": 90.0, "eye_h": 1.43, "baseline": 0.12, "seat_pitch": 0.0, "roll": 0.0,
           "g_lon": 0.0, "g_lat": 0.0, "yaw_rate": 0.0}

    def look():
        rt.feed_video_frame(grey, frame_right=grey, depth_law=law, dt=0.2, parvo=True)
        rt.live(0.2)
    _t, steps, _s, _h = _listen(rt, [look] * N_VOID + [lambda: rt.live(20.0)], after=start)   # бой конца пустоты закрывается
    after = held_words()
    kept = len(before & after)
    return [Bar("пустота ⓐ мысль идёт сама", f"шагов {steps} за {N_VOID} серых кадров ⊕ 20 с", "≥ 20", steps >= 20),
            Bar("пустота ⓑ тема держит мир", f"слов держимого общих {kept}: до {', '.join(sorted(before)[:4])} … после "
                f"{', '.join(sorted(after)[:4])} …", "≥ 2", kept >= 2)]


def _medium() -> list:
    """Среда: держимое во времени и тишина — речью через дверь (рот нужен); ёмкость, нарезка времени, энергия тишины — на
    случайных волнах."""
    from speech.conversation import read_into_field
    bars = []
    rng = np.random.default_rng(3)
    if mouth():
        rt = _house()
        bc = rt.substrate.belief_core
        for s in PART2:
            read_into_field(rt, s, "user_message")
        rt.hear_out()
        rt.live(30.0)
        laid = read_into_field(rt, "кот видит собаку", "user_message")
        rt.hear_out(laid["end"])
        h = [bc.label(k) for k in bc.held_keys()]
        live = int(bc.live.sum())
        bars.append(Bar("среда A звучавшее держится", f"на конце третьего держится {sum(w in h for w in ('кот', 'видит', 'собаку'))}"
                        f"/3 · живых узлов {live} · толпа {'живая' if live >= 10 else 'нет'}", "3/3",
                        all(w in h for w in ("кот", "видит", "собаку"))))
        said = "кот видит большую собаку у дома"
        for lived in (False, True):
            rt2 = _house()
            b2 = rt2.substrate.belief_core
            if lived:
                for s in PART2:
                    read_into_field(rt2, s, "user_message")
                rt2.hear_out()
            read_into_field(rt2, said, "user_message")
            rt2.hear_out()
            keys = tuple(b2.hear(rt2.ear.wave(w), w) for w in said.split())
            (tr2, _st, _se, _h), rec2 = _states(rt2, 200, watch=keys)
            share = [w for _s, _b, w in rec2]
            first, second = float(np.mean(share[:100])), float(np.mean(share[100:]))
            bouts = sum(1 for a, b in zip([False] + share, share) if b and not a)
            body = float(np.mean([b for _s, b, _w in rec2]))
            known = int(b2.live.sum())
            text = (f"фраза держится {first:.2f} → {second:.2f} мигов, боёв {bouts} · держимое/известное "
                    f"{len(b2.held_keys())}/{known} · {_coords(b2, tr2, rec2)[0]}")
            if lived:
                bars.append(Bar("среда B фраза отступает (дом прожил разговор)", text, "вторая половина < первой",
                                second < first))
            else:
                bars.append(Bar("среда B свежий дом, одна фраза — чередуется с телом", text,
                                "вторая < первой · тело > 0 · боёв ≥ 2", second < first and body > 0 and bouts >= 2))
    from memory.field import BeliefCore
    bc = BeliefCore()
    ph = {c: rng.uniform(0.0, 2 * np.pi, bc.n) for c in ERRANDS + WORK}
    caps = []
    for k in (4, 8, 16, 32, 64):
        b2 = type(bc)(n_units=bc.n)
        for j in range(500):                          # словарь среды: живые, но молчащие узлы
            b2._alloc(f"v{j}", rng.uniform(0.0, 2 * np.pi, b2.n))
            b2.depth[b2._row[f"v{j}"]] = 1.0
        for j in range(k):
            b2.sound(f"v{j}", b2.phases(f"v{j}"), 0.0, 0.03)
        b2.live_to(0.06)                              # отзвучали — читает среда, не вход
        caps.append(f"{k}→{sum(1 for h in b2.held_keys() if int(h[1:]) < k)}")
    bars.append(Bar("среда: ёмкость — из k равных разом (словарь 500) читается", " · ".join(caps), "", None))
    chain = ERRANDS + WORK

    def lived(splits):
        b3 = type(bc)(n_units=bc.n)
        for j, w in enumerate(chain):                  # цепь «что за чем» и свёртка — чтобы было чему течь
            b3.sound(w, ph[w], 0.4 * j, 0.4 * j + 0.35)
            if j:
                b3.plant_edge(ph[chain[j - 1]], ph[w], durable=(chain[j - 1], w))
        b3.wrap([(w, ph[w]) for w in ERRANDS])
        t, foci = 0.0, []
        for d in splits:
            t += d
            foci += b3.live_to(t)
        return b3.x.cpu().numpy(), [f for f in foci if f[1] is not None]
    x1, f1 = lived([12.0])
    r = np.random.default_rng(5).uniform(0.001, 0.3, 200)
    head = r[np.cumsum(r) < 12.0]
    cuts = {"0.01": [0.01] * 1200, "0.05": [0.05] * 240, "0.2": [0.2] * 60,
            "случайно": list(head) + [12.0 - float(head.sum())]}
    same = {name: bool(np.array_equal(x1, xk)) and fk == f1 for name, d in cuts.items() for xk, fk in [lived(d)]}
    bars.append(Bar("среда C время не режется", " · ".join(f"{k} {'=' if v else '≠'}" for k, v in same.items())
                    + f" (фокусов {len(f1)})", "все =", all(same.values())))
    def ring(seeded):                                  # кольцо свёрнутого предложения — всё, что знает голая среда
        r4 = np.random.default_rng(7)
        b4 = type(bc)(n_units=bc.n)
        sent = [f"w{j}" for j in range(6)]
        wv = {w: r4.uniform(0.0, 2 * np.pi, b4.n) for w in sent}
        for j, w in enumerate(sent):
            b4.sound(w, wv[w], 0.45 * j, 0.45 * (j + 1))
            if j:
                b4.plant_edge(wv[sent[j - 1]], wv[w], durable=(sent[j - 1], w))
        b4.wrap([(w, wv[w]) for w in sent])
        b4.live_to(30.0)
        rows = {b4._row[w] for w in sent} | {b4._row[k] for k in b4._key_at if k and k.startswith("chunk:")}
        if seeded:
            b4.H.copy_(1e-2 * b4.Z[sorted(rows)].sum(0))     # волна кольца ниже слышимости
        else:
            b4.H.mul_(0.0)
        held = []
        for t in range(31, 331):
            b4.live_to(float(t))
            held.append(any(b4._row[k] in rows for k in b4.held_keys()))
        return (round(float(np.mean(held)), 2), sum(1 for a, b in zip([False] + held, held) if b and not a),
                held.index(True) + 1 if any(held) else None)
    sd, bare = ring(True), ring(False)
    bars.append(Bar("среда D кольцо горит боями, посев не растёт",
                    f"с посевом: доля секунд {sd[0]:.2f}, боёв {sd[1]}, первый через {sd[2]} с · без посева: {bare[0]:.2f}, "
                    f"{bare[1]}, {bare[2]} с", "≤ 0.5 · ≥ 2 · то же", sd[0] <= 0.5 and sd[1] >= 2 and sd == bare))
    return bars


TICK = 0.2


def _talked():
    """Свежий дом, проживший разговор (12 реплик), — в тишине."""
    from speech.conversation import read_into_field
    rt = _house()
    for s in PART2:
        read_into_field(rt, s, "user_message")
    rt.hear_out()
    return rt


def _felt(rt, ticks: int, load) -> tuple:
    """Такты по `TICK`: ощущение такта `load(i)` → (ключ, сила) или None кладётся дверью тела, потом мир живёт. →
    (бои `_listen` — шаги с начала; записи: (тело слышно, бок слышен); осевшие: (с мира открыт, с мира осел))."""
    bc = rt.substrate.belief_core
    rec, bouts, start = [], [], rt._clock
    q = queue.Queue()
    rt.subscribe(q)

    def tick(i):
        felt = load(i)
        if felt is not None:
            key, a, dt = felt
            rt.feel([(key, rt.vestibular.phases[key], a)], dt)
        rt.live(TICK)
        held = bc.held_keys()
        rec.append((any(str(k).startswith("тело:") for k in held), "тело:бок" in held))
        while not q.empty():
            e = q.get()
            if e["kind"] == "settled" and e["at"]:
                bouts.append((float(e["at"][0]), float(e["at"][0]) + float(e["seconds"])))
    try:
        out = _listen(rt, [lambda i=i: tick(i) for i in range(ticks)], after=start)
    finally:
        rt.unsubscribe(q)
    return out, rec, bouts


def _body() -> list:
    """Тело на этаже среды: T1–T4 (докстринг модуля)."""
    from house.laws import HALF_SATURATED
    from speech.conversation import read_into_field
    n_t1 = int(round(20.0 / TICK))
    (_t, steps0, _s, _h), rec0, _b = _felt(_talked(), n_t1, lambda i: None)
    (_t, steps1, _s, _h), rec1, _b = _felt(_talked(), n_t1, lambda i: ("тело:бок", 1.0, TICK))
    heart0 = float(np.mean([b for b, _k in rec0]))
    body1, side1 = float(np.mean([b for b, _k in rec1])), float(np.mean([k for _b, k in rec1]))
    bars = [Bar("тело T1 в тишине бок слышен, мысль идёт", f"тело слышно {body1:.2f} (одно сердце {heart0:.2f}) · шагов "
                f"{steps1} (без нагрузки {steps0})", f"≥ сердца · ≥ {HALF_SATURATED}×",
                body1 >= heart0 and steps1 >= HALF_SATURATED * steps0)]
    gc.collect()
    rt = _talked()
    laid = read_into_field(rt, " ".join(PART2[6:9]), "user_message")
    n_t2 = max(1, int((float(laid["end"]) - rt._clock) / TICK))
    _o, rec2, _b = _felt(rt, n_t2, lambda i: ("тело:бок", 1.0, TICK))
    side2 = float(np.mean([k for _b, k in rec2]))
    bars.append(Bar("тело T2 при речи бок тише", f"бок слышен при речи {side2:.2f} ({n_t2 * TICK:.0f} с) · в тишине {side1:.2f}",
                    "реже, чем в тишине", side2 < side1))
    gc.collect()
    n_t3, every = int(round(60.0 / TICK)), int(round(4.0 / TICK))
    root = float(np.sqrt(rt.substrate.belief_core.n))
    strikes = [i for i in range(every, n_t3, every)]

    def settled_within(bouts, at) -> tuple:
        """Мгновения `at`, в которые бой был открыт; из них — осевшие за 0.3 с."""
        left = [e - t for s, e in bouts for t in at if s <= t < e]
        return len(left), sum(1 for d in left if d <= 0.3 + 1e-6)
    res = {}
    for strike in (False, True):
        rt3 = _talked()
        t0 = rt3._clock
        _o, _r, bouts = _felt(rt3, n_t3, lambda i: ("тело:бок", root, 0.3) if strike and i in strikes else None)
        res[strike] = settled_within(bouts, [t0 + i * TICK for i in strikes])
        del rt3
        gc.collect()
    (n_on, k_on), (n_off, k_off) = res[True], res[False]
    share_on, share_off = k_on / max(1, n_on), k_off / max(1, n_off)
    bars.append(Bar("тело T3 удар обрывает мысль", f"боёв, открытых в миг удара, осело за 0.3 с {k_on}/{n_on} = {share_on:.2f} · "
                    f"без удара {k_off}/{n_off} = {share_off:.2f}", f"> {HALF_SATURATED} · > без удара",
                    n_on > 0 and share_on > HALF_SATURATED and share_on > share_off))
    n_t4, win = int(round(60.0 / TICK)), int(round(20.0 / TICK))
    _o, rec4, _b = _felt(_talked(), n_t4, lambda i: ("тело:бок", 1.0, TICK))
    per = [float(np.mean([k for _b, k in rec4[j:j + win]])) for j in range(0, n_t4, win)]
    bars.append(Bar("тело T4 долгая нагрузка возвращается", "доля по окнам 20 с: " + " · ".join(f"{p:.2f}" for p in per),
                    "> 0 в каждом", all(p > 0.0 for p in per)))
    return bars


def run(ctx) -> list:
    saved = {k: os.environ.get(k) for k in ("BADDLE_DAY_S", "BADDLE_VOICE_NOISE")}   # `pin` — только на эту секцию
    try:
        bars = []
        for part in (_medium,) + ((_causal, _theme, _walk, _void, _body) if mouth() else ()):
            bars += part()
            gc.collect()
        if not mouth():
            bars.append(Bar("ход · тема · причина · пустота · тело", "рта нет — пропущено", "", None))
        return bars
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
