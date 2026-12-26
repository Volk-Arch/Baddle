"""Мысль — СНАРУЖИ (пере-рег. 10-23, Игорь: «переписывай судей на выходы»): прибор слышит организм так, как его слышат рот и
интерфейс — бои мысли (события `settled`: путь, часы, длительность) и их голос (`speech.language.voice`), что дом держит
(`Runtime.held`: тема, тело), тема (`Runtime.theme`), сказанное ртом (события `thought`). Внутренности среды (матрица потока,
синапсы, этажи, масса, входы мира) не читаются: бар, которому нужно устройство среды, судит устройство, а не мысль. Голая
среда (стенды C, D) — проверка закона ядра, не дома: время не режется, мысль в тишине не гаснет и посев её не растит.
ТЕМА — звезда держимого со следом целых: след реплики живёт десятки секунд, поэтому «мысль держит X сейчас» судят БОИ (их
голос), тема — лишь как тема рта (пере-рег. 10-23 по рецензии).
ход (12 реплик ⊕ мир Меори → 60 с тишины; шаг — смена фокуса в бою ≥ 2; бои, открытые в тишине): ⓐ блуждание — во второй
  половине шагов новые слова · ⓑ ходит по этажам — разных слов ≥ 6, внутри боя между разными часами переходов слово→целое и
  целое→слово по разу · ⓑ′ служебных ≤ 1.5× корпуса · ⓒ оседаний ≥ 1 · ⓓ «рыжий кот спит» в свежем доме: на конце звука «кот» в
  теме, к 20 с — нет · ⓔ тело на ходу (отолиты записи): доля многошаговых боёв слов ≥ 0.7× прогулки, Σ шагов ≥ ½×, боёв
  слов ≥ 1.
тема (12 реплик): ⓑ тёмных ≥ 2, служебных 0 · ⓔ трижды о собаке — слов собаки в теме(6) ≥ 2 · ⓓ ночь (`NIGHT_S`) отбирает
  повторённое: дом до ночи и после неё сохранён связкой, каждая подсказка — своему загруженному дому, тема(12): «рыжий» (пара ×9) после
  ночи поднимает в тему «корги»; «коллеги» (×1) поднимает «говорят» до ночи и не поднимает после (не поднимает и до ночи —
  уход не судится, печать).
причина (дождь мокро сапоги сухо ⊕ кофе): каждая подсказка — своему дому, загруженному из одной связки после цепи (пере-рег.
  10-23 по сырому потоку: в живом доме после 10 с тишины слова цепи уже держались — держимое не зажигается, бой его не
  видит; подсказки слышали друг друга); окно 3 с от начала звука подсказки, бои дожидаются оседания; вперёд — первое
  посещённое слово цепи дальше подсказки, назад — ближе (печать): дождь→мокро, мокро→сапоги, сухо→—, кофе→— (у «—» мысль
  обязана куда-то пойти: осел бой с фокусом не подсказки). Кофе услышан после цепи: впереди у него нет ничего (прежде —
  индекс −1, и любое слово цепи шло «вперёд»: бар не проходил никогда); назад — печать (по TCM ждём сухо, лаг −1).
пустота (мир Меори → 200 серых кадров ⊕ 20 с): ⓐ шагов ≥ 20 · ⓑ мысль держит мир — общих слов боёв 10 с до пустоты и
  последних 20 с ≥ 2.
среда: A после разговора фраза «кот видит собаку» — «кот» и «видит» (слов разговора в ней нет) вошли в тему на её конце ·
  B фраза в тишине отступает: доля боёв, чей голос несёт слово фразы (не слово разговора), во второй половине 40 с меньше
  (медиана по семи особям < 0); свежий дом, знающий одну фразу, — тело слышно у всех, боёв фразы порознь (между ними бой
  другого или тишина) ≥ 2 у большинства · C время не режется (закон ядра, голая среда) · D кольцо в голой среде горит
  боями, посев не растёт (закон ядра) · ёмкость (печать).
тело (12 реплик → тишина; ощущение дверью тела, такты 0.2 с): T1 бок 20 с — бок слышен (`held` тела), тело не реже сердца,
  шагов ≥ ½ без нагрузки · T2 при речи бок слышен реже, чем в тишине за тот же отрезок от начала нагрузки (пере-рег. 10-23:
  начало ловится горбом через 2–4 с в обоих; окно речи короче — горб занимал в нём долю больше) · T3 удар √n на 0.3 с — бой, открытый в тот миг, оседает за 0.3 с чаще
  половины и чаще, чем без удара · T4 бок 60 с — возвращается в каждом окне 20 с.
голос ⓔ (рот-заглушка): 60 с тишины после разговора — своих фраз ≥ 2, доля эха ≤ ½.
Каждый прогон — свой свежий дом под `pin` в полдень мира прибора.
"""
from __future__ import annotations

import gc
import os
import queue
import tempfile

import numpy as np

from _tracts import LIFE                            # разговор о жизни — 12 реплик корпуса чата, слово в слово
from checks import NIGHT_S, ROOT, Bar, echo, mouth, runtime

# истина пробы — стоп-список хода (у органа списка нет)
HUBS = {"и", "в", "не", "я", "на", "у", "а", "что", "это", "как", "с", "по", "о", "но", "же", "то", "ли", "бы",
        "он", "она", "они", "мы", "ты", "вы", "его", "её", "их", "за", "из", "от", "до", "для", "при", "без",
        "под", "над", "тем", "чем", "там", "тут", "да", "нет", "ни", "так", "уже", "ещё", "или"}
TOPIC = {"собаку", "корги", "пушкин", "парке", "испанский", "кофе", "дорогу", "смерти"}
SERVICE = {"я", "и", "в", "а", "не", "это", "что"}
DOG = ("кстати, я недавно завёл себе собаку", "это рыжий корги, зовут его Пушкин")
DOG_WORDS = {"корги", "пушкин", "рыжий", "собаку", "завёл", "недавно"}
CHAIN = ["дождь", "мокро", "сапоги", "сухо"]
WINDOW_S = 3.0                                      # окно причины от начала звука подсказки
NEXT = {"дождь": "мокро", "мокро": "сапоги", "сухо": "—", "кофе": "—"}
ERRANDS = ["поехать на дачу", "заправиться по пути", "купить курицу на ужин", "заехать в магазин"]
WORK = ["сдать рабочий отчёт", "созвон по проекту"]
N_VOID = 200
B_SEEDS = (42, 1, 2, 3, 4, 5, 6)                    # особи «среды B»: одна особь — хаос, свойство — медиана
TICK = 0.2
WORD_FIRST = ("слово:", "chunk:")


def _meori() -> str:
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        return f.read()


def _house(seed: int = 42):
    """Свежий дом под `pin`: сиды прижаты; `seed` — особь (`checks.runtime`)."""
    from checks import pin
    pin()
    return runtime(seed)


def _voice(rt, key) -> "str | None":
    """Голос фокуса — как его сказал бы рот (`Now.voice`); целое, вещь, место, тело — немы."""
    with rt._core:
        return rt.substrate.belief_core.now().voice(key)


def _said(b, t: float) -> float:
    """Ключи мира голой среде `b` в час `t`, как их кладёт дверь текста: точка, абзац, реплика — свёртка этажа."""
    from memory.field import GRAIN_S
    for floor in (1, 2, 3):
        b.live_to(t)
        b.wrap(floor)
        t += GRAIN_S
    return t


def _listen(rt, moments, after: float = float("-inf")) -> tuple:
    """Мысль слышится подписчиком событий; `moments` — шаги прибора; бои, открытые не раньше `after`. Шаг — смена фокуса в
    бою ≥ 2 смен. → (путь — фокусы по порядку, шагов, оседаний, бои — [(путь, часы)])."""
    q = queue.Queue()
    rt.subscribe(q)
    trail, steps, settled, bouts = [], 0, 0, []
    try:
        for step in moments:
            step()
            while not q.empty():
                e = q.get()
                if e["kind"] != "settled":
                    continue
                if float(e["at"][0]) < after:
                    continue
                settled += 1
                bouts.append(([str(k) for k in e["path"]], [float(t) for t in e["at"]]))
                if len(e["path"]) < 2:
                    continue
                steps += len(e["path"])
                trail.extend(str(k) for k in e["path"])
    finally:
        rt.unsubscribe(q)
    return trail, steps, settled, bouts


def _ticks(rt, n: int, after: float = float("-inf")) -> tuple:
    """`n` тиков по `TICK` в тишине: что дом держит (`held`: тема, тело) на каждом. → (бои `_listen`, записи
    [(тема, тело)])."""
    rec = []

    def tick():
        rt.live(TICK)
        h = rt.held()
        rec.append((set(h["theme"]), list(h["body"])))
    return _listen(rt, [tick] * n, after=after), rec


def _drained(q, after: float) -> list:
    """Осевшие бои из очереди подписчика, открытые не раньше `after`."""
    out = []
    while not q.empty():
        e = q.get()
        if e["kind"] == "settled" and float(e["at"][0]) >= after:
            out.append(e)
    return out


def _word_stats(bouts: list) -> dict:
    """Бои слов (первый фокус — слово, имя, целое) → счёт, многошаговых, Σ их шагов; боёв всего, с тела, разных слов."""
    word = [e for e in bouts if str(e["path"][0]).startswith(WORD_FIRST)]
    multi = [e for e in word if len(e["path"]) >= 2]
    return {"bouts": len(bouts), "word": len(word), "multi": len(multi), "len": sum(len(e["path"]) for e in multi),
            "body": sum(1 for e in bouts if str(e["path"][0]).startswith("тело:")),
            "words": len({k for e in word for k in e["path"] if str(k).startswith("слово:")})}


def _walked(rt) -> None:
    """Дом прогулки: 12 реплик, потом мир Меори."""
    from speech.conversation import read_into_field
    for s in LIFE:
        read_into_field(rt, s, "user_message")
    rt.hear_out()
    rt.hear(_meori(), source="etalon:meori", max_sentences=200)
    rt.hear_out()


def _floors(bouts) -> tuple:
    """Переходы этажей внутри боя: соседние часы зажиганий (разные), слово ↔ целое. → (слово→целое, целое→слово)."""
    up = down = 0
    for path, at in bouts:
        by: dict = {}
        for k, t in zip(path, at):
            if k.startswith(("chunk:", "слово:")):
                by.setdefault(t, set()).add("целое" if k.startswith("chunk:") else "слово")
        times = sorted(by)
        for t0, t1 in zip(times, times[1:]):
            up += int("слово" in by[t0] and "целое" in by[t1])
            down += int("целое" in by[t0] and "слово" in by[t1])
    return up, down


def _walk() -> tuple:
    """→ (бары хода, счёт боёв слов прогулки — ход ⓔ сравнивает с ним езду)."""
    from speech.conversation import read_into_field
    rt = _house()
    _walked(rt)
    start = rt._clock
    q = queue.Queue()
    rt.subscribe(q)
    try:
        trail, steps, settled, bouts = _listen(rt, [lambda: rt.live(TICK)] * 300, after=start)
    finally:
        rt.unsubscribe(q)
    still = _word_stats(_drained(q, start))
    voiced = [_voice(rt, k) for k in trail]
    words = [w for w in dict.fromkeys(voiced) if w]
    half = len(trail) // 2
    new2 = len({w for w in voiced[half:] if w} - {w for w in voiced[:half] if w})
    up, down = _floors(bouts)
    hubs = [w for w in words if w in HUBS]
    corpus = ([w for ws in rt.ear.read(_meori()) for w in ws]
              + [w for s in LIFE for ws in rt.ear.read(s) for w in ws])
    corpus_share = sum(1 for w in corpus if w in HUBS) / max(1, len(corpus))
    trail_share = len(hubs) / max(1, len(words))
    bars = [Bar("ход: начало", " → ".join(w or "·" for w in voiced[:10]) + " …", "", None),
            Bar("ход: координаты", f"шагов {steps} · боёв {len(bouts)} · разных слов {len(words)}", "", None),
            Bar("ход ⓐ фаза — блуждание", f"новые слова во второй половине шагов {new2}", "> 0", new2 > 0),
            Bar("ход ⓑ ходит по этажам", f"разных слов {len(words)}, слово→целое {up}, целое→слово {down}", "≥ 6, ≥ 1, ≥ 1",
                len(words) >= 6 and up >= 1 and down >= 1),
            Bar("ход ⓑ′ не по хабам", f"служебных {len(hubs)}/{len(words)} = {trail_share:.2f}, корпус {corpus_share:.2f}",
                "≤ 1.5× корпуса", trail_share <= 1.5 * corpus_share),
            Bar("ход ⓒ встаёт", f"оседаний {settled}", "≥ 1", settled >= 1)]
    gc.collect()
    rt2 = runtime()                                    # три слова без продолжения: роль в теме — соседи, знающие друг друга
    laid = read_into_field(rt2, "рыжий кот спит", "user_message")
    rt2.hear_out(laid["end"])
    theme0 = set(rt2.theme(12))
    _l, rec2 = _ticks(rt2, 100)
    theme2, body2 = rec2[-1][0], float(np.mean([bool(b) for _t, b in rec2]))
    bars.append(Bar("ход ⓓ сказанное отпускается", f"на конце звука «кот» в теме {'да' if 'кот' in theme0 else 'нет'} · к 20 с "
                    f"в теме: {', '.join(sorted(theme2)) or '—'} · тело слышно {body2:.2f}", "был · ушёл",
                    "кот" in theme0 and "кот" not in theme2))
    return bars, still


def _drive_walk(still: dict) -> list:
    """ход ⓔ: тот же дом прогулки, пока тело едет — отолиты записи (1000…2199 строк по 0.05 с) дверью чувства дома."""
    from house.laws import HALF_SATURATED
    from world.carla_host import G_MS2
    rt = _house()
    _walked(rt)
    rows = np.load(os.path.join(ROOT, "docs", "etalon", "drive_otoliths.npy"))
    t0 = rt._clock
    on = {"тело:бок": 0, "тело:толчок": 0}
    q = queue.Queue()
    rt.subscribe(q)
    try:
        for i in range(1000, 2200):
            felt, _below = rt.vestibular.moment({"g_lat": float(rows[i, 0]), "g_lon": float(rows[i, 1]), "gravity": G_MS2})
            for key, _ph, _a in felt:
                on[key.removesuffix(".-1")] += 1
            rt.feel(felt, 0.05)
            rt.live(0.05)
    finally:
        rt.unsubscribe(q)
    went = _word_stats(_drained(q, t0))
    sh0 = still["multi"] / max(1, still["word"])
    sh1 = went["multi"] / max(1, went["word"])
    ok = sh1 >= 0.7 * sh0 and went["len"] >= HALF_SATURATED * still["len"] and went["word"] >= 1
    return [Bar("ход ⓔ тело на ходу и мысль слов",
                f"боёв слов без тела {still['word']} (многошаговых {still['multi']}, Σ шагов {still['len']}) · на ходу "
                f"{went['word']} ({went['multi']}, {went['len']}) · доля многошаговых {sh0:.2f} → {sh1:.2f} · боёв с тела "
                f"{went['body']}/{went['bouts']} · ощущение вкл: бок {on['тело:бок'] / 1200:.2f}, толчок "
                f"{on['тело:толчок'] / 1200:.2f}", f"доля ≥ 0.7× · Σ ≥ {HALF_SATURATED}× · боёв слов ≥ 1", ok)]


def _theme() -> list:
    from speech.conversation import read_into_field
    rt = _house()
    for s in LIFE:
        read_into_field(rt, s, "user_message")
    rt.hear_out()
    theme = rt.theme(12)
    hits, stop = len(TOPIC & set(theme)), len(SERVICE & set(theme))
    bars = [Bar("тема ⓑ читается из поля", f"тёмных {hits}, служебных {stop}: {', '.join(theme[:6])} …", "≥ 2 и 0",
                hits >= 2 and stop == 0)]
    for _ in range(3):
        for s in DOG:
            read_into_field(rt, s, "user_message")
    rt.hear_out()
    dog_t = len(DOG_WORDS & set(rt.theme(6)))
    bars.append(Bar("тема ⓔ трижды о собаке", f"в теме слов собаки {dog_t}: {', '.join(rt.theme(6))}", "≥ 2", dog_t >= 2))
    for _ in range(5):
        read_into_field(rt, "рыжий корги гуляет в парке", "user_message")
    rt.hear_out()
    day = os.path.join(tempfile.mkdtemp(), "day.json")
    rt.save(day)
    rt.sleep(NIGHT_S)
    night = os.path.join(tempfile.mkdtemp(), "night.json")
    rt.save(night)

    def cued(bundle: str, word: str) -> list:
        """Подсказка своему дому, загруженному из связки: подсказки не слышат друг друга."""
        house = runtime()
        house._load_from_file(bundle)
        laid = read_into_field(house, word, "user_message")
        house.hear_out(laid["end"])
        house.live(1.0)
        return house.theme(12)
    base_col, after_red, after_col = cued(day, "коллеги"), cued(night, "рыжий"), cued(night, "коллеги")
    judged = "говорят" in base_col                   # однократная пара видна до ночи — её уход судится
    ok = "корги" in after_red and ("говорят" not in after_col if judged else True)
    return bars + [Bar("тема ⓓ ночь отбирает повторённое", f"после ночи «рыжий» → {', '.join(after_red)} · «коллеги» до ночи → "
                       f"{', '.join(base_col)}, после → {', '.join(after_col)}"
                       + ("" if judged else " · «говорят» не поднят и до ночи — уход не судится"),
                       "корги есть · говорят было — ушло", ok)]


def _causal() -> list:
    from speech.conversation import read_into_field
    rt = _house()
    if any(rt.ear.code(w) is None for w in CHAIN + ["кофе"]):
        return [Bar("причина", "рот не дал слова", "все слова", False)]
    read_into_field(rt, " ".join(CHAIN) + ".", "user_message")
    read_into_field(rt, "кофе.", "user_message")
    rt.hear_out()
    day = os.path.join(tempfile.mkdtemp(), "chain.json")
    rt.save(day)
    del rt
    bars = []
    for w, want in NEXT.items():
        house = runtime()
        house._load_from_file(day)
        onset = house._clock
        listen = ([lambda: read_into_field(house, w, "user_message")]
                  + [lambda: house.live(TICK)] * int(round(2 * WINDOW_S / TICK)))
        _tr, _st, _se, bouts = _listen(house, listen, after=onset)  # окно ⊕ столько же, чтобы открытые в нём бои осели
        seen = sorted((t, v) for path, at in bouts for k, t in zip(path, at) if t <= onset + WINDOW_S
                      for v in [_voice(house, k)] if v in CHAIN and v != w)
        at = CHAIN.index(w) if w in CHAIN else len(CHAIN)         # кофе — после цепи
        ahead = [v for _t, v in seen if CHAIN.index(v) > at]
        back = [v for _t, v in seen if CHAIN.index(v) < at]
        went = any(v is not None and v != w for path, at_ in bouts for k, t in zip(path, at_) if t <= onset + WINDOW_S
                   for v in [_voice(house, k)])
        got = ahead[0] if ahead else "—"
        bars.append(Bar(f"причина: {w} → следующее", f"{got} (назад {back[0] if back else '—'}; мысль пошла "
                        f"{'да' if went else 'нет'})", want, got == want and (want != "—" or went)))
        gc.collect()
    return bars


def _void() -> list:
    rt = _house()
    rt.hear(_meori(), source="etalon:meori", max_sentences=200)
    rt.hear_out()
    rt.live(0.6)
    _t, _s, _se, b0 = _listen(rt, [lambda: rt.live(TICK)] * 50, after=rt._clock)
    before = {v for path, _at in b0 for k in path for v in [_voice(rt, k)] if v}
    start = rt._clock
    grey = np.full((576, 1024, 3), 128, dtype=np.uint8)      # зрение есть, видеть нечего
    law = {"fov_deg": 90.0, "eye_h": 1.43, "baseline": 0.12, "g_lon": 0.0, "g_lat": 0.0, "yaw_rate": 0.0}

    def look():
        rt.see(grey, grey, law, 0.2)
        rt.live(0.2)
    _t, steps, _s, b1 = _listen(rt, [look] * N_VOID + [lambda: rt.live(TICK)] * 100, after=start)
    last = start + N_VOID * 0.2                                  # серый кадр живёт 0.2 с (`see` часов не двигает)
    after = {v for path, at in b1 if at[0] >= last for k in path for v in [_voice(rt, k)] if v}
    kept = len(before & after)
    return [Bar("пустота ⓐ мысль идёт сама", f"шагов {steps} за {N_VOID} серых кадров ⊕ 20 с", "≥ 20", steps >= 20),
            Bar("пустота ⓑ мысль держит мир", f"общих слов боёв {kept}: до {', '.join(sorted(before)[:4])} … последние 20 с "
                f"{', '.join(sorted(after)[:4])} …", "≥ 2", kept >= 2)]


def _medium() -> list:
    """Среда: держимое во времени и тишина — снаружи (тема, тело, бои); закон ядра — на голой среде."""
    from speech.conversation import read_into_field
    bars = []
    rng = np.random.default_rng(3)
    if mouth():
        rt = _house()
        for s in LIFE:
            read_into_field(rt, s, "user_message")
        rt.hear_out()
        rt.live(30.0)
        before = set(rt.theme(12))
        laid = read_into_field(rt, "кот видит собаку", "user_message")
        rt.hear_out(laid["end"])
        theme = set(rt.theme(12))
        new = [w for w in ("кот", "видит") if w in theme and w not in before]
        bars.append(Bar("среда A звучавшее держится", f"вошли в тему на конце фразы {len(new)}/2 ({', '.join(new) or '—'}): "
                        f"{', '.join(sorted(theme))}", "кот и видит", len(new) == 2))
        said = "кот видит большую собаку у дома"
        talk = {w for s in LIFE for ws in rt.ear.read(s) for w in ws}
        words = set(said.split()) - SERVICE - talk
        for lived in (False, True):
            got = []
            for seed in B_SEEDS:
                rt2 = _house(seed)
                if lived:
                    for s in LIFE:
                        read_into_field(rt2, s, "user_message")
                    rt2.hear_out()
                read_into_field(rt2, said, "user_message")
                rt2.hear_out()
                start = rt2._clock
                (_tr, _st, _se, bts), rec = _ticks(rt2, 200, after=start)
                mine = [(at[0], bool(words & {_voice(rt2, k) for k in path})) for path, at in sorted(bts, key=lambda b: b[1][0])]
                halves = [[m for t, m in mine if (t < start + 20.0) == first] for first in (True, False)]
                first, second = (float(np.mean(h)) if h else 0.0 for h in halves)
                runs = sum(1 for a, b in zip([False] + [m for _t, m in mine], [m for _t, m in mine]) if b and not a)
                body = float(np.mean([bool(b) for _t, b in rec]))
                got.append((second - first, body, runs))
                del rt2
                gc.collect()
            d = np.array([g[0] for g in got])
            text = (f"вторая − первая по особям {' '.join(f'{x:+.2f}' for x in d)} · медиана {float(np.median(d)):+.2f}"
                    f" · тело {min(g[1] for g in got):.2f}…{max(g[1] for g in got):.2f} · боёв фразы порознь ≥ 2 у "
                    f"{sum(g[2] >= 2 for g in got)}/{len(got)}")
            if lived:
                bars.append(Bar("среда B фраза отступает (дом прожил разговор)", text, "медиана < 0",
                                float(np.median(d)) < 0.0))
            else:
                bars.append(Bar("среда B свежий дом, одна фраза — чередуется с телом", text,
                                "медиана < 0 · тело > 0 у всех · боёв фразы порознь ≥ 2 у большинства",
                                float(np.median(d)) < 0.0 and min(g[1] for g in got) > 0.0
                                and sum(g[2] >= 2 for g in got) > len(got) / 2))
    bars += _core_benches(rng)
    return bars


def _core_benches(rng) -> list:
    """Закон ядра на голой среде: ёмкость (печать) · C время не режется · D кольцо в тишине горит боями, посев не растёт."""
    from memory.field import GRAIN_S, OTHER, WORD, BeliefCore
    bc = BeliefCore()
    ph = {c: rng.uniform(0.0, 2 * np.pi, bc.n) for c in ERRANDS + WORK}
    caps = []
    for k in (4, 8, 16, 32, 64):
        b2 = type(bc)(n_units=bc.n)
        for j in range(500):
            b2._alloc(f"v{j}", rng.uniform(0.0, 2 * np.pi, b2.n))
        for j in range(k):
            b2.input(OTHER, b2.now().phases(f"v{j}"), 0.0, 0.03, key=f"v{j}")
        b2.live_to(0.06)
        caps.append(f"{k}→{sum(1 for h, _x in b2.now().held() if int(h[1:]) < k)}")
    bars = [Bar("среда: ёмкость — из k равных разом (словарь 500) читается", " · ".join(caps), "", None)]

    def lived(splits):
        b3 = type(bc)(n_units=bc.n)
        t = 0.0
        for w in ERRANDS:
            b3.input(WORD, ph[w], t, t + 0.35, key=f"слово:{w}")
            t += 0.4
        t = _said(b3, t)
        for w in WORK:
            b3.input(WORD, ph[w], t, t + 0.35, key=f"слово:{w}")
            t += 0.4
        t, foci = b3.lived_to, []
        for d in splits:
            t += d
            foci += b3.live_to(t)
        return b3.x.cpu().numpy(), [f for f in foci if f[1]]
    x1, f1 = lived([12.0])
    r = np.random.default_rng(5).uniform(0.001, 0.3, 200)
    head = r[np.cumsum(r) < 12.0]
    cuts = {"0.01": [0.01] * 1200, "0.05": [0.05] * 240, "0.2": [0.2] * 60, "случайно": list(head) + [12.0 - float(head.sum())]}
    same = {name: bool(np.array_equal(x1, xk)) and fk == f1 for name, d in cuts.items() for xk, fk in [lived(d)]}

    def spoken(step):
        r6 = np.random.default_rng(1)
        b6 = type(bc)(n_units=bc.n)
        voc = {w: r6.uniform(0.0, 2 * np.pi, b6.n) for w in "abcdefgh"}
        t = 0.0

        def to(t1):
            while step is not None and b6.lived_to + step < t1 - 1e-9:
                b6.live_to(b6.lived_to + step)
            b6.live_to(t1)
        for s in ("abcd", "efgh", "dacb"):
            for w in s:
                b6.input(WORD, voc[w], t, t + 0.3, key="слово:" + w)
                t += 0.3
                to(t)
            b6.wrap(1)
            t += 0.3
            to(t)
        to(t + 10.0)
        return sorted(str(b6.now().driven(a)) for a in range(7)), b6.x.cpu().numpy()
    (s1, xs1), (s2, xs2) = spoken(None), spoken(GRAIN_S)
    bars.append(Bar("среда C время не режется", " · ".join(f"{k} {'=' if v else '≠'}" for k, v in same.items())
                    + f" (фокусов {len(f1)}) · ведомое миром {'=' if s1 == s2 else '≠'} · присутствие "
                    f"±{float(np.abs(xs1 - xs2).max()):.0e}", "все = · ведомое = · ±1e-6",
                    all(same.values()) and s1 == s2 and float(np.abs(xs1 - xs2).max()) <= 1e-6))

    def ring(seeded):
        r4 = np.random.default_rng(7)
        b4 = type(bc)(n_units=bc.n)
        sent = [f"слово:w{j}" for j in range(6)]
        wv = {w: r4.uniform(0.0, 2 * np.pi, b4.n) for w in sent}
        for j, w in enumerate(sent):
            b4.input(WORD, wv[w], 0.45 * j, 0.45 * (j + 1), key=w)
        _said(b4, 0.45 * len(sent))
        b4.live_to(30.0)
        mine = set(sent) | {k for k in b4._key_at if k and k.startswith("chunk:")}
        if seeded:
            # Согласованные части складываются. Ограничиваем норму всей волны.
            seed = b4.Z[sorted(b4._row[k] for k in mine)].sum(0)
            b4.H.copy_(b4._cue(seed) * b4.x_min)
            def peak(wave):
                return float(((b4._Zc @ wave.conj()).real / b4.n - b4.f[:b4._m]).max())
            weak = peak(b4.H)
            bars.append(Bar("среда D посев ниже порога",
                            f"пик {weak:.5f} · порог {b4.x_min:.5f} · прежние 0.01 на часть {peak(.01*seed):.5f}",
                            "пик < порога", weak < b4.x_min))
        else:
            b4.H.mul_(0.0)
        held = []
        for t in range(31, 331):
            b4.live_to(float(t))
            held.append(any(k in mine for k, _x in b4.now().held()))
        return (round(float(np.mean(held)), 2), sum(1 for a, b in zip([False] + held, held) if b and not a),
                held.index(True) + 1 if any(held) else None)
    sd, bare = ring(True), ring(False)
    bars.append(Bar("среда D кольцо горит боями, посев не растёт",
                    f"с посевом: доля секунд {sd[0]:.2f}, боёв {sd[1]}, первый через {sd[2]} с · без посева: {bare[0]:.2f}, "
                    f"{bare[1]}, {bare[2]} с", "≤ 0.5 · ≥ 2 · то же", sd[0] <= 0.5 and sd[1] >= 2 and sd == bare))
    return bars


def _talked():
    """Свежий дом, проживший разговор (12 реплик), — в тишине."""
    from speech.conversation import read_into_field
    rt = _house()
    for s in LIFE:
        read_into_field(rt, s, "user_message")
    rt.hear_out()
    return rt


def _felt(rt, ticks: int, load) -> tuple:
    """Такты по `TICK`: ощущение такта `load(i)` → (ключ, сила, длительность) или None кладётся дверью тела, мир живёт. →
    (бои `_listen`, записи: (тело слышно, бок слышен) по `held`, осевшие бои: (открыт, осел))."""
    rec, bouts, start = [], [], rt._clock
    q = queue.Queue()
    rt.subscribe(q)

    def tick(i):
        felt = load(i)
        if felt is not None:
            key, a, dt = felt
            rt.feel([(key, rt.vestibular.phases[key], a)], dt)
        rt.live(TICK)
        body = rt.held()["body"]
        rec.append((bool(body), "бок" in body))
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
    bars = [Bar("тело T1 в тишине бок слышен, мысль идёт", f"бок слышен {side1:.2f} · тело слышно {body1:.2f} (одно сердце "
                f"{heart0:.2f}) · шагов {steps1} (без нагрузки {steps0})", f"бок > 0 · тело ≥ сердца · шагов ≥ {HALF_SATURATED}×",
                side1 > 0.0 and body1 >= heart0 and steps1 >= HALF_SATURATED * steps0)]
    gc.collect()
    rt = _talked()
    laid = read_into_field(rt, " ".join(LIFE[6:9]), "user_message")
    n_t2 = max(1, int((float(laid["end"]) - rt._clock) / TICK))
    _o, rec2, _b = _felt(rt, n_t2, lambda i: ("тело:бок", 1.0, TICK))
    side2 = float(np.mean([k for _b, k in rec2]))
    quiet2 = float(np.mean([k for _b, k in rec1[:n_t2]]))
    bars.append(Bar("тело T2 при речи бок тише", f"бок слышен при речи {side2:.2f} ({n_t2 * TICK:.0f} с) · в тишине за тот же "
                    f"отрезок {quiet2:.2f}", "реже, чем в тишине", side2 < quiet2))
    gc.collect()
    n_t3, every = int(round(60.0 / TICK)), int(round(4.0 / TICK))
    root = float(np.sqrt(rt.substrate.belief_core.n))
    strikes = [i for i in range(every, n_t3, every)]

    def settled_within(bouts, at) -> tuple:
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


def _echo() -> list:
    """голос ⓔ: рот — заглушка без задержки, говорит сошедшееся боя; 60 с тишины после разговора — своих фраз ≥ 2, доля эха
    ≤ ½ (правило `checks.echo`)."""
    from types import SimpleNamespace
    from house.laws import HALF_SATURATED

    class Mouth:
        config = SimpleNamespace(api_url="stub", api_key="", model="")

        def active(self) -> bool:
            return True

        def chat(self, prompt, held, wave_lines=()) -> str:
            gist = prompt.split("сошлось: ", 1)[1].split(". Скажи это", 1)[0]
            return " ".join(w.strip() for w in gist.split(",") if w.strip()) + "."

    rt = _talked()
    rt.llm_gateway = Mouth()
    q = queue.Queue()
    rt.subscribe(q)
    try:
        for _ in range(300):
            rt.live(TICK)
            t = rt.voice_thread
            if t is not None and t.is_alive():
                t.join()
    finally:
        rt.unsubscribe(q)
    said = []
    while not q.empty():
        e = q.get_nowait()
        if e["kind"] == "thought":
            said.append((str(e["text"]), [str(x).lower() for x in e["itog"]]))
    pairs = list(zip(said, said[1:]))
    e2 = sum(1 for a, b in pairs if echo(a[0], b[1])) / len(pairs) if pairs else float("nan")
    return [Bar("голос ⓔ своё говорится", f"своих фраз {len(said)} за 60 с", "≥ 2", len(said) >= 2),
            Bar("голос ⓔ своё — не эхо", f"доля эха {e2:.2f} на {len(pairs)} пар", f"≤ {HALF_SATURATED}, пар ≥ 1",
                bool(pairs) and e2 <= HALF_SATURATED)]


def _walks() -> list:
    walk, still = _walk()
    gc.collect()
    return walk + _drive_walk(still)


#: части прибора — `THOUGHT_PARTS=часть,…` гоняет лишь их (быстрый уровень — частями параллельно, `scripts/gate.sh`)
PARTS = {"medium": _medium, "causal": _causal, "theme": _theme, "walk": _walks, "void": _void, "body": _body, "echo": _echo}


def run(ctx) -> list:
    want = [p for p in os.environ.get("THOUGHT_PARTS", ",".join(PARTS)).split(",") if p]
    bars = []
    for name in want:
        if name != "medium" and not mouth():
            bars.append(Bar(f"{name}", "рта нет — пропущено", "", None))
            continue
        bars += PARTS[name]()
        gc.collect()
    return bars
