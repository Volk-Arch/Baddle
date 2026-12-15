"""organism — дом рождается, мысль идёт, мир называет вещь, связка туда и обратно, слух от рта переживает рестарт.

Нужен рот piper (слово в поле — волна его звука); без рта — пропуск. Каждая часть начинается с `pin()`. Бары:
  Судится снаружи — тем, что дом говорит и делает (пере-рег. 10-23: внутренности среды — узлы, масса — не судятся).
  мысль      речь ⊕ книга прозвучали, 60 с мира → событий «settled» у слушателя снаружи ≥ 1 · тема, мс стенки на секунду
             мира — печать
  имя        глаз прожил мир — 30 видов по 1.2 с (код периринальной — вид против прожитого среднего: без прожитого он
             скачет от вида к виду; пере-рег. 10-23) → вещь под взглядом (глаз держит её кадрами, пока звучит слово), мир
             сказал «дом · дома · дому» → рот, глядя на неё, называет одну из форм
  узнавание  после называния глаз 6 с живёт на других видах без слов (контекст называния гаснет за кольцо задержек 4τ:
             судится память, не недавность) → взгляд держит другую вещь 1 с кадрами и возвращается на ту же на 2 с → рот
             называет её одной из форм; что рот сказал на первом кадре возврата — печать (пере-рег. 10-23: периринальная
             узнаёт всегда — Игорь 10-22)
  связка     дом засыпает без ночи (`sleep(0)`: быстрое к покою — рабочее состояние то же, что у загруженного), save во
             временный файл → строгая загрузка (`_load_from_file`); тот же уход и возврат взгляда в обоих: после загрузки рот
             называет одну из форм (до — печать) · тема после той же реплики — общих ≥ половины из 12 (пре-рег. 10-23: шум
             накачки после связки идёт своим потоком, хаос среды меняет порядок; потеря знания дала бы чужую тему) ·
             загруженный дом живёт 10 с
  слух через рестарт (6 слов прочитаны):
             связка пишется · слова есть в слухе связки и слышатся теми же волнами, столько же звучат — до зерна связки (код
             1e-4, время 1 мс) · жизнь, не читавшая, слов не стёрла (чтение связки, ухо не учится от судьи)"""
from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from checks import ROOT, Bar, mouth, runtime

TEXT = "Кот видит большую собаку. Собака бежит к маленькому коту. Кот и собака живут в доме."
FORMS = ("дом", "дома", "дому")
WORDS = ["привет", "кот", "дом", "вода", "рука", "хлеб"]
LOOK_S = 2.0                                                   # взгляд держит вещь — она впитывается во времени
AWAY_S = 1.0                                                   # взгляд на другой вещи
GAP_S = 6.0                                                    # после называния глаз живёт другим — кольцо задержек 4τ
LIVED_VIEWS = 30                                               # мир, прожитый глазом до учёбы
THEME_K = 12


def _bundled(path) -> set:
    """Слова, что связка `path` несёт в слухе, — чтение файла, ухо не трогается."""
    with open(path, encoding="utf-8") as f:
        return set(json.load(f)["hearing"]["codes"])


def _same_sound(a, b, w) -> bool:
    """Слово `w` слышится ухом `b` так же, как ухом `a`, — до зерна связки (код ±½·1e-4, время ±½ мс). Зовётся лишь для
    слова, что связка несёт: несказанное ухо выучило бы ртом."""
    ca, cb = a.code(w), b.code(w)
    return (ca is not None and cb is not None and len(ca) == len(cb)
            and float(np.max(np.abs(np.asarray(ca) - np.asarray(cb)))) <= 0.5e-4 + 1e-9
            and abs(a.sound_time(w) - b.sound_time(w)) <= 0.5e-3 + 1e-9)


def _pin() -> None:
    """Сид: числа не зависят от секций до этой (полдень мира прибора ставит `runtime`)."""
    from checks import pin
    pin()


def _look(rt, view, saccade: bool) -> "str | None":
    """Глаз играется мигом органа вещи (`ThingFloor.moment`, под замком ядра): вид под взглядом звучит вещам на кадр, мир
    неподвижен; саккада — начало входа. → вещь, которую глаз ведёт."""
    with rt._core:
        return rt.thing.moment(view, (0.0, 0.0), saccade, np.zeros_like)


def _failed(part: str) -> Bar:
    traceback.print_exc(file=sys.stderr)
    e = sys.exc_info()[1]
    return Bar(f"{part}: упало", f"{type(e).__name__}: {str(e)[:120]}", "без исключений", False)


# ── мысль · имя · связка ──

def _thought_name_bundle(bars: list) -> None:
    import speech.conversation as chat
    _pin()
    rt = runtime()
    heard = queue.Queue()
    rt.subscribe(heard)                       # организм слушают снаружи — как интерфейс
    rt.live(1.0)
    chat.read_into_field(rt, TEXT, "user_message")
    rt.hear_out()
    bars.append(Bar("тема после речи", " ".join(rt.theme()[:8]), "", None))
    rt.hear(Path(ROOT, "docs", "etalon", "world_meori.md").read_text(encoding="utf-8"), source="etalon:meori", max_sentences=500)
    rt.hear_out()
    bars.append(Bar("тема после книги", " ".join(rt.theme()[:8]), "", None))
    while not heard.empty():                                  # мысль во время чтения — не в счёт
        heard.get()
    t0 = time.perf_counter()
    rt.live(60.0)
    dt = time.perf_counter() - t0
    ev = []
    while not heard.empty():
        ev.append(heard.get())
    settled = [e for e in ev if e["kind"] == "settled"]
    bars.append(Bar("60 с мира: мысль оседает (settled)", f"{len(settled)}"
                    + (f" · {' '.join(map(str, settled[0]['itog'][:6]))}" if settled else ""), "≥ 1", len(settled) >= 1))
    bars.append(Bar("среда: мс стенки на секунду мира", f"{1000 * dt / 60.0:.1f} мс", "", None))

    tf = rt.thing
    for j in range(LIVED_VIEWS):                               # глаз проживает мир: среднее вида оседает
        seen = np.random.default_rng(100 + j).standard_normal(4096)
        _look(rt, seen, True)
        for _ in range(6):
            rt.live(rt.MOMENT_S)
            _look(rt, seen, False)
    view = np.random.default_rng(0).standard_normal(4096)
    _look(rt, view, True)                                      # саккада на вещь — начало входа
    for form in FORMS:                                         # мир говорит слово, пока глаз держит вещь
        laid = chat.read_into_field(rt, form, "user_message")
        while rt._clock < laid["end"]:
            rt.live(rt.MOMENT_S)
            _look(rt, view, False)
    name = tf.looking_at(rt.law)[0]                            # что рот скажет, глядя на неё
    bars.append(Bar("имя от мира: вещь под взглядом", f"рот: {name}", "одна из " + "/".join(FORMS), name in FORMS))

    def hold(house, v, seconds: float) -> None:
        """Саккада на вид `v` — и глаз держит его кадрами `seconds` с."""
        _look(house, v, True)
        until = house._clock + seconds
        while house._clock < until:
            house.live(house.MOMENT_S)
            _look(house, v, False)

    def said(house) -> tuple:
        """Что дом говорит после смены взгляда: глядя на ту же вещь — её имя (на первом кадре возврата и через `LOOK_S`);
        после реплики о собаке — тема."""
        hold(house, np.random.default_rng(1).standard_normal(4096), AWAY_S)
        _look(house, view, True)
        house.live(house.MOMENT_S)
        first = house.thing.looking_at(house.law)[0]
        hold(house, view, LOOK_S)
        named = house.thing.looking_at(house.law)[0]
        laid = chat.read_into_field(house, "это рыжий корги", "user_message")
        house.hear_out(laid["end"])
        return named, house.theme(THEME_K), first

    for j in range(int(round(GAP_S / 1.2))):                   # глаз живёт другим: контекст называния гаснет
        hold(rt, np.random.default_rng(200 + j).standard_normal(4096), 1.2)
    seen = said(rt)
    bars.append(Bar("узнавание: взгляд вернулся на вещь — рот называет её", f"рот: {seen[0]} (на первом кадре возврата "
                    f"{seen[2]})", "одна из " + "/".join(FORMS), seen[0] in FORMS))
    rt.sleep(0.0)                                              # быстрое к покою: то же рабочее состояние, что у загруженного
    p = os.path.join(tempfile.mkdtemp(), "organism.json")
    rt.save(p)
    rt2 = runtime()
    rt2._load_from_file(p)                                     # строгая связка
    before = said(rt)
    rt3 = runtime()
    rt3._load_from_file(p)
    after = said(rt3)
    bars.append(Bar("связка: после загрузки рот называет вещь", f"{after[0]} (без связки {before[0]})", "одна из "
                    + "/".join(FORMS), after[0] in FORMS))
    common = set(after[1]) & set(before[1])
    bars.append(Bar("связка: тема после той же реплики", f"общих {len(common)} из {THEME_K}: {', '.join(after[1])} (до связки "
                    f"{', '.join(before[1])})", f"≥ {THEME_K // 2}", len(common) >= THEME_K // 2))
    rt2.live(10.0)
    bars.append(Bar("загруженный дом живёт 10 с", "живёт", "без исключений", True))


# ── слух через рестарт ──

def _ear_restart(bars: list) -> None:
    _pin()
    tmp = Path(tempfile.mkdtemp()) / "bundle.json"
    rt = runtime()                                              # жизнь 1 — читает
    rt.ear.read(" ".join(WORDS))
    res = rt.save(tmp)
    bars.append(Bar("слух: связка пишется", f"{res['bytes'] / 1024:.0f} KB" if res["ok"] else res["error"], "ok",
                    bool(res["ok"])))
    rt2 = runtime()                                             # жизнь 2 — из связки
    rt2.load(tmp)
    same = [w for w in WORDS if w in _bundled(tmp) and _same_sound(rt.ear, rt2.ear, w)]
    bars.append(Bar("слух: слова слышатся теми же волнами, звучат столько же", f"{len(same)}/{len(WORDS)} · "
                    + " ".join(f"{w} {rt.ear.sound_time(w):.2f}" for w in WORDS), "те же", len(same) == len(WORDS)))
    rt3 = runtime()                                             # жизнь, не читавшая, — связку не стирает
    rt3.load(tmp)
    rt3.save(tmp)
    rt4 = runtime()
    rt4.load(tmp)
    kept = [w for w in WORDS if w in _bundled(tmp) and _same_sound(rt.ear, rt4.ear, w)]
    bars.append(Bar("слух: жизнь, не читавшая, слов не стёрла", f"{len(kept)}/{len(WORDS)}", "те же", len(kept) == len(WORDS)))


def run(ctx) -> list:
    if not mouth():
        return [Bar("organism", "рта нет — пропущено", "", None)]
    bars = []                                                  # бары, намеренные до падения, остаются в таблице
    for part, fn in (("мысль · имя · связка", _thought_name_bundle), ("слух через рестарт", _ear_restart)):
        try:
            fn(bars)
        except Exception:
            bars.append(_failed(part))
    return bars
