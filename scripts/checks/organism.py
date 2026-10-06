"""organism — дом рождается, мысль идёт, мир называет вещь, связка туда и обратно, выученное ухом переживает рестарт.

Нужен рот piper (слово в поле — волна его звука); без рта — пропуск. Каждая часть начинается с `pin()`. Бары:
  мысль      речь ⊕ книга, 300 мигов → событий «settled» у слушателя снаружи ≥ 1 · узлы, тема, мс/миг, граф мига — печать
  имя        вещь под взглядом, мир сказал «дом · дома · дому» → имя вещи — одна из форм
  связка     save во временный файл → строгая загрузка (`_load_from_file`): узлов столько же · масса та же (±0.005) ·
             имя вещи то же · загруженный дом живёт 50 мигов
  ухо через рестарт (6 слов, 4 слышания с учителем):
             связка пишется · слова те же · узнаёт сам ≥ 4/6 (шум 0.06) · доля учителя продолжается (= жизни 1, < 1) ·
             страж знакомого расстояния n ≥ 4 · «самолёт» не узнан · жизнь, не слушавшая, слов не стёрла
Доля учителя — счёт учителя самой проверки на тех же клипах (`listen`): счётчиков в ухе нет."""
from __future__ import annotations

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


def _pin() -> None:
    """Сид, полдень суточной волны, рот без шума: числа не зависят ни от часа, ни от секций до этой."""
    from house.determinism import pin
    pin()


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
    rt._event_subscribers.append(heard)                       # организм слушают снаружи — как интерфейс
    rt.tick(5)
    chat.read_into_field(rt, TEXT, "user_message")
    bc = rt.substrate.belief_core
    labels = [bc.label(k) for k in bc._key_at if k and k.startswith("слово:")]
    bars.append(Bar("речь в поле: узлов · слов", f"{bc.n_nodes} · {len(labels)}: {' '.join(labels[:8])}", "", None))
    bars.append(Bar("тема", " ".join(rt._theme[:8]), "", None))
    rt.ear.ingest_book(Path(ROOT, "docs", "etalon", "world_meori.md").read_text(encoding="utf-8"), source="etalon:meori")
    bars.append(Bar("после книги: узлов · масса", f"{bc.n_nodes} · {bc.mass():.2f}", "", None))
    t0 = time.perf_counter()
    rt.tick(300)
    dt = time.perf_counter() - t0
    ev = []
    while not heard.empty():
        ev.append(heard.get())
    settled = [e for e in ev if e["kind"] == "settled"]
    bars.append(Bar("300 мигов: мысль оседает (settled)", f"{len(settled)}"
                    + (f" · {' '.join(map(str, settled[0]['itog'][:6]))}" if settled else ""), "≥ 1", len(settled) >= 1))
    bars.append(Bar("миг: мс · граф записан", f"{1000 * dt / 300:.2f} мс · {bc._io.graph is not None}", "", None))

    tf, t = rt.thing, rt.thing._things_core()
    w = t.open((0.0, 0.0), 0.1)
    rt.gaze.hold.update(well=w, view=np.random.default_rng(0).standard_normal(4096))
    with rt._core:
        for form in FORMS:
            tf.name_attended(form)
    name = bc.label(tf.thing_word(f"t{w}")[0])
    bars.append(Bar("имя от мира: вещь под взглядом", f"{name} · looking_at {tf.looking_at()}", "одна из " + "/".join(FORMS),
                    name in FORMS))

    p = os.path.join(tempfile.mkdtemp(), "organism.json")
    rt.save(p)
    rt2 = runtime()
    rt2._load_from_file(p)                                     # строгая связка
    b2 = rt2.substrate.belief_core
    bars.append(Bar("связка: узлов после загрузки", f"{b2.n_nodes} из {bc.n_nodes}", "=", b2.n_nodes == bc.n_nodes))
    bars.append(Bar("связка: масса после загрузки", f"{b2.mass():.2f} из {bc.mass():.2f}", "= (±0.005)",
                    abs(b2.mass() - bc.mass()) < 0.005))
    name2 = b2.label(tf.thing_word(f"t{w}")[0])
    bars.append(Bar("связка: имя вещи после загрузки", f"{name2}", f"= {name}", name2 == name))
    own = rt2.thing.thing_word(f"t{w}")[0]
    bars.append(Bar("имя, что даёт загруженный дом", f"{b2.label(own) if own else None}", "", None))
    rt2.tick(50)
    bars.append(Bar("загруженный дом живёт 50 мигов", "живёт", "без исключений", True))


# ── ухо через рестарт ──

def _share(h, clips) -> float:
    """Доля клипов, где ухо звало учителя (`listen` — единственный путь слышания)."""
    from checks.ear import _Teacher
    t = _Teacher()
    for w, x in zip(WORDS, clips):
        t.truth = w
        h.listen(x, teacher=t)
    return t.calls / len(clips)


def _vocab(rt) -> set:
    return set(rt.ear.hearing.to_dict()["trajectories"])        # выученное видно в связке


def _ear_restart(bars: list) -> None:
    from speech.mouth import synthesize
    _pin()
    rng = np.random.default_rng(23)

    def say(w, noise=0.0):
        x = np.asarray(synthesize(w)[1], dtype=float)
        if noise:
            x = x + rng.normal(0, float(np.sqrt((x ** 2).mean())) * noise, x.size)
        return x

    tmp = Path(tempfile.mkdtemp()) / "bundle.json"
    rt = runtime()                                              # жизнь 1 — учится
    for r in range(4):
        for w in WORDS:
            rt.ear.hearing.learn(say(w, noise=0.03 * r), w)
    res = rt.save(tmp)
    bars.append(Bar("ухо: связка пишется", f"{res['bytes'] / 1024:.0f} KB" if res["ok"] else res["error"], "ok",
                    bool(res["ok"])))
    clips = [say(w, noise=0.06) for w in WORDS]                 # те же клипы узнавания и доли учителя
    share1 = _share(rt.ear.hearing, clips)                      # после save: связку не трогает

    rt2 = runtime()                                             # жизнь 2 — из связки
    rt2.load(tmp)
    v2 = _vocab(rt2)
    bars.append(Bar("ухо: слова после рестарта", f"{len(v2)}/{len(WORDS)}", "те же", v2 == set(WORDS)))
    hits = sum(1 for x, w in zip(clips, WORDS) if rt2.ear.hearing.recognise(x)[0] == w)
    bars.append(Bar("ухо: узнаёт сам после рестарта", f"{hits}/{len(WORDS)}", "≥ 4", hits >= 4))
    match_n = rt2.ear.hearing.to_dict()["match"]["n"]
    unknown, _ = rt2.ear.hearing.recognise(say("самолёт"))
    share2 = _share(rt2.ear.hearing, clips)
    bars.append(Bar("ухо: доля учителя продолжается", f"{share1:.3f} → {share2:.3f}", "= жизни 1, < 1",
                    abs(share2 - share1) < 1e-9 and share1 < 1.0))
    bars.append(Bar("ухо: страж знакомого расстояния", f"n = {match_n}", "≥ 4", match_n >= 4))
    bars.append(Bar("ухо: незнакомое «самолёт» не узнано", f"{unknown!r}", "None", unknown is None))

    rt3 = runtime()                                             # жизнь, не слушавшая, — связку не стирает
    rt3.load(tmp)
    rt3.save(tmp)
    rt4 = runtime()
    rt4.load(tmp)
    v4 = _vocab(rt4)
    bars.append(Bar("ухо: жизнь, не слушавшая, слов не стёрла", f"{len(v4)}/{len(WORDS)}", "те же", v4 == set(WORDS)))


def run(ctx) -> list:
    if not mouth():
        return [Bar("organism", "рта нет — пропущено", "", None)]
    bars = []                                                  # бары, намеренные до падения, остаются в таблице
    for part, fn in (("мысль · имя · связка", _thought_name_bundle), ("ухо через рестарт", _ear_restart)):
        try:
            fn(bars)
        except Exception:
            bars.append(_failed(part))
    return bars
