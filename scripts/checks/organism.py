"""organism — дом рождается, мысль идёт, мир называет вещь, связка туда и обратно, слух от рта переживает рестарт.

Нужен рот piper (слово в поле — волна его звука); без рта — пропуск. Каждая часть начинается с `pin()`. Бары:
  мысль      речь ⊕ книга прозвучали, 60 с мира → событий «settled» у слушателя снаружи ≥ 1 · узлы, тема, мс стенки на
             секунду мира — печать
  имя        вещь под взглядом (глаз держит её кадрами, пока звучит слово), мир сказал «дом · дома · дому» → имя вещи —
             одна из форм
  связка     save во временный файл → строгая загрузка (`_load_from_file`): узлов столько же · масса (`checks.mass`) та же
             (±0.005) · имя вещи то же · загруженный дом живёт 10 с
  слух через рестарт (6 слов прочитаны):
             связка пишется · волны слов те же · время звука то же · жизнь, не читавшая, слов не стёрла"""
from __future__ import annotations

import os
import queue
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from checks import ROOT, Bar, mass, mouth, runtime

TEXT = "Кот видит большую собаку. Собака бежит к маленькому коту. Кот и собака живут в доме."
FORMS = ("дом", "дома", "дому")
WORDS = ["привет", "кот", "дом", "вода", "рука", "хлеб"]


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
    bc = rt.substrate.belief_core
    labels = [bc.label(k) for k in bc._key_at if k and k.startswith("слово:")]
    bars.append(Bar("речь в поле: узлов · слов", f"{int(bc.live.sum())} · {len(labels)}: {' '.join(labels[:8])}", "", None))
    bars.append(Bar("тема", " ".join(rt.theme()[:8]), "", None))
    rt.hear(Path(ROOT, "docs", "etalon", "world_meori.md").read_text(encoding="utf-8"), source="etalon:meori", max_sentences=500)
    rt.hear_out()
    bars.append(Bar("после книги: узлов · масса", f"{int(bc.live.sum())} · {mass(bc):.2f}", "", None))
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
    view = np.random.default_rng(0).standard_normal(4096)
    w = _look(rt, view, True)                                  # саккада на вещь — начало входа
    for form in FORMS:                                         # мир говорит слово, пока глаз держит вещь
        laid = chat.read_into_field(rt, form, "user_message")
        while rt._clock < laid["end"]:
            rt.live(rt.MOMENT_S)
            _look(rt, view, False)
    name = bc.label(tf.thing_word(w)[0])
    bars.append(Bar("имя от мира: вещь под взглядом", f"{name} · looking_at {tf.looking_at(rt.law)}", "одна из " + "/".join(FORMS),
                    name in FORMS))

    p = os.path.join(tempfile.mkdtemp(), "organism.json")
    rt.save(p)
    rt2 = runtime()
    rt2._load_from_file(p)                                     # строгая связка
    b2 = rt2.substrate.belief_core
    n1, n2 = int(bc.live.sum()), int(b2.live.sum())
    bars.append(Bar("связка: узлов после загрузки", f"{n2} из {n1}", "=", n2 == n1))
    bars.append(Bar("связка: масса после загрузки", f"{mass(b2):.2f} из {mass(bc):.2f}", "= (±0.005)",
                    abs(mass(b2) - mass(bc)) < 0.005))
    nm0 = tf.thing_word(w)[0]
    nm = rt2.thing.thing_word(w)[0]                            # вещь — сборка среды: её ключ и имя переживают связку
    name2 = b2.label(nm) if nm else None                       # форма — по тому, что присутствует сейчас (печать)
    bars.append(Bar("связка: имя вещи после загрузки", f"{nm} ({name2}) из {nm0} ({name})", "то же имя", nm is not None and nm == nm0))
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
    h1 = rt.ear.to_dict()
    rt2 = runtime()                                             # жизнь 2 — из связки
    rt2.load(tmp)
    h2 = rt2.ear.to_dict()
    same = [w for w in WORDS if w in h2["codes"] and h2["codes"][w] == h1["codes"][w]]
    bars.append(Bar("слух: волны слов после рестарта", f"{len(same)}/{len(WORDS)}", "те же", len(same) == len(WORDS)))
    dur = [w for w in WORDS if w in h2["dur"] and h2["dur"][w] == h1["dur"][w]]
    bars.append(Bar("слух: время звука после рестарта", f"{len(dur)}/{len(WORDS)} · "
                    + " ".join(f"{w} {h1['dur'][w]:.2f}" for w in WORDS), "те же", len(dur) == len(WORDS)))
    rt3 = runtime()                                             # жизнь, не читавшая, — связку не стирает
    rt3.load(tmp)
    rt3.save(tmp)
    rt4 = runtime()
    rt4.load(tmp)
    v4 = set(rt4.ear.to_dict()["codes"])
    bars.append(Bar("слух: жизнь, не читавшая, слов не стёрла", f"{len(v4 & set(WORDS))}/{len(WORDS)}", "те же",
                    set(WORDS) <= v4))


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
