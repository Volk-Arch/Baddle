"""Секция ear — слух от рта снаружи: волны слов, время их звука, словоформы. Вход — текст: слово звучит полю целиком. Бары:
коды слов (200 слов рта): ⓐ тождество волной ≥ 0.9 · перекрытие кодов (печать) · ⓑ анаграммы < 0.5 · ⓒ время звука слова:
  p50 ∈ [0.30, 0.60] с, у каждого > 0 (пре-рег. 10-07 по замеру 10-06: p50 0.45)
словоформы: ⓐ код — формы ближе чужих и ≥ половины выше 2/√N · ⓒ Меори на другую форму (печать)
Без рта — одна строка «рта нет — пропущено». Каждый кусок начинается с `pin()` (свой сид, рот без шума).
"""
from __future__ import annotations

import gc
import os

import numpy as np

from checks import Bar, ROOT, mouth, pinned, runtime


def _pin() -> None:
    from checks import pin
    pin()


def _wave(rt, w: str):
    """Код уха в фазах среды (`BeliefCore.project`); несказанное — None."""
    c = rt.ear.code(w)
    return None if c is None else rt.substrate.belief_core.project(c)


# ── коды слов: волны рта держатся полем порознь ──

CODE_WORDS = list(dict.fromkeys("""дождь мокро сапоги сухо кофе кот ток дом дым сон нос сок сук лес лис луг лук мир мор мышь
дорога машина перекрёсток поворот светофор улица город парк река мост берег небо солнце ветер снег лёд
человек рука нога глаз ухо рот голос слово мысль память сон утро вечер ночь день время час минута
книга страница буква звук музыка песня тишина шум свет тень цвет форма линия круг квадрат точка
собака корги кошка птица рыба конь корова коза овца волк лиса заяц медведь ёж белка мышка крыса
работа задача дедлайн созвон коллега проект код ошибка правка проба судья бар прогон запись мир
поле волна фаза ядро узел ребро окно память ночь спад след глубина сила слабость ток ход шаг путь
испанский язык слово фраза кофе дорога вопрос ответ разговор голос слух зрение рот ухо тело
любовь страх радость грусть злость тепло холод боль покой сила усталость сон бодрость голод жажда
яблоко груша слива вишня малина клубника арбуз дыня тыква огурец помидор перец лук чеснок укроп
стол стул шкаф полка окно дверь стена пол потолок лампа кровать подушка одеяло ковёр зеркало
красный синий зелёный жёлтый белый чёрный серый розовый бурый рыжий золотой серебряный
один два три четыре пять шесть семь восемь девять десять сто тысяча много мало ноль
идти бежать стоять сидеть лежать спать есть пить думать помнить забыть видеть слышать говорить молчать
""".split()))[:200]
ANAGRAMS = [("кот", "ток"), ("сон", "нос"), ("сок", "кос"), ("лес", "сел"), ("мир", "рим")]


def _codes() -> list:
    _pin()
    rt = runtime()
    ear, bc = rt.ear, rt.substrate.belief_core
    sentences = ear.read(" ".join(CODE_WORDS))
    words = [w for _s, ws in sentences for w in ws]
    codes = {w: _wave(rt, w) for w in words}
    codes = {w: c for w, c in codes.items() if c is not None}
    first = {w: bc.hear(c, w) for w, c in codes.items()}
    again = sum(1 for w, c in codes.items() if bc.hear(c, w) == first[w])
    paths = len(set(first.values()))
    acc = min(paths, again) / max(1, len(codes))
    keys = list(codes)
    M = np.exp(1j * np.stack([codes[k] for k in keys]))
    O = np.real(M.conj() @ M.T) / bc.n
    off = O[~np.eye(len(keys), dtype=bool)]
    out = [Bar("коды ⓐ: тождество волной",
               f"{acc:.3f} · {len(codes)} слов → {paths} дорожек, снова тот же узел {again}", "≥ 0.9", acc >= 0.9),
           Bar("коды: перекрытие между словами",
               f"среднее {off.mean():+.3f} · макс {off.max():+.3f} · p99 {np.percentile(off, 99):+.3f} "
               f"(случайные ≈ 0 ± {1 / np.sqrt(bc.n):.3f})", "", None)]
    ovs = []
    for a, b in ANAGRAMS:
        ca, cb = _wave(rt, a), _wave(rt, b)
        if ca is None or cb is None:
            continue
        ovs.append((f"{a}/{b}", float(np.cos(ca - cb).mean())))
    out.append(Bar("коды ⓑ: анаграммы порознь", " · ".join(f"{p} {o:+.3f}" for p, o in ovs), "все < 0.5",
                   bool(ovs) and max(o for _p, o in ovs) < 0.5))
    dur = np.array([ear.sound_time(w) for w in words])
    out.append(Bar("коды ⓒ: время звука слова", f"p10 {np.percentile(dur, 10):.2f} · p50 {np.median(dur):.2f} · "
                   f"p90 {np.percentile(dur, 90):.2f} с · без звука {int((dur <= 0).sum())}", "p50 ∈ [0.30, 0.60], все > 0",
                   bool(0.30 <= np.median(dur) <= 0.60 and (dur > 0).all())))
    return out


# ── словоформы: слышит ли ухо «отлив» в «отлива» ──

FORMS = [("отлив", "отлива"), ("собака", "собаку"), ("лодка", "лодки"), ("костёр", "костры"), ("берег", "берегу"),
         ("соль", "соли"), ("вода", "воде"), ("камень", "камнем"), ("ночь", "ночью"), ("память", "памяти")]
OTHERS = [("лес", "лесть"), ("кот", "котёл"), ("мир", "мираж"), ("сон", "сонный"), ("бег", "берег"),
          ("сок", "сокол"), ("пол", "полка"), ("вол", "волна"), ("кол", "колос"), ("пар", "парк")]
MEORI_Q = ("почему у меори бывает большой отлив", "почему у меори бывает ночь большого отлива", "ночь большого отлива")


def _forms() -> list:
    from speech.conversation import read_into_field, recall_cue
    from speech.language import wave_resonance_lines
    from speech.mouth import say_words
    _pin()
    rt = runtime()

    def ov(a, b):
        pa, pb = _wave(rt, a), _wave(rt, b)
        return float("nan") if pa is None or pb is None else float(np.cos(pa - pb).mean())

    said = say_words(sorted({w for p in FORMS + OTHERS for w in p}))
    rows = {tag: np.array([ov(a, b) for a, b in pairs if a in said and b in said])   # порядок пар — порядок
            for tag, pairs in (("forms", FORMS), ("others", OTHERS))}                   # кодов уха
    f_ov, o_ov = rows["forms"], rows["others"]
    rnd = 1.0 / np.sqrt(rt.substrate.belief_core.n)
    above = int((f_ov > 2 * rnd).sum())
    out = [Bar("формы ⓐ: код — формы ближе чужих",
               f"формы {np.nanmean(f_ov):+.3f} · чужие {np.nanmean(o_ov):+.3f} · выше 2/√N {above}/{f_ov.size}",
               "формы > чужих, ≥ половины > 2/√N",
               bool(np.nanmean(f_ov) > np.nanmean(o_ov) and above >= f_ov.size / 2))]
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        rt.hear(f.read(), source="etalon:meori", max_sentences=200)
    rt.hear_out()
    for q in MEORI_Q:                                  # путь самого организма: реплика звучит, адрес — её эпизоды
        laid = read_into_field(rt, q, "user_message")
        rt.hear_out(laid["end"])
        with rt._core:
            lines = wave_resonance_lines(recall_cue(laid["episodes"]), rt.substrate, top_k=3, exclude=laid["episodes"])
        hit = any("отлив" in str(ln).lower() for ln in lines)
        out.append(Bar(f"формы ⓒ: «{q}»", ("ДА: " if hit else "нет: ") + " | ".join(str(ln)[:70] for ln in lines),
                       "", None))
    return out


def run(ctx) -> list:
    with pinned():                                     # ручки `pin` — только на эту секцию
        if not mouth():
            return [Bar("коды · формы", "рта нет — пропущено", "", None)]
        bars = []
        for part in (_codes, _forms):
            bars += part()
            gc.collect()
        return bars
