"""Секция ear — слух снаружи: по входам уха и его выходам, событиям дома и связке гиппокампа.
слово (обучено на рту): холодное — учитель несёт всё (= 1) · знакомое своим резонансом ≥ 0.7 · учитель на знакомом ≤ 0.3 ·
  доля учителя падает · неслышанное не именуется · …идёт к учителю · …выученное слышно само · контекст не вредит
  смазанному · приор без ложного имени · чужой голос лучше случайного
фраза: кусков = слов · холодную несёт учитель · слова привязаны · своё слышит само · учитель не зван · слова верны ·
  доля учителя на повторе < 0.5 · незнакомая — к учителю · слитная: кусков < слов · ничего не привязано · текст учителя
коды слов (200 слов рта): ⓐ тождество волной ≥ 0.9 · перекрытие кодов (печать) · ⓑ анаграммы < 0.5 · ⓒ темп: DTW ≥ 0.9
словоформы: ⓐ код — формы ближе чужих и ≥ половины выше 2/√N · ⓑ DTW — формы ближе · ⓒ Меори на другую форму (печать)
память звука: 4 эпизода · след улитки · тишина без следа · почти-повтор — одно узнавание · sim > 0.7 · поток — одно
  событие · на затихании · тишина — ничего · короткая щель — одно событие · 4 без ложного слияния · повтор без нового ·
  вес растёт · обращённый во времени — отдельно
радио (синтетика): ≥ 2 события из потока · повтор ближе речи · повтор узнан · шум дальше повтора
Без рта слово · фраза · коды · формы — одна строка «рта нет — пропущено»; звуку и радио рот не нужен.
Каждый кусок начинается с `pin()` (свой сид, рот без шума): порядок кусков на числа не влияет.
"""
from __future__ import annotations

import gc
import os
import queue
import subprocess
import tempfile

import numpy as np

from checks import Bar, ROOT, mouth, runtime

# ── общее ──

_SAID: dict = {}


def _pin() -> None:
    from house.determinism import pin
    pin()


def _spoken(text: str) -> np.ndarray:
    """Рот без шума (`pin`) звучит одинаково — слово синтезируется раз."""
    if text not in _SAID:
        from speech.mouth import synthesize
        _SAID[text] = synthesize(text)[1]
    return _SAID[text]


class _Teacher:
    """Учитель-заглушка: знает слова и считает, сколько раз был нужен (доля учителя — по его вызовам)."""

    def __init__(self, truth: str = ""):
        self.calls = 0
        self.truth = truth

    def __call__(self, _wav):
        self.calls += 1
        return self.truth


class _Events:
    """События дома снаружи — подписчик, как интерфейс."""

    def __init__(self, rt):
        self._q = queue.Queue()
        rt._event_subscribers.append(self._q)
        self.seen: list = []

    def of(self, kind: str) -> list:
        while not self._q.empty():
            self.seen.append(self._q.get())
        return [e for e in self.seen if e.get("kind") == kind]


def _sounds(rt) -> list:
    """Эпизоды звука, как их несёт связка гиппокампа."""
    return [e for e in rt.substrate.hippocampus.to_dict()["episodes"] if e["kind"] == "sound"]


def _stream(rt, chunks) -> list:
    """Поток кусок за куском, как живой микрофон → stored_memory каждого."""
    return [rt.ear.feed_audio(c, streaming=True)["stored_memory"] for c in chunks]


# ── слово: ухо учится на рту, учитель замолкает ──

WORDS = ["привет", "кот", "ток", "дом", "рука", "вода", "мама", "хлеб"]


def _resample(x, factor):
    n = max(2, int(round(x.size * factor)))
    return np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x)


def _pitch(x, semitones):
    y = _resample(x, 2.0 ** (-semitones / 12.0))
    return np.interp(np.linspace(0, y.size - 1, x.size), np.arange(y.size), y)


def _utterance(rng, word, tempo=1.0, semis=0.0, noise=0.0):
    x = np.asarray(_spoken(word), dtype=float)
    if tempo != 1.0:
        x = _resample(x, tempo)
    if semis:
        x = _pitch(x, semis)
    if noise:
        x = x + rng.normal(0, float(np.sqrt((x ** 2).mean())) * noise, x.size)
    return x


def _other_voice(rng, word):
    """Чужой рот: тракт короче (форманты выше), голос ниже, темп медленнее, шум."""
    x = np.asarray(_spoken(word), dtype=float)
    x = _resample(x, 0.88)
    x = _pitch(x, -4.0)
    x = np.interp(np.linspace(0, x.size - 1, int(x.size * 1.15)), np.arange(x.size), x)
    return x + rng.normal(0, float(np.sqrt((x ** 2).mean())) * 0.05, x.size)


def _word() -> list:
    from hearing.words import LearnedHearing
    _pin()
    rng = np.random.default_rng(3)
    out = []
    h, t = LearnedHearing(), _Teacher()
    for rep in range(3):
        for w in WORDS:
            t.truth = w
            h.listen(_utterance(rng, w, tempo=1.0 + 0.05 * rep, noise=0.03 * rep), teacher=t)
    cold = t.calls / (3 * len(WORDS))
    out.append(Bar("слово: холодное — учитель несёт всё", f"доля учителя {cold:.2f}", "= 1", cold == 1.0))
    hits, before = 0, t.calls
    for rep in range(3):
        for w in WORDS:
            t.truth = w
            r = h.listen(_utterance(rng, w, tempo=1.0 + 0.12 * rep, semis=2.0 * rep - 2.0, noise=0.06), teacher=t)
            hits += int(r["words"] == [w] and r["source"] == "self")
    n_rep = 3 * len(WORDS)
    used = t.calls - before
    mature = used / n_rep
    out += [Bar("слово: знакомое — своим резонансом", f"{hits}/{n_rep}", f"≥ {int(0.7 * n_rep)}",
                hits >= int(0.7 * n_rep)),
            Bar("слово: учитель на знакомом", f"{used} вызовов / {n_rep}", f"≤ {int(0.3 * n_rep)}",
                used <= int(0.3 * n_rep)),
            Bar("слово: доля учителя падает", f"{cold:.2f} → {mature:.2f}", "падает", mature < cold)]

    h._last_word = None                       # честность — снизу, без ожидания
    got, _ = h.recognise(_utterance(rng, "самолёт"))
    out.append(Bar("слово: неслышанное не именуется", f"услышано {got!r}", "None", got is None))
    t.truth = "самолёт"
    before_c = t.calls
    h._last_word = None
    r = h.listen(_utterance(rng, "самолёт"), teacher=t)
    out.append(Bar("слово: …идёт к учителю", f"источник {r['source']}, учитель +{t.calls - before_c}",
                   "teacher · +1", r["source"] == "teacher" and t.calls == before_c + 1))
    for _ in range(3):
        h.listen(_utterance(rng, "самолёт", noise=0.03), teacher=t)
    r = h.listen(_utterance(rng, "самолёт", noise=0.04), teacher=t)
    out.append(Bar("слово: …выученное слышно само", f"источник {r['source']}", "self", r["source"] == "self"))

    h2, t2 = LearnedHearing(), _Teacher()     # «привет» за «кот» — ребро следования
    for w in ("кот", "привет"):
        t2.truth = w
        h2.listen(_utterance(rng, w), teacher=t2)
    for _ in range(4):
        for w in ("кот", "привет"):
            t2.truth = w
            h2.listen(_utterance(rng, w, noise=0.05), teacher=t2)
    smeared = _utterance(rng, "привет", tempo=1.35, semis=5.0, noise=0.55)
    h2._last_word = None
    bare, _ = h2.recognise(smeared)
    h2._last_word = "кот"
    primed, _ = h2.recognise(smeared)
    out += [Bar("слово: контекст не вредит смазанному", f"без контекста {bare!r} · после «кот» {primed!r}",
                "None · привет · = без", primed is None or primed == "привет" or bare == primed),
            Bar("слово: приор без ложного имени", f"после «кот» {primed!r}", "None · привет",
                primed in (None, "привет"))]

    h._last_word = None                       # чужой голос, клипы раз и без контекста, учитель молчит
    chance = len(WORDS) / (len(WORDS) + 1) + 1
    clips = [(w, _other_voice(rng, w)) for w in WORDS]
    heard = sum(int(h.listen(c, teacher=lambda _w: "")["words"] == [w]) for w, c in clips)
    out.append(Bar("слово: чужой голос лучше случайного", f"{heard}/{len(WORDS)}", f"> {chance:.1f}", heard > chance))
    return out


# ── фраза: тракт слушания ──

PHRASE, OTHER = ["привет", "кот", "дом"], ["вода", "рука", "хлеб"]


def _say_phrase(rng, words, gap_ms: int = 140, noise: float = 0.04) -> np.ndarray:
    from speech.mouth import SR
    gap = np.zeros(int(SR * gap_ms / 1000.0))
    parts = []
    for w in words:
        x = np.asarray(_spoken(w), dtype=float)
        if noise:
            x = x + rng.normal(0, float(np.sqrt((x ** 2).mean())) * noise, x.size)
        parts += [x, gap]
    return np.concatenate(parts[:-1])


def _run_together(words) -> np.ndarray:
    """Слитная речь: края слов обрезаны, щелей нет."""
    out = []
    for w in words:
        x = np.asarray(_spoken(w), dtype=float)
        loud = np.abs(x) > 0.02 * float(np.abs(x).max())
        if loud.any():
            x = x[np.argmax(loud):len(loud) - np.argmax(loud[::-1])]
        out.append(x)
    return np.concatenate(out)


def _phrase() -> list:
    from hearing.words import LearnedHearing
    _pin()
    rng = np.random.default_rng(5)
    text = " ".join(PHRASE)
    h = LearnedHearing()
    segs = h._segments(_say_phrase(rng, PHRASE))
    out = [Bar("фраза: кусков по слову", f"{len(segs)} на {len(PHRASE)} слов", "= слов", len(segs) == len(PHRASE))]
    t = _Teacher(text)
    r1 = h.listen(_say_phrase(rng, PHRASE), teacher=t)
    bound = sorted(h.to_dict()["trajectories"])
    out += [Bar("фраза: холодную несёт учитель", f"источник {r1['source']}, учитель {t.calls}×", "teacher · 1×",
                r1["source"] == "teacher" and t.calls == 1),
            Bar("фраза: слова привязаны к кускам", f"словарь {bound}", "все три", all(w in bound for w in PHRASE))]
    for k in range(4):
        h.listen(_say_phrase(rng, PHRASE, gap_ms=150 + 5 * k, noise=0.04 + 0.005 * k), teacher=t)
    t2 = _Teacher(text)
    r2 = h.listen(_say_phrase(rng, PHRASE, gap_ms=130, noise=0.06), teacher=t2)
    t_rep = _Teacher(text)
    for _ in range(3):
        h.listen(_say_phrase(rng, PHRASE, gap_ms=150, noise=0.05), teacher=t_rep)
    share = t_rep.calls / 3
    t3 = _Teacher(" ".join(OTHER))
    r3 = h.listen(_say_phrase(rng, OTHER), teacher=t3)
    out += [Bar("фраза: своё слышит само", f"источник {r2['source']}", "self", r2["source"] == "self"),
            Bar("фраза: …учитель не зван", f"{t2.calls}×", "0", t2.calls == 0),
            Bar("фраза: …слова верны", f"«{r2['text']}»", f"«{text}»", r2["text"] == text),
            Bar("фраза: доля учителя на повторе", f"{share:.2f}", "< 0.5", share < 0.5),
            Bar("фраза: незнакомая — к учителю", f"источник {r3['source']}, учитель {t3.calls}×",
                "teacher|mixed · 1×", r3["source"] in ("teacher", "mixed") and t3.calls == 1)]

    h2, t4 = LearnedHearing(), _Teacher(text)
    run_on = _run_together(PHRASE)
    n_seg = len(h2._segments(run_on))
    r4 = h2.listen(run_on, teacher=t4)
    learned = sorted(h2.to_dict()["trajectories"])
    out += [Bar("фраза слитно: кусков меньше слов", f"{n_seg} на {len(PHRASE)}", "< слов", n_seg < len(PHRASE)),
            Bar("фраза слитно: ничего не привязано", f"словарь {learned}", "[]", learned == []),
            Bar("фраза слитно: текст несёт учитель", f"«{r4['text']}»", f"«{text}»", r4["text"] == text)]
    return out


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


def _say_tempo(word: str, length_scale: float):
    """Рот в другом темпе (length_scale) — тем же процессом piper, что и рот дома."""
    from speech import mouth as m
    out = os.path.join(tempfile.gettempdir(), f"baddle_word_tempo_{os.getpid()}.wav")
    try:
        subprocess.run([m._exe()] + m._voice() + ["--length_scale", f"{length_scale:.3f}", "-f", out],
                       input=word.encode("utf-8"), cwd=os.path.join(m._dir(), "piper"),
                       capture_output=True, timeout=60, check=True)
        return m._spoken(out)
    except Exception:
        return None


def _codes() -> list:
    from hearing.words import _dtw_many
    _pin()
    rt = runtime()
    ear, bc = rt.ear.hearing, rt.substrate.belief_core
    sentences, _n_new = ear.read(" ".join(CODE_WORDS))
    words = [w for _s, ws in sentences for w in ws]
    codes = {w: rt.ear.wave(w) for w in words}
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
        ca, cb = rt.ear.wave(a), rt.ear.wave(b)
        if ca is None or cb is None:
            continue
        ovs.append((f"{a}/{b}", float(np.cos(ca - cb).mean())))
    out.append(Bar("коды ⓑ: анаграммы порознь", " · ".join(f"{p} {o:+.3f}" for p, o in ovs), "все < 0.5",
                   bool(ovs) and max(o for _p, o in ovs) < 0.5))
    sample = keys[:40]
    canon = {}
    for w in sample:
        wav = _say_tempo(w, 1.0)
        seq = ear._fine_seq(wav) if wav is not None else None
        if seq is not None and len(seq) > 1:
            canon[w] = seq
    hit = n = 0
    for w in sample:
        for ls in (0.8, 1.25):
            wav = _say_tempo(w, ls)
            seq = ear._fine_seq(wav) if wav is not None else None
            if seq is None or len(seq) < 2:
                continue
            ks = list(canon)
            best = ks[int(np.argmin(_dtw_many(seq, [canon[k] for k in ks])))]
            n += 1
            hit += int(best == w)
    acc_t = hit / max(1, n)
    out.append(Bar("коды ⓒ: темп — ухо выравнивает на своё", f"{acc_t:.3f} ({hit}/{n}, среди {len(canon)})", "≥ 0.9",
                   acc_t >= 0.9))
    return out


# ── словоформы: слышит ли ухо «отлив» в «отлива» ──

FORMS = [("отлив", "отлива"), ("собака", "собаку"), ("лодка", "лодки"), ("костёр", "костры"), ("берег", "берегу"),
         ("соль", "соли"), ("вода", "воде"), ("камень", "камнем"), ("ночь", "ночью"), ("память", "памяти")]
OTHERS = [("лес", "лесть"), ("кот", "котёл"), ("мир", "мираж"), ("сон", "сонный"), ("бег", "берег"),
          ("сок", "сокол"), ("пол", "полка"), ("вол", "волна"), ("кол", "колос"), ("пар", "парк")]
MEORI_Q = ("почему у меори бывает большой отлив", "почему у меори бывает ночь большого отлива", "ночь большого отлива")


def _forms() -> list:
    from hearing.words import _dtw_many
    from speech.conversation import text_code
    from speech.language import _wave_resonance_lines
    from speech.mouth import say_words
    _pin()
    rt = runtime()
    ear = rt.ear.hearing

    def ov(a, b):
        pa, pb = rt.ear.wave(a), rt.ear.wave(b)
        return float("nan") if pa is None or pb is None else float(np.cos(pa - pb).mean())

    def dtw(a, b):
        sa, sb = ear._fine_seq(said[a]), ear._fine_seq(said[b])
        return float("nan") if len(sa) < 2 or len(sb) < 2 else float(_dtw_many(sa, [sb])[0])

    said = say_words(sorted({w for p in FORMS + OTHERS for w in p}))
    rows = {tag: [(ov(a, b), dtw(a, b)) for a, b in pairs if a in said and b in said]       # порядок пар — порядок
            for tag, pairs in (("forms", FORMS), ("others", OTHERS))}                       # кодов уха
    f_ov, f_d = (np.array(c) for c in zip(*rows["forms"]))
    o_ov, o_d = (np.array(c) for c in zip(*rows["others"]))
    rnd = 1.0 / np.sqrt(rt.substrate.belief_core.n)
    above = int((f_ov > 2 * rnd).sum())
    out = [Bar("формы ⓐ: код — формы ближе чужих",
               f"формы {np.nanmean(f_ov):+.3f} · чужие {np.nanmean(o_ov):+.3f} · выше 2/√N {above}/{f_ov.size}",
               "формы > чужих, ≥ половины > 2/√N",
               bool(np.nanmean(f_ov) > np.nanmean(o_ov) and above >= f_ov.size / 2)),
           Bar("формы ⓑ: ухо DTW — формы ближе", f"формы {np.nanmean(f_d):.3f} · чужие {np.nanmean(o_d):.3f}",
               "формы < чужих", bool(np.nanmean(f_d) < np.nanmean(o_d)))]
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        rt.ear.ingest_book(f.read(), source="etalon:meori", max_sentences=200)
    for q in MEORI_Q:
        code = text_code(rt, q)
        lines = _wave_resonance_lines(code, rt.substrate, top_k=3) if code is not None else []
        hit = any("отлив" in str(ln).lower() for ln in lines)
        out.append(Bar(f"формы ⓒ: «{q}»", ("ДА: " if hit else "нет: ") + " | ".join(str(ln)[:70] for ln in lines),
                       "", None))
    return out


# ── память звука: эпизод, тишина, узнавание, поток, щель, повтор, время ──

def _sound() -> list:
    from memory.sound import _OFFSET_QUIET_S
    _pin()
    sr = 22050
    t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
    sounds = {"whistle2500": np.sin(2 * np.pi * 2500 * t), "hum150": np.sin(2 * np.pi * 150 * t),
              "rain_noise": np.random.default_rng(1).normal(0, 1, t.size), "tone440": np.sin(2 * np.pi * 440 * t)}
    rt = runtime()
    ev = _Events(rt)
    for wav in sounds.values():
        rt.ear.feed_audio(wav, store_memory=True)
    eps = _sounds(rt)
    out = [Bar("звук: 4 разных — 4 эпизода", f"{len(eps)}", "= 4", len(eps) == 4),
           Bar("звук: у каждого след улитки", f"{sum(bool(e['trace']['complex']) for e in eps)}/{len(eps)}", "все",
               all(e["trace"]["complex"] for e in eps))]
    before = len(_sounds(rt))
    res = rt.ear.feed_audio(np.zeros(t.size), store_memory=True)
    after = len(_sounds(rt))
    out.append(Bar("звук: тишина без следа", f"stored={res['stored_memory']}, эпизодов {before}→{after}",
                   "False · без нового", not res["stored_memory"] and after == before))
    n_fam = len(ev.of("heard_familiar_sound"))
    rt.ear.feed_audio(np.sin(2 * np.pi * 2480 * t), store_memory=True)
    fam = ev.of("heard_familiar_sound")
    out.append(Bar("звук: почти-повтор свиста — узнан раз", f"событий: {len(fam) - n_fam}", "= 1",
                   len(fam) - n_fam == 1))
    out.append(Bar("звук: …сходство узнанного", f"sim {fam[-1]['similarity']} · valence {fam[-1].get('past_valence')}",
                   "> 0.7", fam[-1]["similarity"] > 0.7) if fam else
               Bar("звук: …сходство узнанного", "события узнавания нет", "> 0.7", None))

    silence = np.zeros(2048)
    sound = np.sin(2 * np.pi * 600 * np.linspace(0, 0.093, 2048, endpoint=False))
    rt2 = runtime()
    quiet = int(np.ceil(_OFFSET_QUIET_S * float(rt2._cochlear_adapter.sr) / 2048))   # кадров тишины = затихание
    n0 = len(_sounds(rt2))
    flags = _stream(rt2, [silence] * 20 + [sound] * 5 + [silence] * quiet)
    stored = len(_sounds(rt2)) - n0
    out += [Bar("звук поток: одно событие, не по кадру", f"{stored} (20 тишины · 5 звука · {quiet} тишины)", "= 1",
                stored == 1),
            Bar("звук поток: записан на затихании", f"кадр {flags.index(True) if True in flags else '—'}", "≥ 25",
                flags.index(True) >= 25 if True in flags else False)]
    n1 = len(_sounds(rt2))
    _stream(rt2, [silence] * 30)
    out.append(Bar("звук поток: тишина — ничего", f"{len(_sounds(rt2)) - n1}", "= 0", len(_sounds(rt2)) == n1))

    rt3 = runtime()
    n0 = len(_sounds(rt3))
    _stream(rt3, [silence] * 20 + [sound] * 3 + [silence] * (quiet - 1) + [sound] * 3 + [silence] * quiet)
    out.append(Bar(f"звук поток: щель {quiet - 1} кадра — одно событие", f"{len(_sounds(rt3)) - n0}", "= 1",
                   len(_sounds(rt3)) - n0 == 1))

    rt4 = runtime()
    for wav in sounds.values():
        rt4.ear.feed_audio(wav, store_memory=True)
    n_before = len(_sounds(rt4))
    w_before = float(_sounds(rt4)[0]["weight"])
    res = rt4.ear.feed_audio(sounds["whistle2500"], store_memory=True)
    n_after = len(_sounds(rt4))
    w_after = float(_sounds(rt4)[0]["weight"])
    out += [Bar("звук повтор: 4 без ложного слияния", f"{n_before}", "= 4", n_before == 4),
            Bar("звук повтор: тождественный — без нового", f"{n_before}→{n_after}, stored={res['stored_memory']}",
                "без нового", n_after == n_before),
            Bar("звук повтор: вес узнанного растёт", f"{w_before}→{w_after}", "растёт", w_after > w_before)]

    def two_tone(f1, f2, dur=0.4):
        ht = np.linspace(0, dur / 2, int(22050 * dur / 2), endpoint=False)
        return np.concatenate([np.sin(2 * np.pi * f1 * ht), np.sin(2 * np.pi * f2 * ht)])
    rtt = runtime()
    rtt.ear.feed_audio(two_tone(440, 2500), store_memory=True)
    rtt.ear.feed_audio(sounds["hum150"], store_memory=True)
    n_b = len(_sounds(rtt))
    rtt.ear.feed_audio(two_tone(2500, 440), store_memory=True)        # тот же спектр, обратный во времени
    n_a = len(_sounds(rtt))
    out.append(Bar("звук: обращённый во времени — отдельно", f"{n_b}→{n_a}", "+1", n_a == n_b + 1))
    return out


# ── радио: непрерывный поток, как его шлёт микрофон ──

def _radio() -> list:
    from memory.sound import sound_resemblance, sound_signature
    from world.radio import COCHLEAR_SR as SR, STREAM_CHUNK

    def norm(x, rms=0.3):
        x = np.asarray(x, dtype=np.float32)
        cur = float(np.sqrt(np.mean(x ** 2))) or 1.0
        return (x * (rms / cur)).astype(np.float32)

    def chord(freqs, dur):
        tt = np.arange(int(dur * SR)) / SR
        return norm(sum(np.sin(2 * np.pi * f * tt) for f in freqs))

    def speechlike(dur, seed=1):
        rng = np.random.default_rng(seed)
        tt = np.arange(int(dur * SR)) / SR
        return norm(rng.standard_normal(tt.shape) * (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * tt))
                    * (np.sin(2 * np.pi * 700 * tt) * 0.4 + 1.0))

    def chunks(samples):
        samples = np.asarray(samples, dtype=np.float32)
        return [samples[i:i + STREAM_CHUNK] for i in range(0, len(samples), STREAM_CHUNK)]

    _pin()
    rt = runtime()
    ev = _Events(rt)
    tune, jingle = chord([220.0, 277.18, 329.63], 2.5), chord([392.0, 493.88, 587.33], 1.5)
    speech = speechlike(2.5)
    noise = norm(np.random.default_rng(2).standard_normal(int(2.5 * SR)))
    sil = np.zeros(int(0.7 * SR), dtype=np.float32)
    _stream(rt, chunks(np.concatenate([sil, tune, sil, speech, sil])))
    eps = len(_sounds(rt))
    hear = rt._cochlear_adapter.hear
    sig_tune = sound_signature(hear(tune))
    rep = sound_resemblance(sig_tune, sound_signature(hear(chord([220.0, 277.18, 329.63], 2.5))))
    cross = sound_resemblance(sig_tune, sound_signature(hear(speech)))
    fam0 = len(ev.of("heard_familiar_sound"))
    _stream(rt, chunks(np.concatenate([tune, sil, jingle, sil])))
    fam = len(ev.of("heard_familiar_sound")) - fam0
    n_cross = sound_resemblance(sig_tune, sound_signature(hear(noise)))
    return [Bar("радио: события из потока", f"{eps}", "≥ 2", eps >= 2),
            Bar("радио: повтор мелодии ближе речи", f"повтор {rep:.3f} · речь {cross:.3f}", "повтор > речи", rep > cross),
            Bar("радио: мелодия снова — узнана", f"узнаваний: {fam}", "≥ 1", fam > 0),
            Bar("радио: шум дальше повтора", f"шум {n_cross:.3f} · повтор {rep:.3f}", "шум < повтора", n_cross < rep),
            Bar("радио: эпизодов звука всего", f"{len(_sounds(rt))}", "", None)]


def run(ctx) -> list:
    saved = {k: os.environ.get(k) for k in ("BADDLE_DAY_S", "BADDLE_VOICE_NOISE")}   # `pin` — только на эту секцию
    try:
        bars = []
        for part in ((_word, _phrase, _codes, _forms) if mouth() else ()) + (_sound, _radio):
            bars += part()
            gc.collect()
        if not mouth():
            bars.insert(0, Bar("слово · фраза · коды · формы", "рта нет — пропущено", "", None))
        return bars
    finally:
        _SAID.clear()
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
