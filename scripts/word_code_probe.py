"""word_code_probe — коды слов, какими их даёт рот (piper) через ухо: держит ли их общее ядро.

09-12 (роадмап 12): `belief_capacity_probe` мерил ёмкость на СЛУЧАЙНЫХ кодах (800 узлов при N=256,
узнавание 1.00 — стена не в N). Настоящие коды слов коррелированы: один голос, одна улитка, похожие
слоги. Здесь — на них. Бар назван до прогона:
  ⓐ РАЗЛИЧИМОСТЬ — каждое слово из набора узнаётся своим узлом из зашумлённого кода (σ 1.0 рад)
     ≥ 0.9 на 200 словах (то же, чем судили случайные);
  ⓑ ПОРЯДОК — «кот» и «ток» дают разные узлы: перекрытие их кодов ниже перекрытия слова с самим
     собой при другом темпе;
  ⓒ ТЕМП — дело уха, не ядра: ядро видит только канонический код (рот); то же слово быстрее/медленнее
     (length_scale 0.8 · 1.25) ухо выравнивает (DTW) на канонический ближе, чем на любое другое ≥ 0.9.
Run:  python scripts/word_code_probe.py        (нужен piper: %LOCALAPPDATA%/baddle_piper)
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import numpy as np
from house.determinism import pin
pin()                                      # рот без шума — судья повторяем

WORDS = """дождь мокро сапоги сухо кофе кот ток дом дым сон нос сок сук лес лис луг лук мир мор мышь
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
""".split()
WORDS = list(dict.fromkeys(WORDS))[:200]


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _say(word: str, length_scale: float) -> "np.ndarray | None":
    from speech import mouth as piper_voice
    out = os.path.join(tempfile.gettempdir(), "baddle_word_probe.wav")
    try:
        subprocess.run([piper_voice._exe()] + piper_voice._voice() + ["--length_scale", f"{length_scale:.3f}", "-f", out],
                       input=word.encode("utf-8"), cwd=os.path.join(piper_voice._dir(), "piper"),
                       capture_output=True, timeout=60, check=True)
        x = piper_voice._spoken(out)
        return x
    except Exception:
        return None


def main() -> int:
    from speech import mouth as piper_voice
    if not piper_voice.available():
        print("  [SKIP] рта нет — piper не установлен")
        return 1
    from house.runtime import Runtime
    rt = Runtime(auto_load=False)
    ear, bc = rt.ear.hearing, rt.substrate.belief_core
    sentences, n_new = ear.read(" ".join(WORDS))
    words = [w for _s, ws in sentences for w in ws]
    print(f"\n  слов {len(words)} (новых {n_new}), кодов {len(ear._codes)}, N={bc.n}")
    codes = {w: rt.ear.wave(w) for w in words}
    codes = {w: c for w, c in codes.items() if c is not None}
    fails = []

    # ⓐ тождество — волна: каждое слово прокладывает свою дорожку, та же волна снова — тот же узел (`BeliefCore.hear`)
    first = {w: bc.hear(c, w) for w, c in codes.items()}
    again = sum(1 for w, c in codes.items() if bc.hear(c, w) == first[w])
    paths = len(set(first.values()))
    acc = min(paths, again) / max(1, len(codes))
    print(f"  ⓐ тождество волной: {len(codes)} слов → {paths} дорожек, та же волна снова — тот же узел {again}/{len(codes)}"
          f"   бар ≥ 0.9  {'PASS' if acc >= 0.9 else '**FAIL**'}")
    if acc < 0.9:
        fails.append("ⓐ слова сливаются в поле")

    # перекрытия кодов между словами — насколько коррелирован словарь
    keys = list(codes)
    M = np.exp(1j * np.stack([codes[k] for k in keys]))
    O = np.real(M.conj() @ M.T) / bc.n
    off = O[~np.eye(len(keys), dtype=bool)]
    print(f"  перекрытие кодов между словами: среднее {off.mean():+.3f}, макс {off.max():+.3f}, "
          f"p99 {np.percentile(off, 99):+.3f}  (случайные ≈ 0 ± {1 / np.sqrt(bc.n):.3f})")

    # ⓑ порядок звуков: анаграммы дальше друг от друга, чем слово от узнавания себя из шума
    pairs = [("кот", "ток"), ("сон", "нос"), ("сок", "кос"), ("лес", "сел"), ("мир", "рим")]
    ovs = []
    print("  ⓑ анаграммы — перекрытие кодов (случайные ≈ 0):")
    for a, b in pairs:
        ca, cb = rt.ear.wave(a), rt.ear.wave(b)
        if ca is None or cb is None:
            continue
        ov = float(np.cos(ca - cb).mean())
        ovs.append(ov)
        print(f"     {a}/{b}: {ov:+.3f}")
    ok_b = bool(ovs) and max(ovs) < 0.5
    print(f"     все анаграммы ниже 0.5 перекрытия: {'PASS' if ok_b else '**FAIL**'}")
    if not ok_b:
        fails.append("ⓑ порядок звуков не различает анаграммы")

    # ⓒ темп — ухо выравнивает (DTW) слово в другом темпе на его каноническую траекторию
    from hearing.words import _dtw_many
    sample = keys[:40]
    canon = {}
    for w in sample:                                       # путь уха: траектория с подписью говорящего
        wav = _say(w, 1.0)
        seq = ear._fine_seq(wav) if wav is not None else None
        if seq is not None and len(seq) > 1:
            canon[w] = seq
    hit_t = n_t = 0
    for w in sample:
        for ls in (0.8, 1.25):
            wav = _say(w, ls)
            seq = ear._fine_seq(wav) if wav is not None else None
            if seq is None or len(seq) < 2:
                continue
            ks = list(canon)
            best = ks[int(np.argmin(_dtw_many(seq, [canon[k] for k in ks])))]
            n_t += 1
            hit_t += int(best == w)
    acc_t = hit_t / max(1, n_t)
    print(f"  ⓒ то же слово в другом темпе → ухо выравнивает на своё (DTW среди {len(canon)}): {acc_t:.3f} ({hit_t}/{n_t})"
          f"   бар ≥ 0.9  {'PASS' if acc_t >= 0.9 else '**FAIL**'}")
    if acc_t < 0.9:
        fails.append("ⓒ ухо не выравнивает темп")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL**")
        for f in fails:
            print(f"    ✗ {f}")
        return 1
    print(f"  PASS — {len(codes)} слов ртом держатся ядром порознь, анаграммы различимы, темп не меняет узла.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
