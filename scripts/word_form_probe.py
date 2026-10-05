"""word_form_probe — СЛОВОФОРМА КАК ДРУГОЕ СЛОВО (роадмап 39, замер до стройки; 09-13 вечер).

Царь-прогон: «почему у меори бывает большой отлив?» не поднимает «Ночь большого отлива меори празднуют…» — «отлив» и
«отлива» суть разные звуки и разные узлы; Меори «не припоминается» после 34 прочитанных предложений, потому что вопрос
не делит словоформ с прочитанным. Морфологии у слова-как-звука нет по построению, словарь заводить нельзя. Вопрос
к органу, не к правилу: слышит ли ухо «отлив» в «отлива» — у двух форм общее НАЧАЛО движения звука, а код, приведённый
к K кадрам, это начало растягивает по-разному.

  ⓐ КОД ЯДРА: перекрытие кодов (cos средний) у пар ФОРМ одного слова против пар РАЗНЫХ слов с общим началом;
     бар: формы ближе чужих — средняя разность > 0 и формы выше случайного (≈ 0 ± 0.06) хотя бы у половины пар.
  ⓑ УХО: расстояние DTW (тембр ⊕ движение) у тех же пар; бар тот же — формы ближе чужих.
  ⓒ ГИППОКАМП: после чтения мира Меори резонанс на вопрос с ДРУГОЙ формой («…большой отлив») против той же формы
     («…большого отлива»): всплывает ли предложение об отливе. Печатается, без бара — это и есть открытый вопрос.

usage: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/word_form_probe.py   (рот piper обязателен)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402
from house.determinism import pin  # noqa: E402
pin()                                      # рот без шума и сиды — судья повторяем (шум piper качал его прогон от прогона)

FORMS = [("отлив", "отлива"), ("собака", "собаку"), ("лодка", "лодки"), ("костёр", "костры"), ("берег", "берегу"),
         ("соль", "соли"), ("вода", "воде"), ("камень", "камнем"), ("ночь", "ночью"), ("память", "памяти")]
OTHERS = [("лес", "лесть"), ("кот", "котёл"), ("мир", "мираж"), ("сон", "сонный"), ("бег", "берег"),
          ("сок", "сокол"), ("пол", "полка"), ("вол", "волна"), ("кол", "колос"), ("пар", "парк")]


def _ov(rt, a, b) -> float:
    pa, pb = rt.ear.wave(a), rt.ear.wave(b)
    return float("nan") if pa is None or pb is None else float(np.cos(pa - pb).mean())


def _dtw(ear, said, a, b) -> float:
    from hearing.words import _dtw_many
    sa, sb = ear._fine_seq(said[a]), ear._fine_seq(said[b])
    return float("nan") if len(sa) < 2 or len(sb) < 2 else float(_dtw_many(sa, [sb])[0])


def main() -> int:
    from house.runtime import Runtime
    from speech import mouth as piper_voice
    if not piper_voice.available():
        print("  [SKIP] рта нет (piper)")
        return 1
    rt = Runtime(auto_load=False)
    ear = rt.ear.hearing
    words = sorted({w for p in FORMS + OTHERS for w in p})
    said = piper_voice.say_words(words)
    print(f"сказано ртом {len(said)} слов из {len(words)}")
    fails = []
    for tag, pairs in (("формы одного слова", FORMS), ("разные слова с общим началом", OTHERS)):
        ovs = [(a, b, _ov(rt, a, b), _dtw(ear, said, a, b)) for a, b in pairs if a in said and b in said]
        print(f"\n{tag}:")
        for a, b, o, d in ovs:
            print(f"   {a}/{b}: код {o:+.3f} · ухо DTW {d:.3f}")
        if tag.startswith("формы"):
            f_ov, f_d = np.array([o for _a, _b, o, _d in ovs]), np.array([d for _a, _b, _o, d in ovs])
        else:
            o_ov, o_d = np.array([o for _a, _b, o, _d in ovs]), np.array([d for _a, _b, _o, d in ovs])
    rnd = 1.0 / np.sqrt(rt.substrate.belief_core.n)
    print(f"\nⓐ код ядра: формы {np.nanmean(f_ov):+.3f} против чужих {np.nanmean(o_ov):+.3f} (случайные ≈ 0 ± {rnd:.3f}); "
          f"форм выше случайного: {int((f_ov > 2 * rnd).sum())}/{f_ov.size}")
    ok_a = np.nanmean(f_ov) > np.nanmean(o_ov) and (f_ov > 2 * rnd).sum() >= f_ov.size / 2
    print(f"   {'PASS' if ok_a else 'FAIL'} — формы ближе чужих и хотя бы у половины пар выше случайного")
    if not ok_a:
        fails.append("ⓐ код ядра не слышит форму")
    print(f"ⓑ ухо: формы DTW {np.nanmean(f_d):.3f} против чужих {np.nanmean(o_d):.3f}")
    ok_b = np.nanmean(f_d) < np.nanmean(o_d)
    print(f"   {'PASS' if ok_b else 'FAIL'} — формы ближе чужих")
    if not ok_b:
        fails.append("ⓑ ухо не слышит форму")
    # ⓒ гиппокамп на вопрос с другой формой
    from speech.conversation import text_code
    from speech.language import _wave_resonance_lines
    with open(os.path.join(_ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        rt.ear.ingest_book(f.read(), source="etalon:meori", max_sentences=200)
    print("\nⓒ гиппокамп после чтения Меори — всплывает ли предложение об отливе:")
    for q in ("почему у меори бывает большой отлив", "почему у меори бывает ночь большого отлива",
              "ночь большого отлива"):
        code = text_code(rt, q)
        lines = _wave_resonance_lines(code, rt, rt.substrate, top_k=3) if code is not None else []
        hit = any("отлив" in str(ln).lower() for ln in lines)
        print(f"   «{q}» → {'ДА' if hit else 'нет'}: " + " | ".join(str(ln)[:70] for ln in lines))
    print("\n=== verdict ===")
    if fails:
        print("  **FAIL**")
        for f_ in fails:
            print(f"    ✗ {f_}")
        return 1
    print("  PASS — форма слышна и кодом, и ухом; резонанс по другой форме — см. ⓒ (открытый вопрос 39)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
