"""thought_walk_probe — ходит ли мысль и встаёт ли сама (мышление по словам, 09-12; бой мысли, 09-16).

⊗ ПЕРЕ-РЕГИСТРАЦИЯ 09-16 (бой мысли, Игорь: «мышление толкается одним из чувств, движется, субстрат говорит, потом
оседает и останавливается»): шаг мысли больше не освежает окно — он переносит остывшую энергию курсора, и бой,
открытый толчком (последнее прочитанное), кончается сам, когда энергия ушла. Прежняя проба читала «сильнейший держимый
узел» каждого такта как след мысли (он и был курсором); теперь след — ПУТЬ боя (`settled.path`). Бары:
  ⓐ ИДЁТ — бой после последнего толчка ≥ 8 шагов (энергия единицы на остывании 0.85…0.9 даёт ~10…15 шагов);
  ⓑ ИДЁТ ПО СЛОВАМ, А НЕ КРУТИТСЯ — в пути боя ≥ 6 разных слов (чанки в пути раскрываются в члены);
  ⓑ′ НЕ ПО ХАБАМ — как прежде;
  ⓒ ВСТАЁТ — событий `settled` за 300 тактов ≥ 1 и ⓔ МОЛЧИТ ПОТОМ — бои следующих 100 тактов шагов не делают (бой, шедший
     к концу, закрылся бы там с шагами; 10-04: мысль слышится снаружи, подписчиком событий, — счётчиков пробы в органе нет);
  ⓓ ГАСНЕТ, ГДЕ ПРОДОЛЖИТЬ НЕЧЕМ — свежее поле с одним словом: шагов 0, окно пусто к 100-му такту.

⊗ ПЕРЕ-РЕГИСТРАЦИЯ 09-13 вечер (роадмап 38): прежние 300 шагов и 48 разных слов за 300 тактов были ХОДОМ ПО ХАБАМ —
направленное чтение вело от любого слова к «и» · «не» · «у», и оттуда куда угодно; так «мысль» ходила по всему словарю.
С информацией ребра вместо его веса (специфичность) от слова ведут только ЕГО преемники, конец предложения — тупик,
и в двенадцати репликах мысль честно выдыхается на второй (`день ↔ парке`). Мысль, которой есть где ходить, живёт в
корпусе, где слова повторяются в РАЗНЫХ предложениях и цепи сцепляются: тот же корпус, что у царь-прогона — мир Меори
⊕ реплики разговора. Бар назван до прогона:
  ⓐ ЖИВА — за 300 холостых тактов ≥ 20 шагов: корпус мысль проходит один раз и гаснет (усталость), и откуда она
     стартует, решает последнее прочитанное — снимок окна на одном такте был одной выборкой (прогоны: 90 · 55 · 26 · 15
     шагов при старте из реплик разговора, чьи цепи коротки и оторваны); мир читается последним, сиды прижаты;
  ⓑ ИДЁТ, А НЕ КРУТИТСЯ — за 300 тактов на ходу ≥ 12 разных слов (усталость узла ⊕ перескок в тупике выводят из петли);
  ⓑ′ НЕ ПО ХАБАМ — доля служебных слов среди слов хода не выше 1.5× их доли среди слов корпуса (истина пробы —
     стоп-список; у органа списка нет). Ход по «что за чем» проходит через «на» и «её» там, где проходит предложение,
     — болезнь хаба была в том, что хаб оказывался ЦЕЛЬЮ всякого чтения (старый ход оседал на «я · что · тем»);
  ⓒ ОСЕДАЕТ — событий оседания (`settled`) за 300 тактов ≥ 1: мысль шла и встала, и поле объявило итог
     (⊗ 09-15: оседание читалось по скорости коры, теперь — по ходу самой мысли);
  ⓓ ГАСНЕТ, ГДЕ ПРОДОЛЖИТЬ НЕЧЕМ — свежее поле с одним прочитанным словом: шагов 0, окно пусто к 100-му такту.
Run:  python scripts/thought_walk_probe.py        (нужен piper)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402


def _idle(rt, n: int) -> tuple:
    """Организм слышится СНАРУЖИ — подписчиком событий, как его слышит интерфейс (счётчиков пробы в органе нет). → (путь мысли
    за закрытые бои — чанки раскрыты в слова, узлов в окне на 30-м такте, шагов в закрытых боях, оседаний)."""
    import queue
    bc = rt.substrate.belief_core
    q = queue.Queue()
    rt._event_subscribers.append(q)
    held_30, trail, steps, settled = None, [], 0, 0
    for i in range(n):
        rt.tick(1)
        if i == 29:
            held_30 = len(bc.held_keys())
        while not q.empty():
            e = q.get()
            if e.get("kind") != "settled":
                continue
            settled += 1
            steps += int(e["steps"])
            for k in e.get("path") or []:
                if str(k).startswith("chunk:"):
                    trail.extend(m for m in bc.chunk_members(k) if str(m).startswith("слово:"))
                else:
                    trail.append(str(k))
    rt._event_subscribers.remove(q)
    return trail, held_30, steps, settled


def main() -> int:
    from speech import mouth as piper_voice
    if not piper_voice.available():
        print("  [SKIP] рта нет — piper не установлен")
        return 1
    from house.runtime import Runtime
    from speech.conversation import read_into_field
    from scripts.theme_probe import PART2
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    from house.determinism import pin
    pin()
    rt = Runtime(auto_load=False)
    rt.llm_gateway.config.api_url = ""                 # мысль здесь не озвучивается — судим ход, не рот
    for s in PART2:                                    # разговор — раньше, мир — последним: мысль стартует из держимого,
        read_into_field(rt, s, "user_message")        #   а держится последнее прочитанное, и у мира цепи сцеплены
    with open(os.path.join(root, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        rt.ear.ingest_book(f.read(), source="etalon:meori", max_sentences=200)
    bc = rt.substrate.belief_core
    word_of = bc.label                                 # голос рта — метка узла; узел — волна
    trail, held_100, steps, settled = _idle(rt, 300)
    _t, _h, steps_tail, _s = _idle(rt, 100)           # молчала ли к концу: бой, шедший тогда, закрылся бы здесь с шагами
    words = [k for k in dict.fromkeys(trail) if str(k).startswith("слово:")]
    distinct = len(words)
    STOP = {"и", "в", "не", "я", "на", "у", "а", "что", "это", "как", "с", "по", "о", "но", "же", "то", "ли", "бы",
            "он", "она", "они", "мы", "ты", "вы", "его", "её", "их", "за", "из", "от", "до", "для", "при", "без",
            "под", "над", "тем", "чем", "там", "тут", "же", "да", "нет", "ни", "так", "уже", "ещё", "или"}
    hubs = [word_of(k) for k in words if word_of(k) in STOP]
    with open(os.path.join(root, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        corpus = [w for _s, ws in rt.ear.hearing.read(f.read())[0] for w in ws] + [w for s in PART2 for _t, ws in rt.ear.hearing.read(s)[0] for w in ws]
    corpus_share = sum(1 for w in corpus if w in STOP) / max(1, len(corpus))
    trail_share = len(hubs) / max(1, distinct)
    print(f"  ход: {' → '.join(word_of(k) for k in trail[:18])} …")
    print(f"  шагов {steps} · держится на 30-м такте {held_100} слов · разных слов {distinct} · оседаний {settled}"
          f" · служебных в ходе {len(hubs)}/{distinct} ({trail_share:.2f} против {corpus_share:.2f} в корпусе) {hubs[:5]}")
    fails = []
    ok_a = steps >= 8
    ok_b = distinct >= 6
    ok_b2 = trail_share <= 1.5 * corpus_share
    ok_c = settled >= 1
    ok_e = steps_tail == 0
    print(f"  ⓐ идёт (≥ 8 шагов): {'PASS' if ok_a else '**FAIL**'}   ⓑ разных слов ≥ 6: {'PASS' if ok_b else '**FAIL**'}   "
          f"ⓑ′ не по хабам (≤ 1.5× доли корпуса): {'PASS' if ok_b2 else '**FAIL**'}   ⓒ встаёт (≥ 1): {'PASS' if ok_c else '**FAIL**'}   "
          f"ⓔ молчит потом (шагов в боях следующих 100 тактов {steps_tail}): {'PASS' if ok_e else '**FAIL**'}")
    if not ok_a:
        fails.append("ⓐ мысль не идёт")
    if not ok_b:
        fails.append("ⓑ мысль крутится в петле")
    if not ok_b2:
        fails.append("ⓑ′ мысль ходит по хабам")
    if not ok_c:
        fails.append("ⓒ мысль не встаёт")
    if not ok_e:
        fails.append("ⓔ мысль не молчит после боя")

    rt2 = Runtime(auto_load=False)
    rt2.llm_gateway.config.api_url = ""
    read_into_field(rt2, "кот", "user_message")
    _trail2, _h2, steps2, _s2 = _idle(rt2, 100)
    held2 = len(rt2.substrate.belief_core.held_keys())   # к 100-му такту
    ok_d = steps2 == 0 and held2 == 0
    print(f"  ⓓ одно слово без продолжения: шагов {steps2}, окно на 100-м такте {held2}   {'PASS' if ok_d else '**FAIL**'}")
    if not ok_d:
        fails.append("ⓓ мысль не гаснет без продолжения")
    print("\n=== verdict ===")
    if fails:
        print("  **FAIL**")
        for f in fails:
            print(f"    ✗ {f}")
        return 1
    print("  PASS — мысль ходит сама по учёному порядку слов, держит себя, не крутится и не ходит по хабам, оседает, "
          "гаснет без продолжения.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
