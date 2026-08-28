"""ОДНА ЛИ ОСЬ У ДВУХ ПОЛЕЙ ДОМА — замер на настоящем вопросе узнавания.

## ВОПРОС

Поле пути и поле понятий отличаются не решателем, а тем, СКОЛЬКО путей доживает до ответа:

    ε → 0   выживает ОДИН      лучевой предел (Ферма) · минимум единствен · удерживать нечего
    ε → ∞   выживают ВСЕ       сумма по путям (Фейнман) · интерференция · девять динамик удержания

Поле доступности прошло эту ось СНИЗУ ВВЕРХ и выиграло полосу (|car_x| 0.178 → 0.127, ε = λ/v).
Поле понятий стои́т БЛИЖЕ К НИЗУ: латеральное торможение вычитает тягу всех, кроме победителя.
⇒ два поля разъехались по ОДНОЙ оси в РАЗНЫЕ стороны, и ни одно не выбирало сторону — её выбрал
вопрос. Здесь мерится, ПРАВДА ЛИ ЭТО: ходит ли узнавание по той же оси и где у него оптимум.

## ПРЕ-РЕГИСТРАЦИЯ, БАРОМ ЗАДОМ НАПЕРЁД — три различимых исхода, и рамку держит только один

  ① РАМКА ВЕРНА     узнавание ПАДАЕТ к ε → ∞ (сумма мешает виды) и держится у ε → 0. Тогда сторону
                    оси диктует вопрос, диспетчер не нужен, а сегодняшнее правило есть точка на ней.
  ② РАМКА ЛОЖНА     узнавание ПЛОСКО по ε ⇒ соперничество бита не несёт, и латеральное торможение
                    надо сносить — это была бы большая правка в минус.
  ③ РАМКА НЕПОЛНА   оптимум В СЕРЕДИНЕ ⇒ ε есть настоящая свободная ручка, и её обязано вывести
                    что-то из тела, как `λ/v` у пути. Пока не выведено — рамка не закрыта.

⚠ Материал НЕ синтетический: 33 буквы, посадка шрифтом A, узнавание шрифтом B — тот самый вопрос,
которым живёт `eye_probe` (ЛИЧНОСТЬ, `belief узнал`). На случайных ортогональных образцах вопрос
вырожден в ОДИН минимум, и любая ось даст 100% — это проверено и потому здесь не берётся.

⚠⚠ ЦЕНА ПРИБОРА — ЧАСТЬ ЕГО ГОДНОСТИ. Первая редакция брала `energy ВСЯ` (4400 клеток), и `BeliefCore`
квадратичен по ширине: посадка 33 узлов 14.7 с, одно узнавание 1.06 с ⇒ тридцать прогонов = 25 минут.
Судья на своём этаже обязан отвечать за секунды. Взят УЗКИЙ код (`energy 1-4`, 800) — он в тридцать
раз дешевле и при этом ТРУДНЕЕ: baseline 51.5% против 71.7%, то есть неоднозначности больше, а это
ровно тот режим, в котором ось и обязана себя показать. Концы оси перепроверяются ШИРОКИМ кодом.
⚠ Орган зовётся КАК ЕСТЬ: `BeliefCore.recognize` через `SETTLE_EPS`; своей копии settle здесь нет.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/eps_axis_probe.py
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "scripts"))  # noqa
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np                                                        # noqa: E402
from adapters.eye import Eye                                              # noqa: E402
from core.belief_core import BeliefCore                                   # noqa: E402
import eye_probe as EP                                                    # noqa: E402

EPS = [None, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 1e9]
SEEDS = 3


def codes(eye, h, seed, wide=False):
    """Виды A (шрифт A, чисто) и B (шрифт B ⊕ сдвиг ⊕ масштаб) — как их строит `eye_probe`."""
    rng = np.random.default_rng(seed)
    A = [EP.card(c, EP.FONT_A, h) for c in EP.ALPHA]
    B = [EP.card(c, EP.FONT_B, h, dx=rng.uniform(-h * .06, h * .06),
                 dy=rng.uniform(-h * .06, h * .06), scale=rng.uniform(.85, 1.18))
         for c in EP.ALPHA]
    ca, cb = EP.collect(eye, A), EP.collect(eye, B)
    k = "eye:energy  ВСЯ" if wide else "eye:energy  1-4"
    return ca[k], cb[k]


def reads(A, B, eps):
    """Тот же харнесс, что у `eye_probe.belief_reads`, только с зажимом оси."""
    bc = BeliefCore(n_units=int(A.shape[1]), seed=7)
    bc.SETTLE_EPS = eps
    for i, nm in enumerate(EP.ALPHA):
        bc.plant_node(nm, A[i])
    return sum(int(bc.recognize(B[i])[0] == nm) for i, nm in enumerate(EP.ALPHA)) / len(EP.ALPHA)


def main():
    eye = Eye()
    h = EP.key_height(eye)
    rows = {e: [] for e in EPS}
    for sd in range(SEEDS):
        A, B = codes(eye, h, 11 + sd)
        for e in EPS:
            rows[e].append(reads(A, B, e))
    wide_rows = {}
    for e in (None, 1e-4, 1e9):                     # концы оси ⊕ сегодня — ШИРОКИМ кодом
        A, B = codes(eye, h, 11, wide=True)
        wide_rows[e] = reads(A, B, e)
    print("=" * 78)
    print(f"УЗНАВАНИЕ ВДОЛЬ ОСИ «СКОЛЬКО ПУТЕЙ ДОЖИВАЕТ» — 33 буквы, A→B, {SEEDS} сида")
    print(f"  {'ε':>10}   {'что это':<26}{'узнал':>8}{'±':>7}")
    for e in EPS:
        v = np.asarray(rows[e], float)
        nm = ("сегодня (запас над соперником)" if e is None else
              "ЛУЧ: выживает один" if e <= 1e-3 else
              "СУММА: выживают все" if e >= 1e6 else "")
        lab = "—" if e is None else f"{e:.0e}"
        print(f"  {lab:>10}   {nm:<26}{v.mean():>7.1%}{v.std():>7.1%}")
    print("-" * 78)
    base = np.mean(rows[None])
    ray, sm = np.mean(rows[1e-4]), np.mean(rows[1e9])
    mid = max((np.mean(rows[e]) for e in EPS if e is not None and 1e-3 < e < 1e6), default=0.0)
    print(f"  ЛУЧ {ray:.1%} · СЕГОДНЯ {base:.1%} · СУММА {sm:.1%} · лучшая СЕРЕДИНА {mid:.1%}")
    if mid > max(ray, sm, base) + 0.03:
        v = "③ РАМКА НЕПОЛНА — оптимум В СЕРЕДИНЕ, ε есть свободная ручка и требует вывода"
    elif abs(ray - sm) < 0.03:
        v = "② РАМКА ЛОЖНА — узнавание ПЛОСКО по оси: соперничество бита не несёт"
    elif ray > sm:
        v = "① РАМКА ВЕРНА — луч бьёт сумму: сторону оси диктует ВОПРОС, диспетчер не нужен"
    else:
        v = "⊗ ОБРАТНО ОЖИДАНИЮ — сумма бьёт луч на вопросе со многими минимумами"
    print("  ВЕРДИКТ:", v)
    print("-" * 78)
    print("ПЕРЕПРОВЕРКА ШИРОКИМ КОДОМ (4400 клеток, один сид) — те же концы оси")
    for e, val in wide_rows.items():
        print(f"  {'сегодня' if e is None else ('ЛУЧ' if e < 1 else 'СУММА'):<10}{val:>7.1%}")
    print("=" * 78)


if __name__ == "__main__":
    main()
