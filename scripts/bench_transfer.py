"""Контроль переноса между разными звуками при равных частотах. Нужен Piper."""
from copy import copy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.runtime import Runtime
from speech.language import recalled_keys


def run(swap):
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    bc._use_labels = False
    a, b = ("кошка", "собака") if swap else ("собака", "кошка")
    phrases = ["пёс лает охраняет двор", "собака спит", "кошка играет",
               f"{a} лает охраняет двор", f"{b} мурлычет ловит мышей"]

    def hear(text, source):
        result = rt.hear(text, source=source)
        rt.hear_out(result["end"])
        return result["episodes"]

    keys = hear(". ".join(phrases[:3]), "book")
    before = bc.MP.clone()
    keys += hear(". ".join(phrases[3:]), "book")
    learned = bc.MP - before
    query = hear("пёс", "user_message")
    assert not bc._labels and len(keys) == len(phrases)
    found = recalled_keys(rt.substrate, query)
    # Только проверяющий знает, какой из двух фактов связан с подсказкой.
    print(phrases[3], "→", [phrases[keys.index(k)] for k in found if k in keys], flush=True)
    target, control = (2, 1) if swap else (1, 2)
    # Отключаем только длинные пути при чтении. Геометрия из общего кэша не меняется.
    original = bc._lat
    bc._lat = copy(original)
    bc._lat.order = lambda wave, adjoint=False: wave
    local = recalled_keys(rt.substrate, query)
    bc._lat = original
    print("только один переход", [phrases[keys.index(k)] for k in local if k in keys], flush=True)
    bc.MP.sub_(learned)
    cut = recalled_keys(rt.substrate, query)
    print("после вычитания вклада двух окружений", [phrases[keys.index(k)] for k in cut if k in keys], flush=True)
    return keys[target] in found and keys[control] not in found and cut == [keys[0]]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    results = [run(swapped) for swapped in (False, True)]
    raise SystemExit(0 if all(results) else 1)
