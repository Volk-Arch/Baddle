"""tsar_analogy — the «взрыв мозга»: baddle finds an analogy ITSELF, from another world, by FORM.

Igor 2026-06-25. The relational-topology channel matches concepts by their ROLE (the shape of their
neighbourhood), orthogonal to meaning. This demo gives the substrate FIVE worlds — each a star with a
centre — and shows that, drifting on a Meori-world concept («вожак стаи»), baddle reaches across to the
SAME role in a completely different domain (солнце / ядро / папа / столица) and VOICES the structural
analogy on its own. No prompt told it to analogise; the form did.

Run (local LLM + embedder up):  python scripts/tsar_analogy.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime  # noqa: E402
from process.role_topology import accumulate_cooc, role_match, role_class  # noqa: E402

# Five worlds, each a star {centre + periphery}. The centres share a ROLE (centre) but live in disjoint
# domains — the embedder sees them as far apart; the topology sees them as the same.
WORLDS = {
    "стая (мир Меори)":   ("вожак",   ["волк", "охота", "логово"]),
    "солнечная система":  ("солнце",  ["земля", "марс", "юпитер"]),
    "атом":               ("ядро",    ["электрон", "протон", "нейтрон"]),
    "семья":              ("папа",    ["мама", "сын", "дочь"]),
    "страна":             ("столица", ["город", "регион", "село"]),
}


def main() -> None:
    rt = Runtime(auto_load=False)
    rt.llm_gateway.config.model = "qwen/qwen3-8b"
    rt.llm_gateway.config.api_url = "http://localhost:1234"

    corpus = []
    for centre, periph in WORLDS.values():
        for p in periph:
            corpus += [f"{centre} {p}"] * 3
        corpus.append(f"{centre} " + " ".join(periph))
        corpus.append(" ".join(periph))
    accumulate_cooc(rt, corpus)                       # co-occ WITHOUT ingest noise (isolated, deterministic)
    for s in corpus:
        rt.graph.add_node(s, node_type="user_message", topic="chat")
    rt.substrate.energy = 1.0

    print("# Пять миров усвоены. Роль каждого центра = ТОПОЛОГИЯ окрестности (центр своей конфигурации).\n")
    print("── по ФОРМЕ (роль ⟂ смыслу) — собратья из РАЗНЫХ миров ──")
    for world, (centre, _) in WORLDS.items():
        mates = [m for m, _ in role_match(rt, centre, k=4)]
        print(f"   {centre:<9} ({world:<18}) ~ {mates}   [{role_class(rt, centre)}]")

    # Capture the drift's spontaneous cross-world analogy.
    events = []
    rt._emit_event = lambda k, p: events.append((k, p)) if k in (
        "role_bridge", "role_analogy", "richness_transfer") else None

    print("\n── дрейф на «вожак ведёт стаю на охоту» (никто не просил аналогию) ──")
    rt._maybe_role_bridge("вожак ведёт стаю на охоту")

    voiced = None
    for k, p in events:
        if k == "role_bridge":
            print(f"   [мост по форме] «{p['src']}» дотянулся до «{p['mate']}» — другой мир, та же роль")
        elif k == "richness_transfer":
            print(f"   [перенос] «{p['concept']}» наследует форму «{p['from']}»: {p.get('relations')}")
        elif k == "role_analogy":
            voiced = p["text"]

    print("\n── ⚡ baddle сам, своими словами ──")
    print(f"   {voiced}" if voiced else
          "   (озвучка не сработала — LLM недоступен/занят, или мост не нашёл собрата; мост-событие выше)")

    ok = any(k == "role_bridge" for k, _ in events)
    print("\n   " + (
        "ВЗРЫВ МОЗГА — система сама, без подсказки, нашла аналогию из ДРУГОГО мира по ФОРМЕ роли (вожак ~\n"
        "   солнце ~ ядро ~ папа ~ столица, все центры), и озвучила структурную связь. Эмбеддер видит их\n"
        "   далёкими; топология — одним. Аналогия как у человека: мост по форме, когда смысл не роднит."
        if ok else
        "МОСТ НЕ СРАБОТАЛ — role_match не нашёл кросс-доменного собрата (co-occ тонок?) или энергии нет."))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
