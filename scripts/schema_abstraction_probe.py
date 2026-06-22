"""schema_abstraction_probe — EXPLORATORY (Igor 2026-06-22 reframe): is a THEME held not by
resemblance to the superposition-MIX (nearest-overlap, which the царь-прогон found blurs to ~0.5 for
everything on api), but by the ABSTRACTION = «сумма волн, разложенная как Фурье» — the dominant MODE of
the held set's Hopfield correlation W_sym = Σ z z† (eigenstructure), and/or the SUM resonance with the
whole held field (Hopfield energy z†Wz) instead of the MAX with one node?

Tests, on REAL api embeddings (the case that broke), which substrate-native readout separates an
IN-THEME input (a Meori concept, even held-out) from a JUMP (math/weather/code), where the current
`recognize` (settle+nearest) does not.

Run (LM Studio up): BADDLE_TEXT_ENCODER=api python scripts/schema_abstraction_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from adapters.text import APIEmbedder
from core.belief_core import BeliefCore

# ── the held working-memory portrait: the Meori conversation (8 distinct concepts, cosine ~0.5) ──
HELD = [
    "Когда луны сходятся, море далеко отступает — это большой отлив.",
    "На обнажённом дне остаётся светоросль — морская трава, что светится в темноте.",
    "Из жемчужной соли меори варят тихий отвар, что снимает жар.",
    "Сонная вода теплее обычной, и в такой воде светоросль гаснет.",
    "Год, в который пришла сонная вода, меори зовут глухим годом.",
    "За Дальним камнем начинается глубокая вода, куда сольники не ходят.",
    "Лодки у меори плоские, чтобы скользить по мелководью во время отлива.",
    "Сольники выходят на отмель только в ночь большого отлива.",
]

# IN-THEME test inputs: held-OUT Meori facts + the actual tsar-dialogue Meori queries.
IN_THEME = [
    ("held-out", "Старший сольник читает небо и не ошибается в дне схода двух лун."),
    ("held-out", "Дым горелой светоросли пахнет йодом и отгоняет южный ветер Морок."),
    ("held-out", "Детей, родившихся в Светлую ночь, зовут светлыми и считают удачливыми."),
    ("query",    "почему там бывает большой отлив?"),
    ("query",    "а сонная вода у них — к чему она ведёт?"),
    ("query",    "что лежит за Дальним камнем, в глубокой воде?"),
    ("keywords", "жемчужная соль, тихий отвар и светоросль"),
]

# OFF-THEME test inputs: real topic-jumps (the дважды-два flow-jump + other domains).
OFF_THEME = [
    ("math",    "кстати, сколько будет дважды два?"),
    ("weather", "какая сегодня погода в москве?"),
    ("code",    "напиши функцию на питоне для сортировки списка."),
    ("music",   "мне нравится слушать джаз по вечерам."),
    ("travel",  "сколько примерно стоит билет на самолёт до Берлина?"),
]

TWO_PI = 2 * np.pi


def main():
    emb = APIEmbedder(model="text-embedding-nomic-embed-text-v2-moe")
    bc = BeliefCore()
    for i, s in enumerate(HELD):
        bc.plant_node(f"h{i}", bc._project(emb.encode(s)))

    # the abstraction = dominant eigenmode(s) of W_sym = Σ z z† (Фурье/PCA-разложение held-набора)
    evals, evecs = np.linalg.eigh(bc.W_sym)         # ascending; Hermitian
    v_top = evecs[:, -3:]                            # top-3 modes = the theme's «common waves»
    print(f"# held: {len(HELD)} Meori concepts · n_units={bc.n} · "
          f"top eigenvalues {np.round(evals[-4:][::-1], 3)}\n")

    from process.open_question import _portrait_disruption

    def scores(text):
        e = emb.encode(text)
        th = bc._project(e)
        z = np.exp(1j * th)
        rec = bc.recognize(th)[1]                          # CURRENT mechanism (settle + nearest = MAX)
        energy = float(np.real(np.vdot(z, bc.W_sym @ z)) / bc.n)        # TRUE Hopfield energy z†Wz
        eig3 = float(np.sqrt((np.abs(v_top.conj().T @ z) ** 2).sum()) / np.sqrt(bc.n))  # top-3 Фурье-моды
        fr = bc.field_resonance(th)                        # SHIPPED: whole-field resonance (sum of waves)
        tf = bc.theme_fit(th)                              # SHIPPED: substrate-relative fit
        disrupt = _portrait_disruption(bc, e)              # SHIPPED: what _load_belief_window rides
        return dict(recognize=rec, field_res=fr, energy=energy, eig3=eig3,
                    theme_fit=tf, disrupt=disrupt)

    METRICS = ["recognize", "field_res", "energy", "eig3", "theme_fit", "disrupt"]
    rows_in = [(tag, t, scores(t)) for tag, t in IN_THEME]
    rows_off = [(tag, t, scores(t)) for tag, t in OFF_THEME]

    def show(title, rows):
        print(f"## {title}")
        print(f"   {'tag':<10}" + "".join(f"{m:>10}" for m in METRICS) + "  text")
        for tag, t, sc in rows:
            line = f"   {tag:<10}" + "".join(f"{sc[m]:>10.3f}" for m in METRICS)
            print(line + f"  {t[:38]}")
        print()

    show("IN-THEME (should score HIGH)", rows_in)
    show("OFF-THEME / jumps (should score LOW)", rows_off)

    # ── separation summary: for each metric, mean_in vs mean_off, and CLEAN separability ──
    print("## separation (mean_in − mean_off · clean = min_in > max_off?)")
    print(f"   {'metric':<12}{'mean_in':>9}{'mean_off':>9}{'margin':>8}{'min_in':>8}{'max_off':>8}  clean?")
    best = None
    for m in METRICS:
        vin = np.array([sc[m] for _, _, sc in rows_in])
        voff = np.array([sc[m] for _, _, sc in rows_off])
        margin = vin.mean() - voff.mean()
        clean = vin.min() > voff.max()
        # normalise margin by spread for a d-prime-like comparability across metrics
        spread = np.sqrt(0.5 * (vin.var() + voff.var())) + 1e-9
        dprime = margin / spread
        flag = "✓CLEAN" if clean else ""
        print(f"   {m:<12}{vin.mean():>9.3f}{voff.mean():>9.3f}{margin:>8.3f}"
              f"{vin.min():>8.3f}{voff.max():>8.3f}  {flag} (d'={dprime:+.2f})")
        if m != "disrupt" and (best is None or dprime > best[1]):
            best = (m, dprime, clean)
    print(f"\n→ best separator: {best[0]} (d'={best[1]:+.2f}, clean={best[2]})")
    print("   (current `recognize` = baseline; a SUM/energy/eigenmode beating it = Igor's reframe holds)")

    # ── the actual fix: substrate-relative disruption — does the 0.5 RELATIVE bar (half the theme's
    #    own coherence) split in-theme from jump, WITHOUT a magic absolute overlap bar? ──
    din = np.array([sc["disrupt"] for _, _, sc in rows_in])
    doff = np.array([sc["disrupt"] for _, _, sc in rows_off])
    print(f"\n## fix verdict — disruption (substrate-relative, bar 0.5 = half theme coherence)")
    print(f"   in-theme  disrupt: max {din.max():.2f}  (all should be < 0.5 = held)")
    print(f"   off-theme disrupt: min {doff.min():.2f}  (all should be > 0.5 = jump)")
    clean_split = din.max() < 0.5 <= doff.min()
    print(f"   → {'✓ CLEAN SPLIT at relative 0.5' if clean_split else '✗ overlap — retune'}"
          f"  (gap {doff.min() - din.max():+.2f})")


if __name__ == "__main__":
    main()
