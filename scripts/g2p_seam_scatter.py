"""G2P seam — measure the two geometries on the SAME probes.

Phoneme edit (IPA) vs embedder cosine (production APIEmbedder = Nomic). Per probe
pair: normalised phoneme distance ∈ [0,1] and semantic distance = 1 − cosine ∈ [0,2].
Renders a scatter so the seam is visible — each probe group should land in its own
corner:
  HOMOPHONE  → low phoneme, mid/high semantic   (sound same, mean different)
  PHONETIC   → low phoneme, mid/high semantic
  SEMANTIC   → high phoneme, low semantic
  UNRELATED  → high phoneme, high semantic

Runs against the user's running LM Studio (BADDLE_LLM_URL, BADDLE_EMBED_MODEL).
"""
import sys, io, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

os.environ.setdefault(
    "PHONEMIZER_ESPEAK_LIBRARY", r"C:\Program Files\eSpeak NG\libespeak-ng.dll"
)
os.environ.setdefault(
    "PHONEMIZER_ESPEAK_PATH", r"C:\Program Files\eSpeak NG\espeak-ng.exe"
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from phonemizer import phonemize

from adapters.text import APIEmbedder


PROBES = {
    "PHONETIC":  [("дом","дым"),("кот","кит"),("мир","мор"),("дочь","ночь"),("сон","сын")],
    "SEMANTIC":  [("дом","здание"),("кот","кошка"),("мир","планета"),("человек","люди"),("идти","шагать")],
    "HOMOPHONE": [("кот","код"),("луг","лук"),("плод","плот"),("гриб","грипп")],
    "UNRELATED": [("дом","электрон"),("кот","философия"),("мир","велосипед")],
}

GROUP_COLOR = {
    "PHONETIC": "#1f77b4",
    "SEMANTIC": "#2ca02c",
    "HOMOPHONE": "#d62728",
    "UNRELATED": "#7f7f7f",
}


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[j-1]+1, prev[j]+1, prev[j-1] + (ca != cb)))
        prev = curr
    return prev[-1]


def cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def phon(w: str) -> str:
    return phonemize([w], language="ru", backend="espeak",
                     with_stress=True, preserve_punctuation=True)[0].strip()


def main():
    api_url = os.environ.get("BADDLE_LLM_URL", "http://localhost:1234")
    model = os.environ.get("BADDLE_EMBED_MODEL", "text-embedding-nomic-embed-text-v2-moe")
    api_key = os.environ.get("BADDLE_LLM_API_KEY", "")
    print(f"Embedder: {model} @ {api_url}")

    emb = APIEmbedder(api_url=api_url, model=model, api_key=api_key, timeout=60.0)

    all_words = sorted({w for pairs in PROBES.values() for pair in pairs for w in pair})
    print(f"Encoding {len(all_words)} probe words …")
    vecs = emb.encode_batch(all_words)
    if vecs.shape[0] != len(all_words) or float(np.linalg.norm(vecs)) < 1e-6:
        print("Embedder returned no usable vectors — is LM Studio up with the embed model loaded?")
        sys.exit(1)
    by_word: dict[str, np.ndarray] = dict(zip(all_words, vecs))
    ipa = {w: phon(w) for w in all_words}

    rows: list[tuple[str, str, str, float, float, str, str]] = []
    print()
    for group, pairs in PROBES.items():
        print(f"── {group}")
        for w1, w2 in pairs:
            p1, p2 = ipa[w1], ipa[w2]
            d_ipa = levenshtein(p1, p2) / max(len(p1), len(p2), 1)
            d_sem = 1.0 - cos(by_word[w1], by_word[w2])
            rows.append((group, w1, w2, d_ipa, d_sem, p1, p2))
            print(f"  {w1:10s} ~ {w2:10s}  ipa={d_ipa:.3f}  sem={d_sem:.3f}  "
                  f"[{p1} | {p2}]")
        print()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"matplotlib unavailable ({exc}) — table only.")
        return

    fig, ax = plt.subplots(figsize=(9, 7))
    for group, color in GROUP_COLOR.items():
        xs = [r[3] for r in rows if r[0] == group]
        ys = [r[4] for r in rows if r[0] == group]
        ax.scatter(xs, ys, c=color, s=120, label=group, edgecolors="black",
                   linewidths=0.5, alpha=0.85)
        for r in rows:
            if r[0] == group:
                ax.annotate(f"{r[1]}·{r[2]}", (r[3], r[4]), fontsize=8,
                            xytext=(4, 4), textcoords="offset points", color="#333")
    ax.set_xlabel("phoneme distance  (IPA Levenshtein, normalised) — 0 = same sound")
    ax.set_ylabel("semantic distance  (1 − cosine on embedder) — 0 = same meaning")
    ax.set_title(f"Two geometries on the same probes\nembedder: {model}")
    ax.axhline(0.5, color="#ccc", lw=0.6, ls="--")
    ax.axvline(0.5, color="#ccc", lw=0.6, ls="--")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    out = os.path.join(os.path.dirname(__file__), "g2p_seam_scatter.png")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print(f"\nScatter saved: {out}")


if __name__ == "__main__":
    main()
