"""role_extract_probe — can a ROLE-WORD be EXTRACTED from live co-occurrence? (§A design, before building)

Igor 2026-06-23. role_emergence_probe showed: a learned hub IS needed for DEEP analogy (unlike phrasings),
and the live path doesn't grow one (nodes are sentences, no word-nodes). role_birth_probe proved the hub
MECHANISM but planted the role-word BY HAND. The riskiest design question for «рождение роли» is whether the
role-word can be FOUND automatically from the corpus — else there's nothing to plant as a hub.

Hypothesis: a ROLE-word is one whose co-occurring PARTNERS (the fillers) are maximally DIVERSE — «центр»
co-occurs with ядро / солнце / глава / сердце (distant domains), while a DOMAIN word «атом» co-occurs with
ядро / электрон (one domain, near each other). The role GLUES the distant; a domain word sits among its near
kin. So rank words by partner-diversity = 1 − mean pairwise cosine of the embeddings of its partners.

Verdict: if «центр» / «периферия» rise to the TOP of the diversity ranking (above domain words + above the
floor of background words), the role-word is extractable from co-occurrence alone → a hub can be planted from
live ingest. If they sit among the rest, extraction needs a different signal (don't build the naive version).

Run (real embedder):  python scripts/role_extract_probe.py
"""
from __future__ import annotations

import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402

# role «центр / периферия» across domains + unrelated background facts (a realistic mixed corpus)
CORPUS = [
    "ядро находится в центре атома", "солнце находится в центре системы",
    "глава стоит в центре семьи", "сердце в центре организма",
    "электрон на периферии атома", "планеты на периферии системы", "дети на периферии семьи",
    "вчера весь день шёл холодный дождь", "этот кофе слишком горький на вкус",
    "поезд опоздал на двадцать минут", "я починил старый деревянный стул",
    "программист закрыл сложный баг", "кошка спит на тёплом подоконнике",
]
# minimal RU stop-list — function words carry no role; they'd be false hubs (co-occur with everything)
STOP = {
    "в", "на", "и", "по", "с", "к", "у", "о", "не", "что", "как", "это", "за", "из", "для", "от", "до",
    "находится", "стоит", "был", "была", "были", "весь", "день", "слишком", "этот", "я", "на", "со",
}


def _tokens(s):
    return [w for w in re.findall(r"[а-яёa-z]+", s.lower()) if w not in STOP and len(w) >= 3]


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    print(f"encoder: {type(enc).__name__}\n", flush=True)

    # co-occurrence: word → set of partner words sharing a sentence
    partners: dict[str, set] = {}
    counts: dict[str, int] = {}
    for s in CORPUS:
        toks = set(_tokens(s))
        for w in toks:
            counts[w] = counts.get(w, 0) + 1
            partners.setdefault(w, set()).update(toks - {w})

    # embed every word once
    vocab = sorted(partners)
    emb = {}
    for w in vocab:
        e = np.asarray(enc.encode(w), dtype=float)
        emb[w] = e / (np.linalg.norm(e) or 1.0)

    def diversity(w):
        ps = [p for p in partners[w] if p in emb]
        if len(ps) < 2:
            return None
        cos = [emb[ps[i]] @ emb[ps[j]] for i in range(len(ps)) for j in range(i + 1, len(ps))]
        return 1.0 - float(np.mean(cos))      # mean pairwise distance of partners (the FAILED metric)

    def n_clusters(w, thr=0.45):
        """How many SEPARATED domains the partners span — a role BRIDGES domains, so its partners fall
        into several distant clusters; a domain word's partners are one near-clump. Greedy single-link."""
        ps = [p for p in partners[w] if p in emb]
        if not ps:
            return 0
        clusters: list[list[str]] = []
        for p in ps:
            placed = False
            for cl in clusters:
                if any(emb[p] @ emb[q] >= thr for q in cl):   # near an existing cluster → join
                    cl.append(p); placed = True; break
            if not placed:
                clusters.append([p])
        return len(clusters)

    rows = []
    for w in vocab:
        if counts[w] >= 2:                      # a hub must recur (a one-shot word isn't a role)
            rows.append((len(partners[w]), n_clusters(w), diversity(w), counts[w], w))
    rows.sort(reverse=True)                      # rank by DEGREE (high-degree = hub)

    role_words = {"центре", "периферии", "центр", "периферия"}
    print(f"{'word':<13}{'degree':>7}{'partner-domains':>16}{'diversity':>11}{'count':>7}")
    print("-" * 56)
    for deg, ncl, d, c, w in rows:
        mark = "  ← ROLE" if w in role_words else ""
        ds = f"{d:.3f}" if d is not None else "  -  "
        print(f"{w:<13}{deg:>7}{ncl:>16}{ds:>11}{c:>7}{mark}")

    # which signal cleanly separates role-words from the rest? Test degree and partner-domains.
    ranked_deg = [w for _, _, _, _, w in sorted(rows, key=lambda r: -r[0])]
    ranked_dom = [w for _, _, _, _, w in sorted(rows, key=lambda r: -r[1])]
    deg_top = [w for w in ranked_deg[:2] if w in role_words]
    dom_top = [w for w in ranked_dom[:2] if w in role_words]
    print("\n── verdict ──")
    print(f"   by DEGREE  top-2: {ranked_deg[:2]}  → role-words there: {deg_top}")
    print(f"   by DOMAINS top-2: {ranked_dom[:2]}  → role-words there: {dom_top}")
    print("   " + (
        "EXTRACTABLE — role-words top a co-occurrence signal (degree / partner-domains) → a hub can be\n"
        "   planted from live ingest (role-word node + Hebb edges to its fillers). Design the home next."
        if (len(deg_top) >= 1 or len(dom_top) >= 1) else
        "NOT extractable by these signals — role-words don't separate. Need another cue before building."))


if __name__ == "__main__":
    main()
