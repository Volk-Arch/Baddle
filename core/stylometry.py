"""Stylometry — a person-discriminative «handwriting» signature of text + typing.

char.embed is person-BLIND for the same reason it's topic-blind (Russian char
statistics barely depend on the author). Identity («is this my person?») needs
content-light STYLE features: how long they write, punctuation/casing habits,
word shape, language mix — plus typing CADENCE (rhythm), the strongest signal.

`style_vector(text)` — fixed-length, each feature ~[0,1] so euclidean distance is
balanced. `cadence_vector(stats)` — normalized inter-keystroke rhythm from the
client. `identity_vector(text, cadence)` = the two concatenated = the «hand».
Distance from the habitual user's running signature = form-surprise («unfamiliar»).
"""

from __future__ import annotations

import numpy as np

_PUNCT = set(".,!?;:—-()\"'«»…/")
STYLE_DIM = 10
CADENCE_DIM = 3
IDENTITY_DIM = STYLE_DIM + CADENCE_DIM
# Typing cadence is the STABLE person-signal (a hand's rhythm barely shifts message
# to message), whereas style is message-noisy (the same person writes terse then
# formal). So weight cadence above style in the «hand» distance — else equal-weighting
# dilutes the discriminator (measured: different hands separate ~0.17 unweighted vs
# ~0.38 at ×2, while a same-hand style swing stays ~0.17). Multi-profile recognition
# leans on this; with NO cadence the «hand» degrades gracefully to style-only.
CADENCE_WEIGHT = 2.0


def style_vector(text: str) -> np.ndarray:
    """Content-light stylometric signature (STYLE_DIM features, ~[0,1] each)."""
    t = text or ""
    n = len(t)
    if n == 0:
        return np.zeros(STYLE_DIM, dtype=float)
    words = t.split()
    nw = len(words) or 1
    punct = sum(1 for c in t if c in _PUNCT)
    upper = sum(1 for c in t if c.isupper())
    digit = sum(1 for c in t if c.isdigit())
    space = sum(1 for c in t if c.isspace())
    cyr = sum(1 for c in t if "а" <= c.lower() <= "я" or c.lower() == "ё")
    lat = sum(1 for c in t if "a" <= c.lower() <= "z")
    alpha = (cyr + lat) or 1
    avg_word = sum(len(w) for w in words) / nw
    short = sum(1 for w in words if len(w) <= 3) / nw
    expressive = (t.count("?") + t.count("!")) / n
    return np.array([
        min(1.0, n / 280.0),        # message length (≈tweet-normalized)
        min(1.0, avg_word / 12.0),  # average word length
        punct / n,                  # punctuation density
        upper / n,                  # uppercase density
        digit / n,                  # digit density
        space / n,                  # whitespace density
        short,                      # short-word (function-word) ratio
        cyr / alpha,                # cyrillic share (language mix)
        min(1.0, expressive * 5.0), # ? / ! expressiveness
        min(1.0, nw / 40.0),        # word count
    ], dtype=float)


def cadence_vector(stats: dict | None) -> np.ndarray:
    """Typing-rhythm signature from client inter-keystroke stats (ms).

    `stats` = {mean, std, n}. Returns (mean, std, CV) normalized ~[0,1] — CV
    (std/mean) = rhythm regularity, the most person-specific. Empty → zeros.
    """
    if not stats:
        return np.zeros(CADENCE_DIM, dtype=float)
    mean = float(stats.get("mean", 0.0))
    std = float(stats.get("std", 0.0))
    cv = (std / mean) if mean > 1e-6 else 0.0
    return np.clip(
        np.array([mean / 500.0, std / 500.0, cv], dtype=float), 0.0, 1.0,
    )


def identity_vector(text: str, cadence: dict | None = None) -> np.ndarray:
    """The «hand» = style ⊕ (cadence × CADENCE_WEIGHT). Length IDENTITY_DIM.

    Cadence is scaled up so the stable person-rhythm dominates the noisy per-message
    style in `form_distance` (see CADENCE_WEIGHT). Absent cadence → zeros → style-only.
    """
    return np.concatenate([style_vector(text), CADENCE_WEIGHT * cadence_vector(cadence)])


def form_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized euclidean distance between two identity vectors → [0,1].

    Euclidean (not cosine): style features are all-positive + magnitude-bearing,
    so cosine would read ~1 for everyone (the char-blind trap). Per-feature
    distance discriminates a long-vs-short, punctuated-vs-not, fast-vs-slow hand.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    return float(min(1.0, np.linalg.norm(a - b) / np.sqrt(a.size)))
