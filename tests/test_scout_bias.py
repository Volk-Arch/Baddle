"""Scout seed bias — an active arc topic steers seed selection toward
topic-similar pool nodes. Pure (no LLM / no encoder), so fast."""

import random

import numpy as np

from process.scout import _pick_seed


class _N:
    def __init__(self, emb):
        self.embedding = np.asarray(emb, dtype=float)


def test_pick_seed_unbiased_returns_from_pool():
    pool = [_N([1.0, 0.0]), _N([0.0, 1.0])]
    rng = random.Random(0)
    assert _pick_seed(pool, None, rng) in pool


def test_pick_seed_biased_prefers_topic_similar():
    bias = np.asarray([1.0, 0.0])
    near = [_N([1.0, 0.02 * i]) for i in range(3)]   # ~aligned with the topic
    far = [_N([0.0, 1.0]) for _ in range(9)]         # orthogonal to the topic
    pool = far + near                                 # 12 → top quartile = 3
    rng = random.Random(1)
    chosen = [_pick_seed(pool, bias, rng) for _ in range(60)]
    assert all(c in near for c in chosen)            # only topic-similar picked


def test_pick_seed_bias_falls_back_on_bad_embedding():
    # A pool node with a mismatched embedding shape must not crash the pick.
    pool = [_N([1.0, 0.0]), _N([0.0, 1.0])]
    rng = random.Random(0)
    seed = _pick_seed(pool, np.asarray([1.0, 0.0, 0.0]), rng)  # wrong dim
    assert seed in pool
