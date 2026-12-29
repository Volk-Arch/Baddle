"""Paired partial-cue optical stimuli for Baddle-Zero recall benchmarks."""
from __future__ import annotations

import numpy as np


def optical_frames(seed: int, shape: tuple[int, int]):
    """Independent left and right currents. Only the pairing between halves changes."""
    rng = np.random.default_rng(seed)
    half = shape[1] // 2
    a, y = rng.normal(size=(2, 2, int(np.prod(shape)) // 2))
    a /= np.linalg.norm(a, axis=-1, keepdims=True) * np.sqrt(2.0)
    y /= np.linalg.norm(y, axis=-1, keepdims=True) * np.sqrt(2.0)

    def pair(right):
        return np.concatenate([part.reshape(2, shape[0], half) for part in (a, right)], -1)

    return np.stack([pair(y), pair(y[::-1])]), pair(np.zeros_like(y)), y
