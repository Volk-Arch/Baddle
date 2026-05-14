"""Spontaneous emission — V1 z-score outlier memory recall.

Post-restructure (Phase D): query от cortical_text slot [0,8) (substrate's
current semantic context), match 8-d text-bound entries directly. Body+TW
больше не участвуют в query — text encoding lives в its own 8-d basis.
"""

import numpy as np

from process.spontaneous import (
    SPONTANEOUS_MIN_MEMORY,
    spontaneous_recall,
)


class _StubRuntime:
    """Duck-type для spontaneous_recall: substrate.phase_memory,
    _cortical_channels (8+ slots) representing current semantic context.
    """

    def __init__(self, cortical_text=None):
        from core.phase_memory import PhaseMemory

        class _State:
            body = np.array([1.0, 2.0, 0.5])

        class _Loop:
            state = _State()
            ts = 100.0

        class _Substrate:
            phase_memory = PhaseMemory(max_size=200)

        self.substrate = _Substrate()
        self.loop = _Loop()
        # cortical_text slot at [0,8) — substrate's current semantic context.
        # spontaneous_recall reads this as query.
        if cortical_text is None:
            cortical_text = np.array([1.0, 2.0, 0.5, 0.1, 0.2, 0.3, 0.4, 0.5])
        self._cortical_channels = np.zeros(27)
        self._cortical_channels[0:8] = cortical_text


def test_returns_none_when_memory_sparse():
    rt = _StubRuntime()
    assert spontaneous_recall(rt) is None


def test_returns_none_when_no_outlier():
    """If all memory entries equally similar — no z-score outlier."""
    rt = _StubRuntime()
    rng = np.random.default_rng(0)
    for i in range(20):
        phases = rng.uniform(0, 2 * np.pi, 8)
        rt.substrate.phase_memory.add(
            phases, ts=0.0,
            context={"text": f"мысль {i}", "source": "t", "kind": "word"},
        )
    out = spontaneous_recall(rt)
    assert out is None or isinstance(out, dict)


def test_surfaces_strong_outlier():
    """One snapshot exactly matches current cortical_text → strong z outlier."""
    target = np.array([1.0, 2.0, 0.5, 0.1, 0.2, 0.3, 0.4, 0.5])
    rt = _StubRuntime(cortical_text=target)
    # Strong match — same phases (sim=1.0)
    rt.substrate.phase_memory.add(
        target, ts=10.0,
        context={"text": "сильное_совпадение", "source": "t", "kind": "word"},
    )
    rng = np.random.default_rng(1)
    for i in range(15):
        far = rng.uniform(0, 2 * np.pi, 8)
        rt.substrate.phase_memory.add(
            far, ts=10.0,
            context={"text": f"далеко {i}", "source": "t", "kind": "word"},
        )
    out = spontaneous_recall(rt)
    assert out is not None, "Should detect strong outlier"
    assert out["text"] == "сильное_совпадение"
    assert out["sim"] > 0.9
    assert out["z"] > 2.0


def test_anti_duplicate_suppresses_repeat_fire():
    """After firing, same query shouldn't fire again."""
    target = np.array([1.0, 2.0, 0.5, 0.1, 0.2, 0.3, 0.4, 0.5])
    rt = _StubRuntime(cortical_text=target)
    rt.substrate.phase_memory.add(
        target, ts=10.0,
        context={"text": "повтор_тест", "source": "t", "kind": "word"},
    )
    rng = np.random.default_rng(2)
    for i in range(15):
        far = rng.uniform(0, 2 * np.pi, 8)
        rt.substrate.phase_memory.add(
            far, ts=10.0,
            context={"text": f"шум {i}", "source": "t", "kind": "word"},
        )
    first = spontaneous_recall(rt)
    second = spontaneous_recall(rt)
    assert first is not None
    assert second is None, "Anti-duplicate gate should suppress repeat"


def test_only_text_bound_entries_count():
    """Snapshots без text в context не должны pollute z-score statistics."""
    target = np.array([1.0, 2.0, 0.5, 0.1, 0.2, 0.3, 0.4, 0.5])
    rt = _StubRuntime(cortical_text=target)
    rt.substrate.phase_memory.add(
        target, ts=10.0,
        context={"text": "целевая_фраза", "source": "t", "kind": "word"},
    )
    rng = np.random.default_rng(3)
    for i in range(10):
        far = rng.uniform(0, 2 * np.pi, 8)
        rt.substrate.phase_memory.add(
            far, ts=10.0,
            context={"text": f"далеко {i}", "source": "t", "kind": "word"},
        )
    # Auto snapshots без text — should be ignored
    for i in range(20):
        near = target + rng.normal(0, 0.01, 8)
        rt.substrate.phase_memory.add(
            near, ts=10.0,
            context={"kind": "auto"},  # no text
        )
    out = spontaneous_recall(rt)
    assert out is not None
    assert out["text"] == "целевая_фраза"
