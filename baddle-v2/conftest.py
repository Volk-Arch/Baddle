"""pytest rootdir marker — позволяет тестам импортировать `from core import ...`."""

import pytest


@pytest.fixture(autouse=True)
def _reset_posterior_cache():
    """Each test starts с fresh prior cache (test isolation)."""
    yield
    try:
        from core.posteriors import reset_prior_cache
        reset_prior_cache()
    except ImportError:
        pass
