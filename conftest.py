"""pytest rootdir marker — позволяет тестам импортировать `from core import ...`."""

import os

import pytest


# Disable production auto-load для test isolation. Otherwise get_runtime()
# в Flask client tests would hydrate от user's accumulated data/baddle.json,
# leaking state между production usage и pytest sweeps.
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
