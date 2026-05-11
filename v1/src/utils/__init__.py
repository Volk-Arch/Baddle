"""Utility primitives — small pure helpers shared across subsystems.

Single source для общих операций (clamp, normalize, и т.п.) которые
ранее дублировались inline по всему коду.
"""
from .clamp import clamp01

__all__ = ["clamp01"]
