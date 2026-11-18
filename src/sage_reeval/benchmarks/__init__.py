"""Benchmark registry. Imports are lazy because each adapter pulls in its own
heavy dependencies (h5py and scipy for SciCode, nltk for IFBench)."""

from __future__ import annotations

from typing import Any

from .base import Benchmark


def available() -> list[str]:
    return ["scicode", "ifbench"]


def build(name: str, **cfg: Any) -> Benchmark:
    if name == "scicode":
        from .scicode import SciCode

        return SciCode(**cfg)
    if name == "ifbench":
        from .ifbench import IFBench

        return IFBench(**cfg)
    raise KeyError(f"unknown benchmark {name!r}; available: {available()}")
