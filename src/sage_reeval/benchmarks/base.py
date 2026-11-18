"""Benchmark interface.

A benchmark has three jobs, kept apart so scoring can be rerun without
regenerating (generation is the expensive, GPU-bound part):

* ``items()``: the test items, each a dict with a string ``id``;
* ``generate(item, model, seed)``: query the model, return a JSON-serialisable
  record that holds every completion under ``completions``;
* ``score_all(items, records)``: one score dict per record with ``parts``,
  mapping metric name -> [numerator, denominator] (see ``stats.py``).
"""

from __future__ import annotations

import zlib
from abc import ABC, abstractmethod
from typing import Any

from ..client import ChatModel


def request_seed(seed: int, *keys: object) -> int:
    """Stable per-request sampling seed derived from the run seed and item."""
    payload = ":".join(str(k) for k in (seed, *keys)).encode()
    return zlib.crc32(payload) & 0x7FFFFFFF


class Benchmark(ABC):
    name: str = ""
    primary_metric: str = ""

    @abstractmethod
    def items(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    async def generate(self, item: dict[str, Any], model: ChatModel, seed: int) -> dict[str, Any]: ...

    @abstractmethod
    def score(self, item: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]: ...

    def score_all(
        self, items: dict[str, dict[str, Any]], records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return [{"id": r["id"], **self.score(items[r["id"]], r)} for r in records]

    def describe(self) -> dict[str, Any]:
        """Settings that define this benchmark run, stored with the results."""
        return {"name": self.name, "primary_metric": self.primary_metric}
