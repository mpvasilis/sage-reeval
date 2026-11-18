from __future__ import annotations

from pathlib import Path

import pytest

from sage_reeval.client import Completion

ROOT = Path(__file__).resolve().parents[1]
SCICODE_REPO = ROOT / "third_party" / "SciCode"
IFBENCH_REPO = ROOT / "third_party" / "IFBench"
SCICODE_DATA = ROOT / "data" / "scicode"

needs_scicode_repo = pytest.mark.skipif(
    not (SCICODE_REPO / "src" / "scicode").exists(), reason="run scripts/fetch_data.py first"
)
needs_ifbench_repo = pytest.mark.skipif(
    not (IFBENCH_REPO / "eval").exists(), reason="run scripts/fetch_data.py first"
)
needs_scicode_data = pytest.mark.skipif(
    not (SCICODE_DATA / "test.jsonl").exists(), reason="run scripts/fetch_data.py first"
)


class ScriptedModel:
    """Answers each request with the next string from a function of the prompt."""

    def __init__(self, respond, name: str = "fake"):
        self.name = name
        self.respond = respond
        self.calls: list[dict] = []

    async def chat(self, messages, *, seed=None, max_tokens=None) -> Completion:
        self.calls.append({"messages": messages, "seed": seed, "max_tokens": max_tokens})
        return Completion(content=self.respond(messages[-1]["content"]), finish_reason="stop",
                          completion_tokens=10, latency_s=0.01)
