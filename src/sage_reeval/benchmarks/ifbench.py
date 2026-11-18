"""IFBench (Pyatkin et al., 2025): out-of-distribution verifiable instruction
following. Used here as a retention check: fine-tuning for scientific code
must not cost general instruction following.

Scoring reuses the verifier registry from the ``ifbench`` package, and the
strict and loose checks below are ported from upstream ``evaluation_lib.py``
(Apache-2.0, allenai/IFBench commit 4889186). tests/test_ifbench.py checks that
they reproduce upstream's own reference results file.

Only the final answer is checked: reasoning is split off by the client, as
the IFBench authors do for thinking models.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from ..client import ChatModel
from .base import Benchmark, request_seed


def _clean_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if v is not None}


def _build(instruction_id: str, kwargs: dict[str, Any], prompt: str):
    from ifbench import instructions_registry

    instruction = instructions_registry.INSTRUCTION_DICT[instruction_id](instruction_id)
    instruction.build_description(**_clean_kwargs(kwargs))
    args = instruction.get_instruction_args()
    if args and "prompt" in args:
        instruction.build_description(prompt=prompt)
    return instruction


def check_strict(item: dict[str, Any], response: str) -> list[bool]:
    out = []
    for iid, kw in zip(item["instruction_id_list"], item["kwargs"]):
        instruction = _build(iid, copy.deepcopy(kw), item["prompt"])
        out.append(bool(response and response.strip() and instruction.check_following(response)))
    return out


def _loose_variants(response: str) -> list[str]:
    r = response.split("\n")
    remove_first = "\n".join(r[1:]).strip()
    remove_last = "\n".join(r[:-1]).strip()
    remove_both = "\n".join(r[1:-1]).strip()
    return [
        response,
        response.replace("*", ""),
        remove_first,
        remove_last,
        remove_both,
        remove_first.replace("*", ""),
        remove_last.replace("*", ""),
        remove_both.replace("*", ""),
    ]


def check_loose(item: dict[str, Any], response: str) -> list[bool]:
    variants = _loose_variants(response)
    out = []
    for iid, kw in zip(item["instruction_id_list"], item["kwargs"]):
        instruction = _build(iid, copy.deepcopy(kw), item["prompt"])
        out.append(any(v.strip() and instruction.check_following(v) for v in variants))
    return out


class IFBench(Benchmark):
    name = "ifbench"
    primary_metric = "prompt_strict"

    def __init__(self, max_tokens: int | None = None, data_path: str | Path | None = None):
        self.max_tokens = max_tokens
        self.data_path = Path(data_path) if data_path else None
        self._items: list[dict[str, Any]] | None = None

    def _path(self) -> Path:
        if self.data_path:
            return self.data_path
        import ifbench

        return ifbench.data_path()

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "max_tokens": self.max_tokens, "data_path": str(self._path())}

    def items(self) -> list[dict[str, Any]]:
        if self._items is None:
            rows = [json.loads(l) for l in self._path().read_text(encoding="utf-8").splitlines() if l.strip()]
            self._items = [{**r, "id": str(r["key"])} for r in rows]
        return self._items

    async def generate(self, item: dict[str, Any], model: ChatModel, seed: int) -> dict[str, Any]:
        comp = await model.chat(
            [{"role": "user", "content": item["prompt"]}],
            seed=request_seed(seed, item["id"]),
            max_tokens=self.max_tokens,
        )
        rec = {"response": comp.content, "completions": [comp.to_dict()]}
        if comp.error:
            rec["error"] = comp.error
        return rec

    def score(self, item: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
        response = record.get("response") or ""
        strict = check_strict(item, response)
        loose = check_loose(item, response)
        return {
            "parts": {
                "prompt_strict": [int(all(strict)), 1],
                "prompt_loose": [int(all(loose)), 1],
                "instruction_strict": [sum(strict), len(strict)],
                "instruction_loose": [sum(loose), len(loose)],
            },
            "strict": strict,
            "loose": loose,
            "instruction_id_list": item["instruction_id_list"],
        }
