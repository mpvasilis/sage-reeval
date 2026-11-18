"""IFBench adapter: our scorer must reproduce upstream's own reference results."""

from __future__ import annotations

import asyncio
import json

import pytest

from conftest import IFBENCH_REPO, ScriptedModel, needs_ifbench_repo

pytest.importorskip("ifbench")

from sage_reeval import run  # noqa: E402
from sage_reeval.benchmarks.ifbench import IFBench, check_loose, check_strict  # noqa: E402


def _jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_items():
    items = IFBench().items()
    assert len(items) == 300
    assert len({i["id"] for i in items}) == 300


@pytest.fixture
def upstream_eval(monkeypatch):
    monkeypatch.syspath_prepend(str(IFBENCH_REPO))
    import evaluation_lib

    return evaluation_lib


@needs_ifbench_repo
@pytest.mark.parametrize("mode", ["strict", "loose"])
def test_matches_upstream_evaluation_code(upstream_eval, mode):
    """Run upstream's evaluation_lib and ours on the 300 sample responses that
    ship with IFBench (data/sample_output.jsonl); every verdict must agree.

    Upstream's checked-in eval/eval_results_*.jsonl is not used: it was made
    with an older test set (294 prompts, the count the Sage-A1.5 report uses)
    and older verifiers, and disagrees with upstream's own current code."""
    items = {i["prompt"]: i for i in IFBench().items()}
    inputs = upstream_eval.read_prompt_list(str(IFBENCH_REPO / "ifbench" / "data" / "IFBench_test.jsonl"))
    responses = upstream_eval.read_prompt_to_response_dict(str(IFBENCH_REPO / "data" / "sample_output.jsonl"))
    if mode == "strict":
        theirs_fn, ours_fn = upstream_eval.test_instruction_following_strict, check_strict
    else:
        theirs_fn, ours_fn = upstream_eval.test_instruction_following_loose, check_loose
    assert len(inputs) == 300
    mismatches = []
    for inp in inputs:
        # Upstream's strict check strips None kwargs in place and its loose
        # check relies on that (run_eval.py always runs strict first).
        upstream_eval.test_instruction_following_strict(inp, responses)
        theirs = theirs_fn(inp, responses).follow_instruction_list
        ours = ours_fn(items[inp.prompt], responses.get(inp.prompt) or "")
        if ours != theirs:
            mismatches.append((inp.key, ours, theirs))
    assert not mismatches, mismatches[:5]


def test_runner_end_to_end(tmp_path):
    bench = IFBench()
    sample = {r["prompt"]: r["response"] for r in _jsonl(IFBENCH_REPO / "data" / "sample_output.jsonl")} \
        if IFBENCH_REPO.exists() else {}
    model = ScriptedModel(lambda prompt: sample.get(prompt, "plain answer"))
    asyncio.run(run.generate(bench, model, [0], tmp_path, limit=20))
    m = run.score(bench, "fake", [0], tmp_path)[0]
    assert m["n_items_scored"] == 20
    assert set(m["metrics"]) == {"prompt_strict", "prompt_loose", "instruction_strict", "instruction_loose"}
    assert m["metrics"]["prompt_loose"] >= m["metrics"]["prompt_strict"]


def test_rerun_only_selected_items(tmp_path):
    bench = IFBench()
    ids = [i["id"] for i in bench.items()]
    model = ScriptedModel(lambda prompt: "plain answer")
    only = {0: {ids[3], ids[7]}, 2: {ids[5]}}
    asyncio.run(run.generate(bench, model, [0, 1, 2], tmp_path, only=only))
    got = {s: {r["id"] for r in _jsonl(run.seed_dir(tmp_path, "fake", "ifbench", s) / "generations.jsonl")}
           for s in [0, 1, 2]}
    assert got == {0: {ids[3], ids[7]}, 1: set(), 2: {ids[5]}}
    assert run.score(bench, "fake", [0], tmp_path)[0]["n_items_scored"] == 2
