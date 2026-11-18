"""SciCode adapter: equivalence with the official code, and real execution.

The equivalence tests load functions straight from the pinned upstream
checkout, so any drift between our port and SciCode's harness fails here.
"""

from __future__ import annotations

import ast
import asyncio
import json
import sys
import types
from pathlib import Path

import pytest

from conftest import SCICODE_DATA, SCICODE_REPO, ScriptedModel, needs_scicode_data, needs_scicode_repo
from sage_reeval import run
from sage_reeval.benchmarks import scicode as sc

pytestmark = needs_scicode_repo


def _upstream_function(path: Path, name: str):
    """Compile one top-level function from an upstream file without importing it."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace: dict = {}
    exec("import re, ast\n" + ast.unparse(node), namespace)
    return namespace[name]


RESPONSES = [
    "Background: x\n```python\nimport numpy as np\nfrom scipy import linalg\ndef f(x):\n    return np.sum(x)\n```\ntail",
    "```\ndef g(y):\n    import os\n    return y\n```",
    "no fence at all\nimport math\ndef h(): pass",
    "```python\ndef a():\n    pass\n``` and ```python\ndef b():\n    pass\n```",
]


@pytest.mark.parametrize("response", RESPONSES)
def test_extract_python_script_matches_upstream(response):
    upstream = _upstream_function(SCICODE_REPO / "src/scicode/gen/models.py", "extract_python_script")
    assert sc.extract_python_script(response) == upstream(response)


def test_function_helpers_match_upstream():
    parse = SCICODE_REPO / "src/scicode/parse/parse.py"
    up_name = _upstream_function(parse, "extract_function_name")
    up_get = _upstream_function(parse, "get_function_from_code")
    for header in ["def foo(a, b):\n    '''doc'''", "class Bar(object):", "  def baz (x):"]:
        assert sc.extract_function_name(header) == up_name(header)
    code = "import numpy as np\n\ndef foo(x):\n    return x\n\nclass Bar:\n    pass\n"
    for name in ["foo", "Bar", "missing"]:
        assert sc.get_function_from_code(code, name) == up_get(code, name)
    assert sc.get_function_from_code("def broken(:", "x") == up_get("def broken(:", "x")


@pytest.fixture
def upstream_gencode(monkeypatch):
    """The official eval/scripts/gencode.py, with its API-client module stubbed out."""
    models = types.ModuleType("scicode.gen.models")
    models.extract_python_script = sc.extract_python_script
    models.get_model_function = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "scicode.gen.models", models)
    monkeypatch.syspath_prepend(str(SCICODE_REPO / "src"))
    monkeypatch.syspath_prepend(str(SCICODE_REPO / "eval" / "scripts"))
    monkeypatch.chdir(SCICODE_REPO)  # gencode reads its templates relative to the repo
    sys.modules.pop("gencode", None)
    import gencode

    yield gencode
    sys.modules.pop("gencode", None)


@needs_scicode_data
@pytest.mark.parametrize("with_background", [False, True])
@pytest.mark.parametrize("problem_id", ["13", "62", "77"])  # 13 and 62 contain supplied steps
def test_prompts_match_upstream(upstream_gencode, problem_id, with_background):
    bench = sc.SciCode(data_dir=SCICODE_DATA, scicode_repo=SCICODE_REPO, with_background=with_background)
    problem = next(p for p in bench.items() if p["id"] == problem_id)
    n = len(problem["sub_steps"])
    template_name = sc.TEMPLATE_WITH_BACKGROUND if with_background else sc.TEMPLATE_DEFAULT
    template = (SCICODE_REPO / "eval" / "data" / template_name).read_text(encoding="utf-8")

    previous = [
        bench._supplied_code(problem, j) if (problem_id, j) in sc.SUPPLIED_STEPS else f"def model_step_{j}():\n    return {j}"
        for j in range(n)
    ]
    official = upstream_gencode.Gencode(
        model="x", output_dir=Path("unused"), prompt_dir=Path("unused"),
        with_background=with_background, temperature=0,
    )
    official.previous_llm_code = list(previous)
    for idx in range(n):
        if (problem_id, idx) in sc.SUPPLIED_STEPS:
            continue
        ours = sc.build_prompt(problem, idx, previous, template, with_background)
        theirs = official.generate_prompt_with_steps(problem, idx + 1, template)
        assert ours == theirs, f"step {idx + 1} differs"


@needs_scicode_data
def test_supplied_step_code_matches_upstream_loading():
    up_get = _upstream_function(SCICODE_REPO / "src/scicode/parse/parse.py", "get_function_from_code")
    bench = sc.SciCode(data_dir=SCICODE_DATA, scicode_repo=SCICODE_REPO)
    items = {p["id"]: p for p in bench.items()}
    for pid, idx in sc.SUPPLIED_STEPS:
        problem = items[pid]
        text = (SCICODE_REPO / "eval" / "data" / f"{pid}.{idx + 1}.txt").read_text(encoding="utf-8")
        name = sc.extract_function_name(problem["sub_steps"][idx]["function_header"])
        assert bench._supplied_code(problem, idx) == up_get(text, name)


@needs_scicode_data
def test_split_sizes_match_official_constants():
    """The official harness hard-codes 288 test and 50 validation steps."""
    for split, expected_steps, expected_problems in [("test", 288, 65), ("validation", 50, 15)]:
        bench = sc.SciCode(split=split, data_dir=SCICODE_DATA, scicode_repo=SCICODE_REPO)
        items = bench.items()
        generated = sum(
            1 for p in items for i in range(len(p["sub_steps"])) if (p["id"], i) not in sc.SUPPLIED_STEPS
        )
        assert (generated, len(items)) == (expected_steps, expected_problems)


# --- Real execution on a synthetic problem -------------------------------------

STEP1_GOLD = "def square(x):\n    y = x * x\n    return y"
STEP2_GOLD = "def sum_squares(xs):\n    s = sum(square(v) for v in xs)\n    return s"


@pytest.fixture
def synthetic(tmp_path):
    h5py = pytest.importorskip("h5py")
    problem = {
        "problem_id": "p1",
        "required_dependencies": "import numpy as np",
        "sub_steps": [
            {
                "step_number": "p1.1",
                "step_description_prompt": "Square a number.",
                "step_background": "Multiply it by itself.",
                "function_header": "def square(x):\n    '''Return x squared.'''",
                "return_line": "    return y",
                "test_cases": ["assert np.allclose(square(3.0), target)"],
                "ground_truth_code": "import numpy as np\n" + STEP1_GOLD,
            },
            {
                "step_number": "p1.2",
                "step_description_prompt": "Sum of squares.",
                "step_background": "Use square.",
                "function_header": "def sum_squares(xs):\n    '''Sum of squares.'''",
                "return_line": "    return s",
                "test_cases": [
                    "assert np.allclose(sum_squares(np.array([1.0, 2.0])), target)",
                    "from scicode.compare.cmp import cmp_tuple_or_list\nassert np.allclose(sum_squares([3.0]), target)",
                ],
                "ground_truth_code": STEP2_GOLD,
            },
        ],
    }
    problems = tmp_path / "problems.jsonl"
    problems.write_text(json.dumps(problem) + "\n", encoding="utf-8")
    h5 = tmp_path / "targets.h5"
    with h5py.File(h5, "w") as f:
        f.create_dataset("p1.1/test1/var1", data=9.0)
        f.create_dataset("p1.2/test1/var1", data=5.0)
        f.create_dataset("p1.2/test2/var1", data=9.0)

    def make(**kw):
        return sc.SciCode(problems_file=problems, h5_path=h5, scicode_repo=SCICODE_REPO, exec_workers=2, **kw)

    return make, tmp_path


def _fence(code: str) -> str:
    return f"Background: test\n```python\n{code}\n```"


def test_gold_mode_passes(synthetic):
    make, tmp = synthetic
    bench = make(mode="gold")
    asyncio.run(run.generate(bench, ScriptedModel(lambda p: "", name="_gold"), [0], tmp / "res"))
    m = run.score(bench, "_gold", [0], tmp / "res")[0]
    assert m["metrics"] == {"subproblem": 1.0, "main_problem": 1.0}


def test_model_run_scores_and_resumes(synthetic):
    make, tmp = synthetic
    bench = make()

    def respond(prompt: str) -> str:
        if "Sum of squares." in prompt.split("NEXT STEP")[1]:
            assert "y = x * x" in prompt  # step 2 sees the model's own step-1 code
            return _fence("def sum_squares(xs):\n    return 0.0")  # wrong
        return _fence(STEP1_GOLD)

    model = ScriptedModel(respond)
    errors = asyncio.run(run.generate(bench, model, [0, 1], tmp / "res"))
    assert errors == {0: 0, 1: 0} and len(model.calls) == 4
    assert model.calls[0]["seed"] != model.calls[2]["seed"]  # seeds differ across runs

    asyncio.run(run.generate(bench, model, [0, 1], tmp / "res"))
    assert len(model.calls) == 4  # nothing regenerated

    metrics = run.score(bench, "fake", [0, 1], tmp / "res")
    assert metrics[0]["metrics"] == {"subproblem": 0.5, "main_problem": 0.0}
    scores = run.read_jsonl(tmp / "res/fake/scicode/seed0/scores.jsonl")
    assert [s["status"] for s in scores[0]["steps"]] == ["pass", "fail"]
    assert "AssertionError" in scores[0]["steps"][1]["stderr_tail"]


def test_timeouts_are_failures(synthetic):
    make, tmp = synthetic
    bench = make(exec_timeout_s=3)
    model = ScriptedModel(lambda p: _fence("def square(x):\n    while True:\n        pass"))
    asyncio.run(run.generate(bench, model, [0], tmp / "res", limit=1))
    run.score(bench, "fake", [0], tmp / "res")
    scores = run.read_jsonl(tmp / "res/fake/scicode/seed0/scores.jsonl")
    assert scores[0]["steps"][0]["status"] == "timeout"
