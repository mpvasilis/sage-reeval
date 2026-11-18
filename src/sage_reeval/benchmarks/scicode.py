"""SciCode (Tian et al., 2024): research-level scientific coding, graded by
executing hidden numerical tests.

The prompting and grading follow the official harness at
scicode-bench/SciCode commit e3158ea (``eval/inspect_ai/scicode.py`` and the
older ``eval/scripts``), so scores stay comparable with published numbers:

* each problem is solved one sub-step at a time; the prompt for step k shows
  the model its *own* code for steps 1..k-1, never the reference code;
* three sub-steps (13.6, 62.1, 76.3) are not generated: SciCode ships their
  reference code in ``eval/data`` and it is inserted as if the model wrote it;
* a step's script is the dependency imports, every earlier step's code, the
  new code, then the test cases with targets read from ``test_data.h5``;
  it passes if it exits with status 0 within the time limit.

Reported metrics (all ratios, see ``stats.py``):

``subproblem``
    passed steps / generated steps. The test split has 291 sub-steps; the
    three supplied ones are all in it and are left out, which gives the
    official "correct steps: x/288" line. This is the number the Sage-A1.5
    report (44.3, "288 subproblems") and the SciCode leaderboard quote.
``main_problem``
    problems whose every generated step passes / 65 problems, as in the
    official ``eval/scripts/test_generated_code.py``.

The scripts import ``scicode.parse.parse`` and ``scicode.compare.cmp`` from
the official repository, put on ``PYTHONPATH`` rather than pip-installed, so
the grading code is byte-identical to upstream without dragging in its
API-client dependencies.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..client import ChatModel, Completion
from .base import Benchmark, request_seed

# (problem_id, 0-based step index) whose reference code SciCode supplies.
SUPPLIED_STEPS = {("13", 5), ("62", 0), ("76", 2)}

# Validation steps whose own reference code fails its own tests. Observed on
# 2026-11-14 with numpy 1.26.4, scipy 1.13.1 and the pinned dataset revision;
# the gold check tolerates exactly these and nothing else.
KNOWN_GOLD_FAILURES = {
    "78.3": "reference returns shape (10001, 2), the stored target is (2, 2)",
    "70.8": "np.allclose(reference output, stored target) is False",
}

TEMPLATE_DEFAULT = "background_comment_template.txt"
TEMPLATE_WITH_BACKGROUND = "multistep_template.txt"


# --- Helpers ported verbatim from scicode-bench/SciCode (Apache-2.0) --------
# src/scicode/gen/models.py and src/scicode/parse/parse.py. They are copied,
# not imported, because importing those modules pulls in openai, anthropic,
# google-generativeai and litellm. tests/test_scicode.py checks equivalence
# against the upstream source.


def extract_python_script(response: str) -> str:
    if "```" in response:
        python_script = (
            response.split("```python")[1].split("```")[0]
            if "```python" in response
            else response.split("```")[1].split("```")[0]
        )
    else:
        python_script = response
    python_script = re.sub(r"^\s*(import .*|from .*\s+import\s+.*)", "", python_script, flags=re.MULTILINE)
    return python_script


def extract_function_name(function_header: str) -> str:
    match = re.search(r"\bdef\s+(\w+)\s*\(", function_header)
    if match:
        return match.group(1)
    match = re.search(r"\bclass\s+(\w+)\s*\(", function_header)
    if match:
        return match.group(1)
    raise ValueError("Function name or class name not found.")


def get_function_from_code(code_string: str | None, function_name: str) -> str | None:
    if code_string is None:
        return None
    try:
        tree = ast.parse(code_string)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == function_name:
                return ast.unparse(node)
    except Exception:  # noqa: BLE001 - upstream behaviour
        return code_string
    return None


# --- Prompt construction (mirrors ScicodePromptingAssistant) ----------------


def _step_text(step: dict[str, Any], with_background: bool) -> str:
    if with_background:
        return step["step_description_prompt"] + "\n" + step["step_background"]
    return step["step_description_prompt"]


def build_prompt(
    problem: dict[str, Any],
    idx: int,
    previous_code: list[str | None],
    template: str,
    with_background: bool,
) -> tuple[str, str]:
    """Prompt for 0-based step ``idx`` and the code prefix its script starts with."""
    steps = problem["sub_steps"]
    output_lines: list[str] = []
    prev: list[str] = []
    for i in range(idx):
        output_lines.append(_step_text(steps[i], with_background))
        output_lines.append(previous_code[i] or "")
        prev.append(previous_code[i] or "")
        output_lines.append("------")
    step = steps[idx]
    next_step = [_step_text(step, with_background), f"{step['function_header']}\n\n{step['return_line']}"]
    deps = problem["required_dependencies"]
    prompt = template.format(
        problem_steps_str="\n\n".join(output_lines[:-1]),
        next_step_str="\n\n".join(next_step),
        dependencies=deps,
    )
    return prompt, f"{deps}\n" + "\n".join(prev) + "\n"


def build_test_script(code_file: str, step_id: str, test_cases: list[str], h5_path: Path) -> str:
    lines = [
        code_file,
        "",
        "from scicode.parse.parse import process_hdf5_to_tuple",
        "",
        f"targets = process_hdf5_to_tuple({step_id!r}, {len(test_cases)}, {h5_path.as_posix()!r})",
    ]
    for i, case in enumerate(test_cases):
        lines += [f"target = targets[{i}]", "", *case.split("\n")]
    return "\n".join(lines) + "\n"


class SciCode(Benchmark):
    name = "scicode"
    primary_metric = "subproblem"

    def __init__(
        self,
        split: str = "test",
        with_background: bool = False,
        max_tokens: int | None = None,
        exec_timeout_s: float = 1800,
        exec_workers: int = 8,
        exec_threads: int = 1,
        data_dir: str | Path = "data/scicode",
        scicode_repo: str | Path = "third_party/SciCode",
        mode: str = "model",
        problems_file: str | Path | None = None,
        h5_path: str | Path | None = None,
    ):
        if mode not in {"model", "gold"}:
            raise ValueError("mode must be 'model' or 'gold'")
        self.split = split
        self.with_background = with_background
        self.max_tokens = max_tokens
        self.exec_timeout_s = exec_timeout_s
        self.exec_workers = exec_workers
        self.exec_threads = exec_threads
        self.mode = mode
        self.repo = Path(scicode_repo).resolve()
        data_dir = Path(data_dir)
        self.problems_file = Path(problems_file or data_dir / f"{split}.jsonl").resolve()
        self.h5_path = Path(h5_path or data_dir / "test_data.h5").resolve()
        tname = TEMPLATE_WITH_BACKGROUND if with_background else TEMPLATE_DEFAULT
        self.template = (self.repo / "eval" / "data" / tname).read_text(encoding="utf-8")
        self._items: list[dict[str, Any]] | None = None

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "split": self.split,
            "with_background": self.with_background,
            "max_tokens": self.max_tokens,
            "exec_timeout_s": self.exec_timeout_s,
            "mode": self.mode,
            "problems_file": str(self.problems_file),
        }

    def items(self) -> list[dict[str, Any]]:
        if self._items is None:
            rows = [json.loads(l) for l in self.problems_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            self._items = [{**r, "id": str(r["problem_id"])} for r in rows]
        return self._items

    def _supplied_code(self, problem: dict[str, Any], idx: int) -> str | None:
        pid = problem["id"]
        text = (self.repo / "eval" / "data" / f"{pid}.{idx + 1}.txt").read_text(encoding="utf-8")
        func = extract_function_name(problem["sub_steps"][idx]["function_header"])
        return get_function_from_code(text, func)

    async def generate(self, item: dict[str, Any], model: ChatModel, seed: int) -> dict[str, Any]:
        pid = item["id"]
        steps = item["sub_steps"]
        previous_code: list[str | None] = [None] * len(steps)
        out_steps, completions = [], []
        for idx, step in enumerate(steps):
            if (pid, idx) in SUPPLIED_STEPS:
                continue
            for j in range(idx):
                if previous_code[j] is None and (pid, j) in SUPPLIED_STEPS:
                    previous_code[j] = self._supplied_code(item, j)
            prompt, prefix = build_prompt(item, idx, previous_code, self.template, self.with_background)
            if self.mode == "gold":
                comp = Completion(content=f"Reference\n```python\n{step['ground_truth_code']}\n```\n")
            else:
                comp = await model.chat(
                    [{"role": "user", "content": prompt}],
                    seed=request_seed(seed, pid, idx),
                    max_tokens=self.max_tokens,
                )
            completions.append({"step": step["step_number"], **comp.to_dict()})
            if comp.error:
                return {"error": comp.error, "completions": completions, "steps": out_steps}
            code = extract_python_script(comp.content)
            previous_code[idx] = code
            out_steps.append(
                {
                    "idx": idx,
                    "step_number": step["step_number"],
                    "prompt": prompt,
                    "code_found": "```" in comp.content,
                    "code_file": f"{prefix}\n{code}",
                }
            )
        return {"steps": out_steps, "completions": completions}

    # --- grading ---------------------------------------------------------

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        src = str(self.repo / "src")
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["MPLBACKEND"] = "Agg"
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[var] = str(self.exec_threads)
        return env

    def run_step(self, problem: dict[str, Any], step_rec: dict[str, Any]) -> dict[str, Any]:
        step = problem["sub_steps"][step_rec["idx"]]
        script = build_test_script(step_rec["code_file"], step["step_number"], step["test_cases"], self.h5_path)
        with tempfile.TemporaryDirectory(prefix="scicode_") as tmp:
            path = Path(tmp) / f"{step['step_number']}.py"
            path.write_text(script, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(path)],
                    cwd=tmp,
                    env=self._env(),
                    capture_output=True,
                    text=True,
                    timeout=self.exec_timeout_s,
                )
                status = "pass" if proc.returncode == 0 else "fail"
                stderr = proc.stderr[-2000:]
            except subprocess.TimeoutExpired:
                status, stderr = "timeout", ""
        return {"step_number": step["step_number"], "status": status, "stderr_tail": stderr}

    def score(self, item: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
        return self._summarise(item, [self.run_step(item, s) for s in record["steps"]])

    def score_all(
        self, items: dict[str, dict[str, Any]], records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not self.h5_path.exists():
            raise FileNotFoundError(f"{self.h5_path} missing; run scripts/fetch_data.py")
        jobs = [(r["id"], s) for r in records for s in r["steps"]]
        results: dict[str, list[dict[str, Any]]] = {r["id"]: [] for r in records}
        with ThreadPoolExecutor(max_workers=self.exec_workers) as pool:
            futures = {pool.submit(self.run_step, items[pid], s): pid for pid, s in jobs}
            for fut in tqdm(futures, desc="scicode tests", unit="step"):
                results[futures[fut]].append(fut.result())
        return [{"id": r["id"], **self._summarise(items[r["id"]], results[r["id"]])} for r in records]

    def _summarise(self, item: dict[str, Any], step_results: list[dict[str, Any]]) -> dict[str, Any]:
        n_total = len(item["sub_steps"])
        n_generated = n_total - sum(1 for (pid, _) in SUPPLIED_STEPS if pid == item["id"])
        passed = sum(r["status"] == "pass" for r in step_results)
        solved = int(passed == n_generated and n_generated > 0)
        order = {s["step_number"]: i for i, s in enumerate(item["sub_steps"])}
        step_results = sorted(step_results, key=lambda r: order[r["step_number"]])
        return {
            "parts": {
                "subproblem": [passed, n_generated],
                "main_problem": [solved, 1],
            },
            "n_sub_steps": n_total,
            "steps": step_results,
        }
