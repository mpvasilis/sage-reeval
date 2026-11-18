"""Command line entry point: ``sage-reeval <command>``.

    sage-reeval run        --model configs/models/sage-a15-bf16.yaml --bench scicode
    sage-reeval generate   (generation only)
    sage-reeval score      (grading only, reuses saved generations)
    sage-reeval gold-check (grade SciCode's reference solutions, no model needed)
    sage-reeval report     --reference sage-a1.5-bf16
    sage-reeval serve      start|stop --model ...
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from . import benchmarks, report, run, serve
from .client import Completion, ModelConfig, OpenAIChatModel


def _plan(path: str) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _bench(plan: dict[str, Any], name: str, **overrides: Any):
    cfg = dict(plan.get("benchmarks", {}).get(name, {}))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return benchmarks.build(name, **cfg)


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="configs/baseline.yaml", help="evaluation plan")
    p.add_argument("--model", required=True, help="model config yaml")
    p.add_argument("--bench", required=True, choices=benchmarks.available())
    p.add_argument("--seeds", type=int, nargs="+", help="override the plan's seeds")
    p.add_argument("--limit", type=int, help="first N items only (smoke tests)")
    p.add_argument("--max-tokens", type=int, help="override the benchmark's max_tokens")
    p.add_argument("--results-dir", help="override the plan's results_dir")
    p.add_argument("--ids-file", help='JSON {"<seed>": [item ids]}: run only these items '
                   "(see scripts/truncated_ids.py)")


def _only(args) -> dict[int, set[str]] | None:
    if not args.ids_file:
        return None
    raw = json.loads(Path(args.ids_file).read_text(encoding="utf-8"))
    return {int(seed): set(ids) for seed, ids in raw.items()}


def _setup(args):
    plan = _plan(args.config)
    cfg = ModelConfig.from_yaml(args.model)
    bench = _bench(plan, args.bench, max_tokens=args.max_tokens)
    seeds = args.seeds or plan.get("seeds", [0])
    results_dir = args.results_dir or plan.get("results_dir", "results")
    return plan, cfg, bench, seeds, results_dir


def cmd_generate(args) -> int:
    _, cfg, bench, seeds, results_dir = _setup(args)
    model = OpenAIChatModel(cfg)
    meta = {**dataclasses.asdict(cfg), "serve_info": serve.serve_info(cfg)}
    errors = asyncio.run(run.generate(bench, model, seeds, results_dir, limit=args.limit,
                                      model_meta=meta, only=_only(args)))
    bad = {s: n for s, n in errors.items() if n}
    if bad:
        print(f"items with request errors (rerun to retry them): {bad}", file=sys.stderr)
        return 1
    return 0


def cmd_score(args) -> int:
    _, cfg, bench, seeds, results_dir = _setup(args)
    metrics = run.score(bench, cfg.name, seeds, results_dir)
    for seed, m in metrics.items():
        main = m["metrics"].get(bench.primary_metric, float("nan"))
        print(f"{cfg.name} {bench.name} seed{seed}: {bench.primary_metric}={100 * main:.2f} "
              f"({m['n_items_scored']}/{m['n_items_total']} items)")
    return 0


def cmd_run(args) -> int:
    status = cmd_generate(args)
    cmd_score(args)
    return status


class _GoldModel:
    """Stands in for a model in gold mode; directories starting with "_" are
    left out of reports."""

    def __init__(self, split: str):
        self.name = f"_gold-{split}"

    async def chat(self, messages, *, seed=None, max_tokens=None) -> Completion:  # pragma: no cover
        raise AssertionError("gold mode never queries a model")


def cmd_gold_check(args) -> int:
    plan = _plan(args.config)
    bench = _bench(plan, "scicode", mode="gold", split=args.split)
    # SciCode keeps test-split solutions private; grading empty code would
    # look like a harness failure.
    missing = [s["step_number"] for it in bench.items() for s in it["sub_steps"]
               if not (s.get("ground_truth_code") or "").strip()]
    if missing:
        print(f"the {args.split} split has no reference code for {len(missing)} steps "
              f"(e.g. {missing[0]}); run the gold check on --split validation", file=sys.stderr)
        return 2
    results_dir = args.results_dir or plan.get("results_dir", "results")
    gold = _GoldModel(args.split)
    asyncio.run(run.generate(bench, gold, [0], results_dir, limit=args.limit))
    m = run.score(bench, gold.name, [0], results_dir)[0]
    scores = run.read_jsonl(run.seed_dir(results_dir, gold.name, "scicode", 0) / "scores.jsonl")
    failures = [(s["id"], st) for s in scores for st in s["steps"] if st["status"] != "pass"]
    gen = m["metrics"]["subproblem"]
    n_steps = sum(s["parts"]["subproblem"][1] for s in scores)
    print(f"reference solutions: {100 * gen:.2f}% of {n_steps} graded steps pass, "
          f"{100 * m['metrics']['main_problem']:.2f}% of {len(scores)} problems")
    from .benchmarks.scicode import KNOWN_GOLD_FAILURES as known
    unexpected = 0
    for pid, st in failures:
        if st["step_number"] in known:
            print(f"  known  {st['step_number']}: {known[st['step_number']]}")
        else:
            unexpected += 1
            print(f"  FAIL {st['step_number']} ({st['status']}): {st['stderr_tail'][-300:].strip()}")
    if unexpected:
        print(f"{unexpected} unexpected failures: the execution environment differs from upstream's", file=sys.stderr)
    return 1 if unexpected else 0


def cmd_report(args) -> int:
    text, summary = report.build_summary(args.results_dir, reference=args.reference, n_boot=args.n_boot)
    out = Path(args.out or Path(args.results_dir) / "summary.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(text)
    return 0


def cmd_serve(args) -> int:
    cfg = ModelConfig.from_yaml(args.model)
    if args.action == "start":
        serve.start(cfg, timeout_s=args.timeout)
    else:
        serve.stop(cfg)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sage-reeval")
    sub = parser.add_subparsers(dest="command", required=True)

    for name, fn in (("generate", cmd_generate), ("score", cmd_score), ("run", cmd_run)):
        p = sub.add_parser(name)
        _common(p)
        p.set_defaults(fn=fn)

    p = sub.add_parser("gold-check", help="grade SciCode reference code to validate the harness")
    p.add_argument("--config", default="configs/baseline.yaml")
    p.add_argument("--split", default="validation", choices=["test", "validation"],
                   help="only the validation split ships reference code")
    p.add_argument("--limit", type=int)
    p.add_argument("--results-dir")
    p.set_defaults(fn=cmd_gold_check)

    p = sub.add_parser("report")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--reference", help="model name to compare every other model against")
    p.add_argument("--out")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("serve")
    p.add_argument("action", choices=["start", "stop"])
    p.add_argument("--model", required=True)
    p.add_argument("--timeout", type=float, default=5400)
    p.set_defaults(fn=cmd_serve)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
