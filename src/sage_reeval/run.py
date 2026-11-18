"""Resumable multi-seed runner.

Layout on disk, one directory per (model, benchmark, seed)::

    results/<model>/<bench>/seed<k>/
        generations.jsonl   one record per item, appended as items finish
        scores.jsonl        one score per item, rewritten by every scoring pass
        metrics.json        aggregate scores and generation diagnostics
        meta.json           model, benchmark and environment description

Generation skips items that already have an error-free record, so an
interrupted run (or a preempted spot instance) picks up where it stopped.
"""

from __future__ import annotations

import asyncio
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from tqdm import tqdm

from .benchmarks.base import Benchmark
from .client import ChatModel

PACKAGES = ["sage-reeval", "openai", "numpy", "scipy", "h5py", "sympy", "datasets", "ifbench", "vllm"]


def seed_dir(results_dir: str | Path, model_name: str, bench_name: str, seed: int) -> Path:
    return Path(results_dir) / model_name / bench_name / f"seed{seed}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def latest_by_id(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        out[r["id"]] = r
    return out


def _versions() -> dict[str, str]:
    out = {}
    for pkg in PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def _git_commit() -> str | None:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
        return f"{sha}{'-dirty' if dirty else ''}"
    except (OSError, subprocess.CalledProcessError):
        return None


async def generate(
    bench: Benchmark,
    model: ChatModel,
    seeds: list[int],
    results_dir: str | Path,
    *,
    limit: int | None = None,
    model_meta: dict[str, Any] | None = None,
    only: dict[int, set[str]] | None = None,
) -> dict[int, int]:
    """Generate every missing (seed, item) pair. Returns the error count per seed.

    ``only`` maps a seed to the item ids to run for it, for reruns of a few
    items (for example the ones that hit max_tokens); seeds it leaves out run
    nothing."""
    items = bench.items()
    if limit is not None:
        items = items[:limit]

    server = {}
    if hasattr(model, "server_info"):
        server = await model.server_info()  # type: ignore[attr-defined]

    handles = {}
    pending: list[tuple[int, dict[str, Any]]] = []
    for seed in seeds:
        d = seed_dir(results_dir, model.name, bench.name, seed)
        d.mkdir(parents=True, exist_ok=True)
        done = {
            i for i, r in latest_by_id(read_jsonl(d / "generations.jsonl")).items() if not r.get("error")
        }
        keep = None if only is None else only.get(seed, set())
        pending += [(seed, it) for it in items
                    if it["id"] not in done and (keep is None or it["id"] in keep)]
        meta = {
            "model": model_meta or {"name": model.name},
            "benchmark": bench.describe(),
            "seed": seed,
            "n_items": len(items),
            "limit": limit,
            "only_ids": None if keep is None else sorted(keep),
            "server": server,
            "versions": _versions(),
            "git_commit": _git_commit(),
            "python": sys.version,
            "platform": platform.platform(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        handles[seed] = (d / "generations.jsonl").open("a", encoding="utf-8")

    errors = {s: 0 for s in seeds}
    bar = tqdm(total=len(pending), desc=f"{model.name}/{bench.name}", unit="item")

    async def one(seed: int, item: dict[str, Any]) -> None:
        try:
            rec = await bench.generate(item, model, seed)
        except Exception as e:  # noqa: BLE001 - keep the other items running
            rec = {"error": f"{type(e).__name__}: {e}", "completions": []}
        rec["id"] = item["id"]
        rec["seed"] = seed
        if rec.get("error"):
            errors[seed] += 1
        f = handles[seed]
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        bar.update(1)

    try:
        await asyncio.gather(*(one(s, it) for s, it in pending))
    finally:
        bar.close()
        for f in handles.values():
            f.close()
    return errors


def diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    comps = [c for r in records for c in r.get("completions", [])]
    if not comps:
        return {"n_requests": 0}
    tokens = [c["completion_tokens"] for c in comps if c.get("completion_tokens") is not None]
    latency = [c["latency_s"] for c in comps if c.get("latency_s")]
    return {
        "n_requests": len(comps),
        "truncated_rate": float(np.mean([c.get("finish_reason") == "length" for c in comps])),
        "empty_answer_rate": float(np.mean([not c.get("content") for c in comps])),
        "request_error_rate": float(np.mean([bool(c.get("error")) for c in comps])),
        "completion_tokens_mean": float(np.mean(tokens)) if tokens else None,
        "completion_tokens_p95": float(np.percentile(tokens, 95)) if tokens else None,
        "latency_s_mean": float(np.mean(latency)) if latency else None,
    }


def score(bench: Benchmark, model_name: str, seeds: list[int], results_dir: str | Path) -> dict[int, dict]:
    items = {it["id"]: it for it in bench.items()}
    out = {}
    for seed in seeds:
        d = seed_dir(results_dir, model_name, bench.name, seed)
        all_records = list(latest_by_id(read_jsonl(d / "generations.jsonl")).values())
        records = [r for r in all_records if not r.get("error") and r["id"] in items]
        scores = bench.score_all(items, records)
        with (d / "scores.jsonl").open("w", encoding="utf-8") as f:
            for s in scores:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        metrics = aggregate(scores)
        metrics.update(
            {
                "primary_metric": bench.primary_metric,
                "n_items_scored": len(scores),
                "n_items_total": len(items),
                "n_generation_errors": sum(1 for r in all_records if r.get("error")),
                "diagnostics": diagnostics(records),
            }
        )
        (d / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        out[seed] = metrics
    return out


def aggregate(scores: list[dict[str, Any]]) -> dict[str, Any]:
    names = sorted({k for s in scores for k in s["parts"]})
    metrics = {}
    for name in names:
        num = sum(s["parts"][name][0] for s in scores if name in s["parts"])
        den = sum(s["parts"][name][1] for s in scores if name in s["parts"])
        metrics[name] = num / den if den else float("nan")
    return {"metrics": metrics}
