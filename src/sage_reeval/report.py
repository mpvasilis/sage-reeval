"""Turn results/ into a markdown summary with seed spread, bootstrap CIs and
paired differences against a reference model."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .run import read_jsonl
from .stats import bootstrap_ratio, mean_sem, paired_bootstrap_diff, seed_averaged

Parts = dict[str, dict[str, tuple[float, float]]]  # metric -> item id -> (num, den)


def load(results_dir: str | Path) -> dict[tuple[str, str], dict[int, dict[str, Any]]]:
    """(model, bench) -> seed -> {"parts": Parts, "metrics": dict}."""
    out: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for scores_path in sorted(Path(results_dir).glob("*/*/seed*/scores.jsonl")):
        seed_dir = scores_path.parent
        bench, model = seed_dir.parent.name, seed_dir.parent.parent.name
        if model.startswith("_"):
            continue  # harness checks such as _gold, not models
        seed = int(seed_dir.name.removeprefix("seed"))
        parts: Parts = defaultdict(dict)
        for s in read_jsonl(scores_path):
            for metric, (num, den) in s["parts"].items():
                parts[metric][s["id"]] = (num, den)
        metrics_path = seed_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        out[(model, bench)][seed] = {"parts": dict(parts), "metrics": metrics}
    return dict(out)


def _metric_names(runs: dict[int, dict[str, Any]]) -> list[str]:
    return sorted({m for r in runs.values() for m in r["parts"]})


def _primary(runs: dict[int, dict[str, Any]]) -> str:
    for r in runs.values():
        if r["metrics"].get("primary_metric"):
            return r["metrics"]["primary_metric"]
    return _metric_names(runs)[0]


def summarize_metric(runs: dict[int, dict[str, Any]], metric: str, n_boot: int) -> dict[str, Any]:
    per_seed = {s: r["parts"][metric] for s, r in runs.items() if metric in r["parts"]}
    seed_scores = {}
    for s, items in per_seed.items():
        den = sum(d for _, d in items.values())
        seed_scores[s] = sum(n for n, _ in items.values()) / den if den else float("nan")
    mean, sem = mean_sem(list(seed_scores.values()))
    ids, num, den = seed_averaged(per_seed)
    est = bootstrap_ratio(num, den, n_boot=n_boot)
    return {
        "seed_scores": seed_scores,
        "seed_mean": mean,
        "seed_sem": sem,
        "pooled": est.value,
        "ci95": [est.lo, est.hi],
        "n_items": est.n_items,
        "item_ids": ids,
    }


def build_summary(
    results_dir: str | Path, reference: str | None = None, n_boot: int = 10_000
) -> tuple[str, dict[str, Any]]:
    data = load(results_dir)
    benches = sorted({b for _, b in data})
    lines = ["# Baseline results", ""]
    lines.append(
        "Scores in %. *Seeds* is the mean over sampling seeds with its standard error. "
        "*95% CI* comes from a bootstrap over test items, with each item averaged over seeds. "
        "*Trunc.* is the share of requests that hit max_tokens."
    )
    lines.append("")
    summary: dict[str, Any] = {}

    for bench in benches:
        models = sorted(m for m, b in data if b == bench)
        primary = _primary(data[(models[0], bench)])
        metric_names = sorted({m for model in models for m in _metric_names(data[(model, bench)])})
        others = [m for m in metric_names if m != primary]
        lines += [f"## {bench}", "", f"Primary metric: `{primary}`", ""]
        header = ["Model", "Seeds", "Items", f"{primary} (seeds)", "95% CI", *others, "Trunc.", "Tokens/req"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        summary[bench] = {}

        for model in models:
            runs = data[(model, bench)]
            stats = {m: summarize_metric(runs, m, n_boot) for m in _metric_names(runs)}
            summary[bench][model] = {m: {k: v for k, v in s.items() if k != "item_ids"} for m, s in stats.items()}
            p = stats[primary]
            diag = [r["metrics"].get("diagnostics", {}) for r in runs.values()]
            trunc = mean_sem([d.get("truncated_rate", float("nan")) for d in diag])[0]
            toks = mean_sem([d.get("completion_tokens_mean") or float("nan") for d in diag])[0]
            row = [
                model,
                str(len(runs)),
                str(p["n_items"]),
                f"{100 * p['seed_mean']:.1f} ± {100 * p['seed_sem']:.1f}"
                if len(p["seed_scores"]) > 1 else f"{100 * p['seed_mean']:.1f}",
                f"[{100 * p['ci95'][0]:.1f}, {100 * p['ci95'][1]:.1f}]",
                *[f"{100 * stats[m]['seed_mean']:.1f}" if m in stats else "-" for m in others],
                f"{100 * trunc:.1f}",
                f"{toks:.0f}",
            ]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

        if reference and reference in models:
            ref_runs = data[(reference, bench)]
            lines += [f"Paired difference against `{reference}` on items both models answered:", ""]
            lines.append("| Model | Metric | Diff | 95% CI | p | Items |")
            lines.append("|---|---|---|---|---|---|")
            for model in models:
                if model == reference:
                    continue
                for metric in [primary, *others]:
                    d = _paired(data[(model, bench)], ref_runs, metric, n_boot)
                    if d is None:
                        continue
                    lines.append(
                        f"| {model} | {metric} | {100 * d.diff:+.1f} | "
                        f"[{100 * d.lo:+.1f}, {100 * d.hi:+.1f}] | {d.p_value:.3f} | {d.n_items} |"
                    )
                    summary[bench][model].setdefault("vs_reference", {})[metric] = d.__dict__
            lines.append("")

    return "\n".join(lines), summary


def _paired(runs_a, runs_b, metric: str, n_boot: int):
    pa = {s: r["parts"][metric] for s, r in runs_a.items() if metric in r["parts"]}
    pb = {s: r["parts"][metric] for s, r in runs_b.items() if metric in r["parts"]}
    if not pa or not pb:
        return None
    ids_a, num_a, den_a = seed_averaged(pa)
    ids_b, num_b, den_b = seed_averaged(pb)
    common = sorted(set(ids_a) & set(ids_b), key=ids_a.index)
    ia = [ids_a.index(i) for i in common]
    ib = [ids_b.index(i) for i in common]
    return paired_bootstrap_diff(num_a[ia], den_a[ia], num_b[ib], den_b[ib], n_boot=n_boot)
