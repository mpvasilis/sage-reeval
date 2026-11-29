"""IFBench scores with the larger-budget rerun swapped in.

Answers that hit the 32,768-token cap in the baseline were rerun at 65,536
(configs/ifbench-budget.yaml). An answer that finished under the old cap is
also a valid sample under the new one, so swapping only the reruns in gives
the score at the larger budget.

    python scripts/budget_adjusted.py [baseline dir] [rerun dir]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sage_reeval.stats import bootstrap_ratio, mean_sem, paired_bootstrap_diff, seed_averaged

BENCH = "ifbench"
METRIC = "prompt_strict"


def _scores(path: Path) -> dict[str, tuple[float, float]]:
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                s = json.loads(line)
                out[s["id"]] = tuple(s["parts"][METRIC])
    return out


def _truncated(run_dir: Path) -> int:
    """Answers still cut in a rerun, from the generations when they are
    present and from the truncation rate in metrics.json otherwise."""
    gens = run_dir / "generations.jsonl"
    if gens.exists():
        out = set()
        for line in gens.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if any(c.get("finish_reason") == "length" for c in r.get("completions", [])):
                    out.add(r["id"])
        return len(out)
    metrics = run_dir / "metrics.json"
    if metrics.exists():
        diag = json.loads(metrics.read_text(encoding="utf-8"))["diagnostics"]
        return round(diag["truncated_rate"] * diag["n_requests"])
    return 0


def adjusted(base: Path, rerun: Path, model: str) -> dict:
    per_seed, still_cut, swapped = {}, 0, 0
    for d in sorted((base / model / BENCH).glob("seed*")):
        scores = _scores(d / "scores.jsonl")
        r = rerun / model / BENCH / d.name
        new = _scores(r / "scores.jsonl")
        swapped += len(new)
        still_cut += _truncated(r)
        scores.update(new)
        per_seed[int(d.name.removeprefix("seed"))] = scores
    seed_scores = [sum(n for n, _ in s.values()) / sum(d for _, d in s.values()) for s in per_seed.values()]
    ids, num, den = seed_averaged(per_seed)
    est = bootstrap_ratio(num, den)
    mean, sem = mean_sem(seed_scores)
    return {"per_seed": per_seed, "seed_scores": seed_scores, "mean": mean, "sem": sem,
            "ci": (est.lo, est.hi), "swapped": swapped, "still_truncated": still_cut}


def main(base: str = "results", rerun: str = "results-budget") -> None:
    base_p, rerun_p = Path(base), Path(rerun)
    models = sorted(p.name for p in rerun_p.iterdir() if (p / BENCH).is_dir())
    res = {m: adjusted(base_p, rerun_p, m) for m in models}
    print(f"IFBench {METRIC} with answers that hit 32,768 tokens rerun at 65,536\n")
    print("| Model | Seeds | Mean ± SE | 95% CI | Reruns | Still cut at 65,536 |")
    print("|---|---|---|---|---|---|")
    for m, r in res.items():
        seeds = ", ".join(f"{100 * s:.1f}" for s in r["seed_scores"])
        print(f"| {m} | {seeds} | {100 * r['mean']:.1f} ± {100 * r['sem']:.1f} | "
              f"[{100 * r['ci'][0]:.1f}, {100 * r['ci'][1]:.1f}] | {r['swapped']} | {r['still_truncated']} |")
    if len(models) == 2:
        a, b = sorted(models, reverse=True)  # sage minus qwen
        ia, na, da = seed_averaged(res[a]["per_seed"])
        ib, nb, db = seed_averaged(res[b]["per_seed"])
        common = [i for i in ia if i in set(ib)]
        xa = [ia.index(i) for i in common]
        xb = [ib.index(i) for i in common]
        d = paired_bootstrap_diff(na[xa], da[xa], nb[xb], db[xb])
        print(f"\n{a} minus {b}: {100 * d.diff:+.1f} [{100 * d.lo:+.1f}, {100 * d.hi:+.1f}], "
              f"p = {d.p_value:.3f}, {d.n_items} prompts")


if __name__ == "__main__":
    main(*sys.argv[1:3])
