"""List, per seed, the items whose answer hit max_tokens, as an --ids-file
for a rerun with a larger budget.

    python scripts/truncated_ids.py results sage-a1.5-bf16 ifbench > reruns/sage-a1.5-bf16.ifbench.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def truncated_ids(results_dir: str, model: str, bench: str) -> dict[str, list[str]]:
    out = {}
    for d in sorted(Path(results_dir, model, bench).glob("seed*")):
        latest = {}
        with (d / "generations.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    latest[r["id"]] = r
        out[d.name.removeprefix("seed")] = sorted(
            i for i, r in latest.items()
            if any(c.get("finish_reason") == "length" for c in r.get("completions", []))
        )
    return out


if __name__ == "__main__":
    json.dump(truncated_ids(*sys.argv[1:4]), sys.stdout, indent=1)
    sys.stdout.write("\n")
