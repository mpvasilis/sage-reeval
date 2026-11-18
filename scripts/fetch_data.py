"""Fetch everything the evaluation needs that is not stored in git.

* third_party/SciCode  official SciCode repo at a pinned commit: prompt
                       templates, the three supplied sub-step solutions and
                       the grading modules the test scripts import;
* third_party/IFBench  official IFBench repo at a pinned commit, only for the
                       test that checks our scorer against upstream results;
* data/scicode/{validation,test}.jsonl  the SciCode1/SciCode dataset at a
                       recorded revision;
* data/scicode/test_data.h5  numeric test targets. Upstream hosts it on Google
                       Drive, which refuses downloads once its quota is hit,
                       so this uses the Hugging Face mirror that inspect_evals
                       pins, and checks the same SHA-256.

Usage: python scripts/fetch_data.py [--skip-h5]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REPOS = {
    "SciCode": ("https://github.com/scicode-bench/SciCode.git", "e3158ea011d4235245a547460d3688d7ccbf9900"),
    "IFBench": ("https://github.com/allenai/IFBench.git", "488918665d53f867fa908a293769ec6e71e74aec"),
}

SCICODE_DATASET = "SciCode1/SciCode"
SCICODE_DATASET_REVISION = "4510f6a6aa27c43fad7b43da2c59602a86e88480"
H5_MIRROR = {
    "repo_id": "xantheocracy/scicode-mirror",
    "repo_type": "dataset",
    "filename": "test_data.h5",
    "revision": "2f903a64a1c4eb62c7c649b0caf7ecb2c0217590",
}
H5_SHA256 = "48b0272a88b17dbd29777c217e1b4fb2b019b92e11cc2add847409db9541b890"
H5_OFFICIAL = "https://drive.google.com/drive/folders/1W5GZW6_bdiDAiipuFMqdUhvUaHIj6-pR"


def git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        ["git", "-c", "core.longpaths=true", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def clone_at(url: str, sha: str, dest: Path) -> None:
    if (dest / ".git").exists():
        if git("rev-parse", "HEAD", cwd=dest) == sha:
            print(f"ok      {dest.relative_to(ROOT)} @ {sha[:7]}")
            return
        git("fetch", "--depth", "1", "origin", sha, cwd=dest)
    else:
        dest.mkdir(parents=True, exist_ok=True)
        git("init", "-q", cwd=dest)
        git("remote", "add", "origin", url, cwd=dest)
        git("fetch", "--depth", "1", "origin", sha, cwd=dest)
    git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)
    print(f"fetched {dest.relative_to(ROOT)} @ {sha[:7]}")


def fetch_scicode_dataset(out: Path, revision: str | None) -> None:
    from datasets import load_dataset

    rev = revision or SCICODE_DATASET_REVISION
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset": SCICODE_DATASET, "revision": rev, "splits": {}}
    for split in ("validation", "test"):
        ds = load_dataset(SCICODE_DATASET, split=split, revision=rev)
        path = out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in ds:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {
            "problems": len(ds),
            "sub_steps": sum(len(r["sub_steps"]) for r in ds),
            "sha256": sha256(path),
        }
        print(f"wrote   {path.relative_to(ROOT)}: {manifest['splits'][split]}")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_h5(out: Path) -> None:
    target = out / "test_data.h5"
    if target.exists() and sha256(target) == H5_SHA256:
        print(f"ok      {target.relative_to(ROOT)} (sha256 verified)")
        return
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(**H5_MIRROR, local_dir=out))
    digest = sha256(path)
    if digest != H5_SHA256:
        path.unlink()
        raise SystemExit(
            f"test_data.h5 checksum mismatch ({digest}). Download it by hand from {H5_OFFICIAL} "
            f"to {target} and rerun."
        )
    print(f"fetched {target.relative_to(ROOT)} ({path.stat().st_size / 1e6:.0f} MB, sha256 verified)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-h5", action="store_true", help="skip the numeric test targets")
    p.add_argument("--skip-dataset", action="store_true", help="skip the SciCode problems")
    p.add_argument("--scicode-revision", help="dataset revision (default: the pinned revision)")
    args = p.parse_args()

    for name, (url, sha) in REPOS.items():
        clone_at(url, sha, ROOT / "third_party" / name)
    if not args.skip_dataset:
        fetch_scicode_dataset(ROOT / "data" / "scicode", args.scicode_revision)
    if not args.skip_h5:
        fetch_h5(ROOT / "data" / "scicode")


if __name__ == "__main__":
    main()
