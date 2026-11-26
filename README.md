# Re-evaluating Sage-A1.5 on SciCode and IFBench

[Sage-A1.5](https://huggingface.co/InternScience/Sage-A1.5) is
Qwen3.6-35B-A3B post-trained for science. Its model card reports gains over
the base model of 17.2 points on IFBench and 7.7 points on SciCode. This
repository measures both models under identical settings, with three seeds
each, bootstrap confidence intervals and paired tests.

| Gain of Sage-A1.5 over Qwen3.6 | Card | Measured | 95% CI |
|---|---|---|---|
| IFBench, prompt-level strict (65,536 tokens) | +17.2 | +15.7 | 12.0 to 19.4 |
| SciCode sub-steps, standard setting | +7.7 | +2.5 | 0.5 to 4.7 |
| SciCode sub-steps, with background | +7.7 | +0.5 | -2.6 to 3.4 |

The IFBench gain reproduces. The SciCode gain is much smaller than reported in
both of SciCode's settings, and in the standard setting it comes from solving
the same sub-steps more reliably, at 3.6 times the tokens per answer.

![Measured scores with 95% CIs next to the values on the Sage-A1.5 card](paper/fig_intervals.png)

* Technical report: [`paper/sage-reeval.pdf`](paper/sage-reeval.pdf) (LaTeX source in `paper/`)
* Short write-up: [`blog/hf-post.md`](blog/hf-post.md)

## What is measured

| Benchmark | Items | Metric | Settings |
|---|---|---|---|
| [SciCode](https://github.com/scicode-bench/SciCode), test split | 288 sub-steps in 65 problems | share of sub-steps that pass their tests | without and with background, up to 65,536 tokens per sub-step |
| [IFBench](https://github.com/allenai/IFBench) | 300 prompts | prompt-level strict | 32,768 tokens, with cut answers rerun at 65,536 |

Models: Sage-A1.5 and Qwen3.6-35B-A3B, plus Qwen3.5-4B and 9B as smaller
references. All run in BF16 on vLLM with the thinking-mode sampling settings
from their model cards, three seeds each.

## How the measurements are checked

SciCode is graded like upstream. Prompts, the three sub-steps whose code
SciCode supplies, script assembly and grading all come from the official
repository at a pinned commit, and `tests/test_scicode.py` checks our prompts
against the official prompt builder on real problems.

IFBench is graded like upstream too: our scorer agrees with the official
`evaluation_lib.py` on every verdict for the 300 sample responses that ship
with IFBench (`tests/test_ifbench.py`).

`sage-reeval gold-check` grades SciCode's own reference solutions before any
model runs. SciCode publishes them only for the validation split (50
sub-steps). 48 pass; the other two fail because of the dataset itself, as
`KNOWN_GOLD_FAILURES` in `src/sage_reeval/benchmarks/scicode.py` explains, and
any further failure stops the run.

Test code runs with numpy 1.26 and scipy 1.13. Some SciCode problems import
`scipy.integrate.simps`, which SciPy 1.14 removed, so the `scicode` extra pins
`numpy<2` and `scipy<1.14`. With current releases every model fails those
sub-steps.

Every score comes with its spread over seeds and a 95% bootstrap interval over
test items. SciCode resamples whole problems, so the sub-steps of a problem
stay together. Model comparisons use a paired bootstrap on shared items
(`src/sage_reeval/stats.py`).

Benchmark repositories are pinned by commit, the SciCode dataset by revision
and `test_data.h5` by SHA-256. Each result directory records the served
model's Hugging Face revision, the exact server command, package versions and
the git commit of this repository.

## Layout

```
configs/baseline.yaml             seeds and benchmark settings for the main runs
configs/scicode-background.yaml   SciCode with background
configs/ifbench-budget.yaml       IFBench reruns at 65,536 tokens
configs/models/*.yaml             endpoint, sampling and server command per model
reruns/                           IFBench items that hit 32,768 tokens, per seed
src/sage_reeval/
  client.py                       async OpenAI-compatible client, reasoning split, retries
  benchmarks/scicode.py           SciCode adapter (prompting, execution, grading)
  benchmarks/ifbench.py           IFBench adapter
  run.py                          resumable multi-seed runner
  stats.py, report.py             bootstrap statistics and the markdown summary
  serve.py, cli.py                server lifecycle and the sage-reeval command
scripts/fetch_data.py             benchmark repos, SciCode problems and test targets
scripts/truncated_ids.py          items that hit the token limit, for reruns
scripts/budget_adjusted.py        IFBench scores with the reruns swapped in
scripts/vast_offers.sh            read-only search for suitable GPU offers
scripts/push_to_instance.sh       copy the repository to a GPU machine over ssh
scripts/pull_results.sh           copy results back
scripts/instance/                 setup and run scripts for the GPU machine
paper/                            technical report and the script for its figure
blog/                             short write-up
tests/                            equivalence and end-to-end tests
```

Results go to `results/<model>/<benchmark>/seed<k>/` (generations with full
reasoning traces, scores, metrics, metadata), and the summary to
`results/summary.md`.

## Results of the reported runs

The per-item scores, metrics and metadata of every run in the report are in
this repository, so each number can be recomputed without a GPU:

| Directory | Runs |
|---|---|
| `results/` | SciCode (standard) and IFBench (32,768 tokens), four models, three seeds |
| `results-background/` | SciCode with background, Sage-A1.5 and Qwen3.6, three seeds |
| `results-budget/` | IFBench items rerun at 65,536 tokens |

```bash
sage-reeval report --results-dir results --reference sage-a1.5-bf16
```

rebuilds `results/summary.md` from the `scores.jsonl` files. The generations
themselves are several hundred MB and are available on request. The harness
was named `myllm` when the runs were made, which is the package name and path
that appear in each `meta.json`.

## Local setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv -e ".[scicode,ifbench,dev]"
.venv/bin/python scripts/fetch_data.py       # about 1.1 GB, mostly test_data.h5
.venv/bin/python -m pytest
```

On Windows use `.venv/Scripts/python.exe`. `fetch_data.py --skip-h5` fetches
everything except the 1 GB of test targets, and the tests that need them are
skipped. Grading runs model-written code, so run the evaluation itself on a
disposable machine.

## Reproducing the runs

Every model in the report was served on one RTX PRO 6000 (96 GB) rented on
vast.ai. Sage-A1.5 in BF16 needs a 96 GB card or larger, and 160 GB of disk.

1. Find an offer (read-only) and rent it:

   ```bash
   bash scripts/vast_offers.sh
   ```

   ```bash
   vastai create instance <OFFER_ID> --image nvidia/cuda:12.8.1-devel-ubuntu24.04 --disk 160 --ssh --direct
   ```

2. Copy the repository over, using the address from `vastai ssh-url <INSTANCE_ID>`:

   ```bash
   bash scripts/push_to_instance.sh HOST PORT
   ```

3. On the instance, install vLLM, the harness and the data, and run the tests.
   `WITH_LLAMACPP=0` skips the llama.cpp build, which only the Q4_K_M config needs:

   ```bash
   cd /workspace/sage-reeval && WITH_LLAMACPP=0 bash scripts/instance/bootstrap.sh
   ```

4. Run, detached. Each script resumes where it stopped if you start it again.

   ```bash
   MODELS="configs/models/sage-a15-bf16.yaml configs/models/qwen36-35b-a3b.yaml" PRUNE_MODELS=1 PARALLEL=1 nohup bash scripts/instance/run_baseline.sh > logs/baseline.out 2>&1 &
   ```

   | Script | What it runs |
   |---|---|
   | `run_baseline.sh` | SciCode (standard) and IFBench (32,768 tokens), three seeds per model |
   | `run_diagnostics.sh` | SciCode with background, seed 0, and the IFBench reruns at 65,536 tokens |
   | `run_followups.sh` | SciCode with background, seeds 1 and 2, and the Qwen3.5-4B and 9B runs |

5. Pull the results, then destroy the instance:

   ```bash
   bash scripts/pull_results.sh HOST PORT
   ```

   ```bash
   vastai destroy instance <INSTANCE_ID>
   ```

6. Build the summaries:

   ```bash
   sage-reeval report --results-dir results --reference sage-a1.5-bf16
   ```

   ```bash
   sage-reeval report --results-dir results-background --reference sage-a1.5-bf16
   ```

   ```bash
   python scripts/budget_adjusted.py results results-budget
   ```

The whole study cost about US$50 of GPU time.

## License

Apache-2.0, see `LICENSE`. The SciCode and IFBench adapters include code
adapted from the upstream repositories, both Apache-2.0, as listed in `NOTICE`.

## Citation

```bibtex
@misc{balafas2026sagereeval,
  title  = {The Instruction-Following Gain of {Sage-A1.5} Reproduces, Its Scientific-Code Gain Does Not},
  author = {Balafas, Vasileios},
  year   = {2026},
  url    = {https://github.com/mpvasilis/sage-reeval}
}
```
