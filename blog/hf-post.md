# Sage-A1.5 vs. its base model: the IFBench gain reproduces, the SciCode gain does not

Sage-A1.5 is Qwen3.6-35B-A3B post-trained for science. Its model card reports two gains over the base model: 17.2 points on IFBench (81.6 vs. 64.4) and 7.7 points on SciCode (44.3 vs. 36.6). The card gives one number per benchmark, with no error bars, and does not say which SciCode setting or token budget it used.

I ran both models under identical settings, three seeds each, with a 95% confidence interval on every number.

- The IFBench gain holds. With a 65,536-token budget, Sage-A1.5 scores 79.0 (95% CI 75.1 to 82.8) and Qwen3.6 scores 63.3. The gain is 15.7 points (12.0 to 19.4).
- The SciCode gain is much smaller than reported. It is 2.5 points (0.5 to 4.7) in SciCode's standard setting, and 0.5 points (-2.6 to 3.4) when the prompt includes the background text that SciCode's authors wrote for each problem. Neither interval reaches 7.7.
- The card's SciCode scores are close to what both models get with background. In that setting the two models tie.
- In the standard setting, Sage-A1.5's extra points come from solving the same sub-steps more reliably. It does not solve more of them, and it writes 3.6 times as many tokens per answer.

![Measured scores with 95% CIs next to the values on the Sage-A1.5 card](fig_intervals.png)

*Dots are means over three seeds and bars are 95% bootstrap intervals. Diamonds are the card's values; the card gives one number per model, so they repeat across settings.*

## Setup

Both models use the thinking-mode sampling settings their cards recommend (temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5). They run in BF16 on vLLM 0.33.0, on one RTX PRO 6000.

SciCode is graded with the benchmark's own code, on the 65-problem test split (288 graded sub-steps), with up to 65,536 tokens per sub-step. I ran both of its official settings: without background, the standard one, and with background. IFBench has 300 prompts, scored prompt-level strict. Answers that hit the 32,768-token limit are rerun with 65,536 tokens. Intervals come from a bootstrap over test items, and differences between models from a paired bootstrap on the same items.

I checked the harness against known answers before trusting any model score. SciCode's reference solutions pass, except for two steps where the stored target does not match the reference code. The harness also reproduces the IFBench scores published for four models, each within its interval and within 2.6 points:

| Model | IFBench, measured | 95% CI | Published |
|---|---|---|---|
| Sage-A1.5 | 79.0 | 75.1 to 82.8 | 81.6 |
| Qwen3.6-35B-A3B | 63.3 | 58.6 to 68.0 | 64.4 |
| Qwen3.5-9B | 63.8 | 59.1 to 68.3 | 64.5 |
| Qwen3.5-4B | 59.7 | 55.0 to 64.3 | 59.2 |

## IFBench

With a 32,768-token limit, about 6% of each model's answers were cut off while the model was still reasoning, and a cut answer scores zero. At that budget Sage-A1.5 scores 76.7 and the gain is 13.9. Rerunning only the cut answers with twice the budget raises Sage-A1.5 to 79.0 and the gain to 15.7, close to the card.

Sage-A1.5 gains most on word-level constraints (62.5% of instructions followed, against 39.0%) and on repeating text verbatim (51.9% against 14.8%).

## SciCode

| Setting | Qwen3.6 | Sage-A1.5 | Sage-A1.5 minus Qwen3.6 | 95% CI |
|---|---|---|---|---|
| Without background | 27.9 | 30.4 | +2.5 | 0.5 to 4.7 |
| With background | 38.3 | 38.8 | +0.5 | -2.6 to 3.4 |
| Model card | 36.6 | 44.3 | +7.7 | |

Without background, both card values fall outside the measured intervals. With background, the card's 36.6 for Qwen3.6 lies within the range of my three seeds (36.5 to 39.6). The card's 44.3 for Sage-A1.5 is inside the interval, but 4 points above my best seed.

I don't know how the card's numbers were produced, and I'm not claiming they are wrong. When both models are measured the same way several times, they differ by at most a few points on SciCode, in either setting.

The background adds 8 to 10 points to each model. With it, the two models solve exactly the same share of sub-steps: 48.3% in at least one of three seeds and 28.8% in all three.

## Where the standard-setting gain comes from

| Sub-steps | Qwen3.6 | Sage-A1.5 | Difference (95% CI) |
|---|---|---|---|
| solved on average (pass@1) | 27.9 | 30.4 | +2.5 (0.5 to 4.7) |
| solved in all 3 seeds | 16.3 | 20.8 | +4.5 (1.0 to 8.6) |
| solved in at least 1 seed | 39.6 | 37.8 | -1.7 (-5.2 to 1.8) |

Sage-A1.5 is more reliable on sub-steps that the base model already solves some of the time, but it solves no more sub-steps in total. [Yue et al. (2025)](https://arxiv.org/abs/2504.13837) found the same pattern for reinforcement learning with verifiable rewards: pass@1 rises, coverage does not.

The extra reliability costs tokens. Sage-A1.5 writes 16,782 tokens per SciCode sub-step on average, against 4,695 for the base, and 4.6% of its answers hit the 65,536 limit (0.3% for the base).

Most failures, for both models, are code that runs and returns the wrong number: 396 of 864 sub-step runs for Qwen3.6 and 348 for Sage-A1.5. Each model made three syntax errors.

## What to watch when evaluating reasoning models

The first three of these moved a score in this study by two points or more.

1. Say which SciCode setting you used. With or without background is an 8 to 10 point difference.
2. Report the token budget and how many answers hit it. A 6% truncation rate cost Sage-A1.5 2.3 points on IFBench.
3. Run several seeds and report an interval. Single runs of the same model differed by up to 4.3 points.
4. Pin `scipy<1.14` for SciCode. Two test problems import `scipy.integrate.simps`, which SciPy 1.14 removed, so in a fresh environment every model fails those 4 sub-steps at import.
5. Compare a post-trained model with its base under the same settings, rather than with a number from another report.

## Next

This started as the baseline for training a smaller model on scientific code, with reinforcement learning on rewards checked by running the code. The aim is to make a model more reliable on SciCode without the token cost and without losing instruction following. Development starts on Qwen3.5-4B and 9B, measured with the same harness:

| | Qwen3.5-4B | Qwen3.5-9B |
|---|---|---|
| SciCode, pass@1 | 17.5 | 20.0 |
| SciCode, solved in at least 1 of 3 seeds | 26.4 | 28.5 |
| IFBench | 59.7 | 63.8 |

In both models, about nine points separate pass@1 from coverage. That gap is what the training will try to close.

Technical report: LINK_TO_REPORT. Code: [github.com/mpvasilis/sage-reeval](https://github.com/mpvasilis/sage-reeval).
