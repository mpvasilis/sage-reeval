# Baseline results

Scores in %. *Seeds* is the mean over sampling seeds with its standard error. *95% CI* comes from a bootstrap over test items, with each item averaged over seeds. *Trunc.* is the share of requests that hit max_tokens.

## ifbench

Primary metric: `prompt_strict`

| Model | Seeds | Items | prompt_strict (seeds) | 95% CI | instruction_loose | instruction_strict | prompt_loose | Trunc. | Tokens/req |
|---|---|---|---|---|---|---|---|---|---|
| qwen3.5-4b | 3 | 300 | 57.7 ± 0.5 | [52.9, 62.3] | 61.3 | 59.0 | 60.3 | 14.3 | 11251 |
| qwen3.5-9b | 3 | 300 | 61.8 ± 1.3 | [57.1, 66.3] | 66.0 | 63.6 | 64.4 | 11.6 | 10545 |
| qwen3.6-35b-a3b | 3 | 300 | 62.8 ± 1.1 | [58.0, 67.4] | 67.8 | 64.6 | 66.4 | 6.3 | 7751 |
| sage-a1.5-bf16 | 3 | 300 | 76.7 ± 1.3 | [72.6, 80.6] | 79.7 | 77.3 | 79.3 | 6.0 | 10227 |

Paired difference against `sage-a1.5-bf16` on items both models answered:

| Model | Metric | Diff | 95% CI | p | Items |
|---|---|---|---|---|---|
| qwen3.5-4b | prompt_strict | -19.0 | [-22.9, -15.0] | 0.000 | 300 |
| qwen3.5-4b | instruction_loose | -18.3 | [-22.2, -14.5] | 0.000 | 300 |
| qwen3.5-4b | instruction_strict | -18.3 | [-22.3, -14.4] | 0.000 | 300 |
| qwen3.5-4b | prompt_loose | -19.0 | [-22.9, -15.2] | 0.000 | 300 |
| qwen3.5-9b | prompt_strict | -14.9 | [-18.7, -11.2] | 0.000 | 300 |
| qwen3.5-9b | instruction_loose | -13.7 | [-17.2, -10.2] | 0.000 | 300 |
| qwen3.5-9b | instruction_strict | -13.8 | [-17.3, -10.2] | 0.000 | 300 |
| qwen3.5-9b | prompt_loose | -14.9 | [-18.4, -11.4] | 0.000 | 300 |
| qwen3.6-35b-a3b | prompt_strict | -13.9 | [-17.4, -10.3] | 0.000 | 300 |
| qwen3.6-35b-a3b | instruction_loose | -11.8 | [-15.3, -8.3] | 0.000 | 300 |
| qwen3.6-35b-a3b | instruction_strict | -12.7 | [-16.3, -9.2] | 0.000 | 300 |
| qwen3.6-35b-a3b | prompt_loose | -12.9 | [-16.3, -9.4] | 0.000 | 300 |

## scicode

Primary metric: `subproblem`

| Model | Seeds | Items | subproblem (seeds) | 95% CI | main_problem | Trunc. | Tokens/req |
|---|---|---|---|---|---|---|---|
| qwen3.5-4b | 3 | 65 | 17.5 ± 1.1 | [13.0, 22.1] | 0.5 | 0.0 | 8982 |
| qwen3.5-9b | 3 | 65 | 20.0 ± 0.9 | [14.8, 25.6] | 2.1 | 0.1 | 6196 |
| qwen3.6-35b-a3b | 3 | 65 | 27.9 ± 1.2 | [21.9, 34.0] | 4.1 | 0.3 | 4695 |
| sage-a1.5-bf16 | 3 | 65 | 30.4 ± 0.3 | [24.3, 36.7] | 5.1 | 4.6 | 16782 |

Paired difference against `sage-a1.5-bf16` on items both models answered:

| Model | Metric | Diff | 95% CI | p | Items |
|---|---|---|---|---|---|
| qwen3.5-4b | subproblem | -13.0 | [-17.0, -9.2] | 0.000 | 65 |
| qwen3.5-4b | main_problem | -4.6 | [-9.2, -0.5] | 0.031 | 65 |
| qwen3.5-9b | subproblem | -10.4 | [-14.7, -6.5] | 0.000 | 65 |
| qwen3.5-9b | main_problem | -3.1 | [-7.7, +0.5] | 0.131 | 65 |
| qwen3.6-35b-a3b | subproblem | -2.5 | [-4.7, -0.5] | 0.016 | 65 |
| qwen3.6-35b-a3b | main_problem | -1.0 | [-3.1, +1.0] | 0.433 | 65 |
