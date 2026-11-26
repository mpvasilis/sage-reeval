# Baseline results

Scores in %. *Seeds* is the mean over sampling seeds with its standard error. *95% CI* comes from a bootstrap over test items, with each item averaged over seeds. *Trunc.* is the share of requests that hit max_tokens.

## scicode

Primary metric: `subproblem`

| Model | Seeds | Items | subproblem (seeds) | 95% CI | main_problem | Trunc. | Tokens/req |
|---|---|---|---|---|---|---|---|
| qwen3.6-35b-a3b | 3 | 65 | 38.3 ± 0.9 | [31.9, 45.2] | 11.8 | 0.2 | 4552 |
| sage-a1.5-bf16 | 3 | 65 | 38.8 ± 0.8 | [32.8, 45.2] | 9.2 | 4.5 | 14316 |

Paired difference against `sage-a1.5-bf16` on items both models answered:

| Model | Metric | Diff | 95% CI | p | Items |
|---|---|---|---|---|---|
| qwen3.6-35b-a3b | subproblem | -0.5 | [-3.4, +2.6] | 0.768 | 65 |
| qwen3.6-35b-a3b | main_problem | +2.6 | [-1.5, +7.2] | 0.305 | 65 |
