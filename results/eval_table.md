# Evaluation

Base model: `Qwen/Qwen2.5-0.5B-Instruct`. Test set: 120 held out examples, never trained on.
Decoding: greedy, max 48 new tokens, prompt template in `scripts/common.py`.

| Model | Execution accuracy | 95% CI | Valid SQL | Exact match |
| --- | --- | --- | --- | --- |
| Base | 80.0% | [72.5, 86.7] | 88.3% | 35.8% |
| Fine-tuned | 81.7% | [75.0, 88.3] | 94.2% | 58.3% |

Change in execution accuracy: +1.7 points.

Execution accuracy counts a prediction correct when its query runs and returns the same rows as the
gold query on the same database. Row order only counts when the gold query has ORDER BY.
Valid SQL is the share of predictions that ran at all. Exact match is a loose string comparison
and is reported only for context.

## By difficulty band

The band is the number of SQL features in the gold query (WHERE, GROUP BY, JOIN, ORDER BY, an
aggregate, DISTINCT). Higher bands are harder.

| Band | Examples | Base | Fine-tuned |
| --- | --- | --- | --- |
| 0 | 1 | 100.0% | 100.0% |
| 1 | 92 | 85.9% | 84.8% |
| 2 | 26 | 57.7% | 69.2% |
| 3 | 1 | 100.0% | 100.0% |
