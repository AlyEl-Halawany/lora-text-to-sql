# Evaluation

Base model: `Qwen/Qwen2.5-0.5B-Instruct`. Greedy decoding, max 48 new tokens,
same prompt template for both models (`scripts/common.py`).

## Hard split

120 held out examples that need at least two SQL features:
a filter plus an aggregate, an ordering or a join, or two of those. Never trained on.

| Model | Execution accuracy | 95% CI | Valid SQL | Exact match |
| --- | --- | --- | --- | --- |
| Base | 51.7% | [42.5, 60.0] | 85.0% | 15.0% |
| Fine-tuned | 73.3% | [65.8, 80.8] | 95.0% | 38.3% |

Change in execution accuracy: +21.7 points.

## Full test split

120 held out examples drawn without any difficulty filter,
so mostly single condition lookups. Never trained on.

| Model | Execution accuracy | 95% CI | Valid SQL | Exact match |
| --- | --- | --- | --- | --- |
| Base | 80.0% | [72.5, 86.7] | 88.3% | 35.8% |
| Fine-tuned | 81.7% | [75.0, 88.3] | 94.2% | 58.3% |

Change in execution accuracy: +1.7 points.

## By difficulty band, full test split

The band counts SQL features in the gold query (WHERE, GROUP BY, JOIN, ORDER BY, an
aggregate, DISTINCT). Higher bands are harder.

| Band | Examples | Base | Fine-tuned |
| --- | --- | --- | --- |
| 0 | 1 | 100.0% | 100.0% |
| 1 | 92 | 85.9% | 84.8% |
| 2 | 26 | 57.7% | 69.2% |
| 3 | 1 | 100.0% | 100.0% |

Execution accuracy counts a prediction correct when its query runs and returns the same
rows as the gold query on the same database. Row order only counts when the gold query
has ORDER BY. Valid SQL is the share of predictions that ran at all. Exact match is a
loose string comparison and is reported only for context.
