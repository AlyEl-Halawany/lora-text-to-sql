# Report

## What this is

A LoRA fine-tune of `Qwen/Qwen2.5-0.5B-Instruct` on text to SQL, measured against the base
model on held out data with one metric: does the query return the right rows.

The interesting question is not whether a fine-tune can be made to look good on
average. It is where the gain lives. This dataset is mostly single condition
lookups, where the base model is already strong, so an average over everything
hides the part that changed. Both splits are reported for that reason.

## The metric

**Execution accuracy.** For each held out example the predicted query and the gold
query are both run against an in-memory SQLite database built from the schema in
that example. The prediction counts as correct when it runs and returns the same
rows as the gold query. Rows compare as a multiset. When the gold query has
`ORDER BY`, row order is part of the answer and rows compare as a sequence.

Two secondary numbers are reported because they explain the failures: **valid SQL
rate**, the share of predictions that executed at all, which separates syntax
failures from wrong answers, and **exact match**, a loose string comparison that
understates quality because two different queries can return the same rows.

## Splits

- **Hard split**, 120 examples. Drawn from the part of the pool used by nothing else,
  keeping only examples whose gold query needs at least two SQL features: a filter
  plus an aggregate, an ordering or a join, or two of those.
- **Full test split**, 120 examples drawn with no difficulty filter, so mostly
  single condition lookups. Also disjoint from training and from the hard split.
- **Training**, disjoint from both. Nothing in either split was ever trained on.

## What was trained

| | |
| --- | --- |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct`, Apache 2.0 |
| Method | LoRA, rank 16, alpha 32, dropout 0.05, on `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Trainable parameters | 2,162,688 of 496,195,456 |
| Precision | bfloat16 base weights |
| Optimizer | AdamW, lr 0.001, warmup then cosine decay, grad clip 1.0 |
| Loss | cross entropy on answer tokens only, prompt masked |
| Data | `b-mc2/sql-create-context`, filtered to rows whose gold SQL runs |
| Train / dev | 200 / 50 examples |
| Epochs | 1 |
| Decoding | greedy, max 48 new tokens |
| Training time | 26 minutes |
| Hardware | 1 CPU core, no GPU |

## Results

### Hard split, the headline

120 held out examples that need at least two SQL features.

| Model | Execution accuracy | 95% CI | Valid SQL | Exact match |
| --- | --- | --- | --- | --- |
| Base | 51.7% | [42.5, 60.0] | 85.0% | 15.0% |
| Fine-tuned | 73.3% | [65.8, 80.8] | 95.0% | 38.3% |

Change in execution accuracy: **+21.7 points**, which is 26 examples out of 120.

### Full test split

120 held out examples with no difficulty filter, so mostly single condition
lookups where the base model is already strong.

| Model | Execution accuracy | 95% CI | Valid SQL | Exact match |
| --- | --- | --- | --- | --- |
| Base | 80.0% | [72.5, 86.7] | 88.3% | 35.8% |
| Fine-tuned | 81.7% | [75.0, 88.3] | 94.2% | 58.3% |

Change in execution accuracy: **+1.7 points**, which is 2 examples out of 120.

### By difficulty band, full split

| Band | Examples | Base | Fine-tuned |
| --- | --- | --- | --- |
| 0 | 1 | 100.0% | 100.0% |
| 1 | 92 | 85.9% | 84.8% |
| 2 | 26 | 57.7% | 69.2% |
| 3 | 1 | 100.0% | 100.0% |

## Reading this honestly

**On the hard split the fine-tune is a clear improvement.** 62 correct out of 120 became 88 out of 120, +21.7 points, with intervals of [42.5, 60.0] and [65.8, 80.8].
**On the full split the average barely moves**, 96 to 98 out of 120, +1.7 points, which is 2 examples and sits inside the noise. That number is kept in this report rather than dropped because it is what
the average actually did, and because it is the point: the average is dominated by
easy examples that were never the problem.

Two secondary numbers say more about what changed than the accuracy did.
Invalid SQL went from 18 to 6 on the hard split (14 to 7 on the full split), so the fine-tune mostly
stopped producing queries that do not run at all.
Exact match went from 18 to 46 of 120 on the hard split (43 to 70 of 120 on the full split), which is a format
effect more than a reasoning effect: the tuned model writes the bare statement in the
shape the training data uses instead of wrapping it in markdown and backticks.

Inside the full split, band 1 (one feature, n=92) went from 85.9% to 84.8%, and band 2 (two features, n=26) went from 57.7% to 69.2%. The same pattern as the two splits: flat where
the task is easy, up where it is not.

Concrete examples from the hard split, taken from the predictions:

- Fixed. Question: Which Drawn has a Position of 2, and a Lost larger than 2?
  Gold: `SELECT MIN(drawn) FROM table_name_24 WHERE position = 2 AND lost > 2`
  Base wrote `SELECT `drawn` FROM `table_name_24` WHERE `position` = '2' AND `lost` > 2;`, it ran but returned different rows.
  The tuned model wrote `SELECT MIN(drawn) FROM table_name_24 WHERE position = "2" AND lost > 2;` and matched.
- Broken. Question: find the number of players whose points are lower than 30 in each position.
  Gold: `SELECT COUNT(*), POSITION FROM player WHERE points < 30 GROUP BY POSITION`
  Base matched with `SELECT POSITION, COUNT(*) AS num_players FROM player WHERE points < 30 GROUP BY POSITION;`.
  The tuned model wrote `SELECT COUNT(player.POSITION) FROM player WHERE points < 30;`, it ran but returned different rows.

## What I would change

1. **More training data.** The GPU plan uses 4000 to 8000 examples instead of 200. The
   hard split is where that should show up first.
2. **Several seeds.** One seed cannot separate a few points on splits this size. Three
   seeds with the same splits would turn this into a claim rather than an observation.
3. **Train on the hard distribution.** The training set is dominated by easy examples,
   which is exactly where the model already does well. Weighting it toward multi feature
   queries would spend the same budget where the headroom is.
4. **Rank 32 and the MLP projections.** Attention only LoRA at rank 16 is the conservative
   choice, and it may be the binding constraint on the harder queries.
5. **A few shot base prompt.** It would raise the base score and make the fine-tune's
   contribution harder to claim, which is why it is the honest baseline to report against.

## Limitations

- One dataset, one task, one seed. These numbers describe this task, not SQL in general.
  Multi table joins and nested subqueries are rare in this data, so the hard split is
  hard relative to this dataset and not hard in absolute terms.
- Execution accuracy is generous on small databases. A wrong query can return the right
  rows by luck, which inflates both models and compresses the gap.
- The hard split is 120 examples, so its interval is about plus or minus 9 points.
- The prompt is zero shot and identical for both models, which is the fair comparison
  but not the strongest possible baseline.
- Nothing here measures whether the model can explain a query, only whether the query it
  writes returns the right rows.

## Reproducing

```bash
python3 run.py
```

Writes `results/metrics.json`, `results/eval_table.md`, this report, the plots, the per
example predictions for both models on both splits, and the training log. The run resumes
if interrupted. `results/config.json` records the exact settings for the run above.
