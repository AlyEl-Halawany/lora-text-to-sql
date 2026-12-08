# Report

## What this is

A LoRA fine-tune of `Qwen/Qwen2.5-0.5B-Instruct` on text to SQL, measured
against the base model on a held out split with one metric: does the query
return the right rows.

The point of the exercise is the measurement, not the number. A fine-tune that
beats the base model by two examples out of a hundred and is reported as a win
is worth less than a small honest result with the uncertainty attached.

## The metric

**Execution accuracy.** For each held out example, the predicted query and the
gold query are both run against an in-memory SQLite database built from the
schema in that example. The prediction counts as correct when it runs and
returns the same rows as the gold query. Rows compare as a multiset. When the
gold query has `ORDER BY`, row order is part of the answer and rows compare as a
sequence.

Two secondary numbers are reported because they explain the failures:

- **Valid SQL rate**, the share of predictions that executed at all. This
  separates syntax failures from wrong answers.
- **Exact match**, a loose string comparison. It understates quality because two
  different queries can return the same rows, so it is context and not the
  headline.

## What was trained

| | |
| --- | --- |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct`, Apache 2.0 |
| Method | LoRA, rank 16, alpha 32, dropout 0.05, on `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Trainable parameters | 2,162,688 of 496,195,456 |
| Precision | bf16 base weights |
| Optimizer | AdamW, lr 1e-3 with warmup and cosine decay, grad clip 1.0 |
| Loss | cross entropy on answer tokens only, prompt masked |
| Data | `b-mc2/sql-create-context`, filtered to rows whose gold SQL runs |
| Train / dev / test | 200 / 50 / 120 examples, disjoint, fixed seed |
| Epochs | 1 |
| Decoding | greedy, max 48 new tokens, same prompt for both models |
| Training time | 26 minutes |
| Hardware | 1 CPU core, 2 GB RAM, no GPU |

This is the CPU fallback plan in `run.py`, which is what I had available. The GPU
plan trains on 4000 to 8000 examples for 2 epochs, which is 20 to 40 times more
data. The numbers below are therefore a floor, not a ceiling, and they are the
numbers that came out of a real run of this repo, not an estimate.

## Results

Test set: 120 held out examples. Greedy decoding. Same prompt for both models.

| Model | Execution accuracy | 95% CI | Valid SQL | Exact match |
| --- | --- | --- | --- | --- |
| Base | 80.0% | [72.5, 86.7] | 88.3% | 35.8% |
| Fine-tuned | 81.7% | [75.0, 88.3] | 94.2% | 58.3% |

Change in execution accuracy: **+1.7 points**, which is 2 examples out of 120.

By difficulty band, where the band counts SQL features in the gold query:

| Band | Examples | Base | Fine-tuned |
| --- | --- | --- | --- |
| 0 | 1 | 100% | 100% |
| 1 | 92 | 85.9% | 84.8% |
| 2 | 26 | 57.7% | 69.2% |
| 3 | 1 | 100% | 100% |

## Reading this honestly

**The headline number is not a proven win.** 96 correct out of 120 became 98 out
of 120. The 95% confidence intervals overlap across almost their whole range. On
this test set, a difference of 2 examples is inside the noise, and calling it an
improvement without that caveat would be dishonest.

**The finer signals are more interesting than the headline.**

- Invalid SQL halved, from 14 predictions that did not execute down to 7. The
  base model likes to wrap queries in markdown fences, backtick every identifier,
  and invent joins. The fine-tune almost stopped doing that.
- Exact match went from 43 to 70 of 120. That is a format effect more than a
  reasoning effect: the tuned model writes the bare statement, in the shape the
  training data uses.
- On band 2, the harder slice with a filter plus an aggregate or an ordering,
  accuracy went from 57.7% to 69.2% (15 of 26 to 18 of 26). This is where the
  fine-tune earns its keep, and it is also where the sample is small.
- On band 1 it went slightly down, 85.9% to 84.8%. The fine-tune trades a little
  easy accuracy for the harder cases.

Concrete examples of each direction:

- Fixed: for "Name the sum of year for olimpija ljubljana with height less than
  2.04" the base model wrote ``SUM(year)`` with backticks and did not execute;
  the tuned model wrote ``SUM(year_born)``, the right column, and matched.
- Broken: for "What is the total for Chuquisaca?" the tuned model wrapped the
  column in ``SUM()``, turning a row lookup into an aggregate. It ran, it just
  returned the wrong thing.

So the honest summary is: with 200 training examples the adapter learns the
output convention reliably and helps on the harder slice, but it does not
uniformly improve, and the overall gain is within noise.

## What I would change

1. **More data, which the GPU plan already does.** 200 examples is enough to
   teach format and not enough to teach SQL. The GPU plan uses 4000 to 8000.
2. **Run several seeds.** One seed at 120 test examples cannot separate two
   points. Three seeds with the same split would turn this into a claim.
3. **Weight the data toward multi feature queries.** The dataset is dominated by
   single condition lookups, where the base model is already at 86%. The
   interesting headroom is in bands 2 and 3, which are 22% of the test set.
4. **Try rank 32 and include the MLP projections.** Attention only LoRA at rank
   16 is the conservative choice, and it may be the binding constraint on the
   harder queries.
5. **A few shot base prompt.** It would raise the base score and make the
   fine-tune's contribution harder to claim, which is exactly why it is the
   right baseline to report against.

## Limitations

- One dataset, one task, one seed. These numbers describe this task, not SQL in
  general. Multi table joins and nested subqueries are rare in this data.
- Execution accuracy is generous on small databases. A wrong query can return
  the right rows by luck, which inflates both models and compresses the gap.
- The test set is 120 examples, so the confidence interval is about plus or
  minus 7 points.
- The prompt is zero shot and the same for both models, which is the fair
  comparison but not the strongest possible baseline.
- Nothing here measures whether the model can explain a query, only whether the
  query it writes returns the right rows.

## Reproducing

```bash
python3 run.py
```

Writes `results/metrics.json`, `results/eval_table.md`, `results/plots/`, the
per example predictions for both models, and the training log. The run resumes
if interrupted. `results/config.json` records the exact settings and versions
for the run that produced the numbers above.
