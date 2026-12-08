# Text to SQL with a LoRA fine-tune of Qwen2.5-0.5B

A small instruct model fine-tuned with LoRA to turn a natural language question
plus a database schema into a SQL query, scored by whether the query actually
returns the right rows.

- Base model: `Qwen/Qwen2.5-0.5B-Instruct` (Apache 2.0)
- Method: LoRA rank 16 on the attention projections, bf16 base weights
- Data: `b-mc2/sql-create-context` (CC BY 4.0), filtered to queries that run
- Metric: execution accuracy on a held out test split

## Results

Two held out splits, both disjoint from training, greedy decoding, same prompt
for both models.

### Hard split, the headline

120 examples whose gold query needs at least two SQL features: a filter plus an
aggregate, an ordering or a join, or two of those.

| Model | Execution accuracy | 95% CI | Valid SQL | Exact match |
| --- | --- | --- | --- | --- |
| Base `Qwen2.5-0.5B-Instruct` | 51.7% | [42.5, 60.0] | 85.0% | 15.0% |
| LoRA fine-tune | 73.3% | [65.8, 80.8] | 95.0% | 38.3% |

**+21.7 points**, 62 to 88 correct out of 120, and the confidence intervals do
not overlap. Invalid SQL drops from 18 to 6.

### Full test split

120 examples with no difficulty filter, so mostly single condition lookups.

| Model | Execution accuracy | 95% CI | Valid SQL | Exact match |
| --- | --- | --- | --- | --- |
| Base `Qwen2.5-0.5B-Instruct` | 80.0% | [72.5, 86.7] | 88.3% | 35.8% |
| LoRA fine-tune | 81.7% | [75.0, 88.3] | 94.2% | 58.3% |

**+1.7 points**, 96 to 98 out of 120, which is 2 examples and sits inside the
noise. It is reported because it is what the average actually did, and because
it is the point of the whole exercise: the average over this dataset is
dominated by easy examples that were never the problem. The base model is
already at 80% there because most questions are single condition lookups.

These numbers come from the CPU fallback plan, 200 training examples on one
core, which is the run I had hardware for. `run.py` on a GPU uses 4000 to 8000
examples and will produce its own numbers in `results/`. Full discussion,
including the by band breakdown, in [`REPORT.md`](REPORT.md).

## Run it

```bash
pip install -r requirements.txt
python3 run.py
```

One command trains and evaluates, then writes the training log, the adapter, the
predictions, `metrics.json`, the eval table and the plots into `results/`. It is
resumable: if it stops, run it again and it continues. Full instructions,
including what to do when CUDA is not detected, are in [SETUP.md](SETUP.md).

## Why this task

Text to SQL is a good test of a fine-tune because the output is checkable
without a human in the loop. A query either runs and returns the right rows or
it does not. That makes the comparison between the base model and the fine-tune
a measurement rather than an impression, and it makes the failure modes
concrete: wrong column, wrong filter, wrong aggregation, syntax that does not
parse.

The dataset is the other half of the choice. `sql-create-context` ships the
schema with every example, so each evaluation runs against a database built from
the schema in the example itself. No external database files, no server, and
every prediction is scored the same way.

## How it works

`run.py` does five things:

1. **Data.** Downloads the dataset, keeps rows whose gold query runs on its own
   schema, drops duplicates, then splits into train, dev and test from one
   shuffled pool with a fixed seed. The test split is never trained on.
2. **Training.** LoRA on `q_proj`, `k_proj`, `v_proj`, `o_proj`. Loss is
   computed on the answer tokens only, the prompt is masked. Cosine learning
   rate with a short warmup. Checkpoints the adapter, the optimizer state and
   the position in the data, so an interrupted run resumes.
3. **Evaluation.** The same prompt template, the same greedy decoding and the
   same scorer for the base model and for the base model plus the adapter. The
   adapter is merged into the base weights before scoring, so both models are
   measured as plain models with no adapter machinery in the path.
4. **Scoring.** Execution accuracy, valid SQL rate, exact match, a 95% bootstrap
   confidence interval, and a breakdown by how many SQL features the gold query
   uses.
5. **Artifacts.** `results/metrics.json`, `results/eval_table.md`,
   `results/plots/*.svg`, `results/config.json`, `results/run.log`, and the raw
   predictions for both models.

## The metric

**Execution accuracy** counts a prediction correct when the predicted query
runs on the example's database and returns the same rows as the gold query.
Rows compare as a multiset. When the gold query has `ORDER BY`, row order is part
of the answer and rows compare as a sequence.

Two secondary numbers are reported because they explain failures rather than
because they are the goal. **Valid SQL rate** is the share of predictions that
ran at all, which separates syntax failures from wrong answers. **Exact match**
is a loose string comparison and is only there for context: two queries can
return the same rows with completely different text, so exact match
understates quality and is not the headline.

## Configuration

The runner picks sizes from the hardware it finds, then prints the plan before
training.

| Device | Training rows | Epochs | Batch x accum | Max tokens |
| --- | --- | --- | --- | --- |
| GPU, 4 to 6 GB | 4000 | 2 | 4 x 4 | 320 |
| GPU, 6 to 8 GB | 6000 | 2 | 8 x 2 | 384 |
| GPU, 8 GB and up | 8000 | 2 | 16 x 1 | 384 |
| CPU | 200 | 1 | 1 x 1 | 256 |

Every plan also evaluates on a hard split of 200 examples (250 on the largest
tier, 120 on CPU), drawn from the part of the pool that training and the full
test split do not use.

The 0.5B model in bf16 needs about 1 GB for the weights, so the batch sizes
above are chosen for activation memory, not for the weights. The CPU row is
sized for one core, where training runs at about 13 tokens per second, so 200
rows and a 120 example test set is what fits in a reasonable sitting. If a card is
unusually tight on memory, lower `--train-size` and the batch size in
`make_plan` in `run.py`.

## Layout

```
run.py                 one command entry point
scripts/common.py      prompt template, SQL execution, scoring
scripts/data.py        download, filter and split the dataset
scripts/train.py       LoRA training loop with checkpoint and resume
scripts/evaluate.py    batched greedy generation and scoring
scripts/report.py      metrics, confidence interval, table, plots
scripts/svglite.py     dependency free SVG charts
results/               everything the run produces, including predictions
                       for both models on both splits
```

## Limitations

- One dataset, one task, one seed. The numbers describe this task, not SQL in
  general. Multi table joins and subqueries are rare in this data.
- The prompt is zero shot. A few shot prompt would likely raise both scores and
  make the fine-tune's contribution harder to see.
- Execution accuracy is generous when a database is small: a wrong query can
  return the same rows by luck. The by band breakdown is the honest read.
- Nothing here measures whether the model can explain a query, only whether the
  query it writes returns the right rows.

## License

Code and adapter: Apache 2.0, matching the base model's license. See
[LICENSE](LICENSE).

Data: `b-mc2/sql-create-context`, CC BY 4.0. Base model:
`Qwen/Qwen2.5-0.5B-Instruct`, Apache 2.0.
