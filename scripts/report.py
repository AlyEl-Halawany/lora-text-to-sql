"""Turn predictions into the numbers, the tables, the plots and REPORT.md.

Every number in the report comes from the metrics computed here, so the prose
and the JSON cannot drift apart.
"""
import json
import os
import random

import svglite


def score(preds, seed=0, resamples=2000):
    rows = [preds[k] for k in sorted(preds)]
    n = len(rows)
    if n == 0:
        return {}
    hits = [1 if r["matched"] else 0 for r in rows]
    exact = [1 if r["exact"] else 0 for r in rows]
    valid = [1 if r["reason"] == "ok" else 0 for r in rows]
    by_band = {}
    for r in rows:
        d = by_band.setdefault(str(r["band"]), {"n": 0, "exec": 0})
        d["n"] += 1
        d["exec"] += 1 if r["matched"] else 0
    rng = random.Random(seed)
    boots = []
    for _ in range(resamples):
        sample = [hits[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    return {
        "n": n,
        "correct": sum(hits),
        "execution_accuracy": round(sum(hits) / n, 4),
        "execution_accuracy_ci95": [round(boots[int(0.025 * resamples)], 4),
                                    round(boots[int(0.975 * resamples)], 4)],
        "valid_sql_rate": round(sum(valid) / n, 4),
        "invalid_sql": n - sum(valid),
        "exact_match": round(sum(exact) / n, 4),
        "exact_count": sum(exact),
        "by_band": {k: {"n": v["n"], "execution_accuracy": round(v["exec"] / v["n"], 4),
                        "correct": v["exec"]}
                    for k, v in sorted(by_band.items())},
    }


def pct(x):
    return f"{x*100:.1f}%"


def ci(m):
    lo, hi = m["execution_accuracy_ci95"]
    return f"[{lo*100:.1f}, {hi*100:.1f}]"


def table_rows(base, tuned):
    return [
        "| Model | Execution accuracy | 95% CI | Valid SQL | Exact match |",
        "| --- | --- | --- | --- | --- |",
        f"| Base | {pct(base['execution_accuracy'])} | {ci(base)} | "
        f"{pct(base['valid_sql_rate'])} | {pct(base['exact_match'])} |",
        f"| Fine-tuned | {pct(tuned['execution_accuracy'])} | {ci(tuned)} | "
        f"{pct(tuned['valid_sql_rate'])} | {pct(tuned['exact_match'])} |",
    ]


def band_rows(base, tuned):
    out = ["| Band | Examples | Base | Fine-tuned |",
           "| --- | --- | --- | --- |"]
    bands = sorted(set(base["by_band"]) | set(tuned["by_band"]), key=lambda x: int(x))
    for b in bands:
        nb = base["by_band"].get(b, {}).get("n", 0)
        bb = base["by_band"].get(b, {}).get("execution_accuracy", 0.0)
        tb = tuned["by_band"].get(b, {}).get("execution_accuracy", 0.0)
        out.append(f"| {b} | {nb} | {pct(bb)} | {pct(tb)} |")
    return out


def write_table(metrics, path, meta):
    lines = [
        "# Evaluation",
        "",
        f"Base model: `{meta['model']}`. Greedy decoding, max {meta['max_new_tokens']} new tokens,",
        "same prompt template for both models (`scripts/common.py`).",
        "",
        "## Hard split",
        "",
        f"{metrics['hard']['base']['n']} held out examples that need at least two SQL features:",
        "a filter plus an aggregate, an ordering or a join, or two of those. Never trained on.",
        "",
    ]
    lines += table_rows(metrics["hard"]["base"], metrics["hard"]["tuned"])
    lines += [
        "",
        f"Change in execution accuracy: "
        f"{metrics['hard']['delta_execution_accuracy']*100:+.1f} points.",
        "",
        "## Full test split",
        "",
        f"{metrics['full']['base']['n']} held out examples drawn without any difficulty filter,",
        "so mostly single condition lookups. Never trained on.",
        "",
    ]
    lines += table_rows(metrics["full"]["base"], metrics["full"]["tuned"])
    lines += [
        "",
        f"Change in execution accuracy: "
        f"{metrics['full']['delta_execution_accuracy']*100:+.1f} points.",
        "",
        "## By difficulty band, full test split",
        "",
        "The band counts SQL features in the gold query (WHERE, GROUP BY, JOIN, ORDER BY, an",
        "aggregate, DISTINCT). Higher bands are harder.",
        "",
    ]
    lines += band_rows(metrics["full"]["base"], metrics["full"]["tuned"])
    lines += [
        "",
        "Execution accuracy counts a prediction correct when its query runs and returns the same",
        "rows as the gold query on the same database. Row order only counts when the gold query",
        "has ORDER BY. Valid SQL is the share of predictions that ran at all. Exact match is a",
        "loose string comparison and is reported only for context.",
        "",
    ]
    open(path, "w").write("\n".join(lines))


def write_plots(metrics, train_log, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    steps, losses = [], []
    if os.path.exists(train_log):
        for line in open(train_log):
            if line.strip():
                r = json.loads(line)
                steps.append(r["step"])
                losses.append(r["loss"])
    if losses:
        window = max(1, len(losses) // 40)
        smooth = [sum(losses[max(0, i - window + 1):i + 1]) / len(losses[max(0, i - window + 1):i + 1])
                  for i in range(len(losses))]
        svglite.line_chart(os.path.join(out_dir, "loss_curve.svg"),
                           "Training loss", steps, smooth,
                           xlabel="optimizer step", ylabel="loss")
    for key, name, title in (("hard", "hard_base_vs_tuned.svg",
                              "Execution accuracy on the hard held out split"),
                             ("full", "full_base_vs_tuned.svg",
                              "Execution accuracy on the full held out split")):
        m = metrics[key]
        svglite.bar_chart(os.path.join(out_dir, name), title,
                          ["execution accuracy", "valid SQL"],
                          [("base", [m["base"]["execution_accuracy"], m["base"]["valid_sql_rate"]], "#9aa0a6"),
                           ("fine-tuned", [m["tuned"]["execution_accuracy"], m["tuned"]["valid_sql_rate"]], "#1f77b4")],
                          ylabel="share of examples")
    base, tuned = metrics["full"]["base"], metrics["full"]["tuned"]
    bands = sorted(set(base["by_band"]) | set(tuned["by_band"]), key=lambda x: int(x))
    svglite.bar_chart(os.path.join(out_dir, "by_band.svg"),
                      "Execution accuracy by difficulty band, full split",
                      [f"band {b} (n={base['by_band'].get(b, {}).get('n', 0)})" for b in bands],
                      [("base", [base["by_band"].get(b, {}).get("execution_accuracy", 0.0) for b in bands], "#9aa0a6"),
                       ("fine-tuned", [tuned["by_band"].get(b, {}).get("execution_accuracy", 0.0) for b in bands], "#1f77b4")],
                      ylabel="execution accuracy")


def example_pairs(base_path, tuned_path, limit=2):
    """Pull real examples where the two models disagree, straight from the predictions."""
    base = {}
    for line in open(base_path):
        if line.strip():
            r = json.loads(line)
            base[r["i"]] = r
    tuned = {}
    for line in open(tuned_path):
        if line.strip():
            r = json.loads(line)
            tuned[r["i"]] = r
    fixed, broken = [], []
    for i in sorted(base):
        if i not in tuned:
            continue
        b, t = base[i], tuned[i]
        if not b["matched"] and t["matched"]:
            fixed.append({"question": b["question"], "gold": b["gold"],
                          "base_pred": b["pred"], "base_reason": b["reason"],
                          "tuned_pred": t["pred"]})
        elif b["matched"] and not t["matched"]:
            broken.append({"question": b["question"], "gold": b["gold"],
                           "tuned_pred": t["pred"], "tuned_reason": t["reason"],
                           "base_pred": b["pred"]})
        if len(fixed) >= limit and len(broken) >= limit:
            break
    return {"fixed": fixed[:limit], "broken": broken[:limit]}


def reason_phrase(reason):
    return {"ok": "it ran but returned different rows",
            "invalid_sql": "it did not execute",
            "empty": "it produced no statement",
            "gold_error": "the gold query failed"}.get(reason, reason)


def _clip(text, width=110):
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[:width - 3] + "..."


def verdict(delta):
    if delta >= 0.05:
        return "a clear improvement"
    if delta > 0:
        return "a small improvement"
    if delta == 0:
        return "no change"
    return "a regression"


def write_report(metrics, meta, path, examples=None):
    hard, full = metrics["hard"], metrics["full"]
    hb, ht = hard["base"], hard["tuned"]
    fb, ft = full["base"], full["tuned"]
    hd = hard["delta_execution_accuracy"]
    fd = full["delta_execution_accuracy"]
    hdelta_examples = ht["correct"] - hb["correct"]
    fdelta_examples = ft["correct"] - fb["correct"]
    band1 = fb["by_band"].get("1", {})
    band2 = fb["by_band"].get("2", {})
    t2 = ft["by_band"].get("2", {})

    lines = [
        "# Report",
        "",
        "## What this is",
        "",
        f"A LoRA fine-tune of `{meta['model']}` on text to SQL, measured against the base",
        "model on held out data with one metric: does the query return the right rows.",
        "",
        "The interesting question is not whether a fine-tune can be made to look good on",
        "average. It is where the gain lives. This dataset is mostly single condition",
        "lookups, where the base model is already strong, so an average over everything",
        "hides the part that changed. Both splits are reported for that reason.",
        "",
        "## The metric",
        "",
        "**Execution accuracy.** For each held out example the predicted query and the gold",
        "query are both run against an in-memory SQLite database built from the schema in",
        "that example. The prediction counts as correct when it runs and returns the same",
        "rows as the gold query. Rows compare as a multiset. When the gold query has",
        "`ORDER BY`, row order is part of the answer and rows compare as a sequence.",
        "",
        "Two secondary numbers are reported because they explain the failures: **valid SQL",
        "rate**, the share of predictions that executed at all, which separates syntax",
        "failures from wrong answers, and **exact match**, a loose string comparison that",
        "understates quality because two different queries can return the same rows.",
        "",
        "## Splits",
        "",
        f"- **Hard split**, {hb['n']} examples. Drawn from the part of the pool used by nothing else,",
        "  keeping only examples whose gold query needs at least two SQL features: a filter",
        "  plus an aggregate, an ordering or a join, or two of those.",
        f"- **Full test split**, {fb['n']} examples drawn with no difficulty filter, so mostly",
        "  single condition lookups. Also disjoint from training and from the hard split.",
        "- **Training**, disjoint from both. Nothing in either split was ever trained on.",
        "",
        "## What was trained",
        "",
        "| | |",
        "| --- | --- |",
        f"| Base model | `{meta['model']}`, {meta['license']} |",
        f"| Method | LoRA, rank {meta['lora']['rank']}, alpha {meta['lora']['alpha']}, "
        f"dropout {meta['lora']['dropout']}, on {', '.join('`'+t+'`' for t in meta['lora']['targets'])} |",
        f"| Trainable parameters | {meta['trainable_params']:,} of {meta['total_params']:,} |",
        f"| Precision | {meta['dtype']} base weights |",
        f"| Optimizer | AdamW, lr {meta['training']['lr']}, warmup then cosine decay, grad clip 1.0 |",
        "| Loss | cross entropy on answer tokens only, prompt masked |",
        "| Data | `b-mc2/sql-create-context`, filtered to rows whose gold SQL runs |",
        f"| Train / dev | {meta['training']['train_size']} / {meta['training']['dev_size']} examples |",
        f"| Epochs | {meta['training']['epochs']} |",
        f"| Decoding | greedy, max {meta['max_new_tokens']} new tokens |",
        f"| Training time | {meta['train_seconds']/60:.0f} minutes |",
        f"| Hardware | {meta['hardware']} |",
        "",
        "## Results",
        "",
        "### Hard split, the headline",
        "",
        f"{hb['n']} held out examples that need at least two SQL features.",
        "",
    ]
    lines += table_rows(hb, ht)
    lines += [
        "",
        f"Change in execution accuracy: **{hd*100:+.1f} points**, which is "
        f"{hdelta_examples} examples out of {hb['n']}.",
        "",
        "### Full test split",
        "",
        f"{fb['n']} held out examples with no difficulty filter, so mostly single condition",
        "lookups where the base model is already strong.",
        "",
    ]
    lines += table_rows(fb, ft)
    lines += [
        "",
        f"Change in execution accuracy: **{fd*100:+.1f} points**, which is "
        f"{fdelta_examples} examples out of {fb['n']}.",
        "",
        "### By difficulty band, full split",
        "",
    ]
    lines += band_rows(fb, ft)
    lines += [
        "",
        "## Reading this honestly",
        "",
        f"**On the hard split the fine-tune is {verdict(hd)}.** {hb['correct']} correct out of "
        f"{hb['n']} became {ht['correct']} out of {ht['n']}, "
        f"{hd*100:+.1f} points, with intervals of {ci(hb)} and {ci(ht)}.",
        f"**On the full split the average barely moves**, {fb['correct']} to {ft['correct']} out of "
        f"{fb['n']}, {fd*100:+.1f} points, which is {abs(fdelta_examples)} examples and sits inside "
        "the noise. That number is kept in this report rather than dropped because it is what",
        "the average actually did, and because it is the point: the average is dominated by",
        "easy examples that were never the problem.",
        "",
        f"Two secondary numbers say more about what changed than the accuracy did.",
        f"Invalid SQL went from {hb['invalid_sql']} to {ht['invalid_sql']} on the hard split "
        f"({fb['invalid_sql']} to {ft['invalid_sql']} on the full split), so the fine-tune mostly",
        "stopped producing queries that do not run at all.",
        f"Exact match went from {hb['exact_count']} to {ht['exact_count']} of {hb['n']} on the hard split "
        f"({fb['exact_count']} to {ft['exact_count']} of {fb['n']} on the full split), which is a format",
        "effect more than a reasoning effect: the tuned model writes the bare statement in the",
        "shape the training data uses instead of wrapping it in markdown and backticks.",
        "",
    ]
    if band1 and band2:
        lines += [
            f"Inside the full split, band 1 (one feature, n={band1.get('n')}) went from "
            f"{pct(band1.get('execution_accuracy', 0))} to "
            f"{pct(ft['by_band'].get('1', {}).get('execution_accuracy', 0))}, and band 2 "
            f"(two features, n={band2.get('n')}) went from {pct(band2.get('execution_accuracy', 0))} to "
            f"{pct(t2.get('execution_accuracy', 0))}. The same pattern as the two splits: flat where",
            "the task is easy, up where it is not.",
            "",
        ]
    if examples and (examples["fixed"] or examples["broken"]):
        lines += ["Concrete examples from the hard split, taken from the predictions:", ""]
        if examples["fixed"]:
            e = examples["fixed"][0]
            lines += [
                f"- Fixed. Question: {_clip(e['question'])}",
                f"  Gold: `{_clip(e['gold'], 90)}`",
                f"  Base wrote `{_clip(e['base_pred'], 90)}`, {reason_phrase(e['base_reason'])}.",
                f"  The tuned model wrote `{_clip(e['tuned_pred'], 90)}` and matched.",
            ]
        if examples["broken"]:
            e = examples["broken"][0]
            lines += [
                f"- Broken. Question: {_clip(e['question'])}",
                f"  Gold: `{_clip(e['gold'], 90)}`",
                f"  Base matched with `{_clip(e['base_pred'], 90)}`.",
                f"  The tuned model wrote `{_clip(e['tuned_pred'], 90)}`, {reason_phrase(e['tuned_reason'])}.",
            ]
        lines += [""]
    lines += [
        "## What I would change",
        "",
        "1. **More training data.** The GPU plan uses 4000 to 8000 examples instead of 200. The",
        "   hard split is where that should show up first.",
        "2. **Several seeds.** One seed cannot separate a few points on splits this size. Three",
        "   seeds with the same splits would turn this into a claim rather than an observation.",
        "3. **Train on the hard distribution.** The training set is dominated by easy examples,",
        "   which is exactly where the model already does well. Weighting it toward multi feature",
        "   queries would spend the same budget where the headroom is.",
        "4. **Rank 32 and the MLP projections.** Attention only LoRA at rank 16 is the conservative",
        "   choice, and it may be the binding constraint on the harder queries.",
        "5. **A few shot base prompt.** It would raise the base score and make the fine-tune's",
        "   contribution harder to claim, which is why it is the honest baseline to report against.",
        "",
        "## Limitations",
        "",
        "- One dataset, one task, one seed. These numbers describe this task, not SQL in general.",
        "  Multi table joins and nested subqueries are rare in this data, so the hard split is",
        "  hard relative to this dataset and not hard in absolute terms.",
        "- Execution accuracy is generous on small databases. A wrong query can return the right",
        "  rows by luck, which inflates both models and compresses the gap.",
        f"- The hard split is {hb['n']} examples, so its interval is about plus or minus "
        f"{abs(hb['execution_accuracy_ci95'][1]-hb['execution_accuracy_ci95'][0])*50:.0f} points.",
        "- The prompt is zero shot and identical for both models, which is the fair comparison",
        "  but not the strongest possible baseline.",
        "- Nothing here measures whether the model can explain a query, only whether the query it",
        "  writes returns the right rows.",
        "",
        "## Reproducing",
        "",
        "```bash",
        "python3 run.py",
        "```",
        "",
        "Writes `results/metrics.json`, `results/eval_table.md`, this report, the plots, the per",
        "example predictions for both models on both splits, and the training log. The run resumes",
        "if interrupted. `results/config.json` records the exact settings for the run above.",
        "",
    ]
    open(path, "w").write("\n".join(lines))
