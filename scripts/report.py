"""Turn predictions into the numbers, the table and the plots in results/."""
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
        "execution_accuracy": round(sum(hits) / n, 4),
        "execution_accuracy_ci95": [round(boots[int(0.025 * resamples)], 4),
                                    round(boots[int(0.975 * resamples)], 4)],
        "valid_sql_rate": round(sum(valid) / n, 4),
        "exact_match": round(sum(exact) / n, 4),
        "by_band": {k: {"n": v["n"], "execution_accuracy": round(v["exec"] / v["n"], 4)}
                    for k, v in sorted(by_band.items())},
    }


def write_table(base, tuned, path, meta):
    def pct(x):
        return f"{x*100:.1f}%"

    def ci(m):
        lo, hi = m["execution_accuracy_ci95"]
        return f"[{lo*100:.1f}, {hi*100:.1f}]"

    lines = [
        "# Evaluation",
        "",
        f"Base model: `{meta.model_name}`. Test set: {base['n']} held out examples, never trained on.",
        f"Decoding: greedy, max {meta.max_new_tokens} new tokens, prompt template in `scripts/common.py`.",
        "",
        "| Model | Execution accuracy | 95% CI | Valid SQL | Exact match |",
        "| --- | --- | --- | --- | --- |",
        f"| Base | {pct(base['execution_accuracy'])} | {ci(base)} | {pct(base['valid_sql_rate'])} | {pct(base['exact_match'])} |",
        f"| Fine-tuned | {pct(tuned['execution_accuracy'])} | {ci(tuned)} | {pct(tuned['valid_sql_rate'])} | {pct(tuned['exact_match'])} |",
        "",
        f"Change in execution accuracy: {(tuned['execution_accuracy']-base['execution_accuracy'])*100:+.1f} points.",
        "",
        "Execution accuracy counts a prediction correct when its query runs and returns the same rows as the",
        "gold query on the same database. Row order only counts when the gold query has ORDER BY.",
        "Valid SQL is the share of predictions that ran at all. Exact match is a loose string comparison",
        "and is reported only for context.",
        "",
        "## By difficulty band",
        "",
        "The band is the number of SQL features in the gold query (WHERE, GROUP BY, JOIN, ORDER BY, an",
        "aggregate, DISTINCT). Higher bands are harder.",
        "",
        "| Band | Examples | Base | Fine-tuned |",
        "| --- | --- | --- | --- |",
    ]
    bands = sorted(set(base["by_band"]) | set(tuned["by_band"]), key=lambda x: int(x))
    for b in bands:
        nb = base["by_band"].get(b, {}).get("n", 0)
        bb = base["by_band"].get(b, {}).get("execution_accuracy", 0.0)
        tb = tuned["by_band"].get(b, {}).get("execution_accuracy", 0.0)
        lines.append(f"| {b} | {nb} | {pct(bb)} | {pct(tb)} |")
    lines.append("")
    open(path, "w").write("\n".join(lines))


def write_plots(base, tuned, train_log, out_dir):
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
                           "Training loss", steps, smooth, xlabel="optimizer step", ylabel="loss")
    svglite.bar_chart(os.path.join(out_dir, "base_vs_tuned.svg"),
                      "Execution accuracy on the held out test set",
                      ["execution accuracy", "valid SQL"],
                      [("base", [base["execution_accuracy"], base["valid_sql_rate"]], "#9aa0a6"),
                       ("fine-tuned", [tuned["execution_accuracy"], tuned["valid_sql_rate"]], "#1f77b4")],
                      ylabel="share of examples")
    bands = sorted(set(base["by_band"]) | set(tuned["by_band"]), key=lambda x: int(x))
    svglite.bar_chart(os.path.join(out_dir, "by_band.svg"),
                      "Execution accuracy by difficulty band",
                      [f"band {b} (n={base['by_band'].get(b, {}).get('n', 0)})" for b in bands],
                      [("base", [base["by_band"].get(b, {}).get("execution_accuracy", 0.0) for b in bands], "#9aa0a6"),
                       ("fine-tuned", [tuned["by_band"].get(b, {}).get("execution_accuracy", 0.0) for b in bands], "#1f77b4")],
                      ylabel="execution accuracy")
