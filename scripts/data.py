"""Build train, dev and test splits from sql-create-context.

Source: b-mc2/sql-create-context (CC BY 4.0), 78,577 rows of question, schema
and SQL. Filters keep only rows whose gold SQL actually runs on its own schema
and whose text stays short. Splits come from one shuffled pool with a fixed
seed, so they never overlap and are reproducible.
"""
import json
import os
import random

from common import run_sql

FEATURES = (" where ", " group ", " join ", " order ",
            "count(", "avg(", "max(", "min(", "sum(", " distinct ")


def band_of(sql):
    """Cheap difficulty proxy: how many SQL features the gold query uses."""
    s = " " + sql.lower() + " "
    return sum(1 for f in FEATURES if f in s)


def build_pool(max_words=40, say=print):
    from datasets import load_dataset
    say("data: downloading b-mc2/sql-create-context")
    ds = load_dataset("b-mc2/sql-create-context", split="train")
    seen = set()
    pool = []
    for row in ds:
        q = row["question"].strip()
        sql = row["answer"].strip()
        ctx = row["context"].strip()
        if not q or not sql or not ctx:
            continue
        if not sql.lower().startswith(("select", "with")):
            continue
        if len(q.split()) > max_words or len(sql.split()) > max_words:
            continue
        key = (q.lower(), sql.lower())
        if key in seen:
            continue
        rows, err = run_sql(ctx, sql)
        if err is not None:
            continue
        seen.add(key)
        pool.append({"question": q, "context": ctx, "answer": sql, "band": band_of(sql)})
    say(f"data: pool after filters {len(pool)} rows")
    return pool


def make_splits(cfg, out_dir, say=print):
    """Write train, dev and test jsonl files, reusing them when they exist."""
    os.makedirs(out_dir, exist_ok=True)
    marker = os.path.join(out_dir, "splits.json")
    sizes = {"train": cfg.train_size, "dev": cfg.dev_size, "test": cfg.test_size,
             "hard": cfg.hard_size}
    if os.path.exists(marker):
        with open(marker) as f:
            existing = json.load(f)
        if existing.get("sizes") == sizes and existing.get("seed") == cfg.seed:
            say(f"data: reusing splits in {out_dir} {sizes}")
            return {k: load(os.path.join(out_dir, k + ".jsonl")) for k in sizes}

    pool = build_pool(say=say)
    random.Random(cfg.seed).shuffle(pool)
    need = sum(sizes.values())
    if len(pool) < need:
        raise SystemExit(f"pool has {len(pool)} rows, need {need}. Lower the split sizes.")
    out = {}
    at = 0
    for name in ("train", "dev", "test"):
        out[name] = pool[at:at + sizes[name]]
        at += sizes[name]
        with open(os.path.join(out_dir, name + ".jsonl"), "w") as f:
            for r in out[name]:
                f.write(json.dumps(r) + "\n")

    # The hard split is drawn from what is left of the pool, so it overlaps
    # nothing above, and it keeps only examples with at least two SQL features:
    # a filter plus an aggregate, an ordering or a join, or two of those.
    hard = []
    for r in pool[at:]:
        if r["band"] >= 2:
            hard.append(r)
        if len(hard) == sizes["hard"]:
            break
    out["hard"] = hard
    with open(os.path.join(out_dir, "hard.jsonl"), "w") as f:
        for r in hard:
            f.write(json.dumps(r) + "\n")
    with open(marker, "w") as f:
        json.dump({"sizes": sizes, "seed": cfg.seed}, f)
    for name in ("train", "dev", "test", "hard"):
        bands = {}
        for r in out[name]:
            bands[r["band"]] = bands.get(r["band"], 0) + 1
        say(f"data: {name} {len(out[name])} rows, difficulty bands {dict(sorted(bands.items()))}")
    return out


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
