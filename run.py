#!/usr/bin/env python3
"""Train and evaluate a LoRA adapter for text to SQL, with one command.

    python run.py

Everything it produces lands in results/: training log, adapter weights,
predictions, metrics as JSON, the eval table and the plots. The run is
resumable, so if it stops part way, run the same command again and it
continues from where it was.
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))

import data as data_mod
import evaluate as eval_mod
import report as report_mod
import train as train_mod


def say_factory(log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def say(message):
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    return say


def detect(choice):
    available = torch.cuda.is_available()
    if choice == "cuda" and not available:
        raise SystemExit("CUDA was requested but PyTorch cannot see a GPU.\n"
                         "Run with --device cpu, or read SETUP.md for the CUDA check.")
    if choice in ("auto", "cuda") and available:
        props = torch.cuda.get_device_properties(0)
        return "cuda", round(props.total_memory / 1024 ** 3, 1), props.name
    return "cpu", 0.0, "cpu"


def make_plan(device, vram, quick):
    """Pick the training budget from the hardware.

    The GPU plans are sized by measured memory use of a 0.5B model in bf16 plus
    LoRA activations, with room to spare on the smallest card. The CPU plan is
    what fits a single core in a couple of hours.
    """
    if device == "cuda":
        if vram <= 4.5:
            plan = dict(train_size=4000, dev_size=300, test_size=400, hard_size=200, epochs=2,
                        batch_size=4, grad_accum=4, max_len=320, eval_batch=8)
        elif vram <= 6.5:
            plan = dict(train_size=6000, dev_size=300, test_size=400, hard_size=200, epochs=2,
                        batch_size=8, grad_accum=2, max_len=384, eval_batch=16)
        else:
            plan = dict(train_size=8000, dev_size=400, test_size=500, hard_size=250, epochs=2,
                        batch_size=16, grad_accum=1, max_len=384, eval_batch=32)
        plan.update(lr=5e-4, checkpoint_every=100)
    else:
        plan = dict(train_size=200, dev_size=50, test_size=120, hard_size=120, epochs=1,
                    batch_size=1, grad_accum=1, max_len=256, eval_batch=4,
                    lr=1e-3, checkpoint_every=10)
    if quick:
        plan.update(train_size=60, dev_size=20, test_size=30, hard_size=20, epochs=1,
                    batch_size=2, grad_accum=1, max_len=256, eval_batch=2,
                    checkpoint_every=10)
    return plan


def train_seconds(log_path):
    """Total training compute time from the log.

    Each line records the elapsed seconds of the process that wrote it, so a run
    that was stopped and resumed shows a reset. Summing the positive jumps
    reconstructs the total.
    """
    if not os.path.exists(log_path):
        return 0
    total = 0.0
    previous = 0.0
    with open(log_path) as f:
        for line in f:
            if not line.strip():
                continue
            seconds = json.loads(line)["seconds"]
            total += seconds - previous if seconds >= previous else seconds
            previous = seconds
    return round(total, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline works")
    ap.add_argument("--train-size", type=int, default=0)
    ap.add_argument("--test-size", type=int, default=0)
    args = ap.parse_args()

    device, vram, gpu_name = detect(args.device)
    plan = make_plan(device, vram, args.quick)
    if args.train_size:
        plan["train_size"] = args.train_size
    if args.test_size:
        plan["test_size"] = args.test_size

    if device == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif device == "cuda":
        dtype = torch.float32
    else:
        dtype = torch.bfloat16
        torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))

    cfg = argparse.Namespace(
        device=device, dtype=dtype, model_name=args.model, seed=args.seed,
        rank=16, alpha=32, dropout=0.05, max_new_tokens=48,
        **plan)

    results = args.results_dir
    os.makedirs(results, exist_ok=True)
    say = say_factory(os.path.join(results, "run.log"))

    say("=" * 68)
    say(f"device {device}" + (f" ({gpu_name}, {vram} GB)" if device == "cuda" else " (CPU fallback)"))
    say(f"model {cfg.model_name} in {str(dtype).replace('torch.', '')}")
    say(f"train {cfg.train_size} examples, {cfg.epochs} epochs, batch {cfg.batch_size} x accum {cfg.grad_accum}")
    say(f"test {cfg.test_size} held out examples, LoRA rank {cfg.rank}, lr {cfg.lr}")
    say("=" * 68)

    t0 = time.time()
    splits = data_mod.make_splits(cfg, os.path.join(results, "data"), say=say)
    params = train_mod.train(cfg, splits["train"], os.path.join(results, "adapter"),
                             os.path.join(results, "train_log.jsonl"), say=say)

    def run_eval(split_name):
        base = eval_mod.evaluate(cfg, splits[split_name], None,
                                 os.path.join(results, f"preds_base_{split_name}.jsonl"), say=say)
        tuned = eval_mod.evaluate(cfg, splits[split_name], os.path.join(results, "adapter"),
                                  os.path.join(results, f"preds_tuned_{split_name}.jsonl"), say=say)
        b = report_mod.score(base)
        t = report_mod.score(tuned)
        return {"base": b, "tuned": t,
                "delta_execution_accuracy": round(t["execution_accuracy"] - b["execution_accuracy"], 4)}

    metrics = {"hard": run_eval("hard"), "full": run_eval("test")}

    cores = torch.get_num_threads()
    hardware = (f"{gpu_name}, {vram} GB" if device == "cuda"
                else f"{cores} CPU core{'' if cores == 1 else 's'}, no GPU")
    config = {
        "device": device, "gpu": gpu_name, "vram_gb": vram, "hardware": hardware,
        "model": cfg.model_name, "license": "Apache 2.0",
        "dtype": str(dtype).replace("torch.", ""),
        "lora": {"rank": cfg.rank, "alpha": cfg.alpha, "dropout": cfg.dropout,
                 "targets": ["q_proj", "k_proj", "v_proj", "o_proj"]},
        "training": {"train_size": cfg.train_size, "dev_size": cfg.dev_size, "epochs": cfg.epochs,
                     "batch_size": cfg.batch_size, "grad_accum": cfg.grad_accum,
                     "max_len": cfg.max_len, "lr": cfg.lr, "seed": cfg.seed},
        "decoding": {"strategy": "greedy", "max_new_tokens": cfg.max_new_tokens},
        "splits": {"hard": len(splits["hard"]), "test": len(splits["test"])},
        "trainable_params": params["trainable_params"], "total_params": params["total_params"],
        "train_seconds": train_seconds(os.path.join(results, "train_log.jsonl")),
        "versions": {"torch": torch.__version__,
                     "transformers": __import__("transformers").__version__,
                     "peft": __import__("peft").__version__},
        "quick": args.quick,
    }
    meta = dict(config)
    meta["max_new_tokens"] = cfg.max_new_tokens

    with open(os.path.join(results, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    with open(os.path.join(results, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    report_mod.write_table(metrics, os.path.join(results, "eval_table.md"), meta)
    report_mod.write_plots(metrics, os.path.join(results, "train_log.jsonl"),
                           os.path.join(results, "plots"))
    examples = report_mod.example_pairs(os.path.join(results, "preds_base_hard.jsonl"),
                                        os.path.join(results, "preds_tuned_hard.jsonl"))
    report_mod.write_report(metrics, meta, os.path.join(HERE, "REPORT.md"), examples)

    say("=" * 68)
    for key, name in (("hard", "hard split"), ("full", "full split")):
        m = metrics[key]
        say(f"{name}: base {m['base']['execution_accuracy']*100:.1f}% -> "
            f"fine-tuned {m['tuned']['execution_accuracy']*100:.1f}% "
            f"({m['delta_execution_accuracy']*100:+.1f} points, n={m['base']['n']})")
    say(f"artifacts in {results}/: metrics.json, eval_table.md, plots/, predictions for both splits")
    say(f"total wall time {(time.time()-t0)/60:.1f} min")
    say("=" * 68)
    print("\n" + open(os.path.join(results, "eval_table.md")).read())


if __name__ == "__main__":
    main()
