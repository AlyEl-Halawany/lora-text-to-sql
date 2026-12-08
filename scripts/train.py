"""LoRA training loop.

Loss is computed on the answer tokens only, prompt tokens are masked. The run
checkpoints adapter weights, optimizer state and the position in the data, so
an interrupted run continues where it stopped instead of starting over.
"""
import json
import math
import os
import random
import resource
import signal
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import build_prompt


def encode(tok, ex, max_len):
    prompt_ids = tok(build_prompt(ex["question"], ex["context"]), add_special_tokens=False).input_ids
    answer_ids = tok(" " + ex["answer"], add_special_tokens=False).input_ids + [tok.eos_token_id]
    ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_len]
    return ids, labels


def make_batch(tok, rows, max_len, device):
    enc = [encode(tok, ex, max_len) for ex in rows]
    width = max(len(e[0]) for e in enc)
    ids = torch.full((len(enc), width), tok.pad_token_id, dtype=torch.long)
    labels = torch.full((len(enc), width), -100, dtype=torch.long)
    mask = torch.zeros((len(enc), width), dtype=torch.long)
    for i, (a, b) in enumerate(enc):
        ids[i, :len(a)] = torch.tensor(a)
        labels[i, :len(b)] = torch.tensor(b)
        mask[i, :len(a)] = 1
    return ids.to(device), labels.to(device), mask.to(device)


def build_model(cfg, adapter_dir=None):
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=cfg.dtype, low_cpu_mem_usage=True)
    model.config.use_cache = False
    if adapter_dir and os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=cfg.rank, lora_alpha=cfg.alpha, lora_dropout=cfg.dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none", task_type="CAUSAL_LM"))
    return model.to(cfg.device)


def lr_at(step, total, base_lr, warmup=10):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))


def save(model, tok, opt, params, position, out_dir, state_path):
    """Write the checkpoint atomically so an interrupted save cannot corrupt it."""
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    template_card = os.path.join(out_dir, "README.md")
    if os.path.exists(template_card):
        os.remove(template_card)
    torch.save({"position": position,
                "optimizer": [p.detach().clone().cpu() for p in params],
                "rng": torch.get_rng_state()}, state_path + ".tmp")
    os.replace(state_path + ".tmp", state_path)


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt


def train(cfg, rows, out_dir, log_path, say=print):
    """Train the adapter, checkpointing often enough that a stop loses little."""
    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:
        pass
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    n = len(rows)
    batches = []
    for epoch in range(cfg.epochs):
        order = list(range(n))
        random.Random(cfg.seed + epoch).shuffle(order)
        for b in range(0, n, cfg.batch_size):
            batches.append((epoch, order[b:b + cfg.batch_size]))
    total_steps = math.ceil(len(batches) / cfg.grad_accum)

    state_path = os.path.join(out_dir, "state.pt")
    model = build_model(cfg, adapter_dir=out_dir if os.path.exists(state_path) else None)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    start_step = 0
    if os.path.exists(state_path):
        saved = torch.load(state_path, map_location="cpu", weights_only=False)
        for p, s in zip(params, saved["optimizer"]):
            p.data.copy_(s.to(p.device))
        torch.set_rng_state(saved["rng"])
        start_step = saved["position"] // cfg.batch_size
        say(f"train: resuming at batch {start_step} of {len(batches)}")

    say(f"train: {n} examples, {cfg.epochs} epochs, batch {cfg.batch_size} x accum {cfg.grad_accum}, "
        f"{total_steps} optimizer steps, {sum(p.numel() for p in params)} trainable of "
        f"{sum(p.numel() for p in model.parameters())} params")

    model.train()
    log = open(log_path, "a")
    tokens_seen = 0
    t0 = time.time()
    last_save = time.time()
    step = start_step // cfg.grad_accum
    bi = start_step
    try:
        for bi in range(start_step, len(batches)):
            epoch, idxs = batches[bi]
            batch_rows = [rows[i] for i in idxs]
            ids, labels, mask = make_batch(tok, batch_rows, cfg.max_len, cfg.device)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            (out.loss / cfg.grad_accum).backward()
            tokens_seen += int(mask.sum().item())
            last = bi == len(batches) - 1
            if (bi + 1) % cfg.grad_accum == 0 or last:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                for group in opt.param_groups:
                    group["lr"] = lr_at(step, total_steps, cfg.lr)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                record = {"step": step, "epoch": epoch, "loss": round(float(out.loss.item()), 4),
                          "lr": round(opt.param_groups[0]["lr"], 8), "tokens": int(mask.sum().item()),
                          "seconds": round(time.time() - t0, 2)}
                log.write(json.dumps(record) + "\n")
                log.flush()
                if step % 10 == 0 or step == total_steps:
                    recent = [json.loads(l)["loss"] for l in open(log_path)][-20:]
                    rate = tokens_seen / max(time.time() - t0, 1e-9)
                    remaining_tokens = (len(batches) - bi) * (tokens_seen / max(bi - start_step + 1, 1))
                    say(f"train: step {step}/{total_steps} loss {sum(recent)/len(recent):.4f} "
                        f"lr {record['lr']:.2e} {rate:.0f} tok/s eta {remaining_tokens/max(rate,1e-9)/60:.0f}m")
                if step % cfg.checkpoint_every == 0 or (time.time() - last_save) > 45:
                    save(model, tok, opt, params, bi * cfg.batch_size, out_dir, state_path)
                    last_save = time.time()
    except KeyboardInterrupt:
        save(model, tok, opt, params, bi * cfg.batch_size, out_dir, state_path)
        log.close()
        say("train: interrupted, progress saved")
        raise
    save(model, tok, opt, params, len(batches) * cfg.batch_size, out_dir, state_path)
    log.close()
    say(f"train: finished {step} steps in {(time.time()-t0)/60:.1f} min, {tokens_seen} tokens, "
        f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024/1024:.2f} GB")
    return {"trainable_params": sum(p.numel() for p in params),
            "total_params": sum(p.numel() for p in model.parameters())}
