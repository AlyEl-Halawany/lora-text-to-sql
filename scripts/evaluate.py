"""Greedy generation plus execution accuracy scoring, in resumable batches.

Predictions are appended to a file as they are produced, so a run that stops
half way continues from the next unscore example instead of repeating work.
"""
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import build_prompt, execution_match, extract_sql, normalize_sql


def load(cfg, adapter_dir=None):
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=cfg.dtype, low_cpu_mem_usage=True)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
        model = model.merge_and_unload()
    model = model.to(cfg.device).eval()
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return model, tok


def read_done(preds_path):
    done = {}
    if os.path.exists(preds_path):
        with open(preds_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[r["i"]] = r
    return done


def evaluate(cfg, rows, adapter_dir, preds_path, say=print):
    done = read_done(preds_path)
    remaining = [i for i in range(len(rows)) if i not in done]
    label = "tuned" if adapter_dir else "base"
    say(f"eval {label}: {len(done)} of {len(rows)} already scored, {len(remaining)} to go")
    if remaining:
        model, tok = load(cfg, adapter_dir)
        with open(preds_path, "a") as f:
            for start in range(0, len(remaining), cfg.eval_batch):
                idxs = remaining[start:start + cfg.eval_batch]
                prompts = [build_prompt(rows[i]["question"], rows[i]["context"]) for i in idxs]
                enc = tok(prompts, return_tensors="pt", padding=True).to(cfg.device)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=cfg.max_new_tokens, do_sample=False,
                                         pad_token_id=tok.eos_token_id)
                gen = out[:, enc.input_ids.shape[1]:]
                for j, i in enumerate(idxs):
                    text = tok.decode(gen[j], skip_special_tokens=True)
                    pred_sql = extract_sql(text)
                    ex = rows[i]
                    matched, reason = execution_match(ex["context"], pred_sql, ex["answer"])
                    f.write(json.dumps({
                        "i": i,
                        "question": ex["question"],
                        "gold": ex["answer"],
                        "pred": pred_sql,
                        "raw": text.strip()[:300],
                        "matched": bool(matched),
                        "reason": reason,
                        "exact": normalize_sql(pred_sql) == normalize_sql(ex["answer"]),
                        "band": ex.get("band", -1),
                        "gen_tokens": int((gen[j] != tok.pad_token_id).sum().item()),
                    }) + "\n")
                    f.flush()
                say(f"eval {label}: {min(start + cfg.eval_batch, len(remaining))}/{len(remaining)} scored this run")
    return read_done(preds_path)
