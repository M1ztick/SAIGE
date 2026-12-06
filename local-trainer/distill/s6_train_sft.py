#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch==2.14.0",
#   "transformers==5.17.0",
#   "trl==1.13.0",
#   "datasets==5.0.1",
#   "peft==0.21.0",
#   "accelerate==1.15.0",
# ]
# ///
"""Stage 6 — LoRA SFT on the context-distilled set (Qwen2.5-3B-Instruct by default).

Data is TRL conversational prompt/completion format, so loss is on the assistant
reply only (completion_only_loss). No quantization: 3B in bf16 fits an A10G/L4.
(T4 has no bf16 — use a10g-large or better.)

Versions are pinned to the ones run7/run8 ran with on HF Jobs.

  hf jobs uv run --flavor a10g-large --timeout 3h -s HF_TOKEN \\
    -v hf://buckets/M1ztyk/saige-runs:/work \\
    s6_train_sft.py --work-dir /work/distill --hub-id M1ztyk/SAIGE-sft-cd-v1

  # plumbing test on CPU with a tiny random model, no push:
  SAIGE_MOCK=1 python s6_train_sft.py --work-dir ../distill_work

Why these hyperparameters (vs the DPO runs): LoRA needs ~10-20x the LR of a full
fine-tune; 5e-6 barely moved the adapter. r=32 on all projections, LR 1e-4,
2 epochs, effective batch 16. With ~2k examples that is ~250 optimizer steps.
"""
import argparse
import json
import math
import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MOCK = os.environ.get("SAIGE_MOCK", "0") == "1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--hub-id", default="M1ztyk/SAIGE-sft-cd-v1")
    ap.add_argument("--public", action="store_true", help="push as a public repo")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=2048)
    a = ap.parse_args()

    files = {"train": str(a.work_dir / "sft_train.jsonl"),
             "validation": str(a.work_dir / "sft_val.jsonl")}
    ds = load_dataset("json", data_files=files)
    train = ds["train"].select_columns(["prompt", "completion"])
    val = ds["validation"].select_columns(["prompt", "completion"])
    assert len(train) > 0 and len(val) > 0, (len(train), len(val))
    print(f"train {len(train)} | val {len(val)}", flush=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    if MOCK:
        from transformers import Qwen2Config
        cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=4096)
        model = AutoModelForCausalLM.from_config(cfg)
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                     attn_implementation="sdpa")

    out_dir = f"/tmp/{a.hub_id.split('/')[-1]}"
    steps_per_epoch = math.ceil(len(train) / (a.batch * a.grad_accum))
    total_steps = max(1, math.ceil(steps_per_epoch * a.epochs))
    args = SFTConfig(
        output_dir=out_dir,
        num_train_epochs=1 if MOCK else a.epochs,
        max_steps=2 if MOCK else -1,
        per_device_train_batch_size=2 if MOCK else a.batch,
        per_device_eval_batch_size=2 if MOCK else a.batch,
        gradient_accumulation_steps=1 if MOCK else a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(0.05 * total_steps)),
        max_length=a.max_length,
        completion_only_loss=True,
        packing=False,
        bf16=not MOCK,
        gradient_checkpointing=not MOCK,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=max(1, steps_per_epoch // 2),
        save_strategy="steps",
        save_steps=max(1, steps_per_epoch // 2),
        save_total_limit=2,
        load_best_model_at_end=not MOCK,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=42,
        push_to_hub=not MOCK,
        hub_model_id=a.hub_id,
        hub_private_repo=not a.public,
    )
    peft_cfg = LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = SFTTrainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                         processing_class=tok, peft_config=peft_cfg)
    print(f"planned optimizer steps ~{total_steps} | LR {a.lr} | LoRA r{a.rank}", flush=True)

    result = trainer.train()
    metrics = trainer.evaluate()
    print("FINAL_TRAIN", json.dumps(result.metrics), flush=True)
    print("FINAL_EVAL", json.dumps(metrics), flush=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "sft_metrics.json"), "w") as f:
        json.dump({"base_model": a.model, "n_train": len(train), "n_val": len(val),
                   "args": vars(a) | {"work_dir": str(a.work_dir)},
                   "train": result.metrics, "eval": metrics,
                   "best_checkpoint": trainer.state.best_model_checkpoint,
                   "log_history": trainer.state.log_history}, f, indent=2)
    if MOCK:
        print("MOCK OK", flush=True)
        return
    trainer.push_to_hub(commit_message="context-distillation SFT: best checkpoint by val loss")
    print(f"pushed https://huggingface.co/{a.hub_id}", flush=True)


if __name__ == "__main__":
    main()
