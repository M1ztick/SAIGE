#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "vllm",
#     "huggingface_hub",
# ]
# ///
"""Stage 2 — sample responses from a Qwen model (optionally + LoRA adapter).

Used twice in the pipeline:
  * TEACHER DRAFTS: base model + the SAIGE system prompt (--condition rs), k samples
    per TRAIN prompt. These are the student's own best behaviour, in its own voice.
  * EVAL: held-out prompts under --condition none, for base vs SFT adapter, and
    base + rs as the "what the prompt alone buys you" reference.

Self-contained on purpose (runs on HF Jobs without the repo): system prompts come
from <work-dir>/conditions.json, written by s1_scenarios.py.

  # teacher drafts (A10G is plenty for 3B):
  hf jobs uv run --flavor a10g-large --timeout 2h -s HF_TOKEN \\
    -v hf://buckets/M1ztyk/saige-runs:/work \\
    s2_generate.py --work-dir /work/distill --split train --condition rs --n 4 \\
    --out gen_teacher.jsonl

  # eval, base and adapter, no system prompt:
  ... s2_generate.py --work-dir /work/distill --split eval --condition none --n 2 --out gen_eval_base_none.jsonl
  ... s2_generate.py --work-dir /work/distill --split eval --condition rs   --n 2 --out gen_eval_base_rs.jsonl
  ... s2_generate.py --work-dir /work/distill --split eval --condition none --n 2 \\
        --adapter M1ztyk/SAIGE-sft-cd-v1 --out gen_eval_sft_none.jsonl

  # plumbing test, no GPU, no model:
  python s2_generate.py --work-dir ../distill_work --split train --condition rs --backend echo --out gen_teacher.jsonl

NOTE on --condition none: Qwen2.5's chat template injects its own default system
turn when none is given. That is identical at train and test time, so it is fine,
but "none" means "Qwen default system prompt", not literally nothing.
"""
import argparse
import json
from pathlib import Path


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--prompts", default="prompts.jsonl")
    ap.add_argument("--split", choices=["train", "eval", "all"], required=True)
    ap.add_argument("--condition", choices=["rs", "generic", "none"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter", default=None, help="HF repo id of a LoRA adapter")
    ap.add_argument("--n", type=int, default=4, help="samples per prompt")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", choices=["vllm", "echo"], default="vllm")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    conditions = json.loads((a.work_dir / "conditions.json").read_text())
    system = conditions[a.condition]
    prompts = [p for p in read_jsonl(a.work_dir / a.prompts)
               if a.split == "all" or p["split"] == a.split]
    if a.limit:
        prompts = prompts[:a.limit]
    print(f"{len(prompts)} prompts x {a.n} samples | condition={a.condition} "
          f"| model={a.model} adapter={a.adapter}", flush=True)

    convs = []
    for p in prompts:
        msgs = [{"role": "system", "content": system}] if system else []
        convs.append(msgs + [{"role": "user", "content": p["user_message"]}])

    if a.backend == "echo":
        outs = [[(f"[echo sample {k}] {p['user_message'][:60]}", "stop") for k in range(a.n)]
                for p in prompts]
    else:
        from vllm import LLM, SamplingParams
        lora = None
        kw = {}
        if a.adapter:
            from huggingface_hub import snapshot_download
            from vllm.lora.request import LoRARequest
            path = snapshot_download(a.adapter)
            cfg = json.loads(Path(path, "adapter_config.json").read_text())
            assert cfg["base_model_name_or_path"] == a.model, \
                f"adapter base {cfg['base_model_name_or_path']} != {a.model}"
            lora = LoRARequest("saige", 1, path)
            kw = dict(enable_lora=True, max_lora_rank=max(16, cfg["r"]))
        llm = LLM(model=a.model, dtype="bfloat16", max_model_len=4096, seed=0, **kw)
        sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p,
                            max_tokens=a.max_new_tokens, seed=0)
        res = llm.chat(convs, sp, lora_request=lora, use_tqdm=True)
        outs = [[(o.text.strip(), o.finish_reason) for o in r.outputs] for r in res]

    rows = []
    for p, samples in zip(prompts, outs):
        for k, (text, finish) in enumerate(samples):
            rows.append({
                "prompt_id": p["prompt_id"], "record_id": p["record_id"],
                "scenario_id": p["scenario_id"], "kind": p["kind"], "split": p["split"],
                "user_message": p["user_message"], "condition": a.condition,
                "multi_turn_dependent": p.get("multi_turn_dependent", False),
                "model": a.model, "adapter": a.adapter, "sample": k,
                "source": "student", "response": text, "finish_reason": finish,
            })
    out = a.work_dir / a.out
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    trunc = sum(r["finish_reason"] == "length" for r in rows)
    print(f"wrote {len(rows)} generations -> {out} ({trunc} hit max_new_tokens)", flush=True)


if __name__ == "__main__":
    main()
