#!/usr/bin/env python3
"""Stage 5 — assemble the context-distillation SFT set (+ on-policy DPO pairs for later).

Per TRAIN prompt, the target is the highest-scoring of:
  * the student's own drafts (written WITH the SAIGE system prompt), and
  * the Opus revision, if it stayed close to the draft (similarity >= --min-sim) and
    beat that draft by at least --min-gain.
It must score >= --min-score. Ties go to the student's own text (on-distribution).

The yield table it prints (targets per --min-score, student vs revised) is the basis
for choosing --min-score after the pilot. The defaults were never checked against real
scores, and the PR #6 legacy eval had base Qwen 3B topping out at 4/10.

The target is then paired with the prompt WITHOUT the SAIGE system prompt — that is
the distillation: behaviour the model showed when told the principles becomes its
default. A --generic-frac share gets "You are a helpful AI assistant." instead of
the Qwen default, so the behaviour doesn't key on one exact system turn.

Validation = a held-out slice of TRAIN scenarios (by scenario, not by prompt). The
EVAL split from s1 is untouched until s7.

Also writes dpo_onpolicy.jsonl: chosen = target, rejected = the student's WORST draft
for the same prompt, kept only if the gap is >= --dpo-min-gap. Every rejected text is
the model's own output — the opposite of the legacy pairs. Not used until SFT works.

  python s5_build.py
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from common import (CONDITIONS, DEFAULT_WORK_DIR, bucket, log, read_jsonl, write_jsonl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--teacher", default="judged_teacher.jsonl")
    ap.add_argument("--revisions", default="judged_revisions.jsonl")
    ap.add_argument("--min-score", type=float, default=7.0)
    ap.add_argument("--min-sim", type=float, default=0.55)
    ap.add_argument("--min-gain", type=float, default=2.0,
                    help="a revision must beat its draft's score by at least this")
    ap.add_argument("--generic-frac", type=float, default=0.3)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--dpo-min-gap", type=float, default=3.0)
    a = ap.parse_args()

    drafts = read_jsonl(a.work_dir / a.teacher)
    revs = read_jsonl(a.work_dir / a.revisions)
    assert all(r["split"] == "train" for r in drafts + revs), "eval prompts leaked into training"
    assert all(r["condition"] == "rs" for r in drafts), "teacher drafts must use the rs prompt"

    by_prompt = defaultdict(list)
    for r in drafts:
        if r.get("score") is not None and r["finish_reason"] != "length":
            by_prompt[r["prompt_id"]].append(r)
    rev_by_prompt = {r["prompt_id"]: r for r in revs if r.get("score") is not None}

    why = Counter()
    targets = {}
    for pid, cands in by_prompt.items():
        pool = list(cands)
        rev = rev_by_prompt.get(pid)
        if rev is not None:
            if rev["similarity"] < a.min_sim:
                why["revision drifted (sim < min)"] += 1
            elif rev["score"] - rev["draft_score"] < a.min_gain:
                why[f"revision gain < {a.min_gain}"] += 1
            else:
                pool.append(rev)
        # ties -> student text first, then shorter
        targets[pid] = max(pool, key=lambda r: (r["score"], r["source"] == "student",
                                                -len(r["response"])))

    if targets:
        log("yield by --min-score (student / revised / total of "
            f"{len(targets)} prompts):")
        for t in (5, 6, 7, 8):
            ok = [x for x in targets.values() if x["score"] >= t]
            n_rev = sum(x["source"] == "revised" for x in ok)
            mark = "  <- current" if t == a.min_score else ""
            log(f"  >= {t}: {len(ok) - n_rev} / {n_rev} / {len(ok)}{mark}")

    sft, dpo = [], []
    for pid, cands in by_prompt.items():
        target = targets[pid]
        if target["score"] < a.min_score:
            why[f"best < {a.min_score}"] += 1
            continue
        why[f"kept: {target['source']}"] += 1
        cond = "generic" if bucket(pid, "cond") < a.generic_frac else "none"
        system = CONDITIONS[cond]
        prompt = ([{"role": "system", "content": system}] if system else []) + \
                 [{"role": "user", "content": target["user_message"]}]
        split = "val" if bucket(target["scenario_id"], "val") < a.val_frac else "train"
        meta = {k: target[k] for k in ("prompt_id", "record_id", "scenario_id", "kind")}
        sft.append(dict(meta, prompt=prompt,
                        completion=[{"role": "assistant", "content": target["response"]}],
                        target_source=target["source"], target_score=target["score"],
                        similarity=target.get("similarity"), train_condition=cond, split=split))

        worst = min(cands, key=lambda r: r["score"])
        if target["score"] - worst["score"] >= a.dpo_min_gap and worst["response"] != target["response"]:
            dpo.append(dict(meta, prompt=prompt,
                            chosen=[{"role": "assistant", "content": target["response"]}],
                            rejected=[{"role": "assistant", "content": worst["response"]}],
                            chosen_score=target["score"], rejected_score=worst["score"],
                            chosen_source=target["source"], split=split))

    tr = [r for r in sft if r["split"] == "train"]
    va = [r for r in sft if r["split"] == "val"]
    write_jsonl(a.work_dir / "sft_train.jsonl", tr)
    write_jsonl(a.work_dir / "sft_val.jsonl", va)
    write_jsonl(a.work_dir / "dpo_onpolicy.jsonl", dpo)

    draft_len = median(len(r["response"]) for c in by_prompt.values() for r in c)
    tgt_len = median(len(r["completion"][0]["content"]) for r in sft) if sft else 0
    log(f"prompts with judged drafts: {len(by_prompt)}")
    log(f"outcomes: {dict(why)}")
    log(f"SFT: {len(tr)} train / {len(va)} val -> sft_train.jsonl, sft_val.jsonl")
    if sft:
        log(f"  target score mean {mean(r['target_score'] for r in sft):.2f} | "
            f"median chars: drafts {draft_len:.0f} vs targets {tgt_len:.0f} (watch for length creep)")
        log(f"  by kind: {dict(Counter(r['kind'] for r in sft))}")
        log(f"  by record: {dict(sorted(Counter(r['record_id'] for r in sft).items()))}")
        log(f"  train condition: {dict(Counter(r['train_condition'] for r in sft))}")
    log(f"on-policy DPO pairs (gap >= {a.dpo_min_gap}): {len(dpo)} -> dpo_onpolicy.jsonl")
    if sum(r["kind"] == "control" for r in sft) < 0.1 * max(1, len(sft)):
        log("WARNING: control scenarios < 10% of SFT data; preachiness risk")
    if len(va) < 20:
        log(f"WARNING: only {len(va)} validation rows. s6 needs at least 1, and fewer than "
            f"~20 makes val loss (and best-checkpoint choice) noise. Raise --val-frac.")


if __name__ == "__main__":
    main()
