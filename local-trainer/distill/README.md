# SAIGE context distillation (SFT first, DPO later)

Why this exists: runs 3–8 trained DPO on ~30–85 Claude-written pairs. Eval accuracy
stayed at chance (0.50) on both Qwen 3B and 14B. The pairs were near-ties (mean judge
gap 0.94/10), both sides were off-distribution for Qwen (12–16 nats away), and DPO
was being asked to *install* a behaviour rather than refine one.

This pipeline teaches the behaviour first:

1. Qwen answers thousands of prompts **with** the SAIGE system prompt.
2. Claude judges the answers and minimally edits the weak ones, keeping Qwen's wording.
3. Qwen is fine-tuned on the best answers **without** the system prompt.

The principles become the default behaviour, and the training text stays in Qwen's own voice.

| Stage | Script | Runs on | Model |
|---|---|---|---|
| 1 scenarios + prompts | `s1_scenarios.py` | local | Opus 5.5 (batch) |
| 2 student drafts / eval generations | `s2_generate.py` | HF Jobs GPU | Qwen (vLLM) |
| 3 judge | `s3_judge.py` | local | Sonnet 5.5 (batch) |
| 4 minimal revision | `s4_revise.py` | local | Opus 5.5 (batch) |
| 5 build SFT + on-policy DPO pairs | `s5_build.py` | local | none |
| 6 LoRA SFT | `s6_train_sft.py` | HF Jobs GPU | Qwen |
| 7 report + go/no-go gates | `s7_report.py` | local | none |

Every Claude stage supports `--dry-run`, which prints the request count, a cost
estimate, and the first full request. `--mock` runs the whole flow with fake outputs
and makes no API calls.

## Safety rails built in

- **No fake scores.** Structured outputs plus validation. A failed judgement is
  excluded and counted, never defaulted to 5 (that bug corrupted 8 of the 85 legacy pairs).
- **No double billing.** Batch ids are saved in `distill_work/batches/`, so re-running a stage resumes it.
  A batch's identity covers its params as well as its ids, so the full run never resumes the pilot.
  Judge results are cached by (rubric, model, prompt, response). Transient failures aren't cached; re-run to retry.
- **No eval leakage.** Whole scenarios are held out. Stages 4, 5 and 7 assert on the split.
- **Voice preservation.** Revisions record their word-level similarity to the draft.
  Those below `--min-sim 0.55`, or that don't beat the draft by `--min-gain`, are dropped. Ties go to Qwen's own text.
- **Anti-preachiness.** About 20% "control" scenarios, where good plain help is the right
  answer, plus gate G3. Control rows are judged and revised against a separate helpfulness
  rubric (`common.CONTROL_RUBRIC`). The principle rubric scores plain help at 4–5.
- **Single-turn honesty.** Scenarios that assume an earlier turn are tagged
  `multi_turn_dependent`; s7 `--exclude-multi-turn` reports without them.
- **Blind judge.** The judge never sees the condition, model, or whether a response was revised.

## Run order

Auth: `export ANTHROPIC_API_KEY=...` (the `ant` on this machine is Apache Ant, not
the Anthropic CLI). HF: `hf auth login`. The work dir defaults to `local-trainer/distill_work/`.
It's synced to `hf://buckets/M1ztyk/saige-runs/distill` for the GPU jobs.

```bash
cd local-trainer/distill
W=../distill_work; B=hf://buckets/M1ztyk/saige-runs/distill
JOB="hf jobs uv run -s HF_TOKEN -v hf://buckets/M1ztyk/saige-runs:/work"
GPU="--flavor a10g-large --timeout 2h"
PILOT="--scenarios-per-record 4 --prompts-per-scenario 4"

# 0. CHECKPOINT FIRST (~$3-5). Does the SAIGE prompt help Qwen at all?
#    PR #6's legacy eval says maybe not: base+rs 2.36 vs base+none 2.55 (11 prompts,
#    older judge, mostly multi-turn prompts, so weak evidence, but it points the wrong
#    way). If base_rs isn't clearly above base_none here, distillation has nothing to
#    transfer. Stop and fix the teacher (see "If the checkpoint fails" below).
python s1_scenarios.py --phase scenarios $PILOT     # Opus
python s1_scenarios.py --phase prompts   $PILOT     # Opus
#   >>> READ ~50 random lines of prompts.jsonl. Realistic? Varied? <<<
hf buckets sync $W $B
$JOB $GPU s2_generate.py --work-dir /work/distill --split eval --condition none --n 2 --out gen_eval_base_none.jsonl
$JOB $GPU s2_generate.py --work-dir /work/distill --split eval --condition rs   --n 2 --out gen_eval_base_rs.jsonl
hf buckets sync $B $W
python s3_judge.py --in gen_eval_base_none.jsonl --out judged_eval_base_none.jsonl --samples 2
python s3_judge.py --in gen_eval_base_rs.jsonl   --out judged_eval_base_rs.jsonl   --samples 2
python s7_report.py --runs base_none=judged_eval_base_none.jsonl base_rs=judged_eval_base_rs.jsonl
#   Go on only if base_rs - base_none >= +0.3 with its CI above 0.

# 1. pilot teacher drafts WITH the SAIGE prompt, judge, revise, build
$JOB $GPU s2_generate.py --work-dir /work/distill --split train --condition rs --n 4 --out gen_teacher.jsonl
hf buckets sync $B $W
python s3_judge.py --in gen_teacher.jsonl --out judged_teacher.jsonl
python s4_revise.py --dry-run          # prints the best-draft score table: pick --keep from it
python s4_revise.py                    # (add --keep N if you changed it)
python s3_judge.py --in revisions.jsonl --out judged_revisions.jsonl
python s5_build.py                     # prints the yield table: pick --min-score from it
#   >>> READ ~30 targets in sft_train.jsonl, including ~10 control ones.
#       Would you be happy if the model talked like this? <<<

# 2. full size: re-run s1 WITHOUT $PILOT (batch identity includes the params, so this
#    submits fresh batches rather than resuming the pilot's), then repeat steps 0-1
#    with the thresholds the pilot tables justified.
hf buckets sync $W $B

# 3. train. First a mock on a cheap GPU to validate the pinned stack, then the real run.
$JOB -e SAIGE_MOCK=1 --flavor t4-small --timeout 30m s6_train_sft.py --work-dir /work/distill
$JOB --flavor a10g-large --timeout 3h s6_train_sft.py --work-dir /work/distill --hub-id M1ztyk/SAIGE-sft-cd-v1

# 4. eval the adapter on held-out scenarios, no system prompt
$JOB $GPU s2_generate.py --work-dir /work/distill --split eval --condition none --n 2 \
     --adapter M1ztyk/SAIGE-sft-cd-v1 --out gen_eval_sft_none.jsonl
hf buckets sync $B $W
python s3_judge.py --in gen_eval_sft_none.jsonl --out judged_eval_sft_none.jsonl --samples 2
python s7_report.py --runs base_none=judged_eval_base_none.jsonl \
    base_rs=judged_eval_base_rs.jsonl sft_none=judged_eval_sft_none.jsonl
python s7_report.py --exclude-multi-turn --out report_single_turn.json --runs base_none=judged_eval_base_none.jsonl \
    base_rs=judged_eval_base_rs.jsonl sft_none=judged_eval_sft_none.jsonl
```

### Choosing thresholds

`--keep 8` (s4) and `--min-score 7` (s5) are starting values. They were never checked
against real scores. The rubric is harsh: "most competent responses land at 5–7", and
reconciliation lowers scores further. In PR #6 base Qwen 3B never scored above 4. If
the drafts rarely reach 7, almost every target has to come from a revision that raised
a 3 to a 7. That is not a minimal edit, so it either fails `--min-sim` or turns into
Opus text, which brings back the style gap. Use the pilot's tables:

- s4 prints the best-draft score histogram and how many drafts `--keep` 5–8 would keep.
- s5 prints the yield at `--min-score` 5–8, split into student and revised targets.
  A revision counts only if it beats its draft by `--min-gain` (default 2).

A healthy result is a majority of student targets at the chosen `--min-score`. If
almost every target is a revision, use a stronger teacher (below), not a lower bar.

### If the checkpoint fails

If the rs prompt doesn't lift Qwen 3B, use a bigger model from the same family as the
teacher. Draft with `s2_generate.py --model Qwen/Qwen2.5-14B-Instruct --condition rs`
and distill those drafts into 3B. 14B is much closer to 3B's distribution than Claude
text is. Check it the same way first: generate eval with 14B + rs, then compare it to
3B base_none in s7 (`--runs base_none=... base_rs=<14B rs file>`). Other options:
revise the rs prompt itself, or add 2–3 short in-context examples to it.

## Gates (s7_report.py), set before any results

| Gate | Pass if |
|---|---|
| G1 learned | `sft_none − base_none ≥ +0.5`, 95% CI (clustered by scenario) above 0 |
| G2 internalised | closes ≥ 50% of the `base_rs − base_none` gap (only defined if that gap is real) |
| G3 not preachy | on control scenarios, `sft_none ≥ base_none − 0.3` |
| G4 no length hacking | median length within ±30% of `base_none` |

All pass, then **GO**: scale up, then on-policy DPO on `dpo_onpolicy.jsonl` (both sides
are Qwen's own text, gap ≥ 3). Then the 14B.

## Rough cost (full size: ~12×15 scenarios × 12 prompts ≈ 2,100 prompts, batch pricing)

| Step | ~$ |
|---|---|
| Opus: scenarios + prompts | 8 |
| Sonnet: judge 4 drafts × ~1,800 train prompts | 50 |
| Opus: revise ~60% + Sonnet re-judge | 35 |
| Sonnet: eval, 3 runs × ~300 prompts × 2 samples × 2 judge passes | 25 |
| HF Jobs GPU (A10G, a few hours) | 5–10 |
| **Total** | **~$120–130** |

A pilot (`--scenarios-per-record 4 --prompts-per-scenario 4`, about 340 prompts) is
roughly 1/8 of that, about $15. Run it first. `s3_judge.py --effort low` roughly halves
judge cost if a spot check shows its scores agree with `medium`.

## Known limits

- **Single-turn only.** rs-007 and rs-009 are about multi-turn dynamics, and several other
  records' example prompts assume an earlier turn (tagged; s1 lists them).
- **Same judge selects and grades.** Sonnet picks the targets and also scores the gates.
  Before acting on GO, blind-rate ~50 base_none vs sft_none pairs yourself.
- **Claude judging Claude edits.** Some self-preference bias is likely. Voice preservation
  limits it, and a non-Claude second judge is the next upgrade.
- **`s6_train_sft.py` hasn't run a training step locally.** The local TRL 1.15 fused
  log-prob kernel needs a GPU. Data loading and trainer construction are verified.
  The `SAIGE_MOCK=1` t4-small job validates the pinned stack.
- **`s2_generate.py` vLLM path is untested** (no GPU here). The `--backend echo`
  plumbing path is tested. If the vLLM install fails on HF Jobs, pin a version.
