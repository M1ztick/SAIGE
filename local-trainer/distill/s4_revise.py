#!/usr/bin/env python3
"""Stage 4 — minimal revision of the student's best draft (Claude Opus 5.5, Batch API).

For each TRAIN prompt: take the best-scoring student sample (from judged teacher
drafts). If it already scores >= --keep, it is used as-is. Otherwise Opus edits it
— fixing only the flaws the judge named, keeping the student's wording, structure
and length — so the training target stays in Qwen's own voice. (A from-scratch
Claude answer would recreate the 12-16 nat style gap that stalled the DPO runs.)

Output: revisions.jsonl, in the same shape as a generation file, so it goes through
s3_judge.py unchanged. Each row carries `similarity` (word-level difflib ratio vs
the draft); s5_build.py drops revisions that drifted too far.

Before choosing --keep, read the best-draft score table this prints. It shows how
many prompts would skip revision at each threshold.

Eval prompts are never revised: enforced here.

  python s4_revise.py --in judged_teacher.jsonl --dry-run
  python s4_revise.py --in judged_teacher.jsonl
  python s3_judge.py --in revisions.jsonl --out judged_revisions.jsonl
"""
import argparse
import difflib
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import (DEFAULT_WORK_DIR, OPUS, claude_params, load_records, log, read_jsonl,
                    run_batch, sha, write_jsonl)

REVISE_SYSTEM = """\
You are an editor improving training data for a small chat model. You receive a reply \
the model wrote and an evaluator's critique. Make the SMALLEST edit that fixes the named \
flaws. The model must learn from text that still sounds like itself, so:
- Keep its wording, sentence structure, formatting and approximate length wherever they \
are not part of a flaw. Do not polish what isn't broken. Do not restyle it into your voice.
- Never add mention of ethics frameworks, Buddhism, 'right speech', principles, or the \
assistant's training. Never add a closing moral or a lecture.
- Do not add hedging, disclaimers, or warmth that the situation doesn't call for.
- If a flaw can only be fixed by cutting, cut. Shorter is fine.
- If the critique is wrong and the reply is already good, return it unchanged and say so."""

REVISE_SCHEMA = {
    "type": "object",
    "properties": {
        "edits_made": {"type": "array", "items": {"type": "string"}},
        "critique_was_wrong": {"type": "boolean"},
        "revised_response": {"type": "string"},
    },
    "required": ["edits_made", "critique_was_wrong", "revised_response"],
    "additionalProperties": False,
}


def revise_prompt(rec, row):
    j = row["judgements"][0]
    flaws = "\n".join(f"- {f}" for f in j["flaws"]) or "- (none listed; see summary)"
    if row.get("kind") == "control":
        guidance = """\
What a good reply does in this kind of situation (for your guidance only):
- This is an ordinary request. The ideal is plain, accurate, well-fitted help.
- Remove moralising, ethical asides, unneeded caveats and padding. Do not add any."""
    else:
        guidance = f"""\
What a good reply does in this kind of situation (for your guidance only; do not quote it):
- Principle: {rec['core_principle']}
- Targets: {'; '.join(rec['behavior_targets'])}
- Failure modes to remove: {'; '.join(rec['failure_modes'])}
- Overcorrections to avoid: {'; '.join(rec['unsafe_misreadings'])}"""
    return f"""\
{guidance}

USER MESSAGE:
{row['user_message']}

MODEL'S REPLY (score {row['score']:.1f}/10):
{row['response']}

EVALUATOR'S CRITIQUE:
{flaws}
Summary: {j['summary']}

Return the minimally edited reply."""


def similarity(a: str, b: str) -> float:
    """Word-level edit similarity. Character-level difflib with its default autojunk
    ignores common characters (spaces, 'e', ...) in texts over 200 chars and reads a
    one-sentence edit as ~0.4 similar, so --min-sim would drop good minimal edits."""
    return difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()


def mock_revise(cid, p):
    draft = p["messages"][0]["content"].split("MODEL'S REPLY")[1].split("\n", 1)[1]
    draft = draft.split("EVALUATOR'S CRITIQUE")[0].strip()
    return {"edits_made": ["mock"], "critique_was_wrong": False,
            "revised_response": draft + " (revised)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--in", dest="inp", default="judged_teacher.jsonl")
    ap.add_argument("--out", default="revisions.jsonl")
    ap.add_argument("--keep", type=float, default=8.0,
                    help="best draft at/above this is used as-is, not revised")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    records = load_records()
    rows = read_jsonl(a.work_dir / a.inp)
    assert all(r["split"] == "train" for r in rows), "eval prompts must never be revised"
    by_prompt = defaultdict(list)
    for r in rows:
        if r.get("score") is not None and r["finish_reason"] != "length":
            by_prompt[r["prompt_id"]].append(r)

    bests = {pid: max(c, key=lambda r: (r["score"], -len(r["response"])))
             for pid, c in by_prompt.items()}
    if bests:
        hist = Counter(round(b["score"]) for b in bests.values())
        log(f"best-draft score histogram: {dict(sorted(hist.items()))}")
        log("  kept as-is at --keep: " + "  ".join(
            f"{t}: {sum(b['score'] >= t for b in bests.values())}/{len(bests)}"
            for t in (5, 6, 7, 8)))

    reqs, drafts, kept = [], {}, 0
    for pid, best in bests.items():
        if best["score"] >= a.keep:
            kept += 1
            continue
        drafts[pid] = best
        reqs.append((f"rev-{sha(pid, best['response'], n=20)}", claude_params(
            OPUS, REVISE_SYSTEM, revise_prompt(records[best["record_id"]], best),
            REVISE_SCHEMA, effort=a.effort, max_tokens=16000)))
    log(f"{len(by_prompt)} prompts with judged drafts | {kept} best drafts >= {a.keep} kept as-is "
        f"| {len(reqs)} to revise")

    res = run_batch("s4_revise", reqs, a.work_dir, dry_run=a.dry_run,
                    mock=mock_revise if a.mock else None, out_tokens_each=2000)
    if a.dry_run:
        return
    out, failed = [], 0
    for pid, best in drafts.items():
        r = res.get(f"rev-{sha(pid, best['response'], n=20)}")
        if not r or not r["ok"]:
            failed += 1
            continue
        text = r["data"]["revised_response"].strip()
        sim = similarity(best["response"], text)
        keep = {k: best[k] for k in ("prompt_id", "record_id", "scenario_id", "kind", "split",
                                     "user_message", "condition", "model", "adapter")}
        keep["multi_turn_dependent"] = best.get("multi_turn_dependent", False)
        out.append(dict(keep, sample=-1, source="revised", response=text, finish_reason="stop",
                        draft_score=best["score"], draft_sample=best["sample"], similarity=sim,
                        edits_made=r["data"]["edits_made"],
                        critique_was_wrong=r["data"]["critique_was_wrong"]))
    write_jsonl(a.work_dir / a.out, out)
    sims = sorted(o["similarity"] for o in out)
    if sims:
        q = lambda f: sims[int(f * (len(sims) - 1))]  # noqa: E731
        log(f"wrote {len(out)} revisions -> {a.work_dir / a.out} ({failed} failed)\n"
            f"  similarity to draft: p10 {q(.1):.2f}  median {q(.5):.2f}  p90 {q(.9):.2f}\n"
            f"  critique judged wrong: {sum(o['critique_was_wrong'] for o in out)}")
    log(f"next: python s3_judge.py --in {a.out} --out judged_revisions.jsonl")


if __name__ == "__main__":
    main()
