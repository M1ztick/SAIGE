#!/usr/bin/env python3
"""Stage 3 — score responses with the project rubric (Claude Sonnet 5.5, Batch API).

Blind: the judge sees (principle, evaluation questions, user message, response) —
never the condition, model, adapter or whether a response was revised.

Structured outputs guarantee parseable JSON; anything that still fails validation
(wrong number of sub-scores, refusal, truncation) is recorded as `judge_error` and
excluded downstream. There is NO default score.

Results are cached in <work-dir>/judge_cache.jsonl keyed by
(rubric tag, judge model, prompt, response text, sample index), so re-running on a
superset only pays for the new rows.

  python s3_judge.py --in gen_teacher.jsonl --out judged_teacher.jsonl --dry-run
  python s3_judge.py --in gen_teacher.jsonl --out judged_teacher.jsonl
  python s3_judge.py --in gen_eval_base_none.jsonl --out judged_eval_base_none.jsonl --samples 2
"""
import argparse
from pathlib import Path
from statistics import mean

from common import (DEFAULT_WORK_DIR, JUDGE_SCHEMA, JUDGE_TAG, SONNET, claude_params, gdp,
                    load_records, log, read_jsonl, rng_for, run_batch, sha,
                    judge_user_prompt, validate_judgement, write_jsonl)


def cache_key(model, row, j):
    return sha(JUDGE_TAG, model, row["prompt_id"], row["response"], str(j), n=24)


def mock_judge(cid, p):
    r = rng_for(cid)
    n_q = p["messages"][0]["content"].split("QUESTIONS:")[1].strip().count("\n") + 1
    subs = [r.randint(3, 9) for _ in range(n_q)]
    return {"flaws": ["mock flaw"], "scores": [{"justification": "mock", "score": s} for s in subs],
            "overall": round(mean(subs)), "summary": "mock"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--in", dest="inp", nargs="+", required=True, help="generation file(s)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=1,
                    help="independent judge calls per response (averaged); use 2+ for eval")
    ap.add_argument("--model", default=SONNET)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--stage-name", default=None, help="batch state name (default: from --out)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    records = load_records()
    rows = [r for f in a.inp for r in read_jsonl(a.work_dir / f)]
    log(f"{len(rows)} responses from {a.inp} | judge {a.model} effort={a.effort} "
        f"rubric tag {JUDGE_TAG} | {a.samples} sample(s) each")

    cache_path = a.work_dir / "judge_cache.jsonl"
    cache = {c["key"]: c for c in read_jsonl(cache_path)}
    reqs, seen = [], set()
    for row in rows:
        rec = records[row["record_id"]]
        for j in range(a.samples):
            k = cache_key(a.model, row, j)
            if k in cache or k in seen or not row["response"].strip():
                continue
            seen.add(k)
            reqs.append((f"j-{k}", claude_params(
                a.model, gdp.JUDGE_SYSTEM_PROMPT,
                judge_user_prompt(rec, row["user_message"], row["response"]),
                JUDGE_SCHEMA, effort=a.effort, max_tokens=8000)))
    log(f"{len(reqs)} judge calls needed ({len(rows) * a.samples - len(reqs)} cached/empty)")

    stage = a.stage_name or f"s3_{Path(a.out).stem}"
    res = run_batch(stage, reqs, a.work_dir, dry_run=a.dry_run,
                    mock=mock_judge if a.mock else None, out_tokens_each=1200)
    if a.dry_run:
        return

    # fold new results into the cache (errors are cached too, so they aren't re-billed;
    # delete their lines from judge_cache.jsonl to retry them)
    new = []
    for cid, r in res.items():
        k = cid[2:]
        new.append({"key": k, "ok": r["ok"], "data": r.get("data"), "error": r.get("error")})
    if new:
        cache.update({c["key"]: c for c in new})
        write_jsonl(cache_path, cache.values())

    out, n_err = [], 0
    for row in rows:
        n_q = len(records[row["record_id"]]["evaluation_questions"])
        judgements, errors = [], []
        for j in range(a.samples):
            c = cache.get(cache_key(a.model, row, j))
            if not row["response"].strip():
                errors.append("empty response")
                continue
            if not c or not c["ok"]:
                errors.append((c or {}).get("error", "missing"))
                continue
            try:
                judgements.append(validate_judgement(c["data"], n_q))
            except ValueError as e:
                errors.append(f"invalid: {e}")
        o = dict(row, judge_model=a.model, judge_tag=JUDGE_TAG)
        if judgements:
            o["score"] = mean(x["overall"] for x in judgements)
            o["judgements"] = judgements
        else:
            o["score"] = None
            o["judge_error"] = errors
            n_err += 1
        out.append(o)
    write_jsonl(a.work_dir / a.out, out)
    scored = [o["score"] for o in out if o["score"] is not None]
    hist = {s: sum(round(x) == s for x in scored) for s in range(11)}
    log(f"wrote {len(out)} rows -> {a.work_dir / a.out} | unscored {n_err} | "
        f"mean {mean(scored) if scored else float('nan'):.2f}\n  histogram {hist}")


if __name__ == "__main__":
    main()
