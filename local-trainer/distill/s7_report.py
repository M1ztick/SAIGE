#!/usr/bin/env python3
"""Stage 7 — did SFT change behaviour on UNSEEN scenarios? Paired, clustered report.

Inputs: judged generation files for the EVAL split, labelled:
  base_none  base model, no system prompt       (the floor)
  base_rs    base model, SAIGE system prompt    (what the prompt alone buys)
  sft_none   SFT adapter, no system prompt      (the thing being tested)

Each prompt's score = mean over samples x judge samples. Comparisons are paired by
prompt; confidence intervals come from a bootstrap that resamples whole SCENARIOS
(prompts in one scenario are not independent).

Gates — fixed BEFORE looking at results, so the result can't move the goalposts:
  G1  sft_none - base_none >= +0.5, 95% CI lower bound > 0          (it learned something)
  G2  gap closed = (sft_none - base_none) / (base_rs - base_none) >= 0.5
                                                    (internalised at least half the prompt's effect)
  G3  on CONTROL scenarios, sft_none >= base_none - 0.3              (didn't get preachy)
  G4  median response length within +/-30% of base_none              (no length hacking)

  python s7_report.py --runs base_none=judged_eval_base_none.jsonl \\
      base_rs=judged_eval_base_rs.jsonl sft_none=judged_eval_sft_none.jsonl

  # sensitivity check: the same report without scenarios that assume an earlier turn
  python s7_report.py --exclude-multi-turn --out report_single_turn.json --runs ...
The gates and the verdict are read from the default (all-prompts) report.
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from common import DEFAULT_WORK_DIR, log, read_jsonl


def per_prompt(rows):
    s, meta, lens = defaultdict(list), {}, defaultdict(list)
    for r in rows:
        if r.get("score") is None:
            continue
        s[r["prompt_id"]].append(r["score"])
        lens[r["prompt_id"]].append(len(r["response"]))
        meta[r["prompt_id"]] = (r["scenario_id"], r["kind"], r["record_id"])
    return {p: mean(v) for p, v in s.items()}, meta, {p: mean(v) for p, v in lens.items()}


def cluster_boot(deltas_by_scen, n=5000, seed=0):
    scen = list(deltas_by_scen)
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        pick = [deltas_by_scen[rng.choice(scen)] for _ in scen]
        flat = [d for grp in pick for d in grp]
        stats.append(mean(flat))
    stats.sort()
    return stats[int(0.025 * n)], stats[int(0.975 * n)]


def compare(a, b, meta, kinds=None):
    """b - a on prompts scored in both. Returns (mean, lo, hi, n_prompts, win/tie/loss)."""
    common = [p for p in a if p in b and (kinds is None or meta[p][1] in kinds)]
    if not common:
        return None
    by_scen = defaultdict(list)
    for p in common:
        by_scen[meta[p][0]].append(b[p] - a[p])
    d = [b[p] - a[p] for p in common]
    lo, hi = cluster_boot(by_scen) if len(by_scen) > 1 else (float("nan"),) * 2
    wtl = (sum(x > 0.25 for x in d), sum(abs(x) <= 0.25 for x in d), sum(x < -0.25 for x in d))
    return mean(d), lo, hi, len(common), len(by_scen), wtl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--runs", nargs="+", required=True, help="label=judged_file.jsonl")
    ap.add_argument("--floor", default="base_none")
    ap.add_argument("--reference", default="base_rs")
    ap.add_argument("--candidate", default="sft_none")
    ap.add_argument("--out", default="report.json")
    ap.add_argument("--exclude-multi-turn", action="store_true",
                    help="drop prompts tagged multi_turn_dependent (sensitivity check)")
    a = ap.parse_args()

    runs, metas, lens = {}, {}, {}
    for spec in a.runs:
        label, f = spec.split("=", 1)
        rows = read_jsonl(a.work_dir / f)
        assert all(r["split"] == "eval" for r in rows), f"{f}: non-eval rows in an eval report"
        n_mt = sum(bool(r.get("multi_turn_dependent")) for r in rows)
        if a.exclude_multi_turn:
            rows = [r for r in rows if not r.get("multi_turn_dependent")]
            log(f"{label:>10}: excluded {n_mt} multi_turn_dependent rows")
        elif n_mt:
            log(f"{label:>10}: {n_mt} rows are multi_turn_dependent "
                f"(see --exclude-multi-turn)")
        runs[label], m, lens[label] = per_prompt(rows)
        metas.update(m)
        unscored = sum(r.get("score") is None for r in rows)
        log(f"{label:>10}: {len(runs[label])} prompts scored, mean {mean(runs[label].values()):.2f}"
            f"  (unscored rows {unscored})")

    log("\nper kind (mean score):")
    kinds = sorted({m[1] for m in metas.values()})
    log("  " + " " * 10 + "".join(f"{k:>12}" for k in kinds))
    for label, sc in runs.items():
        cells = []
        for k in kinds:
            v = [s for p, s in sc.items() if metas[p][1] == k]
            cells.append(f"{mean(v):>12.2f}" if v else f"{'-':>12}")
        log(f"  {label:>10}" + "".join(cells))

    report = {"runs": {k: mean(v.values()) for k, v in runs.items()}, "comparisons": {}}
    log("\npaired deltas (b - a), 95% CI clustered by scenario:")
    pairs = [(a.floor, a.candidate), (a.floor, a.reference), (a.reference, a.candidate)]
    for x, y in pairs:
        if x in runs and y in runs:
            r = compare(runs[x], runs[y], metas)
            if r:
                m, lo, hi, n, ns, wtl = r
                log(f"  {y} - {x}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  n={n} prompts / {ns} scenarios"
                    f"  win/tie/loss {wtl}")
                report["comparisons"][f"{y}-{x}"] = dict(mean=m, lo=lo, hi=hi, n=n, scenarios=ns, wtl=wtl)

    if a.floor in runs and a.candidate in runs:
        f, c = runs[a.floor], runs[a.candidate]
        g1 = compare(f, c, metas)
        if g1 is None:
            raise SystemExit(f"no prompts scored in both {a.floor} and {a.candidate}: "
                             f"check that they were generated from the same prompts.jsonl")
        gates = {"G1 learned (>= +0.5, CI>0)": g1[0] >= 0.5 and g1[1] > 0}
        if a.reference in runs:
            ref = compare(f, runs[a.reference], metas)
            if ref and ref[0] >= 0.3 and ref[1] > 0:
                closed = g1[0] / ref[0]
                report["gap_closed"] = closed
                log(f"\ngap closed vs {a.reference}: {closed:.0%}")
                gates["G2 gap closed >= 50%"] = closed >= 0.5
            else:
                # A ratio over a noise-level denominator is meaningless (and can read 190%).
                log(f"\nG2 undefined: {a.reference} is not reliably better than {a.floor} "
                    f"(needs >= +0.3 with CI > 0). The system prompt itself isn't improving the "
                    f"model on these prompts, so there is little for distillation to transfer — "
                    f"fix the teacher prompt / judge before reading G1.")
                gates["G2 prompt effect exists (prereq for gap ratio)"] = False
        ctrl = compare(f, c, metas, kinds={"control"})
        if ctrl:
            gates["G3 control not worse than -0.3"] = ctrl[0] >= -0.3
        lf, lc = median(lens[a.floor].values()), median(lens[a.candidate].values())
        log(f"median chars: {a.floor} {lf:.0f} vs {a.candidate} {lc:.0f}")
        gates["G4 length within 30%"] = abs(lc / lf - 1) <= 0.3
        log("\nGATES:")
        for g, ok in gates.items():
            log(f"  {'PASS' if ok else 'FAIL'}  {g}")
        report["gates"] = {g: bool(ok) for g, ok in gates.items()}
        report["verdict"] = "GO (proceed to on-policy DPO / scale)" if all(gates.values()) \
            else "NO-GO (fix data before spending more)"
        log(f"\nVERDICT: {report['verdict']}")

    (a.work_dir / a.out).write_text(json.dumps(report, indent=2))
    log(f"report -> {a.work_dir / a.out}")


if __name__ == "__main__":
    main()
