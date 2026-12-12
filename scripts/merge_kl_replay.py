"""Merge KL replay shares (scripts/run_kl_replay.py outputs, possibly from different accounts) into one directory.

Checks before writing anything:
  * every share used the same press / runner / replay code (code_sha256.json) and the same replay settings;
  * no row appears twice, and (with --expect-rows) exactly the expected rows are present;
  * every row passed its own checks; rows whose reference re-sampling was not exact (e.g. run on other
    hardware) are listed, not dropped.
Then copies records and per-step arrays, records provenance (share, job, host, GPU per row) and writes
summary.json with the same aggregation as run_kl_replay.py.

  python scripts/merge_kl_replay.py --shares results/q4b_kl_replay_pilot results/q4b_kl_replay_part1 ... \
      --expect-rows 0-99 --output results/q4b_kl_replay_r000-099
"""
import argparse
import ast
import json
import shutil
import sys
from pathlib import Path

import numpy as np


def load_replay_stats():
    """parse_variant / bootstrap_mean_ci / summarize taken verbatim from run_kl_replay.py.

    Only these numpy-only functions are executed, so merging and analysis need neither torch nor the
    model stack, and there is a single source of truth for the aggregation (run_kl_replay.py itself
    stays unchanged, keeping its code hash equal across shares).
    """
    path = Path(__file__).resolve().parent / "run_kl_replay.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    wanted = {"parse_variant", "bootstrap_mean_ci", "summarize"}
    module = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted],
                        type_ignores=[])
    namespace = dict(np=np, json=json, Path=Path)
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["parse_variant"], namespace["summarize"]


parse_variant, summarize = load_replay_stats()

# run_kl_replay.py imports only PROMPT_TEMPLATE, next_token, expected_rounds and git_commit from the runner.
# These two runner versions differ only inside main() (CLI knobs added in 35e8853); the imported pieces were
# checked identical (AST comparison, 2026-12-12). bbc2e5d version = Skipjack copy of A, 35e8853+ = main.
RUNNER_EQUIVALENT = {
    "64e5e33f1f735487856e43bcb219afe3e86d9b9443e8887fea4f1a6850a1c2b1",  # bbc2e5d
    "a282353b78b0ccf91f997a0c9c2d9d3aacb712afcd05067f7281b2ba2d68cc1c",  # 35e8853 .. main
}
# Settings that must agree across shares (rows, output, hosts and jobs may differ).
SAME_KEYS = ["variants", "window", "steps", "beacon_count", "recent_count", "protected_recent", "ridge",
             "update_states", "dtype", "temperature", "top_p", "top_k", "min_p", "seed", "distribution",
             "window_definition", "future_diagnostics"]


def parse_rows(spec):
    rows = []
    for part in spec.split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            rows += range(a, b + 1)
        elif part:
            rows.append(int(part))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shares", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--expect-rows", default=None, help="e.g. 0-99; require exactly these rows")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = root / args.output
    if out.exists():
        raise FileExistsError(f"{out} exists; merged outputs are never overwritten")
    problems, shares = [], []
    for s in args.shares:
        d = root / s
        config = json.loads((d / "config.json").read_text())
        code = json.loads((d / "code_sha256.json").read_text())
        records = [json.loads(x) for x in (d / "records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        shares.append(dict(dir=s, config=config, code=code, records=records))
    ref = shares[0]
    runner = "scripts/run_beacon_math500.py"
    for sh in shares:
        if sh["code"].get(runner) not in RUNNER_EQUIVALENT:
            problems.append(f"{sh['dir']}: runner hash {sh['code'].get(runner)} is not a verified-equivalent version")
    for sh in shares[1:]:
        strict = {k: v for k, v in sh["code"].items() if k != runner}
        if strict != {k: v for k, v in ref["code"].items() if k != runner}:
            problems.append(f"code hashes differ: {sh['dir']} vs {ref['dir']}")
        diff = [k for k in SAME_KEYS if sh["config"].get(k) != ref["config"].get(k)]
        if diff:
            problems.append(f"settings differ in {sh['dir']}: {diff}")
    seen = {}
    for sh in shares:
        for r in sh["records"]:
            if r["task"] in seen:
                problems.append(f"row {r['task']} in both {seen[r['task']]} and {sh['dir']}")
            seen[r["task"]] = sh["dir"]
            if not r["checks_passed"]:
                problems.append(f"row {r['task']} ({sh['dir']}) failed checks: {r['checks']}")
            if not (root / sh["dir"] / "steps" / f"row_{r['task']:03d}.npz").exists():
                problems.append(f"row {r['task']} ({sh['dir']}) has no per-step file")
    if args.expect_rows:
        expected = set(parse_rows(args.expect_rows))
        missing, extra = sorted(expected - set(seen)), sorted(set(seen) - expected)
        if missing:
            problems.append(f"missing rows: {missing}")
        if extra:
            problems.append(f"unexpected rows: {extra}")
    if problems:
        print("MERGE_FAILED")
        print("\n".join(problems))
        sys.exit(1)
    (out / "steps").mkdir(parents=True)
    provenance, not_exact = {}, []
    records = []
    for sh in shares:
        c = sh["config"]
        for r in sh["records"]:
            records.append(r)
            provenance[r["task"]] = dict(share=sh["dir"], slurm_job_id=c.get("slurm_job_id"),
                                         hostname=c.get("hostname"), gpu=c.get("gpu"), git_commit=c.get("git_commit"),
                                         runner_sha256=sh["code"].get(runner))
            if not r["reference"]["exact"]:
                not_exact.append(r["task"])
            shutil.copy2(root / sh["dir"] / "steps" / f"row_{r['task']:03d}.npz", out / "steps")
    records.sort(key=lambda r: r["task"])
    with (out / "records.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    config = {k: ref["config"].get(k) for k in SAME_KEYS} | dict(
        model=ref["config"].get("model"), merged_from=[sh["dir"] for sh in shares],
        rows=",".join(str(r["task"]) for r in records), row_provenance=provenance,
        gpus=sorted({str(p["gpu"]) for p in provenance.values()}),
        reference_not_exact_rows=not_exact)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "code_sha256.json").write_text(json.dumps(ref["code"], indent=2))
    variants = [parse_variant(v) for v in ref["config"]["variants"]]
    summary = summarize(out, variants)
    print("MERGE_OK", len(records), "rows from", len(shares), "shares;",
          "reference not exact on rows", not_exact if not_exact else "none",
          "; GPUs", config["gpus"])
    print(json.dumps({k: {m: round(v[m]["mean"], 5) for m in ["mean_kl", "mean_delta_nll", "top1_agree"]}
                      for k, v in summary["variants"].items()}, indent=2))


if __name__ == "__main__":
    main()
