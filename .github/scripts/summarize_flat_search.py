#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT license.

"""Compare baseline and target flat-search benchmark JSON outputs across k values."""

import argparse
import json
import statistics
import sys
from pathlib import Path


def _extract_rows(path: Path) -> dict[tuple[int, int], dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows: dict[tuple[int, int], dict] = {}
    for job in data:
        for entry in job["results"]["results"]:
            key = (int(entry["k"]), int(entry["num_tasks"]))
            if key in rows:
                raise ValueError(f"Duplicate (k, threads) key {key} in {path}")
            rows[key] = entry
    return rows


def _median(values: list[float]) -> float:
    return float(statistics.median(float(v) for v in values))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--label", type=str, default="wikipedia-100K")
    parser.add_argument("--summary-file", type=Path, default=None)
    parser.add_argument("--max-qps-regression", type=float, default=0.10)
    parser.add_argument("--max-latency-regression", type=float, default=0.15)
    parser.add_argument("--max-recall-regression", type=float, default=0.001)
    args = parser.parse_args()

    before_rows = _extract_rows(args.before)
    after_rows = _extract_rows(args.after)
    if set(before_rows) != set(after_rows):
        raise SystemExit(
            f"Mismatched keys between before {sorted(before_rows)} and after {sorted(after_rows)}"
        )

    lines = [
        f"### Flat-Search Benchmark Comparison (`{args.label}`)",
        "",
        "| K | Threads | Baseline QPS | Target QPS | QPS Change | Baseline Mean (us) | Target Mean (us) | Mean Change | Baseline p99 (us) | Target p99 (us) | Recall (before -> after) | Avg cmps | Status |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]

    failures: list[str] = []
    for key in sorted(before_rows):
        k, threads = key
        b = before_rows[key]
        a = after_rows[key]

        b_qps = _median(b["qps"])
        a_qps = _median(a["qps"])
        qps_change = (a_qps - b_qps) / b_qps

        b_mean = _median(b["mean_latencies"])
        a_mean = _median(a["mean_latencies"])
        mean_change = (a_mean - b_mean) / b_mean

        b_p99 = _median(b["p99_latencies"])
        a_p99 = _median(a["p99_latencies"])

        b_recall = float(b["recall"]["average"])
        a_recall = float(a["recall"]["average"])
        recall_k = int(a["recall"]["recall_k"])

        b_cmps = float(b["mean_cmps"])
        a_cmps = float(a["mean_cmps"])

        row_issues: list[str] = []
        if -qps_change > args.max_qps_regression:
            row_issues.append(f"QPS regression {qps_change:+.2%}")
        if mean_change > args.max_latency_regression:
            row_issues.append(f"mean latency regression {mean_change:+.2%}")
        if b_recall - a_recall > args.max_recall_regression:
            row_issues.append(f"recall regression {b_recall:.5f} -> {a_recall:.5f}")
        if abs(a_cmps - b_cmps) > 1e-3:
            row_issues.append(f"cmps mismatch {b_cmps:.1f} -> {a_cmps:.1f}")

        status = "PASS" if not row_issues else "FAIL: " + "; ".join(row_issues)
        if row_issues:
            failures.append(f"K={k}, threads={threads}: {'; '.join(row_issues)}")

        lines.append(
            f"| {k} | {threads} | {b_qps:.2f} | {a_qps:.2f} | {qps_change:+.2%} "
            f"| {b_mean:.1f} | {a_mean:.1f} | {mean_change:+.2%} "
            f"| {b_p99:.1f} | {a_p99:.1f} "
            f"| R@{recall_k}: {b_recall:.5f} -> {a_recall:.5f} | {a_cmps:.0f} | {status} |"
        )

    report = "\n".join(lines) + "\n"
    print(report)
    if args.summary_file is not None:
        with args.summary_file.open("a", encoding="utf-8") as f:
            f.write(report)

    if failures:
        print("Regression check failed:", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
