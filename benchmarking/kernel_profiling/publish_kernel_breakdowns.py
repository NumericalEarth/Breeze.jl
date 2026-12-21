"""Add the kernel breakdowns of a benchmark run to BreezeBenchmarks' kernels page.

Usage:
    python3 publish_kernel_breakdowns.py SITE COMMIT DATE RUN_URL BREAKDOWN_FILE...

SITE is a checkout of BreezeBenchmarks' gh-pages branch. Each BREAKDOWN_FILE is a
kernel_breakdown.json written by run_benchmarks.jl. The breakdown of each benchmark is
saved to kernels/runs/<commit>/<benchmark>.json, and kernels/index.json lists every run
of each benchmark, newest first, with its totals and compile times, so the page can
chart a benchmark's history without loading every run.

The format of a breakdown is versioned by its "schema" (see kernel_breakdown.jl); the
index has a schema of its own, INDEX_SCHEMA. Adding a field changes neither.
"""

import json
import math
import os
import re
import sys

INDEX_SCHEMA = 1


def file_name(benchmark):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", benchmark) + ".json"


def rounded(value, digits=4):
    """`value` with every float rounded to `digits` significant digits."""
    if isinstance(value, float):
        if value == 0 or not math.isfinite(value):
            return value
        return round(value, digits - 1 - math.floor(math.log10(abs(value))))
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    return value


def main(site, commit, date, run_url, paths):
    kernels_dir = os.path.join(site, "kernels")
    index_path = os.path.join(kernels_dir, "index.json")
    index = {"schema": INDEX_SCHEMA, "benchmarks": {}}
    if os.path.exists(index_path):
        with open(index_path) as f:
            index = json.load(f)

    records = []
    for path in paths:
        with open(path) as f:
            records.extend(json.load(f))

    os.makedirs(os.path.join(kernels_dir, "runs", commit), exist_ok=True)
    for record in records:
        record = rounded(record)
        benchmark = record["benchmark"]
        record.update({"commit": commit, "date": date, "run_url": run_url})
        relative = f"runs/{commit}/{file_name(benchmark)}"
        with open(os.path.join(kernels_dir, relative), "w") as f:
            json.dump(record, f, separators=(",", ":"))

        entry = index["benchmarks"].setdefault(benchmark, {"runs": []})
        entry.update({
            "unit": record["unit"],
            "config": record["config"],
            "gpu": (record.get("metadata") or {}).get("gpu_name"),
        })
        runs = [r for r in entry["runs"] if r["commit"] != commit]
        runs.insert(0, {"commit": commit, "date": date, "path": relative,
                        "schema": record["schema"],
                        "step_seconds": record.get("step_seconds"),
                        "compile_seconds": record.get("compile_seconds"),
                        "totals": record["totals"],
                        "kernel_count": len(record["kernels"])})
        # Newest first; a stable sort keeps this run ahead of others of the same date
        runs.sort(key=lambda r: r["date"], reverse=True)
        entry["runs"] = runs

    with open(index_path, "w") as f:
        json.dump(index, f, separators=(",", ":"), sort_keys=True)
    print(f"{len(records)} kernel breakdowns of {commit} added; "
          f"{len(index['benchmarks'])} benchmarks in kernels/index.json")


if __name__ == "__main__":
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
