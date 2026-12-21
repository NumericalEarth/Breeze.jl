"""Add the kernel breakdowns of a benchmark run to BreezeBenchmarks' kernels page.

Usage:
    python3 publish_kernel_breakdowns.py SITE COMMIT DATE RUN_URL BREAKDOWN_FILE...

SITE is a checkout of BreezeBenchmarks' gh-pages branch. Each BREAKDOWN_FILE is a
kernel_breakdown.json written by run_benchmarks.jl. The breakdown of each benchmark is
saved to kernels/runs/<commit>/<benchmark>.json, and kernels/index.json lists, for each
benchmark, its runs, newest first. Only the newest KEEP runs of a benchmark are kept;
files no run lists any more are deleted.

The format of a breakdown is versioned by its "schema" (see kernel_breakdown.jl); the
index has a schema of its own, INDEX_SCHEMA.
"""

import json
import os
import re
import sys

INDEX_SCHEMA = 1
KEEP = 30


def file_name(benchmark):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", benchmark) + ".json"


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

    run_dir = os.path.join(kernels_dir, "runs", commit)
    os.makedirs(run_dir, exist_ok=True)
    for record in records:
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
                        "step_seconds": record.get("step_seconds"),
                        "schema": record["schema"]})
        entry["runs"] = runs[:KEEP]

    # Delete the files no run lists any more
    listed = {run["path"] for entry in index["benchmarks"].values() for run in entry["runs"]}
    runs_dir = os.path.join(kernels_dir, "runs")
    for root, _, files in os.walk(runs_dir, topdown=False):
        for name in files:
            relative = os.path.relpath(os.path.join(root, name), kernels_dir).replace(os.sep, "/")
            if relative not in listed:
                os.remove(os.path.join(root, name))
        if root != runs_dir and not os.listdir(root):
            os.rmdir(root)

    with open(index_path, "w") as f:
        json.dump(index, f, indent=1, sort_keys=True)
    print(f"{len(records)} kernel breakdowns of {commit} added; "
          f"{len(index['benchmarks'])} benchmarks in kernels/index.json")


if __name__ == "__main__":
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
