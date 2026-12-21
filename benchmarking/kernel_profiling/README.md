# Kernel profiling

A kernel breakdown records where the GPU time of a benchmark goes: every kernel, and one time step (or one evaluation, for a tendency) split into kernels by type, device copies that don't overlap a kernel, and idle time.
The code is in `kernel_profiling.jl`, which `run_benchmarks.jl` includes.

## What is profiled

- **Time stepping**, with `--profile_kernels`: each vanilla case (without `--ad`) and each Reactant case that keeps its kernels (`--kernels kernelad`, or `noraise` forward).
  They are profiled once every case is timed and saved, in the same process, so no published timing is affected and no kernel is recompiled.
  A profiler failure is logged and the run still succeeds.
  - A vanilla case is rebuilt, takes `--warmup_steps` steps, and its next `--time_steps` steps are profiled with `CUDA.@profile`. Launches are grouped by kernel name up to the first `(` or `<`.
  - A Reactant case's compiled program runs once more under Reactant's profiler (xprof). Its trace is kept in `profiles/<benchmark name>/`, which CI uploads.
- **Reactant tendencies** in CI, from the profile `benchmark_tendency` already takes.

For Reactant, a kernel's type is `XLA` if XLA generated it and `custom call` otherwise, as for kernel AD's kernels.
Its XLA operation is the `op_name` XLA takes from the MLIR location, so the profiled time-stepping program is compiled with `strip = :none`.

```bash
# From benchmarking/: CI's kernel AD entry
julia -O0 --project run_benchmarks.jl --device GPU --backend reactant \
    --dynamics compressible_splitexplicit --microphysics nothing --advection WENO5 \
    --size 128x128x32 --topology PBB --simplified --float_type Float32 \
    --ad --warmup_steps 1 --time_steps 64 --checkpoints 2 --checkpointing_mode binomial \
    --kernels kernelad --profile_kernels
```

## Output

- `kernel_breakdown.json`, and `kernel_breakdown.md` for the job summary: the totals of each breakdown, and its ten longest kernels.
- On the "Breeze.jl Kernel Times" page: each profiled time step's parts, and a vanilla step's ten longest kernels. Reactant's kernels are named after the regions the compiler outlines, which change with the code, so they aren't charted one by one.
- On a push to `main`, `publish_kernel_breakdowns.py` adds each breakdown to BreezeBenchmarks' gh-pages as `kernels/runs/<commit>/<benchmark>.json`. `kernels/index.json` lists every run of each benchmark with its totals and compile times. `kernels.html` shows them, their history, and how they compare.

A benchmark is keyed by its name and labeled from its configuration, so the page needs no change when the jobs do.
Bump `KERNEL_BREAKDOWN_SCHEMA` (in `kernel_profiling.jl`) or `INDEX_SCHEMA` (in `publish_kernel_breakdowns.py`) only when a field changes meaning or is removed; the page refuses versions newer than it reads.
