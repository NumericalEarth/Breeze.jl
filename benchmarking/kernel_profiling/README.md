# Kernel profiling

`run_benchmarks.jl --profile_kernels` reports where the GPU time of a vanilla (CUDA) time step goes, kernel by kernel.
The code is in `kernel_profiling.jl`, which `run_benchmarks.jl` includes.

Profiling runs once every case has been timed and its results saved, in the same Julia process:
- **No timing is affected:** every published number is measured before the profiler starts, so neither the profiler nor any state it leaves behind can affect a timing.
- **No kernel is recompiled:** each vanilla time-stepping case's model is rebuilt from the same configuration and reuses the kernels compiled when the case was timed.
- **Failures are contained:** a profiler failure is logged, and the run still succeeds with its saved results.

For each case, after `--warmup_steps` steps, the next `--time_steps` steps are profiled with CUDA.jl's integrated profiler, `CUDA.@profile`.
That profiler uses CUPTI, which CUDA.jl ships, so no Nsight Systems install is needed.
Launches are grouped by kernel name up to the first `(` or `<`, so a kernel launched for several fields or with several type parameters counts as one.
Memory copies and sets are left out.

For the 10 kernels with the most GPU time, the run records the launch count and the total, median, minimum and maximum GPU time.
It writes them, with the configuration and the run's metadata, to `kernel_profile.json` in the working directory, and writes a Markdown table to `kernel_profile.md`.
Only vanilla time-stepping cases are profiled (benchmark mode, `--device GPU`, without `--ad`).
In a run with `--backend "vanilla, reactant"`, the Reactant cases are timed as usual but not profiled.

```bash
# From benchmarking/: the configuration CI profiles, the Reactant vs vanilla comparison
julia --project run_benchmarks.jl --device GPU --backend "vanilla, reactant" \
    --dynamics compressible_splitexplicit --microphysics nothing --advection WENO5 \
    --size "128x128x32, 256x256x128" --topology PBB \
    --simplified --float_type Float32 --grid_type latitude_longitude \
    --warmup_steps 8 --time_steps 80 --profile_kernels
```

## In CI

A `Benchmarks.yml` matrix entry with `profile_kernels: true` passes `--profile_kernels` to its "Run benchmarks" step.
The tables go to the job summary.
`kernel_profile.json` is uploaded with the entry's `benchmark_results.json`, and the publish step charts each kernel's GPU time per time step (ms/step) on the "Breeze.jl Kernel Times" page.
That page has one figure per configuration, one panel per grid and one line per kernel.
The Reactant vs vanilla entry and the kernel AD entry have `profile_kernels: true`.

## Reactant kernel AD

Raised Reactant kernels are XLA's fusions rather than Breeze's kernels, so they are not profiled.
A Reactant case that keeps its kernels (`--kernels kernelad`, or `noraise` forward) is.
Its compiled program runs once more, after every case is timed and saved, under Reactant's profiler (xprof, with CUPTI underneath), and xprof's kernel statistics give each GPU kernel's launches and times.
The xprof trace is kept in `profiles/<benchmark name>/`, which CI uploads.

Reactant may fuse several Breeze or Oceananigans kernels into one GPU kernel.
Its symbol then mangles the name of each in turn (`…Z37gpu__damped_explicit_horizontal_step_16CompilerMetadata…`), and `embedded_kernels` reads them back.
Every GPU kernel is labeled with the first kernel it runs and how many more are fused into it (`gpu__damped_explicit_horizontal_step_ + 5 fused`), spelled as in the vanilla profile; the Markdown table lists them all.
A GPU kernel whose symbol mangles none keeps its symbol, and GPU kernels that run the same kernels, such as a kernel and its derivative, are numbered by GPU time (`gpu__rk3_substep_ #2`).

xprof also names the XLA operation that launched each kernel (its `op_name`), which XLA takes from the operation's MLIR location.
Reactant normally strips locations before XLA compiles the program, so the profiled case is compiled with `strip = :none`. Locations are metadata, so this should not change the generated code.
A GPU kernel launched by several operations gets one row per operation, and its label ends with the operation in brackets.

For each GPU kernel, the run records its launches, the total, mean, minimum and maximum GPU time, and the block and grid shape, registers per thread and occupancy of its launches with the most GPU time, and the XLA operation that launched it.
The Markdown table lists every GPU kernel.
These kernels are named after the regions the compiler outlines (`grad_loss__jit_region_49_kernel`), which change whenever the code does, so they are not charted one by one: the kernel breakdown below charts their totals, and the kernels page lists them all.

```bash
# From benchmarking/: CI's kernel AD entry
julia -O0 --project run_benchmarks.jl --device GPU --backend reactant \
    --dynamics compressible_splitexplicit --microphysics nothing --advection WENO5 \
    --size 128x128x32 --topology PBB --simplified --float_type Float32 \
    --ad --warmup_steps 1 --time_steps 64 --checkpoints 2 --checkpointing_mode binomial \
    --kernels kernelad --profile_kernels
```

## Kernel breakdowns and the kernels page

`kernel_breakdown.jl` reads each profile's device activity (the xprof trace, or the `CUDA.@profile` trace for vanilla) and records every kernel, plus one time step or evaluation split into kernels by type, copies outside kernels, and idle time.
It covers the profiled time-stepping cases and every Reactant tendency case in CI, and writes `kernel_breakdown.json` and `kernel_breakdown.md` (job summary).

On a push to `main`, `publish_kernel_breakdowns.py` adds them to BreezeBenchmarks' gh-pages as `kernels/runs/<commit>/<benchmark>.json`, with `kernels/index.json` listing every run of each benchmark with its totals and compile times; `kernels.html` shows them and their history.

Benchmarks are keyed by name and labeled from their configuration, so the page needs no change when jobs change.
Bump `KERNEL_BREAKDOWN_SCHEMA` or `INDEX_SCHEMA` only when a field changes meaning or is removed; the page refuses newer versions.
