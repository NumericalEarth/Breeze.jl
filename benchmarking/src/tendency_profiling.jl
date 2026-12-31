#####
##### Tendency profiling (no Simulation)
#####
##### Times a tendency evaluation on either backend so they can be compared. On
##### a `ReactantState` grid the call is compiled into a single optimized XLA
##### program (`raise=true`) and profiled with `Reactant.Profiler.@timed`; on a
##### vanilla (eager KA/CUDA) grid it is run directly and timed with device
##### synchronization. Used for both the bare scalar kernel (`scalar_tendency.jl`)
##### and the full-model `compute_tendencies!` (`model_tendency.jl`). Results
##### reuse `BenchmarkResult` so they flow through the existing JSON / publish
##### pipeline unchanged.
#####

"""
    benchmark_tendency(tendency!, args, grid;
                       nrepeat = 100,
                       name = "tendency",
                       advection::AbstractString = "",
                       backend::AbstractString = "reactant",
                       mode::AbstractString = "tendency",
                       raise = true,
                       optimize = true,
                       verbose = true)

Time `tendency!(args...)` on the architecture of `grid`. `args` is the argument
tuple for `tendency!` — e.g. `(Gc, grid, advection, U, c)` from
`scalar_tendency_problem`, or `(model,)` from `model_tendency_problem`. On a
`ReactantState` grid the call is compiled with `Reactant.@compile` using
`baseline_compile_options(; raise, raise_first = raise, optimization_passes = optimize)`
(compile time recorded separately, broken down into tracing / MLIR / XLA stages by
`timed_reactant_compile`) and profiled via `Reactant.Profiler.@timed`.
`optimize = :kernelad` selects Reactant's kernel AD pipeline, which, with
`raise = false`, keeps the kernels as kernel calls. On a
vanilla grid it is run eagerly and timed over `nrepeat` calls with device
synchronization (no Reactant compile). When `profile_dir` is set, the Reactant
profiler writes its xprof trace files there.

Returns a `BenchmarkResult` tagged with `mode`, where `time_per_step_seconds` is
the mean wall time of one tendency evaluation and `grid_points_per_second` is the
corresponding throughput.
"""
function benchmark_tendency(tendency!, args, grid;
                            nrepeat = 100,
                            name = "tendency",
                            advection::AbstractString = "",
                            backend::AbstractString = "reactant",
                            mode::AbstractString = "tendency",
                            raise = true,
                            optimize = true,
                            profile_dir = nothing,
                            verbose = true)

    arch = Oceananigans.Architectures.architecture(grid)
    FT = eltype(grid)
    Nx, Ny, Nz = size(grid)
    total_points = Nx * Ny * Nz
    is_reactant = arch isa ReactantState

    if verbose
        @info "Tendency benchmark: $name"
        @info "  Architecture: $arch"
        @info "  Backend: $backend"
        @info "  Advection: $advection"
        @info "  Grid size: $Nx × $Ny × $Nz ($total_points points)"
        @info "  Repeats: $nrepeat"
    end

    if is_reactant
        # Compile the launch into a single optimized XLA program, then profile
        # it. Passing the already-compiled thunk makes @timed profile it
        # directly (it special-cases `::Reactant.Compiler.Thunk`). `runtime_ns`
        # is the mean over `nrepeat`.
        verbose && @info "  Compiling tendency with Reactant (raise=$raise, optimize=$optimize)..."
        compile_options = baseline_compile_options(; raise, raise_first = raise, optimization_passes = optimize)
        compiled!, compile_timings = timed_reactant_compile() do
            Reactant.@compile compile_options=compile_options tendency!(args...)
        end
        # `profile_dir` (when set) directs the xprof trace files there; when
        # `nothing`, the profiler uses its default scratch directory.
        prof = Reactant.Profiler.@timed nrepeat=nrepeat profile_dir=profile_dir compiled!(args...)
        time_per_step_seconds = prof.runtime_ns / 1e9
        # The Reactant profiler doesn't report host allocations or garbage collection
        gc_time_seconds = 0.0
        allocated_bytes_per_step = 0.0
        allocations_per_step = 0.0
    else
        # Vanilla backend: launch the kernel eagerly (no Reactant compile). Warm
        # up once, then time `nrepeat` launches with device synchronization.
        compile_timings = (total=0.0, tracing=0.0, mlir=0.0, xla=0.0)
        tendency!(args...)
        synchronize_device(arch)
        full_garbage_collection()
        stats = @timed begin
            for _ in 1:nrepeat
                tendency!(args...)
            end
            synchronize_device(arch)
        end
        time_per_step_seconds = stats.time / nrepeat
        gc_time_seconds = stats.gctime
        allocated_bytes_per_step = stats.bytes / nrepeat
        allocations_per_step = Base.gc_alloc_count(stats.gcstats) / nrepeat
    end

    total_time_seconds = time_per_step_seconds * nrepeat
    steps_per_second = 1 / time_per_step_seconds
    grid_points_per_second = total_points / time_per_step_seconds

    gpu_memory_used = arch isa GPU{CUDABackend} ? CUDACore.MemoryInfo().pool_used_bytes : 0
    metadata = BenchmarkMetadata(arch)

    # Reuse BenchmarkResult: `time_steps` holds nrepeat, the per-step fields
    # hold per-evaluation timings, and the unused model fields are "none".
    result = BenchmarkResult(
        name,
        string(FT),
        String(advection),
        "none",      # closure
        "none",      # dynamics
        "none",      # microphysics
        String(backend),
        String(mode),
        "",          # checkpointing — only meaningful for AD time stepping
        (Nx, Ny, Nz),
        nrepeat,
        0.0,         # Δt — not applicable to a single tendency evaluation
        total_time_seconds,
        time_per_step_seconds,
        steps_per_second,
        grid_points_per_second,
        compile_timings.total,
        compile_timings.tracing,
        compile_timings.mlir,
        compile_timings.xla,
        gpu_memory_used,
        nothing,     # peak_gpu_memory_bytes is measured only for Reactant time stepping
        gc_time_seconds,
        allocated_bytes_per_step,
        allocations_per_step,
        0.0,         # host_time_per_step_seconds — only measured for time stepping
        metadata,
    )

    verbose && log_benchmark_result(result)

    memory_reclaim(arch)

    return result
end
