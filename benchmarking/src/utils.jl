
#####
##### Benchmark utilities
#####

function memory_reclaim(arch)
    # Reclaim memory, so that next benchmarks will start from a clean state.
    if arch isa GPU{CUDABackend}
        CUDA.reclaim()
    elseif arch isa GPU{ROCBackend}
        AMDGPU.reclaim()
    end
end

# Reactant 0.2.318 exposes the reset through its generated bindings for each runtime.
reset_peak_memory!(device::Reactant.XLA.PJRT.Device) = Reactant.MLIR.API.PjRtDeviceClearMemoryStats(device.device)
reset_peak_memory!(device::Reactant.XLA.IFRT.Device) = Reactant.MLIR.API.ifrt_device_clear_memory_stats(device.device)

function start_gpu_memory_measurement(arch)
    arch isa ReactantState || return nothing
    client = Reactant.XLA.default_backend()
    Reactant.XLA.platform_name(client) in ("cuda", "rocm") || return nothing
    device = Reactant.XLA.default_device(client)
    reset_peak_memory!(device)
    return device
end

# The options Oceananigans compiles its Reactant tests with, which exclude optimization patterns that
# are slow to compile. Keyword arguments override them.
function baseline_compile_options(; kwargs...)
    OceananigansReactantExt = Base.get_extension(Oceananigans, :OceananigansReactantExt)
    return OceananigansReactantExt.reactant_compile_options(; kwargs...)
end

# The baseline and two more options for the traced loop over the three RK3 stages:
#
# - `unroll_threshold = 2` keeps it a loop: by default Enzyme-JAX unrolls loops of up to 4 iterations.
# - Loop-invariant code motion is off because it hoists values that depend on the traced stage, such as
#   the acoustic substep size, out of the substep loop, where they are stored as full 3D arrays that
#   every substep reads back.
function reactant_compile_options(; raise = true, optimize = true, xla_debug_options = (;))
    return baseline_compile_options(raise = raise,
                                    raise_first = raise,
                                    optimization_passes = optimize,
                                    unroll_threshold = 2,
                                    disable_licm_optimization_passes = true,
                                    xla_debug_options = xla_debug_options)
end

# Record while loops into command buffers (CUDA graphs) too, so that XLA can launch the kernels of the
# loop over the acoustic substeps without returning to the host. The option replaces XLA's list of
# command types, so `WHILE` is added to the default one.
function while_command_buffer_options()
    CommandType = Reactant.Proto.xla.var"DebugOptions.CommandBufferCmdType"
    default_types = Reactant.XLA.get_default_debug_options().xla_gpu_enable_command_buffer
    return (; xla_gpu_enable_command_buffer = union(default_types, [CommandType.WHILE]))
end

"""
    benchmark_time_stepping(model;
                            time_steps = 100,
                            Δt = 0.05,
                            warmup_steps = 10,
                            name = "benchmark",
                            verbose = true,
                            advection::AbstractString = "",
                            closure::AbstractString = "",
                            dynamics::AbstractString = "",
                            microphysics::AbstractString = "",
                            backend::AbstractString = "vanilla",
                            ad::Bool = false,
                            kernels::AbstractString = "raise",
                            checkpointing = true,
                            )

Run a benchmark by executing `time_steps` time steps of the given model.

If the model lives on a `ReactantState` architecture, the whole stepping loop
is traced with `Reactant.@trace` (see `step_loop!`) and compiled as a single
program with `Reactant.@compile` using `reactant_compile_options()`; compile
time is recorded separately. `kernels` chooses how the model's kernels
are compiled: `"raise"` raises them to StableHLO (`raise=true`), `"noraise"`
keeps them as kernel calls (`raise=false`), and `"kernelad"` keeps them as kernel
calls through Reactant's kernel AD pipeline (`raise=false`, `optimize=:kernelad`,
which needs EnzymeAD/Reactant.jl#3472). The compiled program is then executed
once for warmup and once timed. The vanilla path drives `many_time_steps!`
directly through eager `time_step!`.

With `ad=true` (Reactant only) the forward+backward pass `grad_loss!` is
benchmarked instead, using `checkpointing` as the loop checkpointing strategy
for the reverse pass (`true`, `false`, `Reactant.Periodic(n)`, or
`Reactant.Binomial(budget)`; see `loss` in timestepping.jl). There `kernels`
is `"raise"`, which differentiates the raised kernels, or `"kernelad"`, which
differentiates the kernel bodies themselves; `"noraise"` is forward only.

With `profile_dir` set (Reactant only), the compiled program runs once more after
the timed run, under Reactant's xprof profiler, which writes its trace to
`profile_dir` (with `ad`, to a subdirectory named after the checkpointing
strategy, since the benchmark name doesn't include it). The timed run is not profiled.

Returns a `BenchmarkResult` containing timing information and system metadata.
"""
function benchmark_time_stepping(model;
                                 time_steps = 100,
                                 Δt = 0.05,
                                 warmup_steps = 10,
                                 name = "benchmark",
                                 verbose = true,
                                 advection::AbstractString = "",
                                 closure::AbstractString = "",
                                 dynamics::AbstractString = "",
                                 microphysics::AbstractString = "",
                                 backend::AbstractString = "vanilla",
                                 ad::Bool = false,
                                 kernels::AbstractString = "raise",
                                 checkpointing = true,
                                 profile_dir = nothing,
                                 )

    grid = model.grid
    arch = Oceananigans.Architectures.architecture(grid)
    FT = eltype(grid)
    Δt_FT = FT(Δt)
    Nx, Ny, Nz = size(grid)
    total_points = Nx * Ny * Nz
    is_reactant = arch isa ReactantState
    mode = ad ? "ad" : "forward"
    # `true` is Reactant's default for a static-bound loop, Periodic(isqrt(N));
    # resolve it here so the recorded strategy names the actual checkpoint count.
    checkpointing = checkpointing === true ? Reactant.Periodic(isqrt(time_steps)) : checkpointing
    checkpointing_str = ad ? checkpointing_label(checkpointing) : ""

    ad && !is_reactant && error("AD benchmark requires a Reactant backend (got $backend)")
    kernels in (ad ? ("raise", "kernelad") : ("raise", "noraise", "kernelad")) ||
        error("Unknown kernels for $(mode) mode: $kernels. Use $(ad ? "'raise' or 'kernelad'" : "'raise', 'noraise' or 'kernelad'").")

    if verbose
        @info "Benchmark: $name"
        @info "  Architecture: $arch"
        @info "  Backend: $backend"
        @info "  Mode: $mode"
        ad && @info "  Checkpointing: $checkpointing_str"
        is_reactant && @info "  Kernels: $kernels"
        @info "  Float type: $FT"
        @info "  Grid size: $Nx × $Ny × $Nz ($total_points points)"
        @info "  Time step: $(Δt_FT) s"
        @info "  Warmup steps: $warmup_steps"
        @info "  Benchmark steps: $time_steps"
    end

    # Compile the stepping loop (or its forward+backward AD wrapper) up
    # front for Reactant; eager backends compile on first call. For AD we
    # build θ_init / dθ_init on the same grid as `model` and run reverse
    # mode through `loss` — see `grad_loss!` in timestepping.jl.
    # The compile is broken down into tracing / MLIR / XLA stages by `timed_reactant_compile`.
    # Kernel AD compiles were once timed whole (2d0541b8): an early kernel AD build made
    # Reactant's profiler segfault collecting its data. Reactant 0.2.318's kernel AD tendency
    # compiles are profiled without it, so kernel AD gets the breakdown again.
    compile_timings = (total = 0.0, tracing = 0.0, mlir = 0.0, xla = 0.0)
    invoke! = nothing
    if is_reactant
        # Kernel AD keeps the kernels as kernel calls (and with ad differentiates their
        # bodies), so like noraise it does not raise them
        raise = kernels == "raise"
        optimize = kernels == "kernelad" ? :kernelad : true
        if ad
            θ_init  = CenterField(grid); set!(θ_init,  (args...) -> FT(300.0))
            dθ_init = CenterField(grid); set!(dθ_init, 0)
            if verbose
                @info "  Compiling grad_loss!(model, θ_init, dθ_init, Δt, $(time_steps), $(checkpointing)) with Reactant (raise=$raise, optimize=$optimize)..."
            end
            xla_debug_options = kernels == "kernelad" ? while_command_buffer_options() : (;)
            compiled_grad!, compile_timings = timed_reactant_compile() do
                Reactant.@compile compile_options=reactant_compile_options(; raise, optimize, xla_debug_options) grad_loss!(
                    model, θ_init, dθ_init, Δt_FT, time_steps, checkpointing)
            end
            invoke! = () -> compiled_grad!(model, θ_init, dθ_init, Δt_FT, time_steps, checkpointing)
        else
            if verbose
                @info "  Compiling step_loop!(model, Δt, $(time_steps)) with Reactant (raise=$raise, optimize=$optimize)..."
            end
            compiled_loop!, compile_timings = timed_reactant_compile() do
                Reactant.@compile compile_options=reactant_compile_options(; raise, optimize) step_loop!(model, Δt_FT, time_steps)
            end
            invoke! = () -> compiled_loop!(model, Δt_FT, time_steps)
        end
        if verbose
            @info "    Compile time: $(@sprintf("%.3f", compile_timings.total)) s"
        end
    end

    # Warmup phase. For Reactant we run one full execution of the compiled
    # program (which already encodes `time_steps` iterations); `warmup_steps`
    # only affects the vanilla path's eager loop.
    if verbose
        @info "  Running warmup..."
    end
    if is_reactant
        invoke!()
    else
        many_time_steps!(model, Δt_FT, warmup_steps)
    end

    # Synchronize device before timing
    synchronize_device(arch)

    # Benchmark phase
    if verbose
        @info "  Running benchmark..."
    end
    # Start the window from a clean heap, so that whether a collection triggered by
    # earlier allocations lands inside it doesn't depend on what ran before
    full_garbage_collection()
    # Reset after warmup and GC so previous cases cannot set this case's peak.
    device = start_gpu_memory_measurement(arch)
    stats = @timed begin
        if is_reactant
            invoke!()
        else
            many_time_steps!(model, Δt_FT, time_steps)
        end
        synchronize_device(arch)
    end

    peak_gpu_memory_bytes = isnothing(device) ? nothing : Reactant.XLA.allocatorstats(device).peak_bytes_in_use

    if is_reactant && !isnothing(profile_dir)
        trace_dir = ad ? mkpath(joinpath(profile_dir, checkpointing_str)) : profile_dir
        verbose && @info "  Profiling one more run into $trace_dir..."
        Reactant.Profiler.with_profiler(trace_dir) do
            invoke!()
            synchronize_device(arch)
        end
    end

    # The compiled Reactant program runs all the time steps in a single call,
    # so the host time of a single step is only measured for eager backends
    host_time_per_step_seconds = is_reactant ? 0.0 : host_time_per_step(model, Δt_FT)

    total_time_seconds = stats.time
    time_per_step_seconds = total_time_seconds / time_steps
    steps_per_second = time_steps / total_time_seconds
    grid_points_per_second = total_points / time_per_step_seconds

    gpu_memory_used = arch isa GPU{CUDABackend} ? CUDACore.MemoryInfo().pool_used_bytes : 0
    metadata = BenchmarkMetadata(arch)

    result = BenchmarkResult(
        name,
        string(FT),
        String(advection),
        String(closure),
        String(dynamics),
        String(microphysics),
        String(backend),
        mode,
        checkpointing_str,
        (Nx, Ny, Nz),
        time_steps,
        Δt_FT,
        total_time_seconds,
        time_per_step_seconds,
        steps_per_second,
        grid_points_per_second,
        compile_timings.total,
        compile_timings.tracing,
        compile_timings.mlir,
        compile_timings.xla,
        gpu_memory_used,
        peak_gpu_memory_bytes,
        stats.gctime,
        stats.bytes / time_steps,
        Base.gc_alloc_count(stats.gcstats) / time_steps,
        host_time_per_step_seconds,
        metadata,
    )

    verbose && log_benchmark_result(result)

    memory_reclaim(arch)

    return result
end

"""
    full_garbage_collection()

Run full and incremental garbage collections so that a timing window starts from
the same heap state regardless of what was allocated before it.
"""
function full_garbage_collection()
    GC.gc(true)
    GC.gc(false)
    GC.gc(true)
    return nothing
end

const host_time_steps = 10

"""
    host_time_per_step(model, Δt)

Median over `host_time_steps` time steps of the time the host takes to return from `time_step!`,
with the device synchronized before each step. On a GPU this is the time to enqueue one step:
when it is close to the time per step, the benchmark measures the host rather than the device.
"""
function host_time_per_step(model, Δt)
    arch = Oceananigans.Architectures.architecture(model.grid)
    host_seconds = zeros(host_time_steps)
    for n in 1:host_time_steps
        synchronize_device(arch)
        start_time = time_ns()
        time_step!(model, Δt)
        host_seconds[n] = (time_ns() - start_time) / 1e9
    end
    synchronize_device(arch)
    return median(host_seconds)
end

#####
##### Full simulation with output (for validation and longer runs)
#####

"""
    run_benchmark_simulation(model;
                             stop_time = 2hours,
                             Δt = 0.5,
                             output_interval = 10minutes,
                             output_dir = ".",
                             name = "benchmark_simulation",
                             output_fields = (:u, :v, :w, :θ),
                             verbose = true,
                             advection::AbstractString = "",
                             closure::AbstractString = "",
                             dynamics::AbstractString = "",
                             microphysics::AbstractString = "",
                             )

Run a full simulation with output writers for validation and longer benchmarks.

Based on the FastEddy CBL case (Sauer & Munoz-Esparza 2020), which runs for
approximately 2 hours to reach quasi-steady convective state.

# Arguments
- `model`: The AtmosphereModel to simulate

# Keyword Arguments
- `stop_time`: Total simulation time (default: 2 hours)
- `Δt`: Time step size (default: 0.5 s, suitable for production runs)
- `output_interval`: Interval between output snapshots (default: 10 minutes)
- `output_dir`: Directory for output files (default: current directory)
- `name`: Name for the simulation (used in output filename)
- `output_fields`: Tuple of field names to save (default: u, v, w, θ)
- `verbose`: Print progress information
- `advection`: Name of the advection scheme
- `closure`: Name of the closure
- `dynamics`: Name of the dynamics
- `microphysics`: Name of the microphysics

# Returns
A `SimulationResult` containing timing information and the output file path.
"""
function run_benchmark_simulation(model;
                                  stop_time = 2hours,
                                  Δt = 0.5,
                                  output_interval = 10minutes,
                                  output_dir = ".",
                                  name = "benchmark_simulation",
                                  output_fields = (:u, :v, :w, :θ),
                                  verbose = true,
                                  advection::AbstractString = "",
                                  closure::AbstractString = "",
                                  dynamics::AbstractString = "",
                                  microphysics::AbstractString = "",
                                  )

    grid = model.grid
    arch = Oceananigans.Architectures.architecture(grid)
    FT = eltype(grid)
    Nx, Ny, Nz = size(grid)
    total_points = Nx * Ny * Nz

    # Build output filename
    timestamp = Dates.format(now(UTC), "yyyy-mm-dd_HHMMSS")
    output_filename = joinpath(output_dir, "$(name)_$(timestamp).jld2")

    # Final snapshot filename
    final_filename = replace(output_filename, ".jld2" => "_final.jld2")

    if verbose
        @info "Benchmark Simulation: $name"
        @info "  Architecture: $arch"
        @info "  Float type: $FT"
        @info "  Grid size: $Nx × $Ny × $Nz ($total_points points)"
        @info "  Time step: $Δt s"
        @info "  Stop time: $(stop_time) s ($(stop_time / 3600) hours)"
        @info "  Output interval: $(output_interval) s ($(output_interval / 60) minutes)"
        @info "  Surface output: $output_filename (2D slices at z=0)"
        @info "  Final 3D snapshot: $final_filename"
    end

    # Create simulation
    simulation = Simulation(model; Δt, stop_time)

    # Add progress callback
    if verbose
        wall_time_ref = Ref(time_ns())
        function progress(sim)
            elapsed = (time_ns() - wall_time_ref[]) / 1e9
            wall_time_ref[] = time_ns()
            u_max = maximum(abs, sim.model.velocities.u)
            @info @sprintf("Time: %.1f/%.1f hours, Δt: %.2f s, max|u|: %.2f m/s, wall: %.1f s",
                           time(sim) / 3600, stop_time / 3600, sim.Δt, u_max, elapsed)
        end
        simulation.callbacks[:progress] = Callback(progress, TimeInterval(output_interval))
    end

    # Build outputs dictionary from field names
    outputs = Dict{Symbol, Any}()
    for field_name in output_fields
        if haskey(model.velocities, field_name)
            outputs[field_name] = model.velocities[field_name]
        elseif hasproperty(model, :tracers) && haskey(model.tracers, field_name)
            outputs[field_name] = model.tracers[field_name]
        elseif field_name == :θ
            # Potential temperature is a common diagnostic
            outputs[:θ] = model.thermodynamic_state.θ
        end
    end

    # Periodic output: only save the lowest level (2D slices) to reduce I/O cost
    simulation.output_writers[:surface] = JLD2Writer(model, outputs;
        filename = output_filename,
        indices = (:, :, 1),
        schedule = TimeInterval(output_interval),
        overwrite_existing = true
    )

    # Final snapshot: save full 3D fields at the end of the simulation
    simulation.output_writers[:final_3d] = JLD2Writer(model, outputs;
        filename = final_filename,
        schedule = IterationInterval(typemax(Int)),  # Never triggers during run
        overwrite_existing = true
    )

    # Add callback to write final 3D snapshot at end of simulation
    function save_final_snapshot(sim)
        @info "  Saving final 3D snapshot to: $final_filename"
        # Manually trigger the output writer
        Oceananigans.OutputWriters.write_output!(sim.output_writers[:final_3d], sim)
    end
    simulation.callbacks[:final_snapshot] = Callback(save_final_snapshot, SpecifiedTimes(stop_time))

    # Synchronize before timing
    synchronize_device(arch)

    if verbose
        @info "  Starting simulation..."
    end

    # Run simulation and time it
    start_time = time_ns()
    run!(simulation)
    synchronize_device(arch)
    end_time = time_ns()

    wall_time_seconds = (end_time - start_time) / 1e9
    time_steps = iteration(simulation)
    time_per_step_seconds = wall_time_seconds / time_steps
    steps_per_second = time_steps / wall_time_seconds
    grid_points_per_second = total_points / time_per_step_seconds

    gpu_memory_used = arch isa GPU{CUDABackend} ? CUDACore.MemoryInfo().pool_used_bytes : 0
    metadata = BenchmarkMetadata(arch)

    result = SimulationResult(
        name,
        string(FT),
        String(advection),
        String(closure),
        String(dynamics),
        String(microphysics),
        (Nx, Ny, Nz),
        FT(stop_time),
        time_steps,
        FT(Δt),
        wall_time_seconds,
        time_per_step_seconds,
        steps_per_second,
        grid_points_per_second,
        output_filename,
        gpu_memory_used,
        metadata,
    )

    if verbose
        @info "  Simulation complete!"
        @info "    Wall time: $(@sprintf("%.1f", wall_time_seconds)) s ($(@sprintf("%.2f", wall_time_seconds / 3600)) hours)"
        @info "    Time steps: $time_steps"
        @info "    Time per step: $(@sprintf("%.6f", time_per_step_seconds)) s"
        @info "    Grid points/s: $(@sprintf("%.2e", grid_points_per_second))"
        @info "    Surface timeseries: $output_filename"
        @info "    Final 3D snapshot: $final_filename"
        if arch isa GPU
            @info "    GPU memory usage: $(Base.format_bytes(gpu_memory_used))"
        end
    end

    memory_reclaim(arch)

    return result
end

#####
##### Device synchronization
#####

synchronize_device(::Oceananigans.Architectures.CPU) = nothing

function synchronize_device(::Oceananigans.Architectures.GPU{CUDABackend})
    CUDA.synchronize()
    return nothing
end

function synchronize_device(::Oceananigans.Architectures.GPU{ROCBackend})
    AMDGPU.synchronize()
    return nothing
end

function synchronize_device(::Oceananigans.Architectures.GPU{MetalBackend})
    Metal.synchronize()
    return nothing
end

"""
    timed_reactant_compile(compile; profile = true)

Call `compile()`, a thunk wrapping `Reactant.@compile`, and return
`(compiled, timings)` where `timings` is a `NamedTuple` `(; total, tracing, mlir, xla)`
of times in seconds. With `profile = false` the compile runs without Reactant's profiler
and only `total` is measured; the stages are zero.
"""
function timed_reactant_compile(compile; profile = true)
    if !profile
        total = @elapsed compiled = compile()
        return compiled, (; total, tracing = 0.0, mlir = 0.0, xla = 0.0)
    end
    compiled, timings = Reactant.Profiler.profile_compile_timings(compile)
    return compiled, (total   = timings.total_compile_time_μs / 1e6,
                      tracing = timings.tracing_time_μs / 1e6,
                      mlir    = timings.mlir_time_μs / 1e6,
                      xla     = timings.xla_time_μs / 1e6)
end

# Reactant compiled functions invoked via @compile sync=true block until
# completion on the underlying device, so no extra sync is required here.
synchronize_device(::ReactantState) = nothing
