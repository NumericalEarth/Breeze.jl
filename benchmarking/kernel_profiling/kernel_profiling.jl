#####
##### Per-kernel GPU times of the vanilla time step and of Reactant kernel AD programs
#####
##### `run_benchmarks.jl --profile_kernels` profiles each vanilla time-stepping case, and each
##### Reactant case that keeps its kernels (`--kernels kernelad` or `noraise`), after every
##### case has been timed and saved, in the same process: its kernels are already compiled,
##### and the profiler cannot touch any published timing. A vanilla case uses CUDA.jl's
##### integrated profiler (`CUDA.@profile`, CUPTI underneath; no Nsight install needed), and
##### each kernel's launches are grouped by its name up to the first `(` or `<`. A Reactant
##### case uses Reactant's profiler; see `reactant_kernel_times` below. Every kernel, and the
##### `TOP_KERNELS` kernels with the most GPU time, are written to `kernel_profile.json`, with
##### a Markdown table in `kernel_profile.md`.
#####

using BreezeBenchmarks: many_time_steps!, BenchmarkMetadata
using CUDA: CUDA
using Reactant: Reactant
using Printf: @sprintf
using Statistics: median

include("kernel_breakdown.jl")

const TOP_KERNELS = 10

"""
    kernel_times(device)

Group the kernel launches of a `CUDA.@profile` device trace by kernel name, up to the
first `(` or `<`, skipping memory copies and sets. Returns one `NamedTuple` per kernel,
sorted by total GPU time, longest first.
"""
function kernel_times(device)
    launches = Dict{String, Vector{Float64}}()
    for (name, start, stop) in zip(device.name, device.start, device.stop)
        (ismissing(name) || startswith(name, "[")) && continue  # "[copy …]", "[set …]"
        short_name = strip(first(split(name, r"[(<]")))
        push!(get!(launches, short_name, Float64[]), stop - start)
    end

    kernels = [(name = String(name),
                instances = length(times),
                total_time_seconds = sum(times),
                median_time_seconds = median(times),
                min_time_seconds = minimum(times),
                max_time_seconds = maximum(times)) for (name, times) in launches]

    return sort!(kernels; by = k -> k.total_time_seconds, rev = true)
end

"""
    vanilla_kernel_times(case)

Rebuild the model of a vanilla time-stepping case, take its warmup steps, and profile its
`time_steps` steps with `CUDA.@profile`. Returns the kernels, the model's architecture, and
the device's activity (see `cuda_activities`).
"""
function vanilla_kernel_times(case)
    model = case.build_model()
    Δt = case.float_type(case.Δt)
    many_time_steps!(model, Δt, case.warmup_steps)
    CUDA.synchronize()

    profile = CUDA.@profile many_time_steps!(model, Δt, case.time_steps)
    return kernel_times(profile.device), Oceananigans.Architectures.architecture(model.grid),
           cuda_activities(profile.device)
end

"""
    profile_kernels(cases; results = [], breakdowns = [])

Profile each case recorded by `run_benchmarks`: a vanilla time-stepping case with
`vanilla_kernel_times`, a Reactant one (with a compiled `program`) with `reactant_kernel_times`.
Returns one entry per case, with every kernel and the `TOP_KERNELS` kernels by GPU time, and
pushes the kernel breakdown of each case, with its timing from `results`, to `breakdowns`.
"""
function profile_kernels(cases; results = [], breakdowns = [])
    entries = []
    for case in cases
        println("\n", "-" ^ 70)
        println("Profiling kernels: $(case.name)")
        println("-" ^ 70)

        kernels, arch = if hasproperty(case, :program)
            kernels = reactant_kernel_times(case)
            result = find_result(results, case.name)
            record_breakdown!(breakdowns, case.name, result, case.profile_dir, case.time_steps)
            kernels, case.arch
        else
            kernels, arch, activities = vanilla_kernel_times(case)
            result = find_result(results, case.name)
            record_breakdown!(breakdowns, case.name, result, activities, case.time_steps; source = "CUDA")
            kernels, arch
        end
        total_kernel_time = sum(k -> k.total_time_seconds, kernels; init = 0.0)

        push!(entries, (; case.name,
                        float_type = string(case.float_type),
                        case.advection,
                        case.closure,
                        case.dynamics,
                        case.microphysics,
                        case.backend,
                        case.checkpointing,
                        case.grid_size,
                        case.time_steps,
                        total_kernel_time_seconds = total_kernel_time,
                        kernel_count = length(kernels),
                        top_kernels = first(kernels, TOP_KERNELS),
                        kernels,
                        metadata = BenchmarkMetadata(arch)))

        @info "  $(length(kernels)) kernels, $(@sprintf("%.3f", 1e3 * total_kernel_time / case.time_steps)) ms of GPU time per step"
        for k in first(kernels, TOP_KERNELS)
            @info @sprintf("    %-60s %8.3f ms/step  %5.1f%%  (%d launches, mean %.3f ms)",
                           first(k.name, 60), 1e3 * k.total_time_seconds / case.time_steps,
                           100 * k.total_time_seconds / total_kernel_time, k.instances,
                           1e3 * k.total_time_seconds / k.instances)
        end
    end

    return entries
end

"""
    write_kernel_profiles(entries; output_file = "kernel_profile.json")

Write the kernel profiles to `output_file`, and a Markdown table of each to the same
name with a `.md` extension.
"""
function write_kernel_profiles(entries; output_file = "kernel_profile.json")
    open(output_file, "w") do io
        JSON.json(io, entries; pretty = true)
    end

    open(replace(output_file, ".json" => ".md"), "w") do io
        println(io, "## Kernel profiles\n")
        for entry in entries
            gpu = something(entry.metadata.gpu_name, "GPU")
            per_step_ms = 1e3 * entry.total_kernel_time_seconds / entry.time_steps
            reactant = entry.backend != "vanilla"
            # A Reactant program's kernels are few enough to list them all
            kernels = reactant ? entry.kernels : entry.top_kernels
            shown = reactant ? "All of them" : "Top $(length(kernels))"
            println(io, "### $(entry.name) on $gpu\n")
            println(io, "$(entry.kernel_count) kernels, $(@sprintf("%.3f", per_step_ms)) ms of GPU time per step over $(entry.time_steps) steps. $shown:\n")
            if reactant
                println(io, "| Kernel | ms/step | Share | Launches | Mean (ms) | Min (ms) | Max (ms) | Block | Grid | Registers | Occupancy | Runs | XLA operation |")
                println(io, "|--------|---------|-------|----------|-----------|----------|----------|-------|------|-----------|-----------|------|---------------|")
                for k in kernels
                    runs = isempty(k.fused) ? "—" : join(("`$name`" for name in k.fused), ", ")
                    operation = isempty(k.operation) ? "—" : "`$(first(k.operation, 120))`"
                    println(io, @sprintf("| `%s` | %.3f | %.1f%% | %d | %.3f | %.3f | %.3f | %s | %s | %d | %.0f%% | %s | %s |",
                                         k.name, 1e3 * k.total_time_seconds / entry.time_steps,
                                         100 * k.total_time_seconds / entry.total_kernel_time_seconds,
                                         k.instances, 1e3 * k.mean_time_seconds,
                                         1e3 * k.min_time_seconds, 1e3 * k.max_time_seconds,
                                         join(k.block_dim, "×"), join(k.grid_dim, "×"),
                                         k.registers_per_thread, k.occupancy_percent, runs, operation))
                end
            else
                println(io, "| Kernel | ms/step | Share | Launches | Median (ms) | Min (ms) | Max (ms) |")
                println(io, "|--------|---------|-------|----------|-------------|----------|----------|")
                for k in kernels
                    println(io, @sprintf("| `%s` | %.3f | %.1f%% | %d | %.3f | %.3f | %.3f |",
                                         k.name, 1e3 * k.total_time_seconds / entry.time_steps,
                                         100 * k.total_time_seconds / entry.total_kernel_time_seconds, k.instances,
                                         1e3 * k.median_time_seconds, 1e3 * k.min_time_seconds, 1e3 * k.max_time_seconds))
                end
            end
            println(io)
        end
    end

    println("\nKernel profiles saved to: $output_file")
    return nothing
end

#####
##### Per-kernel GPU times of Reactant programs that keep their kernels
#####
##### Each case's compiled program runs once more under Reactant's profiler (xprof, CUPTI
##### underneath), and xprof's kernel statistics give each GPU kernel's launches and times.
##### Reactant may fuse several Breeze or Oceananigans kernels into one GPU kernel, and the GPU
##### kernel's symbol then mangles each of their names in turn (`…Z37gpu__damped_explicit_horizontal_step_16CompilerMetadata…`).
##### `embedded_kernels` reads them back, so every GPU kernel is labeled with the kernels it
##### runs, fused or not, spelled as in the vanilla profile.
#####
##### xprof also names the XLA operation that launched each kernel (its `op_name`), which XLA
##### takes from the operation's MLIR location. The profiled program is compiled with its
##### locations kept (see `benchmark_time_stepping`), and a GPU kernel launched by several
##### operations gets one entry per operation.
#####

"""
    embedded_kernels(symbol)

The Breeze or Oceananigans kernel names that the GPU kernel `symbol` mangles, in order and
without repeats. Each is a Julia-mangled name, `Z<length><name>`, of a `gpu_` function.
"""
function embedded_kernels(symbol)
    bytes = codeunits(symbol)
    names = String[]
    for m in eachmatch(r"Z(\d+)gpu_", symbol)
        first_byte = m.offset + 1 + ncodeunits(m[1])
        last_byte = first_byte + parse(Int, m[1]) - 1
        last_byte <= length(bytes) || continue
        name = String(bytes[first_byte:last_byte])
        name in names || push!(names, name)
    end
    return names
end

"""
    xla_operation(op_name)

The XLA operation named by xprof's `op_name` for a kernel, without its `XlaModule:` prefix:
the operation's metadata, which XLA takes from its MLIR location. Empty when the program's
locations were stripped.
"""
xla_operation(op_name) = String(strip(replace(op_name, r"^XlaModule:" => "")))

"""
    kernel_label(kernels, symbol, operation = "")

A short name for a GPU kernel: its one embedded kernel, the first of several with how many
more are fused into it, or its own symbol when it mangles none. The XLA operation that
launched it, if known, follows in brackets.
"""
function kernel_label(kernels, symbol, operation = "")
    label = isempty(kernels) ? first(symbol, 80) :
            length(kernels) == 1 ? kernels[1] :
            "$(kernels[1]) + $(length(kernels) - 1) fused"
    return isempty(operation) ? label : "$label [$(first(operation, 60))]"
end

"""
    reactant_kernel_times(case)

Run the compiled program of a Reactant case once under Reactant's profiler. Returns one entry
per GPU kernel and XLA operation that launched it, labeled with the kernels it runs (see
`embedded_kernels`) and that operation (see `xla_operation`), sorted by total GPU time,
longest first.
"""
function reactant_kernel_times(case)
    profile_dir = mkpath(case.profile_dir)
    # Host tracing is off: only the device's kernel activity is needed
    Reactant.Profiler.with_profiler(case.program[], profile_dir; trace_host = false)
    reports = Reactant.Profiler.get_kernel_stats(Reactant.Profiler.find_xplane_file(profile_dir)).reports

    # xprof reports a kernel once per launch shape and XLA operation; group by GPU kernel
    # (its symbol) and the operation that launched it
    by_kernel = Dict{Tuple{String, String}, Vector{eltype(reports)}}()
    for report in reports
        key = (report.name, xla_operation(report.op_name))
        push!(get!(by_kernel, key, eltype(reports)[]), report)
    end

    kernels = map(collect(by_kernel)) do ((symbol, operation), group)
        instances = sum(r -> Int(r.occurrences), group)
        total = sum(r -> r.total_duration_ns, group) / 1e9
        slowest = argmax(r -> r.total_duration_ns, group)
        fused = embedded_kernels(symbol)
        (; name = kernel_label(fused, symbol, operation),
         fused,
         operation,
         symbol_length = ncodeunits(symbol),
         instances,
         total_time_seconds = total,
         mean_time_seconds = total / instances,
         min_time_seconds = minimum(r -> r.min_duration_ns, group) / 1e9,
         max_time_seconds = maximum(r -> r.max_duration_ns, group) / 1e9,
         # The launch shape with the most GPU time
         block_dim = Int.(slowest.block_dim),
         grid_dim = Int.(slowest.grid_dim),
         registers_per_thread = Int(slowest.registers_per_thread),
         occupancy_percent = Float64(slowest.occupancy_pct))
    end
    sort!(kernels; by = k -> k.total_time_seconds, rev = true)

    # Several GPU kernels can run the same kernels (a kernel and its derivative, say), and the
    # chart needs one name per line: number the repeats by their GPU time
    seen = Dict{String, Int}()
    return map(kernels) do k
        n = seen[k.name] = get(seen, k.name, 0) + 1
        n == 1 ? k : merge(k, (; name = "$(k.name) #$n"))
    end
end
