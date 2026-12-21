#####
##### Kernel breakdowns: where the GPU time of a benchmark goes, kernel by kernel
#####
##### A breakdown is computed from the device activity of a profiled run: the xprof trace of a
##### Reactant program, or the `CUDA.@profile` device trace of a vanilla time step. It records
##### every kernel (its launches, GPU time and launch shape) and splits the GPU timeline of
##### one time step, or one evaluation for a tendency, into the kernels of each type, the
##### device copies that don't overlap a kernel, and the time nothing runs. Breakdowns are
##### written to `kernel_breakdown.json` and published to BreezeBenchmarks' kernels page.
#####
##### The format is versioned by `KERNEL_BREAKDOWN_SCHEMA`: bump it when a field changes
##### meaning or is removed, not when one is added. A benchmark is identified by its `name`,
##### as on the benchmarks page; every time is in seconds, per time step or evaluation.
#####

using JSON: JSON
using Printf: @sprintf

const KERNEL_BREAKDOWN_SCHEMA = 1

"""
    Activity

One kernel launch or device copy of a profiled run: its name, start and stop times in
seconds, whether it is a `:kernel` or a `:copy`, and, for a kernel, its type, the XLA
operation that launched it and its launch shape.
"""
Base.@kwdef struct Activity
    name :: String
    start :: Float64
    stop :: Float64
    kind :: Symbol
    type :: String = ""
    operation :: String = ""
    grid :: Vector{Int} = Int[]
    block :: Vector{Int} = Int[]
    registers :: Int = 0
end

"""
    xprof_trace_file(profile_dir)

The xprof trace (`*.trace.json.gz`) the Reactant profiler wrote under `profile_dir`, or
`nothing` if there is none.
"""
function xprof_trace_file(profile_dir)
    (isnothing(profile_dir) || !isdir(profile_dir)) && return nothing
    for (root, _, files) in walkdir(profile_dir), file in files
        endswith(file, ".trace.json.gz") && return joinpath(root, file)
    end
    return nothing
end

parse_dims(s) = isnothing(s) ? Int[] : parse.(Int, split(s, ','))

"""
    xprof_activities(trace_file)

The kernel launches and device copies of the GPU in an xprof trace. XLA names a kernel it
generates after an HLO instruction (`loop_add_fusion.19` runs `loop_add_fusion_19`), and can
launch it for other instructions too; any other kernel was launched by a custom call, such as
a kernel AD program's kernels. The XLA
operation of a kernel is the `op_name` XLA took from its MLIR location, empty when the
program's locations were stripped.
"""
function xprof_activities(trace_file)
    trace = JSON.parse(read(pipeline(`gzip -dc $trace_file`), String))
    events = trace["traceEvents"]
    device = Set(e["pid"] for e in events
                 if get(e, "ph", "") == "M" && get(e, "name", "") == "process_name" &&
                    occursin("/device:GPU", get(e["args"], "name", "")))
    on_device(e) = get(e, "ph", "") == "X" && get(e, "pid", nothing) in device
    instructions = Set(replace(String(e["args"]["hlo_op"]), '.' => '_') for e in events
                       if on_device(e) && haskey(get(e, "args", Dict()), "hlo_op"))
    activities = Activity[]
    for e in events
        on_device(e) || continue
        start = e["ts"] / 1e6
        stop = start + e["dur"] / 1e6
        args = get(e, "args", Dict())
        name = String(e["name"])
        if haskey(args, "kernel_details")
            details = args["kernel_details"]
            capture(pattern) = (m = match(pattern, details); isnothing(m) ? nothing : m[1])
            type = name in instructions ? "XLA" : "custom call"
            operation = get(args, "name", replace(get(args, "tf_op", ""), r"^XlaModule:" => ""))
            registers = capture(r"regs:(\d+)")
            push!(activities, Activity(; name, start, stop, kind = :kernel, type,
                                       operation = String(strip(operation)),
                                       grid = parse_dims(capture(r"grid:([\d,]+)")),
                                       block = parse_dims(capture(r"block:([\d,]+)")),
                                       registers = isnothing(registers) ? 0 : parse(Int, registers)))
        elseif startswith(name, "Memcpy") || startswith(name, "Memset")
            push!(activities, Activity(; name, start, stop, kind = :copy))
        end
    end
    return activities
end

"""
    cuda_activities(device)

The kernel launches and device copies of a `CUDA.@profile` device trace. A kernel is named
up to the first `(` or `<`, as in `kernel_times`.
"""
function cuda_activities(device)
    activities = Activity[]
    for (name, start, stop) in zip(device.name, device.start, device.stop)
        ismissing(name) && continue
        if startswith(name, "[")  # "[copy …]", "[set …]"
            push!(activities, Activity(; name = String(name), start, stop, kind = :copy))
        else
            short_name = String(strip(first(split(name, r"[(<]"))))
            push!(activities, Activity(; name = short_name, start, stop, kind = :kernel, type = "kernel"))
        end
    end
    return activities
end

function merge_intervals(intervals)
    merged = Tuple{Float64, Float64}[]
    for (start, stop) in sort(intervals)
        if !isempty(merged) && start <= merged[end][2]
            merged[end] = (merged[end][1], max(merged[end][2], stop))
        else
            push!(merged, (start, stop))
        end
    end
    return merged
end

covered(intervals) = sum(((a, b),) -> b - a, merge_intervals(intervals); init = 0.0)

# The length of the union of `intervals` that is outside the union of `cover`
function uncovered(intervals, cover)
    cover = merge_intervals(cover)
    total = 0.0
    for (start, stop) in merge_intervals(intervals)
        position = start
        for (a, b) in cover
            b <= position && continue
            a >= stop && break
            a > position && (total += a - position)
            position = max(position, b)
        end
        position < stop && (total += stop - position)
    end
    return total
end

"""
    kernel_breakdown(activities, evaluations)

Every kernel of `activities`, grouped by name, type and XLA operation, and the split of the
GPU timeline into the kernels of each type, the copies that don't overlap a kernel, and
idle time. Times and launch counts are per evaluation (time step or tendency evaluation),
out of the `evaluations` the profiled run covered.
"""
function kernel_breakdown(activities, evaluations)
    kernels = filter(a -> a.kind == :kernel, activities)
    copies = filter(a -> a.kind == :copy, activities)

    groups = Dict{Tuple{String, String, String}, Vector{Activity}}()
    for a in kernels
        push!(get!(groups, (a.name, a.type, a.operation), Activity[]), a)
    end
    rows = map(collect(groups)) do ((name, type, operation), launches)
        time = sum(a -> a.stop - a.start, launches)
        longest = argmax(a -> a.stop - a.start, launches)
        (; name, type, operation,
         launches = length(launches) / evaluations,
         seconds = time / evaluations,
         mean_seconds = time / length(launches),
         grid = longest.grid,
         block = longest.block,
         registers = longest.registers)
    end
    sort!(rows; by = r -> r.seconds, rev = true)

    kernel_intervals = [(a.start, a.stop) for a in kernels]
    copy_intervals = [(a.start, a.stop) for a in copies]
    all_intervals = vcat(kernel_intervals, copy_intervals)
    span = isempty(all_intervals) ? 0.0 : maximum(last, all_intervals) - minimum(first, all_intervals)

    kernel_seconds = Dict{String, Float64}()
    for r in rows
        kernel_seconds[r.type] = get(kernel_seconds, r.type, 0.0) + r.seconds
    end
    totals = (; traced_seconds = span / evaluations,
              kernel_seconds,
              copy_seconds = uncovered(copy_intervals, kernel_intervals) / evaluations,
              copy_total_seconds = sum(a -> a.stop - a.start, copies; init = 0.0) / evaluations,
              copies = length(copies) / evaluations,
              idle_seconds = (span - covered(all_intervals)) / evaluations,
              launches = length(kernels) / evaluations)

    return (; kernels = rows, totals)
end

"""
    breakdown_record(name, result, breakdown; evaluations, unit, source)

The published record of the kernel breakdown of the benchmark `name`, whose results are
`result` (an entry of `benchmark_results.json`, as a `BenchmarkResult` or a parsed dictionary).
"""
function breakdown_record(name, result, breakdown; evaluations, unit, source)
    field(key, default = "") = result isa AbstractDict ? get(result, string(key), default) :
                                hasproperty(result, key) ? getproperty(result, key) : default
    config = Dict(string(key) => field(key)
                  for key in (:float_type, :advection, :closure, :dynamics, :microphysics,
                              :backend, :checkpointing, :mode, :grid_size))
    return (; schema = KERNEL_BREAKDOWN_SCHEMA,
            benchmark = name,
            unit,
            evaluations,
            source,
            step_seconds = field(:time_per_step_seconds, nothing),
            # The benchmark's compile, by stage (zero for vanilla)
            compile_seconds = (; total = field(:compile_time_seconds, 0.0),
                               tracing = field(:compile_tracing_time_seconds, 0.0),
                               mlir = field(:compile_mlir_time_seconds, 0.0),
                               xla = field(:compile_xla_time_seconds, 0.0)),
            config,
            metadata = field(:metadata, nothing),
            breakdown.totals,
            breakdown.kernels)
end

"The entry of `results` for the benchmark `name`, or `nothing`."
function find_result(results, name)
    i = findfirst(r -> r.name == name, results)
    return isnothing(i) ? nothing : results[i]
end

"""
    record_breakdown!(breakdowns, name, result, profile, evaluations; unit = "time step", source = "xprof")

Push the kernel breakdown of the benchmark `name` to `breakdowns`, from `profile`: the
directory of a Reactant profile, whose xprof trace is read, or the device activity of a
`CUDA.@profile` trace. Does nothing without a profile, and warns instead of failing the
run if the breakdown cannot be made.
"""
function record_breakdown!(breakdowns, name, result, profile, evaluations; unit = "time step", source = "xprof")
    try
        activities = if profile isa AbstractVector{Activity}
            profile
        else
            trace = xprof_trace_file(profile)
            isnothing(trace) && return breakdowns
            xprof_activities(trace)
        end
        breakdown = kernel_breakdown(activities, evaluations)
        push!(breakdowns, breakdown_record(name, result, breakdown; evaluations, unit, source))
    catch err
        @warn "No kernel breakdown for $name" exception = (err, catch_backtrace())
    end
    return breakdowns
end

"""
    write_kernel_breakdowns(records; output_file = "kernel_breakdown.json")

Write the kernel breakdowns of this run to `output_file`, and a Markdown table of their
totals to the same name with a `.md` extension.
"""
function write_kernel_breakdowns(records; output_file = "kernel_breakdown.json")
    isempty(records) && return nothing
    open(output_file, "w") do io
        JSON.json(io, records)
    end

    ms(seconds) = isnothing(seconds) ? "" : @sprintf("%.2f", 1e3 * seconds)
    open(replace(output_file, ".json" => ".md"), "w") do io
        println(io, "## Kernel breakdowns\n")
        println(io, "GPU time of one time step or evaluation, from the profile. Copies count only where no kernel runs.\n")
        println(io, "| Benchmark | Per | Measured (ms) | Traced (ms) | Kernels (ms) | Copies (ms) | Idle (ms) | Launches | Distinct kernels |")
        println(io, "|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in records
            t = r.totals
            kernels = sum(values(t.kernel_seconds); init = 0.0)
            println(io, "| `$(r.benchmark)` | $(r.unit) | $(ms(r.step_seconds)) | $(ms(t.traced_seconds)) | ",
                    "$(ms(kernels)) | $(ms(t.copy_seconds)) | $(ms(t.idle_seconds)) | ",
                    "$(round(t.launches; digits = 1)) | $(length(r.kernels)) |")
        end
    end
    @info "$(length(records)) kernel breakdowns saved to $output_file"
    return nothing
end
