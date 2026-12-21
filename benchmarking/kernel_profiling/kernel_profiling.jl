#####
##### Kernel breakdowns: where the GPU time of a benchmark goes, kernel by kernel
#####
##### A breakdown is made from the device activity of a profiled run: the xprof trace of a
##### Reactant program, or the `CUDA.@profile` trace of a vanilla time step. It records every
##### kernel and splits one time step, or one evaluation for a tendency, into the kernels of
##### each type, the copies that don't overlap a kernel, and idle time. Breakdowns are written
##### to `kernel_breakdown.json` and published to BreezeBenchmarks' kernels page.
#####
##### `KERNEL_BREAKDOWN_SCHEMA` versions the format: bump it when a field changes meaning or
##### is removed, not when one is added. Times are in seconds per time step or evaluation.
#####

using BreezeBenchmarks: many_time_steps!
using CUDA: CUDA
using JSON: JSON
using Printf: @sprintf
using Reactant: Reactant

const KERNEL_BREAKDOWN_SCHEMA = 1

"""
    Activity

One kernel launch (`kind = :kernel`) or device copy (`:copy`) of a profiled run: its name,
start and stop in seconds, and for a kernel its type, the XLA operation that launched it
and its launch shape.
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

#####
##### Device activity, from either profiler
#####

"""
    xprof_activities(trace_file)

The kernel launches and device copies of the GPU in an xprof trace. XLA names a kernel it
generates after an HLO instruction (`loop_add_fusion.19` runs `loop_add_fusion_19`); any
other kernel was launched by a custom call, such as kernel AD's. A kernel's operation is
the `op_name` XLA takes from its MLIR location, empty when the locations were stripped.
"""
function xprof_activities(trace_file)
    events = JSON.parse(read(pipeline(`gzip -dc $trace_file`), String))["traceEvents"]
    gpu = Set(e["pid"] for e in events if get(e, "name", "") == "process_name" &&
                                         occursin("/device:GPU", get(e["args"], "name", "")))
    device_events = [e for e in events if get(e, "ph", "") == "X" && get(e, "pid", nothing) in gpu]
    instructions = Set(replace(e["args"]["hlo_op"], '.' => '_') for e in device_events
                       if haskey(get(e, "args", Dict()), "hlo_op"))

    # kernel_details reads like "regs:48 … grid:32,64,1 block:2,128,1 …"
    field(details, key) = (m = match(Regex("$key:([\\d,]+)"), details); isnothing(m) ? Int[] : parse.(Int, split(m[1], ',')))
    activities = Activity[]
    for e in device_events
        name, args = String(e["name"]), get(e, "args", Dict())
        start = e["ts"] / 1e6
        stop = start + e["dur"] / 1e6
        if haskey(args, "kernel_details")
            details = args["kernel_details"]
            operation = get(args, "name", replace(get(args, "tf_op", ""), r"^XlaModule:" => ""))
            push!(activities, Activity(; name, start, stop, kind = :kernel,
                                       type = name in instructions ? "XLA" : "custom call",
                                       operation = String(strip(operation)),
                                       grid = field(details, "grid"), block = field(details, "block"),
                                       registers = sum(field(details, "regs"); init = 0)))
        elseif startswith(name, "Memcpy") || startswith(name, "Memset")
            push!(activities, Activity(; name, start, stop, kind = :copy))
        end
    end
    return activities
end

"The activity of the xprof trace the Reactant profiler wrote under `profile_dir`, or `nothing`."
function trace_activities(profile_dir)
    isnothing(profile_dir) && return nothing
    for (root, _, files) in walkdir(profile_dir), file in files
        endswith(file, ".trace.json.gz") && return xprof_activities(joinpath(root, file))
    end
    return nothing
end

"""
    cuda_activities(device)

The kernel launches and device copies of a `CUDA.@profile` device trace. A kernel is named
up to the first `(` or `<`, so one launched with several type parameters counts once.
"""
function cuda_activities(device)
    activities = Activity[]
    for (name, start, stop) in zip(device.name, device.start, device.stop)
        ismissing(name) && continue
        copy = startswith(name, "[")  # "[copy …]", "[set …]"
        push!(activities, Activity(; name = copy ? String(name) : String(strip(first(split(name, r"[(<]")))),
                                   start, stop, kind = copy ? :copy : :kernel, type = copy ? "" : "kernel"))
    end
    return activities
end

"Run a compiled Reactant `program` under Reactant's profiler, writing its trace to `profile_dir`."
function reactant_activities(program, profile_dir)
    # Host tracing is off: only the device's activity is needed
    Reactant.Profiler.with_profiler(program, mkpath(profile_dir); trace_host = false)
    return trace_activities(profile_dir)
end

"Build a vanilla model, take `warmup_steps` steps, and profile `time_steps` more with `CUDA.@profile`."
function vanilla_activities(build_model, Δt, warmup_steps, time_steps)
    model = build_model()
    many_time_steps!(model, Δt, warmup_steps)
    CUDA.synchronize()
    return cuda_activities(CUDA.@profile(many_time_steps!(model, Δt, time_steps)).device)
end

#####
##### Breakdowns
#####

# The length of the union of the intervals (start, stop)
function covered(intervals)
    total, reach = 0.0, -Inf
    for (start, stop) in sort(intervals)
        total += max(0.0, stop - max(start, reach))
        reach = max(reach, stop)
    end
    return total
end

"""
    kernel_breakdown(activities, evaluations)

Every kernel of `activities`, grouped by name, type and XLA operation, and the GPU timeline
split into the kernels of each type, the copies that don't overlap a kernel, and idle time.
Times and counts are per evaluation, of the `evaluations` the profile covers.
"""
function kernel_breakdown(activities, evaluations)
    kernels = filter(a -> a.kind == :kernel, activities)
    copies = filter(a -> a.kind == :copy, activities)
    interval(a) = (a.start, a.stop)
    duration(a) = a.stop - a.start

    groups = Dict{Tuple{String, String, String}, Vector{Activity}}()
    for a in kernels
        push!(get!(groups, (a.name, a.type, a.operation), Activity[]), a)
    end
    rows = map(collect(groups)) do ((name, type, operation), launches)
        time = sum(duration, launches)
        longest = argmax(duration, launches)
        (; name, type, operation,
         launches = length(launches) / evaluations,
         seconds = time / evaluations,
         mean_seconds = time / length(launches),
         longest.grid, longest.block, longest.registers)
    end
    sort!(rows; by = r -> r.seconds, rev = true)

    kernel_seconds = Dict{String, Float64}()
    for r in rows
        kernel_seconds[r.type] = get(kernel_seconds, r.type, 0.0) + r.seconds
    end
    all_intervals = interval.(activities)
    span = isempty(all_intervals) ? 0.0 : maximum(last, all_intervals) - minimum(first, all_intervals)
    busy = covered(all_intervals)
    totals = (; traced_seconds = span / evaluations,
              kernel_seconds,
              copy_seconds = (busy - covered(interval.(kernels))) / evaluations,
              copy_total_seconds = sum(duration, copies; init = 0.0) / evaluations,
              copies = length(copies) / evaluations,
              idle_seconds = (span - busy) / evaluations,
              launches = length(kernels) / evaluations)

    return (; kernels = rows, totals)
end

"""
    record_breakdown!(activities, breakdowns, result, evaluations; unit = "time step")

Push to `breakdowns` the kernel breakdown of the benchmark whose `BenchmarkResult` is
`result`, from the device activity `activities()` returns (nothing without a profile). A
failure is logged rather than failing the run, whose results are already saved.
"""
function record_breakdown!(activities, breakdowns, result, evaluations; unit = "time step")
    try
        profile = activities()
        isnothing(profile) && return breakdowns
        breakdown = kernel_breakdown(profile, evaluations)
        config = Dict(string(key) => getproperty(result, key)
                      for key in (:float_type, :advection, :closure, :dynamics, :microphysics,
                                  :backend, :checkpointing, :mode, :grid_size))
        push!(breakdowns, (; schema = KERNEL_BREAKDOWN_SCHEMA,
                           benchmark = result.name,
                           unit,
                           evaluations,
                           step_seconds = result.time_per_step_seconds,
                           compile_seconds = (; total = result.compile_time_seconds,
                                              tracing = result.compile_tracing_time_seconds,
                                              mlir = result.compile_mlir_time_seconds,
                                              xla = result.compile_xla_time_seconds),
                           config,
                           result.metadata,
                           breakdown.totals,
                           breakdown.kernels))
        @info @sprintf("Kernel breakdown of %s: %d kernels, %.3f ms of kernels per %s",
                       result.name, length(breakdown.kernels),
                       1e3 * sum(values(breakdown.totals.kernel_seconds); init = 0.0), unit)
    catch err
        @warn "No kernel breakdown for $(result.name)" exception = (err, catch_backtrace())
    end
    return breakdowns
end

"""
    write_kernel_breakdowns(breakdowns; output_file = "kernel_breakdown.json")

Write `breakdowns` to `output_file`, and to the same name with a `.md` extension a Markdown
table of their totals with the ten longest kernels of each, for the job summary.
"""
function write_kernel_breakdowns(breakdowns; output_file = "kernel_breakdown.json")
    isempty(breakdowns) && return nothing
    open(io -> JSON.json(io, breakdowns), output_file, "w")

    ms(seconds) = @sprintf("%.2f", 1e3 * seconds)
    open(replace(output_file, ".json" => ".md"), "w") do io
        println(io, "## Kernel breakdowns\n")
        println(io, "GPU time per time step or evaluation, from the profile. Copies count only where no kernel runs.\n")
        println(io, "| Benchmark | Per | Measured (ms) | Traced (ms) | Kernels (ms) | Copies (ms) | Idle (ms) | Launches | Distinct kernels |")
        println(io, "|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for b in breakdowns
            t = b.totals
            println(io, "| `$(b.benchmark)` | $(b.unit) | $(ms(b.step_seconds)) | $(ms(t.traced_seconds)) | ",
                    "$(ms(sum(values(t.kernel_seconds); init = 0.0))) | $(ms(t.copy_seconds)) | $(ms(t.idle_seconds)) | ",
                    "$(round(t.launches; digits = 1)) | $(length(b.kernels)) |")
        end
        for b in breakdowns
            println(io, "\n<details><summary><code>$(b.benchmark)</code>: ten longest kernels</summary>\n")
            println(io, "| Kernel | Type | XLA operation | ms per $(b.unit) | Launches per $(b.unit) |")
            println(io, "|---|---|---|---:|---:|")
            for k in first(b.kernels, 10)
                println(io, "| `$(first(k.name, 100))` | $(k.type) | $(isempty(k.operation) ? "—" : "`$(k.operation)`") | ",
                        "$(ms(k.seconds)) | $(round(k.launches; digits = 1)) |")
            end
            println(io, "\n</details>")
        end
    end
    @info "$(length(breakdowns)) kernel breakdowns saved to $output_file"
    return nothing
end
