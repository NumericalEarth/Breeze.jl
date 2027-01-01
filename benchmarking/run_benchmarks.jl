#####
##### Breeze.jl Benchmark Script
#####
##### This script runs the convective boundary layer benchmark case
##### with configurable parameters via command-line arguments.
##### Default device is GPU.
#####
##### Modes:
#####   - benchmark: Quick performance benchmarks (default)
#####   - simulate: Full runs with output for validation
#####
##### Usage (benchmark mode):
#####   julia --project run_benchmarks.jl                          # Default: 64³, GPU, Float32, WENO5
#####   julia --project run_benchmarks.jl --size=128^3             # 128³ grid on GPU
#####   julia --project run_benchmarks.jl --size="64^3, 128^3"     # Multiple sizes
#####
##### Usage (simulate mode):
#####   julia --project run_benchmarks.jl --mode=simulate --size=128^3 --stop_time=2.0
#####   julia --project run_benchmarks.jl --mode=simulate --size=256^3 --stop_time=1.0 --output_interval=5
#####

using ArgParse: @add_arg_table!, ArgParseSettings, parse_args
using BreezeBenchmarks: convective_boundary_layer, benchmark_time_stepping, run_benchmark_simulation, BenchmarkResult
using BreezeBenchmarks: checkpointing_label
using BreezeBenchmarks: scalar_tendency_problem, scalar_tendency_ad_problem, model_tendency_problem, benchmark_tendency
using JSON: JSON
using BFloat16s: BFloat16
using Oceananigans
using Oceananigans.TurbulenceClosures: SmagorinskyLilly, DynamicSmagorinsky

using Breeze
using Breeze: CompressibleDynamics, SplitExplicitTimeDiscretization, ExplicitTimeStepping
using Breeze.Microphysics: NonEquilibriumCloudFormation

# Reactant must be loaded before CUDA so that ReactantCUDAExt activates with
# CUDA's kernel compilation hooks correctly registered.
using Reactant: Reactant
using Oceananigans.Architectures: ReactantState
using CUDA: CUDABackend
using AMDGPU: ROCBackend

# `--profile_kernels`: per-kernel GPU times of the vanilla cases, after every case is timed
include(joinpath(@__DIR__, "kernel_profiling", "kernel_profiling.jl"))
using Metal: MetalBackend

# Load CloudMicrophysics extension for OneMomentCloudMicrophysics
using CloudMicrophysics: CloudMicrophysics
const CMExt = Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt)
using .CMExt: OneMomentCloudMicrophysics
include("src/moist_convection.jl")

using Printf: @printf, @sprintf
using Dates: DateTime, now, UTC

#####
##### Argument parsing
#####

# Helper functions to refer to the various GPU backends
CUDAGPU() = GPU(CUDABackend())
MetalGPU() = GPU(MetalBackend())
ROCGPU() = GPU(ROCBackend())

function parse_commandline()
    s = ArgParseSettings(
        description = "Run Breeze.jl benchmarks with configurable parameters.",
        version = "0.1.0",
        add_version = true
    )

    @add_arg_table! s begin
        "--mode"
            help = "Mode: 'benchmark' for quick performance tests, 'simulate' for full runs with output, " *
                   "'scalar_tendency' for the bare scalar WENO kernel, 'scalar_tendency_ad' for its reverse-mode " *
                   "gradient, or 'model_tendency' for the full-model compute_tendencies! (all have no Simulation " *
                   "and run vanilla vs Reactant)"
            arg_type = String
            default = "benchmark"

        "--size"
            help = "Grid size as NxxNyxNz (e.g., 128x128x128) or N^3 for cubic (e.g., 64^3). " *
                   "Multiple sizes can be specified as comma-separated list."
            arg_type = String
            default = "64^3"

        "--device"
            help = "Device to run on: CPU, GPU, or TPU (TPU requires --backend reactant)"
            arg_type = String
            default = "GPU"

        "--configuration"
            help = "Benchmark configuration: convective_boundary_layer or moist_convection"
            arg_type = String
            default = "convective_boundary_layer"

        "--float_type"
            help = "Floating point type: Float32, Float64, or BFloat16. " *
                   "Multiple types can be specified as comma-separated list."
            arg_type = String
            default = "Float32"

        "--advection"
            help = "Advection scheme: nothing, Centered2, WENO5, WENO9, bounded_WENO5. " *
                   "Multiple schemes can be specified as comma-separated list."
            arg_type = String
            default = "WENO5"

        "--microphysics"
            help = "Microphysics scheme: nothing, SaturationAdjustment, " *
                   "MixedPhaseEquilibrium, WarmPhaseEquilibrium, " *
                   "1M_WarmEquilibrium, 1M_MixedEquilibrium, " *
                   "1M_WarmNonEquilibrium, 1M_MixedNonEquilibrium, P3 (moist_convection). " *
                   "Multiple schemes can be specified as comma-separated list."
            arg_type = String
            default = "nothing"

        "--dynamics"
            help = "Dynamics formulation: anelastic, compressible_explicit, compressible_splitexplicit. " *
                   "Multiple can be specified as comma-separated list."
            arg_type = String
            default = "anelastic"

        "--substeps"
            help = "Acoustic substeps per time step for compressible_splitexplicit dynamics."
            arg_type = Int
            default = 12

        "--timestepper"
            help = "Outer time stepper for compressible_splitexplicit dynamics: AcousticRungeKutta3 or " *
                   "MultirateInfinitesimalStep."
            arg_type = String
            default = "AcousticRungeKutta3"

        "--grid_type"
            help = "Grid for the convective boundary layer: rectilinear, or latitude_longitude (the same box " *
                   "on a LatitudeLongitudeGrid, with SphericalCoriolis). Defaults to latitude_longitude " *
                   "with --ad and to rectilinear otherwise."
            arg_type = String
            default = ""

        "--closure"
            help = "Turbulence closure: nothing, SmagorinskyLilly, DynamicSmagorinsky. " *
                   "Multiple closures can be specified as comma-separated list."
            arg_type = String
            default = "nothing"

        "--backend"
            help = "Execution backend: vanilla (eager KA / CUDA) or reactant (compiled via Reactant). " *
                   "Multiple backends can be specified as comma-separated list."
            arg_type = String
            default = "vanilla"

        "--topology"
            help = "Grid topology: PPB (Periodic, Periodic, Bounded) or PBB (Periodic, Bounded, Bounded). " *
                   "Multiple topologies can be specified as comma-separated list."
            arg_type = String
            default = "PPB"

        "--simplified"
            help = "Omit the geostrophic body forcing and field-dependent surface drag BCs " *
                   "from the convective_boundary_layer case. Required for Reactant runs since " *
                   "those forcings do not currently materialize on ReactantState."
            action = :store_true

        "--ad"
            help = "Benchmark the forward+backward (Enzyme reverse-mode) pass through the " *
                   "stepping loop instead of forward only. Reactant backend only."
            action = :store_true

        "--checkpoints"
            help = "Loop checkpointing for the AD reverse pass (--ad only): number of checkpoints, " *
                   "'auto' (isqrt(time_steps)), or 'none' (keep the whole tape). " *
                   "Multiple values can be specified as comma-separated list; each is a separate compile."
            arg_type = String
            default = "auto"

        "--kernels"
            help = "How the Reactant backend compiles the model's kernels: 'raise' (raise them to StableHLO, " *
                   "the default), 'noraise' (forward only: keep them as kernel calls) or 'kernelad' (keep them as " *
                   "kernel calls through Reactant's optimize=:kernelad pipeline, from EnzymeAD/Reactant.jl#3472; " *
                   "with --ad it differentiates the kernel bodies themselves). Comma-separated for multiple; each is a separate compile."
            arg_type = String
            default = "raise"

        "--profile_kernels"
            help = "After every case is timed and saved, profile the GPU kernels of each vanilla " *
                   "time-stepping case with CUDA.@profile, in the same process so no kernel is " *
                   "recompiled; writes kernel_profile.json and kernel_profile.md (benchmark mode, " *
                   "--device GPU, without --ad)."
            action = :store_true

        "--profile"
            help = "After each Reactant time-stepping case is timed, run its compiled program once " *
                   "more under Reactant's xprof profiler, writing the trace to " *
                   "profiles/<benchmark name>/ (benchmark mode). The timed run is not profiled."
            action = :store_true

        "--dump_mlir"
            help = "Dump the input and output of every MLIR pass pipeline of each Reactant " *
                   "time-stepping compile to mlir_dumps/<benchmark name>/ (benchmark mode). " *
                   "Writing the dumps adds to the recorded compile time."
            action = :store_true

        "--checkpointing_mode"
            help = "How an integer --checkpoints value is interpreted (--ad only): 'binomial' " *
                   "(revolve schedule with a budget of n checkpoints) or 'periodic' (n evenly spaced checkpoints)."
            arg_type = String
            default = "binomial"

        "--time_steps"
            help = "Number of time steps (benchmark mode only)"
            arg_type = Int
            default = 100

        "--warmup_steps"
            help = "Number of warmup time steps (benchmark mode only)"
            arg_type = Int
            default = 10

        "--dt"
            help = "Time step size in seconds"
            arg_type = Float64
            default = 0.5

        "--stop_time"
            help = "Simulation stop time in hours (simulate mode only)"
            arg_type = Float64
            default = 2.0

        "--output_interval"
            help = "Output interval in minutes (simulate mode only)"
            arg_type = Float64
            default = 10.0

        "--output"
            help = "Output JSON filename for benchmark results"
            arg_type = String
            default = "benchmark_results.json"

        "--output_dir"
            help = "Directory for simulation output files (simulate mode only)"
            arg_type = String
            default = "."

        "--clear"
            help = "Clear existing results file before writing"
            action = :store_true
    end

    return parse_args(s)
end

#####
##### Parsing utilities for comma-separated lists
#####

"""
    parse_list(str)

Parse a comma-separated string into a vector of trimmed strings.
"""
function parse_list(str::AbstractString)
    return [strip(s) for s in split(str, ",")]
end

"""
    parse_size(size_str)

Parse a size string into a tuple (Nx, Ny, Nz).
Formats: "128x128x128" or "64^3" (cubic shorthand).
"""
function parse_size(size_str)
    if occursin("^3", size_str)
        N = parse(Int, replace(size_str, "^3" => ""))
        return (N, N, N)
    end
    parts = split(size_str, "x")
    length(parts) == 3 || error("Invalid size: $size_str. Use NxNyxNz or N^3.")
    return Tuple(parse(Int, p) for p in parts)
end

#####
##### Factory functions to create schemes from names
#####
##### Uses @eval with Symbol to convert strings like "CPU" -> CPU()
#####

# Simple constructors: "CPU" -> CPU(), "Float32" -> Float32
make_architecture(name) = eval(Meta.parse(name))()
make_float_type(name) = @eval $(Symbol(name))

"""
    make_backend_arch(backend, device)

Return the architecture instance to build the model on, given a backend name
("vanilla" or "reactant") and a device name ("CPU", "GPU", or "TPU"). For
Reactant we also set the default backend so XLA targets the requested device.
The vanilla (eager KernelAbstractions/CUDA) backend has no TPU path.
"""
function make_backend_arch(backend, device)
    if backend == "vanilla"
        device == "TPU" && error("vanilla backend cannot target TPU; use --backend reactant")
        return make_architecture(device)
    elseif backend == "reactant"
        reactant_backend = device == "GPU" ? "gpu" : device == "TPU" ? "tpu" : "cpu"
        Reactant.set_default_backend(reactant_backend)
        return ReactantState()
    else
        error("Unknown backend: $backend. Use 'vanilla' or 'reactant'.")
    end
end

"""
    make_checkpointing(name, mode, time_steps)

Map a `--checkpoints` entry to the value passed as `checkpointing` to
`benchmark_time_stepping`: `"auto"` -> `Reactant.Periodic(isqrt(time_steps))`
(Reactant's default for a static loop), `"none"` -> `false`, and an integer
`n` -> `Reactant.Periodic(n)` or `Reactant.Binomial(n)` according to `mode`.
"""
function make_checkpointing(name, mode, time_steps)
    name == "auto" && return Reactant.Periodic(isqrt(time_steps))
    name == "none" && return false
    n = tryparse(Int, name)
    isnothing(n) && error("Unknown checkpoints value: $name. Use an integer, 'auto', or 'none'.")
    if mode == "periodic"
        return Reactant.Periodic(n)
    elseif mode == "binomial"
        return Reactant.Binomial(n)
    else
        error("Unknown checkpointing_mode: $mode. Use 'periodic' or 'binomial'.")
    end
end

"""
    make_topology(name)

Map a short topology label to an Oceananigans topology tuple.
"PPB" -> (Periodic, Periodic, Bounded); "PBB" -> (Periodic, Bounded, Bounded).
"""
function make_topology(name)
    if name == "PPB"
        return (Periodic, Periodic, Bounded)
    elseif name == "PBB"
        return (Periodic, Bounded, Bounded)
    else
        error("Unknown topology: $name. Use 'PPB' or 'PBB'.")
    end
end

# Advection: parse "WENO5" -> WENO(FT; order=5), "Centered2" -> Centered(FT; order=2)
function make_advection(name, FT)
    name == "nothing" && return nothing
    name == "bounded_WENO5" && return WENO(FT; order=5, bounds=(0, Inf))

    # Parse scheme name and order from strings like "WENO5", "Centered2"
    m = match(r"^([A-Za-z]+)(\d+)$", name)
    isnothing(m) && error("Unknown advection: $name. Use WENO5, WENO9, Centered2, or bounded_WENO5.")
    scheme = @eval $(Symbol(m[1]))
    order = parse(Int, m[2])
    return scheme(FT; order)
end

# Closures: "SmagorinskyLilly" -> SmagorinskyLilly(FT)
make_closure(name, FT) = name == "nothing" ? nothing : (@eval $(Symbol(name)))(FT)

# Dynamics: "anelastic", "compressible_explicit", "compressible_splitexplicit"
function make_dynamics(name::AbstractString, FT::Type; substeps = 12)
    if name == "anelastic"
        return nothing  # sentinel; convective_boundary_layer handles anelastic by default
    elseif name == "compressible_explicit"
        return CompressibleDynamics(ExplicitTimeStepping())
    elseif name == "compressible_splitexplicit"
        return CompressibleDynamics(SplitExplicitTimeDiscretization(FT; substeps))
    else
        error("Unknown dynamics: $name. Use anelastic, compressible_explicit, or compressible_splitexplicit.")
    end
end

# Microphysics: supports 0M saturation adjustment and 1M bulk schemes
function make_microphysics(name, FT=Float32)
    name == "nothing" && return nothing

    # 0M Saturation adjustment schemes
    if name == "SaturationAdjustment"
        return SaturationAdjustment()
    elseif name == "MixedPhaseEquilibrium"
        return SaturationAdjustment(; equilibrium=MixedPhaseEquilibrium())
    elseif name == "WarmPhaseEquilibrium"
        return SaturationAdjustment(; equilibrium=WarmPhaseEquilibrium())

    # 1M schemes with saturation adjustment (equilibrium cloud formation)
    elseif name == "1M_WarmEquilibrium"
        cloud_formation = SaturationAdjustment(; equilibrium=WarmPhaseEquilibrium())
        return OneMomentCloudMicrophysics(FT; cloud_formation)
    elseif name == "1M_MixedEquilibrium"
        cloud_formation = SaturationAdjustment(; equilibrium=MixedPhaseEquilibrium())
        return OneMomentCloudMicrophysics(FT; cloud_formation)

    # 1M schemes with non-equilibrium cloud formation (prognostic cloud condensate)
    elseif name == "1M_WarmNonEquilibrium"
        cloud_formation = NonEquilibriumCloudFormation(nothing, nothing)  # warm-phase only
        return OneMomentCloudMicrophysics(FT; cloud_formation)
    elseif name == "1M_MixedNonEquilibrium"
        cloud_formation = NonEquilibriumCloudFormation(nothing, nothing)  # will get ice from categories
        # For mixed-phase, we need to specify ice formation
        categories = CMExt.one_moment_cloud_microphysics_categories(FT)
        cloud_formation = NonEquilibriumCloudFormation(nothing, categories.parameters.cloud.ice)
        return OneMomentCloudMicrophysics(FT; cloud_formation, categories)
    else
        error("Unknown microphysics: $name")
    end
end

#####
##### Main benchmarking logic
#####

function run_benchmarks(args; kernel_cases = [])
    mode = args["mode"]
    device = args["device"]
    configuration = args["configuration"]

    # Parse lists from arguments
    sizes = [parse_size(s) for s in parse_list(args["size"])]
    float_types = [make_float_type(s) for s in parse_list(args["float_type"])]
    dynamics_names = parse_list(args["dynamics"])
    advections = parse_list(args["advection"])
    closures = parse_list(args["closure"])
    microphysics_schemes = parse_list(args["microphysics"])
    backends = parse_list(args["backend"])
    topologies = parse_list(args["topology"])

    # Mode-specific parameters
    Δt = args["dt"]
    time_steps = args["time_steps"]
    grid_type = isempty(args["grid_type"]) ? (args["ad"] ? "latitude_longitude" : "rectilinear") : args["grid_type"]
    warmup_steps = args["warmup_steps"]
    stop_time = args["stop_time"] * 3600  # Convert hours to seconds
    output_interval = args["output_interval"] * 60  # Convert minutes to seconds
    output_dir = args["output_dir"]

    # Checkpointing only matters for the AD reverse pass; without --ad run a
    # single pass so the product below does not duplicate forward benchmarks.
    checkpointings = if args["ad"]
        [make_checkpointing(s, args["checkpointing_mode"], time_steps) for s in parse_list(args["checkpoints"])]
    else
        [true]
    end

    # Kernel modes only apply to the Reactant time-stepping benchmark; Enzyme differentiates
    # unraised kernels only through kernelad, so noraise is forward only. kernelad runs in both.
    kernel_modes = parse_list(args["kernels"])
    for kernels in kernel_modes
        kernels in ("raise", "noraise", "kernelad") ||
            error("Unknown --kernels value: $kernels. Use 'raise', 'noraise' or 'kernelad'.")
        args["ad"] && kernels == "noraise" && error("--kernels noraise is forward only; use kernelad with --ad")
    end

    results = []

    println("=" ^ 95)
    println("Breeze.jl Benchmark Suite")
    println("=" ^ 95)
    println("Date: ", now(UTC))
    println("Mode: ", mode)
    println("Device: ", device)
    println("Backends: ", backends)
    println("Topologies: ", topologies)
    println("Sizes: ", sizes)
    println("Float types: ", float_types)
    println("Dynamics: ", dynamics_names)
    println("Advection schemes: ", advections)
    println("Closures: ", closures)
    println("Microphysics: ", microphysics_schemes)
    if mode == "benchmark"
        println("Time steps: ", time_steps, " (warmup: ", warmup_steps, ")")
        args["ad"] && println("AD checkpointing: ", args["checkpoints"], " (", args["checkpointing_mode"], ")")
        println("Kernels (Reactant): ", kernel_modes)
    else
        println("Stop time: ", args["stop_time"], " hours")
        println("Output interval: ", args["output_interval"], " minutes")
    end
    println("Δt: ", Δt, " s")
    println("=" ^ 95)
    println()

    # Loop over all combinations using Iterators.product
    for (backend_name, topo_name, (Nx, Ny, Nz), FT, dyn_name, adv_name, cls_name, micro_name, checkpointing, kernels) in
            Iterators.product(backends, topologies, sizes, float_types, dynamics_names, advections, closures, microphysics_schemes, checkpointings, kernel_modes)

        # Vanilla, the simulation and the tendency modes (which sweep raise themselves) run once,
        # not per kernel mode
        reactant_stepping = backend_name == "reactant" && mode == "benchmark"
        !reactant_stepping && kernels != first(kernel_modes) && continue

        # Set floating point precision so constructors pick up the right default
        Oceananigans.defaults.FloatType = FT

        # Build benchmark name
        size_str = "$(Nx)x$(Ny)x$(Nz)"
        ft_str = FT == Float32 ? "F32" : FT == Float64 ? "F64" : "BF16"
        mode_suffix = args["ad"] ? "_AD_$(checkpointing_label(checkpointing))" : ""
        # Only non-raising kernel modes show in the name and the backend label, so the existing
        # raising names stay as they are
        raising = !reactant_stepping || kernels == "raise"
        kernels_suffix = raising ? "" : "_$(kernels)"
        backend_label = raising ? backend_name : kernels == "noraise" ? "reactant raise=false" : "reactant $kernels"

        # Tendency modes time a tendency evaluation with no Simulation.
        # "scalar_tendency" uses the bare scalar WENO kernel (no model);
        # "model_tendency" uses the full-model compute_tendencies!. Both run on
        # both backends so the Reactant-compiled XLA program can be compared
        # against the eager vanilla launch. Handled up front; the model-stepping
        # path below is skipped.
        if mode in ("scalar_tendency", "scalar_tendency_ad", "model_tendency")
            m = match(r"^WENO(\d+)$", adv_name)
            isnothing(m) && error("$mode mode supports WENO<order> advection, got $adv_name")
            order = parse(Int, m[1])

            label, problem = mode == "scalar_tendency"    ? ("ScalarTendency",   scalar_tendency_problem) :
                             mode == "scalar_tendency_ad" ? ("ScalarTendencyAD", scalar_tendency_ad_problem) :
                                                            ("ModelTendency",    model_tendency_problem)
            arch = make_backend_arch(backend_name, device)
            topology = make_topology(topo_name)

            # Reactant additionally compares raise=true vs raise=false (the
            # latter keeps kernels as XLA custom calls instead of raising them to
            # StableHLO), and, next to raise=false, the optimize=:kernelad
            # pipeline, which also keeps the kernels as kernel calls. Unraised
            # kernels need the CUDA custom-call path, so they are skipped on TPU.
            # AD differentiates either the raised kernels or, with kernelad, the
            # kernel bodies; raise=false alone cannot be differentiated. Vanilla
            # is eager — raise does not apply.
            configs = if backend_name == "reactant"
                raised = ("reactant raise=true", "reactant-raise", true, true)
                kernelad = ("reactant kernelad", "reactant-kernelad", false, :kernelad)
                if device == "TPU"
                    [raised]
                elseif mode == "scalar_tendency_ad"
                    [raised, kernelad]
                else
                    [raised, ("reactant raise=false", "reactant-noraise", false, true), kernelad]
                end
            else
                [(backend_name, backend_name, true, true)]
            end

            for (backend_label, tag, raise, optimize) in configs
                name = "$(label)_$(size_str)_$(ft_str)_$(adv_name)_$(topo_name)_$(tag)"
                println("\n", "-" ^ 70)
                println("Running: $name")
                println("-" ^ 70)

                # On Reactant, dump all MLIR (every compile stage) and the xprof
                # profiles into per-case subdirectories so each stays separate;
                # saved as CI artifacts (GB-25 pattern). Vanilla does not compile
                # through Reactant, so neither is produced there.
                profile_dir = nothing
                if get(ENV, "GITHUB_ACTIONS", "false") == "true" && backend_name == "reactant"
                    Reactant.MLIR.IR.DUMP_MLIR_DIR[] = mkpath(joinpath(@__DIR__, "mlir_dumps", "$(label)_$(adv_name)_$(tag)"))
                    Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true
                    profile_dir = mkpath(joinpath(@__DIR__, "profiles", "$(label)_$(adv_name)_$(tag)"))
                end

                tendency!, tendency_args, tendency_grid = problem(arch;
                                                                  Nx, Ny, Nz,
                                                                  order,
                                                                  float_type = FT,
                                                                  topology)
                push!(results, benchmark_tendency(tendency!, tendency_args, tendency_grid;
                                                  nrepeat = time_steps,
                                                  name,
                                                  advection = adv_name,
                                                  backend = backend_label,
                                                  mode,
                                                  raise,
                                                  optimize,
                                                  profile_dir))
            end
            continue
        end

        # Only non-default grids, substep counts and time steppers show in the name, so the existing names stay as they are
        grid_suffix = grid_type == "rectilinear" ? "" : "_LatLon"
        split_explicit = dyn_name == "compressible_splitexplicit"
        substeps_suffix = split_explicit && args["substeps"] != 12 ? "_N$(args["substeps"])" : ""
        timestepper = split_explicit ? Symbol(args["timestepper"]) : nothing
        timestepper_suffix = split_explicit && timestepper !== :AcousticRungeKutta3 ? "_$(timestepper)" : ""
        name = "CBL_$(size_str)_$(ft_str)_$(dyn_name)$(substeps_suffix)$(timestepper_suffix)_$(adv_name)_$(cls_name)_$(micro_name)_$(topo_name)$(grid_suffix)_$(backend_name)$(mode_suffix)$(kernels_suffix)"

        # Create arch (backend-aware) and schemes
        arch = make_backend_arch(backend_name, device)
        topology = make_topology(topo_name)
        dynamics = make_dynamics(dyn_name, FT; substeps = args["substeps"])
        advection = make_advection(adv_name, FT)
        closure = make_closure(cls_name, FT)
        microphysics = micro_name == "P3" ? PredictedParticlePropertiesMicrophysics(FT) : make_microphysics(micro_name, FT)

        # Create model based on configuration, through a function so that --profile_kernels
        # can rebuild it once every case is timed
        if configuration == "moist_convection"
            FT === Float32 && adv_name == "WENO5" && cls_name == "nothing" && topo_name == "PPB" &&
                backend_name == "vanilla" && grid_type == "rectilinear" && !args["simplified"] ||
                error("moist_convection requires vanilla Float32, WENO5, no closure and a rectilinear PPB grid")
            if split_explicit
                timestepper === :MultirateInfinitesimalStep || error("Terrain cases require MultirateInfinitesimalStep")
                micro_name in ("1M_MixedNonEquilibrium", "P3") || error("Select 1M_MixedNonEquilibrium or P3")
            else
                dyn_name == "anelastic" && micro_name == "P3" || error("The flat case requires anelastic P3")
            end
            prefix = !split_explicit ? "Flat" : micro_name == "P3" ? "Terrain_AIVA_ecCKD4" : "Terrain_AIVA"
            name = replace(name, "CBL_" => "$(prefix)_"; count=1)
            build_model = () -> moist_convection(arch, FT, (Nx, Ny, Nz), dynamics, microphysics)
        elseif configuration == "convective_boundary_layer"
            micro_name == "P3" && error("Use --configuration moist_convection for P3")
            build_model = () -> convective_boundary_layer(arch;
                                                          Nx, Ny, Nz,
                                                          float_type = FT,
                                                          dynamics,
                                                          timestepper,
                                                          advection,
                                                          closure,
                                                          microphysics,
                                                          topology,
                                                          grid_type = Symbol(grid_type),
                                                          simplified = args["simplified"],
                                                          )
        else
            error("Unknown configuration: $configuration")
        end
        println("\n", "-" ^ 70)
        println("Running: $name")
        println("-" ^ 70)

        model = build_model()

        # One directory per case, so cases compiled in one run keep their dumps apart
        if args["dump_mlir"] && reactant_stepping
            Reactant.MLIR.IR.DUMP_MLIR_DIR[] = mkpath(joinpath(@__DIR__, "mlir_dumps", name))
            Reactant.MLIR.IR.DUMP_MLIR_ALWAYS[] = true
        end

        profile_dir = args["profile"] && reactant_stepping ? mkpath(joinpath(@__DIR__, "profiles", name)) : nothing

        # Run based on mode
        result = if mode == "benchmark"
            benchmark_time_stepping(model;
                                    time_steps,
                                    Δt,
                                    warmup_steps,
                                    name,
                                    verbose=true,
                                    advection=adv_name,
                                    closure=cls_name,
                                    dynamics=dyn_name,
                                    microphysics=micro_name,
                                    backend=backend_label,
                                    ad=args["ad"],
                                    kernels,
                                    checkpointing,
                                    profile_dir,
                                    )
        elseif mode == "simulate"
            run_benchmark_simulation(model;
                                     stop_time,
                                     Δt,
                                     output_interval,
                                     output_dir,
                                     name,
                                     verbose=true,
                                     advection=adv_name,
                                     closure=cls_name,
                                     dynamics=dyn_name,
                                     microphysics=micro_name,
                                     )
        else
            error("Unknown mode: $mode. Use 'benchmark', 'simulate', 'scalar_tendency', 'scalar_tendency_ad', or 'model_tendency'.")
        end
        if configuration == "moist_convection"
            all(isfinite, interior(model.temperature)) || error("Nonfinite temperature after $name")
        end
        push!(results, result)

        # Profiled by `main` once every case is timed and saved; see kernel_profiling/
        if args["profile_kernels"] && mode == "benchmark" && backend_name == "vanilla" && device == "GPU" && !args["ad"]
            push!(kernel_cases, (; name, build_model, float_type = FT, Δt, warmup_steps, time_steps,
                                 advection = adv_name, closure = cls_name, dynamics = dyn_name,
                                 microphysics = micro_name))
        end
    end

    return results
end

#####
##### Main entry point
#####

function main()
    args = parse_commandline()
    kernel_cases = []
    results = run_benchmarks(args; kernel_cases)

    #####
    ##### Summary table
    #####

    println("\n", "=" ^ 105)
    println("BENCHMARK SUMMARY")
    println("=" ^ 105)
    println()

    @printf("%-60s %8s %10s %14s %12s %10s %15s\n",
            "Benchmark", "Float", "Backend", "Grid", "Time/Step", "Steps/s", "Points/s")
    println("-" ^ 130)

    for r in results
        grid_str = "$(r.grid_size[1])×$(r.grid_size[2])×$(r.grid_size[3])"
        backend_str = r isa BenchmarkResult ? r.backend : ""
        @printf("%-60s %8s %10s %14s %10.4f ms %10.2f %15.2e\n",
            r.name,
            r.float_type,
            backend_str,
            grid_str,
            r.time_per_step_seconds * 1000,
            r.steps_per_second,
            r.grid_points_per_second
        )
    end

    println("=" ^ 130)

    #####
    ##### Save results to JSON
    #####

    if !isempty(results)
        output_file = args["output"]
        clear_file = args["clear"]

        # Load existing results or start fresh
        all_entries = if clear_file || !isfile(output_file)
            if clear_file && isfile(output_file)
                println("\nCleared existing results file: $output_file")
            end
            results
        else
            # Read existing file and append
            existing_data = JSON.parse(read(output_file))
            println("\nAppending to existing results file: $output_file")
            vcat(existing_data, results)
        end

        # Write all results to JSON
        open(output_file, "w") do io
            JSON.json(io, all_entries; pretty=true)
        end

        println("Results saved to: $output_file ($(length(results)) new, $(length(all_entries)) total)")

        # Generate markdown report from the full JSON data
        md_file = replace(output_file, ".json" => ".md")
        generate_markdown_report(md_file, JSON.parse(read(output_file)))
        println("Markdown report saved to: $md_file")
    end

    #####
    ##### Kernel profiles, once every case is timed and saved
    #####

    if !isempty(kernel_cases)
        try
            write_kernel_profiles(profile_kernels(kernel_cases))
        catch err
            # A profiler failure must not fail the run, whose results above are already saved
            @error "Kernel profiling failed" exception = (err, catch_backtrace())
        end
    end

    println("Benchmarks completed at ", now(UTC), "Z")
end

"""
Generate a markdown report from benchmark results.
"""
function generate_markdown_report(filename, entries)
    open(filename, "w") do io
        println(io, "# Breeze.jl Benchmark Results")
        println(io)

        # Get metadata from the most recent entry
        if !isempty(entries)
            metadata = entries[end]["metadata"]

            println(io, "## System Information")
            println(io)
            println(io, "| Property | Value |")
            println(io, "|----------|-------|")
            println(io, "| Julia | ", metadata["julia_version"], " |")
            println(io, "| Oceananigans | ", metadata["oceananigans_version"], " |")
            println(io, "| Breeze | ", metadata["breeze_version"], " |")
            println(io, "| Architecture | ", metadata["architecture"], " |")
            println(io, "| CPU | ", metadata["cpu_model"], " |")
            println(io, "| Threads | ", metadata["num_threads"], " |")
            if !isnothing(metadata["gpu_name"])
                println(io, "| GPU | ", metadata["gpu_name"], " |")
                println(io, "| CUDA | ", metadata["cuda_version"], " |")
            end
            println(io, "| Hostname | ", metadata["hostname"], " |")
            for (name, version) in sort!(collect(get(metadata, "package_versions", Dict{String, Any}())))
                name == "Oceananigans" && continue  # already listed above
                println(io, "| ", name, " | ", version, " |")
            end
            println(io)
        end

        println(io, "## Results")
        println(io)
        println(io, "| Benchmark | Float | Backend | Grid | Time/Step (ms) | Host time/step (ms) | Host allocations/step | GC (ms) | Steps/s | Points/s | Compile (s) | Peak XLA GPU memory | Timestamp |")
        println(io, "|-----------|-------|---------|------|----------------|---------------------|-----------------------|---------|---------|----------|-------------|---------------------|-----------|")

        for entry in entries
            grid = entry["grid_size"]
            grid_str = "$(grid[1])×$(grid[2])×$(grid[3])"
            timestamp = entry["metadata"]["timestamp"]
            backend = get(entry, "backend", "")
            compile_time = get(entry, "compile_time_seconds", 0.0)

            peak = get(entry, "peak_gpu_memory_bytes", nothing)
            peak_str = isnothing(peak) ? "—" : Base.format_bytes(peak)

            # Host-side cost of a step: when the host time is close to the time per step,
            # the benchmark measures the host rather than the device. Entries from older
            # results, simulations, and Reactant runs don't have (all of) these numbers.
            host_time = get(entry, "host_time_per_step_seconds", 0.0)
            host_time_str = host_time > 0 ? @sprintf("%.2f", 1000 * host_time) : "—"
            host_allocations_str, gc_str = if haskey(entry, "allocated_bytes_per_step")
                (Base.format_bytes(round(Int, entry["allocated_bytes_per_step"])),
                 @sprintf("%.1f", 1000 * entry["gc_time_seconds"]))
            else
                ("—", "—")
            end

            @printf(io, "| `%s` | %s | %s | %s | %.2f | %s | %s | %s | %.2f | %.2e | %.3f | %s | %s |\n",
                    entry["name"],
                    entry["float_type"],
                    backend,
                    grid_str,
                    entry["time_per_step_seconds"] * 1000,
                    host_time_str,
                    host_allocations_str,
                    gc_str,
                    entry["steps_per_second"],
                    entry["grid_points_per_second"],
                    compile_time,
                    peak_str,
                    timestamp)
        end
    end
end

# Run when invoked as script
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
