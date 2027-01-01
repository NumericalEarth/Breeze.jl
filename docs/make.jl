using Breeze
using RRTMGP, CloudMicrophysics # to load Breeze extensions
using NumericalRadiation: NumericalRadiation # qualified: NumericalRadiation also exports a ThermodynamicConstants
using NCDatasets # for the RRTMGP and ecCKD lookup tables
using Documenter
using DocumenterCitations
using Pkg.Artifacts: ensure_artifact_installed
using DocumenterCodeBlocks: CodeBlocks
using DocumenterLandingPage: LandingPage

using CairoMakie
CairoMakie.activate!(type = "png")
set_theme!(Theme(linewidth = 3))

DocMeta.setdocmeta!(Breeze, :DocTestSetup, :(using Breeze); recursive=true)

bib_filepath = joinpath(@__DIR__, "src", "breeze.bib")
bib = CitationBibliography(bib_filepath, style=:authoryear)

examples_src_dir = joinpath(@__DIR__, "..", "examples")
literated_dir = joinpath(@__DIR__, "src", "literated")
mkpath(literated_dir)

struct Example
    # Title of the example page in `Documenter` ToC
    title::String
    # Basename of the example file, without extension (`.jl` will be appended for the input
    # to `Literate.markdown`, `.md` will be appended for the generated file)
    basename::String
    # Whether to always build this example: set it to `false` for long-running examples to
    # be built only on `main` or on-demand in PRS.
    build_always::Bool
    # Whether the example needs to use the GPU;
    gpu::Bool
    # Number of default threads of the Julia process that runs the example
    threads::Int
end

Example(title::String, basename::String; build_always::Bool, gpu::Bool, threads::Int=1) =
    Example(title, basename, build_always, gpu, threads)

examples = [
    Example("Stratified dry thermal bubble", "dry_thermal_bubble"; build_always=true, gpu=false),
    Example("Cloudy thermal bubble", "cloudy_thermal_bubble"; build_always=true, gpu=false),
    Example("Cloudy Kelvin-Helmholtz instability", "cloudy_kelvin_helmholtz"; build_always=true, gpu=false),
    Example("Baroclinic wave on the sphere", "baroclinic_wave"; build_always=true, gpu=true),
    Example("Held-Suarez on the Yin-Yang grid", "held_suarez_yin_yang"; build_always=false, gpu=true),
    Example("Diurnal cycle of radiative convection", "radiative_convection"; build_always=false, gpu=true),
    Example("Shallow cumulus convection (BOMEX)", "bomex"; build_always=true, gpu=true),
    Example("Precipitating shallow cumulus (RICO)", "rico"; build_always=false, gpu=true),
    Example("Convection over prescribed sea surface temperature (SST)", "prescribed_sea_surface_temperature"; build_always=true, gpu=false),
    Example("Inertia gravity wave: many time steppers", "inertia_gravity_wave"; build_always=true, gpu=false),
    Example("Neutral atmospheric boundary layer", "neutral_atmospheric_boundary_layer"; build_always=false, gpu=true),
    Example("Single column radiation", "single_column_radiation"; build_always=true, gpu=false),
    Example("Single-column boundary layer with a prognostic-TKE closure", "single_column_tke_boundary_layer"; build_always=true, gpu=false, threads=2),
    Example("Single-column ensemble", "single_column_ensemble"; build_always=true, gpu=false),
    Example("Stationary parcel model", "stationary_parcel_model"; build_always=true, gpu=false),
    Example("Rising dry and cloudy parcels", "rising_parcels"; build_always=true, gpu=false),
    Example("Acoustic wave in shear layer", "acoustic_wave"; build_always=true, gpu=false),
    Example("P3 microphysics in a prescribed updraft", "kinematic_driver"; build_always=true, gpu=false),
    Example("Schär mountain wave with terrain-following coordinates", "two_dimension_mountain_wave"; build_always=false, gpu=true),
    Example("Splitting supercell", "splitting_supercell"; build_always=false, gpu=true),
    Example("Tropical cyclone world", "tropical_cyclone_world"; build_always=false, gpu=true),
    Example("Tropical cyclone with stratiform rainband heating (YD19)", "tropical_cyclone_with_rainband"; build_always=false, gpu=true),
]

# Filter out long-running example if necessary
filter!(x -> x.build_always || get(ENV, "BREEZE_BUILD_ALL_EXAMPLES", "false") == "true", examples)
example_pages = ["Overview" => joinpath("literated", "index.md");
                 [ex.title => joinpath("literated", ex.basename * ".md") for ex in examples]]

# Install artifacts before building the docs, to avoid spurious failures from
# concurrent downloads, or examples and doctests not liking the extra messages
# printed to screen during the download.
ensure_artifact_installed("P3_lookup_tables", joinpath(dirname(@__DIR__), "Artifacts.toml"))
ensure_artifact_installed("ecrad_data", joinpath(pkgdir(NumericalRadiation), "Artifacts.toml"))

# Run as many examples at a time as there are interactive threads, in separate slots for CPU and
# GPU examples. The GPU examples take longer in total, and the CPU ones other than the slowest finish
# early, so the GPU examples get the larger half.
tot_threads = Threads.nthreads(:interactive)
ngpu = max(1, cld(tot_threads, 2))
ncpu = max(1, tot_threads - ngpu)

# Launch the slowest examples first, so that none of them starts late and then runs alone at the
# end of the build. The others follow in page order, which this does not change.
slowest_examples = ["single_column_tke_boundary_layer", "held_suarez_yin_yang", "baroclinic_wave",
                    "rico", "neutral_atmospheric_boundary_layer", "tropical_cyclone_world"]
launch_rank(example) = something(findfirst(==(example.basename), slowest_examples), length(slowest_examples) + 1)

function run_example(example)
    script_path = joinpath(examples_src_dir, example.basename * ".jl")
    threads = example.threads > 1 ? `--threads=$(example.threads)` : ``
    run(`$(Base.julia_cmd()) --color=yes $threads --project=$(dirname(Base.active_project())) $(joinpath(@__DIR__, "literate.jl")) $(script_path) $(literated_dir)`)
    return nothing
end

# Each kind of example is a queue in launch order, emptied by one worker per slot: a worker that
# finishes an example takes the next one, so the examples start exactly in launch order.
launch_order = sort(examples; by=launch_rank)
@time "literate" @sync for (gpu, nslots) in ((false, ncpu), (true, ngpu))
    queue = Channel{Example}(Inf)
    foreach(example -> put!(queue, example), filter(example -> example.gpu == gpu, launch_order))
    close(queue)
    for _ in 1:nslots
        Threads.@spawn :interactive for example in queue
            run_example(example)
        end
    end
end

modules = Module[]
BreezeRRTMGPExt = isdefined(Base, :get_extension) ? Base.get_extension(Breeze, :BreezeRRTMGPExt) : Breeze.BreezeRRTMGPExt
BreezeCloudMicrophysicsExt = isdefined(Base, :get_extension) ? Base.get_extension(Breeze, :BreezeCloudMicrophysicsExt) : Breeze.BreezeCloudMicrophysicsExt
BreezeNumericalRadiationExt = isdefined(Base, :get_extension) ? Base.get_extension(Breeze, :BreezeNumericalRadiationExt) : Breeze.BreezeNumericalRadiationExt

for m in [Breeze, BreezeRRTMGPExt, BreezeCloudMicrophysicsExt, BreezeNumericalRadiationExt]
    if !isnothing(m)
        push!(modules, m)
    end
end

# Automatically generate file with docstrings for all modules

function walk_submodules!(result, visited, mod::Module)
    for name in sort(names(mod; all=true, imported=false))
        isdefined(mod, name) || continue
        value = getproperty(mod, name)
        if value isa Module &&
            parentmodule(value) === mod &&
            !(value in visited) &&
            value !== mod

            push!(visited, value)
            push!(result, value)
            walk_submodules!(result, visited, value)
        end
    end
end

function get_submodules(mod::Module)
    result = Module[]
    visited = Set{Module}()

    walk_submodules!(result, visited, mod)
    return result
end

function write_api_md()
    modules = get_submodules(Breeze)
    append!(modules, [BreezeRRTMGPExt, BreezeCloudMicrophysicsExt, BreezeNumericalRadiationExt])
    io = IOBuffer()

    println(io, """
            # API Documentation

            ## Public API

            ```@autodocs
            Modules = [Breeze]
            Private = false
            ```
            """)
    for mod in modules
        println(io, """
                ### $(chopprefix(string(mod), "Breeze."))

                ```@autodocs
                Modules = [$(mod)]
                Private = false
                ```
                """)
    end
    println(io, """
            ## Private API

            ```@autodocs
            Modules = [Breeze]
            Public = false
            ```
            """)
    for mod in modules
        println(io, """
                ### $(chopprefix(string(mod), "Breeze."))

                ```@autodocs
                Modules = [$(mod)]
                Public = false
                ```
                """)
    end

    # Remove multiple trailing whitespaces, but keep the final one.
    write(joinpath(@__DIR__, "src", "api.md"), strip(String(take!(io))) * "\n")
end

write_api_md()

# Let's build the docs!

makedocs(
    ;
    modules,
    sitename = "Breeze",
    plugins = [
        bib,
        CodeBlocks(; line_counter=:named),
        LandingPage(),
    ],
    format = Documenter.HTML(
        ;
        size_threshold_warn = 2 ^ 19, # 512 KiB
        size_threshold = 2 ^ 20, # 1 MiB
        # api.md is auto-generated and grows with the docstring count; the single-column closure
        # example carries five figures, two of them 83-member heatmaps
        size_threshold_ignore = ["api.md", "literated/single_column_tke_boundary_layer.md"],
        prettyurls = get(ENV, "CI", "false") == "true",
    ),
    pages=[
        "Home" => "index.md",
        "Examples" => example_pages,
        "Thermodynamics" => "thermodynamics.md",
        "AtmosphereModel documentation" => Any[
            "Boundary conditions and forcing" => "atmosphere_model/boundary_conditions_and_forcing.md",
            "Diagnostics" => "atmosphere_model/diagnostics.md",
            "Lagrangian particles" => "atmosphere_model/lagrangian_particles.md",
            "Wall fluxes" => "atmosphere_model/wall_fluxes.md",
        ],
        "Microphysics" => Any[
            "Overview" => "microphysics/microphysics_overview.md",
            "Warm-phase saturation adjustment" => "microphysics/warm_phase_saturation_adjustment.md",
            "Mixed-phase saturation adjustment" => "microphysics/mixed_phase_saturation_adjustment.md",
            "Non-equilibrium cloud formation" => "microphysics/non_equilibrium_cloud_formation.md",
            "Predicted Particle Properties (P3)" => Any[
                "Theory" => "microphysics/p3_theory.md",
                "Usage" => "microphysics/p3_usage.md",
            ],
        ],
        "Developers" => Any[
            "Microphysics" => Any[
                "Overview" => "developer/microphysics/overview.md",
                "Example implementation" => "developer/microphysics/example.md",
                "Fused-kernel implementation" => "developer/microphysics/fused_example.md",
                "Future improvements" => "developer/microphysics/future_improvements.md",
            ],
        ],
        "Radiative Transfer" => "radiative_transfer.md",
        "Turbulence closures" => "turbulence_closures.md",
        "Dynamics" => Any[
            "Governing equations" => "dycore_equations_algorithms.md",
            "Anelastic dynamics" => "anelastic_dynamics.md",
            "Compressible dynamics" => "compressible_dynamics.md",
            "Round-off in reduced precision" => "round_off.md",
            "Single column mode" => "single_column_mode.md",
            "Terrain-following coordinates" => "terrain_following_coordinates.md",
        ],
        "Appendix" => Any[
            "Notation" => "appendix/notation.md",
            "Reproducibility of Breeze.jl models" => "appendix/reproducibility.md",
        ],
        "References" => "references.md",
        "API" => "api.md",
        "Contributors guide" => "contributing.md",
    ],
    linkcheck = true,
    # The CM1 test pages time out from CI runners
    linkcheck_ignore = [r"www2\.mmm\.ucar\.edu/people/bryan/cm1"],
    draft = false,
    doctest = true,
)
