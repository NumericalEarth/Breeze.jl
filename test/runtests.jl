import Breeze
import CUDA
using NumericalRadiation: NumericalRadiation
using ParallelTestRunner: default_njobs, find_tests, parse_args, filter_tests!, runtests, available_memory
using Pkg.Artifacts: ensure_artifact_installed

# Start with autodiscovered tests
testsuite = find_tests(@__DIR__)

# Parse arguments
args = parse_args(ARGS)

const REACTANT_COMPAT = VERSION < v"1.14-" && Base.JLOptions().check_bounds != 1

# These aren't test files: the setup of other tests, the MPI worker scripts that the drivers in
# `distributed/` launch on several ranks, and the definition of the groups of CI.
include("test_groups.jl")
delete!(testsuite, "test_groups")
filter!(((name, _),) -> is_test_file(name), testsuite)

# The CPU jobs of CI each run one group of test files (see `test_groups.jl`).
const TEST_GROUP = get(ENV, "BREEZE_TEST_GROUP", "")
if !isempty(TEST_GROUP)
    groups = check_test_groups(@__DIR__)
    haskey(groups, TEST_GROUP) || error("BREEZE_TEST_GROUP=$TEST_GROUP: the groups are $(join(sort!(collect(keys(groups))), ", "))")
    filter!(((name, _),) -> name in groups[TEST_GROUP], testsuite)
end

if filter_tests!(testsuite, args)
    # Reactant compilation tests require --check-bounds=auto (Reactant/Enzyme
    # limitation).
    for key in keys(testsuite)
        if startswith(key, "reactant/") && !REACTANT_COMPAT
            delete!(testsuite, key)
        end
    end
    # The doctests and the quality assurance checks use no GPU code and do not depend on the
    # operating system: they would only repeat on a GPU, or on the macOS and Windows jobs of CI,
    # what the Linux CPU jobs already check.  They still run when requested by name.
    on_ci_off_linux = get(ENV, "GITHUB_ACTIONS", "false") == "true" && !Sys.islinux()
    if CUDA.functional() || on_ci_off_linux
        delete!(testsuite, "doctests")
        delete!(testsuite, "quality_assurance")
    end
end

# Install artifacts before running the tests, to avoid spurious failures to
# concurrent downloads, or doctests not liking the extra messages printed to
# screen during the download.
ensure_artifact_installed("P3_lookup_tables", joinpath(dirname(@__DIR__), "Artifacts.toml"))
ensure_artifact_installed("ecrad_data", joinpath(pkgdir(NumericalRadiation), "Artifacts.toml"))

# Run alone: the distributed drivers, and the files whose worker alone takes most of the memory of a
# runner (about 20 GiB for `closure_kernel_arguments` on Julia 1.11, and more for compiling the
# gradient of the closure with Reactant), which ran the GPU runners out of memory among other workers.
const MEMORY_HEAVY_TESTS = ("closure_kernel_arguments", "reactant/tke_closure_gradient")
serial = collect(filter(name -> startswith(name, "distributed/") || name in MEMORY_HEAVY_TESTS, keys(testsuite)))

# Compiling P3 used 23 GiB of host memory with per-column SHOC coefficients on the Julia 1.11
# GPU runner, and earlyoom ended `p3_condensation` and `reactant/p3_microphysics` among the
# other workers there. Worker recycling only takes effect between test files.
if VERSION < v"1.12" && CUDA.functional()
    p3_tests = ("per_column_p3_coefficients", "p3_condensation", "reactant/p3_microphysics")
    append!(serial, filter(in(keys(testsuite)), p3_tests))
end

if Sys.isapple() && get(ENV, "GITHUB_ACTIONS", "false") == "true"
    GC.gc(true); GC.gc(false); GC.gc(true)
    njobs = something(args.jobs, default_njobs())
    # macOS runners have little memory compared to the other runners, let's set a more
    # conservative limit to memory usage before reciclying a worker, to avoid trashing
    # memory or out-of-memory errors.  We set the memory limit dynamically, based on the
    # currently available memory (with a ~20% margin), with a lower bound of 1700 MiB, and
    # an upper bound of 2800 MiB.
    max_rss_memory = clamp(round(Int, available_memory() / 2 ^ 20 / njobs  * 0.8), 1_700, 2_800)
    ENV["JULIA_TEST_MAXRSS_MB"] = string(max_rss_memory)

    # On the GitHub-hosted M1 runners each of these tests reaches a resident memory of about
    # 2.2 GiB or more, so two of them at once exceed the available memory and slow down
    # everything that runs meanwhile.  They run one at a time, before the other tests.
    if Sys.CPU_NAME == "apple-m1"
        memory_heavy_tests = [
            "acoustic_substepping_components",
            "acoustic_substepping_open_boundaries",
            "acoustic_substepping_stability",
            "forcing_and_boundary_conditions",
            "multi_region_atmosphere_model",
            "multirate_infinitesimal_step",
            "numerical_radiation",
            "post_loop_scalar_tendencies",
            "terrain_following_latlon",
            "terrain_following_split_explicit",
            "yin_yang",
        ]
        append!(serial, filter(in(keys(testsuite)), memory_heavy_tests))
    end
elseif Sys.islinux() && get(ENV, "GITHUB_ACTIONS", "false") == "true" && available_memory() < 20 * 2^30
    # The small (~13 GiB) ubuntu runners run earlyoom, which SIGTERMs workers nearing the
    # memory cliff; a low cap recycles them gracefully first. Large GPU runners are excluded.
    ENV["JULIA_TEST_MAXRSS_MB"] = "2500"
end

runtests(Breeze, args; testsuite, serial)
