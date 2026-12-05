import Breeze
using NumericalRadiation: NumericalRadiation
using ParallelTestRunner: default_njobs, find_tests, parse_args, filter_tests!, runtests, available_memory
using Pkg.Artifacts: ensure_artifact_installed

# Start with autodiscovered tests
testsuite = find_tests(@__DIR__)

# Parse arguments
args = parse_args(ARGS)

const REACTANT_COMPAT = VERSION < v"1.14-" && Base.JLOptions().check_bounds != 1

# These aren't test files, they are only used as setup for other tests.
delete!(testsuite, "setup")
delete!(testsuite, "hydrostatic_test_utils")
delete!(testsuite, "hydrostatic_moist_utils")
delete!(testsuite, "hydrostatic_yin_yang_utils")
delete!(testsuite, "reactant/weno_compilation_setup")
delete!(testsuite, "reactant/microphysics_compilation_setup")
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
end

# Install artifacts before running the tests, to avoid spurious failures to
# concurrent downloads, or doctests not liking the extra messages printed to
# screen during the download.
ensure_artifact_installed("P3_lookup_tables", joinpath(dirname(@__DIR__), "Artifacts.toml"))
ensure_artifact_installed("ecrad_data", joinpath(pkgdir(NumericalRadiation), "Artifacts.toml"))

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
elseif Sys.islinux() && get(ENV, "GITHUB_ACTIONS", "false") == "true" && available_memory() < 20 * 2^30
    # The small (~13 GiB) ubuntu runners run earlyoom, which SIGTERMs workers nearing the
    # memory cliff; a low cap recycles them gracefully first. Large GPU runners are excluded.
    ENV["JULIA_TEST_MAXRSS_MB"] = "2500"
end

# Run alone: the distributed drivers, and the files whose worker alone takes most of the memory of a
# runner (about 20 GiB for `closure_kernel_arguments` on Julia 1.11, and more for compiling the
# gradient of the closure with Reactant), which ran the GPU runners out of memory among other workers.
const MEMORY_HEAVY_TESTS = ("closure_kernel_arguments", "reactant/tke_closure_gradient")
serial = collect(filter(name -> startswith(name, "distributed/") || name in MEMORY_HEAVY_TESTS, keys(testsuite)))

runtests(Breeze, args; testsuite, serial)
