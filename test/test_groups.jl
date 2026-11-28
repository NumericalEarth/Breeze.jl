# The groups of test files that the CPU jobs of CI run one at a time (see `test_groups.toml`).
# `runtests.jl` includes this file; run on its own, `julia test/test_groups.jl` checks the groups.

using TOML: TOML

# The files that are not tests: the setup of other tests, and the MPI scripts launched by `distributed/`.
const NOT_TEST_FILES = ("setup", "reactant/weno_compilation_setup", "reactant/microphysics_compilation_setup")
is_test_file(name) = !(name in NOT_TEST_FILES) && !startswith(name, "mpi/")

# The names of the test files under `dir`, as `ParallelTestRunner.find_tests` names them.
function test_file_names(dir)
    names = String[]
    for (root, _, files) in walkdir(dir), file in files
        endswith(file, ".jl") && file != "runtests.jl" && file != "test_groups.jl" || continue
        name = replace(joinpath(relpath(root, dir), file[1:end-3]), '\\' => '/')
        name = startswith(name, "./") ? name[3:end] : name
        is_test_file(name) && push!(names, name)
    end
    return sort!(names)
end

read_test_groups(dir) = Dict(name => Vector{String}(group["tests"]) for (name, group) in TOML.parsefile(joinpath(dir, "test_groups.toml"))["groups"])

# Throw when a test file is in no group or in several, or when a group lists a file that does not exist.
function check_test_groups(dir)
    names = test_file_names(dir)
    groups = read_test_groups(dir)
    membership = Dict(name => String[] for name in names)
    unknown = String[]
    for (group, tests) in groups, test in tests
        haskey(membership, test) ? push!(membership[test], group) : push!(unknown, "$test (group $group)")
    end
    nowhere = [name for name in names if isempty(membership[name])]
    several = ["$name (groups $(join(sort(membership[name]), ", ")))" for name in names if length(membership[name]) > 1]
    problems = String[]
    isempty(nowhere) || push!(problems, "in no group of test_groups.toml: " * join(nowhere, ", "))
    isempty(several) || push!(problems, "in several groups of test_groups.toml: " * join(several, ", "))
    isempty(unknown) || push!(problems, "listed in test_groups.toml but not a test file: " * join(unknown, ", "))
    isempty(problems) || error(join(problems, "\n"))
    return groups
end

if abspath(PROGRAM_FILE) == @__FILE__
    groups = check_test_groups(@__DIR__)
    for group in sort!(collect(keys(groups)))
        println("group $group: $(length(groups[group])) test files")
    end
end
