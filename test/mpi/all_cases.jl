#####
##### MPI worker script, launched on several ranks by `test/distributed/mpi_cases.jl`.
#####
##### Compares distributed simulations with the same simulation on a single (serial) grid, for every
##### case and every layout, in one launch, so that the packages are loaded, and what the cases
##### and the layouts share is compiled, once. Each case is a module in a file of its own, with
#####
#####   - `configurations`, a tuple of what the case runs;
#####   - `serial_solution(configuration)`, the solution on a serial grid, which every layout is
#####     compared with;
#####   - `test_configuration(configuration, layout, serial_solution)`, which runs the configuration
#####     on the ranks of `layout` and compares it with the serial solution on their root.
#####
##### The serial solutions come first, each computed by one rank, all ranks at the same time, and sent
##### to the others. The layouts follow, one after another. One that needs fewer ranks than
##### were launched runs on several teams of ranks at the same time, and each team takes some of the cases.
#####
##### A failed test is recorded and the other cases still run; an error outside a testset stops the launch.
##### The root of a team prints a marker when a case reaches its end on a layout, and the first
##### rank prints a final one, only when every case has passed.
#####
##### Stand-alone usage:
#####
#####     mpiexec -n 4 julia --project=test test/mpi/all_cases.jl [layouts] [case...]
#####
##### where `layouts` is a comma-separated list of `x`, `y` (a multiple of 2 ranks) and `xy` (a multiple of 4),
##### `xy` by default, and the cases are names of files in this directory, all of them by default:
#####
#####     mpiexec -n 2 julia --project=test test/mpi/all_cases.jl x,y bomex
#####
##### Uses one GPU per rank when CUDA is functional and there are at least as many devices as ranks.
#####

include(joinpath(@__DIR__, "common.jl"))

using .DistributedTestSetup
using MPI
using Test

const rank = MPI.Comm_rank(MPI.COMM_WORLD)
const nranks = MPI.Comm_size(MPI.COMM_WORLD)

const layout_names = split(isempty(ARGS) ? "xy" : ARGS[1], ",")

# The ranks, and then the teams, take the cases in turn. In this order one of 4 ranks gets the two cheapest,
# and another the two over terrain, which share most of what they compile.
const case_names = length(ARGS) > 1 ? ARGS[2:end] :
    ["open_boundary_seams", "terrain_seams", "tracer_transport", "bomex", "acoustic_wave", "steep_terrain_seams"]
const cases = [include(joinpath(@__DIR__, name * ".jl")) for name in case_names]

# One rank computes all the serial solutions of a case, because its configurations share the most.
const serial_solutions = map(enumerate(cases)) do (n, case)
    root = (n - 1) % nranks
    solutions = rank == root ? Solution[case.serial_solution(configuration) for configuration in case.configurations] : nothing
    root => solutions
end

# Sent only when all are computed, so that no rank waits for another before its own are done.
const references = [MPI.bcast(solutions, root, MPI.COMM_WORLD) for (root, solutions) in serial_solutions]

@testset "Distributed cases [$(nranks) ranks]" begin
    for layout in map(Layout, layout_names)
        for (n, case) in enumerate(cases)
            (n - 1) % layout.number_of_teams == layout.team || continue
            for (configuration, reference) in zip(case.configurations, references[n])
                case.test_configuration(configuration, layout, reference)
            end
            MPI.Barrier(layout.communicator)
            is_root(layout) && println("DISTRIBUTED_$(uppercase(case_names[n]))_ON_$(uppercase(layout.name))_OK")
        end
        MPI.Barrier(MPI.COMM_WORLD)
    end
end

MPI.Barrier(MPI.COMM_WORLD)
rank == 0 && println("DISTRIBUTED_CASES_OK")
