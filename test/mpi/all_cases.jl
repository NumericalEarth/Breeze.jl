#####
##### MPI worker script, launched on several ranks by `test/distributed/mpi_cases_x.jl` and
##### `test/distributed/mpi_cases_xy.jl`, one partition each.
#####
##### Runs every distributed case in one process, so that a launch loads the packages and compiles
##### what the cases share (the distributed grids, the halo exchanges, the split-explicit acoustic
##### loop, the serial reference runs) once. Each case is a worker of its own, in its own module,
##### and prints its own marker when it reaches its end. A failed test in one case is recorded and
##### the others still run; an error outside a case's testsets skips the cases after it. The final
##### marker is printed only when every case has passed.
#####
##### Stand-alone usage:
#####
#####     mpiexec -n 4 julia --project=test test/mpi/all_cases.jl xy
#####
##### where the (optional) argument is the partition: `x`, `y`, or `xy` (default).
#####

include(joinpath(@__DIR__, "common.jl"))

using .DistributedTestSetup
using MPI
using Test

# The cases that compile the most first, so that the ones after them reuse the most.
const cases = ("tracer_transport", "terrain_seams", "open_boundary_seams", "bomex", "acoustic_wave")

@testset "Distributed cases on Partition($(partition_name)) [$(nranks) ranks]" begin
    for case in cases
        include(joinpath(@__DIR__, case * ".jl"))
    end
end

MPI.Barrier(comm)
rank == 0 && println("DISTRIBUTED_CASES_OK")
