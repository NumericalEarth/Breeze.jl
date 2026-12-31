include(joinpath(@__DIR__, "..", "mpi", "run_mpi_worker.jl"))

# Every distributed case (see `mpi/all_cases.jl`), partitioned in x and y, and in x only, in one launch.
@testset "Distributed cases [MPI]" begin
    test_distributed_cases()
end
