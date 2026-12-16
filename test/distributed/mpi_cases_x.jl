include(joinpath(@__DIR__, "..", "mpi", "run_mpi_worker.jl"))

# Every distributed case (see `mpi/all_cases.jl`), partitioned in x on 2 ranks, so that one
# direction is not partitioned. `mpi_cases_xy.jl` launches them on the other partition: the launches
# share nothing, so they are separate files that CI can run in separate jobs.
@testset "Distributed cases [MPI]" begin
    test_distributed_cases((2, "x"))
end
