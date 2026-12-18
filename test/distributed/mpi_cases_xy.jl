include(joinpath(@__DIR__, "..", "mpi", "run_mpi_worker.jl"))

# Every distributed case (see `mpi/all_cases.jl`), partitioned in x and y on 4 ranks, which has the
# seams of a partition in y too. `mpi_cases_x.jl` launches them on the other partition: the launches
# share nothing, so they are separate files that CI can run in separate jobs.
@testset "Distributed cases [MPI]" begin
    test_distributed_cases((4, "xy"))
end
