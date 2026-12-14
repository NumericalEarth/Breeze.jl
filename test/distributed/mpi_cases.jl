include(joinpath(@__DIR__, "..", "mpi", "run_mpi_worker.jl"))

# Every distributed case runs in one launch per partition (see `mpi/all_cases.jl`), and prints its
# own marker when it passes:
#
#   - tracer transport through a split-explicit compressible thermal, with each acoustic time stepper;
#   - terrain-following split-explicit seams, with each closure;
#   - open lateral boundaries meeting the seams;
#   - BOMEX with anelastic dynamics and the distributed pressure solver;
#   - an acoustic wave with explicit compressible time stepping.
#
# The xy partition covers the seams of a y partition.
const case_markers = ("DISTRIBUTED_TRACER_TRANSPORT_OK", "DISTRIBUTED_TERRAIN_SEAMS_OK",
                      "DISTRIBUTED_OPEN_BOUNDARY_SEAMS_OK", "DISTRIBUTED_BOMEX_OK",
                      "DISTRIBUTED_ACOUSTIC_WAVE_OK", "DISTRIBUTED_CASES_OK")

@testset "Distributed cases [MPI]" begin
    test_mpi_worker(joinpath(@__DIR__, "..", "mpi", "all_cases.jl"), case_markers)
end
