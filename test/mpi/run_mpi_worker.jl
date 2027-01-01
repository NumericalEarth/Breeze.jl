#####
##### Launcher of the MPI worker script `all_cases.jl`, included by `test/distributed/mpi_cases.jl`.
##### Not a test itself: `runtests.jl` skips everything under `mpi/`.
#####

using CUDA: CUDA
using MPI: mpiexec
using Test: @test, @testset

function run_mpi_worker(worker, nranks, arguments...)
    cmd = `$(mpiexec()) -n $nranks $(Base.julia_cmd()) -O0 --project=$(Base.active_project()) $worker $arguments`
    output = IOBuffer()
    process = run(pipeline(ignorestatus(cmd); stdout=output, stderr=output))
    return success(process), String(take!(output))
end

# The cases of `all_cases.jl`. Each prints a marker for every layout when it reaches its end. A new case adds its name here.
const distributed_cases = ("TRACER_TRANSPORT", "TERRAIN_SEAMS", "STEEP_TERRAIN_SEAMS", "OPEN_BOUNDARY_SEAMS", "BOMEX", "ACOUSTIC_WAVE")

# Launch every distributed case once, for every layout that the machine has enough cores, and GPUs if any, for. The
# partition in x has a direction that is not partitioned, and the one in x and y has the seams of a partition in y too.
function test_distributed_cases()
    available = CUDA.functional() ? min(Sys.CPU_THREADS, length(CUDA.devices())) : Sys.CPU_THREADS
    nranks, layouts = available ≥ 4 ? (4, ("xy", "x")) : (2, ("x",))
    available ≥ nranks || return nothing

    succeeded, output = run_mpi_worker(joinpath(@__DIR__, "all_cases.jl"), nranks, join(layouts, ","))
    succeeded || println(output)
    @test succeeded
    @test occursin("DISTRIBUTED_CASES_OK", output)

    for layout in layouts
        @testset "Partition($layout)" begin
            for case in distributed_cases
                @test occursin("DISTRIBUTED_$(case)_ON_$(uppercase(layout))_OK", output)
            end
        end
    end

    return nothing
end
