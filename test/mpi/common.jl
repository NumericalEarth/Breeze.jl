#####
##### The setup shared by the distributed cases in this directory: the device of each rank, the
##### layouts of the ranks, and the global solutions that the cases compare.
#####

module DistributedTestSetup

export use_gpu, child_architecture, Layout, distributed_architecture, is_root, description,
       Solution, host_solution, global_solution

using MPI
using Oceananigans: CPU, GPU, interior
using Oceananigans.DistributedComputations: Distributed, Partition, reconstruct_global_field
using CUDA: CUDA

MPI.Initialized() || MPI.Init()

# Use one GPU per rank when there are enough of them; otherwise run on the CPU.
const use_gpu = CUDA.functional() && length(CUDA.devices()) >= MPI.Comm_size(MPI.COMM_WORLD)
if !use_gpu && CUDA.functional() && MPI.Comm_rank(MPI.COMM_WORLD) == 0
    @warn "Not enough GPU devices available, falling back to CPU"
end
const child_architecture = use_gpu ? GPU() : CPU()

#####
##### Layouts
#####

# A layout has 2 ranks in each partitioned direction: `x` and `y` run on 2 ranks, `xy` on 4.
const layout_partitions = Dict("x" => Partition(2, 1), "y" => Partition(1, 2), "xy" => Partition(2, 2))
number_of_ranks(name) = name == "xy" ? 4 : 2

"""
A partition of the domain, and the team of ranks that this rank belongs to. A layout on fewer ranks than were
launched splits them into teams, each with a communicator of its own: to the ranks of a team, the others do not
exist, exactly as in a launch on that many ranks.
"""
struct Layout
    name :: String
    communicator :: MPI.Comm
    team :: Int
    number_of_teams :: Int
end

function Layout(name)
    haskey(layout_partitions, name) || error("Unknown layout $(repr(name)): use `x`, `y` or `xy`")
    rank, nranks = MPI.Comm_rank(MPI.COMM_WORLD), MPI.Comm_size(MPI.COMM_WORLD)
    team_size = number_of_ranks(name)
    nranks % team_size == 0 || error("The layout $name needs a multiple of $team_size ranks, not $nranks")
    team = rank ÷ team_size
    return Layout(name, MPI.Comm_split(MPI.COMM_WORLD, team, rank), team, nranks ÷ team_size)
end

function distributed_architecture(layout::Layout)
    team_size = MPI.Comm_size(layout.communicator)
    # By default every team would take the first devices.
    devices = use_gpu ? ntuple(n -> layout.team * team_size + n - 1, team_size) : nothing
    return Distributed(child_architecture; partition = layout_partitions[layout.name],
                       communicator = layout.communicator, devices)
end

# The rank of a team that compares the global solutions
is_root(layout::Layout) = MPI.Comm_rank(layout.communicator) == 0

description(layout::Layout) =
    "Distributed($(layout.name)) [$(MPI.Comm_size(layout.communicator)) ranks, $(use_gpu ? "GPU" : "CPU")]"

#####
##### Solutions
#####

# The interior of named fields, on the host: in GPU runs the distributed fields are on the GPU and those of the
# serial references on the CPU (Breeze issue #1193). One type for every case, so that they share what they compile.
const Solution = Dict{Symbol, Array{Float64, 3}}

host_solution(fields) = Solution(name => Array(interior(fields[name])) for name in keys(fields))

# Collective: every rank of the team takes part.
global_solution(fields) = Solution(name => Array(interior(reconstruct_global_field(fields[name]))) for name in keys(fields))

end # module
