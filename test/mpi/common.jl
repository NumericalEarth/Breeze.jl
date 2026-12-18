#####
##### The setup shared by the MPI worker scripts in this directory: the communicator, the
##### architecture of each rank, and the partition named on the command line. Each worker includes
##### it unless another worker in the same process already has (see `all_cases.jl`).
#####

module DistributedTestSetup

export comm, rank, nranks, use_gpu, child_architecture, partition_name, distributed_architecture

using MPI
using Oceananigans: CPU, GPU
using Oceananigans.DistributedComputations: Distributed, Partition
using CUDA: CUDA

MPI.Initialized() || MPI.Init()

const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nranks = MPI.Comm_size(comm)

# Use one GPU per rank when there are enough of them; otherwise run on the CPU.
const use_gpu = CUDA.functional() && length(CUDA.devices()) >= nranks
if !use_gpu && CUDA.functional() && rank == 0
    @warn "Not enough GPU devices available, falling back to CPU"
end
const child_architecture = use_gpu ? GPU() : CPU()

# The partition: `x`, `y`, or `xy` (the default).
const partition_name = isempty(ARGS) ? "xy" : ARGS[1]

function partition_for(name, nranks)
    name == "x"  && return Partition(nranks, 1)
    name == "y"  && return Partition(1, nranks)
    name == "xy" && return Partition(2, nranks ÷ 2)
    error("Unknown partition $(repr(name))")
end

distributed_architecture() = Distributed(child_architecture; partition=partition_for(partition_name, nranks))

end # module
