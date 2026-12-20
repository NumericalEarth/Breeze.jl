"""
The CUDA.jl backend of the time steps that the device repeats from a recording
(`Breeze.TimeSteppers.capture_time_step!`): a recording is a CUDA graph, captured from the stream
of the task.

Registered as an extension of Breeze: `CUDA` is a weak dependency, so this module loads with `using Breeze, CUDA`.
"""
module BreezeCUDAExt

using CUDA: CUDA
using Oceananigans.Architectures: GPU

using Breeze.TimeSteppers: TimeSteppers

# The module of CUDA.jl that owns what is used here: the CUDACore package from CUDA.jl 6 on, CUDA.jl
# itself before. Everything is reached through it, so that this works with either.
const CUDACore = isdefined(CUDA, :CUDACore) ? getproperty(CUDA, :CUDACore) : CUDA

const CUDAGPU = GPU{<:getproperty(CUDACore, :CUDABackend)}

# A captured graph and its executable form. The graph is kept for its description.
struct CUDADeviceWork{G, E}
    graph :: G
    executable :: E
end

TimeSteppers.supports_device_graphs(::CUDAGPU) = true

# `CUDA.capture` disables the garbage collector while `f` runs, begins and ends the capture on the
# stream of the task, and throws if the capture was invalidated (by a wait for the device, a copy
# from it or the compilation of a kernel) on top of whatever `f` threw.
function TimeSteppers.capture_device_work(f, ::CUDAGPU)
    graph = CUDACore.capture(f)
    executable = CUDACore.instantiate(graph)
    return CUDADeviceWork(graph, executable)
end

function TimeSteppers.launch_device_work!(work::CUDADeviceWork)
    CUDACore.launch(work.executable)
    return nothing
end

# The allocations of CUDA.jl's memory pool so far (the fields of its statistics are atomic)
TimeSteppers.device_allocation_count(::CUDAGPU) =
    Int(getfield(CUDACore.alloc_stats, :alloc_count, :sequentially_consistent))

# The number of nodes of the graph, and of each kind (KERNEL, MEMCPY, MEMSET, MEM_ALLOC, ...)
function TimeSteppers.describe_device_work(work::CUDADeviceWork)
    core = CUDACore
    try
        count = Ref{Csize_t}(0)
        core.cuGraphGetNodes(work.graph, C_NULL, count)
        nodes = Vector{core.CUgraphNode}(undef, count[])
        count[] > 0 && core.cuGraphGetNodes(work.graph, nodes, count)

        kinds = Dict{String, Int}()
        for node in nodes
            kind = Ref{core.CUgraphNodeType}()
            core.cuGraphNodeGetType(node, kind)
            name = replace(string(kind[]), "CU_GRAPH_NODE_TYPE_" => "")
            kinds[name] = get(kinds, name, 0) + 1
        end

        return string("CUDA graph of ", Int(count[]), " nodes (", join(("$name: $n" for (name, n) in sort(collect(kinds))), ", "), ")")
    catch error
        return string("CUDA graph (nodes unknown: ", first(sprint(showerror, error), 200), ")")
    end
end

end # module BreezeCUDAExt
