#####
##### Launches with one thread per column
#####

using KernelAbstractions: KernelAbstractions, StaticSize
using Oceananigans.Architectures: architecture, device, convert_to_device

# `kernel!` with one thread per column of `grid`, in the blocks and with the register cap of `launch`.
# TODO: an Oceananigans `launch!` that takes a workgroup and compiler options would replace this file.
function launch_columns!(launch::ColumnLaunch, grid, kernel!, args...)
    arch = architecture(grid)
    Nx, Ny, _ = size(grid)
    workgroup = min.(launch.workgroup, (Nx, Ny))
    loop! = kernel!(device(arch), StaticSize(workgroup), StaticSize((Nx, Ny)))
    cuda = register_capping_module(loop!, launch.maximum_registers)
    launch_with_register_cap!(cuda, loop!, launch.maximum_registers, convert_to_device(arch, args))
    return nothing
end

register_capping_module(loop!, ::Nothing) = nothing

# The CUDA module when `loop!` is a CUDA kernel, found through Oceananigans' CUDA extension so that
# Breeze takes no dependency on CUDA; `nothing` otherwise.
function register_capping_module(loop!, maximum_registers)
    backend = KernelAbstractions.backend(loop!)
    nameof(typeof(backend)) === :CUDABackend || return nothing
    extension = Base.get_extension(Oceananigans, :OceananigansCUDAExt)
    isnothing(extension) && return nothing
    CUDA = extension.CUDA
    return isdefined(CUDA, :CUDACore) ? CUDA.CUDACore : CUDA
end

launch_with_register_cap!(::Nothing, loop!, maximum_registers, args) = loop!(args...)

# KernelAbstractions has no register option, so this repeats what its CUDA backend does to launch a
# kernel of static size, with `maxregs`.
function launch_with_register_cap!(cuda::Module, loop!, maximum_registers, args)
    ndrange, workgroupsize, iterspace, dynamic = KernelAbstractions.launch_config(loop!, nothing, nothing)
    context = KernelAbstractions.mkcontext(loop!, ndrange, iterspace)
    threads = length(KernelAbstractions.workitems(iterspace))
    blocks = length(KernelAbstractions.blocks(iterspace))
    blocks == 0 && return nothing
    kernel_args = map(cuda.cudaconvert, (context, args...))
    kernel_types = Tuple{map(Core.Typeof, kernel_args)...}
    backend = KernelAbstractions.backend(loop!)
    kernel = cuda.cufunction(loop!.f, kernel_types; always_inline = backend.always_inline,
                             maxthreads = threads, maxregs = maximum_registers)
    kernel(kernel_args...; threads, blocks)
    return nothing
end
