module BreezeCUDAExt

using Breeze.Utils: Utils
using CUDA: CUDABackend, cudaconvert, cufunction
using KernelAbstractions: KernelAbstractions

# KernelAbstractions has no register option, so this repeats what its CUDA backend does to launch a
# kernel of static size, with `maxregs`.
function Utils.launch_with_register_cap!(backend::CUDABackend, loop!, maximum_registers::Integer, args::Tuple)
    ndrange, _, iterspace, _ = KernelAbstractions.launch_config(loop!, nothing, nothing)
    context = KernelAbstractions.mkcontext(loop!, ndrange, iterspace)
    threads = length(KernelAbstractions.workitems(iterspace))
    blocks = length(KernelAbstractions.blocks(iterspace))
    blocks == 0 && return nothing
    kernel_args = map(cudaconvert, (context, args...))
    kernel_types = Tuple{map(Core.Typeof, kernel_args)...}
    kernel = cufunction(loop!.f, kernel_types; always_inline = backend.always_inline,
                        maxthreads = threads, maxregs = maximum_registers)
    kernel(kernel_args...; threads, blocks)
    return nothing
end

end # module
