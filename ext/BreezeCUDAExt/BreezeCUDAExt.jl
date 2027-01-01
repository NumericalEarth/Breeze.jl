module BreezeCUDAExt

using CUDA: CUDA, CUDABackend
using KernelAbstractions: KernelAbstractions
using Breeze.Utils: Utils

# KernelAbstractions' CUDA launch, with `maxregs` passed on to the compiler
function Utils.launch_with_register_limit!(backend::CUDABackend, loop!, args, maximum_registers::Integer)
    ndrange, _, iterspace, _ = KernelAbstractions.launch_config(loop!, nothing, nothing)
    context = KernelAbstractions.mkcontext(loop!, ndrange, iterspace)
    threads = length(KernelAbstractions.workitems(iterspace))
    blocks = length(KernelAbstractions.blocks(iterspace))
    kernel_args = map(CUDA.cudaconvert, (context, args...))
    kernel = CUDA.cufunction(loop!.f, Tuple{map(Core.Typeof, kernel_args)...};
                             maxthreads = threads, maxregs = maximum_registers, always_inline = backend.always_inline)
    kernel(kernel_args...; threads, blocks)
    return nothing
end

end # module
