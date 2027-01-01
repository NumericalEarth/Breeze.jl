#####
##### Launches with one thread per column
#####

using Breeze.Utils: launch_with_register_limit!
using KernelAbstractions: StaticSize
using Oceananigans.Architectures: architecture, device, convert_to_device

# `kernel!` with one thread per column of `grid`, in the blocks and with the register cap of `launch`.
# TODO: an Oceananigans `launch!` that takes a workgroup and compiler options would replace this file.
function launch_columns!(launch::ColumnLaunchSettings, grid, kernel!, args...)
    arch = architecture(grid)
    Nx, Ny, _ = size(grid)
    workgroup = min.(launch.workgroup, (Nx, Ny))
    backend = device(arch)
    loop! = kernel!(backend, StaticSize(workgroup), StaticSize((Nx, Ny)))
    launch_with_register_limit!(backend, loop!, convert_to_device(arch, args), launch.maximum_registers)
    return nothing
end
