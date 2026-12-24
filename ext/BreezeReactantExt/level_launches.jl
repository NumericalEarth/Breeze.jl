#####
##### Compiled launches over a terrain-following grid, split by level
#####
##### See "Vertical indices clamped at the boundary levels" in `TerrainFollowingDiscretization`: a three-dimensional
##### launch becomes one launch per level near the bottom and the top, in which a clamped vertical index is a constant,
##### and one launch of the levels between over the grid marked with `InteriorLevels`, in which it is the level itself.
##### Every read is then a slice. The cells and the arithmetic are those of the single launch.
#####

using Oceananigans.Utils: Utils, KernelParameters
using Breeze.TerrainFollowingDiscretization: ClampedLevelsGrid, interior_levels, interior_level_margin

"Whether compiled three-dimensional launches over a terrain-following grid are split by level."
const split_launches_by_level = Ref(true)

function Utils.launch!(arch::ReactantState, grid::ClampedLevelsGrid, workspec::Symbol, kernel!, kernel_args::Vararg{Any, N}; kw...) where N
    if workspec === :xyz && isempty(kw) && split_launches_by_level[]
        Nx, Ny, Nz = size(grid)
        return launch_by_levels!(arch, grid, (1:Nx, 1:Ny, 1:Nz), kernel!, kernel_args...)
    end
    return Utils._launch!(arch, grid, Val(workspec), kernel!, kernel_args...; kw...)
end

function Utils.launch!(arch::ReactantState, grid::ClampedLevelsGrid, parameters::KernelParameters{S, O}, kernel!,
                       kernel_args::Vararg{Any, N}; kw...) where {S, O, N}
    if length(S) == 3 && isempty(kw) && split_launches_by_level[]
        return launch_by_levels!(arch, grid, ntuple(d -> O[d]+1:O[d]+S[d], 3), kernel!, kernel_args...)
    end
    return Utils._launch!(arch, grid, parameters, kernel!, kernel_args...; kw...)
end

function launch_by_levels!(arch, grid, (is, js, ks), kernel!, kernel_args...)
    Nz = size(grid, 3)
    between = max(first(ks), 1 + interior_level_margin):min(last(ks), Nz - interior_level_margin)
    length(between) > 1 || return Utils._launch!(arch, grid, KernelParameters(is, js, ks), kernel!, kernel_args...)

    for k in ks
        k in between || Utils._launch!(arch, grid, KernelParameters(is, js, k:k), kernel!, kernel_args...)
    end

    marked = interior_levels(grid)
    marked_args = map(a -> a === grid ? marked : a, kernel_args)
    Utils._launch!(arch, marked, KernelParameters(is, js, between), kernel!, marked_args...)

    return nothing
end
