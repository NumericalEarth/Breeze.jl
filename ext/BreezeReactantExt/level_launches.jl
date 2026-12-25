#####
##### Compiled launches over a terrain-following grid, split by level
#####
##### See "Vertical indices clamped at the boundary levels" in `TerrainFollowingDiscretization`: a three-dimensional
##### launch of a kernel declared with `clamps_levels` becomes one launch per level near the bottom and the top, in which
##### a clamped vertical index is a constant, and one launch of the levels between over the grid marked with
##### `InteriorLevels`, in which it is the level itself. Every read is then a slice. The cells and the arithmetic are
##### those of the single launch.
#####

using Oceananigans.DistributedComputations: Distributed
using Oceananigans.Utils: Utils, KernelParameters
using Breeze.TerrainFollowingDiscretization: ClampedLevelsGrid, interior_levels, interior_level_margin
using Breeze.Utils: clamps_levels

"Whether compiled three-dimensional launches of kernels that clamp vertical indices are split by level."
const split_launches_by_level = Ref(true)

# One device, or a sharded architecture, whose launches cover the whole grid
const AnyReactantState = Union{ReactantState, Distributed{<:ReactantState}}

# The ranges of a three-dimensional launch, or `nothing` for any other
launch_ranges(grid, workspec) = nothing
launch_ranges(grid, workspec::Symbol) = workspec === :xyz ? map(N -> 1:N, size(grid)) : nothing
launch_ranges(grid, workspec::NTuple{3, Int}) = map(N -> 1:N, workspec)
launch_ranges(grid, ::KernelParameters{S, O}) where {S, O} = length(S) == 3 ? ntuple(d -> O[d]+1:O[d]+S[d], 3) : nothing

for Workspec in (:Symbol, :(NTuple{3, Int}), :KernelParameters)
    @eval function Utils.launch!(arch::AnyReactantState, grid::ClampedLevelsGrid, workspec::$Workspec, kernel!,
                                 kernel_args::Vararg{Any, N}; kw...) where N
        ranges = launch_ranges(grid, workspec)
        if split_launches_by_level[] && clamps_levels(kernel!) && !isnothing(ranges) && isempty(kw)
            return launch_by_levels!(arch, grid, ranges, kernel!, kernel_args...)
        end
        return Utils._launch!(arch, grid, workspec isa Symbol ? Val(workspec) : workspec, kernel!, kernel_args...; kw...)
    end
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
