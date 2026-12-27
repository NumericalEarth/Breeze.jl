using Breeze.AtmosphereModels: AtmosphereModels
using Breeze.CompressibleEquations: CompressibleEquations
using Oceananigans: ReactantState
using Oceananigans.DistributedComputations: Distributed
using Oceananigans.Grids: AbstractUnderlyingGrid
using Oceananigans.MultiRegion: MultiRegionGrid, YinYangPartition
using Reactant: Ops

#####
##### The velocities at the faces between Yin-Yang panels that are split between devices. The compiler sends a launch over
##### the single face `Nx + 1` to all devices of a row, and a launch over all faces costs many more messages. Expressions of
##### whole arrays leave each device its own part of the panel. The values are those of the launches over one face.
#####

const SplitPanel = AbstractUnderlyingGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:Distributed{<:ReactantState}}
const SplitYinYangGrid = MultiRegionGrid{<:Any, <:Any, <:Any, <:Any, <:Any, <:YinYangPartition, <:Any, <:Any, <:Distributed{<:ReactantState}}

# Whether each node of `field` lies on the face after the last cell along `dim`, without the halos along the other
# dimensions. The barrier hides the values from the compiler, which otherwise restores the operation on a single face.
function at_seam(field, grid, dim)
    dims = size(parent(field))
    masks = ntuple(3) do d
        nodes = d == dim ? (size(grid, d)+1:size(grid, d)+1) : (1:size(grid, d))
        Ops.broadcast_in_dim(Ops.constant([i in nodes for i in axes(field.data, d)]), [d], [dims...])
    end
    return only(Ops.optimization_barrier(broadcast(&, masks...)))
end

# `momentum` divided by the density interpolated to the faces along `dim`, zero away from the seam.
# The halos can hold NaN, so the mask is applied before the division, which keeps derivatives finite too.
function seam_velocity(mask, momentum, density, dim)
    ρ = parent(density)
    M = size(ρ, dim)
    along(range) = ntuple(d -> d == dim ? range : Colon(), 3)
    FT = eltype(density)
    # The first face is never at the seam. A constant there, not a copy of the first layer: the reverse of that copy
    # sums two layers along a split dimension, which XLA turns into an all-reduce.
    low = [Int(d == dim) for d in 1:3]
    previous = Ops.pad(ρ[along(1:M-1)...], Ops.constant(one(FT)); low, high = [0, 0, 0])
    face_density = ifelse.(mask, FT(0.5) .* (previous .+ ρ), one(FT))
    return ifelse.(mask, momentum, zero(FT)) ./ face_density
end

function AtmosphereModels.launch_seam_face_velocities!(u, v, ρu, ρv, ρ, grid::SplitPanel)
    for (velocity, momentum, dim) in ((u, ρu, 1), (v, ρv, 2))
        mask = at_seam(velocity, grid, dim)
        parent(velocity)[:, :, :] = ifelse.(mask, seam_velocity(mask, parent(momentum), ρ, dim), parent(velocity))
    end
    return nothing
end

# One layer of faces would belong to all devices of a row. Two arrays of the vertical solve hold all faces instead:
# both are free after the acoustic loop, and each stage writes them again before it reads them.
CompressibleEquations.seam_face_velocity_storage(::SplitYinYangGrid) = nothing
CompressibleEquations.stage_end_seam_face_velocities(substepper, ::SplitYinYangGrid) =
    (u = substepper.slow_vertical_momentum_tendency, v = substepper.vertical_solver_source_term)

function CompressibleEquations.launch_time_averaged_seam_face_velocities!(uˢ, vˢ, Σρu′, Σρv′, ρu, ρv, ρᴸ, grid::SplitPanel, inv_Nτ)
    for (velocity, Σ, momentum, dim) in ((uˢ, Σρu′, ρu, 1), (vˢ, Σρv′, ρv, 2))
        mean_momentum = parent(momentum) .+ parent(Σ) .* inv_Nτ
        parent(velocity)[axes(mean_momentum)...] = seam_velocity(at_seam(momentum, grid, dim), mean_momentum, ρᴸ, dim)
    end
    return nothing
end

function CompressibleEquations.launch_set_seam_face_velocities!(u, v, uˢ, vˢ, grid::SplitPanel)
    for (velocity, seam, dim) in ((u, uˢ, 1), (v, vˢ, 2))
        values = parent(seam)[axes(parent(velocity))...]
        parent(velocity)[:, :, :] = ifelse.(at_seam(velocity, grid, dim), values, parent(velocity))
    end
    return nothing
end
