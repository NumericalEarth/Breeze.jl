#####
##### Stored corner vorticity
#####
##### The vorticity at the corners, computed once per tendency evaluation from the velocities alone, so that
##### momentum-form and velocity-form advection can use it alike. Each panel computes it from its own velocities
##### and their filled halos over every corner the kernels read, halo corners included: the values are those
##### the kernels would recompute, and storing it needs no halo exchange of its own.
#####
##### The fields are a `NamedTuple` holding `(ζᵛ, ζᵘ)`, the parts `∂x v` and `∂y u` of `ζ = ζᵛ − ζᵘ`, or `ζ`,
##### the full vorticity `ζ₃ᶠᶠᶜ` (on a cubed sphere panel, with its cube-vertex circulation), or all three.
#####

function corner_vorticity_fields(grid; parts = false, full = true)
    corner_field() = Field{Face, Face, Center}(grid)
    split = parts ? (ζᵛ = corner_field(), ζᵘ = corner_field()) : NamedTuple()
    whole = full ? (; ζ = corner_field()) : NamedTuple()
    return merge(split, whole)
end

# A stored corner field standing for the function of (u, v) that a reconstruction acts on. `P` names that
# function and `S` is -1 where it is the negative of the stored field.
struct StoredCornerVorticity{P, S, A} <: Function
    data :: A
end

StoredCornerVorticity{P, S}(data::A) where {P, S, A} = StoredCornerVorticity{P, S, A}(data)

@inline (ψ::StoredCornerVorticity{P, 1})(i, j, k, grid, args...) where P = @inbounds ψ.data[i, j, k]
@inline (ψ::StoredCornerVorticity{P, -1})(i, j, k, grid, args...) where P = @inbounds -ψ.data[i, j, k]

Adapt.adapt_structure(to, ψ::StoredCornerVorticity{P, S}) where {P, S} = StoredCornerVorticity{P, S}(Adapt.adapt(to, ψ.data))

# The corners a reconstruction and its partners reach: from the second halo point below to the last one above
@inline corner_range(::Type{Flat}, N, H) = 1:N
@inline corner_range(topology, N, H) = 2-H:N+H

@inline store_vorticity_parts!(i, j, k, grid, ::NamedTuple{(:ζ,)}, u, v) = nothing
@inline function store_vorticity_parts!(i, j, k, grid, ζ, u, v)
    @inbounds ζ.ζᵛ[i, j, k] = ζᵛᶠᶠᶜ(i, j, k, grid, u, v)
    @inbounds ζ.ζᵘ[i, j, k] = ζᵘᶠᶠᶜ(i, j, k, grid, u, v)
    return nothing
end

@inline store_full_vorticity!(i, j, k, grid, ::NamedTuple{(:ζᵛ, :ζᵘ)}, u, v) = nothing
@inline store_full_vorticity!(i, j, k, grid, ζ, u, v) = @inbounds ζ.ζ[i, j, k] = ζ₃ᶠᶠᶜ(i, j, k, grid, u, v)

@kernel function _compute_corner_vorticity!(ζ, grid, u, v)
    i, j, k = @index(Global, NTuple)
    store_vorticity_parts!(i, j, k, grid, ζ, u, v)
    store_full_vorticity!(i, j, k, grid, ζ, u, v)
end

# On one grid or panel; nothing is done for a scheme that stores no vorticity
compute_corner_vorticity!(ζ, grid, u, v) = nothing

function compute_corner_vorticity!(ζ::NamedTuple, grid, u, v)
    Nx, Ny, Nz = size(grid)
    Hx, Hy, _ = halo_size(grid)
    TX, TY, _ = topology(grid)
    parameters = KernelParameters(corner_range(TX, Nx, Hx), corner_range(TY, Ny, Hy), 1:Nz)
    launch!(grid.architecture, grid, parameters, _compute_corner_vorticity!, ζ, grid, u, v)
    return nothing
end

# At the four cube vertices of a panel the split parts are replaced by what the centered Lamb pair takes there:
# the full circulation in ζᵛ and nothing in ζᵘ. Upwind reconstructions of the parts read them before this.
@kernel function _set_vertex_vorticity!(ζ, grid, u, v)
    a, b, k = @index(Global, NTuple)
    i = 1 + (a - 1) * grid.Nx
    j = 1 + (b - 1) * grid.Ny
    @inbounds ζ.ζᵛ[i, j, k] = ζ₃ᶠᶠᶜ(i, j, k, grid, u, v)
    @inbounds ζ.ζᵘ[i, j, k] = zero(grid)
end

set_vertex_vorticity!(ζ, grid, u, v) = nothing
set_vertex_vorticity!(ζ::NamedTuple{(:ζ,)}, grid::ConformalCubedSpherePanelGridOfSomeKind, u, v) = nothing

set_vertex_vorticity!(ζ::NamedTuple, grid::ConformalCubedSpherePanelGridOfSomeKind, u, v) =
    launch!(grid.architecture, grid, KernelParameters(1:2, 1:2, 1:size(grid, 3)), _set_vertex_vorticity!, ζ, grid, u, v)

"""
$(TYPEDSIGNATURES)

Compute the stored corner vorticity `ζ` (from `corner_vorticity_fields`) of the velocities `u`, `v`, whose halos
are filled. Call it with the model's grid, single or multi-region, outside any regional launch.
"""
function update_corner_vorticity!(ζ, grid, u, v)
    @apply_regionally compute_corner_vorticity!(ζ, grid, u, v)
    @apply_regionally set_vertex_vorticity!(ζ, grid, u, v)
    return nothing
end
