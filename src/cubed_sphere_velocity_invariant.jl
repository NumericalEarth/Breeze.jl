#####
##### Velocity-form vector-invariant momentum advection on the circumcentric cubed sphere
#####
##### By default the horizontal terms are Oceananigans' stock `VectorInvariant` ones. Either may be replaced by an
##### operator of the interface of `Oceananigans.MultiRegion`, chosen by its weights provider:
#####
#####     vortex_weights:   ∂t u = (Σ W q̃ Φ′) / (Δx Δz) + …,   q = (ζ + f) / ρ,   Φ = ρ Ax u,
#####     kinetic_weights:  ∂t u = … − δx K / Δx,
#####
##### velocities being dual-arc means. `Φ` is the mass flux, so that `W = -Wᵀ` makes the vortex force do no work on
##### `Σ ρ V u²/2`, whatever `q` is reconstructed at the faces. With `vortex_weights` the Coriolis force is inside `q`.

using Oceananigans.Coriolis: fᶠᶠᵃ, HydrostaticSphericalCoriolis, FPlane
using KernelAbstractions: @kernel, @index
using Oceananigans.Architectures: architecture
using Oceananigans.Fields: CenterField, Field
using Oceananigans.Grids: Face, Center
using Oceananigans.MultiRegion: MultiRegion, MultiRegionGrids, MultiRegionObject, SharedVertexQ,
                                CubedSphereKineticMesh, CubedSphereVortexOperator, CubedSphereKineticEnergy,
                                compute_kinetic_energy!, compute_face_vorticity!,
                                vortex_force_uᶠᶜᶜ, vortex_force_vᶜᶠᶜ
using Oceananigans.Operators: ζ₃ᶠᶠᶜ, Ax_qᶠᶜᶜ, Ay_qᶜᶠᶜ, ℑxyᶠᶠᵃ, δxᶠᶜᶜ, δyᶜᶠᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ, Δzᶠᶜᶜ, Δzᶜᶠᶜ
using Oceananigans.Utils: Utils, getregion, @apply_regionally, launch!, KernelParameters

struct PairedHorizontalTerms{S, R, WV, WK, P, E, K}
    stock :: S             # Oceananigans `VectorInvariant`, for the terms without weights
    reconstruction :: R    # upwind-biased reconstruction of q, or `nothing` for second-order centred
    vortex_weights :: WV   # provider, or `nothing` for the stock vorticity flux
    kinetic_weights :: WK  # provider, or `nothing` for the stock kinetic energy gradient
    pairing :: P           # `nothing` until materialized on a grid, or when stock
    kinetic_energy_scheme :: E
    kinetic_energy :: K
end

const PairedVVI = VelocityVectorInvariant{<:Any, <:Any, <:PairedHorizontalTerms}

"""
    CubedSphereVelocityVectorInvariant(FT; order = 5, vortex_weights = nothing, kinetic_weights = nothing)

**Experimental.** Velocity-form vector-invariant momentum advection on a `ConformalCubedSphereGrid` with one region per panel. With the
default weights it is `VelocityWENOVectorInvariant(FT; order)` (`VelocityVectorInvariant(FT)` for `order = nothing`),
that is, the stock operators. `vortex_weights` (for example `StockPairing()`) replaces the vorticity flux by a
`CubedSphereVortexOperator`; `StockPairing` and `CornerLocal` take `q` at the shared vertex and are centred, so
`order` then applies only to the other terms, and `kinetic_weights` (for example `FaceMeanSquare()`) replaces
the kinetic energy gradient by that of a `CubedSphereKineticEnergy`, both from `Oceananigans.MultiRegion`.
`CellPairing` with `LinearExactFit` (scheme C) is **REJECTED, numerically unstable**.
"""
function CubedSphereVelocityVectorInvariant(FT::DataType = Oceananigans.defaults.FloatType; order = 5,
                                            vortex_weights = nothing, kinetic_weights = nothing)
    stock = isnothing(order) ? VelocityVectorInvariant(FT) : VelocityWENOVectorInvariant(FT; order)
    isnothing(vortex_weights) && isnothing(kinetic_weights) && return stock
    horizontal = PairedHorizontalTerms(stock.horizontal, stock.scheme, vortex_weights, kinetic_weights,
                                       nothing, nothing, nothing)
    N = max(2, required_halo_size_x(stock))
    return VelocityVectorInvariant{N, FT}(horizontal, stock.scheme)
end

weights_name(::Nothing) = "stock"
weights_name(weights) = string(nameof(typeof(weights)))

Base.summary(t::PairedHorizontalTerms) =
    string("PairedHorizontalTerms(vortex = ", weights_name(t.vortex_weights),
           ", kinetic = ", weights_name(t.kinetic_weights), ")")
Base.summary(s::PairedVVI) = string("CubedSphereVelocityVectorInvariant(", summary(s.horizontal), ")")
Base.summary(s::VelocityVectorInvariant{<:Any, <:Any, <:PairedHorizontalTerms, Nothing}) =
    string("CubedSphereVelocityVectorInvariant(", summary(s.horizontal), ")")

materialize_pairing(::Nothing, grid, mesh, scheme) = nothing
function materialize_pairing(weights, grid, mesh, scheme)
    stencil = Oceananigans.Advection.DefaultStencil()
    MultiRegion.default_q_location(weights) isa SharedVertexQ || return CubedSphereVortexOperator(grid; mesh, weights, scheme, stencil)
    q_location = SharedVertexQ(Field{Face, Face, Center}(grid))
    return CubedSphereVortexOperator(grid; mesh, weights, q_location, scheme = nothing, stencil)
end

materialize_kinetic_energy(::Nothing, grid, mesh) = nothing
materialize_kinetic_energy(weights, grid, mesh) = CubedSphereKineticEnergy(grid; mesh, weights)

function Oceananigans.Advection.materialize_advection(t::PairedHorizontalTerms, grid::MultiRegionGrids)
    isnothing(t.pairing) && isnothing(t.kinetic_energy) || return t
    mesh = CubedSphereKineticMesh(grid)
    pairing = materialize_pairing(t.vortex_weights, grid, mesh, t.reconstruction)
    kinetic_energy_scheme = materialize_kinetic_energy(t.kinetic_weights, grid, mesh)
    kinetic_energy = isnothing(kinetic_energy_scheme) ? nothing : CenterField(grid)
    return PairedHorizontalTerms(materialize_advection(t.stock, grid), t.reconstruction, t.vortex_weights,
                                 t.kinetic_weights, pairing, kinetic_energy_scheme, kinetic_energy)
end

Oceananigans.Advection.materialize_advection(t::PairedHorizontalTerms, grid) =
    throw(ArgumentError("CubedSphereVelocityVectorInvariant with weights needs a ConformalCubedSphereGrid with one region per panel"))

Oceananigans.Advection.materialize_advection(s::MultiRegionObject{<:Tuple{Vararg{PairedVVI}}}, grid::MultiRegionGrids) =
    materialize_advection(first(s.regional_objects), grid)

# The kernels of one region see that region's weights and fields
regional_part(::Nothing, r) = nothing
regional_part(part, r) = getregion(part, r)

regional_terms(t::PairedHorizontalTerms, r) =
    PairedHorizontalTerms(t.stock, nothing, nothing, nothing,
                          regional_part(t.pairing, r), nothing, regional_part(t.kinetic_energy, r))

function regional_scheme(s::VelocityVectorInvariant{N, FT}, r) where {N, FT}
    horizontal = regional_terms(s.horizontal, r)
    scheme = getregion(s.scheme, r)
    return VelocityVectorInvariant{N, FT}(horizontal, scheme)
end

Utils.getregion(s::PairedVVI, r) = regional_scheme(s, r)
Utils._getregion(s::PairedVVI, r) = regional_scheme(s, r)

Adapt.adapt_structure(to, t::PairedHorizontalTerms) =
    PairedHorizontalTerms(Adapt.adapt(to, t.stock), nothing, nothing, nothing,
                          Adapt.adapt(to, t.pairing), nothing, Adapt.adapt(to, t.kinetic_energy))

Architectures.on_architecture(to, t::PairedHorizontalTerms) = t

#####
##### q = (ζ + f) / ρ and the mass transports, as the pairing reads them: `(i, j, k, grid, u, v, ρ, coriolis)`
#####

# At the eight cube vertices three cells meet, and the fourth value of the average would be a corner halo value
@inline function density_at_vertexᶠᶠᶜ(i, j, k, grid, ρ)
    Nx, Ny = size(grid, 1), size(grid, 2)
    west, east = i == 1, i == Nx + 1
    south, north = j == 1, j == Ny + 1
    corner = (west | east) & (south | north)
    @inbounds begin
        ρsw, ρse, ρnw, ρne = ρ[i-1, j-1, k], ρ[i, j-1, k], ρ[i-1, j, k], ρ[i, j, k]
    end
    missing_value = ifelse(west, ifelse(south, ρsw, ρnw), ifelse(south, ρse, ρne))
    total = (ρsw + ρse) + (ρnw + ρne)
    return ifelse(corner, (total - missing_value) / 3, total / 4)
end

@inline paired_potential_vorticity(i, j, k, grid, u, v, ρ, coriolis) =
    (ζ₃ᶠᶠᶜ(i, j, k, grid, u, v) + fᶠᶠᵃ(i, j, k, grid, coriolis)) / density_at_vertexᶠᶠᶜ(i, j, k, grid, ρ)

@inline x_mass_transport(i, j, k, grid, u, v, ρ, args...) = ℑxᶠᵃᵃ(i, j, k, grid, ρ) * Ax_qᶠᶜᶜ(i, j, k, grid, u)
@inline y_mass_transport(i, j, k, grid, u, v, ρ, args...) = ℑyᵃᶠᵃ(i, j, k, grid, ρ) * Ay_qᶜᶠᶜ(i, j, k, grid, v)

# With q at the shared vertex the tendency kernel reads a field. It is computed here on every vertex that is read,
# rather than halo-exchanged, because the exchange misses one cube vertex of each panel.
@kernel function _compute_vertex_potential_vorticity!(q, grid, u, v, ρ, coriolis)
    i, j, k = @index(Global, NTuple)
    @inbounds q[i, j, k] = paired_potential_vorticity(i, j, k, grid, u, v, ρ, coriolis)
end

function compute_vertex_potential_vorticity!(q, u, v, ρ, coriolis)
    grid = q.grid
    parameters = KernelParameters(0:size(grid, 1)+1, 0:size(grid, 2)+1, 1:size(grid, 3))
    launch!(architecture(grid), grid, parameters, _compute_vertex_potential_vorticity!, q, grid, u, v, ρ, coriolis)
    return nothing
end

function update_potential_vorticity!(pairing, u, v, ρ, coriolis)
    if pairing.q_location isa SharedVertexQ
        q = pairing.q_location.q
        @apply_regionally compute_vertex_potential_vorticity!(q, u, v, ρ, coriolis)
    else
        compute_face_vorticity!(pairing, u, v, ρ, coriolis;
                                q = paired_potential_vorticity, Φᵘ = x_mass_transport, Φᵛ = y_mass_transport)
    end
    return nothing
end

#####
##### The velocity tendency terms (returned with the sign of u·∇u)
#####

@inline x_vorticity_term(i, j, k, grid, t, ::Nothing, velocities, ρ) =
    horizontal_advection_U(i, j, k, grid, t.stock, velocities.u, velocities.v) +
    U_dot_∇u_metric(i, j, k, grid, t.stock, velocities, velocities)

@inline y_vorticity_term(i, j, k, grid, t, ::Nothing, velocities, ρ) =
    horizontal_advection_V(i, j, k, grid, t.stock, velocities.u, velocities.v) +
    U_dot_∇v_metric(i, j, k, grid, t.stock, velocities, velocities)

@inline x_vorticity_term(i, j, k, grid, t, pairing, velocities, ρ) =
    - vortex_force_uᶠᶜᶜ(i, j, k, grid, pairing, x_mass_transport, y_mass_transport,
                        velocities.u, velocities.v, ρ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid) / Δzᶠᶜᶜ(i, j, k, grid)

@inline y_vorticity_term(i, j, k, grid, t, pairing, velocities, ρ) =
    - vortex_force_vᶜᶠᶜ(i, j, k, grid, pairing, x_mass_transport, y_mass_transport,
                        velocities.u, velocities.v, ρ) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid) / Δzᶜᶠᶜ(i, j, k, grid)

@inline x_kinetic_term(i, j, k, grid, t, ::Nothing, velocities) =
    bernoulli_head_U(i, j, k, grid, t.stock, velocities.u, velocities.v)

@inline y_kinetic_term(i, j, k, grid, t, ::Nothing, velocities) =
    bernoulli_head_V(i, j, k, grid, t.stock, velocities.u, velocities.v)

@inline x_kinetic_term(i, j, k, grid, t, K, velocities) = δxᶠᶜᶜ(i, j, k, grid, K) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline y_kinetic_term(i, j, k, grid, t, K, velocities) = δyᶜᶠᶜ(i, j, k, grid, K) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)

@inline x_velocity_advection(i, j, k, grid, s::PairedVVI, velocities, ρ, ρw) =
    x_vorticity_term(i, j, k, grid, s.horizontal, s.horizontal.pairing, velocities, ρ) +
    x_kinetic_term(i, j, k, grid, s.horizontal, s.horizontal.kinetic_energy, velocities) +
    x_vertical(i, j, k, grid, s, ρ, ρw, velocities.u)

@inline y_velocity_advection(i, j, k, grid, s::PairedVVI, velocities, ρ, ρw) =
    y_vorticity_term(i, j, k, grid, s.horizontal, s.horizontal.pairing, velocities, ρ) +
    y_kinetic_term(i, j, k, grid, s.horizontal, s.horizontal.kinetic_energy, velocities) +
    y_vertical(i, j, k, grid, s, ρ, ρw, velocities.v)

# Shallow atmosphere: no curvature terms
@inline z_velocity_advection(i, j, k, grid, s::PairedVVI, velocities, w̃=velocities.w) =
    z_advection(i, j, k, grid, s, velocities.u, velocities.v, velocities.w, w̃)

#####
##### With pairing weights Coriolis is inside q; the fields the kernels read
#####

AtmosphereModels.momentum_coriolis(s::PairedVVI, coriolis) = isnothing(s.horizontal.vortex_weights) ? coriolis : nothing

function AtmosphereModels.update_momentum_auxiliaries!(s::PairedVVI, model)
    coriolis = model.coriolis
    isnothing(s.horizontal.vortex_weights) || coriolis isa Union{Nothing, FPlane, HydrostaticSphericalCoriolis} ||
        throw(ArgumentError("CubedSphereVelocityVectorInvariant with vortex_weights supports traditional Coriolis only"))
    u, v = model.velocities.u, model.velocities.v
    ρ = continuity_density(model.dynamics)
    terms = s.horizontal
    isnothing(terms.kinetic_energy) ||
        compute_kinetic_energy!(terms.kinetic_energy, terms.kinetic_energy_scheme, u, v)
    isnothing(terms.pairing) || update_potential_vorticity!(terms.pairing, u, v, ρ, coriolis)
    return nothing
end
