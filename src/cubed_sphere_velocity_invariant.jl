#####
##### Velocity-form vector-invariant momentum advection on the circumcentric cubed sphere
#####
##### The horizontal terms of the velocity tendency are those of the operator interface of
##### `Oceananigans.MultiRegion`, so that other weights can be swapped in without touching this file:
#####
#####     ∂t u = (Σ W q̃ Φ′) / (Δx Δz) − δx K / Δx,     q = (ζ + f) / ρ,     Φ = ρ Ax u,
#####
##### with the pairing weights `W` of `CubedSpherePairing` (`compute_face_vorticity!`, `vortex_force_uᶠᶜᶜ`) and
##### `K` from `LinearExactKineticEnergy` (`compute_kinetic_energy!`), velocities being dual-arc means. `Φ` is the mass
##### flux, so that `W = -Wᵀ` makes the vortex force do no work on `Σ ρ V u²/2`, whatever `q` is reconstructed at the
##### faces. The Coriolis force is inside `q`.

using Oceananigans.Coriolis: fᶠᶠᵃ, HydrostaticSphericalCoriolis, FPlane
using Oceananigans.Fields: CenterField
using Oceananigans.MultiRegion: MultiRegion, MultiRegionGrids, MultiRegionObject, CubedSpherePairing,
                                CubedSphereKineticMesh, LinearExactKineticEnergy, DualArcMean,
                                compute_kinetic_energy!, compute_face_vorticity!,
                                vortex_force_uᶠᶜᶜ, vortex_force_vᶜᶠᶜ
using Oceananigans.Operators: ζ₃ᶠᶠᶜ, Ax_qᶠᶜᶜ, Ay_qᶜᶠᶜ, ℑxyᶠᶠᵃ, δxᶠᶜᶜ, δyᶜᶠᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ, Δzᶠᶜᶜ, Δzᶜᶠᶜ
using Oceananigans.Utils: Utils, getregion, @apply_regionally

struct PairedHorizontalTerms{R, P, E, K}
    reconstruction :: R    # upwind-biased reconstruction of q, or `nothing` for second-order centred
    pairing :: P           # `nothing` until materialized on a grid
    kinetic_energy_scheme :: E
    kinetic_energy :: K
end

PairedHorizontalTerms(reconstruction) = PairedHorizontalTerms(reconstruction, nothing, nothing, nothing)

const PairedVVI = VelocityVectorInvariant{<:Any, <:Any, <:PairedHorizontalTerms}

"""
    CubedSphereVelocityVectorInvariant(FT; order = 5)

Velocity-form vector-invariant momentum advection on a `ConformalCubedSphereGrid` with one region per panel, using
the antisymmetric cell pairing and linear-exact kinetic energy of `Oceananigans.MultiRegion`. `order` is the order of
the WENO reconstruction of `(ζ + f) / ρ` and of the vertical and `w` advection; `order = nothing` is second-order
centred throughout.
"""
function CubedSphereVelocityVectorInvariant(FT::DataType = Oceananigans.defaults.FloatType; order = 5)
    scheme = isnothing(order) ? nothing : WENO(FT; order)
    horizontal = PairedHorizontalTerms(scheme)
    N = isnothing(order) ? 2 : max(2, required_halo_size_x(scheme))
    return VelocityVectorInvariant{N, FT}(horizontal, scheme)
end

Base.summary(t::PairedHorizontalTerms) = string("PairedHorizontalTerms(", isnothing(t.reconstruction) ? "centred" : summary(t.reconstruction), ")")
Base.summary(s::PairedVVI) = string("CubedSphereVelocityVectorInvariant(", summary(s.horizontal), ")")
Base.summary(s::VelocityVectorInvariant{<:Any, <:Any, <:PairedHorizontalTerms, Nothing}) =
    string("CubedSphereVelocityVectorInvariant(", summary(s.horizontal), ")")

function Oceananigans.Advection.materialize_advection(t::PairedHorizontalTerms, grid::MultiRegionGrids)
    isnothing(t.pairing) || return t
    mesh = CubedSphereKineticMesh(grid)
    pairing = CubedSpherePairing(grid; mesh, scheme = t.reconstruction, stencil = Oceananigans.Advection.DefaultStencil())
    kinetic_energy_scheme = LinearExactKineticEnergy(grid; mesh, velocity_meaning = DualArcMean())
    return PairedHorizontalTerms(t.reconstruction, pairing, kinetic_energy_scheme, CenterField(grid))
end

Oceananigans.Advection.materialize_advection(t::PairedHorizontalTerms, grid) =
    throw(ArgumentError("CubedSphereVelocityVectorInvariant needs a ConformalCubedSphereGrid with one region per panel"))

Oceananigans.Advection.materialize_advection(s::MultiRegionObject{<:Tuple{Vararg{PairedVVI}}}, grid::MultiRegionGrids) =
    materialize_advection(first(s.regional_objects), grid)

# The kernels of one region see that region's weights and fields
function regional_terms(t::PairedHorizontalTerms, r)
    isnothing(t.pairing) && return t
    return PairedHorizontalTerms(nothing, getregion(t.pairing, r), nothing, getregion(t.kinetic_energy, r))
end

function regional_scheme(s::VelocityVectorInvariant{N, FT}, r) where {N, FT}
    horizontal = regional_terms(s.horizontal, r)
    scheme = getregion(s.scheme, r)
    return VelocityVectorInvariant{N, FT}(horizontal, scheme)
end

Utils.getregion(s::PairedVVI, r) = regional_scheme(s, r)
Utils._getregion(s::PairedVVI, r) = regional_scheme(s, r)

Adapt.adapt_structure(to, t::PairedHorizontalTerms) =
    PairedHorizontalTerms(nothing, Adapt.adapt(to, t.pairing), nothing, Adapt.adapt(to, t.kinetic_energy))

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

#####
##### The velocity tendency terms (returned with the sign of u·∇u)
#####

@inline x_velocity_advection(i, j, k, grid, s::PairedVVI, velocities, ρ, ρw) =
    - vortex_force_uᶠᶜᶜ(i, j, k, grid, s.horizontal.pairing, x_mass_transport, y_mass_transport,
                        velocities.u, velocities.v, ρ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid) / Δzᶠᶜᶜ(i, j, k, grid) +
    δxᶠᶜᶜ(i, j, k, grid, s.horizontal.kinetic_energy) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid) +
    x_vertical(i, j, k, grid, s, ρ, ρw, velocities.u)

@inline y_velocity_advection(i, j, k, grid, s::PairedVVI, velocities, ρ, ρw) =
    - vortex_force_vᶜᶠᶜ(i, j, k, grid, s.horizontal.pairing, x_mass_transport, y_mass_transport,
                        velocities.u, velocities.v, ρ) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid) / Δzᶜᶠᶜ(i, j, k, grid) +
    δyᶜᶠᶜ(i, j, k, grid, s.horizontal.kinetic_energy) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid) +
    y_vertical(i, j, k, grid, s, ρ, ρw, velocities.v)

# Shallow atmosphere: no curvature terms
@inline z_velocity_advection(i, j, k, grid, s::PairedVVI, velocities) =
    z_advection(i, j, k, grid, s, velocities.u, velocities.v, velocities.w)

#####
##### Coriolis is inside q, and the fields the kernels read
#####

AtmosphereModels.momentum_coriolis(::PairedVVI, coriolis) = nothing

function AtmosphereModels.update_momentum_auxiliaries!(s::PairedVVI, model)
    coriolis = model.coriolis
    coriolis isa Union{Nothing, FPlane, HydrostaticSphericalCoriolis} ||
        throw(ArgumentError("CubedSphereVelocityVectorInvariant supports traditional Coriolis only"))
    u, v = model.velocities.u, model.velocities.v
    ρ = continuity_density(model.dynamics)
    terms = s.horizontal
    compute_kinetic_energy!(terms.kinetic_energy, terms.kinetic_energy_scheme, u, v)
    compute_face_vorticity!(terms.pairing, u, v, ρ, coriolis;
                            q = paired_potential_vorticity, Φᵘ = x_mass_transport, Φᵛ = y_mass_transport)
    return nothing
end
