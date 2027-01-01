#####
##### Velocity-form vector-invariant momentum advection: the model steps the velocity
#####
##### The advective tendency of the velocity is discretised in vector-invariant form,
#####
#####     ∂t u = + v̂ ζ − ∂x K − w ∂z u − u w / a
#####     ∂t v = − û ζ − ∂y K − w ∂z v − v w / a
#####     ∂t w = − û ∂x w − v̂ ∂y w − ∂z (w² / 2) + (u² + v²) / a
#####
##### No momentum flux is differenced anywhere, and there is no mass-divergence term: the tendencies held in
##### momentum units are ρ̄ ∂t u, with ρ̄ the density at the velocity point, and the time stepper advances the
##### velocity, u⁺ = u + Δt (ρ̄ ∂t u) / ρ̄ (see `acoustic_substepping.jl`). The model's `momentum` fields hold
##### ρ̄ u of the current state. The horizontal terms of `u` and `v` are those of Oceananigans' `VectorInvariant`,
##### whose corner vorticity `ζ₃ᶠᶠᶜ` uses the three-edge circulation at the vertices of the conformal cubed sphere.
##### Oceananigans' vertical vector-invariant term is `∂z(w u) + u ∇ₕ·𝐮ₕ`, which assumes `∇·𝐮 = 0`, so the vertical
##### terms here are written in advective form.

using Oceananigans: Oceananigans
using Oceananigans.Advection: AbstractAdvectionScheme, materialize_advection
using Oceananigans.Architectures: Architectures, on_architecture
using Oceananigans.Grids: Grids, AbstractGrid, required_halo_size_x
using Oceananigans.TimeSteppers: TimeSteppers, ExplicitTimeDiscretization
using ..AtmosphereModels: continuity_density, advecting_vertical_velocity
using ..TerrainFollowingDiscretization: TerrainFollowingGrid
using Oceananigans.Advection: VectorInvariant, WENOVectorInvariant, EnstrophyConserving,
                              horizontal_advection_U, horizontal_advection_V, bernoulli_head_U, bernoulli_head_V,
                              U_dot_∇u_metric, U_dot_∇v_metric, U_dot_∇w_metric,
                              biased_interpolate_xᶠᶜᶠ, biased_interpolate_yᶜᶠᶠ, biased_interpolate_zᶠᶜᶠ,
                              biased_interpolate_zᶜᶠᶠ, biased_interpolate_zᶜᶜᶜ, bias
using Oceananigans.Grids: required_halo_size_z, Flat
using Oceananigans.Operators: ℑxᶜᵃᵃ, ℑyᵃᶜᵃ, ℑzᵃᵃᶜ, ∂xᶠᶜᶠ, ∂yᶜᶠᶠ,
                              δxᶜᵃᵃ, δyᵃᶜᵃ, δxᶠᶜᶠ, δyᶜᶠᶠ, Δx⁻¹ᶠᶜᶠ, Δy⁻¹ᶜᶠᶠ, Δx⁻¹ᶜᶜᶠ, Δy⁻¹ᶜᶜᶠ, Δz⁻¹ᶜᶜᶠ, Δz⁻¹ᶠᶜᶜ, Δz⁻¹ᶜᶠᶜ

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

**Experimental.** Velocity-form vector-invariant momentum advection for `AtmosphereModel`. The horizontal vorticity and kinetic-energy
terms are those of `horizontal`, an Oceananigans `VectorInvariant`; the vertical advection of `u`, `v` and the
advection of `w` are in advective form, reconstructed with `scheme` (`nothing` for second-order centred).
With `CompressibleDynamics` this scheme makes the velocity the stepped variable and requires
`AcousticRungeKutta3`. Terrain-following coordinates and adaptive implicit vertical advection are not supported.
"""
struct VelocityVectorInvariant{N, FT, H, A} <: AbstractAdvectionScheme{N, FT, ExplicitTimeDiscretization}
    horizontal :: H
    scheme :: A

    VelocityVectorInvariant{N, FT}(horizontal::H, scheme::A) where {N, FT, H, A} = new{N, FT, H, A}(horizontal, scheme)
end

const VVI = VelocityVectorInvariant
const CentredVVI = VelocityVectorInvariant{<:Any, <:Any, <:Any, Nothing}

"""
    VelocityVectorInvariant(FT; vorticity_scheme = EnstrophyConserving(FT))

Second-order velocity-form vector-invariant momentum advection. `vorticity_scheme` is `EnstrophyConserving()`
or `EnergyConserving()`.
"""
function VelocityVectorInvariant(FT::DataType = Oceananigans.defaults.FloatType;
                                 vorticity_scheme = EnstrophyConserving(FT))
    horizontal = VectorInvariant(FT; vorticity_scheme)
    N = max(required_halo_size_x(horizontal), 1)
    return VelocityVectorInvariant{N, FT}(horizontal, nothing)
end

"""
    VelocityWENOVectorInvariant(FT; order = 5, cube_corner_cells = nothing)

WENO velocity-form vector-invariant momentum advection: upwinded vorticity and kinetic-energy gradient
(Oceananigans `WENOVectorInvariant`), upwinded advective vertical terms and `w` advection.
"""
function VelocityWENOVectorInvariant(FT::DataType = Oceananigans.defaults.FloatType; order = 5,
                                     cube_corner_cells = nothing)
    horizontal = WENOVectorInvariant(FT; order, cube_corner_cells)
    scheme = WENO(FT; order)
    N = max(required_halo_size_x(horizontal), required_halo_size_x(scheme))
    return VelocityVectorInvariant{N, FT}(horizontal, scheme)
end

TimeSteppers.time_discretization(::VVI) = ExplicitTimeDiscretization()
@inline Grids.required_halo_size_x(::VVI{N}) where N = N
@inline Grids.required_halo_size_y(::VVI{N}) where N = N
@inline Grids.required_halo_size_z(s::VVI) = isnothing(s.scheme) ? 1 : required_halo_size_z(s.scheme)

Adapt.adapt_structure(to, s::VVI{N, FT}) where {N, FT} =
    VelocityVectorInvariant{N, FT}(Adapt.adapt(to, s.horizontal), Adapt.adapt(to, s.scheme))
Architectures.on_architecture(to, s::VVI{N, FT}) where {N, FT} =
    VelocityVectorInvariant{N, FT}(on_architecture(to, s.horizontal), on_architecture(to, s.scheme))

materialize_velocity_scheme(::Nothing, grid) = nothing
materialize_velocity_scheme(scheme, grid) = materialize_advection(scheme, grid)

Oceananigans.Advection.materialize_advection(s::VVI{N, FT}, grid) where {N, FT} =
    VelocityVectorInvariant{N, FT}(materialize_advection(s.horizontal, grid), materialize_velocity_scheme(s.scheme, grid))

Oceananigans.Advection.adapt_advection_order(s::VVI, grid::AbstractGrid) = s

Base.summary(s::CentredVVI) = string("VelocityVectorInvariant(", summary(s.horizontal.vorticity_scheme), ")")
Base.summary(s::VVI) = string("VelocityWENOVectorInvariant(", summary(s.scheme), ")")
Base.show(io::IO, s::VVI) = print(io, summary(s))

#####
##### Vertical advection of u and v, at (f, c, c) and (c, f, c)
#####
##### The advecting flux is the vertical momentum ρw that continuity uses, and the velocity jumps across a face are
##### weighted by it and divided by the density at the velocity point:
#####
#####     (ρ̄ˣ)⁻¹ [F̄ˣₖ₊₁ (uᴿₖ₊₁ − uₖ) − F̄ˣₖ (uᴿₖ − uₖ)] / Δz,     F = ρw,
#####
##### so that, with continuity, the momentum changes by a flux difference in the vertical. For the centred
##### reconstruction this is `ℑz(F̄ˣ δz u) / (Δz ρ̄ˣ)`, whose energy contribution cancels that of the mass
##### divergence face by face. `w ∂z u` with an averaged `w` does not: its energy error is `−Σ w Δρ (Δu)² / 4`.
##### Fixed height levels only.

@inline face_uᶠᶜᶠ(i, j, k, grid, ::Nothing, F̃, u) = @inbounds (u[i, j, k-1] + u[i, j, k]) / 2
@inline face_vᶜᶠᶠ(i, j, k, grid, ::Nothing, F̃, v) = @inbounds (v[i, j, k-1] + v[i, j, k]) / 2
@inline face_uᶠᶜᶠ(i, j, k, grid, scheme, F̃, u) = biased_interpolate_zᶠᶜᶠ(i, j, k, grid, scheme, bias(F̃), u)
@inline face_vᶜᶠᶠ(i, j, k, grid, scheme, F̃, v) = biased_interpolate_zᶜᶠᶠ(i, j, k, grid, scheme, bias(F̃), v)

# ρw vanishes on the bottom and top faces, so the reconstruction there does not contribute
@inline function upward_jump_uᶠᶜᶜ(i, j, k, kᶠ, grid, scheme, ρw, u)
    F̃ = ℑxᶠᵃᵃ(i, j, kᶠ, grid, ρw)
    return F̃ * (face_uᶠᶜᶠ(i, j, kᶠ, grid, scheme, F̃, u) - @inbounds u[i, j, k])
end

@inline function upward_jump_vᶜᶠᶜ(i, j, k, kᶠ, grid, scheme, ρw, v)
    F̃ = ℑyᵃᶠᵃ(i, j, kᶠ, grid, ρw)
    return F̃ * (face_vᶜᶠᶠ(i, j, kᶠ, grid, scheme, F̃, v) - @inbounds v[i, j, k])
end

@inline function x_vertical(i, j, k, grid, s::VVI, ρ, ρw, u)
    δF = upward_jump_uᶠᶜᶜ(i, j, k, k+1, grid, s.scheme, ρw, u) - upward_jump_uᶠᶜᶜ(i, j, k, k, grid, s.scheme, ρw, u)
    return δF * Δz⁻¹ᶠᶜᶜ(i, j, k, grid) / ℑxᶠᵃᵃ(i, j, k, grid, ρ)
end

@inline function y_vertical(i, j, k, grid, s::VVI, ρ, ρw, v)
    δF = upward_jump_vᶜᶠᶜ(i, j, k, k+1, grid, s.scheme, ρw, v) - upward_jump_vᶜᶠᶜ(i, j, k, k, grid, s.scheme, ρw, v)
    return δF * Δz⁻¹ᶜᶠᶜ(i, j, k, grid) / ℑyᵃᶠᵃ(i, j, k, grid, ρ)
end

@inline reconstructed_zᵃᵃᶜ(i, j, k, grid, scheme, w̃, c) = biased_interpolate_zᶜᶜᶜ(i, j, k, grid, scheme, bias(w̃), c)

# No vertical advection on a `Flat` vertical direction (the stencils above index the neighbouring levels directly)
const ZFlatGrid = AbstractGrid{<:Any, <:Any, <:Any, Flat}
@inline x_vertical(i, j, k, grid::ZFlatGrid, s::VVI, ρ, ρw, u) = zero(grid)
@inline y_vertical(i, j, k, grid::ZFlatGrid, s::VVI, ρ, ρw, v) = zero(grid)

#####
##### Advection of w, at (c, c, f)
#####

@inline u_∂x_wᶠᶜᶠ(i, j, k, grid, u, w) = ℑzᵃᵃᶠ(i, j, k, grid, u) * ∂xᶠᶜᶠ(i, j, k, grid, w)
@inline v_∂y_wᶜᶠᶠ(i, j, k, grid, v, w) = ℑzᵃᵃᶠ(i, j, k, grid, v) * ∂yᶜᶠᶠ(i, j, k, grid, w)
@inline half_w²ᶜᶜᶜ(i, j, k, grid, w) = @inbounds (w[i, j, k]^2 + w[i, j, k+1]^2) / 4

# On terrain-following grids `u·∇w = u ∂x w|ᵣ + v ∂y w|ᵣ + w̃ ∂z w`: the horizontal differences are taken along the
# coordinate surfaces (not with `∂x`, which is at constant height), and the vertical advection is by the velocity
# `w̃` that crosses those surfaces, while the differenced quantity is the Cartesian `w`. Elsewhere `w̃ === w`.
@inline u_δx_wᶠᶜᶠ(i, j, k, grid, u, w) = ℑzᵃᵃᶠ(i, j, k, grid, u) * δxᶠᶜᶠ(i, j, k, grid, w) * Δx⁻¹ᶠᶜᶠ(i, j, k, grid)
@inline v_δy_wᶜᶠᶠ(i, j, k, grid, v, w) = ℑzᵃᵃᶠ(i, j, k, grid, v) * δyᶜᶠᶠ(i, j, k, grid, w) * Δy⁻¹ᶜᶠᶠ(i, j, k, grid)

@inline w_horizontal(i, j, k, grid, u, v, w) =
    ℑxᶜᵃᵃ(i, j, k, grid, u_∂x_wᶠᶜᶠ, u, w) + ℑyᵃᶜᵃ(i, j, k, grid, v_∂y_wᶜᶠᶠ, v, w)

@inline w_horizontal(i, j, k, grid::TerrainFollowingGrid, u, v, w) =
    ℑxᶜᵃᵃ(i, j, k, grid, u_δx_wᶠᶜᶠ, u, w) + ℑyᵃᶜᵃ(i, j, k, grid, v_δy_wᶜᶠᶠ, v, w)

# w̃ ∂z w, with the advecting velocity `w̃` and the advected `w`
@inline w_vertical(i, j, k, grid, ::CentredVVI, w̃, w) =
    (half_w²ᶜᶜᶜ(i, j, k, grid, w) - half_w²ᶜᶜᶜ(i, j, k-1, grid, w)) * Δz⁻¹ᶜᶜᶠ(i, j, k, grid)

# `w̃ δz w` at centers, averaged to the face; with `w̃ === w` it is the difference of `w² / 2` above
@inline w̃_δz_wᶜᶜᶜ(i, j, k, grid, w̃, w) = @inbounds (w̃[i, j, k] + w̃[i, j, k+1]) * (w[i, j, k+1] - w[i, j, k]) / 2

@inline w_vertical(i, j, k, grid::TerrainFollowingGrid, ::CentredVVI, w̃, w) =
    (w̃_δz_wᶜᶜᶜ(i, j, k, grid, w̃, w) + w̃_δz_wᶜᶜᶜ(i, j, k-1, grid, w̃, w)) * Δz⁻¹ᶜᶜᶠ(i, j, k, grid) / 2

@inline function w_vertical(i, j, k, grid, s::VVI, w̃, w)
    ŵ = @inbounds w̃[i, j, k]
    δᶻ = reconstructed_zᵃᵃᶜ(i, j, k,   grid, s.scheme, ŵ, w) -
         reconstructed_zᵃᵃᶜ(i, j, k-1, grid, s.scheme, ŵ, w)
    return ŵ * δᶻ * Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
end

@inline z_advection(i, j, k, grid, s::CentredVVI, u, v, w, w̃=w) =
    w_horizontal(i, j, k, grid, u, v, w) + w_vertical(i, j, k, grid, s, w̃, w)

@inline function z_advection(i, j, k, grid, s::VVI, u, v, w, w̃=w)
    scheme = s.scheme
    ũ = ℑzᵃᵃᶠ(i, j, k, grid, ℑxᶜᵃᵃ, u)
    ṽ = ℑzᵃᵃᶠ(i, j, k, grid, ℑyᵃᶜᵃ, v)

    # Difference operators, not explicit indices, so that a `Flat` direction is skipped
    δˣ = δxᶜᵃᵃ(i, j, k, grid, biased_interpolate_xᶠᶜᶠ, scheme, bias(ũ), w)
    δʸ = δyᵃᶜᵃ(i, j, k, grid, biased_interpolate_yᶜᶠᶠ, scheme, bias(ṽ), w)

    return ũ * δˣ * Δx⁻¹ᶜᶜᶠ(i, j, k, grid) +
           ṽ * δʸ * Δy⁻¹ᶜᶜᶠ(i, j, k, grid) +
           w_vertical(i, j, k, grid, s, w̃, w)
end

#####
##### Advective tendencies of the velocity (returned with the sign of u·∇u)
#####

@inline x_velocity_advection(i, j, k, grid, s::VVI, velocities, ρ, ρw) =
    horizontal_advection_U(i, j, k, grid, s.horizontal, velocities.u, velocities.v) +
    bernoulli_head_U(i, j, k, grid, s.horizontal, velocities.u, velocities.v) +
    x_vertical(i, j, k, grid, s, ρ, ρw, velocities.u) +
    U_dot_∇u_metric(i, j, k, grid, s.horizontal, velocities, velocities)

@inline y_velocity_advection(i, j, k, grid, s::VVI, velocities, ρ, ρw) =
    horizontal_advection_V(i, j, k, grid, s.horizontal, velocities.u, velocities.v) +
    bernoulli_head_V(i, j, k, grid, s.horizontal, velocities.u, velocities.v) +
    y_vertical(i, j, k, grid, s, ρ, ρw, velocities.v) +
    U_dot_∇v_metric(i, j, k, grid, s.horizontal, velocities, velocities)

@inline z_velocity_advection(i, j, k, grid::ZFlatGrid, s::VVI, velocities, w̃=velocities.w) = zero(grid)

@inline z_velocity_advection(i, j, k, grid, s::VVI, velocities, w̃=velocities.w) =
    z_advection(i, j, k, grid, s, velocities.u, velocities.v, velocities.w, w̃) +
    U_dot_∇w_metric(i, j, k, grid, s.horizontal, velocities, velocities)

#####
##### Tendencies in momentum units, ρ̄ ∂t u: the negative is what the model subtracts
#####

AtmosphereModels.steps_velocity(::VVI) = true

@inline function AtmosphereModels.x_momentum_flux_divergence(i, j, k, grid, s::VVI, momentum, velocities, dynamics)
    ρ = continuity_density(dynamics)
    ρw = momentum[3]
    return ℑxᶠᵃᵃ(i, j, k, grid, ρ) * x_velocity_advection(i, j, k, grid, s, velocities, ρ, ρw)
end

@inline function AtmosphereModels.y_momentum_flux_divergence(i, j, k, grid, s::VVI, momentum, velocities, dynamics)
    ρ = continuity_density(dynamics)
    ρw = momentum[3]
    return ℑyᵃᶠᵃ(i, j, k, grid, ρ) * y_velocity_advection(i, j, k, grid, s, velocities, ρ, ρw)
end

@inline function AtmosphereModels.z_momentum_flux_divergence(i, j, k, grid, s::VVI, momentum, velocities, dynamics)
    ρ = continuity_density(dynamics)
    w̃ = advecting_vertical_velocity(dynamics, velocities)
    return ℑzᵃᵃᶠ(i, j, k, grid, ρ) * z_velocity_advection(i, j, k, grid, s, velocities, w̃)
end
