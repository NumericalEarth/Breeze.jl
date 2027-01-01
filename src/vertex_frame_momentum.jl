#####
##### Momentum-coupled advection with the vertex frames of the conformal cubed sphere
#####
##### The momentum argument of these kernels is the advecting momentum, whose horizontal components are the mass fluxes
##### `M` through the faces. With `u` the line-mean velocity,
#####
#####     ρ̄ [-F (ζ + f) + δK] + u ∇⋅M + ∂z(ρw u)                          for u and v,
#####     ∇⋅(M w) - w ∇ₕ⋅M + ρ̄ w ∂z w + w ∇⋅(M, ρw)                      for w.

using Oceananigans.Advection: update_reconstruction_geometry!, biased_interpolate_xᶠᶜᶠ, biased_interpolate_yᶜᶠᶠ, bias
using Oceananigans.MultiRegion: MultiRegionGrids
using Oceananigans.MultiRegion.CubedSphereVertexFrames: VertexFramesVectorInvariant
using Oceananigans.Operators: Axᶠᶜᶠ, Ayᶜᶠᶠ, V⁻¹ᶜᶜᶠ, δxᶠᶜᶜ, δyᶜᶠᶜ, ℑzᵃᵃᶠ
using Oceananigans.Operators: Δxᶠᶜᶜ, Δyᶠᶜᶜ, Δxᶜᶠᶜ, Δyᶜᶠᶜ, Δzᶠᶜᶜ, Δzᶜᶠᶜ, Δz⁻¹ᶜᶜᶠ
using Oceananigans.Coriolis: Coriolis
using Oceananigans.OrthogonalSphericalShellGrids: ConformalCubedSpherePanelGridOfSomeKind
using Oceananigans.Utils: Utils, getregion
using ..AtmosphereModels: AtmosphereModels, continuity_density, mass_fluxes, materialize_mass_fluxes

const FramesForm = VertexFramesVectorInvariant

AtmosphereModels.scheme_mass_fluxes(s::MCVVI) = s.mass_fluxes

# Frames with a `planetary_vorticity` hold f, so the momentum tendencies take no Coriolis force besides
function AtmosphereModels.momentum_coriolis(s::MCVVI, coriolis)
    horizontal = s.velocity_form.horizontal
    horizontal isa FramesForm || return coriolis
    coriolis isa NontraditionalSphericalCoriolis &&
        return StarNontraditionalCoriolis(coriolis.rotation_rate, s.mass_fluxes.normal.u, s.mass_fluxes.normal.v)
    # the copies that tendency kernels read hold no `planetary_vorticity`: the constructor makes this check
    isnothing(horizontal.reconstruction_geometry.planetary_vorticity) && return coriolis
    isnothing(coriolis) && return nothing
    throw(ArgumentError("The vertex frames hold the planetary vorticity: build the model with coriolis = nothing " *
                        "or NontraditionalSphericalCoriolis"))
end

function materialize_frame_mass_fluxes(::FramesForm, grid)
    terrain = grid isa MultiRegionGrids && getregion(grid, 1) isa TerrainFollowingGrid
    return materialize_mass_fluxes(grid; terrain)
end

function materialize_frame_mass_fluxes(horizontal, grid)
    isnothing(materialize_mass_fluxes(grid)) && return nothing
    throw(ArgumentError("On a grid with a volume_flux_operator, momentum advection needs the reconstruction_geometry " *
                        "VertexFrames"))
end

AtmosphereModels.update_momentum_auxiliaries!(s::MCVVI, model) = update_frames!(s.velocity_form.horizontal, model)

update_frames!(horizontal, model) = nothing

function update_frames!(horizontal::FramesForm, model)
    update_reconstruction_geometry!(horizontal.reconstruction_geometry, model.velocities, mass_fluxes(model).normal)
    return nothing
end

Utils.getregion(s::VVI{N, FT}, r) where {N, FT} = VelocityVectorInvariant{N, FT}(getregion(s.horizontal, r), s.scheme)
Utils._getregion(s::VVI, r) = getregion(s, r)

Utils.getregion(s::MCVVI{N, FT}, r) where {N, FT} =
    MomentumCoupledVelocityVectorInvariant{N, FT}(getregion(s.velocity_form, r), s.time_discretization,
                                                  s.vorticity_flux, s.divergence_split,
                                                  getregion(s.mass_fluxes, r))
Utils._getregion(s::MCVVI, r) = getregion(s, r)

@inline function horizontal_momentum_U(i, j, k, grid, s, horizontal::FramesForm, velocities, ρu, ρv, ρ)
    frames = horizontal.reconstruction_geometry
    δK = δxᶠᶜᶜ(i, j, k, grid, frames.kinetic_energy) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    return ℑxᶠᵃᵃ(i, j, k, grid, ρ) * (δK - @inbounds(frames.vorticity_flux.u[i, j, k]))
end

@inline function horizontal_momentum_V(i, j, k, grid, s, horizontal::FramesForm, velocities, ρu, ρv, ρ)
    frames = horizontal.reconstruction_geometry
    δK = δyᶜᶠᶜ(i, j, k, grid, frames.kinetic_energy) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    return ℑyᵃᶠᵃ(i, j, k, grid, ρ) * (δK - @inbounds(frames.vorticity_flux.v[i, j, k]))
end

@inline mass_flux_xᶠᶜᶠ(i, j, k, grid, ρu) = Axᶠᶜᶠ(i, j, k, grid) * ℑzᵃᵃᶠ(i, j, k, grid, ρu)
@inline mass_flux_yᶜᶠᶠ(i, j, k, grid, ρv) = Ayᶜᶠᶠ(i, j, k, grid) * ℑzᵃᵃᶠ(i, j, k, grid, ρv)

@inline function w_flux_xᶠᶜᶠ(i, j, k, grid, scheme, ρu, w)
    F = mass_flux_xᶠᶜᶠ(i, j, k, grid, ρu)
    return F * biased_interpolate_xᶠᶜᶠ(i, j, k, grid, scheme, bias(F), w)
end

@inline function w_flux_yᶜᶠᶠ(i, j, k, grid, scheme, ρv, w)
    F = mass_flux_yᶜᶠᶠ(i, j, k, grid, ρv)
    return F * biased_interpolate_yᶜᶠᶠ(i, j, k, grid, scheme, bias(F), w)
end

@inline function vertical_momentum_advection(i, j, k, grid, s, horizontal::FramesForm, momentum, velocities, dynamics)
    ρu, ρv = momentum.ρu, momentum.ρv
    w = velocities.w
    w̃ = advecting_vertical_velocity(dynamics, velocities)
    scheme = s.velocity_form.scheme
    flux_divergence = δxᶜᵃᵃ(i, j, k, grid, w_flux_xᶠᶜᶠ, scheme, ρu, w) + δyᵃᶜᵃ(i, j, k, grid, w_flux_yᶜᶠᶠ, scheme, ρv, w)
    mass_divergence = δxᶜᵃᵃ(i, j, k, grid, mass_flux_xᶠᶜᶠ, ρu) + δyᵃᶜᵃ(i, j, k, grid, mass_flux_yᶜᶠᶠ, ρv)
    horizontal_advection = (flux_divergence - @inbounds(w[i, j, k]) * mass_divergence) * V⁻¹ᶜᶜᶠ(i, j, k, grid)
    ρ = continuity_density(dynamics)
    return horizontal_advection + ℑzᵃᵃᶠ(i, j, k, grid, ρ) * w_vertical(i, j, k, grid, s.velocity_form, w̃, w)
end

#####
##### The nontraditional Coriolis terms beside frames that hold f
#####

"""
    NontraditionalSphericalCoriolis(FT; rotation_rate)

The terms of the horizontal rotation vector `2Ω cos φ` alone: `2Ω cos φ w` in the horizontal momentum and
`-2Ω cos φ u` in the vertical. For a model whose vertex frames hold `f = 2Ω sin φ`.

Keyword argument
================

- `rotation_rate`: rotation rate of the sphere [s⁻¹]. Default: Earth's.
"""
struct NontraditionalSphericalCoriolis{FT}
    rotation_rate :: FT
end

NontraditionalSphericalCoriolis(FT::DataType = Oceananigans.defaults.FloatType;
                                rotation_rate = Oceananigans.defaults.planet_rotation_rate) =
    NontraditionalSphericalCoriolis(convert(FT, rotation_rate))

Base.summary(c::NontraditionalSphericalCoriolis) = "NontraditionalSphericalCoriolis(rotation_rate=$(c.rotation_rate))"

# The same terms with `S` of the velocity, which the vertical momentum takes so that the pair does no work
struct StarNontraditionalCoriolis{FT, U, V}
    rotation_rate :: FT
    normal_u :: U
    normal_v :: V
end

Adapt.adapt_structure(to, c::StarNontraditionalCoriolis) =
    StarNontraditionalCoriolis(c.rotation_rate, Adapt.adapt(to, c.normal_u), Adapt.adapt(to, c.normal_v))

Utils.getregion(c::StarNontraditionalCoriolis, r) =
    StarNontraditionalCoriolis(c.rotation_rate, getregion(c.normal_u, r), getregion(c.normal_v, r))

Utils._getregion(c::StarNontraditionalCoriolis, r) = getregion(c, r)

const NontraditionalTerms = Union{NontraditionalSphericalCoriolis, StarNontraditionalCoriolis}

@inline Coriolis.x_f_cross_U(i, j, k, grid, c::NontraditionalTerms, U) = Coriolis.x_f̃_cross_U(i, j, k, grid, c, U)
@inline Coriolis.y_f_cross_U(i, j, k, grid, c::NontraditionalTerms, U) = Coriolis.y_f̃_cross_U(i, j, k, grid, c, U)

# The transpose of the w -> (u, v) map in the kinetic energy product `Δx Δy Δz u (S u)`
@inline x_star_transposeᶠᶜᶜ(i, j, k, grid, tilt, u) =
    @inbounds tilt * u[i, j, k] * Δzᶠᶜᶜ(i, j, k, grid) * Δxᶠᶜᶜ(i, j, k, grid) * Δyᶠᶜᶜ(i, j, k, grid) /
              Coriolis.cell_areasᶠᶜ(i, j, k, grid)

@inline y_star_transposeᶜᶠᶜ(i, j, k, grid, tilt, v) =
    @inbounds tilt * v[i, j, k] * Δzᶜᶠᶜ(i, j, k, grid) * Δxᶜᶠᶜ(i, j, k, grid) * Δyᶜᶠᶜ(i, j, k, grid) /
              Coriolis.cell_areasᶜᶠ(i, j, k, grid)

@inline star_transposeᶜᶜᶜ(i, j, k, grid, (west, east, south, north), u, v) =
    x_star_transposeᶠᶜᶜ(i, j, k, grid, west, u)  + x_star_transposeᶠᶜᶜ(i+1, j, k, grid, east, u) +
    y_star_transposeᶜᶠᶜ(i, j, k, grid, south, v) + y_star_transposeᶜᶠᶜ(i, j+1, k, grid, north, v)

@inline function AtmosphereModels.z_coriolis_termᶜᶜᶠ(i, j, k, grid::ConformalCubedSpherePanelGridOfSomeKind,
                                                     c::StarNontraditionalCoriolis, momentum, velocities, dynamics)
    tilts = Coriolis.cell_face_tilts(i, j, grid, c)
    transpose = star_transposeᶜᶜᶜ(i, j, k-1, grid, tilts, c.normal_u, c.normal_v) +
                star_transposeᶜᶜᶜ(i, j, k,   grid, tilts, c.normal_u, c.normal_v)
    return - ℑzᵃᵃᶠ(i, j, k, grid, continuity_density(dynamics)) * transpose / 2 * Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
end
