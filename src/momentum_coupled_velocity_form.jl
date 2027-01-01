#####
##### The velocity-form tendency of `VelocityVectorInvariant`, with the momentum kept as the stepped variable
#####
##### The advective tendency of the velocity is converted with the continuity equation,
#####
#####     ∂t (ρu) = ρ ∂t u − u ∇·(ρ𝐮),
#####
##### so that the pressure gradient, the Coriolis force and the acoustic substepper are those of the momentum form.
##### For `u` and `v` the vertical advection `ρw ∂z u` and the vertical part `u ∂z(ρw)` of the conversion sum to a
##### flux divergence where `Δz` does not vary horizontally, and the tendency is written as
#####
#####     ρ̄ (vorticity, kinetic-energy gradient, metric terms) + ∂z(ρw u) + u ∇ₕ·(ρ𝐮ₕ).
#####
##### With WENO the last two terms are those of Oceananigans' self-upwinded `VectorInvariant`, with mass fluxes in
##### place of volume fluxes: the velocity difference along the component, weighted by the mass flux area, is upwinded, the rest of
##### the mass divergence and the vertical mass flux are interpolated with the symmetric `cross_scheme`, and on the
##### conformal cubed sphere the whole mass divergence is upwinded where Oceananigans upwinds the whole divergence.
##### With `ρ = 1` the tendencies of `u` and `v` are those of `VectorInvariant`. The conversion `∂t ρ̄` of the
##### continuity equation is a two-point mean and the rest of the divergence and the vertical flux are not, so a
##### uniform velocity is preserved only to truncation error where the density varies. The second-order scheme takes two-point means
##### of the mass flux and divergence.
#####
##### With adaptive implicit vertical advection the vertical flux is split at each face, F = Fᵉ + Fⁱ with Fᵉ = s F.
##### The tendency holds ∂z(Fᵉ u) and the column solve holds ∂z(Fⁱ u), upwinded to first order, both with the same
##### transport F. For `w`, whose vertical advection is in advective form, the tendency holds s times that advection
##### and the conversion less `w ∂z Fⁱ`, and the column solve holds the flux divergence `∂z(Fⁱ w)`.

using Oceananigans.BoundaryConditions: _unwrap_for_gpu
using Oceananigans.Grids: peripheral_node, Face
using Oceananigans.Operators: divᶜᶜᶜ, div_xyᶜᶜᶜ, δzᵃᵃᶜ, Az_qᶜᶜᶠ, Azᶠᶜᶠ, Azᶜᶠᶠ, Az⁻¹ᶠᶜᶠ, Az⁻¹ᶜᶠᶠ, V⁻¹ᶠᶜᶜ, V⁻¹ᶜᶠᶜ,
                              Δz⁻¹ᶠᶜᶠ, Δz⁻¹ᶜᶠᶠ, Vᶠᶜᶜ, Vᶜᶠᶜ, V⁻¹ᶜᶜᶜ
using Oceananigans.Advection: biased_interpolate_xᶠᶜᶜ, biased_interpolate_yᶜᶠᶜ, symmetric_interpolate_xᶠᶜᶜ,
                              symmetric_interpolate_yᶜᶠᶜ, symmetric_interpolate_xᶠᶜᶠ, symmetric_interpolate_yᶜᶠᶠ,
                              δᴿᵁ, δᴿⱽ, δˢᵁ, δˢⱽ, δx_U, δy_V, divergence_smoothness, FunctionStencil,
                              conditional_flux, VectorInvariantSelfVerticalUpwinding, OnlySelfUpwinding,
                              densityᶜᶜᶜ, densityᶜᶜᶠ,
                              VectorInvariantUpwindVorticity, biased_interpolate_yᶠᶜᶜ, biased_interpolate_xᶜᶠᶜ
using Oceananigans.Operators: δxᶜᵃᵃ, δyᵃᶜᵃ, Axᶠᶜᶜ, Ayᶜᶠᶜ, ζ₃ᶠᶠᶜ, Δx_qᶜᶠᶜ, Δy_qᶠᶜᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ
using Oceananigans.OrthogonalSphericalShellGrids: ConformalCubedSpherePanelGridOfSomeKind
using Oceananigans.Advection: Az_Δr_∂t_σ

@inline total_divergence(i, j, k, grid, u, v) = divergence_smoothness(i, j, k, grid, u, v) + Az_Δr_∂t_σ(i, j, k, grid)
@inline cube_corner_cells(upwinding) = nothing
@inline cube_corner_cells(::OnlySelfUpwinding) = 4
@inline near_cube_vertexᶠᶜ(i, j, grid, cells) = (min(i - 1, grid.Nx + 1 - i) <= cells) & (min(j - 1, grid.Ny - j) <= cells)
@inline near_cube_vertexᶜᶠ(i, j, grid, cells) = (min(i - 1, grid.Nx - i) <= cells) & (min(j - 1, grid.Ny + 1 - j) <= cells)

using Breeze.AtmosphereModels: advecting_vertical_velocity
using Breeze.Utils: safe_divide

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

**Experimental.** Velocity-form vector-invariant momentum advection coupled to the momentum prognostics. The
advective tendencies are those of `velocity_form`, a [`VelocityVectorInvariant`](@ref), plus the conversion
`-u ∇·(ρ𝐮)`. Unlike `VelocityVectorInvariant` it does not change the variable the time stepper advances.
With WENO the mass divergence and the vertical mass flux that act on `u` and `v` are upwinded and interpolated as
in Oceananigans' self-upwinded `VectorInvariant`.

With `time_discretization = AdaptiveVerticallyImplicitDiscretization(cfl = ...)` the vertical advection is
adaptive implicit. On terrain-following grids the split and the column solve take the contravariant velocity `w̃`
across the coordinate surfaces. The column solve advances `ρu`, `ρv` and `ρw` separately, so the change of
`w̃ = w - (slope ⋅ u)` that it makes is the implicit advection of `w̃` only approximately, where the slopes vary with
height.
"""
struct MomentumCoupledVelocityVectorInvariant{N, FT, S, TD, P, D, MF} <: AbstractAdvectionScheme{N, FT, TD}
    velocity_form :: S
    time_discretization :: TD
    vorticity_flux :: P  # `nothing`, `MassFluxVorticity()` or `PairedVorticity()`
    divergence_split :: D   # `MomentumDifference()` or `VelocityDifference()`
    mass_fluxes :: MF   # `StarMassFluxes` on a grid with a volume flux operator, otherwise `nothing`

    MomentumCoupledVelocityVectorInvariant{N, FT}(velocity_form::S, time_discretization::TD, vorticity_flux::P,
                                                  divergence_split::D, mass_fluxes::MF = nothing) where {N, FT, S, TD, P, D, MF} =
        new{N, FT, S, TD, P, D, MF}(velocity_form, time_discretization, vorticity_flux, divergence_split, mass_fluxes)
end

"""
    PairedVorticity()

The reconstructed potential vorticity `q = ζ / ρ` enters the `u` and `v` equations with equal and opposite weights,
each multiplying both mass fluxes, so that the vorticity flux does no work.
"""
struct PairedVorticity end

# How the mass divergence is taken in the cells next to the cube vertices (those of `cube_corner_cells`)

"Upwind the whole mass divergence, as `VectorInvariant` does on this branch of Oceananigans. Not paired with `W̃`."
struct UpwindedCornerDivergence end

"The whole mass divergence interpolated with `cross_scheme` only, without upwinding: paired with `W̃`."
struct SymmetricCornerDivergence end

"The self-upwinded split of the other cells: the cross part is paired with `W̃`."
struct SelfUpwindedCornerDivergence end

"""
    MomentumDifference(corner = SelfUpwindedCornerDivergence())

Upwind the difference of the momentum along itself in the mass divergence that multiplies `u` and `v`. `corner` is
the treatment next to the cube vertices.
"""
struct MomentumDifference{C}
    corner :: C
end

"How the symmetric parts are taken to a velocity point: as the two cells' flux sums and vertical fluxes `Az ρw`."
struct FluxSumAverage end

"""
    VolumeMeanAverage()

The symmetric parts of the mass divergence and `W̃` average what is per unit volume: the velocity point takes its own
volume times the mean of the two cells' flux sums over their volumes, and `W̃` the mean of `ρw`. The two-cell average
is then that of the density tendencies which `u = ρu / mean(ρ)` divides by, so a uniform velocity is preserved on
grids whose cell volumes vary horizontally. It assumes `Az` independent of height and no terrain.
"""
struct VolumeMeanAverage end

"""
    VelocityDifference(corner = SelfUpwindedCornerDivergence(), average = FluxSumAverage())

Upwind `mean(A ρ) δu`, from which a uniform velocity drops out, in place of the difference of the momentum (the
default of the WENO scheme). `corner` is the treatment next to the cube vertices, and `average` how the symmetric
parts and `W̃` are taken to the velocity points (`FluxSumAverage()` or `VolumeMeanAverage()`).
"""
struct VelocityDifference{C, A}
    corner :: C
    average :: A
end

MomentumDifference() = MomentumDifference(SelfUpwindedCornerDivergence())
VelocityDifference(corner = SelfUpwindedCornerDivergence()) = VelocityDifference(corner, FluxSumAverage())

# The scheme of `W̃`, marked when it averages `ρw` rather than `Az ρw`
struct VolumeMeanScheme{S}
    scheme :: S
end

@inline transport_weighting(split, scheme) = scheme
@inline transport_weighting(::VelocityDifference{<:Any, VolumeMeanAverage}, scheme) = VolumeMeanScheme(scheme)
@inline transport_weighting(::VelocityDifference{<:Any, VolumeMeanAverage}, ::Nothing) = nothing

@inline per_volume(i, j, k, grid, f, args...) = f(i, j, k, grid, args...) * V⁻¹ᶜᶜᶜ(i, j, k, grid)

# The symmetric interpolation of the cell flux sums `f` to the velocity points
@inline flux_sum_xᶠᶜᶜ(i, j, k, grid, split, scheme, f, args...) =
    symmetric_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme, f, args...)
@inline flux_sum_yᶜᶠᶜ(i, j, k, grid, split, scheme, f, args...) =
    symmetric_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme, f, args...)

@inline flux_sum_xᶠᶜᶜ(i, j, k, grid, ::VelocityDifference{<:Any, VolumeMeanAverage}, scheme, f, args...) =
    Vᶠᶜᶜ(i, j, k, grid) * symmetric_interpolate_xᶠᶜᶜ(i, j, k, grid, scheme, per_volume, f, args...)
@inline flux_sum_yᶜᶠᶜ(i, j, k, grid, ::VelocityDifference{<:Any, VolumeMeanAverage}, scheme, f, args...) =
    Vᶜᶠᶜ(i, j, k, grid) * symmetric_interpolate_yᶜᶠᶜ(i, j, k, grid, scheme, per_volume, f, args...)

"""
    MassFluxVorticity()

The upwinded vorticity multiplies the interpolated momentum, whose sign sets the upwind direction, in place of the
velocity times the density at the velocity point.
"""
struct MassFluxVorticity end

const MCVVI = MomentumCoupledVelocityVectorInvariant
const ImplicitMCVVI = MomentumCoupledVelocityVectorInvariant{<:Any, <:Any, <:Any, <:AdaptiveVerticallyImplicitDiscretization}

function momentum_coupled(s::VelocityVectorInvariant{N, FT}; time_discretization = ExplicitTimeDiscretization(),
                          vorticity_flux = nothing, divergence_split = MomentumDifference()) where {N, FT}
    M = vorticity_flux isa PairedVorticity ? N + 1 : N # the pairing reads the reconstructed vorticity one point further
    return MomentumCoupledVelocityVectorInvariant{M, FT}(s, time_discretization, vorticity_flux, divergence_split)
end

"""
    MomentumCoupledVelocityVectorInvariant(FT; vorticity_scheme = EnstrophyConserving(FT),
                                           time_discretization = ExplicitTimeDiscretization())

Second-order momentum-coupled velocity-form advection. See [`VelocityVectorInvariant`](@ref) for the arguments.
"""
MomentumCoupledVelocityVectorInvariant(FT::DataType = Oceananigans.defaults.FloatType;
                                       time_discretization = ExplicitTimeDiscretization(), kw...) =
    momentum_coupled(VelocityVectorInvariant(FT; kw...); time_discretization)

"""
    MomentumCoupledVelocityWENOVectorInvariant(FT; order = nothing, cross_scheme = nothing,
                                               time_discretization = ExplicitTimeDiscretization(),
                                               vorticity_flux = nothing,
                                               divergence_split = VelocityDifference())

WENO momentum-coupled velocity-form advection. The schemes are those of Oceananigans' `WENOVectorInvariant`, with
its default orders for `order = nothing` (vorticity 9, the rest 5), which needs horizontal halos of 6. Its vertical
scheme also advects `w`. Use `reconstruction_geometry = VertexFrames()` for the cubed-sphere reconstruction.
`cross_scheme` replaces that of `WENOVectorInvariant`, for the cross part of the divergence and `W̃` alike;
`Centered(order = 2)` preserves a uniform velocity to round-off. `divergence_split` (a `MomentumDifference` or a
`VelocityDifference`, each with a vertex treatment) and `vorticity_flux` (`MassFluxVorticity()` or
`PairedVorticity()`) are alternatives under study.
"""
function MomentumCoupledVelocityWENOVectorInvariant(FT::DataType = Oceananigans.defaults.FloatType; order = nothing,
                                                    cross_scheme = nothing,
                                                    divergence_split = VelocityDifference(),
                                                    reconstruction_geometry = nothing, upwinding = nothing, kw...)
    horizontal = !isnothing(reconstruction_geometry) ? WENOVectorInvariant(FT; order, upwinding, reconstruction_geometry) :
                 isnothing(cross_scheme) ? WENOVectorInvariant(FT; order) :
                 WENOVectorInvariant(FT; order, upwinding = OnlySelfUpwinding(; cross_scheme))
    scheme = horizontal.vertical_advection_scheme
    N = max(required_halo_size_x(horizontal), required_halo_size_x(scheme))
    return momentum_coupled(VelocityVectorInvariant{N, FT}(horizontal, scheme); divergence_split, kw...)
end

TimeSteppers.time_discretization(s::MCVVI) = s.time_discretization
@inline Grids.required_halo_size_x(::MCVVI{N}) where N = N
@inline Grids.required_halo_size_y(::MCVVI{N}) where N = N
@inline Grids.required_halo_size_z(s::MCVVI) = Grids.required_halo_size_z(s.velocity_form)

Adapt.adapt_structure(to, s::MCVVI{N, FT}) where {N, FT} =
    MomentumCoupledVelocityVectorInvariant{N, FT}(Adapt.adapt(to, s.velocity_form), Adapt.adapt(to, s.time_discretization),
                                                  s.vorticity_flux, s.divergence_split,
                                                  Adapt.adapt(to, s.mass_fluxes))

Architectures.on_architecture(to, s::MCVVI{N, FT}) where {N, FT} =
    MomentumCoupledVelocityVectorInvariant{N, FT}(on_architecture(to, s.velocity_form), s.time_discretization,
                                                  s.vorticity_flux, s.divergence_split,
                                                  on_architecture(to, s.mass_fluxes))

Oceananigans.Advection.materialize_advection(s::MCVVI{N, FT}, grid) where {N, FT} =
    MomentumCoupledVelocityVectorInvariant{N, FT}(materialize_advection(s.velocity_form, grid), s.time_discretization,
                                                  s.vorticity_flux, s.divergence_split,
                                                  materialize_frame_mass_fluxes(s.velocity_form.horizontal, grid))

Oceananigans.Advection.adapt_advection_order(s::MCVVI, grid::AbstractGrid) = s

Base.summary(s::MCVVI) = string("MomentumCoupled", summary(s.velocity_form))
Base.show(io::IO, s::MCVVI) = print(io, summary(s))

#####
##### The split of the vertical mass flux, F = ρw = Fᵉ + Fⁱ with Fᵉ = s F at each face
#####

@inline explicit_fraction(::ExplicitTimeDiscretization, grid, w, Δz⁻¹) = one(grid)

@inline function explicit_fraction(td::AdaptiveVerticallyImplicitDiscretization, grid, w, Δz⁻¹)
    Δt = _unwrap_for_gpu(td.Δt)
    α = abs(w) * Δt * Δz⁻¹
    return ifelse(α > td.cfl, td.cfl / α, one(α))
end

#####
##### The transport at the vertical faces of the u and v points
#####
##### With the self-upwinded `VectorInvariant`, `W̃` is the symmetric `cross_scheme` interpolation of `Az ρw`, the
##### scheme of the rest of the mass divergence. The second-order scheme takes the two-point mean. The explicit
##### flux, the explicit fraction and the column solve all take their transport from here.

@inline transport_scheme(s::MCVVI) = transport_weighting(s.divergence_split, transport_scheme(s.velocity_form.horizontal))
@inline transport_scheme(horizontal) = nothing
@inline transport_scheme(horizontal::VectorInvariantSelfVerticalUpwinding) = horizontal.upwinding.cross_scheme

# `q` per unit area at (f, c, f) and (c, f, f); `q` is a field or a function
@inline W̃ᶠᶜᶠ(i, j, k, grid, ::Nothing, q, args...) = ℑxᶠᵃᵃ(i, j, k, grid, q, args...)
@inline W̃ᶜᶠᶠ(i, j, k, grid, ::Nothing, q, args...) = ℑyᵃᶠᵃ(i, j, k, grid, q, args...)
@inline W̃ᶠᶜᶠ(i, j, k, grid, cross, q, args...) =
    symmetric_interpolate_xᶠᶜᶠ(i, j, k, grid, cross, Az_qᶜᶜᶠ, q, args...) * Az⁻¹ᶠᶜᶠ(i, j, k, grid)
@inline W̃ᶜᶠᶠ(i, j, k, grid, cross, q, args...) =
    symmetric_interpolate_yᶜᶠᶠ(i, j, k, grid, cross, Az_qᶜᶜᶠ, q, args...) * Az⁻¹ᶜᶠᶠ(i, j, k, grid)

@inline W̃ᶠᶜᶠ(i, j, k, grid, cross::VolumeMeanScheme, q, args...) =
    symmetric_interpolate_xᶠᶜᶠ(i, j, k, grid, cross.scheme, q, args...)
@inline W̃ᶜᶠᶠ(i, j, k, grid, cross::VolumeMeanScheme, q, args...) =
    symmetric_interpolate_yᶜᶠᶠ(i, j, k, grid, cross.scheme, q, args...)

@inline sᶠᶜᶠ(i, j, k, grid, td, cross, w) = explicit_fraction(td, grid, W̃ᶠᶜᶠ(i, j, k, grid, cross, w), Δz⁻¹ᶠᶜᶠ(i, j, k, grid))
@inline sᶜᶠᶠ(i, j, k, grid, td, cross, w) = explicit_fraction(td, grid, W̃ᶜᶠᶠ(i, j, k, grid, cross, w), Δz⁻¹ᶜᶠᶠ(i, j, k, grid))
@inline sᶜᶜᶠ(i, j, k, grid, td, w) = explicit_fraction(td, grid, @inbounds(w[i, j, k]), Δz⁻¹ᶜᶜᶠ(i, j, k, grid))

# Explicit vertical momentum flux Fᵉ uᴿ through face kᶠ, per unit area
@inline function explicit_flux_uᶠᶜᶠ(i, j, kᶠ, grid, scheme, td, cross, ρw, u, w)
    F = W̃ᶠᶜᶠ(i, j, kᶠ, grid, cross, ρw)
    return sᶠᶜᶠ(i, j, kᶠ, grid, td, cross, w) * F * face_uᶠᶜᶠ(i, j, kᶠ, grid, scheme, F, u)
end

@inline function explicit_flux_vᶜᶠᶠ(i, j, kᶠ, grid, scheme, td, cross, ρw, v, w)
    F = W̃ᶜᶠᶠ(i, j, kᶠ, grid, cross, ρw)
    return sᶜᶠᶠ(i, j, kᶠ, grid, td, cross, w) * F * face_vᶜᶠᶠ(i, j, kᶠ, grid, scheme, F, v)
end

# Area-integrated flux, zero on faces that touch an immersed boundary
@inline Az_flux_uᶠᶜᶠ(i, j, k, grid, args...) =
    conditional_flux(i, j, k, grid, Face(), Center(), Face(), zero(grid),
                     Azᶠᶜᶠ(i, j, k, grid) * explicit_flux_uᶠᶜᶠ(i, j, k, grid, args...))

@inline Az_flux_vᶜᶠᶠ(i, j, k, grid, args...) =
    conditional_flux(i, j, k, grid, Center(), Face(), Face(), zero(grid),
                     Azᶜᶠᶠ(i, j, k, grid) * explicit_flux_vᶜᶠᶠ(i, j, k, grid, args...))

#####
##### The mass divergence that multiplies u and v, self-upwinded as in Oceananigans
#####
##### The differences of `VectorInvariant` are taken of the mass fluxes: its functions of `(u, v)` are given the
##### momentum `(ρu, ρv)`, which is prognostic at the velocity points. The multiplier of the divergence is the
##### velocity, and the sign of the momentum, which is that of the velocity, sets the upwind direction.

@inline function self_upwinded_mass_divergenceᶠᶜᶜ(i, j, k, grid, vi, ρu, ρv)
    δˢ = symmetric_interpolate_xᶠᶜᶜ(i, j, k, grid, vi.upwinding.cross_scheme, δˢᵁ, ρu, ρv)
    δᴿ = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, vi.divergence_scheme, bias(@inbounds(ρu[i, j, k])), δᴿᵁ,
                                  vi.upwinding.δU_stencil, ρu, ρv)
    return δˢ + δᴿ
end

@inline function self_upwinded_mass_divergenceᶜᶠᶜ(i, j, k, grid, vi, ρu, ρv)
    δˢ = symmetric_interpolate_yᶜᶠᶜ(i, j, k, grid, vi.upwinding.cross_scheme, δˢⱽ, ρu, ρv)
    δᴿ = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, vi.divergence_scheme, bias(@inbounds(ρv[i, j, k])), δᴿⱽ,
                                  vi.upwinding.δV_stencil, ρu, ρv)
    return δˢ + δᴿ
end

@inline whole_upwinded_mass_divergenceᶠᶜᶜ(i, j, k, grid, vi, ρu, ρv) =
    biased_interpolate_xᶠᶜᶜ(i, j, k, grid, vi.divergence_scheme, bias(@inbounds(ρu[i, j, k])), total_divergence,
                             vi.upwinding.δU_stencil, ρu, ρv)

@inline whole_upwinded_mass_divergenceᶜᶠᶜ(i, j, k, grid, vi, ρu, ρv) =
    biased_interpolate_yᶜᶠᶜ(i, j, k, grid, vi.divergence_scheme, bias(@inbounds(ρv[i, j, k])), total_divergence,
                             vi.upwinding.δV_stencil, ρu, ρv)

# The other split, `VelocityDifference`: `δx(Ax ρ̄ u) = mean(Ax ρ̄) δx u + mean(u) δx(Ax ρ̄)`, the first part upwinded
@inline Ax_ρᶠᶜᶜ(i, j, k, grid, ρ) = Axᶠᶜᶜ(i, j, k, grid) * ℑxᶠᵃᵃ(i, j, k, grid, ρ)
@inline Ay_ρᶜᶠᶜ(i, j, k, grid, ρ) = Ayᶜᶠᶜ(i, j, k, grid) * ℑyᵃᶠᵃ(i, j, k, grid, ρ)

@inline velocity_self_δᵁ(i, j, k, grid, ρu, ρv, u, ρ) = ℑxᶜᵃᵃ(i, j, k, grid, Ax_ρᶠᶜᶜ, ρ) * δxᶜᵃᵃ(i, j, k, grid, u)
@inline velocity_self_δⱽ(i, j, k, grid, ρu, ρv, v, ρ) = ℑyᵃᶜᵃ(i, j, k, grid, Ay_ρᶜᶠᶜ, ρ) * δyᵃᶜᵃ(i, j, k, grid, v)

@inline velocity_cross_δᵁ(i, j, k, grid, ρu, ρv, u, ρ) =
    δy_V(i, j, k, grid, ρu, ρv) + ℑxᶜᵃᵃ(i, j, k, grid, u) * δxᶜᵃᵃ(i, j, k, grid, Ax_ρᶠᶜᶜ, ρ)
@inline velocity_cross_δⱽ(i, j, k, grid, ρu, ρv, v, ρ) =
    δx_U(i, j, k, grid, ρu, ρv) + ℑyᵃᶜᵃ(i, j, k, grid, v) * δyᵃᶜᵃ(i, j, k, grid, Ay_ρᶜᶠᶜ, ρ)

@inline mass_smoothness(i, j, k, grid, ρu, ρv, args...) = divergence_smoothness(i, j, k, grid, ρu, ρv)

@inline self_divergenceᶠᶜᶜ(i, j, k, grid, ::MomentumDifference, vi, u, v, ρ, ρu, ρv) =
    self_upwinded_mass_divergenceᶠᶜᶜ(i, j, k, grid, vi, ρu, ρv)
@inline self_divergenceᶜᶠᶜ(i, j, k, grid, ::MomentumDifference, vi, u, v, ρ, ρu, ρv) =
    self_upwinded_mass_divergenceᶜᶠᶜ(i, j, k, grid, vi, ρu, ρv)

@inline function self_divergenceᶠᶜᶜ(i, j, k, grid, split::VelocityDifference, vi, u, v, ρ, ρu, ρv)
    δˢ = flux_sum_xᶠᶜᶜ(i, j, k, grid, split, vi.upwinding.cross_scheme, velocity_cross_δᵁ, ρu, ρv, u, ρ)
    δᴿ = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, vi.divergence_scheme, bias(@inbounds(u[i, j, k])), velocity_self_δᵁ,
                                  FunctionStencil(mass_smoothness), ρu, ρv, u, ρ)
    return δˢ + δᴿ
end

@inline function self_divergenceᶜᶠᶜ(i, j, k, grid, split::VelocityDifference, vi, u, v, ρ, ρu, ρv)
    δˢ = flux_sum_yᶜᶠᶜ(i, j, k, grid, split, vi.upwinding.cross_scheme, velocity_cross_δⱽ, ρu, ρv, v, ρ)
    δᴿ = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, vi.divergence_scheme, bias(@inbounds(v[i, j, k])), velocity_self_δⱽ,
                                  FunctionStencil(mass_smoothness), ρu, ρv, v, ρ)
    return δˢ + δᴿ
end

@inline upwinded_mass_divergenceᶠᶜᶜ(i, j, k, grid, split, vi, u, v, ρ, ρu, ρv) =
    self_divergenceᶠᶜᶜ(i, j, k, grid, split, vi, u, v, ρ, ρu, ρv)
@inline upwinded_mass_divergenceᶜᶠᶜ(i, j, k, grid, split, vi, u, v, ρ, ρu, ρv) =
    self_divergenceᶜᶠᶜ(i, j, k, grid, split, vi, u, v, ρ, ρu, ρv)

# The cube-corner treatment of Oceananigans' conformal cubed sphere
const CubePanel = ConformalCubedSpherePanelGridOfSomeKind

@inline upwinded_mass_divergenceᶠᶜᶜ(i, j, k, grid::CubePanel, split, vi, u, v, ρ, ρu, ρv) =
    cube_mass_divergenceᶠᶜᶜ(i, j, k, grid, cube_corner_cells(vi.upwinding), split, vi, u, v, ρ, ρu, ρv)

@inline upwinded_mass_divergenceᶜᶠᶜ(i, j, k, grid::CubePanel, split, vi, u, v, ρ, ρu, ρv) =
    cube_mass_divergenceᶜᶠᶜ(i, j, k, grid, cube_corner_cells(vi.upwinding), split, vi, u, v, ρ, ρu, ρv)

# `cube_corner_cells = nothing` gives every cell of a panel the treatment of the vertex cells
@inline cube_mass_divergenceᶠᶜᶜ(i, j, k, grid, ::Nothing, split, vi, u, v, ρ, ρu, ρv) =
    corner_divergenceᶠᶜᶜ(i, j, k, grid, split.corner, split, vi, u, v, ρ, ρu, ρv)
@inline cube_mass_divergenceᶜᶠᶜ(i, j, k, grid, ::Nothing, split, vi, u, v, ρ, ρu, ρv) =
    corner_divergenceᶜᶠᶜ(i, j, k, grid, split.corner, split, vi, u, v, ρ, ρu, ρv)

@inline cube_mass_divergenceᶠᶜᶜ(i, j, k, grid, cells, split, vi, u, v, ρ, ρu, ρv) =
    ifelse(near_cube_vertexᶠᶜ(i, j, grid, cells),
           corner_divergenceᶠᶜᶜ(i, j, k, grid, split.corner, split, vi, u, v, ρ, ρu, ρv),
           self_divergenceᶠᶜᶜ(i, j, k, grid, split, vi, u, v, ρ, ρu, ρv))

@inline cube_mass_divergenceᶜᶠᶜ(i, j, k, grid, cells, split, vi, u, v, ρ, ρu, ρv) =
    ifelse(near_cube_vertexᶜᶠ(i, j, grid, cells),
           corner_divergenceᶜᶠᶜ(i, j, k, grid, split.corner, split, vi, u, v, ρ, ρu, ρv),
           self_divergenceᶜᶠᶜ(i, j, k, grid, split, vi, u, v, ρ, ρu, ρv))

@inline corner_divergenceᶠᶜᶜ(i, j, k, grid, ::UpwindedCornerDivergence, split, vi, u, v, ρ, ρu, ρv) =
    whole_upwinded_mass_divergenceᶠᶜᶜ(i, j, k, grid, vi, ρu, ρv)
@inline corner_divergenceᶜᶠᶜ(i, j, k, grid, ::UpwindedCornerDivergence, split, vi, u, v, ρ, ρu, ρv) =
    whole_upwinded_mass_divergenceᶜᶠᶜ(i, j, k, grid, vi, ρu, ρv)

@inline corner_divergenceᶠᶜᶜ(i, j, k, grid, ::SymmetricCornerDivergence, split, vi, u, v, ρ, ρu, ρv) =
    flux_sum_xᶠᶜᶜ(i, j, k, grid, split, vi.upwinding.cross_scheme, total_divergence, ρu, ρv)
@inline corner_divergenceᶜᶠᶜ(i, j, k, grid, ::SymmetricCornerDivergence, split, vi, u, v, ρ, ρu, ρv) =
    flux_sum_yᶜᶠᶜ(i, j, k, grid, split, vi.upwinding.cross_scheme, total_divergence, ρu, ρv)

@inline corner_divergenceᶠᶜᶜ(i, j, k, grid, ::SelfUpwindedCornerDivergence, split, vi, u, v, ρ, ρu, ρv) =
    self_divergenceᶠᶜᶜ(i, j, k, grid, split, vi, u, v, ρ, ρu, ρv)
@inline corner_divergenceᶜᶠᶜ(i, j, k, grid, ::SelfUpwindedCornerDivergence, split, vi, u, v, ρ, ρu, ρv) =
    self_divergenceᶜᶠᶜ(i, j, k, grid, split, vi, u, v, ρ, ρu, ρv)

#####
##### The mass divergence and vertical flux terms of u and v: u ∇ₕ·(ρ𝐮ₕ) + ∂z(Fᵉ u)
#####

@inline x_divergence_and_vertical(i, j, k, grid, horizontal, scheme, td, split, u, v, w, ρ, ρu, ρv, ρw) =
    ∂z_explicit_flux_u(i, j, k, grid, scheme, td, ρw, u, w) +
    @inbounds(u[i, j, k]) * ℑxᶠᵃᵃ(i, j, k, grid, div_xyᶜᶜᶜ, ρu, ρv)

@inline y_divergence_and_vertical(i, j, k, grid, horizontal, scheme, td, split, u, v, w, ρ, ρu, ρv, ρw) =
    ∂z_explicit_flux_v(i, j, k, grid, scheme, td, ρw, v, w) +
    @inbounds(v[i, j, k]) * ℑyᵃᶠᵃ(i, j, k, grid, div_xyᶜᶜᶜ, ρu, ρv)

@inline function x_divergence_and_vertical(i, j, k, grid, vi::VectorInvariantSelfVerticalUpwinding, scheme, td,
                                           split, u, v, w, ρ, ρu, ρv, ρw)
    Φ = @inbounds(u[i, j, k]) * upwinded_mass_divergenceᶠᶜᶜ(i, j, k, grid, split, vi, u, v, ρ, ρu, ρv)
    𝒜 = x_vertical_flux_difference(i, j, k, grid, vi.vertical_advection_scheme, td,
                                   transport_weighting(split, vi.upwinding.cross_scheme), ρw, u, w)
    return V⁻¹ᶠᶜᶜ(i, j, k, grid) * (Φ + 𝒜)
end

@inline function y_divergence_and_vertical(i, j, k, grid, vi::VectorInvariantSelfVerticalUpwinding, scheme, td,
                                           split, u, v, w, ρ, ρu, ρv, ρw)
    Φ = @inbounds(v[i, j, k]) * upwinded_mass_divergenceᶜᶠᶜ(i, j, k, grid, split, vi, u, v, ρ, ρu, ρv)
    𝒜 = y_vertical_flux_difference(i, j, k, grid, vi.vertical_advection_scheme, td,
                                   transport_weighting(split, vi.upwinding.cross_scheme), ρw, v, w)
    return V⁻¹ᶜᶠᶜ(i, j, k, grid) * (Φ + 𝒜)
end

@inline x_vertical_flux_difference(i, j, k, grid, args...) = δzᵃᵃᶜ(i, j, k, grid, Az_flux_uᶠᶜᶠ, args...)
@inline y_vertical_flux_difference(i, j, k, grid, args...) = δzᵃᵃᶜ(i, j, k, grid, Az_flux_vᶜᶠᶠ, args...)
@inline x_vertical_flux_difference(i, j, k, grid::ZFlatGrid, args...) = zero(grid)
@inline y_vertical_flux_difference(i, j, k, grid::ZFlatGrid, args...) = zero(grid)

@inline function ∂z_explicit_flux_u(i, j, k, grid, scheme, td, ρw, u, w)
    δF = explicit_flux_uᶠᶜᶠ(i, j, k+1, grid, scheme, td, nothing, ρw, u, w) -
         explicit_flux_uᶠᶜᶠ(i, j, k,   grid, scheme, td, nothing, ρw, u, w)
    return δF * Δz⁻¹ᶠᶜᶜ(i, j, k, grid)
end

@inline function ∂z_explicit_flux_v(i, j, k, grid, scheme, td, ρw, v, w)
    δF = explicit_flux_vᶜᶠᶠ(i, j, k+1, grid, scheme, td, nothing, ρw, v, w) -
         explicit_flux_vᶜᶠᶠ(i, j, k,   grid, scheme, td, nothing, ρw, v, w)
    return δF * Δz⁻¹ᶜᶠᶜ(i, j, k, grid)
end

@inline ∂z_explicit_flux_u(i, j, k, grid::ZFlatGrid, scheme, td, ρw, u, w) = zero(grid)
@inline ∂z_explicit_flux_v(i, j, k, grid::ZFlatGrid, scheme, td, ρw, v, w) = zero(grid)

#####
##### Vertical advection of w, and the implicit part of the vertical mass flux of the w equation
#####

@inline implicit_flux_ρwᶜᶜᶠ(i, j, k, grid, td, ρw, w) = (1 - sᶜᶜᶠ(i, j, k, grid, td, w)) * @inbounds(ρw[i, j, k])

# ∂z Fⁱ at (c, c, f), from the fluxes Fⁱ averaged to the centers, as the column solve takes them
@inline ∂z_implicit_mass_flux(i, j, k, grid, td, ρw, w) =
    (ℑzᵃᵃᶜ(i, j, k,   grid, implicit_flux_ρwᶜᶜᶠ, td, ρw, w) -
     ℑzᵃᵃᶜ(i, j, k-1, grid, implicit_flux_ρwᶜᶜᶠ, td, ρw, w)) * Δz⁻¹ᶜᶜᶠ(i, j, k, grid)

# What the w tendency leaves to the column solve: nothing for an explicit scheme
@inline withheld_w_advection(i, j, k, grid, ::ExplicitTimeDiscretization, s, ρ, ρw, w̃, w) = zero(grid)

@inline withheld_w_advection(i, j, k, grid, td::AdaptiveVerticallyImplicitDiscretization, s, ρ, ρw, w̃, w) =
    (1 - sᶜᶜᶠ(i, j, k, grid, td, w̃)) * ℑzᵃᵃᶠ(i, j, k, grid, ρ) * w_vertical(i, j, k, grid, s, w̃, w) +
    @inbounds(w[i, j, k]) * ∂z_implicit_mass_flux(i, j, k, grid, td, ρw, w̃)

@inline withheld_w_advection(i, j, k, grid::ZFlatGrid, ::AdaptiveVerticallyImplicitDiscretization, s, ρ, ρw, w̃, w) =
    zero(grid)

#####
##### Tendencies
#####

#####
##### The vorticity flux takes the density at the velocity point, as the kinetic energy gradient does: the two partly
##### cancel. `MassFluxVorticity` multiplies the upwinded vorticity by the interpolated momentum instead.
#####

@inline coupled_vorticity_U(i, j, k, grid, horizontal, u, v, ρv, ρ) =
    ℑxᶠᵃᵃ(i, j, k, grid, ρ) * horizontal_advection_U(i, j, k, grid, horizontal, u, v)

@inline coupled_vorticity_V(i, j, k, grid, horizontal, u, v, ρu, ρ) =
    ℑyᵃᶠᵃ(i, j, k, grid, ρ) * horizontal_advection_V(i, j, k, grid, horizontal, u, v)

@inline function mass_flux_vorticity_U(i, j, k, grid, horizontal, u, v, ρv)
    V̂ = ℑxᶠᵃᵃ(i, j, k, grid, ℑyᵃᶜᵃ, Δx_qᶜᶠᶜ, ρv) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    ζᴿ = biased_interpolate_yᶠᶜᶜ(i, j, k, grid, horizontal.vorticity_scheme, bias(V̂), ζ₃ᶠᶠᶜ,
                                  horizontal.vorticity_stencil, u, v)
    return - V̂ * ζᴿ
end

@inline function mass_flux_vorticity_V(i, j, k, grid, horizontal, u, v, ρu)
    Û = ℑyᵃᶠᵃ(i, j, k, grid, ℑxᶜᵃᵃ, Δy_qᶠᶜᶜ, ρu) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    ζᴿ = biased_interpolate_xᶜᶠᶜ(i, j, k, grid, horizontal.vorticity_scheme, bias(Û), ζ₃ᶠᶠᶜ,
                                  horizontal.vorticity_stencil, u, v)
    return + Û * ζᴿ
end

# Paired: with q = ζ / ρ reconstructed, each value multiplies the mass flux of the other component in one equation and
# of this one in the other, as in Oceananigans' `EnergyConservingUpwinding`
@inline vertex_potential_vorticity(i, j, k, grid, u, v, ρ) =
    ζ₃ᶠᶠᶜ(i, j, k, grid, u, v) / density_at_vertexᶠᶠᶜ(i, j, k, grid, ρ)

@inline function potential_vorticityᶠᶜᶜ(i, j, k, grid, vi, u, v, ρv, ρ)
    V̂ = ℑxᶠᵃᵃ(i, j, k, grid, ℑyᵃᶜᵃ, Δx_qᶜᶠᶜ, ρv) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    return biased_interpolate_yᶠᶜᶜ(i, j, k, grid, vi.vorticity_scheme, bias(V̂), vertex_potential_vorticity,
                                    vi.vorticity_stencil, u, v, ρ)
end

@inline function potential_vorticityᶜᶠᶜ(i, j, k, grid, vi, u, v, ρu, ρ)
    Û = ℑyᵃᶠᵃ(i, j, k, grid, ℑxᶜᵃᵃ, Δy_qᶠᶜᶜ, ρu) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    return biased_interpolate_xᶜᶠᶜ(i, j, k, grid, vi.vorticity_scheme, bias(Û), vertex_potential_vorticity,
                                    vi.vorticity_stencil, u, v, ρ)
end

@inline Δx_ρv_qᶜᶠᶜ(i, j, k, grid, vi, u, v, ρu, ρv, ρ) =
    Δx_qᶜᶠᶜ(i, j, k, grid, ρv) * potential_vorticityᶜᶠᶜ(i, j, k, grid, vi, u, v, ρu, ρ)

@inline Δy_ρu_qᶠᶜᶜ(i, j, k, grid, vi, u, v, ρu, ρv, ρ) =
    Δy_qᶠᶜᶜ(i, j, k, grid, ρu) * potential_vorticityᶠᶜᶜ(i, j, k, grid, vi, u, v, ρv, ρ)

@inline function paired_vorticity_U(i, j, k, grid, vi, u, v, ρu, ρv, ρ)
    V̂  = ℑxᶠᵃᵃ(i, j, k, grid, ℑyᵃᶜᵃ, Δx_qᶜᶠᶜ, ρv) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    qᵘ = potential_vorticityᶠᶜᶜ(i, j, k, grid, vi, u, v, ρv, ρ)
    Vq = ℑxᶠᵃᵃ(i, j, k, grid, ℑyᵃᶜᵃ, Δx_ρv_qᶜᶠᶜ, vi, u, v, ρu, ρv, ρ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    return - ℑxᶠᵃᵃ(i, j, k, grid, ρ) * (V̂ * qᵘ + Vq) / 2
end

@inline function paired_vorticity_V(i, j, k, grid, vi, u, v, ρu, ρv, ρ)
    Û  = ℑyᵃᶠᵃ(i, j, k, grid, ℑxᶜᵃᵃ, Δy_qᶠᶜᶜ, ρu) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    qᵛ = potential_vorticityᶜᶠᶜ(i, j, k, grid, vi, u, v, ρu, ρ)
    Uq = ℑyᵃᶠᵃ(i, j, k, grid, ℑxᶜᵃᵃ, Δy_ρu_qᶠᶜᶜ, vi, u, v, ρu, ρv, ρ) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    return + ℑyᵃᶠᵃ(i, j, k, grid, ρ) * (Û * qᵛ + Uq) / 2
end

@inline vorticity_U(i, j, k, grid, ::Nothing, vi, u, v, ρu, ρv, ρ) = coupled_vorticity_U(i, j, k, grid, vi, u, v, ρv, ρ)
@inline vorticity_V(i, j, k, grid, ::Nothing, vi, u, v, ρu, ρv, ρ) = coupled_vorticity_V(i, j, k, grid, vi, u, v, ρu, ρ)
@inline vorticity_U(i, j, k, grid, ::MassFluxVorticity, vi, u, v, ρu, ρv, ρ) = mass_flux_vorticity_U(i, j, k, grid, vi, u, v, ρv)
@inline vorticity_V(i, j, k, grid, ::MassFluxVorticity, vi, u, v, ρu, ρv, ρ) = mass_flux_vorticity_V(i, j, k, grid, vi, u, v, ρu)
@inline vorticity_U(i, j, k, grid, ::PairedVorticity, args...) = paired_vorticity_U(i, j, k, grid, args...)
@inline vorticity_V(i, j, k, grid, ::PairedVorticity, args...) = paired_vorticity_V(i, j, k, grid, args...)

@inline function horizontal_momentum_U(i, j, k, grid, s, horizontal, velocities, ρu, ρv, ρ)
    u, v = velocities
    advective = bernoulli_head_U(i, j, k, grid, horizontal, u, v) +
                U_dot_∇u_metric(i, j, k, grid, horizontal, velocities, velocities)
    return ℑxᶠᵃᵃ(i, j, k, grid, ρ) * advective +
           vorticity_U(i, j, k, grid, s.vorticity_flux, horizontal, u, v, ρu, ρv, ρ)
end

@inline function horizontal_momentum_V(i, j, k, grid, s, horizontal, velocities, ρu, ρv, ρ)
    u, v = velocities
    advective = bernoulli_head_V(i, j, k, grid, horizontal, u, v) +
                U_dot_∇v_metric(i, j, k, grid, horizontal, velocities, velocities)
    return ℑyᵃᶠᵃ(i, j, k, grid, ρ) * advective +
           vorticity_V(i, j, k, grid, s.vorticity_flux, horizontal, u, v, ρu, ρv, ρ)
end

@inline vertical_momentum_advection(i, j, k, grid, s, horizontal, momentum, velocities, dynamics) =
    AtmosphereModels.z_momentum_flux_divergence(i, j, k, grid, s.velocity_form, momentum, velocities, dynamics)

@inline function coupled_x_flux_divergence(i, j, k, grid, s, momentum, velocities, dynamics)
    ρu, ρv, ρw = momentum
    u, v = velocities
    w̃ = advecting_vertical_velocity(dynamics, velocities) # splits the vertical mass flux
    vf = s.velocity_form
    ρ = continuity_density(dynamics)
    return horizontal_momentum_U(i, j, k, grid, s, vf.horizontal, velocities, ρu, ρv, ρ) +
           x_divergence_and_vertical(i, j, k, grid, vf.horizontal, vf.scheme, s.time_discretization,
                                     s.divergence_split, u, v, w̃, ρ, ρu, ρv, ρw)
end

@inline function coupled_y_flux_divergence(i, j, k, grid, s, momentum, velocities, dynamics)
    ρu, ρv, ρw = momentum
    u, v = velocities
    w̃ = advecting_vertical_velocity(dynamics, velocities)
    vf = s.velocity_form
    ρ = continuity_density(dynamics)
    return horizontal_momentum_V(i, j, k, grid, s, vf.horizontal, velocities, ρu, ρv, ρ) +
           y_divergence_and_vertical(i, j, k, grid, vf.horizontal, vf.scheme, s.time_discretization,
                                     s.divergence_split, u, v, w̃, ρ, ρu, ρv, ρw)
end

@inline function coupled_z_flux_divergence(i, j, k, grid, s, momentum, velocities, dynamics)
    ρu, ρv, ρw = momentum
    w = velocities.w
    w̃ = advecting_vertical_velocity(dynamics, velocities)
    D = ℑzᵃᵃᶠ(i, j, k, grid, divᶜᶜᶜ, ρu, ρv, ρw)
    G = vertical_momentum_advection(i, j, k, grid, s, s.velocity_form.horizontal, momentum, velocities, dynamics)
    ρ = continuity_density(dynamics)
    withheld = withheld_w_advection(i, j, k, grid, s.time_discretization, s.velocity_form, ρ, ρw, w̃, w)
    return G + @inbounds(w[i, j, k]) * D - withheld
end

# The `ImplicitMCVVI` methods disambiguate against those of adaptive implicit flux-form advection
for S in (:MCVVI, :ImplicitMCVVI)
    @eval begin
        @inline AtmosphereModels.x_momentum_flux_divergence(i, j, k, grid, s::$S, momentum, velocities, dynamics) =
            coupled_x_flux_divergence(i, j, k, grid, s, momentum, velocities, dynamics)

        @inline AtmosphereModels.y_momentum_flux_divergence(i, j, k, grid, s::$S, momentum, velocities, dynamics) =
            coupled_y_flux_divergence(i, j, k, grid, s, momentum, velocities, dynamics)

        @inline AtmosphereModels.z_momentum_flux_divergence(i, j, k, grid, s::$S, momentum, velocities, dynamics) =
            coupled_z_flux_divergence(i, j, k, grid, s, momentum, velocities, dynamics)
    end
end

#####
##### Coefficients of the column solve: the flux divergence ∂z(Fⁱ ϕ / ρ), upwinded to first order
#####
##### Fⁱ is the implicit part of the flux the tendency was split from, so it takes the density of that
##### state. The specific value `ϕ / ρ` takes the density at the end of the stage, as the diffusion does.
#####

struct FluxAndSolutionDensity{F, S}
    flux :: F
    solution :: S
end

Adapt.adapt_structure(to, ρ::FluxAndSolutionDensity) =
    FluxAndSolutionDensity(Adapt.adapt(to, ρ.flux), Adapt.adapt(to, ρ.solution))

@inline flux_density(ρ) = ρ
@inline solution_density(ρ) = ρ
@inline flux_density(ρ::FluxAndSolutionDensity) = ρ.flux
@inline solution_density(ρ::FluxAndSolutionDensity) = ρ.solution

@inline AtmosphereModels.advection_densities(::ImplicitMCVVI, ρ, ρ_operator) =
    FluxAndSolutionDensity(ρ, AtmosphereModels.weighting_density(ρ_operator, ρ))

@inline mass_fluxᶜᶜᶠ(i, j, k, grid, ρ, w) = densityᶜᶜᶠ(i, j, k, grid, ρ) * @inbounds(w[i, j, k])

@inline Fⁱᶠᶜᶠ(i, j, k, grid, s, ρ, w) =
    (1 - sᶠᶜᶠ(i, j, k, grid, s.time_discretization, transport_scheme(s), w)) *
    W̃ᶠᶜᶠ(i, j, k, grid, transport_scheme(s), mass_fluxᶜᶜᶠ, flux_density(ρ), w)

@inline Fⁱᶜᶠᶠ(i, j, k, grid, s, ρ, w) =
    (1 - sᶜᶠᶠ(i, j, k, grid, s.time_discretization, transport_scheme(s), w)) *
    W̃ᶜᶠᶠ(i, j, k, grid, transport_scheme(s), mass_fluxᶜᶜᶠ, flux_density(ρ), w)

@inline Fⁱᶜᶜᶠ(i, j, k, grid, td, ρ, w) =
    (1 - sᶜᶜᶠ(i, j, k, grid, td, w)) * mass_fluxᶜᶜᶠ(i, j, k, grid, flux_density(ρ), w)

@inline Fⁱᶜᶜᶜ(i, j, k, grid, td, ρ, w) = ℑzᵃᵃᶜ(i, j, k, grid, Fⁱᶜᶜᶠ, td, ρ, w)

@inline σᶠᶜᶜ(i, j, k, grid, ρ) = ℑxᶠᵃᵃ(i, j, k, grid, densityᶜᶜᶜ, solution_density(ρ))
@inline σᶜᶠᶜ(i, j, k, grid, ρ) = ℑyᵃᶠᵃ(i, j, k, grid, densityᶜᶜᶜ, solution_density(ρ))

# u and v, in rows at cell centers in z. `w::AbstractArray` leaves the sedimenting tracers' methods their own.
for (LX, LY, Fⁱ, σ, Δz⁻¹) in ((:Face, :Center, :Fⁱᶠᶜᶠ, :σᶠᶜᶜ, :Δz⁻¹ᶠᶜᶜ),
                              (:Center, :Face, :Fⁱᶜᶠᶠ, :σᶜᶠᶜ, :Δz⁻¹ᶜᶠᶜ))
    @eval begin
        @inline function AtmosphereModels.density_weighted_advection_upper_diagonal(i, j, k, grid, s::ImplicitMCVVI,
                                                                                    w::AbstractArray, Δt,
                                                                                    ℓx::$LX, ℓy::$LY, ℓz::Center, ρ)
            F = $Fⁱ(i, j, k+1, grid, s, ρ, w)
            d = safe_divide(Δt * $Δz⁻¹(i, j, k, grid) * min(F, zero(F)), $σ(i, j, k+1, grid, ρ), zero(F))
            return d * !peripheral_node(i, j, k+1, grid, ℓx, ℓy, Face())
        end

        # `k′ = k - 1`: the coefficient of the value at `k′` in row `k′ + 1`
        @inline function AtmosphereModels.density_weighted_advection_lower_diagonal(i, j, k′, grid, s::ImplicitMCVVI,
                                                                                    w::AbstractArray, Δt,
                                                                                    ℓx::$LX, ℓy::$LY, ℓz::Center, ρ)
            k = k′ + 1
            F = $Fⁱ(i, j, k, grid, s, ρ, w)
            d = safe_divide(Δt * $Δz⁻¹(i, j, k, grid) * max(F, zero(F)), $σ(i, j, k′, grid, ρ), zero(F))
            return - d * !peripheral_node(i, j, k, grid, ℓx, ℓy, Face())
        end

        @inline function AtmosphereModels.density_weighted_advection_diagonal(i, j, k, grid, s::ImplicitMCVVI,
                                                                              w::AbstractArray, Δt,
                                                                              ℓx::$LX, ℓy::$LY, ℓz::Center, ρ)
            F⁺ = $Fⁱ(i, j, k+1, grid, s, ρ, w)
            F⁻ = $Fⁱ(i, j, k,   grid, s, ρ, w)
            outflow = max(F⁺, zero(F⁺)) * !peripheral_node(i, j, k+1, grid, ℓx, ℓy, Face()) -
                      min(F⁻, zero(F⁻)) * !peripheral_node(i, j, k,   grid, ℓx, ℓy, Face())
            return safe_divide(Δt * $Δz⁻¹(i, j, k, grid) * outflow, $σ(i, j, k, grid, ρ), zero(outflow))
        end
    end
end

# w, in rows at cell faces in z, with the fluxes at cell centers
@inline active_w_row(i, j, k, grid) = !peripheral_node(i, j, k, grid, Center(), Center(), Face())

@inline function AtmosphereModels.density_weighted_advection_upper_diagonal(i, j, k, grid, s::ImplicitMCVVI,
                                                                            w::AbstractArray, Δt,
                                                                            ℓx::Center, ℓy::Center, ℓz::Face, ρ)
    F = Fⁱᶜᶜᶜ(i, j, k, grid, s.time_discretization, ρ, w)
    d = safe_divide(Δt * Δz⁻¹ᶜᶜᶠ(i, j, k, grid) * min(F, zero(F)),
                    densityᶜᶜᶠ(i, j, k+1, grid, solution_density(ρ)), zero(F))
    return d * active_w_row(i, j, k, grid)
end

# `k′ = k - 1`: the flux between faces `k′` and `k` is at center `k′`
@inline function AtmosphereModels.density_weighted_advection_lower_diagonal(i, j, k′, grid, s::ImplicitMCVVI,
                                                                            w::AbstractArray, Δt,
                                                                            ℓx::Center, ℓy::Center, ℓz::Face, ρ)
    k = k′ + 1
    F = Fⁱᶜᶜᶜ(i, j, k′, grid, s.time_discretization, ρ, w)
    d = safe_divide(Δt * Δz⁻¹ᶜᶜᶠ(i, j, k, grid) * max(F, zero(F)),
                    densityᶜᶜᶠ(i, j, k′, grid, solution_density(ρ)), zero(F))
    return - d * active_w_row(i, j, k, grid)
end

@inline function AtmosphereModels.density_weighted_advection_diagonal(i, j, k, grid, s::ImplicitMCVVI,
                                                                      w::AbstractArray, Δt,
                                                                      ℓx::Center, ℓy::Center, ℓz::Face, ρ)
    F⁺ = Fⁱᶜᶜᶜ(i, j, k,   grid, s.time_discretization, ρ, w)
    F⁻ = Fⁱᶜᶜᶜ(i, j, k-1, grid, s.time_discretization, ρ, w)
    outflow = max(F⁺, zero(F⁺)) - min(F⁻, zero(F⁻))
    d = safe_divide(Δt * Δz⁻¹ᶜᶜᶠ(i, j, k, grid) * outflow,
                    densityᶜᶜᶠ(i, j, k, grid, solution_density(ρ)), zero(outflow))
    return d * active_w_row(i, j, k, grid)
end
