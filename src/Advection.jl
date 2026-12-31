module Advection

export div_ρUc,
       bottom_advective_tracer_flux

using Oceananigans.Advection:
    Advection as OceananigansAdvection,
    _advective_tracer_flux_x,
    _advective_tracer_flux_y,
    _advective_tracer_flux_z,
    AbstractUpwindBiasedAdvectionScheme,
    FixedWeightWENO,
    _ε₂,
    beta_loop,
    biased_interpolate,
    every_node_has_data,
    global_smoothness_indicator,
    shifted_indices,
    update_adaptive_timestep!,
    update_bounds_preserving_limiter!,
    update_flux_limiter!,
    weight_normalization,
    weno_differences,
    weno_reconstruction,
    zweno_alpha_loop,
    AdaptiveImplicitVerticalAdvection,
    bias,
    biased_interpolate_xᶠᶜᶜ,
    biased_interpolate_yᶜᶠᶜ,
    biased_interpolate_zᶜᶜᶠ,
    BoundsPreservation,
    BoundsPreservingWENO,
    LeftBias,
    RightBias,
    upwind_biased_product,
    rescaled_reconstruction,
    implicit_vertical_velocityᶜᶜᶠ,
    bounded_tracer_flux_divergence_x,
    bounded_tracer_flux_divergence_y,
    bounded_tracer_flux_divergence_z,
    explicit_velocity_scaleᶜᶜᶠ,
    vertical_scheme,
    WENO

using Adapt: Adapt
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Architectures: architecture
using Oceananigans.Fields: Field, ZeroField, XFaceField, YFaceField, ZFaceField
using Oceananigans.BoundaryConditions: fill_bottom_and_top_halo!
using Oceananigans.Grids: AbstractUnderlyingGrid, Center, Flat, topology, XFlatGrid, YFlatGrid, ZFlatGrid,
                          horizontally_extended_interior_kernel_parameters
using Oceananigans.Operators: V⁻¹ᶜᶜᶜ, δxᶜᵃᵃ, δyᵃᶜᵃ, δzᵃᵃᶜ, ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶠ, Axᶠᶜᶜ, Ayᶜᶠᶜ, Azᶜᶜᶠ
using Oceananigans.Utils: SumOfArrays, AdaptiveVerticallyImplicitDiscretization, KernelParameters, launch!, sum_of_velocities, worksize
using Oceananigans.TimeSteppers: time_discretization
using Breeze.Utils: TYPEDSIGNATURES_WITH_DEFAULTS

using Breeze.TimeSteppers: MassConsistentVelocity, MassConsistentScalarTendencies, mass_consistent_velocities
using KernelAbstractions: @index, @kernel

using ..AtmosphereModels:
    AtmosphereModels,
    FaceFluxScalarTendencies,
    SharedStencilLimiterUpdate,
    SplitScalarTendencies,
    advective_tendency_storage,
    div_ρUc,
    launch_scalar_tendency!,
    built_scalar_advection!,
    microphysical_velocities,
    total_density,
    transport_velocities

const AIVA = AdaptiveImplicitVerticalAdvection

# Simple wrappers: interpolate ρ to face, multiply existing flux
@inline tracer_mass_flux_x(i, j, k, grid, ρ, args...) =
    ℑxᶠᵃᵃ(i, j, k, grid, ρ) * _advective_tracer_flux_x(i, j, k, grid, args...)

@inline tracer_mass_flux_y(i, j, k, grid, ρ, args...) =
    ℑyᵃᶠᵃ(i, j, k, grid, ρ) * _advective_tracer_flux_y(i, j, k, grid, args...)

@inline tracer_mass_flux_z(i, j, k, grid, ρ, args...) =
    ℑzᵃᵃᶠ(i, j, k, grid, ρ) * _advective_tracer_flux_z(i, j, k, grid, args...)

# Main operator
@inline function AtmosphereModels.div_ρUc(i, j, k, grid, advection, ρ, U, c)
    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * (
        δxᶜᵃᵃ(i, j, k, grid, tracer_mass_flux_x, ρ, advection, U.u, c) +
        δyᵃᶜᵃ(i, j, k, grid, tracer_mass_flux_y, ρ, advection, U.v, c) +
        δzᵃᵃᶜ(i, j, k, grid, tracer_mass_flux_z, ρ, advection, U.w, c))
end

#####
##### Tracer mass fluxes computed once per face
#####
#
# `div_ρUc(i, j, k, grid, advection, ρ, U, c)` reconstructs the flux through both faces of every
# cell, so each interior face is reconstructed twice, once for each of the two cells that share it,
# and bounds-preserving WENO reconstructs both sides of each face on top of that: twelve
# reconstructions per cell. `compute_tracer_mass_fluxes!` writes each face's flux once, from the
# single reconstruction its upwind side takes (three per cell), and `div_ρUc(i, j, k, grid, fluxes)`
# takes their divergence.

# The mass flux of `c` through the face (i, j, k) in each direction, the fluxes whose differences
# `div_ρUc(i, j, k, grid, advection, ρ, U, c)` takes.
@inline face_tracer_mass_flux_x(i, j, k, grid, advection, ρ, U, c) = tracer_mass_flux_x(i, j, k, grid, ρ, advection, U.u, c)
@inline face_tracer_mass_flux_y(i, j, k, grid, advection, ρ, U, c) = tracer_mass_flux_y(i, j, k, grid, ρ, advection, U.v, c)
@inline face_tracer_mass_flux_z(i, j, k, grid, advection, ρ, U, c) = tracer_mass_flux_z(i, j, k, grid, ρ, advection, U.w, c)

# Bounds-preserving WENO. `bounded_face_flux_x` reconstructs both sides of the face and weights
# them with `upwind_biased_product(ũ, cᴸ, cᴿ)`, which is `ũ cᴸ` for `ũ > 0` and `ũ cᴿ` otherwise:
# the downwind reconstruction is multiplied by zero. Only the upwind one is formed here, rescaled
# by the limiter θ of the cell it draws on, so the flux is the same with half the reconstructions.
@inline function face_tracer_mass_flux_x(i, j, k, grid, advection::BoundsPreservingWENO, ρ, U, c)
    θ = advection.bounds.reconstruction_limiter
    ũ = @inbounds U.u[i, j, k]
    ĉ = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, advection, bias(ũ), c)
    ĉ = rescaled_reconstruction(ĉ, ifelse(ũ > 0, i - 1, i), j, k, grid, θ, c)
    return ℑxᶠᵃᵃ(i, j, k, grid, ρ) * Axᶠᶜᶜ(i, j, k, grid) * (ũ * ĉ)
end

@inline function face_tracer_mass_flux_y(i, j, k, grid, advection::BoundsPreservingWENO, ρ, U, c)
    θ = advection.bounds.reconstruction_limiter
    ṽ = @inbounds U.v[i, j, k]
    ĉ = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, advection, bias(ṽ), c)
    ĉ = rescaled_reconstruction(ĉ, i, ifelse(ṽ > 0, j - 1, j), k, grid, θ, c)
    return ℑyᵃᶠᵃ(i, j, k, grid, ρ) * Ayᶜᶠᶜ(i, j, k, grid) * (ṽ * ĉ)
end

# The vertical velocity is the explicitly transported one, formed as the bounded divergence forms
# it (`explicit_vertical_velocity`, then the scale `bounded_face_flux_z` applies), so the two agree
# under adaptive implicit vertical advection and with a `MassConsistentVelocity`.
@inline function face_tracer_mass_flux_z(i, j, k, grid, advection::BoundsPreservingWENO, ρ, U, c)
    θ = advection.bounds.reconstruction_limiter
    w = explicit_vertical_velocity(advection, grid, U.w)
    w̃ = @inbounds explicit_velocity_scaleᶜᶜᶠ(i, j, k, grid, advection, advection.time_discretization, w) * w[i, j, k]
    ĉ = biased_interpolate_zᶜᶜᶠ(i, j, k, grid, advection, bias(w̃), c)
    ĉ = rescaled_reconstruction(ĉ, i, j, ifelse(w̃ > 0, k - 1, k), grid, θ, c)
    return ℑzᵃᵃᶠ(i, j, k, grid, ρ) * Azᶜᶜᶠ(i, j, k, grid) * (w̃ * ĉ)
end

# Support for Flat directions, which have no neighbors to index
@inline face_tracer_mass_flux_x(i, j, k, grid::XFlatGrid, ::BoundsPreservingWENO, ρ, U, c) = zero(grid)
@inline face_tracer_mass_flux_y(i, j, k, grid::YFlatGrid, ::BoundsPreservingWENO, ρ, U, c) = zero(grid)
@inline face_tracer_mass_flux_z(i, j, k, grid::ZFlatGrid, ::BoundsPreservingWENO, ρ, U, c) = zero(grid)

#####
##### Horizontal face fluxes from the transport's mass fluxes
#####
#
# The area-weighted mass fluxes `ρᶠ A u` of the air's transport are the same for every scalar
# of a stage, so they are formed once (`compute_transport_mass_fluxes!`) and each scalar's
# horizontal face flux is their product with the upwind reconstruction. The scalar's flux kernel
# then reads neither the density nor the horizontal velocities nor their metrics. The vertical
# flux is formed from the velocity as above: it carries the scalar's own sedimentation velocity
# and the explicit fraction of its own scheme.

const UpwindScheme = AbstractUpwindBiasedAdvectionScheme

# Whether the horizontal fluxes of `advection` have a mass-flux form
has_mass_flux_form(advection, grid) = false
has_mass_flux_form(::UpwindScheme, ::AbstractUnderlyingGrid) = true

@inline function transported_tracer_flux_x(i, j, k, grid, advection::UpwindScheme, Mx, c)
    m = @inbounds Mx[i, j, k]
    return m * biased_interpolate_xᶠᶜᶜ(i, j, k, grid, advection, bias(m), c)
end

@inline function transported_tracer_flux_y(i, j, k, grid, advection::UpwindScheme, My, c)
    m = @inbounds My[i, j, k]
    return m * biased_interpolate_yᶜᶠᶜ(i, j, k, grid, advection, bias(m), c)
end

@inline function transported_tracer_flux_x(i, j, k, grid, advection::BoundsPreservingWENO, Mx, c)
    θ = advection.bounds.reconstruction_limiter
    m = @inbounds Mx[i, j, k]
    ĉ = biased_interpolate_xᶠᶜᶜ(i, j, k, grid, advection, bias(m), c)
    return m * rescaled_reconstruction(ĉ, ifelse(m > 0, i - 1, i), j, k, grid, θ, c)
end

@inline function transported_tracer_flux_y(i, j, k, grid, advection::BoundsPreservingWENO, My, c)
    θ = advection.bounds.reconstruction_limiter
    m = @inbounds My[i, j, k]
    ĉ = biased_interpolate_yᶜᶠᶜ(i, j, k, grid, advection, bias(m), c)
    return m * rescaled_reconstruction(ĉ, i, ifelse(m > 0, j - 1, j), k, grid, θ, c)
end

@inline transported_tracer_flux_x(i, j, k, grid::XFlatGrid, ::UpwindScheme, Mx, c) = zero(grid)
@inline transported_tracer_flux_y(i, j, k, grid::YFlatGrid, ::UpwindScheme, My, c) = zero(grid)
@inline transported_tracer_flux_x(i, j, k, grid::XFlatGrid, ::BoundsPreservingWENO, Mx, c) = zero(grid)
@inline transported_tracer_flux_y(i, j, k, grid::YFlatGrid, ::BoundsPreservingWENO, My, c) = zero(grid)

@inline transport_mass_flux_x(i, j, k, grid, ρ, u) = @inbounds ℑxᶠᵃᵃ(i, j, k, grid, ρ) * Axᶠᶜᶜ(i, j, k, grid) * u[i, j, k]
@inline transport_mass_flux_y(i, j, k, grid, ρ, v) = @inbounds ℑyᵃᶠᵃ(i, j, k, grid, ρ) * Ayᶜᶠᶜ(i, j, k, grid) * v[i, j, k]

@inline transport_mass_flux_x(i, j, k, grid::XFlatGrid, ρ, u) = zero(grid)
@inline transport_mass_flux_y(i, j, k, grid::YFlatGrid, ρ, v) = zero(grid)

@kernel function _compute_transport_mass_fluxes!(Mx, My, grid, ρ, U)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Mx[i, j, k] = transport_mass_flux_x(i, j, k, grid, ρ, U.u)
        My[i, j, k] = transport_mass_flux_y(i, j, k, grid, ρ, U.v)
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the area-weighted horizontal mass fluxes of the velocities `U` through density `ρ` into
`mass_fluxes = (; x, y)`, fields at `(Face, Center, Center)` and `(Center, Face, Center)`, for the
`transport_mass_fluxes` of [`compute_tracer_mass_fluxes!`](@ref).
"""
function compute_transport_mass_fluxes!(mass_fluxes, grid, ρ, U)
    launch!(architecture(grid), grid, face_flux_kernel_parameters(grid), _compute_transport_mass_fluxes!,
            mass_fluxes.x, mass_fluxes.y, grid, ρ, U)
    return nothing
end

@kernel function _compute_transported_tracer_mass_fluxes!(Fx, Fy, Fz, grid, advection, M, ρ, U, c)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Fx[i, j, k] = transported_tracer_flux_x(i, j, k, grid, advection, M.x, c)
        Fy[i, j, k] = transported_tracer_flux_y(i, j, k, grid, advection, M.y, c)
        Fz[i, j, k] = face_tracer_mass_flux_z(i, j, k, grid, advection, ρ, U, c)
    end
end

# The faces the interior cells' divergences read: one more than the cells in every non-Flat direction
face_flux_kernel_parameters(grid) = KernelParameters(worksize(grid) .+ (topology(grid) .!= Flat), (0, 0, 0))

@kernel function _compute_tracer_mass_fluxes!(Fx, Fy, Fz, grid, advection, ρ, U, c)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Fx[i, j, k] = face_tracer_mass_flux_x(i, j, k, grid, advection, ρ, U, c)
        Fy[i, j, k] = face_tracer_mass_flux_y(i, j, k, grid, advection, ρ, U, c)
        Fz[i, j, k] = face_tracer_mass_flux_z(i, j, k, grid, advection, ρ, U, c)
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `(; x, y, z)` with new fields at `(Face, Center, Center)`, `(Center, Face, Center)` and
`(Center, Center, Face)` on `grid`, to hold the mass fluxes of one tracer through every cell face
for [`compute_tracer_mass_fluxes!`](@ref).
"""
tracer_mass_flux_fields(grid) = (x = XFaceField(grid), y = YFaceField(grid), z = ZFaceField(grid))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the advective mass fluxes of tracer `c`, carried by velocities `U` through density `ρ`,
through every cell face once, into `fluxes = (; x, y, z)`: fields at `(Face, Center, Center)`,
`(Center, Face, Center)` and `(Center, Center, Face)`. `div_ρUc(i, j, k, grid, fluxes)` is then
the divergence that `div_ρUc(i, j, k, grid, advection, ρ, U, c)` obtains by reconstructing both
faces of every cell.

This includes bounds-preserving WENO, whose limiter must have been refreshed for `c` first as for
`div_ρUc`, adaptive implicit vertical advection, whose fluxes are the explicit part, and velocities
that carry a stage's mass-flux correction (`MassConsistentVelocity`).

With `transport_mass_fluxes = (; x, y)`, the horizontal mass fluxes of `U` through `ρ` from
[`compute_transport_mass_fluxes!`](@ref), the horizontal fluxes of an upwind-biased scheme are
their products with the upwind reconstruction, and only the vertical flux reads `ρ` and `U`. The
fluxes then differ from the others by rounding: `(ρᶠ A u) ĉ` against `ρᶠ A (u ĉ)`.
"""
function compute_tracer_mass_fluxes!(fluxes, grid, advection, ρ, U, c, transport_mass_fluxes=nothing)
    if isnothing(transport_mass_fluxes) || !has_mass_flux_form(advection, grid)
        launch!(architecture(grid), grid, face_flux_kernel_parameters(grid), _compute_tracer_mass_fluxes!,
                fluxes.x, fluxes.y, fluxes.z, grid, advection, ρ, U, c)
    else
        launch!(architecture(grid), grid, face_flux_kernel_parameters(grid), _compute_transported_tracer_mass_fluxes!,
                fluxes.x, fluxes.y, fluxes.z, grid, advection, transport_mass_fluxes, ρ, U, c)
    end
    return nothing
end

@inline AtmosphereModels.div_ρUc(i, j, k, grid, F::NamedTuple{(:x, :y, :z)}) =
    V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, F.x) + δyᵃᶜᵃ(i, j, k, grid, F.y) + δzᵃᵃᶜ(i, j, k, grid, F.z))

# Stands in for the advection scheme of a scalar whose mass fluxes are in hand, in the argument
# list of the scalar tendency kernels: the divergence reads the fluxes, and neither the density,
# the velocities nor the scalar.
struct TracerMassFluxDivergence{F}
    mass_fluxes :: F
end

Adapt.adapt_structure(to, divergence::TracerMassFluxDivergence) =
    TracerMassFluxDivergence(Adapt.adapt(to, divergence.mass_fluxes))

# In the association order of `div_ρUc` for bounds-preserving WENO, the sum of the three differences
@inline function AtmosphereModels.div_ρUc(i, j, k, grid, divergence::TracerMassFluxDivergence, ρ, U, c)
    return div_ρUc(i, j, k, grid, divergence.mass_fluxes)
end

# Whether `kernel` evaluates the advective tendency of the scalar `name`
advects_scalar(kernel, name) = true
advects_scalar(kernel::SplitScalarTendencies, name) = !isnothing(advective_tendency_storage(kernel, name))
advects_scalar(kernel::MassConsistentScalarTendencies, name) = advects_scalar(kernel.split, name)

# The velocities `kernel` transports the air with, and a scalar with: the model's, plus the
# scalar's own, and the mass flux of the stage's correction where the build carries one.
scalar_transport(kernel, grid, advection, ρ, Uᵗ) = Uᵗ

scalar_transport(kernel::MassConsistentScalarTendencies, grid, advection, ρ, Uᵗ) =
    mass_consistent_velocities(Uᵗ, kernel.mass_flux, ρ, grid, advection)

# The scalar's own velocity leaves the horizontal transport as it is
shares_horizontal_transport(::Nothing) = true
shares_horizontal_transport(Uᵖ) = Uᵖ.u isa ZeroField && Uᵖ.v isa ZeroField

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Form the horizontal mass fluxes of the velocities `build` transports the air with, which the
scalars share, before the build of a stage (see `FaceFluxScalarTendencies`).
"""
function AtmosphereModels.prepare_scalar_tendency_build!(build::FaceFluxScalarTendencies, model, velocities)
    isnothing(build.transport_mass_fluxes) && return build
    grid = model.grid
    ρ = total_density(model.dynamics)
    U = scalar_transport(build.kernel, grid, nothing, ρ, velocities)
    compute_transport_mass_fluxes!(build.transport_mass_fluxes, grid, ρ, U)
    return build
end

# The arguments follow `(c, id, name, forcing, advection, dynamics, formulation, constants,
# specific_prognostic_moisture, velocities, microphysics, microphysical_fields, ...)`, as
# `compute_scalar_tendencies!` builds them for `scalar_tendency`.
function AtmosphereModels.launch_scalar_tendency!(build::FaceFluxScalarTendencies, arch, grid, name, Gc, args)
    c, advection, dynamics, velocities, microphysics, microphysical_fields = args[1], args[5], args[6], args[10], args[11], args[12]

    if !advects_scalar(build.kernel, name)
        return launch_scalar_tendency!(build.kernel, arch, grid, name, Gc, args)
    end

    advection = built_scalar_advection!(build, grid, name, c, advection, dynamics, velocities, microphysics, microphysical_fields)
    return launch_scalar_tendency!(build.kernel, arch, grid, name, Gc, Base.setindex(args, advection, 5))
end

# Compute the mass fluxes of the scalar `c` that `build` transports, and return their divergence to take the
# place of its advection scheme. A scalar that is not advected, or that `build` leaves out, keeps what it has.
function AtmosphereModels.built_scalar_advection!(build::FaceFluxScalarTendencies, grid, name, c, advection, dynamics,
                                                  velocities, microphysics, microphysical_fields)
    (isnothing(advection) || c isa ZeroField) && return advection
    build.every_scalar || advection isa BoundsPreservingWENO || return advection
    ρ = total_density(dynamics)
    Uᵖ = microphysical_velocities(microphysics, microphysical_fields, name)
    U = scalar_transport(build.kernel, grid, advection, ρ, sum_of_velocities(velocities, Uᵖ))
    M = shares_horizontal_transport(Uᵖ) ? build.transport_mass_fluxes : nothing
    compute_tracer_mass_fluxes!(build.mass_fluxes, grid, advection, ρ, U, c, M)
    return TracerMassFluxDivergence(build.mass_fluxes)
end

#####
##### Refreshing the bounds-preserving limiter
#####

function AtmosphereModels.update_scalar_advection!(update::SharedStencilLimiterUpdate, scheme, model, field)
    update_adaptive_timestep!(scheme, model)
    update_scalar_limiter!(update, scheme, model, field)
    update_flux_limiter!(scheme, model, field)
    return nothing
end

# Schemes with no limiter, or one this update does not know (an adaptive weight, a `FluxFormAdvection`)
update_scalar_limiter!(update, scheme, model, field) = update_bounds_preserving_limiter!(scheme, model, field)

function update_scalar_limiter!(update, scheme::FixedWeightWENO, model, field)
    isnothing(field) && return nothing
    θ = scheme.bounds.reconstruction_limiter
    grid = model.grid
    launch!(architecture(grid), grid, horizontally_extended_interior_kernel_parameters(grid),
            _compute_shared_stencil_limiter!, θ, grid, scheme, field)
    fill_bottom_and_top_halo!(θ.data, θ.boundary_conditions, θ.indices, (Center(), Center(), Center()), grid)
    return nothing
end

@kernel function _compute_shared_stencil_limiter!(θ, grid, scheme, c)
    i, j, k = @index(Global, NTuple)
    @inbounds θ[i, j, k] = shared_stencil_limiter(i, j, k, grid, scheme, c)
end

const ccc = (Center(), Center(), Center())

# The reconstructions of `c` at the two faces of cell (i, j, k) along `direction`, from the cell's own
# stencil: `(c⁻, c⁺)`, right-biased at the low face and left-biased at the high face, as
# `reconstruction_extrema_x` forms them. Both draw on the same 2N - 1 values, mirrored, so the
# smoothness indicators of one are those of the other in reverse order, and are evaluated once.
# Next to a boundary the two stencils are extrapolated differently, and are reconstructed apart.
@inline function cell_edge_values(i, j, k, grid, scheme::WENO{N}, direction, c) where N
    i⁺, j⁺, k⁺ = shifted_indices(i, j, k, direction, 1)
    interior = every_node_has_data(i,  j,  k,  grid, scheme, direction, ccc) &
               every_node_has_data(i⁺, j⁺, k⁺, grid, scheme, direction, ccc)

    if interior
        ψ  = ntuple(n -> @inbounds(c[shifted_indices(i, j, k, direction, n - N)...]), Val(2N - 1))
        δ  = weno_differences(scheme, ψ)
        δʳ = weno_differences(scheme, reverse(ψ))
        β  = beta_loop(scheme, δ)
        τ  = global_smoothness_indicator(Val(N), β)
        α  = zweno_alpha_loop(scheme, β, τ)
        αʳ = zweno_alpha_loop(scheme, reverse(β), τ)
        ω  = α  .* weight_normalization(scheme, α)
        ωʳ = αʳ .* weight_normalization(scheme, αʳ)
        ψ₀ = @inbounds ψ[N]
        return weno_reconstruction(scheme, ψ₀, δʳ, ωʳ), weno_reconstruction(scheme, ψ₀, δ, ω)
    else
        return biased_interpolate(i,  j,  k,  grid, scheme, RightBias, direction, ccc, c),
               biased_interpolate(i⁺, j⁺, k⁺, grid, scheme, LeftBias,  direction, ccc, c)
    end
end

@inline function cell_edge_extrema(i, j, k, grid, scheme, direction, c, cᵢ, m, M, ω̂₁)
    c⁻, c⁺ = cell_edge_values(i, j, k, grid, scheme, direction, c)
    p̃ = (cᵢ - ω̂₁ * (c⁻ + c⁺)) / (1 - 2ω̂₁)
    return min(m, p̃, c⁻, c⁺), max(M, p̃, c⁻, c⁺)
end

@inline cell_edge_extrema(i, j, k, ::XFlatGrid, scheme, ::Val{1}, c, cᵢ, m, M, ω̂₁) = (m, M)
@inline cell_edge_extrema(i, j, k, ::YFlatGrid, scheme, ::Val{2}, c, cᵢ, m, M, ω̂₁) = (m, M)
@inline cell_edge_extrema(i, j, k, ::ZFlatGrid, scheme, ::Val{3}, c, cᵢ, m, M, ω̂₁) = (m, M)

# `Oceananigans.Advection.bounds_preserving_limiter` for a fixed quadrature weight, with `cell_edge_values`
@inline function shared_stencil_limiter(i, j, k, grid, scheme::FixedWeightWENO, c)
    FT = eltype(c)
    ε₂ = convert(FT, _ε₂)

    cᵐⁱⁿ = scheme.bounds.minimum_value
    cᵐᵃˣ = scheme.bounds.maximum_value
    ω̂₁ = scheme.bounds.maximum_cfl

    cᵢ = @inbounds c[i, j, k]

    m, M = cᵢ, cᵢ
    m, M = cell_edge_extrema(i, j, k, grid, scheme, Val(1), c, cᵢ, m, M, ω̂₁)
    m, M = cell_edge_extrema(i, j, k, grid, scheme, Val(2), c, cᵢ, m, M, ω̂₁)
    m, M = cell_edge_extrema(i, j, k, grid, scheme, Val(3), c, cᵢ, m, M, ω̂₁)

    θᵐᵃˣ = abs((cᵐᵃˣ - cᵢ) / (M - cᵢ + ε₂))
    θᵐⁱⁿ = abs((cᵐⁱⁿ - cᵢ) / (m - cᵢ - ε₂))

    return min(θᵐᵃˣ, θᵐⁱⁿ, one(FT))
end

# Fallback for nothing advection
@inline AtmosphereModels.div_ρUc(i, j, k, grid, ::Nothing, ρ, U, c) = zero(grid)
@inline AtmosphereModels.div_ρUc(i, j, k, grid, ::BoundsPreservingWENO, ρ, U, ::ZeroField) = zero(grid)

# Is this immersed-boundary safe without having to extend it in ImmersedBoundaries.jl? I think so... (velocity on immmersed boundaries is masked to 0)
@inline function AtmosphereModels.div_ρUc(i, j, k, grid, advection::BoundsPreservingWENO, ρ, U, c)
    div_x = bounded_tracer_flux_divergence_x(i, j, k, grid, advection, ρ, U.u, c)
    div_y = bounded_tracer_flux_divergence_y(i, j, k, grid, advection, ρ, U.v, c)
    div_z = bounded_tracer_flux_divergence_z(i, j, k, grid, advection, ρ, U.w, c)
    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * (div_x + div_y + div_z)
end

# The horizontal part of `div_ρUc`, from the same face fluxes
@inline AtmosphereModels.div_xy_ρUc(i, j, k, grid, advection, ρ, U, c) =
    V⁻¹ᶜᶜᶜ(i, j, k, grid) * (δxᶜᵃᵃ(i, j, k, grid, tracer_mass_flux_x, ρ, advection, U.u, c) +
                             δyᵃᶜᵃ(i, j, k, grid, tracer_mass_flux_y, ρ, advection, U.v, c))

@inline AtmosphereModels.div_xy_ρUc(i, j, k, grid, ::Nothing, ρ, U, c) = zero(grid)
@inline AtmosphereModels.div_xy_ρUc(i, j, k, grid, ::BoundsPreservingWENO, ρ, U, ::ZeroField) = zero(grid)

@inline AtmosphereModels.div_xy_ρUc(i, j, k, grid, advection::BoundsPreservingWENO, ρ, U, c) =
    V⁻¹ᶜᶜᶜ(i, j, k, grid) * (bounded_tracer_flux_divergence_x(i, j, k, grid, advection, ρ, U.u, c) +
                             bounded_tracer_flux_divergence_y(i, j, k, grid, advection, ρ, U.v, c))

# A bounds-preserving WENO whose vertical time discretization is adaptive-implicit.
const BoundsPreservingAVIDWENO = WENO{<:Any, <:Any, <:Any, <:AdaptiveVerticallyImplicitDiscretization, <:BoundsPreservation}

# Indexing yields wᵉ = s·w, the explicit fraction of the IMEX split, so the bounded flux
# functions consume it without duplicating their reconstruction (issue #913).
struct ExplicitVerticalVelocity{G, S, T, W}
    grid :: G
    advection_scheme :: S
    time_discretization :: T
    vertical_velocity :: W
end

Adapt.adapt_structure(to, v::ExplicitVerticalVelocity) =
    ExplicitVerticalVelocity(Adapt.adapt(to, v.grid), Adapt.adapt(to, v.advection_scheme),
                             Adapt.adapt(to, v.time_discretization), Adapt.adapt(to, v.vertical_velocity))

@inline Base.getindex(v::ExplicitVerticalVelocity, i, j, k) =
    @inbounds explicit_velocity_scaleᶜᶜᶠ(i, j, k, v.grid, v.advection_scheme, v.time_discretization,
                                         v.vertical_velocity) * v.vertical_velocity[i, j, k]

# A velocity that is the explicitly transported one already is taken as it is: where the explicit
# fraction is limited, scaling it again would take off what it adds to the limited velocity.
@inline OceananigansAdvection.explicit_velocity_scaleᶜᶜᶠ(i, j, k, grid, scheme, ::AdaptiveVerticallyImplicitDiscretization,
                                                        ::ExplicitVerticalVelocity{<:Any, <:Any, <:Any, <:MassConsistentVelocity}) = one(grid)

# Disambiguates against the `ZeroField` shortcut above.
@inline AtmosphereModels.div_ρUc(i, j, k, grid, ::BoundsPreservingAVIDWENO, ρ, U, ::ZeroField) = zero(grid)

# Without the s-scaled velocity the bounded path transported 1 + (1 - s) times: a full
# explicit flux plus the implicit remainder (issue #913). Horizontal fluxes stay explicit.
@inline function AtmosphereModels.div_ρUc(i, j, k, grid, advection::BoundsPreservingAVIDWENO, ρ, U, c)
    wᵉ = ExplicitVerticalVelocity(grid, advection, time_discretization(advection), U.w)
    div_x = bounded_tracer_flux_divergence_x(i, j, k, grid, advection, ρ, U.u, c)
    div_y = bounded_tracer_flux_divergence_y(i, j, k, grid, advection, ρ, U.v, c)
    div_z = bounded_tracer_flux_divergence_z(i, j, k, grid, advection, ρ, wᵉ, c)
    return V⁻¹ᶜᶜᶜ(i, j, k, grid) * (div_x + div_y + div_z)
end

# The vertical velocity the bounded flux functions below transport with: the velocity itself
# for an explicit scheme, its s-scaled explicit fraction under adaptive implicit vertical
# advection (the same `ExplicitVerticalVelocity` the bounded divergence uses, so the scaling is
# applied exactly once).
@inline explicit_vertical_velocity(advection, grid, w) = w
@inline explicit_vertical_velocity(advection::BoundsPreservingAVIDWENO, grid, w) =
    ExplicitVerticalVelocity(grid, advection, time_discretization(advection), w)

#####
##### Advective mass fluxes for the sedimentation of condensate content
#####
#
# General method of `AtmosphereModels.sedimentation_mass_fluxes`, consumed by
# `AtmosphereModels.sedimentation_tendency`: through the two faces
# of cell (i, j, k), the vertical advective flux of `q` at the combined velocity `wᵗ + wˢ` and at
# the transport velocity `wᵗ` alone, with the tracer's own advection scheme, so that their
# difference is by construction the sedimentation part of the mass flux the tracer tendency
# applies to the cell through `div_ρUc`. For `advection === nothing` every flux vanishes
# (Oceananigans returns zero), so no mass and no latent heat move, consistently.
#
# Under adaptive implicit vertical advection these are the CFL-scaled explicit fluxes only,
# the part of the transport the tendency applies; the first-order remainder the implicit solve
# applies is moved with its content after the solve, from the solved state
# (`AtmosphereModels.implicit_sedimentation_mass_fluxes`).

@inline function AtmosphereModels.sedimentation_mass_fluxes(i, j, k, grid, advection, wᵗ, wˢ, q)
    F⁻ = AtmosphereModels.sedimentation_face_mass_fluxes(i, j, k,   grid, advection, wᵗ, wˢ, q)
    F⁺ = AtmosphereModels.sedimentation_face_mass_fluxes(i, j, k+1, grid, advection, wᵗ, wˢ, q)
    return F⁻, F⁺
end

# The pair `(F(wᵗ + wˢ), F(wᵗ))` through face k alone. The flux through a face is the same for
# the two cells that share it, so a loop over a column forms each once
# (`AtmosphereModels.add_sedimentation_content_column!`).
@inline function AtmosphereModels.sedimentation_face_mass_fluxes(i, j, k, grid, advection, wᵗ, wˢ, q)
    w = SumOfArrays{2}(wᵗ, wˢ)
    return (_advective_tracer_flux_z(i, j, k, grid, advection, w,  q),
            _advective_tracer_flux_z(i, j, k, grid, advection, wᵗ, q))
end

# Bounds-preserving WENO rescales its face reconstructions by the cached limiter of the cell
# each one draws on, so the fluxes of cell k are rebuilt from the same limited reconstructions
# `bounded_tracer_flux_divergence_z` forms its mass fluxes from: the latent heat stays with the
# mass at cloud and precipitation edges, where the limiter acts and the unlimited WENO fluxes
# would move heat the tracer tendency does not move.
@inline function AtmosphereModels.sedimentation_mass_fluxes(i, j, k, grid, advection::BoundsPreservingWENO, wᵗ, wˢ, q)
    w = SumOfArrays{2}(wᵗ, wˢ)
    c₋ᴸ, c₋ᴿ, c₊ᴸ, c₊ᴿ = bounded_face_reconstructions(i, j, k, grid, advection, q)
    F⁻ = (bounded_sedimentation_mass_flux(i, j, k,   grid, advection, w,  q, c₋ᴸ, c₋ᴿ),
          bounded_sedimentation_mass_flux(i, j, k,   grid, advection, wᵗ, q, c₋ᴸ, c₋ᴿ))
    F⁺ = (bounded_sedimentation_mass_flux(i, j, k+1, grid, advection, w,  q, c₊ᴸ, c₊ᴿ),
          bounded_sedimentation_mass_flux(i, j, k+1, grid, advection, wᵗ, q, c₊ᴸ, c₊ᴿ))
    return F⁻, F⁺
end

# Face k alone: its left state is limited by cell k − 1 and its right state by cell k, whichever
# of the two cells asks, so the pair equals the one `sedimentation_mass_fluxes` returns for the
# upper face of cell k − 1 and for the lower face of cell k. The humidity `q` and the limiter `θ`
# may be `AtmosphereModels.ColumnWindow`s around the face.
#
# An upwind flux multiplies the reconstruction on its downwind side by zero, so a side that
# neither velocity draws on is not reconstructed: where the condensate falls and the air sinks,
# which is most of a precipitating column, one WENO reconstruction serves both fluxes.
@inline function AtmosphereModels.sedimentation_face_mass_fluxes(i, j, k, grid, advection::BoundsPreservingWENO, wᵗ, wˢ, q,
                                                                 θ = advection.bounds.reconstruction_limiter)
    @inbounds Wₑ  = explicit_vertical_velocity(advection, grid, SumOfArrays{2}(wᵗ, wˢ))[i, j, k]
    @inbounds wᵗₑ = explicit_vertical_velocity(advection, grid, wᵗ)[i, j, k]

    cᴸ = zero(grid)
    cᴿ = zero(grid)

    if (Wₑ > 0) | (wᵗₑ > 0)
        cᴸ = biased_interpolate_zᶜᶜᶠ(i, j, k, grid, advection, LeftBias, q)
        cᴸ = rescaled_reconstruction(cᴸ, i, j, k-1, grid, θ, q)
    end

    if (Wₑ < 0) | (wᵗₑ < 0)
        cᴿ = biased_interpolate_zᶜᶜᶠ(i, j, k, grid, advection, RightBias, q)
        cᴿ = rescaled_reconstruction(cᴿ, i, j, k, grid, θ, q)
    end

    Az = Azᶜᶜᶠ(i, j, k, grid)
    return Az * upwind_biased_product(Wₑ, cᴸ, cᴿ), Az * upwind_biased_product(wᵗₑ, cᴸ, cᴿ)
end

# Face flux from the limited reconstructions `cᴸ`, `cᴿ`, with the explicit CFL scaling that
# `div_ρUc` applies under adaptive implicit vertical advection.
@inline function bounded_sedimentation_mass_flux(i, j, k, grid, advection, w, q, cᴸ, cᴿ)
    explicit_w = explicit_vertical_velocity(advection, grid, w)
    @inbounds wₑ = explicit_w[i, j, k]
    return Azᶜᶜᶠ(i, j, k, grid) * upwind_biased_product(wₑ, cᴸ, cᴿ)
end

# Reconstructions of `c` at the lower (`k`) and upper (`k + 1`) faces of cell (i, j, k), returned
# as `(c₋ᴸ, c₋ᴿ, c₊ᴸ, c₊ᴿ)`, each rescaled by the cached bounds-preserving limiter θ of the cell it
# draws on (k − 1, k, k and k + 1), exactly as `bounded_tracer_flux_divergence_z` forms its face
# states, so that the two cells sharing a face see the same limited flux through it and the
# latent heat moves with exactly the mass the tracer tendency moves. The limiter is refreshed by
# `update_advection!` before the tendencies that consume it (see `update_state!`).
@inline function bounded_face_reconstructions(i, j, k, grid, advection::BoundsPreservingWENO, c)
    θ = advection.bounds.reconstruction_limiter

    c₊ᴸ = biased_interpolate_zᶜᶜᶠ(i, j, k+1, grid, advection, LeftBias,  c)
    c₊ᴿ = biased_interpolate_zᶜᶜᶠ(i, j, k+1, grid, advection, RightBias, c)
    c₋ᴸ = biased_interpolate_zᶜᶜᶠ(i, j, k,   grid, advection, LeftBias,  c)
    c₋ᴿ = biased_interpolate_zᶜᶜᶠ(i, j, k,   grid, advection, RightBias, c)

    c₊ᴸ = rescaled_reconstruction(c₊ᴸ, i, j, k,   grid, θ, c)
    c₊ᴿ = rescaled_reconstruction(c₊ᴿ, i, j, k+1, grid, θ, c)
    c₋ᴸ = rescaled_reconstruction(c₋ᴸ, i, j, k-1, grid, θ, c)
    c₋ᴿ = rescaled_reconstruction(c₋ᴿ, i, j, k,   grid, θ, c)

    return c₋ᴸ, c₋ᴿ, c₊ᴸ, c₊ᴿ
end

#####
##### Advection-consistent surface flux
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the downward advective mass flux per unit area at the bottom face (`k = 1`)
for tracer `c` advected by vertical velocity `w` through density field `ρ`, using the
given `advection` scheme.

For an explicit scheme this evaluates the same face flux that `div_ρUc` uses at
the bottom boundary. For adaptive implicit vertical advection it returns the
instantaneous split-operator flux at the supplied tracer state; the step-integrated
implicit outflow depends on the post-solve tracer and must be accumulated separately.

For adaptive implicit vertical advection, the result includes both the CFL-scaled
high-order explicit flux and its first-order implicit remainder, evaluated at `c`.

Returns a positive value for downward (out-of-domain) flux.
"""
@inline function bottom_advective_tracer_flux(i, j, grid, advection, ρ, w, c)
    flux_Az = _advective_tracer_flux_z(i, j, 1, grid, advection, w, c)
    ρ_face = ℑzᵃᵃᶠ(i, j, 1, grid, ρ)
    explicit_flux = -ρ_face * flux_Az / Azᶜᶜᶠ(i, j, 1, grid)
    return explicit_flux + implicit_bottom_advective_tracer_flux(i, j, grid, advection, ρ_face, w, c)
end

@inline implicit_bottom_advective_tracer_flux(i, j, grid, advection, ρ_face, w, c) = 0

@inline function implicit_bottom_advective_tracer_flux(i, j, grid, advection::AIVA, ρ_face, w, c)
    scheme = vertical_scheme(advection)
    td = time_discretization(scheme)
    wⁱ = implicit_vertical_velocityᶜᶜᶠ(i, j, 1, grid, scheme, td, w)
    @inbounds c_above = c[i, j, 1]
    return -ρ_face * min(wⁱ, 0) * c_above
end

# Bounds-preserving WENO: the bottom face flux of cell 1 as `bounded_tracer_flux_divergence_z`
# forms it, from the reconstructions rescaled by the cached limiter of each donor cell.
@inline function bottom_advective_tracer_flux(i, j, grid, advection::BoundsPreservingWENO, ρ, w, c)
    c₋ᴸ, c₋ᴿ, _, _ = bounded_face_reconstructions(i, j, 1, grid, advection, c)
    explicit_w = explicit_vertical_velocity(advection, grid, w)
    @inbounds w⁻ = explicit_w[i, j, 1]
    ρ_face = ℑzᵃᵃᶠ(i, j, 1, grid, ρ)
    explicit_flux = -ρ_face * upwind_biased_product(w⁻, c₋ᴸ, c₋ᴿ)
    return explicit_flux + implicit_bottom_advective_tracer_flux(i, j, grid, advection, ρ_face, w, c)
end

#####
##### Precipitation flux through the bottom boundary
#####
#
# Scheme-independent implementation of `AtmosphereModels.bottom_precipitation_flux`: the
# bottom-face flux of every sedimenting condensate, each weighted by `mass_fraction` (all of it,
# or its ice part), summed inside one kernel function. It lives here rather than in
# `AtmosphereModels` because it builds on `bottom_advective_tracer_flux`, and
# `AtmosphereModels` is loaded before this module.
# Reusing the `SedimentingCondensate`s the model resolved once means the diagnostic can never
# disagree with the thermodynamic tendencies about which masses fall, with which humidity field
# and advection scheme. The tuple recursion keeps the kernel type-stable across condensates that
# carry different advection schemes.
@inline bottom_precipitation_flux_kernel(i, j, k, grid, condensates, ρ, wᵗ, mass_fraction) =
    sedimenting_bottom_flux(i, j, grid, condensates, ρ, wᵗ, mass_fraction)

@inline sedimenting_bottom_flux(i, j, grid, ::Tuple{}, ρ, wᵗ, mass_fraction) = zero(grid)

@inline function sedimenting_bottom_flux(i, j, grid, condensates, ρ, wᵗ, mass_fraction)
    condensate = first(condensates)
    w = SumOfArrays{2}(wᵗ, condensate.velocity)
    flux = bottom_advective_tracer_flux(i, j, grid, condensate.advection, ρ, w, condensate.specific_humidity)
    rest = sedimenting_bottom_flux(i, j, grid, Base.tail(condensates), ρ, wᵗ, mass_fraction)
    return mass_fraction(condensate) * flux + rest
end

@inline whole_mass(condensate) = 1
@inline ice_fraction(condensate) = 1 - condensate.liquid_fraction

# Any scheme that declares its sedimenting condensate through `sedimentation_velocity` and
# `condensate_liquid_fraction` gets the advection-consistent diagnostic for free; with nothing
# sedimenting (including `Nothing` microphysics) the sum is empty and the flux is zero. Schemes
# that move precipitation by internal means (such as `DCMIP2016KM`) override this method instead.
AtmosphereModels.bottom_precipitation_flux(model, microphysics) = sedimenting_bottom_flux_field(model, whole_mass)

# The ice part of the sedimenting condensates falls as frozen precipitation, whichever way a
# scheme moves its rain.
AtmosphereModels.bottom_precipitation_flux(model, microphysics, ::Val{:ice}) =
    sedimenting_bottom_flux_field(model, ice_fraction)

function sedimenting_bottom_flux_field(model, mass_fraction)
    operation = KernelFunctionOperation{Center, Center, Nothing}(bottom_precipitation_flux_kernel, model.grid,
                                                                 values(model.sedimentation),
                                                                 total_density(model.dynamics),
                                                                 transport_velocities(model).w,
                                                                 mass_fraction)
    return Field(operation)
end

end # module
