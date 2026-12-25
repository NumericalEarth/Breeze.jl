using ..Thermodynamics: Thermodynamics, mixture_gas_constant
using Breeze.RoundingTreatments: RoundToNearest, rounded_add, rounding_key

using Oceananigans: Center, Face, UpdateStateCallsite, TendencyCallsite, instantiated_location
using Oceananigans.Advection: update_advection!
using Oceananigans.BoundaryConditions: fill_halo_regions!, compute_x_bcs!, compute_y_bcs!, compute_z_bcs!,
                                       update_boundary_conditions!, _compute_z_bcs!, NotFluxBC,
                                       BoundaryCondition, Flux, Bottom, Top, explicit_flux
using Oceananigans.Grids: Flat, topology, TwoSided, Connected, flip_location
using Oceananigans.ImmersedBoundaries: mask_immersed_field!
using Oceananigans.Models: boundary_condition_args
using Oceananigans.OutputReaders: update_field_time_series!, extract_field_time_series
using Oceananigans.TimeSteppers: TimeSteppers, Clock
using Oceananigans.TurbulenceClosures: compute_closure_fields!
using Oceananigans.TurbulenceClosures.Smagorinskys: LagrangianAveragedDynamicSmagorinsky
using Oceananigans.Units: Time
using Oceananigans.Utils: launch!, KernelParameters, construct_regionally
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶠ, Az, V⁻¹

# Advance any `FieldTimeSeries` embedded in boundary conditions or forcings so that
# halo fill and tendency computation see the current time slice. Mirrors
# `Oceananigans.Models.update_model_field_time_series!(::OceananigansModels, ::Clock)`
# (`Models.jl:150`); `AtmosphereModel` is not in the `OceananigansModels` Union, so
# without this extension calls fall through to the no-op `::AbstractModel` fallback.
function Oceananigans.Models.update_model_field_time_series!(model::AtmosphereModel, clock::Clock)
    time = Time(clock.time)
    possible_fts = (fields(model), model.forcing)
    time_series_tuple = extract_field_time_series(possible_fts)
    for fts in time_series_tuple
        update_field_time_series!(fts, time)
    end
    return nothing
end

# `update_state!` is idempotent: it can be called any number of times and always
# leaves the model in the same consistent state (refreshed halos, diagnostics, and
# tendencies) for the prognostic fields it is given. It deliberately does *not* advance
# the operator-split microphysics update (`microphysics_model_update!`), which mutates
# prognostic fields by a full `Δt` and so must run exactly once per step — the
# time-steppers invoke it directly. (The tendency-interface microphysics still runs
# every RK stage as part of `compute_tendencies!`.)
TimeSteppers.update_state!(model::AtmosphereModel, callbacks=[]; compute_tendencies=true) =
    update_atmosphere_state!(update_radiation!, model, callbacks; compute_tendencies)

# `update_state!` after a step's first stage, which has already checked the radiation schedule
update_state_between_radiation_solves!(model, callbacks=[]; compute_tendencies=true) =
    update_atmosphere_state!(update_radiation_between_solves!, model, callbacks; compute_tendencies)

function update_atmosphere_state!(update_radiation_fluxes!, model, callbacks; compute_tendencies)
    fix_negative_moisture!(model)  # fix negative moisture from advection
    compute_total_density!(model)  # diagnose total air density ρ = ρᵈ + Σρˣ (no-op unless compressible)
    @apply_regionally tracer_density_to_specific!(model) # convert tracer density to specific tracer distribution

    Oceananigans.Models.update_model_field_time_series!(model, model.clock)

    # Synchronous: nothing completes an asynchronous fill here, so on a `Distributed` grid the halos
    # of every prognostic that is not filled again below (the tracers) would never be received.
    fill_prognostic_halo_regions!(model, boundary_condition_args(model)...)
    # Momentum is a prognostic field, filled just above, and so is the continuity density
    # unless it is a reference profile (anelastic dynamics).
    fill_density = !continuity_density_is_prognostic(model.dynamics)
    compute_auxiliary_variables!(model; fill_momentum = false, fill_density)
    update_boundary_conditions!(prognostic_fields(model), model)
    update_radiation_fluxes!(model.radiation, model)
    compute_forcings!(model)

    for callback in callbacks
        callback.callsite isa UpdateStateCallsite && callback(model)
    end

    # Refresh per-scheme advection state — the adaptive-implicit split time step and any
    # bounds-preserving limiter — before the tendencies that consume it.
    @apply_regionally update_advection!(model.advection, model)

    compute_tendencies && compute_tendencies!(model, callbacks)

    @apply_regionally tracer_specific_to_density!(model) # convert specific tracer distribution to tracer density

    return nothing
end

#####
##### Compute forcing-specific quantities (e.g., horizontal averages for subsidence)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute forcing-specific quantities needed before tendency calculation.
For example, [`SubsidenceForcing`](@ref Breeze.Forcings.SubsidenceForcing)
requires horizontal averages of the fields being advected.
"""
function compute_forcings!(model)
    for forcing in model.forcing
        compute_forcing!(forcing)
    end
    return nothing
end

# Tracer↔specific conversion uses the TOTAL air density (mass fractions qˣ = ρˣ/ρ), keeping the
# thermodynamics in mass fractions. For anelastic, `total_density === continuity_density`.
tracer_density_to_specific!(model) = tracer_density_to_specific!(model.tracers, total_density(model.dynamics))
tracer_specific_to_density!(model) = tracer_specific_to_density!(model.tracers, total_density(model.dynamics))

# Diagnose the total air density ρ = ρᵈ + Σρˣ. No-op unless the dynamics carries a distinct
# total-density field (CompressibleDynamics overrides this); anelastic aliases continuity_density.
compute_total_density!(model) = nothing

# Breeze's advection container is keyed by prognostic name rather than Oceananigans'
# `(momentum, tracers...)`, so pair each scheme with the specific field it reconstructs.
function Oceananigans.Advection.update_advection!(advection::NamedTuple, model::AtmosphereModel)
    fields = reconstructed_fields(model, advection)
    return update_each_advection!(values(advection), values(fields), model)
end

@inline update_each_advection!(::Tuple{}, ::Tuple{}, model) = nothing

@inline function update_each_advection!(schemes::Tuple, fields::Tuple, model)
    Oceananigans.Advection.update_advection!(first(schemes), model, first(fields))
    return update_each_advection!(Base.tail(schemes), Base.tail(fields), model)
end

# The specific field each scheme reconstructs, keyed like `advection`. `momentum` limits
# nothing; the rest name a scalar Breeze advects as a mass fraction.
@inline function reconstructed_fields(model, advection::NamedTuple{names}) where names
    everything = merge((; momentum = nothing), specific_closure_scalar_fields(model))
    return NamedTuple{names}(everything)
end

# The specific field of each closure scalar, in the order of `closure_scalar_names`. The tracers
# are specific only between `tracer_density_to_specific!` and `tracer_specific_to_density!`.
@inline function specific_closure_scalar_fields(model)
    θ = NamedTuple{(thermodynamic_density_name(model.formulation),)}((specific_thermodynamic_field(model.formulation),))
    q = NamedTuple{(moisture_prognostic_name(model.microphysics),)}((specific_prognostic_moisture(model),))
    micro = NamedTuple{prognostic_field_names(model.microphysics)}(
        map(name -> model.microphysical_fields[specific_field_name(name)],
            prognostic_field_names(model.microphysics)))
    return merge(θ, q, micro, model.tracers)
end

function tracer_density_to_specific!(tracers, density)
    # TODO: do all tracers a single kernel
    ρ = parent(density)
    for ρc in tracers
        parent(ρc) .= ifelse.(ρ .== 0, zero(eltype(ρ)), parent(ρc) ./ ρ)
    end
    return nothing
end

function tracer_specific_to_density!(tracers, density)
    # TODO: do all tracers a single kernel
    for c in tracers
        parent(c) .*= parent(density)
    end
    return nothing
end

#####
##### Velocity and momentum computation
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute velocities from momentum: `u = ρu / ρ` for each velocity component.

Set `fill_momentum = false` when the caller has just filled the halos of `model.momentum`
with `boundary_condition_args(model)` and has not written momentum since, and likewise
`fill_density = false` for the continuity density. Filling again would recompute identical
halo values (and, on distributed grids, repeat a blocking halo exchange per field).
"""
function compute_velocities!(model::AtmosphereModel; fill_momentum = true, fill_density = true)
    # Ensure halos are filled before velocity computation (not every caller is `update_state!`).
    # Thread clock and model fields so time-dependent boundary conditions
    # (e.g. continuous-callable or FieldTimeSeries Open BCs) on density/momentum
    # dispatch correctly; without them `getbc` falls through to a signature that
    # cannot evaluate the time argument. Note: velocities are still stale here
    # (recomputed just below), so momentum BCs with velocity `field_dependencies`
    # would see last-stage values.
    density = continuity_density(model.dynamics)
    fill_density && fill_halo_regions!(density, boundary_condition_args(model)...)
    fill_momentum && fill_horizontal_velocity_halos!(model.momentum, boundary_condition_args(model)...)

    @apply_regionally launch_compute_velocities!(model)

    fill_horizontal_velocity_halos!(model.velocities)

    # Where the halo fill interpolates, it leaves velocities that carry a different mass than the momentum
    compute_seam_face_velocities!(model.velocities, model.momentum, density, model.grid)

    return nothing
end

# Per-dim launch size from `Base.length(::Face, ::AbstractTopology, N)`:
# N+1 for Bounded (covers the boundary face), N for Periodic (halo refilled afterwards), N for Flat.
function launch_compute_velocities!(model)
    grid = model.grid
    arch = grid.architecture
    Nx, Ny, Nz = size(grid)
    TX, TY, TZ = topology(grid)
    launch!(arch, grid, KernelParameters(1:length(Face(), TX(), Nx),
                                         1:length(Face(), TY(), Ny),
                                         1:length(Face(), TZ(), Nz)),
            _compute_velocities!,
            model.velocities.u, model.velocities.v, model.velocities.w,
            model.momentum.ρu,   model.momentum.ρv,   model.momentum.ρw,
            grid, model.dynamics)

    map(mask_immersed_field!, values(model.velocities))

    return nothing
end

function compute_momentum_tendencies!(model::AtmosphereModel, model_fields)
    grid = model.grid
    arch = grid.architecture
    Gρu = model.timestepper.Gⁿ.ρu
    Gρv = model.timestepper.Gⁿ.ρv
    Gρw = model.timestepper.Gⁿ.ρw

    momentum = advecting_momentum(model)
    dynamics = slow_dynamics(model.timestepper, model.dynamics)
    advection = prepare_momentum_advection(model.advection.momentum, grid, model, momentum, dynamics)
    ρ = continuity_density(model.dynamics)

    momentum_args = (
        model.velocities,
        model.closure,
        model.closure_fields,
        momentum,
        model.coriolis,
        model.clock,
        model_fields)

    u_args = tuple(ρ, advection.u, momentum_args..., model.forcing.ρu, dynamics)
    v_args = tuple(ρ, advection.v, momentum_args..., model.forcing.ρv, dynamics)

    # Extra arguments for vertical velocity are required to compute buoyancy
    w_args = tuple(ρ, advection.w, momentum_args..., model.forcing.ρw,
                   dynamics,
                   model.formulation,
                   model.temperature,
                   specific_prognostic_moisture(model),
                   model.microphysics,
                   model.microphysical_fields,
                   model.thermodynamic_constants)

    u_parameters, v_parameters = horizontal_momentum_tendency_kernel_parameters(model)
    launch!(arch, grid, u_parameters, compute_x_momentum_tendency!, Gρu, grid, u_args)
    launch!(arch, grid, v_parameters, compute_y_momentum_tendency!, Gρv, grid, v_args)
    compute_vertical_momentum_tendency!(model, Gρw, w_args)

    return nothing
end

# The advection schemes that the tendency kernels receive: of the components of momentum, of a scalar with specific
# values `c`, density `ρ` and velocities `U`, and of the thermodynamic density.
prepare_momentum_advection(scheme, grid, model, momentum, dynamics) = (u=scheme, v=scheme, w=scheme)
prepare_scalar_advection(scheme, grid, ρ, U, c) = scheme
prepare_thermodynamic_advection(scheme, grid, dynamics, ρ, U, c) = prepare_scalar_advection(scheme, grid, ρ, U, c)

# The advection schemes that the kernels of the moisture, microphysical and tracer tendencies receive, by name.
prepare_scalar_advections(kernel, model, velocities, scalars) = model.advection

# The arguments of `scalar_tendency` with the scheme prepared for its transport.
function with_prepared_advection(grid, args)
    c, _, name, _, advection, dynamics, _, _, _, velocities, microphysics, microphysical_fields = args
    U = sum_of_velocities(velocities, microphysical_velocities(microphysics, microphysical_fields, name))
    return Base.setindex(args, prepare_scalar_advection(advection, grid, total_density(dynamics), U, c), 5)
end

# Kernel parameters for the `Gρu` and `Gρv` launches. Dynamics whose kernels read `Gρu` and `Gρv`
# one face past the interior extend this to return `tendency_kernel_parameters`.
horizontal_momentum_tendency_kernel_parameters(model) = (:xyz, :xyz)

# Dynamics whose tendency kernels reach further than the advection scheme and closure check for
# a large enough halo here, once the dynamics is materialized.
validate_dynamics_halo(dynamics, grid, momentum_advection, closure) = nothing

# Face-located tendencies are also computed at face N + 1 where the right side of a dimension is a
# seam with a neighboring rank (`Connected`). Computing that face locally avoids exchanging it.
# On a periodic dimension face N + 1 is the image of face 1 and is filled as a halo instead,
# which needs no extra halo cell.
extended_tendency_faces(::TwoSided{<:Any, Connected}) = 1
extended_tendency_faces(topo) = 0

tendency_range(::Face, topo, N) = 1:N+extended_tendency_faces(topo)
tendency_range(ℓ, topo, N) = 1:N

# `KernelParameters` for a tendency at `(ℓx, ℓy, Center())` that also cover face N + 1 in each
# horizontal dimension whose right side is a seam between ranks.
function tendency_kernel_parameters(grid, ℓx, ℓy)
    Nx, Ny, Nz = size(grid)
    TX, TY, _ = topology(grid)
    return KernelParameters(tendency_range(ℓx, TX(), Nx),
                            tendency_range(ℓy, TY(), Ny),
                            1:Nz)
end

# Compute the vertical-momentum tendency `Gρw`. Extendable so that dynamics can omit vertical-velocity
# stepping — the anelastic single-column mode overrides this to hold `Gρw ≡ 0` (`w ≡ 0`), since the
# anelastic mass constraint with rigid boundaries forces no resolved vertical velocity in a column.
function compute_vertical_momentum_tendency!(model::AtmosphereModel, Gρw, w_args)
    grid = model.grid
    launch!(grid.architecture, grid, :xyz, compute_z_momentum_tendency!, Gρw, grid, w_args)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute auxiliary model variables:

- velocities from momentum and density (eg ``u = ρu / ρ``)

- thermodynamic variables from the prognostic thermodynamic state,
    * temperature ``T``, possibly involving saturation adjustment
    * specific thermodynamic variable (``s = ρs / ρ`` or ``θ = ρθ / ρ``)
    * moisture mass fraction ``qᵗ = ρqᵗ / ρ``
"""
function compute_auxiliary_variables!(model; fill_momentum = true, fill_density = true)
    # Compute velocities from momentum (skip for kinematic dynamics with prescribed velocities)
    compute_velocities!(model; fill_momentum, fill_density)

    # Dispatch on thermodynamic formulation type
    compute_auxiliary_thermodynamic_variables!(model)

    # Dispatch on dynamics type (computes pressure for compressible dynamics)
    compute_auxiliary_dynamics_variables!(model)

    # Compute diffusivities. Oceananigans has no `compute_closure_fields!` for a bare array of
    # field-less closures (a per-column ensemble of e.g. `VerticalScalarDiffusivity`, for which
    # `closure_fields === nothing`); there is nothing to compute or fill, so skip it. Field-carrying
    # closure arrays (e.g. CATKE) have non-`nothing` closure fields and are handled as usual.
    if !(model.closure isa AbstractArray && isnothing(model.closure_fields))
        # Oceananigans closures launch on `model.grid`, so a multi-region model computes them region by region
        compute_closure_fields_by_region!(model.closure_fields, model.closure, model)
        # The local fill imposes the boundary conditions of the closure fields and the periodic
        # images within a rank. Nothing is exchanged between ranks: the halo cells the tendencies
        # read have just been computed.
        fill_halo_regions!(model.closure_fields; only_local_halos=true)
    end

    # TODO: should we mask the auxiliary variables? They can also be masked in the kernel

    return nothing
end

#####
##### Closure fields, computed one cell into the horizontal halos
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the kernel parameters over which the fields of `closure` are computed on `grid`: the
interior plus one cell into the halo in every horizontal direction that is not `Flat`.
The fallback `:xyz` (the interior alone) applies to closures whose fields cannot be computed
from the halos of the model state.
"""
function closure_fields_kernel_parameters(grid, closure)
    Nx, Ny, Nz = size(grid)
    TX, TY, _ = topology(grid)
    ii = TX === Flat ? (1:Nx) : (0:Nx+1)
    jj = TY === Flat ? (1:Ny) : (0:Ny+1)
    return KernelParameters(ii, jj, 1:Nz)
end

# An array of closures (a per-column ensemble) is indexed by column, and has no halo columns.
closure_fields_kernel_parameters(grid, ::AbstractArray) = :xyz

# The Lagrangian-averaged coefficient is advanced in the interior by `step_closure_prognostics!`,
# from its own previous values, so that its halos hold nothing a viscosity could be computed from.
# TODO: on a `Distributed` grid this closure is wrong next to a rank boundary, in Oceananigans too:
# `𝒥ᴸᴹ` and `𝒥ᴹᴹ` are time-stepped state whose halos must be exchanged after each update, as must
# those of `Σ` and `Σ̄`, which Oceananigans fills with `only_local_halos=true` before filtering them.
closure_fields_kernel_parameters(grid, ::LagrangianAveragedDynamicSmagorinsky) = :xyz

compute_extended_closure_fields!(closure_fields, closure, model) =
    compute_closure_fields!(closure_fields, closure, model;
                            parameters = closure_fields_kernel_parameters(model.grid, closure))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the fields of `closure` of the whole `model`, region by region on a multi-region grid. A closure whose
fields need a halo fill between two of their kernels extends this function, because a halo fill acts on the
whole field of a multi-region grid and cannot be part of a regional launch.
"""
function compute_closure_fields_by_region!(closure_fields, closure, model)
    @apply_regionally compute_extended_closure_fields!(closure_fields, closure, model)
    return nothing
end

# Each closure of a tuple over its own region
compute_extended_closure_fields!(::Tuple{}, ::Tuple{}, model) = nothing

function compute_extended_closure_fields!(closure_fields::Tuple, closures::Tuple, model)
    compute_extended_closure_fields!(first(closure_fields), first(closures), model)
    compute_extended_closure_fields!(Base.tail(closure_fields), Base.tail(closures), model)
    return nothing
end

function compute_auxiliary_thermodynamic_variables!(model::AtmosphereModel)
    grid = model.grid
    arch = grid.architecture

    @apply_regionally launch!(arch, grid, :xyz,
                              _compute_auxiliary_thermodynamic_variables!,
                              model.temperature,
                              specific_prognostic_moisture(model),
                              model.formulation,
                              model.dynamics,
                              grid,
                              model.thermodynamic_constants,
                              model.microphysics,
                              model.microphysical_fields,
                              model.moisture_density)

    fill_auxiliary_thermodynamic_halos!(model, model.dynamics, grid)

    return nothing
end

function fill_auxiliary_thermodynamic_halos!(model, dynamics, grid)
    fill_halo_regions!(model.temperature)
    fill_halo_regions!(model.microphysical_fields, boundary_condition_args(model)...)
    fill_halo_regions!(model.formulation)
    return nothing
end

@kernel function _compute_velocities!(u, v, w, ρu, ρv, ρw, grid, dynamics)
    i, j, k = @index(Global, NTuple)
    ρ = continuity_density(dynamics)
    @inbounds u[i, j, k] = ρu[i, j, k] / ℑxᶠᵃᵃ(i, j, k, grid, ρ)
    @inbounds v[i, j, k] = ρv[i, j, k] / ℑyᵃᶠᵃ(i, j, k, grid, ρ)
    @inbounds w[i, j, k] = ρw[i, j, k] / ℑzᵃᵃᶠ(i, j, k, grid, ρ)
end

@kernel function _compute_auxiliary_thermodynamic_variables!(temperature,
                                                             specific_prognostic_moisture,
                                                             formulation,
                                                             dynamics,
                                                             grid,
                                                             constants,
                                                             microphysics,
                                                             microphysical_fields,
                                                             moisture_density)
    i, j, k = @index(Global, NTuple)

    compute_auxiliary_thermodynamic_variables!(formulation, dynamics, i, j, k, grid)

    ρ_field = total_density(dynamics)  # total ρ → qᵛᵉ is a mass fraction (thermo unchanged)
    @inbounds begin
        ρ = ρ_field[i, j, k]
        ρqᵛᵉ = moisture_density[i, j, k]
        # qᵛᵉ: vapor specific humidity (non-equilibrium) or equilibrium moisture (saturation adjustment)
        qᵛᵉ = ρqᵛᵉ / ρ
        specific_prognostic_moisture[i, j, k] = qᵛᵉ
    end

    # Compute moisture fractions first (needed by diagnose_thermodynamic_state)
    q = grid_moisture_fractions(i, j, k, grid, microphysics, ρ, qᵛᵉ, microphysical_fields)

    𝒰₀ = diagnose_thermodynamic_state(i, j, k, grid, formulation, dynamics, q)

    # Adjust the thermodynamic state if using a microphysics scheme
    # that invokes saturation adjustment
    μ = extract_microphysical_prognostics(i, j, k, microphysics, microphysical_fields)
    𝒰₁ = maybe_adjust_thermodynamic_state(𝒰₀, microphysics, qᵛᵉ, constants, μ, ρ)

    update_microphysical_fields!(microphysical_fields, i, j, k, grid,
                                 microphysics, ρ, 𝒰₁, constants)

    T = Thermodynamics.temperature(𝒰₁, constants)
    @inbounds temperature[i, j, k] = T
end

function compute_tendencies!(model::AtmosphereModel, callbacks=[])
    @apply_regionally launch_compute_tendencies!(model)

    for callback in callbacks
        callback.callsite isa TendencyCallsite && callback(model)
    end

    return nothing
end

# The tendency kernels, launched region by region; the callbacks run once on the whole model.
function launch_compute_tendencies!(model)
    grid = model.grid
    arch = grid.architecture

    model_fields = fields(model)

    # The sedimentation velocities the scalar kernels below read are established by
    # `update_microphysical_auxiliaries!` in `compute_auxiliary_variables!`, so they are
    # already current for this stage — and, unlike a tendency-time refresh, they stay
    # current after an `update_state!` that skips tendency computation.

    #####
    ##### Momentum tendencies (skip for kinematic dynamics)
    #####

    compute_momentum_tendencies!(model, model_fields)

    advecting_velocities = transport_velocities(model)

    #####
    ##### Thermodynamic density tendency (dispatches on thermodynamic formulation type)
    #####

    # The thermodynamic variable may advect with its own velocities, but its condensate
    # sedimentation term pairs with the moisture and tracer tendencies below, so it reads theirs.
    compute_thermodynamic_tendency!(model,
                                    scalar_tendency_arguments(model, model_fields, thermodynamic_transport_velocities(model)),
                                    advecting_velocities.w)

    #####
    ##### Moisture, microphysical and tracer density tendencies, with the microphysical sources
    #####

    # A time stepper may rebuild these after its acoustic loop instead (see
    # `scalar_tendencies_in_update_state`), in which case the build here is skipped.
    scalar_tendencies_in_update_state(model.timestepper) &&
        compute_scalar_tendencies!(model, model_fields, advecting_velocities, compute_scalar_tendency!)

    #####
    ##### Dynamics-specific tendencies (e.g., density for compressible dynamics)
    #####

    compute_dynamics_tendency!(model)

    return nothing
end

# Whether `compute_tendencies!` builds the moisture, microphysical and tracer tendencies. A time
# stepper that rebuilds them after its acoustic substep loop returns `false`.
scalar_tendencies_in_update_state(timestepper) = true

# Arguments common to the thermodynamic, moisture, microphysical and tracer density tendencies,
# given the advecting velocities (contravariant for terrain-following grids).
scalar_tendency_arguments(model, model_fields, advecting_velocities) = (
    model.dynamics,
    model.formulation,
    model.thermodynamic_constants,
    specific_prognostic_moisture(model),
    advecting_velocities,
    model.microphysics,
    model.microphysical_fields,
    model.closure,
    model.closure_fields,
    model.clock,
    model_fields)

# Build the moisture, microphysical and tracer tendencies into `Gⁿ` with `kernel`, then add the
# microphysical sources. The tracers hold their specific values here, as in `update_state!`.
function compute_scalar_tendencies!(model, model_fields, advecting_velocities, kernel)
    grid = model.grid
    arch = grid.architecture
    moist_name = moisture_prognostic_name(model.microphysics)
    scalars = specific_scalar_fields(model)
    moisture = NamedTuple{(moist_name,)}((specific_prognostic_moisture(model),))
    advection = prepare_scalar_advections(kernel, model, advecting_velocities, merge(moisture, scalars))
    common_args = scalar_tendency_arguments(model, model_fields, advecting_velocities)

    #####
    ##### Moisture density tendency
    #####

    ρq_args = (
        specific_prognostic_moisture(model),
        Val(2),
        Val(moist_name),
        model.forcing[moist_name],
        advection[moist_name],
        common_args...)

    Gρqᵛᵉ = getproperty(model.timestepper.Gⁿ, moist_name)
    launch_scalar_tendency!(kernel, arch, grid, Val(moist_name), Gρqᵛᵉ, ρq_args)

    #####
    ##### Tracer density tendencies
    #####

    # Pass specific (per-mass) fields for scalar advection: div_ρUc computes ∇·(ρ₀uq),
    # so passing density-weighted ρ₀q would double-count ρ₀.
    foreach_name(keys(scalars)) do name_val
        name = unval(name_val)

        scalar_args = (
            scalars[name],
            Val(name_position(name, keys(scalars)) + 2),
            name_val,
            model.forcing[name],
            advection[name],
            common_args...)

        Gρc = getproperty(model.timestepper.Gⁿ, name)
        launch_scalar_tendency!(kernel, arch, grid, name_val, Gρc, scalar_args)
    end

    #####
    ##### Fused microphysics tendencies (no-op by default; schemes opt in)
    #####

    compute_microphysical_tendencies!(model)

    return nothing
end

# See dynamics_kernel_functions.jl
@kernel function compute_scalar_tendency!(Gc, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gc[i, j, k] = scalar_tendency(i, j, k, grid, args...)
end

# The same tendency, added to what `Gc` already holds (sources built before an acoustic loop).
@kernel function add_scalar_tendency!(Gc, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gc[i, j, k] += scalar_tendency(i, j, k, grid, args...)
end

# The specific (per-mass) fields of the microphysical prognostics and the tracers, keyed by
# their prognostic (density) names. The tracers are specific only inside `update_state!` and
# the time steppers' post-loop scalar tendency build (`tracer_density_to_specific!`).
function specific_scalar_fields(model)
    density_names = prognostic_field_names(model.microphysics)
    specific_names = map(specific_field_name, density_names)
    specific_fields = map(name -> model.microphysical_fields[name], specific_names)
    microphysical_scalars = NamedTuple{density_names}(specific_fields)
    return merge(microphysical_scalars, model.tracers)
end

# Build one scalar's tendency `Gc` with `kernel`, a kernel function writing `Gc` alone or a
# `SplitScalarTendencies` (below). `name` is the scalar's name as a `Val`.
launch_scalar_tendency!(kernel, arch, grid, name, Gc, args) =
    launch!(arch, grid, :xyz, kernel, Gc, grid, with_prepared_advection(grid, args))

# Adds the non-advective part of each scalar's tendency to `Gⁿ` and assigns the advective part to
# `advective_tendencies[name]`, each evaluated once. A scalar with no entry there gets the
# non-advective part alone: whoever builds with the split evaluates its advective part later.
struct SplitScalarTendencies{C}
    advective_tendencies :: C
end

advective_tendency_storage(split::SplitScalarTendencies, ::Val{name}) where name = get(split.advective_tendencies, name, nothing)

launch_scalar_tendency!(split::SplitScalarTendencies, arch, grid, name, Gc, args) =
    launch_split_scalar_tendency!(advective_tendency_storage(split, name), arch, grid, Gc, args)

launch_split_scalar_tendency!(C, arch, grid, Gc, args) =
    launch!(arch, grid, :xyz, add_split_scalar_tendency!, Gc, C, grid, with_prepared_advection(grid, args))

launch_split_scalar_tendency!(::Nothing, arch, grid, Gc, args) =
    launch!(arch, grid, :xyz, add_nonadvective_scalar_tendency!, Gc, grid, args)

@kernel function add_split_scalar_tendency!(Gc, C, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        C[i, j, k] = scalar_advective_tendency(i, j, k, grid, args...)
        Gc[i, j, k] += nonadvective_scalar_tendency(i, j, k, grid, args...)
    end
end

@kernel function add_nonadvective_scalar_tendency!(Gc, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gc[i, j, k] += nonadvective_scalar_tendency(i, j, k, grid, args...)
end

# Note: compute_static_energy_tendency! and compute_potential_temperature_tendency!
# are now defined in their respective formulation submodules

@kernel function compute_x_momentum_tendency!(Gρu, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρu[i, j, k] = x_momentum_tendency(i, j, k, grid, args...)
end

@kernel function compute_y_momentum_tendency!(Gρv, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρv[i, j, k] = y_momentum_tendency(i, j, k, grid, args...)
end

@kernel function compute_z_momentum_tendency!(Gρw, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρw[i, j, k] = z_momentum_tendency(i, j, k, grid, args...)
end

#####
##### Deferred vertical boundary flux tendencies for split-explicit implicit solves
#####

"""
$(TYPEDEF)

Container holding a prognostic field's stage-entry `bottom` and `top` vertical flux
boundary-condition decomposition into explicit source tendencies (`bottom_explicit`,
`top_explicit`) and implicit specific-variable damping coefficients (`bottom_damping`,
`top_damping`). Prescribed and filtered fluxes enter the slow tendencies before stage assembly.
The wall source of a Robin condition enters the column solve with its damping. Each slot is either
a 2D `Field{LX, LY, Nothing}` when active on that side, or `nothing`. For equilibrium
moisture the saturation slots retain the uncapped exchange coefficients and saturation
vapor density while the two boundary rows switch between clear and cloudy air.
"""
struct VerticalBoundaryFluxTendency{BE, TE, BD, TD, BS, TS}
    bottom_explicit :: BE
    top_explicit :: TE
    bottom_damping :: BD
    top_damping :: TD
    bottom_saturation :: BS
    top_saturation :: TS
end

Adapt.adapt_structure(to, f::VerticalBoundaryFluxTendency) =
    VerticalBoundaryFluxTendency(adapt(to, f.bottom_explicit),
                                 adapt(to, f.top_explicit),
                                 adapt(to, f.bottom_damping),
                                 adapt(to, f.top_damping),
                                 adapt(to, f.bottom_saturation),
                                 adapt(to, f.top_saturation))

@regional VerticalBoundaryFluxTendency

# The deferred fluxes of the field `name`: none for a field whose fluxes are not deferred.
deferred_field_fluxes(deferred, name) =
    get(deferred, name, VerticalBoundaryFluxTendency(nothing, nothing, nothing, nothing, nothing, nothing))

# The split of a deferred vertical flux follows Oceananigans' implicit-explicit flux interface
# (`explicit_flux` and `implicit_flux_coefficient` in Oceananigans.BoundaryConditions), with the
# same names and signs: `J ≈ Fₑ + λ ψᵦ`, where a top flux enters the tendency as `-J/Δz` and a
# bottom flux as `+J/Δz`, so that `λ ≥ 0` on the top and `λ ≤ 0` on the bottom is dissipative.
# The one difference is what `λ` multiplies. Oceananigans' `λ` multiplies the boundary-cell
# value `φᵦ` of the field being solved for, which here is a density `ρ ψ`. A coefficient of
# `ρ ψ` would freeze the density of the state the split was evaluated at into the implicit flux,
# and the acoustic loop changes that density before the solve: the flux of `θ` would be off by
# `λ θ δρ/ρ`, which is not small next to `λ (θ - θˢ)`. So `λ` here is the coefficient of the
# specific value `ψᵦ = φᵦ / ρ`, and the tridiagonal row divides by the live staggered density,
# as the diffusion rows of `DensityWeightedImplicitOperator` do.
#
# A flux boundary condition with Oceananigans' `IMEXTimeDiscretization` (including its default
# Patankar split) keeps Oceananigans' meaning: its `explicit_flux` goes into the slow tendency and its `λ`
# enters the diagonal through Oceananigans' `boundary_flux_diagonal`, so it has no specific part.
has_explicit_flux(bc) = false
has_explicit_flux(::BoundaryCondition{<:Flux}) = true
has_explicit_flux(::BoundaryCondition{<:Flux, Nothing}) = false
has_specific_implicit_flux_coefficient(bc) = false

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `(Fₑ, λ)`, the split `J ≈ Fₑ + λ ψᵦ` of the flux of the boundary condition `bc` on the
`boundary` (`Bottom()` or `Top()`) into an explicit flux `Fₑ` and a part that is linear in the
specific boundary-cell value `ψᵦ = c / ρ` of the prognostic density `c`. A boundary condition
that knows its split extends this method together with `has_explicit_flux` and
`has_specific_implicit_flux_coefficient`; any other flux is explicit.
"""
@inline specific_flux_split(bc, boundary, i, j, k, grid, c, args...) = (zero(grid), zero(grid))

# Strict specificity chain (Any -> BoundaryCondition{<:Flux} -> BoundaryCondition{<:Flux, Nothing})
# avoids ambiguities with Oceananigans' NotFluxBC, which already includes BoundaryCondition{<:Flux, Nothing}.
@inline specific_flux_split(bc::BoundaryCondition{<:Flux, Nothing}, boundary, i, j, k, grid, c, args...) =
    (zero(grid), zero(grid))
@inline specific_flux_split(bc::BoundaryCondition{<:Flux}, boundary, i, j, k, grid, c, args...) =
    (explicit_flux(bc, boundary, i, j, k, grid, c, args...), zero(grid))

# Whether the `side` (`:bottom` or `:top`) boundary condition of `field` satisfies `predicate`: on
# any region, since the regions of a multi-region field share one storage layout.
side_boundary_condition_satisfies(predicate, field::Field, side::Symbol) =
    predicate(getproperty(field.boundary_conditions, side))
side_boundary_condition_satisfies(predicate, field::MultiRegionField, side::Symbol) =
    any(construct_regionally(side_boundary_condition_satisfies, predicate, field, side).regional_objects)

side_flux_storage(predicate, grid, field::Field{LX, LY}, side) where {LX, LY} =
    side_boundary_condition_satisfies(predicate, field, side) ? Field{LX, LY, Nothing}(grid) : nothing

# Saturation adjustment evolves total equilibrium water. Retain both branches of the
# vapor exchange law only on walls where that field has a bulk transfer coefficient.
function saturation_storage(grid, name, damping)
    (name === :ρqᵉ && !isnothing(damping)) || return nothing
    wall_field() = Field{Center, Center, Nothing}(grid)
    return (source=wall_field(), damping=wall_field(), vapor_density=wall_field())
end

function field_vertical_boundary_flux_storage(grid, field::Field{<:Any, <:Any, Center}, name=nothing)
    bottom = side_flux_storage(has_specific_implicit_flux_coefficient, grid, field, :bottom)
    top = side_flux_storage(has_specific_implicit_flux_coefficient, grid, field, :top)
    return VerticalBoundaryFluxTendency(side_flux_storage(has_explicit_flux, grid, field, :bottom),
                                        side_flux_storage(has_explicit_flux, grid, field, :top),
                                        bottom, top, saturation_storage(grid, name, bottom),
                                        saturation_storage(grid, name, top))
end

function vertical_boundary_flux_storage(grid, fields::NamedTuple{names}) where names
    isempty(fields) && return nothing
    return NamedTuple{names}(map(name -> field_vertical_boundary_flux_storage(grid, fields[name], name), names))
end

# Extended in `TimeSteppers` for `AcousticTimeStepper`.
deferred_vertical_boundary_fluxes(timestepper) = nothing

@inline vertical_flux_bc_target(Gⁿ, ::Nothing, ::Val{name}) where name = Gⁿ[name]
@inline vertical_flux_bc_target(Gⁿ, deferred::NamedTuple, ::Val{name}) where name = get(deferred, name, Gⁿ[name])

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply boundary conditions by adding flux divergences to the right-hand-side.
When the time stepper carries deferred vertical boundary fluxes (for `z`-`Center`
variables whose interior vertical diffusion is solved implicitly after the acoustic loop),
evaluate their stage-entry `bottom` and `top` flux decomposition into the 2D cache instead
of `Gⁿ`. The stage then adds prescribed and filtered fluxes to `Gⁿ` before assembling
its forcing. Implicit bulk fluxes freeze their transfer velocity `γ⁻` and wall value
`ψˢ⁻` at stage entry and damp the specific variable in the column solve, giving
`±γ⁻(ψ⁺ - ψˢ⁻)`. For equilibrium moisture, `ψ⁺` is the vapor part of the solved
moisture. Oceananigans IMEX coefficients act directly on the prognostic density.
"""
TimeSteppers.compute_flux_bc_tendencies!(model::AtmosphereModel) =
    @apply_regionally launch_compute_flux_bc_tendencies!(model)

function launch_compute_flux_bc_tendencies!(model)
    arch = model.architecture

    # Compute boundary flux contributions
    prognostic_model_fields = prognostic_fields(model)
    args = (arch, boundary_condition_args(model)...)
    # The tendencies are looked up by position, unrolled with `ntuple` over a `Val` so that each
    # lookup is inferred; the launches then `map` over the tuples of fields together, because a
    # closure that looks up the fields by position is compiled for a run-time position.
    N = Val(length(prognostic_model_fields))
    names = keys(prognostic_model_fields)
    Gⁿ = model.timestepper.Gⁿ
    deferred = deferred_vertical_boundary_fluxes(model.timestepper)
    tendencies = ntuple(q -> Gⁿ[q], N)
    vertical_targets = ntuple(q -> vertical_flux_bc_target(Gⁿ, deferred, Val(names[q])), N)
    fields = values(prognostic_model_fields)

    # TODO: should we call tracer_density_to_specific!(model) here?
    map((G, u) -> compute_x_bcs!(G, u, args...), tendencies, fields)
    map((G, u) -> compute_y_bcs!(G, u, args...), tendencies, fields)
    map((target, u) -> compute_vertical_flux_bc!(target, u, model, args...), vertical_targets, fields)

    return nothing
end

compute_vertical_flux_bc!(Gc, c, model, arch, args...) =
    compute_tendency_range_z_bcs!(Gc, c, model, arch, args...)

function compute_vertical_flux_bc!(deferred::VerticalBoundaryFluxTendency, c, model, arch, args...)
    grid = model.grid
    loc = instantiated_location(c)
    bcs = c.boundary_conditions
    parameters = vertical_flux_parameters(model, grid, loc)
    compute_deferred_flux_split!(deferred.bottom_explicit, deferred.bottom_damping, deferred.bottom_saturation,
                                 Bottom(), model, arch, grid, parameters, loc, c, bcs.bottom, args...)
    compute_deferred_flux_split!(deferred.top_explicit, deferred.top_damping, deferred.top_saturation,
                                 Top(), model, arch, grid, parameters, loc, c, bcs.top, args...)
    return nothing
end

compute_deferred_flux_split!(::Nothing, ::Nothing, args...) = nothing

function compute_deferred_flux_split!(source, damping, saturation, boundary, model, arch, grid, parameters, loc, c, bc, args...)
    state = isnothing(saturation) ? nothing :
        (; equilibrium=saturation_adjusted_equilibrium(model.microphysics), constants=model.thermodynamic_constants,
           T=model.temperature, ρ=total_density(model.dynamics), q=specific_prognostic_moisture(model))
    launch!(arch, grid, parameters, _compute_deferred_flux_split!,
            source, damping, saturation, state, boundary, loc, grid, c, bc, Tuple(args))
    return nothing
end

@inline store_boundary_value!(::Nothing, i, j, value) = nothing
@inline store_boundary_value!(field, i, j, value) = @inbounds field[i, j, 1] = value

# A wall acts on min(qᵉ, q_sat). The row is affine on either side of saturation.
@inline function vapor_exchange_branch(b, Γ, q_sat, q)
    cloudy = q > q_sat
    return ifelse(cloudy, b - Γ * q_sat, b), ifelse(cloudy, zero(Γ), Γ)
end

@inline cache_saturation!(::Nothing, state, i, j, k, b, Γ) = (b, Γ)

@inline function cache_saturation!(cache, state, i, j, k, b, Γ)
    @inbounds begin
        q_sat = Thermodynamics.saturation_specific_humidity(state.T[i, j, k], state.ρ[i, j, k],
                                                            state.constants, state.equilibrium)
        cache.source[i, j, 1] = b
        cache.damping[i, j, 1] = Γ
        cache.vapor_density[i, j, 1] = state.ρ[i, j, k] * q_sat
        return vapor_exchange_branch(b, Γ, q_sat, state.q[i, j, k])
    end
end

@kernel function _compute_deferred_flux_split!(source, damping, saturation, state, boundary, loc, grid, c, bc, args)
    i, j = @index(Global, NTuple)
    b, Γ = flux_split_tendency(boundary, i, j, grid, loc, c, bc, args...)
    k = boundary isa Bottom ? 1 : grid.Nz
    b, Γ = cache_saturation!(saturation, state, i, j, k, b, Γ)
    store_boundary_value!(source, i, j, b)
    store_boundary_value!(damping, i, j, Γ)
end

@inline function flux_split_tendency(boundary::Bottom, i, j, grid, loc, c, bc, args...)
    LX, LY, LZ = loc
    Fₑ, λ = specific_flux_split(bc, boundary, i, j, 1, grid, c, args...)
    metric = Az(i, j, 1, grid, LX, LY, flip_location(LZ)) * V⁻¹(i, j, 1, grid, LX, LY, LZ)
    return Fₑ * metric, - λ * metric  # bottom flux: tendency +J/Δz, damping rate -λ/Δz
end

@inline function flux_split_tendency(boundary::Top, i, j, grid, loc, c, bc, args...)
    LX, LY, LZ = loc
    Nz = grid.Nz
    Fₑ, λ = specific_flux_split(bc, boundary, i, j, Nz, grid, c, args...)
    metric = Az(i, j, Nz + 1, grid, LX, LY, flip_location(LZ)) * V⁻¹(i, j, Nz, grid, LX, LY, LZ)
    return - Fₑ * metric, λ * metric  # top flux: tendency -J/Δz, damping rate +λ/Δz
end

# Start on the clear-air branch. Replacing Γ q by Γ min(q, q_sat) can only increase
# the solution of the monotone column system. Each changed row stays saturated, so at
# most one additional solve per vapor wall is needed, including in one-cell columns.
saturation_passes(::Nothing) = 0
saturation_passes(flux) = !isnothing(flux.bottom_saturation) + !isnothing(flux.top_saturation)

function update_vapor_exchange!(grid, flux, ϕ, ρ, prediction=nothing)
    update_vapor_wall!(grid, 1, flux.bottom_explicit, flux.bottom_damping, flux.bottom_saturation, ϕ, ρ, prediction)
    update_vapor_wall!(grid, grid.Nz, flux.top_explicit, flux.top_damping, flux.top_saturation, ϕ, ρ, prediction)
    return nothing
end

update_vapor_wall!(grid, k, b, Γ, ::Nothing, args...) = nothing

function update_vapor_wall!(grid, k, b, Γ, cache, ϕ, ρ, prediction)
    launch!(architecture(grid), grid, :xy, _select_vapor_branch!, grid, k, b, Γ, cache, ϕ, ρ, prediction)
    return nothing
end

@kernel function _select_vapor_branch!(grid, k, source, damping, cache, ϕ, ρ, prediction)
    i, j = @index(Global, NTuple)
    @inbounds begin
        b = cache.source[i, j, 1]
        Γ = cache.damping[i, j, 1]
        if !isnothing(ϕ)
            # At frozen temperature saturation fixes a vapor density. Both
            # humidities use the same carrier, including acoustic compression.
            mass = densityᶜᶜᶜ(i, j, k, grid, ρ)
            q_sat = safe_divide(cache.vapor_density[i, j, 1], mass, zero(grid))
            q = safe_divide(ϕ[i, j, k], mass, zero(grid))
            if !isnothing(prediction)
                q = predicted_specific_value(i, j, k, grid, prediction) + prediction.Δt * q
            end
            b, Γ = vapor_exchange_branch(b, Γ, q_sat, q)
        end
        source[i, j, 1] = b
        damping[i, j, 1] = Γ
    end
end

# Prescribed and filtered fluxes participate in the slow stage combination, pressure
# forcing and moisture budget. A Robin source stays in the column solve even when its
# local derivative vanishes in cloud. The solve can cross the saturation threshold.
add_explicit_vertical_fluxes!(model) =
    @apply_regionally add_explicit_vertical_fluxes!(model, deferred_vertical_boundary_fluxes(model.timestepper))

add_explicit_vertical_fluxes!(model, ::Nothing) = nothing

function add_explicit_vertical_fluxes!(model, deferred::NamedTuple)
    grid = model.grid
    foreach_name(keys(deferred)) do name_val
        name = unval(name_val)
        flux = getfield(deferred, name)
        G = getfield(model.timestepper.Gⁿ, name)
        parameters = vertical_flux_parameters(model, grid, instantiated_location(G))
        add_explicit_flux!(grid, parameters, G, flux.bottom_explicit, flux.bottom_damping, 1)
        add_explicit_flux!(grid, parameters, G, flux.top_explicit, flux.top_damping, grid.Nz)
    end
    return nothing
end

add_explicit_flux!(grid, parameters, G, ::Nothing, damping, k) = nothing

function add_explicit_flux!(grid, parameters, G, source, damping, k)
    isnothing(damping) || return nothing
    launch!(architecture(grid), grid, parameters, _add_explicit_flux!, G, source, k)
    return nothing
end

@kernel function _add_explicit_flux!(G, source, k)
    i, j = @index(Global, NTuple)
    @inbounds G[i, j, k] += source[i, j, 1]
end

# The scalar and acoustic solves each request only their own fields. Both callers already
# run regionally. Separate rounding streams distinguish the two walls in a one-cell column
# and distinguish the wall update from scalar advection and acoustic recovery.
apply_deferred_vertical_boundary_fluxes!(::Nothing, args...) = nothing

@inline function apply_deferred_vertical_boundary_fluxes!(deferred::NamedTuple{deferred_names}, prognostic,
                                                          target_names::Tuple, grid, Δt,
                                                          rounding=RoundToNearest(), clock=nothing) where deferred_names
    foreach_name(target_names) do name_val
        name = unval(name_val)
        if name in deferred_names
            flux = getfield(deferred, name)
            ϕ = getfield(prognostic, name)
            index = 0x4000 + 2 * name_position(name, deferred_names)
            apply_wall_source!(grid, ϕ, flux.bottom_explicit, flux.bottom_damping, 1, Δt, rounding, clock, index)
            apply_wall_source!(grid, ϕ, flux.top_explicit, flux.top_damping, grid.Nz, Δt, rounding, clock, index+1)
        end
    end
    return nothing
end

function apply_wall_source!(grid, ϕ, source, damping, k, Δt, rounding, clock, index)
    (isnothing(source) || isnothing(damping)) && return nothing
    key = isnothing(clock) ? UInt32(0) : rounding_key(rounding, clock.iteration, clock.stage, index)
    launch!(architecture(grid), grid, :xy, _apply_wall_source!, ϕ, source, k, Δt, rounding, key)
    return nothing
end

@kernel function _apply_wall_source!(ϕ, source, k, Δt, rounding, key)
    i, j = @index(Global, NTuple)
    @inbounds begin
        δ = Δt * source[i, j, 1]
        ϕ[i, j, k] = rounded_add(rounding, ϕ[i, j, k], δ, i, j, k, key)
    end
end

# `compute_z_bcs!` covers the interior columns 1:N. Dynamics that compute horizontal momentum
# tendencies at face N + 1 on a rank whose right side is a seam (`horizontal_momentum_tendency_kernel_parameters`)
# need the bottom and top fluxes of that face too, so the flux boundary conditions cover the same range.
function vertical_flux_parameters(model, grid, loc)
    horizontal_momentum_tendency_kernel_parameters(model) == (:xyz, :xyz) && return :xy
    Nx, Ny, _ = size(grid)
    TX, TY, _ = topology(grid)
    return KernelParameters(tendency_range(loc[1], TX(), Nx), tendency_range(loc[2], TY(), Ny))
end

function compute_tendency_range_z_bcs!(Gc, c, model, arch, args...)
    bcs = c.boundary_conditions
    if isnothing(Gc) || (bcs.bottom isa NotFluxBC && bcs.top isa NotFluxBC)
        return compute_z_bcs!(Gc, c, arch, args...)
    end

    grid = model.grid
    loc = instantiated_location(Gc)
    horizontal = vertical_flux_parameters(model, grid, loc)
    horizontal === :xy && return compute_z_bcs!(Gc, c, arch, args...)
    launch!(arch, grid, horizontal, _compute_z_bcs!, Gc, loc, grid, c, bcs.bottom, bcs.top, Tuple(args))
    return nothing
end

#####
##### Closure tendencies
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Add a turbulence closure's own tendencies — the local sources of a prognostic the closure carries,
such as the shear and buoyancy production of turbulent kinetic energy — to the model's tendencies
`Gⁿ`. The time steppers call this at the start of every stage, after `compute_flux_bc_tendencies!`.
A no-op for closures that carry no prognostic.
"""
compute_closure_tendencies!(model) =
    compute_closure_tendencies!(model.timestepper.Gⁿ, model.closure_fields, model.closure, model)

compute_closure_tendencies!(Gⁿ, closure_fields, closure, model) = nothing

compute_closure_tendencies!(Gⁿ, ::Tuple{}, ::Tuple{}, model) = nothing

function compute_closure_tendencies!(Gⁿ, closure_fields::Tuple{F, Vararg},
                                     closures::Tuple{C, Vararg}, model) where {F, C}
    compute_closure_tendencies!(Gⁿ, first(closure_fields), first(closures), model)
    compute_closure_tendencies!(Gⁿ, Base.tail(closure_fields), Base.tail(closures), model)
    return nothing
end

compute_closure_tendencies!(Gⁿ, closure_fields::Tuple, closures::Tuple, model) =
    throw(ArgumentError("The numbers of closures and closure fields must match."))

#####
##### Closure work around the vertically implicit solves of a stage
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Hooks a closure may extend to act on the state around the vertically implicit solves of a
Runge–Kutta stage of length `Δt` (the stage's `α Δt`), so that what it adds is formed from the
state the solves produce:

* `closure_before_stage_combination!(closure_fields, closure, model, Δt, α)` — before the explicit
  update ``u = (1 - α) u⁰ + α (u + Δt G)`` of the stage, with the step's `Δt` and the stage's `α`.
  A multirate infinitesimal step passes the stage's `Δt` (its ``dᵢ Δt``) and a
  [`StageRecombination`](@ref) in place of `α`;
* `closure_before_implicit_solve!(closure_fields, closure, model, name)` — just before the solve of
  the prognostic `name` (after its explicit stage update);
* `closure_before_thermodynamic_solve!(closure_fields, closure, model, Δt)` — after the solves of
  momentum and every tracer, before the solve of the thermodynamic variable;
* `closure_after_implicit_solves!(closure_fields, closure, model, Δt)` — after every solve.

All are no-ops by default.
"""
closure_before_stage_combination!(closure_fields, closure, model, Δt, α) = nothing
closure_after_implicit_solves!(closure_fields, closure, model, Δt) = nothing
closure_before_thermodynamic_solve!(closure_fields, closure, model, Δt) = nothing
closure_before_implicit_solve!(closure_fields, closure, model, name) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether the closure asks for the vertically implicit solve of its prognostic `name` to follow the solve of the
thermodynamic variable, so that it can form, before that solve, what the solves of momentum, the tracers and the
thermodynamic variable converted. Time steppers for which [`closure_prognostics_solved_last`](@ref) holds honor it.
"""
solved_after_thermodynamic_variable(closure, name) = false

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether a stage of the time stepper of `model` solves momentum, then the tracers, then the thermodynamic variable,
and last the closure's prognostics for which [`solved_after_thermodynamic_variable`](@ref) holds, calling
`closure_before_implicit_solve!` just before each of these. `false` unless a time stepper says so.
"""
closure_prognostics_solved_last(model) = false

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether the closure asks for the vertically implicit solve of its prognostic `name` to come first in a stage, before
the solves of momentum and the tracers, so that their diffusivities can be those of the prognostic it solved. Time
steppers for which [`closure_prognostics_solved_first`](@ref) holds honor it.
"""
solved_before_other_variables(closure, name) = false

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether a stage of the time stepper of `model` makes the explicit update of every prognostic, then solves the
closure's prognostics for which [`solved_before_other_variables`](@ref) holds, calls
`closure_after_first_solves!(closure_fields, closure, model, Δt)`, and then solves momentum, the tracers and the
thermodynamic variable. `false` unless a time stepper says so.
"""
closure_prognostics_solved_first(model) = false

closure_after_first_solves!(closure_fields, closure, model, Δt) = nothing

"""
$(TYPEDEF)

How stage ``i`` of a multirate infinitesimal step recombines the states and the slow tendencies of
the stages before it. Without the fast tendency, the state its vertically implicit solves start
from is

```math
Vᵢ = Σⱼ₌₀^{i-1} wᵢⱼ Yⱼ + dᵢ Δt Σⱼ₌₁^{i} bᵢⱼ Sⱼ , \\qquad Y₀ = Uⁿ , \\quad Sⱼ = S(Yⱼ₋₁) ,
```

with ``wᵢⱼ = αᵢⱼ + γᵢⱼ`` for ``j ≥ 1``, ``wᵢ₀ = 1 - Σⱼ wᵢⱼ`` and ``bᵢⱼ = βᵢⱼ / dᵢ`` (``Σⱼ bᵢⱼ = 1``).
The weights of the states sum to one but need not be positive.

Fields
======

- `stage`, `stages`: ``i`` and the number of stages ``s``.
- `state_weights`: ``(wᵢ₀, …, wᵢ,ᵢ₋₁)``.
- `tendency_weights`: ``(bᵢ₁, …, bᵢᵢ)``.
- `step_start_state`: the prognostic fields of ``Uⁿ``.
- `storage`: what the closure keeps from stage to stage (see [`closure_stage_storage`](@ref)).
"""
struct StageRecombination{W, B, U, S}
    stage :: Int
    stages :: Int
    state_weights :: W
    tendency_weights :: B
    step_start_state :: U
    storage :: S
end

"""
$(TYPEDEF)

The [`StageRecombination`](@ref) of a stage that starts from the state ``Uⁿ`` of the step alone, with the slow
tendency of the stage before it alone (``wᵢ₀ = 1`` and ``bᵢᵢ = 1``, as in Wicker–Skamarock RK3). It recombines
nothing: the closure's exchange of the stage is its own, and the stage recombines no kinetic energy.

Fields
======

- `stage`, `stages`: ``i`` and the number of stages ``s``.
- `storage`: what the closure keeps from stage to stage (see [`closure_stage_storage`](@ref)).
"""
struct SingleStateRecombination{S}
    stage :: Int
    stages :: Int
    storage :: S
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

What a closure keeps from stage to stage of `timestepper` (see [`StageRecombination`](@ref)), or
`nothing` for a time stepper whose stages recombine nothing the closure accounts for.
"""
closure_stage_storage(timestepper) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The fields a closure with `closure_fields` keeps from stage to stage of a time stepper with
`stages` stages that recombines them (see [`StageRecombination`](@ref)). `nothing` by default.
"""
build_closure_stage_storage(closure_fields, closure, grid, stages) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `timestepper` holding the stage storage of the closure (see
[`build_closure_stage_storage`](@ref)). The time stepper is built before the closure fields, so
`AtmosphereModel` calls this once both exist. The default returns `timestepper` unchanged.
"""
materialize_closure_stage_storage(timestepper, closure_fields, closure, grid) = timestepper

#####
##### The hooks of a tuple of closures: each member's, in the order of the tuple
#####

for hook in (:closure_after_implicit_solves!, :closure_before_thermodynamic_solve!, :closure_before_implicit_solve!,
             :closure_after_first_solves!)
    @eval begin
        $hook(::Tuple{}, ::Tuple{}, model, argument) = nothing

        function $hook(closure_fields::Tuple, closures::Tuple, model, argument)
            $hook(first(closure_fields), first(closures), model, argument)
            $hook(Base.tail(closure_fields), Base.tail(closures), model, argument)
            return nothing
        end
    end
end

closure_before_stage_combination!(::Tuple{}, ::Tuple{}, model, Δt, α) = nothing

function closure_before_stage_combination!(closure_fields::Tuple, closures::Tuple, model, Δt, α)
    closure_before_stage_combination!(first(closure_fields), first(closures), model, Δt, member_recombination(α, first))
    closure_before_stage_combination!(Base.tail(closure_fields), Base.tail(closures), model, Δt, member_recombination(α, Base.tail))
    return nothing
end

# The recombination of the members of a tuple of closures: each with its own stage storage
member_recombination(α, part) = α
member_recombination(r::StageRecombination{<:Any, <:Any, <:Any, <:Tuple}, part) =
    StageRecombination(r.stage, r.stages, r.state_weights, r.tendency_weights, r.step_start_state, part(r.storage))
member_recombination(r::StageRecombination{<:Any, <:Any, <:Any, <:Tuple{}}, part) = r
member_recombination(r::SingleStateRecombination{<:Tuple}, part) = SingleStateRecombination(r.stage, r.stages, part(r.storage))
member_recombination(r::SingleStateRecombination{<:Tuple{}}, part) = r

solved_after_thermodynamic_variable(closures::Tuple, name) = any(closure -> solved_after_thermodynamic_variable(closure, name), closures)
solved_before_other_variables(closures::Tuple, name) = any(closure -> solved_before_other_variables(closure, name), closures)

build_closure_stage_storage(closure_fields::Tuple, closures::Tuple, grid, stages) =
    map((fields, closure) -> build_closure_stage_storage(fields, closure, grid, stages), closure_fields, closures)
