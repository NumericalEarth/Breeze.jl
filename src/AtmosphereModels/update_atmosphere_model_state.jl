using ..Thermodynamics: Thermodynamics, mixture_gas_constant

using Oceananigans: Face, UpdateStateCallsite, TendencyCallsite, instantiated_location
using Oceananigans.Advection: update_advection!
using Oceananigans.BoundaryConditions: fill_halo_regions!, compute_x_bcs!, compute_y_bcs!, compute_z_bcs!,
                                       update_boundary_conditions!, _compute_z_bcs!, NotFluxBC
using Oceananigans.Grids: Flat, topology, horizontally_extended_interior_kernel_parameters,
                          TwoSided, Connected
using Oceananigans.ImmersedBoundaries: mask_immersed_field!
using Oceananigans.Models: boundary_condition_args
using Oceananigans.OutputReaders: update_field_time_series!, extract_field_time_series
using Oceananigans.TimeSteppers: TimeSteppers, Clock
using Oceananigans.TurbulenceClosures: compute_closure_fields!
using Oceananigans.TurbulenceClosures.Smagorinskys: LagrangianAveragedDynamicSmagorinsky
using Oceananigans.Units: Time
using Oceananigans.Utils: launch!, KernelParameters
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑzᵃᵃᶠ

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
    compute_state_total_density!(model)  # diagnose total air density ρ = ρᵈ + Σρˣ (no-op unless compressible)
    @apply_regionally tracer_density_to_specific!(model) # convert tracer density to specific tracer distribution

    Oceananigans.Models.update_model_field_time_series!(model, model.clock)

    # Synchronous: nothing completes an asynchronous fill here, so on a `Distributed` grid the halos
    # of every prognostic that is not filled again below (the tracers) would never be received.
    fill_state_prognostic_halos!(model)
    # Momentum is a prognostic field, filled just above, and so is the continuity density
    # unless it is a reference profile (anelastic dynamics).
    fill_density = !continuity_density_is_prognostic(model.dynamics)
    compute_auxiliary_variables!(model; fill_momentum = false, fill_density, compute_tendencies)
    update_boundary_conditions!(prognostic_fields(model), model)
    update_radiation_fluxes!(model.radiation, model)
    compute_forcings!(model)

    for callback in callbacks
        callback.callsite isa UpdateStateCallsite && callback(model)
    end

    # Refresh per-scheme advection state — the adaptive-implicit split time step and any
    # bounds-preserving limiter — before the tendencies that consume it.
    update_advection_state!(model, compute_tendencies)

    compute_tendencies && compute_tendencies!(model, callbacks)

    @apply_regionally tracer_specific_to_density!(model) # convert specific tracer distribution to tracer density

    return nothing
end

# The two steps of `update_state!` that fill halos before the auxiliary variables are diagnosed: the
# diagnosis of the total density, and the halos of the prognostic fields. A model whose diagnosis
# fills some of those halos again, once it has changed the fields, extends these to leave them to it.
compute_state_total_density!(model) = compute_total_density!(model)
fill_state_prognostic_halos!(model) = fill_prognostic_halo_regions!(model, boundary_condition_args(model)...)

# The advection state is refreshed in every `update_state!`, whether or not tendencies follow,
# because the vertically-implicit solves of the next stage read it too. A model whose advection
# state only the tendencies read may skip the refresh when none are computed.
function update_advection_state!(model, compute_tendencies)
    @apply_regionally update_advection!(model.advection, model)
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
    # Unrolled over the (heterogeneous) forcings: iterating them boxes each on the host
    map(compute_forcing!, values(model.forcing))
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
    names = prognostic_field_names(model.microphysics)
    micro = NamedTuple{names}(specific_fields(model.microphysical_fields, Val(names)))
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

    momentum_args = (
        continuity_density(model.dynamics),
        model.advection.momentum,
        model.velocities,
        model.closure,
        model.closure_fields,
        advecting_momentum(model),
        model.coriolis,
        model.clock,
        model_fields)

    dynamics = slow_dynamics(model.timestepper, model.dynamics)
    u_args = tuple(momentum_args..., model.forcing.ρu, dynamics)
    v_args = tuple(momentum_args..., model.forcing.ρv, dynamics)

    # Extra arguments for vertical velocity are required to compute buoyancy
    w_args = tuple(momentum_args..., model.forcing.ρw,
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
function compute_auxiliary_variables!(model; fill_momentum = true, fill_density = true, compute_tendencies = true)
    # Compute velocities from momentum (skip for kinematic dynamics with prescribed velocities)
    compute_velocities!(model; fill_momentum, fill_density)

    # Dispatch on thermodynamic formulation type
    compute_auxiliary_thermodynamic_variables!(model)

    # Dispatch on dynamics type (computes pressure for compressible dynamics)
    compute_auxiliary_dynamics_variables!(model, compute_tendencies)

    # Compute diffusivities. Oceananigans has no `compute_closure_fields!` for a bare array of
    # field-less closures (a per-column ensemble of e.g. `VerticalScalarDiffusivity`, for which
    # `closure_fields === nothing`); there is nothing to compute or fill, so skip it. Field-carrying
    # closure arrays (e.g. CATKE) have non-`nothing` closure fields and are handled as usual.
    if !(model.closure isa AbstractArray && isnothing(model.closure_fields))
        # Oceananigans closures launch on `model.grid`, so a multi-region model computes them region by region
        @apply_regionally compute_extended_closure_fields!(model.closure_fields, model.closure, model)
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

# Each closure of a tuple over its own region
compute_extended_closure_fields!(::Tuple{}, ::Tuple{}, model) = nothing

function compute_extended_closure_fields!(closure_fields::Tuple, closures::Tuple, model)
    compute_extended_closure_fields!(first(closure_fields), first(closures), model)
    compute_extended_closure_fields!(Base.tail(closure_fields), Base.tail(closures), model)
    return nothing
end

function compute_auxiliary_thermodynamic_variables!(model::AtmosphereModel)
    launch_auxiliary_thermodynamic_variables!(model)
    fill_auxiliary_thermodynamic_halos!(model)
    return nothing
end

# The halos of the auxiliary thermodynamic variables. A model that fills the ones its kernels
# read together with other halos, later in `update_state!`, extends this to do nothing.
function fill_auxiliary_thermodynamic_halos!(model)
    fill_halo_regions!(model.temperature)
    fill_halo_regions!(model.microphysical_fields, boundary_condition_args(model)...)
    fill_halo_regions!(model.formulation)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Diagnose the total density, temperature and moisture partition of `model` in its own cells, without
filling halos, computing velocities, closures, forcings or tendencies. For column physics that reads
nothing beyond its own column between two of its substeps; a full `update_state!` must follow
before the state is used by anything else.
"""
function compute_column_thermodynamic_state!(model::AtmosphereModel)
    compute_total_density!(model)
    launch_auxiliary_thermodynamic_variables!(model)
    return nothing
end

function launch_auxiliary_thermodynamic_variables!(model::AtmosphereModel)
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

    compute_cell_thermodynamic_variables!(i, j, k, grid, temperature, specific_prognostic_moisture,
                                          formulation, dynamics, constants, microphysics,
                                          microphysical_fields, moisture_density)
end

# The auxiliary thermodynamic variables of one cell. A kernel that advances a column through
# several states (the column physics of moist `HydrostaticDynamics`) diagnoses each of them with
# this function, so that it reads what `update_state!` would have computed.
@inline function compute_cell_thermodynamic_variables!(i, j, k, grid,
                                                       temperature,
                                                       specific_prognostic_moisture,
                                                       formulation,
                                                       dynamics,
                                                       constants,
                                                       microphysics,
                                                       microphysical_fields,
                                                       moisture_density)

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

    # The fall speeds are those of the air (`microphysical_air_density`), the mass fractions those of `ρ`
    ρᵐ = microphysical_air_density(i, j, k, grid, dynamics, ρ, 𝒰₁, constants)
    update_microphysical_fields!(microphysical_fields, i, j, k, grid,
                                 microphysics, ρ, 𝒰₁, constants, ρᵐ)

    T = Thermodynamics.temperature(𝒰₁, constants)
    @inbounds temperature[i, j, k] = T

    return nothing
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
    # Inlined so that a formulation which does not read the common arguments does not build them
    # (their tuple is copied to the heap when passed to a call that is not inlined).
    @inline compute_thermodynamic_tendency!(model,
                                    scalar_tendency_arguments(model, model_fields, thermodynamic_transport_velocities(model)),
                                    advecting_velocities.w)

    #####
    ##### Moisture, microphysical and tracer density tendencies, with the microphysical sources
    #####

    # A time stepper may rebuild these after its acoustic loop instead (see
    # `scalar_tendencies_in_update_state`), in which case the build here is skipped.
    # A time stepper that never reads them (`uses_scalar_tendencies`) does not get them at all.
    scalar_tendencies_in_update_state(model.timestepper) && uses_scalar_tendencies(model.timestepper) &&
        compute_scalar_tendencies!(model, compute_scalar_tendency!)

    #####
    ##### Dynamics-specific tendencies (e.g., density for compressible dynamics)
    #####

    compute_dynamics_tendency!(model)

    return nothing
end

# Whether `compute_tendencies!` builds the moisture, microphysical and tracer tendencies. A time
# stepper that rebuilds them after its acoustic substep loop returns `false`.
scalar_tendencies_in_update_state(timestepper) = true

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether `timestepper` reads the moisture, microphysical and tracer density tendencies that
`compute_tendencies!` builds in `update_state!` (the scalar transport and the microphysical sources
added to their `Gⁿ`). `true` by default: every time stepper that adds them to the state, or keeps
them for a restart, needs them.

A time stepper that moves the scalars along its trajectories only and adds none of these
tendencies to the state may return `false` for its type; `update_state!` then skips their kernels
and leaves those `Gⁿ` fields as they are (stale, not filled). The momentum, thermodynamic and
dynamics tendencies are built as before. Decided by the type of `timestepper` alone, so the
branch is resolved at compile time.
"""
uses_scalar_tendencies(timestepper) = true

# The scalars whose tendencies the time stepper overwrites, with the forcing alone, before any
# kernel reads them (`leave_scalar_transport_to_stages!`): `compute_scalar_tendencies!` does not
# build those.
withheld_scalar_names(timestepper, model) = ()

"""
    reads_vertical_velocity(microphysics)

Whether the time-stepped tendencies or sources of `microphysics` read the vertical velocity
`model.velocities.w`, decided from the values of its parameters (internal). A time stepper may
leave `w` (and the derivatives it is built from) stale between the `update_state!`s that compute
tendencies only when this is `false`. Conservative default: `true`.

When it returns `false`, the stale `w` that the skipped `update_state!`s leave is the last computed value, finite unless
the run has already failed, so the result is bitwise the same; a NaN `w` would still propagate through a term
`0 * f(w)` (as in the Kessler autoconversion, `(fast - slow) * blend(w)` with `fast == slow`).
"""
reads_vertical_velocity(microphysics) = true
reads_vertical_velocity(::Nothing) = false

# Arguments common to the thermodynamic, moisture, microphysical and tracer density tendencies,
# given the advecting velocities (contravariant for terrain-following grids).
# `f` maps each argument (see `ScalarTendencyArguments`).
@inline scalar_tendency_arguments(model, model_fields, advecting_velocities, f::F = identity) where F = (
    f(model.dynamics),
    f(model.formulation),
    f(model.thermodynamic_constants),
    f(specific_prognostic_moisture(model)),
    f(advecting_velocities),
    f(model.microphysics),
    f(model.microphysical_fields),
    f(model.closure),
    f(model.closure_fields),
    f(model.clock),
    f(model_fields))

# The arguments of the tendency kernel of the scalar `scalar`, the `I`-th with prognostic name `N`, held
# as the scalar and the model rather than as their tuple: the tuple holds the model's large immutable
# parts by value (the dynamics alone is ~36 KiB), so building it on the host copied them into new heap
# objects at every launch. Adapted for the kernel (`convert_to_device` on the CPU, `cudaconvert` on the
# GPU) it becomes that same tuple of adapted parts, adapted part by part, so the kernel sees the same
# arguments. The fields and velocities are those of the model, as in `compute_tendencies!`.
struct ScalarTendencyArguments{I, N, S, M}
    scalar :: S
    model :: M
end

ScalarTendencyArguments{I, N}(scalar::S, model::M) where {I, N, S, M} = ScalarTendencyArguments{I, N, S, M}(scalar, model)

function Adapt.adapt_structure(to, a::ScalarTendencyArguments{I, N}) where {I, N}
    model = a.model
    adapt_to = ArgumentAdaptor(to)
    return (adapt(to, a.scalar), Val(I), Val(N), adapt(to, model.forcing[N]), adapt(to, model.advection[N]),
            scalar_tendency_arguments(model, fields(model), transport_velocities(model), adapt_to)...)
end

struct ArgumentAdaptor{T}
    to :: T
end

@inline (a::ArgumentAdaptor)(x) = adapt(a.to, x)

# Build the moisture, microphysical and tracer tendencies into `Gⁿ` with `kernel`, then add the
# microphysical sources. The tracers hold their specific values here, as in `update_state!`.
# The arguments are those of `model` (see `ScalarTendencyArguments`).
function compute_scalar_tendencies!(model, kernel::K) where K   # K: specialise on the kernel
    grid = model.grid
    arch = grid.architecture

    #####
    ##### Moisture density tendency
    #####

    moist_name = moisture_prognostic_name(model.microphysics)
    ρq_args = ScalarTendencyArguments{2, moist_name}(specific_prognostic_moisture(model), model)

    # A tendency that the time stepper overwrites before anything reads it is not built
    withheld = withheld_scalar_names(model.timestepper, model)

    Gρqᵛᵉ = getproperty(model.timestepper.Gⁿ, moist_name)
    moist_name in withheld || launch_scalar_tendency!(kernel, arch, grid, moist_name, Gρqᵛᵉ, ρq_args)

    #####
    ##### Tracer density tendencies
    #####

    # Pass specific (per-mass) fields for scalar advection: div_ρUc computes ∇·(ρ₀uq),
    # so passing density-weighted ρ₀q would double-count ρ₀.
    # Unrolled over the (heterogeneous) scalars, so the argument tuples are inferred and not boxed on the host every call.
    launch_scalar_tendencies!(kernel, arch, grid, model, specific_scalar_fields(model), Val(3), withheld)

    #####
    ##### Fused microphysics tendencies (no-op by default; schemes opt in)
    #####

    compute_microphysical_tendencies!(model)

    return nothing
end

# The tendency of each scalar of `scalars` in order, the `i`-th (from 3: 1 and 2 are ρχ and the moisture) first.
@inline launch_scalar_tendencies!(kernel, arch, grid, model, ::NamedTuple{()}, ::Val{i}, withheld) where i = nothing

@inline function launch_scalar_tendencies!(kernel::K, arch, grid, model,
                                           scalars::NamedTuple{names}, ::Val{i}, withheld) where {K, names, i}
    name = first(names)

    # A tendency that the time stepper overwrites before anything reads it is not built
    if !(name in withheld)
        scalar_args = ScalarTendencyArguments{i, name}(scalars[name], model)
        Gρc = getproperty(model.timestepper.Gⁿ, name)
        launch_scalar_tendency!(kernel, arch, grid, name, Gρc, scalar_args)
    end

    rest = NamedTuple{Base.tail(names)}(scalars)
    return launch_scalar_tendencies!(kernel, arch, grid, model, rest, Val(i + 1), withheld)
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
    microphysical_scalars = NamedTuple{density_names}(specific_fields(model.microphysical_fields, Val(density_names)))
    return merge(microphysical_scalars, model.tracers)
end

# Build one scalar's tendency `Gc` with `kernel`, a kernel function writing `Gc` alone or a
# `SplitScalarTendencies` (below). `name` is the scalar's name as a `Val`.
launch_scalar_tendency!(kernel, arch, grid, name, Gc, args) = launch!(arch, grid, :xyz, kernel, Gc, grid, args)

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
    launch!(arch, grid, :xyz, add_split_scalar_tendency!, Gc, C, grid, args)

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

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply boundary conditions by adding flux divergences to the right-hand-side.
"""
TimeSteppers.compute_flux_bc_tendencies!(model::AtmosphereModel) =
    @apply_regionally launch_compute_flux_bc_tendencies!(model)

function launch_compute_flux_bc_tendencies!(model)
    arch  = model.architecture

    # Compute boundary flux contributions
    prognostic_model_fields = prognostic_fields(model)
    args = (arch, boundary_condition_args(model)...)
    # The tendencies are looked up by position, unrolled with `ntuple` over a `Val` so that each
    # lookup is inferred; the launches then `map` over the two tuples of fields together, because a
    # closure that looks up the fields by position is compiled for a run-time position.
    N = Val(length(prognostic_model_fields))
    Gⁿ = model.timestepper.Gⁿ
    tendencies = ntuple(q -> Gⁿ[q], N)
    fields = values(prognostic_model_fields)

    # TODO: should we call tracer_density_to_specific!(model) here?
    map((G, u) -> compute_x_bcs!(G, u, args...), tendencies, fields)
    map((G, u) -> compute_y_bcs!(G, u, args...), tendencies, fields)
    map((G, u) -> compute_tendency_range_z_bcs!(G, u, model, args...), tendencies, fields)

    return nothing
end

# `compute_z_bcs!` covers the interior columns 1:N. Dynamics that compute horizontal momentum
# tendencies at face N + 1 on a rank whose right side is a seam (`horizontal_momentum_tendency_kernel_parameters`)
# need the bottom and top fluxes of that face too, so the flux boundary conditions cover the same range.
function compute_tendency_range_z_bcs!(Gc, c, model, arch, args...)
    bcs = c.boundary_conditions
    if isnothing(Gc) || (bcs.bottom isa NotFluxBC && bcs.top isa NotFluxBC) ||
       horizontal_momentum_tendency_kernel_parameters(model) == (:xyz, :xyz)
        return compute_z_bcs!(Gc, c, arch, args...)
    end

    grid = model.grid
    Nx, Ny, _ = size(grid)
    TX, TY, _ = topology(grid)
    loc = instantiated_location(Gc)
    horizontal = KernelParameters(tendency_range(loc[1], TX(), Nx), tendency_range(loc[2], TY(), Ny))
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
##### The closure of a dynamics that evaluates it in a geometry of its own
#####
#
# A dynamics whose vertical coordinate is not a height (`HydrostaticDynamics`) evaluates the `closure` of the model in
# the heights of its columns and solves the closure's fluxes in the budgets of its own coordinate. These four
# functions are where it does so; their defaults are the closure as every other dynamics has it.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The `closure` of a model with `dynamics`, before its tracers are filled in. The default is `closure`.
"""
dynamics_closure(dynamics, closure) = closure

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Build the fields of `closure` for a model with `dynamics`. The default is `build_closure_fields` on `grid`.
"""
build_dynamics_closure_fields(dynamics, grid, clock, scalar_names, boundary_conditions, closure, microphysics) =
    build_closure_fields(nothing, grid, clock, scalar_names, boundary_conditions, closure)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The vertically implicit diffusion solver of the time stepper of a model with `dynamics` and a closure with the time
discretization `time_discretization`. The default is the tridiagonal solver of `grid` for a vertically implicit closure.
"""
dynamics_implicit_diffusion_solver(dynamics, time_discretization, grid) = implicit_diffusion_solver(time_discretization, grid)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Solve the prognostics `names` (a tuple) of `model` vertically implicitly over a stage of length `Δt`, the `solve!` of
`implicit_solves_with_closure_hooks!`. `TimeSteppers` defines the default, the solve of each with the implicit solver
of the time stepper; closure fields that solve in their own coordinate extend it.
"""
function stage_implicit_solves! end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Give `closure_fields` the weight with which the change that the implicit solves of the coming stage make reaches the
state at the end of the time step, so that what the closure books over the stage (a ledger) can be booked with that
weight. The time steppers call it before the solves of every stage. The default does nothing.
"""
closure_stage_weight!(closure_fields, weight) = nothing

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

solved_after_thermodynamic_variable(closures::Tuple, name) = any(closure -> solved_after_thermodynamic_variable(closure, name), closures)
solved_before_other_variables(closures::Tuple, name) = any(closure -> solved_before_other_variables(closure, name), closures)

build_closure_stage_storage(closure_fields::Tuple, closures::Tuple, grid, stages) =
    map((fields, closure) -> build_closure_stage_storage(fields, closure, grid, stages), closure_fields, closures)
