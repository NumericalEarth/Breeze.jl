using ..Thermodynamics: Thermodynamics, mixture_gas_constant

using Oceananigans: Face, UpdateStateCallsite, TendencyCallsite, instantiated_location
using Oceananigans.Advection: update_advection!
using Oceananigans.BoundaryConditions: fill_halo_regions!, compute_x_bcs!, compute_y_bcs!, compute_z_bcs!,
                                       update_boundary_conditions!, _compute_z_bcs!, NotFluxBC
using Oceananigans.Grids: topology, horizontally_extended_interior_kernel_parameters,
                          TwoSided, Connected
using Oceananigans.ImmersedBoundaries: mask_immersed_field!
using Oceananigans.Models: boundary_condition_args
using Oceananigans.OutputReaders: update_field_time_series!, extract_field_time_series
using Oceananigans.TimeSteppers: TimeSteppers, Clock
using Oceananigans.TurbulenceClosures: compute_closure_fields!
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
    compute_total_density!(model)  # diagnose total air density ρ = ρᵈ + Σρˣ (no-op unless compressible)
    @apply_regionally tracer_density_to_specific!(model) # convert tracer density to specific tracer distribution

    Oceananigans.Models.update_model_field_time_series!(model, model.clock)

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
    update_scalar_advection!(scalar_limiter_update(model.timestepper), first(schemes), model, first(fields))
    return update_each_advection!(Base.tail(schemes), Base.tail(fields), model)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

An update of the limiter of the bounds-preserving schemes before each tendency evaluation, in place of
Oceananigans' own: both edge values of a cell are reconstructed from one evaluation of the smoothness
indicators of the stencil they share, in each direction (nine indicators per cell instead of
eighteen). The limiter differs by rounding. The update is in `Breeze.Advection`.
"""
struct SharedStencilLimiterUpdate end

# The `SharedStencilLimiterUpdate` of a time stepper, or `nothing` for Oceananigans' update
scalar_limiter_update(timestepper) = nothing

update_scalar_advection!(::Nothing, scheme, model, field) = Oceananigans.Advection.update_advection!(scheme, model, field)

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
        @apply_regionally compute_horizontally_extended_closure_fields!(model)
        fill_halo_regions!(model.closure_fields; only_local_halos=true)
    end

    # TODO: should we mask the auxiliary variables? They can also be masked in the kernel

    return nothing
end

# Closure fields are computed one cell past the interior in x and y, from inputs whose halos are
# already filled, so that across a seam between ranks only local halos need filling.
function compute_horizontally_extended_closure_fields!(model)
    parameters = horizontally_extended_interior_kernel_parameters(model.grid)
    compute_closure_fields!(model.closure_fields, model.closure, model; parameters)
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

    @apply_regionally update_microphysical_column_auxiliaries!(model.microphysics, model)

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

    # Temperature is evaluated before the microphysical update, which may need it too
    # (P3's cloud fall speeds), so the compiler can reuse this evaluation there.
    T = Thermodynamics.temperature(𝒰₁, constants)

    update_microphysical_fields!(microphysical_fields, i, j, k, grid,
                                 microphysics, ρ, 𝒰₁, constants)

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
    kernel = prepare_scalar_tendency_build!(kernel, model, advecting_velocities)
    common_args = scalar_tendency_arguments(model, model_fields, advecting_velocities)

    #####
    ##### Moisture density tendency
    #####

    moist_name = moisture_prognostic_name(model.microphysics)
    ρq_args = (
        specific_prognostic_moisture(model),
        Val(2),
        Val(moist_name),
        model.forcing[moist_name],
        model.advection[moist_name],
        common_args...)

    Gρqᵛᵉ = getproperty(model.timestepper.Gⁿ, moist_name)
    launch_scalar_tendency!(kernel, arch, grid, Val(moist_name), Gρqᵛᵉ, ρq_args)

    #####
    ##### Tracer density tendencies
    #####

    # Pass specific (per-mass) fields for scalar advection: div_ρUc computes ∇·(ρ₀uq),
    # so passing density-weighted ρ₀q would double-count ρ₀.
    scalars = specific_scalar_fields(model)
    foreach_name(keys(scalars)) do name_val
        name = unval(name_val)

        scalar_args = (
            scalars[name],
            Val(name_position(name, keys(scalars)) + 2),
            name_val,
            model.forcing[name],
            model.advection[name],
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

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

A build of the scalar tendencies (see `compute_scalar_tendencies!`) that computes the mass fluxes of
each scalar once per face into `mass_fluxes = (; x, y, z)`, scratch at `(Face, Center, Center)`,
`(Center, Face, Center)` and `(Center, Center, Face)` that every scalar shares, and hands `kernel`,
the build it wraps, their divergence in place of the advection scheme. `kernel` is whatever the
build would have been: a kernel function that writes the whole tendency, `SplitScalarTendencies`
or a time stepper's own.

The fluxes are those the wrapped build differences, from one reconstruction per face instead of
four (bounds-preserving WENO) or two (other upwind schemes), so the tendencies agree to rounding.

`transport_mass_fluxes = (; x, y)`, when given, is scratch at `(Face, Center, Center)` and
`(Center, Face, Center)` for the horizontal mass fluxes of the air, which are formed once per
build and shared by the scalars: a scalar's flux kernel then reads neither the density nor the
horizontal velocities.

With `every_scalar = false`, only the scalars with a bounds-preserving scheme get face fluxes. The others reconstruct
only the upwind side of a face in either path, and without the shared mass fluxes of the air, storing and loading
their fluxes costs a GPU more than the second reconstruction of each face. The launch is in `Breeze.Advection`.
"""
struct FaceFluxScalarTendencies{K, F, M}
    kernel :: K
    mass_fluxes :: F
    transport_mass_fluxes :: M
    every_scalar :: Bool
end

FaceFluxScalarTendencies(kernel, mass_fluxes, transport_mass_fluxes=nothing) =
    FaceFluxScalarTendencies(kernel, mass_fluxes, transport_mass_fluxes, true)

# What a build of the scalar tendencies needs in hand before the first scalar, given the velocities
# the build transports with. Nothing by default.
prepare_scalar_tendency_build!(kernel, model, velocities) = kernel

# What a kernel evaluates as the advection scheme of the scalar `c` in this build: the scheme itself by default,
# or something computed from it here, which holds until the next scalar's (see `FaceFluxScalarTendencies`).
built_scalar_advection!(kernel, grid, name, c, advection, dynamics, velocities, microphysics, microphysical_fields) = advection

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
