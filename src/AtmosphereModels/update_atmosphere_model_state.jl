using ..Thermodynamics: Thermodynamics, mixture_gas_constant

using Oceananigans: Center, Face, UpdateStateCallsite, TendencyCallsite, instantiated_location
using Oceananigans.Advection: update_advection!
using Oceananigans.BoundaryConditions: fill_halo_regions!, compute_x_bcs!, compute_y_bcs!, compute_z_bcs!,
                                       update_boundary_conditions!, _compute_z_bcs!, NotFluxBC,
                                       BoundaryCondition, Flux, Bottom, Top, explicit_flux
using Oceananigans.Grids: topology, horizontally_extended_interior_kernel_parameters,
                          TwoSided, Connected, flip_location
using Oceananigans.ImmersedBoundaries: mask_immersed_field!
using Oceananigans.Models: boundary_condition_args
using Oceananigans.OutputReaders: update_field_time_series!, extract_field_time_series
using Oceananigans.TimeSteppers: TimeSteppers, Clock
using Oceananigans.TurbulenceClosures: compute_closure_fields!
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
`top_damping`) for deferred application inside `implicit_substep!`. Each slot is either
a 2D `Field{LX, LY, Nothing}` when active on that side, or `nothing`.
"""
struct VerticalBoundaryFluxTendency{BE, TE, BD, TD}
    bottom_explicit :: BE
    top_explicit :: TE
    bottom_damping :: BD
    top_damping :: TD
end

Adapt.adapt_structure(to, f::VerticalBoundaryFluxTendency) =
    VerticalBoundaryFluxTendency(adapt(to, f.bottom_explicit),
                                 adapt(to, f.top_explicit),
                                 adapt(to, f.bottom_damping),
                                 adapt(to, f.top_damping))

@regional VerticalBoundaryFluxTendency

is_nonempty_flux_bc(bc) = bc isa BoundaryCondition{<:Flux} && !(bc isa BoundaryCondition{<:Flux, Nothing})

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
# Patankar split) keeps Oceananigans' meaning: its `explicit_flux` is deferred here and its `λ`
# enters the diagonal through Oceananigans' `boundary_flux_diagonal`, so it has no specific part.
has_explicit_flux(bc) = is_nonempty_flux_bc(bc)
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

has_side_deferred_explicit(field::Field, side::Symbol) =
    has_explicit_flux(getproperty(field.boundary_conditions, side))
has_side_deferred_explicit(field::MultiRegionField, side::Symbol) =
    any(construct_regionally(has_side_deferred_explicit, field, side).regional_objects)

has_side_deferred_damping(field::Field, side::Symbol) =
    has_specific_implicit_flux_coefficient(getproperty(field.boundary_conditions, side))
has_side_deferred_damping(field::MultiRegionField, side::Symbol) =
    any(construct_regionally(has_side_deferred_damping, field, side).regional_objects)

function field_vertical_boundary_flux_storage(grid, field::Field{LX, LY, Center}) where {LX, LY}
    bottom_explicit = has_side_deferred_explicit(field, :bottom) ? Field{LX, LY, Nothing}(grid) : nothing
    top_explicit    = has_side_deferred_explicit(field, :top)    ? Field{LX, LY, Nothing}(grid) : nothing
    bottom_damping  = has_side_deferred_damping(field, :bottom)  ? Field{LX, LY, Nothing}(grid) : nothing
    top_damping     = has_side_deferred_damping(field, :top)     ? Field{LX, LY, Nothing}(grid) : nothing
    return VerticalBoundaryFluxTendency(bottom_explicit, top_explicit, bottom_damping, top_damping)
end

vertical_boundary_flux_storage(grid, ::Nothing) = nothing
vertical_boundary_flux_storage(grid, fields::NamedTuple) =
    isempty(fields) ? nothing : map(field -> field_vertical_boundary_flux_storage(grid, field), fields)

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
of `Gⁿ`. Unfiltered bulk fluxes freeze their transfer velocity `γ⁻` and wall value `ψˢ⁻` at
stage entry and damp the near-wall variable implicitly during the tridiagonal solve, so the
stage-applied flux is `±γ⁻(ψ⁺ - ψˢ⁻)` while `getbc` remains the stateless instantaneous
evaluation `±γ(ψ - ψˢ)` at whatever state it is given.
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
    compute_deferred_side_bc!(deferred.bottom_explicit, deferred.bottom_damping,
                              bottom_flux_split_tendency, arch, grid, loc, c, bcs.bottom, args...)
    compute_deferred_side_bc!(deferred.top_explicit, deferred.top_damping,
                              top_flux_split_tendency, arch, grid, loc, c, bcs.top, args...)
    return nothing
end

compute_deferred_side_bc!(::Nothing, ::Nothing, split_tendency, arch, grid, loc, c, bc, args...) = nothing

function compute_deferred_side_bc!(G_explicit, ::Nothing, split_tendency, arch, grid, loc, c, bc, args...)
    launch!(arch, grid, :xy, _compute_deferred_explicit_bc!, G_explicit, split_tendency, loc, grid, c, bc, Tuple(args))
    return nothing
end

function compute_deferred_side_bc!(::Nothing, Γ_damping, split_tendency, arch, grid, loc, c, bc, args...)
    launch!(arch, grid, :xy, _compute_deferred_damping_bc!, Γ_damping, split_tendency, loc, grid, c, bc, Tuple(args))
    return nothing
end

function compute_deferred_side_bc!(G_explicit, Γ_damping, split_tendency, arch, grid, loc, c, bc, args...)
    launch!(arch, grid, :xy, _compute_deferred_split_bc!, G_explicit, Γ_damping, split_tendency, loc, grid, c, bc, Tuple(args))
    return nothing
end

@kernel function _compute_deferred_explicit_bc!(G_explicit, split_tendency, loc, grid, c, bc, args)
    i, j = @index(Global, NTuple)
    G_e, _ = split_tendency(i, j, grid, loc, c, bc, args...)
    @inbounds G_explicit[i, j, 1] = G_e
end

@kernel function _compute_deferred_damping_bc!(Γ_damping, split_tendency, loc, grid, c, bc, args)
    i, j = @index(Global, NTuple)
    _, Γ = split_tendency(i, j, grid, loc, c, bc, args...)
    @inbounds Γ_damping[i, j, 1] = Γ
end

@kernel function _compute_deferred_split_bc!(G_explicit, Γ_damping, split_tendency, loc, grid, c, bc, args)
    i, j = @index(Global, NTuple)
    G_e, Γ = split_tendency(i, j, grid, loc, c, bc, args...)
    @inbounds G_explicit[i, j, 1] = G_e
    @inbounds Γ_damping[i, j, 1] = Γ
end

@inline function bottom_flux_split_tendency(i, j, grid, loc, c, bottom_bc, args...)
    LX, LY, LZ = loc
    Fₑ, λ = specific_flux_split(bottom_bc, Bottom(), i, j, 1, grid, c, args...)
    metric = Az(i, j, 1, grid, LX, LY, flip_location(LZ)) * V⁻¹(i, j, 1, grid, LX, LY, LZ)
    return Fₑ * metric, - λ * metric  # bottom flux: tendency +J/Δz, damping rate -λ/Δz
end

@inline function top_flux_split_tendency(i, j, grid, loc, c, top_bc, args...)
    LX, LY, LZ = loc
    Nz = grid.Nz
    Fₑ, λ = specific_flux_split(top_bc, Top(), i, j, Nz, grid, c, args...)
    metric = Az(i, j, Nz + 1, grid, LX, LY, flip_location(LZ)) * V⁻¹(i, j, Nz, grid, LX, LY, LZ)
    return - Fₑ * metric, λ * metric  # top flux: tendency -J/Δz, damping rate +λ/Δz
end

# Called inside `@apply_regionally`-wrapped `scalar_substep!` and `implicit_substep!`, so launch
# directly without nesting `@apply_regionally`. `target_names` restricts application to the subset
# of prognostics solved in that substep (scalars vs. acoustic `z`-`Center` prognostics).
apply_deferred_vertical_boundary_fluxes!(::Nothing, prognostic, grid, Δt) = nothing
apply_deferred_vertical_boundary_fluxes!(::Nothing, prognostic, target_names::Tuple, grid, Δt) = nothing

apply_deferred_vertical_boundary_fluxes!(deferred::NamedTuple{names}, prognostic, grid, Δt) where names =
    apply_deferred_vertical_boundary_fluxes!(deferred, prognostic, names, grid, Δt)

function apply_deferred_vertical_boundary_fluxes!(deferred::NamedTuple{deferred_names}, prognostic,
                                                  target_names::Tuple, grid, Δt) where deferred_names
    arch = architecture(grid)
    foreach_name(target_names) do name_val
        name = unval(name_val)
        if name in deferred_names
            deferred_field = getfield(deferred, name)
            ϕ = getfield(prognostic, name)
            apply_bottom_boundary_flux!(deferred_field.bottom_explicit, arch, grid, ϕ, Δt)
            apply_top_boundary_flux!(deferred_field.top_explicit, arch, grid, ϕ, Δt)
        end
    end
    return nothing
end

apply_bottom_boundary_flux!(::Nothing, arch, grid, ϕ, Δt) = nothing

function apply_bottom_boundary_flux!(G_bottom, arch, grid, ϕ, Δt)
    launch!(arch, grid, :xy, _apply_bottom_boundary_flux!, ϕ, Δt, G_bottom)
    return nothing
end

@kernel function _apply_bottom_boundary_flux!(ϕ, Δt, G_bottom)
    i, j = @index(Global, NTuple)
    @inbounds ϕ[i, j, 1] += Δt * G_bottom[i, j, 1]
end

apply_top_boundary_flux!(::Nothing, arch, grid, ϕ, Δt) = nothing

function apply_top_boundary_flux!(G_top, arch, grid, ϕ, Δt)
    launch!(arch, grid, :xy, _apply_top_boundary_flux!, ϕ, Δt, G_top, grid.Nz)
    return nothing
end

@kernel function _apply_top_boundary_flux!(ϕ, Δt, G_top, Nz)
    i, j = @index(Global, NTuple)
    @inbounds ϕ[i, j, Nz] += Δt * G_top[i, j, 1]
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
