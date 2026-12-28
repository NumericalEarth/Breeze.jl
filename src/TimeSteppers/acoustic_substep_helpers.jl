using KernelAbstractions: @kernel, @index

using Oceananigans: prognostic_fields, fields, architecture, TendencyCallsite, CenterField
using Oceananigans.Advection: AdaptiveImplicitVerticalAdvection, vertical_scheme,
                              implicit_vertical_velocityᶜᶜᶠ
using Oceananigans.Models: boundary_condition_args
using Oceananigans.Operators: Azᶜᶜᶠ, δzᵃᵃᶜ, V⁻¹ᶜᶜᶜ, ℑzᵃᵃᶠ
using Oceananigans.Utils: launch!, KernelParameters

using Breeze.AtmosphereModels:
    AtmosphereModel,
    moisture_forcing_names,
    moisture_prognostic_name,
    advecting_vertical_velocity,
    continuity_density,
    StageEndDensity,
    total_density,
    thermodynamic_density_name,
    transport_velocities,
    field_advection_scheme,
    closure_scalar_index,
    dynamics_prognostic_fields,
    fill_horizontal_velocity_halos!,
    implicit_advection_velocities,
    implicit_step_scheme,
    implicit_sedimentation_step!,
    compute_scalar_tendencies!,
    add_scalar_tendency!,
    tracer_density_to_specific!,
    tracer_specific_to_density!,
    apply_deferred_vertical_boundary_fluxes!,
    deferred_vertical_boundary_fluxes,
    withheld_vertical_advection,
    withheld_advection_increment

using Breeze.CompressibleEquations: CompressibleDynamics, implicit_steps_in_place!, implicit_step_scratch,
                                     compute_transport_density_tendency!, scalar_state_dry_density
using Breeze.TerrainFollowingDiscretization: TerrainMetrics

const TerrainCompressibleAcousticModel =
    AtmosphereModel{<:CompressibleDynamics{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:TerrainMetrics}}

#####
##### Thermodynamic-variable transport velocity
#####
##### The thermodynamic variable is advected by the current RK predictor velocity
##### (`model.velocities`), matching WRF (`rk_tendency` in `solve_em.F`, called with
##### `grid%ru, grid%rv, grid%ww`) and MPAS. Routing the substepper's time-averaged
##### velocity here creates a closed feedback loop (Gⁿ.ρθ → ρθ′ → PGF → (ρu)′ →
##### time-averaged velocity → next stage's Gⁿ.ρθ) that destabilizes the rest
##### atmosphere; T4 blows up at production Δt. For nonflat terrain, the same current
##### predictor is used horizontally while vertical transport uses the current
##### terrain-following `w̃`. The dynamics-transport split applies only to **moisture,
##### tracers, chemistry, TKE**, which `transport_velocities(model)` routes to the
##### substepper's time-averaged velocity.
#####

slow_thermodynamic_velocities(model) = model.velocities

function slow_thermodynamic_velocities(model::TerrainCompressibleAcousticModel)
    u = model.velocities.u
    v = model.velocities.v
    w̃ = model.dynamics.contravariant_vertical_velocity
    return (; u, v, w=w̃)
end

#####
##### Scalar (tracer / moisture) update with time-averaged velocities
#####

# The state the current stage's acoustic integration starts from and its scalars update from:
# the stored outer-step-start state, unless the stepper's stages start elsewhere.
stage_start_state(timestepper, model) = timestepper.U⁰

# Freeze the time-averaged transport velocity the moisture and tracer tendencies were just built
# from: the next acoustic loop rebuilds it, and the implicit remainder in `scalar_substep!` (and
# `implicit_sedimentation_step!`) must split the same velocity the explicit fraction in Gⁿ was
# scaled by (invariant: ⟨w⟩ = wᵉ + wⁱ). Called once per stage, after each tendency computation.
function cache_transport_velocity!(model)
    substepper = model.timestepper.substepper
    w_cache = substepper.time_averaged_vertical_velocity_cache
    copy_parent!(w_cache, transport_velocities(model).w)

    # The moisture's part of the loop's pressure pairs the moisture tendencies with the divergence
    # of the mass flux they were built with, which the next acoustic loop likewise overwrites.
    # With `PostLoopScalarTendencies` only the post-loop build is followed by one
    # (`cache_post_loop_transport!`): `update_state!` builds no moisture tendencies.
    cache_transport_density_tendency!(model.timestepper.scalar_tendencies, substepper, model)

    return nothing
end

# Only `w` is frozen: under adaptive implicit vertical advection the horizontal fluxes stay fully
# explicit, so the implicit solve reads no horizontal velocity, and condensate sediments vertically.
tendency_transport_velocities(model) =
    merge(transport_velocities(model), (; w = model.timestepper.substepper.time_averaged_vertical_velocity_cache))

# Wicker–Skamarock stage update u = u⁰ + Δt G of the non-acoustic scalars (moisture, microphysics,
# tracers), followed by their implicit solves over `Δt_stage`. `kernel_Δt` is `Δt_stage` as the
# kernels take it (`kernel_time_step`).
function scalar_substep!(model, Δt_stage, kernel_Δt, rounding)
    U⁰ = stage_start_state(model.timestepper, model)
    prognostic = prognostic_fields(model)
    names = scalar_prognostic_names(model)

    # The implicit advective flux must use the same face density and velocity
    # as its explicit fraction, including sedimentation. Diffusion instead uses
    # the transported masses, frozen before any of the column solves.
    ρ = scalar_implicit_density(model)
    velocities = tendency_transport_velocities(model)
    implicit_solver = model.timestepper.implicit_solver
    deferred = isnothing(implicit_solver) ? nothing : deferred_vertical_boundary_fluxes(model.timestepper)

    # Read from the state at stage entry, before the explicit update overwrites it.
    withheld_water = withheld_water_increment!(deferred, model, velocities, kernel_Δt)

    explicit_scalar_substeps!(model, names, U⁰, kernel_Δt, rounding)

    # The scalars' implicit solves, several fields per column thread, once every scalar has taken
    # its explicit update: no scalar's implicit coefficients depend on another scalar.
    # The solvers and their scratch are per region; a tuple of requests is split into regions.
    # Guarded on the solver rather than on `needs_implicit_solver(advection)`; see the note in
    # ssp_runge_kutta_3.jl for why that predicate would drop the mass-flux weighting.
    if !isnothing(implicit_solver)
        ρ_diff = scalar_diffusion_density!(model, deferred, withheld_water)
        q = moisture_prognostic_name(model.microphysics)
        flux = isnothing(deferred) ? nothing : get(deferred, q, nothing)
        passes = AtmosphereModels.saturation_passes(flux)
        backup = model.timestepper.substepper.stage_end_moisture_content
        if passes > 0
            copyto!(parent(backup), parent(prognostic[q]))
            AtmosphereModels.update_vapor_exchange!(model.grid, flux, nothing, ρ_diff)
        end
        apply_deferred_vertical_boundary_fluxes!(deferred, prognostic, names, model.grid, kernel_Δt,
                                                 rounding, model.clock)

        # The explicit tendency advected each species with the full transport velocity —
        # dynamical plus microphysical (terminal) — so the implicit half must split the
        # same combined velocity, or precipitating species lose the withheld fraction of
        # their sedimentation flux wherever the split engages (issue #914);
        # `implicit_advection_velocities` forms that sum and lets the implicit remainder
        # carry sedimenting condensate out through the bottom.
        implicit_requests = map(map(Val, names)) do name_val
            name = unval(name_val)
            advection = field_advection_scheme(model.advection, name)
            damping = deferred_field_damping(deferred, name_val)
            scheme = implicit_step_scheme(advection, ρ_diff, damping...)
            w = implicit_advection_velocities(model.dynamics, velocities, name,
                                              model.microphysics, model.microphysical_fields)
            return (prognostic[name], closure_scalar_index(model, name), scheme, w)
        end

        @apply_regionally scalar_implicit_steps!(implicit_requests, model.timestepper.substepper, implicit_solver,
                                                 model.closure, model.closure_fields, model.clock, fields(model),
                                                 kernel_Δt, ρ)

        # Only the equilibrium moisture row can change branch. Re-solve that
        # column from the same transported RHS, with the same rounding stream.
        for pass in 1:passes
            AtmosphereModels.update_vapor_exchange!(model.grid, flux, prognostic[q], ρ_diff)
            copyto!(parent(prognostic[q]), parent(backup))
            apply_deferred_vertical_boundary_fluxes!(deferred, prognostic, (q,), model.grid, kernel_Δt,
                                                     rounding, model.clock)
            request = implicit_requests[name_position(q, names)]
            @apply_regionally scalar_implicit_steps!((request,), model.timestepper.substepper, implicit_solver,
                                                     model.closure, model.closure_fields, model.clock, fields(model),
                                                     kernel_Δt, ρ)
        end
    end

    # The tracers' solves have just moved sedimenting condensate implicitly; move its latent
    # content with it, from the state the solves produced and with the same frozen velocity
    # (see `implicit_sedimentation_step!`). The thermodynamic variable's post-loop solve follows
    # in `implicit_substep!`, so the moved content takes the same closure diffusion as the rest
    # of the field; its implicit vertical transport ran inside the substep loop, before this
    # step (a first-order splitting difference).
    isnothing(model.timestepper.implicit_solver) ||
        implicit_sedimentation_step!(model, Δt_stage, velocities, model.formulation, ρ)

    return nothing
end

# The explicit updates u = u⁰ + Δt G of `scalar_substep!`. A function barrier: the start state `U⁰`
# is of a different type at the first stage of a multirate step than at the others
# (`stage_start_state`), so the caller can only split on it, and the loop is compiled for each.
# A field's number is its position among all the prognostics (`rounding_key`).
function explicit_scalar_substeps!(model, names, U⁰, kernel_Δt, rounding)
    grid = model.grid
    arch = grid.architecture
    Gⁿ = model.timestepper.Gⁿ
    prognostic = prognostic_fields(model)

    foreach_name(names) do name_val
        name = unval(name_val)
        key = rounding_key(rounding, model.clock.iteration, model.clock.stage, name_position(name, keys(prognostic)))
        launch_rk3_substep!(rounding, arch, grid, prognostic[name], U⁰[name], Gⁿ[name], kernel_Δt, key)
    end

    return nothing
end

function scalar_implicit_steps!(requests, substepper, implicit_solver, closure, closure_fields, clock, model_fields,
                                Δt, density)
    scratch = implicit_step_scratch(substepper, implicit_solver)
    implicit_steps_in_place!(requests, implicit_solver, scratch, closure, closure_fields, clock, model_fields, Δt, density)
    return nothing
end

# Diffuse mass fractions using all the transported masses, including any vapor
# source and condensate redistribution. The pressure forcing field is free after
# acoustic recovery. Freezing this density keeps the scalar solves independent.
#
# The vapor that a wall exchanges within the solve is not in this density. Where an explicit sink
# opposes it, the sink is, so a humidity that the two hold uniform is diffused as if it differed by
# the exchange over a stage times q. The error is at most a fraction q of the water exchanged.
scalar_diffusion_density!(model, ::Nothing, withheld_water) = nothing

function scalar_diffusion_density!(model, deferred, withheld_water)
    grid = model.grid
    ρ = model.timestepper.substepper.scaled_thermodynamic_tendency
    launch!(architecture(grid), grid, :xyz, _compute_diffusion_density!,
            ρ, grid, continuity_density(model.dynamics), model.microphysics,
            model.moisture_density, model.microphysical_fields, withheld_water)
    return ρ
end

@kernel function _compute_diffusion_density!(ρ, grid, ρᵈ, microphysics, ρqᵐ, microphysical_fields, withheld_water)
    i, j, k = @index(Global, NTuple)
    δρ = increment_value(i, j, k, grid, withheld_water)
    ρᵗ = total_density(i, j, k, ρᵈ, microphysics, ρqᵐ, microphysical_fields)
    @inbounds ρ[i, j, k] = ρᵗ + δρ
end

@inline increment_value(i, j, k, grid, ::Nothing) = zero(grid)
@inline increment_value(i, j, k, grid, δ) = @inbounds δ[i, j, k]

# Adaptive-implicit vertical advection leaves part of the water's transport to the column solves, so the
# explicit update has moved too little water to weight their diffusion with: a uniform humidity
# would diffuse. The rest is evaluated at stage entry, which is exact for a uniform humidity, in
# the field that then takes the density. `nothing` where no water withholds advection.
withheld_water_increment!(::Nothing, model, velocities, Δt) = nothing

function withheld_water_increment!(deferred, model, velocities, Δt)
    names = moisture_forcing_names(model.microphysics)
    schemes = map(name -> field_advection_scheme(model.advection, name), names)
    any(scheme -> scheme isa AdaptiveImplicitVerticalAdvection, schemes) || return nothing
    grid = model.grid
    δρ = model.timestepper.substepper.scaled_thermodynamic_tendency
    prognostic = prognostic_fields(model)
    ρ = total_density(model.dynamics)
    withheld = map(names, schemes) do name, scheme
        w = implicit_advection_velocities(model.dynamics, velocities, name, model.microphysics, model.microphysical_fields).w
        withheld_vertical_advection(scheme, w, ρ, prognostic[name])
    end
    launch!(architecture(grid), grid, :xyz, _sum_withheld_increments!, δρ, grid, Δt, withheld)
    return δρ
end

@kernel function _sum_withheld_increments!(δρ, grid, Δt, withheld)
    i, j, k = @index(Global, NTuple)
    @inbounds δρ[i, j, k] = sum_withheld_increments(i, j, k, grid, Δt, zero(grid), withheld)
end

@inline sum_withheld_increments(i, j, k, grid, Δt, δρ, ::Tuple{}) = δρ

@inline function sum_withheld_increments(i, j, k, grid, Δt, δρ, withheld::Tuple)
    δρ += withheld_advection_increment(i, j, k, grid, Center(), Center(), Center(), Δt, first(withheld))
    return sum_withheld_increments(i, j, k, grid, Δt, δρ, Base.tail(withheld))
end

# Adaptive vertical advection reconstructs the compressed stage-entry density in
# cells but keeps the stage-entry face mass flux of the explicit transport.
scalar_implicit_density(model) =
    scalar_implicit_density(model.timestepper.substepper.density_cache, model.dynamics)

scalar_implicit_density(::Nothing, dynamics) = total_density(dynamics)

scalar_implicit_density(stage_entry_dry_density, dynamics) =
    StageEndDensity(total_density(dynamics), continuity_density(dynamics), stage_entry_dry_density)

# The prognostics the acoustic substep loop advances, which `scalar_substep!` therefore skips.
acoustic_prognostic_names(model) = tuple(keys(dynamics_prognostic_fields(model.dynamics))...,
                                         keys(model.momentum)...,
                                         thermodynamic_density_name(model.formulation))

# The prognostics `scalar_substep!` advances: every one the acoustic substep loop does not.
scalar_prognostic_names(model) = select_names(name -> name ∉ acoustic_prognostic_names(model), keys(prognostic_fields(model)))

#####
##### When the moisture and tracer tendencies are built: before or after the stage's acoustic loop
#####
##### `PreLoopScalarTendencies` (the default of `AcousticRungeKutta3`) builds them in `update_state!`,
##### between stages; `PostLoopScalarTendencies` (the default of `MultirateInfinitesimalStep`) rebuilds
##### them right after the stage's own loop, from its time-averaged mass flux, so that a uniform mass
##### fraction stays uniform (issue #1089; see the Compressible dynamics section of the documentation).
##### After the loop, `compute_scalar_tendencies!` rebuilds advection, closure diffusion, forcing and the
##### microphysical sources, which `update_state!` skips (`scalar_tendencies_in_update_state`), with the
##### stepper's build (`post_loop_scalar_tendency_kernel`). The flux boundary conditions and the closure's
##### own scalar sources (TKE production) are still evaluated before the loop, at the stage-entry state,
##### onto zeroed scalar tendencies, since after it they would pair stage-end velocities and θ with
##### stage-entry TKE and diffusivities. `TendencyCallsite` callbacks fire a second time after the
##### post-loop build (their momentum edits are then inert). The thermodynamic variable's condensate
##### sedimentation term feeds the loop and is still built before it, a first-order splitting difference
##### with sedimenting condensate. The transport velocity is frozen (`cache_post_loop_transport!`) after
##### the build, so the implicit remainder of the scalar update splits the velocity the explicit fraction
##### was scaled by. The loop's pressure takes the moisture tendencies of the stage before, with the
##### divergence of the mass flux they were built with (see `PostLoopScalarTendencies`).
#####

# Scalar tendencies are built in `update_state!`, between stages.
struct PreLoopScalarTendencies end

# Scalar tendencies are rebuilt after each stage's own acoustic loop. The loop's pressure needs
# the moisture and condensate tendencies before that (Section 3b of the acoustic substepper), and
# is given those of the stage before, the same transport of the mass fractions one stage earlier.
# `previous_tendencies` is where they are kept from one stage's build to the next stage's loop,
# or `nothing` for a time stepper that keeps them in storage of its own.
struct PostLoopScalarTendencies{P}
    previous_tendencies :: P
end

PostLoopScalarTendencies() = PostLoopScalarTendencies(nothing)

scalar_tendency_timing(post_loop_scalar_tendencies::Bool) =
    post_loop_scalar_tendencies ? PostLoopScalarTendencies() : PreLoopScalarTendencies()

# With fields for the tendencies of the stage before (`previous_tendency_storage`).
scalar_tendency_timing(post_loop_scalar_tendencies::Bool, grid, prognostic_fields, dynamics, moisture_forcing_names) =
    post_loop_scalar_tendencies ?
        PostLoopScalarTendencies(previous_tendency_storage(grid, prognostic_fields, dynamics, moisture_forcing_names)) :
        PreLoopScalarTendencies()

# One field per moisture and condensate density, the prognostics whose tendencies the loop's
# pressure ramps with (`moisture_forcing_names`).
function previous_tendency_storage(grid, prognostic_fields, dynamics, moisture_forcing_names)
    names = previous_tendency_names(prognostic_fields, dynamics, moisture_forcing_names)
    return NamedTuple{names}(ntuple(_ -> CenterField(grid), length(names)))
end

previous_tendency_names(prognostic_fields, dynamics, moisture_forcing_names) =
    filter(name -> name ∈ moisture_forcing_names, keys(prognostic_fields))

# A time stepper built without the model (`moisture_forcing_names = nothing`) cannot tell the
# moisture and condensate densities from the other scalars: every prognostic that the acoustic loop
# does not advance by continuity or momentum gets a field, and only theirs are written.
function previous_tendency_names(prognostic_fields, dynamics, ::Nothing)
    excluded = (keys(dynamics_prognostic_fields(dynamics))..., :ρu, :ρv, :ρw)
    return filter(name -> name ∉ excluded, keys(prognostic_fields))
end

# Keep the tendencies just built for the next stage's loop.
keep_previous_scalar_tendencies!(::Nothing, model) = nothing

function keep_previous_scalar_tendencies!(previous_tendencies, model)
    Gⁿ = model.timestepper.Gⁿ
    foreach_name(moisture_forcing_names(model.microphysics)) do name_val
        name = unval(name_val)
        copyto!(parent(previous_tendencies[name]), parent(Gⁿ[name]))
    end
    return nothing
end

# The `AcousticTimeStepper` method is in acoustic_runge_kutta_3.jl, with the abstract type.
scalar_tendencies_in_update_state(::PreLoopScalarTendencies) = true
scalar_tendencies_in_update_state(::PostLoopScalarTendencies) = false

# With `PostLoopScalarTendencies`, zero the scalar tendencies: the stage-entry sources are added to
# them before the loop, and the post-loop build adds to those.
prepare_scalar_tendencies!(::PreLoopScalarTendencies, model) = nothing

function prepare_scalar_tendencies!(::PostLoopScalarTendencies, model)
    Gⁿ = model.timestepper.Gⁿ
    foreach_name(name_val -> fill!(parent(Gⁿ[unval(name_val)]), 0), scalar_prognostic_names(model))
    return nothing
end

cache_transport_density_tendency!(::PreLoopScalarTendencies, substepper, model) =
    compute_transport_density_tendency!(substepper, model, transport_velocities(model))

cache_transport_density_tendency!(::PostLoopScalarTendencies, substepper, model) = nothing

# After the post-loop build: freeze the transport velocity it used, and evaluate the divergence of
# its mass flux, which is paired with the tendencies just built when they predict the next
# stage's (`moisture_forcing`). The loop has recovered the stage-end continuity density, so the dry
# share is formed from the stage-entry dry density the tendencies were built from.
function cache_post_loop_transport!(model)
    substepper = model.timestepper.substepper
    w_cache = substepper.time_averaged_vertical_velocity_cache
    copy_parent!(w_cache, transport_velocities(model).w)
    compute_transport_density_tendency!(substepper, model, transport_velocities(model),
                                        scalar_state_dry_density(model))
    return nothing
end

# Build the scalar tendencies with the loop's time-averaged transport velocity, fire the
# `TendencyCallsite` callbacks again, keep what the next stage's loop needs of them, freeze the
# transport velocity and assemble the stage forcing. A time stepper that left part of a scalar's
# tendency out of the build adds it while the tracers still hold their specific values
# (`complete_post_loop_scalar_tendencies!`).
compute_post_loop_scalar_tendencies!(::PreLoopScalarTendencies, model, Δt, callbacks) = nothing

function compute_post_loop_scalar_tendencies!(timing::PostLoopScalarTendencies, model, Δt, callbacks)
    tracer_density_to_specific!(model)
    prepare_post_loop_scalar_tendencies!(model.timestepper, model)
    kernel = post_loop_scalar_tendency_kernel(model.timestepper, model)
    compute_scalar_tendencies!(model, fields(model), transport_velocities(model), kernel)

    for callback in callbacks
        callback.callsite isa TendencyCallsite && callback(model)
    end

    keep_previous_scalar_tendencies!(timing.previous_tendencies, model)
    cache_post_loop_transport!(model)
    complete_post_loop_scalar_tendencies!(model.timestepper, model, Δt)
    # The assembly may read the prognostic fields (see `StateIncrement`), so the tracers are densities again.
    tracer_specific_to_density!(model)
    assemble_post_loop_stage_forcing!(model.timestepper, model, Δt)
    return nothing
end

# What a time stepper needs in hand before the post-loop build. Nothing by default.
prepare_post_loop_scalar_tendencies!(timestepper, model) = nothing

# What a time stepper's post-loop build left for after the sources and the callbacks. Nothing by default.
complete_post_loop_scalar_tendencies!(timestepper, model, Δt) = nothing

# The kernel of the post-loop build. By default the full tendency is added to what `Gⁿ` holds.
post_loop_scalar_tendency_kernel(timestepper, model) = add_scalar_tendency!

#####
##### Implicit vertical solve for the acoustic prognostics
#####

# Freeze the stage-entry advecting velocity and its weighting density so `implicit_substep!` sizes
# the withheld remainder from the state whose fluxes the slow tendencies split (invariant:
# wᴸ = wᵉ + wⁱ). The full wᴸ is cached, not the clipped wᵉ, which loses the remainder in
# saturated cells.
cache_advecting_state!(model) =
    @apply_regionally cache_advecting_state!(model.timestepper.substepper.vertical_velocity_cache,
                                             model.timestepper.substepper.density_cache, model)

cache_advecting_state!(::Nothing, ::Nothing, model) = nothing

# One launch for both copies, sized to the w array; ρ has one fewer z level, so its index
# is clamped and the top ρ value is redundantly (but harmlessly) rewritten.
@kernel function _cache_advecting_state!(w_cache, ρ_cache, w, ρ)
    i, j, k = @index(Global, NTuple)
    @inbounds w_cache[i, j, k] = w[i, j, k]
    k′ = min(k, size(ρ_cache, 3))
    @inbounds ρ_cache[i, j, k′] = ρ[i, j, k′]
end

function cache_advecting_state!(w_cache, ρ_cache, model)
    w = advecting_vertical_velocity(model.dynamics, model.velocities)
    ρ = continuity_density(model.dynamics)
    params = KernelParameters(size(parent(w_cache)), (0, 0, 0))
    launch!(architecture(model.grid), model.grid, params, _cache_advecting_state!,
            parent(w_cache), parent(ρ_cache), parent(w), parent(ρ))
    return nothing
end

# Frozen stage-entry state when the cache exists; live fields otherwise (closure-only
# solves keep their current behavior).
advecting_state(model) =
    advecting_state(model.timestepper.substepper.vertical_velocity_cache,
                    model.timestepper.substepper.density_cache, model)

advecting_state(::Nothing, ::Nothing, model) = (advecting_vertical_velocity(model.dynamics, model.velocities), continuity_density(model.dynamics))

advecting_state(w_cache, ρ_cache, model) = (w_cache, ρ_cache)

# First-order upwind flux of the stage-entry thermodynamic state carried by the implicit
# half's velocity wⁱ = (1 - s) w, density-weighted like the implicit Center-field
# coefficients so base + perturbation sum to the full-field operator.
@inline function implicit_advective_base_flux(i, j, k, grid, scheme, td, W, ρθ, ρᵈ)
    wⁱ = implicit_vertical_velocityᶜᶜᶠ(i, j, k, grid, scheme, td, W)
    ρᶠ = ℑzᵃᵃᶠ(i, j, k, grid, ρᵈ)
    θ⁻ = @inbounds ρθ[i, j, k-1] / ρᵈ[i, j, k-1]
    θ⁺ = @inbounds ρθ[i, j, k]   / ρᵈ[i, j, k]
    return Azᶜᶜᶠ(i, j, k, grid) * ρᶠ * (max(wⁱ, 0) * θ⁻ + min(wⁱ, 0) * θ⁺)
end

@kernel function _implicit_advection_base_tendency!(Gρθ, grid, scheme, td, W, ρθ, ρᵈ)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρθ[i, j, k] -= V⁻¹ᶜᶜᶜ(i, j, k, grid) *
        δzᵃᵃᶜ(i, j, k, grid, implicit_advective_base_flux, scheme, td, W, ρθ, ρᵈ)
end

# Fold the base-state part of the IMEX vertical-advection split's implicit half into the slow
# tendency: Gˢρθ gains the first-order upwind flux divergence of the frozen stage-entry (ρθ, ρᵈ)
# carried by wⁱ = (1 - s) w, so the acoustic pressure adjusts to the implicit-half transport
# inside the loop (issue #897). The perturbation part is `implicit_advection_substep!`.
add_implicit_advection_tendency!(model) =
    add_implicit_advection_tendency!(model,
        field_advection_scheme(model.advection, thermodynamic_density_name(model.formulation)))

add_implicit_advection_tendency!(model, advection) = nothing

# Without advection the thermodynamic variable is not transported, but a stage-entry mass flux
# divergence still changes ρᵈ through `Gⁿ.ρᵈ`. Compress ρᵡ with it, at the specific value of each
# cell, or the loop changes the dry air alone and ρᵡ/ρᵈ drifts. The gradient part of the flux
# divergence, M·∇(ρᵡ/ρᵈ), is advection and stays out.
@kernel function _add_compression_tendency!(Gρᵡ, ρᵡ, ρᵈ, Gρᵈ)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρᵡ[i, j, k] += safe_divide(ρᵡ[i, j, k], ρᵈ[i, j, k], zero(ρᵡ[i, j, k])) * Gρᵈ[i, j, k]
end

function add_implicit_advection_tendency!(model, ::Nothing)
    grid = model.grid
    Gⁿ = model.timestepper.Gⁿ
    θ_name = thermodynamic_density_name(model.formulation)
    ρθ = prognostic_fields(model)[θ_name]
    @apply_regionally launch!(architecture(grid), grid, :xyz, _add_compression_tendency!,
                              Gⁿ[θ_name], ρθ, continuity_density(model.dynamics), Gⁿ.ρᵈ)
    return nothing
end

function add_implicit_advection_tendency!(model, advection::AdaptiveImplicitVerticalAdvection)
    grid = model.grid
    scheme = vertical_scheme(advection)
    td = OceananigansTimeSteppers.time_discretization(scheme)
    w, ρᵈ = advecting_state(model)
    θ_name = thermodynamic_density_name(model.formulation)
    ρθ = prognostic_fields(model)[θ_name]
    @apply_regionally launch!(architecture(grid), grid, :xyz, _implicit_advection_base_tendency!,
                              model.timestepper.Gⁿ[θ_name], grid, scheme, td, w, ρθ, ρᵈ)
    return nothing
end

# The implicit half of the IMEX thermodynamic split is applied inside the acoustic loop
# (`implicit_advection_substep!`), so post-loop the thermodynamic variable keeps only
# density-weighted closure diffusion under an adaptive-implicit scheme.
postloop_thermodynamic_scheme(advection, ρ, damping...) = implicit_step_scheme(advection, ρ, damping...)
postloop_thermodynamic_scheme(::AdaptiveImplicitVerticalAdvection, ρ, damping...) = implicit_step_scheme(nothing, ρ, damping...)

@inline deferred_field_damping(::Nothing, ::Val{name}) where name = (nothing, nothing)

@inline function deferred_field_damping(deferred::NamedTuple{names}, ::Val{name}) where {names, name}
    name in names || return (nothing, nothing)
    field_deferred = getfield(deferred, name)
    return (field_deferred.bottom_damping, field_deferred.top_damping)
end

# Post-loop vertically-implicit solve of momentum and the thermodynamic variable (continuity takes
# none because its tendency is the acoustic mass-flux divergence). For a Robin boundary the
# wall source enters the right-hand side and the damping `Γ_b` enters the diagonal weighted
# by the live post-loop continuity density `diffusion_density`. This keeps the wall exchange
# and vertical diffusion coupled in one implicit step. Each field's solve combines the upwind
# remainder of adaptive implicit vertical advection with implicit closure diffusion in one
# tridiagonal system, the operator split WRF and CM1 use. The advecting velocity must be the one
# the field's slow tendency was built with (the stage-entry predictor velocities).
#
# The `Center`-located fields `(ρu, ρv, ρθ)` are solved first (one batch, see `column_solve_batch_size`)
# and `ρw` after them, so that a `ρw` boundary value that depends on the horizontal momentum can be
# refreshed in between (`refresh_bottom_vertical_momentum!`). The solves are otherwise independent.
function implicit_substep!(model, Δt_stage, rounding=RoundToNearest())
    implicit_solver = model.timestepper.implicit_solver
    isnothing(implicit_solver) && return nothing # nothing in the model is vertically implicit
    @apply_regionally implicit_center_substep!(model, implicit_solver, Δt_stage, rounding)
    refresh_bottom_vertical_momentum!(model)
    @apply_regionally implicit_vertical_momentum_substep!(model, implicit_solver, Δt_stage)
    return nothing
end

refresh_bottom_vertical_momentum!(model) = nothing

# Over terrain, `ρw`'s bottom boundary face carries the declarative `NormalFlow` Dirichlet BC
# `ρw|₁ = slopeₓ·ρu + slopeᵧ·ρv` (`w̃|₁ = 0`), while row 2 (`k = 2`) of `ρw`'s z-Face tridiagonal
# solve couples `(ρw)₂` to `(ρw)₁` through `dl(1) ≠ 0` (row 1 is an identity row, leaving `(ρw)₁`
# unchanged). Solving `ρw` against the pre-drag / pre-diffusion `(ρw)₁⁻` would diffuse `(ρw)₂` toward
# it before `update_state!` resets `(ρw)₁` to `slope·ρu⁺`, injecting a spurious `w̃₂` shear oscillation
# over steep slopes. `fill_horizontal_velocity_halos!`, called outside `@apply_regionally`, first fills
# `(ρu, ρv)`'s vertical (`k = 0`) and horizontal (including MPI/panel seam `N + 1`) halos and then
# fills `ρw`, writing `(ρw)₁` via its bottom `NormalFlow` BC.
refresh_bottom_vertical_momentum!(model::TerrainCompressibleAcousticModel) =
    fill_horizontal_velocity_halos!(model.momentum, boundary_condition_args(model)...)

function implicit_center_requests(model, w, diffusion_density)
    prognostic = prognostic_fields(model)
    deferred = deferred_vertical_boundary_fluxes(model.timestepper)

    ρu_scheme = implicit_step_scheme(model.advection.momentum, diffusion_density, deferred_field_damping(deferred, Val(:ρu))...)
    ρv_scheme = implicit_step_scheme(model.advection.momentum, diffusion_density, deferred_field_damping(deferred, Val(:ρv))...)

    θ_name = thermodynamic_density_name(model.formulation)
    θ_advection = field_advection_scheme(model.advection, θ_name)
    θ_scheme = postloop_thermodynamic_scheme(θ_advection, diffusion_density, deferred_field_damping(deferred, Val(θ_name))...)
    θ_velocities = merge(slow_thermodynamic_velocities(model), (; w))

    # One request per field: (field, closure tracer index, scheme, velocities).
    return ((prognostic.ρu, nothing, ρu_scheme, (; w)),
            (prognostic.ρv, nothing, ρv_scheme, (; w)),
            (prognostic[θ_name], closure_scalar_index(model, θ_name), θ_scheme, θ_velocities))
end

function implicit_vertical_momentum_request(model, w, diffusion_density)
    prognostic = prognostic_fields(model)
    ρw_scheme = implicit_step_scheme(model.advection.momentum, diffusion_density)
    return (prognostic.ρw, nothing, ρw_scheme, (; w))
end

function run_implicit_substep_requests!(requests, model, implicit_solver, Δt, ρᵈ)
    scratch = implicit_step_scratch(model.timestepper.substepper, implicit_solver)
    implicit_steps_in_place!(requests, implicit_solver, scratch, model.closure, model.closure_fields,
                             model.clock, fields(model), Δt, ρᵈ)
    return nothing
end

# What the post-loop solves share: the frozen stage-entry `(w, ρᵈ)` of the advective split, so that
# its explicit and implicit halves partition one transport (momentum and the thermodynamic variable
# are continuity-density-weighted, ρu = ρᵈ u, ρθ = ρᵈ θ); the *live* continuity density that weights
# the diffusion half, which reconstructs u and θ from the prognostic the acoustic loop has just
# advanced and has no explicit fraction to pair with the frozen state; and the step in the float
# type of the grid, since it enters every coefficient of the column sweeps.
function implicit_substep_state(model, Δt_stage)
    w, ρᵈ = advecting_state(model)
    diffusion_density = continuity_density(model.dynamics)
    grid = model.grid
    Δt = kernel_time_step(architecture(grid), grid, Δt_stage)
    return w, ρᵈ, diffusion_density, Δt
end

function implicit_center_substep!(model, implicit_solver, Δt_stage, rounding)
    w, ρᵈ, diffusion_density, Δt = implicit_substep_state(model, Δt_stage)
    θ_name = thermodynamic_density_name(model.formulation)

    apply_deferred_vertical_boundary_fluxes!(deferred_vertical_boundary_fluxes(model.timestepper),
                                             prognostic_fields(model), (:ρu, :ρv, θ_name), model.grid, Δt,
                                             rounding, model.clock)
    ρu_req, ρv_req, θ_req = implicit_center_requests(model, w, diffusion_density)
    run_implicit_substep_requests!([ρu_req, ρv_req, θ_req], model, implicit_solver, Δt, ρᵈ)
    return nothing
end

function implicit_vertical_momentum_substep!(model, implicit_solver, Δt_stage)
    w, ρᵈ, diffusion_density, Δt = implicit_substep_state(model, Δt_stage)
    ρw_req = implicit_vertical_momentum_request(model, w, diffusion_density)
    run_implicit_substep_requests!([ρw_req], model, implicit_solver, Δt, ρᵈ)
    return nothing
end
