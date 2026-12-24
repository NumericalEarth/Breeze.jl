using KernelAbstractions: @kernel, @index

using Oceananigans: prognostic_fields, fields, architecture, TendencyCallsite, CenterField
using Oceananigans.Advection: AdaptiveImplicitVerticalAdvection, vertical_scheme,
                              implicit_vertical_velocityᶜᶜᶠ
using Oceananigans.Operators: Azᶜᶜᶠ, δzᵃᵃᶜ, V⁻¹ᶜᶜᶜ, ℑzᵃᵃᶠ
using Oceananigans.Utils: launch!, KernelParameters

using Breeze.AtmosphereModels:
    AtmosphereModel,
    moisture_forcing_names,
    advecting_vertical_velocity,
    continuity_density,
    StageEndDensity,
    total_density,
    thermodynamic_density_name,
    transport_velocities,
    field_advection_scheme,
    closure_scalar_index,
    dynamics_prognostic_fields,
    implicit_advection_velocities,
    implicit_step_scheme,
    implicit_sedimentation_step!,
    compute_scalar_tendencies!,
    add_scalar_tendency!,
    tracer_density_to_specific!,
    tracer_specific_to_density!

using Oceananigans.Solvers: BatchedTridiagonalSolver
using Breeze.CompressibleEquations: CompressibleDynamics, implicit_steps_in_place!, implicit_step_scratch,
                                     compute_transport_density_tendency!, scalar_state_dry_density,
                                     moisture_diffusion_tendency, moisture_forcing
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
# from: the next acoustic loop rebuilds it, and the implicit remainder in `stage_scalar_implicit_steps!` (and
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
# tracers). Their implicit solves follow, with those of momentum and the thermodynamic variable, in
# `acoustic_stage_implicit_solves!`. `kernel_Δt` is `Δt_stage` as the kernels take it (`kernel_time_step`).
function scalar_substep!(model, Δt_stage, kernel_Δt, rounding)
    U⁰ = stage_start_state(model.timestepper, model)
    explicit_scalar_substeps!(model, scalar_prognostic_names(model), U⁰, kernel_Δt, rounding)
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

# The implicit solve of the scalar `name`: (field, closure tracer index, scheme, velocities). The
# explicit tendency advected the species with the full transport velocity, dynamical plus
# microphysical (terminal), so the implicit half must split the same combined velocity, or
# precipitating species lose the withheld fraction of their sedimentation flux wherever the split
# engages (issue #914); `implicit_advection_velocities` forms that sum and lets the implicit
# remainder carry sedimenting condensate out through the bottom.
function scalar_implicit_request(model, name, velocities)
    advection = field_advection_scheme(model.advection, name)
    w = implicit_advection_velocities(model.dynamics, velocities, name, model.microphysics, model.microphysical_fields)
    return (prognostic_fields(model)[name], closure_scalar_index(model, name), implicit_step_scheme(advection), w)
end

function scalar_implicit_steps!(requests, substepper, implicit_solver, closure, closure_fields, clock, model_fields,
                                Δt, density)
    scratch = implicit_step_scratch(substepper, implicit_solver)
    implicit_steps_in_place!(requests, implicit_solver, scratch, closure, closure_fields, clock, model_fields, Δt, density)
    return nothing
end

# The density that weights the scalars' implicit solves: the stage-entry total density at the
# faces and, in the cells, that density compressed as the acoustic loop compressed the dry air
# (`StageEndDensity`), so that the solve sees the mass fraction the explicit update produced.
# The stage-entry dry density is only kept under adaptive implicit vertical advection
# (`cache_advecting_state!`); without it the solves are weighted with the stage-entry density.
# TODO: weight the closure-diffusion-only solves with the stage-end density too, which needs the
# stage-entry dry density kept whenever the scalars take an implicit solve.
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

@regional PostLoopScalarTendencies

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
        copy_parent!(previous_tendencies[name], Gⁿ[name])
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
    foreach_name(scalar_prognostic_names(model)) do name_val
        tendency = Gⁿ[unval(name_val)]
        @apply_regionally fill!(parent(tendency), 0)
    end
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
    @apply_regionally tracer_density_to_specific!(model)
    prepare_post_loop_scalar_tendencies!(model.timestepper, model)
    kernel = post_loop_scalar_tendency_kernel(model.timestepper, model)
    @apply_regionally compute_scalar_tendencies!(model, fields(model), transport_velocities(model), kernel)

    for callback in callbacks
        callback.callsite isa TendencyCallsite && callback(model)
    end

    keep_previous_scalar_tendencies!(timing.previous_tendencies, model)
    cache_post_loop_transport!(model)
    complete_post_loop_scalar_tendencies!(model.timestepper, model, Δt)
    # The assembly may read the prognostic fields (see `StateIncrement`), so the tracers are densities again.
    @apply_regionally tracer_specific_to_density!(model)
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

# Freeze the stage-entry advecting velocity and its weighting density so `dynamical_implicit_steps!` sizes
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
postloop_thermodynamic_scheme(advection, ρ) = implicit_step_scheme(advection, ρ)
postloop_thermodynamic_scheme(::AdaptiveImplicitVerticalAdvection, ρ) = implicit_step_scheme(nothing, ρ)

#####
##### Vertical diffusion of heat and moisture ahead of the acoustic loop
#####
##### A solve after the loop changes ρθ at constant density, which leaves the pressure of a thin layer next to a heated
##### surface hundreds of pascals out of hydrostatic balance, a false horizontal force over slopes. Here the same
##### backward Euler solve takes the state the stage would reach without its acoustic part, U⁰ + Δt G for both ρθ and
##### the dry density (whose G holds the mass gained in earlier stages, as that of ρθ does), and its increment
##### joins the slow forcing G, so that the loop adjusts the pressure as the heat is mixed.
#####

# A closure whose hooks around the thermodynamic solve read the state after the loop keeps the solve there
diffuses_heat_before_loop(model) = diffuses_heat_before_loop(model.timestepper, model.timestepper.implicit_solver, model.closure_fields)
diffuses_heat_before_loop(timestepper, implicit_solver, closure_fields) = false

function add_implicit_diffusion_tendency!(model, U⁰, Δt_stage)
    diffuses_heat_before_loop(model) || return nothing
    @apply_regionally launch_implicit_diffusion_tendencies!(model, U⁰, Δt_stage)
    return nothing
end

# The moisture is solved again after the loop, with the rest of its tendency. What is formed here is only the
# diffusion that the pressure of the loop ramps with (`moisture_diffusion_tendency`).
function launch_implicit_diffusion_tendencies!(model, U⁰, Δt_stage)
    ts = model.timestepper
    substepper = ts.substepper
    grid = model.grid
    arch = architecture(grid)
    Δt = kernel_time_step(arch, grid, Δt_stage)
    ρc = substepper.density_potential_temperature_predictor
    ρᵈ = substepper.density_predictor
    ρᵈ⁰ = U⁰.ρᵈ

    θ_name = thermodynamic_density_name(model.formulation)
    G = ts.Gⁿ[θ_name]
    solve_implicit_diffusion!(ρc, ρᵈ, model, θ_name, U⁰[θ_name], G, ρᵈ⁰, ts.Gⁿ.ρᵈ, Δt)
    launch!(arch, grid, :xyz, _add_diffusion_tendency!, G, ρc, U⁰[θ_name], Δt)

    q_name = moisture_prognostic_name(model.microphysics)
    Gq = moisture_forcing(ts, model, q_name)
    solve_implicit_diffusion!(ρc, ρᵈ, model, q_name, U⁰[q_name], Gq, ρᵈ⁰, substepper.transport_density_tendency, Δt)
    launch!(arch, grid, :xyz, _store_diffusion_tendency!, moisture_diffusion_tendency(ts, model), ρc, U⁰[q_name], Gq, Δt)
    return nothing
end

# The backward Euler solve for ρc = ρc⁰ + Δt G, which is mixed with the density ρ = ρ⁰ + Δt Gρ
function solve_implicit_diffusion!(ρc, ρ, model, name, ρc⁰, G, ρ⁰, Gρ, Δt)
    grid = model.grid
    arch = architecture(grid)
    launch!(arch, grid, :xyz, _rk3_substep!, ρc, ρc⁰, G, Δt)
    launch!(arch, grid, :xyz, _rk3_substep!, ρ, ρ⁰, Gρ, Δt)
    requests = [(ρc, closure_scalar_index(model, name), implicit_step_scheme(nothing, ρ), nothing)]
    implicit_solver = model.timestepper.implicit_solver
    scratch = implicit_step_scratch(model.timestepper.substepper, implicit_solver)
    implicit_steps_in_place!(requests, implicit_solver, scratch, model.closure, model.closure_fields,
                             model.clock, fields(model), Δt, ρ)
    return nothing
end

@kernel function _add_diffusion_tendency!(G, ρc, ρc⁰, Δt)
    i, j, k = @index(Global, NTuple)
    @inbounds G[i, j, k] += (ρc[i, j, k] - (ρc⁰[i, j, k] + Δt * G[i, j, k])) / Δt
end

@kernel function _store_diffusion_tendency!(D, ρc, ρc⁰, G, Δt)
    i, j, k = @index(Global, NTuple)
    @inbounds D[i, j, k] = (ρc[i, j, k] - (ρc⁰[i, j, k] + Δt * G[i, j, k])) / Δt
end

# The vertically implicit solves of a stage, after its acoustic loop and the explicit update of the
# scalars, in the order of every time stepper (`implicit_solves_with_closure_hooks!`): the closure's
# prognostics that ask for it (the TKE) first, then momentum and the other scalars, the content of the
# condensate the scalars' solves sedimented, and the thermodynamic variable last, with the closure's
# hooks around them. Continuity takes no solve: its tendency is the acoustic mass-flux divergence.
# Each field's solve combines the upwind remainder of adaptive implicit vertical advection with
# implicit closure diffusion in one tridiagonal system, the operator split WRF and CM1 use. The
# solves of momentum and the thermodynamic variable, and those of the scalars, are each batched
# (several fields per column thread): no field's implicit coefficients depend on another's solve.
acoustic_stage_implicit_solves!(model, Δt_stage) =
    acoustic_stage_implicit_solves!(model, model.timestepper.implicit_solver, Δt_stage)

# No implicit solver ⇒ nothing in the model is vertically implicit.
acoustic_stage_implicit_solves!(model, ::Nothing, Δt_stage) = nothing

function acoustic_stage_implicit_solves!(model, implicit_solver, Δt_stage)
    acoustic = acoustic_prognostic_names(model)
    momentum = keys(model.momentum)
    θ = thermodynamic_density_name(model.formulation)
    solved(name) = name ∈ momentum || name ∉ acoustic
    function solve!(names)
        dynamical = filter(name -> name ∈ momentum || name === θ, names)
        scalars = filter(name -> name ∉ acoustic, names)
        isempty(dynamical) || @apply_regionally dynamical_implicit_steps!(model, implicit_solver, dynamical, Δt_stage)
        isempty(scalars) || @apply_regionally stage_scalar_implicit_steps!(model, implicit_solver, scalars, Δt_stage)
        return nothing
    end
    sediment!() = @apply_regionally scalar_implicit_sedimentation_step!(model, Δt_stage)
    implicit_solves_with_closure_hooks!(solve!, solved, sediment!, model, Δt_stage)
    return nothing
end

# The solves of the momentum components and of the thermodynamic variable among `names`
function dynamical_implicit_steps!(model, implicit_solver, names, Δt_stage)
    # Momentum and the thermodynamic variable are continuity-density-weighted (ρu = ρᵈ u, ρθ = ρᵈ θ).
    # Frozen stage-entry (w, ρᵈ), so the explicit and implicit halves partition one transport.
    w, ρᵈ = advecting_state(model)

    # The diffusion half of each row is weighted with the *live* continuity density instead: it
    # reconstructs u and θ from the prognostic the acoustic loop has just advanced, and unlike the
    # advective split it has no explicit fraction to pair with the frozen state.
    diffusion_density = continuity_density(model.dynamics)

    # The step enters every coefficient of the column sweeps: in the float type of the grid.
    grid = model.grid
    Δt = kernel_time_step(architecture(grid), grid, Δt_stage)

    prognostic = prognostic_fields(model)
    momentum_scheme = implicit_step_scheme(model.advection.momentum, diffusion_density)

    θ_name = thermodynamic_density_name(model.formulation)
    θ_advection = field_advection_scheme(model.advection, θ_name)
    θ_scheme = postloop_thermodynamic_scheme(θ_advection, diffusion_density)
    θ_velocities = merge(slow_thermodynamic_velocities(model), (; w))

    # One request per field: (field, closure tracer index, scheme, velocities).
    request(name) = name === θ_name ? (prognostic[θ_name], closure_scalar_index(model, θ_name), θ_scheme, θ_velocities) :
                                      (prognostic[name], nothing, momentum_scheme, (; w))
    solved_before_loop(name) = name === θ_name && diffuses_heat_before_loop(model)
    requests = [request(name) for name in names if !solved_before_loop(name)]

    scratch = implicit_step_scratch(model.timestepper.substepper, implicit_solver)
    implicit_steps_in_place!(requests, implicit_solver, scratch, model.closure, model.closure_fields,
                             model.clock, fields(model), Δt, ρᵈ)

    return nothing
end

# The solves of the scalars `names`. Water species and tracers advect as mass fractions of the total
# density ρ = ρᵈ + Σρˣ (see `scalar_tendency`), so the implicit solve is weighted with the same density;
# only `update_state!` refreshes `total_density`, so it still holds the value the tendencies were
# built with, which is the density of the mass flux through the faces. The cells have been
# compressed by the acoustic loop since (see `scalar_implicit_density`). The vertical velocity is
# frozen for the same reason (`cache_transport_velocity!`): the acoustic loop has already overwritten
# the live time-averaged field with this stage's average, while `Gⁿ` was scaled by the previous one.
function stage_scalar_implicit_steps!(model, implicit_solver, names, Δt_stage)
    grid = model.grid
    kernel_Δt = kernel_time_step(grid.architecture, grid, Δt_stage)
    velocities = tendency_transport_velocities(model)
    requests = map(name -> scalar_implicit_request(model, name, velocities), names)
    scalar_implicit_steps!(requests, model.timestepper.substepper, implicit_solver, model.closure, model.closure_fields,
                           model.clock, fields(model), kernel_Δt, scalar_implicit_density(model))
    return nothing
end

# The scalars' solves have just moved sedimenting condensate implicitly; move its latent content with
# it, from the state the solves produced and with the same frozen velocity and density (see
# `implicit_sedimentation_step!`). The thermodynamic variable's solve follows, so the moved content
# takes the same closure diffusion as the rest of the field; its implicit vertical transport ran
# inside the substep loop, before this step (a first-order splitting difference).
scalar_implicit_sedimentation_step!(model, Δt_stage) =
    implicit_sedimentation_step!(model, Δt_stage, tendency_transport_velocities(model), model.formulation,
                                 scalar_implicit_density(model))

#####
##### The state update between the stages of a multistage step
#####

# The update after the first stage checks the radiation schedule (`update_state!`), and those after the later stages
# update the radiation between its solves, so that a step checks the schedule once (as in `SSPRungeKutta3`).
update_stage_state!(model, callbacks, stage) =
    stage == 1 ? update_state!(model, callbacks; compute_tendencies = true) :
                 AtmosphereModels.update_state_between_radiation_solves!(model, callbacks)
