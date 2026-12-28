using KernelAbstractions: @kernel, @index

using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Grids: Center
using Oceananigans.Operators: div_xyᶜᶜᶜ
using Oceananigans: TendencyCallsite
using Oceananigans.Utils: time_difference_in_seconds

using Oceananigans.TimeSteppers:
    AbstractTimeStepper,
    next_time,
    tick_stage!,
    update_state!,
    compute_flux_bc_tendencies!,
    step_lagrangian_particles!

using Oceananigans.TurbulenceClosures: step_closure_prognostics!

using Breeze.AtmosphereModels: AtmosphereModels, AtmosphereModel, SlowDynamics, microphysics_model_update!,
                                compute_closure_tendencies!, add_explicit_vertical_fluxes!, refreshes_state_after_update, invalid_time_step,
                                continuity_density, thermodynamic_density, SingleStateRecombination

using Breeze.CompressibleEquations:
    CompressibleEquations,
    CompressibleDynamics,
    SplitExplicitTimeDiscretization,
    TerrainCompressibleDynamics,
    AcousticSubstepper,
    WickerSkamarock3,
    stage_fractions,
    acoustic_rk3_substep_loop!,
    prepare_acoustic_cache!,
    freeze_linearization_state!,
    seed_time_averaged_velocities!,
    div_xy_ρUθ

# Outer time steppers that drive the acoustic substep loop. Subtypes carry `U⁰`, `Gⁿ`,
# `implicit_solver` and `substepper`.
abstract type AcousticTimeStepper <: AbstractTimeStepper end

"""
$(TYPEDEF)

Wicker–Skamarock third-order Runge–Kutta time stepper
([Wicker and Skamarock (2002)](@cite WickerSkamarock2002)) with linearized
acoustic substepping for fully compressible dynamics. Stage fractions
``β = (1/3, 1/2, 1)``. It is the default for a split-explicit time discretization.
Each stage:

  1. Re-evaluates slow tendencies (advection + Coriolis + closure +
     forcing only — PGF and buoyancy are handled inside the substep
     loop in linearized form).
  2. Runs an inner substep loop that evolves linearized acoustic
     perturbations from the RK stage-entry state, initialized with a
     rewind term so every stage still advances from the outer-step-start
     prognostic state.

The acoustic substep loop is in
[`acoustic_rk3_substep_loop!`](@ref); see
[`AcousticSubstepper`](@ref) for the substepper's storage and
parameters.

Fields
======

- `β₁, β₂, β₃`: Stage fractions (1/3, 1/2, 1).
- `U⁰`: Storage for state at the beginning of the outer time-step.
- `Gⁿ`: Slow-tendency fields, recomputed each stage.
- `implicit_solver`: Optional solver for the vertically-implicit pieces — closure diffusion
  and the adaptive-implicit vertical-advection remainder.
- `substepper`: [`AcousticSubstepper`](@ref) for the linearized acoustic
  substep loop.
- `rounding`: Round-off treatment of the final stage's update, [`RoundToNearest`](@ref)
  or [`StochasticRounding`](@ref Breeze.RoundingTreatments.StochasticRounding).
- `scalar_tendencies`: when the moisture and tracer tendencies are built,
  `PreLoopScalarTendencies` (between stages, the default) or
  `PostLoopScalarTendencies` (after each stage's own acoustic loop).
- `closure_storage`: what a turbulence closure keeps from stage to stage for its energy budget
  (see `StageRecombination`); `nothing` otherwise.
"""
struct AcousticRungeKutta3{FT, U0, TG, TI, AS, R, ST, CS} <: AcousticTimeStepper
    β₁ :: FT
    β₂ :: FT
    β₃ :: FT
    U⁰ :: U0
    Gⁿ :: TG
    implicit_solver :: TI
    substepper :: AS
    rounding :: R
    scalar_tendencies :: ST
    closure_storage :: CS
end

AtmosphereModels.stage_abscissae(ts::AcousticRungeKutta3) = (ts.β₁, ts.β₂)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct an `AcousticRungeKutta3` time stepper for fully compressible dynamics.

`Gⁿ` and `U⁰` may be supplied to alias another stepper's tendency storage instead of
allocating fresh fields (used by the native-stepper adiabatic-balance twin).

`rounding` sets the round-off treatment of the step's final update (default:
[`RoundToNearest`](@ref)). Every Wicker–Skamarock stage restarts from ``Uⁿ``, so only the third
stage's rounding reaches ``Uⁿ⁺¹``: with [`StochasticRounding`](@ref Breeze.RoundingTreatments.StochasticRounding), the recovery of the acoustic
prognostics from their stage-entry values plus the accumulated perturbations, and the update
``u⁰ + Δt G`` of the other scalars, are rounded stochastically in the third stage. The
perturbations themselves, the first two stages, and the vertically-implicit solves stay
round-to-nearest.

`post_loop_scalar_tendencies = true` rebuilds the moisture and tracer tendencies after each
stage's own acoustic loop, with that loop's time-averaged transport velocity, instead of
between stages with the preceding loop's (see `PostLoopScalarTendencies`). The loop's pressure
then takes the moisture tendencies of the stage before, which are kept in a field for each
moisture and condensate density. `moisture_forcing_names` names those densities; `AtmosphereModel` provides them. With `nothing`
every prognostic that the loop does not advance gets a field.

`deferred_vertical_flux_names` names prognostic fields whose vertical (`bottom` and `top`) flux
boundary conditions are evaluated at stage entry into `substepper.vertical_boundary_flux_cache`
when an implicit solver is active. Prescribed and filtered fluxes enter the slow forcing
before stage assembly. The acoustic loop predicts the combined diffusion and bulk exchange
rates. The final column solve applies both by backward Euler with frozen transfer coefficients.
This part of the update is first order in time, even with a higher-order outer scheme.
"""
function AcousticRungeKutta3(grid, prognostic_fields;
                             dynamics,
                             implicit_solver::TI = nothing,
                             cache_advecting_state = false,
                             Gⁿ::TG = map(similar, prognostic_fields),
                             U⁰::U0 = map(similar, prognostic_fields),
                             rounding = RoundToNearest(),
                             post_loop_scalar_tendencies = false,
                             moisture_forcing_names = nothing,
                             microphysical_names = (),
                             deferred_vertical_flux_names = ()) where {TI, TG, U0}

    FT = eltype(grid)
    rounding = materialize_rounding(rounding, grid.architecture)
    R = typeof(rounding)
    scalar_tendencies = scalar_tendency_timing(post_loop_scalar_tendencies, grid, prognostic_fields, dynamics,
                                               moisture_forcing_names)
    ST = typeof(scalar_tendencies)

    # Stage fractions come from the outer-scheme interface. Today the only
    # supported subtype is WickerSkamarock3 with canonical (1/3, 1/2, 1).
    β = stage_fractions(WickerSkamarock3())
    β₁ = FT(β[1])
    β₂ = FT(β[2])
    β₃ = FT(β[3])

    substepper = build_acoustic_substepper(grid, dynamics, prognostic_fields;
                                           implicit_solver, cache_advecting_state, deferred_vertical_flux_names)
    AS = typeof(substepper)

    return AcousticRungeKutta3{FT, U0, TG, TI, AS, R, ST, Nothing}(β₁, β₂, β₃, U⁰, Gⁿ,
                                                                   implicit_solver, substepper, rounding,
                                                                   scalar_tendencies, nothing)
end

# Every Wicker–Skamarock stage starts from Uⁿ: as a multirate infinitesimal step, stage i recombines
# the state Uⁿ alone and the slow tendency of the stage before it alone, Yᵢ = Uⁿ + βᵢ Δt S(Yᵢ₋₁).
# Nothing is kept from stage to stage, so the storage is that of a single stage.
function AtmosphereModels.materialize_closure_stage_storage(ts::AcousticRungeKutta3, closure_fields, closure, grid)
    storage = build_closure_stage_storage(closure_fields, closure, grid, 1)
    return AcousticRungeKutta3(ts.β₁, ts.β₂, ts.β₃, ts.U⁰, ts.Gⁿ, ts.implicit_solver, ts.substepper, ts.rounding,
                               ts.scalar_tendencies, storage)
end

AtmosphereModels.closure_stage_storage(ts::AcousticRungeKutta3) = ts.closure_storage

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The [`SingleStateRecombination`](@ref Breeze.AtmosphereModels.SingleStateRecombination) of the Wicker–Skamarock
stage of fraction `β`: the state Uⁿ alone (weight 1) and the slow tendency of the stage before it alone.
"""
function wicker_skamarock_recombination(ts::AcousticRungeKutta3, β)
    i = β == ts.β₁ ? 1 : β == ts.β₂ ? 2 : 3
    return SingleStateRecombination(i, 3, ts.closure_storage)
end

# Before the stage's forcing is assembled, with the momentum of the state the stage starts from in the
# prognostic fields and the closure's conversions those of that state (see `closure_before_stage_combination!`).
closure_before_acoustic_stage!(ts::AcousticRungeKutta3, model, Δt_stage, β) =
    closure_before_stage_combination!(model.closure_fields, model.closure, model, Δt_stage,
                                      wicker_skamarock_recombination(ts, β))

# The stage solves the closure's prognostics first, then momentum and the scalars, the thermodynamic variable
# last (`acoustic_stage_implicit_solves!`), as every time stepper does
AtmosphereModels.closure_prognostics_solved_first(::AtmosphereModel{<:CompressibleDynamics, <:Any, <:Any, <:AcousticTimeStepper}) = true

@regional AcousticRungeKutta3

function AtmosphereModels.validate_velocity_stepping(dynamics::CompressibleDynamics, timestepper)
    timestepper isa AcousticRungeKutta3 ||
        throw(ArgumentError("velocity-form momentum advection requires AcousticRungeKutta3 with CompressibleDynamics"))
    dynamics isa TerrainCompressibleDynamics &&
        throw(ArgumentError("velocity-form momentum advection does not support terrain-following coordinates yet"))
    return nothing
end

# The substepper every `AcousticTimeStepper` drives, built from the model's prognostic fields.
# Only the post-loop implicit solve needs a cache to separate wall exchange from slow forcing.
function build_acoustic_substepper(grid, dynamics, prognostic_fields;
                                   implicit_solver = nothing,
                                   cache_advecting_state = false,
                                   deferred_vertical_flux_names = ())
    deferred_names = isnothing(implicit_solver) ? () : deferred_vertical_flux_names
    return AcousticSubstepper(grid, dynamics.time_discretization;
                              cache_advecting_state,
                              deferred_vertical_flux_fields = prognostic_fields[deferred_names],
                              predicts_vertical_stress = dynamics isa TerrainCompressibleDynamics,
                              prognostic_momentum = (ρu = prognostic_fields.ρu,
                                                     ρv = prognostic_fields.ρv,
                                                     ρw = prognostic_fields.ρw))
end

AtmosphereModels.deferred_vertical_boundary_fluxes(ts::AcousticTimeStepper) =
    ts.substepper.vertical_boundary_flux_cache

#####
##### Adaptive-implicit vertical advection split time step
#####

# An `AtmosphereModel` stepped by `AcousticRungeKutta3`; the free parameter is the
# architecture, so `BreezeReactantExt` can specialize on `{<:ReactantState}`.
const CompressibleAcousticModel{Arc} = AtmosphereModel{<:CompressibleDynamics, <:Any, Arc, <:AcousticTimeStepper}

# Stage fractions, and the increment each stage adds to the clock. `ifelse` rather than
# branching: `clock.stage` is traced under Reactant.
@inline stage_fraction(ts, stage) = ifelse(stage == 1, ts.β₁, ifelse(stage == 2, ts.β₂, ts.β₃))
@inline stage_increment(ts, stage) = ifelse(stage == 1, ts.β₁, ifelse(stage == 2, ts.β₂ - ts.β₁, 1 - ts.β₂))
@inline final_stage_increment(ts::AcousticRungeKutta3) = stage_increment(ts, 3)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The adaptive-implicit split time step for the *next* Wicker–Skamarock stage, so the explicit
velocity fraction frozen into `Gⁿ` pairs with the implicit fraction the next stage applies.
Stage 1 of step ``n`` is evaluated before ``Δtₙ`` is known and deliberately uses ``β₁ Δtₙ₋₁``;
the cost is confined to CFL targeting on one stage when ``Δt`` changes (see
`maybe_prepare_first_time_step!` for the cold-start seeding).
"""
@inline function Oceananigans.Advection.adaptive_advection_timestep(timestepper::AcousticRungeKutta3, clock)
    stage = clock.stage
    completed = ifelse(stage == 1, 3, stage - 1)
    Δt = clock.last_stage_Δt / stage_increment(timestepper, completed)
    Δt_stage = stage_fraction(timestepper, stage) * Δt
    Δt_last = stage_fraction(timestepper, stage) * clock.last_Δt
    return ifelse(isfinite(Δt_stage), Δt_stage, Δt_last)
end

# Stages 2 and 3 update from U⁰. The tendencies of stage 1 are built at the end of the
# previous step, when the current state is the coming Uⁿ.
@inline AtmosphereModels.stage_starts_from_initial_state(::AcousticRungeKutta3, clock) = clock.stage > 1
@inline AtmosphereModels.initial_state_fields(timestepper::AcousticRungeKutta3, model) = timestepper.U⁰

#####
##### One stage of the outer scheme
#####

assemble_stage_forcing!(::AcousticRungeKutta3, model, Δt) = nothing
assemble_post_loop_stage_forcing!(::AcousticRungeKutta3, model, Δt) = nothing

# Wicker–Skamarock re-linearizes the fast operator about each stage's entry state.
refresh_stage_linearization!(::AcousticRungeKutta3, substepper, model) = prepare_acoustic_cache!(substepper, model)

# The round-off treatment of the acoustic loop's recovery of the full state, given the stage's.
acoustic_loop_rounding(timestepper, rounding) = rounding

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Run one stage of an acoustically substepped time stepper, over the interval `β * Δt`: complete
the slow tendencies built by `update_state!`, then execute the linearized-acoustic substep loop,
then update remaining scalars. The stage's updates are rounded with the round-off treatment `rounding`.
With `PostLoopScalarTendencies` the scalar tendencies are rebuilt between the loop and the
scalar update, and `callbacks` with a `TendencyCallsite` fire again on them.
"""
function acoustic_rk3_substep!(model::AtmosphereModel, Δt, β, rounding = RoundToNearest(), callbacks = ())
    ts = model.timestepper
    substepper = ts.substepper
    U⁰ = stage_start_state(ts, model)

    # Per-stage cache prep. The linearization coefficients are refreshed
    # to the current RK stage-entry state; the substep perturbations are
    # initialized with a rewind term inside the substep loop so the
    # WS-RK3 invariant still starts from Uⁿ.
    @noinline refresh_stage_linearization!(ts, substepper, model)
    @noinline cache_advecting_state!(model)

    # `update_state!` built the slow tendencies (advection + Coriolis + diffusion; PGF and
    # buoyancy are excluded — those are handled inside the substep loop in linearized form
    # about the RK stage-entry state). Add the boundary flux and closure tendencies to them.
    # With `PostLoopScalarTendencies`, `update_state!` built no scalar tendencies: zero them
    # first, so the boundary flux and closure sources are what the post-loop build adds to.
    @noinline prepare_scalar_tendencies!(ts.scalar_tendencies, model)
    @noinline compute_flux_bc_tendencies!(model)
    @noinline add_explicit_vertical_fluxes!(model)
    @noinline compute_closure_tendencies!(model)
    @noinline closure_before_acoustic_stage!(ts, model, kernel_time_step(model.grid.architecture, model.grid, β * Δt), β)

    # Base-state part of the IMEX vertical-advection split's implicit half (a no-op unless
    # the thermodynamic scheme is adaptive-implicit); the perturbation part is solved per
    # substep inside the loop, dispatched on the scheme type.
    @noinline add_implicit_advection_tendency!(model)

    # Combine the stored stage tendencies and increments into this stage's slow forcing and
    # start state (a no-op for Wicker–Skamarock RK3, whose stages all start from Uⁿ and apply
    # only the latest tendency). With `PostLoopScalarTendencies` the scalars are assembled after
    # the loop, from their post-loop tendencies.
    @noinline assemble_stage_forcing!(ts, model, Δt)

    # Linearized acoustic substep loop: Nτ substeps of size Δτ = Δt/N.
    θ_advection = field_advection_scheme(model.advection, thermodynamic_density_name(model.formulation))
    acoustic_rk3_substep_loop!(model, substepper, Δt, β, U⁰, θ_advection, acoustic_loop_rounding(ts, rounding))

    # With `PostLoopScalarTendencies`, build the scalar tendencies now, with the transport
    # velocity this loop just averaged, and assemble the scalars' stage forcing from them
    # (see acoustic_substep_helpers.jl).
    @noinline compute_post_loop_scalar_tendencies!(ts.scalar_tendencies, model, Δt, callbacks)

    # The explicit update of the remaining scalars (tracers), which the acoustic loop does not advance
    @noinline scalar_rk3_substep!(model, β * Δt, rounding)

    # The deferred stage-entry vertical boundary fluxes and the vertically implicit solves of the stage over β Δt, the closure's prognostics first and the
    # thermodynamic variable last, with the closure's hooks around them: the implicit remainder of
    # adaptive implicit vertical advection combined with vertically-implicit closure diffusion. A no-op
    # when the timestepper has no implicit solver.
    @noinline acoustic_stage_implicit_solves!(model, β * Δt, rounding)

    return nothing
end

#####
##### Scalar update with time-averaged velocities
#####

function scalar_rk3_substep!(model::AtmosphereModel, Δt_stage, rounding)
    grid = model.grid
    kernel_Δt = kernel_time_step(grid.architecture, grid, Δt_stage)
    return @apply_regionally scalar_substep!(model, Δt_stage, kernel_Δt, rounding)
end

# Round-to-nearest keeps the original kernel, so the default is bitwise unchanged.
launch_rk3_substep!(::RoundToNearest, arch, grid, u, u⁰, G, Δt_stage, key) =
    launch!(arch, grid, :xyz, _rk3_substep!, u, u⁰, G, Δt_stage)

launch_rk3_substep!(rounding, arch, grid, u, u⁰, G, Δt_stage, key) =
    launch!(arch, grid, :xyz, _rounded_rk3_substep!, u, u⁰, G, Δt_stage, rounding, key)

@kernel function _rk3_substep!(u, u⁰, G, Δt_stage)
    i, j, k = @index(Global, NTuple)
    @inbounds u[i, j, k] = u⁰[i, j, k] + Δt_stage * G[i, j, k]
end

@kernel function _rounded_rk3_substep!(u, u⁰, G, Δt_stage, rounding, key)
    i, j, k = @index(Global, NTuple)
    @inbounds u[i, j, k] = rounded_add(rounding, u⁰[i, j, k], Δt_stage * G[i, j, k], i, j, k, key)
end

#####
##### Time stepping (main entry point)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Seed `clock.last_stage_Δt` before the first step (or for a clock carrying a non-finite value)
with the increment a completed third stage leaves, ``(1 - β₂) Δt`` — what
`adaptive_advection_timestep` inverts at stage 1. `PerturbationAdvection` open boundaries read
the same field.

Also seed the substepper's time-averaged transport velocity before the first tendencies are
built, then freeze the copy that the first stage's implicit remainder splits.
"""
function OceananigansTimeSteppers.maybe_prepare_first_time_step!(model::CompressibleAcousticModel, Δt, callbacks)
    clock = model.clock
    if clock.iteration == 0 || !isfinite(clock.last_stage_Δt)
        clock.last_Δt = Δt
        clock.last_stage_Δt = final_stage_increment(model.timestepper) * Δt
        reconcile_state!(model)

        # Seed the transport velocity *before* the tendencies below: `set!` has already
        # diagnosed `model.velocities` from the initial momentum, and no acoustic loop has run
        # to average over. Without this, stage 1 of step 1 would build its scalar tendencies
        # from the constructor's zeros and transport no tracers vertically.
        seed_time_averaged_velocities!(model.timestepper.substepper, model)
        update_state!(model, callbacks)
        cache_transport_velocity!(model)
    end
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Step forward `model` one time step `Δt` with Wicker–Skamarock RK3 and
linearized acoustic substepping.
"""
function OceananigansTimeSteppers.time_step!(model::CompressibleAcousticModel, Δt; callbacks=[])

    maybe_prepare_first_time_step!(model, Δt, callbacks)

    ts = model.timestepper
    β₁ = ts.β₁
    β₂ = ts.β₂
    β₃ = ts.β₃

    # Compute the next time a priori to reduce floating point error accumulation; `next_time`
    # also serves a calendar clock, whose `time` cannot take a `Δt` in seconds directly.
    tⁿ⁺¹ = next_time(model.clock, Δt)

    # Snapshot outer-step-start state into U⁰ for use by all stages.
    # The substepper also seeds its stage-1 cache and time-averaged
    # transport velocity from this state.
    store_initial_state!(model)
    freeze_linearization_state!(ts.substepper, model)

    # Stage 1: U* = Uⁿ + (Δt/3) R(Uⁿ)
    acoustic_rk3_substep!(model, Δt, β₁, RoundToNearest(), callbacks)

    tick_stage!(model.clock, β₁ * Δt)
    update_state!(model, callbacks; compute_tendencies = true)
    # Freeze the transport velocity the scalar tendencies were just built with; the next
    # stage's acoustic loop overwrites the live field before `stage_scalar_implicit_steps!` reads it.
    # (With `PostLoopScalarTendencies` the stage refreezes it after its own loop.)
    cache_transport_velocity!(model)

    # Stage 2: U** = Uⁿ + (Δt/2) R(U*)
    acoustic_rk3_substep!(model, Δt, β₂, RoundToNearest(), callbacks)

    tick_stage!(model.clock, (β₂ - β₁) * Δt)
    AtmosphereModels.update_state_between_radiation_solves!(model, callbacks)
    cache_transport_velocity!(model)

    # Stage 3: Uⁿ⁺¹ = Uⁿ + Δt R(U**). Every stage restarts from Uⁿ, so only this stage's
    # rounding reaches Uⁿ⁺¹, and only this stage takes the time stepper's round-off treatment.
    acoustic_rk3_substep!(model, Δt, β₃, ts.rounding, callbacks)

    complete_acoustic_time_step!(model, Δt, tⁿ⁺¹, callbacks)

    return nothing
end

# Finish an outer step of an `AcousticTimeStepper` after its last stage: land the clock on
# `tⁿ⁺¹`, step the closure prognostics, rebuild the tendencies stage 1 of the next step uses,
# apply the once-per-step microphysics update, and advect particles.
function complete_acoustic_time_step!(model, Δt, tⁿ⁺¹, callbacks)
    corrected_Δt = time_difference_in_seconds(tⁿ⁺¹, model.clock.time)
    tick_stage!(model.clock, corrected_Δt, Δt)

    step_closure_prognostics!(model.closure_fields, model.closure, model, Δt)

    # Kessler reads diagnostics, then rebuilds tendencies after updating its prognostics.
    # Keep the preceding pass when Kessler will return early (the same `invalid_time_step`
    # test it applies), or when a tendency callback is present, so that the callback still runs
    # once per stage.
    # TODO: Kessler's internal update_state! does not forward the time stepper's callbacks, so
    # whatever a tendency callback adds to Gⁿ here is overwritten before stage 1 of the next step.
    # Forwarding the callbacks through microphysics_model_update! would fix this and let the pass
    # always be skipped.
    skip_tendencies = skip_pre_microphysics_tendencies(model.microphysics, Δt, callbacks)
    AtmosphereModels.update_state_between_radiation_solves!(model, callbacks; compute_tendencies = !skip_tendencies)

    # Apply the operator-split microphysics update exactly once per step, on the post-RK
    # state just refreshed by `update_state!`. A no-op for tendency-interface schemes.
    microphysics_model_update!(model.microphysics, model)

    # After the step's last tendency build, which is the one inside the microphysics update for a
    # scheme that refreshes the state itself (`refreshes_state_after_update`): the transport density
    # tendency is the divergence of the mass flux the moisture tendencies were built with, total
    # density included. These tendencies are consumed by stage 1 of the next step, after
    # `freeze_linearization_state!` has reseeded the live field.
    cache_transport_velocity!(model)

    # Advect particles once per step, over the full Δt, with the velocity of the state
    # just refreshed to tⁿ⁺¹: Xⁿ⁺¹ = Xⁿ + Δt u(Xⁿ, tⁿ⁺¹) — consistent, but first order,
    # and so lower order than the dycore. A stage-wise update is possible in principle
    # (X obeys dX/dt = u like any prognostic), but would need Xⁿ stored alongside the
    # current position, since every Wicker–Skamarock stage restarts from Uⁿ. Pushing
    # with the stage fractions alone would be wrong: β₁ + β₂ + β₃ = 11/6, not 1.
    step_lagrangian_particles!(model, Δt)

    return nothing
end

skip_pre_microphysics_tendencies(microphysics, Δt, callbacks) =
    refreshes_state_after_update(microphysics) && !invalid_time_step(Δt) &&
    !any(callback -> callback.callsite isa TendencyCallsite, callbacks)

#####
##### Time-averaged velocity for scalar transport (WRF/MPAS dynamics-transport split)
#####
##### Override `transport_velocities` to return the velocity averaged over
##### the previous stage's substep loop. The MAIN consumer is
##### `update_state!`'s `compute_tendencies!` between RK stages, which
##### computes Gⁿ for **moisture, tracers, chemistry, TKE** using
##### `transport_velocities(model)` — those tendencies are then applied by
##### the next stage's `scalar_rk3_substep!` (or the next outer step's stage
##### 1). Like WRF's `rk_scalar_tend` (called with `grid%ru_m, grid%rv_m,
##### grid%ww_m`) and MPAS's `ruAvg`-driven tracer transport, scalars are
##### advected by the acoustic-mean velocity rather than the RK predictor.
##### The stage alignment differs by default, though: WRF builds these tendencies
##### inside the stage, after its own substep loop, while Breeze builds them between
##### stages and so advects with the *preceding* loop's average (issue #1089).
##### `PostLoopScalarTendencies` (`post_loop_scalar_tendencies = true`) restores
##### WRF's alignment; see acoustic_substep_helpers.jl.
#####
##### Theta's slow tendency does NOT consume this — `thermodynamic_transport_velocities`
##### routes it to `model.velocities` (matching WRF's `rk_tendency`; see
##### `slow_thermodynamic_velocities`). Mixing the two paths creates a feedback
##### loop that destabilizes a rest atmosphere at production Δt. Its condensate
##### sedimentation term alone reads the tracers' transport velocity, pairing its
##### content fluxes with the mass fluxes the tracer tendencies apply.
#####
##### The implicit remainder of a scalar update must split the SAME velocity
##### its explicit fraction was scaled by, so `stage_scalar_implicit_steps!` reads a frozen
##### copy (`cache_transport_velocity!`) instead of this live field — by then
##### the stage's own acoustic loop has already rebuilt it. At outer-step start
##### `freeze_linearization_state!` seeds the live field with `model.velocities`
##### for whatever reads it before the first loop finalizes, and
##### `maybe_prepare_first_time_step!` seeds it before the very first tendency
##### computation so stage 1 of step 1 splits a physical velocity.
#####

function AtmosphereModels.transport_velocities(model::AtmosphereModel{<:CompressibleDynamics{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, Nothing},
                                                                      <:Any, <:Any, <:AcousticTimeStepper})
    sub = model.timestepper.substepper
    return (u = sub.time_averaged_velocities.u,
            v = sub.time_averaged_velocities.v,
            w = sub.time_averaged_velocities.w)
end

function AtmosphereModels.transport_velocities(model::AtmosphereModel{<:TerrainCompressibleDynamics,
                                                                      <:Any, <:Any, <:AcousticTimeStepper})
    sub = model.timestepper.substepper
    return (u = sub.time_averaged_velocities.u,
            v = sub.time_averaged_velocities.v,
            w = sub.time_averaged_velocities.w)
end

# `update_state!` builds the slow tendencies the stages apply: momentum without the pressure-gradient
# force and buoyancy, which the substep loop integrates, and the thermodynamic variable advected by
# the RK predictor velocity rather than the time-averaged transport velocity. It builds the scalar
# tendencies too, unless the stepper rebuilds them after each stage's loop.
AtmosphereModels.slow_dynamics(::AcousticTimeStepper, dynamics) = SlowDynamics(dynamics)
AtmosphereModels.scalar_tendencies_in_update_state(ts::AcousticTimeStepper) =
    scalar_tendencies_in_update_state(ts.scalar_tendencies)
AtmosphereModels.thermodynamic_transport_velocities(model::CompressibleAcousticModel) = slow_thermodynamic_velocities(model)

# The acoustic loop moves the dry density with the momentum perturbation (ρu)′ of its substeps and the
# thermodynamic density with θᴸ (ρu)′, where θᴸ is θ at the entry of the stage. Its transport velocity
# ⟨u⟩ = (ρuᴸ + ⟨(ρu)′⟩) / ℑ(ρᴸ) averages the perturbation over the stage, so the seam budget of the
# loop's fluxes is that of the flux of the mean momentum ⟨u⟩ ℑ(ρᴸ), with ρᴸ = ρᵈ − ρ′ the density the
# stage started from, less that of the flux of the momentum ρuᴸ at the entry of the stage.
# In cloud the loop's flux carries θᴸ + Λᴴ, and the end of the stage takes the content ∇·(Λᴴ M) of
# its flux back off (`remove_moisture_content!`), so the mean flux carries θᴸ alone, like the entry one.
function AtmosphereModels.acoustic_divergences(model::CompressibleAcousticModel)
    substepper = model.timestepper.substepper
    ρᵈ = continuity_density(model.dynamics)
    ρθ = thermodynamic_density(model.formulation)
    ρᴸ = ρᵈ - substepper.density_perturbation
    mean_ρu = substepper.time_averaged_velocities.u * ρᴸ
    mean_ρv = substepper.time_averaged_velocities.v * ρᴸ
    θᴸ = substepper.linearization_potential_temperature - substepper.fixed_composition_sensitivity
    entry = acoustic_flux_divergences(model.grid, ρθ / ρᵈ, model.momentum.ρu, model.momentum.ρv)
    mean = acoustic_flux_divergences(model.grid, θᴸ, mean_ρu, mean_ρv)
    return (; entry, mean)
end

acoustic_flux_divergences(grid, θ, ρu, ρv) =
    (KernelFunctionOperation{Center, Center, Center}(div_xyᶜᶜᶜ, grid, ρu, ρv),
     KernelFunctionOperation{Center, Center, Center}(div_xy_ρUθ, grid, θ, ρu, ρv))

# The loop's pressure ramps with the moisture tendencies in the tendency storage, or, when they
# are built after the loop, with those the stage before built (see `PostLoopScalarTendencies`).
CompressibleEquations.moisture_forcing(ts::AcousticRungeKutta3, model, name) =
    stage_moisture_forcing(ts.scalar_tendencies, ts, model, name)

stage_moisture_forcing(::PreLoopScalarTendencies, ts, model, name) = ts.Gⁿ[name]
stage_moisture_forcing(timing::PostLoopScalarTendencies, ts::AcousticRungeKutta3, model, name) =
    timing.previous_tendencies[name]

# An adiabatic-balance twin that keeps split-explicit dynamics is stepped by the production
# model's own scheme.
const SplitExplicitCompressibleDynamics = CompressibleDynamics{<:SplitExplicitTimeDiscretization}

AtmosphereModels.adiabatic_twin_timestepper(::AcousticRungeKutta3, ::SplitExplicitCompressibleDynamics) =
    :AcousticRungeKutta3, NamedTuple()

Oceananigans.prognostic_state(timestepper::AcousticTimeStepper) =
    (substepper = Oceananigans.prognostic_state(timestepper.substepper),)

# With `PostLoopScalarTendencies` the first stage after a restart gives its loop the moisture and
# condensate tendencies that the last stage before it built, which nothing can rebuild.
AtmosphereModels.timestepper_prognostic_state(timestepper::AcousticTimeStepper, model) =
    merge(Oceananigans.prognostic_state(timestepper),
          previous_tendency_state(timestepper.scalar_tendencies, timestepper, model))

previous_tendency_state(::PreLoopScalarTendencies, timestepper, model) = NamedTuple()

function previous_tendency_state(::PostLoopScalarTendencies, timestepper, model)
    names = moisture_forcing_names(model.microphysics)
    previous_tendencies = NamedTuple{names}(map(name -> previous_scalar_tendency(timestepper, name), names))
    return (; previous_scalar_tendencies = Oceananigans.prognostic_state(previous_tendencies))
end

# Where the time stepper keeps the tendency of `name` that the stage before built.
previous_scalar_tendency(timestepper::AcousticRungeKutta3, name) = timestepper.scalar_tendencies.previous_tendencies[name]

function Oceananigans.restore_prognostic_state!(restored::AcousticTimeStepper, from)
    Oceananigans.restore_prognostic_state!(restored.substepper, from.substepper)
    hasproperty(from, :previous_scalar_tendencies) &&
        restore_previous_tendencies!(restored.scalar_tendencies, restored, from.previous_scalar_tendencies)
    return restored
end

restore_previous_tendencies!(::PreLoopScalarTendencies, restored, from) = nothing

function restore_previous_tendencies!(::PostLoopScalarTendencies, restored, from)
    for name in keys(from)
        Oceananigans.restore_prognostic_state!(previous_scalar_tendency(restored, name), from[name])
    end
    return nothing
end

Oceananigans.restore_prognostic_state!(timestepper::AcousticTimeStepper, ::Nothing) = timestepper
