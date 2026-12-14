using Oceananigans: ReactantState, initialize!
using Oceananigans.Architectures: on_architecture
using Oceananigans.TimeSteppers: Clock
using Oceananigans.Utils: IterationInterval
using Reactant: TracedRNumber, unwrapped_eltype, @trace
using Oceananigans.TimeSteppers: TimeSteppers as OceananigansTimeSteppers, reconcile_state!,
                                 maybe_prepare_first_time_step!, next_time, tick_stage!,
                                 compute_flux_bc_tendencies!, step_lagrangian_particles!
using Oceananigans.TurbulenceClosures: step_closure_prognostics!
using Oceananigans.Utils: time_difference_in_seconds
using Breeze.AtmosphereModels: AtmosphereModels, compute_pressure_correction!, make_pressure_correction!,
                               compute_closure_tendencies!, microphysics_model_update!,
                               update_state_between_radiation_solves!
using Breeze.Microphysics: Microphysics, DCMIP2016KesslerMicrophysics
using Breeze.TimeSteppers: TimeSteppers, SSPRungeKutta3, CompressibleAcousticModel,
                           store_initial_state!, ssp_rk3_substep!

const ReactantSSPRungeKutta3Model = AtmosphereModel{<:Any, <:Any, <:ReactantState, <:SSPRungeKutta3}

# The eager preparation of `maybe_prepare_first_time_step!`, which Reactant skips because its guard
# branches on the traced iteration. The traced `update_state!` cannot tell that it runs at
# initialization either (see `radiation_update_due`), so the initial radiative fluxes are computed
# here explicitly, and the tendencies refreshed with them.
function TimeSteppers.prepare_first_time_step!(model::ReactantSSPRungeKutta3Model, Δt)
    model.clock.last_Δt = Δt
    reconcile_state!(model)
    update_state_between_radiation_solves!(model; compute_tendencies = isnothing(model.radiation))
    initialize_radiation!(model.radiation, model)
    return nothing
end

initialize_radiation!(::Nothing, model) = nothing

function initialize_radiation!(radiation, model)
    AtmosphereModels.solve_scheduled_radiation!(radiation, model)
    AtmosphereModels.update_state_between_radiation_solves!(model)
    return nothing
end

function OceananigansTimeSteppers.first_time_step!(model::ReactantSSPRungeKutta3Model, Δt)
    initialize!(model)
    TimeSteppers.prepare_first_time_step!(model, Δt)
    time_step!(model, Δt)
    return nothing
end

#####
##### SSP RK3 stages as one traced loop
#####

# The three stages are traced once, as one loop body, rather than unrolled, so the compiled program
# holds one copy of the stage instead of three. The loop survives optimization only with
# `Reactant.Compiler.WHILE_UNROLL_THRESHOLD[] ≤ 2`: the default of 4 makes Enzyme-JAX unroll a
# loop of three iterations straight back, into the program the unrolled step would give.
function OceananigansTimeSteppers.time_step!(model::ReactantSSPRungeKutta3Model, Δt; callbacks=[])
    maybe_prepare_first_time_step!(model, Δt, callbacks)

    ts = model.timestepper
    α¹ = ts.α¹
    α² = ts.α²
    α³ = ts.α³
    c¹, c² = AtmosphereModels.stage_abscissae(ts)  # = 1, 1/2
    tⁿ⁺¹ = next_time(model.clock, Δt)

    store_initial_state!(model)

    @trace mincut=true checkpointing=false track_numbers=false for stage in 1:3
        α = ifelse(stage == 1, α¹, ifelse(stage == 2, α², α³))

        compute_flux_bc_tendencies!(model)
        compute_closure_tendencies!(model)
        ssp_rk3_substep!(model, Δt, α)

        compute_pressure_correction!(model, α * Δt)
        make_pressure_correction!(model, α * Δt)

        # Stage 2 steps back to tⁿ + Δt/2, the abscissa of u^(2); stage 3 lands on tⁿ⁺¹ exactly.
        final_Δt = time_difference_in_seconds(tⁿ⁺¹, model.clock.time)
        stage_Δt = ifelse(stage == 1, c¹ * Δt, ifelse(stage == 2, (c² - c¹) * Δt, final_Δt))
        tick_stage!(model.clock, stage_Δt)

        update_radiation_fluxes! = (rtm, model) -> update_radiation_after_stage!(rtm, model, stage)
        AtmosphereModels.update_atmosphere_state!(update_radiation_fluxes!, model, callbacks;
                                                  compute_tendencies = true)
    end

    # The bookkeeping of the three-argument `tick_stage!` that ends the unrolled step.
    model.clock.iteration += 1
    model.clock.stage = 1

    # A fresh value, not `Δt` itself: the loop above carries `Δt` and rebinds it to its result, and
    # aliasing that object into the clock makes a traced loop of `time_step!` fail to compile
    # ("Types do not match between function arguments and results"), as Reactant then sees the
    # outer loop return its arguments under different paths than it received them.
    # TODO: report upstream to Reactant and drop the `+ zero(Δt)` once nested loops allow this.
    model.clock.last_Δt = Δt + zero(Δt)

    # After the last stage's `update_state!`, which the unrolled step runs after it: the two
    # differ only for closures with prognostic fields.
    step_closure_prognostics!(model.closure_fields, model.closure, model, Δt)
    microphysics_model_update!(model.microphysics, model)
    step_lagrangian_particles!(model, Δt)

    return nothing
end

# The scheduled radiation solve of the first-stage `update_state!` (see `update_radiation!`),
# under a traced conditional on the traced stage. The clock's stage is untraced and reads 2 while
# the loop body is traced, so `radiation_update_due` sees the first-stage clock.
update_radiation_after_stage!(::Nothing, model, stage) = nothing

function update_radiation_after_stage!(rtm, model, stage)
    due = AtmosphereModels.radiation_update_due(rtm.schedule, model.clock, model) |
          !AtmosphereModels.radiation_cache_is_valid(rtm)
    AtmosphereModels.conditionally_update_radiation!((stage == 1) & due, rtm, model)
    return nothing
end

@inline AtmosphereModels.kernel_time_step(arch, grid, Δt::TracedRNumber) =
    convert(TracedRNumber{unwrapped_eltype(eltype(grid))}, Δt)

# A traced Δt is a time step: traced stepping sets `last_Δt` before the first step, and the
# eager guard cannot branch on a traced value.
@inline AtmosphereModels.invalid_time_step(::TracedRNumber) = false

# A stage weight that holds a traced time step cannot be branched on, so its term is always added.
TimeSteppers.is_known_zero(::TracedRNumber) = false

# Reactant initializes through `first_time_step!`, and the eager guard branches on traced
# clock fields; mirrors OceananigansReactantExt's no-ops for the upstream steppers.
OceananigansTimeSteppers.maybe_prepare_first_time_step!(model::CompressibleAcousticModel{<:ReactantState}, Δt, callbacks) = nothing

#####
##### Radiation schedules (see `update_radiation!`)
#####

# The clock's time and iteration are traced but its stage is not, so only the first-stage
# `update_state!` of a step carries a traced conditional. Initialization (iteration 0, between
# steps) is not traced: `prepare_first_time_step!` computes the initial fluxes explicitly.
const TracedClock = Clock{<:TracedRNumber}

function AtmosphereModels.radiation_update_due(schedule::IterationInterval, clock::TracedClock, model)
    clock.stage == 2 || return false
    return (clock.iteration > 0) & schedule(model)
end

function AtmosphereModels.conditionally_update_radiation!(due::TracedRNumber{Bool}, rtm, model)
    @trace track_numbers=false if due
        AtmosphereModels.solve_scheduled_radiation!(rtm, model)
    end
    return nothing
end

AtmosphereModels.validate_schedule(schedule::IterationInterval, ::ReactantState) = schedule

# Reactant has no updates between solves; validity is a device array so compiled steps can change it
AtmosphereModels.approximate_radiation_updates(::ReactantState, grid, schedule, solar_position) = nothing
AtmosphereModels.radiation_cache_validity(arch::ReactantState) = on_architecture(arch, [false])

AtmosphereModels.validate_schedule(schedule, ::ReactantState) =
    throw(ArgumentError("The radiation schedule $(summary(schedule)) cannot be used on ReactantState. " *
                        "Under Reactant the clock is traced, and only a stateless IterationInterval " *
                        "can decide inside a traced time step when radiation is due. Use " *
                        "`schedule = IterationInterval(N)`, for example IterationInterval(80) for " *
                        "updates every 600 s with Δt = 7.5 s."))

# Reverse mode cannot differentiate the data-dependent number of Kessler sedimentation substeps:
# loop a static `maximum_sedimentation_substeps` (see `sedimentation_substep_limit`)
Microphysics.sedimentation_substep_limit(::ReactantState, microphysics::DCMIP2016KesslerMicrophysics) =
    Val(microphysics.maximum_sedimentation_substeps)

function AtmosphereModels.validate_microphysics_architecture(microphysics::DCMIP2016KesslerMicrophysics, ::ReactantState)
    microphysics.maximum_sedimentation_substeps ≥ 1 && return nothing
    throw(ArgumentError("DCMIP2016KesslerMicrophysics on ReactantState needs `maximum_sedimentation_substeps ≥ 1`: " *
                        "Reactant cannot differentiate a data-dependent number of sedimentation substeps, so " *
                        "it loops a static number, and a step that needs more is rejected (its update is NaN). " *
                        "Choose it from eager control runs of the same case, where " *
                        "`model.microphysical_fields.sedimentation_substeps` records the most substeps each " *
                        "column needed."))
end
