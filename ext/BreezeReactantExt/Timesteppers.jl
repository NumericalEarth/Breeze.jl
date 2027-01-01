using Oceananigans: ReactantState, initialize!
using Oceananigans.Architectures: on_architecture
using Oceananigans.TimeSteppers: Clock
using Oceananigans.Utils: IterationInterval
using Reactant: ConcreteRNumber, RNumber, TracedRNumber, unwrapped_eltype, @trace
using Oceananigans.TimeSteppers: TimeSteppers as OceananigansTimeSteppers, reconcile_state!,
                                 maybe_prepare_first_time_step!, next_time, tick_stage!,
                                 compute_flux_bc_tendencies!, step_lagrangian_particles!
using Oceananigans.TurbulenceClosures: step_closure_prognostics!
using Oceananigans.Utils: time_difference_in_seconds
using Breeze.AtmosphereModels: AtmosphereModels, RadiativeTransferModel, compute_pressure_correction!, make_pressure_correction!,
                               compute_closure_tendencies!, microphysics_model_update!,
                               update_state_between_radiation_solves!
using Breeze.Microphysics: Microphysics, DCMIP2016KesslerMicrophysics
using Breeze.TimeSteppers: TimeSteppers, SSPRungeKutta3, AcousticRungeKutta3, MultirateInfinitesimalStep,
                           MultirateInfinitesimalStepTableau, MultirateStage, TwoRegisterStorage, CompressibleAcousticModel,
                           prepare_multirate_step!, set_multirate_stage!, stage_with_times,
                           number_of_stages, store_initial_state!, store_outer_step_state!,
                           store_step_start_state!, ssp_rk3_substep!, acoustic_rk3_substep!,
                           cache_transport_velocity!
using Breeze.CompressibleEquations: CompressibleDynamics, freeze_linearization_state!
using Breeze.RoundingTreatments: RoundToNearest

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

# The single-column multirate infinitesimal step. `time_step!` sets the outer step and the stage
# that the next tendencies feed before it prepares the first step, so that the stage interval of
# the first tendencies is known (`AtmosphereModels.stage_time_step`); the same is done here.
# Without it the first step of a traced loop uses the tendencies of `set!`, which are built
# before any step is known and so hold the explicit microphysical rates.
const ReactantSingleColumnMultirateModel =
    AtmosphereModel{<:AnelasticDynamics, <:Any, <:ReactantState, <:MultirateInfinitesimalStep}

function TimeSteppers.prepare_first_time_step!(model::ReactantSingleColumnMultirateModel, Δt)
    set_multirate_stage!(model.timestepper, 1, Δt)
    model.clock.last_Δt = Δt
    reconcile_state!(model)
    update_state!(model; compute_tendencies = isnothing(model.radiation))
    initialize_radiation!(model.radiation, model)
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
# holds one copy of the stage instead of three. Enzyme-JAX unrolls loops of up to 4 iterations by
# default: compile with `Reactant.CompileOptions(; unroll_threshold = 2)` to keep this one.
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

#####
##### Wicker–Skamarock acoustic RK3 stages as one traced loop
#####

# Round-to-nearest only: with another treatment the third stage alone takes `ts.rounding`, whose
# type differs from the first two stages'.
const ReactantAcousticRungeKutta3Model =
    AtmosphereModel{<:CompressibleDynamics, <:Any, <:ReactantState,
                    <:AcousticRungeKutta3{<:Any, <:Any, <:Any, <:Any, <:Any, <:RoundToNearest}}

# The three stages of `time_step!(::CompressibleAcousticModel, Δt)`, traced once as one loop body
# as for SSP RK3 above. The stage fraction β and so the stage's acoustic substep count are traced.
#
# The clock's stage is untraced, so code inside a stage that reads `clock.stage` sees the value it
# had when the body was traced, for all three stages: the adaptive-implicit split time step
# (`adaptive_advection_timestep`), `StageStart` (P3 and CloudMicrophysics tendencies), the
# rounding key and the radiation schedule (handled as for SSP RK3). Configurations that use none
# of them step as the unrolled method does.
# TODO: trace the stage (or pass the traced loop index down) before using this for those.
function OceananigansTimeSteppers.time_step!(model::ReactantAcousticRungeKutta3Model, Δt; callbacks=[])
    maybe_prepare_first_time_step!(model, Δt, callbacks)

    ts = model.timestepper
    β₁ = ts.β₁
    β₂ = ts.β₂
    β₃ = ts.β₃
    tⁿ⁺¹ = next_time(model.clock, Δt)

    store_initial_state!(model)
    freeze_linearization_state!(ts.substepper, model)

    @trace mincut=true checkpointing=false track_numbers=false for stage in 1:3
        β = ifelse(stage == 1, β₁, ifelse(stage == 2, β₂, β₃))
        acoustic_rk3_substep!(model, Δt, β, RoundToNearest(), callbacks)

        # Stages 1 and 2 tick to the next stage's abscissa; stage 3 lands on tⁿ⁺¹ exactly.
        final_Δt = time_difference_in_seconds(tⁿ⁺¹, model.clock.time)
        stage_Δt = ifelse(stage == 1, β₁ * Δt, ifelse(stage == 2, (β₂ - β₁) * Δt, final_Δt))
        tick_stage!(model.clock, stage_Δt)

        update_radiation_fluxes! = (rtm, model) -> update_radiation_after_stage!(rtm, model, stage)
        AtmosphereModels.update_atmosphere_state!(update_radiation_fluxes!, model, callbacks;
                                                  compute_tendencies = true)
        cache_transport_velocity!(model)
    end

    # The bookkeeping of the three-argument `tick_stage!` in `complete_acoustic_time_step!`;
    # `+ zero(Δt)` as for SSP RK3 above.
    model.clock.iteration += 1
    model.clock.stage = 1
    model.clock.last_Δt = Δt + zero(Δt)

    # The rest of `complete_acoustic_time_step!`, after the last stage's `update_state!` (which
    # the unrolled step runs after `step_closure_prognostics!`, and skips the tendencies of for
    # schemes that refresh the state in `microphysics_model_update!`).
    step_closure_prognostics!(model.closure_fields, model.closure, model, Δt)
    microphysics_model_update!(model.microphysics, model)
    cache_transport_velocity!(model)
    step_lagrangian_particles!(model, Δt)

    return nothing
end

#####
##### Two-register MultirateInfinitesimalStep stages as one traced loop
#####

# Two-register tableaux (`:ConvexLinearMIS3`–`:ConvexLinearMIS6`, `:LowStorageMIS52`,
# `:WickerSkamarock3`) with round-to-nearest carry uniform types across every stage once the stage
# index and coefficients are traced, so all `s` stages trace once as one loop body instead of
# unrolling `s` copies of the stage. A closure that stores its stages (`closure_storage`) unrolls them.
const ReactantTwoRegisterMISModel =
    AtmosphereModel{<:CompressibleDynamics, <:Any, <:ReactantState,
                    <:MultirateInfinitesimalStep{<:Any, <:TwoRegisterStorage, <:Any, <:Any, <:Any, <:Any, <:RoundToNearest,
                                                 <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                                 Nothing}}

device_number(x::Number) = ConcreteRNumber(x)
device_number(x::RNumber) = x

# Every number of the stage is a device number, so the rolled loop can replace the stage with
# one built from the traced stage index.
function TimeSteppers.stage_ref_value(::ReactantState, ::TwoRegisterStorage, ::RoundToNearest, substepper, stage)
    rule = (; current_weight = device_number(stage.rule.current_weight))
    return MultirateStage(device_number(stage.index), device_number(stage.outer_Δt), device_number(stage.fast_Δt),
                          device_number(stage.slow_Δt), device_number(stage.elapsed), rule)
end

TimeSteppers.stage_ref_value(::ReactantState, ::TwoRegisterStorage, ::RoundToNearest, ::Nothing, stage) = stage

# Each time of a stage is a number of its own. A traced loop matches the numbers of its state before
# and after its body by their place in the model, so two times of the stage may not be one number
# (the fast and slow intervals of a two-register stage are equal), nor one of them the `Δt` argument.
@inline TimeSteppers.stage_time(::Type{T}, t) where T <: RNumber = convert(T, t + zero(t))

# The stage of a traced index: every coefficient is selected by the index (see `multirate_stage`).
function TimeSteppers.multirate_stage(tableau, weights::AbstractVector, i::TracedRNumber, Δt)
    s = number_of_stages(tableau)
    c = tableau.c
    ψ = select_stage_value(i, Tuple(weights))
    cᵢ₋₁ = select_stage_value(i, ntuple(k -> k == 1 ? zero(eltype(c)) : c[k - 1], s))
    elapsed = (1 - ψ) * cᵢ₋₁ * Δt
    duration = TimeSteppers.stage_fraction_at(tableau, i) * Δt
    return stage_with_times(i + zero(i), Δt, duration, duration, elapsed, (; current_weight = ψ))
end

@inline select_stage_value(stage, values::Tuple{Any}, k::Int = 1) = values[1]
@inline select_stage_value(stage, values::Tuple, k::Int = 1) =
    ifelse(stage == k, values[1], select_stage_value(stage, Base.tail(values), k + 1))

@inline TimeSteppers.stage_fraction_at(tableau::MultirateInfinitesimalStepTableau, i::TracedRNumber) =
    select_stage_value(i, Tuple(tableau.d))

@inline function TimeSteppers.stage_offset_weight(tableau::MultirateInfinitesimalStepTableau, i::TracedRNumber)
    FT = eltype(tableau.α)
    s = number_of_stages(tableau)
    α_sub = ntuple(k -> k == 1 ? zero(FT) : tableau.α[k, k - 1], s)
    return select_stage_value(i, α_sub)
end

@inline function TimeSteppers.slow_tendency_weight(tableau::MultirateInfinitesimalStepTableau, i::TracedRNumber)
    FT = eltype(tableau.β)
    s = number_of_stages(tableau)
    wβ = ntuple(k -> tableau.β[k, k] / tableau.d[k], s)
    all(isone, wβ) && return one(FT)
    return select_stage_value(i, wβ)
end

@inline function TimeSteppers.increment_forcing_weight(tableau::MultirateInfinitesimalStepTableau, i::TracedRNumber)
    FT = eltype(tableau.γ)
    s = number_of_stages(tableau)
    wγ = ntuple(k -> k == 1 ? zero(FT) : tableau.γ[k, k - 1] / tableau.d[k], s)
    return select_stage_value(i, wγ)
end

TimeSteppers.starts_from_step_start(::TracedRNumber, ts) =
    ts.storage isa TwoRegisterStorage && all(iszero, ts.tableau.α)

TimeSteppers.recovered_state_residual(::TracedRNumber, ts) = ts.residual

TimeSteppers.has_increment_forcing(::TracedRNumber, tableau) = !all(iszero, tableau.γ)

function OceananigansTimeSteppers.time_step!(model::ReactantTwoRegisterMISModel, Δt; callbacks=[])
    # `+ zero(Δt)` as for SSP RK3 above: the stage must not alias the traced argument.
    stage_Δt = Δt + zero(Δt)
    prepare_multirate_step!(model, stage_Δt, callbacks)

    ts = model.timestepper
    (; c, d) = ts.tableau
    s = length(d)
    d_tuple = Tuple(d)
    Δc_tuple = ntuple(i -> i == 1 ? c[1] : c[i] - c[i - 1], s)
    tⁿ⁺¹ = next_time(model.clock, Δt)

    store_outer_step_state!(ts, model)
    store_step_start_state!(ts.step_start, model)
    freeze_linearization_state!(ts.substepper, model)

    @trace mincut=true checkpointing=false track_numbers=false for stage in 1:s
        set_multirate_stage!(ts, stage, stage_Δt)
        dᵢ = select_stage_value(stage, d_tuple)
        acoustic_rk3_substep!(model, Δt, dᵢ, RoundToNearest(), callbacks)

        # Advance the stage before the tendencies of the next one are built. Those built after
        # the last stage feed stage 1 of the next step, with the current Δt.
        set_multirate_stage!(ts, ifelse(stage < s, stage + 1, 1), stage_Δt)

        # Stages 1 .. s - 1 tick to the next stage's abscissa; stage s lands on tⁿ⁺¹ exactly.
        Δc = select_stage_value(stage, Δc_tuple)
        final_Δt = time_difference_in_seconds(tⁿ⁺¹, model.clock.time)
        tick_Δt = ifelse(stage < s, Δc * Δt, final_Δt)
        tick_stage!(model.clock, tick_Δt)

        update_radiation_fluxes! = (rtm, model) -> update_radiation_after_stage!(rtm, model, stage)
        AtmosphereModels.update_atmosphere_state!(update_radiation_fluxes!, model, callbacks;
                                                  compute_tendencies = true)
        cache_transport_velocity!(model)
    end

    # The bookkeeping of `complete_acoustic_time_step!`; `+ zero(Δt)` as for SSP RK3 above.
    model.clock.iteration += 1
    model.clock.stage = 1
    model.clock.last_Δt = Δt + zero(Δt)
    set_multirate_stage!(ts, 1, stage_Δt)

    step_closure_prognostics!(model.closure_fields, model.closure, model, Δt)
    microphysics_model_update!(model.microphysics, model)
    cache_transport_velocity!(model)
    step_lagrangian_particles!(model, Δt)

    return nothing
end

# The scheduled radiation solve of the first-stage `update_state!` (see `update_radiation!`),
# under a traced conditional on the traced stage. The clock's stage is untraced and reads 2 while
# the loop body is traced, so `radiation_update_due` sees the first-stage clock.
update_radiation_after_stage!(::Nothing, model, stage) = nothing

# Other radiation (NumericalEarth's `CoupledRadiation`, say) keeps the unrolled step's calls:
# `update_radiation!` after the first stage and `update_radiation_between_solves!` after the others.
function update_radiation_after_stage!(radiation, model, stage)
    @trace track_numbers=false if stage == 1
        AtmosphereModels.update_radiation!(radiation, model)
    else
        AtmosphereModels.update_radiation_between_solves!(radiation, model)
    end
    return nothing
end

function update_radiation_after_stage!(rtm::RadiativeTransferModel, model, stage)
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

# A stage weight that holds a traced value cannot be branched on, so its term is always applied.
TimeSteppers.is_known_zero(::TracedRNumber) = false
TimeSteppers.is_known_one(::TracedRNumber) = false

# Reactant initializes through `first_time_step!`. Skip the eager guard on traced clock
# fields, but still build tendencies that need the new step size.
OceananigansTimeSteppers.maybe_prepare_first_time_step!(model::CompressibleAcousticModel{<:ReactantState}, Δt, callbacks) =
    TimeSteppers.prepare_deferred_tendencies!(model, callbacks)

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
