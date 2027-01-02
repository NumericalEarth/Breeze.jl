using Breeze.AnelasticEquations: AnelasticDynamics
using Breeze.SingleColumnMode: SingleColumnGrid

const SingleColumnMultirateModel =
    AtmosphereModel{<:AnelasticDynamics, <:Any, <:Any, <:MultirateInfinitesimalStep, <:SingleColumnGrid}

AtmosphereModels.closure_prognostics_solved_first(::SingleColumnMultirateModel) = true

function multirate_substepper(grid, ::AnelasticDynamics, prognostic_fields; kw...)
    grid isa SingleColumnGrid ||
        throw(ArgumentError("MultirateInfinitesimalStep supports AnelasticDynamics only on a single-column grid, " *
                            "topology = (Flat, Flat, Bounded), where the dynamics have no fast tendency; " *
                            "got topology = $(topology(grid))."))
    return nothing
end

step_start_storage(grid, ::Nothing, tableau, relinearize_stages) = nothing
multirate_post_loop_scalar_tendencies(::Nothing, post_loop_scalar_tendencies) = false
transport_density_accumulator_storage(::Nothing, storage, grid, U⁰, fold, s) = ()
fast_tendency_storage(::AccumulatorStorage, ::PreLoopScalarTendencies, grid, prognostic_fields, dynamics, ::Nothing, moisture_forcing_names) = nothing

AtmosphereModels.slow_dynamics(::MultirateInfinitesimalStep, dynamics::AnelasticDynamics) = dynamics

const SubstepperFreeMultirateStep = MultirateInfinitesimalStep{<:Any, <:Any, <:Any, <:Any, <:Any, Nothing}

# The tendencies of the first stage are built at the end of the step before, and the microphysics limits them by its Δt:
# a restart builds them with the same one
Oceananigans.prognostic_state(ts::SubstepperFreeMultirateStep) = (; outer_Δt = ts.stage[].outer_Δt)
Oceananigans.restore_prognostic_state!(ts::SubstepperFreeMultirateStep, ::Nothing) = ts

function Oceananigans.restore_prognostic_state!(ts::SubstepperFreeMultirateStep, from)
    set_multirate_stage!(ts, 1, from.outer_Δt)
    return ts
end

function assemble_single_column_stage_forcing!(ts::MultirateInfinitesimalStep, model, Δt)
    for name in keys(prognostic_fields(model))
        assemble_stage_forcing!(ts, model, Δt, Val(name), SlowTendencySplit())
    end
    return nothing
end

function single_column_multirate_stage!(model, Δt, dᵢ)
    ts = model.timestepper
    grid = model.grid
    arch = grid.architecture
    Δt_stage = dᵢ * Δt
    kernel_Δt = kernel_time_step(arch, grid, Δt_stage)

    compute_flux_bc_tendencies!(model)
    compute_closure_tendencies!(model)
    closure_before_stage_recombination!(ts, model, kernel_Δt)
    assemble_single_column_stage_forcing!(ts, model, Δt)

    U⁰ = stage_start_state(ts, model)
    Gⁿ = ts.Gⁿ
    prognostic = prognostic_fields(model)

    rounding = stage_rounding(ts, ts.stage[].index)

    for (field_number, (u, u⁰, G)) in enumerate(zip(prognostic, U⁰, Gⁿ))
        key = rounding_key(rounding, model.clock.iteration, model.clock.stage, field_number)
        launch_rk3_substep!(rounding, arch, grid, u, u⁰, G, kernel_Δt, key)
    end

    implicit_stage_solves!(model, Δt_stage)

    compute_pressure_correction!(model, Δt_stage)
    make_pressure_correction!(model, Δt_stage)

    return nothing
end

function OceananigansTimeSteppers.time_step!(model::SingleColumnMultirateModel, Δt; callbacks=[])
    prepare_multirate_step!(model, Δt, callbacks)

    ts = model.timestepper
    (; c, d) = ts.tableau
    s = length(d)
    tⁿ⁺¹ = next_time(model.clock, Δt)

    store_outer_step_state!(ts, model)

    for i in 1:s
        single_column_multirate_stage!(model, Δt, d[i])

        if i < s
            set_multirate_stage!(ts, i + 1, Δt)
            Δc = i == 1 ? c[1] : c[i] - c[i-1]
            tick_stage!(model.clock, Δc * Δt)
            update_state!(model, callbacks; compute_tendencies = true)
            store_stage_increment!(ts, model, i, Δt)
        end
    end

    set_multirate_stage!(ts, 1, Δt)

    corrected_Δt = time_difference_in_seconds(tⁿ⁺¹, model.clock.time)
    tick_stage!(model.clock, corrected_Δt, Δt)

    step_closure_prognostics!(model.closure_fields, model.closure, model, Δt)
    microphysics_model_update!(model.microphysics, model)

    # The state the next step starts from, as in `SSPRungeKutta3`: solves scheduled radiation and
    # builds the tendencies of the next step's first stage.
    update_state!(model, callbacks; compute_tendencies = true)

    step_lagrangian_particles!(model, Δt)

    return nothing
end
