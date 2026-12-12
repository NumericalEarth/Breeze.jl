using Oceananigans: ReactantState, initialize!
using Oceananigans.Architectures: on_architecture
using Oceananigans.Utils: IterationInterval
using Reactant: TracedRNumber, unwrapped_eltype
using Oceananigans.TimeSteppers: TimeSteppers as OceananigansTimeSteppers, reconcile_state!, update_state!
using Breeze.AtmosphereModels: AtmosphereModels
using Breeze.Microphysics: Microphysics, DCMIP2016KesslerMicrophysics
using Breeze.TimeSteppers: TimeSteppers, SSPRungeKutta3, CompressibleAcousticModel

const ReactantSSPRungeKutta3Model = AtmosphereModel{<:Any, <:Any, <:ReactantState, <:SSPRungeKutta3}

# The eager preparation of `maybe_prepare_first_time_step!`, which Reactant skips because its guard
# branches on the traced iteration. Its `update_state!` solves the initial radiative fluxes, as
# every `update_state!` at iteration 0 does (see `update_radiation!`).
function TimeSteppers.prepare_first_time_step!(model::ReactantSSPRungeKutta3Model, Δt)
    model.clock.last_Δt = Δt
    reconcile_state!(model)
    update_state!(model)
    return nothing
end

function OceananigansTimeSteppers.first_time_step!(model::ReactantSSPRungeKutta3Model, Δt)
    initialize!(model)
    TimeSteppers.prepare_first_time_step!(model, Δt)
    time_step!(model, Δt)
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

# The clock's time and iteration are traced but its stage is not, so `update_radiation!` decides
# between steps with a traced conditional on the stateless `IterationInterval`, and the stages
# within a step trace no solve.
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
