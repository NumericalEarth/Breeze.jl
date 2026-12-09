# The length of the step in its final stage (`final_stage_time_step`): the hooks of a stage receive the stage length,
# the step length times the stage's fraction of it.
AtmosphereModels.final_stage_time_step(ts::SSPRungeKutta3, clock, Δt) = ifelse(clock.stage == 3, Δt / ts.α³, zero(Δt))
AtmosphereModels.final_stage_time_step(ts::AcousticRungeKutta3, clock, Δt) = ifelse(clock.stage == 3, Δt / ts.β₃, zero(Δt))

function AtmosphereModels.final_stage_time_step(ts::MultirateInfinitesimalStep, clock, Δt)
    d = ts.tableau.d
    return ifelse(ts.stage[] == length(d), Δt / last(d), zero(Δt))
end
