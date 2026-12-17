using Oceananigans: Oceananigans, prognostic_fields, prognostic_state, restore_prognostic_state!

function Oceananigans.prognostic_state(model::AtmosphereModel)
    return (clock          = prognostic_state(model.clock),
            particles      = prognostic_state(model.particles),
            fields         = prognostic_state(prognostic_fields(model)),
            closure_fields = prognostic_state(model.closure_fields),
            radiation      = prognostic_state(model.radiation),
            dynamics       = dynamics_restart_state(model.dynamics),
            diagnostics    = checkpointed_diagnostics(model),
            timestepper    = timestepper_prognostic_state(model.timestepper, model))
end

# Diagnostic fields that the next `update_state!` reads rather than computes again, such as the
# diagnostics of a state that it does not diagnose again. Nothing by default.
checkpointed_diagnostics(model) = nothing
restore_checkpointed_diagnostics!(model, from) = nothing

# What a restart needs of the time stepper. A time stepper whose restart state depends on the
# model it steps extends this.
timestepper_prognostic_state(timestepper, model) = prognostic_state(timestepper)

# State of the dynamics that is not a prognostic field but must survive a restart, such as
# accumulated budgets. Nothing by default.
dynamics_restart_state(dynamics) = nothing
restore_dynamics_restart_state!(dynamics, from) = dynamics
restore_dynamics_restart_state!(dynamics, ::Nothing) = dynamics

function Oceananigans.restore_prognostic_state!(restored::AtmosphereModel, from)
    restore_prognostic_state!(restored.clock, from.clock)
    restore_prognostic_state!(restored.particles, from.particles)
    restore_prognostic_state!(prognostic_fields(restored), from.fields)
    restore_prognostic_state!(restored.closure_fields, from.closure_fields)
    # Older checkpoints can lack radiation
    restore_prognostic_state!(restored.radiation, get(from, :radiation, nothing))
    # Older checkpoints have no `dynamics` entry
    restore_dynamics_restart_state!(restored.dynamics, get(from, :dynamics, nothing))
    restore_checkpointed_diagnostics!(restored, get(from, :diagnostics, nothing))
    restore_prognostic_state!(restored.timestepper, from.timestepper)
    return restored
end

Oceananigans.restore_prognostic_state!(::AtmosphereModel, ::Nothing) = nothing

# What the next solve does not rebuild: the fluxes, their updates, the schedule and the validity
radiation_restart_state(rtm) = (; rtm.schedule,
                                  rtm.upwelling_longwave_flux, rtm.downwelling_longwave_flux,
                                  rtm.upwelling_shortwave_flux, rtm.downwelling_shortwave_flux,
                                  rtm.flux_divergence, rtm.cache_valid,
                                  approximate_updates = approximate_updates_restart_state(rtm.approximate_updates))

approximate_updates_restart_state(::Nothing) = nothing

# The current solar cosine and the workspace are rewritten before they are read
approximate_updates_restart_state(updates) = (; updates.upwelling_longwave_response, updates.downwelling_longwave_response,
                                                updates.solved_upwelling_longwave_flux, updates.solved_downwelling_longwave_flux,
                                                updates.solved_upwelling_shortwave_flux, updates.solved_downwelling_shortwave_flux,
                                                updates.solved_cos_zenith, updates.surface_temperature)

Oceananigans.prognostic_state(rtm::RadiativeTransferModel) = prognostic_state(radiation_restart_state(rtm))

# An incomplete checkpoint invalidates the cache, so the next `update_state!` solves once the
# diagnostics are restored
function Oceananigans.restore_prognostic_state!(rtm::RadiativeTransferModel, from)
    state = radiation_restart_state(rtm)
    valid = radiation_cache_is_valid(get(from, :cache_valid, true))
    for (name, destination) in pairs(state)
        name == :cache_valid && continue
        saved = get(from, name, nothing)
        if name == :approximate_updates
            isnothing(destination) && continue
            complete = !isnothing(saved) && all(key -> haskey(saved, key), keys(destination))
            valid &= complete
            if complete
                for key in keys(destination)
                    restore_prognostic_state!(destination[key], saved[key])
                end
            end
        elseif haskey(from, name)
            restore_prognostic_state!(destination, saved)
        else
            valid = false
        end
    end
    set_radiation_cache_validity!(rtm.cache_valid, valid)
    return rtm
end

function Oceananigans.restore_prognostic_state!(rtm::RadiativeTransferModel, ::Nothing)
    set_radiation_cache_validity!(rtm.cache_valid, false)
    return rtm
end

#####
##### The diagnosed state, for a restart that continues bitwise
#####

# `update_state!` is not idempotent to the last bit (the density of a `PressureLevelGrid` and the saturation
# adjustment are re-diagnosed to rounding), so a restart that calls it after `restore_prognostic_state!` departs
# from the uninterrupted run at the first step. `diagnostic_restart_state` saves every field of the model that
# is not a prognostic field (the diagnosed thermodynamic and microphysical state, the dynamics, the tendencies
# of the time stepper), halos included; restored with `restore_diagnostic_restart_state!`, the model is the
# model at the checkpoint and the next step needs no `update_state!`.
function diagnostic_restart_fields(model::AtmosphereModel)
    found = Pair{Symbol, Any}[]
    seen = IdDict{Any, Nothing}()
    for field in values(prognostic_fields(model))
        seen[field] = nothing
    end
    for name in (:temperature, :microphysical_fields, :moisture_density, :velocities, :formulation, :dynamics, :timestepper)
        hasproperty(model, name) && collect_model_fields!(found, seen, getproperty(model, name), string(name), 0)
    end
    return found
end

function collect_model_fields!(found, seen, x, path, depth)
    depth > 8 && return found
    if x isa Oceananigans.Fields.Field
        haskey(seen, x) || (seen[x] = nothing; push!(found, Symbol(path) => x))
    elseif x isa NamedTuple || x isa Tuple
        for (name, value) in pairs(x)
            collect_model_fields!(found, seen, value, string(path, ".", name), depth + 1)
        end
    elseif isstructtype(typeof(x)) && !(x isa Oceananigans.Grids.AbstractGrid) && !(x isa Module) &&
           any(prefix -> startswith(string(parentmodule(typeof(x))), prefix), ("Breeze", "Oceananigans"))
        for name in fieldnames(typeof(x))
            isdefined(x, name) && collect_model_fields!(found, seen, getfield(x, name), string(path, ".", name), depth + 1)
        end
    end
    return found
end

function diagnostic_restart_state(model::AtmosphereModel)
    found = diagnostic_restart_fields(model)
    return NamedTuple{Tuple(first.(found))}(Tuple(prognostic_state(last(field)) for field in found))
end

function restore_diagnostic_restart_state!(model::AtmosphereModel, from)
    for (name, field) in diagnostic_restart_fields(model)
        haskey(from, name) && restore_prognostic_state!(field, getproperty(from, name))
    end
    return model
end
