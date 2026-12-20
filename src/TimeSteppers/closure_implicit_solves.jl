#####
##### The vertically implicit solves of a stage and the closure's hooks around them
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Solve the prognostics of `model` vertically implicitly over a stage of length `Δt`, after their explicit stage
update, and call the closure's hooks around the solves, in the order of every time stepper:

1. the closure's prognostics for which [`solved_before_other_variables`](@ref AtmosphereModels.solved_before_other_variables)
   holds (the TKE), each after `closure_before_implicit_solve!`, then `closure_after_first_solves!`, so that the
   diffusivities of the other solves can be those of the solved closure prognostics;
2. momentum and the tracers that `solved(name)` admits, after `closure_before_implicit_solve!` of each;
3. `after_tracer_solves!()`, which moves the content of the condensate the tracers' solves sedimented;
4. `closure_before_thermodynamic_solve!`, the solve of the thermodynamic variable and `closure_after_implicit_solves!`.

The time stepper solves through `solve!(names)`, which solves the prognostics `names` (a tuple), one by one or
together: the solves of step 2 depend on no other solve of the step, so a time stepper may batch them. A stage that
uses this order makes [`closure_prognostics_solved_first`](@ref AtmosphereModels.closure_prognostics_solved_first) hold.
"""
function implicit_solves_with_closure_hooks!(solve!, solved, after_tracer_solves!, model, Δt)
    closure = model.closure
    closure_fields = model.closure_fields
    names = keys(prognostic_fields(model))
    θ = thermodynamic_density_name(model.formulation)

    first = filter(name -> AtmosphereModels.solved_before_other_variables(closure, name), names)
    solve_after_hooks!(solve!, closure_fields, closure, model, first)
    closure_after_first_solves!(closure_fields, closure, model, Δt)

    others = filter(name -> name !== θ && name ∉ first && solved(name), names)
    solve_after_hooks!(solve!, closure_fields, closure, model, others)

    after_tracer_solves!()
    closure_before_thermodynamic_solve!(closure_fields, closure, model, Δt)
    solve!((θ,))
    closure_after_implicit_solves!(closure_fields, closure, model, Δt)

    return nothing
end

# `closure_before_implicit_solve!` of each of `names`, then their solves. A hook reads the prognostic it is called
# for, which the solve of another prognostic of `names` does not change.
function solve_after_hooks!(solve!, closure_fields, closure, model, names)
    isempty(names) && return nothing
    for name in names
        closure_before_implicit_solve!(closure_fields, closure, model, name)
    end
    solve!(names)
    return nothing
end
