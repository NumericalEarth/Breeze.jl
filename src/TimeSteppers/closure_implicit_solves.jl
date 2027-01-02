#####
##### The vertically implicit solves of a stage and the closure's hooks around them
#####

# The stage kernels store the state of the start of the step where they update it. A component that compares it with a
# later state also interpolates it from the halos: the periodic images and the faces between ranks or regions.
# `update_state!` filled those of the prognostic momentum.
function store_step_start_momentum_halos!(Uⁿ, model)
    AtmosphereModels.uses_earlier_stages(model.closure) || return nothing
    copy_parent!(Uⁿ.ρu, model.momentum.ρu)
    copy_parent!(Uⁿ.ρv, model.momentum.ρv)
    return nothing
end

# Solve TKE first to update diffusivities, then tracers and momentum before thermodynamics.
function implicit_solves_with_closure_hooks!(solve!, solved, after_tracer_solves!, model, Δt)
    closure = model.closure
    closure_fields = model.closure_fields
    names = keys(prognostic_fields(model))
    Gⁿ = model.timestepper.Gⁿ
    scratch = (ρu = Gⁿ.ρu, ρv = Gⁿ.ρv) # the stage has applied its tendencies
    θ = thermodynamic_density_name(model.formulation)

    first = filter(name -> AtmosphereModels.solved_before_other_variables(closure, name), names)
    solve_after_hooks!(solve!, closure_fields, closure, model, first, scratch)
    closure_after_first_solves!(closure_fields, closure, model, Δt)

    others = filter(name -> name !== θ && name ∉ first && solved(name), names)
    solve_after_hooks!(solve!, closure_fields, closure, model, others, scratch)

    after_tracer_solves!()
    closure_before_thermodynamic_solve!(closure_fields, closure, model, Δt)
    solve!((θ,))
    closure_after_implicit_solves!(closure_fields, closure, model, Δt, scratch)

    return nothing
end

# `closure_before_implicit_solve!` of each of `names`, then their solves. A hook reads the prognostic it is called
# for, which the solve of another prognostic of `names` does not change.
function solve_after_hooks!(solve!, closure_fields, closure, model, names, scratch)
    isempty(names) && return nothing
    for name in names
        closure_before_implicit_solve!(closure_fields, closure, model, name, scratch)
    end
    solve!(names)
    return nothing
end
