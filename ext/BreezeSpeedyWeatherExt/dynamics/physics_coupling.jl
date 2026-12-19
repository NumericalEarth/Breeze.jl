#####
##### The column physics in the spectral dynamics: the turbulence closure and the microphysics of the stages
#####

# A turbulence closure with prognostic turbulent kinetic energy, `closure = TKEBasedTurbulenceClosure(...)`, is
# applied by the moist dynamics in its column physics: the model carries `MoistTurbulentMixing` (the
# closure in the heights and the budgets of the hydrostatic column) as its closure fields and no closure
# of its own, so its tendencies hold no turbulent flux. The mixing is one implicit step at the end of
# every time step (`HydrostaticEquations.step_turbulent_mixing!`). The tracer `ρe` that
# `AtmosphereModel` gives the closure is carried by the spectral transport as every tracer is, per unit
# mass. The surface fluxes are the fields `model.closure_fields.surface_fluxes`, zero unless a driver or
# a coupler fills them.
AtmosphereModels.column_physics_closure(::SpectralDynamics{<:HydrostaticMoisture}, closure::TKEBasedTurbulenceClosure, grid, clock) =
    (nothing, MoistTurbulentMixing(grid, clock, closure))

# Internal prototyping switch (not public API), to be set before the first time step. What the microphysics
# scheme does in the stages, through the interface of `AtmosphereModel`: `:all`, the sedimentation of its
# condensate and its sources; `:sedimentation`, the fall alone (no conversion, evaporation or melting);
# `:none`, nothing, so that the dynamics carries a state of water that no process changes. The diagnosis
# of the state, and with it the adjustment to saturation of a scheme that adjusts, is not part of this.
const STAGE_MICROPHYSICS = Ref(:all)

# Whether the fall of the condensate is part of the tendencies of the stages of `timestepper`. It is
# where every stage is a convex combination of forward steps, which the implicit fall then keeps
# non-negative. A time stepper whose stages are not (it recombines the tendencies of its stages with
# weights of both signs) leaves negative condensate ahead of a front that crosses more than one layer
# per time step: it lets the condensate fall once per time step instead (`sediment_over_time_step!`).
sedimentation_in_stages(timestepper) = true

# `sources = false`: the fall only, without the microphysical sources (see `AtmosphereModels.uses_scalar_tendencies`)
function add_stage_microphysics!(microphysics, model; sources::Bool = true)
    mode = STAGE_MICROPHYSICS[]
    requires_pressure_level_grid(microphysics) || return nothing
    mode === :none && return nothing

    # The fall is in the stages that are convex combinations of forward steps
    if sedimentation_in_stages(model.timestepper)
        add_sedimentation_tendencies!(model)
        add_passive_sedimentation_tendencies!(model)
    end

    sources && mode === :all && AtmosphereModels.compute_microphysical_tendencies!(microphysics, model)

    return nothing
end

# The fall of the condensate over a whole time step, for a time stepper that does not have it in its
# stages: after the dynamics of the step, from its diagnosed state, and before the end of the
# microphysics update takes the fallout out of the column
function sediment_stage_fallout!(model, Δt)
    requires_pressure_level_grid(model.microphysics) || return nothing
    STAGE_MICROPHYSICS[] === :none && return nothing
    sedimentation_in_stages(model.timestepper) || sediment_over_time_step!(model, Δt)
    return nothing
end

# A scheme that evaluates its rates and fall speeds at the density of the air
# (`HydrostaticEquations.air_density_microphysics`) runs through the stages on the σ grid as on a
# pressure-level grid: the stages hold its sedimentation through the physical depth of every layer
# (`HydrostaticEquations.sedimentation_layer_depth`), and the water that falls through the ground
# leaves the column with the fallout of the stages, as there.
HydrostaticEquations.label_grid_microphysics(::SpectralDynamics) = true
