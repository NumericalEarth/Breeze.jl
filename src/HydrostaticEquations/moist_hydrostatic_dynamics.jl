#####
##### Moist hydrostatic dynamics: a total-mass coordinate
#####
#
# With water, the coordinate, continuity and every prognostic weight are those of the total mass,
# dry air and all of its water together, and the pressure is the weight of everything above:
#
#   Δp = ΔA + ΔB pˢ               total pressure thickness of a layer; pˢ is the prognostic surface pressure
#   pᶠ = A + B pˢ                 total pressure of a z-face
#   ρ                             the layer mass of the coordinate, Δp / (g Δz), of dry air and water
#   q = ρqˣ / ρ                   the mass fractions of the water, per unit total mass
#
# The prognostic surface pressure is the total surface pressure, which is what a surface pressure
# means anywhere else. Nothing in the equations is per unit dry mass and nothing divides by the
# dry density, so they hold as they are in a layer of water vapor alone (ρᵈ → 0). The transport of
# water by the motion does not change the pressure; water that leaves the column through the
# ground (precipitation) or enters it (evaporation) does, by g times its mass per unit area, and
# the column physics that moves it changes pˢ with it (`change_column_surface_pressure!`).
#
# The potential temperature of the model is the liquid-ice potential temperature θ with the dry
# Exner exponent, θ = H / (ĉᵖ Π) with H = cᵖᵐ T - ℒˡ₀ qˡ the enthalpy and ĉᵖ = qᵈ cᵖᵈ + qᵗ cᵖᵛ, so
# that the Exner function depends on the pressure alone. The pressure-gradient force and the
# hydrostatic integral are those of dry air with θ replaced by the density potential temperature
# θᵨ = ϑ θ,
#
#   ϑ = (Rᵐ / Rᵈ) [ĉᵖ / cᵖᵐ + ℒˡ₀ qˡ / (cᵖᵐ Π θ)] ,
#
# which holds the buoyancy of vapor and the loading of condensate, and every factor of which is
# exactly one without water. θ is not conserved in adiabatic motion with this exponent: the
# first law adds the expansion work 𝒲 D(ln p)/Dt to its tendency.
#
# A model is moist when it is built with a microphysics scheme, and only then: its
# `HydrostaticDynamics` carries a `HydrostaticMoisture`. Every method of this file dispatches on
# that, so a model without microphysics runs the dry code, unchanged.

# Who applies the column physics of a moist model. The time steppers apply it once at the end of
# every step, over the step; a driver that applies it itself (`WarmRainColumnPhysics`, with its
# own number of applications per step) first takes it from them, so that it is applied once.
mutable struct ColumnPhysicsDispatch
    in_time_step :: Bool
end

# When the state of a moist model is checked during an integration: every `interval` time steps,
# or never with `interval = 0`. See `validate_moist_hydrostatic_state`.
mutable struct StateValidation
    interval :: Int
end

struct HydrostaticMoisture{T, I, S, D, E, L, P, F, C, V}
    density_potential_temperature :: T  # θᵨ = ϑ θ at cell centers
    interface_pressure :: I             # total pressure pᶠ = A + B pˢ at z-faces
    total_surface_pressure :: S         # pˢ, the prognostic surface pressure itself
    total_density :: D                  # ρ, the layer mass of the coordinate itself
    column_enthalpy :: E                # scratch of the column physics: the enthalpy a layer is given
    ledger :: L                         # accumulated fluxes through the ground (two-dimensional)
    surface_precipitation :: P          # SurfacePrecipitationFlux of the last time step
    fallout :: F                        # sedimentation of the stages of a time step (`stage_fallout`), or nothing
    column_physics :: C                 # ColumnPhysicsDispatch, or nothing inside kernels
    state_validation :: V               # StateValidation, or nothing inside kernels
end

# Kernels read the fields only
Adapt.adapt_structure(to, moisture::HydrostaticMoisture) =
    HydrostaticMoisture(adapt(to, moisture.density_potential_temperature),
                        adapt(to, moisture.interface_pressure),
                        adapt(to, moisture.total_surface_pressure),
                        adapt(to, moisture.total_density),
                        adapt(to, moisture.column_enthalpy),
                        adapt(to, moisture.ledger),
                        adapt(to, moisture.surface_precipitation),
                        adapt(to, moisture.fallout),
                        nothing,
                        nothing)

@regional HydrostaticMoisture

# The water that a time step took through the ground, as a flux over that step (kg m⁻² s⁻¹), in
# total and in its frozen part. The removals of a step add to it; the first removal of a new
# iteration of the clock zeroes it, so it holds what the last step that removed water removed.
struct SurfacePrecipitationFlux{T, F, I}
    total :: T          # kg m⁻² s⁻¹, all phases
    frozen :: F         # kg m⁻² s⁻¹, the ice part of the total
    iteration :: I      # Base.RefValue{Int}: the iteration of the clock the fields belong to; nothing inside kernels
end

SurfacePrecipitationFlux(grid) = SurfacePrecipitationFlux(Field{Center, Center, Nothing}(grid),
                                                          Field{Center, Center, Nothing}(grid),
                                                          Ref(-1))

Adapt.adapt_structure(to, flux::SurfacePrecipitationFlux) =
    SurfacePrecipitationFlux(adapt(to, flux.total), adapt(to, flux.frozen), nothing)

@regional SurfacePrecipitationFlux

# Zero the flux at the first removal of a new iteration of the clock
function begin_surface_precipitation!(flux::SurfacePrecipitationFlux, clock)
    if flux.iteration[] != clock.iteration
        set!(flux.total, 0)
        set!(flux.frozen, 0)
        flux.iteration[] = clock.iteration
    end
    return nothing
end

# Add the water `total`, of which `frozen` is ice, removed through the ground over a step of
# length `step_Δt`, kg m⁻²
@inline function add_surface_precipitation!(flux, i, j, total, frozen, step_Δt)
    @inbounds begin
        flux.total[i, j, 1] += total / step_Δt
        flux.frozen[i, j, 1] += min(frozen, total) / step_Δt
    end
    return nothing
end

const MoistHydrostaticDynamics = HydrostaticDynamics{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any,
                                                     <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:HydrostaticMoisture}

const MoistHydrostaticModel = AtmosphereModel{<:MoistHydrostaticDynamics}
const MoistHydrostaticPotentialTemperatureModel =
    AtmosphereModel{<:MoistHydrostaticDynamics, <:LiquidIcePotentialTemperatureFormulation}

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the water that the last time step of moist `HydrostaticDynamics` took through the ground,
as a flux over that step: a named tuple of two-dimensional fields, `total` and its `frozen` part,
in kg m⁻² s⁻¹. Over a step of length Δt, `total` times Δt is what that step added to the
accumulated surface rain of the ledger, `dynamics.moisture.ledger.surface_rain`.
"""
surface_precipitation_flux(dynamics::MoistHydrostaticDynamics) =
    (total = dynamics.moisture.surface_precipitation.total, frozen = dynamics.moisture.surface_precipitation.frozen)

# Fluxes through the ground accumulated over the integration, per unit area. The frictional
# heating is not a flux through a boundary: it is the potential energy that falling rain leaves
# in the air it falls through, reported beside the fluxes.
#
# The accumulated fluxes are compensated sums in the float type of the grid: over years a column holds
# thousands of kg m⁻² of rain, where the spacing of Float32 (about 5e-4 kg m⁻² at 6000 kg m⁻²) is
# not small beside the rain of one step, so a plain Float32 total would drop or round the light rain.
# Each total has a carry (`*_carry`) that holds what the additions have rounded away, so that the
# total is the sum of its increments to the rounding of the total itself, with no arithmetic wider
# than that of the grid (a device may have no Float64). `total - carry`, taken in a wider type, is
# the sum to the rounding of the carry.
# The Courant number is a running maximum, not a sum.
function precipitation_ledger(grid)
    return (surface_rain = accumulation_field(grid),                              # kg m⁻²
            precipitation_energy = accumulation_field(grid),                      # J m⁻²: P (cˡ T - ℒˡ₀ + Φˢ) + kinetic
            precipitation_kinetic_energy = accumulation_field(grid),              # J m⁻²: the kinetic part, P Σ ΔB 𝒦
            rain_frictional_heating = accumulation_field(grid),                   # J m⁻²
            maximum_sedimentation_courant = Field{Center, Center, Nothing}(grid), # V Δt / (physical depth)
            surface_rain_carry = accumulation_field(grid),                        # what the totals have rounded away
            precipitation_energy_carry = accumulation_field(grid),
            precipitation_kinetic_energy_carry = accumulation_field(grid),
            rain_frictional_heating_carry = accumulation_field(grid))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a two-dimensional `Field{Center, Center, Nothing}` on `grid`, in the float type of the grid,
for a total accumulated over an integration or for the carry of one. A total that grows over years
while each time step adds a small increment loses those increments in `Float32`; `accumulate_ledger!`
with a carry keeps them.
"""
accumulation_field(grid) = Field{Center, Center, Nothing}(grid)

# Add `increment` to the accumulated total `ledger[i, j, 1]`, in the element type of the total
@inline function accumulate_ledger!(ledger, i, j, increment)
    @inbounds ledger[i, j, 1] += convert(eltype(ledger), increment)
    return nothing
end

# Add `increment` to the accumulated total `ledger[i, j, 1]` with the compensation of Kahan: `carry`
# holds what the additions have rounded the total up by (the sum of the increments is total - carry),
# is taken from the increment before it is added, and takes the rounding of this addition, which is
# recovered exactly from the larger of the two terms.
@inline function accumulate_ledger!(ledger, carry, i, j, increment)
    @inbounds begin
        total = ledger[i, j, 1]
        compensated = convert(eltype(ledger), increment) - carry[i, j, 1]
        new_total = total + compensated
        carry[i, j, 1] = ifelse(abs(total) ≥ abs(compensated), (new_total - total) - compensated, (new_total - compensated) - total)
        ledger[i, j, 1] = new_total
    end
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Restore the fields of `ledger` from the checkpointed state `from`, converting the saved data to the
element type of each field: checkpoints written while the accumulated totals were `Float64` on every
grid hold them in `Float64`. A field that `from` does not have is set to zero: checkpoints written
before the totals were compensated sums have no carries.
"""
function restore_ledger!(ledger::NamedTuple, from)
    for name in keys(ledger)
        restore_ledger_field!(ledger[name], haskey(from, name) ? from[name] : nothing)
    end
    return ledger
end

function restore_ledger_field!(field, ::Nothing)
    fill!(field, 0)
    return nothing
end

function restore_ledger_field!(field, from)
    FT = eltype(field)
    @apply_regionally data = data_with_eltype(FT, from.data)
    Oceananigans.restore_prognostic_state!(field, merge(from, (; data)))
    return nothing
end

data_with_eltype(FT, data::AbstractArray) = FT.(data) # on the device that holds `data`

# What the sedimentation of the stages of one time step moves, with the weights of the stages in the
# state at the end of the step: the water through
# every z-face and the enthalpy it carries, per unit area and time, and what the stages add to the
# potential temperature of every layer, per unit area and time (K kg m⁻² s⁻¹). The tendencies of the
# first stage of a step are built before the step before it is complete, so they have registers of
# their own, from which the second stage starts the sums.
function stage_fallout(grid, species=0)
    return (water_flux = ZFaceField(grid),                              # kg m⁻² s⁻¹, positive downward
            enthalpy_flux = ZFaceField(grid),                           # W m⁻²
            potential_temperature_increment = CenterField(grid),        # K kg m⁻² s⁻¹
            first_stage_water_flux = ZFaceField(grid),
            first_stage_enthalpy_flux = ZFaceField(grid),
            first_stage_potential_temperature_increment = CenterField(grid),
            frozen_surface_water_flux = Field{Center, Center, Nothing}(grid),   # kg m⁻² s⁻¹, the ice through the ground
            first_stage_frozen_surface_water_flux = Field{Center, Center, Nothing}(grid),
            # the flux of each sedimenting condensate through the lower face of every layer, which the column
            # sweep of `_sediment_columns!` hands to the kernel over the cells (`_add_sedimentation_tendencies!`)
            condensate_fluxes = ntuple(_ -> ZFaceField(grid), species))
end

# The total surface pressure and the total density are those of the coordinate: the same fields
function HydrostaticMoisture(grid, surface_pressure, density, fallout)
    return HydrostaticMoisture(CenterField(grid),
                               ZFaceField(grid),
                               surface_pressure,
                               density,
                               CenterField(grid),
                               precipitation_ledger(grid),
                               SurfacePrecipitationFlux(grid),
                               fallout,
                               ColumnPhysicsDispatch(true),
                               StateValidation(1))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Choose whether the time stepper of `model`, an `AtmosphereModel` with moist `HydrostaticDynamics`,
applies the column physics at the end of every time step (`true`, the default of a new model),
or leaves it to the driver (`false`), as [`WarmRainColumnPhysics`](@ref) requires.
"""
function column_physics_in_time_step!(model::MoistHydrostaticModel, in_time_step::Bool)
    model.dynamics.moisture.column_physics.in_time_step = in_time_step
    return nothing
end

column_physics_in_time_step(model::MoistHydrostaticModel) = model.dynamics.moisture.column_physics.in_time_step

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply the column physics of `microphysics` over the time step that `model` has just taken, unless
a driver has taken it over with [`column_physics_in_time_step!`](@ref), and check the state of
the model (see [`state_validation_interval!`](@ref)). Called by the time steppers.
"""
function time_step_column_physics!(microphysics, model::MoistHydrostaticModel)
    column_physics_in_time_step(model) && apply_column_physics!(microphysics, model)
    return nothing
end

# The column physics of a scheme: warm rain (sources and sedimentation) by default
apply_column_physics!(microphysics, model) = warm_rain_column_physics!(microphysics, model)

with_moisture(dynamics, ::Nothing, grid) = dynamics

# A scheme that runs through the generic interface acts in the stages, where its condensate falls
moist_stage_fallout(microphysics, grid) =
    requires_pressure_level_grid(microphysics) ? stage_fallout(grid, length(AtmosphereModels.condensate_field_names(microphysics))) : nothing

with_moisture(dynamics, microphysics, grid) =
    HydrostaticDynamics(dynamics.pressure_coefficient,
                        dynamics.surface_pressure_coefficient,
                        dynamics.surface_pressure,
                        dynamics.surface_geopotential,
                        dynamics.density,
                        dynamics.pressure,
                        dynamics.exner_function,
                        dynamics.interface_exner_function,
                        dynamics.geopotential,
                        dynamics.vertical_mass_flux,
                        dynamics.hyperdiffusion,
                        dynamics.vertical_diffusion,
                        dynamics.top_pressure,
                        dynamics.standard_pressure,
                        HydrostaticMoisture(grid, dynamics.surface_pressure, dynamics.density,
                                            moist_stage_fallout(microphysics, grid)),
                        dynamics.height_coordinate,
                        dynamics.pressure_gradient_reference,
                        dynamics.discretization,
                        dynamics.density_stamp)

# A model with a microphysics scheme carries water, and its dynamics the diagnostics of the
# moist column
function AtmosphereModels.materialize_dynamics(dynamics::HydrostaticDynamics, grid, boundary_conditions, constants,
                                               microphysics, formulation)
    dry_dynamics = AtmosphereModels.materialize_dynamics(dynamics, grid, boundary_conditions, constants)
    return with_moisture(dry_dynamics, microphysics, grid)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the total density of moist `HydrostaticDynamics`: the layer mass of its coordinate, of dry
air and all water, per unit area and unit of the grid's vertical coordinate. It recovers the mass
fractions from the prognostic densities. On a label grid it is not the density of the air in
kg m⁻³, which is ``p / (Rᵐ T)``.
"""
AtmosphereModels.total_density(dynamics::MoistHydrostaticDynamics) = dynamics.density

# The prognostic surface pressure, which is the total surface pressure
AtmosphereModels.surface_pressure(dynamics::MoistHydrostaticDynamics) = dynamics.surface_pressure

#####
##### Microphysics on the hydrostatic core
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return whether `microphysics` has been adapted to `HydrostaticDynamics`, whose vertical
coordinate is a label rather than a height and whose densities are masses per unit of that
label. A scheme that has not is rejected when the model is built: its rates and fall speeds
would be computed with the wrong density and the wrong layer depth, without an error.
"""
supports_hydrostatic_dynamics(microphysics) = false
supports_hydrostatic_dynamics(::Nothing) = true

# A scheme that runs through the generic microphysics interface reads Δz as a physical depth,
# which it is on a `PressureLevelGrid` only (the grid of the label coordinate holds labels)
requires_pressure_level_grid(microphysics) = false

# Whether such a scheme evaluates its rates and fall speeds at the density of the air
# (`AtmosphereModels.microphysical_air_density`), and so may also run on the grid of a label coordinate
# of a dynamics that allows it (`label_grid_microphysics`). Extended where the scheme is defined.
air_density_microphysics(microphysics) = false

# Whether the dynamics lets such a scheme run on the grid of its label coordinate: its stages hold the
# sedimentation with the physical depth of `sedimentation_layer_depth`. Extended by the spectral dynamics.
label_grid_microphysics(dynamics) = false

# Whether `model` runs its microphysics through the generic interface on a grid whose Δz is not a depth,
# which it may not
unsupported_label_grid_microphysics(model) =
    requires_pressure_level_grid(model.microphysics) && !has_pressure_levels(model.grid) &&
    !(air_density_microphysics(model.microphysics) && label_grid_microphysics(model.dynamics))

#####
##### The density of the air and the depth of a layer, where the coordinate is a label
#####
#
# On the grid of a label coordinate the total density of the dynamics is the mass of a layer per unit
# area and unit label, ρ = Δp / (g Δz) with Δz the label depth. The rates and the fall speeds of a
# scheme are evaluated at the density of the air of the equation of state, ρᵐ = p / (Rᵐ T), and the
# condensate falls through the physical depth of the layer, Δp / (g ρᵐ) = ρ Δz / ρᵐ. On a
# PressureLevelGrid both are those of the grid, which already holds them.

@inline AtmosphereModels.microphysical_air_density(i, j, k, grid, ::MoistHydrostaticDynamics, ρ, 𝒰, constants) =
    Thermodynamics.density(𝒰, constants)

@inline AtmosphereModels.microphysical_air_density(i, j, k, grid::PressureLevelGrid, ::MoistHydrostaticDynamics, ρ, 𝒰, constants) = ρ

# What the depth of a layer is computed from: the pressure, the temperature and the mass fractions of water
function sedimentation_air_state(model)
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    return (; p = model.dynamics.pressure, T = model.temperature, qᵛ = water.qᵛ, qˡ = water.qˡ, qⁱ = water.qⁱ,
              constants = model.thermodynamic_constants)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the physical depth in m of layer `k` of column `(i, j)` through which condensate falls, the
depth of the fall rate `V / Δz`: `Δzᶜᶜᶜ` of a grid whose vertical coordinate is a height or of a
`PressureLevelGrid`, and on the grid of a label coordinate `ρ Δz / ρᵐ`, the mass of the layer per
unit area over the density of the air at its pressure, temperature and water (`air`, from
`sedimentation_air_state`).
"""
@inline sedimentation_layer_depth(i, j, k, grid, ρ, air) = physical_layer_depth_of_label(i, j, k, grid, ρ, air)
@inline sedimentation_layer_depth(i, j, k, grid::PressureLevelGrid, ρ, air) = Δzᶜᶜᶜ(i, j, k, grid)

@inline function physical_layer_depth_of_label(i, j, k, grid, ρ, air)
    ρᵐ = physical_density(i, j, k, air.p, air.T, air.qᵛ, air.qˡ, air.qⁱ, air.constants)
    safe_ρᵐ = ifelse(ρᵐ > 0, ρᵐ, one(ρᵐ))
    return @inbounds ρ[i, j, k] * Δzᶜᶜᶜ(i, j, k, grid) / safe_ρᵐ
end

# The end of the time step, whatever the scheme and whoever applies its column physics: the state is
# checked here, once, and not in each of the `update_state!`s of the step
function AtmosphereModels.end_of_microphysics_update!(dynamics::MoistHydrostaticDynamics, model)
    remove_time_step_fallout!(dynamics, model)
    validate_time_step_state(dynamics, model)
    return nothing
end

# The two halves of the end of a time step, for a time stepper that keeps what it gives the device
# apart from what it reads from it: the removal of the fallout and the turbulent mixing are work of the
# device alone, and the check of the state copies a number from the device, which waits for it.
# Nothing for dry dynamics.
remove_time_step_fallout!(dynamics, model) = nothing

function remove_time_step_fallout!(dynamics::MoistHydrostaticDynamics, model)
    remove_stage_fallout!(dynamics.moisture.fallout, model)
    step_turbulent_mixing!(model.closure_fields, model)
    return nothing
end

validate_time_step_state(dynamics, model) = nothing
validate_time_step_state(::MoistHydrostaticDynamics, model) = validate_time_step_state(model)

# The turbulent mixing of a model whose dynamics applies its closure in the column physics
# (`AtmosphereModels.column_physics_closure`), once per time step and last: on the state that the
# dynamics, the microphysics and the fall of the condensate have left, after the water that fell has
# been taken out of the column. `HydrostaticMoistTurbulence` adds the method of `MoistTurbulentMixing`.
step_turbulent_mixing!(closure_fields, model) = nothing

# The iteration that the surface precipitation flux of `model` belongs to, a `Ref` that the first
# removal of a time step sets (`begin_surface_precipitation!`), or nothing for a model without one
surface_precipitation_iteration(model) = nothing

function surface_precipitation_iteration(model::MoistHydrostaticModel)
    flux = model.dynamics.moisture.surface_precipitation
    return flux isa SurfacePrecipitationFlux ? flux.iteration : nothing
end

remove_stage_fallout!(::Nothing, model) = nothing

# The water that the sedimentation of the stages took through the ground over the time step just
# taken leaves the coordinate, with the enthalpy of every layer that sedimentation touched made exact
function remove_stage_fallout!(fallout, model)
    isempty(model.sedimentation) && return nothing
    AtmosphereModels.precipitation_mass_change!(model.dynamics, model, model.clock.last_Δt, nothing; stage_fallout=fallout)
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the weights with which the tendencies of each stage of `timestepper` enter the state at
the end of a time step, as fractions of the time step: the state of a variable whose stages are
recombined linearly changes by `Δt Σₛ bₛ Gₛ`. The tendencies of stage `s` are those built while
`clock.stage == s`. Extended by the time steppers of `HydrostaticDynamics`.
"""
function stage_tendency_weights end

# Whether `timestepper` advances the potential temperature density in substeps, as an increment per
# unit volume that it converts to a mass per unit area with the depth of the start of its last stage
# (`set_substepped_scalar_sum!`), rather than with the depth of the stage of each tendency
substepped_potential_temperature(timestepper) = false

# Diagnostic fields of a scheme that are densities per unit volume of the coordinate and must keep
# their mass per unit area when a PressureLevelGrid re-diagnoses its density
# (`rediagnose_layer_density!` carries them at a fixed specific value, as the prognostic densities).
# The rates of an in-place removal of condensate are: `precipitation_mass_change!` reads their mass
# per unit area, ρc Δz = (ρc / ρ) Δp / g, after the `update_state!` of the scheme has re-diagnosed ρ.
carried_microphysical_densities(microphysics, microphysical_fields) = ()

has_pressure_levels(grid) = grid isa PressureLevelGrid
has_pressure_levels(grid::MultiRegion.MultiRegionGrid) = all(getregion(grid, r) isa PressureLevelGrid for r in regions(grid))

# The interface of a supported scheme, extended where the scheme is defined:
#
#   hydrostatic_water_fields(microphysics, microphysical_fields)
#       the mass fractions (qᵛ, qˡ, qⁱ, qᶜˡ) of vapor, of all liquid, of all ice and of cloud liquid
#       (a `ZeroField` for a phase the scheme does not have), the density `ρqˢ` of snow (likewise), the density
#       `ρqʳ` of rain and its sedimentation velocity `wʳ`, as fields
#   rain_source_rates(microphysics, ρ, qᶜˡ, qʳ, q, T, constants)
#       the rates of change of the rain mass fraction by conversion of cloud liquid (≥ 0) and by
#       evaporation (≤ 0), in s⁻¹, with ρ the density of the air in kg m⁻³
#   rain_fall_speed(microphysics, ρ, qʳ)
#       the mass-weighted fall speed of rain in m s⁻¹, positive downward, with the same ρ
function hydrostatic_water_fields end
function rain_source_rates end
function rain_fall_speed end

# The densities whose mass per unit area a change of the surface pressure keeps: the water and the tracers
# The horizontal velocities, whose kinetic energy the water carries through the ground
horizontal_velocities(model) = (u = model.velocities.u, v = model.velocities.v)

column_mass_densities(model) = (water_densities(model)..., passive_microphysical_densities(model)..., values(model.tracers)...)

# The prognostic densities of water, which carry mass: the moisture density and the condensate masses
# that the microphysics scheme declares (`AtmosphereModels.moisture_forcing_names`). They make up the
# total water of the coordinate, of the buoyancy and of the enthalpy of a layer.
water_densities(model) = (model.moisture_density,
                          map(name -> model.microphysical_fields[name],
                              AtmosphereModels.condensate_field_names(model.microphysics))...)

# The other prognostic densities of the scheme (number, rime and volume moments, aerosol): they carry
# no mass, and are carried per unit mass as the tracers of the model are
function passive_microphysical_densities(model)
    microphysics = model.microphysics
    masses = AtmosphereModels.condensate_field_names(microphysics)
    names = filter(name -> name ∉ masses, AtmosphereModels.prognostic_field_names(microphysics))
    return map(name -> model.microphysical_fields[name], names)
end

@inline sum_at(i, j, k, ::Tuple{}) = 0
@inline sum_at(i, j, k, fields::Tuple) = @inbounds first(fields)[i, j, k] + sum_at(i, j, k, Base.tail(fields))

#####
##### Layer mass, total pressure and Exner functions
#####

# The layer mass and the Exner functions of moist air are those of dry air at the total surface
# pressure: what the kernels of moist air read in addition is the total pressure of the z-faces.
@kernel function _compute_moist_layer_mass_and_exner_functions!(ρ, p, Π, Πᶠ, pᶠ, grid, A, B, pˢ, pˢᵗ, κ, g)
    i, j, k = @index(Global, NTuple)
    compute_moist_layer_mass_and_exner_functions!(i, j, k, grid, ρ, p, Π, Πᶠ, pᶠ, A, B, pˢ, pˢᵗ, κ, g)
end

# Pointwise, over (column, level): the layer k recomputes the pressure and the Exner function of both its
# faces, as the scan of a column did, and writes its upper face (the first layer also the lowest face)
@inline function compute_moist_layer_mass_and_exner_functions!(i, j, k, grid, ρ, p, Π, Πᶠ, pᶠ, A, B, pˢ, pˢᵗ, κ, g)
    @inbounds begin
        p⁻ = interface_pressure(i, j, k, A, B, pˢ)
        Πᶠ⁻ = (p⁻ / pˢᵗ)^κ
        p⁺ = interface_pressure(i, j, k+1, A, B, pˢ)
        Πᶠ⁺ = (p⁺ / pˢᵗ)^κ
        Δp = layer_pressure_thickness(i, j, k, A, B, pˢ)
        Πᵏ = layer_exner_function(p⁻, Πᶠ⁻, p⁺, Πᶠ⁺, Δp, κ)

        ρ[i, j, k] = coordinate_layer_density(i, j, k, grid, ρ, Δp, g)
        Π[i, j, k] = Πᵏ
        p[i, j, k] = pˢᵗ * Πᵏ^(1 / κ)
        pᶠ[i, j, k+1] = p⁺
        Πᶠ[i, j, k+1] = Πᶠ⁺
        if k == 1
            pᶠ[i, j, 1] = p⁻
            Πᶠ[i, j, 1] = Πᶠ⁻
        end
    end

    return nothing
end

# The same, as a scan of the column i (for the column kernels)
@inline function compute_column_moist_layer_mass_and_exner_functions!(i, j, grid, ρ, p, Π, Πᶠ, pᶠ, A, B, pˢ, pˢᵗ, κ, g)
    Nz = size(grid, 3)

    @inbounds begin
        p⁻ = interface_pressure(i, j, 1, A, B, pˢ)
        Πᶠ⁻ = (p⁻ / pˢᵗ)^κ
        pᶠ[i, j, 1] = p⁻
        Πᶠ[i, j, 1] = Πᶠ⁻

        for k in 1:Nz
            p⁺ = interface_pressure(i, j, k+1, A, B, pˢ)
            Πᶠ⁺ = (p⁺ / pˢᵗ)^κ
            Δp = layer_pressure_thickness(i, j, k, A, B, pˢ)
            Πᵏ = layer_exner_function(p⁻, Πᶠ⁻, p⁺, Πᶠ⁺, Δp, κ)

            ρ[i, j, k] = coordinate_layer_density(i, j, k, grid, ρ, Δp, g)
            Π[i, j, k] = Πᵏ
            p[i, j, k] = pˢᵗ * Πᵏ^(1 / κ)
            pᶠ[i, j, k+1] = p⁺
            Πᶠ[i, j, k+1] = Πᶠ⁺

            p⁻ = p⁺
            Πᶠ⁻ = Πᶠ⁺
        end
    end

    return nothing
end

function AtmosphereModels.compute_total_density!(model::MoistHydrostaticModel)
    dynamics = model.dynamics
    compute_moist_layer_mass_and_exner_functions!(model)

    # The halos that a kernel reads: those of the density (mass fluxes, mass fractions) and of the
    # Exner function (pressure-gradient force, expansion work), filled together. The layer pressure
    # and the interface pressure are read in their own columns only, and their halos are not filled.
    fill_scalar_halos!(model.grid, (dynamics.density, dynamics.exner_function))

    return nothing
end

# The layer mass, the pressures and the Exner functions of the columns of the interior, without their halos
function compute_moist_layer_mass_and_exner_functions!(model)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    κ = dry_air_gas_constant(constants) / constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration

    @apply_regionally launch!(arch, grid, :xyz, _compute_moist_layer_mass_and_exner_functions!,
                              dynamics.density,
                              dynamics.pressure,
                              dynamics.exner_function,
                              dynamics.interface_exner_function,
                              dynamics.moisture.interface_pressure,
                              grid,
                              dynamics.pressure_coefficient,
                              dynamics.surface_pressure_coefficient,
                              dynamics.surface_pressure,
                              dynamics.standard_pressure, κ, g)

    return nothing
end

# Fill the halos of several scalar fields with one call, so that Oceananigans fills together those
# that share a location and boundary conditions. On a multi-region grid a pair of fields at the
# locations of `u` and `v` would be taken for the two components of a vector, which rotate across
# regions: such a pair is filled one field at a time.
fill_scalar_halos!(grid, fields, args...) = fill_halo_regions!(fields, args...)

const HorizontalVectorLocations = Tuple{Field{Face, Center}, Field{Center, Face}}

function fill_scalar_halos!(::MultiRegion.MultiRegionGrids, fields::HorizontalVectorLocations, args...)
    foreach(field -> fill_halo_regions!(field, args...), fields)
    return nothing
end

#####
##### The halos of `update_state!` on a pressure-level grid
#####
#
# On a pressure-level grid `update_state!` re-diagnoses the density of the grid from the hydrostatic
# integral and carries every scalar density with it (`rediagnose_layer_density!`), then fills the
# halos of the density and of those scalar densities. Until then every kernel of the diagnosis reads
# them, the Exner function and the tracers in its own column only (the thermodynamic state of a
# cell, the density potential temperature, the hydrostatic integral), and the kernel of the layer
# mass leaves the density of a pressure-level grid as it is. So the halos that `update_state!` would
# fill before the diagnosis are left to it: those of the density and of the scalar densities to
# `rediagnose_layer_density!`, and those of the Exner function and of the tracers, which are specific
# here and are not carried, to the fill of the diagnosed fields (`compute_auxiliary_dynamics_variables!`),
# which gives the boundary conditions the arguments they would have had. The surface pressure, which
# sets the metrics of the grid in the halo columns, and the velocities, which the mass flux of
# continuity reads across columns, are filled first as on any grid. On every other grid nothing changes.
AtmosphereModels.compute_state_total_density!(model::MoistHydrostaticModel) = compute_state_layer_mass!(model.grid, model)
AtmosphereModels.fill_state_prognostic_halos!(model::MoistHydrostaticModel) = fill_undiagnosed_prognostic_halos!(model.grid, model)

compute_state_layer_mass!(grid, model) = AtmosphereModels.compute_total_density!(model)
compute_state_layer_mass!(::PressureLevelGrid, model) = compute_moist_layer_mass_and_exner_functions!(model)

fill_undiagnosed_prognostic_halos!(grid, model) =
    AtmosphereModels.fill_prognostic_halo_regions!(model, boundary_condition_args(model)...)

function fill_undiagnosed_prognostic_halos!(::PressureLevelGrid, model)
    args = boundary_condition_args(model)
    fill_horizontal_velocity_halos!(model.momentum, args...)
    fill_halo_regions!(model.dynamics.surface_pressure, args...)
    return nothing
end

# The fields whose halos `update_state!` leaves to the fill of the diagnosed fields on a pressure-level grid
deferred_halo_fields(grid, model) = ()
deferred_halo_fields(::PressureLevelGrid, model) = (model.dynamics.exner_function, values(model.tracers)...)

# The moist diagnosis does not check the layer mass itself (see `validate_moist_hydrostatic_state`)
validate_new_layer_mass(model::MoistHydrostaticModel) = validate_layer_mass(model.dynamics)

#####
##### Density potential temperature, geopotential and mass flux
#####

# ϑ = θᵨ / θ. In dry air the mixture constants are those of dry air and the condensate holds no
# latent energy, so every factor is exactly one.
@inline function density_potential_temperature_factor(θ, Π, q, constants)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵐ = mixture_gas_constant(q, constants)
    cᵖᵐ = mixture_heat_capacity(q, constants)
    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    ℒq = condensate_latent_energy(q, constants)
    Πθ = Π * θ
    safe_Πθ = ifelse(Πθ == 0, one(Πθ), Πθ)
    return Rᵐ / Rᵈ * (ĉᵖ / cᵖᵐ + ℒq / (cᵖᵐ * safe_Πθ))
end

# Only for a state that changed in the check `generation` (`check_diagnosed_state!`), or that was not checked
@kernel function _compute_density_potential_temperature!(changed, generation, θᵨ, grid, θ, Π, qᵛ, qˡ, qⁱ, constants)
    i, j, k = @index(Global, NTuple)
    state_changed(changed, generation) &&
        compute_cell_density_potential_temperature!(i, j, k, θᵨ, θ, Π, qᵛ, qˡ, qⁱ, constants)
end

@inline function compute_cell_density_potential_temperature!(i, j, k, θᵨ, θ, Π, qᵛ, qˡ, qⁱ, constants)
    @inbounds begin
        q = MoistureMassFractions(qᵛ[i, j, k], qˡ[i, j, k], qⁱ[i, j, k])
        θᵨ[i, j, k] = density_potential_temperature_factor(θ[i, j, k], Π[i, j, k], q, constants) * θ[i, j, k]
    end
    return nothing
end

# Physical depth of layer `k`, in m, from the hydrostatic integral: ΔΦ / g across the layer
@inline physical_layer_depth(i, j, k, θᵨ, Πᶠ, cᵖᵈ, g) =
    @inbounds cᵖᵈ * θᵨ[i, j, k] * (Πᶠ[i, j, k] - Πᶠ[i, j, k+1]) / g

# Density of the air of layer `k` in kg m⁻³: the equation of state at the layer pressure
@inline function physical_density(i, j, k, p, T, qᵛ, qˡ, qⁱ, constants)
    q = @inbounds MoistureMassFractions(qᵛ[i, j, k], qˡ[i, j, k], qⁱ[i, j, k])
    return @inbounds Thermodynamics.density(T[i, j, k], p[i, j, k], q, constants)
end

# The sedimentation velocity of rain through the z-face `k`, the lower face of its donor layer
# `k`: the grid's vertical coordinate is a label, so a fall speed V in m s⁻¹ crosses the layer at
# - V Δz / (physical depth), in units of that coordinate per second.
@kernel function _compute_rain_sedimentation_velocity!(wʳ, grid, microphysics, ρ, ρqʳ, θᵨ, Πᶠ, p, T, qᵛ, qˡ, qⁱ,
                                                       constants, cᵖᵈ, g)
    i, j, k = @index(Global, NTuple)
    compute_cell_rain_sedimentation_velocity!(i, j, k, wʳ, grid, microphysics, ρ, ρqʳ, θᵨ, Πᶠ, p, T, qᵛ, qˡ, qⁱ,
                                              constants, cᵖᵈ, g)
end

# A scheme without rain between time steps (instantaneous precipitation) has no fall speed
@inline compute_cell_rain_sedimentation_velocity!(i, j, k, ::Nothing, grid, microphysics, ρ, ρqʳ, θᵨ, Πᶠ, p, T, qᵛ, qˡ, qⁱ,
                                                  constants, cᵖᵈ, g) = nothing

@inline function compute_cell_rain_sedimentation_velocity!(i, j, k, wʳ, grid, microphysics, ρ, ρqʳ, θᵨ, Πᶠ, p, T, qᵛ, qˡ, qⁱ,
                                                           constants, cᵖᵈ, g)
    @inbounds begin
        ρᵖʰ = physical_density(i, j, k, p, T, qᵛ, qˡ, qⁱ, constants)
        V = positive_rain_fall_speed(microphysics, ρᵖʰ, ρqʳ[i, j, k] / ρ[i, j, k])
        depth = physical_layer_depth(i, j, k, θᵨ, Πᶠ, cᵖᵈ, g)
        safe_depth = ifelse(depth > 0, depth, one(depth))
        wʳ[i, j, k] = ifelse(depth > 0, - V * Δzᶜᶜᶜ(i, j, k, grid) / safe_depth, zero(depth))
    end
    return nothing
end

# The diagnosis of a column of a pressure-level grid in one kernel, cell by cell in the order of the separate
# kernels (`diagnose_moist_columns!`): θᵨ unless the diagnostics of an unchanged state are kept
# (`state_changed` with the check `checked`), then, for a state that changed in the check `generation`, the
# density with the densities, the stamp, the tracers, the thermodynamic variables and θᵨ of the new state
# (`rediagnose_changed_cell!`); then the geopotential from that θᵨ, and the fall speed of rain. Each reads
# what the others write in its own column alone, and nothing across columns.
@kernel function _diagnose_moist_pressure_level_columns!(θᵨ, Φ, ρ, wʳ, grid, densities, θ, Π, Πᶠ, Φˢ, qᵛ, qˡ, qⁱ,
                                                         microphysics, ρqʳ, p, T, constants, cᵖᵈ, g,
                                                         changed, checked, generation, cells, stamped, Nk,
                                                         tracers, thermodynamics, θᵨ_cell)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    keep = !state_changed(changed, checked)
    rediagnose = @inbounds changed[1, 1, 1] == generation

    for k in 1:Nz
        keep || compute_cell_density_potential_temperature!(i, j, k, θᵨ, θ, Π, qᵛ, qˡ, qⁱ, constants)
        rediagnose && rediagnose_changed_cell!(i, j, k, ρ, grid, densities, θᵨ, Πᶠ, cᵖᵈ, g, cells, stamped, Nk,
                                               tracers, thermodynamics, θᵨ_cell)
    end

    compute_column_geopotential!(i, j, grid, Φ, Φˢ, θᵨ, Π, Πᶠ, cᵖᵈ)

    for k in 1:Nz
        compute_cell_rain_sedimentation_velocity!(i, j, k, wʳ, grid, microphysics, ρ, ρqʳ, θᵨ, Πᶠ, p, T, qᵛ, qˡ, qⁱ,
                                                  constants, cᵖᵈ, g)
    end
end

# Rain that is not there does not fall. The fall speed is evaluated for every cell, so it is
# given a positive mass fraction and a finite density, and discarded otherwise.
@inline function positive_rain_fall_speed(microphysics, ρ, qʳ)
    raining = (qʳ > 0) & isfinite(ρ) & (ρ > 0)
    safe_ρ = ifelse(raining, ρ, one(ρ))
    safe_qʳ = ifelse(raining, qʳ, one(qʳ))
    return ifelse(raining, rain_fall_speed(microphysics, safe_ρ, safe_qʳ), zero(ρ))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Throw an `ArgumentError` unless every prognostic density of water of `model` is a number.
"""
function validate_moist_state(model)
    for ρq in water_densities(model)
        (isfinite(minimum(ρq)) && isfinite(maximum(ρq))) ||
            throw(ArgumentError("A density of water of HydrostaticDynamics is not a number: the integration has failed."))
    end
    return nothing
end

# What is wrong with a cell, as bits: 1 for a layer whose mass is not positive (or not a number),
# 2 for a density of water that is not a number
@inline all_finite() = true
@inline all_finite(ρq, others...) = isfinite(ρq) & all_finite(others...)

@inline cell_state_defects(ρ, ρqˣ...) = ifelse(ρ > 0, 0x00, 0x01) | ifelse(all_finite(ρqˣ...), 0x00, 0x02)

# The defects of all the cells of `model`, in one reduction over the dry density and the densities of water
state_defects(model) = state_defects(model.grid, model.dynamics.density, water_densities(model))

state_defects(grid, ρ, ρqˣ) = mapreduce(cell_state_defects, |, interior(ρ), map(interior, ρqˣ)...; init=0x00)

function state_defects(grid::MultiRegion.MultiRegionGrids, ρ, ρqˣ)
    defects = 0x00
    for region in regions(grid)
        regional_ρqˣ = map(ρq -> getregion(ρq, region), ρqˣ)
        defects |= state_defects(getregion(grid, region), getregion(ρ, region), regional_ρqˣ)
    end
    return defects
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Throw unless the state of `model`, an `AtmosphereModel` with moist `HydrostaticDynamics`, is one
that can be integrated: a `DomainError` if a layer has a mass that is not positive (see
[`validate_layer_mass`](@ref)), an `ArgumentError` if a density of water is not a number.

Both are found by one reduction over the grid, which copies one number from the device. That
copy waits for the device, so the state is not checked in `update_state!`, which a time step
calls several times: it is checked when the state is set, and at the end of a time step (see
[`state_validation_interval!`](@ref)). A state that fails inside a time step therefore stops the
integration at the end of that step rather than at the stage that produced it; nothing that is
not a number becomes one again in between.
"""
function validate_moist_hydrostatic_state(model)
    iszero(state_defects(model)) && return nothing

    # Something is wrong: find what, and say so
    validate_layer_mass(model.dynamics)
    validate_moist_state(model)

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Check the state of `model`, an `AtmosphereModel` with moist `HydrostaticDynamics`, at the end of
every `interval`-th time step (see [`validate_moist_hydrostatic_state`](@ref)), or never during
an integration with `interval = 0`. A new model checks every time step. The state is always
checked when it is set.
"""
function state_validation_interval!(model::MoistHydrostaticModel, interval::Integer)
    interval ≥ 0 || throw(ArgumentError("The state validation interval must not be negative, got $interval"))
    model.dynamics.moisture.state_validation.interval = interval
    return nothing
end

state_validation_interval(model::MoistHydrostaticModel) = model.dynamics.moisture.state_validation.interval

function validate_time_step_state(model)
    interval = state_validation_interval(model)
    (interval > 0 && model.clock.iteration % interval == 0) && validate_moist_hydrostatic_state(model)
    return nothing
end

# The halos of the auxiliary thermodynamic variables that a kernel reads across a column (those of
# the potential temperature and of the mass fractions that are transported) are filled with the
# others that the tendencies read, once everything is diagnosed
# (`compute_auxiliary_dynamics_variables!`): no kernel in between reads across a column.
AtmosphereModels.fill_auxiliary_thermodynamic_halos!(::MoistHydrostaticModel) = nothing

# The halos of the prognostic velocities are filled with those of the other prognostic variables,
# at the start of `update_state!`. On a distributed grid that fill may not be complete yet.
function AtmosphereModels.compute_velocities!(model::MoistHydrostaticModel; fill_momentum = true)
    model.grid.architecture isa Distributed &&
        fill_horizontal_velocity_halos!(model.momentum, boundary_condition_args(model)...)
    return nothing
end

# The bounds-preserving limiter of the water is read by the tendencies alone, so it is computed
# only when they are. The time steps of adaptive implicit advection are refreshed either way.
function AtmosphereModels.update_advection_state!(model::MoistHydrostaticModel, compute_tendencies)
    if compute_tendencies
        @apply_regionally update_advection!(model.advection, model)
    else
        @apply_regionally update_adaptive_time_steps!(model.advection, model)
    end
    return nothing
end

function update_adaptive_time_steps!(advection, model)
    foreach(scheme -> update_adaptive_timestep!(scheme, model), values(advection))
    return nothing
end

# The diagnosis of moist air on a pressure-level grid is implicit: the moisture fractions that saturation
# adjustment starts from are those of the last diagnosis (`grid_moisture_fractions` reads the cloud
# condensate it left), and the density is diagnosed from θᵨ of that partition. One `update_state!`
# makes one pass, so a second pass on the same state would move the diagnostics by a rounding. The
# state is checked once, here, before anything is diagnosed (`check_diagnosed_state!`): the kernels
# that read the last diagnosis (the thermodynamic variables, then θᵨ and the density in
# `compute_auxiliary_dynamics_variables!`) leave the diagnostics of a state that did not change as they
# are, on the device; everything else is a function of the state and of these, and is computed as before.
function AtmosphereModels.compute_auxiliary_thermodynamic_variables!(model::MoistHydrostaticModel)
    grid = model.grid
    check_diagnosed_state!(grid, model, carried_microphysical_densities(model.microphysics, model.microphysical_fields))
    changed = diagnosis_flag(model.dynamics.density_stamp)
    generation = diagnostics_check(grid, model.dynamics.density_stamp)

    @apply_regionally launch!(grid.architecture, grid, :xyz, _compute_changed_thermodynamic_variables!,
                              changed, generation,
                              model.temperature,
                              AtmosphereModels.specific_prognostic_moisture(model),
                              model.formulation,
                              model.dynamics,
                              grid,
                              model.thermodynamic_constants,
                              model.microphysics,
                              model.microphysical_fields,
                              model.moisture_density)

    AtmosphereModels.fill_auxiliary_thermodynamic_halos!(model)
    return nothing
end

diagnosis_flag(::Nothing) = nothing
diagnosis_flag(stamp::DensityStamp) = stamp.changed

# The check of this `update_state!`, made by `compute_auxiliary_thermodynamic_variables!`
last_diagnosis_check(grid, stamp) = nothing
last_diagnosis_check(::PressureLevelGrid, stamp::DensityStamp) = stamp.generation[]

@kernel function _compute_changed_thermodynamic_variables!(changed, generation, temperature, specific_prognostic_moisture,
                                                            formulation, dynamics, grid, constants, microphysics,
                                                            microphysical_fields, moisture_density)
    i, j, k = @index(Global, NTuple)
    state_changed(changed, generation) &&
        AtmosphereModels.compute_cell_thermodynamic_variables!(i, j, k, grid, temperature, specific_prognostic_moisture,
                                                               formulation, dynamics, constants, microphysics,
                                                               microphysical_fields, moisture_density)
end

function AtmosphereModels.compute_auxiliary_dynamics_variables!(model::MoistHydrostaticModel)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    moisture = dynamics.moisture
    constants = model.thermodynamic_constants
    u, v, w = model.velocities
    θ = model.formulation.potential_temperature
    θᵨ = moisture.density_potential_temperature
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    generation = last_diagnosis_check(grid, dynamics.density_stamp)

    diagnose_moist_columns!(model.tendency_kernels, grid, model, water, generation)

    # The halos that the limiter and the tendencies read, filled together where the fields share a
    # location and boundary conditions: the potential temperatures, the geopotential and the mass
    # fractions that are transported, then the mass flux and the velocity through the coordinate
    # surfaces. The temperature, the phase partition and the fall speed of rain are read in their
    # own cells only, and their halos are not filled.
    fill_scalar_halos!(grid, (θ, θᵨ, dynamics.geopotential, water_mass_fractions(model)..., deferred_halo_fields(grid, model)...),
                       boundary_condition_args(model)...)
    fill_scalar_halos!(grid, (dynamics.vertical_mass_flux, w))

    compute_hydrostatic_heights!(dynamics.height_coordinate, grid, dynamics, θᵨ, constants)

    # The water that the tendencies transport: its halos across the seam of a Yin-Yang grid, from a
    # limited interpolation of the mixing ratio (`moist_seam_water_halos.jl`)
    fill_water_seam_halos!(model)

    return nothing
end

# The diagnosis that reads a column at a time, and the vertical mass flux of continuity, which reads the
# density across columns once its halos are filled: one kernel for each diagnostic
function diagnose_moist_columns!(kernels, grid, model, water, generation)
    arch = grid.architecture
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    u, v, w = model.velocities
    θ = model.formulation.potential_temperature
    θᵨ = dynamics.moisture.density_potential_temperature
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration

    @apply_regionally launch!(arch, grid, :xyz, _compute_density_potential_temperature!,
                              diagnosis_flag(dynamics.density_stamp), diagnostics_check(grid, dynamics.density_stamp),
                              θᵨ, grid, θ, dynamics.exner_function, water.qᵛ, water.qˡ, water.qⁱ, constants)
    diagnostics_done!(dynamics.density_stamp)

    # On a pressure-level grid the density is diagnosed with θᵨ, and θᵨ is computed again from the new state
    rediagnose_layer_density!(grid, model, θᵨ, carried_microphysical_densities(model.microphysics, model.microphysical_fields),
                              from_potential_temperature(θᵨ, θ, dynamics.exner_function, water.qᵛ, water.qˡ, water.qⁱ, constants);
                              generation)

    @apply_regionally launch!(arch, grid, :xy, _compute_geopotential!,
                              dynamics.geopotential, grid, dynamics.surface_geopotential,
                              θᵨ, dynamics.exner_function, dynamics.interface_exner_function, cᵖᵈ)
    compute_reference_geopotential!(dynamics.pressure_gradient_reference, grid, dynamics, cᵖᵈ)

    @apply_regionally launch!(arch, grid, :xy, _compute_vertical_mass_flux!,
                              dynamics.vertical_mass_flux, w, grid,
                              dynamics.surface_pressure_coefficient, dynamics.density, u, v)

    # A scheme without rain between time steps (instantaneous precipitation) has no fall speed
    isnothing(water.wʳ) ||
        @apply_regionally launch!(arch, grid, :xyz, _compute_rain_sedimentation_velocity!,
                                  water.wʳ, grid, model.microphysics, dynamics.density, water.ρqʳ,
                                  θᵨ, dynamics.interface_exner_function, dynamics.pressure, model.temperature,
                                  water.qᵛ, water.qˡ, water.qⁱ, constants, cᵖᵈ, g)

    return nothing
end

# On a pressure-level grid with fused kernels, one kernel for the diagnostics of a column
# (`_diagnose_moist_pressure_level_columns!`), with the checks, the stamp and the halos of the separate
# kernels (`rediagnose_layer_density!`), so that both give the same state. The reference geopotential reads
# the Exner functions alone.
function diagnose_moist_columns!(::FusedTracerKernels, grid::PressureLevelGrid, model, water, generation)
    arch = grid.architecture
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    u, v, w = model.velocities
    θ = model.formulation.potential_temperature
    Π = dynamics.exner_function
    θᵨ = dynamics.moisture.density_potential_temperature
    cᵖᵈ = constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    stamp = dynamics.density_stamp
    densities, stamped, Nk = stamped_state(model, carried_microphysical_densities(model.microphysics, model.microphysical_fields))
    θᵨ_cell = from_potential_temperature(θᵨ, θ, Π, water.qᵛ, water.qˡ, water.qⁱ, constants)

    # A scheme without a fall speed of rain gives the kernel no scheme to evaluate it with, as the separate kernels
    rain_microphysics = isnothing(water.wʳ) ? nothing : model.microphysics

    @apply_regionally launch!(arch, grid, :xy, _diagnose_moist_pressure_level_columns!,
                              θᵨ, dynamics.geopotential, dynamics.density, water.wʳ, grid, densities, θ,
                              Π, dynamics.interface_exner_function, dynamics.surface_geopotential,
                              water.qᵛ, water.qˡ, water.qⁱ, rain_microphysics, water.ρqʳ, dynamics.pressure,
                              model.temperature, constants, cᵖᵈ, g,
                              stamp.changed, diagnostics_check(grid, stamp), generation, stamp.cells, stamped, Nk,
                              Tuple(values(model.tracers)), CellThermodynamicsArguments(model), θᵨ_cell)
    diagnostics_done!(stamp)

    fill_rediagnosed_halos!(grid, model, densities)

    compute_reference_geopotential!(dynamics.pressure_gradient_reference, grid, dynamics, cᵖᵈ)

    @apply_regionally launch!(arch, grid, :xy, _compute_vertical_mass_flux!,
                              dynamics.vertical_mass_flux, w, grid,
                              dynamics.surface_pressure_coefficient, dynamics.density, u, v)

    return nothing
end

#####
##### Tendencies
#####

# The pressure-gradient force of moist air is that of dry air with the density potential
# temperature: the kernels are those of the dry model, given θᵨ.
function AtmosphereModels.compute_momentum_tendencies!(model::MoistHydrostaticModel, model_fields)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    reference = dynamics.pressure_gradient_reference
    Π = dynamics.exner_function

    velocity_args = (model.advection.momentum,
                     model.coriolis,
                     model.velocities,
                     dynamics.density,
                     dynamics.vertical_mass_flux,
                     pressure_gradient_potential_temperature(reference, dynamics.moisture.density_potential_temperature, Π),
                     Π,
                     pressure_gradient_geopotential(reference, dynamics.geopotential, Π),
                     model.thermodynamic_constants.dry_air.heat_capacity,
                     dynamics.hyperdiffusion)

    u_args = tuple(velocity_args..., model.forcing.u, model.clock, model_fields)
    v_args = tuple(velocity_args..., model.forcing.v, model.clock, model_fields)

    launch!(arch, grid, :xyz, _compute_x_velocity_tendency!, model.timestepper.Gⁿ.u, grid, u_args)
    launch!(arch, grid, :xyz, _compute_y_velocity_tendency!, model.timestepper.Gⁿ.v, grid, v_args)

    return nothing
end

# An energy source Q changes ρθ at Q / (ĉᵖ Π): the enthalpy of a layer is ρ ĉᵖ Π θ per unit of the
# coordinate, with ĉᵖ = qᵈ cᵖᵈ + qᵗ cᵖᵛ = cᵖᵈ + qᵗ (cᵖᵛ - cᵖᵈ) and qᵗ the mass fraction of all water.
# The radiative flux divergence of the model's radiation is one, as in dry air
# (`hydrostatic_potential_temperature_tendency`).
# The expansion work is added by `compute_dynamics_tendency!`, once the tendency of the surface
# pressure that it needs is known.
@inline function moist_hydrostatic_potential_temperature_tendency(i, j, k, grid, advection, ρ, velocities, ρw, θ, Π, Πᶠ,
                                                                  cᵖᵈ, cᵖᵛ, ρqˣ, hyperdiffusion, ρθ_forcing,
                                                                  ρE_forcing, radiation_flux_divergence_field,
                                                                  clock, model_fields)

    Q = ρE_forcing(i, j, k, grid, clock, model_fields) +
        radiation_flux_divergence(i, j, k, grid, radiation_flux_divergence_field)
    qᵗ = @inbounds sum_at(i, j, k, ρqˣ) / ρ[i, j, k]
    ĉᵖ = cᵖᵈ + qᵗ * (cᵖᵛ - cᵖᵈ)

    return ( potential_temperature_flux_convergence(i, j, k, grid, advection, ρ, velocities, ρw, θ, Π, Πᶠ)
             + potential_temperature_hyperdiffusion(i, j, k, grid, hyperdiffusion, ρ, θ)
             + ρθ_forcing(i, j, k, grid, clock, model_fields)
             + @inbounds Q / (ĉᵖ * Π[i, j, k]))
end

@kernel function _compute_moist_hydrostatic_potential_temperature_tendency!(Gρθ, grid, args)
    i, j, k = @index(Global, NTuple)
    @inbounds Gρθ[i, j, k] = moist_hydrostatic_potential_temperature_tendency(i, j, k, grid, args...)
end

function AtmosphereModels.compute_thermodynamic_tendency!(model::MoistHydrostaticPotentialTemperatureModel,
                                                          common_args, tracer_transport_velocity)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    constants = model.thermodynamic_constants

    ρθ_args = (model.advection.ρθ,
               dynamics.density,
               model.velocities,
               dynamics.vertical_mass_flux,
               model.formulation.potential_temperature,
               dynamics.exner_function,
               dynamics.interface_exner_function,
               constants.dry_air.heat_capacity,
               constants.vapor.heat_capacity,
               water_densities(model),
               dynamics.hyperdiffusion,
               model.forcing.ρθ,
               model.forcing.ρE,
               radiation_flux_divergence(model.radiation),
               model.clock,
               Oceananigans.fields(model))

    Gρθ = model.timestepper.Gⁿ.ρθ
    launch!(arch, grid, :xyz, _compute_moist_hydrostatic_potential_temperature_tendency!, Gρθ, grid, ρθ_args)

    return nothing
end

# The scalars of a moist model are specific to the total mass, c = ρc / ρ, and are transported by
# the total mass fluxes of continuity: the fluxes that carry θ. A uniform specific value then
# stays uniform, whatever the water does. `MixingRatio` is the specific value the transport
# reconstructs; it is named for the per-unit-mass quantity the dynamics carries.
struct MixingRatio{FT, C, D} <: AbstractArray{FT, 3}
    specific :: C  # c, per unit total mass
    density :: D   # ρ, the total layer mass of the coordinate

    MixingRatio(c::C, ρ::D) where {C, D} = new{eltype(ρ), C, D}(c, ρ)
end

Base.size(r::MixingRatio) = size(r.density)

# A cell without mass is a halo cell beyond a rigid wall (only the first halo cell of a no-flux
# boundary is filled). Its specific value only ever multiplies the zero mass flux through the wall,
# so it is zero rather than whatever the unfilled halo holds, which could make that flux not a number.
Base.@propagate_inbounds function Base.getindex(r::MixingRatio, i, j, k)
    ρ = r.density[i, j, k]
    return ifelse(ρ == 0, zero(ρ), r.specific[i, j, k])
end

# Transport and forcing only. The condensate of a scheme that runs through the generic interface
# falls in the stages too, with a flux of its own that `add_sedimentation_tendencies!` adds
# afterwards (not with the transport velocity: the transport carries a mixing ratio with the mass
# flux of continuity). The rain of the other schemes falls in their column physics, once per time step.
@inline function AtmosphereModels.scalar_tendency(i, j, k, grid,
                                                  c,
                                                  id,
                                                  name,
                                                  c_forcing,
                                                  advection,
                                                  dynamics::MoistHydrostaticDynamics,
                                                  formulation,
                                                  constants,
                                                  specific_prognostic_moisture,
                                                  velocities,
                                                  microphysics,
                                                  microphysical_fields,
                                                  closure,
                                                  closure_fields,
                                                  clock,
                                                  model_fields)

    ρ = dynamics.density
    r = MixingRatio(c, ρ)

    return ( - div_ρUc(i, j, k, grid, advection, ρ, velocities, r)
             + c_forcing(i, j, k, grid, clock, model_fields))
end

# The microphysical tendencies are not added where every `AtmosphereModel` adds them, after the
# scalar tendencies: a time stepper that transports the scalars in its stages rebuilds those
# tendencies afterwards (`leave_scalar_transport_to_stages!`). `compute_dynamics_tendency!` adds
# them once that is done (`add_stage_microphysical_tendencies!`).
AtmosphereModels.compute_microphysical_tendencies!(::MoistHydrostaticModel) = nothing

#####
##### Expansion work
#####

# Mass flux through an x- or y-face times the difference of the Exner function across it
@inline mass_flux_δxΠ(i, j, k, grid, ρ, u, Π) = mass_flux_x(i, j, k, grid, ρ, u) * δxᶠᵃᵃ(i, j, k, grid, Π)
@inline mass_flux_δyΠ(i, j, k, grid, ρ, v, Π) = mass_flux_y(i, j, k, grid, ρ, v) * δyᵃᶠᵃ(i, j, k, grid, Π)

# 𝒲 = (θ / H) (Rᵐ T - κ H) with H = cᵖᵐ T - ℒˡ₀ qˡ - ℒⁱ₀ qⁱ, written with Rᵈ = κ cᵖᵈ taken out so
# that it vanishes exactly without water:
#   Rᵐ T - κ H = T [qᵛ (Rᵛ - κ cᵖᵛ) - κ (qˡ cˡ + qⁱ cⁱ)] + κ (ℒˡ₀ qˡ + ℒⁱ₀ qⁱ).
@inline function expansion_work_coefficient(θ, T, q, κ, constants)
    Rᵛ = vapor_gas_constant(constants)
    cᵖᵛ = constants.vapor.heat_capacity
    cˡ = constants.liquid.heat_capacity
    cⁱ = constants.ice.heat_capacity
    ℒq = condensate_latent_energy(q, constants)
    H = mixture_heat_capacity(q, constants) * T - ℒq
    safe_H = ifelse(H == 0, one(H), H)
    return θ / safe_H * (T * (q.vapor * (Rᵛ - κ * cᵖᵛ) - κ * (q.liquid * cˡ + q.ice * cⁱ)) + κ * ℒq)
end

# The first law, DH/Dt = α Dp/Dt, gives Dθ/Dt = 𝒲 D(ln p)/Dt for the potential temperature with
# the dry Exner exponent. The rate is that of the layer Exner function following the air,
#
#   ρ Δz DΠ/Dt = ρ Δz ∂ₜΠ + [mass fluxes × δΠ, averaged to the cell] / Az
#                + ρw⁺ (Πᶠ⁺ - Π) + ρw⁻ (Π - Πᶠ⁻) ,        D(ln p)/Dt = (DΠ/Dt) / (κ Π) ,
#
# with ∂ₜΠ = [(Πᶠ⁻ - Π) ∂ₜp⁻ + (Π - Πᶠ⁺) ∂ₜp⁺] / Δp from the tendencies of the total pressures
# of the two faces, ∂ₜpᶠ = B ∂ₜpˢ. The pressure change by water through the ground is accounted
# for by the column physics, in the enthalpy it leaves in each layer.
@kernel function _add_expansion_work!(Gρθ, grid, ρ, u, v, ρw, Π, Πᶠ, pᶠ, B, Gpˢ, θ, T, qᵛ, qˡ, qⁱ, constants, κ)
    i, j, k = @index(Global, NTuple)

    @inbounds begin
        Δz = Δzᶜᶜᶜ(i, j, k, grid)
        ∂ₜp⁻ = B[i, j, k] * Gpˢ[i, j, 1]
        ∂ₜp⁺ = B[i, j, k+1] * Gpˢ[i, j, 1]

        Πᵏ = Π[i, j, k]
        Δp = pᶠ[i, j, k] - pᶠ[i, j, k+1]
        ∂ₜΠ = ((Πᶠ[i, j, k] - Πᵏ) * ∂ₜp⁻ + (Πᵏ - Πᶠ[i, j, k+1]) * ∂ₜp⁺) / Δp

        horizontal = Az⁻¹ᶜᶜᶜ(i, j, k, grid) * (ℑxᶜᵃᵃ(i, j, k, grid, mass_flux_δxΠ, ρ, u, Π) +
                                                ℑyᵃᶜᵃ(i, j, k, grid, mass_flux_δyΠ, ρ, v, Π))
        vertical = ρw[i, j, k+1] * (Πᶠ[i, j, k+1] - Πᵏ) + ρw[i, j, k] * (Πᵏ - Πᶠ[i, j, k])
        ρ_DΠDt = ρ[i, j, k] * ∂ₜΠ + (horizontal + vertical) / Δz

        q = MoistureMassFractions(qᵛ[i, j, k], qˡ[i, j, k], qⁱ[i, j, k])
        𝒲 = expansion_work_coefficient(θ[i, j, k], T[i, j, k], q, κ, constants)
        Gρθ[i, j, k] += 𝒲 * ρ_DΠDt / (κ * Πᵏ)
    end
end

function AtmosphereModels.compute_dynamics_tendency!(model::MoistHydrostaticModel)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    Gpˢ = model.timestepper.Gⁿ.pˢ
    ρ = dynamics.density
    u, v, _ = model.velocities
    g = constants.gravitational_acceleration
    κ = dry_air_gas_constant(constants) / constants.dry_air.heat_capacity
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)

    launch!(arch, grid, :xy, _compute_surface_pressure_tendency!, Gpˢ, grid, ρ, u, v, g)

    launch!(arch, grid, :xyz, _add_expansion_work!,
            model.timestepper.Gⁿ.ρθ, grid, ρ, u, v, dynamics.vertical_mass_flux,
            dynamics.exner_function, dynamics.interface_exner_function, dynamics.moisture.interface_pressure,
            dynamics.surface_pressure_coefficient, Gpˢ,
            model.formulation.potential_temperature, model.temperature, water.qᵛ, water.qˡ, water.qⁱ, constants, κ)

    # The expansion work has read the transport of the water. A time stepper that transports the
    # scalars with the mass flux of its stages now takes it out of their tendencies.
    leave_scalar_transport_to_stages!(model.timestepper, model)

    # The microphysics of the stages, on tendencies that now hold everything else
    add_stage_microphysical_tendencies!(model.microphysics, model)

    return nothing
end

#####
##### Microphysics in the stages: sedimentation and the generic sources
#####
#
# A scheme that runs through the generic microphysics interface (`requires_pressure_level_grid`)
# acts in the stages, as on any dynamics: its sources are those of `compute_microphysical_tendencies!`,
# per unit volume, which the stages of a pressure-level grid take as masses per unit area. The
# sources move water between the prognostic densities of one cell and need no tendency of θ: the
# enthalpy of a layer, ρ ĉᵖ Π θ, depends on its total water alone, whatever its phases.
#
# Sedimentation is built here from what the scheme declares (`model.sedimentation`: the fall
# velocity at the lower face of its donor cell, the density that falls and its liquid fraction),
# with fluxes that are implicit over the stage (`sediment_cell!`).
# The coordinate mass of a layer is fixed through the stages, so the water F that crosses a face
# changes the water of the two layers and nothing else; it carries the enthalpy of its phase at
# the temperature of the layer it leaves, hˡ = cˡ T - ℒˡ₀ or hⁱ = cⁱ T - ℒⁱ₀. With ℋ = Π (ĉᵖ ρθ) and
# ĉᵖ ρ = cᵖᵈ ρ + (cᵖᵛ - cᵖᵈ) ρqᵗ, the tendency of ρθ that changes the enthalpy of a layer by what the
# water carries in and out of it, 𝒬⁺ - 𝒬⁻, is
#
#   Δz ∂ₜ(ρθ) = [𝒬⁺ - 𝒬⁻ - (cᵖᵛ - cᵖᵈ) Π θ (F⁺ - F⁻)] / (ĉᵖ Π) .

# The enthalpy per unit mass of condensate with the liquid fraction `f` at the temperature `T`
@inline function condensate_enthalpy(f, T, constants)
    cˡ = constants.liquid.heat_capacity
    cⁱ = constants.ice.heat_capacity
    ℒˡ₀ = absolute_zero_latent_heat(constants, constants.liquid)
    ℒⁱ₀ = absolute_zero_latent_heat(constants, constants.ice)
    return f * (cˡ * T - ℒˡ₀) + (1 - f) * (cⁱ * T - ℒⁱ₀)
end

# The fall of every condensate through cell `k`, implicit over the forward Euler step `Δtᵉ` of the
# coming stage (backward Euler with the donor-cell flux, `AtmosphereModels.implicit_upwind_fall`,
# swept from the model top down): with W = ρq Δz the mass of a condensate in the cell, r = V / Δz its
# fall rate and F⁺ its flux through the upper face (`inflows`, from the cell above),
#
#   W⁺ = (W + Δtᵉ F⁺) / (1 + r Δtᵉ) ,   F⁻ = r W⁺ ,
#
# and the tendency of its density is (F⁺ - F⁻) / Δz. A forward Euler step of length Δtᵉ with that
# tendency leaves W⁺, and a shorter one a mean of W and W⁺, so the stages keep the condensate
# non-negative at any Courant number, and it falls through as many layers in a step as its speed
# takes it. What is negative does not fall. Before the first time step Δtᵉ is not known and is
# zero, which makes the flux the explicit one, r W.
#
# With `inflow_fall_speed` the cell falls at the mean of its own speed and of the speed of what enters
# it in this sweep (`speeds`, from the cell above), weighted by their masses (`mixed_fall_speed`):
# otherwise at its own speed, which is zero in a cell that holds nothing, where everything that
# enters then stops.
@inline no_inflows(grid, ::Tuple{}) = ()
@inline no_inflows(grid, condensates::Tuple) = (zero(grid), no_inflows(grid, Base.tail(condensates))...)

# The fall speed of a cell that holds the mass `W`, which falls at `V`, and takes in the mass `M⁺`,
# which fell at `V⁺` through the cell above: a mean, so that it is a continuous function of the state
# where the cell holds nothing (its limit is `V⁺`), and mass at the level of rounding decides nothing
@inline function mixed_fall_speed(W, V, M⁺, V⁺)
    M = W + M⁺
    return ifelse(M > 0, (W * V + M⁺ * V⁺) / ifelse(M > 0, M, one(M)), V)
end

# The sweep is split in two kernels. The fall of each condensate couples the layers of a column through the
# flux alone, F⁻ = r (W + Δtᵉ F⁺) / (1 + r Δtᵉ): `_sediment_columns!` sweeps it down the column with nothing else in the
# loop (the fluxes go to `fallout.condensate_fluxes`, with the largest Courant number and the ice that reaches the
# ground), and `_add_sedimentation_tendencies!` does the rest in every cell at once, with the flux through the upper
# face that of the cell above. Both are `@inline` recursions over the condensates, whose number is in the type.

# The flux of every condensate through the lower face of cell `k`, from the `inflows` through its upper face, which
# fell at `speeds`. Writes it to `fluxes`, and returns the outflows (the inflows of the cell below), the speeds they
# fell at, the largest Courant number and the ice flux. `Δz` is the depth of the cell in the grid's coordinate, which
# W is per unit of, and `Δzᵐ` its physical depth, through which the condensate falls (`sedimentation_layer_depth`).
@inline sediment_cell!(i, j, k, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, Δz, Δzᵐ, Δtᵉ, inflow_fall_speed) =
    ((), (), zero(Δz), zero(Δz))

@inline function sediment_cell!(i, j, k, fluxes::Tuple, condensates::Tuple, inflows::Tuple, speeds::Tuple, Δz, Δzᵐ, Δtᵉ,
                                inflow_fall_speed)
    condensate = first(condensates)
    F⁺ = first(inflows)

    @inbounds begin
        V = max(0, - condensate.velocity[i, j, k])
        W = max(0, condensate.density[i, j, k]) * Δz
    end

    V = ifelse(inflow_fall_speed, mixed_fall_speed(W, V, Δtᵉ * F⁺, first(speeds)), V)
    rate = V / Δzᵐ
    courant = rate * Δtᵉ
    W⁺, _ = AtmosphereModels.implicit_upwind_fall(W, Δtᵉ * F⁺, courant)
    F⁻ = rate * W⁺
    @inbounds first(fluxes)[i, j, k] = F⁻

    outflows, fallen, largest, ice = sediment_cell!(i, j, k, Base.tail(fluxes), Base.tail(condensates), Base.tail(inflows),
                                                    Base.tail(speeds), Δz, Δzᵐ, Δtᵉ, inflow_fall_speed)
    return ((F⁻, outflows...), (V, fallen...), max(largest, courant), ice + (1 - condensate.liquid_fraction) * F⁻)
end

@kernel function _sediment_columns!(fluxes, fallout, ledger, grid, condensates, ρ, Δtᵉ, weight, stage, inflow_fall_speed, air)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        largest = zero(grid)
        inflows = no_inflows(grid, condensates)  # nothing falls through the model top
        speeds = no_inflows(grid, condensates)
        frozen⁻ = zero(grid)                     # the ice through the lower face, at the end of the ground

        for k in Nz:-1:1
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            Δzᵐ = sedimentation_layer_depth(i, j, k, grid, ρ, air)
            inflows, speeds, courant, frozen⁻ = sediment_cell!(i, j, k, fluxes, condensates, inflows, speeds, Δz, Δzᵐ, Δtᵉ,
                                                               inflow_fall_speed)
            largest = max(largest, courant)
        end

        accumulate_stage!(fallout.frozen_surface_water_flux, fallout.first_stage_frozen_surface_water_flux,
                          i, j, 1, weight * frozen⁻, stage, one(frozen⁻))

        ledger.maximum_sedimentation_courant[i, j, 1] = max(ledger.maximum_sedimentation_courant[i, j, 1], largest)
    end
end

# What the fall of every condensate does in cell `k`, given its fluxes through the lower face (`fluxes`) and
# through the upper face (those of cell `k + 1`; none through the model top): adds the tendency of its density to `G`
# and returns the sums over the condensates of the fluxes through the lower and upper faces, (ΣF⁻, ΣF⁺), and of the
# enthalpy that those carry at the temperature of the cell they leave, (Σ𝒬⁻, Σ𝒬⁺).
@inline sediment_tendencies!(i, j, k, Nz, ::Tuple{}, ::Tuple{}, ::Tuple{}, Δz, T, T⁺, constants) =
    (zero(Δz), zero(Δz), zero(Δz), zero(Δz))

@inline function sediment_tendencies!(i, j, k, Nz, G::Tuple, condensates::Tuple, fluxes::Tuple, Δz, T, T⁺, constants)
    condensate = first(condensates)
    flux = first(fluxes)

    @inbounds begin
        F⁻ = flux[i, j, k]
        F⁺ = ifelse(k == Nz, zero(F⁻), flux[i, j, min(k + 1, Nz)])
        first(G)[i, j, k] += (F⁺ - F⁻) / Δz
    end

    h⁻ = condensate_enthalpy(condensate.liquid_fraction, T, constants)
    h⁺ = condensate_enthalpy(condensate.liquid_fraction, T⁺, constants)

    ΣF⁻, ΣF⁺, Σ𝒬⁻, Σ𝒬⁺ = sediment_tendencies!(i, j, k, Nz, Base.tail(G), Base.tail(condensates), Base.tail(fluxes), Δz, T, T⁺, constants)
    return ΣF⁻ + F⁻, ΣF⁺ + F⁺, Σ𝒬⁻ + F⁻ * h⁻, Σ𝒬⁺ + F⁺ * h⁺
end

# One term of a sum over the stages of a time step, in its two registers. The first stage sets
# `first_stage`; the second starts `total` from it; the later ones add to `total`. `scale` multiplies
# the sum once the last term is in (one otherwise).
@inline function accumulate_stage!(total, first_stage, i, j, k, term, stage, scale)
    @inbounds begin
        before = ifelse(stage == 1, zero(term), ifelse(stage == 2, first_stage[i, j, k], total[i, j, k]))
        value = (before + term) * scale
        first_stage[i, j, k] = ifelse(stage == 1, value, first_stage[i, j, k])
        total[i, j, k] = ifelse(stage == 1, total[i, j, k], value)
    end
    return nothing
end

# `weight` is that of the stage being built in the state at the end of the step, `stage` its number.
# With `per_volume` the increment of the potential temperature is summed per unit volume, and with
# `to_layer_mass` (the last stage) the sum is multiplied by the depth of the layer (see
# `substepped_potential_temperature`).
@kernel function _add_sedimentation_tendencies!(Gρθ, G, fluxes, fallout, grid, condensates, ρ, ρqˣ, θ, Π, T, constants,
                                                weight, stage, per_volume, to_layer_mass)
    i, j, k = @index(Global, NTuple)
    Nz = size(grid, 3)
    cᵖᵈ = constants.dry_air.heat_capacity
    Δcᵖ = constants.vapor.heat_capacity - cᵖᵈ

    @inbounds begin
        Δz = Δzᶜᶜᶜ(i, j, k, grid)
        F⁻, F⁺, 𝒬⁻, 𝒬⁺ = sediment_tendencies!(i, j, k, Nz, G, condensates, fluxes, Δz, T[i, j, k], T[i, j, min(k + 1, Nz)], constants)

        Πᵏ = Π[i, j, k]
        ĉᵖ = cᵖᵈ + Δcᵖ * sum_at(i, j, k, ρqˣ) / ρ[i, j, k]
        R = (𝒬⁺ - 𝒬⁻ - Δcᵖ * Πᵏ * θ[i, j, k] * (F⁺ - F⁻)) / (ĉᵖ * Πᵏ)
        Gρθ[i, j, k] += R / Δz

        # What the stage moves through the lower face of the cell, and adds to its potential temperature
        accumulate_stage!(fallout.water_flux, fallout.first_stage_water_flux, i, j, k, weight * F⁻, stage, one(Δz))
        accumulate_stage!(fallout.enthalpy_flux, fallout.first_stage_enthalpy_flux, i, j, k, weight * 𝒬⁻, stage, one(Δz))
        accumulate_stage!(fallout.potential_temperature_increment, fallout.first_stage_potential_temperature_increment,
                          i, j, k, weight * ifelse(per_volume, R / Δz, R), stage, ifelse(to_layer_mass, Δz, one(Δz)))
    end
end

# The forward Euler step of the coming stage, over which the fall is implicit: zero while it is not
# known (before the first time step), which makes the flux the explicit one
function sedimentation_euler_step(model)
    Δtᵉ = AtmosphereModels.stage_time_step(model.timestepper, model.clock)
    known = isfinite(Δtᵉ) && Δtᵉ > 0
    return convert(eltype(model.grid), known ? Δtᵉ : zero(Δtᵉ))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Add the sedimentation of the condensate of `model`, an `AtmosphereModel` with moist
`HydrostaticDynamics` on a pressure-level grid, to the tendencies of the densities that fall and of
the potential temperature density. Nothing when nothing sediments.
"""
function add_sedimentation_tendencies!(model)
    isempty(model.sedimentation) && return nothing

    # The stage whose tendencies these are, and its weight in the state at the end of the step
    timestepper = model.timestepper
    weights = stage_tendency_weights(timestepper)
    stage = model.clock.stage
    weight = convert(eltype(model.grid), weights[stage])
    per_volume = substepped_potential_temperature(timestepper)
    to_layer_mass = per_volume && stage == length(weights)

    launch_sedimentation!(model, sedimentation_euler_step(model), weight, stage, per_volume, to_layer_mass, false)

    return nothing
end

function launch_sedimentation!(model, Δtᵉ, weight, stage, per_volume, to_layer_mass, inflow_fall_speed)
    grid = model.grid
    dynamics = model.dynamics
    sedimentation = model.sedimentation
    Gⁿ = model.timestepper.Gⁿ
    G = map(name -> Gⁿ[name], keys(sedimentation))
    fallout = dynamics.moisture.fallout
    condensates = values(sedimentation)
    fluxes = ntuple(n -> fallout.condensate_fluxes[n], length(condensates))

    launch!(grid.architecture, grid, :xy, _sediment_columns!,
            fluxes, fallout, dynamics.moisture.ledger, grid, condensates, dynamics.density, Δtᵉ, weight, stage,
            inflow_fall_speed, sedimentation_air_state(model))

    launch!(grid.architecture, grid, :xyz, _add_sedimentation_tendencies!,
            Gⁿ.ρθ, G, fluxes, fallout, grid, condensates, dynamics.density,
            water_densities(model), model.formulation.potential_temperature, dynamics.exner_function, model.temperature,
            model.thermodynamic_constants, weight, stage, per_volume, to_layer_mass)

    return nothing
end

# The fall of a prognostic density of the scheme that is not a mass of water (a number, rime or volume
# moment), with the velocity that the scheme declares for it: the implicit donor-cell fall of
# `sediment_cell!`. It moves no mass of the coordinate and no enthalpy.
@kernel function _add_passive_sedimentation_tendency!(G, grid, ρc, w, Δtᵉ, inflow_fall_speed, ρ, air)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    @inbounds begin
        F⁺ = zero(grid)  # nothing falls through the model top
        V⁺ = zero(grid)
        for k in Nz:-1:1
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            V = max(0, - w[i, j, k])
            W = max(0, ρc[i, j, k]) * Δz
            V = ifelse(inflow_fall_speed, mixed_fall_speed(W, V, Δtᵉ * F⁺, V⁺), V)
            rate = V / sedimentation_layer_depth(i, j, k, grid, ρ, air)
            W⁺, _ = AtmosphereModels.implicit_upwind_fall(W, Δtᵉ * F⁺, rate * Δtᵉ)
            F⁻ = rate * W⁺
            G[i, j, k] += (F⁺ - F⁻) / Δz
            F⁺ = F⁻
            V⁺ = V
        end
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Add the sedimentation of the prognostic densities of the microphysics of `model` that are not masses
of water (number, rime and volume moments) to their tendencies, each with the velocity that the scheme
declares for it (`AtmosphereModels.sedimentation_velocity`). One density at a time: the kernel takes
one field whatever the number of moments. Nothing for a scheme without such moments.
"""
function add_passive_sedimentation_tendencies!(model, Δtᵉ = sedimentation_euler_step(model), inflow_fall_speed = false)
    grid = model.grid
    μ = model.microphysical_fields
    Gⁿ = model.timestepper.Gⁿ

    for name in passive_sedimentation_names(model)
        w = AtmosphereModels.sedimentation_velocity(model.microphysics, μ, Val(name))
        launch!(grid.architecture, grid, :xy, _add_passive_sedimentation_tendency!, Gⁿ[name], grid, μ[name], w, Δtᵉ,
                inflow_fall_speed, model.dynamics.density, sedimentation_air_state(model))
    end

    return nothing
end

# The prognostic densities of the microphysics that fall and are not masses of water
function passive_sedimentation_names(model)
    microphysics = model.microphysics
    μ = model.microphysical_fields
    masses = AtmosphereModels.condensate_field_names(microphysics)
    return filter(AtmosphereModels.prognostic_field_names(microphysics)) do name
        name ∉ masses && !isnothing(AtmosphereModels.sedimentation_velocity(microphysics, μ, Val(name)))
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Let the condensate of `model` (and the other moments of its microphysics that fall) fall over the
time step `Δt` in one implicit sweep from the state of the model, which must have been diagnosed, and
book what fell as the fallout of the time step: `remove_stage_fallout!` then takes its mass out of the
column and makes the enthalpy of every layer exact. For a time stepper whose stages do not hold
the fall. Each layer falls at the speed of what it holds and of what enters it
(`mixed_fall_speed`), so the condensate crosses the layers that hold none. The tendencies of the model
are used as work space: they must be built again before a stage reads them, which the `update_state!`
that ends `remove_stage_fallout!` does. Nothing when nothing sediments.
"""
function sediment_over_time_step!(model, Δt)
    isempty(model.sedimentation) && return nothing
    (isfinite(Δt) && Δt > 0) || return nothing

    FT = eltype(model.grid)
    Δt = convert(FT, Δt)
    fallout = model.dynamics.moisture.fallout
    Gⁿ = model.timestepper.Gⁿ
    prognostic = prognostic_fields(model)
    names = (:ρθ, keys(model.sedimentation)..., passive_sedimentation_names(model)...)

    for name in names
        fill!(parent(Gⁿ[name]), 0)
    end

    for register in (fallout.water_flux, fallout.enthalpy_flux, fallout.potential_temperature_increment,
                     fallout.frozen_surface_water_flux)
        fill!(parent(register), 0)
    end

    # The whole step is one stage, which adds to the registers of the step with the weight one
    launch_sedimentation!(model, Δt, one(FT), 3, false, false, true)
    add_passive_sedimentation_tendencies!(model, Δt, true)

    for name in names
        parent(prognostic[name]) .+= Δt .* parent(Gⁿ[name])
    end

    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Add the tendencies of `microphysics` to those of the stage of `model` that is being built: the
sedimentation of its condensate and of its other moments, then its sources (`compute_microphysical_tendencies!`), whose
sink budgets read every other tendency of the stage, the sedimentation included. Nothing for a
scheme that does not run through the generic interface (see `requires_pressure_level_grid`),
which acts in its own column physics once per time step.
"""
function add_stage_microphysical_tendencies!(microphysics, model)
    requires_pressure_level_grid(microphysics) || return nothing
    add_sedimentation_tendencies!(model)
    add_passive_sedimentation_tendencies!(model)
    AtmosphereModels.compute_microphysical_tendencies!(microphysics, model)
    return nothing
end

#####
##### The gravity-wave operator of the substeps with water (`gravity_wave_substepping.jl`)
#####
#
# The fast system keeps the structure of the dry one, with the coefficients of moist air frozen
# at the start of the step. Writing pˢ′ for the perturbation of the total surface pressure:
#
#   - continuity and the flux of θᴸ by the perturbation mass flux are those of dry air, because
#     the coordinate and every prognostic weight are those of the total mass;
#   - the pressures of the z-faces are A + B pˢ, so the Exner functions respond to pˢ′ as those
#     of dry air do: the derivatives ∂Π/∂pˢ and ∂Πᶠ/∂pˢ are those of the dry operator;
#   - the pressure-gradient force and the hydrostatic integral read the density potential
#     temperature with its factor frozen, θᵨ′ = ϑᴸ θ′:
#
#       ∂τ 𝐮′ = - cᵖᵈ ϑᴸ θ′ ∇Πᴸ - cᵖᵈ θᵨᴸ ∇Π′ - ∇Φ′ ,   Φ′ = Φ[ϑᴸ θ′; Πᴸ] + Φ[θᵨᴸ; ∂Π/∂pˢ] pˢ′ .
#
# What the frozen coefficients leave out (the dependence of ϑ on the water and on the phase
# partition, the latent heating of condensation in the waves, the expansion work) is in the slow
# tendency, which is the full tendency less this operator applied to the perturbation: the split
# scheme integrates the equations of the unsplit one. Without water every coefficient is that of
# the dry operator.

@kernel function _compute_density_factor!(ϑ, θᵨ, θ)
    i, j, k = @index(Global, NTuple)
    @inbounds ϑ[i, j, k] = θᵨ[i, j, k] / θ[i, j, k]
end

function freeze_moist_linearization!(substepper, model::MoistHydrostaticModel)
    grid = model.grid
    linearization = substepper.linearization
    hasproperty(linearization, :θᵨ) ||
        throw(ArgumentError("The gravity-wave substepper of this moist model was built without the moist " *
                            "linearization: build GravityWaveSubstepper with moist = true."))

    copy_parent!(linearization.θᵨ, model.dynamics.moisture.density_potential_temperature)

    @apply_regionally launch!(grid.architecture, grid, :xyz, _compute_density_factor!,
                              linearization.ϑ, linearization.θᵨ, linearization.θ)

    return nothing
end

# The Lamb speed of moist air, √(γᵐ Rᵐ T), is bounded by that of dry air at the density
# temperature, because γᵐ < γᵈ; and Rᵐ / Rᵈ ≤ 1 + (Rᵛ / Rᵈ - 1) qᵛ.
function maximum_gravity_wave_speed(model::MoistHydrostaticModel)
    constants = model.thermodynamic_constants
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    γ = cᵖᵈ / (cᵖᵈ - Rᵈ)
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    T, qᵛ = maxima(model.temperature, water.qᵛ)
    return sqrt(γ * Rᵈ * T * (1 + (Rᵛ / Rᵈ - 1) * max(0, qᵛ)))
end

#####
##### Column physics of warm rain, once per time step
#####

# Conversion of cloud liquid to rain and evaporation of rain, over Δt. Each sink is limited to
# what its donor holds, which is a limit on a rate between two reservoirs and not a clipping:
# nothing is made negative, and what leaves one density enters the other. The total water and
# the pressure of the layer do not change, and θ is invariant under a phase change at fixed
# pressure and total water, so the latent heat is in the temperature of the next diagnosis.
"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

What the column physics does over `Δt` at the cell `(i, j, k)`, with density `ρ` (of the grid),
cloud liquid `qᶜˡ` and rain density `ρqʳ`, given the specific rates `conversion ≥ 0` (cloud liquid
to rain) and `evaporation ≤ 0` (rain to vapor): the density `to_rain` converted from cloud liquid,
and the rain density `rain_kept` that evaporation leaves of `ρqʳ`. The rain afterwards is
`rain_kept + to_rain`, a sum of non-negative numbers wherever `ρqʳ ≥ 0`. The default limits each
sink to what its donor holds; a microphysics scheme with stage-aware sink budgets replaces this
with them.
"""
@inline function rain_source_transfers(microphysics, i, j, k, ρqʳ, ρ, qᶜˡ, conversion, evaporation, Δt)
    ρqʳᵏ = @inbounds ρqʳ[i, j, k]
    to_rain = min(ρ * Δt * conversion, ρ * max(0, qᶜˡ))
    rain_kept = ρqʳᵏ + max(ρ * Δt * evaporation, - max(0, ρqʳᵏ))
    return to_rain, rain_kept
end

@inline function apply_cell_rain_sources!(i, j, k, ρqᵉ, ρqʳ, microphysics, ρ, p, T, qᵛ, qˡ, qⁱ, qᶜˡ, constants, Δt)
    @inbounds begin
        ρᵏ = ρ[i, j, k]
        ρqʳᵏ = ρqʳ[i, j, k]
        qʳ = ρqʳᵏ / ρᵏ
        qᶜˡᵏ = qᶜˡ[i, j, k]
        Tᵏ = T[i, j, k]
        q = MoistureMassFractions(qᵛ[i, j, k], qˡ[i, j, k], qⁱ[i, j, k])
        ρᵖʰ = Thermodynamics.density(Tᵏ, p[i, j, k], q, constants)

        conversion, evaporation = rain_source_rates(microphysics, ρᵖʰ, qᶜˡᵏ, qʳ, q, Tᵏ, constants)
        conversion = ifelse(qᶜˡᵏ > 0, conversion, zero(conversion))
        evaporation = ifelse(qʳ > 0, evaporation, zero(evaporation))

        to_rain, rain_kept = rain_source_transfers(microphysics, i, j, k, ρqʳ, ρᵏ, qᶜˡᵏ, conversion, evaporation, Δt)
        ρqʳ⁺ = rain_kept + to_rain
        δρqʳ = ρqʳ⁺ - ρqʳᵏ

        ρqʳ[i, j, k] = ρqʳ⁺
        ρqᵉ[i, j, k] -= δρqʳ
    end

    return nothing
end

#####
##### A change of the mass of a column
#####

# The factor that keeps the mass per unit area of a layer, ρc Δz, when its pressure thickness
# changes from Δp to Δp⁺ at fixed coordinate density: one on a label grid, whose Δz is fixed and
# whose ρ follows Δp; Δp / Δp⁺ on a pressure-level grid, whose ρ is kept and whose Δz follows Δp.
@inline mass_conserving_factor(grid, Δp, Δp⁺) = one(Δp)
@inline mass_conserving_factor(::PressureLevelGrid, Δp, Δp⁺) = Δp / Δp⁺

# The energy of a horizontal area: a quantity per unit area at x-faces (y-faces) is brought to
# cell centers with the areas of the faces for weights, so that the sum over the cells of Az
# times the result is the sum over the faces of Az times the quantity. `f` is a kernel function.
@inline x_face_energy(i, j, k, grid, f, args...) = Azᶠᶜᶜ(i, j, k, grid) * f(i, j, k, grid, args...)
@inline y_face_energy(i, j, k, grid, f, args...) = Azᶜᶠᶜ(i, j, k, grid) * f(i, j, k, grid, args...)

@inline from_x_faces(i, j, k, grid, f, args...) = ℑxᶜᵃᵃ(i, j, k, grid, x_face_energy, f, args...) / Azᶜᶜᶜ(i, j, k, grid)
@inline from_y_faces(i, j, k, grid, f, args...) = ℑyᵃᶜᵃ(i, j, k, grid, y_face_energy, f, args...) / Azᶜᶜᶜ(i, j, k, grid)

@inline squared(i, j, k, grid, ϕ) = @inbounds ϕ[i, j, k]^2

# Kinetic energy per unit mass of layer `k`, ½ |u|², from the velocity points with their areas
@inline specific_kinetic_energy(i, j, k, grid, u, v) =
    (from_x_faces(i, j, k, grid, squared, u) + from_y_faces(i, j, k, grid, squared, v)) / 2

# The kinetic energy per unit area that a change δpˢ of the surface pressure gives column (i, j)
# at fixed velocity. Layer `k` gains the mass ΔB δpˢ / g (`change_column_surface_pressure!`), at
# the kinetic energy per unit mass of the layer, so the column gains Σ ΔB 𝒦 δpˢ / g. This is the
# kinetic energy that the water entering (δpˢ > 0) or leaving (δpˢ < 0) through the ground
# carries across it, and it belongs in the ledger of that flux beside its enthalpy and its
# geopotential. Summed with the areas of the cells, it is the change of the kinetic energy of the
# velocity points with the masses ℑ(Δp / g) of their two cells.
@inline function surface_pressure_kinetic_energy(i, j, grid, δpˢ, B, u, v, g)
    Nz = size(grid, 3)
    𝒦 = zero(grid)
    @inbounds for k in 1:Nz
        𝒦 += (B[i, j, k] - B[i, j, k+1]) * specific_kinetic_energy(i, j, k, grid, u, v)
    end
    return 𝒦 * δpˢ / g
end

# The enthalpy of a layer per unit of the coordinate, ĉᵖ Π ρθ with ĉᵖ ρ = cᵖᵈ (ρ - ρqᵗ) + cᵖᵛ ρqᵗ.
# With the liquid-ice potential temperature, ĉᵖ Π θˡⁱ = cᵖᵐ T - ℒˡ₀ qˡ - ℒⁱ₀ qⁱ for any partition
# of the water among its phases, so this holds with ice and needs only the total water.
@inline layer_enthalpy_density(ρ, ρqᵗ, Π, θ, cᵖᵈ, cᵖᵛ) = (cᵖᵈ * (ρ - ρqᵗ) + cᵖᵛ * ρqᵗ) * Π * θ

# The dry air that crosses the lower face of layer `k`, upward, as a weight per unit area, when
# water of weight `R` falls through that face and water of weight `P` through the ground. The
# layers above the face lose the water R, while the pressure thickness of each of them changes by
# - ΔB P only: what the coordinate does not take from them comes back as dry air through the
# face, R - (B - Bᵗᵒᵖ) P. It is upward where rain leaves faster than the coordinate follows, and
# downward above the rain. Nothing but the water crosses the ground.
@inline function relabelled_dry_air(i, j, k, grid, B, R, P)
    Nz = size(grid, 3)
    U = @inbounds R - (B[i, j, k] - B[i, j, Nz+1]) * P
    return ifelse(k == 1, zero(U), U)
end

# The enthalpy that the dry air `U` (`relabelled_dry_air`) carries through the lower face of layer
# `k`, cᵖᵈ T U at the temperature of the layer it leaves. Without it the layers would exchange
# dry air but not its enthalpy, and water moving through an isothermal column would cool the
# layers it leaves and warm the others.
@inline function relabelled_dry_air_enthalpy(i, j, k, T, U, cᵖᵈ)
    below = max(k - 1, 1)
    Tᵈ = @inbounds ifelse(U > 0, T[i, j, below], T[i, j, k])
    return cᵖᵈ * Tᵈ * U
end

# The densities of `scaled` (`column_mass_densities`) that are not masses of water `ρqˣ`, which come
# first in it: the other moments of the microphysics and the tracers
@inline passive_column_densities(scaled::Tuple, ::Tuple{}) = scaled
@inline passive_column_densities(scaled::Tuple, ρqˣ::Tuple) = passive_column_densities(Base.tail(scaled), Base.tail(ρqˣ))

# The weight of the water through the lower face of layer `k`, `scale` times the register `R`: nothing
# through the model top
@inline function water_through_face(i, j, k, grid, R, scale)
    Nz = size(grid, 3)
    return @inbounds ifelse(k > Nz, zero(scale), scale * R[i, j, min(k, Nz)])
end

# The density of the dry air of layer `k` before the water moved, with `ρqˣ` the water after it
@inline function dry_air_density_before(i, j, k, grid, ρ, ρqˣ, R, scale, g)
    δW = water_through_face(i, j, k + 1, grid, R, scale) - water_through_face(i, j, k, grid, R, scale)
    return @inbounds ρ[i, j, k] - sum_at(i, j, k, ρqˣ) + δW / (g * Δzᶜᶜᶜ(i, j, k, grid))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Carry the passive densities of column `(i, j)` (`passive`: the moments of the microphysics that are
not masses of water, and the tracers) with the dry air that takes the place of the water between the
layers (`relabelled_dry_air`), when water of weight `scale * R[i, j, k]` has crossed the lower face
of every layer `k` and the surface pressure is about to lose the weight of what crossed the ground
(`change_column_surface_pressure!`, which then keeps the mass of every density in each layer).
The dry air `U` through a face carries `U c / ρᵈ` of the layer it leaves, with `ρᵈ` the density of
its dry air before the water moved: without it the layers would exchange dry air but not what it
holds, and a tracer that is uniform per unit of dry air would not stay so where water falls. `ρqˣ`
is the water after it moved, `ρ` the density of the coordinate before the change of the surface
pressure. Nothing changes where no water moved.
"""
@inline carry_with_relabelled_dry_air!(i, j, grid, ::Tuple{}, ρ, ρqˣ, B, R, scale, g) = nothing

@inline function carry_with_relabelled_dry_air!(i, j, grid, passive::Tuple, ρ, ρqˣ, B, R, scale, g)
    Nz = size(grid, 3)
    ρc = first(passive)

    @inbounds begin
        P = water_through_face(i, j, 1, grid, R, scale)
        𝒞⁺ = zero(P)  # through the upper face of the layer, upward: nothing through the model top

        for k in Nz:-1:1
            U = relabelled_dry_air(i, j, k, grid, B, water_through_face(i, j, k, grid, R, scale), P)
            donor = ifelse(U > 0, max(k - 1, 1), k)
            𝒞⁻ = U * ρc[i, j, donor] / dry_air_density_before(i, j, donor, grid, ρ, ρqˣ, R, scale, g)
            δ = 𝒞⁻ - 𝒞⁺
            ρc[i, j, k] = ifelse(δ == 0, ρc[i, j, k], ρc[i, j, k] + δ / (g * Δzᶜᶜᶜ(i, j, k, grid)))
            𝒞⁺ = 𝒞⁻
        end
    end

    return carry_with_relabelled_dry_air!(i, j, grid, Base.tail(passive), ρ, ρqˣ, B, R, scale, g)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Change the surface pressure of column `(i, j)` of moist `HydrostaticDynamics` by `δpˢ`, the weight
per unit area of the water that has left (`δpˢ < 0`) or entered the column through the ground,
and express the state of every layer at its new pressure.

The mass per unit area of every density in `scaled` (the water and the tracers) is kept, so the
column budget of each is that of the water moved; the dry air of the column is kept with them,
since its mass is the column mass less the water. The enthalpy of every layer is kept too, or set
to the nonzero value of `column_enthalpy` that the caller has left there (which is then reset to
zero), and θ is the potential temperature of that enthalpy at the new layer Exner function and
composition. Without a change of the surface pressure, a layer whose enthalpy was not given is
left as it is, bit for bit.

The mass of a layer becomes that of the coordinate, so a layer that has lost more water than
`ΔB δpˢ / g`, or less, holds more dry air than before, or less. A caller that moves water between
the layers gives every layer the enthalpy that this dry air carries with it
(`relabelled_dry_air`); a layer whose enthalpy is kept exchanges the dry air without it.
"""
@inline function change_column_surface_pressure!(i, j, grid, δpˢ, ρθ, column_enthalpy, scaled, ρqˣ, dynamics,
                                                 constants, κ, g)
    Nz = size(grid, 3)
    A = dynamics.pressure_coefficient
    B = dynamics.surface_pressure_coefficient
    pˢ = dynamics.surface_pressure
    ρ = dynamics.density
    Π = dynamics.exner_function
    pˢᵗ = dynamics.standard_pressure
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity

    @inbounds begin
        pˢᵏ = pˢ[i, j, 1]
        pˢ⁺ = pˢᵏ + δpˢ
        changed = δpˢ != 0

        p⁻ = A[i, j, 1] + B[i, j, 1] * pˢ⁺
        Πᶠ⁻ = (p⁻ / pˢᵗ)^κ

        for k in 1:Nz
            ΔA = A[i, j, k] - A[i, j, k+1]
            ΔB = B[i, j, k] - B[i, j, k+1]
            Δp = ΔA + ΔB * pˢᵏ
            Δp⁺ = ΔA + ΔB * pˢ⁺
            ρᵏ = ρ[i, j, k]
            ρ⁺ = coordinate_layer_density(i, j, k, grid, ρ, Δp⁺, g)
            f = ifelse(changed, mass_conserving_factor(grid, Δp, Δp⁺), one(Δp))

            ℋᵍ = column_enthalpy[i, j, k]
            given = ℋᵍ != 0
            ℋ = ifelse(given, ℋᵍ, layer_enthalpy_density(ρᵏ, sum_at(i, j, k, ρqˣ), Π[i, j, k], ρθ[i, j, k] / ρᵏ, cᵖᵈ, cᵖᵛ))

            scale_at!(i, j, k, scaled, f)
            ρqᵗ⁺ = sum_at(i, j, k, ρqˣ)

            p⁺ = A[i, j, k+1] + B[i, j, k+1] * pˢ⁺
            Πᶠ⁺ = (p⁺ / pˢᵗ)^κ
            Π⁺ = layer_exner_function(p⁻, Πᶠ⁻, p⁺, Πᶠ⁺, Δp⁺, κ)
            θ⁺ = f * ℋ / ((cᵖᵈ * (ρ⁺ - ρqᵗ⁺) + cᵖᵛ * ρqᵗ⁺) * Π⁺)

            ρθ[i, j, k] = ifelse(changed | given, ρ⁺ * θ⁺, ρθ[i, j, k])
            column_enthalpy[i, j, k] = zero(ℋ)

            p⁻ = p⁺
            Πᶠ⁻ = Πᶠ⁺
        end

        pˢ[i, j, 1] = pˢ⁺
    end

    return nothing
end

# Sedimentation of rain over Δt, implicit in time and upwind in the physical layers, from the
# model top down: with λ = V Δt / (physical depth) the Courant number of a layer at the fall
# speed of the start of the step, the layer keeps (Wʳ + inflow) / (1 + λ) of the weight of its
# rain and passes on λ times that. This is positive for any λ, so there is nothing to subcycle.
#
# The rain that leaves a layer carries the enthalpy of liquid water at the temperature of that
# layer, hˡ = cˡ T - ℒˡ₀, into the layer below or through the ground. The mass of a layer is that
# of the coordinate, ΔB of what the column loses, whatever rain the layer lost or gained, so dry
# air takes the place of the rain between the layers (`relabelled_dry_air`), and it carries its
# enthalpy cᵖᵈ T at the temperature of the layer it leaves. The enthalpy of the column changes
# only by what the rain takes through the ground, so the potential energy that the fall releases
# stays in the air as heat (the frictional dissipation of falling rain), and the column loses
# hˡ + Φˢ per unit mass of rain reaching the ground; and since everything that crosses a face
# does so at the temperature of the layer it leaves, rain falling through an isothermal column
# changes no temperature. The rain reaching the ground lowers the surface pressure
# by its weight, and every layer is then expressed again at its new pressure from its enthalpy
# (`change_column_surface_pressure!`). The velocities are held, so the column also loses the
# kinetic energy of the mass that the change takes from its layers, P Σ ΔB 𝒦
# (`surface_pressure_kinetic_energy`): the rain carries it through the ground, and the ledger
# books it with the enthalpy and the geopotential of the rain.
@inline function sediment_column_rain!(i, j, grid, ρθ, ρqʳ, scaled, ρqˣ, ledger, column_enthalpy, microphysics,
                                       dynamics, velocities, θ, θᵨ, p, T, qᵛ, qˡ, qⁱ, constants, κ, g, Δt, step_Δt,
                                       inflow_fall_speed)
    Nz = size(grid, 3)

    ρ = dynamics.density
    Π = dynamics.exner_function
    Πᶠ = dynamics.interface_exner_function
    Φˢ = dynamics.surface_geopotential
    Φ = dynamics.geopotential
    B = dynamics.surface_pressure_coefficient
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity
    cˡ = constants.liquid.heat_capacity
    ℒˡ₀ = absolute_zero_latent_heat(constants, constants.liquid)

    @inbounds begin
        inflow = zero(grid)         # weight of the rain entering through the upper face
        friction = zero(grid)
        courant = zero(grid)

        # The rain of every layer and the weight of the rain through its lower face, which
        # `column_enthalpy` holds until the enthalpies are formed
        for k in Nz:-1:1
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            ρᵏ = ρ[i, j, k]
            ρqʳᵏ = ρqʳ[i, j, k]

            ρᵖʰ = physical_density(i, j, k, p, T, qᵛ, qˡ, qⁱ, constants)
            # The fall speed of the rain of the layer together with what enters it from above in
            # this sweep (`inflow_fall_speed`), or of the rain of the layer before the sweep alone.
            # The second is not a continuous function of the state where a layer holds no rain:
            # the fall speed rises steeply from zero, so rain at the level of rounding, of either
            # sign, decides whether the layer keeps all the rain that enters it or passes a finite
            # part of it on, and identical columns part.
            ρqʳᵛ = ifelse(inflow_fall_speed, ρqʳᵏ + inflow / (g * Δz), ρqʳᵏ)
            V = positive_rain_fall_speed(microphysics, ρᵖʰ, ρqʳᵛ / (ρᵏ - ρqʳᵏ + ρqʳᵛ))
            # The hydrostatic integral, which is the depth on the physical-height grid wherever its heights are
            # current; the column is diagnosed again inside this kernel, where the height grid is not
            λ = V * Δt / physical_layer_depth(i, j, k, θᵨ, Πᶠ, cᵖᵈ, g)

            Wʳ = g * Δz * ρqʳᵏ
            Wʳ⁺, outflow = AtmosphereModels.implicit_upwind_fall(Wʳ, inflow, λ)
            crossed = (inflow != 0) | (outflow != 0)

            column_enthalpy[i, j, k] = outflow
            ρqʳ[i, j, k] = ifelse(crossed, Wʳ⁺ / (g * Δz), ρqʳᵏ)

            # Geopotential the rain falls through to the layer below, or to the ground
            below = max(k - 1, 1)
            Φ⁻ = ifelse(k == 1, Φˢ[i, j, 1], Φ[i, j, below])
            friction += outflow / g * (Φ[i, j, k] - Φ⁻)
            courant = max(courant, λ)

            inflow = outflow
        end

        # The dry air that takes the place of the rain carries the tracers of the layer it leaves
        carry_with_relabelled_dry_air!(i, j, grid, passive_column_densities(scaled, ρqˣ), ρ, ρqˣ, B, column_enthalpy, one(g), g)

        # The enthalpy of every layer per unit of the coordinate: what it was, with what the rain
        # and the dry air that takes its place carry through the two faces of the layer
        ground = inflow             # weight of the rain through the ground
        inflow = zero(grid)
        enthalpy_inflow = zero(grid)
        dry_enthalpy_outflow = zero(grid)

        for k in Nz:-1:1
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            outflow = column_enthalpy[i, j, k]
            hˡ = cˡ * T[i, j, k] - ℒˡ₀

            U = relabelled_dry_air(i, j, k, grid, B, outflow, ground)
            dry_enthalpy_inflow = relabelled_dry_air_enthalpy(i, j, k, T, U, cᵖᵈ)

            # The water of the layer before the sweep
            ρqᵗ = sum_at(i, j, k, ρqˣ) - (inflow - outflow) / (g * Δz)
            ℋ = layer_enthalpy_density(ρ[i, j, k], ρqᵗ, Π[i, j, k], θ[i, j, k], cᵖᵈ, cᵖᵛ)
            ℋ⁺ = ℋ + (enthalpy_inflow - outflow * hˡ + dry_enthalpy_inflow - dry_enthalpy_outflow) / (g * Δz)

            changed = (inflow != 0) | (outflow != 0) | (ground != 0)
            column_enthalpy[i, j, k] = ifelse(changed, ℋ⁺, zero(ℋ⁺))

            inflow = outflow
            enthalpy_inflow = outflow * hˡ
            dry_enthalpy_outflow = dry_enthalpy_inflow
        end

        kinetic_outflow = - surface_pressure_kinetic_energy(i, j, grid, - inflow, dynamics.surface_pressure_coefficient,
                                                            velocities.u, velocities.v, g)
        accumulate_ledger!(ledger.surface_rain, ledger.surface_rain_carry, i, j, inflow / g)
        accumulate_ledger!(ledger.precipitation_energy, ledger.precipitation_energy_carry, i, j, (enthalpy_inflow + inflow * Φˢ[i, j, 1]) / g + kinetic_outflow)
        accumulate_ledger!(ledger.precipitation_kinetic_energy, ledger.precipitation_kinetic_energy_carry, i, j, kinetic_outflow)
        accumulate_ledger!(ledger.rain_frictional_heating, ledger.rain_frictional_heating_carry, i, j, friction)
        add_surface_precipitation!(dynamics.moisture.surface_precipitation, i, j, inflow / g, zero(inflow), step_Δt)
        ledger.maximum_sedimentation_courant[i, j, 1] = max(ledger.maximum_sedimentation_courant[i, j, 1], courant)
    end

    change_column_surface_pressure!(i, j, grid, - inflow, ρθ, column_enthalpy, scaled, ρqˣ, dynamics, constants, κ, g)

    return nothing
end

# The state of one column that the column physics reads, diagnosed from its prognostic variables
# as `update_state!` diagnoses it: the layer mass, pressures and Exner functions, the temperature
# and the partition of the water, the density potential temperature and the geopotential, each
# with the function its kernel of `update_state!` calls. The vertical mass flux and the fall
# speed of rain are not diagnosed: the column physics does not read them.
@inline function diagnose_moist_column!(i, j, grid, temperature, qᵛᵉ, formulation, dynamics, constants, microphysics,
                                        microphysical_fields, ρqᵉ, ρqˣ, water, cᵖᵈ, κ, g)
    moisture = dynamics.moisture
    θ = formulation.potential_temperature
    θᵨ = moisture.density_potential_temperature
    Π = dynamics.exner_function
    Πᶠ = dynamics.interface_exner_function

    compute_column_moist_layer_mass_and_exner_functions!(i, j, grid, dynamics.density, dynamics.pressure, Π, Πᶠ,
                                                         moisture.interface_pressure,
                                                         dynamics.pressure_coefficient,
                                                         dynamics.surface_pressure_coefficient,
                                                         dynamics.surface_pressure,
                                                         dynamics.standard_pressure, κ, g)

    for k in 1:size(grid, 3)
        AtmosphereModels.compute_cell_thermodynamic_variables!(i, j, k, grid, temperature, qᵛᵉ, formulation, dynamics,
                                                               constants, microphysics, microphysical_fields, ρqᵉ)

        compute_cell_density_potential_temperature!(i, j, k, θᵨ, θ, Π, water.qᵛ, water.qˡ, water.qⁱ, constants)
    end

    compute_column_geopotential!(i, j, grid, dynamics.geopotential, dynamics.surface_geopotential, θᵨ, Π, Πᶠ, cᵖᵈ)

    return nothing
end

# The column physics of one column over `substeps` applications of Δt each: the sources of rain,
# the diagnosis of the state they leave, the sedimentation of rain, and the diagnosis of the state
# it leaves for the next application. Each of the two operations reads the state that
# `update_state!` would have diagnosed from the prognostic variables the previous one left, so the
# result is that of `substeps` separate applications with an `update_state!` after each
# operation. The state the last one leaves is diagnosed by the `update_state!` that follows the kernel.
@kernel function _apply_warm_rain_column_physics!(ρθ, ρqᵉ, ρqʳ, ρqˣ, scaled, ledger, grid, microphysics, microphysical_fields,
                                                  formulation, dynamics, velocities, temperature, qᵛᵉ, water, constants,
                                                  cᵖᵈ, κ, g, Δt, substeps, sources, sedimentation, inflow_fall_speed)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    moisture = dynamics.moisture
    ρ = dynamics.density
    p = dynamics.pressure
    θ = formulation.potential_temperature
    θᵨ = moisture.density_potential_temperature

    # The state is that of the last `update_state!` before the first operation, and is diagnosed
    # again before every other one
    diagnosed = true

    for n in 1:substeps, operation in 1:2
        apply_sources = sources & (operation == 1)
        apply_sedimentation = sedimentation & (operation == 2)

        if apply_sources | apply_sedimentation
            if !diagnosed
                diagnose_moist_column!(i, j, grid, temperature, qᵛᵉ, formulation, dynamics, constants, microphysics,
                                       microphysical_fields, ρqᵉ, ρqˣ, water, cᵖᵈ, κ, g)
            end

            if apply_sources
                for k in 1:Nz
                    apply_cell_rain_sources!(i, j, k, ρqᵉ, ρqʳ, microphysics, ρ, p, temperature,
                                             water.qᵛ, water.qˡ, water.qⁱ, water.qᶜˡ, constants, Δt)
                end
            else
                sediment_column_rain!(i, j, grid, ρθ, ρqʳ, scaled, ρqˣ, ledger, moisture.column_enthalpy, microphysics,
                                      dynamics, velocities, θ, θᵨ, p, temperature, water.qᵛ, water.qˡ, water.qⁱ, constants, κ, g, Δt,
                                      substeps * Δt, inflow_fall_speed)
            end

            diagnosed = false
        end
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply the column physics of a warm-rain `microphysics` scheme to `model`, an `AtmosphereModel`
with moist [`HydrostaticDynamics`](@ref), over the time step that has just been taken: the
conversion of cloud liquid to rain and the evaporation of rain, then the sedimentation of rain,
each on the state the previous one leaves (first-order sequential splitting after the
dynamics). `sources = false` or `sedimentation = false` leaves one of the two out. With
`substeps = n` both are applied `n` times over `Δt / n`, each on the state the previous leaves.

All the applications are made by one kernel, column by column, which diagnoses the state of the
column between them as `update_state!` does; the state of the model is updated once, after the
last one. The result is that of `n` separate calls over `Δt / n`.

The rates and the fall speed are those of `microphysics`, evaluated with the density of the air
in kg m⁻³ and with the physical depth of the layers, neither of which is a quantity of the grid.
The rain of a layer falls at the speed of that rain together with the rain that enters the layer
from above in the same sweep, so that rain falls through a layer that held none; with
`inflow_fall_speed = false` it falls at the speed of the rain the layer held before the sweep.
The rain reaching the ground, its enthalpy and geopotential, and the heating of the air by the
fall are accumulated in the ledger of the dynamics, `model.dynamics.moisture.ledger`.
"""
function warm_rain_column_physics!(microphysics, model::MoistHydrostaticModel;
                                   Δt=model.clock.last_Δt, sources=true, sedimentation=true, substeps=1,
                                   inflow_fall_speed=true)
    (isfinite(Δt) && Δt > 0) || return nothing
    substeps ≥ 1 || throw(ArgumentError("substeps must be a positive integer, got $substeps"))
    (sources | sedimentation) || return nothing

    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    water = hydrostatic_water_fields(microphysics, model.microphysical_fields)
    cᵖᵈ = constants.dry_air.heat_capacity
    κ = dry_air_gas_constant(constants) / cᵖᵈ
    g = constants.gravitational_acceleration
    substep_Δt = convert(eltype(grid), Δt / substeps)
    begin_surface_precipitation!(dynamics.moisture.surface_precipitation, model.clock)

    @apply_regionally launch!(arch, grid, :xy, _apply_warm_rain_column_physics!,
                              model.formulation.potential_temperature_density, model.moisture_density, water.ρqʳ,
                              water_densities(model), column_mass_densities(model), dynamics.moisture.ledger, grid,
                              microphysics, model.microphysical_fields,
                              model.formulation, dynamics, horizontal_velocities(model), model.temperature,
                              AtmosphereModels.specific_prognostic_moisture(model), water, constants,
                              cᵖᵈ, κ, g, substep_Δt, substeps, sources, sedimentation, inflow_fall_speed)

    update_state!(model)

    return nothing
end

#####
##### The mass of the water that a generic microphysics precipitates through the ground
#####

# The water P Δt that has left column (i, j) through the ground lowers its surface pressure by its
# weight. Every layer keeps its enthalpy and the mass per unit area of its water and tracers
# (`change_column_surface_pressure!`); the ledger books the water, and the kinetic energy that the
# held velocities lose with the mass, P Δt Σ ΔB 𝒦, which the water carries out. The enthalpy of
# the water is not booked here: the microphysics that took the water out of the layers did so.
@kernel function _change_mass_by_precipitation!(ρθ, column_enthalpy, scaled, ρqˣ, ledger, grid, dynamics, velocities,
                                                surface_precipitation, constants, κ, g, Δt)
    i, j = @index(Global, NTuple)

    @inbounds begin
        outflow = g * Δt * surface_precipitation[i, j, 1]
        kinetic_outflow = - surface_pressure_kinetic_energy(i, j, grid, - outflow, dynamics.surface_pressure_coefficient,
                                                            velocities.u, velocities.v, g)
        accumulate_ledger!(ledger.surface_rain, ledger.surface_rain_carry, i, j, outflow / g)
        accumulate_ledger!(ledger.precipitation_energy, ledger.precipitation_energy_carry, i, j, kinetic_outflow)
        add_surface_precipitation!(dynamics.moisture.surface_precipitation, i, j, outflow / g, zero(outflow), Δt)
        accumulate_ledger!(ledger.precipitation_kinetic_energy, ledger.precipitation_kinetic_energy_carry, i, j, kinetic_outflow)
    end

    change_column_surface_pressure!(i, j, grid, - outflow, ρθ, column_enthalpy, scaled, ρqˣ, dynamics, constants, κ, g)
end

# Condensate removed in place, at fixed density, from the layers where it formed (instantaneous
# precipitation). The removal left the coordinate mass of
# every layer unchanged, so the removed mass m_c was replaced by dry air at the temperature T of
# the layer: the enthalpy of the layer holds m_c cᵖᵈ T that no air carries. Each layer is given its
# enthalpy without it, ℋ - ρc cᵖᵈ T, and the column then loses the weight of the water through the
# ground (`change_column_surface_pressure!`). The column energy changes by
#
#   - Σ Δz [ρcˡ (cˡ T - ℒˡ₀) + ρcⁱ (cⁱ T - ℒⁱ₀)] - Φˢ P Δt - P Δt Σ ΔB 𝒦 ,
#
# which the ledger books: each phase leaves with its enthalpy at the temperature of the layer it
# condensed in, the mass with the geopotential of the ground, and the kinetic energy of the held
# velocities.
@kernel function _change_mass_by_condensate_removal!(ρθ, column_enthalpy, scaled, ρqˣ, ledger, grid, dynamics, velocities,
                                                     removed, temperature, constants, κ, g, Δt)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    ρ = dynamics.density
    Π = dynamics.exner_function
    Φˢ = dynamics.surface_geopotential
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity
    cˡ = constants.liquid.heat_capacity
    cⁱ = constants.ice.heat_capacity
    ℒˡ₀ = absolute_zero_latent_heat(constants, constants.liquid)
    ℒⁱ₀ = absolute_zero_latent_heat(constants, constants.ice)

    @inbounds begin
        weight = zero(grid)          # g P Δt
        enthalpy_outflow = zero(grid)
        frozen = zero(grid)          # Pⁱ Δt

        # The condensate removed from a layer and above it has crossed the lower face of the layer
        # (`column_enthalpy` holds its weight until the enthalpies are formed), and the dry air that
        # takes its place carries the tracers of the layer it leaves
        through = zero(grid)
        for k in Nz:-1:1
            through += g * Δzᶜᶜᶜ(i, j, k, grid) * Δt * removed.total[i, j, k]
            column_enthalpy[i, j, k] = through
        end
        carry_with_relabelled_dry_air!(i, j, grid, passive_column_densities(scaled, ρqˣ), ρ, ρqˣ,
                                       dynamics.surface_pressure_coefficient, column_enthalpy, one(g), g)

        for k in 1:Nz
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            ρc = Δt * removed.total[i, j, k]
            ρcⁱ = Δt * removed.ice[i, j, k]
            ρcˡ = ρc - ρcⁱ
            T = temperature[i, j, k]

            ℋ = layer_enthalpy_density(ρ[i, j, k], sum_at(i, j, k, ρqˣ), Π[i, j, k], ρθ[i, j, k] / ρ[i, j, k], cᵖᵈ, cᵖᵛ)
            column_enthalpy[i, j, k] = ifelse(ρc > 0, ℋ - ρc * cᵖᵈ * T, zero(ℋ))

            weight += g * Δz * ρc
            frozen += Δz * ρcⁱ
            enthalpy_outflow += Δz * (ρcˡ * (cˡ * T - ℒˡ₀) + ρcⁱ * (cⁱ * T - ℒⁱ₀))
        end

        kinetic_outflow = - surface_pressure_kinetic_energy(i, j, grid, - weight, dynamics.surface_pressure_coefficient,
                                                            velocities.u, velocities.v, g)
        accumulate_ledger!(ledger.surface_rain, ledger.surface_rain_carry, i, j, weight / g)
        accumulate_ledger!(ledger.precipitation_energy, ledger.precipitation_energy_carry, i, j, enthalpy_outflow + weight * Φˢ[i, j, 1] / g + kinetic_outflow)
        accumulate_ledger!(ledger.precipitation_kinetic_energy, ledger.precipitation_kinetic_energy_carry, i, j, kinetic_outflow)
        add_surface_precipitation!(dynamics.moisture.surface_precipitation, i, j, weight / g, frozen, Δt)
    end

    change_column_surface_pressure!(i, j, grid, - weight, ρθ, column_enthalpy, scaled, ρqˣ, dynamics, constants, κ, g)
end

# Water that the sedimentation of the stages took through the ground, at fixed coordinate mass
#. `fallout` holds, with the weights of the stages, the water
# 𝒲 through every z-face, the enthalpy 𝒬 it carried, and what the stages added to ρθ Δz of every
# layer, Θ. The enthalpy of a layer is bilinear in its water and its ρθ, so the stages changed it by
# what the water carried only to first order in the time step. Each layer that sedimentation
# touched is given its enthalpy exactly: that of the layer without the increments of sedimentation,
#
#   ℋ★ = Π [cᵖᵈ ρ + (cᵖᵛ - cᵖᵈ) (ρqᵗ - Δt (𝒲⁺ - 𝒲⁻) / Δz)] (ρθ - Δt Θ / Δz) / ρ ,
#
# plus what the water carried in and out, Δt (𝒬⁺ - 𝒬⁻) / Δz, and what the dry air that takes the
# place of the water between the layers carries at the temperature of the layer it leaves
# (`relabelled_dry_air`), as in `sediment_column_rain!`. The column then loses the weight of the
# water through the ground (`change_column_surface_pressure!`), and its energy changes by
#
#   - Δt 𝒬₁ - Φˢ P Δt - P Δt Σ ΔB 𝒦 ,   P = 𝒲₁ ,
#
# which the ledger books: each phase leaves with its enthalpy at the temperature of the lowest
# layer at the stage it fell, the mass with the geopotential of the ground, and the kinetic energy
# of the held velocities.
@kernel function _change_mass_by_stage_fallout!(ρθ, column_enthalpy, scaled, ρqˣ, ledger, grid, dynamics, velocities,
                                                fallout, T, constants, κ, g, Δt)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    ρ = dynamics.density
    Π = dynamics.exner_function
    Φˢ = dynamics.surface_geopotential
    B = dynamics.surface_pressure_coefficient
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity

    @inbounds begin
        𝒲⁺ = zero(grid)  # nothing falls through the model top
        𝒬⁺ = zero(grid)
        𝒟⁺ = zero(grid)  # the enthalpy of the dry air that takes the place of the water, upward
        𝒲ˢ = fallout.water_flux[i, j, 1]

        # The dry air that takes the place of the water carries the tracers of the layer it leaves
        carry_with_relabelled_dry_air!(i, j, grid, passive_column_densities(scaled, ρqˣ), ρ, ρqˣ, B, fallout.water_flux, g * Δt, g)

        for k in Nz:-1:1
            Δz = Δzᶜᶜᶜ(i, j, k, grid)
            𝒲⁻ = fallout.water_flux[i, j, k]
            𝒬⁻ = fallout.enthalpy_flux[i, j, k]
            Θ = fallout.potential_temperature_increment[i, j, k]
            𝒟⁻ = relabelled_dry_air_enthalpy(i, j, k, T, relabelled_dry_air(i, j, k, grid, B, 𝒲⁻, 𝒲ˢ), cᵖᵈ)

            ρᵏ = ρ[i, j, k]
            ρqᵗ★ = sum_at(i, j, k, ρqˣ) - Δt * (𝒲⁺ - 𝒲⁻) / Δz
            θ★ = (ρθ[i, j, k] - Δt * Θ / Δz) / ρᵏ
            ℋ★ = layer_enthalpy_density(ρᵏ, ρqᵗ★, Π[i, j, k], θ★, cᵖᵈ, cᵖᵛ)

            touched = (𝒲⁺ != 0) | (𝒲⁻ != 0) | (Θ != 0) | (𝒲ˢ != 0)
            column_enthalpy[i, j, k] = ifelse(touched, ℋ★ + Δt * (𝒬⁺ - 𝒬⁻ + 𝒟⁻ - 𝒟⁺) / Δz, zero(ℋ★))

            𝒲⁺ = 𝒲⁻
            𝒬⁺ = 𝒬⁻
            𝒟⁺ = 𝒟⁻
        end

        # The lower face of the lowest layer is the ground
        weight = g * Δt * 𝒲⁺
        enthalpy_outflow = Δt * 𝒬⁺
        kinetic_outflow = - surface_pressure_kinetic_energy(i, j, grid, - weight, dynamics.surface_pressure_coefficient,
                                                            velocities.u, velocities.v, g)
        accumulate_ledger!(ledger.surface_rain, ledger.surface_rain_carry, i, j, weight / g)
        accumulate_ledger!(ledger.precipitation_energy, ledger.precipitation_energy_carry, i, j, enthalpy_outflow + weight * Φˢ[i, j, 1] / g + kinetic_outflow)
        accumulate_ledger!(ledger.precipitation_kinetic_energy, ledger.precipitation_kinetic_energy_carry, i, j, kinetic_outflow)
        add_surface_precipitation!(dynamics.moisture.surface_precipitation, i, j, weight / g,
                                   Δt * fallout.frozen_surface_water_flux[i, j, 1], Δt)
    end

    change_column_surface_pressure!(i, j, grid, - weight, ρθ, column_enthalpy, scaled, ρqˣ, dynamics, constants, κ, g)
end

AtmosphereModels.precipitation_mass_change_updates_state(::MoistHydrostaticDynamics) = true

function AtmosphereModels.precipitation_mass_change!(::MoistHydrostaticDynamics, model, Δt, surface_precipitation;
                                                     in_place_condensate=nothing, stage_fallout=nothing)
    (isfinite(Δt) && Δt > 0) || return nothing
    grid = model.grid
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    κ = dry_air_gas_constant(constants) / constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration
    ρθ = model.formulation.potential_temperature_density
    column_enthalpy = dynamics.moisture.column_enthalpy
    ledger = dynamics.moisture.ledger
    Δt = convert(eltype(grid), Δt)
    begin_surface_precipitation!(dynamics.moisture.surface_precipitation, model.clock)

    if !isnothing(stage_fallout)
        @apply_regionally launch!(grid.architecture, grid, :xy, _change_mass_by_stage_fallout!,
                                  ρθ, column_enthalpy, column_mass_densities(model), water_densities(model), ledger, grid,
                                  dynamics, horizontal_velocities(model), stage_fallout, model.temperature,
                                  constants, κ, g, Δt)
    elseif isnothing(in_place_condensate)
        @apply_regionally launch!(grid.architecture, grid, :xy, _change_mass_by_precipitation!,
                                  ρθ, column_enthalpy, column_mass_densities(model), water_densities(model), ledger, grid,
                                  dynamics, horizontal_velocities(model), surface_precipitation, constants, κ, g, Δt)
    else
        @apply_regionally launch!(grid.architecture, grid, :xy, _change_mass_by_condensate_removal!,
                                  ρθ, column_enthalpy, column_mass_densities(model), water_densities(model), ledger, grid,
                                  dynamics, horizontal_velocities(model), in_place_condensate, model.temperature,
                                  constants, κ, g, Δt)
    end

    update_state!(model)

    return nothing
end

# Water vapor through the ground (a coupler's surface flux over a step): the vapor is added to the
# lowest layer with its enthalpy cᵖᵛ T₁ at the temperature of that layer, and the column then takes
# the weight g E of the water in its surface pressure, as precipitation leaves it
@kernel function _change_mass_by_surface_vapor!(ρθ, column_enthalpy, scaled, ρqˣ, ρqᵛ, grid, dynamics, T,
                                                evaporation, constants, κ, g)
    i, j = @index(Global, NTuple)
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity

    @inbounds begin
        E = evaporation[i, j, 1]
        Δz = Δzᶜᶜᶜ(i, j, 1, grid)
        ρ₁ = dynamics.density[i, j, 1]
        ℋ = layer_enthalpy_density(ρ₁, sum_at(i, j, 1, ρqˣ), dynamics.exner_function[i, j, 1], ρθ[i, j, 1] / ρ₁, cᵖᵈ, cᵖᵛ)
        ρqᵛ[i, j, 1] += E / Δz
        column_enthalpy[i, j, 1] = ifelse(E == 0, zero(ℋ), ℋ + cᵖᵛ * T[i, j, 1] * E / Δz)
    end

    change_column_surface_pressure!(i, j, grid, g * E, ρθ, column_enthalpy, scaled, ρqˣ, dynamics, constants, κ, g)
end

function AtmosphereModels.surface_vapor_mass_change!(::MoistHydrostaticDynamics, model, evaporation)
    grid = model.grid
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    κ = dry_air_gas_constant(constants) / constants.dry_air.heat_capacity
    g = constants.gravitational_acceleration

    @apply_regionally launch!(grid.architecture, grid, :xy, _change_mass_by_surface_vapor!,
                              model.formulation.potential_temperature_density, dynamics.moisture.column_enthalpy,
                              column_mass_densities(model), water_densities(model), model.moisture_density, grid,
                              dynamics, model.temperature, evaporation, constants, κ, g)

    update_state!(model)

    return nothing
end

# The precipitation ledger accumulates over the integration, so a restart carries it on
# (on a pressure-level grid, with the density of the grid)
AtmosphereModels.dynamics_restart_state(dynamics::MoistHydrostaticDynamics) =
    moist_restart_state(dynamics.density.grid, dynamics)

moist_restart_state(grid, dynamics) = Oceananigans.prognostic_state(dynamics.moisture.ledger)
moist_restart_state(::PressureLevelGrid, dynamics) = (ledger = Oceananigans.prognostic_state(dynamics.moisture.ledger),
                                                      coordinate = coordinate_restart_state(dynamics))

function AtmosphereModels.restore_dynamics_restart_state!(dynamics::MoistHydrostaticDynamics, from::NamedTuple)
    restore_moist_restart_state!(dynamics.density.grid, dynamics, from)
    return dynamics
end

restore_moist_restart_state!(grid, dynamics, from) = restore_ledger!(dynamics.moisture.ledger, from)

function restore_moist_restart_state!(::PressureLevelGrid, dynamics, from)
    restore_ledger!(dynamics.moisture.ledger, from.ledger)
    restore_coordinate_state!(dynamics, from.coordinate)
    return nothing
end

# On a pressure-level grid the diagnostics of a state that did not change are not computed again
# (`compute_auxiliary_thermodynamic_variables!`), and a restored state whose stamp is that of the state
# saved did not change: a restart carries the diagnostics that those kernels would have left, so that
# the `update_state!` after it leaves the model as the one that was saved.
AtmosphereModels.checkpointed_diagnostics(model::MoistHydrostaticModel) = moist_checkpointed_diagnostics(model.grid, model)
moist_checkpointed_diagnostics(grid, model) = nothing
moist_checkpointed_diagnostics(::PressureLevelGrid, model) = Oceananigans.prognostic_state(moist_diagnosed_fields(model))

function AtmosphereModels.restore_checkpointed_diagnostics!(model::MoistHydrostaticModel, from::NamedTuple)
    Oceananigans.restore_prognostic_state!(moist_diagnosed_fields(model), from)
    confirm_restored_diagnostics!(model.dynamics.density_stamp)
    return nothing
end

AtmosphereModels.restore_checkpointed_diagnostics!(::MoistHydrostaticModel, ::Nothing) = nothing

# What the kernels that are skipped for an unchanged state write: the thermodynamic variables and the
# diagnostic fields of the microphysics, and the density potential temperature
moist_diagnosed_fields(model) = (temperature = model.temperature,
                                 specific_moisture = AtmosphereModels.specific_prognostic_moisture(model),
                                 formulation = only_fields(Oceananigans.fields(model.formulation)),
                                 microphysical_fields = only_fields(model.microphysical_fields),
                                 density_potential_temperature = model.dynamics.moisture.density_potential_temperature)

only_fields(fields::NamedTuple) = (; (name => field for (name, field) in pairs(fields) if field isa Field)...)

"""
    WarmRainColumnPhysics(; substeps=1)

A callable for `Callback(WarmRainColumnPhysics(; substeps), IterationInterval(1))` that applies
[`warm_rain_column_physics!`](@ref) after every time step, over the step just taken
(`model.clock.last_Δt`), in `substeps` equal applications. The time stepper must not apply the
column physics as well: call `column_physics_in_time_step!(model, false)` first, without which
the callback throws an `ArgumentError`.
"""
struct WarmRainColumnPhysics
    substeps :: Int
end

WarmRainColumnPhysics(; substeps=1) = WarmRainColumnPhysics(substeps)

# It carries no state: a restart rebuilds it from the script
Oceananigans.prognostic_state(::WarmRainColumnPhysics) = nothing
Oceananigans.restore_prognostic_state!(physics::WarmRainColumnPhysics, ::Nothing) = physics

function (physics::WarmRainColumnPhysics)(simulation)
    model = simulation.model
    column_physics_in_time_step(model) &&
        throw(ArgumentError("WarmRainColumnPhysics would apply the column physics a second time: the time " *
                            "stepper applies it at the end of every step. Call " *
                            "column_physics_in_time_step!(model, false) before the first step."))
    return warm_rain_column_physics!(model.microphysics, model; substeps=physics.substeps)
end

#####
##### What a moist model may be built with
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Check the combinations that moist `HydrostaticDynamics` does not support, each of which is
rejected with an `ArgumentError`. A dry model passes: it carries no water to check.
"""
validate_moist_hydrostatic_model(model) = nothing

function validate_moist_hydrostatic_model(model::MoistHydrostaticModel)
    dynamics = model.dynamics

    model.formulation.exner_exponent isa DryExponent ||
        throw(ArgumentError("Moist HydrostaticDynamics requires the liquid-ice potential temperature with the " *
                            "dry Exner exponent, formulation = LiquidIcePotentialTemperatureFormulation(" *
                            "exner_exponent=DryExponent()), got exner_exponent = $(model.formulation.exner_exponent): " *
                            "with any other exponent the Exner function depends on the water."))

    model.thermodynamic_constants isa ClausiusClapeyronThermodynamicConstants ||
        unsupported_by_hydrostatic_dynamics("moisture with a saturation vapor pressure other than ClausiusClapeyron")

    isnothing(AtmosphereModels.negative_moisture_correction(model.microphysics)) ||
        unsupported_by_hydrostatic_dynamics("moisture with a negative_moisture_correction, which moves water " *
                                            "outside the ledger,")

    isnothing(dynamics.hyperdiffusion) || unsupported_by_hydrostatic_dynamics("hyperdiffusion with moisture")
    isnothing(dynamics.vertical_diffusion) || unsupported_by_hydrostatic_dynamics("vertical_diffusion with moisture")

    validate_moist_energy_boundary_conditions(model)

    return nothing
end

# A flux of energy through a boundary would enter ρθ with the heat capacity of dry air
function validate_moist_energy_boundary_conditions(model::AtmosphereModel)
    ρθ = model.formulation.potential_temperature_density
    @apply_regionally validate_moist_energy_boundary_conditions(ρθ.boundary_conditions)
    return nothing
end

function validate_moist_energy_boundary_conditions(boundary_conditions)
    for side in (:west, :east, :south, :north, :bottom, :top, :immersed)
        is_dry_boundary_condition(getproperty(boundary_conditions, side)) ||
            unsupported_by_hydrostatic_dynamics("moisture with a source of energy on the $side boundary: the " *
                                                "enthalpy of a surface flux into moist air is not implemented")
    end
    return nothing
end

#####
##### Setting the state of a moist model
#####

@inline scale_at!(i, j, k, ::Tuple{}, factor) = nothing

@inline function scale_at!(i, j, k, fields::Tuple, factor)
    @inbounds first(fields)[i, j, k] *= factor
    return scale_at!(i, j, k, Base.tail(fields), factor)
end

# `set!` weights a mass fraction with the continuity density, which here is the total density of
# the coordinate, so water given as a mass fraction q arrives as ρ q and is per unit total mass
# as it is: there is nothing to establish.
AtmosphereModels.establish_densities!(::MoistHydrostaticModel, args...) = nothing

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Set variables of an `AtmosphereModel` with moist `HydrostaticDynamics`.

`pˢ` is the total surface pressure, the weight of the dry air and of all the water of the
column, which is the prognostic surface pressure; without it the surface pressure is left as it
is. It is set first, because it determines the pressure and the layer mass that weight the other
prognostic variables, none of which depends on the water. The other keyword arguments are set
as for any `AtmosphereModel`.
"""
function Fields.set!(model::MoistHydrostaticModel; pˢ=nothing, kw...)
    (haskey(kw, :ρu) || haskey(kw, :ρv)) &&
        throw(ArgumentError("Cannot set the momentum density of HydrostaticDynamics, whose prognostic " *
                            "variables are the velocities u and v."))

    isnothing(pˢ) || set!(model.dynamics.surface_pressure, pˢ)
    isnothing(pˢ) || project_surface_pressure!(model.dynamics.discretization, model.dynamics)
    diagnose_layer_mass_of_new_state!(model)
    invoke(set!, Tuple{AtmosphereModel}, model; kw...)
    validate_moist_hydrostatic_state(model)

    return nothing
end

#####
##### Not supported with moisture yet
#####

# The checks of the state take the pressure thickness of the layers from the surface pressure
# alone, and the conservation fixer of the tendencies restores integrals that the sources of water
# change. With the convex scalar stages the fixer returns only the seam budgets of the stage mass
# flux, which the sources do not enter (`convex_stage_seam_budgets`), and is supported.
hydrostatic_state_check(::MoistHydrostaticModel; kw...) =
    unsupported_by_hydrostatic_dynamics("hydrostatic_state_check with moisture")

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Whether `timestepper` corrects the seam of a Yin-Yang grid stage by stage with budgets that the
sources of water do not enter, so that the conservation fixer is valid with moisture. The convex
scalar stages of `GravityWaveMultirateInfinitesimalStep` do.
"""
moist_seam_correction(timestepper) = false

function HydrostaticConservationFixer(model::MoistHydrostaticModel)
    moist_seam_correction(model.timestepper) ||
        unsupported_by_hydrostatic_dynamics("the HydrostaticConservationFixer with moisture")
    return HydrostaticConservationFixer(nothing, stage_seam_budgets(model.timestepper, model))
end
