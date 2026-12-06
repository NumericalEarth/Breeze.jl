#####
##### What the hydrostatic dynamical cores ask of the thermodynamic formulation
#####
#
# A hydrostatic core carries the thermodynamic variable of the formulation as the mass per unit area
# X = m χ of a layer of mass m, with χ the specific variable (θˡⁱ, s, …), next to the water Qˣ = m qˣ.
# The methods below are what the spectral core (`BreezeSpeedyWeatherExt`) reads of the formulation
# instead of its fields, so that the core does not name the potential temperature:
#
#   gravity_wave_names(model)                       the prognostic variables of the fast operator
#   flux_carried_value(formulation)                 the specific field the mass flux carries in the equation of X
#   compute_density_potential_temperature!(θᵨ, model)   θᵨ = Rᵐ T / (Rᵈ Π), of the pressure-gradient force
#   composition_content(i, j, k, grid, formulation, …)  Λˣ: X carried per unit of water moved at fixed T and p
#   filtered_thermodynamic_variable(i, j, k, grid, formulation, …)   the variable free of composition, χ + Σ Λˣ qˣ
#
# Each has a method for `LiquidIcePotentialTemperatureFormulation`. The other formulations are
# dispatch targets: their methods throw until they are written.

unsupported_formulation(formulation) = unsupported_by_hydrostatic_dynamics("the $(summary(formulation))")

# The prognostic densities of water, by name, in the order of `water_densities`
water_density_names(model) = ()
water_density_names(model::MoistHydrostaticModel) =
    (AtmosphereModels.moisture_prognostic_name(model.microphysics),
     AtmosphereModels.prognostic_field_names(model.microphysics)...)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the names of the prognostic variables that the gravity waves of `model`, an `AtmosphereModel`
with `HydrostaticDynamics`, couple: the surface pressure, the horizontal velocities, the
thermodynamic density of the formulation and the densities of water.
"""
gravity_wave_names(model) =
    (:pˢ, :u, :v, thermodynamic_density_name(model.formulation), water_density_names(model)...)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the specific field that the mass flux carries in the equation of the thermodynamic density
of `formulation`: the liquid-ice potential temperature of `LiquidIcePotentialTemperatureFormulation`.
"""
flux_carried_value(formulation) = unsupported_formulation(formulation)
flux_carried_value(formulation::LiquidIcePotentialTemperatureFormulation) = formulation.potential_temperature

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the density potential temperature `θᵨ = Rᵐ T / (Rᵈ Π)` of moist `model`, the potential
temperature of the pressure-gradient force and of hydrostatic balance, with `Π` the Exner function of
the total pressure with the exponent of dry air.

The method of a formulation may compute it from its own variable; the fallback reads the temperature
and the mass fractions of the phases, which `update_state!` has diagnosed, and needs nothing of the
formulation.
"""
compute_density_potential_temperature!(θᵨ, model) =
    compute_density_potential_temperature!(θᵨ, model.formulation, model)

function compute_density_potential_temperature!(θᵨ, formulation, model)
    grid = model.grid
    dynamics = model.dynamics
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    launch!(grid.architecture, grid, :xyz, _compute_density_potential_temperature_from_temperature!,
            θᵨ, model.temperature, dynamics.exner_function, water.qᵛ, water.qˡ, water.qⁱ, model.thermodynamic_constants)
    return nothing
end

# With θˡⁱ and the exponent of dry air, θᵨ = ϑ θ (`density_potential_temperature_factor`)
function compute_density_potential_temperature!(θᵨ, formulation::LiquidIcePotentialTemperatureFormulation, model)
    grid = model.grid
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    launch!(grid.architecture, grid, :xyz, _compute_density_potential_temperature!,
            θᵨ, grid, formulation.potential_temperature, model.dynamics.exner_function,
            water.qᵛ, water.qˡ, water.qⁱ, model.thermodynamic_constants)
    return nothing
end

@kernel function _compute_density_potential_temperature_from_temperature!(θᵨ, T, Π, qᵛ, qˡ, qⁱ, constants)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        q = MoistureMassFractions(qᵛ[i, j, k], qˡ[i, j, k], qⁱ[i, j, k])
        Rᵈ = dry_air_gas_constant(constants)
        Rᵐ = mixture_gas_constant(q, constants)
        θᵨ[i, j, k] = Rᵐ * T[i, j, k] / (Rᵈ * Π[i, j, k])
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return, as `(; vapor, liquid, ice)`, the content `Λˣ` of the specific thermodynamic variable `χ` of
`formulation` per unit of water of each phase at cell `(i, j, k)`: an operation that moves the mass
fraction `δqˣ` of water alone into a cell at the temperature and the pressure of the cell, dry air
making up the mass, changes `χ` there by `- Λˣ δqˣ` and no temperature. For the liquid-ice potential
temperature `Λˡ ≈ ℒˡ / (ĉᵖ Π)`, and vapor has none.

The contents of the condensate are those of `AtmosphereModels.condensate_content`, with the opposite sign.
"""
@inline composition_content(i, j, k, grid, formulation, args...) = unsupported_formulation(formulation)

@inline function composition_content(i, j, k, grid, formulation::LiquidIcePotentialTemperatureFormulation,
                                     dynamics, constants, microphysics, microphysical_fields,
                                     specific_prognostic_moisture, temperature)
    content = AtmosphereModels.condensate_content(i, j, k, grid, formulation, dynamics, constants, microphysics,
                                                  microphysical_fields, specific_prognostic_moisture, temperature)
    χˡ, χⁱ = content.χ
    return (; vapor = zero(χˡ), liquid = - χˡ, ice = - χⁱ)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the specific thermodynamic variable of `formulation` at cell `(i, j, k)` without the content of
its condensate, `χ + Λˡ qˡ + Λⁱ qⁱ` (see `composition_content`): the variable that a spectral
filter or a diffusion may smooth where the water stays in place, without turning the imprint of the
condensate into heat.
"""
@inline filtered_thermodynamic_variable(i, j, k, grid, formulation, args...) = unsupported_formulation(formulation)

@inline function filtered_thermodynamic_variable(i, j, k, grid, formulation::LiquidIcePotentialTemperatureFormulation,
                                                 dynamics, constants, microphysics, microphysical_fields,
                                                 specific_prognostic_moisture, temperature)
    Λ = composition_content(i, j, k, grid, formulation, dynamics, constants, microphysics,
                            microphysical_fields, specific_prognostic_moisture, temperature)
    @inbounds begin
        ρ = AtmosphereModels.total_density(dynamics)[i, j, k]
        qᵛᵉ = specific_prognostic_moisture[i, j, k]
        χ = formulation.potential_temperature[i, j, k]
    end
    q = AtmosphereModels.grid_moisture_fractions(i, j, k, grid, microphysics, ρ, qᵛᵉ, microphysical_fields)
    return χ + Λ.liquid * q.liquid + Λ.ice * q.ice
end
