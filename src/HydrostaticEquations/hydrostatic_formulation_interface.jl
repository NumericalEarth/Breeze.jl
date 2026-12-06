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
#   compute_buoyancy_tangent!(tangent, formulation, microphysics, model)   the tangent of m θᵨ in X, Qˣ and pˢ
#   buoyancy_increment(i, j, k, tangent, δX, δQ, δpˢ)   its application to an increment or a tendency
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

#####
##### The tangent of the buoyancy
#####
#
# The pressure-gradient force and the hydrostatic integral of moist air are those of dry air with the
# density potential temperature θᵨ(χ, qˣ, Π) in the place of θ, so that a linear operator of the gravity
# waves of dry air acts in moist air on the increments of Θᵨ = m θᵨ. To first order about a frozen state,
#
#   δΘᵨ = a δX + Σₓ eˣ δQˣ + sᵖ δpˢ ,        a = ∂θᵨ/∂χ ,   eˣ = ∂θᵨ/∂qˣ ,
#   sᵖ = (θᵨ - a χ - Σₓ eˣ qˣ) ∂m/∂pˢ + m (∂θᵨ/∂Π) (∂Π/∂pˢ) ,
#
# with X = m χ, Qˣ = m qˣ over the prognostic densities of water, and m the mass of the layer per unit
# area, ∂m/∂pˢ = ΔB / g. Without water a = 1 and sᵖ = 0.
#
# For the liquid-ice potential temperature with the exponent of dry air,
# T = (ĉᵖ Π θ + ℒˡ₀ qˡ + ℒⁱ₀ qⁱ) / cᵖᵐ and θᵨ = Rᵐ T / (Rᵈ Π), and with the partition of the water held
#
#   a = Rᵐ ĉᵖ / (Rᵈ cᵖᵐ) ,     eˣ = θᵨ (∂ₓRᵐ / Rᵐ + ∂ₓT / T) ,     ∂θᵨ/∂Π = - (Rᵐ / Rᵈ) (ℒˡ₀ qˡ + ℒⁱ₀ qⁱ) / (cᵖᵐ Π²) ,
#   ∂ₓT = [(cᵖᵛ - cᵖᵈ) (Π θ - T) + ℒˣ₀ - (cˣ - cᵖᵛ) T] / cᵖᵐ ,     ∂ₓRᵐ = Rᵛ - Rᵈ (vapor), - Rᵈ (liquid, ice) .
#
# In clear air eᵛ = (Rᵛ / Rᵈ - 1) θ, the buoyancy of vapor. The condensate has
# eˡ = a Λˡ - θᵨ Rᵈ / Rᵐ with Λˡ its content of `composition_content`: condensate that arrives at the
# temperature of the cell takes - Λˡ per unit out of χ, and what is left is its loading.
#
# The moisture density of a scheme takes the sensitivities of the phases that a change of it takes at
# fixed temperature (`prognostic_moisture_phase_fractions`), and its other densities of water those of
# their phase (`condensate_liquid_fraction`).

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the fields `(; a, e, sᵖ)` of the tangent of the buoyancy of moist `model` (see
`compute_buoyancy_tangent!`), with one field of `e` for each of `water_density_names(model)`.
"""
function buoyancy_tangent_fields(model)
    grid = model.grid
    return (; a = CenterField(grid), e = map(name -> CenterField(grid), water_density_names(model)), sᵖ = CenterField(grid))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the `tangent = (; a, e, sᵖ)` of the buoyancy `Θᵨ = m θᵨ` of the layers of moist `model` at its
current state, which `update_state!` has diagnosed: `δΘᵨ = a δX + Σₓ eˣ δQˣ + sᵖ δpˢ` for increments of
the thermodynamic variable `X = m χ` and of the water `Qˣ = m qˣ` as masses per unit area, and of the
surface pressure. `e` holds one field for each of `water_density_names(model)`.

The partition of the water between its phases is held, as the scheme carries it.
"""
compute_buoyancy_tangent!(tangent, formulation, microphysics, model) = unsupported_formulation(formulation)

function compute_buoyancy_tangent!(tangent, formulation::LiquidIcePotentialTemperatureFormulation, microphysics, model)
    grid = model.grid
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    water = hydrostatic_water_fields(microphysics, model.microphysical_fields)
    condensate_names = AtmosphereModels.prognostic_field_names(microphysics)
    liquid_fractions = map(name -> AtmosphereModels.condensate_liquid_fraction(microphysics, Val(name)), condensate_names)
    condensates = map(name -> model.microphysical_fields[name], condensate_names)

    state = (; χ = formulation.potential_temperature, T = model.temperature,
               Π = dynamics.exner_function, Πᶠ = dynamics.interface_exner_function,
               ρ = dynamics.density, qᵛ = water.qᵛ, qˡ = water.qˡ, qⁱ = water.qⁱ,
               ρqᵐ = model.moisture_density, condensates, liquid_fractions,
               A = dynamics.pressure_coefficient, B = dynamics.surface_pressure_coefficient,
               pˢ = dynamics.surface_pressure,
               microphysics, microphysical_fields = model.microphysical_fields)

    launch!(grid.architecture, grid, :xyz, _compute_buoyancy_tangent!, tangent.a, tangent.e, tangent.sᵖ, grid,
            state, constants, constants.gravitational_acceleration)

    return nothing
end

# The sensitivities of θᵨ with the partition held, (; a, vapor, liquid, ice, exner): to χ, to the mass
# fraction of each phase, dry air making up the mass, and to Π
@inline function held_partition_sensitivities(χ, T, Π, q, constants)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity
    cˡ = constants.liquid.heat_capacity
    cⁱ = constants.ice.heat_capacity
    ℒˡ₀ = absolute_zero_latent_heat(constants, constants.liquid)
    ℒⁱ₀ = absolute_zero_latent_heat(constants, constants.ice)

    Rᵐ = mixture_gas_constant(q, constants)
    cᵖᵐ = mixture_heat_capacity(q, constants)
    ĉᵖ = vapor_equivalent_heat_capacity(q, constants)
    ℒq = condensate_latent_energy(q, constants)
    θᵨ = Rᵐ * T / (Rᵈ * Π)

    # At fixed χ and Π, with ĉᵖ Π χ = cᵖᵐ T - ℒq
    ∂T∂χ = ĉᵖ * Π / cᵖᵐ
    ∂T∂Π = ĉᵖ * χ / cᵖᵐ
    ∂T∂qᵛ = (cᵖᵛ - cᵖᵈ) * (Π * χ - T) / cᵖᵐ
    ∂T∂qˡ = ∂T∂qᵛ + (ℒˡ₀ - (cˡ - cᵖᵛ) * T) / cᵖᵐ
    ∂T∂qⁱ = ∂T∂qᵛ + (ℒⁱ₀ - (cⁱ - cᵖᵛ) * T) / cᵖᵐ

    a = Rᵐ / Rᵈ * (ĉᵖ / cᵖᵐ)
    vapor = θᵨ * ((Rᵛ - Rᵈ) / Rᵐ + ∂T∂qᵛ / T)
    liquid = θᵨ * (- Rᵈ / Rᵐ + ∂T∂qˡ / T)
    ice = θᵨ * (- Rᵈ / Rᵐ + ∂T∂qⁱ / T)
    exner = - Rᵐ / Rᵈ * ℒq / (cᵖᵐ * Π^2)

    return (; θᵨ, a, vapor, liquid, ice, exner, ∂T∂χ, ∂T∂Π, ∂T∂qᵛ, ∂T∂qˡ, ∂T∂qⁱ)
end

# The sensitivities (; a, moisture, liquid, ice, exner) of θᵨ to χ, to the mass fraction of the moisture
# density of the scheme, to those of its other liquid and ice, and to Π
@inline function buoyancy_sensitivities(i, j, k, grid, s, constants)
    @inbounds begin
        χ = s.χ[i, j, k]
        T = s.T[i, j, k]
        Π = s.Π[i, j, k]
        q = MoistureMassFractions(s.qᵛ[i, j, k], s.qˡ[i, j, k], s.qⁱ[i, j, k])
    end

    # Before `set!` the state is zero: there the tangent is that of dry air
    unset = (T == 0) | (Π == 0)
    T = ifelse(unset, one(T), T)
    Π = ifelse(unset, one(Π), Π)

    held = held_partition_sensitivities(χ, T, Π, q, constants)
    fᵛ, fˡ, fⁱ = AtmosphereModels.prognostic_moisture_phase_fractions(i, j, k, grid, s.microphysics, s.microphysical_fields, q)
    moisture = fᵛ * held.vapor + fˡ * held.liquid + fⁱ * held.ice

    return (; held.θᵨ, held.a, moisture, held.liquid, held.ice, held.exner)
end

@inline write_condensate_sensitivities!(i, j, k, ::Tuple{}, ::Tuple{}, ::Tuple{}, ρ, liquid, ice) = zero(ρ)

# Write eˣ of the densities of water after the moisture density, and return Σₓ eˣ qˣ over them
@inline function write_condensate_sensitivities!(i, j, k, e::Tuple, liquid_fractions::Tuple, condensates::Tuple, ρ, liquid, ice)
    f = first(liquid_fractions)
    eˣ = f * liquid + (1 - f) * ice
    @inbounds begin
        first(e)[i, j, k] = eˣ
        qˣ = first(condensates)[i, j, k] / ρ
    end
    return eˣ * qˣ + write_condensate_sensitivities!(i, j, k, Base.tail(e), Base.tail(liquid_fractions),
                                                     Base.tail(condensates), ρ, liquid, ice)
end

@kernel function _compute_buoyancy_tangent!(a, e, sᵖ, grid, s, constants, g)
    i, j, k = @index(Global, NTuple)

    ∂θᵨ = buoyancy_sensitivities(i, j, k, grid, s, constants)

    @inbounds begin
        ρ = s.ρ[i, j, k]
        ρ̂ = ifelse(ρ == 0, one(ρ), ρ)
        χ = s.χ[i, j, k]
        qᵐ = s.ρqᵐ[i, j, k] / ρ̂

        a[i, j, k] = ∂θᵨ.a
        first(e)[i, j, k] = ∂θᵨ.moisture
        Σeq = ∂θᵨ.moisture * qᵐ +
              write_condensate_sensitivities!(i, j, k, Base.tail(e), s.liquid_fractions, s.condensates, ρ̂, ∂θᵨ.liquid, ∂θᵨ.ice)

        # ∂Π/∂pˢ of the layer, as `_compute_exner_function_derivatives!`
        Δp = layer_pressure_thickness(i, j, k, s.A, s.B, s.pˢ)
        ΔB = s.B[i, j, k] - s.B[i, j, k+1]
        ∂Π∂pˢ = (s.B[i, j, k] * s.Πᶠ[i, j, k] - s.B[i, j, k+1] * s.Πᶠ[i, j, k+1] - ΔB * s.Π[i, j, k]) / Δp

        sᵖ[i, j, k] = ((∂θᵨ.θᵨ - ∂θᵨ.a * χ - Σeq) * ΔB + Δp * ∂θᵨ.exner * ∂Π∂pˢ) / g
    end
end

@inline water_increment(i, j, k, ::Tuple{}, ::Tuple{}) = 0
@inline water_increment(i, j, k, e::Tuple, δQ::Tuple) =
    @inbounds first(e)[i, j, k] * first(δQ)[i, j, k] + water_increment(i, j, k, Base.tail(e), Base.tail(δQ))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the increment `δΘᵨ = a δX + Σₓ eˣ δQˣ + sᵖ δpˢ` of the buoyancy of cell `(i, j, k)` for the
increments, or the tendencies, `δX` of the thermodynamic variable, `δQ` of the water (a tuple in the
order of `water_density_names`) and `δpˢ` of the surface pressure, with the `tangent` of
`compute_buoyancy_tangent!`.
"""
@inline buoyancy_increment(i, j, k, tangent, δX, δQ, δpˢ) =
    @inbounds tangent.a[i, j, k] * δX[i, j, k] + water_increment(i, j, k, tangent.e, δQ) + tangent.sᵖ[i, j, k] * δpˢ[i, j, 1]
