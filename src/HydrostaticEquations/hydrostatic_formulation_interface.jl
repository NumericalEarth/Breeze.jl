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
#   compute_water_density_content!(Λ, model, n)     Λ of the n-th prognostic density of water, in every cell
#   compute_water_density_buoyancy_content!(Λ, formulation, microphysics, model, n)   Λᵇ: X per unit of that water moved at fixed θᵨ
#   compute_filter_tangent!(a, Λq, formulation, microphysics, model)   what a filter of θᵨ at fixed water needs
#
# Each has a method for `LiquidIcePotentialTemperatureFormulation`. The other formulations are
# dispatch targets: their methods throw until they are written.

unsupported_formulation(formulation) = unsupported_by_hydrostatic_dynamics("the $(summary(formulation))")

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the names of the prognostic variables that the gravity waves of `model`, an `AtmosphereModel`
with `HydrostaticDynamics`, couple: the surface pressure, the horizontal velocities, the
thermodynamic density of the formulation and the densities of water, which are the moisture density
and the condensate masses of the microphysics scheme (`AtmosphereModels.moisture_forcing_names`).
"""
gravity_wave_names(model) = (:pˢ, :u, :v, thermodynamic_density_name(model.formulation))
gravity_wave_names(model::MoistHydrostaticModel) =
    (:pˢ, :u, :v, thermodynamic_density_name(model.formulation), AtmosphereModels.moisture_forcing_names(model.microphysics)...)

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
compute_density_potential_temperature!(θᵨ, model; changed = nothing, generation = nothing) =
    compute_density_potential_temperature!(θᵨ, model.formulation, model, changed, generation)

compute_density_potential_temperature!(θᵨ, formulation, model) =
    compute_density_potential_temperature!(θᵨ, formulation, model, nothing, nothing)

# With `changed` and `generation`, only for a state that changed in that check (`check_diagnosed_state!`)
function compute_density_potential_temperature!(θᵨ, formulation, model, changed, generation)
    grid = model.grid
    dynamics = model.dynamics
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    launch!(grid.architecture, grid, :xyz, _compute_density_potential_temperature_from_temperature!,
            changed, generation,
            θᵨ, model.temperature, dynamics.exner_function, water.qᵛ, water.qˡ, water.qⁱ, model.thermodynamic_constants)
    return nothing
end

# With θˡⁱ and the exponent of dry air, θᵨ = ϑ θ (`density_potential_temperature_factor`)
function compute_density_potential_temperature!(θᵨ, formulation::LiquidIcePotentialTemperatureFormulation, model, changed, generation)
    grid = model.grid
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    launch!(grid.architecture, grid, :xyz, _compute_density_potential_temperature!,
            changed, generation,
            θᵨ, grid, formulation.potential_temperature, model.dynamics.exner_function,
            water.qᵛ, water.qˡ, water.qⁱ, model.thermodynamic_constants)
    return nothing
end

@kernel function _compute_density_potential_temperature_from_temperature!(changed, generation, θᵨ, T, Π, qᵛ, qˡ, qⁱ, constants)
    i, j, k = @index(Global, NTuple)
    state_changed(changed, generation) &&
        compute_cell_density_potential_temperature_from_temperature!(i, j, k, θᵨ, T, Π, qᵛ, qˡ, qⁱ, constants)
end

@inline function compute_cell_density_potential_temperature_from_temperature!(i, j, k, θᵨ, T, Π, qᵛ, qˡ, qⁱ, constants)
    @inbounds begin
        q = MoistureMassFractions(qᵛ[i, j, k], qˡ[i, j, k], qⁱ[i, j, k])
        Rᵈ = dry_air_gas_constant(constants)
        Rᵐ = mixture_gas_constant(q, constants)
        θᵨ[i, j, k] = Rᵐ * T[i, j, k] / (Rᵈ * Π[i, j, k])
    end
    return nothing
end

# The density potential temperature of one cell, as `compute_density_potential_temperature!(θᵨ, model)`
# computes it (`CellDensityPotentialTemperature`)
cell_density_potential_temperature(θᵨ, model) = cell_density_potential_temperature(θᵨ, model.formulation, model)

function cell_density_potential_temperature(θᵨ, formulation, model)
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    return from_temperature(θᵨ, model.temperature, model.dynamics.exner_function, water.qᵛ, water.qˡ, water.qⁱ,
                            model.thermodynamic_constants)
end

function cell_density_potential_temperature(θᵨ, formulation::LiquidIcePotentialTemperatureFormulation, model)
    water = hydrostatic_water_fields(model.microphysics, model.microphysical_fields)
    return from_potential_temperature(θᵨ, formulation.potential_temperature, model.dynamics.exner_function,
                                      water.qᵛ, water.qˡ, water.qⁱ, model.thermodynamic_constants)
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

# The contents of the prognostic densities of water, in the order of `water_densities`: the moisture
# density of the scheme carries the content of the phases that a change of it takes at fixed temperature
# (`prognostic_moisture_phase_fractions`: vapor in clear air, cloud condensate in the cloudy cells of a
# scheme that adjusts to saturation), and every other density that of its phase.
@inline function water_density_contents(i, j, k, grid, formulation, dynamics, constants, microphysics, microphysical_fields,
                                        specific_prognostic_moisture, temperature, liquid_fractions)
    Λ = composition_content(i, j, k, grid, formulation, dynamics, constants, microphysics,
                            microphysical_fields, specific_prognostic_moisture, temperature)
    @inbounds begin
        ρ = AtmosphereModels.total_density(dynamics)[i, j, k]
        qᵛᵉ = specific_prognostic_moisture[i, j, k]
    end
    q = AtmosphereModels.grid_moisture_fractions(i, j, k, grid, microphysics, ρ, qᵛᵉ, microphysical_fields)
    fᵛ, fˡ, fⁱ = AtmosphereModels.prognostic_moisture_phase_fractions(i, j, k, grid, microphysics, microphysical_fields, q)
    moisture = fᵛ * Λ.vapor + fˡ * Λ.liquid + fⁱ * Λ.ice
    return (moisture, map(f -> f * Λ.liquid + (1 - f) * Λ.ice, liquid_fractions)...)
end

# What the kernels of the contents read of the model, held as the model and adapted part by part (as
# `AtmosphereModels.ScalarTendencyArguments`): their tuple holds the model's large immutable parts by
# value, which building it on the host copied to the heap at every launch
struct WaterContentArguments{M}
    model :: M
end

# The liquid fraction of each condensate. The names are in the type, so each `Val(name)` is a constant: a map
# of a closure over the names left `condensate_liquid_fraction` to runtime dispatch, and the tuple of the
# fractions not inferred, nor then the arguments of the kernels that hold it, nor their `launch!`
@generated function condensate_liquid_fractions(microphysics, ::Val{names}) where names
    return Expr(:tuple, (:(AtmosphereModels.condensate_liquid_fraction(microphysics, $(Val(name)))) for name in names)...)
end

water_content_arguments(model) = WaterContentArguments(model)

function water_content_arguments(model, f::F) where F
    microphysics = model.microphysics
    condensate_names = AtmosphereModels.condensate_field_names(microphysics)
    liquid_fractions = condensate_liquid_fractions(microphysics, Val(condensate_names))
    return (f(model.formulation), f(model.dynamics), f(model.thermodynamic_constants), f(microphysics), f(model.microphysical_fields),
            f(AtmosphereModels.specific_prognostic_moisture(model)), f(model.temperature), f(liquid_fractions))
end

Adapt.adapt_structure(to, a::WaterContentArguments) = water_content_arguments(a.model, AtmosphereModels.ArgumentAdaptor(to))

# A state that has not been diagnosed (a temperature of zero) has no content
@inline finite_or_zero(Λ) = ifelse(isfinite(Λ), Λ, zero(Λ))

@kernel function _compute_water_density_content!(Λ, n, grid, arguments)
    i, j, k = @index(Global, NTuple)
    contents = water_density_contents(i, j, k, grid, arguments...)
    @inbounds Λ[i, j, k] = finite_or_zero(contents[n])
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute, in every cell, the content `Λ` of the specific thermodynamic variable per unit of the `n`-th
prognostic density of water of moist `model`, in the order of `water_densities(model)` (see
`composition_content`), from the temperature and the partition of the water that `update_state!` has
diagnosed. An operation that moves the mass `f` of that water alone out of a cell and into another
adds `Λ f` to the thermodynamic variable `X` of the cell it leaves and takes it from the cell it enters,
so that it moves water at the temperature of the cell it leaves and not heat.
"""
function compute_water_density_content!(Λ, model, n)
    grid = model.grid
    launch!(grid.architecture, grid, :xyz, _compute_water_density_content!, Λ, n, grid, water_content_arguments(model))
    return nothing
end

@inline carried_content(i, j, k, ::Tuple{}, ::Tuple{}, ρ) = zero(ρ)
@inline carried_content(i, j, k, contents::Tuple, densities::Tuple, ρ) =
    @inbounds first(contents) * first(densities)[i, j, k] / ρ + carried_content(i, j, k, Base.tail(contents), Base.tail(densities), ρ)

# The content that keeps the buoyancy: water that leaves a cell with Λᵇ of the thermodynamic variable per unit
# of water, Λᵇ = eˣ / a of the tangent of `compute_buoyancy_tangent!`, leaves θᵨ of the cell where it was, to
# first order, and so does the cell that takes it. It is the content of `compute_water_density_content!`
# less what the loading and the virtual effect of that water weigh in θᵨ.
@kernel function _compute_water_density_buoyancy_content!(Λ, n, grid, s, constants)
    i, j, k = @index(Global, NTuple)
    ∂θᵨ = buoyancy_sensitivities(i, j, k, grid, s, constants)
    e = (∂θᵨ.moisture, map(f -> f * ∂θᵨ.liquid + (1 - f) * ∂θᵨ.ice, s.liquid_fractions)...)
    @inbounds Λ[i, j, k] = finite_or_zero(e[n] / ∂θᵨ.a)
end

compute_water_density_buoyancy_content!(Λ, formulation, microphysics, model, n, equilibrium...) = unsupported_formulation(formulation)

function compute_water_density_buoyancy_content!(Λ, formulation::LiquidIcePotentialTemperatureFormulation, microphysics, model, n,
                                                 equilibrium = AtmosphereModels.saturation_adjusted_equilibrium(microphysics))
    grid = model.grid
    state = buoyancy_tangent_state(formulation, microphysics, model, equilibrium)
    launch!(grid.architecture, grid, :xyz, _compute_water_density_buoyancy_content!, Λ, n, grid, state,
            model.thermodynamic_constants)
    return nothing
end

@kernel function _compute_filter_tangent!(a, Λq, grid, s, densities, arguments, constants)
    i, j, k = @index(Global, NTuple)
    ∂θᵨ = buoyancy_sensitivities(i, j, k, grid, s, constants)
    contents = water_density_contents(i, j, k, grid, arguments...)
    @inbounds begin
        ρ = s.ρ[i, j, k]
        a[i, j, k] = ∂θᵨ.a
        Λq[i, j, k] = finite_or_zero(carried_content(i, j, k, contents, densities, ifelse(ρ == 0, one(ρ), ρ)))
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute what the end-of-step filter of a hydrostatic core needs of moist `model` at its current
state, which has been diagnosed: `a = ∂θᵨ/∂χ`, the sensitivity of the density potential temperature to
the specific thermodynamic variable at fixed water and pressure, and `Λq = Σₓ Λˣ qˣ`, the content of the
thermodynamic variable that the prognostic water carries (see `compute_water_density_content!`).

The filter smooths the density potential temperature `θᵨ`, which is what the pressure-gradient force
reads, and leaves the water as it is: the thermodynamic variable takes `δχ = δθᵨ / a`, the tangent of
`compute_buoyancy_tangent!` at fixed water. A jump of `χ` that a jump of the water compensates in `θᵨ`
(the virtual effect of vapor, the loading and the latent content of condensate) is then left alone
with its water, where a filter of `χ` itself would turn it into buoyancy. `a` is taken along the adjusted
partition in the cloudy cells of a scheme that adjusts to the phase `equilibrium`, as the diagnosis does.
"""
compute_filter_tangent!(a, Λq, formulation, microphysics, model, equilibrium...) = unsupported_formulation(formulation)

function compute_filter_tangent!(a, Λq, formulation::LiquidIcePotentialTemperatureFormulation, microphysics, model,
                                 equilibrium = AtmosphereModels.saturation_adjusted_equilibrium(microphysics))
    grid = model.grid
    constants = model.thermodynamic_constants
    state = buoyancy_tangent_state(formulation, microphysics, model, equilibrium)
    launch!(grid.architecture, grid, :xyz, _compute_filter_tangent!, a, Λq, grid, state, water_densities(model),
            water_content_arguments(model), constants)
    return nothing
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
#
# Where the scheme adjusts the partition of its moisture to saturation (`saturation_adjusted_equilibrium`)
# and the cell holds cloud, the model diagnoses θᵨ on the adjusted partition, and the tangent is taken
# along it (as NumericalEarth/Breeze.jl#1264 does for the pressure of the compressible core). There
# qᵛ = q⁺(T, p, qᵗ), the cloud condensate is qᶜ = qᵉ - q⁺, a fraction λ(T) of it liquid, and the
# temperature solves T = Tʰ(χ, q(T), Π), with Tʰ the temperature of a held partition. With ∂ₓTʰ the
# derivatives at the held partition, ∂ᶜTʰ = λ ∂ˡTʰ + (1 - λ) ∂ⁱTʰ, and
#
#   ζ = 1 / (1 + γ) ,     γ = (∂ᶜTʰ - ∂ᵛTʰ) ∂q⁺/∂T - (∂ˡTʰ - ∂ⁱTʰ) qᶜ dλ/dT     (γ ≈ (ℒ / cᵖᵐ) ∂q⁺/∂T) ,
#
# a change of a variable y at the adjusted partition changes the temperature by ζ times what it changes
# it by at the temperature held, where the water it brings goes to the condensate but for the change of
# q⁺ with qᵗ or p:
#
#   dT/dχ = ζ ∂Tʰ/∂χ ,     dT/dqᵉ = ζ [∂ᶜTʰ - (∂ᶜTʰ - ∂ᵛTʰ) ∂q⁺/∂qᵗ] ,     dT/dΠ = ζ [∂Tʰ/∂Π - (∂ᶜTʰ - ∂ᵛTʰ) ∂q⁺/∂Π] ,
#   dθᵨ/dy = θᵨ [(Rᵛ dqᵛ/dy - Rᵈ dqᵗ/dy) / Rᵐ + (dT/dy) / T] - (θᵨ / Π) δ(y, Π) ,     dqᵛ/dy = (∂q⁺/∂T) dT/dy + ∂q⁺/∂y .
#
# Warming evaporates cloud, which takes most of the heat: ζ is about 1/3 at 290 K and 1000 hPa, and a is smaller than
# with the partition held by that much. The rain and the snow of such a scheme are held as they are, but
# their sensitivities are those at the adjusted partition of the cloud too. ∂q⁺/∂T, ∂q⁺/∂p, ∂q⁺/∂qᵗ and
# dλ/dT are centered differences of the saturation specific humidity and of the liquid fraction that
# the adjustment itself uses, so that they follow its phase equilibrium and saturation vapor pressure.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the fields `(; a, e, sᵖ)` of the tangent of the buoyancy of moist `model` (see
`compute_buoyancy_tangent!`), with one field of `e` for each of `water_densities(model)`.
"""
function buoyancy_tangent_fields(model)
    grid = model.grid
    return (; a = CenterField(grid), e = map(ρq -> CenterField(grid), water_densities(model)), sᵖ = CenterField(grid))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the `tangent = (; a, e, sᵖ)` of the buoyancy `Θᵨ = m θᵨ` of the layers of moist `model` at its
current state, which `update_state!` has diagnosed: `δΘᵨ = a δX + Σₓ eˣ δQˣ + sᵖ δpˢ` for increments of
the thermodynamic variable `X = m χ` and of the water `Qˣ = m qˣ` as masses per unit area, and of the
surface pressure. `e` holds one field for each of `water_densities(model)`.

The partition of the water between its phases is held, as the scheme carries it, except in the cloudy
cells of a scheme that adjusts the partition of its moisture to the phase `equilibrium`, where the tangent
is that of the adjusted partition. With `equilibrium = nothing` the partition is held everywhere.
"""
compute_buoyancy_tangent!(tangent, formulation, microphysics, model, equilibrium...) = unsupported_formulation(formulation)

function compute_buoyancy_tangent!(tangent, formulation::LiquidIcePotentialTemperatureFormulation, microphysics, model,
                                   equilibrium = AtmosphereModels.saturation_adjusted_equilibrium(microphysics))
    grid = model.grid
    constants = model.thermodynamic_constants
    state = buoyancy_tangent_state(formulation, microphysics, model, equilibrium)

    launch!(grid.architecture, grid, :xyz, _compute_buoyancy_tangent!, tangent.a, tangent.e, tangent.sᵖ, grid,
            state, constants, constants.gravitational_acceleration)

    return nothing
end

# What the kernels of the tangent read of the model
function buoyancy_tangent_state(formulation::LiquidIcePotentialTemperatureFormulation, microphysics, model, equilibrium)
    dynamics = model.dynamics
    constants = model.thermodynamic_constants
    water = hydrostatic_water_fields(microphysics, model.microphysical_fields)
    condensate_names = AtmosphereModels.condensate_field_names(microphysics)
    liquid_fractions = condensate_liquid_fractions(microphysics, Val(condensate_names))
    condensates = Tuple(NamedTuple{condensate_names}(model.microphysical_fields)) # selected at compile time

    return (; χ = formulation.potential_temperature, T = model.temperature,
              Π = dynamics.exner_function, Πᶠ = dynamics.interface_exner_function,
              ρ = dynamics.density, qᵛ = water.qᵛ, qˡ = water.qˡ, qⁱ = water.qⁱ,
              ρqᵐ = model.moisture_density, condensates, liquid_fractions,
              A = dynamics.pressure_coefficient, B = dynamics.surface_pressure_coefficient,
              pˢ = dynamics.surface_pressure, p = dynamics.pressure,
              κ = dry_air_gas_constant(constants) / constants.dry_air.heat_capacity,
              microphysics, equilibrium, microphysical_fields = model.microphysical_fields)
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
    held_partition = (; held.θᵨ, held.a, moisture, held.liquid, held.ice, held.exner)

    # The cell holds cloud where the moisture of the scheme changes no vapor at fixed temperature: the
    # cloud is then the moisture that is not vapor, and fˡ its liquid fraction
    @inbounds begin
        ρ = s.ρ[i, j, k]
        qᵉ = s.ρqᵐ[i, j, k] / ifelse(ρ == 0, one(ρ), ρ)
        p = s.p[i, j, k]
    end
    cloudy = fᵛ == 0
    qᶜ = max(0, qᵉ - q.vapor)

    return adjusted_partition_sensitivities(s.equilibrium, held_partition, held, cloudy, fˡ, qᶜ, T, Π, p, q, s.κ, constants)
end

@inline equilibrium_liquid_fraction(equilibrium, T) = surface_liquid_fraction(Thermodynamics.equilibrated_surface(equilibrium, T))
@inline surface_liquid_fraction(::Thermodynamics.PlanarLiquidSurface) = true
@inline surface_liquid_fraction(::Thermodynamics.PlanarIceSurface) = false
@inline surface_liquid_fraction(surface::Thermodynamics.PlanarMixedPhaseSurface) = surface.liquid_fraction

@inline adjusted_partition_sensitivities(::Nothing, held_partition, args...) = held_partition

@inline function adjusted_partition_sensitivities(equilibrium, held_partition, held, cloudy, λ, qᶜ, T, Π, p, q, κ, constants)
    FT = typeof(T)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    Rᵐ = mixture_gas_constant(q, constants)
    θᵨ = held.θᵨ
    qᵗ = q.vapor + q.liquid + q.ice

    # The saturation specific humidity and the liquid fraction of the adjustment, and their derivatives
    δT = convert(FT, 1) / 8
    δp = p / 256
    δq = convert(FT, 1) / 64
    safe_δp = ifelse(δp == 0, one(δp), δp)
    q⁺ᵀ⁺ = Thermodynamics.adjustment_saturation_specific_humidity(T + δT, p, qᵗ, constants, equilibrium)
    q⁺ᵀ⁻ = Thermodynamics.adjustment_saturation_specific_humidity(T - δT, p, qᵗ, constants, equilibrium)
    q⁺ᵖ⁺ = Thermodynamics.adjustment_saturation_specific_humidity(T, p + δp, qᵗ, constants, equilibrium)
    q⁺ᵖ⁻ = Thermodynamics.adjustment_saturation_specific_humidity(T, p - δp, qᵗ, constants, equilibrium)
    q⁺ᵗ⁺ = Thermodynamics.adjustment_saturation_specific_humidity(T, p, qᵗ + δq, constants, equilibrium)
    q⁺ᵗ⁻ = Thermodynamics.adjustment_saturation_specific_humidity(T, p, qᵗ - δq, constants, equilibrium)
    ∂q⁺∂T = (q⁺ᵀ⁺ - q⁺ᵀ⁻) / 2δT
    ∂q⁺∂qᵗ = (q⁺ᵗ⁺ - q⁺ᵗ⁻) / 2δq
    ∂q⁺∂Π = (q⁺ᵖ⁺ - q⁺ᵖ⁻) / 2safe_δp * p / (κ * Π)
    ∂λ∂T = (equilibrium_liquid_fraction(equilibrium, T + δT) - equilibrium_liquid_fraction(equilibrium, T - δT)) / 2δT

    # The temperature along the adjusted partition
    ∂ᶜT = λ * held.∂T∂qˡ + (1 - λ) * held.∂T∂qⁱ
    ∂ᶜᵛT = ∂ᶜT - held.∂T∂qᵛ
    γ = ∂ᶜᵛT * ∂q⁺∂T - (held.∂T∂qˡ - held.∂T∂qⁱ) * qᶜ * ∂λ∂T
    ζ = 1 / (1 + γ)
    dTdχ = ζ * held.∂T∂χ
    dTdqᵉ = ζ * (∂ᶜT - ∂ᶜᵛT * ∂q⁺∂qᵗ)
    dTdqˡ = ζ * (held.∂T∂qˡ - ∂ᶜᵛT * ∂q⁺∂qᵗ)
    dTdqⁱ = ζ * (held.∂T∂qⁱ - ∂ᶜᵛT * ∂q⁺∂qᵗ)
    dTdΠ = ζ * (held.∂T∂Π - ∂ᶜᵛT * ∂q⁺∂Π)

    # θᵨ = Rᵐ T / (Rᵈ Π) with Rᵐ = (1 - qᵗ) Rᵈ + qᵛ Rᵛ and qᵛ = q⁺(T, p, qᵗ)
    a = θᵨ * (Rᵛ * ∂q⁺∂T * dTdχ / Rᵐ + dTdχ / T)
    moisture = θᵨ * ((Rᵛ * (∂q⁺∂T * dTdqᵉ + ∂q⁺∂qᵗ) - Rᵈ) / Rᵐ + dTdqᵉ / T)
    liquid = θᵨ * ((Rᵛ * (∂q⁺∂T * dTdqˡ + ∂q⁺∂qᵗ) - Rᵈ) / Rᵐ + dTdqˡ / T)
    ice = θᵨ * ((Rᵛ * (∂q⁺∂T * dTdqⁱ + ∂q⁺∂qᵗ) - Rᵈ) / Rᵐ + dTdqⁱ / T)
    exner = θᵨ * (Rᵛ * (∂q⁺∂T * dTdΠ + ∂q⁺∂Π) / Rᵐ + dTdΠ / T - 1 / Π)

    return (; θᵨ,
              a = ifelse(cloudy, a, held_partition.a),
              moisture = ifelse(cloudy, moisture, held_partition.moisture),
              liquid = ifelse(cloudy, liquid, held_partition.liquid),
              ice = ifelse(cloudy, ice, held_partition.ice),
              exner = ifelse(cloudy, exner, held_partition.exner))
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
order of `water_densities`) and `δpˢ` of the surface pressure, with the `tangent` of
`compute_buoyancy_tangent!`.
"""
@inline buoyancy_increment(i, j, k, tangent, δX, δQ, δpˢ) =
    @inbounds tangent.a[i, j, k] * δX[i, j, k] + water_increment(i, j, k, tangent.e, δQ) + tangent.sᵖ[i, j, k] * δpˢ[i, j, 1]
