#####
##### P3 Process Rates
#####
##### Microphysical process rate calculations for the P3 scheme.
##### All rate functions take the P3 scheme as first positional argument
##### to access parameters. No keyword arguments (GPU compatibility).
#####
##### Notation follows docs/src/appendix/notation.md
#####

#####
##### Utility functions
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute proportional rescaling factor for sink rates so that
`total_sink × sink_timescale` does not exceed `available_mass`.

Returns 1 when sinks are within budget, or `available_mass / (total_sink × sink_timescale)`
when they exceed it, however small the demand. A negative `available_mass` counts as none.
The denominator is never below `available_mass` or `√floatmin`, so neither the factor nor its
derivative overflows in the branch `ifelse` discards.
GPU-compatible: uses `ifelse` instead of branching.
"""
@inline function sink_limiting_factor(total_sink, available_mass, sink_timescale, arithmetic = IEEEArithmetic())
    FT = typeof(available_mass)
    projected = total_sink * sink_timescale
    available = max(0, available_mass)
    return @withmath arithmetic ifelse(projected > available,
                                       available / max(projected, available, sqrt(floatmin(FT))),
                                       one(FT))
end

@inline function p3_ice_saturation_specific_humidity(T, ρᵗʰ, constants, freezing_temperature, qᵛ⁺ˡ)
    qᵛ⁺ⁱ = saturation_specific_humidity(T, ρᵗʰ, constants, PlanarIceSurface())
    return ifelse(T >= freezing_temperature, qᵛ⁺ˡ, qᵛ⁺ⁱ)
end

@inline function p3_ice_saturation_specific_humidity(T, ρᵗʰ, constants, freezing_temperature)
    qᵛ⁺ˡ = saturation_specific_humidity(T, ρᵗʰ, constants, PlanarLiquidSurface())
    return p3_ice_saturation_specific_humidity(T, ρᵗʰ, constants, freezing_temperature, qᵛ⁺ˡ)
end

# Selecting the phase before evaluating the saturation vapor pressure evaluates one
# exponential instead of two; the arithmetic is that of
# `adjustment_saturation_specific_humidity`, so the result is the same as selecting
# between the two evaluated humidities.
@inline function p3_adjustment_ice_saturation_specific_humidity(T, P, qᵗ, constants, freezing_temperature,
                                                                arithmetic = IEEEArithmetic())
    pᵛ⁺ = phase_saturation_vapor_pressure(T, constants, T >= freezing_temperature, arithmetic)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    ϵᵈᵛ = @withmath arithmetic Rᵈ / Rᵛ
    return @withmath arithmetic ϵᵈᵛ * (1 - qᵗ) * pᵛ⁺ / (P - pᵛ⁺)
end

# Saturation vapor pressure over liquid (`liquid = true`) or ice. Generic formulas
# evaluate both and select; Tetens selects its coefficients and evaluates once.
@inline phase_saturation_vapor_pressure(T, constants, liquid, arithmetic = IEEEArithmetic()) =
    ifelse(liquid, saturation_vapor_pressure(T, constants, PlanarLiquidSurface()),
                   saturation_vapor_pressure(T, constants, PlanarIceSurface()))

@inline function phase_saturation_vapor_pressure(T, constants::TetensFormulaThermodynamicConstants, liquid,
                                                 arithmetic = IEEEArithmetic())
    tf = constants.saturation_vapor_pressure
    pᵛ⁺ᵣ = tf.reference_saturation_vapor_pressure
    a = ifelse(liquid, tf.liquid_coefficient, tf.ice_coefficient)
    Tᵣ = tf.reference_temperature
    δT = ifelse(liquid, tf.liquid_temperature_offset, tf.ice_temperature_offset)
    return @withmath arithmetic pᵛ⁺ᵣ * exp(a * (T - Tᵣ) / (T - δT))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Cap vapor sinks and sources against the moist-adiabatic saturation-adjustment
budget.

Defining the liquid saturation-adjustment increment `δqˡ = (qᵛ - qᵛ⁺ˡ + Aˡ τ) / ξˡ` with
the moist-static feedback factor `ξˡ = 1 + ℒˡ (∂qᵛ⁺ˡ/∂T) / cᵖᵈ`, where
`Aˡ = -∂ₜqᵛ⁺ˡ` is the external forcing (see `external_vapor_excess_forcing`) and
`τ = sink_timescale`, the sink limiting timescale of the process rates (not the time step):

- Liquid-phase condensation sinks (`condensation > 0`, `ccn_activation_mass`, `rain_condensation`,
  `coating_condensation`) cannot exceed `max(0, δqˡ)`.
- Liquid-phase evaporation sources (`condensation < 0`, `rain_evaporation`, `coating_evaporation`)
  cannot exceed `max(0, -δqˡ)`.

Ice-phase deposition and nucleation sinks (`deposition > 0`, `nucleation_mass`) are limited by the vapor the
rescaled liquid tendencies leave, so that it stays non-negative; sublimation (`deposition < 0`) is limited
by the ice mass in the per-species budgets of `compute_p3_process_rates`.

Number rates `ccn_activation_number` and `nucleation_number` are scaled by the same factor as
their companion mass rates to preserve mean particle mass.

The external forcing counts as available because the growth rates include it: they
are evaluated from the current state, which does not yet carry the cooling and
expansion over the next `sink_timescale`. Without it the caps bind in steady ascent and
hold the vapor excess near `A τ` rather than where diffusional growth balances
the forcing.

Returns a NamedTuple of the possibly-rescaled rates.
"""
@inline limit_vapor_rates(condensation, ccn_activation_mass, ccn_activation_number,
                          rain_condensation, rain_evaporation, deposition,
                          coating_condensation, coating_evaporation,
                          nucleation_mass, nucleation_number, qᵛ, qᵛ⁺ˡ, T, P, qᵗ, constants,
                          sink_timescale, freezing_temperature) =
    limit_vapor_rates(condensation, ccn_activation_mass, ccn_activation_number,
                      rain_condensation, rain_evaporation, deposition,
                      coating_condensation, coating_evaporation,
                      nucleation_mass, nucleation_number, qᵛ, qᵛ⁺ˡ, T, P, qᵗ, constants,
                      sink_timescale, freezing_temperature, zero(qᵛ), zero(qᵛ))

@inline function limit_vapor_rates(condensation, ccn_activation_mass, ccn_activation_number,
                                   rain_condensation, rain_evaporation, deposition,
                                   coating_condensation, coating_evaporation,
                                   nucleation_mass, nucleation_number, qᵛ, qᵛ⁺ˡ, T, P, qᵗ, constants,
                                   sink_timescale, freezing_temperature,
                                   temperature_tendency, pressure_tendency, Γ = nothing)
    liquid = limit_liquid_vapor_rates(condensation, ccn_activation_mass, ccn_activation_number,
                                      rain_condensation, rain_evaporation, coating_condensation, coating_evaporation,
                                      qᵛ, qᵛ⁺ˡ, T, P, constants, sink_timescale,
                                      temperature_tendency, pressure_tendency, Γ)

    return limit_ice_vapor_rates(liquid, deposition, nucleation_mass, nucleation_number, qᵛ, T, P, qᵗ, constants,
                                 sink_timescale, freezing_temperature,
                                 temperature_tendency, pressure_tendency)
end

# The liquid-phase caps of `limit_vapor_rates` on the grid mean (`Γ = nothing`): the rates of
# cloud liquid, activation, rain and the liquid coating of ice, rescaled.
@inline function limit_liquid_vapor_rates(condensation, ccn_activation_mass, ccn_activation_number,
                                          rain_condensation, rain_evaporation, coating_condensation, coating_evaporation,
                                          qᵛ, qᵛ⁺ˡ, T, P, constants, sink_timescale,
                                          temperature_tendency, pressure_tendency, ::Nothing, arithmetic = IEEEArithmetic())
    FT = typeof(qᵛ)
    ℒˡ = vaporization_latent_heat(constants, T)
    ξˡ = liquid_psychrometric_correction(constants, ℒˡ, qᵛ⁺ˡ, T)

    # Liquid-phase saturation-adjustment caps. In the SCF=1 limit the condensation
    # and evaporation budgets collapse to the same signed increment `δqˡ`;
    # condensation sees the positive part, evaporation the negative part.
    Aˡ = external_vapor_excess_forcing(qᵛ⁺ˡ, PlanarLiquidSurface(), T, P, temperature_tendency,
                                       pressure_tendency, constants, arithmetic)
    δqˡ = @withmath arithmetic (qᵛ - qᵛ⁺ˡ + Aˡ * sink_timescale) / ξˡ
    condensation_capacity = max(0, δqˡ)
    evaporation_capacity = max(0, -δqˡ)

    # Condensation cap
    total_condensation = max(0, condensation) + ccn_activation_mass + rain_condensation + coating_condensation
    condensation_factor = sink_limiting_factor(total_condensation, condensation_capacity, sink_timescale, arithmetic)

    ccn_activation_mass = ccn_activation_mass * condensation_factor
    ccn_activation_number = ccn_activation_number * condensation_factor
    rain_condensation = rain_condensation * condensation_factor
    coating_condensation = coating_condensation * condensation_factor

    # Evaporation cap: zero when supersaturated, otherwise rescale the lumped
    # evaporation rates to fit within `evaporation_capacity`.
    total_evaporation = max(0, -condensation) + rain_evaporation + coating_evaporation
    evaporation_factor = sink_limiting_factor(total_evaporation, evaporation_capacity, sink_timescale, arithmetic)

    condensation = max(0, condensation) * condensation_factor + min(0, condensation) * evaporation_factor
    rain_evaporation = rain_evaporation * evaporation_factor
    coating_evaporation = coating_evaporation * evaporation_factor

    return (; condensation, ccn_activation_mass, ccn_activation_number, rain_condensation, rain_evaporation,
            coating_condensation, coating_evaporation)
end

# With the subgrid supersaturation correlation Γ, the vapor exchange of cloud liquid (its
# condensation, its evaporation, and the seed mass `ccn_activation_mass`) is capped by the
# increment of the vapor excess that cloud liquid sees, δqˡ + Γ / ξˡ. Rain and the liquid coating
# of ice keep the grid-mean caps, and the ice-phase caps are unchanged.
@inline function limit_liquid_vapor_rates(condensation, ccn_activation_mass, ccn_activation_number,
                                          rain_condensation, rain_evaporation, coating_condensation, coating_evaporation,
                                          qᵛ, qᵛ⁺ˡ, T, P, constants, sink_timescale,
                                          temperature_tendency, pressure_tendency, Γ, arithmetic = IEEEArithmetic())
    FT = typeof(qᵛ)
    ℒˡ = vaporization_latent_heat(constants, T)
    ξˡ = liquid_psychrometric_correction(constants, ℒˡ, qᵛ⁺ˡ, T)

    Aˡ = external_vapor_excess_forcing(qᵛ⁺ˡ, PlanarLiquidSurface(), T, P, temperature_tendency,
                                       pressure_tendency, constants, arithmetic)
    δqˡ = @withmath arithmetic (qᵛ - qᵛ⁺ˡ + Aˡ * sink_timescale) / ξˡ
    δqˡᶜ = @withmath arithmetic δqˡ + Γ / ξˡ

    # Cloud liquid
    cloud_source_total = max(0, condensation) + ccn_activation_mass
    cloud_condensation_factor = sink_limiting_factor(cloud_source_total, max(0, δqˡᶜ), sink_timescale, arithmetic)
    cloud_evaporation_factor = sink_limiting_factor(max(0, -condensation), max(0, -δqˡᶜ), sink_timescale, arithmetic)
    ccn_activation_mass = ccn_activation_mass * cloud_condensation_factor
    ccn_activation_number = ccn_activation_number * cloud_condensation_factor
    condensation = max(0, condensation) * cloud_condensation_factor + min(0, condensation) * cloud_evaporation_factor

    # Rain and the liquid coating of ice
    condensation_factor = sink_limiting_factor(rain_condensation + coating_condensation, max(0, δqˡ),
                                               sink_timescale, arithmetic)
    evaporation_factor = sink_limiting_factor(rain_evaporation + coating_evaporation, max(0, -δqˡ),
                                              sink_timescale, arithmetic)
    rain_condensation = rain_condensation * condensation_factor
    coating_condensation = coating_condensation * condensation_factor
    rain_evaporation = rain_evaporation * evaporation_factor
    coating_evaporation = coating_evaporation * evaporation_factor

    return (; condensation, ccn_activation_mass, ccn_activation_number, rain_condensation, rain_evaporation,
            coating_condensation, coating_evaporation)
end

# The ice-phase limits of `limit_vapor_rates`, given the liquid-phase rates `liquid` already
# limited (the result of `limit_liquid_vapor_rates`, or the implicitly relaxed rates on the grid).
# On the grid the liquid exchange is projected as the stage applies it, over the stage interval
# `liquid_Δt`, from the vapor the stage starts with (the rate state's with `vapor_offset`
# returned, see `LiquidRelaxationStage`), with no more rain and coating evaporated than
# `rain_available` and `coating_available`, what the stage leaves of them.
#
# Deposition onto dry ice is then relaxed implicitly over the stage where its vapor relaxation
# coefficient `ice_relaxation` (εⁱ) is given: the excess over ice saturation x of the state the
# liquid exchange leaves decays as x⁺ = x / (1 + ξⁱ ωⁱ Δt), with ωⁱ = ℂᵈⁱᶠᶠ εⁱ / ξⁱ the coefficient of
# the excess in the deposition rate and ξⁱ the psychrometric correction, so that deposition and
# sublimation approach ice saturation and never pass it, for any stage interval. The explicit rate
# `deposition` is kept without it (gridless rates, before the first time step).
#
# Deposition and nucleation draw on the vapor that the liquid exchange leaves plus what every
# other tendency adds over the stage, `liquid_Δt * vapor_tendency`, and are limited by it so that
# it stays non-negative; not by its excess over ice saturation. Sublimation is limited by the ice
# mass, which the per-species budgets of `compute_p3_process_rates` (and on the grid the Patankar
# fractions of the ice) bound, the ice number following it.
@inline function limit_ice_vapor_rates(liquid, deposition, nucleation_mass, nucleation_number, qᵛ, T, P, qᵗ, constants,
                                       sink_timescale, freezing_temperature,
                                       temperature_tendency, pressure_tendency, liquid_Δt = sink_timescale,
                                       vapor_offset = zero(qᵛ),
                                       rain_available = convert(typeof(qᵛ), Inf),
                                       coating_available = convert(typeof(qᵛ), Inf),
                                       vapor_tendency = zero(qᵛ),
                                       ice_relaxation = zero(qᵛ),
                                       parameters = nothing, distribution = nothing, arithmetic = IEEEArithmetic())
    (; condensation, ccn_activation_mass, ccn_activation_number, rain_condensation, rain_evaporation,
       coating_condensation, coating_evaporation) = liquid
    FT = typeof(qᵛ)

    # The vapor and temperature the liquid exchange leaves over the stage
    evaporated = min(rain_evaporation * liquid_Δt, rain_available) + min(coating_evaporation * liquid_Δt, coating_available)
    liquid_change = (condensation + ccn_activation_mass + rain_condensation + coating_condensation) * liquid_Δt - evaporated - vapor_offset
    qᵛ_after = qᵛ - liquid_change
    deposition = implicit_ice_deposition(parameters, distribution, deposition, ice_relaxation, qᵛ_after, liquid_change,
                                         T, P, qᵗ, constants, freezing_temperature, liquid_Δt, arithmetic)

    # Deposition and nucleation, over the stage where it is longer than `sink_timescale`
    available_vapor = max(0, qᵛ_after + liquid_Δt * vapor_tendency)
    ice_Δt = max(sink_timescale, liquid_Δt)
    total_deposition = max(0, deposition) + nucleation_mass
    deposition_factor = sink_limiting_factor(total_deposition, available_vapor, ice_Δt, arithmetic)

    nucleation_mass = nucleation_mass * deposition_factor
    nucleation_number = nucleation_number * deposition_factor
    deposition = max(0, deposition) * deposition_factor + min(0, deposition)

    return (; condensation, ccn_activation_mass, ccn_activation_number, rain_condensation, rain_evaporation,
            deposition, coating_condensation, coating_evaporation, nucleation_mass, nucleation_number)
end

# The explicit deposition rate, where no relaxation coefficient is given
@inline implicit_ice_deposition(::Nothing, distribution, deposition, εⁱ, qᵛ, liquid_change, T, P, qᵗ, constants, freezing_temperature, Δt,
                                arithmetic = IEEEArithmetic()) = deposition

# Deposition onto dry ice relaxed implicitly over the stage `Δt` (see `limit_ice_vapor_rates`), at the
# state the liquid exchange leaves: its vapor `qᵛ` and the temperature its latent heat sets. A zero
# coefficient (no dry ice, or no stage) keeps the explicit rate `deposition`. With a subgrid distribution the explicit
# rate is that of the parts of the cell (`subgrid_ice_growth`), not a function of the grid-mean excess alone, and
# the implicit relaxation takes the same factor 1 / (1 + ξⁱ ωⁱ Δt) of it. A degenerate distribution (no spread)
# is the grid mean, and takes the grid-mean implicit rate.
@inline function implicit_ice_deposition(parameters, distribution, deposition, εⁱ, qᵛ, liquid_change, T, P, qᵗ, constants,
                                         freezing_temperature, Δt, arithmetic = IEEEArithmetic())
    FT = typeof(qᵛ)
    ℒˡ = vaporization_latent_heat(constants, T)
    cᵖᵈ = p3_dry_air_heat_capacity(constants, FT)
    T_after = @withmath arithmetic T +  liquid_change * ℒˡ / cᵖᵈ
    qᵛ⁺ⁱ = p3_adjustment_ice_saturation_specific_humidity(T_after, P, qᵗ, constants, freezing_temperature, arithmetic)
    ℒⁱ = sublimation_latent_heat(constants, T_after)
    ξⁱ = ice_psychrometric_correction(constants, ℒⁱ, qᵛ⁺ⁱ, T_after)
    x = qᵛ - qᵛ⁺ⁱ
    ℂᵈⁱᶠᶠ = ifelse(x < 0, FT(parameters.calibration_factor_sublimation), FT(parameters.calibration_factor_deposition))
    ωⁱ = @withmath arithmetic ℂᵈⁱᶠᶠ * εⁱ / ξⁱ
    relaxed = relaxed_ice_deposition(distribution, deposition, ωⁱ, ξⁱ, x, Δt, arithmetic)
    # No deposition onto dry ice above freezing, as in `coupled_saturation_adjustment_rates`
    relaxed = ifelse(T_after > freezing_temperature, min(relaxed, zero(FT)), relaxed)
    return ifelse(εⁱ > 0, relaxed, deposition)
end

@inline relaxed_ice_deposition(::Nothing, dep, ωⁱ, ξⁱ, x, Δt, arithmetic) = @withmath arithmetic ωⁱ * x / (1 + ξⁱ * ωⁱ * Δt)
@inline relaxed_ice_deposition(distribution, dep, ωⁱ, ξⁱ, x, Δt, arithmetic) =
    @withmath arithmetic ifelse(distribution.degenerate, ωⁱ * x, dep) / (1 + ξⁱ * ωⁱ * Δt)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Mass [kg] of a newly activated cloud droplet, the sphere of radius
`parameters.activated_droplet_radius` at the liquid water density. It converts a
CCN activation *number* rate into the matching *mass* rate wherever one of the two
is diagnosed from the other.
"""
@inline function activated_droplet_mass(parameters, FT)
    ℂᶠᵒʳᵐ₂ = FT(parameters.activated_droplet_radius)
    return 4 * FT(π) / 3 * FT(parameters.liquid_water_density) * ℂᶠᵒʳᵐ₂^3
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Cloud droplets per unit cloud mass, ``Nᶜˡ / (ρ qᶜˡ)`` [1/kg], which converts a cloud
mass rate into its number rate. Zero below `minimum_mass_fraction`, where the
quotient would overflow to `Inf` and turn a zero companion rate into `NaN`.
"""
@inline function cloud_number_per_cloud_mass(Nᶜˡ, ρ, qᶜˡ, minimum_mass_fraction, arithmetic = IEEEArithmetic())
    FT = typeof(qᶜˡ)
    absent = qᶜˡ < minimum_mass_fraction
    qᶜˡ_safe = ifelse(absent, one(FT), qᶜˡ)
    return @withmath arithmetic ifelse(absent, zero(FT), Nᶜˡ / (ρ * qᶜˡ_safe))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Cloud-droplet number budget, ``∂n^{cl}/∂t`` [1/kg/s], before homogeneous freezing:
CCN activation is the only source, and the sinks are autoconversion, accretion,
self-collection, riming, heterogeneous freezing, and above-freezing collection by
ice. Each number sink is the companion of a mass rate, so the two stay consistent
in mean droplet mass.
"""
@inline function cloud_number_tendency_before_homogeneous_freezing(p3, ρ, qᶜˡ, Nᶜˡ,
                                                                  ccn_activation_mass,
                                                                  ccn_activation_number,
                                                                  autoconversion, accretion,
                                                                  self_collection,
                                                                  riming_number,
                                                                  freezing_number,
                                                                  warm_collection_number)
    FT = typeof(ρ)
    parameters = p3.process_rates
    seed_drop_mass = activated_droplet_mass(parameters, FT)
    activation_number = @withmath p3.arithmetic ifelse(iszero(ccn_activation_number),
                                                       ccn_activation_mass / seed_drop_mass,
                                                       ccn_activation_number)
    autoconversion_number = cloud_number_loss_from_autoconversion(p3, autoconversion, qᶜˡ, Nᶜˡ, ρ)
    # The mass threshold keeps the quotient bounded by Nᶜˡ / (ρ qmin) and zero for absent cloud.
    collection_number = accretion * cloud_number_per_cloud_mass(Nᶜˡ, ρ, qᶜˡ, p3.minimum_mass_fraction, p3.arithmetic)
    number_loss = autoconversion_number + collection_number + self_collection +
                  riming_number + freezing_number + warm_collection_number
    return activation_number - number_loss
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Rain-drop number budget, ``∂n^r/∂t`` [1/kg/s], before homogeneous freezing.
Sources: autoconversion, melting ice, drop breakup, shedding, wet-growth shedding,
and — outside liquid-fraction mode — cloud water swept up by melting ice and shed
as drops. Sinks: evaporation, self-collection, riming, heterogeneous freezing, and
above-freezing collection by ice.
"""
@inline function rain_number_tendency_before_homogeneous_freezing(p3, autoconversion,
                                                                  melting_number,
                                                                  evaporation_number,
                                                                  self_collection, breakup,
                                                                  riming_number,
                                                                  freezing_number,
                                                                  shedding_number,
                                                                  cloud_warm_collection,
                                                                  warm_collection_number,
                                                                  wet_growth_shedding_number)
    FT = typeof(autoconversion)
    parameters = p3.process_rates
    number_from_autoconversion = autoconversion * inverse_rain_seed_drop_mass(p3)
    number_from_melting = melting_number
    cloud_warm_rain_number = ifelse(tracks_liquid_on_ice(parameters), zero(FT),
                                    cloud_warm_collection * parameters.inverse_shed_drop_mass)
    number_gain = number_from_autoconversion + number_from_melting + breakup +
                  shedding_number + cloud_warm_rain_number + wet_growth_shedding_number
    number_loss = evaporation_number + self_collection + riming_number +
                  freezing_number + warm_collection_number
    return number_gain - number_loss
end

# Fall-speed correction for ambient air density, `(ρ₀ / ρ)^α`. The default exponent α is
# the [Heymsfield et al. (2007)](@cite HeymsfieldEtAl2007) fit and the default density
# floor only bites above ~30 km, where there is no condensate to fall; both are settable
# on [`ProcessRate`](@ref).
@inline function ice_air_density_correction(parameters, reference_air_density, air_density, arithmetic = IEEEArithmetic())
    FT = typeof(reference_air_density)
    ρ_floor = FT(parameters.minimum_fall_speed_air_density)
    ℂᵈᵉⁿˢ₁ = FT(parameters.fall_speed_density_correction_exponent)
    return @withmath arithmetic (reference_air_density / max(air_density, ρ_floor))^ℂᵈᵉⁿˢ₁
end

# The same correction with ρ₀^α materialized at construction: (ρ₀/ρ)^α = ρ₀^α ρ^(-α),
# one power and no division. `ρ⁻ᵅ` is `max(ρ, ρ_floor)^(-α)`, which the rain
# and ice corrections at the same ρ share.
@inline function fall_speed_density_factor(parameters, air_density)
    FT = typeof(air_density)
    ρ_floor = FT(parameters.minimum_fall_speed_air_density)
    return max(air_density, ρ_floor)^(-parameters.fall_speed_density_correction_exponent)
end

@inline rain_air_density_correction(parameters, ρ⁻ᵅ) =
    parameters.reference_air_density_correction * ρ⁻ᵅ

@inline ice_air_density_correction(p3, ρ⁻ᵅ) =
    p3.ice.fall_speed.reference_air_density_correction * ρ⁻ᵅ

# √((ρ₀ⁱ/ρ)^α) = ρ₀ⁱ^(α/2) ρ^(-α/2), for the ventilation Schmidt correction.
@inline function square_root_ice_air_density_correction(p3, air_density)
    parameters = p3.process_rates
    FT = typeof(air_density)
    ρ_floor = FT(parameters.minimum_fall_speed_air_density)
    half_exponent = -parameters.fall_speed_density_correction_exponent / 2
    return p3.ice.fall_speed.square_root_reference_air_density_correction *
           max(air_density, ρ_floor)^half_exponent
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Apply a bulk rime-density consistency pass to the prognostic rime state.
Returns corrected `qᶠ`, `bᶠ`, rime fraction `Fᶠ`, and rime density `ρᶠ`.

The rime-volume threshold is `minimum_mass_fraction / maximum_rime_density`,
so that it scales with the scheme's mass floor rather than being a fixed literal.

`qⁱ` is the dry ice mass, so it is already the bound on rime; there is no `qʷⁱ` argument,
unlike the reference implementation, which passes total ice and subtracts it here.
"""
@inline function consistent_rime_state(p3, qⁱ, qᶠ, bᶠ)
    FT = typeof(qⁱ)
    parameters = p3.process_rates

    qⁱ_dry = max(0, qⁱ)
    qᶠ_raw = max(0, qᶠ)
    bᶠ_raw = max(0, bᶠ)

    # Rime volume floor [m³/kg]: the volume a just-significant rime mass occupies at
    # the densest admissible packing. Below it, zero the pair rather than divide by a
    # vanishing bᶠ. `rime_not_small` below is the mass counterpart.
    has_rime_volume = @withmath p3.arithmetic bᶠ_raw >= (p3.minimum_mass_fraction / parameters.maximum_rime_density)
    ρᶠ_raw = safe_divide(qᶠ_raw, bᶠ_raw, zero(FT), p3.arithmetic)
    ρᶠ_bounded = clamp(ρᶠ_raw, parameters.minimum_rime_density, parameters.maximum_rime_density)

    qᶠ_after_volume = ifelse(has_rime_volume, qᶠ_raw, zero(FT))
    bᶠ_after_volume = ifelse(has_rime_volume,
                             safe_divide(qᶠ_after_volume, ρᶠ_bounded, zero(FT), p3.arithmetic),
                             zero(FT))
    ρᶠ = ifelse(has_rime_volume, ρᶠ_bounded, zero(FT))

    rime_not_small = qᶠ_after_volume >= p3.minimum_mass_fraction
    qᶠ_after_small = ifelse(rime_not_small, qᶠ_after_volume, zero(FT))
    bᶠ_after_small = ifelse(rime_not_small, bᶠ_after_volume, zero(FT))

    # bound rime mass by dry ice mass, not total ice mass
    exceeds_dry_ice = (qᶠ_after_small > qⁱ_dry) & (ρᶠ > zero(FT))
    qᶠ_consistent = ifelse(exceeds_dry_ice, qⁱ_dry, qᶠ_after_small)
    bᶠ_consistent = ifelse(exceeds_dry_ice,
                           safe_divide(qᶠ_consistent, ρᶠ, zero(FT), p3.arithmetic),
                           bᶠ_after_small)
    Fᶠ = safe_divide(qᶠ_consistent, qⁱ_dry, zero(FT), p3.arithmetic)

    return (; qᶠ = qᶠ_consistent, bᶠ = bᶠ_consistent, Fᶠ, ρᶠ)
end

@inline total_ice_mass(qⁱ, qʷⁱ) = max(0, qⁱ) + max(0, qʷⁱ)

@inline function liquid_fraction_on_ice(qⁱ, qʷⁱ, floors, arithmetic = IEEEArithmetic())
    FT = typeof(qⁱ)
    qⁱ_total = max(total_ice_mass(qⁱ, qʷⁱ), FT(floors.mass_scale))
    return @withmath arithmetic max(0, qʷⁱ) / qⁱ_total
end

@inline active_liquid_on_ice(p3, qʷⁱ) = ifelse(tracks_liquid_on_ice(p3.process_rates), qʷⁱ, zero(qʷⁱ))

@inline function mean_total_ice_mass(qⁱ, qʷⁱ, nⁱ, floors, arithmetic = IEEEArithmetic())
    FT = typeof(qⁱ)
    return safe_divide(max(total_ice_mass(qⁱ, qʷⁱ), FT(floors.mass_scale)),
                       max(nⁱ, FT(floors.number_scale)),
                       FT(floors.mass_scale), arithmetic)
end

# Table-1 bracket of the *diagnostic* population (total ice mass, pre-limiter number),
# shared by the λ-limiter and the mean-density read. `qⁱ_total` already includes the coating.
@inline diagnostic_ice_bracket(limiter::IceLambdaLimiter, qⁱ_total, nⁱ, Fᶠ, Fˡ, ρᶠ, floors, arithmetic = IEEEArithmetic()) =
    ice_table_bracket(limiter.large_q, mean_total_ice_mass(qⁱ_total, zero(qⁱ_total), nⁱ, floors, arithmetic),
                      Fᶠ, Fˡ, ρᶠ, floors)

@inline bounded_ice_number(limiter::IceLambdaLimiter, qⁱ_total, nⁱ, Fᶠ, Fˡ, ρᶠ, floors, arithmetic = IEEEArithmetic()) =
    bounded_ice_number(limiter, diagnostic_ice_bracket(limiter, qⁱ_total, nⁱ, Fᶠ, Fˡ, ρᶠ, floors, arithmetic),
                       qⁱ_total, nⁱ, floors)

# The fewest particles a unit of ice mass can be carried by: the inverse mean particle mass at
# the tabulated lower λ bound, where the particles are the largest the scheme admits.
@inline minimum_ice_number_per_mass(limiter::IceLambdaLimiter, prep, qⁱ_total) =
    evaluate_at(limiter.large_q, prep)

# Un-materialized scheme: no size bound.
@inline minimum_ice_number_per_mass(::IceLambdaLimiter{Nothing, Nothing}, prep, qⁱ_total) = zero(qⁱ_total)

# The most particles a unit of ice mass can be carried by: the inverse mean particle mass at
# the tabulated upper λ bound, where the particles are the smallest the scheme admits.
@inline maximum_ice_number_per_mass(limiter::IceLambdaLimiter, prep, qⁱ_total) =
    evaluate_at(limiter.small_q, prep)

@inline maximum_ice_number_per_mass(::IceLambdaLimiter{Nothing, Nothing}, prep, qⁱ_total) = oftype(qⁱ_total, Inf)

@inline function bounded_ice_number(limiter::IceLambdaLimiter, prep, qⁱ_total, nⁱ, floors)
    FT = typeof(qⁱ_total)
    qⁱ₊ = max(0, qⁱ_total)
    nⁱ₊ = max(0, nⁱ)
    nⁱ_min = minimum_ice_number_per_mass(limiter, prep, qⁱ_total) * qⁱ₊
    nⁱ_max = maximum_ice_number_per_mass(limiter, prep, qⁱ_total) * qⁱ₊
    bounded = clamp(nⁱ₊, nⁱ_min, nⁱ_max)
    return ifelse(qⁱ₊ > FT(floors.mass_scale), bounded, zero(FT))
end

# Un-materialized scheme (no tables, `prep === nothing`): the only bound is positivity.
@inline bounded_ice_number(::IceLambdaLimiter{Nothing, Nothing}, prep, qⁱ_total, nⁱ, floors) =
    ifelse(qⁱ_total > zero(qⁱ_total), max(0, nⁱ), zero(nⁱ))

@inline function bounded_ice_number(p3, qⁱ_total, nⁱ, Fᶠ, Fˡ, ρᶠ)
    return bounded_ice_number(p3.ice.lambda_limiter, qⁱ_total, nⁱ, Fᶠ, Fˡ, ρᶠ,
                              p3.process_rates.floors, p3.arithmetic)
end

# The rain slope of a cell and the two quantities its consumers derive from it,
# evaluated once in `compute_p3_process_rates` (and carried in `P3DerivedState`) rather
# than re-diagnosed from (qʳ, nʳ) by the ventilation, self-collection, breakup, and
# rain-collection rates.
struct P3RainSlope{FT}
    λʳ :: FT          # bounded slope [1/m]
    log_λʳ :: FT      # log₁₀ λʳ, the rain table coordinate
    inverse_λʳ :: FT  # 1 / λʳ, the number-mean drop diameter [m]
end

@inline P3RainSlope(λʳ, arithmetic = IEEEArithmetic()) = @withmath arithmetic P3RainSlope{typeof(λʳ)}(λʳ, log10(λʳ), 1 / λʳ)

# Exponential rain PSD: λʳ = (π ρʷ nʳ / qʳ)^(1/3). `bounded_rain_number` needs the
# unclamped value to tell whether the clamp fired.
@inline function unbounded_rain_slope_parameter(qʳ, nʳ, parameters, arithmetic = IEEEArithmetic())
    FT = typeof(qʳ)
    qʳ₊ = max(0, qʳ)
    nʳ₊ = max(0, nʳ)
    λʳ_cubed = @withmath arithmetic FT(π) * parameters.liquid_water_density * nʳ₊ / max(qʳ₊, FT(parameters.floors.mass_scale))
    return cbrt(λʳ_cubed)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the exponential rain particle size distribution slope parameter ``λʳ``
diagnosed from the rain mass concentration `qʳ` and number concentration `nʳ`.
The result is clamped between `parameters.minimum_rain_slope` and
`parameters.maximum_rain_slope`.
"""
@inline function rain_slope_parameter(qʳ, nʳ, parameters, arithmetic = IEEEArithmetic())
    ℂʳ₁ = parameters.minimum_rain_slope
    ℂʳ₂ = parameters.maximum_rain_slope
    return clamp(unbounded_rain_slope_parameter(qʳ, nʳ, parameters, arithmetic), ℂʳ₁, ℂʳ₂)
end

@inline function rain_number_from_slope(qʳ, λʳ, parameters)
    qʳ₊ = max(0, qʳ)
    return qʳ₊ * λʳ^3 * parameters.inverse_pi_liquid_water_density
end

@inline function bounded_rain_number(nʳ, qʳ, parameters, arithmetic = IEEEArithmetic())
    qʳ₊ = max(0, qʳ)
    nʳ₊ = max(0, nʳ)
    unbounded_slope = unbounded_rain_slope_parameter(qʳ₊, nʳ₊, parameters, arithmetic)
    ℂʳ₁ = parameters.minimum_rain_slope
    ℂʳ₂ = parameters.maximum_rain_slope
    λʳ = clamp(unbounded_slope, ℂʳ₁, ℂʳ₂)
    nʳ_bounded = rain_number_from_slope(qʳ₊, λʳ, parameters)
    needs_adjustment = (unbounded_slope < ℂʳ₁) | (unbounded_slope > ℂʳ₂)
    return ifelse(needs_adjustment, nʳ_bounded, nʳ₊)
end

# Bulk ice density from Table 1 at the diagnostic-population bracket.
@inline ice_mean_density(bulk::IceBulk, prep::PreparedInterpolation) =
    evaluate_at(bulk.mean_density, prep)

#####
##### Ice shape parameter (μⁱ) from Table 1
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the ice PSD shape parameter μⁱ from the lookup tables.

μⁱ is looked up directly from Table 1 (`bulk.shape`), which stores the
shape parameter computed when the table was generated.
"""
@inline function compute_ice_shape_parameter(p3, qⁱ, nⁱ, Fᶠ, Fˡ, ρᶠ)
    FT = typeof(qⁱ)
    m̄ = safe_divide(qⁱ, nⁱ, one(FT), p3.arithmetic)
    log_m = log10(ifelse(m̄ > 0, m̄, one(FT)))
    return p3.ice.bulk.shape(log_m, Fᶠ, Fˡ, ρᶠ)
end

#####
##### Thermodynamic latent heat helpers
#####
##### Use T-dependent latent heats for energy-budget consistency with the
##### condensation path.
#####

@inline sublimation_latent_heat(constants, T) = ice_latent_heat(T, constants)

@inline vaporization_latent_heat(constants, T) = liquid_latent_heat(T, constants)

@inline p3_dry_air_heat_capacity(constants, FT) = FT(constants.dry_air.heat_capacity)

@inline p3_gravitational_acceleration(constants, FT) = FT(constants.gravitational_acceleration)

@inline fusion_latent_heat(constants, T) = sublimation_latent_heat(constants, T) - vaporization_latent_heat(constants, T)

#####
##### Psychrometric corrections ξˡ, ξⁱ
#####
##### Account for the latent-heat feedback that reduces the effective
##### supersaturation drive during condensation (ξˡ) and ice deposition (ξⁱ).
##### `psychrometric_correction` itself is not P3-specific and lives in
##### `Thermodynamics/vapor_saturation.jl`. Its mixture-heat-capacity counterpart
##### `thermodynamic_adjustment_factor` lives in `Microphysics/bulk_microphysics.jl`.
##### Only the two phase-named wrappers below, which fix the dry-air heat capacity P3
##### uses, stay here.
#####

# Named for the phase each caller drives, so call sites still read as ξˡ / ξⁱ.
@inline liquid_psychrometric_correction(constants, ℒˡ, qᵛ⁺ˡ, T) =
    psychrometric_correction(ℒˡ, qᵛ⁺ˡ, p3_dry_air_heat_capacity(constants, typeof(T)),
                             ∂ln_pᵛ⁺_∂T(T, constants, PlanarLiquidSurface()))

@inline ice_psychrometric_correction(constants, ℒⁱ, qᵛ⁺ⁱ, T) =
    psychrometric_correction(ℒⁱ, qᵛ⁺ⁱ, p3_dry_air_heat_capacity(constants, typeof(T)),
                             ∂ln_pᵛ⁺_∂T(T, constants, PlanarIceSurface()))

#####
##### Saturation vapor pressure at freezing
#####
##### e_s(T₀) from the model's saturation vapor pressure over liquid.
#####

@inline function saturation_vapor_pressure_at_freezing(constants, T₀)
    return saturation_vapor_pressure(T₀, constants, PlanarLiquidSurface())
end

# Saturation vapor mass fraction at the melting point T₀. Breeze's qᵛ is a
# total-air mass fraction (ρᵛ/ρ), so this must use the same basis:
# q_sat0 = ρᵛ⁺(T₀)/ρ = e_s0 / (Rᵛ T₀ ρ), with ρ the thermodynamic state density
# (`density(𝒰, constants)`; not the anelastic reference density ρᵣ). With this
# convention the diffusion term ℒ Dᵥ ρ (qᵛ - q_sat0) reduces to the exact vapor-density
# difference ρᵛ - ρᵛ⁺(T₀), up to the ratio of the density that weights it to that one.
# A dry-air mixing ratio ε e_s0/(P - e_s0) would only be correct against a vapor
# variable that is itself a dry-air mixing ratio; mixing the two mass bases would
# bias the melting and refreezing heat balances, so both call sites share this.
@inline function freezing_point_saturation_mass_fraction(constants, T₀, ρ, arithmetic = IEEEArithmetic())
    Rᵛ = typeof(ρ)(vapor_gas_constant(constants))
    return @withmath arithmetic saturation_vapor_pressure_at_freezing(constants, T₀) / (Rᵛ * T₀ * ρ)
end

# What the heat balance of melting and that of freezing share: the saturation vapor mass fraction `qᵛ⁺₀` at the
# freezing point, over the surface of the ice
@inline ice_surface_exchange(p3, ρᵗʰ, constants) =
    (; qᵛ⁺₀ = freezing_point_saturation_mass_fraction(constants, p3.process_rates.freezing_temperature, ρᵗʰ, p3.arithmetic))
