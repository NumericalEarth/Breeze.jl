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
##### Coupled condensation/deposition saturation adjustment
#####

struct P3CoupledVaporRates{FT}
    condensation :: FT
    rain_evaporation :: FT
    rain_condensation :: FT
    deposition :: FT
    coating_condensation :: FT
    coating_evaporation :: FT
    cloud_relaxation :: FT  # vapor relaxation coefficient of cloud liquid [s⁻¹]
    rain_relaxation :: FT   # vapor relaxation coefficient of rain [s⁻¹]
    ice_relaxation :: FT    # vapor relaxation coefficient of dry ice, εⁱ [s⁻¹], before its calibration factor
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Grabowski–Morrison saturation adjustment applied before the
Morrison–Gettelman semi-analytic rates. It aligns `qᵛ`, `qᶜˡ`, `T`, `qᵛ⁺ˡ`, and
`qᵛ⁺ⁱ` with each other before the per-species rate equations are evaluated.

Given the advected vapor excess over liquid ``δqᵛ⁺ˡ``, the diagnostic local
``qᵛ - qᵛ⁺ˡ``, and the saturation response ``Γˡ = 1 + dqᵛ⁺ˡ/dqᶜˡ`` of
`Microphysics.thermodynamic_adjustment_factor`, the cloud-water increment that would
bring the two together is ``(qᵛ - qᵛ⁺ˡ - δqᵛ⁺ˡ) / Γˡ``. It is applied as a condensing and
an evaporating part, of which at most one is non-zero,

```math
ε = C - φ E , \\qquad
C = \\frac{\\max(0, \\, qᵛ - qᵛ⁺ˡ - \\max(0, δqᵛ⁺ˡ))}{Γˡ} , \\qquad
E = \\frac{\\max(0, \\, δqᵛ⁺ˡ - (qᵛ - qᵛ⁺ˡ))}{Γˡ} .
```

Condensation relaxes the vapor excess toward that of liquid in equilibrium with it, as the
implicit relaxation does (`liquid_equilibrium_condensate`): condensate forms from vapor above
saturation only, so the target of the condensing branch is the positive part of the prognostic
excess, and ``C`` is the difference between the equilibrium condensates of the diagnosed and
the prognostic excess. Where ``δqᵛ⁺ˡ ≥ 0`` it is ``(qᵛ - qᵛ⁺ˡ - δqᵛ⁺ˡ) / Γˡ``. Where
``δqᵛ⁺ˡ < 0`` the adjustment condenses nothing in subsaturated air and no more than
``(qᵛ - qᵛ⁺ˡ) / Γˡ``, which takes the air to saturation, where the host diagnoses a
supersaturation; ``C`` is continuous across ``δqᵛ⁺ˡ = 0``. Since ``Γˡ ≥ 1``, ``C ≤ qᵛ``.

Evaporation draws on the cloud, and is weighted by the blended Patankar fraction
``φ = qᶜˡ / (qᶜˡ + \\max(0, E - qᶜˡ/2))`` of `AtmosphereModels.patankar_fraction`: ``φ = 1``
where it asks for no more than half the cloud, and ``qᶜˡ + ε > 0`` where it asks for more.

The returned ``rate = ε / τ`` is
sized to `sink_limiting_timescale`, so one host step with
``Δt = sink_limiting_timescale`` reproduces the one-shot ``ε`` exactly. If
the host integrates with ``Δt ≠ τ`` the vapor-excess alignment relaxes over multiple
steps rather than landing in one.

When `vapor_excess = DiagnosticVaporExcess()`, dispatch bypasses the adjustment and the
local state passes through unchanged.

The aligned state is the host's own state at the new composition: it keeps the host's
conserved thermodynamic variable (`θˡⁱ` or `s`), at fixed pressure for reference-pressure
states (anelastic core, parcels) and at fixed density for `LiquidIceDensityState`
(compressible core), as `vapor_excess_after_moisture_update` does. `Γˡ` is the response
under the same constraint, so ``qᵛ - qᵛ⁺ˡ`` of the aligned state matches ``δqᵛ⁺ˡ`` to
first order in ``ε``. Its `q`, `ρᵗʰ`, and `P` are returned. This alignment is
Breeze's, so it follows the host thermodynamics rather than the dry-air `cᵖᵈ`
psychrometric convention of the Morrison–Gettelman rates that follow it.
"""
@inline prognostic_vapor_excess_adjustment(p3, qᶜˡ, qᵛ⁺ˡ, δqᵛ⁺ˡ, T, ρᵗʰ, 𝒰, constants) =
    prognostic_vapor_excess_adjustment(p3.process_rates, p3, qᶜˡ, qᵛ⁺ˡ,
                                         δqᵛ⁺ˡ, T, ρᵗʰ, 𝒰, constants)

@inline prognostic_vapor_excess_adjustment(
    ::ProcessRate{FT, DiagnosticVaporExcess}, p3, qᶜˡ, qᵛ⁺ˡ, δqᵛ⁺ˡ, T, ρᵗʰ, 𝒰, constants
) where FT = no_vapor_excess_adjustment(qᶜˡ, qᵛ⁺ˡ, T, ρᵗʰ, 𝒰, constants)

# The state unchanged, in the form of `prognostic_vapor_excess_adjustment`. `T` is the
# temperature of `𝒰`.
@inline function no_vapor_excess_adjustment(qᶜˡ, qᵛ⁺ˡ, T, ρᵗʰ, 𝒰, constants)
    q = 𝒰.moisture_mass_fractions
    cloud_water_adjustment = zero(qᶜˡ)
    return (; cloud_water_adjustment,
            rate = zero(qᶜˡ),
            qᶜˡ,
            qᵛ = q.vapor,
            qᵛ⁺ˡ,
            T,
            P = air_pressure(𝒰, constants, T),
            q,
            ρᵗʰ)
end

@inline function prognostic_vapor_excess_adjustment(
    parameters::ProcessRate{PFT, PrognosticVaporExcess}, p3,
    qᶜˡ, qᵛ⁺ˡ, δqᵛ⁺ˡ, T, ρᵗʰ, 𝒰, constants
) where PFT
    FT = typeof(qᶜˡ)
    q = 𝒰.moisture_mass_fractions
    qᵛ = q.vapor
    τ = max(parameters.sink_limiting_timescale, eps(FT))

    # Γˡ = 1 + dqᵛ⁺ˡ/dqᶜˡ under the constraint 𝒰 is closed on, so that moving ε from vapor to
    # cloud lowers qᵛ - qᵛ⁺ˡ by Γˡ ε to first order and the aligned excess lands on δqᵛ⁺ˡ.
    Γˡ = thermodynamic_adjustment_factor(qᵛ⁺ˡ, T, 𝒰, constants)

    # Condensation forms liquid from vapor above saturation only: its target is the positive
    # part of the prognostic excess, so that it takes the air no lower than saturation where
    # the prognostic excess is negative, and condenses nothing in subsaturated air.
    vapor_excess = qᵛ - qᵛ⁺ˡ
    condensation = @withmath p3.arithmetic max(0, vapor_excess - max(0, δqᵛ⁺ˡ)) / Γˡ
    # Evaporation draws on the cloud, in Patankar form: all of it where it asks for no more
    # than half the cloud, and less than the cloud where it asks for more.
    evaporation = @withmath p3.arithmetic max(0, δqᵛ⁺ˡ - vapor_excess) / Γˡ
    φ = patankar_fraction(qᶜˡ, 1, evaporation)
    cloud_water_adjustment = condensation - φ * evaporation
    adjusted_moisture = MoistureMassFractions(qᵛ - cloud_water_adjustment,
                                              q.liquid + cloud_water_adjustment,
                                              q.ice)

    # The host's conserved thermodynamic variable at the new composition, at fixed pressure or
    # fixed density per the state type: the temperature the host diagnoses once the
    # alignment rate is applied.
    𝒰ᵃ = with_moisture(𝒰, adjusted_moisture)
    adjusted_temperature = temperature(𝒰ᵃ, constants)
    adjusted_density = density(𝒰ᵃ, constants)
    adjusted_pressure = adjusted_density * mixture_gas_constant(adjusted_moisture, constants) * adjusted_temperature
    adjusted_saturation = saturation_specific_humidity(
        adjusted_temperature, adjusted_density, constants, PlanarLiquidSurface())

    return @withmath p3.arithmetic (; cloud_water_adjustment,
                                    rate = cloud_water_adjustment / τ,
                                    qᶜˡ = qᶜˡ + cloud_water_adjustment,
                                    qᵛ = adjusted_moisture.vapor,
                                    qᵛ⁺ˡ = adjusted_saturation,
                                    T = adjusted_temperature,
                                    P = adjusted_pressure,
                                    q = adjusted_moisture,
                                    ρᵗʰ = adjusted_density)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Externally driven change in the vapor excess over a surface with saturation specific
humidity `qᵛ⁺` and latent heat `ℒ`, at fixed vapor,

```math
-∂ₜqᵛ⁺ = -(dqᵛ⁺ / dT) ∂ₜT + qᵛ⁺ ∂ₜp / p ,
```

since ``qᵛ⁺ ∝ 1/p`` at fixed temperature and composition. In adiabatic ascent the
pressure term offsets about a fifth of the cooling term. Over liquid, this forcing
drives diffusional growth and, with [`PrognosticVaporExcess`](@ref), the prognostic
``δqᵛ⁺ˡ``; over both surfaces it adds to the vapor excess available to the
saturation-adjustment caps in `limit_vapor_rates`. Resolved vapor transport,
turbulent mixing, radiation, and user forcing are omitted.
"""
@inline function external_vapor_excess_forcing(qᵛ⁺, surface, T, P, temperature_tendency,
                                               pressure_tendency, constants, arithmetic = IEEEArithmetic())
    # ∂qᵛ⁺/∂T at fixed pressure and composition, with the model's saturation vapor pressure over `surface`
    dqᵛ⁺_dT = qᵛ⁺ * saturation_vapor_pressure_log_slope(T, constants, surface)
    return @withmath arithmetic qᵛ⁺ * pressure_tendency / P - dqᵛ⁺_dT * temperature_tendency
end

@inline function cloud_vapor_relaxation_coefficient(p3, qᶜˡ, ρ, Dᵛ, μᶜˡ, λᶜˡ,
                                                    nᶜˡ_bounded)
    FT = typeof(qᶜˡ)
    floors = p3.process_rates.floors
    integrated_diameter = @withmath p3.arithmetic nᶜˡ_bounded * (μᶜˡ + 1) / max(λᶜˡ, FT(floors.divisor))
    active = qᶜˡ >= p3.minimum_mass_fraction
    return ifelse(active, 2 * FT(π) * ρ * Dᵛ * integrated_diameter, zero(FT))
end

# The vapor relaxation coefficient εˡ of cloud liquid for the `cloud_relaxation` option of P3:
# that of the droplets' diffusional growth, or εˡ = ξˡ / τ so that ωˡ = εˡ / ξˡ = 1 / τ.
@inline cloud_relaxation_coefficient(::DiffusionalGrowthRelaxation, p3, ξˡ, args...) =
    cloud_vapor_relaxation_coefficient(p3, args...)

@inline cloud_relaxation_coefficient(::CondensationTimescaleRelaxation, p3, ξˡ, args...) =
    ξˡ / convert(typeof(ξˡ), p3.cloud.condensation_timescale)

# The phase relaxation rate ωˡ of cloud liquid from its relaxation coefficient
@inline cloud_phase_relaxation_rate(::DiffusionalGrowthRelaxation, p3, coefficients) =
    @withmath p3.arithmetic coefficients.cloud_relaxation / coefficients.ξˡ

@inline cloud_phase_relaxation_rate(::CondensationTimescaleRelaxation, p3, coefficients) =
    1 / convert(typeof(coefficients.ξˡ), p3.cloud.condensation_timescale)

# The phase relaxation rate ωˡ = εˡ / ξˡ of the cloud liquid of a cell, with the relaxation coefficient εˡ of the
# coupled solver and the psychrometric correction ξˡ of the subgrid distribution
@inline function p3_cloud_phase_relaxation_rate(p3, ξˡ, qᶜˡ, ρ, transport, cloud)
    cloud_relaxation = cloud_relaxation_coefficient(p3.cloud_relaxation, p3, ξˡ, qᶜˡ, ρ, transport.Dᵛ,
                                                    cloud.μᶜˡ, cloud.λᶜˡ, cloud.nᶜˡ)
    return cloud_phase_relaxation_rate(p3.cloud_relaxation, p3, (; cloud_relaxation, ξˡ))
end

@inline function rain_vapor_relaxation_coefficient(p3, qʳ, nʳ, ρ, transport)
    FT = typeof(qʳ)
    qʳ₊ = max(0, qʳ)
    parameters = p3.process_rates
    nʳ₊ = max(nʳ, FT(p3.minimum_number_per_unit_mass))
    active = qʳ₊ >= p3.minimum_mass_fraction

    integrals = rain_ventilation_integral(p3.rain.evaporation, p3.rain.ventilation, qʳ₊, nʳ₊,
                                          transport.ν, transport.Dᵛ, parameters, p3.arithmetic)
    relaxation_coefficient = 2 * FT(π) * integrals.Nʳ₀ * ρ * transport.Dᵛ *
                             integrals.integral

    return ifelse(active, relaxation_coefficient, zero(FT))
end

# Same coefficient from the cell's rain slope, already diagnosed once in
# `compute_p3_process_rates`; `nʳ` is the slope-consistent number.
@inline function rain_vapor_relaxation_coefficient(p3, qʳ, nʳ, ρ, transport, rain::P3RainSlope)
    FT = typeof(qʳ)
    qʳ₊ = max(0, qʳ)
    active = qʳ₊ >= p3.minimum_mass_fraction

    nʳ₊ = max(nʳ, FT(p3.minimum_number_per_unit_mass))
    integrals = rain_ventilation_integral(p3.rain.evaporation, p3.rain.ventilation, nʳ₊,
                                          transport, rain, p3.process_rates, p3.arithmetic)
    relaxation_coefficient = 2 * FT(π) * integrals.Nʳ₀ * ρ * transport.Dᵛ *
                             integrals.integral

    return ifelse(active, relaxation_coefficient, zero(FT))
end

@inline rain_vapor_relaxation_coefficient(p3, qʳ, nʳ, ρ, transport, ::Nothing) =
    rain_vapor_relaxation_coefficient(p3, qʳ, nʳ, ρ, transport)

@inline ice_vapor_relaxation_coefficient(p3, qⁱ, qʷⁱ, nⁱ, Fᶠ, ρᶠ, T, P, ρ, constants, transport, q) =
    ice_vapor_relaxation_coefficient(p3, nⁱ, T, P, ρ, constants, transport, q,
                                     p3_ice_lookups(p3, qⁱ, qʷⁱ, nⁱ, Fᶠ, ρᶠ, ρ))

# Shared-lookup variant: the ventilation table terms come from `lookups`.
@inline function ice_vapor_relaxation_coefficient(p3, nⁱ, T, P, ρ, constants, transport, q,
                                                  lookups::P3IceLookups)
    FT = typeof(T)
    parameters = p3.process_rates
    nⁱ₊ = max(nⁱ, FT(p3.minimum_number_per_unit_mass))

    Dᵛ = transport.Dᵛ
    ν = transport.ν

    # The Sc correction uses the thermodynamic air density, not the `lookups` correction.
    ρ_air = density(T, P, q, constants)
    schmidt_correction = ice_vapor_schmidt_ventilation_correction(p3, transport, ρ_air, parameters.floors)
    ventilated_capacitance = lookups.ventilation + schmidt_correction * lookups.enhanced_ventilation

    # This is the raw inverse relaxation coefficient; the psychrometric correction
    # is applied later through the coupled `ξˡ` / `ξⁱ` factor.
    return 2 * FT(π) * ρ * Dᵛ * nⁱ₊ * ventilated_capacitance
end

# With the per-cell Schmidt factor at hand, √((ρ₀/ρ)^α) is a single power of ρ.
@inline ice_vapor_schmidt_ventilation_correction(p3, transport::TransportWithSchmidtFactor, ρ_air, floors) =
    transport.schmidt_factor * square_root_ice_air_density_correction(p3, ρ_air)

@inline function ice_vapor_schmidt_ventilation_correction(p3, transport, ρ_air, floors)
    parameters = p3.process_rates
    ρ_correction = ice_air_density_correction(parameters, p3.ice.fall_speed.reference_air_density, ρ_air, p3.arithmetic)
    return schmidt_ventilation_correction(transport.ν, transport.Dᵛ, ρ_correction, floors, p3.arithmetic)
end

# Over a step τ the mean vapor excess is f(a) V + τ g(a) D, where V is
# the initial excess, D its external driver, and a = τ times the total
# relaxation rate. For weak relaxation, subtracting D / rate from V loses
# the signal. Even with expm1, forming g = (1 - f) / a loses its derivative.
@inline function growth_weights(total_relaxation, τ, arithmetic = IEEEArithmetic())
    a = total_relaxation * τ
    FT = typeof(a)
    small = a <= FT(0.25)

    # g(a) = Σ (-a)^k / (k + 2)!. On [0, 1/4] the first omitted term
    # is below 7e-19. Both branches must be finite for the pullback.
    x = ifelse(small, a, zero(a))
    series = evalpoly(-x, (FT(1/2), FT(1/6), FT(1/24), FT(1/120),
                           FT(1/720), FT(1/5040), FT(1/40320), FT(1/362880),
                           FT(1/3628800), FT(1/39916800), FT(1/479001600), FT(1/6227020800)))

    denominator = ifelse(small, one(a), a)
    initial = @withmath arithmetic ifelse(small, 1 - x * series, -expm1(-a)) / denominator
    forcing = @withmath arithmetic ifelse(small, series, 1 - initial) / denominator
    return (; initial, forcing = τ * forcing)
end

# Each species takes its own share of the same mean vapor excess.
@inline function growth_share(relaxation_coefficient, psychrometric_correction,
                              external_driver, vapor_excess, weights, arithmetic = IEEEArithmetic())
    mean_excess = vapor_excess * weights.initial + external_driver * weights.forcing
    return @withmath arithmetic relaxation_coefficient * mean_excess / psychrometric_correction
end

# The vapor relaxation coefficients ε [s⁻¹] of cloud liquid, rain, dry ice and liquid-coated ice,
# with the psychrometric corrections ξˡ, ξⁱ and the ice-liquid coupling of the coupled solver.
# Species `x` grows at εˣ (qᵛ - qᵛ⁺ˣ) / ξˣ in the absence of the coupling, so εˣ / ξˣ is its
# phase relaxation rate (see `p3_phase_relaxation_rate`). Shared by the coupled solver and
# `p3_phase_relaxation_rate`, so that ωᶜ is the rate that drives P3's own condensation.
@inline function p3_vapor_relaxation_coefficients(p3, qᶜˡ, qʳ, nʳ, qⁱ, qʷⁱ, nⁱ, qᵛ⁺ˡ, qᵛ⁺ⁱ,
                                                  T, P, ρ, constants, transport, q,
                                                  μᶜˡ, λᶜˡ, nᶜˡ_bounded, lookups, rain = nothing)
    FT = typeof(qᶜˡ)
    Rᵛ = FT(vapor_gas_constant(constants))
    ℒˡ = vaporization_latent_heat(constants, T)
    ℒⁱ = sublimation_latent_heat(constants, T)
    cᵖᵈ = p3_dry_air_heat_capacity(constants, FT)
    inverse_dry_air_heat_capacity = @withmath p3.arithmetic 1 / cᵖᵈ

    dqᵛ⁺ˡ_dT = qᵛ⁺ˡ * saturation_vapor_pressure_log_slope(T, constants, PlanarLiquidSurface())
    dqᵛ⁺ⁱ_dT = qᵛ⁺ⁱ * saturation_vapor_pressure_log_slope(T, constants, PlanarIceSurface())
    # Psychrometric correction factors over liquid (ξˡ) and ice (ξⁱ) surfaces.
    ξˡ = 1 + ℒˡ * dqᵛ⁺ˡ_dT * inverse_dry_air_heat_capacity
    ξⁱ = 1 + ℒⁱ * dqᵛ⁺ⁱ_dT * inverse_dry_air_heat_capacity

    cloud_relaxation = cloud_relaxation_coefficient(p3.cloud_relaxation, p3, ξˡ, qᶜˡ, ρ, transport.Dᵛ,
                                                    μᶜˡ, λᶜˡ, nᶜˡ_bounded)
    # Both relaxation coefficients are gated on their own species; skipping them where
    # that species is absent spares the rain ventilation table read and the ice density
    # and ventilation evaluation (see `p3_phase1_rates`).
    qᵐⁱⁿ = p3.minimum_mass_fraction
    rain_relaxation = max(0, qʳ) >= qᵐⁱⁿ ?
                      rain_vapor_relaxation_coefficient(p3, qʳ, nʳ, ρ, transport, rain) : zero(FT)
    # `qⁱ` is the dry ice mass; `qⁱ_total` and `Fˡ` gate the relaxation and tiny-mass overrides.
    qⁱ_total = total_ice_mass(qⁱ, qʷⁱ)
    Fˡ = lookups.Fˡ
    # The dry-ice and wet-ice relaxation coefficients share the same
    # `ice_vapor_relaxation_coefficient` and select mutually exclusive liquid-fraction
    # regimes (dry ice below the wet-ice threshold, liquid-coated ice at or above it),
    # so evaluate the coefficient — which carries a `density()` and a
    # ventilation-table lookup — once.
    ice_relaxation_active = qⁱ_total >= qᵐⁱⁿ
    ice_relaxation = ice_relaxation_active ?
                     ice_vapor_relaxation_coefficient(p3, nⁱ, T, P, ρ, constants, transport, q,
                                                      lookups) : zero(FT)
    dry_ice_relaxation = ifelse(
        ice_relaxation_active & (Fˡ < p3.process_rates.liquid_fraction_clipping_threshold),
        ice_relaxation, zero(FT))
    # The wet-ice surface condenses vapor as liquid, so it couples through `ξˡ`
    # (like cloud), not through the Bergeron coupling.
    coating_relaxation = ifelse(
        ice_relaxation_active & (Fˡ >= p3.process_rates.liquid_fraction_clipping_threshold),
        ice_relaxation, zero(FT))

    ice_liquid_coupling = @withmath p3.arithmetic (1 + ℒⁱ * dqᵛ⁺ˡ_dT * inverse_dry_air_heat_capacity) / ξⁱ
    return (; cloud_relaxation, rain_relaxation, dry_ice_relaxation, coating_relaxation,
            ice_liquid_coupling, ξˡ, ξⁱ, ℒˡ, ℒⁱ, Rᵛ, qⁱ_total, Fˡ)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute cloud, rain, and ice diffusional growth rates using a shared
semi-analytic saturation adjustment, in the `SCF = SPF = 1` limit; the subgrid
cloud/precipitation fraction framework is handled separately.
"""
@inline function coupled_saturation_adjustment_rates(p3, qᶜˡ, qʳ, nʳ, qⁱ, qʷⁱ, nⁱ,
                                                     qᵛ, qᵛ⁺ˡ, qᵛ⁺ⁱ, Fᶠ, ρᶠ, T, P, ρ,
                                                     constants, transport, q,
                                                     μᶜˡ, λᶜˡ, nᶜˡ_bounded,
                                                     temperature_tendency,
                                                     pressure_tendency,
                                                     lookups = p3_ice_lookups(p3, qⁱ, qʷⁱ, nⁱ, Fᶠ, ρᶠ, ρ),
                                                     Γ = nothing,
                                                     rain = nothing, distribution = nothing)
    FT = typeof(qᶜˡ)
    parameters = p3.process_rates
    floors = parameters.floors
    τ = max(parameters.sink_limiting_timescale, eps(FT))
    coefficients = p3_vapor_relaxation_coefficients(p3, qᶜˡ, qʳ, nʳ, qⁱ, qʷⁱ, nⁱ, qᵛ⁺ˡ, qᵛ⁺ⁱ,
                                                    T, P, ρ, constants, transport, q,
                                                    μᶜˡ, λᶜˡ, nᶜˡ_bounded, lookups, rain)
    cloud_relaxation = coefficients.cloud_relaxation
    rain_relaxation = coefficients.rain_relaxation
    dry_ice_relaxation = coefficients.dry_ice_relaxation
    coating_relaxation = coefficients.coating_relaxation
    ice_liquid_coupling = coefficients.ice_liquid_coupling
    ξˡ = coefficients.ξˡ
    ξⁱ = coefficients.ξⁱ
    ℒˡ = coefficients.ℒˡ
    qⁱ_total = coefficients.qⁱ_total
    Fˡ = coefficients.Fˡ

    total_relaxation = max(cloud_relaxation + rain_relaxation +
                           dry_ice_relaxation * ice_liquid_coupling + coating_relaxation,
                           FT(floors.rate_scale))
    weights = growth_weights(total_relaxation, τ, p3.arithmetic)
    # `qᵛ`, `qᵛ⁺ˡ`, `qᵛ⁺ⁱ` arrive already adjusted by the G&M step in
    # `compute_p3_process_rates`, so the local diagnostic vapor excess here is
    # the post-G&M value, not the host-advected `δqᵛ⁺ˡ`.
    vapor_excess = qᵛ - qᵛ⁺ˡ
    bergeron_driver = -(qᵛ⁺ˡ - qᵛ⁺ⁱ) * ice_liquid_coupling * dry_ice_relaxation
    external_driver = external_vapor_excess_forcing(qᵛ⁺ˡ, PlanarLiquidSurface(), T, P, temperature_tendency,
                                                    pressure_tendency, constants, p3.arithmetic)
    total_driver = external_driver + bergeron_driver

    raw_ice_growth = @withmath p3.arithmetic growth_share(dry_ice_relaxation, ξⁱ, total_driver, vapor_excess,
                                                          weights, p3.arithmetic) +
                                             (qᵛ⁺ˡ - qᵛ⁺ⁱ) * dry_ice_relaxation / ξⁱ
    # With the subgrid distribution of every process, the dry ice exchanges vapor in each part of the cell at the
    # local vapor excesses and against the cloud liquid of that part
    raw_ice_growth = subgrid_ice_growth(distribution, raw_ice_growth, coefficients, external_driver,
                                        rain_relaxation + coating_relaxation, τ)
    # Dry ice does not grow by deposition above freezing, where it melts; it can still sublimate.
    # Ice that does not grow takes no vapor, so its share goes to the liquid growths below. Its own
    # growth is not recomputed with the smaller total, which could turn it into spurious sublimation.
    # The Bergeron driver is zero here, because qᵛ⁺ⁱ = qᵛ⁺ˡ above freezing.
    no_deposition = (T > parameters.freezing_temperature) & (raw_ice_growth > 0)
    raw_ice_growth = ifelse(no_deposition, zero(FT), raw_ice_growth)
    liquid_relaxation = max(cloud_relaxation + rain_relaxation + coating_relaxation, FT(floors.rate_scale))
    total_relaxation = ifelse(no_deposition, liquid_relaxation, total_relaxation)
    weights = growth_weights(total_relaxation, τ, p3.arithmetic)

    # Cloud liquid sees the subgrid supersaturation correlation Γ, when a subgrid model supplies it
    cloud_excess = cloud_vapor_excess(Γ, vapor_excess)
    raw_cloud_growth = growth_share(cloud_relaxation, ξˡ, total_driver, cloud_excess, weights, p3.arithmetic)
    raw_rain_growth = growth_share(rain_relaxation, ξˡ, total_driver, vapor_excess, weights, p3.arithmetic)
    # Liquid-on-ice coating uses `ξˡ` (like cloud) since the surface condenses
    # vapor as liquid; no Bergeron contribution because the surface is already
    # at liquid saturation.
    raw_coating_growth = growth_share(coating_relaxation, ξˡ, total_driver, vapor_excess, weights, p3.arithmetic)

    𝒮ˡ = @withmath p3.arithmetic vapor_excess / max(qᵛ⁺ˡ, FT(floors.divisor))
    𝒮ⁱ = @withmath p3.arithmetic qᵛ / max(qᵛ⁺ⁱ, FT(floors.divisor)) - 1
    # Each tiny-mass clause below gates on its own reservoir: `qᶜˡ` for cloud, `qʳ` for
    # rain, and the total ice mass `qⁱ_total` (computed above) for both ice clauses.
    tiny_mass = parameters.tiny_mass_evaporation_threshold
    subsaturated = -parameters.subsaturation_evaporation_threshold
    𝒮ˡᶜ = @withmath p3.arithmetic cloud_excess / max(qᵛ⁺ˡ, FT(floors.divisor))
    raw_cloud_growth = @withmath p3.arithmetic ifelse((𝒮ˡᶜ < subsaturated) & (qᶜˡ < tiny_mass),
                                                      -qᶜˡ / τ, raw_cloud_growth)
    raw_rain_growth = @withmath p3.arithmetic ifelse((𝒮ˡ < subsaturated) & (qʳ < tiny_mass),
                                                     -qʳ / τ, raw_rain_growth)
    # Match the cloud/rain branches above: do NOT clamp the prognostic
    # before the sign flip. When advection leaves qⁱ or qʷⁱ slightly negative,
    # the override should produce a positive deposition/coating-condensation
    # rate so the `deposition` and `coating_condensation` caps below can pull mass back
    # from vapor and restore the field. The qᵛ/τ caps still bound the magnitude.
    raw_ice_growth = @withmath p3.arithmetic ifelse((𝒮ⁱ < subsaturated) & (qⁱ_total < tiny_mass) &
                                                    (Fˡ < parameters.liquid_fraction_clipping_threshold),
                                                     -qⁱ / τ, raw_ice_growth)
    # Wet-ice tiny-mass instant evaporation of the liquid coating.
    raw_coating_growth = @withmath p3.arithmetic ifelse((𝒮ⁱ < subsaturated) & (qⁱ_total < tiny_mass) &
                                                        (Fˡ >= parameters.liquid_fraction_clipping_threshold),
                                                         -qʷⁱ / τ, raw_coating_growth)

    maximum_vapor_uptake_rate = @withmath p3.arithmetic max(0, qᵛ) / τ
    condensation = @withmath p3.arithmetic clamp(raw_cloud_growth,  -max(0, qᶜˡ) / τ, maximum_vapor_uptake_rate)
    rain_condensation = min(max(0, raw_rain_growth), maximum_vapor_uptake_rate)
    rain_evaporation = @withmath p3.arithmetic min(max(0, -raw_rain_growth), max(0, qʳ) / τ)

    is_sublimation = raw_ice_growth < 0
    ℂᵈⁱᶠᶠ₁ = p3.process_rates.calibration_factor_deposition
    ℂᵈⁱᶠᶠ₂ = p3.process_rates.calibration_factor_sublimation
    calibration = ifelse(is_sublimation, ℂᵈⁱᶠᶠ₂, ℂᵈⁱᶠᶠ₁)
    deposition_raw = raw_ice_growth * calibration
    # Sublimation is limited to the dry ice mass per unit time, `qⁱ / τ`.
    deposition = @withmath p3.arithmetic clamp(deposition_raw,  -max(0, qⁱ) / τ, maximum_vapor_uptake_rate)

    coating_condensation = min(max(0, raw_coating_growth), maximum_vapor_uptake_rate)
    coating_evaporation = @withmath p3.arithmetic min(max(0, -raw_coating_growth), max(0, qʷⁱ) / τ)

    return P3CoupledVaporRates{FT}(condensation, rain_evaporation, rain_condensation,
                                   deposition, coating_condensation, coating_evaporation,
                                   cloud_relaxation, rain_relaxation, dry_ice_relaxation)
end

# The vapor growth of dry ice over the subgrid distribution. The ice fills the cell; at each point it grows as on the
# grid mean, at the local vapor excess over liquid δ, the local excess over ice δⁱ (whose difference Δ = δⁱ - δ replaces
# qᵛ⁺ˡ - qᵛ⁺ⁱ, also in the Bergeron driver) and the local total relaxation ε, whose cloud liquid relaxes at r εᶜˡ:
#
#   G = (εⁱ / ε) [D (1 - ϖ / ε) + δ ϖ] / ξⁱ + Δ εⁱ / ξⁱ,   D = D̄ - Δ c εⁱ,   ϖ = (1 - e^{-ε τ}) / τ,
#
# with ϖ the transient response over the time scale τ.
#
# In the saturated part s > 0 the cloud liquid is the placed equilibrium condensate, so δ = (1 - λ) s,
# δⁱ = bᵢ + (βⁱᵢ - ξⁱˡ λ / ξˡ) s and r(s) = (χ / f⁺)^{2/3} (χ s / ⟨s⁺⟩)^{1/3} (ε ∝ Nᶜˡ^{2/3} qᶜˡ^{1/3} at a fixed droplet
# shape): G is integrated over s with the Gauss-Legendre rule of the placement. G is linear in δⁱ at given ε, so the
# residual of the excess over ice, independent of s, averages out exactly. In the subsaturated part the cloud liquid
# is uniform, r = ψ, so G is evaluated at the part's moments (`ice_exchange_parts`), weighted by its fraction. With
# the same relaxation everywhere (no cloud liquid) the sum is the grid-mean rate; it differs where the cloud liquid
# of the saturated part takes the vapor excess there faster than the ice does, while the ice of the subsaturated
# part takes its own excess alone. The ice of each part relaxes at its own εⁱ±, εⁱ times its relative ice
# (`ice_part_scales`: the ice placed with its covariance with the excess over ice, its number with its mass).
# `uniform_relaxation` is the relaxation of the rain and the liquid coating, which fill the cell.
@inline subgrid_ice_growth(::Nothing, grid_mean, args...) = grid_mean

# G at one point. Its limit without relaxation, ε → 0, is taken exactly and no rate is a divisor there: the ice is
# part of the total (εⁱ c ≤ ε), so its share εⁱ / ε is then zero, and ϖ / ε → 1 (ϖ is formed with `expm1`, so that
# 1 - ϖ / ε vanishes with ε τ instead of rounding to 1).
@inline function local_ice_growth(ice_relaxation, ice_liquid_coupling, ξⁱ, total_relaxation, τ, external_driver,
                                  vapor_excess, excess_difference)
    transient_response = -expm1(-total_relaxation * τ) / τ
    share = safe_ratio(ice_relaxation, total_relaxation, zero(total_relaxation))
    relative_transient_response = safe_ratio(transient_response, total_relaxation, one(total_relaxation))
    driver = external_driver - excess_difference * ice_liquid_coupling * ice_relaxation
    return share * (driver * (1 - relative_transient_response) + vapor_excess * transient_response) / ξⁱ +
           excess_difference * ice_relaxation / ξⁱ
end

@inline function subgrid_ice_growth(d, grid_mean, coefficients, external_driver, uniform_relaxation, τ)
    FT = typeof(grid_mean)
    # The quadrature of the saturated part is skipped where the grid mean is taken, and where there is no ice: every
    # term of the growth is then a product with a dry-ice relaxation rate that is zero (see `subgrid_microphysics.jl`)
    d.degenerate && return grid_mean
    scale⁺, scale⁻ = ice_part_scales(d)
    εⁱ⁺ = coefficients.dry_ice_relaxation * scale⁺
    εⁱ⁻ = coefficients.dry_ice_relaxation * scale⁻
    (εⁱ⁺ == 0) & (εⁱ⁻ == 0) && return zero(FT)
    c = coefficients.ice_liquid_coupling
    ξⁱ = coefficients.ξⁱ
    εᶜˡ = coefficients.cloud_relaxation

    # The saturated part, over s
    s⁺ = d.positive_excess
    # The droplets' relaxation at s is εᶜˡ (χ / f⁺)^(2/3) (χ s / s⁺)^(1/3): the liquid χ q̄ᶜˡ is placed over the saturated
    # fraction f⁺ in proportion to s. Its coefficient εᶜˡ χ / (f⁺^(2/3) s⁺^(1/3)) is one ratio, with each power taken
    # before the division: in a strongly subsaturated cell f⁺ and s⁺ are subnormal, and χ / s⁺ alone overflows,
    # so that a cell without cloud liquid (εᶜˡ = 0) multiplied zero by infinity. A rate that overflows still has its
    # limit in `local_ice_growth`.
    one_third = convert(FT, 1//3)
    droplet_relaxation = safe_ratio(εᶜˡ * max(0, d.χ),
                                    positive_power(d.f⁺, convert(FT, 2//3)) * positive_power(s⁺, one_third),
                                    zero(FT))
    λⁱ = d.ξⁱˡ * d.λ / d.ξˡ
    saturated = positive_part_quadrature(d) do s, i
        @inbounds βⁱᵢ = d.βⁱ[i]
        @inbounds bᵢ = d.mⁱ[i] - βⁱᵢ * d.m[i]
        ε = uniform_relaxation + εⁱ⁺ * c + droplet_relaxation * positive_power(s, one_third)
        δ = (1 - d.λ) * s
        δⁱ = bᵢ + (βⁱᵢ - λⁱ) * s
        local_ice_growth(εⁱ⁺, c, ξⁱ, ε, τ, external_driver, δ, δⁱ - δ)
    end

    # The subsaturated part, at its moments
    _, part = ice_exchange_parts(d)
    ε⁻ = uniform_relaxation + εⁱ⁻ * c + εᶜˡ * d.subsaturated_share
    subsaturated = local_ice_growth(εⁱ⁻, c, ξⁱ, ε⁻, τ, part.P * external_driver, part.Pδ, part.Pδⁱ - part.Pδ)

    return saturated + subsaturated
end

#####
##### Phase relaxation rate ωᶜ = ωˡ + ωⁱ (see `AtmosphereModels.phase_relaxation_rate`)
#####
#
# The coupled solver grows species x at εˣ (qᵛ - qᵛ⁺ˣ) / ξˣ, before the coupling between species,
# with the vapor relaxation coefficients εˣ of `p3_vapor_relaxation_coefficients`. For cloud
# liquid, with gamma-distributed droplets of number concentration Nᶜˡ, shape μᶜˡ and slope λᶜˡ,
#
#   εˡ = 2π Dᵛ Nᶜˡ (μᶜˡ + 1) / λᶜˡ = 4π Dᵛ Nᶜˡ r̄,   r̄ = (μᶜˡ + 1) / (2λᶜˡ) the mean radius,
#
# and ξˡ = 1 + ℒˡ (∂qᵛ⁺ˡ/∂T) / cᵖᵈ is the psychrometric correction for the latent heating of the
# drops. The phase relaxation rates are the coefficients of the vapor excess in the condensation
# rates:
#
#   ωˡ = εˡ / ξˡ,   ωᵈⁱ = ℂᵈⁱᶠᶠ₁ εⁱ / ξⁱ,   ωʷⁱ = εʷⁱ / ξˡ,   ωⁱ = ωᵈⁱ + ωʷⁱ,   ωᶜ = ωˡ + ωⁱ,
#
# with εⁱ the dry-ice and εʷⁱ the liquid-coated-ice coefficient (one of them is zero) and ℂᵈⁱᶠᶠ₁
# the deposition calibration factor. With `CondensationTimescaleRelaxation` εˡ = ξˡ / τ, so that
# ωˡ = 1 / τ with τ the condensation timescale of the cloud droplets. Rain is not condensate that the subgrid condensation acts
# on and is not included. The same εˡ and ξˡ drive `coupled_saturation_adjustment_rates`.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the phase relaxation rates `(; ωˡ, ωⁱ, ωᶜ, ωʷⁱ, ωᵈⁱ)` [s⁻¹] of P3 at density `ρ`, microphysical state
`ℳ` and thermodynamic state `𝒰`, the coefficients of the vapor excess in the rates of vapor exchange:

- `ωˡ`, of the condensation of cloud liquid: ``4π Dᵛ Nᶜˡ r̄ / ξˡ`` with `DiffusionalGrowthRelaxation`, and
  ``1 / τ``, ``τ`` the condensation timescale of the cloud droplets, with `CondensationTimescaleRelaxation`;
- `ωᵈⁱ`, of the deposition on dry ice, and `ωʷⁱ`, of the condensation on the liquid coating of ice;
- `ωⁱ`, of the ice, ``ωᵈⁱ + ωʷⁱ``, and `ωᶜ`, of all of the condensate, ``ωˡ + ωⁱ``.
"""
@inline function p3_phase_relaxation_rates(p3, ρ, ℳ, 𝒰, constants)
    T = temperature(𝒰, constants)
    ρᵗʰ = density(𝒰, constants)
    q = 𝒰.moisture_mass_fractions
    P = air_pressure(𝒰, constants)
    qᵛ⁺ˡ = saturation_specific_humidity(T, ρᵗʰ, constants, PlanarLiquidSurface())
    qᵛ⁺ⁱ = p3_ice_saturation_specific_humidity(T, ρᵗʰ, constants, p3.process_rates.freezing_temperature, qᵛ⁺ˡ)
    transport = air_transport_properties(T, P, constants, p3.arithmetic)

    properties = p3_process_properties(p3, ρ, ℳ)
    cloud = diagnose_cloud_size_distribution(p3, ℳ.qᶜˡ, ℳ.nᶜˡ, ρ)
    qʷⁱ = active_liquid_on_ice(p3, ℳ.qʷⁱ)
    lookups = p3_ice_lookups(p3, ℳ.qⁱ, qʷⁱ, properties.nⁱ, properties.Fᶠ, properties.Fˡ, properties.ρᶠ, ρ)

    coefficients = p3_vapor_relaxation_coefficients(p3, ℳ.qᶜˡ, ℳ.qʳ, ℳ.nʳ, ℳ.qⁱ, qʷⁱ, properties.nⁱ,
                                                    qᵛ⁺ˡ, qᵛ⁺ⁱ, T, P, ρ, constants, transport, q,
                                                    cloud.μᶜˡ, cloud.λᶜˡ, cloud.nᶜˡ, lookups)

    return phase_relaxation_rates(p3, coefficients)
end

@inline function phase_relaxation_rates(p3, coefficients)
    ℂᵈⁱᶠᶠ₁ = p3.process_rates.calibration_factor_deposition
    ωˡ = cloud_phase_relaxation_rate(p3.cloud_relaxation, p3, coefficients)
    ωʷⁱ = @withmath p3.arithmetic coefficients.coating_relaxation / coefficients.ξˡ
    ωᵈⁱ = @withmath p3.arithmetic ℂᵈⁱᶠᶠ₁ * coefficients.dry_ice_relaxation / coefficients.ξⁱ
    ωⁱ = ωᵈⁱ + ωʷⁱ
    return (; ωˡ, ωⁱ, ωᶜ = ωˡ + ωⁱ, ωʷⁱ, ωᵈⁱ)
end
