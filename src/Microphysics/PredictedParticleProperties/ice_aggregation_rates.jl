@inline ice_rain_collection_lookup(table::IceRainCollection, m̄, λr, Fᶠ, Fˡ, ρᶠ) =
    ice_rain_collection_lookup_at_log(table, log10(m̄), log10(λr), Fᶠ, Fˡ, ρᶠ)

# The same lookup at coordinates whose logarithms the caller already holds.
@inline function ice_rain_collection_lookup_at_log(table::IceRainCollection,
                                                   log_m, log_λ, Fᶠ, Fˡ, ρᶠ)
    # Both rain-ice tables share `(log_m, log_λ, Fᶠ, Fˡ, ρᶠ)` axes
    # by construction, so prep indices once and reuse across evaluations.
    prep = prepare_interpolation(table.mass, log_m, log_λ, Fᶠ, Fˡ, ρᶠ)
    # The table stores rain-ice mass and number kernels as log10;
    # exponentiate to recover physical values.
    return exp10(evaluate_at(table.mass, prep)),
           exp10(evaluate_at(table.number, prep))
end

#####
##### Phase 2: Ice aggregation
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute ice self-collection (aggregation) rate using proper collision kernel.

Ice particles collide and stick together, reducing number concentration
without changing total mass. The collision kernel is:

```math
K(D_1, D_2) = E^{ii} × \\frac{π}{4}(D_1 + D_2)^2 × |\\mathbb{W}_1 - \\mathbb{W}_2|
```

The number tendency is:

```math
\\frac{dn^i}{dt} = -\\frac{ρ}{2} ∫∫ K(D_1, D_2) N'(D_1) N'(D_2) dD_1 dD_2
```

The ρ factor converts the volumetric collision kernel [m³/s] to the
mass-specific number tendency [1/kg/s] when nⁱ is in [1/kg].

The sticking efficiency ``E^{ii}`` increases with temperature (more sticky near 0°C).
See [Morrison and Milbrandt (2015a)](@cite Morrison2015parameterization).

# Arguments
- `p3`: P3 microphysics scheme (provides parameters)
- `qⁱ`: Ice mass fraction [kg/kg]
- `nⁱ`: Ice number concentration [1/kg]
- `T`: Temperature [K]
- `Fᶠ`: Rime fraction [-]
- `ρᶠ`: Rime density [kg/m³]
- `ρ`: Air density [kg/m³]

# Returns
- Rate of ice number loss [1/kg/s] (positive magnitude; sign applied in tendency assembly)
"""
@inline function ice_aggregation_rate(p3, qⁱ, nⁱ, T, Fᶠ, ρᶠ, ρ, qʷⁱ = zero(typeof(qⁱ)),
                                      lookups = p3_ice_lookups(p3, qⁱ, qʷⁱ, nⁱ, Fᶠ, ρᶠ, ρ))
    FT = typeof(qⁱ)
    parameters = p3.process_rates

    ℂᵃᵍᵍʳ₁ = parameters.maximum_aggregation_efficiency
    ℂᵃᵍᵍʳ₂ = parameters.minimum_aggregation_efficiency
    ℂᵃᵍᵍʳ₃ = parameters.aggregation_efficiency_ramp_start_temperature
    ℂᵃᵍᵍʳ₄ = parameters.aggregation_efficiency_ramp_end_temperature
    ℂᵃᵍᵍʳ₅ = parameters.minimum_aggregation_rime_fraction
    ℂᵃᵍᵍʳ₆ = parameters.maximum_aggregation_rime_fraction

    qⁱ_total = total_ice_mass(qⁱ, qʷⁱ)
    nⁱ₊ = max(nⁱ, p3.minimum_number_per_unit_mass)

    # Aggregation is gated on bulk ice mass only, with the number floored at
    # `minimum_number_per_unit_mass` before the collection kernel is evaluated.
    aggregation_active = qⁱ_total >= p3.minimum_mass_fraction
    aggregation_active || return zero(FT)

    # Temperature-dependent sticking efficiency (linear ramp)
    # Cold ice is less sticky, near-melting ice is very sticky
    # The ramp slope (ℂᵃᵍᵍʳ₁ - ℂᵃᵍᵍʳ₂) / (ℂᵃᵍᵍʳ₄ - ℂᵃᵍᵍʳ₃) is materialized in `ProcessRate`.
    temperature_slope = parameters.aggregation_efficiency_temperature_slope
    aggregation_efficiency = clamp(ℂᵃᵍᵍʳ₂ + (T - ℂᵃᵍᵍʳ₃) * temperature_slope, ℂᵃᵍᵍʳ₂, ℂᵃᵍᵍʳ₁)

    # Rime-fraction limiter (Eii_fact): shut off aggregation for heavily rimed ice
    # Eii_fact = 1 for Fᶠ<0.6, a linear ramp to 0 for 0.6≤Fᶠ<0.9, and 0 for Fᶠ≥0.9
    # 1 / (ℂᵃᵍᵍʳ₆ - ℂᵃᵍᵍʳ₅) is materialized in `ProcessRate`.
    inverse_aggregation_rime_fraction_range = parameters.inverse_aggregation_rime_fraction_range
    rime_fraction_factor = clamp(1 - (Fᶠ - ℂᵃᵍᵍʳ₅) * inverse_aggregation_rime_fraction_range, 0, 1)
    aggregation_efficiency *= rime_fraction_factor

    # PSD-integrated self-collection kernel (E-free) from lookup table.
    aggregation_kernel_value = evaluate_at(p3.ice.collection.aggregation, lookups.prep)

    # Collection kernel with temperature-dependent sticking efficiency
    mean_collection_kernel = aggregation_efficiency * aggregation_kernel_value

    # Number loss rate: ρ × K × n² × rhofaci (positive magnitude)
    # The ρ factor converts the volumetric kernel [m³/s] to mass-specific
    # tendency [1/kg/s]. The 1/2 self-collection factor is already included in the
    # tabulated kernel, which stores the half-integral.
    # Sign convention: returns positive; caller subtracts in tendency assembly.
    # The density correction uses the ice reference density (P=600 hPa, T=-20°C), not
    # the rain reference; see `p3_ice_lookups`.
    rate = ρ * mean_collection_kernel * nⁱ₊^2 * lookups.ρ_correction

    return rate
end
