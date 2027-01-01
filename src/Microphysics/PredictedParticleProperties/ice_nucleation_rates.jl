#####
##### Ice nucleation (deposition and immersion freezing)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute ice nucleation rate from deposition/condensation freezing.

New ice crystals nucleate when temperature is below a threshold and the air
is supersaturated with respect to ice. Uses [Cooper (1986)](@cite Cooper1986).
Nucleation acts in the fraction of the cell where the excess over ice reaches its
threshold (`nucleating_fraction`): all of the cell or none of it without a subgrid
distribution, in which the vapor passed in is the value of the whole cell.

# Arguments
- `p3`: P3 microphysics scheme (provides parameters)
- `T`: Temperature [K]
- `qᵛ`: Vapor mass fraction [kg/kg]
- `qᵛ⁺ⁱ`: Saturation vapor mass fraction over ice [kg/kg]
- `nⁱ`: Current ice number concentration [1/kg]
- `ρ`: Air density [kg/m³]
- `distribution`: Subgrid distribution of `subgrid_process_distribution`, or `nothing`
- `qᵛ⁺ˡ`: Saturation vapor mass fraction over liquid [kg/kg], on which the distribution is centred

# Returns
- Tuple `(nucleated_mass_rate, nucleated_number_rate, fraction)`: mass rate [kg/kg/s], number rate [1/kg/s],
  and the nucleating fraction of the cell, which sets the time scale ``τ / f`` of the relaxation that
  `compute_p3_process_rates` advances by backward Euler
"""
@inline function deposition_nucleation_rate(p3, T, qᵛ, qᵛ⁺ⁱ, nⁱ, ρ, distribution, qᵛ⁺ˡ)
    FT = typeof(T)
    parameters = p3.process_rates

    ℂⁿᵘᶜˡ₁ = parameters.ice_nucleation_temperature_threshold
    ℂⁿᵘᶜˡ₂ = parameters.ice_nucleation_supersaturation_threshold
    ℂⁿᵘᶜˡ₃ = parameters.maximum_ice_nucleation_concentration
    ℂⁿᵘᶜˡ₄ = parameters.ice_nucleation_timescale
    ℂⁿᵘᶜˡ₅ = parameters.ice_nucleation_coefficient
    ℂⁿᵘᶜˡ₆ = parameters.ice_nucleation_temperature_coefficient
    ℂᶠᵒʳᵐ₁ = parameters.nucleated_ice_mass
    freezing_temperature = parameters.freezing_temperature
    floors = parameters.floors

    # The fraction of the cell at or above the supersaturation threshold over ice (the threshold is inclusive)
    fraction = nucleating_fraction_below(ℂⁿᵘᶜˡ₁, T, distribution, qᵛ, qᵛ⁺ˡ, qᵛ⁺ⁱ, ℂⁿᵘᶜˡ₂,
                                         floors.saturation_mass_fraction, p3.arithmetic)
    nucleation_active = (T < ℂⁿᵘᶜˡ₁) & (fraction > 0)

    # Number density of ice-nucleating particles, Nⁱⁿᵖ = ℂⁿᵘᶜˡ₅ exp(ℂⁿᵘᶜˡ₆ (T₀ - T)) [1/m³]
    # (Cooper 1986, ℂⁿᵘᶜˡ₅ = 5 m⁻³), capped at ℂⁿᵘᶜˡ₃, and per unit mass nⁱⁿᵖ = Nⁱⁿᵖ / ρ [1/kg]
    supercooling = freezing_temperature - T
    Nⁱⁿᵖ = min(ℂⁿᵘᶜˡ₅ * exp(ℂⁿᵘᶜˡ₆ * supercooling), ℂⁿᵘᶜˡ₃)
    nⁱⁿᵖ = @withmath p3.arithmetic Nⁱⁿᵖ / ρ

    # Explicit relaxation of the ice number toward nⁱⁿᵖ over ℂⁿᵘᶜˡ₄ (stored inverse) in the nucleating
    # fraction of the cell; advanced by backward Euler over the stage in `compute_p3_process_rates`
    nucleated_number_rate = max(0, nⁱⁿᵖ - nⁱ) * parameters.inverse_ice_nucleation_timescale * fraction

    # Mass nucleation rate
    nucleated_mass_rate = nucleated_number_rate * ℂᶠᵒʳᵐ₁

    # Use one threshold on the number rate for both moments.
    active = nucleation_active & (nucleated_number_rate >= floors.rate_scale)
    nucleated_number_rate = ifelse(active, nucleated_number_rate, zero(FT))
    nucleated_mass_rate = ifelse(active, nucleated_mass_rate, zero(FT))

    return nucleated_mass_rate, nucleated_number_rate, fraction
end

# The nucleating fraction where nucleation can act, below the temperature threshold `T★`: above it both rates are
# zero whatever the fraction. The fraction of a subgrid distribution is a quadrature, skipped there (an early return,
# see `subgrid_microphysics.jl`); without a distribution the fraction is the cell's, evaluated everywhere.
@inline nucleating_fraction_below(T★, T, distribution::Nothing, args...) = nucleating_fraction(distribution, args...)

@inline function nucleating_fraction_below(T★, T, distribution, args...)
    T < T★ || return zero(T)
    return nucleating_fraction(distribution, args...)
end

@inline function immersion_freezing_rate_coefficient(nucleation_rate_coefficient,
                                                     droplet_volume,
                                                     temperature_exponent_coefficient,
                                                     supercooling,
                                                     maximum_multiplier,
                                                     divisor_floor, arithmetic = IEEEArithmetic())
    FT = typeof(nucleation_rate_coefficient + droplet_volume +
                temperature_exponent_coefficient + supercooling + maximum_multiplier)
    # Evaluated in the log domain, and not as `per_drop * exp(a ΔT)`: at large
    # supercooling `exp(a ΔT)` overflows on its own while the product with the tiny
    # per-drop coefficient stays well in range, so forming the product directly
    # would saturate to `Inf` and then clamp to `maximum_rate`. In `Float32` with a
    # per-drop coefficient of 1e-25 and `a ΔT = 97.5` that is an 82x error.
    log_rate = log(max(nucleation_rate_coefficient * droplet_volume, FT(divisor_floor))) +
               temperature_exponent_coefficient * supercooling
    # Apply only a common numerical overflow guard. The species-level budget
    # later scales both raw moments together; capping here at 1/τ would prevent
    # newly condensed liquid from participating in the combined budget.
    maximum_rate = @withmath arithmetic sqrt(floatmax(FT)) / max(maximum_multiplier, one(FT))
    return exp(min(log_rate, log(maximum_rate)))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

[Barklie and Gokhale (1959)](@cite BarklieGokhale1959) stochastic immersion
freezing, shared by the cloud and rain paths.

The per-drop freezing probability is `J₀` times the drop volume times
`exp(a ΔT)`, evaluated on a monodisperse drop of mass `q / n_for_mass`. For a
gamma PSD the mass (6th moment) rate carries the correction
``C(μ) = Γ(μ+7)Γ(μ+1)/Γ(μ+4)²``; the number (3rd moment) rate does not.

# Arguments
- `p3`: P3 microphysics scheme (provides parameters)
- `q`: Condensate mass fraction [kg/kg]
- `n_for_mass`: Number per unit mass used for the monodisperse drop mass [1/kg];
  floored, so the drop mass stays finite where the population vanishes
- `n_for_rate`: Number per unit mass the number rate scales with [1/kg]. Cloud
  passes the floored number here as well; rain passes the unfloored one, so a
  vanishing rain population produces no number rate
- `μ`: PSD shape parameter [-]
- `T`: Temperature [K]

# Returns
- Tuple `(frozen_mass_rate, frozen_number_rate)`: mass rate [kg/kg/s] and
  number rate [1/kg/s]
"""
@inline function stochastic_immersion_freezing(p3, q, n_for_mass, n_for_rate, μ, T)
    FT = typeof(q)
    parameters = p3.process_rates

    q₊ = max(0, q)
    psd_correction = psd_correction_spherical_volume(μ, p3.arithmetic)
    ℂⁱᵐᵐᶠ₁ = parameters.maximum_immersion_freezing_temperature
    ℂⁱᵐᵐᶠ₂ = parameters.immersion_freezing_coefficient
    ℂⁱᵐᵐᶠ₃ = parameters.immersion_freezing_nucleation_coefficient

    freezing_active = (T <= ℂⁱᵐᵐᶠ₁) &
                      (q₊ >= p3.minimum_mass_fraction)

    supercooling = max(parameters.freezing_temperature - T, zero(FT))

    # Individual drop mass and volume (monodisperse assumption)
    droplet_volume = @withmath p3.arithmetic (q₊ / n_for_mass) * FT(parameters.inverse_liquid_water_density)

    # The per-drop freezing coefficient (NO psd_correction) is a linear per-second
    # rate. Any numerical cap is applied equally before the two moment products so
    # their ratio is unchanged. The species-level budget in
    # `compute_p3_process_rates` applies one limiting factor to the mass and number
    # rates together, after condensation and competing sinks are included.
    maximum_multiplier = max(q₊ * psd_correction, n_for_rate)
    freezing_rate = immersion_freezing_rate_coefficient(
        ℂⁱᵐᵐᶠ₃, droplet_volume, ℂⁱᵐᵐᶠ₂, supercooling,
        maximum_multiplier, parameters.floors.divisor, p3.arithmetic)

    return (ifelse(freezing_active, q₊ * psd_correction * freezing_rate, zero(FT)),
            ifelse(freezing_active, n_for_rate * freezing_rate, zero(FT)))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute immersion freezing rate of cloud droplets using the
[Barklie and Gokhale (1959)](@cite BarklieGokhale1959) stochastic volume-dependent
freezing parameterization.

The probability per droplet per second of freezing is ``J₀ V_{\\text{drop}} \\exp(a ΔT)``,
where ``J₀ ≈ 2`` m⁻³s⁻¹ is the nucleation rate coefficient (``a = 0.65``) and
``V_{\\text{drop}}`` is the individual droplet volume. For monodisperse cloud droplets
this gives a mass freezing rate proportional to ``(q^{cl})^2 / N^{cl}``, making freezing
negligible for small droplets.

# Arguments
- `p3`: P3 microphysics scheme (provides parameters)
- `qᶜˡ`: Cloud liquid mass fraction [kg/kg]
- `Nᶜˡ`: Cloud droplet number concentration [1/m³]
- `T`: Temperature [K]
- `ρ`: Air density [kg/m³]

# Returns
- Tuple `(frozen_mass_rate, frozen_number_rate)`: mass rate [kg/kg/s] and
  number rate [1/kg/s]
"""
@inline function immersion_freezing_cloud_rate(p3, qᶜˡ, Nᶜˡ, T, ρ)
    # μᶜˡ comes from the local Nᶜˡ (already [1/m³]) via Liu-Daum (2000) rather than
    # from a construction-time value, so the PSD correction varies with the local
    # droplet population. The relation itself is read from `p3.cloud.shape`,
    # the same container the construction-time and prognostic paths use.
    # Nᶜˡ is volumetric; nᶜˡ = Nᶜˡ/ρ is per-mass.
    nᶜˡ = @withmath p3.arithmetic max(Nᶜˡ / ρ, p3.minimum_number_per_unit_mass)
    μᶜˡ = liu_daum_shape_parameter(Nᶜˡ, p3.cloud.shape, p3.arithmetic)
    return stochastic_immersion_freezing(p3, qᶜˡ, nᶜˡ, nᶜˡ, μᶜˡ, T)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute immersion freezing rate of rain drops.

Rain drops freeze when temperature is below a threshold. Uses
[Barklie and Gokhale (1959)](@cite BarklieGokhale1959) stochastic freezing
parameterization.

The PSD correction ``C(\\mu_r) = \\Gamma(\\mu_r+7)\\Gamma(\\mu_r+1)/\\Gamma(\\mu_r+4)^2``
is computed from the actual rain shape parameter ``\\mu_r``, not from a fixed value.

# Arguments
- `p3`: P3 microphysics scheme (provides parameters)
- `qʳ`: Rain mass fraction [kg/kg]
- `nʳ`: Rain number concentration [1/kg]
- `T`: Temperature [K]
- `μʳ`: Rain PSD shape parameter [-] (0 for exponential)

# Returns
- Tuple `(frozen_mass_rate, frozen_number_rate)`: mass rate [kg/kg/s] and
  number rate [1/kg/s]
"""
@inline function immersion_freezing_rain_rate(p3, qʳ, nʳ, T, μʳ)
    # nʳ is already per-mass. The drop mass needs a floored number to stay finite,
    # but the number rate scales with the unfloored one.
    nʳ₊ = max(0, nʳ)
    return stochastic_immersion_freezing(p3, qʳ, max(nʳ₊, p3.minimum_number_per_unit_mass),
                                         nʳ₊, μʳ, T)
end

#####
##### Homogeneous freezing
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Instantaneous homogeneous freezing, shared by the cloud and rain paths: below the
homogeneous freezing threshold the whole population is transferred to ice over
`homogeneous_freezing_timescale`, with no mass-number consistency cap. `n` is a
number per unit mass [1/kg].
"""
@inline function homogeneous_freezing_rate(p3, q, n, T)
    FT = typeof(q)
    parameters = p3.process_rates

    ℂʰᵒᵐᶠ₁ = FT(parameters.homogeneous_freezing_temperature)
    ℂʰᵒᵐᶠ₂ = FT(parameters.homogeneous_freezing_timescale)

    q₊ = max(0, q)
    freezing_active = (T < ℂʰᵒᵐᶠ₁) &
                      (q₊ >= p3.minimum_mass_fraction)

    # A reservoir drain, so it keeps the division (see `compute_p3_process_rates`).
    return @withmath p3.arithmetic (ifelse(freezing_active, q₊ / ℂʰᵒᵐᶠ₂, zero(FT)),
                                    ifelse(freezing_active, n / ℂʰᵒᵐᶠ₂, zero(FT)))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute homogeneous freezing rate of cloud droplets.

Below −40°C (233.15 K) all supercooled cloud liquid freezes instantaneously.
The frozen mass deposits as dense rime at ``ρ_{\\text{rim}} = 900`` kg/m³
(solid ice sphere), following
[Morrison and Milbrandt (2015)](@cite Morrison2015parameterization).

All cloud droplets are transferred to ice; the number rate is
``N_{\\text{hom}} = N^{cl} / (ρ τ_{\\text{hom}})``.

# Arguments
- `p3`: P3 microphysics scheme (provides parameters)
- `qᶜˡ`: Cloud liquid mass fraction [kg/kg]
- `Nᶜˡ`: Cloud droplet number concentration [1/m³]
- `T`: Temperature [K]
- `ρ`: Air density [kg/m³]

# Returns
- Tuple `(frozen_mass_rate, frozen_number_rate)` containing the cloud-to-ice
  mass rate [kg/kg/s] and number rate [1/kg/s]

# Example

```jldoctest
using Breeze.Microphysics.PredictedParticleProperties:
    homogeneous_freezing_cloud_rate
p3 = PredictedParticlePropertiesMicrophysics()
Q, N = homogeneous_freezing_cloud_rate(p3, 1e-3, 100e6, 230.0, 1.2)
round.((Q, N), sigdigits=4)

# output
(0.0001, 8.333e6)
```
"""
@inline homogeneous_freezing_cloud_rate(p3, qᶜˡ, Nᶜˡ, T, ρ) =
    @withmath p3.arithmetic homogeneous_freezing_rate(p3, qᶜˡ, Nᶜˡ / ρ, T)  # Nᶜˡ is [1/m³]; nᶜˡ = Nᶜˡ/ρ

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute homogeneous freezing rate of rain drops.

Below −40°C (233.15 K) all supercooled rain freezes instantaneously.
The frozen mass deposits as dense rime at ``ρ_{\\text{rim}} = 900`` kg/m³,
following
[Morrison and Milbrandt (2015)](@cite Morrison2015parameterization).

# Arguments
- `p3`: P3 microphysics scheme (provides parameters)
- `qʳ`: Rain mass fraction [kg/kg]
- `nʳ`: Rain number concentration [1/kg]
- `T`: Temperature [K]

# Returns
- Tuple `(frozen_mass_rate, frozen_number_rate)` containing the rain-to-ice
  mass rate [kg/kg/s] and number rate [1/kg/s]

# Example

```jldoctest
using Breeze.Microphysics.PredictedParticleProperties:
    homogeneous_freezing_rain_rate
p3 = PredictedParticlePropertiesMicrophysics()
Q, N = homogeneous_freezing_rain_rate(p3, 1e-3, 1e4, 220.0)
round.((Q, N), sigdigits=4)

# output
(0.0001, 1000.0)
```
"""
@inline homogeneous_freezing_rain_rate(p3, qʳ, nʳ, T) =
    homogeneous_freezing_rate(p3, qʳ, max(0, nʳ), T)  # nʳ is already [1/kg]

#####
##### Rime splintering (Hallett-Mossop secondary ice production)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute secondary ice production from rime splintering (Hallett-Mossop effect).

When rimed ice particles accrete supercooled drops, ice splinters are
ejected. This occurs only in a narrow temperature range around -5°C.
See [Hallett and Mossop (1974)](@cite HallettMossop1974).

# Arguments
- `p3`: P3 microphysics scheme (provides parameters)
- `cloud_riming`: Cloud droplet riming rate [kg/kg/s]
- `rain_riming`: Rain riming rate [kg/kg/s]
- `T`: Temperature [K]
- `D_ice`: Mean ice diameter [m]
- `Fˡ`: Liquid fraction on ice [-]
- `surface_T`: Surface-temperature proxy for the warm-season shutoff [K]
- `qᶠ`: Existing rimed-ice mass [kg/kg]

# Returns
- Tuple (qᶜˡ_splintering_rate, qʳ_splintering_rate, n_splintering_rate): the
  cloud- and rain-branch ice mass rates [kg/kg/s] and the total number rate [1/kg/s]
"""
@inline function rime_splintering_rates(p3, cloud_riming, rain_riming, T, D_ice, Fˡ, surface_T, qᶠ)
    FT = typeof(T)
    parameters = p3.process_rates

    ℂᴴᴹ₁ = parameters.minimum_splintering_temperature
    ℂᴴᴹ₂ = parameters.maximum_splintering_temperature
    ℂᴴᴹ₃ = parameters.splintering_temperature_peak
    ℂᴴᴹ₄ = parameters.splintering_rate
    ℂᴴᴹ₅ = parameters.splintering_crystal_mass
    ℂᴴᴹ₆ = parameters.splintering_diameter_threshold
    ℂᴴᴹ₇ = parameters.maximum_splintering_liquid_fraction
    ℂᴴᴹ₈ = parameters.maximum_splintering_surface_temperature
    # Use the Hallett-Mossop splinter crystal mass (D = 10 μm), NOT the nucleated
    # ice mass (D = 2 μm). Splinters are 125× heavier.

    # 1 / (ℂᴴᴹ₃ - ℂᴴᴹ₁) and 1 / (ℂᴴᴹ₂ - ℂᴴᴹ₃) are materialized in `ProcessRate`.
    warm_branch = clamp((T - ℂᴴᴹ₁) * parameters.inverse_splintering_warm_range, zero(FT), one(FT))
    cold_branch = clamp((ℂᴴᴹ₂ - T) * parameters.inverse_splintering_cold_range, zero(FT), one(FT))
    efficiency = ifelse(T <= ℂᴴᴹ₃, warm_branch, cold_branch)

    # Cloud-riming splintering applies only with a single ice category; with more
    # than one, splintering_cloud_riming_scale = 0 disables it.
    scaled_cloud_riming = max(0, cloud_riming) * FT(parameters.splintering_cloud_riming_scale)
    nonnegative_rain_riming = max(0, rain_riming)
    has_rime = qᶠ >= p3.minimum_mass_fraction
    active = (D_ice ≥ ℂᴴᴹ₆) &
             has_rime &
             (Fˡ < ℂᴴᴹ₇) &
             (surface_T < ℂᴴᴹ₈)

    nᶜˡ_splintering_rate = ifelse(active, efficiency * ℂᴴᴹ₄ * scaled_cloud_riming, zero(FT))
    nʳ_splintering_rate = ifelse(active, efficiency * ℂᴴᴹ₄ * nonnegative_rain_riming, zero(FT))
    n_splintering_rate = nᶜˡ_splintering_rate + nʳ_splintering_rate

    qᶜˡ_splintering_rate = nᶜˡ_splintering_rate * ℂᴴᴹ₅
    qʳ_splintering_rate = nʳ_splintering_rate * ℂᴴᴹ₅

    return qᶜˡ_splintering_rate, qʳ_splintering_rate, n_splintering_rate
end

@inline function rime_splintering_rate(p3, cloud_riming, rain_riming, T, D_ice, Fˡ, surface_T, qᶠ)
    qᶜˡ_splintering_rate, qʳ_splintering_rate, n_splintering_rate =
        rime_splintering_rates(p3, cloud_riming, rain_riming, T, D_ice, Fˡ, surface_T, qᶠ)
    return qᶜˡ_splintering_rate + qʳ_splintering_rate, n_splintering_rate
end

# The numbers of cloud droplets and rain drops (per unit mass) that homogeneous freezing can take: of
# the number `n` that the other processes leave, no more than the smallest drops the scheme admits
# (the upper bound of the slope of the size distribution) that carry the mass `q` they leave. That
# mass is a difference, zero or one unit of round-off where the other sinks take the whole reservoir;
# without the bound the round-off would switch the freezing of the whole number on and off. Number
# above the bound stays with the liquid, where `p3_number_relaxations` removes it.
@inline function freezing_cloud_number(p3, n, q, μᶜˡ)
    parameters = p3.process_rates
    _, maximum_slope = cloud_slope_bounds(μᶜˡ, parameters)
    return min(n, cloud_number_from_slope(q, maximum_slope, μᶜˡ, parameters.liquid_water_density))
end

@inline freezing_rain_number(p3, n, q) =
    min(n, rain_number_from_slope(q, p3.process_rates.maximum_rain_slope, p3.process_rates))
