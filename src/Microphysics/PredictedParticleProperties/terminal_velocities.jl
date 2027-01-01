#####
##### Phase 3: Terminal velocities
#####
##### Terminal velocity calculations for rain and ice sedimentation.
##### Rain uses the P3 piecewise Gunn-Kinzer/Beard law with air density correction.
#####

# Concrete return struct, so the pair stays one isbits value on the GPU.
struct RainTerminalVelocities{FT}
    mass_weighted :: FT
    number_weighted :: FT
end

struct CloudTerminalVelocities{FT}
    mass_weighted :: FT
    number_weighted :: FT
end

# Stokes-regime cloud-droplet fall speed, `𝕎(D) = a_cn D²`, with
# `a_cn = g ρʷ / (18 η)` and exponent 2, so the PSD-weighted moments follow from
# Γ(μᶜˡ+b+4)/Γ(μᶜˡ+4) = (μᶜˡ+5)(μᶜˡ+4) for mass and
# Γ(μᶜˡ+b+1)/Γ(μᶜˡ+1) = (μᶜˡ+2)(μᶜˡ+1) for number.
# `rime_density` needs the same mass-weighted speed to form the Cober-List rime-impact
# parameter, so both call these helpers rather than repeating the arithmetic with their
# own gravitational acceleration.
@inline cloud_stokes_prefactor(g, ρᴸ, η, floors, arithmetic = IEEEArithmetic()) =
    @withmath arithmetic g * ρᴸ / (18 * max(η, oftype(η, floors.divisor)))

@inline cloud_mass_weighted_stokes_velocity(stokes_prefactor, μᶜˡ, λᶜˡ, arithmetic = IEEEArithmetic()) =
    @withmath arithmetic stokes_prefactor * (μᶜˡ + 5) * (μᶜˡ + 4) / λᶜˡ^2

@inline cloud_number_weighted_stokes_velocity(stokes_prefactor, μᶜˡ, λᶜˡ, arithmetic = IEEEArithmetic()) =
    @withmath arithmetic stokes_prefactor * (μᶜˡ + 2) * (μᶜˡ + 1) / λᶜˡ^2

# `μᶜˡ` and `λᶜˡ` are the cloud-DSD shape/slope diagnosed by `diagnose_cloud_size_distribution`;
# the caller passes the values already computed in `p3_fall_speed_properties`
# (`properties.μᶜˡ`/`properties.λᶜˡ`) so the fall-speed kernel does not re-diagnose them.
@inline function cloud_terminal_velocities(p3, qᶜˡ, ρ, ν, μᶜˡ, λᶜˡ, constants)
    FT = typeof(qᶜˡ + ρ + ν + μᶜˡ + λᶜˡ)
    η = ν * ρ
    g = p3_gravitational_acceleration(constants, FT)
    stokes_prefactor = cloud_stokes_prefactor(g, p3.process_rates.liquid_water_density, η,
                                              p3.process_rates.floors, p3.arithmetic)
    active = qᶜˡ >= p3.minimum_mass_fraction
    # The two moments share `a_cn / λᶜˡ²`, so divide once.
    scaled_prefactor = @withmath p3.arithmetic stokes_prefactor / λᶜˡ^2
    mass_weighted = scaled_prefactor * (μᶜˡ + 5) * (μᶜˡ + 4)
    number_weighted = scaled_prefactor * (μᶜˡ + 2) * (μᶜˡ + 1)
    return CloudTerminalVelocities{FT}(ifelse(active, mass_weighted, zero(FT)),
                                       ifelse(active, number_weighted, zero(FT)))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute mass- and number-weighted rain terminal velocities together, sharing the
slope-parameter, ρ-correction, and `log10(λ_r)` computations between the two
table lookups.

# Returns
- `RainTerminalVelocities` with fields `mass_weighted`, `number_weighted` [m/s] (positive downward)
"""
@inline function rain_terminal_velocities(p3, qʳ, nʳ, ρ,
                                          ρ⁻ᵅ = fall_speed_density_factor(p3.process_rates, ρ))
    FT = typeof(qʳ)
    parameters = p3.process_rates

    qʳ₊ = max(0, qʳ)
    # (ρ₀/ρ)^α = ρ₀^α ρ^(-α), with ρ₀^α stored and ρ^(-α) = `ρ⁻ᵅ`.
    ρ_correction = rain_air_density_correction(parameters, ρ⁻ᵅ)

    # Same λʳ the process rates use.
    log_slope = log10(rain_slope_parameter(qʳ₊, nʳ, parameters, p3.arithmetic))

    mass_weighted_velocity = p3.rain.velocity_mass(log_slope) * ρ_correction
    number_weighted_velocity = p3.rain.velocity_number(log_slope) * ρ_correction
    active = qʳ₊ >= p3.minimum_mass_fraction

    return RainTerminalVelocities{FT}(ifelse(active, mass_weighted_velocity, zero(FT)),
                                      ifelse(active, number_weighted_velocity, zero(FT)))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute mass-weighted terminal velocity for ice.

Uses pre-computed lookup tables for accurate size-distribution integration.
See [Mitchell (1996)](@cite Mitchell1996powerlaws)
and [Morrison and Milbrandt (2015a)](@cite Morrison2015parameterization).

# Arguments
- `p3`: P3 microphysics scheme (provides parameters)
- `qⁱ`: Ice mass fraction [kg/kg]
- `nⁱ`: Ice number concentration [1/kg]
- `Fᶠ`: Rime mass fraction (qᶠ/qⁱ)
- `ρᶠ`: Rime density [kg/m³]
- `ρ`: Air density [kg/m³]
- `Fˡ`: Liquid fraction (optional, for tabulated lookup)

# Returns
- Mass-weighted fall speed [m/s] (positive downward)
"""
@inline function ice_terminal_velocity_mass_weighted(p3, qⁱ, nⁱ, Fᶠ, ρᶠ, ρ;
                                                     Fˡ=zero(typeof(qⁱ)))
    FT = typeof(qⁱ)
    parameters = p3.process_rates
    fs = p3.ice.fall_speed

    ρ₀ = fs.reference_air_density

    qⁱ₊ = max(0, qⁱ)
    nⁱ₊ = max(nⁱ, p3.minimum_number_per_unit_mass)

    # Mean ice particle mass
    m̄ = @withmath p3.arithmetic qⁱ₊ / nⁱ₊

    ρ_correction = ice_air_density_correction(parameters, ρ₀, ρ, p3.arithmetic)

    # No velocity clamping is applied; the table bounds are sufficient.
    velocity = tabulated_fall_speed(fs.mass_weighted, m̄, Fᶠ, Fˡ,
                                    ρᶠ, ρ_correction, parameters)
    active = qⁱ₊ >= p3.minimum_mass_fraction
    return ifelse(active, velocity, zero(FT))
end

@inline function ice_terminal_velocity_mass_weighted(p3, qⁱ, lookups::P3IceLookups)
    FT = typeof(qⁱ)
    qⁱ₊ = max(0, qⁱ)
    velocity = tabulated_fall_speed(p3.ice.fall_speed.mass_weighted, lookups.prep,
                                    lookups.ρ_correction)
    active = qⁱ₊ >= p3.minimum_mass_fraction
    return ifelse(active, velocity, zero(FT))
end

# Tabulated version: use the four-dimensional ice lookup table. The mass- and
# number-weighted speeds differ only in which table is passed in.
@inline tabulated_fall_speed(table::P3Table4D, m̄, Fᶠ, Fˡ, ρᶠ, ρ_correction, parameters) =
    tabulated_fall_speed(table, ice_table_bracket(table, m̄, Fᶠ, Fˡ, ρᶠ, parameters.floors),
                         ρ_correction)

# Bracketed variant: reuse the interpolation indices and skip the log/clamp setup.
@inline tabulated_fall_speed(table::P3Table4D, prep::PreparedInterpolation, ρ_correction) =
    evaluate_at(table, prep) * ρ_correction

# Concrete return struct, so the pair stays one isbits value on the GPU.
struct IceTerminalVelocities{FT}
    mass_weighted :: FT
    number_weighted :: FT
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute both ice terminal velocities (mass- and number-weighted) in a single call,
sharing the mean particle mass, the air density correction, and the 4D
interpolation indices between the two table reads.

[`ice_terminal_velocity_mass_weighted`](@ref) remains available for the one
caller that needs the mass-weighted speed alone.

See [Heymsfield et al. (2007)](@cite HeymsfieldEtAl2007) for the density correction exponent
and [Morrison and Milbrandt (2015a)](@cite Morrison2015parameterization) for the P3 fall
speed framework.

# Arguments
- `p3`: P3 microphysics scheme (provides parameters and lookup tables)
- `qⁱ`: Ice mass fraction [kg/kg]
- `nⁱ`: Ice number concentration [1/kg]
- `Fᶠ`: Rime mass fraction (qᶠ/qⁱ)
- `ρᶠ`: Rime density [kg/m³]
- `ρ`: Air density [kg/m³]
- `Fˡ`: Liquid fraction (optional, for tabulated lookup)

# Returns
- `IceTerminalVelocities` with fields `mass_weighted`, `number_weighted` [m/s]
  (both positive downward)
"""
@inline function ice_terminal_velocities(p3, qⁱ, nⁱ, Fᶠ, ρᶠ, ρ; Fˡ=zero(typeof(qⁱ)),
                                         ρ⁻ᵅ = fall_speed_density_factor(p3.process_rates, ρ))
    FT = typeof(qⁱ)
    parameters = p3.process_rates
    fs = p3.ice.fall_speed

    # --- Shared computation (done once instead of twice) ---
    qⁱ₊ = max(0, qⁱ)
    nⁱ₊ = max(nⁱ, p3.minimum_number_per_unit_mass)
    m̄ = @withmath p3.arithmetic qⁱ₊ / nⁱ₊

    ρ_correction = ice_air_density_correction(p3, ρ⁻ᵅ)

    velocities = fused_fall_speeds(fs.mass_weighted, fs.number_weighted,
                                    m̄, Fᶠ, Fˡ, ρᶠ, ρ_correction, parameters)
    active = qⁱ₊ >= p3.minimum_mass_fraction
    return IceTerminalVelocities{FT}(
        ifelse(active, velocities.mass_weighted, zero(FT)),
        ifelse(active, velocities.number_weighted, zero(FT)),
    )
end

# Fast path: both tables are 4D (the supported P3 configuration with loaded tables).
# Interpolation indices for (log_m, Fᶠ, Fˡ, ρᶠ) are shared across the two reads.
@inline function fused_fall_speeds(mass_table::P3Table4D, number_table::P3Table4D,
                                    m̄, Fᶠ, Fˡ, ρᶠ, ρ_correction, parameters)
    FT = typeof(m̄)
    prep = ice_table_bracket(mass_table, m̄, Fᶠ, Fˡ, ρᶠ, parameters.floors)
    return IceTerminalVelocities{FT}(
        tabulated_fall_speed(mass_table, prep, ρ_correction),
        tabulated_fall_speed(number_table, prep, ρ_correction),
    )
end

# Fallback for non-4D fall speed tables (quadrature path, mixed types).
@inline function fused_fall_speeds(mass_table, number_table,
                                    m̄, Fᶠ, Fˡ, ρᶠ, ρ_correction, parameters)
    FT = typeof(m̄)
    return IceTerminalVelocities{FT}(
        tabulated_fall_speed(mass_table, m̄, Fᶠ, Fˡ, ρᶠ, ρ_correction, parameters),
        tabulated_fall_speed(number_table, m̄, Fᶠ, Fˡ, ρᶠ, ρ_correction, parameters),
    )
end
