#####
##### The stratification of a mixing length that sees a condensing parcel
#####
#
# The resolved stratification N²ᵇ of a face (`applied_stratificationᶜᶜᶠ`) holds the buoyancy of the resolved condensate gradient,
# bᶜᵛ ∂z q̄ᶜ. Where the water is saturated, a parcel lifted across the face condenses as it rises, so part of that gradient is not a
# stable stratification for the parcel. The condensing-parcel stratification removes the part a reversibly lifted parcel produces:
#
#     N²ℓ = N²ᵇ - bᶜᵛ [q̂ᶜ(s̄ + Γ Δz / 2) - q̂ᶜ(s̄ - Γ Δz / 2)] / Δz ,     q̂ᶜ(s̄) = E[max(s, 0)] / ξ ,
#
# with s the saturation excess of the quickly exchanging water (`AtmosphereModels.total_water_saturation_excess`), distributed
# as the closure's subgrid distribution shifted onto the face's mean excess s̄ (as P3 places it), Γ the excess a lifted parcel
# gains per metre at fixed liquid-ice potential temperature and total water, and ξ the psychrometric factor. For Δz → 0 the
# correction is aᶜ bᶜᵛ Γ / ξ, aᶜ = P(s > 0): clear air (aᶜ = 0) keeps N²ᵇ, a saturated equilibrium layer loses the condensate
# gradient of its moist adiabat. Warm phase: saturation over liquid.

# The saturation state of the cell over liquid: qᵛ⁺, the psychrometric factor ξ and the excess Γ a lifted parcel gains per metre
@inline function liquid_condensing_parcel_state(T, ρ, q, constants)
    qᵛ⁺ = saturation_specific_humidity(T, ρ, constants, PlanarLiquidSurface())
    log_slope = saturation_vapor_pressure_log_slope(T, constants, PlanarLiquidSurface())
    cᵖᵐ = mixture_heat_capacity(q, constants)
    Rᵐ = mixture_gas_constant(q, constants)
    g = constants.gravitational_acceleration
    ξ = 1 + liquid_latent_heat(T, constants) * qᵛ⁺ * log_slope / cᵖᵐ
    Γ = qᵛ⁺ * (log_slope * g / cᵖᵐ - g / (Rᵐ * T))
    return qᵛ⁺, ξ, Γ
end

# The cell's excess s̄, ξ and Γ, from the applied-flux state
@inline function condensing_parcel_cell(i, j, k, grid, s)
    @inbounds begin
        T = s.T[i, j, k]
        ρ = s.ρ[i, j, k]
    end
    q = current_moisture_fractionsᶜᶜᶜ(i, j, k, grid, s)
    qᵛ⁺, ξ, Γ = liquid_condensing_parcel_state(T, ρ, q, s.constants)
    qᶜ = distributed_condensateᶜᶜᶜ(i, j, k, grid, s)
    s̄ = AtmosphereModels.total_water_saturation_excess(s.microphysics, q.vapor, qᶜ, qᵛ⁺, ξ)
    return s̄, ξ, Γ
end

# E[max(s, 0)] and P(s > 0) of a Gaussian mixture (a, m, σ); a component more than 8 deviations below zero adds nothing, so a
# clear face is exactly zero
@inline function mixture_positive_part(a, m, σ)
    FT = typeof(first(m))
    R = convert(FT, 8)
    parts = map(a, m, σ) do aᵢ, mᵢ, σᵢ
        z = standard_score(mᵢ, zero(FT), σᵢ)
        Φ = (1 + erf(z / sqrt(convert(FT, 2)))) / 2
        φ = exp(-z^2 / 2) / sqrt(2 * convert(FT, π))
        clear = z < -R
        (ifelse(clear, zero(FT), aᵢ * (mᵢ * Φ + σᵢ * φ)), ifelse(clear, zero(FT), aᵢ * Φ))
    end
    return sum(first, parts), sum(last, parts)
end

# The mixture (a, μ, σ) shifted onto the mean excess s̄, as P3 places it
@inline function shifted_onto(a, μ, σ, s̄)
    mean = sum(map(*, a, μ))
    return a, map(μᵢ -> s̄ + μᵢ - mean, μ), σ
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `(N²ℓ, aᶜ)` at face `k`: the condensing-parcel stratification of a mixing length (see the comment above) and the fraction
``aᶜ = P(s > 0)`` of the face's distribution of the saturation excess. `components⁺` and `components⁻` are the subgrid
distributions `(; a, μ, σ)` of the vapor excess of the cells above and below the face (the closure's, as
`stored_vapor_excess_components` gives them); the face's distribution is their mean, shifted onto the face's mean excess.
"""
@inline function condensing_parcel_stratificationᶜᶜᶠ(i, j, k, grid, s, cl, components⁺, components⁻)
    N²ᵇ = applied_stratificationᶜᶜᶠ(i, j, k, grid, s, cl)
    bᶜᵛ = condensate_buoyancy_derivativeᶜᶜᶠ(i, j, k, cl)
    s̄⁺, ξ⁺, Γ⁺ = condensing_parcel_cell(i, j, k, grid, s)
    s̄⁻, ξ⁻, Γ⁻ = condensing_parcel_cell(i, j, k - 1, grid, s)
    s̄, ξ, Γ = (s̄⁺ + s̄⁻) / 2, (ξ⁺ + ξ⁻) / 2, (Γ⁺ + Γ⁻) / 2
    a = map((x, y) -> (x + y) / 2, components⁺.a, components⁻.a)
    μ = map((x, y) -> (x + y) / 2, components⁺.μ, components⁻.μ)
    σ = map((x, y) -> (x + y) / 2, components⁺.σ, components⁻.σ)
    a, m, σ = shifted_onto(a, μ, σ, s̄)
    Δz = Δzᶜᶜᶠ(i, j, k, grid)
    δ = Γ * Δz / 2
    E⁺, _ = mixture_positive_part(a, map(mᵢ -> mᵢ + δ, m), σ)
    E⁻, _ = mixture_positive_part(a, map(mᵢ -> mᵢ - δ, m), σ)
    _, aᶜ = mixture_positive_part(a, m, σ)
    # a face whose distribution is clear (every component more than 8 deviations below saturation) keeps N²ᵇ exactly
    return ifelse(aᶜ > 0, N²ᵇ - bᶜᵛ * (E⁺ - E⁻) / (ξ * Δz), N²ᵇ), aᶜ
end
