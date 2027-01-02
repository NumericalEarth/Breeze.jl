abstract type AbstractDoubleGaussianPDF <: AbstractSubgridDistributionComponent end

"""
$(TYPEDEF)

The Analytic Double Gaussian 1 of Larson et al. (2002), the assumed PDF of E3SM `shoc.F90`
(`shoc_assumed_pdf`): two Gaussian components in vertical velocity, θˡⁱ and qᵗ whose weights, means
and widths follow from the first three moments of vertical velocity and the second moments of
the scalars, each condensing where it is saturated.
"""
struct DoubleGaussianPDF{FT, CP} <: AbstractDoubleGaussianPDF
    ℂᵍ₁ :: FT
    ℂᵍ₂ :: FT
    ℂᵍ₃ :: FT
    ℂᵍ₄ :: FT
    potential_temperature_tolerance :: FT
    total_water_tolerance :: FT
    vertical_velocity_tolerance :: FT
    minimum_updraft_fraction :: FT
    maximum_updraft_fraction :: FT
    maximum_component_variance_ratio :: FT
    clipping :: CP
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a `DoubleGaussianPDF` with the values of E3SM `shoc.F90`, its bounds imposed by `clipping`. Every field is a
keyword argument.
"""
DoubleGaussianPDF(FT::DataType=Oceananigans.defaults.FloatType; clipping=SmoothClipping(FT), kw...) =
    component_from_keywords(DoubleGaussianPDF, FT,
                            (ℂᵍ₁ = 0.4, ℂᵍ₂ = 1.2, ℂᵍ₃ = 0.2, ℂᵍ₄ = 0.4,
                             potential_temperature_tolerance = 1e-2, total_water_tolerance = 1e-4,
                             vertical_velocity_tolerance = 2e-2,
                             minimum_updraft_fraction = 0.01, maximum_updraft_fraction = 0.99,
                             maximum_component_variance_ratio = 100), kw,
                            convert_eltype(FT, clipping))

Adapt.@adapt_structure DoubleGaussianPDF

const ComponentDoubleGaussianPDF = AbstractDoubleGaussianPDF

@inline within_component_share(pdf::DoubleGaussianPDF, Sk) = pdf.ℂᵍ₁

# The variance of a component that matches the variance and the skewness Skˣ of the scalar, bounded
@inline function component_variance(clipping, first_component, x̂₁, x̂₂, a, Skˣ, x′², maximum_ratio)
    unexplained = 1 - a * (x̂₁ * x̂₁) - (1 - a) * (x̂₂ * x̂₂)
    third = Skˣ - a * (x̂₁ * x̂₁ * x̂₁) - (1 - a) * (x̂₂ * x̂₂ * x̂₂)
    numerator = ifelse(first_component, 3 * x̂₂ * unexplained - third, -3 * x̂₁ * unexplained + third)
    denominator = ifelse(first_component, 3 * a * (x̂₂ - x̂₁), 3 * (1 - a) * (x̂₂ - x̂₁))
    degenerate = denominator == 0
    ratio = ifelse(degenerate, one(numerator), numerator / ifelse(degenerate, one(denominator), denominator))
    return clip_between(clipping, ratio, 0, maximum_ratio, 1) * x′²
end

# The share of the skewness of w that a scalar takes, where its normalized component means are Δx̂ apart
@inline function skewness_share(pdf, Δx̂)
    FT = typeof(Δx̂)
    (; ℂᵍ₃, ℂᵍ₄) = pdf
    n = 2 * (ℂᵍ₃ + ℂᵍ₄) / (ℂᵍ₄ - ℂᵍ₃)
    separated = Δx̂ > 0
    x = ifelse(separated, 2 * Δx̂ / (ℂᵍ₃ + ℂᵍ₄), one(FT))
    xⁿ = x^n
    return ifelse(separated, xⁿ / (1 + xⁿ), zero(FT))
end

@inline function scalar_component_parameters(clipping, w′x′, σw₊, σ₊, x′², x̄, ŵ₁, ŵ₂, Sk, a, skewed, pdf::DoubleGaussianPDF)
    FT = typeof(x′²)
    maximum_ratio = pdf.maximum_component_variance_ratio

    r = clip_between(clipping, w′x′ / (σw₊ * σ₊), -1, 1, 1)
    x̂₁ = -r / ŵ₂
    x̂₂ = -r / ŵ₁

    Skˣ = ifelse(skewed, pdf.ℂᵍ₂ * Sk * skewness_share(pdf, abs(x̂₂ - x̂₁)), zero(FT))
    x′²₁ = component_variance(clipping, true, x̂₁, x̂₂, a, Skˣ, x′², maximum_ratio)
    x′²₂ = component_variance(clipping, false, x̂₁, x̂₂, a, Skˣ, x′², maximum_ratio)

    σ = zero_safe_sqrt(x′²)
    x₁ = x̂₁ * σ + x̄
    x₂ = x̂₂ * σ + x̄

    return x₁, x₂, x′²₁, x′²₂, zero_safe_sqrt(x′²₁), zero_safe_sqrt(x′²₂)
end

# The mean s and the width σₛ of the potential liquid of a component
@inline function potential_liquid_moments(qᵗ, qᵛ⁺, β, cᵖᵐℒ⁻¹, ∂Tˡ∂θ, θˡⁱ′², qᵗ′², σθ, σq, r)
    s = qᵗ - qᵛ⁺ * ((1 + β * qᵗ) / (1 + β * qᵛ⁺))
    denominator = 1 + β * qᵛ⁺
    c_θ = ((1 + β * qᵗ) / (denominator * denominator)) * cᵖᵐℒ⁻¹ * β * qᵛ⁺ * ∂Tˡ∂θ
    c_q = 1 / (1 + β * qᵛ⁺)
    σₛ = zero_safe_sqrt((c_θ * c_θ) * θˡⁱ′² + (c_q * c_q) * qᵗ′² - 2 * c_θ * σθ * c_q * σq * r)
    return s, σₛ
end

@inline resolved_width(σₛ) = σₛ > sqrt(floatmin(typeof(σₛ))) * 100

@inline function component_condensate(qᵗ, s, σₛ)
    FT = typeof(qᵗ)
    sqrt2 = sqrt(convert(FT, 2))
    resolved = resolved_width(σₛ)
    σₛ₊ = ifelse(resolved, σₛ, one(FT))

    # The potential liquid of a parcel is at most its water, s = qᵗ - qᵛ⁺ ≤ qᵗ: the condensate of the component is the
    # mean of s clamped to [0, qᵗ], and its saturated fraction the probability of 0 < s < qᵗ
    q₊ = max(qᵗ, zero(FT))
    ŝ = s / σₛ₊
    ŝ₊ = (s - q₊) / σₛ₊
    erfˢ = erf(ŝ / sqrt2)
    erf₊ = erf(ŝ₊ / sqrt2)

    wide_fraction = (erfˢ - erf₊) / 2
    wide_condensate = ifelse(wide_fraction != 0, capped_gaussian_excess(s, σₛ₊, q₊, ŝ, ŝ₊, erfˢ, erf₊), zero(FT))
    return condensate_and_fraction(resolved, wide_condensate, wide_fraction, s, q₊)
end

# The condensate and the saturated fraction of a component, those of a point where its width is not resolved
@inline function condensate_and_fraction(resolved, wide_condensate, wide_fraction, s, q₊)
    FT = typeof(s)
    narrow_fraction = ifelse((s > 0) & (s < q₊), one(FT), zero(FT))
    narrow_condensate = clamp(s, zero(FT), q₊)

    aᶜ = ifelse(resolved, wide_fraction, narrow_fraction)
    qᶜ = ifelse(resolved, wide_condensate, narrow_condensate)

    empty = qᶜ <= 0
    aᶜ = ifelse(empty, zero(FT), aᶜ)
    qᶜ = ifelse(empty, zero(FT), qᶜ)

    return qᶜ, aᶜ
end

# The mean of a Gaussian (mean s, width σ) clamped to [0, q], E[s⁺] - E[(s - q)⁺], with ŝ = s / σ, ŝ₊ = (s - q) / σ and
# the error functions of ŝ / √2 and ŝ₊ / √2
@inline function capped_gaussian_excess(s, σ, q, ŝ, ŝ₊, erfˢ, erf₊)
    FT = typeof(s)
    sqrt2π = sqrt(2 * convert(FT, 3.14159265358979323))
    E₀ = s * ((1 + erfˢ) / 2) + (σ / sqrt2π) * exp(-ŝ * ŝ / 2)
    E₊ = (s - q) * ((1 + erf₊) / 2) + (σ / sqrt2π) * exp(-ŝ₊ * ŝ₊ / 2)
    return max(E₀ - E₊, zero(FT))
end

@inline function bounded_condensate(qᶜ, qᵗ)
    FT = typeof(qᶜ)
    wet = (qᶜ > 0) & (qᵗ > 0)
    x = ifelse(wet, qᶜ / ifelse(wet, qᵗ, one(FT)), zero(FT))
    x² = x * x
    return ifelse(wet, qᶜ / sqrt(sqrt(1 + x² * x²)), zero(FT))
end

# The components of the PDF from the mean state, w′² and the moments (w′³, θˡⁱ′², w′θˡⁱ′, θˡⁱ′qᵗ′, w′qᵗ′, qᵗ′²) of the cell
@inline function double_gaussian_components(pdf, θˡⁱ, qᵗ, w′², (w′³, θˡⁱ′², w′θˡⁱ′, θˡⁱ′qᵗ′, w′qᵗ′, qᵗ′²))
    FT = typeof(θˡⁱ)
    clipping = pdf.clipping
    θ₀ = pdf.potential_temperature_tolerance
    q₀ = pdf.total_water_tolerance
    w₀² = pdf.vertical_velocity_tolerance * pdf.vertical_velocity_tolerance

    w′²₊ = clipped_maximum(clipping, w₀², w′², w₀²)
    σw₊ = sqrt(w′²₊)
    σθ₊ = clipped_maximum(clipping, θ₀, zero_safe_sqrt(θˡⁱ′²), θ₀)
    σq₊ = clipped_maximum(clipping, q₀, zero_safe_sqrt(qᵗ′²), q₀)

    # The fraction of the first component and the normalized means of w, with α the share of w′² between the components
    Sk = w′³ / (w′²₊ * σw₊)
    α = 1 - within_component_share(pdf, Sk)
    a★ = convert(FT, 0.5) * (1 - Sk * sqrt(1 / (4 * (α * α * α) + Sk * Sk)))
    a = clip_between(clipping, a★, pdf.minimum_updraft_fraction, pdf.maximum_updraft_fraction, 1)
    ŵ₁ = sqrt((1 - a) / a) * sqrt(α)
    ŵ₂ = -1 * sqrt(a / (1 - a)) * sqrt(α)

    potential_temperature = scalar_component_parameters(clipping, w′θˡⁱ′, σw₊, σθ₊, θˡⁱ′², θˡⁱ, ŵ₁, ŵ₂, Sk, a, false, pdf)
    total_water = scalar_component_parameters(clipping, w′qᵗ′, σw₊, σq₊, qᵗ′², qᵗ, ŵ₁, ŵ₂, Sk, a, true, pdf)
    θˡⁱ₁, θˡⁱ₂, _, _, σθ₁, σθ₂ = potential_temperature
    qᵗ₁, qᵗ₂, _, _, σq₁, σq₂ = total_water

    # The correlation of θˡⁱ and qᵗ within the components, from the covariance that their means do not explain
    covariance = θˡⁱ′qᵗ′ - a * (qᵗ₁ - qᵗ) * (θˡⁱ₁ - θˡⁱ) - (1 - a) * (qᵗ₂ - qᵗ) * (θˡⁱ₂ - θˡⁱ)
    spread = a * σq₁ * σθ₁ + (1 - a) * σq₂ * σθ₂
    uncorrelated = spread == 0
    r = clip_between(clipping, covariance / ifelse(uncorrelated, one(FT), spread), -1, 1, 1)
    r = ifelse(uncorrelated, zero(FT), r)

    return (; a, potential_temperature, total_water, r)
end

# The potential liquid s of each component of the PDF, its width σₛ, and the condensate and saturated fraction they give
@inline function component_potential_liquid(::ComponentDoubleGaussianPDF, thermodynamics, p, components)
    r = components.r
    θˡⁱ₁, θˡⁱ₂, θˡⁱ′²₁, θˡⁱ′²₂, σθ₁, σθ₂ = components.potential_temperature
    qᵗ₁, qᵗ₂, qᵗ′²₁, qᵗ′²₂, σq₁, σq₂ = components.total_water

    Tˡ₁ = liquid_water_temperature(thermodynamics, θˡⁱ₁, qᵗ₁, p)
    Tˡ₂ = liquid_water_temperature(thermodynamics, θˡⁱ₂, qᵗ₂, p)

    s₁, σₛ₁ = potential_liquid_moments(qᵗ₁, component_saturation(thermodynamics, Tˡ₁, qᵗ₁, p)..., θˡⁱ′²₁, qᵗ′²₁, σθ₁, σq₁, r)
    qᶜ₁, aᶜ₁ = component_condensate(qᵗ₁, s₁, σₛ₁)
    s₂, σₛ₂ = potential_liquid_moments(qᵗ₂, component_saturation(thermodynamics, Tˡ₂, qᵗ₂, p)..., θˡⁱ′²₂, qᵗ′²₂, σθ₂, σq₂, r)
    qᶜ₂, aᶜ₂ = component_condensate(qᵗ₂, s₂, σₛ₂)

    return (; s₁, s₂, σₛ₁, σₛ₂, qᶜ₁, qᶜ₂, aᶜ₁, aᶜ₂, qᵗ₁, qᵗ₂)
end

# The mean μ and the width σ of the vapor excess over liquid of each component of the PDF, and the slope ∂qᵛ⁺/∂θ of each
@inline function component_liquid_vapor_excess(thermodynamics, p, components)
    r = components.r
    θˡⁱ₁, θˡⁱ₂, θˡⁱ′²₁, θˡⁱ′²₂, σθ₁, σθ₂ = components.potential_temperature
    qᵗ₁, qᵗ₂, qᵗ′²₁, qᵗ′²₂, σq₁, σq₂ = components.total_water

    liquid = (PlanarLiquidSurface(), WarmPhaseEquilibrium())
    μ₁, σ₁, ∂₁ = component_vapor_excess_moments(thermodynamics, p, θˡⁱ₁, qᵗ₁, θˡⁱ′²₁, qᵗ′²₁, σθ₁, σq₁, r, liquid)
    μ₂, σ₂, ∂₂ = component_vapor_excess_moments(thermodynamics, p, θˡⁱ₂, qᵗ₂, θˡⁱ′²₂, qᵗ′²₂, σθ₂, σq₂, r, liquid)
    return (; μ₁, μ₂, σ₁, σ₂, ∂₁, ∂₂)
end

# With that over ice, and the correlation of the two within each component
@inline function component_vapor_excess(thermodynamics, p, components)
    (; a, r) = components
    θˡⁱ₁, θˡⁱ₂, θˡⁱ′²₁, θˡⁱ′²₂, σθ₁, σθ₂ = components.potential_temperature
    qᵗ₁, qᵗ₂, qᵗ′²₁, qᵗ′²₂, σq₁, σq₂ = components.total_water

    (; μ₁, μ₂, σ₁, σ₂, ∂₁, ∂₂) = component_liquid_vapor_excess(thermodynamics, p, components)
    ice = (PlanarIceSurface(), IceSurfaceEquilibrium())
    μⁱ₁, σⁱ₁, ∂ⁱ₁ = component_vapor_excess_moments(thermodynamics, p, θˡⁱ₁, qᵗ₁, θˡⁱ′²₁, qᵗ′²₁, σθ₁, σq₁, r, ice)
    μⁱ₂, σⁱ₂, ∂ⁱ₂ = component_vapor_excess_moments(thermodynamics, p, θˡⁱ₂, qᵗ₂, θˡⁱ′²₂, qᵗ′²₂, σθ₂, σq₂, r, ice)
    r₁ = component_excess_correlation(qᵗ′²₁, θˡⁱ′²₁, σθ₁, σq₁, r, ∂₁, ∂ⁱ₁, σ₁, σⁱ₁)
    r₂ = component_excess_correlation(qᵗ′²₂, θˡⁱ′²₂, σθ₂, σq₂, r, ∂₂, ∂ⁱ₂, σ₂, σⁱ₂)

    return (; a₁ = a, μ₁, μ₂, σ₁, σ₂, μⁱ₁, μⁱ₂, σⁱ₁, σⁱ₂, 𝕏ⁱ₁ = r₁, 𝕏ⁱ₂ = r₂)
end

# The cloud fraction and condensate of the PDF, its components and their potential liquid
@inline function assumed_pdf_cloud(pdf::ComponentDoubleGaussianPDF, thermodynamics, p, θˡⁱ, qᵗ, w′², moments)
    components = double_gaussian_components(pdf, θˡⁱ, qᵗ, w′², moments)
    potential_liquid = component_potential_liquid(pdf, thermodynamics, p, components)

    a = components.a
    (; aᶜ₁, aᶜ₂, qᶜ₁, qᶜ₂, qᵗ₁, qᵗ₂) = potential_liquid
    aᶜ = min(1, a * aᶜ₁ + (1 - a) * aᶜ₂)
    qˡ = a * bounded_condensate(qᶜ₁, qᵗ₁) + (1 - a) * bounded_condensate(qᶜ₂, qᵗ₂)

    return aᶜ, qˡ, components, potential_liquid
end

# The correlation within a component of its excesses over liquid and over ice, of slopes ∂ˡ and ∂ⁱ = ∂qᵛ⁺/∂θ and widths σ, σⁱ
@inline function component_excess_correlation(qᵗ′², θˡⁱ′², σθ, σq, r, ∂ˡ, ∂ⁱ, σ, σⁱ)
    covariance = qᵗ′² - (∂ˡ + ∂ⁱ) * r * σθ * σq + ∂ˡ * ∂ⁱ * θˡⁱ′²
    spread = σ * σⁱ
    resolved = spread > 0
    return ifelse(resolved, covariance / ifelse(resolved, spread, one(spread)), one(spread))
end

@inline function component_vapor_excess_moments(thermodynamics, p, θˡⁱ, qᵗ, θˡⁱ′², qᵗ′², σθ, σq, r, (surface, equilibrium))
    constants = thermodynamics.constants
    ∂Tˡ∂θ = liquid_water_temperature_slope(thermodynamics, qᵗ, p)
    T = ∂Tˡ∂θ * θˡⁱ
    Rᵐ = mixture_gas_constant(component_moisture(thermodynamics, qᵗ), constants)
    ρ = p / (Rᵐ * T)
    qᵛ⁺ = saturation_specific_humidity(T, ρ, constants, surface)
    _, dln_pᵛ⁺_dT = condensate_latent_heat_and_log_slope(equilibrium, constants, T)
    ∂qᵛ⁺∂θ = qᵛ⁺ * dln_pᵛ⁺_dT * ∂Tˡ∂θ
    σ = zero_safe_sqrt(qᵗ′² + ∂qᵛ⁺∂θ * ∂qᵛ⁺∂θ * θˡⁱ′² - 2 * ∂qᵛ⁺∂θ * r * σθ * σq)
    return qᵗ - qᵛ⁺, σ, ∂qᵛ⁺∂θ
end
