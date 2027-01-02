"""
$(TYPEDEF)

The third moment of vertical velocity diagnosed algebraically from the second moments and their vertical
gradients, as E3SM `shoc.F90` computes it (`compute_diag_third_shoc_moment`, after Canuto et al. 2001).
"""
struct AlgebraicThirdMoment{FT} <: AbstractSubgridDistributionComponent
    ℂʷ₂ :: FT
    ℂʷ₃ :: FT
    ℂʷ₄ :: FT
    ℂʷ₅ :: FT
    ℂʷ₆ :: FT
    ℂʷ₇ :: FT
    ℂʷ₈ :: FT
    ℂʷ₉ :: FT
    ℂʷ₁₀ :: FT
    ℂʷ₁₁ :: FT
end
"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `AlgebraicThirdMoment{FT}` with the values of E3SM `shoc.F90`. Every field is a keyword argument.
"""
function AlgebraicThirdMoment(FT::DataType = Oceananigans.defaults.FloatType; kw...)
    defaults = (ℂʷ₂ = 7, ℂʷ₃ = 0.52, ℂʷ₄ = 0.87, ℂʷ₅ = 0.5, ℂʷ₆ = 0.6, ℂʷ₇ = 2.4, ℂʷ₈ = 0.6, ℂʷ₉ = 1.2, ℂʷ₁₀ = 1.5,
                ℂʷ₁₁ = 1.25)
    names = keys(defaults)
    all(name -> name ∈ names, keys(kw)) ||
        throw(ArgumentError("$(setdiff(keys(kw), names)) are not fields of AlgebraicThirdMoment; its fields are $(names)."))
    values = map(value -> convert(FT, value), Tuple(merge(defaults, NamedTuple(kw))))
    return AlgebraicThirdMoment(values...)
end

Adapt.@adapt_structure AlgebraicThirdMoment

@inline function third_moment(moment::AlgebraicThirdMoment, stratification_number_bound, g, τ, N², w′², θˡⁱ,
                              Δzᶜ⁻¹, Δzᶠ⁻¹, Δθˡⁱ′², Δw′θˡⁱ′, Δw′², Δe, w′θˡⁱ′)
    FT = typeof(w′θˡⁱ′)
    (; ℂʷ₃, ℂʷ₄, ℂʷ₅, ℂʷ₆, ℂʷ₇, ℂʷ₈, ℂʷ₉, ℂʷ₁₀, ℂʷ₁₁) = moment
    c = moment.ℂʷ₂

    a₀ = (ℂʷ₃ * (1 / (c * c))) / (c - 2)
    a₁ = ℂʷ₄ / (c * c)
    a₂ = ℂʷ₅ / c
    a₃ = ℂʷ₆ / (c * (c - 2))

    τ² = τ * τ
    αᴺ = bound_stratification_number(stratification_number_bound, τ² * N², 1 / (a₁ + a₃)) # the first pole
    β = g / θˡⁱ

    # Δzᶜ is the distance of the cells beside the face, Δzᶠ that of the faces beside them
    f₀ = Δzᶠ⁻¹ * (β * β * β) * ((τ * τ) * (τ * τ)) * w′θˡⁱ′ * Δθˡⁱ′²
    f₁ = Δzᶠ⁻¹ * (β * β) * (τ * τ * τ) * (w′θˡⁱ′ * Δw′θˡⁱ′ + convert(FT, 0.5) * w′² * Δθˡⁱ′²)
    f₂ = Δzᶜ⁻¹ * β * τ² * w′θˡⁱ′ * Δw′² + 2 * Δzᶠ⁻¹ * β * τ² * w′² * Δw′θˡⁱ′
    f₃ = Δzᶠ⁻¹ * β * τ² * w′² * Δw′θˡⁱ′ + Δzᶜ⁻¹ * β * τ² * (w′θˡⁱ′ * Δe)
    f₄ = Δzᶜ⁻¹ * τ * w′² * (Δw′² + Δe)
    f₅ = Δzᶜ⁻¹ * τ * w′² * Δw′²

    a₄ = ℂʷ₇ / (3 * c + 5)
    a₅ = ℂʷ₈ / (c * (3 + 5 * c))
    ω₀ = a₄ / (1 - a₅ * αᴺ)
    ω₁ = ω₀ / (2 * c)
    ω₂ = ω₁ * f₃ + ℂʷ₁₁ * ω₀ * f₄

    X₀ = (a₂ * αᴺ * (1 - a₃ * αᴺ)) / (1 - (a₁ + a₃) * αᴺ)
    Y₀ = (2 * a₂ * αᴺ * X₀) / (1 - a₃ * αᴺ)
    X₁ = (a₀ * f₀ + a₁ * f₁ + a₂ * (1 - a₃ * αᴺ) * f₂) / (1 - (a₁ + a₃) * αᴺ)
    Y₁ = (2 * a₂ * (αᴺ * X₁ + (a₀ / a₁) * f₀ + f₁)) / (1 - a₃ * αᴺ)

    A₀ = ω₀ * X₀ + ω₁ * Y₀
    A₁ = ω₀ * X₁ + ω₁ * Y₁ + ω₂

    return (A₁ - ℂʷ₉ * X₁ - ℂʷ₁₀ * f₅) / (c - ℂʷ₉ * X₀ + A₀)
end
