using Breeze.Utils: TYPEDSIGNATURES_WITH_DEFAULTS
using DocStringExtensions: TYPEDEF

using Breeze.Thermodynamics:
    AbstractReferencePressureState,
    LiquidIceDensityState,
    liquid_latent_heat,
    ice_latent_heat,
    vapor_gas_constant,
    mixture_gas_constant,
    mixture_heat_capacity,
    condensate_latent_energy,
    exner_exponent,
    specific_heat_difference,
    ∂ln_pᵛ⁺_∂T,
    isobaric_saturation_adjustment_factor,
    PlanarLiquidSurface,
    PlanarIceSurface

"""
$(TYPEDEF)

Bulk microphysics scheme with cloud formation and precipitation categories.

# Fields
- `cloud_formation`: Cloud formation scheme (saturation adjustment or non-equilibrium)
- `categories`: Precipitation categories (e.g., rain, snow) or `nothing`
- `precipitation_boundary_condition`: Bottom boundary condition for precipitation sedimentation.
  - `nothing` (default): Precipitation passes through the bottom (open boundary)
  - `ImpenetrableBoundaryCondition()`: Precipitation collects at the bottom (zero terminal velocity at surface)
- `negative_moisture_correction`: Correction scheme for negative moisture produced by advection.
  - `nothing` (default): No correction
    - `VerticalBorrowing()`: Vertical redistribution of the moisture prognostic only
  - `SpeciesBorrowing()`: Same-level species borrowing only
  - `SpeciesBorrowing(vertical_borrowing=VerticalBorrowing())`: Species borrowing with vertical redistribution
"""
struct BulkMicrophysics{N, C, B, NMC}
    cloud_formation :: N
    categories :: C
    precipitation_boundary_condition :: B
    negative_moisture_correction :: NMC
end

# Bulk microphysics schemes (including those from extensions like CloudMicrophysics)
# use the standard tendency interface, so the model-wide microphysics update is a no-op.
# We forward to the cloud_formation / saturation-adjustment component to allow specialized
# cloud formation schemes to hook into the update cycle.
AtmosphereModels.microphysics_model_update!(bμp::BulkMicrophysics, model) =
    AtmosphereModels.microphysics_model_update!(bμp.cloud_formation, model)

AtmosphereModels.negative_moisture_correction(bμp::BulkMicrophysics) = bμp.negative_moisture_correction

Base.summary(::BulkMicrophysics) = "BulkMicrophysics"

"""
    NonEquilibriumCloudFormation(liquid, ice=nothing)

A cloud formation scheme where cloud liquid and ice are prognostic variables
that evolve via condensation/evaporation and deposition/sublimation tendencies,
rather than being diagnosed instantaneously via saturation adjustment.

The condensation/evaporation and deposition/sublimation tendencies are commonly modeled as **relaxation toward
saturation** with timescale `τ_relax`, including a latent-heat (psychrometric/thermal) correction factor; see
[Morrison and Grabowski (2008)](@cite Morrison2008novel), Appendix Eq. (A3), and standard cloud microphysics
texts such as [Pruppacher and Klett (2010)](@cite pruppacher2010microphysics) or
[Rogers and Yau (1989)](@cite rogers1989short).

For some bulk schemes (e.g. the CloudMicrophysics 1M extension), `liquid` and `ice` may be set to `nothing`
and used purely as **phase indicators** (warm-phase vs mixed-phase), with any relaxation timescales sourced
from the scheme's precipitation/category parameters instead.

# Fields
- `liquid`: Parameters for cloud liquid (contains relaxation timescale `τ_relax`)
- `ice`: Parameters for cloud ice (contains relaxation timescale `τ_relax`), or `nothing` for warm-phase only

# References

* Morrison, H. and Grabowski, W. W. (2008). A novel approach for representing ice
    microphysics in models: Description and tests using a kinematic framework.
    J. Atmos. Sci., 65, 1528–1548. https://doi.org/10.1175/2007JAS2491.1
* Pruppacher, H. R. and Klett, J. D. (2010). Microphysics of Clouds and Precipitation (2nd ed.).
* Rogers, R. R. and Yau, M. K. (1989). A Short Course in Cloud Physics (3rd ed.).
"""
struct NonEquilibriumCloudFormation{L, I}
    liquid :: L
    ice :: I

    function NonEquilibriumCloudFormation(liquid, ice=nothing)
        return new{typeof(liquid), typeof(ice)}(liquid, ice)
    end
end

Base.summary(::NonEquilibriumCloudFormation) = "NonEquilibriumCloudFormation"

# NonEquilibriumCloudFormation uses the standard tendency interface,
# so the model-wide microphysics update is a no-op.
AtmosphereModels.microphysics_model_update!(::NonEquilibriumCloudFormation, model) = nothing
#####
##### Condensate formation models (for non-equilibrium schemes)
#####

abstract type AbstractCondensateFormation end

"""
$(TYPEDEF)

Return a condensate formation model that applies a **constant** phase-change rate.

This type is intended to be usable for both liquid (condensation/evaporation) and ice
(deposition/sublimation).
"""
struct ConstantRateCondensateFormation{FT} <: AbstractCondensateFormation
    rate :: FT
end

Base.summary(::ConstantRateCondensateFormation) = "ConstantRateCondensateFormation"

#####
##### Shared helpers for relaxation-to-saturation phase change (liquid + ice)
#####

# Response dqᵛ⁺/dqᶜ of the saturation specific humidity to forming condensate qᶜ from vapor at
# fixed total water and at the constraint the thermodynamic state is closed on, with
# qᵛ⁺ = pᵛ⁺ / (ρ Rᵛ T) and ∂ ln pᵛ⁺ / ∂T that of the model's saturation vapor pressure over the phase's surface
# (the argument `∂ln_pᵛ⁺∂T`, from the function `∂ln_pᵛ⁺_∂T`). Forming condensate changes Rᵐ by
# −Rᵛ dqᶜ and cᵖᵐ by −Δcᵖ dqᶜ, where Δcᵖ = cᵖᵛ − cᶜ is the phase's `specific_heat_difference`.
# At fixed pressure (reference-pressure states) the factor is Thermodynamics'
# `isobaric_saturation_adjustment_factor` (see `thermodynamic_adjustment_factor` below).
#
# `ℒ` and `Δcᵖ` are those of the phase that forms, which sets the heating, and `∂ln_pᵛ⁺∂T` is the slope
# over the surface that `qᵛ⁺` is the saturation specific humidity over. They belong to the same phase for the
# response of a surface to its own phase, and differ for the response of saturation over liquid to
# forming ice and over ice to forming liquid.
# Fixed θ and ρ: H = ĉᵖ Π θ with Π = (ρ Rᵐ T / pˢᵗ)^κ. Phase exchange holds total water,
# ĉᵖ, and κ fixed, with dH = cᵖᵐ dT - ℒ dqᶜ and dRᵐ = -Rᵛ dqᶜ. Differentiating gives
# (cᵖᵐ - κ H / T) dT = (ℒ - κ H Rᵛ / Rᵐ) dqᶜ. This agrees with the constant-internal-energy
# response only when κ H = Rᵐ T, as in condensate-free air with VaporEquivalentExponent.
# At fixed ρ, qᵛ⁺ does not depend on the composition. This is the response of the converged
# inversion, which `NewtonSolver` and `FixedIterations` approach.
@inline function saturation_response(𝒰::LiquidIceDensityState, qᵛ⁺, T, ℒ, Δcᵖ, ∂ln_pᵛ⁺∂T, constants)
    q = 𝒰.moisture_mass_fractions
    cᵖᵐ = mixture_heat_capacity(q, constants)
    Rᵐ = mixture_gas_constant(q, constants)
    Rᵛ = vapor_gas_constant(constants)
    κ = exner_exponent(𝒰.exner_exponent, q, constants)
    H = cᵖᵐ * T - condensate_latent_energy(q, constants)
    dT_dqᶜ = (ℒ - κ * H * Rᵛ / Rᵐ) / (cᵖᵐ - κ * H / T)
    return dT_dqᶜ * qᵛ⁺ * (∂ln_pᵛ⁺∂T - 1 / T)
end

# Fixed θ and ρ with the non-iterated inversion (`temperature_solver = nothing`), whose
# temperature is the condensate-free root plus the latent shift at fixed density,
# T = T̃ + γ Hᶜ / cᵖᵐ with T̃ = θ̃^γ (ρ Rᵐ / pˢᵗ)^(γ - 1), θ̃ = ĉᵖ θ / cᵖᵐ, and γ = 1 / (1 - κ).
# Phase exchange holds θ̃ cᵖᵐ, ρ, and κ fixed while cᵖᵐ falls by Δcᵖ dqᶜ and Rᵐ by Rᵛ dqᶜ, so
# cᵖᵐ dT̃ = γ (Δcᵖ - κ cᵖᵐ Rᵛ / Rᵐ) T̃ dqᶜ and cᵖᵐ d(γ Hᶜ / cᵖᵐ) = γ (ℒ₀ + Δcᵖ Hᶜ / cᵖᵐ) dqᶜ. With
# ℒ = ℒ₀ + Δcᵖ T, (1 - κ) cᵖᵐ dT = [ℒ - κ (cᵖᵐ T̃ Rᵛ / Rᵐ + γ Δcᵖ Hᶜ / cᵖᵐ)] dqᶜ: the Exner
# feedback of the converged inversion, cᵖᵐ - κ H / T, is replaced by its condensate-free value.
@inline function saturation_response(𝒰::LiquidIceDensityState{<:Any, Nothing}, qᵛ⁺, T, ℒ, Δcᵖ, ∂ln_pᵛ⁺∂T, constants)
    q = 𝒰.moisture_mass_fractions
    cᵖᵐ = mixture_heat_capacity(q, constants)
    Rᵐ = mixture_gas_constant(q, constants)
    Rᵛ = vapor_gas_constant(constants)
    κ = exner_exponent(𝒰.exner_exponent, q, constants)
    γ = 1 / (1 - κ)
    Hᶜ = condensate_latent_energy(q, constants)
    T̃ = T - γ * Hᶜ / cᵖᵐ
    dT_dqᶜ = γ * (ℒ - κ * (cᵖᵐ * T̃ * Rᵛ / Rᵐ + γ * Δcᵖ * Hᶜ / cᵖᵐ)) / cᵖᵐ
    return dT_dqᶜ * qᵛ⁺ * (∂ln_pᵛ⁺∂T - 1 / T)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the thermodynamic adjustment factor `ξ = 1 + dqᵛ⁺/dqᶜ` used in
relaxation-to-saturation condensation/evaporation tendencies, so that condensation alone relaxes
the supersaturation excess `qᵛ - qᵛ⁺` over the relaxation timescale.

The response `dqᵛ⁺/dqᶜ` to forming condensate from vapor follows the conserved variables of `𝒰` at
fixed total water: enthalpy at fixed pressure for reference-pressure states, where `qᵛ⁺` also
falls with the mixture gas constant, and `θ` at fixed density for `LiquidIceDensityState`, using
its chosen Exner exponent and the temperature its `temperature_solver` returns.
"""
@inline thermodynamic_adjustment_factor(qᵛ⁺, T, 𝒰, constants) =
    thermodynamic_adjustment_factor(qᵛ⁺, T, 𝒰, liquid_latent_heat(T, constants),
                                    specific_heat_difference(constants, constants.liquid),
                                    ∂ln_pᵛ⁺_∂T(T, constants, PlanarLiquidSurface()), constants)

@inline thermodynamic_adjustment_factor(qᵛ⁺, T, 𝒰, ℒ, Δcᵖ, ∂ln_pᵛ⁺∂T, constants) =
    1 + saturation_response(𝒰, qᵛ⁺, T, ℒ, Δcᵖ, ∂ln_pᵛ⁺∂T, constants)

# Fixed pressure: the one linearization of saturation of Thermodynamics, which the TKE closure's coefficients of the
# potential liquid share
@inline thermodynamic_adjustment_factor(qᵛ⁺, T, 𝒰::AbstractReferencePressureState, ℒ, Δcᵖ, ∂ln_pᵛ⁺∂T, constants) =
    isobaric_saturation_adjustment_factor(qᵛ⁺, ℒ, ∂ln_pᵛ⁺∂T, 𝒰.moisture_mass_fractions, constants)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the thermodynamic adjustment factor `ξ` used in relaxation-to-saturation
deposition/sublimation tendencies (ice analogue of `thermodynamic_adjustment_factor`).
"""
@inline ice_thermodynamic_adjustment_factor(qᵛ⁺ⁱ, T, 𝒰, constants) =
    thermodynamic_adjustment_factor(qᵛ⁺ⁱ, T, 𝒰, ice_latent_heat(T, constants),
                                    specific_heat_difference(constants, constants.ice),
                                    ∂ln_pᵛ⁺_∂T(T, constants, PlanarIceSurface()), constants)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the condensation/evaporation rate for cloud liquid water in a relaxation-to-saturation model.

This returns the rate of change of cloud liquid mass fraction (kg/kg/s). Positive values indicate
condensation; negative values indicate evaporation. Evaporation is limited by the available cloud liquid.
"""
@inline function condensation_rate(qᵛ, qᵛ⁺, qᶜˡ, T, 𝒰, τᶜˡ, constants)
    ξˡ = thermodynamic_adjustment_factor(qᵛ⁺, T, 𝒰, constants)
    timescale = ξˡ * τᶜˡ
    Sᶜᵒⁿᵈ = (qᵛ - qᵛ⁺) / timescale

    # Limit evaporation to available cloud liquid
    Sᶜᵒⁿᵈ_min = -max(0, qᶜˡ) / timescale
    return max(Sᶜᵒⁿᵈ, Sᶜᵒⁿᵈ_min)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the deposition/sublimation rate for cloud ice in a relaxation-to-saturation model.

This returns the rate of change of cloud ice mass fraction (kg/kg/s). Positive values indicate
deposition; negative values indicate sublimation. Sublimation is limited by the available cloud ice.
"""
@inline function deposition_rate(qᵛ, qᵛ⁺ⁱ, qᶜⁱ, T, 𝒰, τᶜⁱ, constants)
    ξⁱ = ice_thermodynamic_adjustment_factor(qᵛ⁺ⁱ, T, 𝒰, constants)
    timescale = ξⁱ * τᶜⁱ
    Sᵈᵉᵖ = (qᵛ - qᵛ⁺ⁱ) / timescale

    # Limit sublimation to available cloud ice
    Sᵈᵉᵖ_min = -max(0, qᶜⁱ) / timescale
    return max(Sᵈᵉᵖ, Sᵈᵉᵖ_min)
end

#####
##### Implicit relaxation to saturation over a stage
#####
#
# The rates above are evaluated at one state and applied by the time stepper over the interval
# `Δt` of the coming stage. Applied explicitly, a relaxation with time scale `τ` passes saturation
# where `Δt > τ` and grows in amplitude where `Δt > 2τ`. On the grid the cloud schemes therefore
# advance the relaxation by backward Euler over the stage, and return the equivalent rate.
#
# With `δqᵛ⁺ˡ = qᵛ - qᵛ⁺ˡ` and `δqᵛ⁺ⁱ = qᵛ - qᵛ⁺ⁱ` the vapor excess over liquid and over ice,
# condensation `Sˡ = δqᵛ⁺ˡ / (ξˡˡ τˡ)` and deposition `Sⁱ = δqᵛ⁺ⁱ / (ξⁱⁱ τⁱ)` draw on one vapor and
# heat one air, so that
#
#     ∂ₜδqᵛ⁺ˡ = Aˡ - ξˡˡ Sˡ - ξˡⁱ Sⁱ ,        ∂ₜδqᵛ⁺ⁱ = Aⁱ - ξⁱˡ Sˡ - ξⁱⁱ Sⁱ ,
#
# where `ξᵃᵇ = 1 + dqᵛ⁺ᵃ/dqᵇ` is the response of the excess over surface `a` to forming
# condensate of phase `b` (`two_phase_adjustment_factors`) and `A` is the external forcing of
# each excess. Backward Euler for both excesses, `τ ξ S = δqᵛ⁺ + Δt ∂ₜδqᵛ⁺`, is a 2×2 linear system
# for the two rates,
#
#     ξˡˡ (1 + ωˡ Δt) Sˡ + ωˡ Δt ξˡⁱ Sⁱ = ωˡ (δqᵛ⁺ˡ + Δt Aˡ) ,
#     ωⁱ Δt ξⁱˡ Sˡ + ξⁱⁱ (1 + ωⁱ Δt) Sⁱ = ωⁱ (δqᵛ⁺ⁱ + Δt Aⁱ) ,        ω = 1 / τ ,
#
# which reduces to the explicit rates at `Δt = 0` and, for one phase, to
# `S = (δqᵛ⁺ + Δt A) / (ξ (τ + Δt))`: the excess that the stage ends with is `τ / (τ + Δt)` of what
# it would end with without phase change, never past saturation, and in steady forcing it
# settles at `A τ` for any `Δt`. With both phases the liquid evaporates within the stage where
# the ice draws the vapor below liquid saturation (Wegener–Bergeron–Findeisen), which two
# separate implicit steps would miss.

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The responses `(; ξˡˡ, ξˡⁱ, ξⁱˡ, ξⁱⁱ)` of the vapor excess over liquid (first index `ˡ`) and
over ice (first index `ⁱ`) to forming cloud liquid (second index `ˡ`) and cloud ice (second
index `ⁱ`) from vapor, `ξᵃᵇ = 1 + dqᵛ⁺ᵃ/dqᵇ`, at the conserved variables of `𝒰`. `ξˡˡ` and `ξⁱⁱ`
are [`thermodynamic_adjustment_factor`](@ref) and [`ice_thermodynamic_adjustment_factor`](@ref).
"""
@inline function two_phase_adjustment_factors(qᵛ⁺ˡ, qᵛ⁺ⁱ, T, 𝒰, constants)
    ℒˡ = liquid_latent_heat(T, constants)
    ℒⁱ = ice_latent_heat(T, constants)
    Δcˡ = specific_heat_difference(constants, constants.liquid)
    Δcⁱ = specific_heat_difference(constants, constants.ice)
    ∂ln_pᵛ⁺ˡ∂T = ∂ln_pᵛ⁺_∂T(T, constants, PlanarLiquidSurface())
    ∂ln_pᵛ⁺ⁱ∂T = ∂ln_pᵛ⁺_∂T(T, constants, PlanarIceSurface())
    ξˡˡ = thermodynamic_adjustment_factor(qᵛ⁺ˡ, T, 𝒰, ℒˡ, Δcˡ, ∂ln_pᵛ⁺ˡ∂T, constants)
    ξˡⁱ = thermodynamic_adjustment_factor(qᵛ⁺ˡ, T, 𝒰, ℒⁱ, Δcⁱ, ∂ln_pᵛ⁺ˡ∂T, constants)
    ξⁱˡ = thermodynamic_adjustment_factor(qᵛ⁺ⁱ, T, 𝒰, ℒˡ, Δcˡ, ∂ln_pᵛ⁺ⁱ∂T, constants)
    ξⁱⁱ = thermodynamic_adjustment_factor(qᵛ⁺ⁱ, T, 𝒰, ℒⁱ, Δcⁱ, ∂ln_pᵛ⁺ⁱ∂T, constants)
    return (; ξˡˡ, ξˡⁱ, ξⁱˡ, ξⁱⁱ)
end

# The largest rate of evaporation or sublimation: the explicit rates remove the condensate `q`
# no faster than over `ξ τ`, and backward Euler for that decay over the stage leaves
# `c̃ / (1 + ω Δt / ξ)` of the condensate `c̃` that the stage has, which is positive for any `Δt`.
@inline implicit_condensate_loss_limit(c̃, ξ, ω, Δt) = -max(0, c̃) * ω / (ξ + ω * Δt)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The rate of condensation (positive) or evaporation (negative) of cloud that relaxes the vapor
excess `δqᵛ⁺` toward saturation at the rate `ω = 1/τ` by backward Euler over the stage interval
`Δt`, `ω δqᵛ⁺ / (ξ (1 + ω Δt))`. `δqᵛ⁺` is the excess that the stage would end with without phase
change (the excess it starts from and the external forcing over it), `ξ` the
[`thermodynamic_adjustment_factor`](@ref), and `c̃` the cloud that the stage has to evaporate.
It is [`condensation_rate`](@ref) at `Δt = 0`.
"""
@inline function implicit_condensation_rate(δqᵛ⁺, c̃, ξ, ω, Δt)
    S = ω * δqᵛ⁺ / (ξ * (1 + ω * Δt))
    return max(S, implicit_condensate_loss_limit(c̃, ξ, ω, Δt))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The rates `(Sˡ, Sⁱ)` of condensation and deposition (negative: evaporation and sublimation)
that relax the vapor excess over liquid `δqᵛ⁺ˡ` and over ice `δqᵛ⁺ⁱ` together by backward Euler over
the stage interval `Δt`, at the rates `ωˡ` and `ωⁱ` and with the responses `ξ` of
[`two_phase_adjustment_factors`](@ref). `δqᵛ⁺ˡ` and `δqᵛ⁺ⁱ` are the excesses that the stage would end
with without phase change, and `c̃ˡ` and `c̃ⁱ` the cloud liquid and ice that it has to
evaporate and sublimate. A phase that cannot grow (`liquid_grows` or `ice_grows` false) only
evaporates or sublimates.

Each rate solves its own equation given the other rate, within its limits: a rate that meets a
limit is held there and the other phase is relaxed alone, with the vapor
and the heat of the limited one. The rates are the explicit ones, [`condensation_rate`](@ref)
and [`deposition_rate`](@ref), at `Δt = 0`.
"""
@inline function implicit_condensation_deposition_rates(δqᵛ⁺ˡ, δqᵛ⁺ⁱ, c̃ˡ, c̃ⁱ, ξ, ωˡ, ωⁱ, Δt, liquid_grows, ice_grows)
    (; ξˡˡ, ξⁱˡ, ξⁱⁱ) = ξ
    # The two excesses decay together only where the cross responses do not exceed the direct
    # ones, ξˡⁱ ξⁱˡ ≤ ξˡˡ ξⁱⁱ. They do by up to 0.44 % below about 265 K, and the
    # excess over one surface then has no equilibrium while the other phase lasts. Limiting ξˡⁱ
    # keeps the system solvable for any Δt; what is left out is of second order in Δt.
    ξˡⁱ = min(ξ.ξˡⁱ, ξˡˡ * ξⁱⁱ / ξⁱˡ)

    aˡ = ξˡˡ * (1 + ωˡ * Δt)
    aⁱ = ξⁱⁱ * (1 + ωⁱ * Δt)
    bˡ = ωˡ * Δt * ξˡⁱ
    bⁱ = ωⁱ * Δt * ξⁱˡ
    yˡ = ωˡ * δqᵛ⁺ˡ
    yⁱ = ωⁱ * δqᵛ⁺ⁱ

    # Limits: what the stage has of each condensate, and no growth of a phase that cannot grow
    Sˡ⁻ = implicit_condensate_loss_limit(c̃ˡ, ξˡˡ, ωˡ, Δt)
    Sⁱ⁻ = implicit_condensate_loss_limit(c̃ⁱ, ξⁱⁱ, ωⁱ, Δt)
    Sˡ⁺ = ifelse(liquid_grows, oftype(Sˡ⁻, Inf), zero(Sˡ⁻))
    Sⁱ⁺ = ifelse(ice_grows, oftype(Sⁱ⁻, Inf), zero(Sⁱ⁻))

    # Each rate is the solution of its own equation given the other rate, held within its
    # limits. Each equation decreases with the other rate, and the map from one rate to itself
    # through the other has the slope bˡ bⁱ / (aˡ aⁱ) < 1, so there is exactly one such pair:
    # either both rates are free, or one is at a limit and the other follows from it. Each of
    # these candidates is formed, and the one that is consistent is the solution.
    Sˡ = (aⁱ * yˡ - bˡ * yⁱ) / (aˡ * aⁱ - bˡ * bⁱ)
    Sⁱ = (yⁱ - bⁱ * Sˡ) / aⁱ
    both_free = (Sˡ⁻ ≤ Sˡ) & (Sˡ ≤ Sˡ⁺) & (Sⁱ⁻ ≤ Sⁱ) & (Sⁱ ≤ Sⁱ⁺)

    # Ice at its loss limit, or unable to grow; liquid given that
    Sˡ₁ = clamp((yˡ - bˡ * Sⁱ⁻) / aˡ, Sˡ⁻, Sˡ⁺)
    ice_lost = (yⁱ - bⁱ * Sˡ₁) / aⁱ ≤ Sⁱ⁻
    Sˡ₂ = clamp(yˡ / aˡ, Sˡ⁻, Sˡ⁺)
    ice_held = !ice_grows & ((yⁱ - bⁱ * Sˡ₂) / aⁱ ≥ 0)

    # Liquid at its loss limit, or unable to grow; ice given that
    Sⁱ₃ = clamp((yⁱ - bⁱ * Sˡ⁻) / aⁱ, Sⁱ⁻, Sⁱ⁺)
    liquid_lost = (yˡ - bˡ * Sⁱ₃) / aˡ ≤ Sˡ⁻
    Sⁱ₄ = clamp(yⁱ / aⁱ, Sⁱ⁻, Sⁱ⁺)
    liquid_held = !liquid_grows & ((yˡ - bˡ * Sⁱ₄) / aˡ ≥ 0)

    # Where rounding leaves no candidate consistent, two of them coincide to rounding, and so
    # does the free pair held within the limits.
    Sˡ = clamp(Sˡ, Sˡ⁻, Sˡ⁺)
    Sⁱ = clamp(Sⁱ, Sⁱ⁻, Sⁱ⁺)
    Sˡ = ifelse(both_free, Sˡ, ifelse(ice_lost, Sˡ₁, ifelse(ice_held, Sˡ₂, ifelse(liquid_lost, Sˡ⁻, ifelse(liquid_held, zero(Sˡ), Sˡ)))))
    Sⁱ = ifelse(both_free, Sⁱ, ifelse(ice_lost, Sⁱ⁻, ifelse(ice_held, zero(Sⁱ), ifelse(liquid_lost, Sⁱ₃, ifelse(liquid_held, Sⁱ₄, Sⁱ)))))

    return Sˡ, Sⁱ
end

struct FourCategories{L, I, R, S, C, V, A}
    cloud_liquid :: L
    cloud_ice :: I
    rain :: R
    snow :: S
    collisions :: C
    hydrometeor_velocities :: V
    air :: A
end

FourCategories(cloud_liquid, cloud_ice, rain, snow, collisions, hydrometeor_velocities) =
    FourCategories(cloud_liquid, cloud_ice, rain, snow, collisions, hydrometeor_velocities, nothing)

const FourCategoryBulkMicrophysics = BulkMicrophysics{<:Any, <:FourCategories}
Base.summary(::FourCategoryBulkMicrophysics) = "FourCategoryBulkMicrophysics"

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return a `BulkMicrophysics` microphysics scheme.

# Keyword arguments
- `categories`: Microphysical categories (e.g., cloud liquid, cloud ice, rain, snow) or `nothing` for non-precipitating
- `cloud_formation`: Cloud formation scheme (default: `SaturationAdjustment`)
- `precipitation_boundary_condition`: Bottom boundary condition for precipitation sedimentation.
  - `nothing` (default): Precipitation passes through the bottom
  - `ImpenetrableBoundaryCondition()`: Precipitation collects at the bottom
- `negative_moisture_correction`: Correction scheme for negative moisture produced by advection.
  - `nothing` (default): No correction
    - `VerticalBorrowing()`: Vertical redistribution of the moisture prognostic only
  - `SpeciesBorrowing()`: Same-level species borrowing only
  - `SpeciesBorrowing(vertical_borrowing=VerticalBorrowing())`: Species borrowing with vertical redistribution
"""
function BulkMicrophysics(FT::DataType = Oceananigans.defaults.FloatType;
                          categories = nothing,
                          cloud_formation = SaturationAdjustment(FT),
                          precipitation_boundary_condition = nothing,
                          negative_moisture_correction = nothing)

    return BulkMicrophysics(cloud_formation, categories, precipitation_boundary_condition, negative_moisture_correction)
end

# Forward moisture_prognostic_name to cloud_formation scheme
AtmosphereModels.moisture_prognostic_name(bμp::BulkMicrophysics) =
    AtmosphereModels.moisture_prognostic_name(bμp.cloud_formation)

AtmosphereModels.moisture_prognostic_name(::NonEquilibriumCloudFormation) = :ρqᵛ

# Non-categorical bulk microphysics
const NCBM = BulkMicrophysics{<:Any, Nothing}
const NPBM = NCBM  # Alias: Non-Precipitating Bulk Microphysics

@inline AtmosphereModels.maybe_adjust_thermodynamic_state(𝒰₀, bμp::NCBM, qᵛ, constants) =
    AtmosphereModels.maybe_adjust_thermodynamic_state(𝒰₀, bμp.cloud_formation, qᵛ, constants)

@inline AtmosphereModels.microphysical_velocities(bμp::NCBM, μ, name) =
    AtmosphereModels.microphysical_velocities(bμp.cloud_formation, μ, name)

@inline AtmosphereModels.microphysical_tendency(bμp::NCBM, name, ρ, ℳ, 𝒰, constants) =
    AtmosphereModels.microphysical_tendency(bμp.cloud_formation, name, ρ, ℳ, 𝒰, constants)

AtmosphereModels.prognostic_field_names(::NPBM) = tuple()
AtmosphereModels.materialize_microphysical_fields(bμp::NPBM, grid, bcs) = materialize_microphysical_fields(bμp.cloud_formation, grid, bcs)

@inline function AtmosphereModels.update_microphysical_fields!(μ, i, j, k, grid, bμp::NPBM, ρ, 𝒰, constants)
    return update_microphysical_fields!(μ, i, j, k, grid, bμp.cloud_formation, ρ, 𝒰, constants)
end

# Forward grid_moisture_fractions to cloud_formation scheme
@inline function AtmosphereModels.grid_moisture_fractions(i, j, k, grid, bμp::NPBM, ρ, qᵛ, μ)
    return grid_moisture_fractions(i, j, k, grid, bμp.cloud_formation, ρ, qᵛ, μ)
end

# Forward prognostic_moisture_phase_fractions to cloud_formation scheme
@inline AtmosphereModels.prognostic_moisture_phase_fractions(i, j, k, grid, bμp::NPBM, μ, q) =
    AtmosphereModels.prognostic_moisture_phase_fractions(i, j, k, grid, bμp.cloud_formation, μ, q)

# Forward saturation_adjusted_equilibrium to cloud_formation scheme
@inline AtmosphereModels.saturation_adjusted_equilibrium(bμp::BulkMicrophysics) =
    AtmosphereModels.saturation_adjusted_equilibrium(bμp.cloud_formation)

# Forward state-based moisture_fractions to cloud_formation scheme
@inline function AtmosphereModels.moisture_fractions(bμp::NPBM, ℳ, qᵛ)
    return moisture_fractions(bμp.cloud_formation, ℳ, qᵛ)
end

# Disambiguation for specific state types
@inline function AtmosphereModels.moisture_fractions(bμp::NPBM, ℳ::WarmRainState, qᵛ)
    return moisture_fractions(bμp.cloud_formation, ℳ, qᵛ)
end

@inline function AtmosphereModels.moisture_fractions(bμp::NPBM, ℳ::NothingMicrophysicalState, qᵛ)
    return moisture_fractions(bμp.cloud_formation, ℳ, qᵛ)
end

@inline function AtmosphereModels.moisture_fractions(bμp::NPBM, ℳ::NamedTuple, qᵛ)
    return moisture_fractions(bμp.cloud_formation, ℳ, qᵛ)
end

# Forward mass fraction diagnostics to cloud_formation scheme
AtmosphereModels.liquid_mass_fraction(bμp::NPBM, model) =
    AtmosphereModels.liquid_mass_fraction(bμp.cloud_formation, model)
AtmosphereModels.ice_mass_fraction(bμp::NPBM, model) =
    AtmosphereModels.ice_mass_fraction(bμp.cloud_formation, model)

#####
##### Phase relaxation rate (see `AtmosphereModels.phase_relaxation_rate`)
#####

# A bulk scheme relaxes vapor as its cloud formation does: instantly for saturation adjustment,
# at the sum of the liquid and ice rates 1/τ of `ConstantRateCondensateFormation`.
@inline AtmosphereModels.phase_relaxation_rate(i, j, k, grid, bμp::BulkMicrophysics, μ, 𝒰, constants) =
    AtmosphereModels.phase_relaxation_rate(i, j, k, grid, bμp.cloud_formation, μ, 𝒰, constants)

AtmosphereModels.instantaneous_phase_relaxation(bμp::BulkMicrophysics) =
    AtmosphereModels.instantaneous_phase_relaxation(bμp.cloud_formation)

@inline AtmosphereModels.phase_relaxation_rate(i, j, k, grid, cloud_formation::NonEquilibriumCloudFormation, μ, 𝒰, constants) =
    constant_formation_rate(cloud_formation.liquid, grid) + constant_formation_rate(cloud_formation.ice, grid)

@inline AtmosphereModels.phase_relaxation_rates(i, j, k, grid, bμp::BulkMicrophysics, μ, 𝒰, constants) =
    AtmosphereModels.phase_relaxation_rates(i, j, k, grid, bμp.cloud_formation, μ, 𝒰, constants)

@inline AtmosphereModels.phase_relaxation_rates(i, j, k, grid, cloud_formation::NonEquilibriumCloudFormation, μ, 𝒰, constants) =
    AtmosphereModels.uniform_phase_relaxation_rates(grid, cloud_formation)

@inline AtmosphereModels.uniform_phase_relaxation_rates(grid, bμp::BulkMicrophysics) =
    AtmosphereModels.uniform_phase_relaxation_rates(grid, bμp.cloud_formation)

# The cloud liquid is distributed; the cloud ice is not
@inline AtmosphereModels.uniform_phase_relaxation_rates(grid, cloud_formation::NonEquilibriumCloudFormation) =
    (; ωˡ = constant_formation_rate(cloud_formation.liquid, grid), ωᵈⁱ = constant_formation_rate(cloud_formation.ice, grid),
       ωʷⁱ = zero(eltype(grid)))

@inline constant_formation_rate(formation::ConstantRateCondensateFormation, grid) = convert(eltype(grid), formation.rate)
@inline constant_formation_rate(formation, grid) = zero(eltype(grid))

AtmosphereModels.has_ice_phase(bμp::BulkMicrophysics) = AtmosphereModels.has_ice_phase(bμp.cloud_formation)
AtmosphereModels.has_ice_phase(::NonEquilibriumCloudFormation{<:Any, Nothing}) = false
