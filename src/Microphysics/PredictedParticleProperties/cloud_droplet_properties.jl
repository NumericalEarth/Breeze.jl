#####
##### Cloud Droplet Properties
#####
##### Cloud droplet properties for the P3 scheme.
#####

"""
    CloudShape{FT}

Coefficients of the Liu-Daum (2000)-type relation that diagnoses the cloud gamma PSD
shape parameter ``μ^{cl}`` from the droplet number density, together with the bounds the
diagnosis is clamped to. Evaluated by [`liu_daum_shape_parameter`](@ref):

```math
\\chi = \\mathbb{C}_{cl,1} \\, N^{cl} + \\mathbb{C}_{cl,2}, \\qquad
\\mu^{cl} = \\mathrm{clamp}\\!\\left(\\frac{1}{\\chi^2} - 1,\\;
                                    \\mathbb{C}_{cl,3},\\; \\mathbb{C}_{cl,4}\\right)
```

``\\chi`` is the relative dispersion of the droplet spectrum, and
``(\\mathbb{C}_{cl,1}, \\mathbb{C}_{cl,2})`` are the
Liu-Daum regression of ``\\chi`` on droplet concentration, fit to aircraft measurements of
warm cloud droplet spectra: at fixed water content, more droplets means a narrower
spectrum, hence a larger ``μ^{cl}``. The free parameters
``(\\mathbb{C}_{cl,3}, \\mathbb{C}_{cl,4})`` bound ``μ^{cl}`` to the range over which
the fit was measured.

The coefficient is stated here for the absolute number density in SI units [m⁻³], so
``\\mathbb{C}_{cl,1}`` carries units of m³. The published form uses cm⁻³, hence the 10⁻⁶ difference from
the printed 5.714 × 10⁻⁴.

See the constructor for the meaning, units and defaults of each coefficient.
"""
struct CloudShape{FT}
    relative_dispersion_number_coefficient :: FT # ℂᶜˡ₁, multiplying Nᶜˡ [m³]
    relative_dispersion_intercept :: FT          # ℂᶜˡ₂, the intercept [-]
    minimum_shape_parameter :: FT                # ℂᶜˡ₃, lower bound on diagnosed μᶜˡ [-]
    maximum_shape_parameter :: FT                # ℂᶜˡ₄, upper bound on diagnosed μᶜˡ [-]
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct `CloudShape`.

# Keyword Arguments

- `relative_dispersion_number_coefficient`: ``\\mathbb{C}_{cl,1}`` [m³], default `5.714e-10`
- `relative_dispersion_intercept`: ``\\mathbb{C}_{cl,2}`` [-], default `0.2714`
- `minimum_shape_parameter`: ``\\mathbb{C}_{cl,3}`` [-], default `2`
- `maximum_shape_parameter`: ``\\mathbb{C}_{cl,4}`` [-], default `15`

# Examples

```jldoctest
using Breeze.Microphysics.PredictedParticleProperties: CloudShape
CloudShape(Float64)

# output
CloudShape(ℂᶜˡ₁=5.714e-10 m³, ℂᶜˡ₂=0.2714, ℂᶜˡ₃=2.0, ℂᶜˡ₄=15.0)
```
"""
function CloudShape(FT::DataType = Oceananigans.defaults.FloatType;
                    relative_dispersion_number_coefficient = 5.714e-10,
                    relative_dispersion_intercept = 0.2714,
                    minimum_shape_parameter = 2,
                    maximum_shape_parameter = 15)

    ℂᶜˡ₁ = relative_dispersion_number_coefficient
    ℂᶜˡ₂ = relative_dispersion_intercept
    ℂᶜˡ₃ = minimum_shape_parameter
    ℂᶜˡ₄ = maximum_shape_parameter

    ℂᶜˡ₁ ≥ 0 || throw(ArgumentError("relative_dispersion_number_coefficient must be nonnegative, got $ℂᶜˡ₁"))
    ℂᶜˡ₂ > 0 || throw(ArgumentError("relative_dispersion_intercept must be positive, got $ℂᶜˡ₂"))
    ℂᶜˡ₃ ≤ ℂᶜˡ₄ || throw(ArgumentError("minimum_shape_parameter $ℂᶜˡ₃ exceeds maximum_shape_parameter $ℂᶜˡ₄"))

    return CloudShape(FT(ℂᶜˡ₁), FT(ℂᶜˡ₂), FT(ℂᶜˡ₃), FT(ℂᶜˡ₄))
end

# Allow a container built at one precision to be reused at another, so that
# `CloudDroplets(Float32; shape = CloudShape(Float64; ...))`
# keeps the configured values instead of erroring on the field types. The identity method is
# also the tie-breaker that keeps `convert` unambiguous against `Base.convert(::Type{T}, ::T)`.
Base.convert(::Type{CloudShape{FT}}, p::CloudShape) where FT =
    CloudShape(FT(p.relative_dispersion_number_coefficient), FT(p.relative_dispersion_intercept),
               FT(p.minimum_shape_parameter), FT(p.maximum_shape_parameter))

Base.convert(::Type{CloudShape{FT}}, p::CloudShape{FT}) where FT = p

Base.summary(::CloudShape) = "CloudShape"

function Base.show(io::IO, p::CloudShape)
    print(io, summary(p), "(")
    print(io, "ℂᶜˡ₁=", p.relative_dispersion_number_coefficient, " m³, ")
    print(io, "ℂᶜˡ₂=", p.relative_dispersion_intercept, ", ")
    print(io, "ℂᶜˡ₃=", p.minimum_shape_parameter, ", ")
    print(io, "ℂᶜˡ₄=", p.maximum_shape_parameter, ")")
end

# Prescribed cloud droplet parameters for warm microphysics; see the
# `CloudDroplets` constructor.
struct CloudDroplets{FT}
    number_concentration :: FT
    condensation_timescale :: FT
    # Coefficients and bounds of the Liu-Daum relative-dispersion relation. Read by every
    # path that diagnoses μᶜˡ from a local droplet number: `diagnose_cloud_size_distribution` and
    # `immersion_freezing_cloud_rate`, as well as the constructor below.
    shape :: CloudShape{FT}
    # Cloud gamma PSD shape parameter μᶜˡ ∈ [ℂᶜˡ₃, ℂᶜˡ₄] at `number_concentration`,
    # from the Liu-Daum (2000) relation. Process rates diagnose the local μᶜˡ from `shape`.
    shape_parameter :: FT
    # PSD correction for cloud immersion freezing at `shape_parameter`:
    # C(μᶜˡ) = Γ(μᶜˡ+7)Γ(μᶜˡ+1)/Γ(μᶜˡ+4)²
    freezing_psd_correction :: FT
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Diagnose the cloud droplet gamma PSD shape parameter μᶜˡ from the absolute number
concentration `Nᶜˡ` [m⁻³] and the [`CloudShape`](@ref) `shape`:

```math
\\chi = \\mathbb{C}_{cl,1} \\, N^{cl} + \\mathbb{C}_{cl,2}, \\qquad
\\mu^{cl} = \\mathrm{clamp}\\!\\left(\\frac{1}{\\chi^2} - 1,\\;
                                    \\mathbb{C}_{cl,3},\\; \\mathbb{C}_{cl,4}\\right)
```

The relation is written for the absolute number density, so a specific droplet
number [kg⁻¹] would first have to be multiplied by ρ. `Nᶜˡ` here is already the
absolute density [m⁻³], so no ρ is required.

Every model path — construction-time diagnosis, `diagnose_cloud_size_distribution`, and the
`immersion_freezing_cloud_rate` PSD correction — passes `p3.cloud.shape`, so a
custom fit reaches all three.

# Examples

```jldoctest
using Breeze.Microphysics.PredictedParticleProperties: CloudShape,
                                                       liu_daum_shape_parameter
shape = CloudShape(Float64)
round(liu_daum_shape_parameter(100e6, shape), digits=1)  # continental default

# output
8.3
```
"""
@inline function liu_daum_shape_parameter(Nᶜˡ, shape, arithmetic = IEEEArithmetic())
    FT = typeof(float(Nᶜˡ))
    ℂᶜˡ₁ = FT(shape.relative_dispersion_number_coefficient)
    ℂᶜˡ₂ = FT(shape.relative_dispersion_intercept)
    # χ is the relative dispersion of the droplet spectrum; see `CloudShape`
    # for what the regression means and why the bounds are there.
    χ = ℂᶜˡ₁ * Nᶜˡ + ℂᶜˡ₂
    μᶜˡ = @withmath arithmetic FT(1) / χ^2 - FT(1)
    ℂᶜˡ₃ = FT(shape.minimum_shape_parameter)
    ℂᶜˡ₄ = FT(shape.maximum_shape_parameter)
    return clamp(μᶜˡ, ℂᶜˡ₃, ℂᶜˡ₄)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Convenience wrapper evaluating [`liu_daum_shape_parameter`](@ref) with the default
[`CloudShape`](@ref).

Provided for interactive use only. No prognostic or immersion-freezing path may call it:
those must read `p3.cloud.shape` so that a configured fit is actually used.
"""
@inline liu_daum_shape_parameter(Nᶜˡ) = liu_daum_shape_parameter(Nᶜˡ, CloudShape(typeof(float(Nᶜˡ))))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct `CloudDroplets` with prescribed parameters.

Cloud droplets in P3 are treated simply: their number concentration is
*prescribed* rather than predicted. This is a common simplification
appropriate for many applications where aerosol-cloud interactions
are not the focus.

**Why prescribe Nᶜˡ?**

Predicting cloud droplet number Nᶜˡ requires treating aerosol activation
physics, which adds substantial complexity. For simulations focused
on ice processes or bulk precipitation, prescribed Nᶜˡ is sufficient.

The prescribed-Nᶜˡ simplification means: (1) homogeneous freezing below −40°C
transfers the *prescribed* Nᶜˡ rather than a locally depleted droplet count, and
(2) autoconversion sensitivity to Nᶜˡ is controlled by the prescribed value rather
than dynamically. Pass `aerosol = AerosolActivation(AerosolMode())` to predict Nᶜˡ
instead.

There is no separate mass-number consistency cap on homogeneous freezing:
`homogeneous_freezing_cloud_rate` transfers all of Nᶜˡ at
`T < homogeneous_freezing_temperature`. `compute_p3_process_rates` diagnoses the
rate from the *post-process* residual cloud and rescales mass and number together
by a single `sink_limiting_factor`. This limits the frozen mass to the residual
cloud while preserving its diagnosed mass-number ratio; it does not impose a
minimum frozen-particle mass or independently limit the transferred number.

**Cloud DSD shape parameter:** Process rates diagnose `μᶜˡ` from the local droplet
concentration via [`liu_daum_shape_parameter`](@ref), using the relation and bounds
in `shape`. This applies to both prescribed and prognostic droplet number.
Configure `shape` for sensitivity studies that change the simulated PSD.

The `shape_parameter` keyword replaces the value stored in the `shape_parameter` field.
It does not change the PSD or freezing rates used in a simulation.

The stored `freezing_psd_correction = Γ(μᶜˡ+7)Γ(μᶜˡ+1)/Γ(μᶜˡ+4)²` is evaluated at
`shape_parameter`. `immersion_freezing_cloud_rate` recomputes the correction from
the local μᶜˡ with [`psd_correction_spherical_volume`](@ref).

**Typical values:**
- Continental: Nᶜˡ ~ 100-300 × 10⁶ m⁻³ → μᶜˡ ~ 4–8
- Marine: Nᶜˡ ~ 50-100 × 10⁶ m⁻³ → μᶜˡ ~ 8–10

**Autoconversion:**
Cloud droplets are converted to rain via collision-coalescence following
[Khairoutdinov and Kogan (2000)](@cite KhairoutdinovKogan2000).

# Keyword Arguments

- `number_concentration`: Nᶜˡ [1/m³], default 200×10⁶
- `condensation_timescale`: τ [s], default 1.0: the fixed relaxation time of cloud liquid
  with `cloud_relaxation = CondensationTimescaleRelaxation()` in P3, ``ωˡ = 1/τ``. Not read
  with the default `DiffusionalGrowthRelaxation()`.
- `shape`: [`CloudShape`](@ref) holding the coefficients and bounds
  of the Liu-Daum relation, default `CloudShape(FT)`. Read by every path that
  diagnoses μᶜˡ from a local droplet number.
- `shape_parameter`: μᶜˡ for cloud gamma PSD [-], default `nothing` (diagnosed
  from Nᶜˡ via Liu-Daum relation). Pass an explicit value to override the
  construction-time diagnosis only.

# References

[Morrison and Milbrandt (2015a)](@cite Morrison2015parameterization),
[Khairoutdinov and Kogan (2000)](@cite KhairoutdinovKogan2000).

# Examples

```jldoctest
using Oceananigans, Breeze
using Breeze.Microphysics.PredictedParticleProperties: CloudDroplets
cloud = CloudDroplets()
round(cloud.shape_parameter, digits=1)  # μᶜˡ diagnosed from Nᶜˡ = 200×10⁶ m⁻³

# output
5.7
```
"""
function CloudDroplets(FT = Oceananigans.defaults.FloatType;
               number_concentration = 200e6,
               condensation_timescale = 1,
               shape = CloudShape(FT),
               shape_parameter = nothing)
    shape = convert(CloudShape{FT}, shape)
    # Convert before diagnosing so the relation is evaluated entirely in `FT`; otherwise a
    # `Float64` keyword would promote the whole calculation in a `Float32` scheme.
    Nᶜˡ = FT(number_concentration)
    μᶜˡ = isnothing(shape_parameter) ? liu_daum_shape_parameter(Nᶜˡ, shape) : FT(shape_parameter)
    freezing_psd_correction = psd_correction_spherical_volume(μᶜˡ)
    return CloudDroplets(Nᶜˡ, FT(condensation_timescale), shape, μᶜˡ, FT(freezing_psd_correction))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Slope parameter λᶜˡ [1/m] of the cloud gamma PSD carrying absolute mass
`qᶜˡ_abs` [kg/m³] at number `Nᶜˡ` [1/m³] and shape `μᶜˡ`, before the
mean-diameter bounds of [`cloud_slope_bounds`](@ref) are applied.
"""
@inline function unbounded_cloud_slope_parameter(Nᶜˡ, μᶜˡ, qᶜˡ_abs, ρᴸ, arithmetic = IEEEArithmetic())
    FT = typeof(qᶜˡ_abs)
    return @withmath arithmetic cbrt(FT(π) * ρᴸ * Nᶜˡ * (μᶜˡ + 3) * (μᶜˡ + 2) * (μᶜˡ + 1) / (FT(6) * qᶜˡ_abs))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Bounds `(minimum_slope, maximum_slope)` [1/m] on the cloud PSD slope,
`λ_min = (μᶜˡ + 1) / ⟨D⟩_max` and `λ_max = (μᶜˡ + 1) / ⟨D⟩_min`, from the mean-diameter
bounds `parameters.maximum_mean_droplet_diameter` and
`parameters.minimum_mean_droplet_diameter`.

Both bounds carry the same `(μᶜˡ + 1)` factor, so what they really bound is the mean
droplet *diameter* rather than the slope itself. For the gamma PSD
``N(D) = N_0 D^{μ} e^{-λ D}``, the number-weighted mean diameter is

```math
\\langle D \\rangle = \\frac{\\int_0^∞ D\\, N(D)\\, dD}{\\int_0^∞ N(D)\\, dD}
                    = \\frac{Γ(μ + 2)}{λ\\, Γ(μ + 1)}
                    = \\frac{μ + 1}{λ},
```

using ``Γ(z + 1) = z\\, Γ(z)``, so dividing the shared ``μ + 1`` factor back out
recovers the bounding diameters exactly, whatever ``μᶜˡ`` was diagnosed. The
defaults admit mean droplet diameters of 1–40 μm.
"""
@inline function cloud_slope_bounds(μᶜˡ, parameters)
    FT = typeof(μᶜˡ)
    # (μᶜˡ + 1) / ℂᶜˡ₅ and (μᶜˡ + 1) / ℂᶜˡ₆, with the reciprocals stored in `ProcessRate`.
    inverse_ℂᶜˡ₅ = FT(parameters.inverse_maximum_mean_droplet_diameter)
    inverse_ℂᶜˡ₆ = FT(parameters.inverse_minimum_mean_droplet_diameter)
    return ((μᶜˡ + 1) * inverse_ℂᶜˡ₅, (μᶜˡ + 1) * inverse_ℂᶜˡ₆)
end

# The droplet number [1/m³] that carries the cloud content `qᶜˡ_abs` [kg/m³] at the slope `λᶜˡ`:
# N = qᶜˡ_abs × 6 λ³ / (π ρʷ Γ(μ+4)/Γ(μ+1)), with Γ(μ+4)/Γ(μ+1) = (μ+3)(μ+2)(μ+1).
@inline function cloud_number_from_slope(qᶜˡ_abs, λᶜˡ, μᶜˡ, ρᴸ, arithmetic = IEEEArithmetic())
    FT = typeof(qᶜˡ_abs)
    return @withmath arithmetic qᶜˡ_abs * FT(6) * λᶜˡ^3 / (FT(π) * ρᴸ * (μᶜˡ + 3) * (μᶜˡ + 2) * (μᶜˡ + 1))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Bounded cloud PSD slope λᶜˡ [1/m]: [`unbounded_cloud_slope_parameter`](@ref) clamped to
[`cloud_slope_bounds`](@ref).
"""
@inline function cloud_slope_parameter(Nᶜˡ, μᶜˡ, qᶜˡ_abs, ρᴸ, parameters, arithmetic = IEEEArithmetic())
    minimum_slope, maximum_slope = cloud_slope_bounds(μᶜˡ, parameters)
    return clamp(unbounded_cloud_slope_parameter(Nᶜˡ, μᶜˡ, qᶜˡ_abs, ρᴸ, arithmetic),
                 minimum_slope, maximum_slope)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the cloud number concentration [1/m³] adjusted for the cloud slope bounds.

When the cloud mass is too small (or too large) to support the prescribed `Nᶜˡ` at
the given `μᶜˡ`, the slope parameter hits its bounds. The number is then recomputed
from the clamped slope to maintain mass-PSD consistency, so that downstream rates
(autoconversion, immersion freezing) see a physically consistent cloud number.
"""
@inline bounded_cloud_number(Nᶜˡ, μᶜˡ, qᶜˡ, ρ, ρᴸ, mass_scale_floor, parameters, arithmetic = IEEEArithmetic()) =
    bounded_cloud_number_and_slope(Nᶜˡ, μᶜˡ, qᶜˡ, ρ, ρᴸ, mass_scale_floor, parameters, arithmetic).Nᶜˡ

# The bounded number together with the clamped slope it was built from, which is the
# slope of the bounded population (`cloud_slope_parameter` of the bounded number).
@inline function bounded_cloud_number_and_slope(Nᶜˡ, μᶜˡ, qᶜˡ, ρ, ρᴸ, mass_scale_floor, parameters, arithmetic = IEEEArithmetic())
    FT = typeof(qᶜˡ)
    qᶜˡ_abs = max(qᶜˡ * ρ, FT(mass_scale_floor))  # absolute cloud content [kg/m³]

    unbounded_slope = unbounded_cloud_slope_parameter(Nᶜˡ, μᶜˡ, qᶜˡ_abs, ρᴸ, arithmetic)
    minimum_slope, maximum_slope = cloud_slope_bounds(μᶜˡ, parameters)
    λᶜˡ = clamp(unbounded_slope, minimum_slope, maximum_slope)

    # If the slope was clamped, recompute N from it to maintain mass consistency
    Nᶜˡ_bounded = cloud_number_from_slope(qᶜˡ_abs, λᶜˡ, μᶜˡ, ρᴸ, arithmetic)

    # Only adjust when clamping was needed; use per-volume [1/m³] convention
    needs_adjustment = (unbounded_slope < minimum_slope) | (unbounded_slope > maximum_slope)
    return (; Nᶜˡ = ifelse(needs_adjustment, Nᶜˡ_bounded, Nᶜˡ), λᶜˡ)
end

Base.summary(::CloudDroplets) = "CloudDroplets"

function Base.show(io::IO, c::CloudDroplets)
    print(io, summary(c), "(")
    print(io, "nᶜˡ=", c.number_concentration, " m⁻³, ")
    print(io, "μᶜˡ=", round(c.shape_parameter, digits=2), ")")
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Diagnose the cloud PSD state from cloud liquid and cloud number.

The cloud number is converted from the specific number `nᶜˡ` [kg⁻¹] (prognostic, or
the prescribed concentration divided by ρ) to an absolute concentration, then
diagnose `μᶜˡ` via Liu-Daum, apply the slope bounds, and return the adjusted
cloud number together with the shape and slope parameters `μᶜˡ` and `λᶜˡ`.
"""
@inline function diagnose_cloud_size_distribution(p3, qᶜˡ, nᶜˡ, ρ)
    FT = typeof(qᶜˡ + nᶜˡ + ρ)
    qᶜˡ₊ = max(0, qᶜˡ)
    parameters = p3.process_rates
    floors = parameters.floors
    # The floor must be `FT`-wrapped: an untyped literal promotes `nᶜˡ₊` and every
    # quantity derived from it to Float64 in a Float32 run, which leaves the returned
    # `nᶜˡ` inferred as `Union{Float32, Float64}` through the `ifelse` below.
    nᶜˡ₊ = max(nᶜˡ, FT(p3.minimum_number_per_unit_mass))
    Nᶜˡ = nᶜˡ₊ * ρ
    ρᴸ = parameters.liquid_water_density
    mass_scale = FT(floors.mass_scale)

    μᶜˡ = liu_daum_shape_parameter(Nᶜˡ, p3.cloud.shape, p3.arithmetic)
    # The clamped slope is the slope of the bounded population: where the clamp did not
    # fire the bounded number is the input number, and where it did the number was
    # rebuilt from the clamped slope, so re-diagnosing it would only round-trip.
    bounded = bounded_cloud_number_and_slope(Nᶜˡ, μᶜˡ, qᶜˡ₊, ρ, ρᴸ, mass_scale, parameters, p3.arithmetic)
    Nᶜˡ_bounded = bounded.Nᶜˡ
    nᶜˡ_bounded = safe_divide(Nᶜˡ_bounded, ρ, zero(FT), p3.arithmetic)
    λᶜˡ = bounded.λᶜˡ

    return (; Nᶜˡ = Nᶜˡ_bounded,
            nᶜˡ = nᶜˡ_bounded,
            μᶜˡ,
            λᶜˡ)
end

#####
##### The phase relaxation rate of cloud liquid
#####

"""
$(TYPEDEF)

The phase relaxation rate of cloud liquid is that of the diffusional growth of the droplets,
``ωˡ = 4π Dᵛ Nᶜˡ r̄ / ξˡ``, which depends on the droplet number and size (the default
`cloud_relaxation` of [`PredictedParticlePropertiesMicrophysics`](@ref)).

```jldoctest
julia> using Breeze.Microphysics.PredictedParticleProperties: DiffusionalGrowthRelaxation

julia> DiffusionalGrowthRelaxation()
DiffusionalGrowthRelaxation()
```
"""
struct DiffusionalGrowthRelaxation end

"""
$(TYPEDEF)

The phase relaxation rate of cloud liquid is fixed, ``ωˡ = 1 / τ``, with ``τ`` the
`condensation_timescale` of the [`CloudDroplets`](@ref Breeze.Microphysics.PredictedParticleProperties.CloudDroplets)
of P3, whatever the droplet number and size, and also where there is no cloud liquid. Cloud
liquid then condenses at ``(δqᵛ⁺ˡ + Γ) / τ`` (before the coupling with rain and ice), its
implicit relaxation uses the same rate, and `AtmosphereModels.phase_relaxation_rate` returns
``ωᶜ = 1/τ + ωⁱ`` (``1/τ`` without ice).

```jldoctest
julia> using Breeze

julia> using Breeze.Microphysics.PredictedParticleProperties: CondensationTimescaleRelaxation, CloudDroplets

julia> p3 = PredictedParticlePropertiesMicrophysics(; cloud=CloudDroplets(; condensation_timescale=5),
                                                      cloud_relaxation = CondensationTimescaleRelaxation());

julia> p3.cloud_relaxation
CondensationTimescaleRelaxation()
```
"""
struct CondensationTimescaleRelaxation end

validate_p3_cloud_relaxation(relaxation::DiffusionalGrowthRelaxation) = relaxation
validate_p3_cloud_relaxation(relaxation::CondensationTimescaleRelaxation) = relaxation
validate_p3_cloud_relaxation(relaxation) =
    throw(ArgumentError("The `cloud_relaxation` of P3 must be `DiffusionalGrowthRelaxation()` or " *
                        "`CondensationTimescaleRelaxation()`; got $(summary(relaxation))."))
