#####
##### `TKEBasedTurbulenceClosure`: a vertical eddy-diffusivity closure with prognostic turbulent
##### kinetic energy, in the spirit of CATKE (Wagner et al. 2025)
#####
#####   Kᵘ = 𝕊ᵘ ℓ √e,   Kᶜ = 𝕊ᶜ ℓ √e,   Kᵉ = 𝕊ᵉ ℓ √e,   ε = 𝕊ᴰ e^{3/2} / ℓ
#####   ℓ  = a mixing-length formulation built on the buoyancy penetration depth ℓᵇ = √e / N and the wall length ℂˢ z
#####   ∂ₜ(ρe) + ∇·(ρ u e) = ∂z(ρ Kᵉ ∂z e) + ρ (P + B − ε),   P = Kᵘ S²,  B = −Kᶜ N²
#####
##### The static stability N² is diagnosed once per stage at the cell interfaces and stored with the
##### closure fields, so that the mixing length, the buoyancy flux and the stability functions all
##### see one value. `MoistStaticStability` (the default) is the gradient of the buoyancy of the
##### dynamics, ∂z_b, where the air is subsaturated, and the buoyancy frequency of a saturated
##### displacement where it is saturated; `DryStaticStability` is ∂z_b everywhere (static_stability.jl).
#####
##### Three formulations of the mixing length share the wall coefficient ℂˢ and are computed column by
##### column, once per stage, into `closure_fields.ℓᵐ`: `LocalMinimumMixingLength`, ℓ = min(ℂˢ z, ℓᵇ),
##### which knows only the ground and the stratification at the eddy's own level; `IntegralMixingLength`,
##### the parcel lengths of Bougeault & Lacarrère (1989), a walk per face; and the default
##### `GradientLimitedMixingLength`, with separate wall coefficient ℂˢ and interior slope ℂⁱ — the lower envelope of
##### every level's penetration depth, two sweeps per column, the construction of NEMO's TKE scheme —
##### which bounds ℓ by the stratified air above and below an elevated neutral or unstable layer, where
##### the local minimum lets it grow to the distance to the ground.
#####
##### The stability functions 𝕊ᵘ, 𝕊ᶜ, 𝕊ᵉ, 𝕊ᴰ are either constants (`ConstantStabilityFunctions`) or
##### rational functions of the Richardson number (`RationalStabilityFunction`), in
##### richardson_number_stability_functions.jl.
#####
##### The tracer `ρe` is advected and vertically diffused (with Kᵉ) by the dynamical core like every
##### other scalar. Following CATKE, the sinks — dissipation, the negative part of the buoyancy flux
##### and the damping of negative TKE — enter the same vertically implicit tridiagonal solve as the
##### diffusion, through the linear coefficient `Lᵉ` and `implicit_linear_coefficient`, and the
##### sources — shear production and the positive part of the buoyancy flux — enter the stage
##### tendency through `compute_closure_tendencies!`. Under an explicit time discretization the
##### sinks are added to the tendency as well.
#####

using Oceananigans.TurbulenceClosures.TKEBasedVerticalDiffusivities:
    shearᶜᶜᶠ, ℑbzᵃᵃᶜ, mask_diffusivity, turbulent_velocityᶜᶜᶜ

using Oceananigans.TurbulenceClosures: height_above_bottomᶜᶜᶠ, height_above_bottomᶜᶜᶜ, shear_production
using Oceananigans.Units: minute

#####
##### Stability functions
#####

"""
$(TYPEDEF)

Constant stability functions for [`TKEBasedTurbulenceClosure`](@ref): the mixing lengths for
momentum, tracers and turbulent kinetic energy are constant multiples of the primary length ``ℓ``,

```math
ℓᵘ = ℂᵘ ℓ, \\qquad ℓᶜ = ℂᶜ ℓ, \\qquad ℓᵉ = ℂᵉ ℓ,
```

and the dissipation length is ``ℓᴰ = ℓ / ℂᴰ``, so that ``ε = ℂᴰ e^{3/2} / ℓ``.

The turbulent Prandtl number is ``Pr = ℂᵘ / ℂᶜ`` and the TKE Schmidt number ``ℂᵘ / ℂᵉ``. In a
neutral constant-stress layer, where ``ℓ = ℂˢ z`` with ``ℂˢ`` the wall coefficient of
[`AbstractMixingLength`](@ref), production balances dissipation at ``e / u_\\star² = 1 / \\sqrt{ℂᵘ ℂᴰ}``
with a logarithmic wind profile of von Kármán constant ``κ = ℂˢ (ℂᵘ³ / ℂᴰ)^{1/4}``; in stratified
steady state, where ``ℓ = \\sqrt{e} / N``, the gradient Richardson number is
``Ri^\\dagger = ℂᵘ / (ℂᶜ + ℂᴰ)``.

The defaults are the Mellor–Yamada coefficients of [Nakanishi and Niino (2009)](@cite NakanishiNiino2009)
re-expressed for this normalization of the mixing length (``κ = 0.4``, ``e/u_\\star² = 4.2``,
``Pr = 0.74``, ``Ri^\\dagger = 0.25``); they are placeholders for calibration. The conversion from
the normalization ``ℓ = \\min(z, Cᴺ \\sqrt{e} / N)`` is [`absorb_stratification_coefficient`](@ref).

Fields
======

$(TYPEDFIELDS)
"""
Base.@kwdef struct ConstantStabilityFunctions{FT}
    ℂᵘ :: FT = 0.149
    ℂᶜ :: FT = 0.201
    ℂᵉ :: FT = 0.298
    ℂᴰ :: FT = 0.388
end

## `Base.@kwdef` on a `{FT}` struct requires every field to share one type, so mixed
## integer/float keyword arguments — `ConstantStabilityFunctions(ℂᵉ = 1)` — are promoted here.
ConstantStabilityFunctions(ℂᵘ, ℂᶜ, ℂᵉ, ℂᴰ) = ConstantStabilityFunctions(promote(ℂᵘ, ℂᶜ, ℂᵉ, ℂᴰ)...)

Base.summary(sf::ConstantStabilityFunctions{FT}) where FT = "ConstantStabilityFunctions{$FT}"

# The lines under the stability functions' summary, with `prefix` for nesting in the closure's show
function show_stability_function_lines(io::IO, sf::ConstantStabilityFunctions, prefix)
    print(io, prefix, "├── ℂᵘ: ", prettysummary(sf.ℂᵘ), '\n',
              prefix, "├── ℂᶜ: ", prettysummary(sf.ℂᶜ), '\n',
              prefix, "├── ℂᵉ: ", prettysummary(sf.ℂᵉ), '\n',
              prefix, "└── ℂᴰ: ", prettysummary(sf.ℂᴰ))
    return nothing
end

function Base.show(io::IO, sf::ConstantStabilityFunctions)
    print(io, summary(sf), '\n')
    show_stability_function_lines(io, sf, "")
end

# The neutral momentum and dissipation coefficients ``(ℂᵘ⁰, ℂᴰ⁰)`` of the stability functions
neutral_momentum_and_dissipation_coefficients(sf::ConstantStabilityFunctions) = (sf.ℂᵘ, sf.ℂᴰ)
neutral_momentum_and_dissipation_coefficients(sf) = (sf.ℂᵘ⁰, sf.ℂᴰ⁰)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the wall coefficient ``ℂˢ`` of a [`GradientLimitedMixingLength`](@ref) with which the
neutral values ``ℂᵘ⁰`` and ``ℂᴰ⁰`` of `stability_functions` give a log layer with von Kármán's
constant ``κ`` = `von_karman_constant`:

```math
ℂˢ = κ \\left( \\frac{ℂᴰ⁰}{(ℂᵘ⁰)^3} \\right)^{1/4} .
```

In a neutral surface layer, where shear production balances dissipation, the mixing length
``ℓ = ℂˢ z`` gives the eddy viscosity ``ℂᵘ⁰ ℓ \\sqrt{e} = κ u_\\star z`` for this ``ℂˢ``.

```jldoctest
using Breeze
using Breeze.TurbulenceClosures: neutral_wall_length_coefficient

neutral_wall_length_coefficient(RationalStabilityFunction())

# output
0.7877315198717979
```
"""
function neutral_wall_length_coefficient(stability_functions; von_karman_constant = 0.4)
    ℂᵘ⁰, ℂᴰ⁰ = neutral_momentum_and_dissipation_coefficients(stability_functions)
    κ = von_karman_constant
    return κ * (ℂᴰ⁰ / ℂᵘ⁰^3)^(1/4)
end

#####
##### Mixing length
#####

"""
$(TYPEDEF)

Supertype of the formulations of the primary mixing length ``ℓ`` of [`TKEBasedTurbulenceClosure`](@ref).
All are built from two lengths: the wall length ``ℂˢ z``, ``ℂˢ`` times the height above the surface,
and the buoyancy penetration depth

```math
ℓᵇ = \\frac{\\sqrt{e}}{N},
```

how far an eddy with kinetic energy ``e`` penetrates air of buoyancy frequency ``N`` before its kinetic
energy is spent against buoyancy — infinite where ``N² ≤ 0``. Each formulation carries a wall coefficient
``ℂˢ``; the gradient-limited form also carries an independent interior slope ``ℂⁱ``.
The penetration depth carries no coefficient, except ``ℂˡᵇ`` in the gradient-limited form.
The standalone default ``ℂˢ = 1.316`` is the reciprocal of Deardorff's coefficient ``0.76`` of the stratification length ([Deardorff 1980](@cite Deardorff1980)),
which the equivalent normalization ``ℓ = \\min(z, 0.76 \\sqrt{e} / N)`` carries on ``ℓᵇ`` instead; see
[`absorb_stratification_coefficient`](@ref). In a neutral surface layer every formulation gives
``ℓ = ℂˢ z`` and in uniformly stratified air every formulation gives ``ℓ = ℓᵇ`` (with ``ℂˡᵇ = 1``); they differ in what
else bounds ``ℓ``. The formulations are [`LocalMinimumMixingLength`](@ref),
[`IntegralMixingLength`](@ref) and the default [`GradientLimitedMixingLength`](@ref).
"""
abstract type AbstractMixingLength end

@inline inverse_buoyancy_length(ml, u, N²) = sqrt(max(N², zero(N²))) / (buoyancy_length_coefficient(ml) * u)

"""
$(TYPEDEF)

The mixing length as the smaller of the wall length and the buoyancy penetration depth at the eddy's
own level,

```math
ℓ = \\min(ℂˢ z, \\, ℓᵇ),
```

the form of [Deardorff (1980)](@cite Deardorff1980) and of Nakanishi and Niino's closure without its
turbulent-layer depth scale. It is local: it knows two obstacles, the ground and the stratification
at the level itself. In an elevated layer whose static stability is not positive — a saturated cloud
layer under [`MoistStaticStability`](@ref), a neutral layer — ``ℓᵇ`` is infinite and nothing bounds
``ℓ`` but the distance to the ground, so ``ℓ = ℂˢ z`` reaches kilometers and the diffusivity
``ℂᵘ ℓ \\sqrt{e}`` jumps by orders of magnitude when such a layer forms, mixes it away within a time
step and collapses. [`GradientLimitedMixingLength`](@ref), the default, adds the missing bound.
"""
Base.@kwdef struct LocalMinimumMixingLength{FT} <: AbstractMixingLength
    ℂˢ :: FT = 1.316 # coefficient of the wall length ℓ = ℂˢ z
end

"""
$(TYPEDEF)

The mixing length from the parcel displacements of [Bougeault and Lacarrère (1989)](@cite BougeaultLacarrere1989):
a parcel released at height ``z`` with kinetic energy ``e★`` rises until the buoyancy deficit it
accumulates has consumed that energy, and likewise sinks,

```math
∫_0^{ℓ↑} [b(z) - b(z + s)] \\, ds = e★, \\qquad ∫_0^{ℓ↓} [b(z - s) - b(z)] \\, ds = e★, \\qquad ℓ↓ ≤ z,
```

and the mixing length is ``ℓ = ℂˢ \\min(ℓ↑, ℓ↓)``, the combination of the original paper. The parcel's
energy is ``e★ = e / (2 ℂˢ²)`` so that the formulation coincides with the others in the two limits every
formulation shares: against the ground ``ℓ↓ = z`` and ``ℓ = ℂˢ z``, and in uniform stratification the
deficit is ``N² s² / 2`` and ``ℓ = ℓᵇ = \\sqrt{e} / N``. Unlike [`GradientLimitedMixingLength`](@ref) it
carries the parcel's own energy into the air it penetrates and credits the energy a parcel gains
crossing unstable air, so it penetrates inversions and mixes convective layers more. Its cost is a
walk per face whose length depends on the state — one to three cells in stratified air, the depth of
a mixed layer inside one — so its kernel has data-dependent loop lengths; the top of the domain is
not an obstacle. The buoyancy differences along the path are integrated from the stored ``N²``.
"""
Base.@kwdef struct IntegralMixingLength{FT} <: AbstractMixingLength
    ℂˢ :: FT = 1.316 # coefficient of the wall length ℓ = ℂˢ z
end

"""
$(TYPEDEF)

A gradient-limited mixing length with independent wall coefficient ``ℂˢ``, interior slope ``ℂⁱ`` and
coefficient ``ℂˡᵇ`` of the buoyancy penetration depth:

```math
ℓ(z) = \\min\\left(ℂˢ z, \\min_{z′ > 0} [ℂˡᵇ ℓᵇ(z′) + ℂⁱ |z - z′|]\\right).
```

Two sweeps per column compute the stratification envelope; the surface length bounds the result separately.
The uncapped envelope is retained for cell-center reconstruction, so changing ``ℂⁱ`` does not
change the neutral wall length ``ℂˢ z``. The domain top is not an obstacle.
With equal slopes and ``ℂˡᵇ = 1`` this recovers the original gradient-limited formulation
([Gaspar et al. 1990](@cite Gaspar1990)).

The standalone constructor retains `ℂˢ = 1.316`, `ℂⁱ = ℂˢ` and `ℂˡᵇ = 1` for compatibility:
a single positional coefficient or a lone `ℂˢ` keyword still sets both slopes.
[`TKEBasedTurbulenceClosure`](@ref) supplies the calibrated pair instead.
"""
struct GradientLimitedMixingLength{FT} <: AbstractMixingLength
    ℂˢ :: FT  # wall length coefficient
    ℂⁱ :: FT  # interior envelope slope
    ℂˡᵇ :: FT # coefficient of the buoyancy length ℂˡᵇ √e / N
end

function GradientLimitedMixingLength(; ℂˢ = 1.316, ℂⁱ = ℂˢ, ℂˡᵇ = 1)
    ℂˢ, ℂⁱ, ℂˡᵇ = promote(ℂˢ, ℂⁱ, ℂˡᵇ)
    return GradientLimitedMixingLength(ℂˢ, ℂⁱ, ℂˡᵇ)
end

GradientLimitedMixingLength(ℂˢ::Number) = GradientLimitedMixingLength(ℂˢ, ℂˢ)
GradientLimitedMixingLength(ℂˢ::Number, ℂⁱ::Number) = GradientLimitedMixingLength(promote(ℂˢ, ℂⁱ, one(ℂˢ))...)
GradientLimitedMixingLength{FT}(ℂˢ) where FT = GradientLimitedMixingLength{FT}(ℂˢ, ℂˢ)
GradientLimitedMixingLength{FT}(ℂˢ, ℂⁱ) where FT = GradientLimitedMixingLength(convert(FT, ℂˢ), convert(FT, ℂⁱ), one(FT))

const BuoyancyLengthLimitedMixingLength = Union{LocalMinimumMixingLength, GradientLimitedMixingLength}

Adapt.@adapt_structure LocalMinimumMixingLength

# Coefficients may be traced scalars when a shared closure is differentiated.
Adapt.@adapt_structure GradientLimitedMixingLength

@inline interior_slope(ml::GradientLimitedMixingLength) = ml.ℂⁱ
@inline interior_slope(ml::AbstractMixingLength) = ml.ℂˢ

@inline buoyancy_length_coefficient(ml::GradientLimitedMixingLength) = ml.ℂˡᵇ
@inline buoyancy_length_coefficient(ml::AbstractMixingLength) = 1

Base.summary(ml::LocalMinimumMixingLength{FT}) where FT = "LocalMinimumMixingLength{$FT}"
Base.summary(ml::IntegralMixingLength{FT}) where FT = "IntegralMixingLength{$FT}"
Base.summary(ml::GradientLimitedMixingLength{FT}) where FT = "GradientLimitedMixingLength{$FT}"

Base.show(io::IO, ml::AbstractMixingLength) = print(io, summary(ml), " (ℂˢ = ", prettysummary(ml.ℂˢ), ")")
Base.show(io::IO, ml::GradientLimitedMixingLength) =
    print(io, summary(ml), " (ℂˢ = ", prettysummary(ml.ℂˢ), ", ℂⁱ = ", prettysummary(ml.ℂⁱ), ", ℂˡᵇ = ", prettysummary(ml.ℂˡᵇ), ")")

@inline convert_eltype(::Type{FT}, ml::LocalMinimumMixingLength) where FT = LocalMinimumMixingLength{FT}(convert(FT, ml.ℂˢ))
@inline convert_eltype(::Type{FT}, ml::IntegralMixingLength) where FT = IntegralMixingLength{FT}(convert(FT, ml.ℂˢ))
@inline convert_eltype(::Type{FT}, ml::GradientLimitedMixingLength) where FT =
    GradientLimitedMixingLength(convert(FT, ml.ℂˢ), convert(FT, ml.ℂⁱ), convert(FT, ml.ℂˡᵇ))

#####
##### The closure
#####

"""
$(TYPEDEF)

A vertical eddy-diffusivity closure carrying one prognostic equation for the subgrid turbulent
kinetic energy ``e``, in the spirit of CATKE ([Wagner et al. 2025](@cite Wagner25catke)):

```math
Kᵘ = 𝕊ᵘ ℓ \\sqrt{e}, \\qquad Kᶜ = 𝕊ᶜ ℓ \\sqrt{e}, \\qquad Kᵉ = 𝕊ᵉ ℓ \\sqrt{e}, \\qquad
ε = 𝕊ᴰ e^{3/2} / ℓ,
```

```math
∂_t (ρ e) + ∇ ⋅ (ρ 𝐮 e) = ∂_z (ρ Kᵉ ∂_z e) + ρ (P + B - ε), \\qquad P = Kᵘ S², \\qquad B = -Kᶜ N²,
```

where ``Kᵘ``, ``Kᶜ`` and ``Kᵉ`` are the eddy diffusivities of momentum, scalars and turbulent
kinetic energy, ``S²`` the squared vertical shear, ``N²`` the squared buoyancy frequency, ``ℓ`` the
primary mixing length ([`AbstractMixingLength`](@ref): [`GradientLimitedMixingLength`](@ref) by default,
[`LocalMinimumMixingLength`](@ref) or [`IntegralMixingLength`](@ref)), and ``𝕊ᵘ, 𝕊ᶜ, 𝕊ᵉ, 𝕊ᴰ`` stability functions
([`ConstantStabilityFunctions`](@ref) or
[`RationalStabilityFunction`](@ref)). ``N²`` is
diagnosed once per time-step stage at the cell
interfaces by the `static_stability` component ([`MoistStaticStability`](@ref) by default, or
[`DryStaticStability`](@ref)) and stored with the closure fields. The prognostic TKE density is
the tracer `ρe`, which the
closure adds to the model; it is advected and vertically diffused like every other scalar, and the
closure applies the local production, buoyancy flux and dissipation. With a `subgrid_distribution`
([`DoubleGaussian`](@ref)) the closure also diagnoses the subgrid distribution of the cloud.

The square root of ``e`` is floored at `minimum_tke` wherever it enters a diffusivity or a length
scale, and negative ``e`` — which advection can produce — is damped on
`negative_tke_damping_time_scale` rather than clipped. The Richardson number of
[`RationalStabilityFunction`](@ref) is ``Ri = N² / (S² + S²ᵐⁱⁿ)``, with ``S²ᵐⁱⁿ`` the
`minimum_shear_squared` of the `shear` component ([`GridMeanShear`](@ref)), so that it is finite and
continuous where the shear vanishes.
"""
struct TKEBasedTurbulenceClosure{TD, ML, SF, SS, FT, SH, SD, SI} <: AbstractScalarDiffusivity{TD, VerticalFormulation, 2}
    mixing_length :: ML                   # the primary mixing length ℓ
    stability_functions :: SF             # 𝕊ᵘ, 𝕊ᶜ, 𝕊ᵉ, 𝕊ᴰ
    static_stability :: SS                # how N² is diagnosed
    minimum_tke :: FT                     # floor on e inside √e, m² s⁻²
    shear :: SH                           # the squared shear S² and its floor S²ᵐⁱⁿ in Ri = N² / (S² + S²ᵐⁱⁿ)
    negative_tke_damping_time_scale :: FT # time scale on which negative e is damped, s
    subgrid_distribution :: SD            # `nothing`, or a `DoubleGaussian`
    skip_interior_divergence :: SI        # Val(true) to branch around the interior's zero explicit flux divergences
end

const TKEClosureArray{TD} = AbstractArray{<:TKEBasedTurbulenceClosure{TD}} where TD

function Adapt.adapt_structure(to, closure::TKEBasedTurbulenceClosure{TD}) where TD
    return TKEBasedTurbulenceClosure{TD}(adapt(to, closure.mixing_length),
                                         adapt(to, closure.stability_functions),
                                         adapt(to, closure.static_stability),
                                         adapt(to, closure.minimum_tke),
                                         adapt(to, closure.shear),
                                         adapt(to, closure.negative_tke_damping_time_scale),
                                         adapt(to, closure.subgrid_distribution),
                                         closure.skip_interior_divergence)
end

"""Either a single `TKEBasedTurbulenceClosure` or an ensemble array of them."""
const FlavorOfTKEClosure{TD} = Union{TKEBasedTurbulenceClosure{TD}, TKEClosureArray{TD}} where TD

function TKEBasedTurbulenceClosure{TD}(mixing_length::ML, stability_functions::SF, static_stability::SS,
                                       minimum_tke::FT,
                                       shear::SH,
                                       negative_tke_damping_time_scale::FT,
                                       subgrid_distribution::SD = nothing,
                                       skip_interior_divergence::SI = Val(false)) where {TD, ML, SF, SS, FT, SH, SD, SI}
    return TKEBasedTurbulenceClosure{TD, ML, SF, SS, FT, SH, SD, SI}(mixing_length, stability_functions, static_stability,
                                                                     minimum_tke,
                                                                     shear,
                                                                     negative_tke_damping_time_scale,
                                                                     subgrid_distribution,
                                                                     skip_interior_divergence)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct a [`TKEBasedTurbulenceClosure`](@ref) with the given time discretization (default
`VerticallyImplicitTimeDiscretization()`), float type, mixing length, stability functions, static
stability and numerical parameters. The defaults are calibrated to the Shen et al. (2022) LES library:
rational stability functions, wall coefficient 0.7877315198717979 and interior slope
1.777871783491512. With a `subgrid_distribution` (default `nothing`) the default static stability is the
[`SaturationWeightedStaticStability`](@ref) of its [`CondensateFluxFraction`](@ref) instead of
[`MoistStaticStability`](@ref).

`minimum_shear_squared` (by default that of `shear`, `1e-10` s⁻²) is the floor ``S²ᵐⁱⁿ > 0`` added to the squared
shear in the Richardson number of [`RationalStabilityFunction`](@ref),
``Ri = N² / (S² + S²ᵐⁱⁿ)``. It makes the stability functions continuous where the shear vanishes,
as in uniform or absent wind, where ``N² / S²`` would jump between the stable and unstable limits
with the sign of a rounding-level ``N²``. There the stability functions pass from neutral to their
limits over ``|N²| ∼ Ri^± S²ᵐⁱⁿ``; where ``S² ≫ S²ᵐⁱⁿ`` they are unchanged to relative order
``S²ᵐⁱⁿ / S²``. It does not enter [`ConstantStabilityFunctions`](@ref).

With vertically implicit diffusion the explicit vertical fluxes are zero except through the bottom and top
faces. `skip_interior_divergence = true` skips their divergences in the cells between, which is faster on a
GPU and changes no result. It puts a branch in the tendency kernels, so it is off by default, and a model on
`ReactantState` turns it off.

The other keyword arguments replace coefficients by name, whichever component holds them, as
[`with_parameters`](@ref) does; [`closure_parameters`](@ref) lists them.

```jldoctest
using Breeze

closure = TKEBasedTurbulenceClosure(; ℂᵘ⁰ = 0.2)
closure.stability_functions.ℂᵘ⁰

# output
0.2
```
"""
function TKEBasedTurbulenceClosure(time_discretization::TD = VerticallyImplicitTimeDiscretization(),
                                   FT = Oceananigans.defaults.FloatType;
                                   mixing_length = GradientLimitedMixingLength(ℂˢ = 0.7877315198717979, ℂⁱ = 1.777871783491512),
                                   stability_functions = RationalStabilityFunction(),
                                   subgrid_distribution = nothing,
                                   static_stability = default_static_stability(subgrid_distribution),
                                   minimum_tke = 1e-6,
                                   shear = GridMeanShear(),
                                   minimum_shear_squared = nothing,
                                   # CATKE's value; atmospheric turbulence evolves faster than the
                                   # ocean's, so a shorter time scale may be more appropriate here.
                                   negative_tke_damping_time_scale = 1minute,
                                   skip_interior_divergence = false,
                                   coefficients...) where TD

    shear = with_minimum_shear_squared(shear, minimum_shear_squared)
    validate_shear(shear)

    mixing_length = convert_eltype(FT, mixing_length)
    stability_functions = convert_eltype(FT, stability_functions)
    static_stability = convert_eltype(FT, static_stability)
    subgrid_distribution = convert_eltype(FT, subgrid_distribution)
    validate_subgrid_coupling(static_stability, subgrid_distribution)
    isnothing(subgrid_distribution) ||
        validate_variance_stability_functions(stability_functions, subgrid_distribution.variance_stability_functions)
    isnothing(subgrid_distribution) || validate_moment_time_scale(stability_functions, subgrid_distribution.time_scale)

    closure = TKEBasedTurbulenceClosure{TD}(mixing_length,
                                            stability_functions,
                                            static_stability,
                                            convert(FT, minimum_tke),
                                            convert_eltype(FT, shear),
                                            convert(FT, negative_tke_damping_time_scale),
                                            subgrid_distribution,
                                            Val(skip_interior_divergence))

    return with_coefficients(closure, FT, NamedTuple(coefficients))
end

with_coefficients(closure, FT, ::NamedTuple{()}) = closure

# The coefficients replaced, in the closure's float type (integer counts stay integers)
function with_coefficients(closure, FT, coefficients)
    scalars = closure_scalars(closure)
    converted = map((name, c) -> haskey(scalars, name) && scalars[name] isa Integer ? c : convert(FT, c),
                    keys(coefficients), values(coefficients))
    return with_parameters(closure; NamedTuple{keys(coefficients)}(converted)...)
end

TKEBasedTurbulenceClosure(FT::DataType; kw...) =
    TKEBasedTurbulenceClosure(VerticallyImplicitTimeDiscretization(), FT; kw...)

default_static_stability(::Nothing) = MoistStaticStability()
default_static_stability(subgrid_distribution) = SaturationWeightedStaticStability(CondensateFluxFraction())

@inline convert_eltype(::Type{FT}, sf::ConstantStabilityFunctions) where FT =
    ConstantStabilityFunctions{FT}(convert(FT, sf.ℂᵘ), convert(FT, sf.ℂᶜ), convert(FT, sf.ℂᵉ), convert(FT, sf.ℂᴰ))
@inline convert_eltype(::Type{FT}, ss::DryStaticStability) where FT = ss
@inline convert_eltype(::Type{FT}, ss::MoistStaticStability) where FT = ss
@inline convert_eltype(::Type{FT}, ::Nothing) where FT = nothing
@inline convert_eltype(::Type{FT}, ss::SaturationWeightedStaticStability) where FT = ss

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Convert the parameters of the normalization ``ℓ = \\min(z, Cᴺ \\sqrt{e} / N)`` — a coefficient
``Cᴺ`` on the stratification length and none on the wall distance — to the present
``ℓ = \\min(ℂˢ z, \\sqrt{e} / N)``, returning the equivalent [`LocalMinimumMixingLength`](@ref) and
[`ConstantStabilityFunctions`](@ref). The two lengths differ by the factor ``Cᴺ`` everywhere, so
the diffusivities and the dissipation rate are unchanged when ``ℂˢ = 1 / Cᴺ``, the diffusivity
coefficients are multiplied by ``Cᴺ`` and the dissipation coefficient is divided by it.

```jldoctest
using Breeze
using Breeze.TurbulenceClosures: absorb_stratification_coefficient

mixing_length, stability_functions =
    absorb_stratification_coefficient(0.76, ConstantStabilityFunctions(ℂᵘ=0.196, ℂᶜ=0.265, ℂᵉ=0.392, ℂᴰ=0.295))

mixing_length

# output
LocalMinimumMixingLength{Float64} (ℂˢ = 1.31579)
```
"""
function absorb_stratification_coefficient(Cᴺ, sf::ConstantStabilityFunctions)
    mixing_length = LocalMinimumMixingLength(ℂˢ = 1 / Cᴺ)
    stability_functions = ConstantStabilityFunctions(ℂᵘ = Cᴺ * sf.ℂᵘ, ℂᶜ = Cᴺ * sf.ℂᶜ, ℂᵉ = Cᴺ * sf.ℂᵉ, ℂᴰ = sf.ℂᴰ / Cᴺ)
    return mixing_length, stability_functions
end

#####
##### Tracer wiring
#####
"""The name of the prognostic TKE tracer, which holds the density ``ρ e``."""
const TKE_NAME = :ρe

Oceananigans.TurbulenceClosures.closure_required_tracers(::FlavorOfTKEClosure) = tuple(TKE_NAME)

# Bulk surface fluxes constructed without a gustiness take theirs from the subgrid TKE next to the wall, in the
# floating-point type of the closure's coefficients, which are numbers or `PerColumnCoefficient`s of type `C`
const TKEClosureOf{C} = TKEBasedTurbulenceClosure{<:Any, <:Any, <:Any, <:Any, C} where C

coefficient_float_type(::Type{FT}) where FT <: Number = FT

AtmosphereBoundaryConditions.materialize_gustiness(::DefaultGustiness, ::TKEClosureOf{C}) where C =
    TKEGustiness(coefficient_float_type(C))

AtmosphereBoundaryConditions.materialize_gustiness(::DefaultGustiness, ::AbstractArray{<:TKEClosureOf{C}}) where C =
    TKEGustiness(coefficient_float_type(C))

function Utils.with_tracers(tracer_names, closure::FlavorOfTKEClosure)
    TKE_NAME ∈ tracer_names ||
        throw(ArgumentError("Tracers must contain :$(TKE_NAME) to represent turbulent kinetic " *
                            "energy for `TKEBasedTurbulenceClosure`."))
    return closure
end

#####
##### Closure fields
#####

"""
$(TYPEDEF)

Precomputed fields for [`TKEBasedTurbulenceClosure`](@ref): the three diffusivities, the static
stability ``N²``, the mixing length ``ℓ``, the implicit linear coefficient and, with a subgrid distribution,
its fields. Unlike CATKE's, the mixing length is stored, because its nonlocal formulations are computed column by column rather than
pointwise; `closure_fields.ℓᵐ` is the diagnostic of ``ℓ`` from the model state.
"""
struct TKEClosureFields{K, N, L, KC, LC, SG, CS, C, S, E}
    Kᵘ :: K # eddy diffusivity for momentum, at (Center, Center, Face)
    Kᶜ :: K # eddy diffusivity for scalars, at (Center, Center, Face)
    Kᵉ :: K # eddy diffusivity for turbulent kinetic energy, at (Center, Center, Face)
    N² :: N # static stability, at (Center, Center, Face)
    N²ℓ :: N # static stability that limits the mixing length, at (Center, Center, Face)
    S² :: S # effective squared shear of the stability functions, at (Center, Center, Face), without its floor, or `nothing`
    ℓᵐ :: N # the primary mixing length, at (Center, Center, Face)
    ℓˢ :: E # stratification-only envelope, before capping at the surface length
    ℓˢᶜ :: C # the envelope at the centers, or `nothing`
    # The linear implicit coefficient of the TKE equation, ∂ₜe = Lᵉ e + ⋯, at (Center, Center, Center):
    # the dissipation rate, the negative part of the buoyancy flux and the damping of negative TKE.
    Lᵉ :: L
    tupled_tracer_diffusivities :: KC         # per-tracer diffusivity lookup, by closure-scalar position
    tupled_implicit_linear_coefficients :: LC # `Lᵉ` for the TKE tracer, zero for every other
    subgrid_cloud :: SG # the fields of the subgrid cloud formulation, or `nothing`
    column_stability :: CS
end

Adapt.adapt_structure(to, fields::TKEClosureFields) =
    TKEClosureFields(adapt(to, fields.Kᵘ),
                     adapt(to, fields.Kᶜ),
                     adapt(to, fields.Kᵉ),
                     adapt(to, fields.N²),
                     adapt(to, fields.N²ℓ),
                     adapt(to, fields.S²),
                     adapt(to, fields.ℓᵐ),
                     adapt(to, fields.ℓˢ),
                     adapt(to, fields.ℓˢᶜ),
                     adapt(to, fields.Lᵉ),
                     adapt(to, fields.tupled_tracer_diffusivities),
                     adapt(to, fields.tupled_implicit_linear_coefficients),
                     adapt(to, fields.subgrid_cloud),
                     adapt(to, fields.column_stability))

@regional TKEClosureFields

# The halos of a Yin-Yang panel are interpolated from the other panel with 4 × 4 Lagrange stencils, which
# overshoot: next to a sharp jump in the diffusivity, such as the edge of a turbulent layer, they would produce
# negative diffusivities in the halo. A negative `Kᵘ` beside the panel edge makes the vertical viscosity of the
# edge velocity anti-diffusive and the shear production there negative, which grows a two-grid-point
# oscillation in u and negative TKE until the model blows up. The bounded fill keeps the halos within the
# range of their nonnegative donors.
function BoundaryConditions.fill_halo_regions!(fields::TKEClosureFields, args...; kw...)
    others = filter(K -> K !== fields.Kᶜ, (fields.Kᵘ, fields.Kᵉ))
    diffusivities = (fields.Kᶜ, others...)
    fill_bounded_halo_regions!(diffusivities, args...; kw...)
    return nothing
end

# Oceananigans' `build_closure_fields` passes neither the microphysics nor the time stepper, so the closure stores the
# statistics that any scheme could read, and nothing of the stages
struct UnknownMicrophysics end
AtmosphereModels.has_subgrid_condensation(::UnknownMicrophysics) = true
AtmosphereModels.moisture_prognostic_name(::UnknownMicrophysics) = :ρqᵛ

Oceananigans.TurbulenceClosures.build_closure_fields(grid, clock, tracer_names, bcs, closure::FlavorOfTKEClosure) =
    AtmosphereModels.build_atmosphere_closure_fields(grid, clock, tracer_names, bcs, closure, UnknownMicrophysics(), 0)

function AtmosphereModels.build_atmosphere_closure_fields(grid, clock, tracer_names, bcs, closure::FlavorOfTKEClosure,
                                                          microphysics, stages)
    validate_closure_grid(grid, closure)
    face_bcs = FieldBoundaryConditions(grid, (Center(), Center(), Face()))
    default_bcs = (Kᵘ = face_bcs, Kᶜ = face_bcs, Kᵉ = face_bcs)
    bcs = merge(default_bcs, bcs)

    Kᶜ = ZFaceField(grid, boundary_conditions=bcs.Kᶜ)
    Kᵘ = momentum_diffusivity_field(grid, closure, Kᶜ, bcs)
    Kᵉ = tke_diffusivity_field(grid, closure_stability_functions(closure), Kᶜ, bcs)
    stratification = latent_stratification(closure_static_stability(closure))
    N² = ZFaceField(grid)
    N²ℓ = length_stability_field(grid, closure_mixing_length(closure), stratification, N²)
    S² = shear_squared_field(grid, closure_stability_functions(closure))
    ℓ = ZFaceField(grid)
    ℓˢ, ℓˢᶜ = length_envelope_fields(grid, closure_mixing_length(closure))
    Lᵉ = CenterField(grid)

    diffusivity_field(name) = name === TKE_NAME ? Kᵉ : tracer_diffusivity_field(stratification, closure, name, Kᶜ)
    tracer_diffusivities = NamedTuple(name => diffusivity_field(name) for name in tracer_names)
    implicit_linear_coefficients = NamedTuple(name => name === TKE_NAME ? Lᵉ : ZeroField() for name in tracer_names)
    stored_stages = AtmosphereModels.uses_earlier_stages(closure) ? stages : 0
    subgrid_cloud = build_subgrid_cloud_fields(grid, subgrid_distribution(closure), closure_static_stability(closure),
                                               tracer_names, microphysics, stored_stages)

    column_stability = column_stability_field(grid, closure_stability_functions(closure))

    return TKEClosureFields(Kᵘ, Kᶜ, Kᵉ, N², N²ℓ, S², ℓ, ℓˢ, ℓˢᶜ, Lᵉ, tracer_diffusivities, implicit_linear_coefficients,
                            subgrid_cloud, column_stability)
end

# Every closure stores these, unless a component whose closure does not read one says so with a method: the diffusivity
# of the TKE or of momentum and the stability of the mixing length then share the field that equals them,
# and the others are not stored
momentum_diffusivity_field(grid, closure, Kᶜ, bcs) = ZFaceField(grid, boundary_conditions=bcs.Kᵘ)
tke_diffusivity_field(grid, stability_functions, Kᶜ, bcs) = ZFaceField(grid, boundary_conditions=bcs.Kᵉ)
length_stability_field(grid, mixing_length, stratification, N²) = ZFaceField(grid)
shear_squared_field(grid, stability_functions) = ZFaceField(grid)
length_envelope_fields(grid, mixing_length) = (ZFaceField(grid), CenterField(grid))

subgrid_distribution(closure::TKEBasedTurbulenceClosure) = closure.subgrid_distribution
subgrid_distribution(closure::TKEClosureArray) = first(closure).subgrid_distribution
closure_static_stability(closure::TKEBasedTurbulenceClosure) = closure.static_stability
closure_static_stability(closure::TKEClosureArray) = first(closure).static_stability

# The diffusivity of the solve of the scalar `name`: Kᶜ, unless the stratification of the latent correction transports
# that scalar itself (`transport_distributed_water!`)
tracer_diffusivity_field(stratification, closure, name, Kᶜ) = Kᶜ

closure_stability_functions(closure::TKEBasedTurbulenceClosure) = closure.stability_functions
closure_stability_functions(closure::TKEClosureArray) = first(closure).stability_functions
closure_mixing_length(closure::TKEBasedTurbulenceClosure) = closure.mixing_length
closure_mixing_length(closure::TKEClosureArray) = first(closure).mixing_length
closure_shear(closure::TKEBasedTurbulenceClosure) = closure.shear
closure_shear(closure::TKEClosureArray) = first(closure).shear

# The static stability a mixing length reads. The buoyancy length ℂˡᵇ √e / N of the lengths that have one is that
# of the static stability of the mixing length, N²ℓ; the others read the static stability N² itself.
@inline mixing_length_stratification(::AbstractMixingLength, closure_fields) = closure_fields.N²
@inline mixing_length_stratification(::BuoyancyLengthLimitedMixingLength, closure_fields) = closure_fields.N²ℓ

column_stability_field(grid, stability_functions) = nothing

compute_column_stability!(::Nothing, grid, closure, N², model; parameters=:xyz) = nothing
compute_column_stability!(λ, grid, closure, N², model; parameters=:xyz) =
    compute_column_stability!(closure_stability_functions(closure), λ, grid, closure, N², model; parameters)

function return_to_isotropy_time_scaleᶜᶜᶠ end

# With vertically implicit diffusion the explicit fluxes are zero except those of the scalars and of horizontal
# momentum through the bottom and top faces. The generic divergences evaluate them in every cell to select zero;
# `skip_interior_divergence` branches around them in the cells between.
const InteriorSkippingTKEClosure =
    TKEBasedTurbulenceClosure{<:VerticallyImplicitTimeDiscretization, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, Val{true}}

@inline AtmosphereModels.∇_dot_Jᶜ(i, j, k, grid, ρ, closure::InteriorSkippingTKEClosure, args...) =
    1 < k < grid.Nz ? zero(grid) : scalar_flux_divergence(i, j, k, grid, ρ, closure, args...)

@inline AtmosphereModels.∂ⱼ_𝒯₁ⱼ(i, j, k, grid, ρ, closure::InteriorSkippingTKEClosure, args...) =
    1 < k < grid.Nz ? zero(grid) : x_stress_divergence(i, j, k, grid, ρ, closure, args...)

@inline AtmosphereModels.∂ⱼ_𝒯₂ⱼ(i, j, k, grid, ρ, closure::InteriorSkippingTKEClosure, args...) =
    1 < k < grid.Nz ? zero(grid) : y_stress_divergence(i, j, k, grid, ρ, closure, args...)

# A traced kernel takes no branch
AtmosphereModels.materialize_closure(closure::InteriorSkippingTKEClosure, scalar_names, arch) =
    Utils.with_tracers(scalar_names, child_architecture(arch) isa ReactantState ? without_interior_skip(closure) : closure)

without_interior_skip(closure::TKEBasedTurbulenceClosure{TD}) where TD =
    TKEBasedTurbulenceClosure{TD}(ntuple(n -> getfield(closure, n), fieldcount(typeof(closure)) - 1)..., Val(false))

@inline AtmosphereModels.∂ⱼ_𝒯₃ⱼ(i, j, k, grid, ρ, ::TKEBasedTurbulenceClosure{<:VerticallyImplicitTimeDiscretization}, args...) = zero(grid)

@inline Oceananigans.TurbulenceClosures.viscosity_location(::FlavorOfTKEClosure) = (Center(), Center(), Face())
@inline Oceananigans.TurbulenceClosures.diffusivity_location(::FlavorOfTKEClosure) = (Center(), Center(), Face())

@inline Oceananigans.TurbulenceClosures.viscosity(::FlavorOfTKEClosure, fields) = fields.Kᵘ

@inline Oceananigans.TurbulenceClosures.diffusivity(::FlavorOfTKEClosure, fields, ::Val{id}) where id =
    fields.tupled_tracer_diffusivities[id]

# The vertically implicit tridiagonal solve of the host model carries a linear term, so that
# `(1 - Δt Lᵉ - Δt ∂z Kᵉ ∂z) eⁿ⁺¹ = e⋆` — the sinks of the TKE equation are solved together with
# its vertical diffusion, every stage. Momentum (`id = nothing`) and the other scalars fall back
# to zero.
@inline Oceananigans.TurbulenceClosures.implicit_linear_coefficient(i, j, k, grid,
                                                                    closure::FlavorOfTKEClosure{<:VerticallyImplicitTimeDiscretization},
                                                                    fields, ::Val{id}, args...) where id =
    @inbounds fields.tupled_implicit_linear_coefficients[id][i, j, k]

#####
##### Stability functions: dispatch on the stability-function type. The arguments beyond the
##### closure — the velocities and the stored N² — are what a Richardson-number-dependent variant
##### needs.
#####

const ConstantStabilityClosure = TKEBasedTurbulenceClosure{<:Any, <:Any, <:ConstantStabilityFunctions}

@inline shear_production_fraction(stability_functions) = 1

@inline diffusivity_stability_functionsᶜᶜᶠ(i, j, k, grid, closure, velocities, e, closure_fields) =
    (momentum_stability_functionᶜᶜᶠ(i, j, k, grid, closure, velocities, closure_fields.N², e, closure_fields.ℓᵐ),
     tracer_stability_functionᶜᶜᶠ(i, j, k, grid, closure, velocities, closure_fields.N², e, closure_fields.ℓᵐ),
     tke_stability_functionᶜᶜᶠ(i, j, k, grid, closure, velocities, closure_fields.N², e, closure_fields.ℓᵐ))

@inline momentum_stability_functionᶜᶜᶠ(i, j, k, grid, closure::ConstantStabilityClosure, args...) = closure.stability_functions.ℂᵘ
@inline tracer_stability_functionᶜᶜᶠ(i, j, k, grid, closure::ConstantStabilityClosure, args...) = closure.stability_functions.ℂᶜ
@inline tke_stability_functionᶜᶜᶠ(i, j, k, grid, closure::ConstantStabilityClosure, args...) = closure.stability_functions.ℂᵉ
@inline dissipation_stability_functionᶜᶜᶜ(i, j, k, grid, closure::ConstantStabilityClosure, args...) = closure.stability_functions.ℂᴰ
@inline dissipation_stability_functionᶜᶜᶠ(i, j, k, grid, closure::ConstantStabilityClosure, args...) =
    closure.stability_functions.ℂᴰ

#####
##### Computing the mixing length, column by column, into `closure_fields.ℓᵐ`
#####

# The stored face field as a kernel function, for the boundary-aware reconstruction `ℑbzᵃᵃᶜ`
@inline face_valueᶜᶜᶠ(i, j, k, grid, field) = @inbounds field[i, j, k]

@inline inverse_buoyancy_lengthᶜᶜᶠ(i, j, k, grid, closure, e, N²) =
    inverse_buoyancy_length(closure.mixing_length, ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure, e),
                            @inbounds(N²[i, j, k]))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The buoyancy penetration depth ``ℓᵇ = \\sqrt{e} / N`` at (Center, Center, Face), times the coefficient ``ℂˡᵇ`` of a
[`GradientLimitedMixingLength`](@ref): how far an eddy
with kinetic energy ``e`` — floored at `minimum_tke` and reconstructed at the face from the cell
centers — penetrates air of static stability ``N²`` before its kinetic energy is spent against
buoyancy. Infinite where ``N² ≤ 0``, so that neutral and unstable air is no obstacle.
"""
@inline buoyancy_lengthᶜᶜᶠ(i, j, k, grid, closure, e, N²) = inv(inverse_buoyancy_lengthᶜᶜᶠ(i, j, k, grid, closure, e, N²))

# The local minimum at a face: the ground — or an immersed bottom — through the wall length, and
# the stratification there through the penetration depth
@inline function local_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure, e, N²)
    d = closure.mixing_length.ℂˢ * height_above_bottomᶜᶜᶠ(i, j, k, grid)
    λᵇ = inverse_buoyancy_lengthᶜᶜᶠ(i, j, k, grid, closure, e, N²)
    ℓ = inv(max(inv(d), λᵇ))
    return ifelse(isnan(ℓ), d, ℓ)
end

# The local minimum at a cell center, with N² reconstructed from the two adjacent faces
@inline function local_mixing_lengthᶜᶜᶜ(i, j, k, grid, closure, e, N²)
    d = closure.mixing_length.ℂˢ * height_above_bottomᶜᶜᶜ(i, j, k, grid)
    N²ᶜ = ℑbzᵃᵃᶜ(i, j, k, grid, face_valueᶜᶜᶠ, N²)
    λᵇ = inverse_buoyancy_length(closure.mixing_length, turbulent_velocityᶜᶜᶜ(i, j, k, grid, closure, e), N²ᶜ)
    ℓ = inv(max(inv(d), λᵇ))
    return ifelse(isnan(ℓ), d, ℓ)
end

@inline function fill_face_mixing_length!(ℓ, ℓˢ, i, j, k, grid, ::LocalMinimumMixingLength, closure, e, N²)
    @inbounds ℓ[i, j, k] = local_mixing_lengthᶜᶜᶠ(i, j, k, grid, closure, e, N²)
    @inbounds ℓˢ[i, j, k] = ℓ[i, j, k]
    return nothing
end

@inline fill_mixing_length!(ℓ, ℓˢ, ℓˢᶜ, i, j, grid, ml, closure, e, N²) =
    fill_mixing_length!(ℓ, ℓˢ, i, j, grid, ml, closure, e, N²)

# Sweep the stratification envelope at ℂⁱ, then apply the wall bound ℂˢ z separately.
# Neither the ground nor the domain top seeds the stratification envelope.
@inline function fill_mixing_length!(ℓ, ℓˢ, ℓˢᶜ, i, j, grid, ml::GradientLimitedMixingLength, closure, e, N²)
    FT = grid_float_type(grid)
    Nz = grid.Nz
    @inbounds begin
        ℓˢ[i, j, 1] = FT(Inf)
        for k in 2:Nz+1
            ℓᵇ = buoyancy_lengthᶜᶜᶠ(i, j, k, grid, closure, e, N²)
            ℓˢ[i, j, k] = ifelse(isnan(ℓᵇ), FT(Inf), ℓᵇ)
        end
        ℓᵈᵒʷⁿ = ℓˢ[i, j, Nz+1]
        for k in Nz:-1:1
            ℓˢᶜ[i, j, k] = ℓᵈᵒʷⁿ
            ℓᵈᵒʷⁿ = min(ℓˢ[i, j, k], ℓᵈᵒʷⁿ + ml.ℂⁱ * Δzᶜᶜᶜ(i, j, k, grid))
        end
        for k in 2:Nz+1
            ℓˢ[i, j, k] = min(ℓˢ[i, j, k], ℓˢ[i, j, k-1] + ml.ℂⁱ * Δzᶜᶜᶜ(i, j, k-1, grid))
        end
        for k in 1:Nz
            Δℓ = ml.ℂⁱ * Δzᶜᶜᶜ(i, j, k, grid) / 2
            ℓˢᶜ[i, j, k] = min(ℓˢ[i, j, k] + Δℓ, ℓˢᶜ[i, j, k] + Δℓ)
        end
        for k in Nz:-1:1
            ℓˢ[i, j, k] = min(ℓˢ[i, j, k], ℓˢ[i, j, k+1] + ml.ℂⁱ * Δzᶜᶜᶜ(i, j, k, grid))
        end
        ℓ[i, j, 1] = 0
        for k in 2:Nz+1
            ℓ[i, j, k] = min(ℓˢ[i, j, k], ml.ℂˢ * height_above_bottomᶜᶜᶠ(i, j, k, grid))
        end
    end
    return nothing
end

# `IntegralMixingLength`: Bougeault & Lacarrère's parcel walks from every face. The environment's
# buoyancy relative to the parcel, Δb, grows by N² Δz across each cell — N² at the cell from the two
# faces — and crossing a cell costs the energy Δb Δz + N² Δz² / 2. The parcel stops inside the cell
# where the accumulated cost reaches its energy e★, at the distance that solves the quadratic.
@inline function crossing_distance(Δb, N², Δz, r)
    # Δb s + N² s² / 2 = r, in the form that is stable as N² → 0 and valid for either sign of N²
    s = 2r / (Δb + sqrt(max(Δb^2 + 2 * N² * r, 0)))
    return clamp(s, 0, Δz)
end

@inline function parcel_ascent(i, j, k, grid, N², e★)
    FT = grid_float_type(grid)
    Nz = grid.Nz
    s = zero(FT); D = zero(FT); Δb = zero(FT)
    m = k
    @inbounds while m ≤ Nz && D < e★
        Δz = Δzᶜᶜᶜ(i, j, m, grid)
        N²ₘ = (N²[i, j, m] + N²[i, j, m+1]) / 2
        cost = Δb * Δz + N²ₘ * Δz^2 / 2
        stops = D + cost ≥ e★
        s += ifelse(stops, crossing_distance(Δb, N²ₘ, Δz, e★ - D), Δz)
        D = ifelse(stops, e★, D + cost)
        Δb += N²ₘ * Δz
        m += 1
    end
    return ifelse(D < e★, FT(Inf), s) # out the top with energy to spare: no obstacle above
end

@inline function parcel_descent(i, j, k, grid, N², e★)
    FT = grid_float_type(grid)
    s = zero(FT); D = zero(FT); Δb = zero(FT)
    m = k - 1
    @inbounds while m ≥ 1 && D < e★
        Δz = Δzᶜᶜᶜ(i, j, m, grid)
        N²ₘ = (N²[i, j, m] + N²[i, j, m+1]) / 2
        cost = Δb * Δz + N²ₘ * Δz^2 / 2
        stops = D + cost ≥ e★
        s += ifelse(stops, crossing_distance(Δb, N²ₘ, Δz, e★ - D), Δz)
        D = ifelse(stops, e★, D + cost)
        Δb += N²ₘ * Δz
        m -= 1
    end
    return s # the ground stops what the stratification does not
end

@inline function fill_face_mixing_length!(ℓ, ℓˢ, i, j, k, grid, ml::IntegralMixingLength, closure, e, N²)
    ℂˢ = ml.ℂˢ
    w★ = ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure, e)
    e★ = w★^2 / (2 * ℂˢ^2)
    ascent = parcel_ascent(i, j, k, grid, N², e★)
    descent = parcel_descent(i, j, k, grid, N², e★)
    @inbounds ℓ[i, j, k] = ℂˢ * min(ascent, descent)
    @inbounds ℓˢ[i, j, k] = ℓ[i, j, k]
    return nothing
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute the primary mixing length at every face of every column, by the formulation of
`closure.mixing_length` (such as [`GradientLimitedMixingLength`](@ref)), from the specific turbulent kinetic energy `e` at the cell
centers and the stored static stability `N²` at the faces. One thread per column. The formulations whose
faces are independent are computed by `_compute_face_mixing_length!`.
"""
@kernel function _compute_mixing_length!(ℓ, ℓˢ, ℓˢᶜ, grid, closure, e, N²)
    i, j = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    fill_mixing_length!(ℓ, ℓˢ, ℓˢᶜ, i, j, grid, closure_ij.mixing_length, closure_ij, e, N²)
end

@kernel function _compute_face_mixing_length!(ℓ, ℓˢ, grid, closure, e, N²)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    fill_face_mixing_length!(ℓ, ℓˢ, i, j, k, grid, closure_ij.mixing_length, closure_ij, e, N²)
end

# Whether the length of a face depends on that of no other (`fill_face_mixing_length!`), so that the faces of a column spread
# over threads. Any other mixing length sweeps the column (`fill_mixing_length!`)
independent_faces(mixing_length) = false
independent_faces(::Union{LocalMinimumMixingLength, IntegralMixingLength}) = true

compute_mixing_length!(ℓ, ℓˢ, ℓˢᶜ, grid, closure, e, N²; parameters=:xyz) =
    independent_faces(closure_mixing_length(closure)) ?
        launch!(grid.architecture, grid, face_kernel_parameters(grid, parameters),
                _compute_face_mixing_length!, ℓ, ℓˢ, grid, closure, e, N²) :
        launch!(grid.architecture, grid, column_kernel_parameters(parameters),
                _compute_mixing_length!, ℓ, ℓˢ, ℓˢᶜ, grid, closure, e, N²)

# The horizontal part of the volume kernel parameters, for kernels that run one thread per column.
column_kernel_parameters(::Symbol) = :xy
column_kernel_parameters(::KernelParameters{S, O}) where {S, O} = KernelParameters(S[1:2], O[1:2])

# The columns of `parameters` and all their Nz + 1 faces
face_kernel_parameters(grid, ::Symbol) = KernelParameters((size(grid, 1), size(grid, 2), size(grid, 3) + 1), (0, 0, 0))
face_kernel_parameters(grid, ::KernelParameters{S, O}) where {S, O} =
    KernelParameters((S[1], S[2], size(grid, 3) + 1), (O[1], O[2], 0))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The mixing length at cell center `(i, j, k)`, where the dissipation lives with ``e``. For the local
minimum it is the local minimum at the center, with ``N²`` reconstructed from the two adjacent faces.
For the gradient-limited formulation, the uncapped stratification envelope is carried half a cell
at slope ``ℂⁱ``, then bounded by the center's local penetration depth and wall length ``ℂˢ z``.
The integral formulation carries its stored face length at slope ``ℂˢ``.
"""
@inline mixing_lengthᶜᶜᶜ(i, j, k, grid, closure, e, closure_fields) =
    mixing_lengthᶜᶜᶜ(i, j, k, grid, closure.mixing_length, closure, e, closure_fields)

@inline mixing_lengthᶜᶜᶜ(i, j, k, grid, ::LocalMinimumMixingLength, closure, e, closure_fields) =
    local_mixing_lengthᶜᶜᶜ(i, j, k, grid, closure, e, closure_fields.N²ℓ)

@inline function mixing_lengthᶜᶜᶜ(i, j, k, grid, ml::GradientLimitedMixingLength, closure, e, closure_fields)
    ℓᶠ = @inbounds closure_fields.ℓˢᶜ[i, j, k]
    return min(ℓᶠ, local_mixing_lengthᶜᶜᶜ(i, j, k, grid, closure, e, closure_fields.N²ℓ))
end

@inline function mixing_lengthᶜᶜᶜ(i, j, k, grid, ml::AbstractMixingLength, closure, e, closure_fields)
    # Carry the uncapped stratification envelope at the interior slope. Carrying the wall-capped
    # face value would incorrectly impose ℂⁱ on the surface layer when ℂⁱ < ℂˢ.
    ℓˢ = closure_fields.ℓˢ
    ℓᶠ = @inbounds min(ℓˢ[i, j, k], ℓˢ[i, j, k+1]) + interior_slope(ml) * Δzᶜᶜᶜ(i, j, k, grid) / 2
    return min(ℓᶠ, local_mixing_lengthᶜᶜᶜ(i, j, k, grid, closure, e, closure_fields.N²ℓ))
end

#####
##### The closure with the microphysics of a model
#####

#####
##### Diffusivities
#####

# The effective squared shear at the faces, once per evaluation: the stability functions at the centers average it
@kernel function _compute_tke_shear_squared!(S², grid, closure, velocities, e, closure_fields)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    @inbounds S²[i, j, k] = effective_shear_squaredᶜᶜᶠ(i, j, k, grid, closure_ij, velocities, e, closure_fields.ℓᵐ)
end

compute_shear_squared!(::Nothing, args...) = nothing
compute_shear_squared!(S², grid, closure, velocities, e, closure_fields, parameters) =
    launch!(grid.architecture, grid, parameters, _compute_tke_shear_squared!, S², grid, closure, velocities, e,
            closure_fields)

# The static stability at the faces, diagnosed once per stage and read by everything downstream, and that of the mixing
# length, which is the same until a subgrid distribution gives its own
@kernel function _compute_tke_static_stability!(N², N²ℓ, grid, closure, tracers, buoyancy, closure_fields)
    i, j, k = @index(Global, NTuple)
    closure_ij = getclosure(i, j, closure)
    N²ᵢ = static_stabilityᶜᶜᶠ(i, j, k, grid, closure_ij.static_stability, buoyancy, tracers, closure_fields)
    @inbounds N²[i, j, k] = N²ᵢ
    @inbounds N²ℓ[i, j, k] = N²ᵢ
end

@kernel function _compute_tke_closure_fields!(closure_fields, grid, closure, velocities, tracers)
    i, j, k = @index(Global, NTuple)

    closure_ij = getclosure(i, j, closure)
    e = tracers[TKE_NAME]

    # The one diffusivity the closure forms, ℓ √e — with the stored mixing length and √e floored
    # at the minimum TKE and reconstructed from the centers to the face — which the stability
    # functions scale into Kᵘ, Kᶜ and Kᵉ.
    ℓᵐ = closure_fields.ℓᵐ
    ℓ = @inbounds ℓᵐ[i, j, k]
    K = ℓ * ℑzᵃᵃᶠ(i, j, k, grid, turbulent_velocityᶜᶜᶜ, closure_ij, e)

    𝕊ᵘ, 𝕊ᶜ, 𝕊ᵉ = diffusivity_stability_functionsᶜᶜᶠ(i, j, k, grid, closure_ij, velocities, e, closure_fields)

    Kᵘ = 𝕊ᵘ * K
    Kᶜ = 𝕊ᶜ * K
    Kᵉ = 𝕊ᵉ * K

    FT = grid_float_type(grid)
    @inbounds begin
        closure_fields.Kᵘ[i, j, k] = mask_diffusivity(i, j, k, grid, FT(Kᵘ))
        closure_fields.Kᶜ[i, j, k] = mask_diffusivity(i, j, k, grid, FT(Kᶜ))
        closure_fields.Kᵉ[i, j, k] = mask_diffusivity(i, j, k, grid, FT(Kᵉ))
    end
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Shear production ``Kᵘ S²`` at (Center, Center, Face).
"""
@inline shear_productionᶜᶜᶠ(i, j, k, grid, Kᵘ, u, v) = @inbounds Kᵘ[i, j, k] * shearᶜᶜᶠ(i, j, k, grid, u, v)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Buoyancy production ``-Kᶜ N²`` at (Center, Center, Face) from the stored diffusivity and static
stability; negative in stable stratification.
"""
@inline buoyancy_productionᶜᶜᶠ(i, j, k, grid, Kᶜ, N²) = @inbounds -Kᶜ[i, j, k] * N²[i, j, k]

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The dissipation rate ``ε = 𝕊ᴰ e^{3/2} / ℓ`` at cell centers, from the specific turbulent kinetic
energy field `e`, the velocities and the closure fields, whose stored ``ℓ`` and ``N²`` it reads;
a diagnostic, evaluated in a `KernelFunctionOperation` at (Center, Center, Center) to compare the
closure's TKE budget with a large-eddy simulation's. Negative ``e`` dissipates nothing.
"""
@inline function dissipationᶜᶜᶜ(i, j, k, grid, closure, e, velocities, closure_fields)
    eᵢ = @inbounds e[i, j, k]
    ℓ = mixing_lengthᶜᶜᶜ(i, j, k, grid, closure, e, closure_fields)
    𝕊ᴰ = dissipation_stability_functionᶜᶜᶜ(i, j, k, grid, closure, closure_fields.S², closure_fields.N², e, closure_fields.ℓᵐ,
                                           closure_fields.N²ℓ)
    turbulent = eᵢ > 0
    e₊ = ifelse(turbulent, eᵢ, one(eᵢ))
    return ifelse(turbulent, 𝕊ᴰ * e₊ * sqrt(e₊) / ℓ, zero(eᵢ))
end

@inline function tke_dissipation_rate(i, j, k, grid, closure, e, closure_fields)
    eᵢ = @inbounds e[i, j, k]
    ℓ = mixing_lengthᶜᶜᶜ(i, j, k, grid, closure, e, closure_fields)
    𝕊ᴰ = dissipation_stability_functionᶜᶜᶜ(i, j, k, grid, closure, closure_fields.S², closure_fields.N², e, closure_fields.ℓᵐ,
                                           closure_fields.N²ℓ)
    τ = closure.negative_tke_damping_time_scale
    # `minimum_tke` floors only the turbulent velocity of the mixing length above; the dissipation
    # rate follows √e all the way down, so that ε ∝ e^{3/2} below the floor too (as in CATKE).
    # The `abs` keeps the unselected branch of the `ifelse` from taking √ of a negative number.
    return ifelse(eᵢ < 0, 1 / τ, 𝕊ᴰ * sqrt(abs(eᵢ)) / ℓ)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The rate at which the sinks of the TKE equation remove turbulent kinetic energy, ``-Lᵉ ≥ 0``:
the dissipation rate ``ω = 𝕊ᴰ \\sqrt{e} / ℓ`` — or, where ``e`` is negative, the damping rate
``1/τ`` — plus the buoyancy sink rate ``ωᴮ = -B⁻ / \\max(e, eᵐⁱⁿ)``, the negative part of the
buoyancy flux divided by ``e`` floored at `minimum_tke` ``eᵐⁱⁿ``. Above the floor the buoyancy
sink ``ωᴮ e`` is ``-B⁻``; below it the sink falls linearly with ``e``, continuously at
``e = eᵐⁱⁿ``. Following CATKE, these are the terms treated implicitly in ``e``, so that ``e``
stays positive for any time step.
"""
@inline function tke_sink_rate(i, j, k, grid, closure, e, B, velocities, closure_fields)
    ω = tke_dissipation_rate(i, j, k, grid, closure, e, closure_fields)

    # The buoyancy sink rate: -B⁻ / e above the floor and -B⁻ / eᵐⁱⁿ below it, so that the
    # implicit sink ωᴮ e is continuous at e = eᵐⁱⁿ and vanishes linearly with e
    B⁻ = min(0, B)
    ωᴮ = -B⁻ / buoyancy_sink_tke(i, j, k, grid, closure_fields.subgrid_cloud, closure, e)
    return ω + ωᴮ
end

@inline tke_buoyancy_productionᶜᶜᶜ(i, j, k, grid, closure_fields) =
    tke_buoyancy_productionᶜᶜᶜ(i, j, k, grid, closure_fields.subgrid_cloud, closure_fields)
@inline tke_buoyancy_productionᶜᶜᶜ(i, j, k, grid, ::Nothing, closure_fields) =
    ℑbzᵃᵃᶜ(i, j, k, grid, buoyancy_productionᶜᶜᶠ, closure_fields.Kᶜ, closure_fields.N²)

# The linear implicit coefficient Lᵉ of `∂t e = Lᵉ e + ⋯`, at cell centers, from the stored `Kᶜ`,
# `N²` and the raw specific TKE. Launched after the diffusivity kernel, since it reads `Kᶜ` at the
# faces above and below the cell.
@kernel function _compute_tke_implicit_linear_coefficient!(Lᵉ, grid, closure, closure_fields, velocities, tracers)
    i, j, k = @index(Global, NTuple)

    closure_ij = getclosure(i, j, closure)
    e = tracers[TKE_NAME]

    B = tke_buoyancy_productionᶜᶜᶜ(i, j, k, grid, closure_fields)
    ω = tke_sink_rate(i, j, k, grid, closure_ij, e, B, velocities, closure_fields)
    active = !inactive_cell(i, j, k, grid)

    @inbounds Lᵉ[i, j, k] = - ω * active
end

# Called from `update_state!`, where every tracer — `ρe` included — momentarily holds its specific
# value, so the kernels read `e` directly from the tracer. The static stability is diagnosed
# first, then the mixing length column by column from it; the diffusivities and the implicit
# coefficient then read both stored fields.
function Oceananigans.TurbulenceClosures.compute_closure_fields!(closure_fields,
                                                         closure::FlavorOfTKEClosure,
                                                         model; parameters=:xyz)
    @apply_regionally launch_compute_tke_closure_fields!(closure_fields, closure, model, parameters)
    return nothing
end

function launch_compute_tke_closure_fields!(closure_fields, closure, model, parameters)
    grid = model.grid
    arch = grid.architecture
    tracers = Oceananigans.TurbulenceClosures.buoyancy_tracers(model)

    store_cell_saturation_thermodynamics!(closure_fields.subgrid_cloud, model, parameters)
    compute_stability_and_diffusivities!(closure_fields, closure, model, tracers, parameters)

    diagnose_third_moment!(closure_fields.subgrid_cloud, subgrid_distribution(closure), closure_fields, closure, model,
                           tracers, parameters)

    compute_subgrid_cloud!(closure_fields.subgrid_cloud, closure_fields, closure, model, tracers, parameters)
    compute_tke_transport_velocity!(closure_fields.subgrid_cloud, tke_transport(subgrid_distribution(closure)), closure, model)
    compute_applied_flux_conversions!(closure_fields.subgrid_cloud, closure_fields, closure, model, tracers, :xyz)
    compute_tke_budget!(closure_fields.subgrid_cloud, subgrid_distribution(closure), closure_fields, closure, model, tracers)

    launch!(arch, grid, parameters, _compute_tke_implicit_linear_coefficient!,
            closure_fields.Lᵉ, grid, closure, closure_fields, model.velocities, tracers)

    return nothing
end

function compute_stability_and_diffusivities!(closure_fields, closure, model, tracers, parameters)
    grid = model.grid
    arch = grid.architecture
    buoyancy = Oceananigans.TurbulenceClosures.buoyancy_force(model)

    compute_shear_squared!(closure_fields.S², grid, closure, model.velocities, tracers[TKE_NAME], closure_fields, parameters)
    launch!(arch, grid, parameters, _compute_tke_static_stability!,
            closure_fields.N², closure_fields.N²ℓ, grid, closure, tracers, buoyancy, closure_fields)

    compute_mixing_length_and_diffusivities!(closure_fields, closure, model, tracers, parameters)

    return nothing
end

function compute_mixing_length_and_diffusivities!(closure_fields, closure, model, tracers, parameters)
    grid = model.grid
    compute_mixing_length!(closure_fields.ℓᵐ, closure_fields.ℓˢ, closure_fields.ℓˢᶜ, grid, closure, tracers[TKE_NAME],
                           mixing_length_stratification(closure_mixing_length(closure), closure_fields); parameters)
    compute_column_stability!(closure_fields.column_stability, grid, closure, closure_fields.N², model; parameters)
    launch!(grid.architecture, grid, parameters, _compute_tke_closure_fields!, closure_fields, grid, closure,
            model.velocities, tracers)
    return nothing
end

compute_subgrid_cloud!(::Nothing, closure_fields, closure, model, tracers, parameters) = nothing

#####
##### The TKE equation: sources in the stage tendency
#####

# Under a vertically implicit time discretization the sinks live in the tridiagonal solve; under
# an explicit one they are added to the tendency here as `Lᵉ e`, from the stored rate `Lᵉ` that the
# last `update_state!` computed from the same stage state as `Kᵘ` and `Kᶜ`.
@inline explicit_tke_sinks(i, j, k, grid, ::TKEBasedTurbulenceClosure{<:VerticallyImplicitTimeDiscretization},
                           closure_fields, e) = zero(grid)

@inline explicit_tke_sinks(i, j, k, grid, ::TKEBasedTurbulenceClosure{<:ExplicitTimeDiscretization},
                           closure_fields, e) = @inbounds closure_fields.Lᵉ[i, j, k] * e

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Add the local sources of the TKE equation, ``ρ (P + B⁺)`` — shear production, formed from ``Kᵘ``
and the velocities at the current Runge–Kutta stage, and the positive
part of the buoyancy flux, formed at faces where ``Kᶜ`` and ``N²`` live and reconstructed to
centers — to the tendency of the `ρe` tracer. Under an explicit time discretization the sinks
``ρ Lᵉ e`` are added too.
"""
@kernel function _add_tke_tendencies!(Gρe, grid, closure, closure_fields, velocities, ρe, ρ)
    i, j, k = @index(Global, NTuple)

    closure_ij = getclosure(i, j, closure)

    # Retain CATKE's metric-weighted spatial reconstruction, but use the current stage's
    # shear in both slots: averaging with the start of the full step changes the RHS
    # integrated by Runge–Kutta and can make production negative when the shear reverses.
    u, v = velocities.u, velocities.v
    P = shear_production_fraction(closure_ij.stability_functions) *
        tke_shear_productionᶜᶜᶜ(i, j, k, grid, closure_fields.subgrid_cloud, closure_fields, u, v)
    B = tke_buoyancy_productionᶜᶜᶜ(i, j, k, grid, closure_fields)
    B⁺ = max(B, zero(B))

    ρᵢ = @inbounds ρ[i, j, k]
    e = @inbounds ρe[i, j, k] / ρᵢ
    sinks = explicit_tke_sinks(i, j, k, grid, closure_ij, closure_fields, e)

    T = tke_budget_transportᶜᶜᶜ(i, j, k, grid, closure_ij.subgrid_distribution, closure_fields.subgrid_cloud)
    Tʷ = explicit_tke_transport(i, j, k, grid, closure_ij, closure_fields.subgrid_cloud, ρe, ρ)

    @inbounds Gρe[i, j, k] += ρᵢ * (P + B⁺ + T + sinks) + Tʷ
end

# Called by the time steppers at the start of every stage, after the flux boundary conditions have
# been added to the tendencies; the tracers hold their density-weighted values here.
function AtmosphereModels.compute_closure_tendencies!(Gⁿ, closure_fields, closure::FlavorOfTKEClosure, model)
    @apply_regionally launch_add_tke_tendencies!(Gⁿ, closure_fields, closure, model)
    return nothing
end

function launch_add_tke_tendencies!(Gⁿ, closure_fields, closure, model)
    grid = model.grid
    arch = grid.architecture
    ρ = AtmosphereModels.total_density(model.dynamics)

    launch!(arch, grid, :xyz, _add_tke_tendencies!,
            Gⁿ[TKE_NAME], grid, closure, closure_fields,
            model.velocities, model.tracers[TKE_NAME], ρ)

    add_dissipative_heating!(Gⁿ, closure_fields.subgrid_cloud, closure_fields, closure, model)
    add_shear_production_heating!(Gⁿ, closure_stability_functions(closure), closure_fields.subgrid_cloud, closure_fields,
                                  closure, model)
    draw_latent_conversion!(Gⁿ, closure_fields.subgrid_cloud, closure, model)

    return nothing
end

#####
##### Show
#####

function Base.summary(closure::TKEBasedTurbulenceClosure)
    TD = nameof(typeof(time_discretization(closure)))
    return string("TKEBasedTurbulenceClosure{$TD}")
end

function Base.show(io::IO, closure::TKEBasedTurbulenceClosure)
    print(io, summary(closure), '\n', "├── mixing_length: ")
    show(io, closure.mixing_length)
    print(io, '\n', "├── stability_functions: ", summary(closure.stability_functions), '\n')
    show_stability_function_lines(io, closure.stability_functions, "│   ")
    print(io, '\n',
              "├── static_stability: ", summary(closure.static_stability), '\n',
              "├── minimum_tke: ", prettysummary(closure.minimum_tke), '\n',
              "├── shear: ")
    show(io, closure.shear)
    print(io, '\n',
              "├── negative_tke_damping_time_scale: ", prettysummary(closure.negative_tke_damping_time_scale), '\n',
              "├── subgrid_distribution: ", summary(closure.subgrid_distribution), '\n',
              "└── skip_interior_divergence: ", closure isa InteriorSkippingTKEClosure)
end

# All closure fields are recomputed by update_state! from the prognostic state alone.
Oceananigans.prognostic_state(::TKEClosureFields) = nothing
Oceananigans.restore_prognostic_state!(closure_fields::TKEClosureFields, ::Nothing) = closure_fields
