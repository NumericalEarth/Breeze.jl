#####
##### Subgrid clouds for radiation: cloud fraction sources and a McICA subcolumn generator
#####
##### The Monte Carlo Independent Column Approximation (McICA; Pincus et al. 2003) gives every
##### spectral g point of a radiation solve its own random subcolumn of the grid column: each layer
##### of the subcolumn is either clear or cloudy, with the cloudy layers carrying the in-cloud
##### condensate. Averaged over the g points, the fluxes are unbiased estimates of the fluxes of the
##### partly cloudy column at the cost of one homogeneous solve per g point.
#####
##### What is here is independent of the radiation backend: the cloud fraction sources, which give
##### the cloud fraction and the condensate a cell presents to radiation, and the generator, which
##### draws the subcolumns from counter-based random numbers (Philox4x32-7, keyed by a seed and the
##### model iteration, with the column, layer and g point as the counter). There is no random
##### number state, so the subcolumns are bitwise reproducible across runs, architectures, thread
##### schedules and batchings of the columns, and restart reproducibly from a checkpoint.
#####

using Breeze.Thermodynamics: saturation_specific_humidity, equilibrated_surface,
                             PlanarLiquidSurface, PlanarIceSurface, PlanarMixedPhaseSurface
using .Diagnostics: microphysics_phase_equilibrium
using Oceananigans.Architectures: AbstractArchitecture, architecture
using Oceananigans.DistributedComputations: Distributed
using Oceananigans.Grids: AbstractGrid
using Random123: philox
using SpecialFunctions: erf

#####
##### Vertical overlap of the cloudy layers
#####

"""
$(TYPEDEF)

Maximum-random cloud overlap (Geleyn & Hollingsworth 1979): clouds in adjacent cloudy layers
overlap maximally, and clouds separated by a clear layer overlap randomly. The subcolumns are
drawn with the rank chain of Räisänen et al. (2004), as in RRTMG and ECHAM: from the top down, a
layer keeps the rank of the layer above where the subcolumn is cloudy there, and otherwise draws a
new rank in the clear part of the layer above.

```jldoctest
julia> using Breeze

julia> MaximumRandomOverlap()
MaximumRandomOverlap()
```
"""
struct MaximumRandomOverlap end

"""
$(TYPEDEF)

Exponential cloud overlap (Hogan & Illingworth 2000): the rank of a layer equals the rank of the
layer above with probability ``α = \\exp(-Δz / L)``, with ``Δz`` the distance between the layers'
centers and ``L`` the `decorrelation_length` (m), and is drawn anew otherwise
(Räisänen et al. 2004). An infinite decorrelation length is maximum overlap, a zero one is random
overlap.

Fields:
- `decorrelation_length`: Overlap decorrelation length ``L`` [m]

```jldoctest
julia> using Breeze

julia> ExponentialOverlap()
ExponentialOverlap(decorrelation_length=2000.0)
```
"""
struct ExponentialOverlap{FT}
    decorrelation_length :: FT
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct [`ExponentialOverlap`](@ref) with `decorrelation_length` in meters.
"""
ExponentialOverlap(; decorrelation_length = 2000.0) = ExponentialOverlap(decorrelation_length)

Base.show(io::IO, ::MaximumRandomOverlap) = print(io, "MaximumRandomOverlap()")
Base.show(io::IO, o::ExponentialOverlap) = print(io, "ExponentialOverlap(decorrelation_length=", o.decorrelation_length, ")")

#####
##### Cloud fraction sources
#####

"""
$(TYPEDEF)

Homogeneous clouds: a cell with any condensate is entirely cloudy, and one without is clear. This
is what radiation sees without subgrid clouds, so subcolumns drawn with it are the grid column
itself.

```jldoctest
julia> using Breeze

julia> HomogeneousCloudFraction()
HomogeneousCloudFraction()
```
"""
struct HomogeneousCloudFraction end

"""
$(TYPEDEF)

The cloud fraction of Sundqvist et al. (1989) from the relative humidity ``ℋ`` and a critical
relative humidity ``ℋᶜ``,

```math
aᶜ = 1 - \\sqrt{\\frac{1 - \\min(ℋ, 1)}{1 - ℋᶜ}} \\quad \\text{for} \\quad ℋ > ℋᶜ ,
```

and zero below ``ℋᶜ``. The condensate is the microphysics' own. The cloud fraction is tied to it:
a cell without condensate is clear, and a cell with condensate is cloudy over at least
`minimum_cloud_fraction`, so no condensate goes unseen and no empty cloud joins the overlap of the
layers around it. The saturation specific humidity is that of the microphysics' phase equilibrium.

With a saturation adjustment microphysics, condensate exists only in saturated cells, where
``aᶜ = 1``: the clouds are then homogeneous. Fractional clouds need either a microphysics whose
condensate persists below saturation (non-equilibrium cloud formation) or a source that diagnoses
the condensate with the fraction, such as [`GaussianCloudFraction`](@ref).

Fields:
- `critical_relative_humidity`: The relative humidity ``ℋᶜ`` at which clouds form
- `minimum_cloud_fraction`: The smallest cloud fraction of a cell with condensate
"""
struct RelativeHumidityCloudFraction{FT}
    critical_relative_humidity :: FT
    minimum_cloud_fraction :: FT
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct a [`RelativeHumidityCloudFraction`](@ref).

```jldoctest
julia> using Breeze

julia> RelativeHumidityCloudFraction()
RelativeHumidityCloudFraction(critical_relative_humidity=0.8, minimum_cloud_fraction=0.01)
```
"""
RelativeHumidityCloudFraction(; critical_relative_humidity = 0.8, minimum_cloud_fraction = 0.01) =
    RelativeHumidityCloudFraction(promote(critical_relative_humidity, minimum_cloud_fraction)...)

Base.show(io::IO, s::RelativeHumidityCloudFraction) =
    print(io, "RelativeHumidityCloudFraction(critical_relative_humidity=", s.critical_relative_humidity,
              ", minimum_cloud_fraction=", s.minimum_cloud_fraction, ")")

"""
$(TYPEDEF)

Cloud fraction and condensate from a Gaussian distribution of the saturation excess
``s = qᵗ - qᵛ⁺`` within the cell (Sommeria & Deardorff 1977; Mellor 1977), with mean the cell's
excess and standard deviation ``σ = r qᵛ⁺``, a fraction `relative_width` ``r`` of the saturation
specific humidity. With ``Q = (qᵗ - qᵛ⁺) / σ``, the cloud fraction and the mean condensate are

```math
aᶜ = \\frac{1}{2} \\left[ 1 + \\mathrm{erf} \\left( \\frac{Q}{\\sqrt{2}} \\right) \\right] , \\qquad
qᶜ = σ \\left[ aᶜ Q + \\frac{e^{-Q²/2}}{\\sqrt{2π}} \\right] .
```

The diagnosed condensate replaces the microphysics' condensate in the radiation, and is split
between liquid and ice as the microphysics' condensate is, or by the phase equilibrium at the
cell's temperature where the cell holds none. This is meant for microphysics that retain no
condensate between steps, or whose condensate exists only at saturation, so that the radiative
condensate is consistent with the cloud fraction. As ``r → 0`` it is the saturation excess, the
condensate of a saturation adjustment. The saturation excess is evaluated at the cell's temperature,
without the linearization of ``qᵛ⁺`` about the liquid-ice temperature.

Fields:
- `relative_width`: The standard deviation of the saturation excess over the saturation specific humidity

```jldoctest
julia> using Breeze

julia> GaussianCloudFraction()
GaussianCloudFraction(relative_width=0.05)
```
"""
struct GaussianCloudFraction{FT}
    relative_width :: FT
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct a [`GaussianCloudFraction`](@ref).
"""
GaussianCloudFraction(; relative_width = 0.05) = GaussianCloudFraction(relative_width)

Base.show(io::IO, ::HomogeneousCloudFraction) = print(io, "HomogeneousCloudFraction()")
Base.show(io::IO, s::GaussianCloudFraction) = print(io, "GaussianCloudFraction(relative_width=", s.relative_width, ")")

"""
$(TYPEDEF)

Subgrid clouds for radiation, sampled by the Monte Carlo Independent Column Approximation
(McICA; Pincus et al. 2003): every g point of the radiation solve sees one random subcolumn of
the grid column, drawn with the cloud fraction of `cloud_fraction`, the vertical overlap of
`overlap`, and in-cloud condensate that is homogeneous (`condensate_inhomogeneity = nothing`) or
lognormally distributed with mean the in-cloud condensate and standard deviation
`condensate_inhomogeneity` times it.

The subcolumns come from counter-based random numbers keyed by `seed` and the model iteration,
with the column, layer and g point as the counter: they are bitwise reproducible, independent of
the architecture and of how the columns are batched, and change from one iteration to the next.

Fields:
- `cloud_fraction`: The source of the cloud fraction and radiative condensate:
  [`HomogeneousCloudFraction`](@ref), [`RelativeHumidityCloudFraction`](@ref) or
  [`GaussianCloudFraction`](@ref)
- `overlap`: The vertical overlap, [`MaximumRandomOverlap`](@ref) or [`ExponentialOverlap`](@ref)
- `condensate_inhomogeneity`: The relative standard deviation of the in-cloud condensate, or
  `nothing` for homogeneous in-cloud condensate
- `seed`: The key of the random numbers, a `UInt32`
"""
struct SubcolumnClouds{F, O, I}
    cloud_fraction :: F
    overlap :: O
    condensate_inhomogeneity :: I
    seed :: UInt32
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct [`SubcolumnClouds`](@ref). `seed` is reduced modulo ``2³²``.

```jldoctest
julia> using Breeze

julia> SubcolumnClouds()
SubcolumnClouds
├── cloud_fraction: RelativeHumidityCloudFraction(critical_relative_humidity=0.8, minimum_cloud_fraction=0.01)
├── overlap: MaximumRandomOverlap()
├── condensate_inhomogeneity: nothing
└── seed: 0
```
"""
SubcolumnClouds(; cloud_fraction = RelativeHumidityCloudFraction(), overlap = MaximumRandomOverlap(),
                  condensate_inhomogeneity = nothing, seed = 0) =
    SubcolumnClouds(cloud_fraction, overlap, condensate_inhomogeneity, seed % UInt32)

function Base.show(io::IO, clouds::SubcolumnClouds)
    print(io, "SubcolumnClouds", "\n",
              "├── cloud_fraction: ", clouds.cloud_fraction, "\n",
              "├── overlap: ", clouds.overlap, "\n",
              "├── condensate_inhomogeneity: ", clouds.condensate_inhomogeneity, "\n",
              "└── seed: ", Int(clouds.seed))
end

# The subcolumns reach the kernels without the fields of a closure, which are resolved on the host
Adapt.adapt_structure(to, clouds::SubcolumnClouds) =
    SubcolumnClouds(adapt(to, clouds.cloud_fraction), clouds.overlap, clouds.condensate_inhomogeneity, clouds.seed)


# The parameters in the grid's float type
materialize_parameters(FT, ::HomogeneousCloudFraction) = HomogeneousCloudFraction()
materialize_parameters(FT, s::RelativeHumidityCloudFraction) =
    RelativeHumidityCloudFraction(convert(FT, s.critical_relative_humidity), convert(FT, s.minimum_cloud_fraction))
materialize_parameters(FT, s::GaussianCloudFraction) = GaussianCloudFraction(convert(FT, s.relative_width))
materialize_parameters(FT, ::MaximumRandomOverlap) = MaximumRandomOverlap()
materialize_parameters(FT, o::ExponentialOverlap) = ExponentialOverlap(convert(FT, o.decorrelation_length))
materialize_parameters(FT, ::Nothing) = nothing
materialize_parameters(FT, σ::Number) = convert(FT, σ)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `clouds` with its parameters in float type `FT`; `nothing` (no subgrid clouds) stays `nothing`.
"""
materialize_subcolumn_clouds(FT, ::Nothing) = nothing
materialize_subcolumn_clouds(FT, clouds::SubcolumnClouds) =
    SubcolumnClouds(materialize_parameters(FT, clouds.cloud_fraction),
                    materialize_parameters(FT, clouds.overlap),
                    materialize_parameters(FT, clouds.condensate_inhomogeneity),
                    clouds.seed)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the cloud fraction `aᶜ` and the grid-mean liquid and ice mass fractions that radiation sees
in cell `(i, j, k)` as `(fraction = aᶜ, liquid = qˡ, ice = qⁱ)`, from the cloud fraction `source`,
the cell's total density `ρ`, temperature `T` and moisture mass fractions `q` (those radiation
would see without subgrid clouds), the thermodynamic `constants` and the `microphysics`. A source
that reads model fields (a turbulence closure's subgrid distribution) reads them at `(i, j, k)`.
Without subgrid clouds (`source = nothing`) the clouds are homogeneous and the condensate is `q`'s.
"""
@inline subgrid_cloud(::Nothing, i, j, k, grid, ρ, T, q, constants, microphysics) =
    subgrid_cloud(HomogeneousCloudFraction(), i, j, k, grid, ρ, T, q, constants, microphysics)

@inline function subgrid_cloud(::HomogeneousCloudFraction, i, j, k, grid, ρ, T, q, constants, microphysics)
    qᶜ = max(0, q.liquid) + max(0, q.ice)
    aᶜ = ifelse(qᶜ > 0, one(qᶜ), zero(qᶜ))
    return (fraction = aᶜ, liquid = q.liquid, ice = q.ice)
end

@inline function subgrid_cloud(source::RelativeHumidityCloudFraction, i, j, k, grid, ρ, T, q, constants, microphysics)
    equilibrium = microphysics_phase_equilibrium(microphysics)
    qᵛ⁺ = saturation_specific_humidity(T, ρ, constants, equilibrium)
    ℋ = max(0, q.vapor) / qᵛ⁺
    ℋᶜ = source.critical_relative_humidity
    aᶜ = 1 - sqrt(max(0, 1 - min(ℋ, 1)) / (1 - ℋᶜ))
    qᶜ = max(0, q.liquid) + max(0, q.ice)
    aᶜ = ifelse(qᶜ > 0, max(aᶜ, source.minimum_cloud_fraction), zero(aᶜ))
    return (fraction = aᶜ, liquid = q.liquid, ice = q.ice)
end

# The liquid share of condensate forming at a surface of the phase equilibrium
@inline surface_liquid_fraction(::PlanarLiquidSurface, FT) = one(FT)
@inline surface_liquid_fraction(::PlanarIceSurface, FT) = zero(FT)
@inline surface_liquid_fraction(surface::PlanarMixedPhaseSurface, FT) = convert(FT, surface.liquid_fraction)

@inline function subgrid_cloud(source::GaussianCloudFraction, i, j, k, grid, ρ, T, q, constants, microphysics)
    FT = typeof(T)
    equilibrium = microphysics_phase_equilibrium(microphysics)
    qᵛ⁺ = saturation_specific_humidity(T, ρ, constants, equilibrium)
    qˡ = max(0, q.liquid)
    qⁱ = max(0, q.ice)
    qᵗ = max(0, q.vapor) + qˡ + qⁱ
    σ = source.relative_width * qᵛ⁺
    Q = (qᵗ - qᵛ⁺) / σ
    aᶜ = (1 + erf(Q / sqrt(FT(2)))) / 2
    qᶜ = max(0, σ * (aᶜ * Q + exp(-Q^2 / 2) / sqrt(2 * FT(π))))
    # The liquid share: the microphysics' where it holds condensate, the phase equilibrium's otherwise
    λ = ifelse(qˡ + qⁱ > 0, qˡ / max(qˡ + qⁱ, floatmin(FT)), surface_liquid_fraction(equilibrated_surface(equilibrium, T), FT))
    return (fraction = aᶜ, liquid = λ * qᶜ, ice = (1 - λ) * qᶜ)
end

#####
##### Ice cloud fraction from the relative humidity over ice
#####

"""
$(TYPEDEF)

The cloud fraction of [`RelativeHumidityCloudFraction`](@ref) with the relative humidity over ice
``ℋⁱ = qᵛ / qᵛ⁺ⁱ``: ``aⁱ = 1 - \\sqrt{(1 - \\min(ℋⁱ, 1)) / (1 - ℋᶜ)}`` above the critical ``ℋᶜ``, at least
`minimum_cloud_fraction` in a cell with condensate and zero in a cell without. Meant as the ice
cloud fraction of a [`SubgridDistributionCloudFraction`](@ref).

Fields:
- `critical_relative_humidity`: The relative humidity over ice ``ℋᶜ`` at which ice clouds form
- `minimum_cloud_fraction`: The smallest cloud fraction of a cell with condensate
"""
struct IceSupersaturationCloudFraction{FT}
    critical_relative_humidity :: FT
    minimum_cloud_fraction :: FT
end

IceSupersaturationCloudFraction(; critical_relative_humidity = 0.8, minimum_cloud_fraction = 0.01) =
    IceSupersaturationCloudFraction(promote(critical_relative_humidity, minimum_cloud_fraction)...)

Base.show(io::IO, s::IceSupersaturationCloudFraction) =
    print(io, "IceSupersaturationCloudFraction(critical_relative_humidity=", s.critical_relative_humidity,
              ", minimum_cloud_fraction=", s.minimum_cloud_fraction, ")")

materialize_parameters(FT, s::IceSupersaturationCloudFraction) =
    IceSupersaturationCloudFraction(convert(FT, s.critical_relative_humidity), convert(FT, s.minimum_cloud_fraction))

@inline function subgrid_cloud(source::IceSupersaturationCloudFraction, i, j, k, grid, ρ, T, q, constants, microphysics)
    qᵛ⁺ⁱ = saturation_specific_humidity(T, ρ, constants, PlanarIceSurface())
    ℋ = max(0, q.vapor) / qᵛ⁺ⁱ
    ℋᶜ = source.critical_relative_humidity
    aᶜ = 1 - sqrt(max(0, 1 - min(ℋ, 1)) / (1 - ℋᶜ))
    qᶜ = max(0, q.liquid) + max(0, q.ice)
    aᶜ = ifelse(qᶜ > 0, max(aᶜ, source.minimum_cloud_fraction), zero(aᶜ))
    return (fraction = aᶜ, liquid = q.liquid, ice = q.ice)
end

#####
##### Cloud fraction from the subgrid distribution of a turbulence closure
#####

"""
$(TYPEDEF)

Cloud fraction, condensate and condensate variance from the subgrid distribution of a turbulence
closure, such as the double-Gaussian distribution of a
[`SimplifiedHigherOrderClosure`](@ref Breeze.TurbulenceClosures.SimplifiedHigherOrderClosure):
its cloud fraction `aᶜ`, its distributed condensate `qˡ` (grid mean) and that condensate's
variance `qˡ′²` (grid mean, clear air included). The condensate is split between liquid and ice
as the microphysics' condensate is, or by the phase equilibrium at the cell's temperature where
the cell holds none, as for [`GaussianCloudFraction`](@ref). The variance sets the relative
standard deviation of the in-cloud condensate of each layer, which replaces the
`condensate_inhomogeneity` of [`SubcolumnClouds`](@ref) there:

```math
σ² = \frac{aᶜ (qˡ′² + qˡ²)}{qˡ²} - 1 .
```

The fields are those of a closure: given as `fields`, for a closure that runs outside the model
(the `MoistTurbulentMixing` of `HydrostaticDynamics`, whose
`closure_fields.subgrid_cloud.cloud` they are), or else those of the closure of the model. Where
there are none, or where the distribution holds no cloud in a cell, the cell is that of the
`fallback` source.

Fields:
- `fallback`: The source of the cells the distribution does not cover
- `fields`: The `aᶜ`, `qˡ` and `qˡ′²` of the closure, or `nothing` for the closure of the model
- `ice`: `nothing` (the condensate of the distribution, split as above), or the source of a separate
  ice cloud fraction (such as [`IceSupersaturationCloudFraction`](@ref)). With an ice source the
  condensate is the microphysics' own (prognostic) liquid and ice: the liquid cloud fraction is the
  distribution's ``aᶜ`` (the fallback's where it has none), the ice cloud fraction the ice source's,
  and the layer's cloud fraction their maximum.
"""
struct SubgridDistributionCloudFraction{F, C, I}
    fallback :: F
    fields :: C
    ice :: I
end

# The fields are resolved on the host for every solve (`resolve_cloud_fraction_source`)
Adapt.adapt_structure(to, s::SubgridDistributionCloudFraction) = adapt(to, s.fallback)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct a [`SubgridDistributionCloudFraction`](@ref) with the `fallback` source and the subgrid
cloud `fields` of a closure outside the model (a `NamedTuple` with `aᶜ`, `qˡ` and `qˡ′²`), or
`nothing` for the closure of the model, and the source of a separate `ice` cloud fraction, or `nothing`.
"""
SubgridDistributionCloudFraction(; fallback = HomogeneousCloudFraction(), fields = nothing, ice = nothing) =
    SubgridDistributionCloudFraction(fallback, distribution_fields(fields), ice)

distribution_fields(::Nothing) = nothing
distribution_fields(fields) = (fields.aᶜ, fields.qˡ, fields.qˡ′²)

Base.show(io::IO, s::SubgridDistributionCloudFraction) =
    print(io, "SubgridDistributionCloudFraction(fallback=", s.fallback, ", fields=", isnothing(s.fields) ? "model closure" : "given",
              ", ice=", s.ice, ")")

materialize_parameters(FT, s::SubgridDistributionCloudFraction) =
    SubgridDistributionCloudFraction(materialize_parameters(FT, s.fallback), s.fields, materialize_parameters(FT, s.ice))

# The source a radiation solve evaluates, with the fields of the closure: those given, or those of
# the closure of the model, or the fallback when there are none
struct DistributedCloud{A, L, V, F, I}
    fraction :: A
    condensate :: L
    variance :: V
    fallback :: F
    ice :: I
end

DistributedCloud(fraction, condensate, variance, fallback) = DistributedCloud(fraction, condensate, variance, fallback, nothing)

Adapt.adapt_structure(to, s::DistributedCloud) =
    DistributedCloud(adapt(to, s.fraction), adapt(to, s.condensate), adapt(to, s.variance), adapt(to, s.fallback), adapt(to, s.ice))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The cloud fraction source that the radiation of `model` evaluates in its kernels for `source`: the
source itself, except for a [`SubgridDistributionCloudFraction`](@ref), which gives the fields of
the closure it was given, or of the closure of the model, or else its fallback.
"""
resolve_cloud_fraction_source(source, model) = source

function resolve_cloud_fraction_source(source::SubgridDistributionCloudFraction, model)
    fields = given_or_model_subgrid_cloud(source.fields, model)
    isnothing(fields) && return source.fallback
    aᶜ, qˡ, qˡ′² = fields
    return DistributedCloud(aᶜ, qˡ, qˡ′², source.fallback, source.ice)
end

given_or_model_subgrid_cloud(fields, model) = fields
given_or_model_subgrid_cloud(::Nothing, model) = model_subgrid_cloud(closure_fields_subgrid_cloud(model.closure_fields))

model_subgrid_cloud(::Nothing) = nothing
model_subgrid_cloud(subgrid_cloud) = (subgrid_cloud.cloud.aᶜ, subgrid_cloud.cloud.qˡ, subgrid_cloud.cloud.qˡ′²)

closure_fields_subgrid_cloud(closure_fields) =
    hasproperty(closure_fields, :subgrid_cloud) ? closure_fields.subgrid_cloud : nothing

# The relative standard deviation of the in-cloud condensate of a cell, or `nothing` where the
# source has none of its own (the `condensate_inhomogeneity` of the subcolumns applies)
@inline subgrid_condensate_spread(source, i, j, k) = nothing

# With a separate ice source: the liquid cloud of the distribution (or of the fallback) and the ice
# cloud of the ice source, each over the microphysics' own condensate, merged at maximum overlap
@inline function subgrid_cloud(source::DistributedCloud{<:Any, <:Any, <:Any, <:Any, <:Any}, i, j, k, grid, ρ, T, q,
                               constants, microphysics)
    FT = typeof(T)
    @inbounds aᶜ = clamp(convert(FT, source.fraction[i, j, k]), zero(FT), one(FT))
    qˡ = max(0, q.liquid)
    qⁱ = max(0, q.ice)
    liquid_only = (vapor = q.vapor, liquid = q.liquid, ice = zero(q.ice))
    ice_only = (vapor = q.vapor, liquid = zero(q.liquid), ice = q.ice)
    fallback = subgrid_cloud(source.fallback, i, j, k, grid, ρ, T, liquid_only, constants, microphysics)
    aˡ = ifelse(qˡ > 0, ifelse(aᶜ > 0, aᶜ, convert(FT, fallback.fraction)), zero(FT))
    aⁱ = ifelse(qⁱ > 0, convert(FT, subgrid_cloud(source.ice, i, j, k, grid, ρ, T, ice_only, constants, microphysics).fraction), zero(FT))
    return (fraction = max(aˡ, aⁱ), liquid = q.liquid, ice = q.ice)
end

@inline function subgrid_cloud(source::DistributedCloud{<:Any, <:Any, <:Any, <:Any, Nothing}, i, j, k, grid, ρ, T, q,
                               constants, microphysics)
    FT = typeof(T)
    @inbounds begin
        aᶜ = convert(FT, source.fraction[i, j, k])
        qᵈ = convert(FT, source.condensate[i, j, k])
    end
    distributed = (aᶜ > 0) & (qᵈ > 0)
    fallback = subgrid_cloud(source.fallback, i, j, k, grid, ρ, T, q, constants, microphysics)
    equilibrium = microphysics_phase_equilibrium(microphysics)
    qˡ = max(0, q.liquid)
    qⁱ = max(0, q.ice)
    λ = ifelse(qˡ + qⁱ > 0, qˡ / max(qˡ + qⁱ, floatmin(FT)), surface_liquid_fraction(equilibrated_surface(equilibrium, T), FT))
    aᶜ = clamp(aᶜ, zero(FT), one(FT))
    return (fraction = ifelse(distributed, aᶜ, convert(FT, fallback.fraction)),
            liquid = ifelse(distributed, λ * qᵈ, convert(FT, fallback.liquid)),
            ice = ifelse(distributed, (1 - λ) * qᵈ, convert(FT, fallback.ice)))
end

@inline function subgrid_condensate_spread(source::DistributedCloud, i, j, k)
    @inbounds begin
        aᶜ = source.fraction[i, j, k]
        qᵈ = source.condensate[i, j, k]
        v = source.variance[i, j, k]
    end
    distributed = (aᶜ > 0) & (qᵈ > 0)
    qᵈ₊ = ifelse(distributed, qᵈ, one(qᵈ))
    σ² = max(0, aᶜ * (max(0, v) + qᵈ₊ * qᵈ₊) / (qᵈ₊ * qᵈ₊) - 1)
    return ifelse(distributed, sqrt(σ²), -one(qᵈ)) # negative: the cell is the fallback's
end

#####
##### The subcolumn generator
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The overlap parameter of two layers whose centers are `Δz` apart: the probability that the lower
layer keeps the rank of the upper one. Maximum-random overlap takes none (`nothing`).
"""
@inline overlap_parameter(::MaximumRandomOverlap, Δz) = nothing
@inline overlap_parameter(overlap::ExponentialOverlap, Δz) = exp(-Δz / overlap.decorrelation_length)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The index of the part of the domain whose columns `grid` holds, which the subcolumn generator
folds into its counter so that the columns of different parts, which share their grid indices
`(i, j)`, draw different subcolumns: the MPI rank of a distributed grid, and zero otherwise. A grid
of several regions (such as a panel of a Yin-Yang grid) extends this to return its region.
"""
subcolumn_region(grid::AbstractGrid) = subcolumn_region(architecture(grid))
subcolumn_region(::AbstractArchitecture) = 0
subcolumn_region(arch::Distributed) = arch.local_rank

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

The key of the random numbers of the subcolumns of `clouds` at model `iteration`, for the spectral
region numbered `spectrum` (so that the longwave and shortwave g points draw different subcolumns)
and the part of the domain numbered `region` ([`subcolumn_region`](@ref)): three `UInt32`s that key
and complete the counter of a Philox generator. The g point, `spectrum` and `region` share one word
of the counter, with 12, 4 and 16 bits. Without subgrid clouds there is no key.
"""
@inline subcolumn_key(::Nothing, iteration, spectrum, region = 0) = nothing
@inline subcolumn_key(clouds::SubcolumnClouds, iteration, spectrum, region = 0) =
    (clouds.seed, iteration % UInt32, ((spectrum % UInt32) & 0xf) << 12 | ((region % UInt32) & 0xffff) << 16)

# Four 32-bit random words for layer `k` of g point `g` of column `(i, j)`: one call of
# Philox4x32-7 (Salmon et al. 2011), as for `StochasticRounding`
@inline function subcolumn_random_bits(i, j, k, g, key)
    seed, iteration, spectrum_and_region = key
    counter = (i % UInt32, j % UInt32, k % UInt32, ((g % UInt32) & 0xfff) | spectrum_and_region)
    return philox((seed, iteration), counter, Val(7))
end

# A uniform random number in [0, 1) with 24 random bits, exactly representable in Float32
@inline subcolumn_uniform(FT, bits) = convert(FT, Float32(bits >> 8) * Float32(2)^-24)

# The rank of a layer, given the rank `x` of the layer above, whether the subcolumn is cloudy there,
# the cloud fraction `aᶜ` there, the overlap parameter `α` between the two, and two uniform numbers
@inline next_subcolumn_rank(::MaximumRandomOverlap, x, cloudy, aᶜ, α, u₁, u₂) = ifelse(cloudy, x, u₁ * (1 - aᶜ))
@inline next_subcolumn_rank(::ExponentialOverlap, x, cloudy, aᶜ, α, u₁, u₂) = ifelse(u₂ < α, x, u₁)

# The in-cloud condensate of a subcolumn over the layer's in-cloud mean: one when it is homogeneous,
# and otherwise lognormal with mean one and relative standard deviation σ (Box–Muller from u₃ and u₄)
@inline condensate_sample(::Nothing, u₃, u₄) = one(u₃)

@inline condensate_sample(σ, u₃, u₄) = lognormal_sample(σ, u₃, u₄)

@inline function lognormal_sample(σ, u₃, u₄)
    s² = log1p(σ^2)
    z = sqrt(-2 * log(1 - u₃)) * cospi(2 * u₄)
    return exp(sqrt(s²) * z - s² / 2)
end

# The relative standard deviation of the in-cloud condensate of layer `k`: that of the subcolumns,
# or, with the spreads of a source that has its own (`subgrid_condensate_spread`), that of the
# layer, where it is not negative
@inline layer_condensate_inhomogeneity(σ, ::Nothing, c, k) = σ

@inline function layer_condensate_inhomogeneity(σ, spread, c, k)
    σₖ = @inbounds spread[c, k]
    return ifelse(σₖ ≥ 0, σₖ, convert(typeof(σₖ), something_or_zero(σ)))
end

@inline something_or_zero(::Nothing) = 0
@inline something_or_zero(σ) = σ

# A sampled condensate scaling of zero spread is exactly one
@inline condensate_sample(σ::AbstractFloat, u₃, u₄) = ifelse(σ > 0, lognormal_sample(σ, u₃, u₄), one(u₃))

@inline stored_overlap_parameter(::Nothing, c, k) = nothing
@inline stored_overlap_parameter(α, c, k) = @inbounds α[c, k]

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Draw the subcolumn of g point `g` of column `(i, j)` (batch column `c`) from the top down through
its `N` layers and store, in `scaling[g, c, k]`, the factor that turns the grid-mean condensate of
layer `k` into the subcolumn's: zero where the subcolumn is clear, and the in-cloud condensate
over the grid mean, `w / aᶜ`, where it is cloudy, with `w` the condensate sample of
`clouds.condensate_inhomogeneity` (one for homogeneous in-cloud condensate). `fraction[c, k]` is
the cloud fraction of layer `k` (top-down) and `overlap[c, k]` the overlap parameter between layers
`k - 1` and `k` (`nothing` for maximum-random overlap). `key` is the [`subcolumn_key`](@ref).

A layer is cloudy where its rank ``x ∈ [0, 1)`` is at least ``1 - aᶜ``; a clear layer (``aᶜ = 0``)
is never cloudy and a full one (``aᶜ = 1``) always is, with scaling exactly `w`.
"""
@inline function sample_subcolumn!(scaling, fraction, overlap, clouds, g, c, i, j, N, key, spread = nothing)
    FT = eltype(scaling)
    x = zero(FT)
    cloudy = false
    aᶜ_above = zero(FT)

    for k in 1:N
        @inbounds aᶜ = fraction[c, k]
        α = stored_overlap_parameter(overlap, c, k)
        r₁, r₂, r₃, r₄ = subcolumn_random_bits(i, j, k, g, key)
        u₁ = subcolumn_uniform(FT, r₁)
        u₂ = subcolumn_uniform(FT, r₂)
        u₃ = subcolumn_uniform(FT, r₃)
        u₄ = subcolumn_uniform(FT, r₄)

        x = ifelse(k == 1, u₁, next_subcolumn_rank(clouds.overlap, x, cloudy, aᶜ_above, α, u₁, u₂))
        cloudy = x ≥ 1 - aᶜ
        σ = layer_condensate_inhomogeneity(clouds.condensate_inhomogeneity, spread, c, k)
        w = condensate_sample(σ, u₃, u₄)
        @inbounds scaling[g, c, k] = ifelse(cloudy, w / ifelse(cloudy, aᶜ, one(aᶜ)), zero(FT))
        aᶜ_above = aᶜ
    end

    return nothing
end
