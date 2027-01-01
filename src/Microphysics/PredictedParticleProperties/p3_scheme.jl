#####
##### Predicted Particle Properties (P3) Microphysics Scheme
#####
##### Main type combining ice, rain, and cloud properties.
#####


using Artifacts: @artifact_str
using LazyArtifacts: LazyArtifacts

"""
    PredictedParticlePropertiesMicrophysics

The Predicted Particle Properties (P3) microphysics scheme. See the constructor
[`PredictedParticlePropertiesMicrophysics()`](@ref) for usage and documentation.
"""
struct PredictedParticlePropertiesMicrophysics{FT, ICE, RAIN, CLOUD, PRP, BC, NMC, AERO, WRS, SG, CR, CND, ARI}
    # Top-level thresholds
    minimum_mass_fraction :: FT
    minimum_number_per_unit_mass :: FT
    # Property containers
    ice :: ICE
    rain :: RAIN
    cloud :: CLOUD
    # Process rate parameters
    process_rates :: PRP
    # Boundary condition
    precipitation_boundary_condition :: BC
    # Repair of negative densities produced by the (non-positive-definite) advection operator
    negative_moisture_correction :: NMC
    # Aerosol activation parameters, or nothing for prescribed droplet number.
    aerosol :: AERO
    # Warm-rain (autoconversion/accretion/self-collection) scheme selector
    warm_rain_scheme :: WRS
    # Condensation of cloud liquid: `GridMeanCondensation()` or `SubgridCondensation(statistics)`
    condensation :: SG
    # Phase relaxation rate of cloud liquid: `DiffusionalGrowthRelaxation()` or `CondensationTimescaleRelaxation()`
    cloud_relaxation :: CR
    # Formulations of the switches that round-off can flip; see `P3Conditioning`
    conditioning :: CND
    # Arithmetic of the P3 tendency kernel: `IEEEArithmetic()`, `ApproximateDivision()` or `FastArithmetic()`
    arithmetic :: ARI
end

#####
##### Kernel arithmetic
#####
##### The P3 tendency kernel inlines rate functions from a dozen files, so a fast-math mode
##### cannot be selected with `@fastmath` in source: the macro is lexical and would not
##### reach the callees. Instead `FastArithmetic` chooses the device the kernel is compiled for
##### (see `p3_kernel_architecture` in `p3_driver.jl`). `ApproximateDivision` (in `Breeze.Utils`)
##### changes the divisions alone, which the rate functions write as `@withmath arithmetic x / y`.
#####

"""
$(TYPEDEF)

Compile the P3 tendency kernel in the device's fast-math mode. On CUDA GPUs this uses
approximate division, `pow`, `exp` and `log`, and flushes Float32 subnormals to zero.
Other architectures are unaffected. Selected with `fastmath = true` in
[`PredictedParticlePropertiesMicrophysics`](@ref).
"""
struct FastArithmetic <: AbstractArithmetic end

#####
##### Conditioning of the switches
#####
##### A few switches of the tendency kernel change a rate by a finite amount where one unit of
##### round-off, a subnormal that is flushed to zero, or a trace of condensate flips them. Each
##### has an original form and an alternative that is continuous through the switch.
#####

"""
$(TYPEDEF)

In the implicit relaxation of the liquid vapor exchange (`implicit_liquid_vapor_rates`), every
channel that acts (cloud, rain, droplet activation) slows the others by its whole relaxation
coefficient: all share the decay `1 + Δt Σω`. The default without aerosol activation.

A channel then slows the others by a finite amount as soon as it acts at all. Any cloud
below `tiny_mass_evaporation_threshold` in subsaturated air, a subnormal one included, reduces
the evaporation of rain by `(1 + Δt εʳ) / (1 + Δt (εʳ + 1/τ))`, and the condensation rate
changes by `(1 + Δt Σε) / (1 + Δt (Σε + ωᵃ))` where the droplet number crosses the activated
number. See [`ProportionalActivationSink`](@ref).
"""
struct UniformActivationSink end

"""
$(TYPEDEF)

In the implicit relaxation of the liquid vapor exchange, a channel slows the others in
proportion to the share of the vapor excess `x` that it can exchange. With `xᵢ` the excess that
channel `i` relaxes (the vapor excess for rain and for cloud that grows or has enough water to
saturate the air, the cloud left where it has less, the seed mass of the droplets still to
activate for activation) and `sᵢ = clamp(xᵢ / x, 0, 1)`,

    rᵢ = ωᵢ xᵢ / (1 + Δt (ωᵢ + Σⱼ≠ᵢ ωⱼ sⱼ)).

Each rate is continuous where a channel starts to act (`xᵢ → 0`), no channel passes its own
target (`Δt rᵢ ≤ xᵢ`), and together they do not carry the vapor past saturation
(`Δt Σ rᵢ < x` where every `xᵢ ≤ x`). Where every channel sees the whole excess it is
[`UniformActivationSink`](@ref).

It is an approximation of the backward-Euler step of the coupled system. For cloud with the
coefficient `ε` and activation that adds the seed mass `y` at the rate `ωᵃ`, `∂ₜy = -ωᵃ y` and
`∂ₜx = -ε x - ωᵃ y`, that step takes the uptake of activation out of the excess that the cloud
relaxes,

    rᵃ = ωᵃ y / (1 + Δt ωᵃ),    rᶜˡ = ε (x - Δt rᵃ) / (1 + Δt ε),

and the cloud rate here, `ε x / (1 + Δt (ε + ωᵃ y / x))`, agrees with it to first order in the
share `y / x`. Activation itself is slowed by the whole coefficients of cloud that grows and of
rain, as with [`UniformActivationSink`](@ref). Under constant forcing `A` of the excess, the excess
settles at `A / Σε` whether or not a trace activates; with `UniformActivationSink` it settles at
`(1 + Δt ωᵃ) A / Σε` as soon as anything activates.

Where the stage leaves another cloud than the rate state holds, the cloud channel relaxes at
the larger of their two coefficients wherever cloud grows, so that the coefficient does not
change by a finite amount where activation starts (`stage_cloud_relaxes`).

The vapor excess `x` is that of the grid mean. Where the subgrid distribution enters activation
([`AllProcesses`](@ref)), droplets activate in the saturated part of a cell whose mean is subsaturated;
this form does not grow them there, and [`UniformActivationSink`](@ref) is the default.
"""
struct ProportionalActivationSink end

"""
$(TYPEDEF)

How the kernel treats switches that round-off can flip. `activation_vapor_sink` is
[`ProportionalActivationSink`](@ref), the default where the scheme activates aerosol, or
[`UniformActivationSink`](@ref), the default where it does not and where the subgrid distribution of
`condensation` enters activation ([`AllProcesses`](@ref)).
"""
struct P3Conditioning{V}
    activation_vapor_sink :: V
end

P3Conditioning(; aerosol = nothing, condensation = GridMeanCondensation(),
                 activation_vapor_sink = default_activation_vapor_sink(aerosol, condensation)) =
    P3Conditioning(activation_vapor_sink)

# Without activation the droplet number is prescribed, and the original form is kept
default_activation_vapor_sink(::Nothing, condensation) = UniformActivationSink()
default_activation_vapor_sink(aerosol, condensation) = default_activation_vapor_sink(condensation)
default_activation_vapor_sink(condensation) = ProportionalActivationSink()

# With the default conditioning
PredictedParticlePropertiesMicrophysics(minimum_mass_fraction, minimum_number_per_unit_mass, ice, rain, cloud,
                                        process_rates, precipitation_boundary_condition,
                                        negative_moisture_correction, aerosol, warm_rain_scheme, condensation,
                                        arithmetic::AbstractArithmetic) =
    PredictedParticlePropertiesMicrophysics(minimum_mass_fraction, minimum_number_per_unit_mass, ice, rain, cloud,
                                            process_rates, precipitation_boundary_condition,
                                            negative_moisture_correction, aerosol, warm_rain_scheme,
                                            condensation, DiffusionalGrowthRelaxation(), P3Conditioning(; aerosol, condensation), arithmetic)

# With the droplets' diffusional-growth relaxation and IEEE arithmetic
PredictedParticlePropertiesMicrophysics(minimum_mass_fraction, minimum_number_per_unit_mass, ice, rain, cloud,
                                        process_rates, precipitation_boundary_condition,
                                        negative_moisture_correction, aerosol, warm_rain_scheme, condensation) =
    PredictedParticlePropertiesMicrophysics(minimum_mass_fraction, minimum_number_per_unit_mass, ice, rain, cloud,
                                            process_rates, precipitation_boundary_condition,
                                            negative_moisture_correction, aerosol, warm_rain_scheme,
                                            condensation, DiffusionalGrowthRelaxation(), P3Conditioning(; aerosol, condensation), IEEEArithmetic())

# And with grid-mean condensation
PredictedParticlePropertiesMicrophysics(minimum_mass_fraction, minimum_number_per_unit_mass, ice, rain, cloud,
                                        process_rates, precipitation_boundary_condition,
                                        negative_moisture_correction, aerosol, warm_rain_scheme) =
    PredictedParticlePropertiesMicrophysics(minimum_mass_fraction, minimum_number_per_unit_mass, ice, rain, cloud,
                                            process_rates, precipitation_boundary_condition,
                                            negative_moisture_correction, aerosol, warm_rain_scheme,
                                            GridMeanCondensation())

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Construct the Predicted Particle Properties (P3) microphysics scheme.

P3 is a bulk microphysics scheme that uses a **single ice category** with
continuously predicted properties, rather than discrete categories like
cloud ice, snow, graupel, and hail. As ice particles grow and rime, their
properties evolve smoothly without artificial category conversions.

# Physical Concept

Traditional schemes force growing ice particles through discrete transitions:

    cloud ice → snow → graupel → hail

Each transition requires ad-hoc conversion parameters. P3 instead tracks:

- **Rime fraction** ``Fᶠ``: What fraction of mass is rime?
- **Rime density** ``ρᶠ``: How dense is the rime layer?
- **Liquid fraction** ``Fˡ``: Liquid water coating from partial melting

From these, particle characteristics (mass, fall speed, collection efficiency)
are diagnosed continuously.

# Two-Moment Ice

The scheme carries two prognostic moments for ice particles:
1. **Mass** (``qⁱ``): Total ice mass
2. **Number** (``nⁱ``): Ice particle number concentration

# Prognostic Variables

The scheme tracks 8 prognostic densities by default, and up to 11 with every option on:

| Variable | Description | Carried when |
|----------|-------------|--------------|
| ``ρqᶜˡ`` | Cloud liquid mass | always |
| ``ρqʳ``, ``ρnʳ`` | Rain mass and number | always |
| ``ρqⁱ``, ``ρnⁱ`` | Ice mass and number | always |
| ``ρqᶠ``, ``ρbᶠ`` | Rime mass and volume | always |
| ``ρqʷⁱ`` | Liquid water on ice | always |
| ``ρδqᵛ⁺ˡ`` | Prognostic vapor excess over liquid | `vapor_excess = PrognosticVaporExcess()` |
| ``ρnᶜˡ`` | Cloud droplet number | `aerosol` |
| ``ρnᵃ`` | Unactivated aerosol number | `aerosol`, with `prognostic` |

Optional fields are allocated and advected only when enabled.

# Keyword Arguments

- `thermodynamic_constants`: Source of shared phase and dry-air properties.
- `lookup_tables`: Path to a directory containing P3 lookup table files
  (default to the artifact `P3_lookup_tables` in `Artifacts.toml`).
- `minimum_mass_fraction`: Mass below which a species is treated as absent
  [kg/kg] (default 10⁻¹⁴)
- `minimum_number_per_unit_mass`: Number below which a population is treated as
  absent [kg⁻¹] (default 10⁻¹⁶)
- `cloud`: [`CloudDroplets`](@ref) holding the prescribed droplet number and the
  [`CloudShape`](@ref) every μᶜˡ diagnosis reads. `nothing` (default) uses
  `CloudDroplets(FT)`.
- `rain`: [`RainDrops`](@ref) skeleton holding the
  [`RainFallSpeed`](@ref) the startup quadrature integrates and the
  [`RainVentilation`](@ref) the evaporation and coupled-adjustment rates read.
  `nothing` (default) uses `RainDrops(FT)`. Its lookup fields are materialized by
  `read_lookup_tables`; every supplied parameter is preserved.
- `vapor_excess`: [`DiagnosticVaporExcess`](@ref) (default) diagnoses the vapor excess
  over liquid from the thermodynamic state; [`PrognosticVaporExcess`](@ref) carries
  ``ρδqᵛ⁺ˡ`` as a prognostic field. Ignored when `process_rates` is supplied.
- `liquid_fraction`: [`PrognosticLiquidFraction`](@ref) (default) tracks liquid water on
  ice; [`NoLiquidFraction`](@ref) routes that liquid to rain. Ignored when
  `process_rates` is supplied.
- `precipitation_boundary_condition`: Boundary condition for surface precipitation.
  `nothing` (default) is an open surface: the diagnosed fall speed is retained at the
  bottom face, so all sedimenting species leave the domain. `ImpenetrableBoundaryCondition()`
  zeroes the fall speed there instead, so precipitation accumulates in the lowest cell.
- `activation_vapor_sink`: How cloud, rain and droplet activation slow one another in the implicit
  relaxation of the liquid vapor exchange. `ProportionalActivationSink()`, the default with aerosol
  activation, is continuous where a channel starts to act, so that a trace of cloud, or a droplet
  number at the activated number, does not change the other rates by a finite amount.
  `UniformActivationSink()`, the default with prescribed droplet number and where the subgrid distribution
  enters activation (`processes = AllProcesses()` of `SubgridCondensation`), is the original form.
- `fastmath`: Compile the P3 tendency kernel in fast-math mode (`false` by default); see
  "Fast-math tendency kernel" below.
- `arithmetic`: Arithmetic of the P3 tendency kernel. `IEEEArithmetic()` (default) is IEEE-compliant;
  `ApproximateDivision()` uses the GPU's approximate Float32 division and leaves every other
  operation IEEE-compliant; see "Approximate division" below. `fastmath = true` selects
  `FastArithmetic()`.
- `negative_moisture_correction`: Repair of negative densities, applied at the top of
  `update_state!`. Defaults to `nothing`: P3's process tendencies are sign-preserving over
  each time-stepper stage, so with non-negative transport no repair is needed, and a repair
  that overwrites the prognostics between stages breaks multistage time integration.
  Pass `SpeciesBorrowing()` to borrow along the chain ``ρqʷⁱ ← ρqⁱ ← ρqʳ ← ρqᶜˡ ← ρqᵛ``,
  zero number and rime fields orphaned by a vanishing ice mass, and clamp negative number
  and rime densities; `SpeciesBorrowing(vertical_borrowing = VerticalBorrowing())`
  additionally redistributes leftover vapor deficits within each column. Without a repair,
  P3's process rates see zero-clamped values while the prognostic fields keep any negative
  mass that transport leaves.

# Cloud Droplet Activation

By default, cloud droplet concentration is prescribed by `cloud.number_concentration`.
Pass `aerosol = AerosolActivation(AerosolMode())` to predict droplet number from
aerosol activation. Set `prognostic=true` in [`AerosolActivation`](@ref) to also
track depletion of the unactivated aerosol reservoir, or `number_field=true` to prescribe
an aerosol number that varies in space.

# Condensation

The `condensation` keyword selects how cloud liquid condenses and evaporates. P3 always
condenses its own cloud liquid; a turbulence closure supplies at most statistics.

- `GridMeanCondensation()` (default): at ``ωˡ δqᵛ⁺ˡ``, with ``δqᵛ⁺ˡ = qᵛ - qᵛ⁺ˡ`` the grid-mean
  vapor excess over liquid.
- `SubgridCondensation(statistics)`: at ``ωˡ (δqᵛ⁺ˡ + Γ)``, the rate averaged over the subgrid
  distribution of the vapor excess that `supersaturation_statistics(statistics, ...)` supplies
  (for example `SubgridCondensation(PrescribedStatistics(σ))`);
  see [`SubgridCondensation`](@ref Breeze.Microphysics.PredictedParticleProperties.SubgridCondensation).

Here ``ωˡ = 4π Dᵛ Nᶜˡ r̄ / ξˡ`` is the phase relaxation rate of the cloud droplets
(`AtmosphereModels.phase_relaxation_rate`). With the default
`processes = CloudCondensationOnly()` of `SubgridCondensation`, rain, ice, activation and
collection keep their grid-mean form; with `processes = AllProcesses()` the distribution also
enters activation, the deposition nucleation of ice, autoconversion, accretion and the vapor exchange
of the dry ice (see
[`AllProcesses`](@ref Breeze.Microphysics.PredictedParticleProperties.AllProcesses)).

The `cloud_relaxation` keyword selects ``ωˡ``:

- `DiffusionalGrowthRelaxation()` (default): the size-dependent rate above.
- `CondensationTimescaleRelaxation()`: the fixed rate ``ωˡ = 1 / τ``, with
  ``τ`` = `cloud.condensation_timescale`; see
  [`CondensationTimescaleRelaxation`](@ref Breeze.Microphysics.PredictedParticleProperties.CondensationTimescaleRelaxation).

# Fast-math tendency kernel

`fastmath = true` compiles the P3 process-rate kernel with the GPU's fast-math mode:
approximate division, `pow`, `exp` and `log`, and Float32 subnormals flushed to zero. On an
H100 this made the P3 tendency kernel about 2.5× faster in a DCMIP2016 supercell with P3.
The results are not roundoff-equivalent to the default: tendencies differ by up to ~10⁻³ of
their maxima in active cells, and the sink limiters, which compare a drained reservoir against
`eps`, can respond differently where a rate exhausts a species. Only the P3 tendency kernel is
affected; the other kernels, and CPU or non-CUDA architectures, keep IEEE arithmetic.

# Approximate division

`arithmetic = ApproximateDivision()` evaluates the Float32 divisions of the P3 tendency kernel
with the GPU's approximate division, whose relative error is at most 1.4 × 10⁻⁷, and changes
nothing else: `pow`, `exp`, `log` and `sqrt` stay IEEE-compliant, nothing is reassociated, and
subnormals are kept. Division is where most of the fast-math speed-up comes from. The results
are not bitwise those of the default. Float64 models and CPU architectures are unaffected.

# Configuring the empirical warm-phase parameters

The cloud-width, rain fall-speed, and rain-ventilation fits are each owned by a small
parameter container that is visible from this constructor. Custom values are threaded
through the startup quadrature and every runtime kernel:

```jldoctest
using Breeze
using Breeze.Microphysics.PredictedParticleProperties:
    CloudDroplets, CloudShape,
    RainDrops, RainFallSpeed, RainVentilation

cloud = CloudDroplets(Float64;
    shape = CloudShape(Float64; maximum_shape_parameter = 12))

rain = RainDrops(Float64;
    fall_speed = RainFallSpeed(Float64; plateau_velocity = 9.5),
    ventilation = RainVentilation(Float64; reynolds_coefficient = 0.35))

p3 = P3Microphysics(Float64; cloud, rain)
p3.rain.ventilation

# output
RainVentilation(ℂᵛᵉⁿᵗ₁=0.78, ℂᵛᵉⁿᵗ₂=0.35)
```

# Example

```jldoctest
using Breeze

# The `P3_lookup_tables` artifact is lazy: Pkg downloads it on first use
microphysics = PredictedParticlePropertiesMicrophysics()

# output
PredictedParticlePropertiesMicrophysics
├── ρʷ: 1000.0 kg/m³
├── qmin: 1.0e-14 kg/kg
├── ice: IceParticles
├── rain: RainDrops
├── cloud: CloudDroplets
├── process_rates: ProcessRate
├── negative_moisture_correction: nothing (no repair)
├── aerosol: nothing (prescribed droplet number)
└── warm_rain_scheme: KhairoutdinovKogan2000
```

# References

This implementation follows P3 v5.5 from the
[P3-microphysics repository](https://github.com/P3-microphysics/P3-microphysics).

Key papers describing P3:
- [Morrison and Milbrandt (2015a)](@cite Morrison2015parameterization): Original scheme
- [Milbrandt et al. (2025)](@cite MilbrandtEtAl2025liquidfraction): Predicted liquid fraction

See also the [P3 documentation](@ref p3_overview) for detailed physics.
"""
function PredictedParticlePropertiesMicrophysics(FT::DataType = Oceananigans.defaults.FloatType;
                                                 lookup_tables = artifact"P3_lookup_tables",
                                                 thermodynamic_constants = ThermodynamicConstants(FT),
                                                 minimum_mass_fraction = 1e-14,
                                                 minimum_number_per_unit_mass = 1e-16,
                                                 precipitation_boundary_condition = nothing,
                                                 negative_moisture_correction = nothing,
                                                 aerosol = nothing,
                                                 cloud = nothing,
                                                 rain = nothing,
                                                 process_rates = nothing,
                                                 vapor_excess = DiagnosticVaporExcess(),
                                                 liquid_fraction = PrognosticLiquidFraction(),
                                                 warm_rain_scheme = KhairoutdinovKogan2000(),
                                                 condensation = GridMeanCondensation(),
                                                 cloud_relaxation = DiffusionalGrowthRelaxation(),
                                                 activation_vapor_sink = default_activation_vapor_sink(aerosol, condensation),
                                                 fastmath = false,
                                                 arithmetic = fastmath ? FastArithmetic() : IEEEArithmetic())
    condensation = validate_p3_condensation(condensation)
    cloud_relaxation = validate_p3_cloud_relaxation(cloud_relaxation)
    if isnothing(process_rates)
        process_rates = ProcessRate(FT; thermodynamic_constants,
                                    vapor_excess, liquid_fraction)
    end
    return read_lookup_tables(lookup_tables; FT,
                              thermodynamic_constants,
                              minimum_mass_fraction, minimum_number_per_unit_mass,
                              precipitation_boundary_condition,
                              negative_moisture_correction,
                              aerosol, cloud, rain, process_rates, warm_rain_scheme, condensation,
                              cloud_relaxation,
                              conditioning = P3Conditioning(; activation_vapor_sink),
                              arithmetic)
end

# Shorthand alias
const P3Microphysics = PredictedParticlePropertiesMicrophysics

Base.summary(::PredictedParticlePropertiesMicrophysics) = "PredictedParticlePropertiesMicrophysics"

function Base.show(io::IO, p3::PredictedParticlePropertiesMicrophysics)
    print(io, summary(p3), '\n')
    p3.arithmetic isa FastArithmetic && print(io, "├── arithmetic: fast-math tendency kernel\n")
    p3.arithmetic isa ApproximateDivision && print(io, "├── arithmetic: approximate division in the tendency kernel\n")
    print(io, "├── ρʷ: ", p3.process_rates.liquid_water_density, " kg/m³\n")
    print(io, "├── qmin: ", p3.minimum_mass_fraction, " kg/kg\n")
    print(io, "├── ice: ", summary(p3.ice), "\n")
    print(io, "├── rain: ", summary(p3.rain), "\n")
    print(io, "├── cloud: ", summary(p3.cloud), "\n")
    print(io, "├── process_rates: ", summary(p3.process_rates), "\n")
    print(io, "├── negative_moisture_correction: ",
          isnothing(p3.negative_moisture_correction) ? "nothing (no repair)" :
          summary(p3.negative_moisture_correction), "\n")
    print(io, "├── aerosol: ", isnothing(p3.aerosol) ? "nothing (prescribed droplet number)" : summary(p3.aerosol), "\n")
    print(io, "└── warm_rain_scheme: ", summary(p3.warm_rain_scheme))
end

# Note: prognostic_field_names is implemented in p3_microphysical_state.jl to extend
# AtmosphereModels.prognostic_field_names

# The condensate of the water a subgrid distribution distributes with P3 (vapor and cloud liquid) is its cloud liquid,
# which P3 relaxes toward saturation over liquid; P3's ice and rain are not distributed
@inline Diagnostics.condensate_phase_equilibrium(::PredictedParticlePropertiesMicrophysics) = WarmPhaseEquilibrium()

# Note: prognostic_field_names is implemented in p3_microphysical_state.jl to extend
# AtmosphereModels.prognostic_field_names
