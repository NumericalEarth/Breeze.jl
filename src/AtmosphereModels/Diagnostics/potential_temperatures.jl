using Breeze.Thermodynamics:
    Thermodynamics,
    vapor_gas_constant,
    dry_air_gas_constant,
    liquid_latent_heat

#####
##### Potential temperatures (mixture, virtual, liquid-ice, equivalent, and stability-equivalent)
#####

# Plain (mixture) potential temperature flavors (θ = T / Π)
abstract type AbstractPlainFlavor end
struct SpecificPlain <: AbstractPlainFlavor end
struct PlainDensity <: AbstractPlainFlavor end

# Virtual potential temperature flavors
abstract type AbstractVirtualFlavor end
struct SpecificVirtual <: AbstractVirtualFlavor end
struct VirtualDensity <: AbstractVirtualFlavor end

# Liquid-ice potential temperature flavors
abstract type AbstractLiquidIceFlavor end
struct SpecificLiquidIce{E} <: AbstractLiquidIceFlavor
    exner_exponent :: E # Exner exponent that defines θˡⁱ
end

struct LiquidIceDensity{E} <: AbstractLiquidIceFlavor
    exner_exponent :: E
end

# Equivalent potential temperature flavors
abstract type AbstractEquivalentFlavor end
struct SpecificEquivalent <: AbstractEquivalentFlavor end
struct EquivalentDensity <: AbstractEquivalentFlavor end

# Stability-equivalent potential temperature flavors (θᵇ)
# This is a subtype of AbstractEquivalentFlavor because the computation builds on θᵉ
abstract type AbstractStabilityEquivalentFlavor <: AbstractEquivalentFlavor end
struct SpecificStabilityEquivalent <: AbstractStabilityEquivalentFlavor end
struct StabilityEquivalentDensity <: AbstractStabilityEquivalentFlavor end

const SpecificPotentialTemperatureType = Union{
    SpecificPlain,
    SpecificVirtual,
    SpecificLiquidIce,
    SpecificEquivalent,
    SpecificStabilityEquivalent
}

const PotentialTemperatureDensityType = Union{
    PlainDensity,
    VirtualDensity,
    LiquidIceDensity,
    EquivalentDensity,
    StabilityEquivalentDensity
}

#####
##### Kernel function for potential temperature diagnostics
#####
##### The kernel function stores the three fields needed for computing potential temperature:
##### - pressure: the pressure field used in the Exner function
##### - density: the total density, used for moisture fractions and density-weighted outputs
##### - standard_pressure: the reference pressure for potential temperature (typically 10⁵ Pa)
#####
##### For anelastic dynamics, these come from the reference state (pᵣ, ρᵣ, pˢᵗ).
##### For compressible dynamics, these are the actual pressure and density fields.
#####

struct MoistPotentialTemperatureKernelFunction{F, P, D, FT, μ, M, MF, TMP, TH}
    flavor :: F
    pressure :: P
    density :: D
    standard_pressure :: FT
    microphysics :: μ
    microphysical_fields :: M
    specific_prognostic_moisture :: MF
    temperature :: TMP
    thermodynamic_constants :: TH
end

Adapt.adapt_structure(to, k::MoistPotentialTemperatureKernelFunction) =
    MoistPotentialTemperatureKernelFunction(adapt(to, k.flavor),
                                            adapt(to, k.pressure),
                                            adapt(to, k.density),
                                            k.standard_pressure,
                                            adapt(to, k.microphysics),
                                            adapt(to, k.microphysical_fields),
                                            adapt(to, k.specific_prognostic_moisture),
                                            adapt(to, k.temperature),
                                            adapt(to, k.thermodynamic_constants))

@regional MoistPotentialTemperatureKernelFunction

@inline function virtual_potential_temperature(T, p, pˢᵗ, q, constants)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    Πᵈ = (p / pˢᵗ)^(Rᵈ / cᵖᵈ)
    δᵛᵈ = Rᵛ / Rᵈ - 1
    return (T / Πᵈ) * (1 + δᵛᵈ * q.vapor - q.liquid - q.ice)
end

# Type aliases for the user interface
const C = Center

const PotentialTemperature = KernelFunctionOperation{C, C, C, <:Any, <:Any,
    <:MoistPotentialTemperatureKernelFunction{<:AbstractPlainFlavor}}

const VirtualPotentialTemperature = KernelFunctionOperation{C, C, C, <:Any, <:Any,
    <:MoistPotentialTemperatureKernelFunction{<:AbstractVirtualFlavor}}

const LiquidIcePotentialTemperature = KernelFunctionOperation{C, C, C, <:Any, <:Any,
    <:MoistPotentialTemperatureKernelFunction{<:AbstractLiquidIceFlavor}}

const EquivalentPotentialTemperature = KernelFunctionOperation{C, C, C, <:Any, <:Any,
    <:MoistPotentialTemperatureKernelFunction{<:AbstractEquivalentFlavor}}

const StabilityEquivalentPotentialTemperature = KernelFunctionOperation{C, C, C, <:Any, <:Any,
    <:MoistPotentialTemperatureKernelFunction{<:AbstractStabilityEquivalentFlavor}}

#####
##### Dynamics interface for potential temperature diagnostics
#####
##### Extract pressure, density, and standard_pressure from the dynamics.
##### For anelastic dynamics, use the reference state.
##### For compressible dynamics (defined in CompressibleEquations module), use actual fields.
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the pressure field used for computing potential temperature.
For anelastic dynamics, this is the reference pressure.
"""
dynamics_pressure_for_potential_temperature(dynamics) = dynamics.reference_state.pressure

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the standard pressure for potential temperature calculations.
"""
dynamics_standard_pressure(dynamics) = dynamics.reference_state.standard_pressure

# Note: CompressibleDynamics methods are defined in CompressibleEquations/compressible_dynamics.jl
# since CompressibleEquations is loaded after AtmosphereModels

"""
    PotentialTemperature(model, flavor=:specific)

Return a `KernelFunctionOperation` representing the (mixture) potential temperature ``θ``.

The potential temperature is defined as the temperature a parcel would have if
adiabatically brought to a reference pressure ``p₀``:

```math
θ = \\frac{T}{Π}
```

where ``T`` is temperature and ``Π = (p/p₀)^{Rᵐ/cᵖᵐ}`` is the mixture Exner function,
computed using the moist air gas constant ``Rᵐ`` and heat capacity ``cᵖᵐ``.

# Arguments

- `model`: An `AtmosphereModel` instance.
- `flavor`: Either `:specific` (default) to return ``θ``, or `:density` to return ``ρ θ``.

# Examples

```jldoctest
using Breeze

grid = RectilinearGrid(size=(1, 1, 8), extent=(1, 1, 1e3))
model = AtmosphereModel(grid)
set!(model, θ=300, qᵗ=0.01)

θ = PotentialTemperature(model)
Field(θ)

# output
1×1×8 Field{Center, Center, Center} on RectilinearGrid on CPU
├── grid: 1×1×8 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 1×1×3 halo
├── boundary conditions: FieldBoundaryConditions
│   └── west: Periodic, east: Periodic, south: Periodic, north: Periodic, bottom: ZeroFlux, top: ZeroFlux, immersed: Nothing
├── operand: KernelFunctionOperation at (Center, Center, Center)
├── status: time=0.0
└── data: 3×3×14 StaticStridesOffsetArray(::Array{Float64, 3}, 0:2, 0:2, -2:11) with eltype Float64 with indices 0:2×0:2×-2:11
    └── max=300.0, min=300.0, mean=300.0
```
"""
function PotentialTemperature(model::AtmosphereModel, flavor_symbol=:specific)

    flavor = if flavor_symbol === :specific
        SpecificPlain()
    elseif flavor_symbol === :density
        PlainDensity()
    else
        msg = "`flavor` must be :specific or :density, received :$flavor_symbol"
        throw(ArgumentError(msg))
    end

    p = dynamics_pressure_for_potential_temperature(model.dynamics)
    ρ = total_density(model.dynamics)
    pˢᵗ = dynamics_standard_pressure(model.dynamics)

    func = MoistPotentialTemperatureKernelFunction(flavor,
                                                   p, ρ, pˢᵗ,
                                                   model.microphysics,
                                                   model.microphysical_fields,
                                                   specific_prognostic_moisture(model),
                                                   model.temperature,
                                                   model.thermodynamic_constants)

    return KernelFunctionOperation{Center, Center, Center}(func, model.grid)
end

"""
    VirtualPotentialTemperature(model, flavor=:specific)

Return a `KernelFunctionOperation` representing virtual potential temperature ``θᵛ``.

Virtual potential temperature is the temperature that dry air would need to have
in order to have the same density as moist air at the same pressure. To define virtual
potential temperature, we first note the definition of virtual _temperature_:

```math
Tᵛ = T \\left( 1 + δᵛ qᵛ - qˡ - qⁱ \\right)
```

where ``δᵛ ≡ Rᵛ / Rᵈ - 1``. This follows from the ideal gas law for a mixture,
``p = ρ Rᵐ T``, the mixture gas constant
``Rᵐ = qᵈ Rᵈ + qᵛ Rᵛ = Rᵈ \\left( 1 + δᵛ qᵛ - qˡ - qⁱ \\right)``,
and the definition of virtual temperature, ``p = ρ Rᵈ Tᵛ``, which leads to

```math
Tᵛ = T \\frac{Rᵐ}{Rᵈ} = T \\left( 1 + δᵛ qᵛ - qˡ - qⁱ \\right)
```

The virtual potential temperature is defined analogously,

```math
θᵛ = T \\left( \\frac{pˢᵗ}{p} \\right)^{Rᵈ/cᵖᵈ} \\left( 1 + δᵛ qᵛ - qˡ - qⁱ \\right) .
```

Note that ``Rᵛ / Rᵈ ≈ 1.608`` for water vapor and a dry air mixture typical to Earth's
atmosphere, and that ``δᵛ ≈ 0.608``.

```jldoctest
using Breeze

grid = RectilinearGrid(size=(1, 1, 8), extent=(1, 1, 1e3))
model = AtmosphereModel(grid)
set!(model, θ=300, qᵗ=0.01)

θᵛ = VirtualPotentialTemperature(model)
Field(θᵛ)

# output
1×1×8 Field{Center, Center, Center} on RectilinearGrid on CPU
├── grid: 1×1×8 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 1×1×3 halo
├── boundary conditions: FieldBoundaryConditions
│   └── west: Periodic, east: Periodic, south: Periodic, north: Periodic, bottom: ZeroFlux, top: ZeroFlux, immersed: Nothing
├── operand: KernelFunctionOperation at (Center, Center, Center)
├── status: time=0.0
└── data: 3×3×14 StaticStridesOffsetArray(::Array{Float64, 3}, 0:2, 0:2, -2:11) with eltype Float64 with indices 0:2×0:2×-2:11
    └── max=301.82, min=301.8, mean=301.81
```
"""
function VirtualPotentialTemperature(model::AtmosphereModel, flavor_symbol=:specific)

    flavor = if flavor_symbol === :specific
        SpecificVirtual()
    elseif flavor_symbol === :density
        VirtualDensity()
    else
        msg = "`flavor` must be :specific or :density, received :$flavor_symbol"
        throw(ArgumentError(msg))
    end

    p = dynamics_pressure_for_potential_temperature(model.dynamics)
    ρ = total_density(model.dynamics)
    pˢᵗ = dynamics_standard_pressure(model.dynamics)

    func = MoistPotentialTemperatureKernelFunction(flavor,
                                                   p, ρ, pˢᵗ,
                                                   model.microphysics,
                                                   model.microphysical_fields,
                                                   specific_prognostic_moisture(model),
                                                   model.temperature,
                                                   model.thermodynamic_constants)

    return KernelFunctionOperation{Center, Center, Center}(func, model.grid)
end

"""
    LiquidIcePotentialTemperature(model, flavor=:specific)

Return a `KernelFunctionOperation` representing liquid-ice potential temperature ``θˡⁱ``.

Liquid-ice potential temperature is invariant under phase changes at fixed pressure and
total water, and accounts for the latent heat associated with liquid water and ice:

```math
θˡⁱ = \\frac{cᵖᵐ T - ℒˡ₀ qˡ - ℒⁱ₀ qⁱ}{ĉᵖ Π}
```

where ``ĉᵖ = qᵈ cᵖᵈ + qᵗ cᵖᵛ`` is the vapor-equivalent heat capacity, ``ℒˡ₀`` and ``ℒⁱ₀`` are the
latent heats extrapolated to absolute zero, ``qˡ``, ``qⁱ`` are the liquid and ice mass fractions,
and ``Π`` is the Exner function with the exponent of `model.formulation` (see
[`Breeze.PotentialTemperatureFormulations.LiquidIcePotentialTemperatureFormulation`](@ref)). This is the variable that
`LiquidIcePotentialTemperatureFormulation` evolves.

# Arguments

- `model`: An `AtmosphereModel` instance.
- `flavor`: Either `:specific` (default) to return ``θˡⁱ``, or `:density` to return ``ρ θˡⁱ``.

# Examples

```jldoctest
using Breeze

grid = RectilinearGrid(size=(1, 1, 8), extent=(1, 1, 1e3))
model = AtmosphereModel(grid)
set!(model, θ=300, qᵗ=0.01)

θˡⁱ = LiquidIcePotentialTemperature(model)
Field(θˡⁱ)

# output
1×1×8 Field{Center, Center, Center} on RectilinearGrid on CPU
├── grid: 1×1×8 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 1×1×3 halo
├── boundary conditions: FieldBoundaryConditions
│   └── west: Periodic, east: Periodic, south: Periodic, north: Periodic, bottom: ZeroFlux, top: ZeroFlux, immersed: Nothing
├── operand: KernelFunctionOperation at (Center, Center, Center)
├── status: time=0.0
└── data: 3×3×14 StaticStridesOffsetArray(::Array{Float64, 3}, 0:2, 0:2, -2:11) with eltype Float64 with indices 0:2×0:2×-2:11
    └── max=300.0, min=300.0, mean=300.0
```
"""
function LiquidIcePotentialTemperature(model::AtmosphereModel, flavor_symbol=:specific)

    κ̂ = liquid_ice_exner_exponent(model.formulation)

    flavor = if flavor_symbol === :specific
        SpecificLiquidIce(κ̂)
    elseif flavor_symbol === :density
        LiquidIceDensity(κ̂)
    else
        msg = "`flavor` must be :specific or :density, received :$flavor_symbol"
        throw(ArgumentError(msg))
    end

    p = dynamics_pressure_for_potential_temperature(model.dynamics)
    ρ = total_density(model.dynamics)
    pˢᵗ = dynamics_standard_pressure(model.dynamics)

    func = MoistPotentialTemperatureKernelFunction(flavor,
                                                   p, ρ, pˢᵗ,
                                                   model.microphysics,
                                                   model.microphysical_fields,
                                                   specific_prognostic_moisture(model),
                                                   model.temperature,
                                                   model.thermodynamic_constants)

    return KernelFunctionOperation{Center, Center, Center}(func, model.grid)
end

"""
    EquivalentPotentialTemperature(model, flavor=:specific)

Return a `KernelFunctionOperation` representing equivalent potential temperature ``θᵉ``.

Equivalent potential temperature is conserved during reversible moist adiabatic processes
(including condensation and evaporation) and is useful for identifying air masses
and tracking convective processes. We use equation 4.5.11 by [Emanuel1994](@cite Emanuel1994),
written with mass fractions instead of mixing ratios:

```math
θᵉ = T \\left(\\frac{pˢᵗ}{pᵈ}\\right)^{qᵈ Rᵈ / cᵖᵗ} ℋ^{- qᵛ Rᵛ / cᵖᵗ} \\exp\\left(\\frac{ℒˡ qᵛ}{cᵖᵗ T}\\right) ,
\\qquad cᵖᵗ = qᵈ cᵖᵈ + qᵗ cˡ ,
```

where ``pᵈ = p - pᵛ`` is the partial pressure of dry air, ``qᵈ`` is the dry air mass fraction,
``qᵛ`` is the vapor mass fraction, ``qᵗ`` is the total moisture mass fraction,
``ℋ = pᵛ / pᵛ⁺`` is the relative humidity over a planar liquid surface,
``ℒˡ(T)`` is the latent heat of vaporization at temperature ``T``,
``cᵖᵈ`` is the heat capacity of dry air and ``cˡ`` is the heat capacity of liquid water.
Emanuel's mixing ratio form follows on dividing the numerator and denominator of each exponent by ``qᵈ``.
The heat capacity ``cᵖᵗ`` counts all water as liquid, so that it does not change when water changes phase.
Ice is not treated separately: any ice counts as liquid in ``cᵖᵗ``.

# Arguments

- `model`: An `AtmosphereModel` instance.
- `flavor`: Either `:specific` (default) to return ``θᵉ``, or `:density` to return ``ρ θᵉ``.

# Examples

```jldoctest
using Breeze

grid = RectilinearGrid(size=(1, 1, 8), extent=(1, 1, 1e3))
model = AtmosphereModel(grid)
set!(model, θ=300, qᵗ=0.01)

θᵉ = EquivalentPotentialTemperature(model)
Field(θᵉ)

# output
1×1×8 Field{Center, Center, Center} on RectilinearGrid on CPU
├── grid: 1×1×8 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 1×1×3 halo
├── boundary conditions: FieldBoundaryConditions
│   └── west: Periodic, east: Periodic, south: Periodic, north: Periodic, bottom: ZeroFlux, top: ZeroFlux, immersed: Nothing
├── operand: KernelFunctionOperation at (Center, Center, Center)
├── status: time=0.0
└── data: 3×3×14 StaticStridesOffsetArray(::Array{Float64, 3}, 0:2, 0:2, -2:11) with eltype Float64 with indices 0:2×0:2×-2:11
    └── max=327.052, min=327.052, mean=327.052
```

# References

* Emanuel, K. A. (1994). Atmospheric Convection. Oxford University Press.
"""
function EquivalentPotentialTemperature(model::AtmosphereModel, flavor_symbol=:specific)

    flavor = if flavor_symbol === :specific
        SpecificEquivalent()
    elseif flavor_symbol === :density
        EquivalentDensity()
    else
        msg = "`flavor` must be :specific or :density, received :$flavor_symbol"
        throw(ArgumentError(msg))
    end

    p = dynamics_pressure_for_potential_temperature(model.dynamics)
    ρ = total_density(model.dynamics)
    pˢᵗ = dynamics_standard_pressure(model.dynamics)

    func = MoistPotentialTemperatureKernelFunction(flavor,
                                                   p, ρ, pˢᵗ,
                                                   model.microphysics,
                                                   model.microphysical_fields,
                                                   specific_prognostic_moisture(model),
                                                   model.temperature,
                                                   model.thermodynamic_constants)

    return KernelFunctionOperation{Center, Center, Center}(func, model.grid)
end

"""
    StabilityEquivalentPotentialTemperature(model, flavor=:specific)

Return a `KernelFunctionOperation` representing stability-equivalent potential temperature ``θᵇ``.

Stability-equivalent potential temperature is a moist-conservative variable suitable for
computing the moist Brunt-Väisälä frequency. It follows from the derivation in the paper
by [Durran and Klemp (1982)](@cite DurranKlemp1982), who show that the moist Brunt-Väisälä
frequency ``Nᵐ`` is correctly expressed in terms of the vertical gradient of a
moist-conservative variable.

Following equation (17) by [Durran and Klemp (1982)](@cite DurranKlemp1982), ``θᵇ`` is the
temperature whose dry-air entropy ``cᵖᵈ \\log θᵇ`` equals the reversible moist entropy per unit
mass of dry air:

```math
θᵇ = Tᵣ \\left( \\frac{θᵉ}{Tᵣ} \\right)^{cᵖᵗ / (qᵈ cᵖᵈ)} ,
\\qquad cᵖᵗ = qᵈ cᵖᵈ + qᵗ cˡ ,
```

where ``θᵉ`` is the [`EquivalentPotentialTemperature`](@ref), ``Tᵣ`` is the energy reference temperature,
``qᵈ`` is the dry air mass fraction, ``qᵗ`` is the total moisture mass fraction,
``cᵖᵈ`` is the heat capacity of dry air, and ``cˡ`` is the heat capacity of liquid water.
This is the same as ``θᵉ_d (T / Tᵣ)^{cˡ qᵗ / (qᵈ cᵖᵈ)}``, the form of Durran and Klemp (1982),
where ``θᵉ_d`` is ``θᵉ`` with ``cᵖᵗ / qᵈ`` replaced by ``cᵖᵈ`` in its three exponents.

Since ``θᵉ`` and ``qᵗ`` are both conserved along reversible moist adiabats, so is ``θᵇ``.

# Arguments

- `model`: An `AtmosphereModel` instance.
- `flavor`: Either `:specific` (default) to return ``θᵇ``, or `:density` to return ``ρ θᵇ``.

# Examples

```jldoctest
using Breeze

grid = RectilinearGrid(size=(1, 1, 8), extent=(1, 1, 1e3))
model = AtmosphereModel(grid)
set!(model, θ=300, qᵗ=0.01)

θᵇ = StabilityEquivalentPotentialTemperature(model)
Field(θᵇ)

# output
1×1×8 Field{Center, Center, Center} on RectilinearGrid on CPU
├── grid: 1×1×8 RectilinearGrid{Float64, Periodic, Periodic, Bounded} on CPU with 1×1×3 halo
├── boundary conditions: FieldBoundaryConditions
│   └── west: Periodic, east: Periodic, south: Periodic, north: Periodic, bottom: ZeroFlux, top: ZeroFlux, immersed: Nothing
├── operand: KernelFunctionOperation at (Center, Center, Center)
├── status: time=0.0
└── data: 3×3×14 StaticStridesOffsetArray(::Array{Float64, 3}, 0:2, 0:2, -2:11) with eltype Float64 with indices 0:2×0:2×-2:11
    └── max=329.536, min=329.536, mean=329.536
```

# References

* Durran, D. R. and Klemp, J. B. (1982). On the effects of moisture on the Brunt-Väisälä frequency.
    Journal of the Atmospheric Sciences 39, 2152–2158.
"""
function StabilityEquivalentPotentialTemperature(model::AtmosphereModel, flavor_symbol=:specific)

    flavor = if flavor_symbol === :specific
        SpecificStabilityEquivalent()
    elseif flavor_symbol === :density
        StabilityEquivalentDensity()
    else
        msg = "`flavor` must be :specific or :density, received :$flavor_symbol"
        throw(ArgumentError(msg))
    end

    p = dynamics_pressure_for_potential_temperature(model.dynamics)
    ρ = total_density(model.dynamics)
    pˢᵗ = dynamics_standard_pressure(model.dynamics)

    func = MoistPotentialTemperatureKernelFunction(flavor,
                                                   p, ρ, pˢᵗ,
                                                   model.microphysics,
                                                   model.microphysical_fields,
                                                   specific_prognostic_moisture(model),
                                                   model.temperature,
                                                   model.thermodynamic_constants)

    return KernelFunctionOperation{Center, Center, Center}(func, model.grid)
end

#####
##### Unified kernel function
#####

@inline liquid_ice_potential_temperature(flavor::AbstractLiquidIceFlavor, T, p, pˢᵗ, q, constants) =
    Thermodynamics.potential_temperature_from_temperature(T, p, pˢᵗ, constants, q, flavor.exner_exponent)

# Heat capacity of dry air plus total water held as liquid, ``cᵖᵗ = qᵈ cᵖᵈ + qᵗ cˡ``.
# Unlike ``cᵖᵐ``, it does not change when water changes phase.
@inline function equivalent_heat_capacity(q, constants)
    qᵈ = Thermodynamics.dry_air_mass_fraction(q)
    qᵗ = Thermodynamics.total_specific_moisture(q)
    cᵖᵈ = constants.dry_air.heat_capacity
    cˡ = constants.liquid.heat_capacity
    return qᵈ * cᵖᵈ + qᵗ * cˡ
end

# Equation 4.5.11 in Emanuel (1994), written with mass fractions instead of mixing ratios.
@inline function equivalent_potential_temperature(T, p, pˢᵗ, q, constants)
    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    qᵈ = Thermodynamics.dry_air_mass_fraction(q)
    qᵛ = q.vapor
    cᵖᵗ = equivalent_heat_capacity(q, constants)

    # Partial pressures of vapor and dry air
    ρ = Thermodynamics.density(T, p, q, constants)
    pᵛ = Thermodynamics.vapor_pressure(T, ρ, qᵛ, constants)
    pᵈ = p - pᵛ

    # Relative humidity over liquid and latent heat of vaporization at temperature T
    ℋ = pᵛ / saturation_vapor_pressure(T, constants, PlanarLiquidSurface())
    ℒˡ = liquid_latent_heat(T, constants)

    return T * (pˢᵗ / pᵈ)^(qᵈ * Rᵈ / cᵖᵗ) * ℋ^(- qᵛ * Rᵛ / cᵖᵗ) * exp(ℒˡ * qᵛ / (cᵖᵗ * T))
end

# θᵇ = Tᵣ (θᵉ / Tᵣ)^(cᵖᵗ / qᵈ cᵖᵈ), which is θᵉ (T / Tᵣ)^(cˡ rᵗ / cᵖᵈ) of Durran and Klemp (1982)
# when θᵉ is defined with the dry-air heat capacity cᵖᵈ in place of cᵖᵗ / qᵈ.
@inline function stability_equivalent_potential_temperature(T, p, pˢᵗ, q, constants)
    θᵉ = equivalent_potential_temperature(T, p, pˢᵗ, q, constants)
    Tᵣ = constants.energy_reference_temperature
    qᵈ = Thermodynamics.dry_air_mass_fraction(q)
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵗ = equivalent_heat_capacity(q, constants)
    return Tᵣ * (θᵉ / Tᵣ)^(cᵖᵗ / (qᵈ * cᵖᵈ))
end

function (d::MoistPotentialTemperatureKernelFunction)(i, j, k, grid)
    @inbounds begin
        p = d.pressure[i, j, k]
        ρ = d.density[i, j, k]
        qᵛᵉ = d.specific_prognostic_moisture[i, j, k]
        pˢᵗ = d.standard_pressure
        T = d.temperature[i, j, k]
    end

    constants = d.thermodynamic_constants
    q = grid_moisture_fractions(i, j, k, grid, d.microphysics, ρ, qᵛᵉ, d.microphysical_fields)

    θ★ = if d.flavor isa AbstractPlainFlavor
        Rᵐ = mixture_gas_constant(q, constants)
        cᵖᵐ = mixture_heat_capacity(q, constants)
        T / (p / pˢᵗ)^(Rᵐ / cᵖᵐ)

    elseif d.flavor isa AbstractLiquidIceFlavor
        # Liquid-ice potential temperature, as LiquidIcePotentialTemperatureFormulation defines it
        liquid_ice_potential_temperature(d.flavor, T, p, pˢᵗ, q, constants)

    elseif d.flavor isa AbstractVirtualFlavor
        # Virtual potential temperature
        virtual_potential_temperature(T, p, pˢᵗ, q, constants)

    elseif d.flavor isa AbstractStabilityEquivalentFlavor
        stability_equivalent_potential_temperature(T, p, pˢᵗ, q, constants)

    elseif d.flavor isa AbstractEquivalentFlavor
        equivalent_potential_temperature(T, p, pˢᵗ, q, constants)
    end

    # Return specific or density-weighted value
    if d.flavor isa SpecificPotentialTemperatureType
        return θ★
    elseif d.flavor isa PotentialTemperatureDensityType
        return ρ * θ★
    end
end
