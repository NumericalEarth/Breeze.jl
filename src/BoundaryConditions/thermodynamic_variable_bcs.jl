#####
##### Boundary condition wrappers for thermodynamic variable conversions
#####
##### These functions allow users to specify boundary conditions in terms of one
##### thermodynamic variable (e.g., energy flux) and have them automatically converted
##### to the equivalent BC for another variable (e.g., potential temperature flux).
#####

#####
##### EnergyFluxBoundaryConditionFunction: converts energy flux → potential temperature flux
##### Used when: user specifies ρE BCs but prognostic variable is ρθ
#####

"""
    EnergyFluxBoundaryConditionFunction

A wrapper for boundary conditions that converts energy flux to potential temperature flux.

When using `LiquidIcePotentialTemperatureFormulation`, the prognostic thermodynamic variable
is ``ρθ`` (potential temperature density). This wrapper allows users to specify energy fluxes
(e.g., sensible heat flux in W/m²) which are converted to potential temperature fluxes by
dividing by the vapor-equivalent heat capacity ``ĉᵖ`` and the Exner function ``Π``.

The relationship is:
```math
Jᶿ = (ρᵈ / ρ) 𝒬ᵀ / (ĉᵖ Π)
```

where ``𝒬ᵀ`` is the energy flux, ``Jᶿ`` is the flux of ``ρθ = ρᵈ θ``, and ``ρᵈ / ρ`` (unity for
anelastic dynamics) converts a change of enthalpy per unit total mass into one carried by the dry air. At fixed moisture
and pressure ``ĉᵖ Π θˡⁱ = cᵖᵐ T - ℒˡ₀ qˡ - ℒⁱ₀ qⁱ`` gives ``ĉᵖ Π δθ = cᵖᵐ δT``, so an enthalpy
input ``𝒬ᵀ = ρ cᵖᵐ \\overline{w'T'}`` reaches ``θ`` as ``Jᶿ = 𝒬ᵀ / (ĉᵖ Π)``. The condensate term
cancels, so the conversion holds saturated as well as dry. This is the same conversion the ``ρE``
interior forcing and the radiative flux divergence apply. In the same spirit,
[`BulkSensibleHeatFlux`](@ref) refers its wall temperature to ``θ``, though at the wall pressure
rather than the pressure of the adjacent cell.

The heat capacity and Exner function use moisture fractions from the microphysics scheme and the
Exner exponent of the formulation (`exner_exponent`).
"""
struct EnergyFluxBoundaryConditionFunction{C, S, M, TC, D, P, E}
    condition :: C
    side :: S
    microphysics :: M
    thermodynamic_constants :: TC
    density :: D
    standard_pressure :: P
    exner_exponent :: E
end

EnergyFluxBoundaryConditionFunction(condition, side, microphysics, thermodynamic_constants, density, standard_pressure) =
    EnergyFluxBoundaryConditionFunction(condition, side, microphysics, thermodynamic_constants, density, standard_pressure,
                                        VaporEquivalentExponent())

function Adapt.adapt_structure(to, ef::EnergyFluxBoundaryConditionFunction)
    return EnergyFluxBoundaryConditionFunction(Adapt.adapt(to, ef.condition),
                                               Adapt.adapt(to, ef.side),
                                               Adapt.adapt(to, ef.microphysics),
                                               Adapt.adapt(to, ef.thermodynamic_constants),
                                               Adapt.adapt(to, ef.density),
                                               Adapt.adapt(to, ef.standard_pressure),
                                               ef.exner_exponent)
end

function Base.summary(ef::EnergyFluxBoundaryConditionFunction)
    cond = ef.condition
    cond_str = cond isa Number ? string(cond) : summary(cond)
    return string("EnergyFluxBoundaryConditionFunction(", cond_str, ")")
end


#####
##### StaticEnergyFluxBoundaryConditionFunction: converts energy flux → static energy density flux
##### Used when: user specifies ρE BCs but prognostic variable is ρs
#####

# Converts an energy flux to a flux of ρs = ρᵈ s for `StaticEnergyFormulation`. Static energy is per unit
# mass, so an enthalpy flux 𝒬ᵀ changes s at -(1/ρ) ∇⋅𝒬ᵀ and ρs at Jˢ = (ρᵈ / ρ) 𝒬ᵀ, as for the interior
# heating. ρᵈ = ρ on anelastic dynamics, where the conversion is the identity.
struct StaticEnergyFluxBoundaryConditionFunction{C, S, D}
    condition :: C
    side :: S
    density :: D
end

Adapt.adapt_structure(to, sf::StaticEnergyFluxBoundaryConditionFunction) =
    StaticEnergyFluxBoundaryConditionFunction(Adapt.adapt(to, sf.condition),
                                              Adapt.adapt(to, sf.side),
                                              Adapt.adapt(to, sf.density))

function Base.summary(sf::StaticEnergyFluxBoundaryConditionFunction)
    cond = sf.condition
    cond_str = cond isa Number ? string(cond) : summary(cond)
    return string("StaticEnergyFluxBoundaryConditionFunction(", cond_str, ")")
end

StaticEnergyFluxBoundaryCondition(flux) =
    BoundaryCondition(Flux(), StaticEnergyFluxBoundaryConditionFunction(flux, nothing, nothing))

# Type aliases for dispatch on boundary side, shared by both energy-flux wrappers
const EnergyFluxFunction{S} = Union{EnergyFluxBoundaryConditionFunction{<:Any, S},
                                    StaticEnergyFluxBoundaryConditionFunction{<:Any, S}}

const BottomEnergyFluxBC = EnergyFluxFunction{<:Bottom}
const TopEnergyFluxBC    = EnergyFluxFunction{<:Top}
const WestEnergyFluxBC   = EnergyFluxFunction{<:West}
const EastEnergyFluxBC   = EnergyFluxFunction{<:East}
const SouthEnergyFluxBC  = EnergyFluxFunction{<:South}
const NorthEnergyFluxBC  = EnergyFluxFunction{<:North}

# Near-surface density for the energy→θ flux conversion. The energy BC materializes
# *before* the dynamics allocates its density (issue #777): for `AnelasticDynamics`
# the reference density already exists and is captured here, but for
# `CompressibleDynamics` the captured `ef.density` is `nothing`. Resolve it at runtime
# instead — fall back to the prognostic density `ρ` carried in the model `fields`
# (`dynamics_prognostic_fields(::CompressibleDynamics) = (; ρᵈ=dynamics.dry_density)`).
# Type-stable: `ef.density` is a `Field` (anelastic) or `Nothing` (compressible) per BC.
@inline _energy_flux_density(density, fields, i, j, k) = @inbounds density[i, j, k]
@inline _energy_flux_density(::Nothing, fields, i, j, k) = @inbounds fields.ρᵈ[i, j, k]

# Π at a grid point, from the pressure `getbc` receives in `dynamics_fields`. The state-taking
# method ignores the potential temperature, so the zero θ is inert — the same shortcut
# `potential_temperature_from_temperature` takes.
@inline function exner_function(i, j, k, grid, ef, q, dynamics_fields)
    p = @inbounds dynamics_fields.p[i, j, k]
    𝒰 = LiquidIcePotentialTemperatureState(zero(p), q, ef.standard_pressure, p, ef.exner_exponent)
    return exner_function(𝒰, ef.thermodynamic_constants)
end

# Convert energy flux to potential temperature flux: Jᶿ = (ρᵈ / ρ) 𝒬ᵀ / (ĉᵖ Π). An enthalpy flux
# changes h at -(1/ρ) ∇⋅𝒬ᵀ, so ρθ = ρᵈ θ at (ρᵈ / ρ), as for the interior heating; ρᵈ = ρ on anelastic.
@inline function 𝒬ᵀ_to_Jᶿ(i, j, k, grid, ef, 𝒬ᵀ, fields, dynamics_fields)
    qᵛ = @inbounds fields.qᵛ[i, j, k]
    ρᵈ = _energy_flux_density(ef.density, fields, i, j, k)
    ρ = @inbounds dynamics_fields.ρ[i, j, k]
    q = grid_moisture_fractions(i, j, k, grid, ef.microphysics, ρ, qᵛ, fields)
    ĉᵖ = vapor_equivalent_heat_capacity(q, ef.thermodynamic_constants)
    Π = exner_function(i, j, k, grid, ef, q, dynamics_fields)
    return ρᵈ / ρ * 𝒬ᵀ / (ĉᵖ * Π)
end

@inline convert_energy_flux(i, j, k, grid, ef::EnergyFluxBoundaryConditionFunction, 𝒬ᵀ, fields, dynamics_fields) =
    𝒬ᵀ_to_Jᶿ(i, j, k, grid, ef, 𝒬ᵀ, fields, dynamics_fields)

# Convert energy flux to static energy density flux: Jˢ = (ρᵈ / ρ) 𝒬ᵀ
@inline function convert_energy_flux(i, j, k, grid, sf::StaticEnergyFluxBoundaryConditionFunction, 𝒬ᵀ, fields, dynamics_fields)
    ρᵈ = _energy_flux_density(sf.density, fields, i, j, k)
    ρ = @inbounds dynamics_fields.ρ[i, j, k]
    return ρᵈ / ρ * 𝒬ᵀ
end

# getbc for bottom boundary (k = 1)
@inline function OceananigansBC.getbc(ef::BottomEnergyFluxBC, i::Integer, j::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    𝒬ᵀ = OceananigansBC.getbc(ef.condition, i, j, grid, clock, fields, dynamics_fields)
    return convert_energy_flux(i, j, 1, grid, ef, 𝒬ᵀ, fields, dynamics_fields)
end

# getbc for top boundary (k = Nz)
@inline function OceananigansBC.getbc(ef::TopEnergyFluxBC, i::Integer, j::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    𝒬ᵀ = OceananigansBC.getbc(ef.condition, i, j, grid, clock, fields, dynamics_fields)
    return convert_energy_flux(i, j, grid.Nz, grid, ef, 𝒬ᵀ, fields, dynamics_fields)
end

# getbc for west boundary (i = 1)
@inline function OceananigansBC.getbc(ef::WestEnergyFluxBC, j::Integer, k::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    𝒬ᵀ = OceananigansBC.getbc(ef.condition, j, k, grid, clock, fields, dynamics_fields)
    return convert_energy_flux(1, j, k, grid, ef, 𝒬ᵀ, fields, dynamics_fields)
end

# getbc for east boundary (i = Nx)
@inline function OceananigansBC.getbc(ef::EastEnergyFluxBC, j::Integer, k::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    𝒬ᵀ = OceananigansBC.getbc(ef.condition, j, k, grid, clock, fields, dynamics_fields)
    return convert_energy_flux(grid.Nx, j, k, grid, ef, 𝒬ᵀ, fields, dynamics_fields)
end

# getbc for south boundary (j = 1)
@inline function OceananigansBC.getbc(ef::SouthEnergyFluxBC, i::Integer, k::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    𝒬ᵀ = OceananigansBC.getbc(ef.condition, i, k, grid, clock, fields, dynamics_fields)
    return convert_energy_flux(i, 1, k, grid, ef, 𝒬ᵀ, fields, dynamics_fields)
end

# getbc for north boundary (j = Ny)
@inline function OceananigansBC.getbc(ef::NorthEnergyFluxBC, i::Integer, k::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    𝒬ᵀ = OceananigansBC.getbc(ef.condition, i, k, grid, clock, fields, dynamics_fields)
    return convert_energy_flux(i, grid.Ny, k, grid, ef, 𝒬ᵀ, fields, dynamics_fields)
end

const EnergyFluxBCType = BoundaryCondition{<:Flux, <:EnergyFluxBoundaryConditionFunction}

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Create a boundary condition that wraps an energy flux and converts it to a potential
temperature flux for use with `LiquidIcePotentialTemperatureFormulation`.

The energy flux is divided by the vapor-equivalent heat capacity ``ĉᵖ`` and the Exner function
``Π``, and by ``ρ / ρᵈ``, to obtain the potential temperature flux: ``Jᶿ = (ρᵈ / ρ) 𝒬ᵀ / (ĉᵖ Π)``. The model constructor
replaces `κ̂` with the Exner exponent of its formulation.
"""
function EnergyFluxBoundaryCondition(flux, κ̂=VaporEquivalentExponent())
    ef = EnergyFluxBoundaryConditionFunction(flux, nothing, nothing, nothing, nothing, nothing, κ̂)
    return BoundaryCondition(Flux(), ef)
end

#####
##### ThetaFluxBoundaryConditionFunction: converts potential temperature flux → energy flux
##### Used when: user wants energy flux diagnostics but prognostic variable is ρθ
#####

"""
    ThetaFluxBoundaryConditionFunction

A wrapper for boundary conditions that converts potential temperature flux to energy flux.

When building a diagnostic `energy_density` field from a `PotentialTemperatureFormulation`,
the boundary conditions on `ρθ` (potential temperature density) must be converted to
energy flux boundary conditions by multiplying by the vapor-equivalent heat capacity ``ĉᵖ``
and the Exner function ``Π``.

The relationship is:
```math
𝒬ᵀ = Jᶿ ĉᵖ Π
```

where ``𝒬ᵀ`` is the energy flux and ``Jᶿ`` is the potential temperature flux.
"""
struct ThetaFluxBoundaryConditionFunction{C, S, M, TC, D, P, E}
    condition :: C
    side :: S
    microphysics :: M
    thermodynamic_constants :: TC
    density :: D
    standard_pressure :: P
    exner_exponent :: E
end

ThetaFluxBoundaryConditionFunction(condition, side, microphysics, thermodynamic_constants,
                                   κ̂=VaporEquivalentExponent()) =
    ThetaFluxBoundaryConditionFunction(condition, side, microphysics, thermodynamic_constants, nothing, nothing, κ̂)

function Adapt.adapt_structure(to, tf::ThetaFluxBoundaryConditionFunction)
    return ThetaFluxBoundaryConditionFunction(Adapt.adapt(to, tf.condition),
                                              Adapt.adapt(to, tf.side),
                                              Adapt.adapt(to, tf.microphysics),
                                              Adapt.adapt(to, tf.thermodynamic_constants),
                                              Adapt.adapt(to, tf.density),
                                              Adapt.adapt(to, tf.standard_pressure),
                                              tf.exner_exponent)
end

function Base.summary(tf::ThetaFluxBoundaryConditionFunction)
    cond = tf.condition
    cond_str = cond isa Number ? string(cond) : summary(cond)
    return string("ThetaFluxBoundaryConditionFunction(", cond_str, ")")
end

# Type aliases for dispatch on boundary side
const BottomThetaFluxBC = ThetaFluxBoundaryConditionFunction{<:Any, <:Bottom}
const TopThetaFluxBC    = ThetaFluxBoundaryConditionFunction{<:Any, <:Top}
const WestThetaFluxBC   = ThetaFluxBoundaryConditionFunction{<:Any, <:West}
const EastThetaFluxBC   = ThetaFluxBoundaryConditionFunction{<:Any, <:East}
const SouthThetaFluxBC  = ThetaFluxBoundaryConditionFunction{<:Any, <:South}
const NorthThetaFluxBC  = ThetaFluxBoundaryConditionFunction{<:Any, <:North}

# Convert potential temperature flux to energy flux: 𝒬ᵀ = (ρ / ρᵈ) Jᶿ ĉᵖ Π, the inverse of 𝒬ᵀ_to_Jᶿ
@inline function Jᶿ_to_𝒬ᵀ(i, j, k, grid, tf, Jᶿ, fields, dynamics_fields)
    qᵛ = @inbounds fields.qᵛ[i, j, k]
    ρᵈ = @inbounds tf.density[i, j, k]
    ρ = @inbounds dynamics_fields.ρ[i, j, k]
    q = grid_moisture_fractions(i, j, k, grid, tf.microphysics, ρ, qᵛ, fields)
    ĉᵖ = vapor_equivalent_heat_capacity(q, tf.thermodynamic_constants)
    Π = exner_function(i, j, k, grid, tf, q, dynamics_fields)
    return ρ / ρᵈ * Jᶿ * ĉᵖ * Π
end

# getbc for bottom boundary (k = 1)
@inline function OceananigansBC.getbc(tf::BottomThetaFluxBC, i::Integer, j::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    Jᶿ = OceananigansBC.getbc(tf.condition, i, j, grid, clock, fields, dynamics_fields)
    return Jᶿ_to_𝒬ᵀ(i, j, 1, grid, tf, Jᶿ, fields, dynamics_fields)
end

# getbc for top boundary (k = Nz)
@inline function OceananigansBC.getbc(tf::TopThetaFluxBC, i::Integer, j::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    Jᶿ = OceananigansBC.getbc(tf.condition, i, j, grid, clock, fields, dynamics_fields)
    return Jᶿ_to_𝒬ᵀ(i, j, grid.Nz, grid, tf, Jᶿ, fields, dynamics_fields)
end

# getbc for west boundary (i = 1)
@inline function OceananigansBC.getbc(tf::WestThetaFluxBC, j::Integer, k::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    Jᶿ = OceananigansBC.getbc(tf.condition, j, k, grid, clock, fields, dynamics_fields)
    return Jᶿ_to_𝒬ᵀ(1, j, k, grid, tf, Jᶿ, fields, dynamics_fields)
end

# getbc for east boundary (i = Nx)
@inline function OceananigansBC.getbc(tf::EastThetaFluxBC, j::Integer, k::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    Jᶿ = OceananigansBC.getbc(tf.condition, j, k, grid, clock, fields, dynamics_fields)
    return Jᶿ_to_𝒬ᵀ(grid.Nx, j, k, grid, tf, Jᶿ, fields, dynamics_fields)
end

# getbc for south boundary (j = 1)
@inline function OceananigansBC.getbc(tf::SouthThetaFluxBC, i::Integer, k::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    Jᶿ = OceananigansBC.getbc(tf.condition, i, k, grid, clock, fields, dynamics_fields)
    return Jᶿ_to_𝒬ᵀ(i, 1, k, grid, tf, Jᶿ, fields, dynamics_fields)
end

# getbc for north boundary (j = Ny)
@inline function OceananigansBC.getbc(tf::NorthThetaFluxBC, i::Integer, k::Integer,
                                      grid::AbstractGrid, clock, fields, dynamics_fields)
    Jᶿ = OceananigansBC.getbc(tf.condition, i, k, grid, clock, fields, dynamics_fields)
    return Jᶿ_to_𝒬ᵀ(i, grid.Ny, k, grid, tf, Jᶿ, fields, dynamics_fields)
end

const ThetaFluxBCType = BoundaryCondition{<:Flux, <:ThetaFluxBoundaryConditionFunction}

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Create a boundary condition that wraps a potential temperature flux and converts it to
an energy flux for use with diagnostic energy density fields.

The potential temperature flux is multiplied by the vapor-equivalent heat capacity ``ĉᵖ`` and
the Exner function ``Π``, with Exner exponent `κ̂`, to obtain the energy flux:
``𝒬ᵀ = (ρ / ρᵈ) Jᶿ ĉᵖ Π``.
"""
function ThetaFluxBoundaryCondition(flux, κ̂=VaporEquivalentExponent())
    tf = ThetaFluxBoundaryConditionFunction(flux, nothing, nothing, nothing, κ̂)
    return BoundaryCondition(Flux(), tf)
end

#####
##### Shared helper: map a per-side BC function over all seven sides
#####

# Apply `f` to each of the seven `FieldBoundaryConditions` sides, threading any extra `args`
# through, and reconstruct a `FieldBoundaryConditions` from the results. On an immersed boundary
# condition `f` is applied to each of its six facets.
map_field_boundary_conditions(f, fbcs::FieldBoundaryConditions, args...) =
    FieldBoundaryConditions(; west     = f(fbcs.west, args...),
                              east     = f(fbcs.east, args...),
                              south    = f(fbcs.south, args...),
                              north    = f(fbcs.north, args...),
                              bottom   = f(fbcs.bottom, args...),
                              top      = f(fbcs.top, args...),
                              immersed = map_immersed_facets(f, fbcs.immersed, args...))

map_immersed_facets(f, bc, args...) = f(bc, args...)

# A facet without flux is `nothing`, and an immersed boundary without any flux is no-flux.
function map_immersed_facets(f, ibc::ImmersedBoundaryCondition, args...)
    facets = map(bc -> immersed_facet(f(bc, args...)), (ibc.west, ibc.east, ibc.south, ibc.north, ibc.bottom, ibc.top))
    return all(isnothing, facets) ? OceananigansBC.NoFluxBoundaryCondition() : ImmersedBoundaryCondition(facets...)
end

immersed_facet(bc) = bc
immersed_facet(::BoundaryCondition{<:Flux, Nothing}) = nothing

#####
##### Conversion functions: energy ↔ theta boundary conditions
#####

# Convert ρE BCs → ρθ BCs (for LiquidIcePotentialTemperatureFormulation, whose Exner exponent the
# θ flux is defined with)
energy_to_theta_bc(bc, κ̂) = bc
energy_to_theta_bc(bc::BulkSensibleHeatFluxBoundaryCondition, κ̂) = bc
energy_to_theta_bc(bc::BoundaryCondition{<:Flux}, κ̂) = EnergyFluxBoundaryCondition(bc.condition, κ̂)

energy_to_theta_bcs(fbcs::FieldBoundaryConditions, κ̂=VaporEquivalentExponent()) =
    map_field_boundary_conditions(energy_to_theta_bc, fbcs, κ̂)

# Convert ρθ BCs → energy-flux BCs (for the diagnostic `static_energy_density` of a
# PotentialTemperatureFormulation)
theta_to_energy_bc(bc, κ̂) = bc
# For EnergyFluxBC, extract the original energy flux
theta_to_energy_bc(bc::EnergyFluxBCType, κ̂) = BoundaryCondition(Flux(), bc.condition.condition)
# For regular flux BCs (actual θ fluxes), wrap to multiply by ĉᵖ Π
theta_to_energy_bc(bc::BoundaryCondition{<:Flux}, κ̂) = ThetaFluxBoundaryCondition(bc.condition, κ̂)

theta_to_energy_bcs(fbcs::FieldBoundaryConditions, κ̂=VaporEquivalentExponent()) =
    map_field_boundary_conditions(theta_to_energy_bc, fbcs, κ̂)

# Convert ρE BCs → ρs BCs (for StaticEnergyFormulation)
energy_to_static_energy_bc(bc) = bc
energy_to_static_energy_bc(bc::BulkSensibleHeatFluxBoundaryCondition) = bc
energy_to_static_energy_bc(bc::BoundaryCondition{<:Flux}) = StaticEnergyFluxBoundaryCondition(bc.condition)

energy_to_static_energy_bcs(fbcs::FieldBoundaryConditions) =
    map_field_boundary_conditions(energy_to_static_energy_bc, fbcs)

#####
##### Strip surface fluxes for adiabatic initialization
#####

# Replace any surface flux boundary condition with no-flux, passing every other (dynamical)
# boundary condition through unchanged. On a prognostic scalar every non-zero surface flux is a
# diabatic source, so a single `Flux` method covers the wrapped flux types (bulk sensible-heat,
# energy, θ, and vapor) and a plain `FluxBoundaryCondition` alike; an existing no-flux BC maps to
# an equivalent no-flux, and Value/Gradient/Periodic/Open BCs pass through the fallback.
adiabatic_scalar_bc(bc) = bc
adiabatic_scalar_bc(::BoundaryCondition{<:Flux}) = OceananigansBC.NoFluxBoundaryCondition()

AtmosphereModels.adiabatic_scalar_bcs(fbcs::FieldBoundaryConditions) =
    map_field_boundary_conditions(adiabatic_scalar_bc, fbcs)

#####
##### Regularization functions for BC wrappers
#####

# Regularize EnergyFluxBoundaryCondition: populate side, microphysics, and thermodynamic_constants
const UnregularizedEnergyFluxBC = BoundaryCondition{<:Flux, <:EnergyFluxBoundaryConditionFunction{<:Any, Nothing}}

function materialize_atmosphere_boundary_condition(bc::UnregularizedEnergyFluxBC,
                                                   side, loc, grid, dynamics, microphysics, constants, closure)
    ef = bc.condition
    density = continuity_density(dynamics)
    pˢᵗ = convert(eltype(grid), standard_pressure(dynamics))
    new_ef = EnergyFluxBoundaryConditionFunction(ef.condition, side, microphysics, constants, density, pˢᵗ,
                                                 ef.exner_exponent)
    return BoundaryCondition(Flux(), new_ef)
end

const UnregularizedStaticEnergyFluxBC =
    BoundaryCondition{<:Flux, <:StaticEnergyFluxBoundaryConditionFunction{<:Any, Nothing}}

function materialize_atmosphere_boundary_condition(bc::UnregularizedStaticEnergyFluxBC,
                                                   side, loc, grid, dynamics, microphysics, constants, closure)
    density = continuity_density(dynamics)
    new_sf = StaticEnergyFluxBoundaryConditionFunction(bc.condition.condition, side, density)
    return BoundaryCondition(Flux(), new_sf)
end

# Materialize ThetaFluxBoundaryCondition: populate side, microphysics, and thermodynamic_constants
const UnregularizedThetaFluxBC = BoundaryCondition{<:Flux, <:ThetaFluxBoundaryConditionFunction{<:Any, Nothing}}

function materialize_atmosphere_boundary_condition(bc::UnregularizedThetaFluxBC,
                                                   side, loc, grid, dynamics, microphysics, constants, closure)
    tf = bc.condition
    density = continuity_density(dynamics)
    pˢᵗ = convert(eltype(grid), standard_pressure(dynamics))
    new_tf = ThetaFluxBoundaryConditionFunction(tf.condition, side, microphysics, constants, density, pˢᵗ,
                                                tf.exner_exponent)
    return BoundaryCondition(Flux(), new_tf)
end

#####
##### Set formulation on BulkSensibleHeatFlux for StaticEnergyFormulation
#####

set_sensible_heat_formulation(bc, formulation) = bc

# An energy flux on ρθ is converted with the Exner exponent of the formulation that evolves ρθ
function set_sensible_heat_formulation(bc::EnergyFluxBCType, formulation::PotentialTemperatureFlux)
    ef = bc.condition
    new_ef = EnergyFluxBoundaryConditionFunction(ef.condition, ef.side, ef.microphysics, ef.thermodynamic_constants,
                                                 ef.density, ef.standard_pressure, formulation.exner_exponent)
    return BoundaryCondition(Flux(), new_ef)
end

function set_sensible_heat_formulation(bc::BulkSensibleHeatFluxBoundaryCondition, formulation)
    bf = bc.condition
    new_bf = BulkSensibleHeatFluxFunction(bf.side, bf.coefficient, bf.gustiness, bf.surface_temperature,
                                          bf.standard_pressure, bf.thermodynamic_constants,
                                          formulation, bf.filtered_velocities, bf.filtered_scalar, bf.microphysics)
    return BoundaryCondition(Flux(), new_bf)
end

set_sensible_heat_formulation_bcs(fbcs::FieldBoundaryConditions, formulation) =
    map_field_boundary_conditions(set_sensible_heat_formulation, fbcs, formulation)

# Anything that is not a `FieldBoundaryConditions` — a nested group of diffusivity BCs,
# `missing` — carries no bulk sensible-heat flux to configure.
set_sensible_heat_formulation_bcs(bcs, formulation) = bcs
