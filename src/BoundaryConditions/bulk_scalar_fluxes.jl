#####
##### BulkSensibleHeatFluxFunction
#####

# The surface difference a bulk sensible-heat flux forms: in θˡⁱ, defined with the Exner exponent
# of the formulation, or in static energy.
struct PotentialTemperatureFlux{E}
    exner_exponent :: E
end

struct StaticEnergyFlux end

struct BulkSensibleHeatFluxFunction{S, C, G, T, SP, TC, F, FV, FS, M}
    side :: S                  # Set during materialization (nothing pre-materialize)
    coefficient :: C
    gustiness :: G
    surface_temperature :: T
    standard_pressure :: SP
    thermodynamic_constants :: TC
    formulation :: F
    filtered_velocities :: FV  # Nothing or FilteredSurfaceVelocities
    filtered_scalar :: FS      # Nothing or FilteredSurfaceScalar
    microphysics :: M
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

A bulk sensible heat flux function. The flux is computed as:

```math
J = - qᵈ ρˢ Cᵀ |U| Δϕ
```

where ``Cᵀ`` is the transfer coefficient, ``|U|`` is the wind speed tangential to the
wall, and ``Δϕ`` is the difference between the near-wall atmospheric value and the wall
value of the thermodynamic variable appropriate to the formulation:

- For `LiquidIcePotentialTemperatureFormulation`: ``Δϕ = θ - θˢ`` (potential temperature flux).
- For `StaticEnergyFormulation`: ``Δϕ = s - sˢ`` (static energy flux).

The wall value uses the atmospheric vapor, liquid, and ice fractions at the sampling
point, the wall temperature ``Tˢ``, and the wall pressure and height. This holds
composition fixed when computing sensible heat exchange. When filtering is enabled,
the complete difference ``Δϕ`` is sampled at the filter height and filtered in time.

Here ``pˢ`` is the actual surface pressure, while ``pˢᵗ`` is the fixed reference pressure
used to define potential temperature.

``ρˢ Cᵀ |U| Δϕ`` is a flux of ``ϕ`` per unit mass of the air mixture, while the flux lands on the
continuity-density-weighted ``ρᵈ ϕ``, so it carries the near-wall dry-air mass fraction
``qᵈ = ρᵈ / ρ``, as [`EnergyFluxBoundaryCondition`](@ref) and the interior heating do;
``qᵈ = 1`` on the anelastic core.

The flux may be placed on any of the six boundaries of a bounded domain. The sign above
is for the bottom; on every wall the flux carries heat *into* the domain when the wall is
warmer than the adjacent air.

The `formulation` is set automatically during model construction based on the
thermodynamic formulation. Under split-explicit dynamics with a vertically-implicit
turbulence closure, unfiltered vertical bulk fluxes freeze the transfer velocity
`γ⁻ = qᵈ ρˢ Cᵀ |U|` and wall value `ϕˢ⁻` at stage entry and damp `ϕ⁺` implicitly in the
vertical diffusion solve, so the stage-applied flux is `∓γ⁻ (ϕ⁺ - ϕˢ⁻)` whereas `getbc`
evaluates the stateless instantaneous formula at whatever state it receives.

# Keyword Arguments

- `coefficient`: The sensible heat transfer coefficient.
- `gustiness`: The gustiness ``Uᵍ`` added to the resolved wind, ``|U| = \\sqrt{u² + v² + Uᵍ²}``,
               in the flux and in a [`PolynomialCoefficient`](@ref) alike: a number, a
               [`TKEGustiness`](@ref), or the default [`DefaultGustiness`](@ref), which the
               model replaces with a `TKEGustiness` under a `TKEBasedTurbulenceClosure` and with
               `0` otherwise.
- `surface_temperature`: The wall temperature. Can be a `Field`, a `Function`, or a `Number`.
                         Functions are evaluated at the wall at every time step with the
                         non-`Flat` coordinates of the wall followed by the time, as for
                         Oceananigans boundary conditions: `(x, y, t)` on the bottom and top,
                         `(y, z, t)` on the west and east, `(x, z, t)` on the south and north,
                         and for example `(x, t)` on the bottom of a grid that is `Flat` in `y`.
- `filtered_velocities`: Either `nothing` (default) or [`FilteredSurfaceVelocities`](@ref). Note
                         that when `filtered_velocities` is not `nothing`, then automatically
                         there is filtering in the scalar fields via [`FilteredSurfaceScalar`](@ref)
                         with the same parameters (e.g., `height`, `timescale`) as `filtered_velocities`.
                         Filtering is supported on the bottom boundary only.
"""
function BulkSensibleHeatFluxFunction(; coefficient, gustiness=DefaultGustiness(), surface_temperature, filtered_velocities=nothing)
    return BulkSensibleHeatFluxFunction(nothing, coefficient, gustiness, surface_temperature,
                                        nothing, nothing, nothing, filtered_velocities, nothing, nothing)
end

Adapt.adapt_structure(to, bf::BulkSensibleHeatFluxFunction) =
    BulkSensibleHeatFluxFunction(Adapt.adapt(to, bf.side),
                                 Adapt.adapt(to, bf.coefficient),
                                 Adapt.adapt(to, bf.gustiness),
                                 Adapt.adapt(to, bf.surface_temperature),
                                 Adapt.adapt(to, bf.standard_pressure),
                                 Adapt.adapt(to, bf.thermodynamic_constants),
                                 bf.formulation,
                                 Adapt.adapt(to, bf.filtered_velocities),
                                 Adapt.adapt(to, bf.filtered_scalar),
                                 Adapt.adapt(to, bf.microphysics))

Base.summary(bf::BulkSensibleHeatFluxFunction) =
    string("BulkSensibleHeatFluxFunction(coefficient=", bf.coefficient,
           ", gustiness=", prettysummary(bf.gustiness), ")")

# Compute the thermodynamic variable difference at the wall. The model constructor sets the
# formulation (`set_sensible_heat_formulation_bcs`), so an unset one has no method.
@inline function wall_potential_temperature(i, j, k, grid, bf, Tˢ, fields, pˢ, κ̂)
    pˢᵗ = bf.standard_pressure
    constants = bf.thermodynamic_constants
    q = wall_moisture_fractions(i, j, k, grid, bf.microphysics, fields)
    return potential_temperature_from_temperature(Tˢ, pˢ, pˢᵗ, constants, q, κ̂)
end

# The total air density `fields.ρ` (from `dynamics_thermodynamic_fields`) converts the
# density-weighted moisture and microphysical prognostics (ρqᵛ, ρqʳ, ρqˢⁿ, …) into mass fractions.
@inline function wall_moisture_fractions(i, j, k, grid, microphysics, fields)
    @inbounds begin
        ρ = fields.ρ[i, j, k]
        qᵛᵉ = fields[moisture_prognostic_name(microphysics)][i, j, k] / ρ
    end
    return grid_moisture_fractions(i, j, k, grid, microphysics, ρ, qᵛᵉ, fields)
end

@inline function wall_static_energy(i, j, k, grid, side, bf, Tˢ, fields, pˢ)
    constants = bf.thermodynamic_constants
    q = wall_moisture_fractions(i, j, k, grid, bf.microphysics, fields)
    k₀ = ifelse(side isa Bottom, 1, k)
    zˢ = wall_height(i, j, k₀, grid, side)
    𝒰ˢ = StaticEnergyState(zero(q.vapor), q, zˢ, pˢ)
    𝒰 = with_temperature(𝒰ˢ, oftype(q.vapor, Tˢ), constants)
    return 𝒰.static_energy
end

@inline wall_thermodynamic_value(i, j, k, grid, side, flux::PotentialTemperatureFlux, bf, Tˢ, fields, pˢ) =
    wall_potential_temperature(i, j, k, grid, bf, Tˢ, fields, pˢ, flux.exner_exponent)

@inline wall_thermodynamic_value(i, j, k, grid, side, ::StaticEnergyFlux, bf, Tˢ, fields, pˢ) =
    wall_static_energy(i, j, k, grid, side, bf, Tˢ, fields, pˢ)

@inline near_wall_thermodynamic_value(i, j, k, fields, ::PotentialTemperatureFlux) = @inbounds fields.θ[i, j, k]
@inline near_wall_thermodynamic_value(i, j, k, fields, ::StaticEnergyFlux)         = @inbounds fields.s[i, j, k]

# No filtered scalar: read from the near-wall cell of the 3D field
@inline function bulk_sensible_heat_difference(i, j, k, grid, side, formulation, bf, Tˢ, fields, pˢ, ::Nothing)
    ψ  = near_wall_thermodynamic_value(i, j, k, fields, formulation)
    ψˢ = wall_thermodynamic_value(i, j, k, grid, side, formulation, bf, Tˢ, fields, pˢ)
    return ψ - ψˢ
end

# The filtered scalar stores the complete thermodynamic difference.
@inline function bulk_sensible_heat_difference(i, j, k, grid, side, formulation, bf, Tˢ, fields, pˢ, fs::FilteredSurfaceScalar)
    return @inbounds fs.field[i, j, 1]
end

@inline function bulk_sensible_heat_transfer_velocity(bf::BulkSensibleHeatFluxFunction, ℓ::Integer, m::Integer,
                                                      grid::AbstractGrid, clock, model_fields, dynamics_fields)
    fields = surface_layer_state(model_fields, dynamics_fields)
    side = bf.side
    i, j, k = near_wall_indices(ℓ, m, grid, side)
    Tˢ = wall_value(ℓ, m, grid, side, bf.surface_temperature, clock)

    U² = wall_wind_speed²(i, j, k, grid, side, nothing, fields, bf.filtered_velocities)
    Uᵍ² = gustiness_squared(i, j, k, grid, bf.gustiness, fields)
    Ũ = sqrt(U² + Uᵍ²)

    constants = bf.thermodynamic_constants
    pˢ = wall_air_pressure(i, j, k, grid, side, nothing, fields, constants)
    ρˢ = surface_density(pˢ, Tˢ, constants)

    Cᵀ = bulk_coefficient(i, j, k, grid, side, bf.coefficient, fields, Tˢ, bf.filtered_velocities, pˢ, Uᵍ²)

    # ϕ is per unit mixture mass and ρᵈ ϕ is the prognostic variable (ρθ = ρᵈ θ, ρs = ρᵈ s)
    qᵈ = @inbounds fields.ρᵈ[i, j, k] / fields.ρ[i, j, k]
    γ = qᵈ * ρˢ * Cᵀ * Ũ
    return γ, Tˢ, pˢ, fields, i, j, k
end

@inline function OceananigansBC.getbc(bf::BulkSensibleHeatFluxFunction, ℓ::Integer, m::Integer,
                                      grid::AbstractGrid, clock, model_fields, dynamics_fields)
    γ, Tˢ, pˢ, fields, i, j, k = bulk_sensible_heat_transfer_velocity(bf, ℓ, m, grid, clock, model_fields, dynamics_fields)
    Δϕ = bulk_sensible_heat_difference(i, j, k, grid, bf.side, bf.formulation, bf, Tˢ, fields, pˢ, bf.filtered_scalar)
    return outward_flux_sign(bf.side) * γ * Δϕ
end

const BulkSensibleHeatFluxBoundaryCondition = BoundaryCondition{<:Flux, <:BulkSensibleHeatFluxFunction}

const UnfilteredExplicitBulkSensibleHeatBC =
    BoundaryCondition{<:Flux{<:ExplicitTimeDiscretization}, <:BulkSensibleHeatFluxFunction{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, Nothing, Nothing}}

AtmosphereModels.has_specific_implicit_flux_coefficient(::UnfilteredExplicitBulkSensibleHeatBC) = true

# J = λ (ψ - ψˢ) with λ = ± γ: the wall value is the explicit flux Fₑ = -λ ψˢ, and λ ψ relaxes the
# near-wall value toward it. A Patankar split of J, λ = J / ψ, would instead relax ψ toward zero,
# with a coefficient smaller by (ψ - ψˢ) / ψ, and only where the flux cools.
@inline function AtmosphereModels.specific_flux_split(bc::UnfilteredExplicitBulkSensibleHeatBC, boundary, i, j, k,
                                                      grid, c, clock, model_fields, dynamics_fields)
    bf = bc.condition
    γ, Tˢ, pˢ, fields, iw, jw, kw = bulk_sensible_heat_transfer_velocity(bf, i, j, grid, clock, model_fields, dynamics_fields)
    ψˢ = wall_thermodynamic_value(iw, jw, kw, grid, bf.side, bf.formulation, bf, Tˢ, fields, pˢ)
    λ = outward_flux_sign(bf.side) * γ
    return - λ * ψˢ, λ
end

#####
##### BulkVaporFluxFunction for moisture fluxes
#####

struct BulkVaporFluxFunction{S, C, G, T, H, TC, SF, M, FV, FS}
    side :: S                  # Set during materialization (nothing pre-materialize)
    coefficient :: C
    gustiness :: G
    surface_temperature :: T
    surface_relative_humidity :: H
    thermodynamic_constants :: TC
    surface :: SF
    moisture_availability :: M # the fraction β of the wall that is wet; resolved at materialization
    filtered_velocities :: FV  # Nothing or FilteredSurfaceVelocities
    filtered_scalar :: FS      # Nothing or FilteredSurfaceScalar
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Create a bulk vapor flux function for computing wall moisture fluxes.
The flux is computed as:

```math
Jᵛ = - ρˢ Cᵛ |U| (qᵛ - qˢ), \\qquad qˢ = β ℋˢ qᵛ⁺(Tˢ) + (1 - β) qᵛ,
```

where ``Cᵛ`` is the transfer coefficient, ``|U|`` is the wind speed tangential to the wall,
``qᵛ`` is the near-wall specific humidity, and ``qˢ`` is the specific humidity of the air in
contact with the wall. Over the wet fraction ``β`` of the wall (the `moisture_availability`)
that is the saturation specific humidity ``qᵛ⁺`` at the wall temperature and pressure times
the wall relative humidity ``ℋˢ`` (unity for a wet wall); over the dry fraction it is the
humidity of the air itself, so that ``qᵛ - qˢ = β (qᵛ - ℋˢ qᵛ⁺)`` and the flux is ``β``
times the flux over a wet wall. When filtering is enabled, the complete difference
``qᵛ - ℋˢ qᵛ⁺`` is sampled at the filter height and filtered in time, so the wall humidity
and the near-wall humidity are seen at the same times, as for [`BulkSensibleHeatFluxFunction`](@ref).

The flux may be placed on any of the six boundaries of a bounded domain. The sign above is
for the bottom; on every wall the flux carries vapor *into* the domain when the wall is
moister than the adjacent air. Under split-explicit dynamics with a vertically-implicit
turbulence closure, unfiltered vertical bulk vapor fluxes freeze the transfer velocity
`γ⁻ = ρˢ Cᵛ |U| β` and wall humidity `qᵛˢ⁻` at stage entry and damp `qᵛ⁺` implicitly in
the scalar vertical diffusion solve. Under saturation adjustment the transfer acts on
`min(qᵉ⁺, ρᵛ_sat⁻ / ρ)`, with saturation vapor density evaluated at the stage-entry
temperature and the same air density as the diffusion solve.
The column solve allows cloud to form or evaporate during the stage.

# Keyword Arguments

- `coefficient`: The vapor transfer coefficient.
- `gustiness`: The gustiness ``Uᵍ`` added to the resolved wind, ``|U| = \\sqrt{u² + v² + Uᵍ²}``,
               in the flux and in a [`PolynomialCoefficient`](@ref) alike: a number, a
               [`TKEGustiness`](@ref), or the default [`DefaultGustiness`](@ref), which the
               model replaces with a `TKEGustiness` under a `TKEBasedTurbulenceClosure` and with
               `0` otherwise.
- `surface_temperature`: The wall temperature. Can be a `Field`, a `Function`, or a `Number`.
                         Used to compute the saturation specific humidity at the wall.
                         Functions take the non-`Flat` coordinates of the wall followed by
                         the time, as for Oceananigans boundary conditions.
- `surface_relative_humidity`: The relative humidity of the air in contact with the wall,
                               between 0 and 1 (default: `1`, a saturated wall). Can be a
                               `Field`, a `Function`, or a `Number`.
- `moisture_availability`: The fraction ``β ∈ [0, 1]`` of the wall that is wet. `nothing`
                           (default) takes the value carried by a [`PolynomialCoefficient`](@ref)
                           `coefficient`, whose stability correction uses the same surface humidity,
                           and 1 (a wet wall, an ocean) for a constant coefficient. A value
                           that disagrees with a `PolynomialCoefficient` is an error. The phase of
                           the surface water follows the coefficient in the same way, and is liquid
                           for a constant coefficient.
- `filtered_velocities`: Either `nothing` (default) or [`FilteredSurfaceVelocities`](@ref). Note
                         that when `filtered_velocities` is not `nothing`, then automatically
                         there is filtering in the scalar fields via [`FilteredSurfaceScalar`](@ref)
                         with the same parameters (e.g., `height`, `timescale`) as `filtered_velocities`.
                         Filtering is supported on the bottom boundary only.
"""
function BulkVaporFluxFunction(; coefficient, gustiness=DefaultGustiness(), surface_temperature,
                                 surface_relative_humidity=1, moisture_availability=nothing,
                                 filtered_velocities=nothing)
    isnothing(moisture_availability) || 0 ≤ moisture_availability ≤ 1 ||
        throw(ArgumentError("moisture_availability must lie between 0 and 1, got $moisture_availability"))
    return BulkVaporFluxFunction(nothing, coefficient, gustiness, surface_temperature, surface_relative_humidity,
                                 nothing, nothing, moisture_availability, filtered_velocities, nothing)
end

Adapt.adapt_structure(to, bf::BulkVaporFluxFunction) =
    BulkVaporFluxFunction(Adapt.adapt(to, bf.side),
                          Adapt.adapt(to, bf.coefficient),
                          Adapt.adapt(to, bf.gustiness),
                          Adapt.adapt(to, bf.surface_temperature),
                          Adapt.adapt(to, bf.surface_relative_humidity),
                          Adapt.adapt(to, bf.thermodynamic_constants),
                          Adapt.adapt(to, bf.surface),
                          Adapt.adapt(to, bf.moisture_availability),
                          Adapt.adapt(to, bf.filtered_velocities),
                          Adapt.adapt(to, bf.filtered_scalar))

function Base.summary(bf::BulkVaporFluxFunction)
    summary_str = string("BulkVaporFluxFunction(coefficient=", prettysummary(bf.coefficient),
                         ", gustiness=", prettysummary(bf.gustiness), ")")
    if bf.filtered_velocities != nothing || bf.filtered_scalar != nothing
        summary_str *= ", with filtering"
    end
    return summary_str
end

@inline function bulk_vapor_transfer_velocity(bf::BulkVaporFluxFunction, ℓ::Integer, m::Integer,
                                              grid::AbstractGrid, clock, model_fields, dynamics_fields)
    fields = surface_layer_state(model_fields, dynamics_fields)
    side = bf.side
    i, j, k = near_wall_indices(ℓ, m, grid, side)
    constants = bf.thermodynamic_constants
    Tˢ = wall_value(ℓ, m, grid, side, bf.surface_temperature, clock)
    pˢ = wall_air_pressure(i, j, k, grid, side, nothing, fields, constants)
    ρˢ = surface_density(pˢ, Tˢ, constants)
    qᵛˢ = wall_specific_humidity(ℓ, m, grid, side, bf, Tˢ, clock, pˢ)

    U² = wall_wind_speed²(i, j, k, grid, side, nothing, fields, bf.filtered_velocities)
    Uᵍ² = gustiness_squared(i, j, k, grid, bf.gustiness, fields)
    Ũ = sqrt(U² + Uᵍ²)

    Cᵛ = bulk_coefficient(i, j, k, grid, side, bf.coefficient, fields, Tˢ, bf.filtered_velocities, pˢ, Uᵍ²)

    # Over the wet fraction β of the wall the air in contact with it holds qᵛˢ = ℋˢ qᵛ⁺(Tˢ), and
    # over the dry fraction the humidity of the air itself, so that qᵛ - qˢ = β (qᵛ - qᵛˢ).
    # The vapor density ρqᵛ is per unit total mass (qᵛ = ρqᵛ / ρ), so no dry-air weighting applies.
    γ = ρˢ * Cᵛ * Ũ * bf.moisture_availability
    return γ, qᵛˢ, fields, i, j, k
end

# getbc for BulkVaporFluxFunction
@inline function OceananigansBC.getbc(bf::BulkVaporFluxFunction, ℓ::Integer, m::Integer,
                                      grid::AbstractGrid, clock, model_fields, dynamics_fields)
    γ, qᵛˢ, fields, i, j, k = bulk_vapor_transfer_velocity(bf, ℓ, m, grid, clock, model_fields, dynamics_fields)
    Δq = bulk_vapor_difference(i, j, k, fields, bf.filtered_scalar, qᵛˢ)
    return outward_flux_sign(bf.side) * γ * Δq
end

# Use the same pressure-based saturation state as the stability correction.
# The dry-air density estimate in the transfer velocity omits the displacement
# of dry air by vapor and would underestimate the wall specific humidity.
@inline function wall_specific_humidity(ℓ, m, grid, side, bf, Tˢ, clock, pˢ)
    constants = bf.thermodynamic_constants
    ℋˢ = wall_value(ℓ, m, grid, side, bf.surface_relative_humidity, clock)
    return ℋˢ * saturation_total_specific_moisture(Tˢ, pˢ, constants, bf.surface)
end

# No filtered scalar: difference between the near-wall cell and the wall
@inline function bulk_vapor_difference(i, j, k, fields, ::Nothing, qᵛˢ)
    qᵛ = @inbounds fields.qᵛ[i, j, k]
    return qᵛ - qᵛˢ
end

# The filtered scalar stores the complete difference, wall humidity included, so the wall
# and the near-wall humidity are sampled at the same times (cf. `bulk_sensible_heat_difference`).
@inline bulk_vapor_difference(i, j, k, fields, fs::FilteredSurfaceScalar, qᵛˢ) = @inbounds fs.field[i, j, 1]

const BulkVaporFluxBoundaryCondition = BoundaryCondition{<:Flux, <:BulkVaporFluxFunction}

const UnfilteredExplicitBulkVaporBC =
    BoundaryCondition{<:Flux{<:ExplicitTimeDiscretization}, <:BulkVaporFluxFunction{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:Any, Nothing, Nothing}}

AtmosphereModels.has_specific_implicit_flux_coefficient(::UnfilteredExplicitBulkVaporBC) = true

# Return the clear-air coefficients. The equilibrium moisture solve caps vapor
# at saturation, choosing the branch from the solution of the column.
@inline function AtmosphereModels.specific_flux_split(bc::UnfilteredExplicitBulkVaporBC, boundary, i, j, k,
                                                      grid, c, clock, model_fields, dynamics_fields)
    bf = bc.condition
    γ, qᵛˢ, _, _, _, _ = bulk_vapor_transfer_velocity(bf, i, j, grid, clock, model_fields, dynamics_fields)
    λ = outward_flux_sign(bf.side) * γ
    return -λ * qᵛˢ, λ
end

#####
##### Convenient constructors
#####

"""
    BulkSensibleHeatFlux(; coefficient, gustiness=DefaultGustiness(), surface_temperature)

Create a `FluxBoundaryCondition` for wall sensible heat flux, on any of the six boundaries.

The bulk formula computes
```math
J = -qᵈ ρˢ Cᵀ |U| Δϕ
```
where ``Δϕ`` depends on the thermodynamic formulation: ``Δθ`` for potential
temperature or ``Δs`` for static energy, and ``qᵈ = ρᵈ / ρ`` is the near-wall dry-air
mass fraction (``1`` on the anelastic core). The formulation is set automatically
during model construction.

See [`BulkSensibleHeatFluxFunction`](@ref) for details.

# Example

```jldoctest
using Breeze

Tˢ(x, y, t) = 290 + 2 * sign(cos(2π * x / 20e3))

ρE_bc = BulkSensibleHeatFlux(coefficient = 1e-3,
                             gustiness = 0.1,
                             surface_temperature = Tˢ)

# output
FluxBoundaryCondition: BulkSensibleHeatFluxFunction(coefficient=0.001, gustiness=0.1)
```
"""
function BulkSensibleHeatFlux(; kwargs...)
    bf = BulkSensibleHeatFluxFunction(; kwargs...)
    return BoundaryCondition(Flux(), bf)
end

"""
    BulkVaporFlux(; coefficient, surface_temperature, surface_relative_humidity=1,
                    moisture_availability=nothing, gustiness=DefaultGustiness())

Create a `FluxBoundaryCondition` for wall moisture flux, on any of the six boundaries.

The specific humidity of the air in contact with the wall is `surface_relative_humidity`
(unity by default, a wet wall) times the saturation value at `surface_temperature` and the
pressure of the air at the wall, `qᵛ⁺ = ϵ pᵛ⁺ / (p - (1 - ϵ) pᵛ⁺)` with `ϵ = Rᵈ / Rᵛ`, so that
saturated air at the temperature of a wet wall exchanges no vapor with it;
`moisture_availability` is the fraction of the wall that is wet, 1 by default.

See [`BulkVaporFluxFunction`](@ref) for details.

# Example

```jldoctest
using Breeze

Tˢ(x, y, t) = 290 + 2 * sign(cos(2π * x / 20e3))

moisture_bc = BulkVaporFlux(coefficient = 1e-3,
                            gustiness = 0.1,
                            surface_temperature = Tˢ)

# output
FluxBoundaryCondition: BulkVaporFluxFunction(coefficient=0.001, gustiness=0.1)
```
"""
function BulkVaporFlux(; kwargs...)
    bf = BulkVaporFluxFunction(; kwargs...)
    return BoundaryCondition(Flux(), bf)
end
