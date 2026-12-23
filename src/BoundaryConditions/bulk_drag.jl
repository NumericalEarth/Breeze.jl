#####
##### BulkDragFunction for momentum fluxes
#####

struct BulkDragFunction{D, S, C, G, T, FV, TC}
    direction :: D
    side :: S                  # Set during materialization (nothing pre-materialize)
    coefficient :: C
    gustiness :: G
    surface_temperature :: T
    filtered_velocities :: FV  # Nothing or FilteredSurfaceVelocities
    thermodynamic_constants :: TC
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Create a bulk drag function for computing wall momentum fluxes using bulk aerodynamic
formulas. The momentum flux is computed in the same form as the scalar bulk fluxes,

```math
Jᵘ = - qᵈ ρˢ Cᴰ |U| u
```

where `Cᴰ` is the drag coefficient, `|U| = √(u² + v² + Uᵍ²)` is the wind speed
tangential to the wall together with the gustiness `Uᵍ`, `u` is the
velocity component at the first cell face, and `ρˢ` is the surface density computed from
the surface pressure and surface temperature. Monin–Obukhov similarity is a profile law
for `u` (not `ρu`), so using `u` here keeps the formulation consistent with the similarity
theory underlying `Cᴰ`. The stress acts on the air mixture while the flux lands on the
continuity-density-weighted momentum, so it carries the near-wall `qᵈ = ρᵈ / ρ`, as the interior
pressure gradient and gravity do; `qᵈ = 1` on the anelastic core.

The drag may be placed on any of the six boundaries of a bounded domain, on either of the
two momentum components tangential to that wall: `ρu` and `ρv` on the bottom and top,
`ρv` and `ρw` on the west and east, `ρu` and `ρw` on the south and north. The sign above
is for the bottom; on every wall the drag removes tangential momentum from the domain.
Under split-explicit dynamics with a vertically-implicit turbulence closure, unfiltered
vertical bulk drag freezes the transfer velocity `γ⁻ = qᵈ ρˢ Cᴰ |U|` at stage entry and
damps `u⁺` implicitly in the vertical diffusion solve, so the stage-applied stress is
`∓γ⁻ u⁺` whereas `getbc` evaluates the stateless instantaneous formula at whatever state
it receives.

When a [`FilteredSurfaceVelocities`](@ref) is supplied via `filtered_velocities`,
*every* field entering the formula — the wind speed `|U|`, the velocity `u`, and the
surface-layer virtual potential temperature difference `Δθᵥ` used in stability — is read from the filtered
state. The surface density `ρˢ` is computed from the (slowly varying) surface
temperature and pressure and is not filtered. Temporal filtering of the matching
velocity is used to mitigate log-layer mismatch in wall-modeled large-eddy
simulations, where the spurious correlation between the instantaneous friction
velocity and matching-velocity fluctuations otherwise biases the surface stress
([Nishizawa & Kitamura (2018)](@cite NishizawaKitamura2018);
[Shin, Yang & Howland (2025)](@cite ShinYangHowland2025)). Filtering is supported
on the bottom boundary only.

# Monin–Obukhov consistency

`ρˢ` is computed from the surface temperature and the live model pressure extrapolated
hydrostatically from the first cell center to the bottom face. It is therefore a true
surface density that follows both terrain and changes in the model state.

# Default surface temperature

If the user does not supply `surface_temperature`, materialization calls
`default_drag_surface_temperature(dynamics, …)`. The default exists for
`AnelasticDynamics` (recovered from the reference state via Exner) but raises
for `CompressibleDynamics`, which has no equivalent reference profile — pass
`surface_temperature` explicitly in that case.

# Keyword Arguments

- `direction`: The direction of the momentum component (`XDirection()`, `YDirection()`,
               or `ZDirection()`). If `nothing`, the direction is inferred from the field
               location during boundary condition regularization.
- `coefficient`: The drag coefficient (default: `1e-3`). Can be a constant or a
  [`PolynomialCoefficient`](@ref) for wind and stability-dependent transfer coefficients.
- `gustiness`: The gustiness `Uᵍ` added to the resolved wind, in the flux and in a
  [`PolynomialCoefficient`](@ref) alike: a number, a [`TKEGustiness`](@ref), or the default
  [`DefaultGustiness`](@ref), which the model replaces with a `TKEGustiness` under a
  `TKEBasedTurbulenceClosure` and with `0` otherwise.
- `surface_temperature`: Surface temperature, used to compute `ρˢ` and required when
  using `PolynomialCoefficient` with stability correction. Can be a `Field`,
  `Function`, or `Number`. A function takes the non-`Flat` coordinates of the wall followed
  by the time, as for Oceananigans boundary conditions: `(x, y, t)` on the bottom and top,
  `(y, z, t)` on the west and east, `(x, z, t)` on the south and north.
  (default: `nothing`)
- `filtered_velocities`: A [`FilteredSurfaceVelocities`](@ref) for temporally filtered
  wind speed, near-surface velocity, and `θᵥ` in the bulk formula. If `nothing`
  (default), instantaneous fields are used.
"""
function BulkDragFunction(; direction=nothing, coefficient=1e-3, gustiness=DefaultGustiness(),
                            surface_temperature=nothing, filtered_velocities=nothing)
    if coefficient isa PolynomialCoefficient && isnothing(surface_temperature)
        throw(ArgumentError("surface_temperature keyword argument must be provided when configuring BulkDrag with a PolynomialCoefficient"))
    end
    return BulkDragFunction(direction, nothing, coefficient, gustiness, surface_temperature,
                            filtered_velocities, nothing)
end

const XDirectionBulkDragFunction = BulkDragFunction{<:XDirection}
const YDirectionBulkDragFunction = BulkDragFunction{<:YDirection}
const ZDirectionBulkDragFunction = BulkDragFunction{<:ZDirection}
const DirectedBulkDragFunction = Union{XDirectionBulkDragFunction, YDirectionBulkDragFunction, ZDirectionBulkDragFunction}

Adapt.adapt_structure(to, df::BulkDragFunction) =
    BulkDragFunction(Adapt.adapt(to, df.direction),
                     Adapt.adapt(to, df.side),
                     Adapt.adapt(to, df.coefficient),
                     Adapt.adapt(to, df.gustiness),
                     Adapt.adapt(to, df.surface_temperature),
                     Adapt.adapt(to, df.filtered_velocities),
                     Adapt.adapt(to, df.thermodynamic_constants))

function Base.summary(df::BulkDragFunction)
    s = string("BulkDragFunction(direction=", summary(df.direction),
               ", coefficient=", df.coefficient,
               ", gustiness=", prettysummary(df.gustiness))
    if !isnothing(df.filtered_velocities)
        s *= string(", filtered_velocities=", summary(df.filtered_velocities))
    end
    return s * ")"
end

#####
##### getbc for BulkDragFunction
#####
##### Jᵘ = ∓ qᵈ ρˢ Cᴰ Ũ u, mirroring the scalar bulk flux form, with the sign that removes
##### tangential momentum through the wall (see `outward_flux_sign`). `u` is read from the
##### filtered field at the appropriate face location when filtering is enabled.
#####

@inline function bulk_drag_transfer_velocity(df::BulkDragFunction, ℓ::Integer, m::Integer,
                                             grid::AbstractGrid, clock, model_fields, dynamics_fields)
    fields = surface_layer_state(model_fields, dynamics_fields)
    side = df.side
    i, j, k = near_wall_indices(ℓ, m, grid, side)
    Tˢ = wall_value(ℓ, m, grid, side, df.surface_temperature, clock)
    U² = wall_wind_speed²(i, j, k, grid, side, df.direction, fields, df.filtered_velocities)
    Uᵍ² = gustiness_squared(i, j, k, grid, df.gustiness, fields)
    Ũ = sqrt(U² + Uᵍ²)
    constants = df.thermodynamic_constants
    pˢ = wall_air_pressure(i, j, k, grid, side, df.direction, fields, constants)
    ρˢ = surface_density(pˢ, Tˢ, constants)
    Cᴰ = bulk_coefficient(i, j, k, grid, side, df.coefficient, fields, Tˢ, df.filtered_velocities, pˢ, Uᵍ²)
    qᵈ = @inbounds fields.ρᵈ[i, j, k] / fields.ρ[i, j, k]
    γ = qᵈ * ρˢ * Cᴰ * Ũ
    return γ, fields, i, j, k
end

@inline function OceananigansBC.getbc(df::BulkDragFunction, ℓ::Integer, m::Integer,
                                      grid::AbstractGrid, clock, model_fields, dynamics_fields)
    γ, fields, i, j, k = bulk_drag_transfer_velocity(df, ℓ, m, grid, clock, model_fields, dynamics_fields)
    u = near_wall_velocity(i, j, k, grid, df.side, df.direction, fields, df.filtered_velocities)
    return outward_flux_sign(df.side) * γ * u
end

const BulkDragBoundaryCondition = BoundaryCondition{<:Flux, <:BulkDragFunction}

# With instantaneous velocities the drag is linear in the near-wall velocity, `J = λ u` with
# `λ = ± γ` (see `AtmosphereModels.specific_flux_split`): no explicit flux, and a deferred
# split-explicit solve takes all of it implicitly on the live post-loop velocity
# `ϕ⁺ / ρᵈ⁺_stag`, guaranteeing passivity and thin-cell stability. The speed in `γ` is lagged,
# as in Oceananigans' `BulkDragFunction`.
const UnfilteredExplicitBulkDragBC =
    BoundaryCondition{<:Flux{<:ExplicitTimeDiscretization}, <:BulkDragFunction{<:Any, <:Any, <:Any, <:Any, <:Any, Nothing}}

AtmosphereModels.has_explicit_flux(::UnfilteredExplicitBulkDragBC) = false
AtmosphereModels.has_specific_implicit_flux_coefficient(::UnfilteredExplicitBulkDragBC) = true

@inline function AtmosphereModels.specific_flux_split(bc::UnfilteredExplicitBulkDragBC, boundary, i, j, k,
                                                      grid, c, clock, model_fields, dynamics_fields)
    df = bc.condition
    γ = first(bulk_drag_transfer_velocity(df, i, j, grid, clock, model_fields, dynamics_fields))
    return zero(γ), outward_flux_sign(df.side) * γ
end

#####
##### Convenient constructor
#####

"""
    BulkDrag(; direction=nothing, coefficient=1e-3, gustiness=DefaultGustiness(), surface_temperature=nothing)

Create a `FluxBoundaryCondition` for wall momentum drag, on any of the six boundaries.

See [`BulkDragFunction`](@ref) for details.

# Examples

```jldoctest bulkdrag
using Breeze

drag = BulkDrag(coefficient=1e-3, gustiness=0.1)

# output
FluxBoundaryCondition: BulkDragFunction(direction=Nothing, coefficient=0.001, gustiness=0.1)
```

Or with explicit direction, e.g., `XDirection()` for u:

```jldoctest bulkdrag
using Oceananigans.Grids: XDirection

u_drag = BulkDrag(direction=XDirection(), coefficient=1e-3)
ρu_bcs = FieldBoundaryConditions(bottom=u_drag)

# output
Oceananigans.FieldBoundaryConditions, with boundary conditions
├── west: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── east: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── south: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── north: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── bottom: FluxBoundaryCondition: BulkDragFunction(direction=XDirection(), coefficient=0.001, gustiness=DefaultGustiness())
├── top: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
└── immersed: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
```

and similarly for `YDirection` for v. The same condition may be placed on the walls of a
closed box; the direction is inferred from the momentum component it is attached to:

```jldoctest bulkdrag
drag = BulkDrag(coefficient=1e-3)
ρv_bcs = FieldBoundaryConditions(west=drag, east=drag, bottom=drag, top=drag)

# output
Oceananigans.FieldBoundaryConditions, with boundary conditions
├── west: FluxBoundaryCondition: BulkDragFunction(direction=Nothing, coefficient=0.001, gustiness=DefaultGustiness())
├── east: FluxBoundaryCondition: BulkDragFunction(direction=Nothing, coefficient=0.001, gustiness=DefaultGustiness())
├── south: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── north: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
├── bottom: FluxBoundaryCondition: BulkDragFunction(direction=Nothing, coefficient=0.001, gustiness=DefaultGustiness())
├── top: FluxBoundaryCondition: BulkDragFunction(direction=Nothing, coefficient=0.001, gustiness=DefaultGustiness())
└── immersed: DefaultBoundaryCondition (FluxBoundaryCondition: nothing)
```
"""
function BulkDrag(; kwargs...)
    df = BulkDragFunction(; kwargs...)
    return BoundaryCondition(Flux(), df)
end
