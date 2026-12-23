# Wall fluxes

The bulk-flux boundary conditions [`BulkDrag`](@ref Breeze.BoundaryConditions.BulkDrag),
[`BulkSensibleHeatFlux`](@ref Breeze.BoundaryConditions.BulkSensibleHeatFlux), and
[`BulkVaporFlux`](@ref Breeze.BoundaryConditions.BulkVaporFlux) compute momentum, heat, and
vapor fluxes through a wall from the wind tangential to it and the difference between the
near-wall air and the wall state. They may be placed on any of the six boundaries of a
bounded domain, so a closed box such as a laboratory cloud chamber, with a warm wet floor,
a cold wet ceiling, and side walls at their own temperature and humidity, is described by
the same conditions as a lower boundary:

```jldoctest walls
using Breeze
using Breeze.BoundaryConditions: BulkDrag, BulkSensibleHeatFlux, BulkVaporFlux

C = 6e-3
T_floor, T_ceiling, T_wall = 299, 280, 285

drag(T) = BulkDrag(coefficient=C, surface_temperature=T)
heat(T) = BulkSensibleHeatFlux(coefficient=C, surface_temperature=T)
vapor(T, ℋ) = BulkVaporFlux(coefficient=C, surface_temperature=T, surface_relative_humidity=ℋ)

# Drag acts on the two momentum components tangential to each wall
ρu_bcs = FieldBoundaryConditions(bottom=drag(T_floor), top=drag(T_ceiling), south=drag(T_wall), north=drag(T_wall))
ρθ_bcs = FieldBoundaryConditions(bottom=heat(T_floor), top=heat(T_ceiling),
                                 west=heat(T_wall), east=heat(T_wall), south=heat(T_wall), north=heat(T_wall))
ρqᵛ_bcs = FieldBoundaryConditions(bottom=vapor(T_floor, 1), top=vapor(T_ceiling, 1),
                                  west=vapor(T_wall, 0.78), east=vapor(T_wall, 0.78),
                                  south=vapor(T_wall, 0.78), north=vapor(T_wall, 0.78))
ρqᵛ_bcs.top

# output
FluxBoundaryCondition: BulkVaporFluxFunction(coefficient=0.006, gustiness=DefaultGustiness())
```

On every wall the fluxes carry heat and vapor into the domain when the wall is warmer or
moister than the adjacent air, and remove the tangential momentum. The wall state may be a
number, a field, or a function of the non-`Flat` coordinates of the wall followed by the time,
as for Oceananigans boundary conditions (`(x, y, t)` on the floor and ceiling, `(y, z, t)` on
the west and east walls, `(x, z, t)` on the south and north walls), evaluated at the wall at
every time step. The
transfer coefficient may be a constant or a [`PolynomialCoefficient`](@ref Breeze.BoundaryConditions.PolynomialCoefficient);
its stability correction applies on the floor and ceiling (with the sign of the bulk
Richardson number reversed under the ceiling) and is neutral on the vertical walls, along
which buoyancy acts tangentially. The temporally filtered surface state of
[`FilteredSurfaceVelocities`](@ref Breeze.BoundaryConditions.FilteredSurfaceVelocities) is
supported on the bottom boundary only.

## Wall humidity

The vapor flux relaxes the humidity of the air toward that of air in contact with the wall,

```math
qᵛˢ = ℋˢ \frac{ϵᵈᵛ pᵛ⁺(Tˢ)}{pˢ - (1 - ϵᵈᵛ) pᵛ⁺(Tˢ)} ,
```

with the relative humidity ``ℋˢ`` at the wall, the wall temperature ``Tˢ``, the air pressure ``pˢ``
at the wall, and ``ϵᵈᵛ = Rᵈ / Rᵛ``
([`saturation_total_specific_moisture`](@ref Breeze.AtmosphereModels.Diagnostics.saturation_total_specific_moisture)).
The denominator accounts for the dry air that the vapor displaces. Saturated air at the
temperature of a wet wall then exchanges no vapor with it, and the flux and the stability
correction of a `PolynomialCoefficient` see the same wall. Without the displacement,
``ϵᵈᵛ pᵛ⁺ / pˢ`` is smaller by the fraction ``(1 - ϵᵈᵛ) pᵛ⁺ / pˢ``, 1.3% at 300 K and 1000 hPa.
This applies to every model with a [`BulkVaporFlux`](@ref Breeze.BoundaryConditions.BulkVaporFlux),
whatever its dynamics.

## Gustiness

In light wind the resolved wind no longer carries the turbulent exchange at the wall: the
convective eddies and gusts the model does not resolve do. The bulk fluxes add a gustiness
``Uᵍ`` to the resolved wind, ``Ũ = \sqrt{u² + v² + Uᵍ²}``, and the same ``Ũ`` enters the
stability-dependent [`PolynomialCoefficient`](@ref Breeze.BoundaryConditions.PolynomialCoefficient),
both its neutral value and its bulk Richardson number ``Riᴮ = g h Δθᵥ / (θᵥ Ũ²)``, so that the
coefficient describes the surface layer the flux sees. The gustiness may be a constant speed or
a [`TKEGustiness`](@ref Breeze.BoundaryConditions.TKEGustiness), which estimates it from the
subgrid turbulent kinetic energy ``e`` next to the wall as ``Uᵍ = \max(c \sqrt{e}, Uᵍ_{min})``.
A bulk flux constructed without a gustiness takes a `TKEGustiness` in a model with a
`TKEBasedTurbulenceClosure`, and no gustiness otherwise:

```jldoctest walls
using Breeze.BoundaryConditions: DefaultGustiness, materialize_gustiness

materialize_gustiness(DefaultGustiness(), TKEBasedTurbulenceClosure())

# output
TKEGustiness{Float64}(coefficient=0.816497, minimum=0.5)
```

```@docs
Breeze.BoundaryConditions.BulkDrag
Breeze.BoundaryConditions.BulkSensibleHeatFlux
Breeze.BoundaryConditions.BulkVaporFlux
```
