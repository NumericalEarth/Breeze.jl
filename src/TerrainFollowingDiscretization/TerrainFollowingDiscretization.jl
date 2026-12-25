"""
    TerrainFollowingDiscretization

Module implementing terrain-following vertical coordinates via the
[`TerrainFollowingVerticalDiscretization`](@ref) (TFVD) grid type.

TFVD stores a uniform reference vertical coordinate ``r`` and a
formulation (e.g. [`LinearDecay`](@ref) or [`TwoLevelDecay`](@ref)) that defines
the physical altitude

```math
z(x, y, r) = r + h(x, y) \\, b(r) ,
```

where ``h(x, y)`` is the terrain and ``b(r)`` is a decay basis
satisfying ``b(0) = 1`` and ``b(z_\\text{top}) = 0``.

Public API:
  - [`TerrainFollowingVerticalDiscretization`](@ref) — pass as the `z`
    argument to `RectilinearGrid` / `LatitudeLongitudeGrid`.
  - [`LinearDecay`](@ref) (Gal-Chen & Somerville 1975).
  - [`TwoLevelDecay`](@ref) (Schär et al. 2002).
  - [`SLEVEDecay`](@ref) — single-scale decay with a flat upper region.
  - [`materialize_terrain!`](@ref) — fill the formulation's terrain fields
    from a `h(x, y)` function once the grid is built.
  - [`build_terrain_metrics`](@ref) — attach a pressure-gradient stencil.

See `docs/src/terrain_following_coordinates.md` for the math, discrete
operators, well-balancing reference state, and worked examples.
"""
module TerrainFollowingDiscretization

export TerrainMetrics,
       SlopeOutsideInterpolation, SlopeInsideInterpolation,
       TerrainFollowingVerticalDiscretization, LinearDecay, TwoLevelDecay, SLEVEDecay,
       materialize_terrain!, materialize_terrain_with_halos!, build_terrain_metrics, ∂z∂x, ∂z∂y, TerrainFollowingGrid

using Adapt: Adapt, adapt
using Breeze.Utils: Utils as BreezeUtils, TYPEDSIGNATURES_WITH_DEFAULTS, clamp_level
using DocStringExtensions: TYPEDEF
using KernelAbstractions: @kernel, @index
using Oceananigans: Oceananigans, Center, Face, Field, set!
using Oceananigans.Architectures: architecture, on_architecture, CPU
using Oceananigans.Fields: FractionalIndices, interpolate
using Oceananigans.Grids: Flat, topology, znode, rnode, ξnode, ηnode, λnode, φnode, halo_size
using Oceananigans.ImmersedBoundaries: ImmersedBoundaryGrid
using Oceananigans.Models: LagrangianParticleTracking
using Oceananigans.TimeSteppers: AbstractLagrangianParticles
using Oceananigans.Utils: instantiate, launch!
using Oceananigans.BoundaryConditions: fill_halo_regions!
using Oceananigans.Operators: ℑxᶠᵃᵃ, ℑyᵃᶠᵃ, ℑxyᶠᶠᵃ

using Breeze.AtmosphereModels: AtmosphereModels

include("terrain_metrics.jl")
include("terrain_formulations.jl")
include("terrain_following_vertical_discretization.jl")
include("terrain_amg_operators.jl")
include("materialize_terrain.jl")
include("yin_yang_terrain_halos.jl")
include("lagrangian_particles.jl")

end # module
