#####
##### Terrain-following coordinate physics for compressible dynamics
#####
##### For terrain-following coordinates, three modifications are needed:
#####
##### 1. Contravariant vertical velocity w̃ replaces w in vertical transport
##### 2. Horizontal pressure gradient includes terrain correction
##### 3. Density tendency uses ρw̃ instead of ρw
#####
##### The contravariant vertical velocity is:
#####   w̃ = w - (∂z/∂x)_r · u - (∂z/∂y)_r · v
#####
##### The terrain-corrected horizontal pressure gradient is:
#####   (∂p/∂x)_z = (∂p/∂x)_r - (∂z/∂x)_r · (∂p/∂z)
#####
##### On terrain-following grids the generalized derivatives (∂xᶠᶜᶜ, ∂yᶜᶠᶜ)
##### include the chain-rule correction, so they compute (∂ϕ/∂x)_z directly.
##### The SlopeOutsideInterpolation PG delegates to these operators (the
##### substep loop to their topology-aware copies ∂xTᶠᶜᶜ, ∂yTᶜᶠᶜ below, which
##### read no halos). The SlopeInsideInterpolation PG uses δx/Δx
##### (computational-coordinate derivative) with the slope multiplied inside
##### the interpolation stencil.
#####

using Oceananigans: architecture
using Oceananigans.AbstractOperations: KernelFunctionOperation
using Oceananigans.Architectures: on_architecture
using Oceananigans.Utils: MultiRegionObject
using Oceananigans.Fields: Field, OneField, ZeroField, interior, set!
using Oceananigans.Operators: ∂xᶠᶜᶜ, ∂yᶜᶠᶜ, δxᶠᶜᶜ, δyᶜᶠᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ, ∂zᶜᶜᶠ,
                              ∂x_zᶠᶜᶜ, ∂y_zᶜᶠᶜ
using Oceananigans.BoundaryConditions: fill_halo_regions!, fill_bottom_and_top_halo!, NormalFlowBoundaryCondition,
                                      FieldBoundaryConditions, BoundaryCondition, MultiRegionCommunication
using Oceananigans: instantiated_location
using Oceananigans.Grids: halo_size, inflate_halo_size

using Breeze.TerrainFollowingDiscretization: TerrainMetrics, SlopeOutsideInterpolation,
                                              SlopeInsideInterpolation,
                                              TerrainFollowingGrid, ∂z∂x, ∂z∂y,
                                              interior_ℑzᵃᵃᶜ
using Breeze.Thermodynamics: evaluate_profile, integrate_exner_column!, vertical_distance_to_face,
                             newton_hydrostatic_pressure, moist_reference_constants,
                             moist_hydrostatic_pressure, VaporEquivalentExponent
using Breeze.Solvers: FixedIterations
using Breeze.AtmosphereModels: tendency_kernel_parameters, extended_tendency_faces

#####
##### Terrain-aware type alias
#####

const TerrainCompressibleDynamics = CompressibleDynamics{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:TerrainMetrics}
const TerrainCompressibleModel = AtmosphereModel{<:TerrainCompressibleDynamics}

# Vertical transport on terrain-following grids goes through the tilted coordinate surfaces:
# momentum advects with the contravariant momentum ρw̃ (see `advecting_momentum` below), so the
# adaptive-implicit vertical-advection split partitions the contravariant velocity w̃.
@inline AtmosphereModels.advecting_vertical_velocity(dynamics::TerrainCompressibleDynamics, velocities) =
    dynamics.contravariant_vertical_velocity

# Callable piecewise-linear vertical profile: `profile(z)` interpolates `values` against `heights`
# (bottom-to-top) and holds the end values constant outside their range. Subtypes `Function` so
# `evaluate_profile` accepts it wherever a z-dependent reference profile is expected.
struct HorizontalMeanProfile{H, V} <: Function
    heights :: H
    values :: V
end

function (profile::HorizontalMeanProfile)(z)
    heights = profile.heights
    values = profile.values

    z ≤ heights[1] && return values[1]

    for k in 2:length(heights)
        if z ≤ heights[k]
            lower_height = heights[k-1]
            upper_height = heights[k]
            weight = (z - lower_height) / (upper_height - lower_height)
            return (1 - weight) * values[k-1] + weight * values[k]
        end
    end

    return values[end]
end

# Makes a vertical profile (a `Number`, a callable φ(z), or a `HorizontalMeanProfile`) settable onto
# a `Field` of any dimensionality: only the last node coordinate, the physical height, is used.
# Subtypes `Function` so `set!` takes its function-evaluation path (host evaluation, one transfer).
struct HeightProfile{P} <: Function
    profile :: P
end

@inline (hp::HeightProfile)(coordinates...) = evaluate_profile(hp.profile, last(coordinates))

@inline physical_heightᶜᶜᶜ(i, j, k, grid) = znode(i, j, k, grid, Center(), Center(), Center())

# Horizontal mean at constant *physical* height: a per-k average on a terrain-following grid would
# blend valley-floor and mountain-top air. Columns are interpolated onto the columnwise minima of
# the level-k center heights (the lowest-terrain column's levels, so nothing extrapolates above its
# top). A column whose terrain rises above a height contributes nothing to that height's mean
# (indicator field); extending it downward instead would bias the mean towards near-surface air.
function horizontal_mean_profile(field)
    grid = field.grid
    arch = architecture(grid)
    Nz = size(grid, 3)

    # Reduce over both horizontal dimensions to get one profile across regions.
    # On a Yin-Yang grid the sums weight each cell by its owned fraction.
    z = KernelFunctionOperation{Center, Center, Center}(physical_heightᶜᶜᶜ, grid)
    z̄ = minimum(z; dims=(1, 2))

    φ̂ = CenterField(grid)
    contributions = CenterField(grid)
    @apply_regionally launch!(arch, grid, :xy, _interpolate_columns_to_heights!, φ̂, contributions, field, z̄, grid, Nz)

    φ_sum = sum(φ̂; dims=(1, 2))
    contribution_sum = sum(contributions; dims=(1, 2))

    heights = vec(Array(interior(z̄)))
    values = vec(Array(interior(φ_sum))) ./ vec(Array(interior(contribution_sum)))

    return HorizontalMeanProfile(heights, values)
end

# Interpolate each column of `φ` onto the common heights `z̄`, piecewise-linearly in physical
# height, and record which columns contribute (those whose lowest cell center lies at or below the
# target height — the others are inside the terrain there). `m`, the highest cell center at or below
# z̄[k], never decreases with `k` (both the column's centers and z̄ increase), so it advances
# monotonically: O(Nz) per column. The `&` is deliberate (not `&&`): both operands are cheap, and a
# non-short-circuiting comparison keeps the loop free of nested branches on the GPU.
@kernel function _interpolate_columns_to_heights!(φ̂, contributions, φ, z̄, grid, Nz)
    i, j = @index(Global, NTuple)

    lowest_center = physical_heightᶜᶜᶜ(i, j, 1, grid)
    m = 1

    for k in 1:Nz
        @inbounds z★ = z̄[1, 1, k]

        while (m < Nz) & (physical_heightᶜᶜᶜ(i, j, min(m + 1, Nz), grid) ≤ z★)
            m += 1
        end

        m⁺ = min(m + 1, Nz)
        zᵐ = physical_heightᶜᶜᶜ(i, j, m, grid)
        zᵐ⁺ = physical_heightᶜᶜᶜ(i, j, m⁺, grid)

        # `max(…, eps)` guards the m = Nz case, where zᵐ⁺ = zᵐ and z★ = zᵐ, so the weight is 0.
        Δz = max(zᵐ⁺ - zᵐ, eps(zᵐ))
        w = clamp((z★ - zᵐ) / Δz, 0, 1)
        φ★ = (1 - w) * @inbounds(φ[i, j, m]) + w * @inbounds(φ[i, j, m⁺])

        contributes = z★ ≥ lowest_center
        @inbounds begin
            φ̂[i, j, k] = ifelse(contributes, φ★, zero(φ★))
            contributions[i, j, k] = ifelse(contributes, 1, 0)
        end
    end
end

#####
##### Compute contravariant vertical velocity and momentum
#####

# Contravariant vertical velocity w̃ = w - (∂z/∂x)ᵣ u - (∂z/∂y)ᵣ v (the component normal to the
# terrain-following coordinate surfaces) and the matching momentum ρw̃, from the Cartesian fields.
function compute_contravariant_velocity!(model::TerrainCompressibleModel)
    grid = model.grid
    arch = architecture(grid)
    dynamics = model.dynamics
    w̃ = dynamics.contravariant_vertical_velocity
    ρw̃ = dynamics.contravariant_vertical_momentum

    @apply_regionally launch!(arch, grid, :xyz,
            _compute_contravariant_velocity!,
            w̃, ρw̃,
            grid, model.momentum, dynamics.dry_density)

    # The terrain kinematic BC (w̃ = 0 at the surface) is enforced declaratively:
    # `ρw` carries a NormalFlow bottom BC ρw|₁ = slopeₓ·ρu + slopeᵧ·ρv (see
    # `terrain_kinematic_bottom_ρw`), applied by `fill_halo_regions!(model.momentum, …)`
    # before this kernel runs. Because the slope/interpolation here matches that BC,
    # ρw̃|₁ = ρw|₁ − slope·ρu = 0 falls out automatically — no imperative bottom-face
    # zeroing (and no one-shot IC kernel) required.
    fill_halo_regions!(w̃)
    fill_halo_regions!(ρw̃)

    return nothing
end

@kernel function _compute_contravariant_velocity!(w̃, ρw̃, grid, momentum, density)
    i, j, k = @index(Global, NTuple)

    # Terrain slopes (∂z/∂x, ∂z/∂y)_r at (Center, Center, Face), from the grid
    # operator (which carries the formulation decay).
    slope_x = terrain_slope_x_ccf(i, j, k, grid)
    slope_y = terrain_slope_y_ccf(i, j, k, grid)

    # Momentum interpolated to (Center, Center, Face).
    # ρu is at (Face, Center, Center) → ℑx then ℑz to (Center, Center, Face)
    ρu_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑxᶜᵃᵃ, momentum.ρu)
    ρv_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑyᵃᶜᵃ, momentum.ρv)
    @inbounds ρw_ccf = momentum.ρw[i, j, k]

    # Contravariant vertical momentum (primary quantity)
    ρw̃_ijk = ρw_ccf - slope_x * ρu_ccf - slope_y * ρv_ccf

    # Diagnose velocity from momentum for discrete consistency: ρ_face · w̃ ≡ ρw̃
    ρ_ccf = ℑzᵃᵃᶠ(i, j, k, grid, density)
    w̃_ijk = ρw̃_ijk / ρ_ccf

    @inbounds begin
        w̃[i, j, k] = w̃_ijk
        ρw̃[i, j, k] = ρw̃_ijk
    end
end

#####
##### Transport velocity/momentum interface for terrain-following coordinates
#####

function AtmosphereModels.transport_velocities(model::TerrainCompressibleModel)
    w̃ = model.dynamics.contravariant_vertical_velocity
    u = model.velocities.u
    v = model.velocities.v
    return (; u, v, w=w̃)
end

function outer_step_start_transport_velocities(model::TerrainCompressibleModel)
    w̃ = model.dynamics.contravariant_vertical_velocity
    u = model.velocities.u
    v = model.velocities.v
    return (; u, v, w=w̃)
end

function AtmosphereModels.advecting_momentum(model::TerrainCompressibleModel)
    ρw̃ = model.dynamics.contravariant_vertical_momentum
    ρu = model.momentum.ρu
    ρv = model.momentum.ρv
    return (; ρu, ρv, ρw=ρw̃)
end

#####
##### Terrain-specialized acoustic substep helpers
#####

# The chain rule of `Oceananigans.Operators.∂xᶠᶜᶜ` on a terrain-following grid (see
# `TerrainFollowingDiscretization/terrain_amg_operators.jl`), with each halo-reading primitive
# replaced by its topology-aware version from `acoustic_substepping.jl`, so the substep loop needs
# no halo fills: same arithmetic in the interior, and on the boundaries the images the fills made.
# The slope ∂x_z reads the grid's own (static, filled) halos.
# TODO: move to Oceananigans with the topology-aware operators of `acoustic_substepping.jl`.
@inline δxWᶠᵃᵃ(i, j, k, grid, f, args...) = δxWᶠᵃᵃ(i, j, k, grid, grid.z.walls.x, f, args...)
@inline δyWᵃᶠᵃ(i, j, k, grid, f, args...) = δyWᵃᶠᵃ(i, j, k, grid, grid.z.walls.y, f, args...)
@inline ℑxWᶠᵃᵃ(i, j, k, grid, f, args...) = ℑxWᶠᵃᵃ(i, j, k, grid, grid.z.walls.x, f, args...)
@inline ℑyWᵃᶠᵃ(i, j, k, grid, f, args...) = ℑyWᵃᶠᵃ(i, j, k, grid, grid.z.walls.y, f, args...)

# `δxTᶠᵃᵃ`, `δyTᵃᶠᵃ`, `ℑxTᶠᵃᵃ`, `ℑyTᵃᶠᵃ` with the closed walls found in the grid's stored masks (`wall_masks`): the same
# values. The value beyond a wall is read but never used, so it may be anything.
@inline δxWᶠᵃᵃ(i, j, k, grid, ::Nothing, f, args...) = δxTᶠᵃᵃ(i, j, k, grid, f, args...)
@inline δyWᵃᶠᵃ(i, j, k, grid, ::Nothing, f, args...) = δyTᵃᶠᵃ(i, j, k, grid, f, args...)
@inline ℑxWᶠᵃᵃ(i, j, k, grid, ::Nothing, f, args...) = ℑxTᶠᵃᵃ(i, j, k, grid, f, args...)
@inline ℑyWᵃᶠᵃ(i, j, k, grid, ::Nothing, f, args...) = ℑyTᵃᶠᵃ(i, j, k, grid, f, args...)

@inline δxWᶠᵃᵃ(i, j, k, grid, walls::AbstractArray, f, args...) =
    @inbounds ifelse(walls[i, j, 1] == 0, δxᶠᵃᵃ(i, j, k, grid, f, args...), zero(grid))
@inline δyWᵃᶠᵃ(i, j, k, grid, walls::AbstractArray, f, args...) =
    @inbounds ifelse(walls[i, j, 1] == 0, δyᵃᶠᵃ(i, j, k, grid, f, args...), zero(grid))

@inline ℑxWᶠᵃᵃ(i, j, k, grid, walls::AbstractArray, f, args...) =
    @inbounds average_beside_wall(walls[i, j, 1], f(i - 1, j, k, grid, args...), f(i, j, k, grid, args...), grid)
@inline ℑyWᵃᶠᵃ(i, j, k, grid, walls::AbstractArray, f, args...) =
    @inbounds average_beside_wall(walls[i, j, 1], f(i, j - 1, k, grid, args...), f(i, j, k, grid, args...), grid)

@inline average_beside_wall(wall, left, right, grid) =
    convert(eltype(grid), 0.5) * (ifelse(wall == 1, right, left) + ifelse(wall == -1, left, right))

@inline function ∂xTᶠᶜᶜ(i, j, k, grid::TerrainFollowingGrid, f, args...)
    ∂x_at_r = δxWᶠᵃᵃ(i, j, k, grid, f, args...) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_f = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑxWᶠᵃᵃ, ∂zTᶜᶜᶠ, f, args...)
    ∂x_z = ∂x_zᶠᶜᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_f
end

@inline function ∂yTᶜᶠᶜ(i, j, k, grid::TerrainFollowingGrid, f, args...)
    ∂y_at_r = δyWᵃᶠᵃ(i, j, k, grid, f, args...) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    ∂z_f = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑyWᵃᶠᵃ, ∂zTᶜᶜᶠ, f, args...)
    ∂y_z = ∂y_zᶜᶠᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_f
end

# Divergence damping differentiates at constant physical height.
@inline x_damping_gradient(i, j, k, grid::TerrainFollowingGrid, args...) = ∂xTᶠᶜᶜ(i, j, k, grid, args...)
@inline y_damping_gradient(i, j, k, grid::TerrainFollowingGrid, args...) = ∂yTᶜᶠᶜ(i, j, k, grid, args...)

function initialize_vertical_momentum_perturbation!(substepper, model::TerrainCompressibleModel, Uᴸ_outer,
                                                    residual = nothing)
    grid = model.grid
    arch = architecture(grid)
    @apply_regionally launch!(arch, grid, :xyz, _initialize_terrain_vertical_momentum_perturbation!,
            substepper.momentum_perturbation.w,
            Uᴸ_outer.ρu, Uᴸ_outer.ρv, Uᴸ_outer.ρw,
            model.momentum.ρu, model.momentum.ρv, model.momentum.ρw,
            grid, residual)
    return nothing
end

@kernel function _initialize_terrain_vertical_momentum_perturbation!(ρw̃′,
                                                                     ρu_outer, ρv_outer, ρw_outer,
                                                                     ρu_stage, ρv_stage, ρw_stage,
                                                                     grid, residual)
    i, j, k = @index(Global, NTuple)
    ρw̃_outer = terrain_vertical_transport_momentum(i, j, k, grid,
                                                    ρu_outer, ρv_outer, ρw_outer)
    ρw̃_stage = terrain_vertical_transport_momentum(i, j, k, grid,
                                                    ρu_stage, ρv_stage, ρw_stage)
    @inbounds ρw̃′[i, j, k] = with_terrain_residual(ρw̃_outer - ρw̃_stage, i, j, k, grid, residual)
end

# What the rounded start state lacks of the exact one (see `start_state_residual`), as a
# contravariant momentum: the transform is linear.
@inline with_terrain_residual(ρw̃′, i, j, k, grid, ::Nothing) = ρw̃′
@inline with_terrain_residual(ρw̃′, i, j, k, grid, residual) =
    ρw̃′ + terrain_vertical_transport_momentum(i, j, k, grid, residual.ρu, residual.ρv, residual.ρw)

fill_residual_halos!(residual::NamedTuple, model::TerrainCompressibleModel) = fill_residual_field_halos!(residual, model.grid)

@inline function ∇ˣp′(i, j, k, grid,
                                                dynamics::TerrainCompressibleDynamics,
                                                ρθ′, Cᴸ)
    stencil = dynamics.terrain_metrics.pressure_gradient_stencil
    return terrain_x_linearized_pressure_gradient(i, j, k, grid, dynamics,
                                                  stencil, ρθ′, Cᴸ)
end

@inline function ∇ʸp′(i, j, k, grid,
                                                dynamics::TerrainCompressibleDynamics,
                                                ρθ′, Cᴸ)
    stencil = dynamics.terrain_metrics.pressure_gradient_stencil
    return terrain_y_linearized_pressure_gradient(i, j, k, grid, dynamics,
                                                  stencil, ρθ′, Cᴸ)
end

# On a TerrainFollowingVerticalDiscretization grid the coordinate owns the
# slope: take (∂z/∂x)_r from the grid operator (which carries the formulation's
# decay — linear for LinearDecay, sinh for TwoLevelDecay) and interpolate the x-face
# value to (Center, Center) at the z-face.
# Use Oceananigans' stagger interpolators (`ℑxᶜᵃᵃ`/`ℑyᵃᶜᵃ`) instead of a
# manual `(idx, idx+1)/2` average: those handle Flat dimensions correctly.
# The naive form reads `∂z∂y(i, j+1, …)` which is out-of-bounds on a Flat-y
# grid (Ny = 1, no y halo) and returns uninitialised memory — which then
# propagates as NaN through `compute_contravariant_velocity!` and the rest
# of the substep. `ℑyᵃᶜᵃ` on a Flat-y grid collapses to a no-op.
@inline terrain_slope_x_ccf(i, j, k, grid::TerrainFollowingGrid) =
    ℑxᶜᵃᵃ(i, j, k, grid, ∂z∂x, Face())

@inline terrain_slope_y_ccf(i, j, k, grid::TerrainFollowingGrid) =
    ℑyᵃᶜᵃ(i, j, k, grid, ∂z∂y, Face())

#####
##### Bottom kinematic boundary condition for ρw (declarative, dispatch-selected)
#####
##### "No flow through the terrain surface" is, in contravariant form,
#####   ρw̃ = ρw - slopeₓ·ρu - slopeᵧ·ρv = 0   at the bottom face,
##### i.e. the Cartesian vertical momentum follows the terrain:
#####   ρw|₁ = slopeₓ·ρu + slopeᵧ·ρv .
##### We impose this as a `NormalFlowBoundaryCondition` on `ρw` whose value is computed
##### from the live momentum at fill time. `fill_halo_regions!(model.momentum,
##### clock, fields(model))` runs every `update_state!`/substep, so the surface
##### stays kinematically balanced at the IC and throughout the run — replacing the
##### previous one-shot IC kernel and the imperative bottom-face zeroing. The slope
##### and interpolation match `compute_contravariant_velocity!`, so ρw̃|₁ = 0 to
##### machine precision. The perturbation fields keep their impenetrable defaults
##### (the substepper deliberately does not inherit this BC; see the §"acoustic
##### substep" note on issue #716).

@inline function terrain_kinematic_bottom_ρw(i, j, grid, clock, model_fields)
    slope_x = terrain_slope_x_ccf(i, j, 1, grid)
    slope_y = terrain_slope_y_ccf(i, j, 1, grid)
    ρu_ccf  = ℑzᵃᵃᶠ(i, j, 1, grid, ℑxᶜᵃᵃ, model_fields.ρu)
    ρv_ccf  = ℑzᵃᵃᶠ(i, j, 1, grid, ℑyᵃᶜᵃ, model_fields.ρv)
    return slope_x * ρu_ccf + slope_y * ρv_ccf
end

# Dispatch the ρw bottom boundary condition on the grid type: terrain-following
# grids get the kinematic normal-flow BC; every other grid keeps the BCs it was given
# (impenetrable bottom by default). The terrain BC sets only the bottom; the top
# (impenetrable lid) and horizontal sides take their usual regularised defaults.
terrain_ρw_boundary_conditions(grid, ρw_bcs) = ρw_bcs
terrain_ρw_boundary_conditions(::TerrainFollowingGrid, ρw_bcs) = kinematic_bottom_ρw_boundary_conditions(ρw_bcs)

kinematic_bottom_ρw_boundary_conditions(ρw_bcs) =
    FieldBoundaryConditions(; west = ρw_bcs.west, east = ρw_bcs.east,
                              south = ρw_bcs.south, north = ρw_bcs.north,
                              bottom = NormalFlowBoundaryCondition(terrain_kinematic_bottom_ρw; discrete_form = true),
                              top = ρw_bcs.top, immersed = ρw_bcs.immersed)

# On a `MultiRegionGrid` (e.g. Yin-Yang panels with terrain) the boundary conditions are held per
# panel, so the kinematic bottom is installed panel by panel and the panel-seam conditions are kept.
kinematic_bottom_ρw_boundary_conditions(ρw_bcs::MultiRegionObject) =
    construct_regionally(kinematic_bottom_ρw_boundary_conditions, ρw_bcs)

# ρw̃ = ρw - slopeₓ·ρu - slopeᵧ·ρv, so the force on ρw̃ collects the horizontal pressure forces *as
# they act on ρu and ρv*: each gradient is weighted by qᵈ at its own x/y face, then interpolated.
# Weighting after the interpolation would put the contravariant projection out of step with the
# ρu and ρv updates.
@inline dry_mass_weightedᶠᶜᶜ(i, j, k, grid, dynamics, gradient, args...) =
    AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, dynamics) * gradient(i, j, k, grid, dynamics, args...)

@inline dry_mass_weightedᶜᶠᶜ(i, j, k, grid, dynamics, gradient, args...) =
    AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, dynamics) * gradient(i, j, k, grid, dynamics, args...)

@inline function terrain_horizontal_pressure_gradient_correction(i, j, k, grid, dynamics, ∇pᴸ)
    slope_x = terrain_slope_x_ccf(i, j, k, grid)
    slope_y = terrain_slope_y_ccf(i, j, k, grid)
    ∂x_p_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑxᶜᵃᵃ, dry_mass_weightedᶠᶜᶜ, dynamics, stage_x_pressure_gradient, ∇pᴸ)
    ∂y_p_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑyᵃᶜᵃ, dry_mass_weightedᶜᶠᶜ, dynamics, stage_y_pressure_gradient, ∇pᴸ)
    return slope_x * ∂x_p_ccf + slope_y * ∂y_p_ccf
end

# The same slope correction for the perturbation pressure, subtracted in `vertical_pressure_force′`.
@inline function terrain_horizontal_linearized_pressure_gradient_correction(i, j, k, grid,
                                                                            dynamics::TerrainCompressibleDynamics,
                                                                            ρθ′, Cᴸ)
    slope_x = terrain_slope_x_ccf(i, j, k, grid)
    slope_y = terrain_slope_y_ccf(i, j, k, grid)
    ∂x_p′_ccf = ℑzTᵃᵃᶠ(i, j, k, grid, ℑxTᶜᵃᵃ, dry_mass_weightedᶠᶜᶜ, dynamics, ∇ˣp′, ρθ′, Cᴸ)
    ∂y_p′_ccf = ℑzTᵃᵃᶠ(i, j, k, grid, ℑyTᵃᶜᵃ, dry_mass_weightedᶜᶠᶜ, dynamics, ∇ʸp′, ρθ′, Cᴸ)
    return slope_x * ∂x_p′_ccf + slope_y * ∂y_p′_ccf
end

fill_predictor_halos!(ρθ′★, ::TerrainCompressibleDynamics, ::MultiRegionGrids) = fill_halo_regions!(ρθ′★)

# The vertical gradient of the perturbation pressure, read without halos like the rest of the
# substep loop; `vertical_pressure_force′` weights it by qᵈ and subtracts the slope correction.
@inline ∇ᶻp′(i, j, k, grid, dynamics::TerrainCompressibleDynamics, ρθ′, Cᴸ) =
    ∂zTᶜᶜᶠ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)

with_neighboring_row(rows::Int, Ny) = min(rows + 1, Ny ÷ 2)
with_neighboring_row(rows::StoredRows, Ny) = rows

# The part of the filtered horizontal pressure force that acts on ρw̃ = ρw - slopeₓ·ρu - slopeᵧ·ρv. The column solve
# carries the slope projection of the unfiltered force, so this adds that of the difference δF. The vertical
# momentum ρw itself feels no filter. One more row than δF holds reads it through the interpolation in y.
function project_polar_force_onto_slopes!(ρw̃′, grid, dynamics::TerrainCompressibleDynamics, direction, filter, δF, Δτʷ)
    isnothing(Δτʷ) && return nothing
    Nx, Ny, Nz = size(grid)
    rows = with_neighboring_row(filter.rows, Ny)
    parameters = KernelParameters(1:Nx, packed_rows(rows, Ny), 2:Nz)
    launch!(architecture(grid), grid, parameters, _project_polar_force_onto_slopes!, ρw̃′, grid, direction, rows, δF, Δτʷ)
    return nothing
end

@inline slope_projection(i, j, k, grid, ::XDirection, F) =
    terrain_slope_x_ccf(i, j, k, grid) * ℑzᵃᵃᶠ(i, j, k, grid, ℑxᶜᵃᵃ, F)

@inline slope_projection(i, j, k, grid, ::YDirection, F) =
    terrain_slope_y_ccf(i, j, k, grid) * ℑzᵃᵃᶠ(i, j, k, grid, ℑyᵃᶜᵃ, F)

@kernel function _project_polar_force_onto_slopes!(ρw̃′, grid, direction, rows, δF, Δτ)
    i, n, k = @index(Global, NTuple)
    j = packed_row(n, rows, grid.Ny, Center())
    @inbounds ρw̃′[i, j, k] -= Δτ * slope_projection(i, j, k, grid, direction, δF)
end

@inline function terrain_x_linearized_pressure_gradient(i, j, k, grid, dynamics,
                                                        ::SlopeOutsideInterpolation,
                                                        ρθ′, Cᴸ)
    return ∂xTᶠᶜᶜ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)
end

@inline function terrain_y_linearized_pressure_gradient(i, j, k, grid, dynamics,
                                                        ::SlopeOutsideInterpolation,
                                                        ρθ′, Cᴸ)
    return ∂yTᶜᶠᶜ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)
end

@inline function slope_x_times_∂z_linearized_pressure(i, j, k, grid::TerrainFollowingGrid, ρθ′, Cᴸ)
    slope = terrain_slope_x_ccf(i, j, k, grid)
    return slope * ∂zTᶜᶜᶠ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)
end

@inline function slope_y_times_∂z_linearized_pressure(i, j, k, grid::TerrainFollowingGrid, ρθ′, Cᴸ)
    slope = terrain_slope_y_ccf(i, j, k, grid)
    return slope * ∂zTᶜᶜᶠ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)
end

@inline function terrain_x_linearized_pressure_gradient(i, j, k, grid, dynamics,
                                                        ::SlopeInsideInterpolation,
                                                        ρθ′, Cᴸ)
    ∂x_p′ = δxWᶠᵃᵃ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) *
            Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    correction = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑxWᶠᵃᵃ, slope_x_times_∂z_linearized_pressure, ρθ′, Cᴸ)
    return ∂x_p′ - correction
end

@inline function terrain_y_linearized_pressure_gradient(i, j, k, grid, dynamics,
                                                        ::SlopeInsideInterpolation,
                                                        ρθ′, Cᴸ)
    ∂y_p′ = δyWᵃᶠᵃ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) *
            Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    correction = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑyWᵃᶠᵃ, slope_y_times_∂z_linearized_pressure, ρθ′, Cᴸ)
    return ∂y_p′ - correction
end

@inline function terrain_vertical_transport_momentum(i, j, k, grid::TerrainFollowingGrid,
                                                     ρu, ρv, ρw)
    slope_x = terrain_slope_x_ccf(i, j, k, grid)
    slope_y = terrain_slope_y_ccf(i, j, k, grid)

    ρu_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑxᶜᵃᵃ, ρu)
    ρv_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑyᵃᶜᵃ, ρv)
    @inbounds ρw_ccf = ρw[i, j, k]

    return ρw_ccf - slope_x * ρu_ccf - slope_y * ρv_ccf
end

@inline function transport_ρw(i, j, k, grid,
                                                            dynamics::TerrainCompressibleDynamics,
                                                            ρu_stage, ρv_stage, ρw_stage)
    return terrain_vertical_transport_momentum(i, j, k, grid,
                                               ρu_stage, ρv_stage, ρw_stage)
end

# Convert the substepped contravariant momentum ρw̃ᵐ⁺ = ρw̃ᴸ + ρw̃′ back to Cartesian ρw.
# The stage-base horizontal momenta cancel algebraically, since ℑ is linear:
#
#   ρw = (ρw̃ᴸ + ρw̃′) + slopeₓ ℑ(ρuᴸ + ρu′) + slopeᵧ ℑ(ρvᴸ + ρv′)
#      = (ρwᴸ − slopeₓ ℑρuᴸ − slopeᵧ ℑρvᴸ) + ρw̃′ + slopeₓ ℑ(ρuᴸ + ρu′) + slopeᵧ ℑ(ρvᴸ + ρv′)
#      = ρwᴸ + ρw̃′ + slopeₓ ℑρu′ + slopeᵧ ℑρv′
#
# with ρw̃ᴸ = `terrain_vertical_transport_momentum` of the same stage-entry momenta that
# `_initialize_terrain_vertical_momentum_perturbation!` used as the base for ρw̃′. The base ρw
# arrives as a value rather than a field because `_recover_full_state!` writes the same momentum
# fields it reads as the stage base; keeping them out of this signature keeps them out of reach
# of a stencil.
@inline function acoustic_recovered_vertical_momentum(i, j, k, grid,
                                                      dynamics::TerrainCompressibleDynamics,
                                                      ρwᴸ_ccf, ρu′, ρv′, ρw̃′)
    slope_x = terrain_slope_x_ccf(i, j, k, grid)
    slope_y = terrain_slope_y_ccf(i, j, k, grid)

    ρu′ᶜᶜᶠ = ℑzTᵃᵃᶠ(i, j, k, grid, ℑxTᶜᵃᵃ, ρu′)
    ρv′ᶜᶜᶠ = ℑzTᵃᵃᶠ(i, j, k, grid, ℑyTᵃᶜᵃ, ρv′)

    @inbounds return (ρwᴸ_ccf + ρw̃′[i, j, k] + slope_x * ρu′ᶜᶜᶠ + slope_y * ρv′ᶜᶜᶠ)
end

function assemble_slow_vertical_momentum_tendency!(substepper::AcousticSubstepper,
                                                   model::TerrainCompressibleModel,
                                                   β_stage = nothing,
                                                   Δτ = one(eltype(model.grid)))
    grid = model.grid
    arch = architecture(grid)
    FT = eltype(grid)
    g = convert(FT, model.thermodynamic_constants.gravitational_acceleration)
    Gⁿ = model.timestepper.Gⁿ
    dynamics = model.dynamics
    direction = sign(kernel_time_step(arch, grid, Δτ))
    vertical_pressure_tendency_factor =
        β_stage == 1 ? substepper.final_stage_vertical_pressure_tendency_factor :
        substepper.vertical_pressure_tendency_factor

    # The kernel reads Gⁿρu and Gⁿρv at face i + 1 and j + 1. On periodic dimensions that face is the
    # image of face 1, so a local halo fill provides it; seams between ranks or Yin-Yang panels are computed
    # instead (see `horizontal_momentum_tendency_kernel_parameters`), so no halos are communicated here. The fill
    # comes after the boundary-flux and closure tendencies are added, so the image includes them.
    fill_local_tendency_halos!(Gⁿ.ρu)
    fill_local_tendency_halos!(Gⁿ.ρv)

    # The kernel reads the pressure gradient there too.
    ∇pᴸ = substepper.stage_pressure_gradient
    fill_local_tendency_halos!(∇pᴸ.x)
    fill_local_tendency_halos!(∇pᴸ.y)

    launch!(arch, grid, :xyz, _assemble_terrain_slow_vertical_momentum_tendency!,
            substepper.slow_vertical_momentum_tendency,
            Gⁿ.ρu, Gⁿ.ρv, Gⁿ.ρw, predicted_vertical_stress(substepper.predicted_stress),
            dynamics.pressure,
            dynamics.total_density,
            reference_pressure_field(dynamics.reference_state),
            reference_density_field(dynamics.reference_state),
            model.momentum.ρw,
            grid, dynamics, g, vertical_pressure_tendency_factor, substepper.sponge, direction, ∇pᴸ)

    return nothing
end

# The local halos of a horizontal momentum tendency, before `_assemble_terrain_slow_vertical_momentum_tendency!` reads it.
fill_local_tendency_halos!(G) = fill_local_tendency_halos!(G, G.boundary_conditions)
fill_local_tendency_halos!(G, boundary_conditions) = fill_halo_regions!(G; only_local_halos=true)

# One panel of a connected multi-region grid, such as a Yin-Yang panel: all four horizontal sides are seams with the
# other panels, held as `MultiRegionCommunication` conditions that only the multi-region fill of the whole field can serve
# (filled on the panel alone, they index buffers the panel does not have). This function runs panel by panel, and its
# kernel needs no horizontal halo there: face N + 1 of a seam is computed by the tendency kernels (see
# `extended_tendency_faces`). So, as the Yin-Yang fill of Oceananigans does for each panel, only the bottom and top are filled.
const SeamBoundaryCondition = BoundaryCondition{<:MultiRegionCommunication}
const PanelBoundaryConditions = FieldBoundaryConditions{<:SeamBoundaryCondition, <:SeamBoundaryCondition,
                                                        <:SeamBoundaryCondition, <:SeamBoundaryCondition}

fill_local_tendency_halos!(G, boundary_conditions::PanelBoundaryConditions) =
    fill_bottom_and_top_halo!(G.data, boundary_conditions, G.indices, instantiated_location(G), G.grid)

#####
##### The predicted stress on the contravariant vertical momentum
#####
##### The loop advances ρw̃ = ρw − slopeₓ ρu − slopeᵧ ρv, so the stress it feels is
#####
#####   D̃ʷ = Dʷ − slopeₓ Dᵘ − slopeᵧ Dᵛ .
#####
##### For a flow along the terrain Dʷ offsets most of the slope projections, so predicting only the
##### horizontal stresses would force ρw̃ with their whole projection. Dʷ is predicted like the
##### horizontal ones, with the force that leaves ρw̃ steady but for the stress: the slope projection of
##### the horizontal forces. The vertical force at stage entry would be a poor estimate, since the
##### vertical pressure gradient and buoyancy adjust acoustically, well within a stage. The bottom value
##### of Dʷ follows Dᵘ and Dᵛ, as `refresh_bottom_vertical_momentum!` makes ρw|₁ follow ρu and ρv in
##### the post-loop solves, so that D̃ʷ|₁ = 0.
#####

predicted_vertical_stress(::Nothing) = nothing
predicted_vertical_stress(D) = D.ρw

@inline slope_projection(i, j, k, grid, Fᵘ, Fᵛ) =
    terrain_slope_x_ccf(i, j, k, grid) * ℑzᵃᵃᶠ(i, j, k, grid, ℑxᶜᵃᵃ, Fᵘ) +
    terrain_slope_y_ccf(i, j, k, grid) * ℑzᵃᵃᶠ(i, j, k, grid, ℑyᵃᶜᵃ, Fᵛ)

function predict_vertical_diffusion!(D, model::TerrainCompressibleModel, U⁰, ρ⁰, Gρ, F, Δt)
    fill_halo_regions!((F.u, F.v)) # which the projection reads at face i + 1, j + 1 and below the bottom cell
    @apply_regionally launch_vertical_diffusion_prediction!(D, model, U⁰, ρ⁰, Gρ, F, Δt)
    return nothing
end

function launch_vertical_diffusion_prediction!(D, model, U⁰, ρ⁰, Gρ, F, Δt)
    grid = model.grid
    arch = architecture(grid)
    ρ = model.dynamics.dry_density
    ρw = model.momentum.ρw
    Gϕ = KernelFunctionOperation{Center, Center, Face}(slope_projection, grid, F.u, F.v)
    state = (; loc=(Center(), Center(), Face()), ρ, ρᵈ⁰=ρ⁰, water=NamedTuple(), ϕ⁰=U⁰.ρw, Gρᵈ=Gρ, Gϕ, Δt,
               withheld=nothing)
    model_fields = Oceananigans.fields(model)
    scheme = AtmosphereModels.implicit_step_scheme(nothing, ρ)
    args = implicit_step_solver_arguments(ρw, model.closure, model.closure_fields, nothing,
                                          model.clock, model_fields, Δt, scheme, nothing, ρ)
    launch!(arch, grid, :xyz, _vertical_stress_source!, D.ρw, grid, state, args[1], args[2],
            model.clock, model_fields, D.ρu, D.ρv)
    solve!(D.ρw, model.timestepper.implicit_solver, D.ρw, args...)
    launch!(arch, grid, :xyz, _project_vertical_stress!, D.ρw, grid, D.ρu, D.ρv)
    return nothing
end

@kernel function _vertical_stress_source!(Dʷ, grid, state, closure, K, clock, fields, Dᵘ, Dᵛ)
    i, j, k = @index(Global, NTuple)
    Lρw, _ = AtmosphereModels.predicted_closure_tendency(i, j, k, grid, state, closure, K, nothing, clock, fields)
    @inbounds Dʷ[i, j, k] = ifelse(k == 1, slope_projection(i, j, 1, grid, Dᵘ, Dᵛ), Lρw)
end

BreezeUtils.clamps_levels(::typeof(_vertical_stress_source!)) = true

@kernel function _project_vertical_stress!(Dʷ, grid, Dᵘ, Dᵛ)
    i, j, k = @index(Global, NTuple)
    @inbounds Dʷ[i, j, k] = (Dʷ[i, j, k] - slope_projection(i, j, k, grid, Dᵘ, Dᵛ)) * (k > 1)
end

function remove_predicted_vertical_stress!(model::TerrainCompressibleModel, ρw′, D, Δt)
    grid = model.grid
    launch!(architecture(grid), grid, :xyz, _remove_predicted_vertical_stress!, ρw′, D.ρw, Δt)
    return nothing
end

@kernel function _remove_predicted_vertical_stress!(ρw′, D̃ʷ, Δt)
    i, j, k = @index(Global, NTuple)
    @inbounds ρw′[i, j, k] -= Δt * D̃ʷ[i, j, k]
end

# `_assemble_terrain_slow_vertical_momentum_tendency!` averages Gρu and Gρv onto cell centers, so
# it reads them at face i + 1 and j + 1. Where that face is a seam between ranks, no interior launch
# computes it, so the momentum tendencies are computed there too. Periodic images are filled as
# halos in `assemble_slow_vertical_momentum_tendency!`.
function AtmosphereModels.horizontal_momentum_tendency_kernel_parameters(model::TerrainCompressibleModel)
    grid = model.grid
    return (tendency_kernel_parameters(grid, Face(), Center()),
            tendency_kernel_parameters(grid, Center(), Face()))
end

# Computing a momentum tendency at face N + 1 (at a seam between ranks) reaches one cell further
# than the advection scheme and closure need for the interior.
function AtmosphereModels.validate_dynamics_halo(::TerrainCompressibleDynamics, grid, momentum_advection, closure)
    Hx, Hy, _ = halo_size(grid)
    Rx, Ry, _ = inflate_halo_size(1, 1, 1, grid, momentum_advection, closure)
    TX, TY, _ = topology(grid)
    Ex = extended_tendency_faces(TX())
    Ey = extended_tendency_faces(TY())
    if Hx < Rx + Ex || Hy < Ry + Ey
        throw(ArgumentError("A terrain-following CompressibleModel computes momentum tendencies one face " *
                            "past the interior where a horizontal dimension is split between ranks, " *
                            "so it needs a halo of at least $((Rx + Ex, Ry + Ey)) in (x, y); " *
                            "the grid has $((Hx, Hy))."))
    end
    return nothing
end

stage_pressure_gradient_storage(grid::TerrainFollowingGrid) = (x = XFaceField(grid), y = YFaceField(grid))

# At the faces where the momentum tendencies are, including the seams between ranks
function compute_stage_pressure_gradient!(∇pᴸ::NamedTuple, model::TerrainCompressibleModel)
    grid = model.grid
    arch = architecture(grid)
    x_parameters, y_parameters = AtmosphereModels.horizontal_momentum_tendency_kernel_parameters(model)
    launch!(arch, grid, x_parameters, _compute_stage_x_pressure_gradient!, ∇pᴸ.x, grid, model.dynamics)
    launch!(arch, grid, y_parameters, _compute_stage_y_pressure_gradient!, ∇pᴸ.y, grid, model.dynamics)
    return nothing
end

@kernel function _compute_stage_x_pressure_gradient!(∂x_p, grid, dynamics)
    i, j, k = @index(Global, NTuple)
    @inbounds ∂x_p[i, j, k] = AtmosphereModels.x_pressure_gradient(i, j, k, grid, dynamics)
end

@kernel function _compute_stage_y_pressure_gradient!(∂y_p, grid, dynamics)
    i, j, k = @index(Global, NTuple)
    @inbounds ∂y_p[i, j, k] = AtmosphereModels.y_pressure_gradient(i, j, k, grid, dynamics)
end

BreezeUtils.clamps_levels(::typeof(_compute_stage_x_pressure_gradient!)) = true
BreezeUtils.clamps_levels(::typeof(_compute_stage_y_pressure_gradient!)) = true

@kernel function _assemble_terrain_slow_vertical_momentum_tendency!(Gˢρw̃,
                                                                    Gⁿρu, Gⁿρv, Gⁿρw, D̃ʷ,
                                                                    pᴸ, ρᴸ, pᵣ, ρᵣ, ρwᴸ,
                                                                    grid::TerrainFollowingGrid, dynamics, g,
                                                                    vertical_pressure_tendency_factor,
                                                                    sponge, direction, ∇pᴸ)
    i, j, k = @index(Global, NTuple)

    slope_x = terrain_slope_x_ccf(i, j, k, grid)
    slope_y = terrain_slope_y_ccf(i, j, k, grid)
    Gⁿρu_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑxᶜᵃᵃ, Gⁿρu)
    Gⁿρv_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑyᵃᶜᵃ, Gⁿρv)

    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)
    ∂z_p′ = terrain_vertical_pressure_gradient(i, j, k, grid, pᴸ, pᵣ)
    ρ′ᶜᶜᶠ = terrain_vertical_buoyancy_density(i, j, k, grid, ρᴸ, ρᵣ)
    horizontal_slow_tendency = slope_x * Gⁿρu_ccf + slope_y * Gⁿρv_ccf
    horizontal_pressure_gradient = terrain_horizontal_pressure_gradient_correction(i, j, k, grid, dynamics, ∇pᴸ)
    # Rayleigh damping of the stage-entry momentum; the acoustic perturbation half is in the column
    # tridiag. The damped variable is the **Cartesian** ρw, even though this tendency drives ρw̃:
    # ∂t(ρw̃) = ∂t(ρw) − slopeₓ ∂t(ρu) − slopeᵧ ∂t(ρv), so asking for ∂t(ρw) ⊃ −γ ρw puts −γ ρwᴸ
    # here. Damping ρw̃ᴸ instead would be wrong by the mean flow: a horizontally uniform wind over
    # sloping coordinate surfaces has ρw = 0 but ρw̃ = −slope·ρu ≠ 0 (0.4 m s⁻¹ of w̃ at 10 km for
    # the Schär case), so it would drive the mean flow to follow the coordinate surfaces and radiate
    # a spurious terrain-locked stationary wave out of the sponge layer. The perturbation half is
    # unaffected: (ρw̃)′ carries no mean-flow offset, since the offset lives entirely in ρw̃ᴸ.
    sponge_tendency = sponge_slow_tendency(i, j, k, grid, sponge, ρwᴸ, direction)

    @inbounds Gˢρw̃[i, j, k] = (Gⁿρw[i, j, k] -
                                horizontal_slow_tendency -
                                qᵈ * (vertical_pressure_tendency_factor * ∂z_p′ + g * ρ′ᶜᶜᶠ) +
                                horizontal_pressure_gradient +
                                sponge_tendency +
                                predicted_diffusion(i, j, k, grid, D̃ʷ)) * (k > 1)
end

@inline terrain_vertical_pressure_gradient(i, j, k, grid, p, ::Nothing) =
    ∂zᶜᶜᶠ(i, j, k, grid, p)

@inline terrain_vertical_pressure_gradient(i, j, k, grid, p, pᵣ) =
    ∂zᶜᶜᶠ(i, j, k, grid, δϕ, p, pᵣ)

@inline terrain_vertical_buoyancy_density(i, j, k, grid, ρ, ::Nothing) =
    ℑzᵃᵃᶠ(i, j, k, grid, ρ)

@inline terrain_vertical_buoyancy_density(i, j, k, grid, ρ, ρᵣ) =
    ℑzᵃᵃᶠ(i, j, k, grid, δϕ, ρ, ρᵣ)

#####
##### Terrain-corrected pressure gradient
#####
##### The true horizontal pressure gradient at constant z is:
#####   (∂p/∂x)_z = (∂p/∂x)_r - (∂z/∂x)_r · (∂p/∂z)
#####
##### For SlopeOutsideInterpolation (default), Oceananigans' generalized ∂xᶠᶜᶜ
##### on MutableVerticalDiscretization grids computes this chain-rule correction
##### automatically. For SlopeInsideInterpolation, we use basic δx/Δx operators
##### to compute (∂p/∂x)_r, then multiply the slope inside the interpolation.
#####
##### When a terrain reference pressure pᵣ(z) is available, the PG is
##### computed using perturbation pressure p' = p - pᵣ. Since pᵣ depends only
##### on physical height z, its true horizontal gradient (∂pᵣ/∂x)_z = 0 exactly.
##### The perturbation terms are much smaller than the full pressure terms, which
##### reduces the truncation error from the near-cancellation of the two large terms.
##### This is the standard approach for reducing PGF errors in terrain-following
##### (sigma) coordinate models (Klemp, 2011).
#####

@inline perturbation_pressure(i, j, k, grid, p, pᵣ) = @inbounds p[i, j, k] - pᵣ[i, j, k]

# Extract the reference pressure/density fields (or `nothing` when the reference is disabled) from
# the single `reference_state` slot, so the terrain PGF/buoyancy kernels keep dispatching on
# `::Nothing` (full pressure) vs a field (perturbation form).
@inline reference_pressure_field(::Nothing) = nothing
@inline reference_pressure_field(ref::ExnerReferenceState) = ref.pressure
@inline reference_density_field(::Nothing) = nothing
@inline reference_density_field(ref::ExnerReferenceState) = ref.density

@inline function AtmosphereModels.x_pressure_gradient(i, j, k, grid, d::TerrainCompressibleDynamics)
    stencil = d.terrain_metrics.pressure_gradient_stencil
    return terrain_x_pressure_gradient(i, j, k, grid, d, stencil, reference_pressure_field(d.reference_state))
end

##### The constant-height gradient of a field or kernel function (`args...`), by stencil.
#####
##### Slope-outside-interpolation (default): Oceananigans' generalized ∂xᶠᶜᶜ, which applies the
##### chain-rule correction (∂p/∂x)_z = (∂p/∂x)_r - (∂z/∂x)_r · (∂p/∂z).
#####
##### Slope-inside-interpolation: (∂p/∂x)_r - ℑz(ℑx(slope * ∂z(p))). The slope is evaluated at each
##### (Center, Center, Face) stencil point and multiplied by ∂z(p) before the 4-point average to
##### (Face, Center, Center).
#####
##### Both derive the slope from the grid `∂z∂x`/`∂z∂y` operator (the formulation decay) via
##### `terrain_slope_{x,y}_ccf`; they differ only in whether the slope multiplies inside or outside
##### the interpolation stencil.

@inline terrain_x_gradient(i, j, k, grid, ::SlopeOutsideInterpolation, args...) = ∂xᶠᶜᶜ(i, j, k, grid, args...)
@inline terrain_y_gradient(i, j, k, grid, ::SlopeOutsideInterpolation, args...) = ∂yᶜᶠᶜ(i, j, k, grid, args...)

@inline slope_x_times_∂z(i, j, k, grid::TerrainFollowingGrid, args...) =
    terrain_slope_x_ccf(i, j, k, grid) * ∂zᶜᶜᶠ(i, j, k, grid, args...)

@inline slope_y_times_∂z(i, j, k, grid::TerrainFollowingGrid, args...) =
    terrain_slope_y_ccf(i, j, k, grid) * ∂zᶜᶜᶠ(i, j, k, grid, args...)

@inline function terrain_x_gradient(i, j, k, grid, ::SlopeInsideInterpolation, args...)
    ∂x_at_r = δxᶠᶜᶜ(i, j, k, grid, args...) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    correction = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑxᶠᵃᵃ, slope_x_times_∂z, args...)
    return ∂x_at_r - correction
end

@inline function terrain_y_gradient(i, j, k, grid, ::SlopeInsideInterpolation, args...)
    ∂y_at_r = δyᶜᶠᶜ(i, j, k, grid, args...) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    correction = interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑyᵃᶠᵃ, slope_y_times_∂z, args...)
    return ∂y_at_r - correction
end

@inline terrain_x_pressure_gradient(i, j, k, grid, d, stencil, ::Nothing) =
    terrain_x_gradient(i, j, k, grid, stencil, d.pressure)

@inline function terrain_x_pressure_gradient(i, j, k, grid, d, stencil, pᵣ)
    ρᵣ = reference_density_field(d.reference_state)
    ∂xʳp′ = δxᶠᶜᶜ(i, j, k, grid, perturbation_pressure, d.pressure, pᵣ) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    g = reference_gravitational_acceleration(i, j, k, grid, pᵣ, ρᵣ)
    sR = slope_times_hydrostatic_residual(i, j, k, grid, stencil, ℑxᶠᵃᵃ, terrain_slope_x_ccf, ∂x_zᶠᶜᶜ, g, d.pressure, pᵣ, d.total_density, ρᵣ)
    sgρ′ = ∂x_zᶠᶜᶜ(i, j, k, grid) * ℑxᶠᵃᵃ(i, j, k, grid, perturbation_weight, g, d.total_density, ρᵣ)
    return ∂xʳp′ - sR + sgρ′
end

##### Y-direction pressure gradient

@inline function AtmosphereModels.y_pressure_gradient(i, j, k, grid, d::TerrainCompressibleDynamics)
    stencil = d.terrain_metrics.pressure_gradient_stencil
    return terrain_y_pressure_gradient(i, j, k, grid, d, stencil, reference_pressure_field(d.reference_state))
end

@inline terrain_y_pressure_gradient(i, j, k, grid, d, stencil, ::Nothing) =
    terrain_y_gradient(i, j, k, grid, stencil, d.pressure)

@inline function terrain_y_pressure_gradient(i, j, k, grid, d, stencil, pᵣ)
    ρᵣ = reference_density_field(d.reference_state)
    ∂yʳp′ = δyᶜᶠᶜ(i, j, k, grid, perturbation_pressure, d.pressure, pᵣ) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    g = reference_gravitational_acceleration(i, j, k, grid, pᵣ, ρᵣ)
    sR = slope_times_hydrostatic_residual(i, j, k, grid, stencil, ℑyᵃᶠᵃ, terrain_slope_y_ccf, ∂y_zᶜᶠᶜ, g, d.pressure, pᵣ, d.total_density, ρᵣ)
    sgρ′ = ∂y_zᶜᶠᶜ(i, j, k, grid) * ℑyᵃᶠᵃ(i, j, k, grid, perturbation_weight, g, d.total_density, ρᵣ)
    return ∂yʳp′ - sR + sgρ′
end

##### ∂p′/∂z in the slope term of the perturbation pressure gradient, split as
#####
#####   s ∂p′/∂z = s R − s g ρ′,   R = ∂p′/∂z + g ρ′,
#####
##### with R interpolated from z-faces (as ∂p′/∂z + g ℑz ρ′) and the weight −g ρ′
##### taken at cell centres. Along sloping levels, the horizontal flux of a scalar implies w = s u
##### at every level, including modes that alternate in z, which the face average ℑz removes. With
##### the weight at cell centres the slope term is the transpose of that implied vertical motion,
##### so buoyancy restrains it. The two forms differ by O(Δz²) in smooth fields.
#####
##### The residual is smooth and nearly zero in hydrostatic balance; at the lowest and highest
##### cells it is extrapolated from the interior faces instead of read from the halos.
#####
##### `g` is recovered from the discrete hydrostatic balance of the reference state,
##### ∂z pᵣ + g ℑz ρᵣ = 0, so the weight matches the reference exactly.

@inline perturbation_density(i, j, k, grid, ρ, ρᵣ) = @inbounds ρ[i, j, k] - ρᵣ[i, j, k]

@inline function reference_gravitational_acceleration(i, j, k, grid, pᵣ, ρᵣ)
    k′ = clamp_level(k, 2, size(grid, 3), grid)
    return - ∂zᶜᶜᶠ(i, j, k′, grid, pᵣ) / ℑzᵃᵃᶠ(i, j, k′, grid, ρᵣ)
end

@inline hydrostatic_residual(i, j, k, grid, g, p, pᵣ, ρ, ρᵣ) =
    ∂zᶜᶜᶠ(i, j, k, grid, perturbation_pressure, p, pᵣ) + g * ℑzᵃᵃᶠ(i, j, k, grid, perturbation_density, ρ, ρᵣ)

@inline perturbation_weight(i, j, k, grid, g, ρ, ρᵣ) = g * perturbation_density(i, j, k, grid, ρ, ρᵣ)

@inline slope_times_hydrostatic_residual(i, j, k, grid, ::SlopeOutsideInterpolation, ℑh, slope, slopeᶠ, args...) =
    slopeᶠ(i, j, k, grid) * interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑh, hydrostatic_residual, args...)

@inline slope_times_hydrostatic_residual(i, j, k, grid, ::SlopeInsideInterpolation, ℑh, slope, slopeᶠ, args...) =
    interior_ℑzᵃᵃᶜ(i, j, k, grid, ℑh, slope_times, slope, hydrostatic_residual, args...)

@inline slope_times(i, j, k, grid, slope, f, args...) = slope(i, j, k, grid) * f(i, j, k, grid, args...)

#####
##### The stage-entry force remainder over terrain
#####

@inline remainder_x_gradient(i, j, k, grid, stencil, args...) = terrain_x_gradient(i, j, k, grid, stencil, args...)
@inline remainder_y_gradient(i, j, k, grid, stencil, args...) = terrain_y_gradient(i, j, k, grid, stencil, args...)

pressure_gradient_stencil(dynamics::TerrainCompressibleDynamics) = dynamics.terrain_metrics.pressure_gradient_stencil

@inline remainder_location(::SEFR{Val{:x}}) = (Face(), Center(), Center())
@inline remainder_location(::SEFR{Val{:y}}) = (Center(), Face(), Center())
@inline remainder_location(::SEFR{Val{:z}}) = (Center(), Center(), Face())

# The multirate stage assembly covers the halos of a terrain-following model
# (`stage_assembly_parameters`), where the remainder's stencil would leave the arrays: there it is
# evaluated at the nearest interior point and discarded, which leaves the halos of the tendencies
# as the tendency kernels do, at zero.
@inline function stage_entry_force_remainder(i, j, k, grid, stencil, r::SEFR)
    Nx, Ny, Nz = size(grid, remainder_location(r))
    i′ = clamp(i, 1, Nx)
    j′ = clamp(j, 1, Ny)
    k′ = clamp(k, 1, Nz)
    interior_point = (i′ == i) & (j′ == j) & (k′ == k)
    return ifelse(interior_point, force_remainder(i′, j′, k′, grid, r), zero(grid))
end

#####
##### Terrain-aware density tendency
#####

function AtmosphereModels.compute_dynamics_tendency!(model::TerrainCompressibleModel)
    grid = model.grid
    arch = architecture(grid)
    Gρ = model.timestepper.Gⁿ.ρᵈ
    ρw̃ = model.dynamics.contravariant_vertical_momentum

    @apply_regionally launch!(arch, grid, :xyz, _compute_terrain_density_tendency!, Gρ, grid, model.momentum, ρw̃)

    return nothing
end

@kernel function _compute_terrain_density_tendency!(Gρ, grid, momentum, ρw̃)
    i, j, k = @index(Global, NTuple)
    # Use ρw̃ (contravariant momentum) for vertical transport instead of ρw
    @inbounds Gρ[i, j, k] = - divᶜᶜᶜ(i, j, k, grid, momentum.ρu, momentum.ρv, ρw̃)
end

#####
##### Hook into auxiliary variable computation to compute w̃ and ρw̃
#####

function compute_terrain_temperature_and_pressure!(model::TerrainCompressibleModel)
    grid = model.grid
    arch = architecture(grid)
    dynamics = model.dynamics

    # The halos of the dry density and the thermodynamic prognostic are already filled:
    # `update_state!` fills every prognostic field, with `boundary_condition_args(model)`,
    # before computing the auxiliary variables, and nothing writes them in between.

    compute_dry_mass_fraction!(model)

    # Compute temperature and pressure (same as non-terrain CompressibleModel)
    @apply_regionally launch!(arch, grid, :xyz,
            _compute_temperature_and_pressure!,
            model.temperature,
            dynamics.pressure,
            dynamics.dry_density,
            dynamics.total_density,
            model.formulation,
            dynamics,
            specific_prognostic_moisture(model),
            grid,
            model.microphysics,
            model.microphysical_fields,
            model.thermodynamic_constants)

    fill_temperature_and_pressure_halos!(model, grid)

    return nothing
end

function AtmosphereModels.compute_auxiliary_dynamics_variables!(model::TerrainCompressibleModel)
    compute_terrain_temperature_and_pressure!(model)

    # Compute contravariant velocity and momentum for terrain transport
    compute_contravariant_velocity!(model)

    return nothing
end

#####
##### Terrain-corrected vertical pressure gradient and buoyancy
#####
##### Without a reference state, the vertical momentum equation computes
##### -∂p/∂z - gρ, where both terms are O(ρg) ≈ 12 Pa/m and nearly cancel.
##### The O(Δz²) truncation error from this cancellation can dominate the
##### physical mountain wave signal. The terrain reference state provides
##### pᵣ and ρᵣ in approximate discrete hydrostatic balance, allowing
##### the vertical PG and buoyancy to be computed in perturbation form:
#####   -(∂p'/∂z) - g ρ'
##### where p' = p - pᵣ and ρ' = ρ - ρᵣ are small perturbations.
#####

# The vertical pressure gradient `-∂(p - pᵣ)/∂z` and buoyancy `-g(ρ - ρᵣ)` are identical on
# terrain-following and height-coordinate grids once both read the single grid-polymorphic
# `reference_state` — the 3D reference field simply broadcasts nothing and indexes `[i, j, k]`.
# The flat `z_pressure_gradient(::CompressibleDynamics)` and `buoyancy_forceᶜᶜᶜ(::CompressibleDynamics)`
# methods therefore serve terrain models too (via `∂z_reference_pressureᶜᶜᶠ`/`reference_densityᶜᶜᶜ`);
# no terrain-specific override is needed.

#####
##### 3D terrain reference state via per-column discrete Exner integration
#####

terrain_reference_profiles(ref_spec) = (ref_spec, nothing)

function terrain_reference_profiles(ref_spec::NamedTuple)
    haskey(ref_spec, :reference_temperature) &&
        throw(ArgumentError("Terrain-following compressible reference states do not support `reference_temperature` with `terrain_metrics`."))

    θᵣ = ref_spec.reference_potential_temperature === nothing ? 288 : ref_spec.reference_potential_temperature
    qᵛᵣ = ref_spec.reference_vapor_mass_fraction

    return θᵣ, qᵛᵣ
end

# Per-column hydrostatic reference (pᵣ, ρᵣ, πᵣ): each column is anchored at its own terrain surface
# with the continuous hydrostatic state, and every face above it is closed by a Newton solve of the
# discrete balance (pᵣ[k] - pᵣ[k-1]) / Δz + g (ρᵣ[k] + ρᵣ[k-1]) / 2 = 0 (the Exner integration is
# only the initial guess), with level-local moist constants Rᵐ, cᵖᵐ. The discrete balance keeps the
# vertical momentum truncation error (-∂p/∂z - gρ) from being dominated by near-cancellation.
# On a `MultiRegionGrid` (e.g. Yin-Yang panels) the column integration runs panel by panel; the
# halos of the assembled fields are filled once afterwards, through the multi-region exchange.
function compute_terrain_reference_state!(pᵣ, ρᵣ, πᵣ, pˢ, grid, p₀, ref_spec, pˢᵗ, constants)
    @apply_regionally compute_column_terrain_reference_state!(pᵣ, ρᵣ, πᵣ, pˢ, grid, p₀, ref_spec,
                                                              pˢᵗ, constants)
    fill_halo_regions!(pᵣ)
    fill_halo_regions!(ρᵣ)
    fill_halo_regions!(πᵣ)
    return nothing
end

# The reference kernel reads only the interior of θ and qᵛ (columns over `:xy`, levels 1:Nz), so
# their halos are not filled; this keeps the per-panel call free of halo exchanges.
function compute_column_terrain_reference_state!(pᵣ, ρᵣ, πᵣ, pˢ, grid, p₀, ref_spec, pˢᵗ, constants)
    arch = architecture(grid)
    Nz = size(grid, 3)

    θᵣ, qᵛᵣ = terrain_reference_profiles(ref_spec)

    Rᵈ = dry_air_gas_constant(constants)
    Rᵛ = vapor_gas_constant(constants)
    cᵖᵈ = constants.dry_air.heat_capacity
    cᵖᵛ = constants.vapor.heat_capacity
    g = constants.gravitational_acceleration

    # The reference profiles are host callables (a number, a user `θ(z)`, or a
    # `HorizontalMeanProfile`), so they are evaluated by `set!` — which broadcasts over a CPU mirror
    # of the grid and transfers once — rather than inside a kernel, which would impose GPU
    # type-stability and allocation requirements on user-supplied functions. `HeightProfile` feeds
    # each field's own physical `znode`s to the profile, so on a terrain-following grid every column
    # is sampled at its own heights.
    θ = CenterField(grid)
    set!(θ, HeightProfile(θᵣ))

    qᵛ = terrain_reference_vapor_field(qᵛᵣ, grid)
    θˢ, qᵛˢ = terrain_surface_reference_fields!(pˢ, grid, p₀, θᵣ, qᵛᵣ, pˢᵗ, constants)

    launch!(arch, grid, :xy, _compute_terrain_reference_state!,
            πᵣ, pᵣ, ρᵣ, θ, qᵛ, θˢ, qᵛˢ, pˢ, grid, Nz, pˢᵗ, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ, g)

    return nothing
end

# Vapor mass fraction of the reference atmosphere at cell centers. A dry reference (`nothing`)
# becomes a `ZeroField`, so `moist_reference_constants(0, …)` recovers the dry constants exactly and
# the column kernel needs no dry/moist branch.
terrain_reference_vapor_field(::Nothing, grid) = ZeroField(eltype(grid))

function terrain_reference_vapor_field(qᵛᵣ, grid)
    qᵛ = CenterField(grid)
    set!(qᵛ, HeightProfile(qᵛᵣ))
    return qᵛ
end

@kernel function _compute_terrain_surface_heights!(zˢ, grid)
    i, j = @index(Global, NTuple)
    @inbounds zˢ[i, j, 1] = znode(i, j, 1, grid, Center(), Center(), Face())
end

# Continuous hydrostatic pressure pˢ at each column's terrain surface (from the z = 0 datum p₀) and
# the matching 2D (θˢ, qᵛˢ). pˢ is kept on the reference state: the cold start and the diagnostic
# hydrostatic pressure must anchor at the same per-column pressure or they disagree by O(ρgh).
# The profiles are host callables, evaluated in one vectorized pass per column, not per cell.
function terrain_surface_reference_fields!(pˢ, grid, p₀, θᵣ, qᵛᵣ, pˢᵗ, constants)
    arch = architecture(grid)

    zˢ = Field{Center, Center, Nothing}(grid)
    launch!(arch, grid, :xy, _compute_terrain_surface_heights!, zˢ, grid)

    heights = Array(interior(zˢ))
    θˢ_host = map(z -> evaluate_profile(θᵣ, z), heights)
    pˢ_host = map(z -> moist_hydrostatic_pressure(z, p₀, θᵣ, qᵛᵣ, pˢᵗ, constants), heights)

    copy_to_terrain_surface_field!(pˢ, pˢ_host)
    θˢ = terrain_surface_field(θˢ_host, grid)
    qᵛˢ = qᵛᵣ === nothing ? ZeroField(eltype(grid)) :
          terrain_surface_field(map(z -> evaluate_profile(qᵛᵣ, z), heights), grid)

    return θˢ, qᵛˢ
end

function copy_to_terrain_surface_field!(field, host_values)
    grid = field.grid
    copyto!(interior(field), on_architecture(architecture(grid), convert.(eltype(grid), host_values)))
    return field
end

terrain_surface_field(host_values, grid) =
    copy_to_terrain_surface_field!(Field{Center, Center, Nothing}(grid), host_values)

# Per-column reference integration: anchor at the terrain surface, then integrate upward in discrete
# hydrostatic balance. The anchor spans the mapped bottom face and first center.
# Interior faces use the same recurrence as the height-coordinate reference.
@kernel function _compute_terrain_reference_state!(πᵣ, pᵣ, ρᵣ, θ, qᵛ, θˢ, qᵛˢ, pˢ,
                                                   grid, Nz, pˢᵗ, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ, g)
    i, j = @index(Global, NTuple)

    @inbounds begin
        p_surface = pˢ[i, j, 1]
        θ_surface = θˢ[i, j, 1]
        qᵛ_surface = qᵛˢ[i, j, 1]
        θ¹ = θ[i, j, 1]
        qᵛ¹ = qᵛ[i, j, 1]
    end

    Rᵐ_surface, _, κ_surface = moist_reference_constants(qᵛ_surface, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ)
    Π_surface = (p_surface / pˢᵗ)^κ_surface
    ρ_surface = p_surface / (Rᵐ_surface * θ_surface * Π_surface)

    Rᵐ¹, cᵖᵐ¹, κ¹ = moist_reference_constants(qᵛ¹, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ)
    Δz = vertical_distance_to_face(i, j, 1, 1, grid)
    θ_face = (θ¹ + θ_surface) / 2
    Π¹_init = Π_surface - g * Δz / (cᵖᵐ¹ * θ_face)
    p¹_init = pˢᵗ * Π¹_init^(1 / κ¹)
    p¹ = newton_hydrostatic_pressure(p_surface, ρ_surface, θ¹, Rᵐ¹, κ¹, Δz, pˢᵗ, g, p¹_init,
                                     FixedIterations(5))
    Π¹ = (p¹ / pˢᵗ)^κ¹
    ρ¹ = p¹ / (Rᵐ¹ * θ¹ * Π¹)

    @inbounds begin
        πᵣ[i, j, 1] = Π¹
        pᵣ[i, j, 1] = p¹
        ρᵣ[i, j, 1] = ρ¹
    end

    κ̂ = VaporEquivalentExponent()
    integrate_exner_column!(πᵣ, pᵣ, ρᵣ, θ, qᵛ, i, j, grid, 2, Nz, pˢᵗ, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ, g, κ̂)
end

# The 3D `ExnerReferenceState` of a terrain-following model: horizontally-varying `CenterField`s in
# per-column discrete hydrostatic balance. Only `pressure`/`density` are read by the terrain
# kernels; `exner_function` is filled for consistency with the 1D-column form.
function terrain_exner_reference_state(grid, base_pressure, ref_spec, standard_pressure, constants)
    FT = eltype(grid)
    pᵣ = CenterField(grid)
    ρᵣ = CenterField(grid)
    πᵣ = CenterField(grid)
    # The per-column terrain-surface pressure is kept on the reference state: it is the anchor
    # every other "pressure at the surface" consumer needs, and recomputing it elsewhere would
    # require the reference profile, which the reference state does not carry.
    pˢ = Field{Center, Center, Nothing}(grid)
    compute_terrain_reference_state!(pᵣ, ρᵣ, πᵣ, pˢ, grid, base_pressure, ref_spec,
                                     standard_pressure, constants)
    θᵣ, _ = terrain_reference_profiles(ref_spec)
    θ₀ = convert(FT, evaluate_profile(θᵣ, 0))
    # `surface_density = nothing`: the terrain-following pressure/density fields carry no bottom
    # boundary value, so there is none to keep in sync.
    return ExnerReferenceState(convert(FT, base_pressure), pˢ, nothing, θ₀,
                               convert(FT, standard_pressure), pᵣ, ρᵣ, πᵣ)
end

# Terrain-following method of the reference-state builder (the height-coordinate method is in
# `compressible_dynamics.jl`): an explicit profile builds the 3D `ExnerReferenceState`.
build_reference_state(grid, ::TerrainMetrics, ref_spec, base_pressure, standard_pressure, constants) =
    terrain_exner_reference_state(grid, base_pressure, ref_spec, standard_pressure, constants)

# Reference specification from the constant-height horizontal means of the current θˡⁱ and qᵛ;
# the vapor profile is dropped (dry reference path) when the mean moisture is identically zero.
function terrain_reference_mean_profiles(model)
    θ̄ = horizontal_mean_profile(AtmosphereModels.liquid_ice_potential_temperature(model))
    qᵛ_profile = horizontal_mean_profile(AtmosphereModels.specific_humidity(model))
    q̄ᵛ = all(iszero, qᵛ_profile.values) ? nothing : qᵛ_profile
    return (; reference_potential_temperature=θ̄,
              reference_vapor_mass_fraction=q̄ᵛ)
end

# Specializes on the model rather than the reference type (unlike the flat `set_to_mean!` reset)
# because the terrain mean must be taken at constant physical height. No `update_state!` follows:
# the terrain reference feeds only the buoyancy and pressure-gradient tendencies, no diagnostic.
function AtmosphereModels.reset_reference_state!(model::TerrainCompressibleModel)
    dynamics = model.dynamics
    ref = dynamics.reference_state
    ref === nothing && return nothing

    ref_spec = terrain_reference_mean_profiles(model)
    compute_terrain_reference_state!(ref.pressure, ref.density, ref.exner_function,
                                     ref.surface_pressure, model.grid,
                                     base_pressure(dynamics),
                                     ref_spec,
                                     standard_pressure(dynamics),
                                     model.thermodynamic_constants)

    set_reference_profile!(dynamics.reference_potential_temperature, ref_spec.reference_potential_temperature)

    return nothing
end

#####
##### Advective-form transport of the reference potential temperature
#####
##### The contravariant vertical momentum ρw̃ = ρw − s ℑzℑx(ρu) averages ρu vertically onto the
##### z-faces, and that average vanishes for a ρu that alternates in sign from level to level. In
##### the flux form ∇·(ρ𝐔̃ θ), the s ρu part of the vertical flux is what cancels the transport of a
##### height-dependent θ along the sloping coordinate surfaces; for that 2Δz pattern it cancels
##### nothing, and the flux form makes θ′ = −u s ∂θ/∂z out of a flow that crosses no isentrope.
##### The θ′ drives buoyancy, the buoyancy w, and a stratified atmosphere at rest over terrain
##### grows a grid-scale mode (e-folding ≈ 19 min for N = 0.01 s⁻¹ over slopes of 0.5, faster at
##### finer resolution).
#####
##### The ρθ tendency therefore transports the reference profile θᵣ(z) in advective form,
#####
#####   ∇·(ρ𝐔̃ θᵣ) = θᵣ ∇·(ρ𝐔̃) + ρw ∂θᵣ/∂z,
#####
##### which holds for any θᵣ that depends on height alone and reads the Cartesian ρw, which the
##### 2Δz pattern of ρu does not reach. Only θ − θᵣ goes through the flux form. Both divergences
##### use the model's advection scheme, so the two forms differ by truncation error alone and the
##### correction keeps whatever explicit fraction an adaptive-implicit vertical scheme transports.
##### The total ρθ is conserved to that truncation error rather than to round-off.
#####
##### TODO: moisture and the static-energy formulation transport stratified profiles too, and need
##### the same treatment once a reference profile of them is kept.

# A reference profile cᵣ(z) of a transported scalar, sampled at the cell centers of a
# terrain-following grid at each cell's own height, with its vertical derivative on the z-faces.
struct ReferenceProfile{V, D}
    values :: V              # cᵣ at (Center, Center, Center)
    vertical_derivative :: D # ∂cᵣ/∂z at (Center, Center, Face)
end

@regional ReferenceProfile

Adapt.adapt_structure(to, profile::ReferenceProfile) =
    ReferenceProfile(adapt(to, profile.values), adapt(to, profile.vertical_derivative))

build_reference_potential_temperature(grid, ::TerrainMetrics, ::Nothing, ref_spec) = nothing

function build_reference_potential_temperature(grid, ::TerrainMetrics, reference_state, ref_spec)
    θᵣ, _ = terrain_reference_profiles(ref_spec)
    profile = ReferenceProfile(CenterField(grid), ZFaceField(grid))
    set_reference_profile!(profile, θᵣ)
    return profile
end

set_reference_profile!(::Nothing, profile_function) = nothing

function set_reference_profile!(profile::ReferenceProfile, profile_function)
    grid = profile.values.grid
    set!(profile.values, HeightProfile(profile_function))
    fill_halo_regions!(profile.values)
    arch = architecture(grid)
    Nz = size(grid, 3)
    @apply_regionally launch!(arch, grid, :xy, _compute_reference_profile_derivative!,
                              profile.vertical_derivative, profile.values, grid, Nz)
    fill_halo_regions!(profile.vertical_derivative)
    return profile
end

# ∂cᵣ/∂z between adjacent centers of each column, in physical height. The ground and lid faces,
# where the flow crosses the coordinate surface through ρw = s ρu, extrapolate linearly from the two
# interior faces nearest to them (a column of fewer than three cells copies its one interior face).
@kernel function _compute_reference_profile_derivative!(∂z_cᵣ, cᵣ, grid, Nz)
    i, j = @index(Global, NTuple)

    for k in 2:Nz
        Δz = physical_heightᶜᶜᶜ(i, j, k, grid) - physical_heightᶜᶜᶜ(i, j, k-1, grid)
        @inbounds ∂z_cᵣ[i, j, k] = (cᵣ[i, j, k] - cᵣ[i, j, k-1]) / Δz
    end

    @inbounds begin
        if Nz ≥ 3
            ∂z_cᵣ[i, j, 1] = 2 * ∂z_cᵣ[i, j, 2] - ∂z_cᵣ[i, j, 3]
            ∂z_cᵣ[i, j, Nz+1] = 2 * ∂z_cᵣ[i, j, Nz] - ∂z_cᵣ[i, j, Nz-1]
        elseif Nz == 2
            ∂z_cᵣ[i, j, 1] = ∂z_cᵣ[i, j, 2]
            ∂z_cᵣ[i, j, 3] = ∂z_cᵣ[i, j, 2]
        end
    end
end

@inline AtmosphereModels.reference_profile_transport_correction(i, j, k, grid, dynamics::TerrainCompressibleDynamics,
                                                                advection, ρ, velocities, model_fields) =
    profile_transport_correction(i, j, k, grid, dynamics.reference_potential_temperature,
                                 advection, ρ, velocities, model_fields.ρw)

@inline profile_transport_correction(i, j, k, grid, ::Nothing, advection, ρ, velocities, ρw) = zero(grid)

@inline ρw_times_∂z_profile(i, j, k, grid, ρw, ∂z_cᵣ) = @inbounds ρw[i, j, k] * ∂z_cᵣ[i, j, k]

# ∇·(ρ𝐔̃ cᵣ) − cᵣ ∇·(ρ𝐔̃) − ρw ∂cᵣ/∂z: added to −∇·(ρ𝐔̃ c), it leaves −∇·(ρ𝐔̃ (c − cᵣ)) − cᵣ ∇·(ρ𝐔̃) − ρw ∂cᵣ/∂z.
@inline function profile_transport_correction(i, j, k, grid, profile::ReferenceProfile, advection, ρ, velocities, ρw)
    cᵣ = profile.values
    flux_form = div_ρUc(i, j, k, grid, advection, ρ, velocities, cᵣ)
    mass_divergence = div_ρUc(i, j, k, grid, advection, ρ, velocities, OneField(eltype(grid)))
    vertical = ℑzᵃᵃᶜ(i, j, k, grid, ρw_times_∂z_profile, ρw, profile.vertical_derivative)
    return @inbounds flux_form - cᵣ[i, j, k] * mass_divergence - vertical
end
