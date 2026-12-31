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
using Oceananigans.Fields: Field, ZeroField, interior, set!
using Oceananigans.Operators: ∂xᶠᶜᶜ, ∂yᶜᶠᶜ, δxᶠᶜᶜ, δyᶜᶠᶜ, Δx⁻¹ᶠᶜᶜ, Δy⁻¹ᶜᶠᶜ, ∂zᶜᶜᶠ, Δzᶜᶜᶜ, Δzᶠᶜᶜ, Δzᶜᶠᶜ,
                              ∂x_zᶠᶜᶜ, ∂y_zᶜᶠᶜ
using Oceananigans.BoundaryConditions: fill_halo_regions!, NormalFlowBoundaryCondition, FieldBoundaryConditions
using Oceananigans.Grids: halo_size, inflate_halo_size

using Breeze.TerrainFollowingDiscretization: TerrainMetrics, SlopeOutsideInterpolation,
                                              SlopeInsideInterpolation,
                                              TerrainFollowingGrid, ∂z∂x, ∂z∂y, ℑzEᵃᵃᶜ, LinearDecay
using Breeze.Thermodynamics: evaluate_profile, integrate_exner_column!,
                             newton_hydrostatic_pressure, moist_reference_constants,
                             moist_hydrostatic_pressure, VaporEquivalentExponent
using Breeze.Solvers: FixedIterations
using Breeze.AtmosphereModels: tendency_kernel_parameters, extended_tendency_faces

#####
##### Terrain-aware type alias
#####

const TerrainCompressibleDynamics = CompressibleDynamics{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:TerrainMetrics}
const TerrainCompressibleModel = AtmosphereModel{<:TerrainCompressibleDynamics}

const SplitExplicitTerrainDynamics = CompressibleDynamics{<:SplitExplicitTimeDiscretization, <:Any, <:Any, <:Any, <:Any, <:Any, <:TerrainMetrics}
@inline substep_ordering(dynamics::SplitExplicitTerrainDynamics) = dynamics.time_discretization.substep_ordering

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

    z̄ = Field{Nothing, Nothing, Center}(grid)
    minimum!(z̄, KernelFunctionOperation{Center, Center, Center}(physical_heightᶜᶜᶜ, grid))

    φ̂ = CenterField(grid)
    contributions = CenterField(grid)
    launch!(arch, grid, :xy, _interpolate_columns_to_heights!, φ̂, contributions, field, z̄, grid, Nz)

    φ_sum = Field{Nothing, Nothing, Center}(grid)
    contribution_sum = Field{Nothing, Nothing, Center}(grid)
    sum!(φ_sum, φ̂)
    sum!(contribution_sum, contributions)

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

    launch!(arch, grid, :xyz,
            terrain_transport_kernel(dynamics),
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

terrain_transport_kernel(::TerrainCompressibleDynamics) = _compute_contravariant_velocity!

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
@inline function ∂xTᶠᶜᶜ(i, j, k, grid::TerrainFollowingGrid, f, args...)
    ∂x_at_r = δxTᶠᵃᵃ(i, j, k, grid, f, args...) * Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    ∂z_f = ℑzEᵃᵃᶜ(i, j, k, grid, ℑxTᶠᵃᵃ, ∂zTᶜᶜᶠ, f, args...)
    ∂x_z = ∂x_zᶠᶜᶜ(i, j, k, grid)
    return ∂x_at_r - ∂x_z * ∂z_f
end

@inline function ∂yTᶜᶠᶜ(i, j, k, grid::TerrainFollowingGrid, f, args...)
    ∂y_at_r = δyTᵃᶠᵃ(i, j, k, grid, f, args...) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    ∂z_f = ℑzEᵃᵃᶜ(i, j, k, grid, ℑyTᵃᶠᵃ, ∂zTᶜᶜᶠ, f, args...)
    ∂y_z = ∂y_zᶜᶠᶜ(i, j, k, grid)
    return ∂y_at_r - ∂y_z * ∂z_f
end

# The damping scales of `CartesianVerticalMomentum`, limited where the coordinate surfaces are steep
# (see `horizontal_damping_scales`): r is the height a surface changes by across a cell, in layer depths.
@inline function κˣ(i, j, k, grid::TerrainFollowingGrid, s::SteepnessLimitedDampingScale, Δτ)
    r = ∂x_zᶠᶜᶜ(i, j, k, grid) * Δxᶠᶜᶜ(i, j, k, grid) / Δzᶠᶜᶜ(i, j, k, grid)
    return κˣ(i, j, k, grid, s.scale, Δτ) / (1 + r^2)
end

@inline function κʸ(i, j, k, grid::TerrainFollowingGrid, s::SteepnessLimitedDampingScale, Δτ)
    r = ∂y_zᶜᶠᶜ(i, j, k, grid) * Δyᶜᶠᶜ(i, j, k, grid) / Δzᶜᶠᶜ(i, j, k, grid)
    return κʸ(i, j, k, grid, s.scale, Δτ) / (1 + r^2)
end

# Divergence damping differentiates at constant physical height.
@inline x_damping_gradient(i, j, k, grid::TerrainFollowingGrid, args...) = ∂xTᶠᶜᶜ(i, j, k, grid, args...)
@inline y_damping_gradient(i, j, k, grid::TerrainFollowingGrid, args...) = ∂yTᶜᶠᶜ(i, j, k, grid, args...)

function initialize_vertical_momentum_perturbation!(substepper, model::TerrainCompressibleModel, Uᴸ_outer,
                                                    residual = nothing)
    grid = model.grid
    arch = architecture(grid)
    launch!(arch, grid, :xyz, _initialize_terrain_vertical_momentum_perturbation!,
            substepper.momentum_perturbation.w,
            Uᴸ_outer.ρu, Uᴸ_outer.ρv, Uᴸ_outer.ρw,
            model.momentum.ρu, model.momentum.ρv, model.momentum.ρw,
            grid, model.dynamics, residual)
    return nothing
end

@kernel function _initialize_terrain_vertical_momentum_perturbation!(ρw̃′,
                                                                     ρu_outer, ρv_outer, ρw_outer,
                                                                     ρu_stage, ρv_stage, ρw_stage,
                                                                     grid, dynamics, residual)
    i, j, k = @index(Global, NTuple)
    ordering = substep_ordering(dynamics)
    ρw̃_outer = loop_vertical_momentum(i, j, k, grid, ordering, dynamics, ρu_outer, ρv_outer, ρw_outer)
    ρw̃_stage = loop_vertical_momentum(i, j, k, grid, ordering, dynamics, ρu_stage, ρv_stage, ρw_stage)
    @inbounds ρw̃′[i, j, k] = with_terrain_residual(i, j, k, grid, dynamics, ρw̃_outer - ρw̃_stage, residual)
end

# What the rounded start state lacks of the exact one (see `start_state_residual`), as a
# contravariant momentum: the transform is linear.
@inline with_terrain_residual(i, j, k, grid, dynamics, ρw̃′, ::Nothing) = ρw̃′
@inline with_terrain_residual(i, j, k, grid, dynamics, ρw̃′, residual) =
    ρw̃′ + loop_vertical_momentum(i, j, k, grid, substep_ordering(dynamics), dynamics, residual.ρu, residual.ρv, residual.ρw)

# The terrain flux of the horizontal momentum perturbations at the interior z-faces, read without
# halos like the rest of the substep loop: the slope projection `acoustic_recovered_vertical_momentum`
# adds to the relative momentum.
@inline function terrain_momentum_flux(i, j, k, grid, dynamics::TerrainCompressibleDynamics, ρu′, ρv′)
    slope_x = terrain_slope_x_ccf(i, j, k, grid)
    slope_y = terrain_slope_y_ccf(i, j, k, grid)
    ρu′ᶜᶜᶠ = ℑzTᵃᵃᶠ(i, j, k, grid, ℑxTᶜᵃᵃ, ρu′)
    ρv′ᶜᶜᶠ = ℑzTᵃᵃᶠ(i, j, k, grid, ℑyTᵃᶜᵃ, ρv′)
    flux = slope_x * ρu′ᶜᶜᶠ + slope_y * ρv′ᶜᶜᶠ
    interior_face = (k > 1) & (k < size(grid, 3) + 1)
    return ifelse(interior_face, flux, zero(flux))
end

# The same flux at an interior face, from the horizontal averages of the levels below and above
@inline function terrain_level_momentum(i, j, k, grid, ::TerrainCompressibleDynamics, ρu′, ρv′)
    ρu′ᶜᶜᶜ = ℑxTᶜᵃᵃ(i, j, k, grid, ρu′)
    ρv′ᶜᶜᶜ = ℑyTᵃᶜᵃ(i, j, k, grid, ρv′)
    return (ρu = ρu′ᶜᶜᶜ, ρv = ρv′ᶜᶜᶜ)
end

@inline terrain_face_flux(i, j, k, grid, ::TerrainCompressibleDynamics, ρu′, ρv′, L⁻::NamedTuple, L⁺::NamedTuple) =
    terrain_slope_x_ccf(i, j, k, grid) * (L⁻.ρu + L⁺.ρu) / 2 +
    terrain_slope_y_ccf(i, j, k, grid) * (L⁻.ρv + L⁺.ρv) / 2

validate_three_sweep_column(dynamics::TerrainCompressibleDynamics) =
    substep_ordering(dynamics) isa CartesianVerticalMomentum ||
        throw(ArgumentError("`ThreeSweepColumn` requires `substep_ordering = CartesianVerticalMomentum()` over terrain."))

fill_residual_halos!(residual::NamedTuple, model::TerrainCompressibleModel) = foreach(fill_halo_regions!, residual)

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

# κ = θ s² / ω² of the added mass at the z-face k (`TerrainAddedMass`), s² the squared slope there
@inline squared_slope_ccf(i, j, k, grid) = terrain_slope_x_ccf(i, j, k, grid)^2 + terrain_slope_y_ccf(i, j, k, grid)^2

# Over terrain whose z-faces are nowhere steeper than `added_mass_slope_threshold` the column solve
# takes no added mass, and its kernels are those of flat ground.
function terrain_added_mass(grid::TerrainFollowingGrid, ordering::CartesianVerticalMomentum, ω)
    squared_slope = KernelFunctionOperation{Center, Center, Face}(squared_slope_ccf, grid)
    sqrt(maximum(squared_slope)) > added_mass_slope_threshold(ω) || return nothing
    return terrain_added_mass(ordering, ω)
end

@inline added_mass_ratio(i, j, k, grid::TerrainFollowingGrid, a::TerrainAddedMass) =
    a.ratio * squared_slope_ccf(i, j, k, grid)

"""
$(TYPEDEF)

The added mass of a column under `LinearDecay`, where the slope of a face is that of the ground
times 1 − r / H: `ground` is κ for the slope of the ground and `inverse_top` is 1 / H, so a
level takes its κ from the reference height of its face alone.
"""
struct ColumnAddedMass{FT}
    ground :: FT
    inverse_top :: FT
    old_weight :: FT
end

@inline column_added_mass(i, j, grid::TerrainFollowingGrid, a::TerrainAddedMass) =
    column_added_mass(i, j, grid, grid.z.formulation, a)

@inline column_added_mass(i, j, grid, formulation, a::TerrainAddedMass) = a

@inline function column_added_mass(i, j, grid, formulation::LinearDecay, a::TerrainAddedMass)
    slope_x = ℑxᶜᵃᵃ(i, j, 1, grid, formulation.∂x_h)
    slope_y = ℑyᵃᶜᵃ(i, j, 1, grid, formulation.∂y_h)
    return ColumnAddedMass(a.ratio * (slope_x^2 + slope_y^2), 1 / formulation.z_top, a.old_weight)
end

@inline added_mass_ratio(i, j, k, grid::TerrainFollowingGrid, a::ColumnAddedMass) =
    a.ground * (1 - rnode(k, grid, Face()) * a.inverse_top)^2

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
terrain_ρw_boundary_conditions(grid, ρw_bcs, dynamics) = terrain_ρw_boundary_conditions(grid, ρw_bcs)
terrain_ρw_boundary_conditions(grid, ρw_bcs) = ρw_bcs
terrain_ρw_boundary_conditions(::TerrainFollowingGrid, ρw_bcs) =
    terrain_bottom_condition(ρw_bcs, terrain_kinematic_bottom_ρw)

terrain_bottom_condition(ρw_bcs, condition) =
    FieldBoundaryConditions(; west = ρw_bcs.west, east = ρw_bcs.east,
                              south = ρw_bcs.south, north = ρw_bcs.north,
                              bottom = NormalFlowBoundaryCondition(condition; discrete_form = true),
                              top = ρw_bcs.top, immersed = ρw_bcs.immersed)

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

#####
##### Stored dry-mass-weighted perturbation pressure gradients
#####
##### The correction above evaluates qᵈ ∂x p′ at the x-faces (i, i + 1) × (k − 1, k) and qᵈ ∂y p′ at
##### the y-faces (j, j + 1) × (k − 1, k) of every z-face, and `_build_vertical_rhs!` takes it twice,
##### for (ρθ)′★ and for the old (ρθ)′: sixteen chain-rule gradients per z-face per substep, each
##### face gradient evaluated by four z-faces. The kernels below evaluate each face gradient once
##### and the rhs interpolates the stored values.
#####

perturbation_pressure_gradient_storage(grid::TerrainFollowingGrid) =
    (predictor = (x = XFaceField(grid), y = YFaceField(grid)),
     old       = (x = XFaceField(grid), y = YFaceField(grid)))

# The faces the interpolations of `stored_horizontal_linearized_pressure_gradient_correction` read
# from cells 1:N. `ℑxTᶜᵃᵃ` and `ℑyTᵃᶜᵃ` read face N + 1 on a two-sided dimension (a wall, an open
# boundary or a seam between ranks: there the gradient reads what the in-place evaluation reads),
# wrap to face 1 on a periodic one, and read the single face of a `Flat` one.
interpolated_faces(::Type{<:TwoSided}, N) = 1:N+1
interpolated_faces(topology, N) = 1:N

# Launched where `_build_vertical_rhs!` would evaluate the gradients in place: after the predictor's
# implicit advection and halo fill, before anything writes (ρθ)′.
# `launch` is the `launch_configuration` of the substepper: `nothing` for Oceananigans' `launch!`.
function store_perturbation_pressure_gradients!(P::NamedTuple, substepper, model, launch = nothing)
    grid = model.grid
    Nx, Ny, Nz = size(grid)
    TX, TY, _ = topology(grid)
    ρθ′★ = substepper.density_potential_temperature_predictor
    ρθ′ = substepper.density_potential_temperature_perturbation
    Cᴸ = substepper.linearization_pressure_coefficient
    x_faces = (interpolated_faces(TX, Nx), 1:Ny, 1:Nz)
    y_faces = (1:Nx, interpolated_faces(TY, Ny), 1:Nz)
    launch_gradient_store!(launch, grid, x_faces, _store_x_perturbation_pressure_gradients!,
                           P.predictor.x, P.old.x, grid, model.dynamics, ρθ′★, ρθ′, Cᴸ)
    launch_gradient_store!(launch, grid, y_faces, _store_y_perturbation_pressure_gradients!,
                           P.predictor.y, P.old.y, grid, model.dynamics, ρθ′★, ρθ′, Cᴸ)
    return nothing
end

# Both gradients are evaluated before either is stored, so that no store comes between the loads
# they share (Cᴸ, qᵈ and the metrics).
@kernel function _store_x_perturbation_pressure_gradients!(predictor_x, old_x, grid, dynamics, ρθ′★, ρθ′, Cᴸ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ∂x_p′★ = dry_mass_weightedᶠᶜᶜ(i, j, k, grid, dynamics, ∇ˣp′, ρθ′★, Cᴸ)
        ∂x_p′ˢ⁻ = dry_mass_weightedᶠᶜᶜ(i, j, k, grid, dynamics, ∇ˣp′, ρθ′, Cᴸ)
        predictor_x[i, j, k] = ∂x_p′★
        old_x[i, j, k] = ∂x_p′ˢ⁻
    end
end

@kernel function _store_y_perturbation_pressure_gradients!(predictor_y, old_y, grid, dynamics, ρθ′★, ρθ′, Cᴸ)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        ∂y_p′★ = dry_mass_weightedᶜᶠᶜ(i, j, k, grid, dynamics, ∇ʸp′, ρθ′★, Cᴸ)
        ∂y_p′ˢ⁻ = dry_mass_weightedᶜᶠᶜ(i, j, k, grid, dynamics, ∇ʸp′, ρθ′, Cᴸ)
        predictor_y[i, j, k] = ∂y_p′★
        old_y[i, j, k] = ∂y_p′ˢ⁻
    end
end

# The slope projection of `terrain_horizontal_linearized_pressure_gradient_correction` with each
# dry-mass-weighted face gradient replaced by a load of its stored value `P.x`, `P.y`. The array
# methods of `ℑxTᶜᵃᵃ` and `ℑyTᵃᶜᵃ` average the same two faces with the same `FT(0.5) * (a + b)` as
# the function methods the in-place form goes through, and `ℑzTᵃᵃᶠ` is the same method in both.
@inline function stored_horizontal_linearized_pressure_gradient_correction(i, j, k, grid::TerrainFollowingGrid, P)
    slope_x = terrain_slope_x_ccf(i, j, k, grid)
    slope_y = terrain_slope_y_ccf(i, j, k, grid)
    ∂x_p′_ccf = ℑzTᵃᵃᶠ(i, j, k, grid, ℑxTᶜᵃᵃ, P.x)
    ∂y_p′_ccf = ℑzTᵃᵃᶠ(i, j, k, grid, ℑyTᵃᶜᵃ, P.y)
    return slope_x * ∂x_p′_ccf + slope_y * ∂y_p′_ccf
end

# The vertical gradient of the perturbation pressure, read without halos like the rest of the
# substep loop; `vertical_pressure_force′` weights it by qᵈ and subtracts the slope correction.
@inline ∇ᶻp′(i, j, k, grid, dynamics::TerrainCompressibleDynamics, ρθ′, Cᴸ) =
    ∂zTᶜᶜᶠ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ)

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
    ∂x_p′ = δxTᶠᵃᵃ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) *
            Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
    correction = ℑzEᵃᵃᶜ(i, j, k, grid, ℑxTᶠᵃᵃ, slope_x_times_∂z_linearized_pressure, ρθ′, Cᴸ)
    return ∂x_p′ - correction
end

@inline function terrain_y_linearized_pressure_gradient(i, j, k, grid, dynamics,
                                                        ::SlopeInsideInterpolation,
                                                        ρθ′, Cᴸ)
    ∂y_p′ = δyTᵃᶠᵃ(i, j, k, grid, δpᴸ, ρθ′, Cᴸ) *
            Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    correction = ℑzEᵃᵃᶜ(i, j, k, grid, ℑyTᵃᶠᵃ, slope_y_times_∂z_linearized_pressure, ρθ′, Cᴸ)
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
    # image of face 1, so a local halo fill provides it; seams between ranks are computed instead (see
    # `horizontal_momentum_tendency_kernel_parameters`), so no halos are communicated here. The fill
    # comes after the boundary-flux and closure tendencies are added, so the image includes them.
    fill_halo_regions!(Gⁿ.ρu; only_local_halos=true)
    fill_halo_regions!(Gⁿ.ρv; only_local_halos=true)

    # The stage-entry pressure gradient, frozen over the stage: computed once here, at the faces
    # where the momentum tendencies are (including the seams between ranks), and read by this kernel
    # (at face i + 1, j + 1, with periodic images from a local halo fill) and by every substep.
    ∇pᴸ = substepper.stage_pressure_gradient
    x_parameters, y_parameters = AtmosphereModels.horizontal_momentum_tendency_kernel_parameters(model)
    launch!(arch, grid, x_parameters, _compute_stage_x_pressure_gradient!, ∇pᴸ.x, grid, dynamics)
    launch!(arch, grid, y_parameters, _compute_stage_y_pressure_gradient!, ∇pᴸ.y, grid, dynamics)
    impose_ground_constraint_on_stage_forces!(grid, dynamics, ∇pᴸ, g, vertical_pressure_tendency_factor)
    fill_halo_regions!(∇pᴸ.x; only_local_halos=true)
    fill_halo_regions!(∇pᴸ.y; only_local_halos=true)

    launch!(arch, grid, :xyz, _assemble_terrain_slow_vertical_momentum_tendency!,
            substepper.slow_vertical_momentum_tendency,
            Gⁿ.ρu, Gⁿ.ρv, Gⁿ.ρw,
            dynamics.pressure,
            dynamics.total_density,
            reference_pressure_field(dynamics.reference_state),
            reference_density_field(dynamics.reference_state),
            model.momentum.ρw,
            grid, dynamics, g, vertical_pressure_tendency_factor, substepper.sponge, direction, ∇pᴸ)

    return nothing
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

@kernel function _compute_stage_x_pressure_gradient!(∂x_p, grid, dynamics)
    i, j, k = @index(Global, NTuple)
    @inbounds ∂x_p[i, j, k] = AtmosphereModels.x_pressure_gradient(i, j, k, grid, dynamics)
end

@kernel function _compute_stage_y_pressure_gradient!(∂y_p, grid, dynamics)
    i, j, k = @index(Global, NTuple)
    @inbounds ∂y_p[i, j, k] = AtmosphereModels.y_pressure_gradient(i, j, k, grid, dynamics)
end

impose_ground_constraint_on_stage_forces!(grid, dynamics, pressure, g, factor) = nothing

@inline function terrain_slow_flux(i, j, k, grid, dynamics, Gⁿρu, Gⁿρv)
    slope_x = terrain_slope_x_ccf(i, j, k, grid)
    slope_y = terrain_slope_y_ccf(i, j, k, grid)
    Gⁿρu_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑxᶜᵃᵃ, Gⁿρu)
    Gⁿρv_ccf = ℑzᵃᵃᶠ(i, j, k, grid, ℑyᵃᶜᵃ, Gⁿρv)

    return slope_x * Gⁿρu_ccf + slope_y * Gⁿρv_ccf
end

@kernel function _assemble_terrain_slow_vertical_momentum_tendency!(Gˢρw̃,
                                                                    Gⁿρu, Gⁿρv, Gⁿρw,
                                                                    pᴸ, ρᴸ, pᵣ, ρᵣ, ρwᴸ,
                                                                    grid::TerrainFollowingGrid, dynamics, g,
                                                                    vertical_pressure_tendency_factor,
                                                                    sponge, direction, ∇pᴸ)
    i, j, k = @index(Global, NTuple)

    qᵈ = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, dynamics)
    ∂z_p′ = terrain_vertical_pressure_gradient(i, j, k, grid, pᴸ, pᵣ)
    ρ′ᶜᶜᶠ = terrain_vertical_buoyancy_density(i, j, k, grid, ρᴸ, ρᵣ)
    Gⁿρw̃ = slow_loop_vertical_momentum_tendency(i, j, k, grid, substep_ordering(dynamics), dynamics, Gⁿρu, Gⁿρv, Gⁿρw)
    horizontal_pressure_gradient = slow_terrain_pressure_projection(i, j, k, grid, substep_ordering(dynamics), dynamics, ∇pᴸ)
    # Rayleigh damping of the stage-entry momentum; the acoustic perturbation half is in the column
    # tridiag. The damped variable is the **Cartesian** ρw, even though this tendency drives ρw̃:
    # ∂t(ρw̃) = ∂t(ρw) − slopeₓ ∂t(ρu) − slopeᵧ ∂t(ρv), so asking for ∂t(ρw) ⊃ −γ ρw puts −γ ρwᴸ
    # here. Damping ρw̃ᴸ instead would be wrong by the mean flow: a horizontally uniform wind over
    # sloping coordinate surfaces has ρw = 0 but ρw̃ = −slope·ρu ≠ 0 (0.4 m s⁻¹ of w̃ at 10 km for
    # the Schär case), so it would drive the mean flow to follow the coordinate surfaces and radiate
    # a spurious terrain-locked stationary wave out of the sponge layer. The perturbation half is
    # unaffected: (ρw̃)′ carries no mean-flow offset, since the offset lives entirely in ρw̃ᴸ.
    sponge_tendency = sponge_slow_tendency(i, j, k, grid, sponge, ρwᴸ, direction)

    @inbounds Gˢρw̃[i, j, k] = (Gⁿρw̃ -
                                qᵈ * (vertical_pressure_tendency_factor * ∂z_p′ + g * ρ′ᶜᶜᶠ) +
                                horizontal_pressure_gradient +
                                sponge_tendency) * (k > 1)
end

# The slow tendency of the loop's vertical momentum: of the relative momentum, the Cartesian
# tendency less the terrain flux of the horizontal ones, plus the terrain projection of the
# stage-entry horizontal pressure force. The Cartesian momentum takes neither: the horizontal
# momentum takes both forces in Step A and the terrain flux is diagnosed from it.
@inline slow_loop_vertical_momentum_tendency(i, j, k, grid, ::TerrainRelativeFlux, dynamics, Gⁿρu, Gⁿρv, Gⁿρw) =
    @inbounds Gⁿρw[i, j, k] - terrain_slow_flux(i, j, k, grid, dynamics, Gⁿρu, Gⁿρv)
@inline slow_loop_vertical_momentum_tendency(i, j, k, grid, ::CartesianVerticalMomentum, dynamics, Gⁿρu, Gⁿρv, Gⁿρw) =
    @inbounds Gⁿρw[i, j, k]

@inline slow_terrain_pressure_projection(i, j, k, grid, ::TerrainRelativeFlux, dynamics, ∇pᴸ) =
    terrain_horizontal_pressure_gradient_correction(i, j, k, grid, dynamics, ∇pᴸ)
@inline slow_terrain_pressure_projection(i, j, k, grid, ::CartesianVerticalMomentum, dynamics, ∇pᴸ) = zero(grid)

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
    correction = ℑzEᵃᵃᶜ(i, j, k, grid, ℑxᶠᵃᵃ, slope_x_times_∂z, args...)
    return ∂x_at_r - correction
end

@inline function terrain_y_gradient(i, j, k, grid, ::SlopeInsideInterpolation, args...)
    ∂y_at_r = δyᶜᶠᶜ(i, j, k, grid, args...) * Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
    correction = ℑzEᵃᵃᶜ(i, j, k, grid, ℑyᵃᶠᵃ, slope_y_times_∂z, args...)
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
    k′ = clamp(k, 2, size(grid, 3))
    return - ∂zᶜᶜᶠ(i, j, k′, grid, pᵣ) / ℑzᵃᵃᶠ(i, j, k′, grid, ρᵣ)
end

@inline hydrostatic_residual(i, j, k, grid, g, p, pᵣ, ρ, ρᵣ) =
    ∂zᶜᶜᶠ(i, j, k, grid, perturbation_pressure, p, pᵣ) + g * ℑzᵃᵃᶠ(i, j, k, grid, perturbation_density, ρ, ρᵣ)

@inline perturbation_weight(i, j, k, grid, g, ρ, ρᵣ) = g * perturbation_density(i, j, k, grid, ρ, ρᵣ)

@inline slope_times_hydrostatic_residual(i, j, k, grid, ::SlopeOutsideInterpolation, ℑh, slope, slopeᶠ, args...) =
    slopeᶠ(i, j, k, grid) * ℑzEᵃᵃᶜ(i, j, k, grid, ℑh, hydrostatic_residual, args...)

@inline slope_times_hydrostatic_residual(i, j, k, grid, ::SlopeInsideInterpolation, ℑh, slope, slopeᶠ, args...) =
    ℑzEᵃᵃᶜ(i, j, k, grid, ℑh, slope_times, slope, hydrostatic_residual, args...)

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

    launch!(arch, grid, :xyz, _compute_terrain_density_tendency!, Gρ, grid, model.momentum, ρw̃)
    impose_ground_constraint_on_slow_tendencies!(model, model.dynamics)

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
    launch!(arch, grid, :xyz,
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

    fill_halo_regions!(model.temperature)
    fill_halo_regions!(dynamics.pressure)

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
function compute_terrain_reference_state!(pᵣ, ρᵣ, πᵣ, pˢ, grid, p₀, ref_spec, pˢᵗ, constants)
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
    fill_halo_regions!(θ)

    qᵛ = terrain_reference_vapor_field(qᵛᵣ, grid)
    θˢ, qᵛˢ = terrain_surface_reference_fields!(pˢ, grid, p₀, θᵣ, qᵛᵣ, pˢᵗ, constants)

    launch!(arch, grid, :xy, _compute_terrain_reference_state!,
            πᵣ, pᵣ, ρᵣ, θ, qᵛ, θˢ, qᵛˢ, pˢ, grid, Nz, pˢᵗ, Rᵈ, Rᵛ, cᵖᵈ, cᵖᵛ, g)

    fill_halo_regions!(pᵣ)
    fill_halo_regions!(ρᵣ)
    fill_halo_regions!(πᵣ)

    return nothing
end

# Vapor mass fraction of the reference atmosphere at cell centers. A dry reference (`nothing`)
# becomes a `ZeroField`, so `moist_reference_constants(0, …)` recovers the dry constants exactly and
# the column kernel needs no dry/moist branch.
terrain_reference_vapor_field(::Nothing, grid) = ZeroField(eltype(grid))

function terrain_reference_vapor_field(qᵛᵣ, grid)
    qᵛ = CenterField(grid)
    set!(qᵛ, HeightProfile(qᵛᵣ))
    fill_halo_regions!(qᵛ)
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
# hydrostatic balance. The surface sits at the bottom face and the first cell center half a cell
# above it, so the anchoring balance spans Δzᶜᶜᶜ/2; the interior faces are the same recurrence the
# height-coordinate reference uses (`integrate_exner_column!`).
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
    Δz = Δzᶜᶜᶜ(i, j, 1, grid) / 2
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

    return nothing
end

validate_two_sweep_column(::TerrainCompressibleDynamics, ::Nothing) =
    throw(ArgumentError("`TwoSweepColumn` needs the stored perturbation pressure gradients on terrain-following " *
                        "grids (`perturbation_pressure_gradient_storage`). Use `SeparateColumnLaunches`."))
