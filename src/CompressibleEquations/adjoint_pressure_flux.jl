using Oceananigans.DistributedComputations: all_reduce
using Oceananigans.Operators: Vᶠᶜᶜ, Vᶜᶠᶜ, Azᶜᶜᶠ, Δyᶠᶜᶜ, Δxᶜᶠᶜ, Δrᵃᵃᶜ, Δrᵃᵃᶠ, Δr⁻¹ᵃᵃᶠ, σⁿ
using Breeze.TerrainFollowingDiscretization: LinearDecay, b_linear

"""
$(TYPEDEF)

Experimental terrain discretization for [`CompressibleDynamics`](@ref) on stationary
terrain. Use `terrain_discretization=AdjointPressureFlux()` after materializing the terrain.

The terrain correction to the relative vertical mass flux uses the volume-weighted
adjoint of the correction to the horizontal pressure gradient. The ground condition
includes the work of the diagnostic vertical momentum in the bottom half-cell.
Together these operators conserve semidiscrete acoustic energy for small dry
perturbations about uniform rest.

The stationary terrain transpose is cached at model construction, as one coupling
per horizontal face and level for each non-flat horizontal direction and two weights
per vertical face. Under `LinearDecay` each of them is the product of a factor per level
and a factor per column or horizontal face, and only the factors are stored.
Rebuild the model after changing the terrain geometry.
"""
struct AdjointPressureFlux{W}
    workspace :: W
end

AdjointPressureFlux() = AdjointPressureFlux(nothing)
Adapt.adapt_structure(to, stencil::AdjointPressureFlux) = AdjointPressureFlux(adapt(to, stencil.workspace))
Base.summary(::AdjointPressureFlux) = "AdjointPressureFlux"

const AdjointPressureFluxMetrics = TerrainMetrics{<:Any, <:Any, <:Any, <:Any, <:AdjointPressureFlux}
const AdjointPressureFluxDynamics = CompressibleDynamics{<:Any, <:Any, <:Any, <:Any, <:Any, <:Any, <:AdjointPressureFluxMetrics}

@inline terrain_workspace(d) = d.terrain_metrics.pressure_gradient_stencil.workspace
prepare_terrain_metrics(metrics, dynamics, grid, gravity) = metrics

function prepare_terrain_metrics(m::AdjointPressureFluxMetrics, dynamics, grid, gravity)
    FT = eltype(grid)
    arch = architecture(grid)
    plane() = Field{Center, Center, Nothing}(grid)
    rhs, a, b = plane(), plane(), plane()
    # R R† has nonnegative entries. Its largest row sum bounds its infinity norm.
    # For steep ground damp Richardson so the iteration still contracts.
    fill!(a, one(FT))
    launch!(arch, grid, :xy, _wall_row_sums!, b, grid, a)
    bound = all_reduce(max, maximum(interior(b)), arch)
    isfinite(bound) || throw(ArgumentError("Non-finite terrain surface metric."))
    α = bound ≤ FT(0.5) ? one(FT) : inv(one(FT) + bound)
    rate = α == 1 ? bound : 1 - α
    terms = iszero(rate) ? 0 : max(1, ceil(Int, log(eps(FT)) / log(rate)))
    surface = (; rhs, a, b, α, terms)
    geometry = adjoint_geometry(grid)
    split = dynamics.time_discretization isa SplitExplicitTimeDiscretization
    old = split ? stage_pressure_gradient_storage(grid) : nothing
    predictor = split ? stage_pressure_gradient_storage(grid) : nothing
    cache = split ? (; old, predictor) : nothing
    return TerrainMetrics(m.topography, m.∂x_h, m.∂y_h, m.z_top, AdjointPressureFlux((; surface, cache, geometry, gravity=FT(gravity))))
end

#####
##### Geometry shared by the gradient and mass transport. Each pressure
##### weight is used in reverse in the terrain contribution to transport.
#####

@inline terrain_center(i, j, k, grid) = znode(i, j, k, grid, Center(), Center(), Center())
@inline terrain_face(i, j, k, grid) = znode(i, j, k, grid, Center(), Center(), Face())
@inline wall_depth(i, j, grid) = terrain_center(i, j, 1, grid) - terrain_face(i, j, 1, grid)
@inline terrain_next(i, n, T) = ifelse(T === Periodic && i == n, 1, i + 1)
@inline terrain_previous(i, n, T) = ifelse(T === Periodic && i == 1, n, i - 1)
@inline terrain_left(i, j, grid, ::Val{:x}) = (terrain_previous(i, grid.Nx, topology(grid, 1)), j)
@inline terrain_left(i, j, grid, ::Val{:y}) = (i, terrain_previous(j, grid.Ny, topology(grid, 2)))
@inline terrain_right(i, j, grid, ::Val{:x}) = (terrain_next(i, grid.Nx, topology(grid, 1)), j)
@inline terrain_right(i, j, grid, ::Val{:y}) = (i, terrain_next(j, grid.Ny, topology(grid, 2)))
@inline edge_span(i, j, k, grid, ::Val{:x}) = Δyᶠᶜᶜ(i, j, k, grid)
@inline edge_span(i, j, k, grid, ::Val{:y}) = Δxᶜᶠᶜ(i, j, k, grid)
@inline edge_area(i, j, k, grid, ::Val{:x}) = Axᶠᶜᶜ(i, j, k, grid)
@inline edge_area(i, j, k, grid, ::Val{:y}) = Ayᶜᶠᶜ(i, j, k, grid)
@inline edge_volume(i, j, k, grid, ::Val{:x}) = Vᶠᶜᶜ(i, j, k, grid)
@inline edge_volume(i, j, k, grid, ::Val{:y}) = Vᶜᶠᶜ(i, j, k, grid)

@inline function closed_edge(i, n, T)
    left, right = closed_sides(T)
    return T === Flat || (left && i == 1) || (right && i == n+1)
end

@inline skip_edge(i, j, grid, ::Val{:x}) = closed_edge(i, grid.Nx, topology(grid, 1))
@inline skip_edge(i, j, grid, ::Val{:y}) = closed_edge(j, grid.Ny, topology(grid, 2))

#####
##### The heights enter the gradient and the transport only through three differences: between the
##### levels of a column, in the secant weights and in the distance of a secant, and between the two
##### columns of an edge at one level. `PointwiseGeometry` takes each difference from the heights
##### themselves, and stores a weight and a coupling per grid point.
#####
##### Under `LinearDecay` the height is z = r σ + h with the stretching σ = 1 − h / H of the column,
##### so the differences factor into a part per level and a part per column or edge:
#####
#####   z(k) − z(k−1) = [r(k) − r(k−1)] σ,     zᵢ(k) − zₗ(k) = [1 − r(k) / H] (hᵢ − hₗ),
#####
##### and the secant weights, ratios of differences within a column, depend on the level alone.
##### `SeparableGeometry` takes the differences in this form, where no height cancels, and stores
##### the factors: three arrays of levels and three planes in place of four arrays of grid points.
##### The gradient and the transport take the same differences, so they stay transposes of each other.
#####

struct PointwiseGeometry end
struct SeparableGeometry end

@inline geometry_form(grid) = PointwiseGeometry()
@inline geometry_form(grid::TerrainFollowingGrid) = formulation_geometry(grid.z.formulation)
@inline formulation_geometry(formulation) = PointwiseGeometry()
@inline formulation_geometry(::LinearDecay) = SeparableGeometry()

# The height of a level for the secant weights. The stretching and the terrain of a column
# cancel in them, so the reference height serves under `LinearDecay`.
@inline level_height(i, j, k, grid, ::PointwiseGeometry) = terrain_center(i, j, k, grid)
@inline level_height(i, j, k, grid, ::SeparableGeometry) = rnode(k, grid, Center())

# The distance between the levels k − 1 and k of a column
@inline secant_distance(i, j, k, grid, ::PointwiseGeometry) = terrain_center(i, j, k, grid) - terrain_center(i, j, k-1, grid)
@inline secant_distance(i, j, k, grid, ::SeparableGeometry) = Δrᵃᵃᶠ(i, j, k, grid) * σⁿ(i, j, k, grid, Center(), Center(), Face())

@inline edge_scaling(i, j, grid, ::Val{:x}) = σⁿ(i, j, 1, grid, Face(), Center(), Center())
@inline edge_scaling(i, j, grid, ::Val{:y}) = σⁿ(i, j, 1, grid, Center(), Face(), Center())

# The factors of the height difference across an edge at level k
@inline level_decay(k, grid) = b_linear(rnode(k, grid, Center()), grid.z.formulation.z_top)

@inline function terrain_difference(i, j, grid, axis)
    l, m = terrain_left(i, j, grid, axis)
    h = grid.z.formulation.h
    return @inbounds h[i, j, 1] - h[l, m, 1]
end

@inline function edge_height_difference(i, j, k, grid, axis, ::PointwiseGeometry)
    l, m = terrain_left(i, j, grid, axis)
    return terrain_center(i, j, k, grid) - terrain_center(l, m, k, grid)
end

@inline edge_height_difference(i, j, k, grid, axis, ::SeparableGeometry) =
    level_decay(k, grid) * terrain_difference(i, j, grid, axis)

# At a horizontal edge, differentiate the quadratic interpolant through
# three physical heights in each column. Its two secant weights sum to one.
# Shift the stencil inwards at the walls. A two-level column has one secant.
@inline pressure_weights(i, j, k, grid) = pressure_weights(i, j, k, grid, geometry_form(grid))

@inline function pressure_weights(i, j, k, grid, form)
    grid.Nz == 2 && return 2, one(grid), zero(grid)
    r = clamp(k, 2, grid.Nz-1)
    a = level_height(i, j, r-1, grid, form)
    b = level_height(i, j, r, grid, form)
    c = level_height(i, j, r+1, grid, form)
    z = level_height(i, j, k, grid, form)
    # The two secants sample the derivative at (a+b)/2 and (b+c)/2.
    lower = ((c - z) + (b - z)) / (c - a)
    return r, lower, 1 - lower
end

@inline pressure_coupling(i, j, k, grid, axis) = pressure_coupling(i, j, k, grid, axis, geometry_form(grid))

@inline pressure_coupling(i, j, k, grid, axis, form::PointwiseGeometry) =
    edge_area(i, j, k, grid, axis) * edge_height_difference(i, j, k, grid, axis, form) / 2

# The same coupling, the area of the edge Δy Δr σ times half the height difference, with the
# factors of the level first and those of the edge second
@inline pressure_coupling(i, j, k, grid, axis, ::SeparableGeometry) =
    level_coupling(k, grid) * edge_coupling(i, j, grid, axis)

@inline level_coupling(k, grid) = Δrᵃᵃᶜ(1, 1, k, grid) * level_decay(k, grid)
@inline edge_coupling(i, j, grid, axis) =
    edge_span(i, j, 1, grid, axis) * edge_scaling(i, j, grid, axis) * terrain_difference(i, j, grid, axis) / 2

@inline function wall_coefficient(i, j, grid, axis)
    l, m = terrain_left(i, j, grid, axis)
    return edge_span(i, j, 1, grid, axis) * (terrain_face(i, j, 1, grid) - terrain_face(l, m, 1, grid)) / 2
end

#####
##### The terrain mass flux B(ρu, ρv) through the z-face k: the transpose of the pressure
##### reconstruction. Every horizontal edge e of a column c couples to the column's own secant weights,
#####
#####   B(k) = Σᵣ W(r, k) S(r) + G(k) S₀,    S(r) = Σₑ Cₑ(r) uₑ(r),    S₀ = Σₑ C⁰ₑ uₑ(1),
#####
##### so the four edges are summed once per level, S(r), and weighted twice, for the faces below and
##### above the level. C is `pressure_coupling`, C⁰ `wall_coefficient`, W(r, k) the weight of the
##### secant at face k in the derivative at level r (`pressure_weights`) over the dual volume of the
##### face, and G the ground constraint. W has rows r = k - 1 and r = k, and one more next to the
##### ground (r = 1 at k = 3) and to the lid (r = Nz at k = Nz - 1), where the stencil is one-sided.
#####

@inline function secant_weight(i, j, r, k, grid, form=PointwiseGeometry())
    f, lower, upper = pressure_weights(i, j, r, grid, form)
    return ifelse(k == f, lower, ifelse(k == f + 1, upper, zero(grid)))
end

@inline inverse_dual_volume(i, j, k, grid) =
    1 / (Azᶜᶜᶠ(i, j, k, grid) * secant_distance(i, j, k, grid, PointwiseGeometry()))

# A weight or coupling of `SeparableGeometry`: the factor of the level times that of the column or
# edge. The transport and the gradient read it as they read the array of `PointwiseGeometry`.
struct LevelProduct{L, P}
    levels :: L
    plane :: P
end

Adapt.adapt_structure(to, w::LevelProduct) = LevelProduct(adapt(to, w.levels), adapt(to, w.plane))
Base.@propagate_inbounds Base.getindex(w::LevelProduct, i, j, k) = w.levels[1, 1, k] * w.plane[i, j, 1]
@inline share_layout(layout::IndexLayout, w::LevelProduct) = w

@kernel function _compute_edge_coupling!(coupling, grid, axis)
    i, j, k = @index(Global, NTuple)
    form = PointwiseGeometry()
    @inbounds coupling[i, j, k] = skip_edge(i, j, grid, axis) ? zero(grid) : pressure_coupling(i, j, k, grid, axis, form)
end

@kernel function _compute_edge_factor!(factor, grid, axis)
    i, j = @index(Global, NTuple)
    @inbounds factor[i, j, 1] = skip_edge(i, j, grid, axis) ? zero(grid) : edge_coupling(i, j, grid, axis)
end

# The inverse dual volume of the face k is the factor of the column times 1 / Δr of the face.
@kernel function _compute_column_factor!(factor, grid)
    i, j = @index(Global, NTuple)
    @inbounds factor[i, j, 1] = 1 / (Azᶜᶜᶠ(i, j, 1, grid) * σⁿ(i, j, 1, grid, Center(), Center(), Face()))
end

@kernel function _compute_level_factors!(below, above, coupling, ground, lid, grid)
    _, _, k = @index(Global, NTuple)
    Nz = grid.Nz
    form = SeparableGeometry()
    @inbounds begin
        coupling[1, 1, k] = level_coupling(k, grid)
        if k == 1
            below[1, 1, k] = zero(grid)
            above[1, 1, k] = zero(grid)
            ground[1, 1, 1] = Nz < 3 ? zero(grid) : secant_weight(1, 1, 1, 3, grid, form) * Δr⁻¹ᵃᵃᶠ(1, 1, 3, grid)
            lid[1, 1, 1] = Nz < 3 ? zero(grid) : secant_weight(1, 1, Nz, Nz-1, grid, form) * Δr⁻¹ᵃᵃᶠ(1, 1, Nz-1, grid)
        else
            below[1, 1, k] = secant_weight(1, 1, k-1, k, grid, form) * Δr⁻¹ᵃᵃᶠ(1, 1, k, grid)
            above[1, 1, k] = secant_weight(1, 1, k, k, grid, form) * Δr⁻¹ᵃᵃᶠ(1, 1, k, grid)
        end
    end
end

@kernel function _compute_wall_coupling!(coupling, grid, axis)
    i, j = @index(Global, NTuple)
    @inbounds coupling[i, j, 1] = skip_edge(i, j, grid, axis) ? zero(grid) : wall_coefficient(i, j, grid, axis)
end

@kernel function _compute_secant_weights!(row_below, row_above, grid)
    i, j, k = @index(Global, NTuple)
    if k == 1
        @inbounds row_below[i, j, k] = zero(grid)
        @inbounds row_above[i, j, k] = zero(grid)
    else
        V⁻¹ = inverse_dual_volume(i, j, k, grid)
        @inbounds row_below[i, j, k] = secant_weight(i, j, k-1, k, grid) * V⁻¹
        @inbounds row_above[i, j, k] = secant_weight(i, j, k, k, grid) * V⁻¹
    end
end

# The pressure force under the ground constraint already includes the extrapolated vertical force at the wall. Its
# contribution is removed from the interior faces 2 and 3 with the same half volume and native
# vertical metric. The wall itself (k = 1) carries S₀ per unit area.
@inline function wall_weight(i, j, k, grid)
    k > grid.Nz && return zero(grid)
    k == 1 && return 1 / Azᶜᶜᶠ(i, j, 1, grid)
    weight = grid.Nz == 2 ? one(grid) : ground_extrapolation(i, j, grid, k == 2, k == 3)
    response = ∂zᶜᶜᶠ(i, j, k, grid, terrain_center)
    return - wall_depth(i, j, grid) * weight * response * inverse_dual_volume(i, j, k, grid)
end

@kernel function _compute_wall_weights!(wall, grid)
    i, j = @index(Global, NTuple)
    @inbounds begin
        wall[1][i, j, 1] = wall_weight(i, j, 1, grid)
        wall[2][i, j, 1] = wall_weight(i, j, 2, grid)
        wall[3][i, j, 1] = wall_weight(i, j, 3, grid)
    end
end

@kernel function _compute_boundary_rows!(ground_row, lid_row, grid)
    i, j = @index(Global, NTuple)
    Nz = grid.Nz
    @inbounds begin
        ground_row[i, j, 1] = Nz < 3 ? zero(grid) : secant_weight(i, j, 1, 3, grid) * inverse_dual_volume(i, j, 3, grid)
        lid_row[i, j, 1] = Nz < 3 ? zero(grid) : secant_weight(i, j, Nz, Nz-1, grid) * inverse_dual_volume(i, j, Nz-1, grid)
    end
end

edge_plane(grid, ::Val{:x}) = Field{Face, Center, Nothing}(grid)
edge_plane(grid, ::Val{:y}) = Field{Center, Face, Nothing}(grid)

function edge_wall_coupling(grid, axis)
    wall = edge_plane(grid, axis)
    launch!(architecture(grid), grid, :xy, _compute_wall_coupling!, wall, grid, axis)
    fill_halo_regions!(wall)
    return wall.data
end

function edge_couplings(grid, axis::Val{D}, ::PointwiseGeometry, level_coupling) where D
    topology(grid, D === :x ? 1 : 2) === Flat && return nothing
    levels = D === :x ? XFaceField(grid) : YFaceField(grid)
    launch!(architecture(grid), grid, :xyz, _compute_edge_coupling!, levels, grid, axis)
    fill_halo_regions!(levels)
    wall = edge_wall_coupling(grid, axis)
    return (; levels = levels.data, wall)
end

function edge_couplings(grid, axis::Val{D}, ::SeparableGeometry, level_coupling) where D
    topology(grid, D === :x ? 1 : 2) === Flat && return nothing
    factor = edge_plane(grid, axis)
    launch!(architecture(grid), grid, :xy, _compute_edge_factor!, factor, grid, axis)
    fill_halo_regions!(factor)
    levels = LevelProduct(level_coupling, factor.data)
    wall = edge_wall_coupling(grid, axis)
    return (; levels, wall)
end

# W of the interior faces and of the one-sided rows, one value per grid point
function secant_rows(grid, ::PointwiseGeometry)
    arch = architecture(grid)
    plane() = Field{Center, Center, Nothing}(grid)
    row_below, row_above = CenterField(grid), CenterField(grid)
    ground_row, lid_row = plane(), plane()
    launch!(arch, grid, :xyz, _compute_secant_weights!, row_below, row_above, grid)
    launch!(arch, grid, :xy, _compute_boundary_rows!, ground_row, lid_row, grid)
    fill_halo_regions!((row_below, row_above, ground_row, lid_row))
    return (; row_below = row_below.data, row_above = row_above.data,
              ground_row = ground_row.data, lid_row = lid_row.data, level_coupling = nothing)
end

# The same as products: the weights of the levels, with 1 / Δr of the face, and 1 / (Az σ) of the
# column. The one-sided rows keep their weight at the first index of an array of levels.
function secant_rows(grid, ::SeparableGeometry)
    arch = architecture(grid)
    levels() = Field{Nothing, Nothing, Center}(grid)
    below, above, coupling, ground, lid = levels(), levels(), levels(), levels(), levels()
    column = Field{Center, Center, Nothing}(grid)
    launch!(arch, grid, KernelParameters(1:1, 1:1, 1:grid.Nz), _compute_level_factors!, below, above, coupling, ground, lid, grid)
    launch!(arch, grid, :xy, _compute_column_factor!, column, grid)
    fill_halo_regions!(column)
    row_below = LevelProduct(below.data, column.data)
    row_above = LevelProduct(above.data, column.data)
    ground_row = LevelProduct(ground.data, column.data)
    lid_row = LevelProduct(lid.data, column.data)
    return (; row_below, row_above, ground_row, lid_row, level_coupling = coupling.data)
end

function adjoint_geometry(grid, form=geometry_form(grid))
    # The weights of the ground constraint keep the heights themselves in both forms.
    wall = ntuple(n -> Field{Center, Center, Nothing}(grid), 3)
    launch!(architecture(grid), grid, :xy, _compute_wall_weights!, wall, grid)
    fill_halo_regions!(wall)
    rows = secant_rows(grid, form)
    (; row_below, row_above, ground_row, lid_row, level_coupling) = rows
    x_coupling = edge_couplings(grid, Val(:x), form, level_coupling)
    y_coupling = edge_couplings(grid, Val(:y), form, level_coupling)
    # Kernels only need the storage, not the fields' grids and boundary conditions.
    wall = map(f -> f.data, wall)
    return (; x_coupling, y_coupling, row_below, row_above, wall, ground_row, lid_row)
end

@inline edge_pair_momentum(i, j, k, m, grid, u, axis, ::Nothing) = zero(grid)

@inline function edge_pair_momentum(i, j, k, m, grid, u, axis, coupling)
    ip, jp = terrain_right(i, j, grid, axis)
    return @inbounds coupling[i, j, m] * u[i, j, k] + coupling[ip, jp, m] * u[ip, jp, k]
end

@inline edge_levels(::Nothing) = nothing
@inline edge_levels(coupling) = coupling.levels
@inline edge_wall(::Nothing) = nothing
@inline edge_wall(coupling) = coupling.wall

# S(k) and S₀ above
@inline level_slope_momentum(i, j, k, grid, u, v, geometry) =
    edge_pair_momentum(i, j, k, k, grid, u, Val(:x), edge_levels(geometry.x_coupling)) +
    edge_pair_momentum(i, j, k, k, grid, v, Val(:y), edge_levels(geometry.y_coupling))

@inline wall_slope_momentum(i, j, grid, u, v, geometry) =
    edge_pair_momentum(i, j, 1, 1, grid, u, Val(:x), edge_wall(geometry.x_coupling)) +
    edge_pair_momentum(i, j, 1, 1, grid, v, Val(:y), edge_wall(geometry.y_coupling))

# B at the interior face k from S⁻ = S(k-1) and S⁺ = S(k)
@inline function interior_adjoint_mass_flux(i, j, k, grid, u, v, geometry, S⁻, S⁺)
    @inbounds begin
        flux = geometry.row_below[i, j, k] * S⁻ + geometry.row_above[i, j, k] * S⁺
        if k ≤ 3
            wall = ifelse(k == 2, geometry.wall[2][i, j, 1], geometry.wall[3][i, j, 1])
            flux += wall * wall_slope_momentum(i, j, grid, u, v, geometry)
        end
        if k == 3
            flux += geometry.ground_row[i, j, 1] * level_slope_momentum(i, j, 1, grid, u, v, geometry)
        end
        if k == grid.Nz - 1
            flux += geometry.lid_row[i, j, 1] * level_slope_momentum(i, j, k + 1, grid, u, v, geometry)
        end
    end
    return flux
end

@inline function adjoint_mass_flux(i, j, k, grid, u, v, geometry)
    (k < 1 || k > grid.Nz) && return zero(grid)
    k == 1 && return @inbounds geometry.wall[1][i, j, 1] * wall_slope_momentum(i, j, grid, u, v, geometry)
    S⁻ = level_slope_momentum(i, j, k-1, grid, u, v, geometry)
    S⁺ = level_slope_momentum(i, j, k, grid, u, v, geometry)
    return interior_adjoint_mass_flux(i, j, k, grid, u, v, geometry, S⁻, S⁺)
end

struct AdjointBottomFlux{G} <: Function
    geometry :: G
end
Adapt.adapt_structure(to, f::AdjointBottomFlux) = AdjointBottomFlux(adapt(to, f.geometry))
@inline (f::AdjointBottomFlux)(i, j, grid, clock, fields) =
    adjoint_mass_flux(i, j, 1, grid, fields.ρu, fields.ρv, f.geometry)

terrain_ρw_boundary_conditions(grid, bcs, d::AdjointPressureFluxDynamics) = terrain_bottom_condition(bcs, AdjointBottomFlux(terrain_workspace(d).geometry))
function compute_contravariant_velocity!(model::AtmosphereModel{<:AdjointPressureFluxDynamics})
    grid = model.grid
    dynamics = model.dynamics
    w̃, ρw̃ = dynamics.contravariant_vertical_velocity, dynamics.contravariant_vertical_momentum
    launch!(architecture(grid), grid, :xyz, _adjoint_transport!, w̃, ρw̃, grid,
            model.momentum, dynamics.dry_density, terrain_workspace(dynamics).geometry)
    fill_halo_regions!(w̃)
    fill_halo_regions!(ρw̃)
    return nothing
end

@kernel function _adjoint_transport!(w̃, ρw̃, grid, momentum, density, geometry)
    i, j, k = @index(Global, NTuple)
    @inbounds flux = momentum.ρw[i, j, k] - adjoint_mass_flux(i, j, k, grid, momentum.ρu, momentum.ρv, geometry)
    @inbounds ρw̃[i, j, k] = flux
    @inbounds w̃[i, j, k] = flux / ℑzᵃᵃᶠ(i, j, k, grid, density)
end

#####
##### Dual pressure gradient. The physical vertical secant uses actual heights.
##### The vertical momentum force retains the native dual-volume derivative.
#####

@inline terrain_pressure(i, j, k, grid, d, ::Nothing) = @inbounds d.pressure[i, j, k]
@inline terrain_pressure(i, j, k, grid, d, ref) = perturbation_pressure(i, j, k, grid, d.pressure, ref.pressure)
@inline terrain_weight(i, j, k, grid, ::Nothing) = zero(grid)
@inline terrain_weight(i, j, k, grid, weight) =
    perturbation_weight(i, j, k, grid, weight.g, weight.ρ, weight.ρᵣ)

@inline function pressure_secant(i, j, k, grid, form, weight, p, args...)
    Δp = p(i, j, k, grid, args...) - p(i, j, k-1, grid, args...)
    Δz = secant_distance(i, j, k, grid, form)
    return Δp / Δz + (terrain_weight(i, j, k, grid, weight) + terrain_weight(i, j, k-1, grid, weight)) / 2
end

@inline function ground_extrapolation(i, j, grid, a, b)
    z₁ = terrain_face(i, j, 1, grid)
    z₂ = terrain_face(i, j, 2, grid)
    z₃ = terrain_face(i, j, 3, grid)
    return a + (z₂ - z₁) / (z₃ - z₂) * (a - b)
end

@inline function reconstructed_derivative(i, j, k, grid, form, weight, p, args...)
    grid.Nz == 1 && return zero(grid)
    grid.Nz == 2 && return pressure_secant(i, j, 2, grid, form, weight, p, args...)
    r, lower, upper = pressure_weights(i, j, k, grid, form)
    return lower * pressure_secant(i, j, r, grid, form, weight, p, args...) +
           upper * pressure_secant(i, j, r+1, grid, form, weight, p, args...)
end

@inline adjoint_pressure_gradient(i, j, k, grid, axis, weight, p, args...) =
    formed_pressure_gradient(i, j, k, grid, geometry_form(grid), axis, weight, p, args...)

# The gradient with the height differences of the `form`, which are those of the transport
@inline function formed_pressure_gradient(i, j, k, grid, form, axis, weight, p, args...)
    skip_edge(i, j, grid, axis) && return zero(grid)
    l, m = terrain_left(i, j, grid, axis)
    Δp = p(i, j, k, grid, args...) - p(l, m, k, grid, args...)
    w = (terrain_weight(i, j, k, grid, weight) + terrain_weight(l, m, k, grid, weight)) / 2
    correction = pressure_coupling(i, j, k, grid, axis, form) *
                 (reconstructed_derivative(l, m, k, grid, form, weight, p, args...) +
                  reconstructed_derivative(i, j, k, grid, form, weight, p, args...))
    Δz = edge_height_difference(i, j, k, grid, axis, form)
    return (edge_area(i, j, k, grid, axis) * (Δp + Δz * w) - correction) / edge_volume(i, j, k, grid, axis)
end

@inline function adjoint_model_pressure_gradient(i, j, k, grid, d, axis)
    ref = d.reference_state
    weight = if isnothing(ref) || grid.Nz == 1
        nothing
    else
        g = reference_gravitational_acceleration(i, j, k, grid, ref.pressure, ref.density)
        (; g, ρ=d.total_density, ρᵣ=ref.density)
    end
    return adjoint_pressure_gradient(i, j, k, grid, axis, weight, terrain_pressure, d, ref)
end

@inline AtmosphereModels.x_pressure_gradient(i, j, k, grid, d::AdjointPressureFluxDynamics) =
    adjoint_model_pressure_gradient(i, j, k, grid, d, Val(:x))
@inline AtmosphereModels.y_pressure_gradient(i, j, k, grid, d::AdjointPressureFluxDynamics) =
    adjoint_model_pressure_gradient(i, j, k, grid, d, Val(:y))

#####
##### Ground constraint. R maps bottom horizontal momentum to wall momentum.
##### R† = M₀⁻¹ Rᵀ M_b uses the physical half-layer at the wall. Solve
##### (I + R R†) δ = R Gₕ - G_b and subtract R† δ from the horizontal RHS:
##### this projects the forces onto those that keep ρw = R(ρu, ρv) at the ground.
#####

@inline function wall_adjoint(i, j, grid, axis, δ)
    skip_edge(i, j, grid, axis) && return zero(grid)
    l, m = terrain_left(i, j, grid, axis)
    @inbounds pair = wall_depth(l, m, grid) * δ[l, m, 1] + wall_depth(i, j, grid) * δ[i, j, 1]
    return wall_coefficient(i, j, grid, axis) * pair / edge_volume(i, j, 1, grid, axis)
end

@inline function wall_product(i, j, grid, axis, δ)
    skip_edge(i, j, grid, axis) && return zero(grid)
    return wall_coefficient(i, j, grid, axis) * wall_adjoint(i, j, grid, axis, δ)
end

@inline function wall_pair(i, j, grid, axis, δ)
    ip, jp = terrain_right(i, j, grid, axis)
    return wall_product(i, j, grid, axis, δ) + wall_product(ip, jp, grid, axis, δ)
end

@inline wall_map(i, j, grid, δ) =
    (wall_pair(i, j, grid, Val(:x), δ) + wall_pair(i, j, grid, Val(:y), δ)) / Azᶜᶜᶠ(i, j, 1, grid)

@kernel function _wall_row_sums!(out, grid, ones_field)
    i, j = @index(Global, NTuple)
    @inbounds out[i, j, 1] = wall_map(i, j, grid, ones_field)
end

@inline wall_tendency(i, j, k, grid, Gw) = @inbounds Gw[i, j, k]

@kernel function _wall_rhs!(rhs, grid, Gu, Gv, f, args, geometry)
    i, j = @index(Global, NTuple)
    bottom = zero(grid)
    if grid.Nz > 1
        a = f(i, j, 2, grid, args...)
        bottom = grid.Nz == 2 ? a : ground_extrapolation(i, j, grid, a, f(i, j, 3, grid, args...))
    end
    @inbounds rhs[i, j, 1] = adjoint_mass_flux(i, j, 1, grid, Gu, Gv, geometry) - bottom
end

@kernel function _wall_iteration!(out, grid, rhs, δ, α)
    i, j = @index(Global, NTuple)
    @inbounds out[i, j, 1] = δ[i, j, 1] + α * (rhs[i, j, 1] - δ[i, j, 1] - wall_map(i, j, grid, δ))
end

@kernel function _apply_ground_constraint!(Gu, Gv, grid, δ)
    i, j = @index(Global, NTuple)
    @inbounds Gu[i, j, 1] -= wall_adjoint(i, j, grid, Val(:x), δ)
    @inbounds Gv[i, j, 1] -= wall_adjoint(i, j, grid, Val(:y), δ)
end

function impose_ground_constraint!(grid, d, u, v, f, args...)
    arch = architecture(grid)
    (; rhs, a, b, α, terms) = terrain_workspace(d).surface
    # Only distributed grids need exchanges. Serial periodic neighbors are
    # indexed directly, including within each surface iteration.
    fill_substep_halos!((u, v), grid)
    iszero(terms) && return nothing
    launch!(arch, grid, :xy, _wall_rhs!, rhs, grid, u, v, f, args, terrain_workspace(d).geometry)
    δ = rhs
    for n in 2:terms
        fill_substep_halos!(δ, grid)
        out = iseven(n) ? a : b
        launch!(arch, grid, :xy, _wall_iteration!, out, grid, rhs, δ, α)
        δ = out
    end
    fill_substep_halos!(δ, grid)
    launch!(arch, grid, :xy, _apply_ground_constraint!, u, v, grid, δ)
    fill_substep_halos!((u, v), grid)
    return nothing
end

impose_ground_constraint_on_slow_tendencies!(model, dynamics) = nothing

function impose_ground_constraint_on_slow_tendencies!(model, d::AdjointPressureFluxDynamics)
    # Impose the constraint on each physical slow tendency before MIS mixes it with
    # earlier stage increments. Those increments already satisfy it and must
    # not be constrained a second time using extrapolated interior tendencies.
    G = model.timestepper.Gⁿ
    return impose_ground_constraint!(model.grid, d, G.ρu, G.ρv, wall_tendency, G.ρw)
end

#####
##### Acoustic RK and MIS. Carry perturbations in relative momentum and
##### reconstruct Cartesian momentum only at recovery. Cache the projected
##### horizontal force of each pressure state for both momentum equations.
#####

@inline function transport_ρw(i, j, k, grid, d::AdjointPressureFluxDynamics, u, v, w)
    (k == 1 || k > grid.Nz) && return zero(grid)
    @inbounds return w[i, j, k] - adjoint_mass_flux(i, j, k, grid, u, v, terrain_workspace(d).geometry)
end

@inline function acoustic_recovered_vertical_momentum(i, j, k, grid, d::AdjointPressureFluxDynamics, base, u, v, w)
    @inbounds return base + w[i, j, k] + adjoint_mass_flux(i, j, k, grid, u, v, terrain_workspace(d).geometry)
end

# The interior faces' terrain flux for `CartesianVerticalMomentum`: the bottom face is the wall
@inline function terrain_momentum_flux(i, j, k, grid, d::AdjointPressureFluxDynamics, u, v)
    flux = adjoint_mass_flux(i, j, k, grid, u, v, terrain_workspace(d).geometry)
    return ifelse(k == 1, zero(grid), flux)
end

# Per level the slope sum S(k), shared by the faces below and above (`ThreeSweepColumn`)
@inline terrain_level_momentum(i, j, k, grid, d::AdjointPressureFluxDynamics, u, v) =
    level_slope_momentum(i, j, k, grid, u, v, terrain_workspace(d).geometry)
@inline terrain_face_flux(i, j, k, grid, d::AdjointPressureFluxDynamics, u, v, S⁻::Number, S⁺::Number) =
    interior_adjoint_mass_flux(i, j, k, grid, u, v, terrain_workspace(d).geometry, S⁻, S⁺)

# The geometry alone, its arrays read through the layouts of the column's fields
struct ColumnAdjointGeometry{G}
    geometry :: G
end

@inline share_edge_layout(layout, ::Nothing) = nothing

@inline function share_edge_layout(layout, coupling)
    levels = share_layout(layout, coupling.levels)
    return (; levels, wall = coupling.wall)
end

@inline function column_terrain(d::AdjointPressureFluxDynamics, center, xface, yface)
    geometry = terrain_workspace(d).geometry
    x_coupling = share_edge_layout(xface, geometry.x_coupling)
    y_coupling = share_edge_layout(yface, geometry.y_coupling)
    row_below = share_layout(center, geometry.row_below)
    row_above = share_layout(center, geometry.row_above)
    (; wall, ground_row, lid_row) = geometry
    shared = (; x_coupling, y_coupling, row_below, row_above, wall, ground_row, lid_row)
    return ColumnAdjointGeometry(shared)
end

function column_terrain_shares_layout(d::AdjointPressureFluxDynamics, center, xface, yface)
    geometry = terrain_workspace(d).geometry
    return shares_terrain_layout(center, geometry.row_below) && shares_terrain_layout(center, geometry.row_above) &&
           shares_terrain_layout(xface, edge_levels(geometry.x_coupling)) &&
           shares_terrain_layout(yface, edge_levels(geometry.y_coupling))
end

shares_terrain_layout(a, weights) = have_same_layout(a, weights)
shares_terrain_layout(a, ::LevelProduct) = true

@inline terrain_level_momentum(i, j, k, grid, t::ColumnAdjointGeometry, u, v) =
    level_slope_momentum(i, j, k, grid, u, v, t.geometry)
@inline terrain_face_flux(i, j, k, grid, t::ColumnAdjointGeometry, u, v, S⁻::Number, S⁺::Number) =
    interior_adjoint_mass_flux(i, j, k, grid, u, v, t.geometry, S⁻, S⁺)

#####
##### The terrain flux of a column thread under `SeparableGeometry`. The factors of the column and
##### of its four edges are read once, with the wall term, which takes the bottom level alone. Each
##### level then reads its own factors, three numbers that all columns share, in place of the six
##### weights and couplings per level of `PointwiseGeometry`.
#####

struct SeparableColumn{FT, L, C, X, Y}
    below :: L
    above :: L
    coupling :: C
    column :: FT
    x_edges :: X
    y_edges :: Y
    wall₂ :: FT
    wall₃ :: FT
    ground :: FT
    lid :: FT
end

@inline edge_factors(i, j, grid, axis, ::Nothing) = nothing

@inline function edge_factors(i, j, grid, axis, coupling)
    ip, jp = terrain_right(i, j, grid, axis)
    factor = coupling.levels.plane
    return @inbounds (factor[i, j, 1], factor[ip, jp, 1])
end

@inline edge_factor_momentum(i, j, k, grid, u, axis, ::Nothing) = zero(grid)

@inline function edge_factor_momentum(i, j, k, grid, u, axis, (here, right))
    ip, jp = terrain_right(i, j, grid, axis)
    return @inbounds here * u[i, j, k] + right * u[ip, jp, k]
end

@inline column_terrain_factors(i, j, grid, d::AdjointPressureFluxDynamics, u, v) =
    column_terrain_factors(i, j, grid, d, terrain_workspace(d).geometry, u, v)
@inline column_terrain_factors(i, j, grid, t::ColumnAdjointGeometry, u, v) =
    column_terrain_factors(i, j, grid, t, t.geometry, u, v)
@inline column_terrain_factors(i, j, grid, terrain, geometry, u, v) =
    separable_column(i, j, grid, terrain, geometry, geometry.row_below, u, v)

@inline separable_column(i, j, grid, terrain, geometry, row_below, u, v) = terrain

@inline function separable_column(i, j, grid, terrain, geometry, row_below::LevelProduct, u, v)
    S₀ = wall_slope_momentum(i, j, grid, u, v, geometry)
    x_edges = edge_factors(i, j, grid, Val(:x), geometry.x_coupling)
    y_edges = edge_factors(i, j, grid, Val(:y), geometry.y_coupling)
    coupling = level_factors(geometry.x_coupling, geometry.y_coupling)
    @inbounds begin
        column = row_below.plane[i, j, 1]
        wall₂ = geometry.wall[2][i, j, 1] * S₀
        wall₃ = geometry.wall[3][i, j, 1] * S₀
        ground = geometry.ground_row.levels[1, 1, 1] * column
        lid = geometry.lid_row.levels[1, 1, 1] * column
    end
    return SeparableColumn(row_below.levels, geometry.row_above.levels, coupling, column,
                           x_edges, y_edges, wall₂, wall₃, ground, lid)
end

# The couplings of the levels, which the two directions share
@inline level_factors(x_coupling, y_coupling) = x_coupling.levels.levels
@inline level_factors(::Nothing, y_coupling) = y_coupling.levels.levels
@inline level_factors(::Nothing, ::Nothing) = nothing

@inline terrain_level_momentum(i, j, k, grid, t::SeparableColumn, u, v) =
    @inbounds t.coupling[1, 1, k] * (edge_factor_momentum(i, j, k, grid, u, Val(:x), t.x_edges) +
                                     edge_factor_momentum(i, j, k, grid, v, Val(:y), t.y_edges))

@inline function terrain_face_flux(i, j, k, grid, t::SeparableColumn, u, v, S⁻::Number, S⁺::Number)
    @inbounds begin
        flux = t.column * (t.below[1, 1, k] * S⁻ + t.above[1, 1, k] * S⁺)
        if k ≤ 3
            flux += ifelse(k == 2, t.wall₂, t.wall₃)
        end
        if k == 3
            flux += t.ground * terrain_level_momentum(i, j, 1, grid, t, u, v)
        end
        if k == grid.Nz - 1
            flux += t.lid * terrain_level_momentum(i, j, k + 1, grid, t, u, v)
        end
    end
    return flux
end

@inline terrain_slow_flux(i, j, k, grid, d::AdjointPressureFluxDynamics, u, v) = adjoint_mass_flux(i, j, k, grid, u, v, terrain_workspace(d).geometry)
@inline terrain_horizontal_pressure_gradient_correction(i, j, k, grid, d::AdjointPressureFluxDynamics, F) =
    adjoint_mass_flux(i, j, k, grid, F.x, F.y, terrain_workspace(d).geometry)

# MIS combines the stage-entry force remainder separately from the physical
# slow tendency. The force storage of the predictor is free until the first substep.
# That of the old pressure state is too, except with `FusedHorizontalMomentumUpdate`, whose
# damping coefficient stays there for as long as the linearization does.
function pressure_gradient_stencil(d::AdjointPressureFluxDynamics)
    cache = terrain_workspace(d).cache
    return isnothing(cache) ? AdjointPressureFlux() : AdjointPressureFlux(cache.predictor)
end

@kernel function _horizontal_force_remainder!(Fx, Fy, grid, Rx, Ry)
    i, j, k = @index(Global, NTuple)
    @inbounds Fx[i, j, k] = force_remainder(i, j, k, grid, Rx)
    @inbounds Fy[i, j, k] = force_remainder(i, j, k, grid, Ry)
end

function impose_ground_constraint_on_force_remainder!(d::AdjointPressureFluxDynamics, step_start, substepper, model)
    grid = model.grid
    F = pressure_gradient_stencil(d).workspace
    Rx = StageEntryForceRemainder(Val(:x), substepper, model, step_start)
    Ry = StageEntryForceRemainder(Val(:y), substepper, model, step_start)
    Rz = StageEntryForceRemainder(Val(:z), substepper, model, step_start)
    launch!(architecture(grid), grid, :xyz, _horizontal_force_remainder!, F.x, F.y, grid, Rx, Ry)
    return impose_ground_constraint!(grid, d, F.x, F.y, force_remainder, Rz)
end

# Stage assembly extends into halos, where the remainder is discarded.
@inline function stage_entry_force_remainder(i, j, k, grid, s::AdjointPressureFlux, r::SEFR{Val{:x}})
    (1 ≤ i ≤ grid.Nx && 1 ≤ j ≤ grid.Ny && 1 ≤ k ≤ grid.Nz) || return zero(grid)
    @inbounds return s.workspace.x[i, j, k]
end

@inline function stage_entry_force_remainder(i, j, k, grid, s::AdjointPressureFlux, r::SEFR{Val{:y}})
    (1 ≤ i ≤ grid.Nx && 1 ≤ j ≤ grid.Ny && 1 ≤ k ≤ grid.Nz) || return zero(grid)
    @inbounds return s.workspace.y[i, j, k]
end

@inline terrain_x_gradient(i, j, k, grid, ::AdjointPressureFlux, f, args...) =
    adjoint_pressure_gradient(i, j, k, grid, Val(:x), nothing, f, args...)
@inline terrain_y_gradient(i, j, k, grid, ::AdjointPressureFlux, f, args...) =
    adjoint_pressure_gradient(i, j, k, grid, Val(:y), nothing, f, args...)
@inline terrain_x_linearized_pressure_gradient(i, j, k, grid, d, ::AdjointPressureFlux, ρθ′, Cᴸ) =
    adjoint_pressure_gradient(i, j, k, grid, Val(:x), nothing, δpᴸ, ρθ′, Cᴸ)
@inline terrain_y_linearized_pressure_gradient(i, j, k, grid, d, ::AdjointPressureFlux, ρθ′, Cᴸ) =
    adjoint_pressure_gradient(i, j, k, grid, Val(:y), nothing, δpᴸ, ρθ′, Cᴸ)

@inline function stage_wall_force(i, j, k, grid, d, g, factor)
    pg = terrain_vertical_pressure_gradient(i, j, k, grid, d.pressure, reference_pressure_field(d.reference_state))
    ρ = terrain_vertical_buoyancy_density(i, j, k, grid, d.total_density, reference_density_field(d.reference_state))
    return AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, d) * (factor * pg + g * ρ)
end

@kernel function _weight_stage_pressure!(Fx, Fy, grid, d)
    i, j, k = @index(Global, NTuple)
    @inbounds Fx[i, j, k] *= AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, d)
    @inbounds Fy[i, j, k] *= AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, d)
end

function impose_ground_constraint_on_stage_forces!(grid, d::AdjointPressureFluxDynamics, F, g, factor)
    launch!(architecture(grid), grid, :xyz, _weight_stage_pressure!, F.x, F.y, grid, d)
    impose_ground_constraint!(grid, d, F.x, F.y, stage_wall_force, d, g, factor)
    return nothing
end

@inline function perturbation_wall_force(i, j, k, grid, d, ρθ′, Cᴸ, ρ′, g)
    q = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, d)
    return q * (∇ᶻp′(i, j, k, grid, d, ρθ′, Cᴸ) + g * ℑzᵃᵃᶠ(i, j, k, grid, ρ′))
end

@kernel function _cache_perturbation_forces!(Fx, Fy, grid, d, ρθ′, Cᴸ)
    i, j, k = @index(Global, NTuple)
    qx = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, d)
    qy = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, d)
    @inbounds Fx[i, j, k] = qx * ∇ˣp′(i, j, k, grid, d, ρθ′, Cᴸ)
    @inbounds Fy[i, j, k] = qy * ∇ʸp′(i, j, k, grid, d, ρθ′, Cᴸ)
end

@inline substep_cache(d, ::Val{:old}) = terrain_workspace(d).cache.old
@inline substep_cache(d, ::Val{:predictor}) = terrain_workspace(d).cache.predictor

function cache_substep_forces!(grid, d::AdjointPressureFluxDynamics, s, stage)
    F = substep_cache(d, stage)
    old = stage isa Val{:old}
    ρθ′ = old ? s.density_potential_temperature_perturbation : s.density_potential_temperature_predictor
    ρ′ = old ? s.density_perturbation : s.density_predictor
    Cᴸ = s.linearization_pressure_coefficient
    launch!(architecture(grid), grid, :xyz, _cache_perturbation_forces!, F.x, F.y, grid, d, ρθ′, Cᴸ)
    impose_ground_constraint!(grid, d, F.x, F.y, perturbation_wall_force, d, ρθ′, Cᴸ, ρ′, terrain_workspace(d).gravity)
    return nothing
end

@inline function substep_pressure_forces(i, j, k, grid, d::AdjointPressureFluxDynamics, F, ρθ′, Cᴸ)
    P = substep_cache(d, Val(:old))
    @inbounds return F.x[i, j, k] + P.x[i, j, k], F.y[i, j, k] + P.y[i, j, k]
end

# The force on the relative momentum from the force cache `P`, under the ground constraint, of the pressure state.
@inline function vertical_pressure_force′(i, j, k, grid, d::AdjointPressureFluxDynamics, ρθ′, Cᴸ, P::NamedTuple)
    (k == 1 || k > grid.Nz) && return zero(grid)
    q = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, d)
    return q * ∇ᶻp′(i, j, k, grid, d, ρθ′, Cᴸ) - adjoint_mass_flux(i, j, k, grid, P.x, P.y, terrain_workspace(d).geometry)
end

function prepare_terrain_force_projection!(::TerrainRelativeFlux, d::AdjointPressureFluxDynamics, substepper, model)
    cache_substep_forces!(model.grid, d, substepper, Val(:predictor))
    return terrain_workspace(d).cache
end

# `TwoSweepColumn`: the adjoint flux of the cached forces is taken at the face.
@inline centered_horizontal_gradients(i, j, k, grid, ::AdjointPressureFluxDynamics, P::NamedTuple) = nothing
@inline slope_projection(i, j, k, grid, d::AdjointPressureFluxDynamics, P::NamedTuple, ::Nothing, ::Nothing) =
    adjoint_mass_flux(i, j, k, grid, P.x, P.y, terrain_workspace(d).geometry)
