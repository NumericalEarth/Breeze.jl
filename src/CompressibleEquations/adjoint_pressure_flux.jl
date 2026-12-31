using Oceananigans.DistributedComputations: all_reduce
using Oceananigans.Operators: Vᶠᶜᶜ, Vᶜᶠᶜ, Azᶜᶜᶠ, Δyᶠᶜᶜ, Δxᶜᶠᶜ

"""
$(TYPEDEF)

Experimental terrain discretization for [`CompressibleDynamics`](@ref) on stationary
terrain. Use `terrain_discretization=AdjointPressureFlux()` after materializing the terrain.

The terrain correction to the relative vertical mass flux uses the volume-weighted
adjoint of the correction to the horizontal pressure gradient. The ground condition
includes the work of the diagnostic vertical momentum in the bottom half-cell.
Together these operators conserve semidiscrete acoustic energy for small dry
perturbations about uniform rest.

The stationary terrain transpose is cached at model construction. The cache
stores ten scalar values per horizontal face and vertical level for each
non-flat horizontal direction, including halo storage. Rebuild the model
after changing the terrain geometry.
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
    cache = split ? (; old=stage_pressure_gradient_storage(grid), predictor=stage_pressure_gradient_storage(grid)) : nothing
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

# At a horizontal edge, differentiate the quadratic interpolant through
# three physical heights in each column. Its two secant weights sum to one.
# Shift the stencil inwards at the walls. A two-level column has one secant.
@inline function pressure_weights(i, j, k, grid)
    grid.Nz == 2 && return 2, one(grid), zero(grid)
    r = clamp(k, 2, grid.Nz-1)
    a = terrain_center(i, j, r-1, grid)
    b = terrain_center(i, j, r, grid)
    c = terrain_center(i, j, r+1, grid)
    z = terrain_center(i, j, k, grid)
    # The two secants sample the derivative at (a+b)/2 and (b+c)/2.
    lower = ((c - z) + (b - z)) / (c - a)
    return r, lower, 1 - lower
end

@inline function pressure_coupling(i, j, k, grid, axis)
    l, m = terrain_left(i, j, grid, axis)
    Δh = terrain_center(i, j, k, grid) - terrain_center(l, m, k, grid)
    return edge_area(i, j, k, grid, axis) * Δh / 2
end

@inline function wall_coefficient(i, j, grid, axis)
    l, m = terrain_left(i, j, grid, axis)
    return edge_span(i, j, 1, grid, axis) * (terrain_face(i, j, 1, grid) - terrain_face(l, m, 1, grid)) / 2
end

@inline function geometric_edge_flux(i, j, k, grid, u, axis, right)
    skip_edge(i, j, grid, axis) && return zero(grid)
    k == 1 && return wall_coefficient(i, j, grid, axis) * @inbounds(u[i, j, 1])
    l, m = terrain_left(i, j, grid, axis)
    ci, cj = right ? (l, m) : (i, j)
    # Gather the transpose of the pressure reconstruction. Only the first
    # and last rows can use a secant outside their two adjacent interfaces.
    flux = zero(grid)
    first_row = ifelse(k == 3, 1, k-1)
    last_row = ifelse(k == grid.Nz-1, grid.Nz, k)
    for r in first_row:last_row
        f, lower, upper = pressure_weights(ci, cj, r, grid)
        weight = ifelse(k == f, lower, upper)
        @inbounds flux += pressure_coupling(i, j, r, grid, axis) * weight * u[i, j, r]
    end
    # The projected pressure force already includes the extrapolated
    # vertical force at the wall. Remove that contribution from the dual
    # interior flux using the same half volume and native vertical metric.
    if k <= 3
        weight = grid.Nz == 2 ? one(grid) : ground_extrapolation(ci, cj, grid, k == 2, k == 3)
        response = ∂zᶜᶜᶠ(ci, cj, k, grid, terrain_center)
        wall = wall_coefficient(i, j, grid, axis) * wall_depth(ci, cj, grid)
        @inbounds flux -= wall * weight * response * u[i, j, 1]
    end
    return flux
end

# Probe the linear transpose once on the stationary grid. Each edge
# contributes to two columns and at most five neighboring vertical rows.
struct UnitPressureRow
    k :: Int
end
@inline Base.getindex(row::UnitPressureRow, i, j, k) = k == row.k ? 1 : 0

@kernel function _cache_adjoint_geometry!(fields, grid, axis)
    i, j, k = @index(Global, NTuple)
    for side in 1:2, offset in -2:2
        row = UnitPressureRow(k + offset)
        value = if 1 <= k + offset <= grid.Nz
            geometric_edge_flux(i, j, k, grid, row, axis, side == 2)
        else
            zero(grid)
        end
        @inbounds fields[5 * (side - 1) + offset + 3][i, j, k] = value
    end
end

function adjoint_geometry(grid)
    arch = architecture(grid)
    x = topology(grid, 1) === Flat ? nothing : ntuple(_ -> XFaceField(grid), 10)
    y = topology(grid, 2) === Flat ? nothing : ntuple(_ -> YFaceField(grid), 10)
    if !isnothing(x)
        launch!(arch, grid, :xyz, _cache_adjoint_geometry!, x, grid, Val(:x))
        fill_halo_regions!(x)
    end
    if !isnothing(y)
        launch!(arch, grid, :xyz, _cache_adjoint_geometry!, y, grid, Val(:y))
        fill_halo_regions!(y)
    end
    # Kernels only need the storage, not the fields' grids and boundary conditions.
    storage(fields) = isnothing(fields) ? nothing : map(f -> f.data, fields)
    return (; x=storage(x), y=storage(y))
end

# The rows `geometric_edge_flux` gathers at face k are k - 1 and k, with the bottom row besides at
# k = 3 and the top row at k = Nz - 1. The other cached weights are zero and are not loaded.
# Unrolled so that every tuple index is a constant: the rows are summed in the same order, and an
# absent row adds an exact zero.
@inline function cached_edge_term(i, j, k, grid, u, fields, side, ::Val{offset}) where offset
    r = k + offset
    @inbounds term = fields[5 * (side - 1) + offset + 3][i, j, k] * u[i, j, r]
    return ifelse((1 <= r) & (r <= grid.Nz), term, zero(term))
end

@inline function cached_edge_flux(i, j, k, grid, u, fields, side)
    value = zero(grid)
    if k == 3
        value += cached_edge_term(i, j, k, grid, u, fields, side, Val(-2))
    end
    value += cached_edge_term(i, j, k, grid, u, fields, side, Val(-1))
    value += cached_edge_term(i, j, k, grid, u, fields, side, Val(0))
    if k == grid.Nz - 1
        value += cached_edge_term(i, j, k, grid, u, fields, side, Val(1))
    end
    return value
end

@inline function edge_flux_pair(i, j, k, grid, u, axis, fields)
    topology(grid, axis isa Val{:x} ? 1 : 2) === Flat && return zero(grid)
    ip, jp = terrain_right(i, j, grid, axis)
    left = skip_edge(i, j, grid, axis) ? zero(grid) : cached_edge_flux(i, j, k, grid, u, fields, 1)
    right = skip_edge(ip, jp, grid, axis) ? zero(grid) : cached_edge_flux(ip, jp, k, grid, u, fields, 2)
    return left + right
end

@inline function adjoint_mass_flux(i, j, k, grid, u, v, geometry)
    (k < 1 || k > grid.Nz) && return zero(grid)
    flux = edge_flux_pair(i, j, k, grid, u, Val(:x), geometry.x) +
           edge_flux_pair(i, j, k, grid, v, Val(:y), geometry.y)
    distance = k == 1 ? one(grid) : terrain_center(i, j, k, grid) - terrain_center(i, j, k-1, grid)
    return flux / (Azᶜᶜᶠ(i, j, k, grid) * distance)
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

@inline function pressure_secant(i, j, k, grid, weight, p, args...)
    Δp = p(i, j, k, grid, args...) - p(i, j, k-1, grid, args...)
    Δz = terrain_center(i, j, k, grid) - terrain_center(i, j, k-1, grid)
    return Δp / Δz + (terrain_weight(i, j, k, grid, weight) + terrain_weight(i, j, k-1, grid, weight)) / 2
end

@inline function ground_extrapolation(i, j, grid, a, b)
    z₁ = terrain_face(i, j, 1, grid)
    z₂ = terrain_face(i, j, 2, grid)
    z₃ = terrain_face(i, j, 3, grid)
    return a + (z₂ - z₁) / (z₃ - z₂) * (a - b)
end

@inline function reconstructed_derivative(i, j, k, grid, weight, p, args...)
    grid.Nz == 1 && return zero(grid)
    grid.Nz == 2 && return pressure_secant(i, j, 2, grid, weight, p, args...)
    r, lower, upper = pressure_weights(i, j, k, grid)
    return lower * pressure_secant(i, j, r, grid, weight, p, args...) +
           upper * pressure_secant(i, j, r+1, grid, weight, p, args...)
end

@inline function adjoint_pressure_gradient(i, j, k, grid, axis, weight, p, args...)
    skip_edge(i, j, grid, axis) && return zero(grid)
    l, m = terrain_left(i, j, grid, axis)
    Δp = p(i, j, k, grid, args...) - p(l, m, k, grid, args...)
    w = (terrain_weight(i, j, k, grid, weight) + terrain_weight(l, m, k, grid, weight)) / 2
    correction = pressure_coupling(i, j, k, grid, axis) *
                 (reconstructed_derivative(l, m, k, grid, weight, p, args...) +
                  reconstructed_derivative(i, j, k, grid, weight, p, args...))
    Δz = terrain_center(i, j, k, grid) - terrain_center(l, m, k, grid)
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
##### (I + R R†) δ = R Gₕ - G_b and subtract R† δ from the horizontal RHS.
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

@kernel function _apply_wall_projection!(Gu, Gv, grid, δ)
    i, j = @index(Global, NTuple)
    @inbounds Gu[i, j, 1] -= wall_adjoint(i, j, grid, Val(:x), δ)
    @inbounds Gv[i, j, 1] -= wall_adjoint(i, j, grid, Val(:y), δ)
end

function project_ground!(grid, d, u, v, f, args...)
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
    launch!(arch, grid, :xy, _apply_wall_projection!, u, v, grid, δ)
    fill_substep_halos!((u, v), grid)
    return nothing
end

project_terrain_surface!(model, dynamics) = nothing

function project_terrain_surface!(model, d::AdjointPressureFluxDynamics)
    # Project each physical slow tendency before MIS mixes it with earlier
    # stage increments. Those increments are already admissible and must
    # not be projected a second time using extrapolated interior tendencies.
    G = model.timestepper.Gⁿ
    return project_ground!(model.grid, d, G.ρu, G.ρv, wall_tendency, G.ρw)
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
    k == 1 && return zero(grid)
    return adjoint_mass_flux(i, j, k, grid, u, v, terrain_workspace(d).geometry)
end

@inline terrain_slow_flux(i, j, k, grid, d::AdjointPressureFluxDynamics, u, v) = adjoint_mass_flux(i, j, k, grid, u, v, terrain_workspace(d).geometry)
@inline terrain_horizontal_pressure_gradient_correction(i, j, k, grid, d::AdjointPressureFluxDynamics, F) =
    adjoint_mass_flux(i, j, k, grid, F.x, F.y, terrain_workspace(d).geometry)

# MIS combines the stage-entry force remainder separately from the physical
# slow tendency. The old acoustic force storage is free until the first substep.
function pressure_gradient_stencil(d::AdjointPressureFluxDynamics)
    cache = terrain_workspace(d).cache
    return isnothing(cache) ? AdjointPressureFlux() : AdjointPressureFlux(cache.old)
end

@kernel function _horizontal_force_remainder!(x, y, grid, rx, ry)
    i, j, k = @index(Global, NTuple)
    @inbounds x[i, j, k] = force_remainder(i, j, k, grid, rx)
    @inbounds y[i, j, k] = force_remainder(i, j, k, grid, ry)
end

function project_force_remainder!(d::AdjointPressureFluxDynamics, step_start, substepper, model)
    grid = model.grid
    F = substep_cache(d, Val(:old))
    rx = StageEntryForceRemainder(Val(:x), substepper, model, step_start)
    ry = StageEntryForceRemainder(Val(:y), substepper, model, step_start)
    rz = StageEntryForceRemainder(Val(:z), substepper, model, step_start)
    launch!(architecture(grid), grid, :xyz, _horizontal_force_remainder!, F.x, F.y, grid, rx, ry)
    return project_ground!(grid, d, F.x, F.y, force_remainder, rz)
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

@kernel function _weight_stage_pressure!(x, y, grid, d)
    i, j, k = @index(Global, NTuple)
    @inbounds x[i, j, k] *= AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, d)
    @inbounds y[i, j, k] *= AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, d)
end

function project_stage_forces!(grid, d::AdjointPressureFluxDynamics, F, g, factor)
    launch!(architecture(grid), grid, :xyz, _weight_stage_pressure!, F.x, F.y, grid, d)
    project_ground!(grid, d, F.x, F.y, stage_wall_force, d, g, factor)
    return nothing
end

@inline function perturbation_wall_force(i, j, k, grid, d, ρθ′, Cᴸ, ρ′, g)
    q = AtmosphereModels.dynamics_mass_fractionᶜᶜᶠ(i, j, k, grid, d)
    return q * (∇ᶻp′(i, j, k, grid, d, ρθ′, Cᴸ) + g * ℑzᵃᵃᶠ(i, j, k, grid, ρ′))
end

@kernel function _cache_perturbation_forces!(x, y, grid, d, ρθ′, Cᴸ)
    i, j, k = @index(Global, NTuple)
    qx = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, d)
    qy = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, d)
    @inbounds x[i, j, k] = qx * ∇ˣp′(i, j, k, grid, d, ρθ′, Cᴸ)
    @inbounds y[i, j, k] = qy * ∇ʸp′(i, j, k, grid, d, ρθ′, Cᴸ)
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
    project_ground!(grid, d, F.x, F.y, perturbation_wall_force, d, ρθ′, Cᴸ, ρ′, terrain_workspace(d).gravity)
    return nothing
end

@inline function substep_pressure_forces(i, j, k, grid, d::AdjointPressureFluxDynamics, F, ρθ′, Cᴸ)
    P = substep_cache(d, Val(:old))
    @inbounds return F.x[i, j, k] + P.x[i, j, k], F.y[i, j, k] + P.y[i, j, k]
end

# The force on the relative momentum from the projected force cache `P` of the pressure state.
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
