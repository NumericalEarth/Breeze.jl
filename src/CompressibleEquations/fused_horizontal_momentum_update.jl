#####
##### Fused explicit update of the horizontal momentum (`FusedHorizontalMomentumUpdate`)
##### for `AdjointPressureFlux`
#####
##### The update of the default launch caches the perturbation pressure force of the substep in three
##### dimensions (`cache_substep_forces!`), imposes the ground constraint, which changes the bottom
##### level of the cache only (`impose_ground_constraint!`), and reloads the cache. Nothing
##### else reads that cache inside the substep loop: the vertical momentum takes no part of the
##### horizontal force. So here
#####
#####   1. the force of the bottom level alone is cached and constrained, in two-dimensional launches
#####      (`cache_ground_forces!`): the same kernels of the ground solve on the same operands;
#####   2. the update forms the force of the levels above in place, with the same expression
#####      (`adjoint_pressure_gradient`), and reads the constrained force at the bottom level.
#####
##### The horizontal pressure gradient G_h stays the transpose of the terrain flux of
##### `adjoint_mass_flux`, ground constraint included: neither operator changes, only where the
##### gradient is evaluated. With one thread per grid point the results are those of the default
##### launch bit for bit on a CPU. With one thread per column the same gradient is written as the
##### transpose of the factored flux, with the weights and couplings that the flux reads, and the
##### results agree to rounding.
#####

using Oceananigans.Grids: XFlatGrid, YFlatGrid, RectilinearGrid, LatitudeLongitudeGrid
using Oceananigans.Operators: Δr⁻¹ᵃᵃᶜ, Azᶠᶜᶜ, Azᶜᶠᶜ

# Every other dynamics takes the momentum update with the launch of the point kernels.
launch_horizontal_momentum_update!(config::FusedHorizontalMomentumUpdate, grid, kernel!, args...) =
    launch_horizontal_momentum_update!(config.launch_configuration, grid, kernel!, args...)

# The column kernel carries a window of three levels and reads its horizontal neighbours as the
# topology-aware operators index them on periodic, bounded and flat directions. It takes two
# planes of storage from the substepper (`materialize_horizontal_momentum_update`).
const ColumnTopology = Union{Periodic, Flat, TwoSided} # `Bounded` is a `TwoSided`

const ColumnKernelGrid = Union{RectilinearGrid{<:Any, <:ColumnTopology, <:ColumnTopology},
                               LatitudeLongitudeGrid{<:Any, <:ColumnTopology, <:ColumnTopology}}

supports_column_kernel(grid) = false
supports_column_kernel(grid::ColumnKernelGrid) = size(grid, 3) ≥ 3

# The update asks for one thread per column where it has a column workgroup, and can take it once its
# storage is allocated.
const ColumnMomentumUpdate = FusedHorizontalMomentumUpdate{<:Any, <:Tuple}
const MaterializedColumnMomentumUpdate = FusedHorizontalMomentumUpdate{<:Any, <:Tuple, <:Any, <:Any, <:NamedTuple}

fused_update_columns(::FusedHorizontalMomentumUpdate, grid) = false
fused_update_columns(::MaterializedColumnMomentumUpdate, grid) = supports_column_kernel(grid)

#####
##### The pressure force of the bottom level, under the ground constraint
#####

@kernel function _cache_ground_forces!(Fx, Fy, grid, d, ρθ′, Cᴸ)
    i, j = @index(Global, NTuple)
    qx = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, 1, grid, d)
    qy = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, 1, grid, d)
    @inbounds Fx[i, j, 1] = qx * ∇ˣp′(i, j, 1, grid, d, ρθ′, Cᴸ)
    @inbounds Fy[i, j, 1] = qy * ∇ʸp′(i, j, 1, grid, d, ρθ′, Cᴸ)
end

# The bottom level of the force of the substep's pressure state, as `cache_substep_forces!` leaves it, in
# the bottom level of `F`: the force cache itself, whose levels above keep whatever they held, or
# a pair of planes.
function cache_ground_forces!(grid, d, s, F)
    ρθ′ = s.density_potential_temperature_perturbation
    ρ′ = s.density_perturbation
    Cᴸ = s.linearization_pressure_coefficient
    launch!(architecture(grid), grid, :xy, _cache_ground_forces!, F.x, F.y, grid, d, ρθ′, Cᴸ)
    impose_ground_constraint!(grid, d, F.x, F.y, perturbation_wall_force, d, ρθ′, Cᴸ, ρ′, terrain_workspace(d).gravity)
    return F
end

#####
##### One thread per grid point: the kernels of the default launch, with the force formed in place
#####

# `F.stage` is the stage pressure gradient, `F.ground` the force cache whose bottom level is current.
const InPlaceForces = NamedTuple{(:stage, :ground)}

@inline function substep_pressure_forces(i, j, k, grid, d::AdjointPressureFluxDynamics, F::InPlaceForces, ρθ′, Cᴸ)
    @inbounds begin
        if k == 1
            Px = F.ground.x[i, j, 1]
            Py = F.ground.y[i, j, 1]
        else
            Px = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, d) * ∇ˣp′(i, j, k, grid, d, ρθ′, Cᴸ)
            Py = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, d) * ∇ʸp′(i, j, k, grid, d, ρθ′, Cᴸ)
        end
        return F.stage.x[i, j, k] + Px, F.stage.y[i, j, k] + Py
    end
end

#####
##### One thread per column
#####
##### The force at an edge of level k differentiates the pressure p′ = Cᴸ (ρθ)′ of its two columns
##### vertically across the faces m and m + 1, m = clamp(k, 2, Nz - 1) (`reconstructed_derivative`),
##### and the divergence damping differentiates D = (ρθ)′ − (ρθ)′ˢ⁻ across the same two faces
##### (`ℑzEᵃᵃᶜ`). A thread per grid point loads the three levels of the centre, west and south
##### columns at every level. A thread that marches up the column carries them: the window of levels
##### m − 1, m, m + 1 of each of the three columns and their differences across the two faces, so
##### every level is loaded once and every difference is taken once.
#####

@inline damping_difference(i, j, k, grid, ρθ′, ::Nothing) = nothing
@inline damping_difference(i, j, k, grid, ρθ′, ρθ′ˢ⁻) = dρθ′(i, j, k, grid, ρθ′, ρθ′ˢ⁻)

# Under `LinearDecay` the vertical spacing is the reference spacing of the level times a stretching
# that the column keeps at all levels, Δz = Δr (1 − h / H). The thread then inverts the stretching
# once per column and edge and takes the inverse reference spacing of each level from the grid,
# in place of one division per column, edge and level. Other formulations return `nothing` and
# divide at every level.
@inline inverse_stretching(i, j, grid, ℓx, ℓy) = inverse_stretching(i, j, grid, grid.z.formulation, ℓx, ℓy)
@inline inverse_stretching(i, j, grid, formulation, ℓx, ℓy) = nothing
@inline inverse_stretching(i, j, grid, ::LinearDecay, ℓx, ℓy) = 1 / σⁿ(i, j, 1, grid, ℓx, ℓy, Center())

# The inverse stretching of an edge over its horizontal area: the inverse volume of the edge at
# level k is this times the inverse reference spacing of the level
@inline edge_stretching(::Nothing, Az) = nothing
@inline edge_stretching(ς, Az) = ς / Az

@inline horizontal_edge_area(i, j, grid, ::XDirection) = Azᶠᶜᶜ(i, j, 1, grid)
@inline horizontal_edge_area(i, j, grid, ::YDirection) = Azᶜᶠᶜ(i, j, 1, grid)
@inline edge_inverse_stretching(i, j, grid, ::XDirection) = inverse_stretching(i, j, grid, Face(), Center())
@inline edge_inverse_stretching(i, j, grid, ::YDirection) = inverse_stretching(i, j, grid, Center(), Face())

# What an edge keeps at all levels, taken once per thread. The horizontal spacings and areas of
# rectilinear and latitude-longitude grids do not depend on the level.
#
#   - `area_per_volume`: the area of the edge over its volume, Ax / V. Both carry the vertical
#     spacing of the edge, Ax = Δy Δz and V = Az Δz, so the ratio is Δy / Az. That is 1 / Δx on a
#     rectilinear grid but not on the sphere, where Az is the area of a spherical cell.
#   - `Δ⁻¹`: the inverse spacing along the edge, which the divergence damping divides by.
#   - `slope`: what the half slope σ = C / V of the gradient is multiplied by for the slope
#     ∂x z = Δh / Δx of the damping: C / V = [Ax Δh / 2] / V, so ∂x z = 2 σ Δ⁻¹ / (Ax / V).
#   - `ς`: the inverse stretching over the horizontal area (`inverse_edge_volume`).
#   - `coupling`: under `SeparableGeometry`, the factor of the edge in the coupling C times `ς`:
#     the half slope of level k is this times the factors of the level (`half_slope`).
@inline function edge_metrics(i, j, grid, axis, C)
    Az = horizontal_edge_area(i, j, grid, axis)
    area_per_volume = edge_span(i, j, 1, grid, axis) / Az
    Δ⁻¹ = inverse_edge_spacing(i, j, 1, grid, axis)
    slope = 2 * Δ⁻¹ / area_per_volume
    ς = edge_stretching(edge_inverse_stretching(i, j, grid, axis), Az)
    coupling = edge_slope_factor(i, j, grid, C, ς)
    return (; area_per_volume, Δ⁻¹, slope, ς, coupling)
end

@inline edge_slope_factor(i, j, grid, C, ς) = nothing
@inline edge_slope_factor(i, j, grid, C::LevelProduct, ς) = @inbounds C.plane[i, j, 1] * ς

# Under `SeparableGeometry`, the factor of the column in its weights W times the area of its faces
@inline column_weight(i, j, grid, row_below, Az) = nothing
@inline column_weight(i, j, grid, row_below::LevelProduct, Az) = @inbounds row_below.plane[i, j, 1] * Az

@inline inverse_face_spacing(i, j, k, grid, ::Nothing) = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
@inline inverse_face_spacing(i, j, k, grid, ς) = Δr⁻¹ᵃᵃᶠ(i, j, k, grid) * ς
@inline inverse_edge_volume(i, j, k, grid, axis, ::Nothing) = 1 / edge_volume(i, j, k, grid, axis)
@inline inverse_edge_volume(i, j, k, grid, axis, ς) = Δr⁻¹ᵃᵃᶜ(i, j, k, grid) * ς

# `∂zTᶜᶜᶠ` at an interior face, from the values of the two levels
@inline face_derivative(i, j, k, grid, ς, ::Nothing, ::Nothing) = nothing
@inline face_derivative(i, j, k, grid, ς, D⁻, D⁺) = (D⁺ - D⁻) * inverse_face_spacing(i, j, k, grid, ς)

# Levels m − 1, m, m + 1 of a column, and the differences of D across the faces m and m + 1
@inline function column_window(i, j, m, grid, geometry, ρθ′, Cᴸ, ρθ′ˢ⁻)
    p⁻ = δpᴸ(i, j, m-1, grid, ρθ′, Cᴸ)
    p⁰ = δpᴸ(i, j, m,   grid, ρθ′, Cᴸ)
    p⁺ = δpᴸ(i, j, m+1, grid, ρθ′, Cᴸ)
    D⁻ = damping_difference(i, j, m-1, grid, ρθ′, ρθ′ˢ⁻)
    D⁰ = damping_difference(i, j, m,   grid, ρθ′, ρθ′ˢ⁻)
    D⁺ = damping_difference(i, j, m+1, grid, ρθ′, ρθ′ˢ⁻)
    ς = inverse_stretching(i, j, grid, Center(), Center())
    Az = Azᶜᶜᶠ(i, j, 1, grid) # the horizontal area of the column, the same at all levels
    κ = column_weight(i, j, grid, geometry.row_below, Az)
    d⁻ = face_derivative(i, j, m, grid, ς, D⁻, D⁰)
    d⁺ = face_derivative(i, j, m+1, grid, ς, D⁰, D⁺)
    return (; p⁻, p⁰, p⁺, D⁻, D⁰, D⁺, ς, Az, κ, d⁻, d⁺)
end

# The window one level up, centred at m: one new level and one new face
@inline function advance_window(i, j, m, grid, window, ρθ′, Cᴸ, ρθ′ˢ⁻)
    (; ς, Az, κ) = window
    p⁻ = window.p⁰
    p⁰ = window.p⁺
    p⁺ = δpᴸ(i, j, m+1, grid, ρθ′, Cᴸ)
    D⁻ = window.D⁰
    D⁰ = window.D⁺
    D⁺ = damping_difference(i, j, m+1, grid, ρθ′, ρθ′ˢ⁻)
    d⁻ = window.d⁺
    d⁺ = face_derivative(i, j, m+1, grid, ς, D⁰, D⁺)
    return (; p⁻, p⁰, p⁺, D⁻, D⁰, D⁺, ς, Az, κ, d⁻, d⁺)
end

# The same for the column to the left of the edge (i, j), west along x and south along y. A flat
# direction has no such column.
@inline function left_column_window(i, j, m, grid, axis, args...)
    l, n = terrain_left(i, j, grid, axis)
    return column_window(l, n, m, grid, args...)
end

@inline left_column_window(i, j, m, grid::XFlatGrid, ::XDirection, args...) = nothing
@inline left_column_window(i, j, m, grid::YFlatGrid, ::YDirection, args...) = nothing

@inline advance_left_window(i, j, m, grid, axis, ::Nothing, args...) = nothing

@inline function advance_left_window(i, j, m, grid, axis, window, args...)
    l, n = terrain_left(i, j, grid, axis)
    return advance_window(l, n, m, grid, window, args...)
end

# Where a level sits in the window: at its centre for the interior levels (`Val(0)`), below it for
# the bottom level (`Val(-1)`) and above it for the top level (`Val(1)`). The kernel takes the
# bottom and top levels out of its loop, so the position is known when it compiles and the loop
# over the interior levels selects nothing.
@inline window_level(::Val{-1}, x⁻, x⁰, x⁺) = x⁻
@inline window_level(::Val{0},  x⁻, x⁰, x⁺) = x⁰
@inline window_level(::Val{1},  x⁻, x⁰, x⁺) = x⁺

# The extrapolating average `ℑzEᵃᵃᶜ` of the values at the two faces of the window
@inline window_average(::Val{0}, f⁻, f⁺) = (f⁻ + f⁺) / 2
@inline window_average(::Val{P}, f⁻, f⁺) where P = (f⁻ + f⁺) / 2 - P * (f⁻ - f⁺)

# The reconstructed ∂z p′ of a column at level k as the transpose of the factored terrain flux
# (adjoint_pressure_flux.jl). The flux through face f takes the slope sum S(r) of level r with the
# weight W(r, f); so the derivative at level r takes the pressure difference across face f with the
# same weight and the area of the face,
#
#   ρ𝒰(f) = Σᵣ W(r, f) S(r)   ⟺   ∂z p′(r) = Σ_f W(r, f) Az(f) [p′(f) − p′(f − 1)],
#
# with the two faces f = m, m + 1 of the window. W is read from the arrays the flux reads:
# `row_above[f]` = W(f, f), `row_below[f]` = W(f − 1, f), and next to the ground and the lid
# `ground_row` = W(1, 3) and `lid_row` = W(Nz, Nz − 1).
@inline transposed_weights(i, j, k, grid, geometry, ::Val{-1}) =
    @inbounds (geometry.row_below[i, j, 2], geometry.ground_row[i, j, 1])

@inline transposed_weights(i, j, k, grid, geometry, ::Val{0}) =
    @inbounds (geometry.row_above[i, j, k], geometry.row_below[i, j, k+1])

@inline transposed_weights(i, j, k, grid, geometry, ::Val{1}) =
    @inbounds (geometry.lid_row[i, j, 1], geometry.row_above[i, j, k])

@inline function window_derivative(i, j, k, grid, w, ::Nothing, geometry, position)
    W⁻, W⁺ = transposed_weights(i, j, k, grid, geometry, position)
    return W⁻ * (w.Az * (w.p⁰ - w.p⁻)) + W⁺ * (w.Az * (w.p⁺ - w.p⁰))
end

# Under `SeparableGeometry` the weights are those of the level, which all columns share, times the
# factor of the column, which the window carries
@inline level_weights(k, geometry, ::Val{-1}) = @inbounds (geometry.row_below.levels[1, 1, 2], geometry.ground_row.levels[1, 1, 1])
@inline level_weights(k, geometry, ::Val{0}) = @inbounds (geometry.row_above.levels[1, 1, k], geometry.row_below.levels[1, 1, k+1])
@inline level_weights(k, geometry, ::Val{1}) = @inbounds (geometry.lid_row.levels[1, 1, 1], geometry.row_above.levels[1, 1, k])

@inline function window_derivative(i, j, k, grid, w, κ, geometry, position)
    W⁻, W⁺ = level_weights(k, geometry, position)
    return κ * (W⁻ * (w.p⁰ - w.p⁻) + W⁺ * (w.p⁺ - w.p⁰))
end

# What an edge of level k takes from a column: p′ and D at the level, the reconstructed ∂z p′,
# and ∂z D at the two faces of the window. A flat direction has no neighbour: its edges take the
# column itself, as the topology-aware operators do.
@inline function column_level(i, j, k, grid, position, window, geometry)
    p = window_level(position, window.p⁻, window.p⁰, window.p⁺)
    D = window_level(position, window.D⁻, window.D⁰, window.D⁺)
    ∂z_p = window_derivative(i, j, k, grid, window, window.κ, geometry, position)
    (; d⁻, d⁺) = window
    return (; p, D, ∂z_p, d⁻, d⁺)
end

@inline left_column_level(i, j, k, grid, axis, position, ::Nothing, geometry, here) = here

@inline function left_column_level(i, j, k, grid, axis, position, window, geometry, here)
    l, n = terrain_left(i, j, grid, axis)
    return column_level(l, n, k, grid, position, window, geometry)
end

# The value an operator reads at (i′, j′): that of the thread's column, or of its neighbour
@inline carried_value(i′, j′, k, grid, i, j, here, left) = ifelse((i′ == i) & (j′ == j), here, left)

@inline edge_difference(i, j, k, grid, ::XDirection, here, left) = δxTᶠᵃᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline edge_difference(i, j, k, grid, ::YDirection, here, left) = δyTᵃᶠᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline edge_average(i, j, k, grid, ::XDirection, here, left) = ℑxTᶠᵃᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline edge_average(i, j, k, grid, ::YDirection, here, left) = ℑyTᵃᶠᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline inverse_edge_spacing(i, j, k, grid, ::XDirection) = Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline inverse_edge_spacing(i, j, k, grid, ::YDirection) = Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
@inline edge_mass_fraction(i, j, k, grid, d, ::XDirection) = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, d)
@inline edge_mass_fraction(i, j, k, grid, d, ::YDirection) = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, d)

# The coupling of the edge that the terrain flux reads (`pressure_coupling`, zero on the edges the
# flux skips) over the volume of the edge, as `adjoint_pressure_gradient` takes it. On a
# rectilinear grid it is half the slope of the coordinate surface, C / V = [Ax Δh / 2] / [Ax Δx].
# No array is stored for it. A flat direction has none.
@inline half_slope(i, j, k, grid, axis, ::Nothing, e) = zero(grid)
@inline half_slope(i, j, k, grid, axis, C, e) = @inbounds C[i, j, k] * inverse_edge_volume(i, j, k, grid, axis, e.ς)
@inline half_slope(i, j, k, grid, axis, C::LevelProduct, e) = @inbounds (C.levels[1, 1, k] * Δr⁻¹ᵃᵃᶜ(i, j, k, grid)) * e.coupling

# The slope the divergence damping takes, ∂x z or ∂y z at constant level. It is not zero on the
# edges the flux skips.
@inline full_slope(i, j, k, grid, ::XDirection) = ∂x_zᶠᶜᶜ(i, j, k, grid)
@inline full_slope(i, j, k, grid, ::YDirection) = ∂y_zᶜᶠᶜ(i, j, k, grid)
@inline full_slope(i, j, k, grid::XFlatGrid, ::XDirection) = zero(grid)
@inline full_slope(i, j, k, grid::YFlatGrid, ::YDirection) = zero(grid)
@inline damping_slope(i, j, k, grid, axis, σ, e) = skip_edge(i, j, grid, axis) ? full_slope(i, j, k, grid, axis) : σ * e.slope

# `adjoint_pressure_gradient` of p′, without a weight: with σ = C / V,
#
#   (Ax Δp − C (∂z p′ˡ + ∂z p′)) / V = (Ax / V) Δp − σ (∂z p′ˡ + ∂z p′).
@inline function carried_pressure_gradient(i, j, k, grid, axis, σ, e, here, left)
    skip_edge(i, j, grid, axis) && return zero(grid)
    Δp = here.p - left.p
    return Δp * e.area_per_volume - σ * (left.∂z_p + here.∂z_p)
end

# The momentum less `x_thermal_divergence_damping` (`∂xTᶠᶜᶜ` of D) or its y counterpart, with the
# coefficient Γ = γ / θᴸ of the stage (`prepare_fused_horizontal_momentum_update!`)
@inline damped_momentum(i, j, k, grid, position, axis, ρu′, σ, e, here, left, ::Nothing) = ρu′

@inline function damped_momentum(i, j, k, grid, position, axis, ρu′, σ, e, here, left, Γ)
    ∂_at_r = edge_difference(i, j, k, grid, axis, here.D, left.D) * e.Δ⁻¹
    ∂z_D⁻ = edge_average(i, j, k, grid, axis, here.d⁻, left.d⁻)
    ∂z_D⁺ = edge_average(i, j, k, grid, axis, here.d⁺, left.d⁺)
    ∂z_D = window_average(position, ∂z_D⁻, ∂z_D⁺)
    ∂_div = ∂_at_r - damping_slope(i, j, k, grid, axis, σ, e) * ∂z_D
    return ρu′ - edge_damping(i, j, k, grid, axis, Γ) * ∂_div
end

@inline previous_perturbation(::Nothing) = nothing
@inline previous_perturbation(damping) = damping.ρθ′ˢ⁻
@inline damping_coefficients(::Nothing) = (x = nothing, y = nothing)
@inline damping_coefficients(damping) = damping.Γ

# The perturbation pressure force at the edge: under the ground constraint at the bottom
# level (`cache_ground_forces!`), formed from the carried columns above it
@inline edge_force(i, j, k, grid, ::Val{-1}, d, axis, σ, e, here, left, ground) = @inbounds ground[i, j, 1]

@inline edge_force(i, j, k, grid, position, d, axis, σ, e, here, left, ground) =
    edge_mass_fraction(i, j, k, grid, d, axis) * carried_pressure_gradient(i, j, k, grid, axis, σ, e, here, left)

# (ρu)′ or (ρv)′ at level k after the update. `T` is the slow tendency less the stage pressure
# gradient, `ground` the perturbation pressure force of the bottom level under the ground constraint.
@inline function updated_momentum(i, j, k, grid, position, d, axis, ρu′, C, e, here, left, Γ, Δτᵐ, T, ground)
    σ = half_slope(i, j, k, grid, axis, C, e)
    P = edge_force(i, j, k, grid, position, d, axis, σ, e, here, left, ground)
    ρu′ᵈ = damped_momentum(i, j, k, grid, position, axis, @inbounds(ρu′[i, j, k]), σ, e, here, left, Γ)
    return ρu′ᵈ + Δτᵐ * (edge_tendency(i, j, k, grid, T) - P)
end

# Both components at level k, from the windows of the three columns
@inline function update_level_momentum!(i, j, k, grid, position, d, ρu′, ρv′, Δτᵐ, T, ground, Γ, geometry,
                                        x_edge, y_edge, window, west_window, south_window)
    here = column_level(i, j, k, grid, position, window, geometry)
    west = left_column_level(i, j, k, grid, XDirection(), position, west_window, geometry, here)
    south = left_column_level(i, j, k, grid, YDirection(), position, south_window, geometry, here)
    Cx = edge_levels(geometry.x_coupling)
    Cy = edge_levels(geometry.y_coupling)
    @inbounds ρu′[i, j, k] = updated_momentum(i, j, k, grid, position, d, XDirection(), ρu′, Cx, x_edge, here, west, Γ.x, Δτᵐ, T.x, ground.x)
    @inbounds ρv′[i, j, k] = updated_momentum(i, j, k, grid, position, d, YDirection(), ρv′, Cy, y_edge, here, south, Γ.y, Δτᵐ, T.y, ground.y)
    return nothing
end

@kernel function _column_horizontal_momentum_update!(ρu′, ρv′, grid, d, Δτᵐ, ρθ′, Cᴸ, T, ground, damping)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    ρθ′ˢ⁻ = previous_perturbation(damping)
    Γ = damping_coefficients(damping)
    geometry = terrain_workspace(d).geometry
    x_edge = edge_metrics(i, j, grid, XDirection(), edge_levels(geometry.x_coupling))
    y_edge = edge_metrics(i, j, grid, YDirection(), edge_levels(geometry.y_coupling))

    # The window of levels 1, 2, 3 serves the bottom level and level 2
    window = column_window(i, j, 2, grid, geometry, ρθ′, Cᴸ, ρθ′ˢ⁻)
    west_window = left_column_window(i, j, 2, grid, XDirection(), geometry, ρθ′, Cᴸ, ρθ′ˢ⁻)
    south_window = left_column_window(i, j, 2, grid, YDirection(), geometry, ρθ′, Cᴸ, ρθ′ˢ⁻)
    update_level_momentum!(i, j, 1, grid, Val(-1), d, ρu′, ρv′, Δτᵐ, T, ground, Γ, geometry,
                           x_edge, y_edge, window, west_window, south_window)

    for k in 2:Nz-1
        if k > 2 # the window follows the level
            window = advance_window(i, j, k, grid, window, ρθ′, Cᴸ, ρθ′ˢ⁻)
            west_window = advance_left_window(i, j, k, grid, XDirection(), west_window, ρθ′, Cᴸ, ρθ′ˢ⁻)
            south_window = advance_left_window(i, j, k, grid, YDirection(), south_window, ρθ′, Cᴸ, ρθ′ˢ⁻)
        end
        update_level_momentum!(i, j, k, grid, Val(0), d, ρu′, ρv′, Δτᵐ, T, ground, Γ, geometry,
                               x_edge, y_edge, window, west_window, south_window)
    end

    # The window of levels Nz - 2, Nz - 1, Nz serves the top level too
    update_level_momentum!(i, j, Nz, grid, Val(1), d, ρu′, ρv′, Δτᵐ, T, ground, Γ, geometry,
                           x_edge, y_edge, window, west_window, south_window)
end

#####
##### What is constant over a stage, in one field per component
#####
##### The update adds Δτᵐ (Gⁿ − ∇pᴸ − P) to the damped momentum, where the slow tendency Gⁿ and the
##### weighted, constrained stage pressure gradient ∇pᴸ do not change over the substeps of a stage.
##### Their difference T is stored once per stage.
#####
##### The coefficient of the divergence damping at the edge is Γ = γ / θᴸ, with γ = κ / Δτ limited by
##### the steepness. The substep size Δτ may differ from stage to stage, but it enters as 1 / Δτ
##### alone, so Γ Δτ changes only with the linearization θᴸ. It is stored when θᴸ is refreshed, and
##### the kernel multiplies by 1 / Δτ: once per outer step under MIS, which freezes the linearization
##### for the step, and once per stage where every stage refreshes it.
#####
##### Neither takes new storage. The stage's force storage (`stage_forces`) takes T once the stage-entry force remainder of MIS has gone into the slow
##### tendencies. The column kernel reads the constrained force of the bottom level from two planes,
##### so the storage of the substep's force (`substep_forces`) is unused and takes Γ Δτ.
#####

# The folded fields, or what they are folded from when `stage_folds` leaves one out
const UnfoldedTendency = NamedTuple{(:Gⁿ, :∇pᴸ)}
const UnfoldedDamping = NamedTuple{(:scale, :θᴸ, :Δτ)}
const FoldedDamping = NamedTuple{(:ΓΔτ, :Δτ⁻¹)}

@inline edge_tendency(i, j, k, grid, T) = @inbounds T[i, j, k]
@inline edge_tendency(i, j, k, grid, T::UnfoldedTendency) = @inbounds T.Gⁿ[i, j, k] - T.∇pᴸ[i, j, k]

@inline edge_damping(i, j, k, grid, axis, Γ::FoldedDamping) = @inbounds Γ.ΓΔτ[i, j, k] * Γ.Δτ⁻¹
@inline edge_damping(i, j, k, grid, ::XDirection, Γ::UnfoldedDamping) = κˣ(i, j, k, grid, Γ.scale, Γ.Δτ) / ℑxᶠᵃᵃ(i, j, k, grid, Γ.θᴸ)
@inline edge_damping(i, j, k, grid, ::YDirection, Γ::UnfoldedDamping) = κʸ(i, j, k, grid, Γ.scale, Γ.Δτ) / ℑyᵃᶠᵃ(i, j, k, grid, Γ.θᴸ)

@kernel function _fold_stage_tendency!(T, grid, Gⁿρu, Gⁿρv, d, ∇pᴸ)
    i, j, k = @index(Global, NTuple)
    @inbounds T.x[i, j, k] = Gⁿρu[i, j, k] - stage_x_pressure_gradient(i, j, k, grid, d, ∇pᴸ)
    @inbounds T.y[i, j, k] = Gⁿρv[i, j, k] - stage_y_pressure_gradient(i, j, k, grid, d, ∇pᴸ)
end

# Γ Δτ: the coefficient of a unit substep
@kernel function _fold_damping!(ΓΔτ, grid, θᴸ, x_scale, y_scale)
    i, j, k = @index(Global, NTuple)
    @inbounds ΓΔτ.x[i, j, k] = κˣ(i, j, k, grid, x_scale, one(grid)) / ℑxᶠᵃᵃ(i, j, k, grid, θᴸ)
    @inbounds ΓΔτ.y[i, j, k] = κʸ(i, j, k, grid, y_scale, one(grid)) / ℑyᵃᶠᵃ(i, j, k, grid, θᴸ)
end

# Whether the stored Γ Δτ is that of the current linearization
mutable struct LinearizationFold
    current :: Bool
end

expire_linearization_folds!(config::FusedHorizontalMomentumUpdate) = expire_linearization_folds!(config, config.storage)
expire_linearization_folds!(config, ::Nothing) = nothing
expire_linearization_folds!(config, storage) = (storage.damping.current = false; nothing)

fused_stage_tendency(d) = stage_forces(d)
fused_stage_damping(d) = substep_forces(d)

# Store what the column kernel takes as constant over the stage that is about to start. Called
# once per stage, after the slow tendencies and the stage pressure gradient are final. A driver
# that changes them, or that calls `acoustic_substep!` on its own, calls this first. The damping
# coefficient is stored again only after `refresh_linearization_basic_state!`; a driver that
# changes θᴸ by other means, or writes to the storage of the substep's force, calls
# `expire_linearization_folds!` first.
prepare_fused_horizontal_momentum_update!(launch, substepper, model, Δτ) = nothing

function prepare_fused_horizontal_momentum_update!(config::FusedHorizontalMomentumUpdate, substepper, model, Δτ)
    grid = model.grid
    d = model.dynamics
    fused_update_applies(config, d) && fused_update_columns(config, grid) || return nothing
    arch = architecture(grid)
    Gⁿ = model.timestepper.Gⁿ

    if config.stage_folds.tendency
        launch!(arch, grid, :xyz, _fold_stage_tendency!, fused_stage_tendency(d), grid,
                Gⁿ.ρu, Gⁿ.ρv, d, substepper.stage_pressure_gradient)
    end

    damping = fused_divergence_damping(substepper.damping)
    fold = config.storage.damping
    if config.stage_folds.damping && damping isa ThermalDivergenceDamping && !fold.current
        x_scale, y_scale = horizontal_damping_scales(damping, grid, d)
        launch!(arch, grid, :xyz, _fold_damping!, fused_stage_damping(d), grid,
                substepper.linearization_potential_temperature, x_scale, y_scale)
        fold.current = true
    end

    return nothing
end

#####
##### The update
#####

function fused_tendency(config, d, substepper, model)
    config.stage_folds.tendency && return fused_stage_tendency(d)
    Gⁿ = model.timestepper.Gⁿ
    ∇pᴸ = substepper.stage_pressure_gradient
    Tx = (Gⁿ = Gⁿ.ρu, ∇pᴸ = ∇pᴸ.x)
    Ty = (Gⁿ = Gⁿ.ρv, ∇pᴸ = ∇pᴸ.y)
    return (x = Tx, y = Ty)
end

fused_damping(::Nothing, config, d, substepper, grid, Δτ) = nothing

function fused_damping(damping, config, d, substepper, grid, Δτ)
    ρθ′ˢ⁻ = substepper.previous_density_potential_temperature_perturbation
    if config.stage_folds.damping
        ΓΔτ = fused_stage_damping(d)
        Δτ⁻¹ = 1 / Δτ
        Γx = (ΓΔτ = ΓΔτ.x, Δτ⁻¹ = Δτ⁻¹)
        Γy = (ΓΔτ = ΓΔτ.y, Δτ⁻¹ = Δτ⁻¹)
        Γ = (x = Γx, y = Γy)
        return (; ρθ′ˢ⁻, Γ)
    end
    x_scale, y_scale = horizontal_damping_scales(damping, grid, d)
    θᴸ = substepper.linearization_potential_temperature
    Γx = (scale = x_scale, θᴸ = θᴸ, Δτ = Δτ)
    Γy = (scale = y_scale, θᴸ = θᴸ, Δτ = Δτ)
    Γ = (x = Γx, y = Γy)
    return (; ρθ′ˢ⁻, Γ)
end

fused_update_applies(config, d) = d isa AdjointPressureFluxDynamics

function fused_horizontal_momentum_update!(config::FusedHorizontalMomentumUpdate, damping, substepper, model, Δτ, Δτᵐ)
    fused_update_applies(config, model.dynamics) || return false
    fused_horizontal_momentum_update!(Val(fused_update_columns(config, model.grid)), config, damping, substepper, model, Δτ, Δτᵐ)
    return true
end

function fused_horizontal_momentum_update!(::Val{false}, config, damping, substepper, model, Δτ, Δτᵐ)
    grid = model.grid
    Gⁿ = model.timestepper.Gⁿ
    ρu′, ρv′ = substepper.momentum_perturbation.u, substepper.momentum_perturbation.v
    ρθ′ = substepper.density_potential_temperature_perturbation
    Cᴸ = substepper.linearization_pressure_coefficient
    stage = substepper.stage_pressure_gradient
    ground = cache_ground_forces!(grid, model.dynamics, substepper, substep_forces(model.dynamics))
    F = (; stage, ground)

    if isnothing(damping)
        launch_horizontal_momentum_update!(config.launch_configuration, grid, _explicit_horizontal_step!,
                                ρu′, ρv′, grid, model.dynamics, Δτᵐ, ρθ′, Cᴸ, Gⁿ.ρu, Gⁿ.ρv, F)
    else
        x_scale, y_scale = horizontal_damping_scales(damping, grid, model.dynamics)
        launch_horizontal_momentum_update!(config.launch_configuration, grid, _damped_explicit_horizontal_step!,
                                ρu′, ρv′, grid, model.dynamics, Δτ, Δτᵐ, ρθ′, Cᴸ, Gⁿ.ρu, Gⁿ.ρv,
                                substepper.previous_density_potential_temperature_perturbation,
                                substepper.linearization_potential_temperature, x_scale, y_scale, F)
    end

    return nothing
end

function fused_horizontal_momentum_update!(::Val{true}, config, damping, substepper, model, Δτ, Δτᵐ)
    grid = model.grid
    d = model.dynamics
    Nx, Ny, _ = size(grid)
    ground = cache_ground_forces!(grid, d, substepper, config.storage.ground)
    configured_launch!(architecture(grid), _column_horizontal_momentum_update!, min.(config.column_workgroup, (Nx, Ny)), (Nx, Ny),
                       config.maximum_registers,
                       substepper.momentum_perturbation.u, substepper.momentum_perturbation.v, grid, d, Δτᵐ,
                       substepper.density_potential_temperature_perturbation,
                       substepper.linearization_pressure_coefficient,
                       fused_tendency(config, d, substepper, model), ground,
                       fused_damping(damping, config, d, substepper, grid, Δτ))
    return nothing
end

#####
##### Storage of the column kernel, allocated with the substepper: two planes for the constrained
##### force of the bottom level, and the state of the damping fold
#####

materialize_horizontal_momentum_update(update, grid, dynamics) = update

# The planes are allocated only where the column kernel takes the step: for `AdjointPressureFlux`
# on a grid the kernel supports.
function materialize_horizontal_momentum_update(config::ColumnMomentumUpdate, grid, dynamics)
    fused_update_applies(config, dynamics) && supports_column_kernel(grid) || return config
    ground_x = Field{Face, Center, Nothing}(grid)
    ground_y = Field{Center, Face, Nothing}(grid)
    ground = (x = ground_x, y = ground_y)
    damping = LinearizationFold(false)
    storage = (; ground, damping)
    return FusedHorizontalMomentumUpdate(config.launch_configuration, config.column_workgroup,
                                         config.maximum_registers, config.stage_folds, storage)
end
