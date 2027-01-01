#####
##### How `AdjointPressureFlux` updates the horizontal momentum: one thread per column
#####
##### The update with one thread per grid point stores the perturbation pressure force in three
##### dimensions, imposes the ground constraint, which changes its bottom level only, and reloads it.
##### Nothing else in the substep reads that force. So here the bottom level alone is stored and
##### constrained (`cache_perturbation_forces!`), and the kernel forms the force of the levels above
##### in place, as the transpose of the factored terrain flux, with the weights and couplings that the
##### flux reads.
#####

using Oceananigans.Grids: XFlatGrid, YFlatGrid, RectilinearGrid, LatitudeLongitudeGrid
using Oceananigans.Operators: Azᶠᶜᶜ, Azᶜᶠᶜ

# The kernel carries a window of three levels, and takes horizontal areas that do not depend on the level.
supports_column_update(grid) = false
supports_column_update(grid::Union{RectilinearGrid, LatitudeLongitudeGrid}) = size(grid, 3) ≥ 3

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

@inline inverse_edge_volume(i, j, k, grid, axis, ::Nothing) = 1 / edge_volume(i, j, k, grid, axis)
@inline inverse_edge_volume(i, j, k, grid, axis, ς) = Δr⁻¹ᵃᵃᶜ(i, j, k, grid) * ς

# `∂zTᶜᶜᶠ` at an interior face, from the values of the two levels
@inline face_derivative(i, j, k, grid, ς, ::Nothing, ::Nothing) = nothing
@inline face_derivative(i, j, k, grid, ς, D⁻, D⁺) = (D⁺ - D⁻) * inverse_face_spacing(i, j, k, grid, ς)

# Levels m − 1, m, m + 1 of a column, and the differences of D across the faces m and m + 1. `c` is what
# the column keeps at all levels; the values of the levels m − 1 and m and of the face m are given.
@inline function extend_window(i, j, m, grid, c, p⁻, p⁰, D⁻, D⁰, d⁻, ρθ′, Cᴸ, ρθ′ˢ⁻)
    (; ς, Az, κ) = c
    p⁺ = δpᴸ(i, j, m+1, grid, ρθ′, Cᴸ)
    D⁺ = damping_difference(i, j, m+1, grid, ρθ′, ρθ′ˢ⁻)
    d⁺ = face_derivative(i, j, m+1, grid, ς, D⁰, D⁺)
    return (; p⁻, p⁰, p⁺, D⁻, D⁰, D⁺, ς, Az, κ, d⁻, d⁺)
end

@inline function column_window(i, j, m, grid, geometry, ρθ′, Cᴸ, ρθ′ˢ⁻)
    p⁻ = δpᴸ(i, j, m-1, grid, ρθ′, Cᴸ)
    p⁰ = δpᴸ(i, j, m,   grid, ρθ′, Cᴸ)
    D⁻ = damping_difference(i, j, m-1, grid, ρθ′, ρθ′ˢ⁻)
    D⁰ = damping_difference(i, j, m,   grid, ρθ′, ρθ′ˢ⁻)
    ς = inverse_stretching(i, j, grid, Center(), Center())
    Az = Azᶜᶜᶠ(i, j, 1, grid) # the horizontal area of the column, the same at all levels
    κ = column_weight(i, j, grid, geometry.row_below, Az)
    d⁻ = face_derivative(i, j, m, grid, ς, D⁻, D⁰)
    return extend_window(i, j, m, grid, (; ς, Az, κ), p⁻, p⁰, D⁻, D⁰, d⁻, ρθ′, Cᴸ, ρθ′ˢ⁻)
end

# The window one level up, centered at m: one new level and one new face
@inline advance_window(i, j, m, grid, w, ρθ′, Cᴸ, ρθ′ˢ⁻) =
    extend_window(i, j, m, grid, w, w.p⁰, w.p⁺, w.D⁰, w.D⁺, w.d⁺, ρθ′, Cᴸ, ρθ′ˢ⁻)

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
#   ρŵ(f) = Σᵣ W(r, f) S(r)   ⟺   ∂z p′(r) = Σ_f W(r, f) Az(f) [p′(f) − p′(f − 1)],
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
@inline level_weights(k, geometry, ::Val{-1}) =
    @inbounds (geometry.row_below.levels[1, 1, 2], geometry.ground_row.levels[1, 1, 1])
@inline level_weights(k, geometry, ::Val{0}) =
    @inbounds (geometry.row_above.levels[1, 1, k], geometry.row_below.levels[1, 1, k+1])
@inline level_weights(k, geometry, ::Val{1}) =
    @inbounds (geometry.lid_row.levels[1, 1, 1], geometry.row_above.levels[1, 1, k])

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

@inline edge_difference(i, j, k, grid, ::XDirection, here, left) =
    δxTᶠᵃᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline edge_difference(i, j, k, grid, ::YDirection, here, left) =
    δyTᵃᶠᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline edge_average(i, j, k, grid, ::XDirection, here, left) = ℑxTᶠᵃᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline edge_average(i, j, k, grid, ::YDirection, here, left) = ℑyTᵃᶠᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline inverse_edge_spacing(i, j, k, grid, ::XDirection) = Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline inverse_edge_spacing(i, j, k, grid, ::YDirection) = Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
@inline edge_mass_fraction(i, j, k, grid, d, ::XDirection) =
    AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, d)
@inline edge_mass_fraction(i, j, k, grid, d, ::YDirection) =
    AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, d)

# The coupling of the edge that the terrain flux reads (`pressure_coupling`, zero on the edges the
# flux skips) over the volume of the edge, as `adjoint_pressure_gradient` takes it. On a
# rectilinear grid it is half the slope of the coordinate surface, C / V = [Ax Δh / 2] / [Ax Δx].
# No array is stored for it. A flat direction has none.
@inline half_slope(i, j, k, grid, axis, ::Nothing, e) = zero(grid)
@inline half_slope(i, j, k, grid, axis, C, e) = @inbounds C[i, j, k] * inverse_edge_volume(i, j, k, grid, axis, e.ς)
@inline half_slope(i, j, k, grid, axis, C::LevelProduct, e) =
    @inbounds (C.levels[1, 1, k] * Δr⁻¹ᵃᵃᶜ(i, j, k, grid)) * e.coupling

# The slope the divergence damping takes, ∂x z or ∂y z at constant level. It is not zero on the
# edges the flux skips.
@inline full_slope(i, j, k, grid, ::XDirection) = ∂x_zᶠᶜᶜ(i, j, k, grid)
@inline full_slope(i, j, k, grid, ::YDirection) = ∂y_zᶜᶠᶜ(i, j, k, grid)
@inline full_slope(i, j, k, grid::XFlatGrid, ::XDirection) = zero(grid)
@inline full_slope(i, j, k, grid::YFlatGrid, ::YDirection) = zero(grid)
@inline damping_slope(i, j, k, grid, axis, σ, e) =
    skip_edge(i, j, grid, axis) ? full_slope(i, j, k, grid, axis) : σ * e.slope

# `adjoint_pressure_gradient` of p′, without a weight: with σ = C / V,
#
#   (Ax Δp − C (∂z p′ˡ + ∂z p′)) / V = (Ax / V) Δp − σ (∂z p′ˡ + ∂z p′).
@inline function carried_pressure_gradient(i, j, k, grid, axis, σ, e, here, left)
    skip_edge(i, j, grid, axis) && return zero(grid)
    Δp = here.p - left.p
    return Δp * e.area_per_volume - σ * (left.∂z_p + here.∂z_p)
end

# The momentum less `x_thermal_divergence_damping` (`∂xTᶠᶜᶜ` of D) or its y counterpart, with the
# coefficient Γ = γ / θᴸ of the stage (`prepare_column_momentum_update!`)
@inline damped_momentum(i, j, k, grid, position, axis, ρu′, σ, e, here, left, ::Nothing) = ρu′

@inline function damped_momentum(i, j, k, grid, position, axis, ρu′, σ, e, here, left, Γ)
    ∂_at_r = edge_difference(i, j, k, grid, axis, here.D, left.D) * e.Δ⁻¹
    ∂z_D⁻ = edge_average(i, j, k, grid, axis, here.d⁻, left.d⁻)
    ∂z_D⁺ = edge_average(i, j, k, grid, axis, here.d⁺, left.d⁺)
    ∂z_D = window_average(position, ∂z_D⁻, ∂z_D⁺)
    ∂_div = ∂_at_r - damping_slope(i, j, k, grid, axis, σ, e) * ∂z_D
    return ρu′ - @inbounds(Γ.ΓΔτ[i, j, k]) * Γ.Δτ⁻¹ * ∂_div
end

@inline previous_perturbation(::Nothing) = nothing
@inline previous_perturbation(damping) = damping.ρθ′ˢ⁻
@inline damping_coefficients(::Nothing) = (x = nothing, y = nothing)
@inline damping_coefficients(damping) = damping.Γ

# The perturbation pressure force at the edge: under the ground constraint at the bottom
# level (`cache_perturbation_forces!`), formed from the carried columns above it
@inline edge_force(i, j, k, grid, ::Val{-1}, d, axis, σ, e, here, left, ground) = @inbounds ground[i, j, 1]

@inline edge_force(i, j, k, grid, position, d, axis, σ, e, here, left, ground) =
    edge_mass_fraction(i, j, k, grid, d, axis) * carried_pressure_gradient(i, j, k, grid, axis, σ, e, here, left)

# (ρu)′ or (ρv)′ at level k after the update. `T` is the slow tendency less the stage pressure
# gradient, `ground` the perturbation pressure force of the bottom level under the ground constraint.
@inline function updated_momentum(i, j, k, grid, position, d, axis, ρu′, C, e, here, left, Γ, Δτᵐ, T, ground)
    σ = half_slope(i, j, k, grid, axis, C, e)
    P = edge_force(i, j, k, grid, position, d, axis, σ, e, here, left, ground)
    ρu′ᵈ = damped_momentum(i, j, k, grid, position, axis, @inbounds(ρu′[i, j, k]), σ, e, here, left, Γ)
    return ρu′ᵈ + Δτᵐ * (@inbounds(T[i, j, k]) - P)
end

# Both components at level k, from the windows of the three columns
@inline function update_level_momentum!(i, j, k, grid, position, d, ρu′, ρv′, Δτᵐ, T, ground, Γ, geometry,
                                        x_edge, y_edge, window, west_window, south_window)
    here = column_level(i, j, k, grid, position, window, geometry)
    west = left_column_level(i, j, k, grid, XDirection(), position, west_window, geometry, here)
    south = left_column_level(i, j, k, grid, YDirection(), position, south_window, geometry, here)
    Cx = edge_levels(geometry.x_coupling)
    Cy = edge_levels(geometry.y_coupling)
    @inbounds ρu′[i, j, k] = updated_momentum(i, j, k, grid, position, d, XDirection(), ρu′, Cx, x_edge,
                                                here, west, Γ.x, Δτᵐ, T.x, ground.x)
    @inbounds ρv′[i, j, k] = updated_momentum(i, j, k, grid, position, d, YDirection(), ρv′, Cy, y_edge,
                                                here, south, Γ.y, Δτᵐ, T.y, ground.y)
    return nothing
end

@kernel function _column_momentum_update!(ρu′, ρv′, grid, d, Δτᵐ, ρθ′, Cᴸ, T, ground, damping)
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
##### the steepness. The substep size may differ from stage to stage, but it enters as 1 / Δτ alone,
##### so Γ Δτ changes only with the linearization θᴸ and is stored when θᴸ is refreshed: once per outer
##### step under MIS, and once per stage where every stage refreshes it.
#####
##### Neither takes new three-dimensional storage. T goes into the storage of the stage's force
##### (`stage_forces`), which is free once the stage-entry force remainder of MIS has gone into the slow
##### tendencies, and Γ Δτ into that of the substep's force (`substep_forces`), which this update leaves unused.
#####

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

# Whether the stored Γ Δτ is that of the current linearization. Kernels do not read it.
mutable struct LinearizationFold
    current :: Bool
end

Adapt.adapt_structure(to, ::LinearizationFold) = nothing

# Two planes for the constrained force of the bottom level, and the state of the damping fold
allocate_column_momentum_storage(::Nothing, grid) = nothing

function allocate_column_momentum_storage(::ColumnLaunchSettings, grid)
    supports_column_update(grid) || return nothing
    ground = (x = edge_plane(grid, XDirection()), y = edge_plane(grid, YDirection()))
    return (; ground, damping = LinearizationFold(false))
end

column_momentum_storage(d::AdjointPressureFluxDynamics) = terrain_workspace(d).cache.column_update

expire_linearization_folds!(d::AdjointPressureFluxDynamics) = expire_linearization_folds!(column_momentum_storage(d))
expire_linearization_folds!(::Nothing) = nothing

function expire_linearization_folds!(storage::NamedTuple)
    storage.damping.current = false
    return nothing
end

# Called once per stage, after the slow tendencies and the stage pressure gradient are final. A driver
# that changes them, or that calls `acoustic_substep!` on its own, calls this first. A driver that changes
# θᴸ other than by `refresh_linearization_basic_state!` calls `expire_linearization_folds!` before it.
prepare_column_momentum_update!(d::AdjointPressureFluxDynamics, substepper, model) =
    prepare_column_momentum_update!(column_momentum_storage(d), d, substepper, model)

prepare_column_momentum_update!(::Nothing, d, substepper, model) = nothing

function prepare_column_momentum_update!(storage::NamedTuple, d, substepper, model)
    grid = model.grid
    arch = architecture(grid)
    Gⁿ = model.timestepper.Gⁿ
    launch!(arch, grid, :xyz, _fold_stage_tendency!, stage_forces(d), grid,
            Gⁿ.ρu, Gⁿ.ρv, d, substepper.stage_pressure_gradient)

    damping = fused_divergence_damping(substepper.damping)
    if damping isa ThermalDivergenceDamping && !storage.damping.current
        x_scale, y_scale = horizontal_damping_scales(damping, grid, d)
        launch!(arch, grid, :xyz, _fold_damping!, substep_forces(d), grid,
                substepper.linearization_potential_temperature, x_scale, y_scale)
        storage.damping.current = true
    end

    return nothing
end

#####
##### The update
#####

# The damping of the substep before, which this update applies first
previous_substep_damping(::NoDivergenceDamping, d, substepper, Δτ) = nothing

function previous_substep_damping(::ThermalDivergenceDamping, d, substepper, Δτ)
    ρθ′ˢ⁻ = substepper.previous_density_potential_temperature_perturbation
    ΓΔτ = substep_forces(d)
    Δτ⁻¹ = 1 / Δτ
    Γx = (ΓΔτ = ΓΔτ.x, Δτ⁻¹ = Δτ⁻¹)
    Γy = (ΓΔτ = ΓΔτ.y, Δτ⁻¹ = Δτ⁻¹)
    return (; ρθ′ˢ⁻, Γ = (x = Γx, y = Γy))
end

function explicit_horizontal_step!(storage::NamedTuple, damping, substepper, model, Δτ, Δτᵐ)
    grid = model.grid
    d = model.dynamics
    ground = storage.ground
    cache_perturbation_forces!(ground, grid, d, substepper, 1:1)
    launch_columns!(d.terrain_metrics.terrain_discretization.launch, grid, _column_momentum_update!,
                    substepper.momentum_perturbation.u, substepper.momentum_perturbation.v, grid, d, Δτᵐ,
                    substepper.density_potential_temperature_perturbation,
                    substepper.linearization_pressure_coefficient,
                    stage_forces(d), ground, previous_substep_damping(damping, d, substepper, Δτ))
    return nothing
end
