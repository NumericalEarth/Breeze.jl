#####
##### Fused explicit horizontal step (`FusedHorizontalStep`) for `AdjointPressureFlux` with
##### `CartesianVerticalMomentum`
#####
##### The step of the default launch caches the projected perturbation pressure force of the substep
##### in three dimensions (`cache_substep_forces!`), solves the ground constraint, which changes the
##### bottom level of the cache only (`project_ground!`), and reloads the cache in the step. With
##### `CartesianVerticalMomentum` nothing else reads that cache inside the substep loop: the vertical
##### momentum takes no projection of the horizontal force. So here
#####
#####   1. the force of the bottom level alone is cached and projected, in two-dimensional launches
#####      (`cache_ground_forces!`): the same kernels of the ground solve on the same operands;
#####   2. the step forms the force of the levels above in place, with the same expression
#####      (`adjoint_pressure_gradient`), and reads the projected force at the bottom level.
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

# Every other dynamics takes the step and the gradient stores with the launch of the point kernels.
launch_horizontal_step!(config::FusedHorizontalStep, grid, kernel!, args...) =
    launch_horizontal_step!(config.launch, grid, kernel!, args...)

launch_gradient_store!(config::FusedHorizontalStep, grid, ranges, kernel!, args...) =
    launch_gradient_store!(config.launch, grid, ranges, kernel!, args...)

# The column kernel carries a window of three levels and reads its horizontal neighbours as the
# topology-aware operators index them on periodic, bounded and flat directions. It takes two
# planes of storage from the substepper (`materialize_horizontal_launch`).
supported_column_topology(T) = T === Periodic || T === Flat || T <: TwoSided || T === Bounded

column_kernel_grid(grid) =
    grid isa Union{RectilinearGrid, LatitudeLongitudeGrid} && size(grid, 3) ≥ 3 && supported_column_topology(topology(grid, 1)) && supported_column_topology(topology(grid, 2))

fused_step_columns(config::FusedHorizontalStep, grid) =
    !isnothing(config.column_workgroup) && !isnothing(config.storage) && column_kernel_grid(grid)

#####
##### The force of the bottom level, projected onto the ground constraint
#####

@kernel function _cache_ground_forces!(x, y, grid, d, ρθ′, Cᴸ)
    i, j = @index(Global, NTuple)
    qx = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, 1, grid, d)
    qy = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, 1, grid, d)
    @inbounds x[i, j, 1] = qx * ∇ˣp′(i, j, 1, grid, d, ρθ′, Cᴸ)
    @inbounds y[i, j, 1] = qy * ∇ʸp′(i, j, 1, grid, d, ρθ′, Cᴸ)
end

# The bottom level of the force of the old pressure state, as `cache_substep_forces!` leaves it, in
# the bottom level of `F`: the force cache itself, whose levels above keep whatever they held, or
# a pair of planes.
function cache_ground_forces!(grid, d, s, F)
    ρθ′ = s.density_potential_temperature_perturbation
    ρ′ = s.density_perturbation
    Cᴸ = s.linearization_pressure_coefficient
    launch!(architecture(grid), grid, :xy, _cache_ground_forces!, F.x, F.y, grid, d, ρθ′, Cᴸ)
    project_ground!(grid, d, F.x, F.y, perturbation_wall_force, d, ρθ′, Cᴸ, ρ′, terrain_workspace(d).gravity)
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

@inline left_column(i, j, grid, axis) = terrain_left(i, j, grid, axis)
@inline left_column(i, j, grid::XFlatGrid, ::Val{:x}) = nothing
@inline left_column(i, j, grid::YFlatGrid, ::Val{:y}) = nothing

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

@inline column_stretching(::Nothing, grid) = nothing
@inline column_stretching((i, j)::Tuple, grid) = inverse_stretching(i, j, grid, Center(), Center())

# The inverse stretching of an edge over its horizontal area: the inverse volume of the edge at
# level k is this times the inverse reference spacing of the level
@inline edge_stretching(::Nothing, Az) = nothing
@inline edge_stretching(ς, Az) = ς / Az

@inline horizontal_edge_area(i, j, grid, ::Val{:x}) = Azᶠᶜᶜ(i, j, 1, grid)
@inline horizontal_edge_area(i, j, grid, ::Val{:y}) = Azᶜᶠᶜ(i, j, 1, grid)
@inline edge_inverse_stretching(i, j, grid, ::Val{:x}) = inverse_stretching(i, j, grid, Face(), Center())
@inline edge_inverse_stretching(i, j, grid, ::Val{:y}) = inverse_stretching(i, j, grid, Center(), Face())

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
    ς = edge_stretching(edge_inverse_stretching(i, j, grid, axis), Az)
    return (; area_per_volume, Δ⁻¹, slope = 2 * Δ⁻¹ / area_per_volume, ς, coupling = edge_slope_factor(C, i, j, ς))
end

@inline edge_slope_factor(C, i, j, ς) = nothing
@inline edge_slope_factor(C::LevelProduct, i, j, ς) = @inbounds C.plane[i, j, 1] * ς

# Under `SeparableGeometry`, the factor of the column in its weights W times the area of its faces
@inline column_weight(i, j, row_below, Az) = nothing
@inline column_weight(i, j, row_below::LevelProduct, Az) = @inbounds row_below.plane[i, j, 1] * Az

@inline inverse_face_spacing(i, j, k, grid, ::Nothing) = Δz⁻¹ᶜᶜᶠ(i, j, k, grid)
@inline inverse_face_spacing(i, j, k, grid, ς) = Δr⁻¹ᵃᵃᶠ(i, j, k, grid) * ς
@inline inverse_edge_volume(i, j, k, grid, axis, ::Nothing) = 1 / edge_volume(i, j, k, grid, axis)
@inline inverse_edge_volume(i, j, k, grid, axis, ς) = Δr⁻¹ᵃᵃᶜ(i, j, k, grid) * ς

# `∂zTᶜᶜᶠ` at an interior face, from the values of the two levels
@inline face_derivative(i, j, k, grid, ς, ::Nothing, ::Nothing) = nothing
@inline face_derivative(i, j, k, grid, ς, D⁻, D⁺) = (D⁺ - D⁻) * inverse_face_spacing(i, j, k, grid, ς)

@inline column_window(::Nothing, m, grid, geometry, ρθ′, Cᴸ, ρθ′ˢ⁻) = nothing

# Levels m − 1, m, m + 1 of a column, and the differences of D across the faces m and m + 1
@inline function column_window((i, j)::Tuple, m, grid, geometry, ρθ′, Cᴸ, ρθ′ˢ⁻)
    p⁻ = δpᴸ(i, j, m-1, grid, ρθ′, Cᴸ)
    p⁰ = δpᴸ(i, j, m,   grid, ρθ′, Cᴸ)
    p⁺ = δpᴸ(i, j, m+1, grid, ρθ′, Cᴸ)
    D⁻ = damping_difference(i, j, m-1, grid, ρθ′, ρθ′ˢ⁻)
    D⁰ = damping_difference(i, j, m,   grid, ρθ′, ρθ′ˢ⁻)
    D⁺ = damping_difference(i, j, m+1, grid, ρθ′, ρθ′ˢ⁻)
    ς = column_stretching((i, j), grid)
    Az = Azᶜᶜᶠ(i, j, 1, grid) # the horizontal area of the column, the same at all levels
    return (; p⁻, p⁰, p⁺, D⁻, D⁰, D⁺, ς, Az, κ = column_weight(i, j, geometry.row_below, Az),
              d⁻ = face_derivative(i, j, m, grid, ς, D⁻, D⁰), d⁺ = face_derivative(i, j, m+1, grid, ς, D⁰, D⁺))
end

@inline advance_window(::Nothing, ::Nothing, m, grid, ρθ′, Cᴸ, ρθ′ˢ⁻) = nothing

# The window one level up, centred at m: one new level and one new face
@inline function advance_window(w, (i, j)::Tuple, m, grid, ρθ′, Cᴸ, ρθ′ˢ⁻)
    p⁺ = δpᴸ(i, j, m+1, grid, ρθ′, Cᴸ)
    D⁺ = damping_difference(i, j, m+1, grid, ρθ′, ρθ′ˢ⁻)
    return (; p⁻ = w.p⁰, p⁰ = w.p⁺, p⁺, D⁻ = w.D⁰, D⁰ = w.D⁺, D⁺, ς = w.ς, Az = w.Az, κ = w.κ,
              d⁻ = w.d⁺, d⁺ = face_derivative(i, j, m+1, grid, w.ς, w.D⁺, D⁺))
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
#   B(f) = Σᵣ W(r, f) S(r)   ⟺   ∂z p′(r) = Σ_f W(r, f) Az(f) [p′(f) − p′(f − 1)],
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

@inline function window_derivative(w, ::Nothing, i, j, k, grid, geometry, position)
    W⁻, W⁺ = transposed_weights(i, j, k, grid, geometry, position)
    return W⁻ * (w.Az * (w.p⁰ - w.p⁻)) + W⁺ * (w.Az * (w.p⁺ - w.p⁰))
end

# Under `SeparableGeometry` the weights are those of the level, which all columns share, times the
# factor of the column, which the window carries
@inline level_weights(k, geometry, ::Val{-1}) = @inbounds (geometry.row_below.levels[1, 1, 2], geometry.ground_row.levels[1, 1, 1])
@inline level_weights(k, geometry, ::Val{0}) = @inbounds (geometry.row_above.levels[1, 1, k], geometry.row_below.levels[1, 1, k+1])
@inline level_weights(k, geometry, ::Val{1}) = @inbounds (geometry.lid_row.levels[1, 1, 1], geometry.row_above.levels[1, 1, k])

@inline function window_derivative(w, κ, i, j, k, grid, geometry, position)
    W⁻, W⁺ = level_weights(k, geometry, position)
    return κ * (W⁻ * (w.p⁰ - w.p⁻) + W⁺ * (w.p⁺ - w.p⁰))
end

# What an edge of level k takes from a column: p′ and D at the level, the reconstructed ∂z p′,
# and ∂z D at the two faces of the window. A flat direction has no neighbour: its edges take the
# column itself, as the topology-aware operators do.
@inline column_level(::Nothing, ::Nothing, k, position, grid, geometry, here) = here

@inline function column_level(w, (i, j)::Tuple, k, position::Val{P}, grid, geometry, here=nothing) where P
    ∂z_p = window_derivative(w, w.κ, i, j, k, grid, geometry, position)
    return (p = window_level(position, w.p⁻, w.p⁰, w.p⁺),
            D = window_level(position, w.D⁻, w.D⁰, w.D⁺),
            ∂z_p, d⁻ = w.d⁻, d⁺ = w.d⁺)
end

# The value an operator reads at (i′, j′): that of the thread's column, or of its neighbour
@inline carried_value(i′, j′, k, grid, i, j, here, left) = ifelse((i′ == i) & (j′ == j), here, left)

@inline edge_difference(i, j, k, grid, ::Val{:x}, here, left) = δxTᶠᵃᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline edge_difference(i, j, k, grid, ::Val{:y}, here, left) = δyTᵃᶠᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline edge_average(i, j, k, grid, ::Val{:x}, here, left) = ℑxTᶠᵃᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline edge_average(i, j, k, grid, ::Val{:y}, here, left) = ℑyTᵃᶠᵃ(i, j, k, grid, carried_value, i, j, here, left)
@inline inverse_edge_spacing(i, j, k, grid, ::Val{:x}) = Δx⁻¹ᶠᶜᶜ(i, j, k, grid)
@inline inverse_edge_spacing(i, j, k, grid, ::Val{:y}) = Δy⁻¹ᶜᶠᶜ(i, j, k, grid)
@inline edge_mass_fraction(i, j, k, grid, d, ::Val{:x}) = AtmosphereModels.dynamics_mass_fractionᶠᶜᶜ(i, j, k, grid, d)
@inline edge_mass_fraction(i, j, k, grid, d, ::Val{:y}) = AtmosphereModels.dynamics_mass_fractionᶜᶠᶜ(i, j, k, grid, d)

# The coupling of the edge that the terrain flux reads (`pressure_coupling`, zero on the edges the
# flux skips) over the volume of the edge, as `adjoint_pressure_gradient` takes it. On a
# rectilinear grid it is half the slope of the coordinate surface, C / V = [Ax Δh / 2] / [Ax Δx].
# No array is stored for it. A flat direction has none.
@inline half_slope(::Nothing, i, j, k, grid, axis, e) = zero(grid)
@inline half_slope(C, i, j, k, grid, axis, e) = @inbounds C[i, j, k] * inverse_edge_volume(i, j, k, grid, axis, e.ς)
@inline half_slope(C::LevelProduct, i, j, k, grid, axis, e) = @inbounds (C.levels[1, 1, k] * Δr⁻¹ᵃᵃᶜ(i, j, k, grid)) * e.coupling

# The slope the divergence damping takes, ∂x z or ∂y z at constant level. It is not zero on the
# edges the flux skips.
@inline full_slope(i, j, k, grid, ::Val{:x}) = ∂x_zᶠᶜᶜ(i, j, k, grid)
@inline full_slope(i, j, k, grid, ::Val{:y}) = ∂y_zᶜᶠᶜ(i, j, k, grid)
@inline full_slope(i, j, k, grid::XFlatGrid, ::Val{:x}) = zero(grid)
@inline full_slope(i, j, k, grid::YFlatGrid, ::Val{:y}) = zero(grid)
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
# coefficient Γ = γ / θᴸ of the stage (`prepare_fused_horizontal_step!`)
@inline damped_momentum(ρu′, i, j, k, position, grid, axis, σ, e, here, left, ::Nothing) = ρu′

@inline function damped_momentum(ρu′, i, j, k, position, grid, axis, σ, e, here, left, Γ)
    ∂_at_r = edge_difference(i, j, k, grid, axis, here.D, left.D) * e.Δ⁻¹
    ∂z_D⁻ = edge_average(i, j, k, grid, axis, here.d⁻, left.d⁻)
    ∂z_D⁺ = edge_average(i, j, k, grid, axis, here.d⁺, left.d⁺)
    ∂z_D = window_average(position, ∂z_D⁻, ∂z_D⁺)
    ∂_div = ∂_at_r - damping_slope(i, j, k, grid, axis, σ, e) * ∂z_D
    return ρu′ - edge_damping(Γ, i, j, k, grid, axis) * ∂_div
end

@inline previous_perturbation(::Nothing) = nothing
@inline previous_perturbation(damping) = damping.ρθ′ˢ⁻
@inline damping_coefficients(::Nothing) = (nothing, nothing)
@inline damping_coefficients(damping) = (damping.Γ.x, damping.Γ.y)

# The perturbation pressure force at the edge: projected onto the ground constraint at the bottom
# level (`cache_ground_forces!`), formed from the carried columns above it
@inline edge_force(i, j, k, ::Val{-1}, grid, d, axis, σ, e, here, left, ground) = @inbounds ground[i, j, 1]

@inline edge_force(i, j, k, position, grid, d, axis, σ, e, here, left, ground) =
    edge_mass_fraction(i, j, k, grid, d, axis) * carried_pressure_gradient(i, j, k, grid, axis, σ, e, here, left)

# (ρu)′ or (ρv)′ at level k after the step. `T` is the slow tendency less the stage pressure
# gradient, `ground` the projected perturbation pressure force of the bottom level.
@inline function stepped_momentum(ρu′, i, j, k, position, grid, d, axis, C, e, here, left, Γ, Δτᵐ, T, ground)
    σ = half_slope(C, i, j, k, grid, axis, e)
    P = edge_force(i, j, k, position, grid, d, axis, σ, e, here, left, ground)
    ρu′ᵈ = damped_momentum(@inbounds(ρu′[i, j, k]), i, j, k, position, grid, axis, σ, e, here, left, Γ)
    return ρu′ᵈ + Δτᵐ * (edge_tendency(T, i, j, k) - P)
end

# Both components at level k, from the windows of the three columns
@inline function step_level!(ρu′, ρv′, i, j, k, position, grid, d, Δτᵐ, T, ground, Γ, geometry, e, c, w, s, west, south)
    here = column_level(c, (i, j), k, position, grid, geometry)
    left = column_level(w, west,   k, position, grid, geometry, here)
    back = column_level(s, south,  k, position, grid, geometry, here)
    @inbounds ρu′[i, j, k] = stepped_momentum(ρu′, i, j, k, position, grid, d, Val(:x), edge_levels(geometry.x), e[1], here, left, Γ[1], Δτᵐ, T.x, ground.x)
    @inbounds ρv′[i, j, k] = stepped_momentum(ρv′, i, j, k, position, grid, d, Val(:y), edge_levels(geometry.y), e[2], here, back, Γ[2], Δτᵐ, T.y, ground.y)
    return nothing
end

@kernel function _column_horizontal_step!(ρu′, ρv′, grid, d, Δτᵐ, ρθ′, Cᴸ, T, ground, damping)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)
    ρθ′ˢ⁻ = previous_perturbation(damping)
    Γ = damping_coefficients(damping)
    centre = (i, j)
    west = left_column(i, j, grid, Val(:x))
    south = left_column(i, j, grid, Val(:y))
    geometry = terrain_workspace(d).geometry
    e = (edge_metrics(i, j, grid, Val(:x), edge_levels(geometry.x)), edge_metrics(i, j, grid, Val(:y), edge_levels(geometry.y)))

    # The window of levels 1, 2, 3 serves the bottom level and level 2
    c = column_window(centre, 2, grid, geometry, ρθ′, Cᴸ, ρθ′ˢ⁻)
    w = column_window(west,   2, grid, geometry, ρθ′, Cᴸ, ρθ′ˢ⁻)
    s = column_window(south,  2, grid, geometry, ρθ′, Cᴸ, ρθ′ˢ⁻)
    step_level!(ρu′, ρv′, i, j, 1, Val(-1), grid, d, Δτᵐ, T, ground, Γ, geometry, e, c, w, s, west, south)

    for k in 2:Nz-1
        if k > 2 # the window follows the level
            c = advance_window(c, centre, k, grid, ρθ′, Cᴸ, ρθ′ˢ⁻)
            w = advance_window(w, west,   k, grid, ρθ′, Cᴸ, ρθ′ˢ⁻)
            s = advance_window(s, south,  k, grid, ρθ′, Cᴸ, ρθ′ˢ⁻)
        end
        step_level!(ρu′, ρv′, i, j, k, Val(0), grid, d, Δτᵐ, T, ground, Γ, geometry, e, c, w, s, west, south)
    end

    # The window of levels Nz - 2, Nz - 1, Nz serves the top level too
    step_level!(ρu′, ρv′, i, j, Nz, Val(1), grid, d, Δτᵐ, T, ground, Γ, geometry, e, c, w, s, west, south)
end

#####
##### What is constant over a stage, in one field per component
#####
##### The step adds Δτᵐ (Gⁿ − ∇pᴸ − P) to the damped momentum, where the slow tendency Gⁿ and the
##### weighted, projected stage pressure gradient ∇pᴸ do not change over the substeps of a stage.
##### Their difference T is stored once per stage.
#####
##### The coefficient of the divergence damping at the edge is Γ = γ / θᴸ, with γ = κ / Δτ limited by
##### the steepness. The substep size Δτ may differ from stage to stage, but it enters as 1 / Δτ
##### alone, so Γ Δτ changes only with the linearization θᴸ. It is stored when θᴸ is refreshed, and
##### the kernel multiplies by 1 / Δτ: once per outer step under MIS, which freezes the linearization
##### for the step, and once per stage where every stage refreshes it.
#####
##### Neither takes new storage. `CartesianVerticalMomentum` leaves the force cache of the predictor
##### unused, which takes T once the stage-entry force remainder of MIS has gone into the slow
##### tendencies. The column kernel reads the projected force of the bottom level from two planes,
##### so the force cache of the old pressure state is unused too and takes Γ Δτ.
#####

# The folded fields, or what they are folded from when `stage_folds` leaves one out
const UnfoldedTendency = NamedTuple{(:Gⁿ, :∇pᴸ)}
const UnfoldedDamping = NamedTuple{(:scale, :θᴸ, :Δτ)}
const FoldedDamping = NamedTuple{(:ΓΔτ, :Δτ⁻¹)}

@inline edge_tendency(T, i, j, k) = @inbounds T[i, j, k]
@inline edge_tendency(T::UnfoldedTendency, i, j, k) = @inbounds T.Gⁿ[i, j, k] - T.∇pᴸ[i, j, k]

@inline edge_damping(Γ::FoldedDamping, i, j, k, grid, axis) = @inbounds Γ.ΓΔτ[i, j, k] * Γ.Δτ⁻¹
@inline edge_damping(Γ::UnfoldedDamping, i, j, k, grid, ::Val{:x}) = κˣ(i, j, k, grid, Γ.scale, Γ.Δτ) / ℑxᶠᵃᵃ(i, j, k, grid, Γ.θᴸ)
@inline edge_damping(Γ::UnfoldedDamping, i, j, k, grid, ::Val{:y}) = κʸ(i, j, k, grid, Γ.scale, Γ.Δτ) / ℑyᵃᶠᵃ(i, j, k, grid, Γ.θᴸ)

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

expire_linearization_folds!(config::FusedHorizontalStep) = expire_linearization_folds!(config, config.storage)
expire_linearization_folds!(config, ::Nothing) = nothing
expire_linearization_folds!(config, storage) = (storage.damping.current = false; nothing)

fused_stage_tendency(d) = substep_cache(d, Val(:predictor))
fused_stage_damping(d) = substep_cache(d, Val(:old))

# Store what the column kernel takes as constant over the stage that is about to start. Called
# once per stage, after the slow tendencies and the stage pressure gradient are final. A driver
# that changes them, or that calls `acoustic_substep!` on its own, calls this first. The damping
# coefficient is stored again only after `refresh_linearization_basic_state!`; a driver that
# changes θᴸ by other means, or writes to the force cache of the old pressure state, calls
# `expire_linearization_folds!` first.
prepare_fused_horizontal_step!(launch, substepper, model, Δτ) = nothing

function prepare_fused_horizontal_step!(config::FusedHorizontalStep, substepper, model, Δτ)
    grid = model.grid
    d = model.dynamics
    fused_step_applies(config, d) && fused_step_columns(config, grid) || return nothing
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
##### The step
#####

function fused_tendency(config, d, substepper, model)
    config.stage_folds.tendency && return fused_stage_tendency(d)
    Gⁿ = model.timestepper.Gⁿ
    ∇pᴸ = substepper.stage_pressure_gradient
    return (x = (Gⁿ = Gⁿ.ρu, ∇pᴸ = ∇pᴸ.x), y = (Gⁿ = Gⁿ.ρv, ∇pᴸ = ∇pᴸ.y))
end

fused_damping(::Nothing, config, d, substepper, grid, Δτ) = nothing

function fused_damping(damping, config, d, substepper, grid, Δτ)
    ρθ′ˢ⁻ = substepper.previous_density_potential_temperature_perturbation
    if config.stage_folds.damping
        ΓΔτ = fused_stage_damping(d)
        Δτ⁻¹ = 1 / Δτ
        return (; ρθ′ˢ⁻, Γ = (x = (ΓΔτ = ΓΔτ.x, Δτ⁻¹ = Δτ⁻¹), y = (ΓΔτ = ΓΔτ.y, Δτ⁻¹ = Δτ⁻¹)))
    end
    x_scale, y_scale = horizontal_damping_scales(damping, grid, d)
    θᴸ = substepper.linearization_potential_temperature
    return (; ρθ′ˢ⁻, Γ = (x = (scale = x_scale, θᴸ = θᴸ, Δτ = Δτ), y = (scale = y_scale, θᴸ = θᴸ, Δτ = Δτ)))
end

fused_step_applies(config, d) = d isa AdjointPressureFluxDynamics && substep_ordering(d) isa CartesianVerticalMomentum

function fused_horizontal_step!(config::FusedHorizontalStep, damping, substepper, model, Δτ, Δτᵐ)
    fused_step_applies(config, model.dynamics) || return false
    fused_horizontal_step!(Val(fused_step_columns(config, model.grid)), config, damping, substepper, model, Δτ, Δτᵐ)
    return true
end

function fused_horizontal_step!(::Val{false}, config, damping, substepper, model, Δτ, Δτᵐ)
    grid = model.grid
    Gⁿ = model.timestepper.Gⁿ
    ρu′, ρv′ = substepper.momentum_perturbation.u, substepper.momentum_perturbation.v
    ρθ′ = substepper.density_potential_temperature_perturbation
    Cᴸ = substepper.linearization_pressure_coefficient
    F = (stage = substepper.stage_pressure_gradient, ground = cache_ground_forces!(grid, model.dynamics, substepper, substep_cache(model.dynamics, Val(:old))))

    if isnothing(damping)
        launch_horizontal_step!(config.launch, grid, _explicit_horizontal_step!,
                                ρu′, ρv′, grid, model.dynamics, Δτᵐ, ρθ′, Cᴸ, Gⁿ.ρu, Gⁿ.ρv, F)
    else
        x_scale, y_scale = horizontal_damping_scales(damping, grid, model.dynamics)
        launch_horizontal_step!(config.launch, grid, _damped_explicit_horizontal_step!,
                                ρu′, ρv′, grid, model.dynamics, Δτ, Δτᵐ, ρθ′, Cᴸ, Gⁿ.ρu, Gⁿ.ρv,
                                substepper.previous_density_potential_temperature_perturbation,
                                substepper.linearization_potential_temperature, x_scale, y_scale, F)
    end

    return nothing
end

function fused_horizontal_step!(::Val{true}, config, damping, substepper, model, Δτ, Δτᵐ)
    grid = model.grid
    d = model.dynamics
    Nx, Ny, _ = size(grid)
    ground = cache_ground_forces!(grid, d, substepper, config.storage.ground)
    configured_launch!(architecture(grid), _column_horizontal_step!, min.(config.column_workgroup, (Nx, Ny)), (Nx, Ny),
                       config.maximum_registers,
                       substepper.momentum_perturbation.u, substepper.momentum_perturbation.v, grid, d, Δτᵐ,
                       substepper.density_potential_temperature_perturbation,
                       substepper.linearization_pressure_coefficient,
                       fused_tendency(config, d, substepper, model), ground,
                       fused_damping(damping, config, d, substepper, grid, Δτ))
    return nothing
end

#####
##### Storage of the column kernel, allocated with the substepper: two planes for the projected
##### force of the bottom level, and the state of the damping fold
#####

materialize_horizontal_launch(launch, grid, dynamics) = launch

# The planes are allocated only where the column kernel takes the step: for `AdjointPressureFlux`
# with `CartesianVerticalMomentum` on a grid the kernel supports.
function materialize_horizontal_launch(config::FusedHorizontalStep, grid, dynamics)
    needed = fused_step_applies(config, dynamics) && !isnothing(config.column_workgroup) && column_kernel_grid(grid)
    needed || return config
    storage = (; ground = (x = Field{Face, Center, Nothing}(grid), y = Field{Center, Face, Nothing}(grid)),
                 damping = LinearizationFold(false))
    return FusedHorizontalStep(config.launch, config.column_workgroup, config.maximum_registers, config.stage_folds, storage)
end
