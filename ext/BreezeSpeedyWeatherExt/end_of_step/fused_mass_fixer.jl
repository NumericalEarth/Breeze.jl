#####
##### The global mass fixer of the projection on the device
#####
##### `restore_global_masses!` (projection.jl) reads, for every density that the dry air carries, its global
##### mass before and after the projection, whether it is uniform per unit of dry air, whether its mass has
##### one clear sign and, for the additive correction, the global dry mass: each a sum or an extremum on the
##### host, and each a wait for the device. Here the same quantities are reduced on the device, all the
##### densities together: one reduction of the state before the projection, one of the state after it,
##### and the choice of the correction and its application, without reading anything back.
#####
##### The sums are compensated, as `compensated_sum` is: each column is summed in the order of its levels
##### with the same Neumaier step, and the columns are then combined in pairs of (sum, carry). Both are
##### exact to a few units of eps² of the sum of the absolute values, so the sum that each returns, rounded
##### once, is the same unless it lies within that of a midpoint between two floats. The cell masses and
##### ratios are those of `_cell_masses!` and `_cell_dry_masses!`, expression for expression.
#####

# Internal prototyping switch (not public API): `:device`, the fixer of this file; `:host`, the reductions on
# the host of `restore_global_masses!`, the form it replaces (the reference of its tests)
const MASS_FIXER = Ref(:device)

@inline function neumaier(total, carry, a)
    t = total + a
    carry += ifelse(abs(total) ≥ abs(a), (total - t) + a, (a - t) + total)
    return t, carry
end

# Two partial sums with their carries
@inline function combine_sums(s₁, c₁, s₂, c₂)
    t, c = neumaier(s₁, c₁ + c₂, s₂)
    return t, c
end

# The quantities of a density in a column, before the projection: the compensated sums of its cell masses
# and of their absolute values, and the extrema of its ratio to the dry air
@inline function column_before!(P, i, d, grid, ρc, ρqˣ, A, B, pˢ, g, Nz)
    FT = eltype(P)
    s = c = a = e = zero(FT)
    lo = typemax(FT)
    hi = typemin(FT)
    @inbounds for k in 1:Nz
        Δz = Δzᶜᶜᶜ(i, 1, k, grid)
        ρᵈ = layer_pressure_thickness(i, 1, k, A, B, pˢ) / (g * Δz) - water_sum(i, 1, k, ρqˣ)
        m = convert(FT, Azᶜᶜᵃ(i, 1, k, grid) * Δz * ρc[i, 1, k])
        r = convert(FT, ρc[i, 1, k] / ρᵈ)
        s, c = neumaier(s, c, m)
        a, e = neumaier(a, e, abs(m))
        lo = min(lo, r)
        hi = max(hi, r)
    end
    @inbounds begin
        P[i, 1, d] = s
        P[i, 2, d] = c
        P[i, 3, d] = a
        P[i, 4, d] = e
        P[i, 5, d] = lo
        P[i, 6, d] = hi
    end
    return nothing
end

# The compensated sum of the cell masses of a density in a column, after the projection
@inline function column_after!(P, i, d, grid, ρc, ρqˣ, A, B, pˢ, g, Nz)
    FT = eltype(P)
    s = c = zero(FT)
    @inbounds for k in 1:Nz
        m = convert(FT, Azᶜᶜᵃ(i, 1, k, grid) * Δzᶜᶜᶜ(i, 1, k, grid) * ρc[i, 1, k])
        s, c = neumaier(s, c, m)
    end
    @inbounds P[i, 1, d] = s
    @inbounds P[i, 2, d] = c
    return nothing
end

# That of the dry air, after the projection
@inline function column_dry_after!(P, i, d, grid, ρqˣ, A, B, pˢ, g, Nz)
    FT = eltype(P)
    s = c = zero(FT)
    @inbounds for k in 1:Nz
        Δz = Δzᶜᶜᶜ(i, 1, k, grid)
        ρᵈ = layer_pressure_thickness(i, 1, k, A, B, pˢ) / (g * Δz) - water_sum(i, 1, k, ρqˣ)
        m = convert(FT, Azᶜᶜᵃ(i, 1, k, grid) * Δz * ρᵈ)
        s, c = neumaier(s, c, m)
    end
    @inbounds P[i, 1, d] = s
    @inbounds P[i, 2, d] = c
    return nothing
end

@kernel function _mass_fixer_columns_before!(P, grid, densities, ρqˣ, A, B, pˢ, g, Nz)
    i = @index(Global)
    ntuple(d -> column_before!(P, i, d, grid, densities[d], ρqˣ, A, B, pˢ, g, Nz), Val(length(densities)))
end

@kernel function _mass_fixer_columns_after!(P, grid, densities, ρqˣ, A, B, pˢ, g, Nz)
    i = @index(Global)
    D = length(densities)
    ntuple(d -> column_after!(P, i, d, grid, densities[d], ρqˣ, A, B, pˢ, g, Nz), Val(D))
    column_dry_after!(P, i, D + 1, grid, ρqˣ, A, B, pˢ, g, Nz)
end

# The rows of `len` columns combined into one, the columns in order: (sum, carry) pairs, then a minimum and
# a maximum where the row has six entries
@inline load_row(P, i, d, ::Val{2}) = @inbounds (P[i, 1, d], P[i, 2, d])
@inline load_row(P, i, d, ::Val{6}) = @inbounds (P[i, 1, d], P[i, 2, d], P[i, 3, d], P[i, 4, d], P[i, 5, d], P[i, 6, d])

@inline combine_rows(x::NTuple{2}, y::NTuple{2}) = combine_sums(x[1], x[2], y[1], y[2])
@inline combine_rows(x::NTuple{6}, y::NTuple{6}) = (combine_sums(x[1], x[2], y[1], y[2])...,
                                                    combine_sums(x[3], x[4], y[3], y[4])...,
                                                    min(x[5], y[5]), max(x[6], y[6]))

@kernel function _combine_mass_fixer_rows!(Q, P, n, len, nq)
    b, d = @index(Global, NTuple)
    first = (b - 1) * len + 1
    last = min(b * len, n)
    row = load_row(P, first, d, nq)
    for i in first+1:last
        row = combine_rows(row, load_row(P, i, d, nq))
    end
    @inbounds for q in 1:length(row)
        Q[b, q, d] = row[q]
    end
end

# The rows of all the columns, reduced to one in two launches
# (into the workspaces `keys` of the transform `T`, when it keeps them)
function reduce_mass_fixer_rows!(arch, P, nq, T = nothing, keys = (:fixer_blocks, :fixer_sums))
    N, q, D = size(P)
    len = 256
    nb = cld(N, len)
    Q = workspace(T, keys[1], P, eltype(P), nb, q, D)
    launch_transform_kernel!(arch, _combine_mass_fixer_rows!, (nb, D), Q, P, N, len, nq)
    S = workspace(T, keys[2], P, eltype(P), 1, q, D)
    launch_transform_kernel!(arch, _combine_mass_fixer_rows!, (1, D), S, Q, nb, nb, nq)
    return S
end

# The correction of every density, as `restore_global_masses!` chooses it: none (0) for a density uniform
# per unit of dry air or that has kept its mass, the factor M₀ / M (1) for one of clear sign, the share
# (M₀ - M) / Mᵈ of the dry air (2) otherwise
@kernel function _mass_fixer_corrections!(C, S⁰, S, D)
    d = @index(Global)
    FT = eltype(C)
    @inbounds begin
        M⁰ = S⁰[1, 1, d] + S⁰[1, 2, d]
        absolute = S⁰[1, 3, d] + S⁰[1, 4, d]
        lo = S⁰[1, 5, d]
        hi = S⁰[1, 6, d]
        M = S[1, 1, d] + S[1, 2, d]
        Mᵈ = S[1, 1, D+1] + S[1, 2, D+1]
        uniform = hi - lo ≤ 16 * eps(FT) * max(abs(lo), abs(hi))
        dominant = abs(M⁰) ≥ absolute / 2
        if uniform || M == M⁰
            C[1, d] = 0
            C[2, d] = 0
        elseif dominant && !iszero(M) && sign(M) == sign(M⁰)
            C[1, d] = 1
            C[2, d] = M⁰ / M
        else
            C[1, d] = 2
            C[2, d] = (M⁰ - M) / Mᵈ
        end
    end
end

# The factor on the whole of the array, as `parent(ρc) .*= M₀ / M`
@kernel function _scale_mass_fixer_parents!(parents, C)
    I = @index(Global)
    ntuple(Val(length(parents))) do d
        @inbounds C[1, d] == 1 && (parents[d][I] *= C[2, d])
        nothing
    end
end

@kernel function _add_mass_fixer_dry_air_shares!(densities, grid, C, ρqˣ, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    @inbounds begin
        Δz = Δzᶜᶜᶜ(i, j, k, grid)
        ρᵈ = layer_pressure_thickness(i, j, k, A, B, pˢ) / (g * Δz) - water_sum(i, j, k, ρqˣ)
        ntuple(Val(length(densities))) do d
            C[1, d] == 2 && (densities[d][i, j, k] += C[2, d] * ρᵈ)
            nothing
        end
    end
end

# The transform whose workspaces the device fixer uses (none: it allocates its arrays)
fixer_transform(dynamics) = operator_transform(dynamics.horizontal_operator)
operator_transform(op::BatchedOperator) = op.transform
operator_transform(op) = nothing

# What the device fixer reads of the state before the projection, for `device_restore_global_masses!`
function device_mass_fixer_before(grid, densities, water, dynamics, g)
    arch = grid.architecture
    N, _, Nz = size(grid)
    D = length(densities)
    T = fixer_transform(dynamics)
    P = workspace(T, :fixer_rows_before, parent(first(densities)), eltype(grid), N, 6, D)
    launch_transform_kernel!(arch, _mass_fixer_columns_before!, N, P, grid, densities, water,
                             dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient,
                             dynamics.surface_pressure, g, Nz)
    return reduce_mass_fixer_rows!(arch, P, Val(6), T, (:fixer_blocks_before, :fixer_sums_before))
end

function device_restore_global_masses!(grid, densities, S⁰, water, dynamics, g)
    arch = grid.architecture
    N, _, Nz = size(grid)
    D = length(densities)
    A, B, pˢ = dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure
    T = fixer_transform(dynamics)
    P = workspace(T, :fixer_rows_after, S⁰, eltype(S⁰), N, 2, D + 1)
    launch_transform_kernel!(arch, _mass_fixer_columns_after!, N, P, grid, densities, water, A, B, pˢ, g, Nz)
    S = reduce_mass_fixer_rows!(arch, P, Val(2), T, (:fixer_blocks_after, :fixer_sums_after))
    C = workspace(T, :fixer_corrections, S⁰, eltype(S⁰), 2, D)
    launch_transform_kernel!(arch, _mass_fixer_corrections!, D, C, S⁰, S, D)

    parents = map(parent, densities)
    n = length(first(parents))
    all(p -> length(p) == n, parents) || throw(ArgumentError("the densities of the mass fixer differ in size"))
    launch_transform_kernel!(arch, _scale_mass_fixer_parents!, n, parents, C)
    launch!(arch, grid, :xyz, _add_mass_fixer_dry_air_shares!, densities, grid, C, water, A, B, pˢ, g)
    return nothing
end

# The fixer of the projection, in the form `MASS_FIXER` selects: what it reads of the state before the
# projection, then the restoration after it
function global_mass_fixer_before(grid, densities, m, r, water, dynamics, g)
    MASS_FIXER[] === :device && return device_mass_fixer_before(grid, densities, water, dynamics, g)
    M₀ = map(ρc -> global_mass!(m, r, grid, ρc, water, dynamics, g), densities)
    skip = map(ρc -> (global_mass!(m, r, grid, ρc, water, dynamics, g); uniform_ratio(r)), densities)
    dominant = map((ρc, M) -> (global_mass!(m, r, grid, ρc, water, dynamics, g); dominant_sign(M, m)), densities, M₀)
    return (M₀, skip, dominant)
end

restore_global_masses!(m, r, grid, densities, before::AbstractArray, water, dynamics, g) =
    device_restore_global_masses!(grid, densities, before, water, dynamics, g)

restore_global_masses!(m, r, grid, densities, (M₀, skip, dominant)::Tuple, water, dynamics, g) =
    restore_global_masses!(m, r, grid, densities, M₀, skip, dominant, water, dynamics, g)

#####
##### What the dry air carries through the fill of the water, on the device
#####
##### `carry_with_dry_air!` (water_fill.jl) sums, for every density, the mass that the dry air leaving the
##### cells takes and the mass of that dry air, on the host. Here both are compensated sums of all the
##### densities together on the device, and the densities take what the dry air brings in one launch.
##### The sums of the host are not compensated: the mean ratio differs from theirs in its last bits.
#####

# Internal prototyping switch (not public API): `:device`, or `:host` (`carry_with_dry_air!`)
const DRY_AIR_CARRY = Ref(:device)

@inline function taken_with_dry_air(i, j, k, grid, ρc, ρqˣ, total⁻, A, B, pˢ, g)
    @inbounds begin
        V = cell_volume(i, j, k, grid)
        δ = water_sum(i, j, k, ρqˣ) - total⁻[i, k]
        ρᵈ = layer_pressure_thickness(i, j, k, A, B, pˢ) / (g * Δzᶜᶜᶜ(i, j, k, grid)) - total⁻[i, k]
        lost = δ > 0
        return ifelse(lost, V * δ * ρc[i, j, k] / ρᵈ, zero(δ)), ifelse(lost, V * δ, zero(δ)), δ, V
    end
end

@inline function column_taken!(P, i, d, grid, ρc, ρqˣ, total⁻, A, B, pˢ, g, Nz)
    FT = eltype(P)
    s = c = zero(FT)
    for k in 1:Nz
        taken, _, _, _ = taken_with_dry_air(i, 1, k, grid, ρc, ρqˣ, total⁻, A, B, pˢ, g)
        s, c = neumaier(s, c, convert(FT, taken))
    end
    @inbounds P[i, 1, d] = s
    @inbounds P[i, 2, d] = c
    return nothing
end

@inline function column_moved!(P, i, d, grid, ρc, ρqˣ, total⁻, A, B, pˢ, g, Nz)
    FT = eltype(P)
    s = c = zero(FT)
    for k in 1:Nz
        _, dry, _, _ = taken_with_dry_air(i, 1, k, grid, ρc, ρqˣ, total⁻, A, B, pˢ, g)
        s, c = neumaier(s, c, convert(FT, dry))
    end
    @inbounds P[i, 1, d] = s
    @inbounds P[i, 2, d] = c
    return nothing
end

@kernel function _dry_air_carry_columns!(P, grid, densities, ρqˣ, total⁻, A, B, pˢ, g, Nz)
    i = @index(Global)
    D = length(densities)
    ntuple(d -> column_taken!(P, i, d, grid, densities[d], ρqˣ, total⁻, A, B, pˢ, g, Nz), Val(D))
    column_moved!(P, i, D + 1, grid, densities[1], ρqˣ, total⁻, A, B, pˢ, g, Nz)
end

# As `_carry_with_dry_air!`, with the mass taken from the cell and the mean ratio of the dry air that moved
@kernel function _carry_all_with_dry_air!(densities, grid, ρqˣ, total⁻, S, A, B, pˢ, g)
    i, j, k = @index(Global, NTuple)
    D = length(densities)
    FT = eltype(S)
    @inbounds begin
        moved = S[1, 1, D+1] + S[1, 2, D+1]
        ntuple(Val(D)) do d
            ρc = densities[d]
            taken, _, δ, V = taken_with_dry_air(i, j, k, grid, ρc, ρqˣ, total⁻, A, B, pˢ, g)
            mean = convert(FT, (S[1, 1, d] + S[1, 2, d]) / moved)
            moved > 0 && (ρc[i, j, k] += ifelse(δ > 0, - convert(FT, taken) / V, ifelse(δ < 0, - mean * δ, zero(δ))))
            nothing
        end
    end
end

function device_carry_with_dry_air!(model, densities, water, total⁻)
    grid = model.grid
    arch = grid.architecture
    dynamics = model.dynamics
    g = model.thermodynamic_constants.gravitational_acceleration
    A, B, pˢ = dynamics.pressure_coefficient, dynamics.surface_pressure_coefficient, dynamics.surface_pressure
    N, _, Nz = size(grid)
    D = length(densities)
    T = fixer_transform(dynamics)
    P = workspace(T, :carry_rows, parent(first(densities)), eltype(grid), N, 2, D + 1)
    launch_transform_kernel!(arch, _dry_air_carry_columns!, N, P, grid, densities, water, total⁻, A, B, pˢ, g, Nz)
    S = reduce_mass_fixer_rows!(arch, P, Val(2), T, (:carry_blocks, :carry_sums))
    launch!(arch, grid, :xyz, _carry_all_with_dry_air!, densities, grid, water, total⁻, S, A, B, pˢ, g)
    return nothing
end
