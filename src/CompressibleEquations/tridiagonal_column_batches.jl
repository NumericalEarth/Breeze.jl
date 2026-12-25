#####
##### Several fields per column thread for `BatchedTridiagonalSolver` systems
#####
##### The per-stage implicit steps solve several fields, each with its own coefficient arguments, with
##### one column thread sweeping all of them (`solve_tridiagonal_columns_in_place!`): the Thomas
##### recurrence makes level k depend on level k ∓ 1, so a column sweep's run time is the length of
##### that dependency chain, and interleaving several independent chains hides it. Each level's
##### coefficients are evaluated one level ahead of their use. The arithmetic follows
##### `Oceananigans.Solvers`' sweep operation for operation, so results are bitwise identical.
#####
##### TODO: move upstream as an option of `BatchedTridiagonalSolver` that solves a tuple of fields per
##### thread, each with its own coefficient arguments and `t` scratch, with the arguments they have in
##### common passed once.
#####

using Oceananigans.Solvers: BatchedTridiagonalSolver, get_coefficient, masked_multiply
using Oceananigans.Architectures: architecture as architecture_of
using Oceananigans.Grids: ZDirection

# Solve the z-direction tridiagonal systems of `solver` for the tuple of fields `ϕ` in one kernel
# sweeping all of them per column thread; `ϕ[n]` is the right-hand side on entry and the solution on
# return, bitwise as `solve!(ϕ[n], solver, ϕ[n], args...)` would leave it. The coefficient
# arguments of system `n` are `arguments(shared, specific[n], ϕ[n])`: `shared` is passed to the
# kernel once so its argument size does not grow with every field (GPU kernels cap it).
#
# The right-hand side of level k is `right_hand_side(i, j, k, grid, ϕ[n], shared, specific[n])`, by
# default the value `ϕ[n]` holds. It may read levels k - 1 to k + 1 of `ϕ[n]`: the sweep evaluates it
# before it writes any of them.
function solve_tridiagonal_columns_in_place!(ϕ::Tuple, solver::BatchedTridiagonalSolver, scratch::Tuple,
                                             arguments, shared, specific::Tuple,
                                             right_hand_side = stored_right_hand_side)
    grid = solver.grid
    t = ntuple(n -> scratch[n], length(ϕ))
    launch!(architecture_of(grid), grid, :xy, _solve_tridiagonal_columns_in_place_z!, ϕ, t,
            solver.a, solver.b, solver.c, grid, solver.parameters, arguments, shared, specific,
            right_hand_side, ZDirection())
    return nothing
end

@inline stored_right_hand_side(i, j, k, grid, ϕ, shared, specific) = @inbounds ϕ[i, j, k]

@kernel function _solve_tridiagonal_columns_in_place_z!(ϕ, t, sa, sb, sc, grid, p, arguments, shared, specific,
                                                        right_hand_side, direction)
    i, j = @index(Global, NTuple)
    Nz = size(grid, 3)

    # (βᵏ, ϕ⁻) of each field: the pivot and the solution of the level just solved
    pivots = first_rows(i, j, ϕ, sb, grid, p, arguments, shared, specific, right_hand_side, direction)
    # The rows of level k are loaded during level k - 1, before that level's stores.
    ahead = load_rows(i, j, min(2, Nz), ϕ, sa, sb, sc, grid, p, arguments, shared, specific, right_hand_side, direction)
    store_first_rows!(i, j, ϕ, pivots)

    for k = 2:Nz
        rows = ahead
        ahead = load_rows(i, j, min(k + 1, Nz), ϕ, sa, sb, sc, grid, p, arguments, shared, specific, right_hand_side, direction)
        pivots = eliminate_rows!(i, j, k, ϕ, t, pivots, rows)
    end

    solutions = last_solutions(pivots)
    for k = Nz-1:-1:1
        solutions = substitute_rows!(i, j, k, ϕ, t, solutions)
    end
end

# Row 1 of each system, stored once row 2 is loaded.
@inline first_rows(i, j, ::Tuple{}, sb, grid, p, arguments, shared, ::Tuple{}, right_hand_side, direction) = ()

@inline function first_rows(i, j, ϕ::Tuple, sb, grid, p, arguments, shared, specific::Tuple, right_hand_side, direction)
    ϕ₁ = first(ϕ)
    args = arguments(shared, first(specific), ϕ₁)
    β¹ = get_coefficient(i, j, 1, grid, sb, p, direction, args...)
    f¹ = right_hand_side(i, j, 1, grid, ϕ₁, shared, first(specific))
    ϕ⁻ = convert(eltype(ϕ₁), f¹ / β¹)
    return ((β¹, ϕ⁻), first_rows(i, j, Base.tail(ϕ), sb, grid, p, arguments, shared, Base.tail(specific),
                                 right_hand_side, direction)...)
end

@inline store_first_rows!(i, j, ::Tuple{}, ::Tuple{}) = nothing

@inline function store_first_rows!(i, j, ϕ::Tuple, pivots::Tuple)
    @inbounds first(ϕ)[i, j, 1] = last(first(pivots))
    return store_first_rows!(i, j, Base.tail(ϕ), Base.tail(pivots))
end

# (cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ) of row k of each system: every load of the level, before any of its stores.
@inline load_rows(i, j, k, ::Tuple{}, sa, sb, sc, grid, p, arguments, shared, ::Tuple{}, right_hand_side, direction) = ()

@inline function load_rows(i, j, k, ϕ::Tuple, sa, sb, sc, grid, p, arguments, shared, specific::Tuple,
                           right_hand_side, direction)
    ϕ₁ = first(ϕ)
    args = arguments(shared, first(specific), ϕ₁)
    cᵏ⁻¹ = get_coefficient(i, j, k-1, grid, sc, p, direction, args...)
    bᵏ   = get_coefficient(i, j, k,   grid, sb, p, direction, args...)
    aᵏ⁻¹ = get_coefficient(i, j, k-1, grid, sa, p, direction, args...)
    fᵏ   = right_hand_side(i, j, k, grid, ϕ₁, shared, first(specific))
    return ((cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ),
            load_rows(i, j, k, Base.tail(ϕ), sa, sb, sc, grid, p, arguments, shared, Base.tail(specific),
                      right_hand_side, direction)...)
end

# Forward elimination of row k of each system, as in `_solve_tridiagonal_in_place_z!`.
@inline eliminate_rows!(i, j, k, ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ()

@inline function eliminate_rows!(i, j, k, ϕ::Tuple, t::Tuple, pivots::Tuple, rows::Tuple)
    ϕ₁ = first(ϕ)
    t₁ = first(t)
    FT = eltype(ϕ₁)
    βᵏ⁻¹, ϕ⁻ = first(pivots)
    cᵏ⁻¹, bᵏ, aᵏ⁻¹, fᵏ = first(rows)
    tᵏ = convert(eltype(t₁), cᵏ⁻¹ / βᵏ⁻¹)
    βᵏ = bᵏ - masked_multiply(aᵏ⁻¹, tᵏ)
    # As in Oceananigans: elide the update where the system is not diagonally dominant.
    definitely_diagonally_dominant = abs(βᵏ) > 10 * eps(FT)
    ϕ★ = (fᵏ - masked_multiply(aᵏ⁻¹, ϕ⁻)) / βᵏ
    ϕᵏ = convert(FT, ifelse(definitely_diagonally_dominant, ϕ★, fᵏ))
    @inbounds t₁[i, j, k] = tᵏ
    @inbounds ϕ₁[i, j, k] = ϕᵏ
    return ((βᵏ, ϕᵏ), eliminate_rows!(i, j, k, Base.tail(ϕ), Base.tail(t), Base.tail(pivots), Base.tail(rows))...)
end

@inline last_solutions(::Tuple{}) = ()
@inline last_solutions(pivots::Tuple) = (last(first(pivots)), last_solutions(Base.tail(pivots))...)

# Back substitution of row k of each system, carrying the solution of row k + 1.
@inline substitute_rows!(i, j, k, ::Tuple{}, ::Tuple{}, ::Tuple{}) = ()

@inline function substitute_rows!(i, j, k, ϕ::Tuple, t::Tuple, solutions::Tuple)
    ϕ₁ = first(ϕ)
    t₁ = first(t)
    ϕᵏ = @inbounds convert(eltype(ϕ₁), ϕ₁[i, j, k] - masked_multiply(t₁[i, j, k+1], first(solutions)))
    @inbounds ϕ₁[i, j, k] = ϕᵏ
    return (ϕᵏ, substitute_rows!(i, j, k, Base.tail(ϕ), Base.tail(t), Base.tail(solutions))...)
end
