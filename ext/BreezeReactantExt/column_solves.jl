using Breeze.CompressibleEquations: CompressibleEquations
using Oceananigans.Solvers: BatchedTridiagonalSolver, solve!
using Reactant: TracedRArray

const TracedTridiagonalSolver = BatchedTridiagonalSolver{<:Any, <:Any, <:Any, <:TracedRArray}

# One field at a time: under tracing, `solve!` sweeps whole slabs of levels in a `while` loop
function CompressibleEquations.solve_tridiagonal_columns_in_place!(ϕ::Tuple, solver::TracedTridiagonalSolver, scratch::Tuple,
                                                                   arguments, shared, specific::Tuple)
    for (ϕⁿ, columnⁿ) in zip(ϕ, specific)
        solve!(ϕⁿ, solver, ϕⁿ, arguments(shared, columnⁿ, ϕⁿ)...)
    end
    return nothing
end
