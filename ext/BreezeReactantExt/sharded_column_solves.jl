using Breeze.CompressibleEquations: CompressibleEquations
using Oceananigans: ReactantState
using Oceananigans.DistributedComputations: Distributed

# On a grid split between devices, the vertically implicit steps solve one field after the other with Oceananigans'
# solver, which evaluates the coefficients of all levels before its sweep. A kernel that evaluates them level by level
# exchanges columns between the devices once for each level.
CompressibleEquations.fields_per_column_sweep(::Distributed{<:ReactantState}) = 1
