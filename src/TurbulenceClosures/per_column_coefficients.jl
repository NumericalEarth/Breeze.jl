using Breeze.SingleColumnMode: SingleColumnGrid

"""
$(TYPEDEF)

The values of one scalar of a closure in each column of a column ensemble, an `(Nx, Ny)` array.
Built by [`per_column_closure`](@ref); a kernel reads the value of column `(i, j)` through
`getclosure(i, j, closure)`.
"""
struct PerColumnCoefficient{A}
    values :: A
end

Adapt.@adapt_structure PerColumnCoefficient

coefficient_float_type(::Type{<:PerColumnCoefficient{A}}) where A = eltype(A)

Base.summary(c::PerColumnCoefficient) = string("PerColumnCoefficient of ", summary(c.values))
Base.show(io::IO, c::PerColumnCoefficient) = print(io, summary(c))

struct ColumnSelection{I, J}
    i :: I
    j :: J
end

@inline Adapt.adapt_structure(column::ColumnSelection, c::PerColumnCoefficient) = @inbounds c.values[column.i, column.j]

@inline column_closure(i, j, closure) = adapt(ColumnSelection(i, j), closure)

@inline Oceananigans.TurbulenceClosures.getclosure(i, j, closure::TKEBasedTurbulenceClosure) = column_closure(i, j, closure)

#####
##### Construction from an array of closures, and the in-place update
#####

struct ScalarCollection{V}
    scalars :: V
end

Adapt.adapt_storage(collection::ScalarCollection, x::AbstractFloat) = (push!(collection.scalars, x); x)

struct ScalarReplacement{V}
    arrays :: V
    count :: Base.RefValue{Int}
end

function Adapt.adapt_storage(replacement::ScalarReplacement, x::AbstractFloat)
    n = replacement.count[] += 1
    return PerColumnCoefficient(replacement.arrays[n])
end

struct PerColumnCoefficientCollection{V}
    coefficients :: V
end

function Adapt.adapt_structure(collection::PerColumnCoefficientCollection, c::PerColumnCoefficient)
    push!(collection.coefficients, c)
    return c
end

function closure_scalars_in_adapt_order(closure)
    scalars = AbstractFloat[]
    adapt(ScalarCollection(scalars), closure)
    return scalars
end

function per_column_coefficients(closure)
    coefficients = PerColumnCoefficient[]
    adapt(PerColumnCoefficientCollection(coefficients), closure)
    return coefficients
end

# Per-column arrays have no halo cells. Check again when a closure is reused on another grid.
function validate_column_grid(grid, values)
    grid isa SingleColumnGrid || throw(ArgumentError("Per-column coefficients require a grid with topology (Flat, Flat, Bounded)."))
    columns = (size(grid, 1), size(grid, 2))
    size(values) == columns || throw(ArgumentError("Got $(size(values)) coefficients for $columns columns."))
    return nothing
end

function validate_closure_grid(grid, closure)
    validate_coefficient_grid(grid, closure.minimum_tke)
    validate_distribution_grid(grid, closure.subgrid_distribution)
    return nothing
end

validate_coefficient_grid(grid, coefficient) = nothing
validate_coefficient_grid(grid, coefficient::PerColumnCoefficient) = validate_column_grid(grid, coefficient.values)

# The moments of a face beside an immersed cell would read its temperature, which is zero
validate_distribution_grid(grid, distribution) = nothing
validate_distribution_grid(grid::ImmersedBoundaryGrid, ::Nothing) = nothing
validate_distribution_grid(grid::ImmersedBoundaryGrid, distribution) =
    throw(ArgumentError("A turbulence closure with a subgrid_distribution, such as SimplifiedHigherOrderClosure, does not " *
                        "support an ImmersedBoundaryGrid. Use a terrain-following grid for topography."))

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return one closure that holds, in each of its floating-point scalars, the value of that scalar in
each closure of `closures`, an `(Nx, Ny)` array of closures of one type for the `Nx × Ny` columns
of the column ensemble `grid` with topology `(Flat, Flat, Bounded)`. Each scalar becomes a [`PerColumnCoefficient`](@ref) on the
architecture of `grid`, and column `(i, j)` of a model with this closure integrates `closures[i, j]`.
"""
function per_column_closure(grid, closures::AbstractMatrix)
    Nx, Ny = size(grid, 1), size(grid, 2)
    validate_column_grid(grid, closures)
    allequal(map(typeof, closures)) ||
        throw(ArgumentError("per_column_closure: the closures must have one type, but they have $(unique(map(typeof, closures)))"))

    scalars = map(closure_scalars_in_adapt_order, closures)
    template = first(closures)
    arrays = [map(column_scalars -> column_scalars[n], scalars) for n in eachindex(first(scalars))]
    arrays = map(values -> convert(Matrix{typeof(first(values))}, values), arrays)
    closure = adapt(ScalarReplacement(arrays, Ref(0)), template)

    for j in 1:Ny, i in 1:Nx
        column_closure(i, j, closure) === closures[i, j] ||
            throw(ArgumentError("per_column_closure: column ($i, $j) does not recover its closure; " *
                                "the closures differ in something other than their floating-point scalars"))
    end

    arch = Oceananigans.Architectures.architecture(grid)
    return adapt(ArchitectureTransfer(arch), closure)
end

struct ArchitectureTransfer{A}
    architecture :: A
end

Adapt.adapt_structure(transfer::ArchitectureTransfer, c::PerColumnCoefficient) =
    PerColumnCoefficient(on_architecture(transfer.architecture, c.values))

# Compare the closure structure without reading coefficient arrays on the device.
struct ColumnTemplate end

Adapt.adapt_structure(::ColumnTemplate, c::PerColumnCoefficient) = zero(eltype(c.values))
Adapt.adapt_storage(::ColumnTemplate, x::AbstractFloat) = zero(x)

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Write into the [`PerColumnCoefficient`](@ref)s of `closure`, built by [`per_column_closure`](@ref),
the scalars of `closures`, an array of closures of the type and size it was built from. The arrays
are written in place, so a model, or a compiled time step, that holds `closure` uses the new values.
"""
function set_per_column_coefficients!(closure, closures::AbstractMatrix)
    coefficients = per_column_coefficients(closure)
    isempty(coefficients) &&
        throw(ArgumentError("set_per_column_coefficients!: the closure has no PerColumnCoefficient; build it with per_column_closure"))
    size(closures) == size(first(coefficients).values) ||
        throw(ArgumentError("set_per_column_coefficients!: $(size(closures)) closures for $(size(first(coefficients).values)) columns"))
    template = adapt(ColumnTemplate(), closure)
    all(c -> adapt(ColumnTemplate(), c) === template, closures) ||
        throw(ArgumentError("Only floating-point coefficient values may change. Rebuild the ensemble with per_column_closure."))
    scalars = map(closure_scalars_in_adapt_order, closures)

    for (n, coefficient) in enumerate(coefficients)
        values = map(column_scalars -> column_scalars[n], scalars)
        copyto!(coefficient.values, convert(Matrix{eltype(coefficient.values)}, values))
    end
    return closure
end
