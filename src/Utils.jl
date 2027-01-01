"""
Small, scheme-independent helpers shared across Breeze: property sums, guarded arithmetic, the
Chebyshev–Gauss quadrature used to tabulate size-distribution integrals, and the
`@adapt_architecture` and `@regional` macros that generate architecture-transfer and
multi-region access methods for container structs.
"""
module Utils

export sum_properties,
       safe_divide,
       hypotenuse,
       divide,
       @withmath,
       AbstractArithmetic,
       IEEEArithmetic,
       ApproximateDivision,
       chebyshev_gauss_nodes_weights,
       transform_to_diameter,
       jacobian_diameter_transform,
       @adapt_architecture,
       @regional

using Adapt: Adapt
using DocStringExtensions: DocStringExtensions
using KernelAbstractions.NDIteration: StaticSize
using Oceananigans: Oceananigans
using Oceananigans.Advection: Advection, AbstractAdvectionScheme, Centered, UpwindBiased, WENO, MinmodExtrapolation,
                              LinearExtrapolation, ContinuedExtrapolation, BottomExtrapolation
using Oceananigans.Architectures: CPU, GPU, architecture, child_architecture, convert_to_device, device, on_architecture
using Oceananigans.Grids: AbstractUnderlyingGrid, Center, Face, Periodic, Flat, TwoSided, Closed, Open, topology
using Oceananigans.Utils: KernelParameters, configure_kernel, launch!, getregion, _getregion

#####
##### Docstring signatures
#####

# `DocStringExtensions.TYPEDSIGNATURES` with the default values of positional and keyword
# arguments shown, as in `f(x, n::Int64=3; Δt=0.001)`. Breeze docstrings use it in place of
# `TYPEDSIGNATURES`.
#
# Showing default values requires DocStringExtensions v0.10, where `TypedMethodSignatures` has
# keyword arguments. In v0.9 it is an empty struct, so `hasmethod` tells the two versions apart
# and v0.9 falls back to `TYPEDSIGNATURES` (as in SpeedyWeather/SpeedyWeather.jl#1398 and
# CliMA/Oceananigans.jl#6490).
const TYPEDSIGNATURES_WITH_DEFAULTS =
    if hasmethod(DocStringExtensions.TypedMethodSignatures, Tuple{}, (:defaults,))
        DocStringExtensions.TypedMethodSignatures(defaults = true)
    else
        DocStringExtensions.TYPEDSIGNATURES
    end

# `TYPEDSIGNATURES_WITH_DEFAULTS` without the inferred return type, for methods whose return
# type is too long to be worth printing, such as a `Union` of deeply parametrized types.
# DocStringExtensions v0.9 cannot omit the return type and falls back to `TYPEDSIGNATURES`.
const TYPEDSIGNATURES_WITH_DEFAULTS_NO_RETURN =
    if hasmethod(DocStringExtensions.TypedMethodSignatures, Tuple{}, (:defaults, :returns))
        DocStringExtensions.TypedMethodSignatures(defaults = true, returns = false)
    else
        DocStringExtensions.TYPEDSIGNATURES
    end

#####
##### Sums of selected properties
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return the sum of the properties of `object` selected by the nonempty tuple `names`.
Properties may be scalars, fields, or other values supporting `+`.

A single selected property is returned unchanged. No scalar zero is added, so the
sum also supports lazy field expressions. Callers handle empty selections.

```jldoctest
using Breeze.Utils: sum_properties
sum_properties((a=1, b=2, c=4), (:a, :c))

# output
5
```
"""
@inline sum_properties(object, names::Tuple{Symbol}) = getproperty(object, first(names))

@inline function sum_properties(object, names::Tuple{Symbol, Vararg})
    value = getproperty(object, first(names))
    return value + sum_properties(object, Base.tail(names))
end

#####
##### Kernel arithmetic
#####

"""
$(DocStringExtensions.TYPEDEF)

Supertype of the arithmetic options of kernels: [`IEEEArithmetic`](@ref),
[`ApproximateDivision`](@ref), and the fast-math mode of the P3 microphysics.
"""
abstract type AbstractArithmetic end

"""
$(DocStringExtensions.TYPEDEF)

IEEE-compliant arithmetic: every operation is correctly rounded. The default wherever a kernel
takes an `arithmetic` option.
"""
struct IEEEArithmetic <: AbstractArithmetic end

"""
$(DocStringExtensions.TYPEDEF)

Evaluate Float32 divisions with the GPU's approximate division and leave every other operation
IEEE-compliant. On CUDA GPUs a correctly rounded Float32 division costs about twelve times as
much as the approximate one, which is a reciprocal followed by a correction and has a relative
error of at most 1.4 × 10⁻⁷ (correct rounding gives 6 × 10⁻⁸). Zero, infinite and not-a-number
operands give the same results as IEEE division. Float64 divisions, and all divisions on CPUs,
remain IEEE-compliant.

It acts where code divides with [`divide`](@ref) or [`@withmath`](@ref): in the P3 microphysics kernels, selected with
`PredictedParticlePropertiesMicrophysics(arithmetic = ApproximateDivision())`.
"""
struct ApproximateDivision <: AbstractArithmetic end

# TODO: the uses of `@withmath` exist only because the GPU compiler has no option for
# approximate division alone. With the option requested in
# https://github.com/JuliaGPU/CUDA.jl/issues/3783, `ApproximateDivision` would instead choose the
# device a kernel is compiled for, as P3's `FastArithmetic` does, and every
# `@withmath arithmetic x / y` would return to `x / y`.
"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `x / y`, evaluated as `arithmetic` prescribes: the approximate division of the device for
Float32 operands with [`ApproximateDivision`](@ref), and IEEE division otherwise.

```jldoctest
using Breeze.Utils: ApproximateDivision, IEEEArithmetic, divide

divide(IEEEArithmetic(), 1.0, 4.0), divide(ApproximateDivision(), 1.0, 4.0)

# output
(0.25, 0.25)
```
"""
@inline divide(arithmetic, x, y) = x / y

# `afn` permits the approximate division of the target and nothing else: no reassociation and no
# assumption about infinities or not-a-numbers. CPU targets have no approximate division and
# evaluate this as IEEE division.
@inline divide(::ApproximateDivision, x::Float32, y::Float32) =
    Base.llvmcall("%3 = fdiv afn float %0, %1\nret float %3", Float32, Tuple{Float32, Float32}, x, y)

# Integer operands are converted as `/` converts them
@inline divide(arithmetic::ApproximateDivision, x::Float32, y::Integer) = divide(arithmetic, x, Float32(y))
@inline divide(arithmetic::ApproximateDivision, x::Integer, y::Float32) = divide(arithmetic, Float32(x), y)

"""
    @withmath arithmetic expression

Evaluate `expression` with each of its divisions `x / y` written as
[`divide`](@ref)`(arithmetic, x, y)`, so that code that takes an `arithmetic` option reads as
ordinary math. Only the divisions written in `expression` are affected: a function that it calls
divides as that function prescribes. `arithmetic` is a variable or a property, such as
`p3.arithmetic`.

```jldoctest
using Breeze.Utils: @withmath, ApproximateDivision

arithmetic = ApproximateDivision()
@withmath arithmetic (1.0 + 2.0) / max(4.0, 3.0)

# output
0.75
```
"""
macro withmath(arithmetic, expression)
    return esc(divide_with(arithmetic, expression))
end

divide_with(arithmetic, expression) = expression

function divide_with(arithmetic, expression::Expr)
    expression.head === :quote && return expression
    arguments = map(argument -> divide_with(arithmetic, argument), expression.args)
    if expression.head === :call && length(arguments) == 3 && arguments[1] === :/
        return Expr(:call, GlobalRef(@__MODULE__, :divide), arithmetic, arguments[2], arguments[3])
    end
    return Expr(expression.head, arguments...)
end

#####
##### Guarded arithmetic
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `a / b`, or `default` where `b` is exactly zero, divided as `arithmetic` prescribes (see
[`divide`](@ref)). Branch-free, so it is
safe inside GPU kernels.

```jldoctest
using Breeze.Utils: safe_divide
safe_divide(1.0, 0.0, -1.0)

# output
-1.0
```
"""
@inline function safe_divide(a, b, default, arithmetic = IEEEArithmetic())
    # Select both operands before dividing. Selecting the result can leave
    # a division by zero in the reverse pass, even with a zero output seed.
    absent = iszero(b)
    numerator = ifelse(absent, default, a)
    denominator = ifelse(absent, one(b), b)
    return divide(arithmetic, numerator, denominator)
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return ``\\sqrt{a² + b²}`` without overflow or underflow in the squares, as `hypot` does, from the larger
magnitude ``m`` and the ratio ``r ≤ 1`` of the smaller to it, ``m \\sqrt{1 + r²}``. It is written in arithmetic,
`abs`, `max`, `min` and `sqrt`, which Reactant raises to StableHLO in a kernel, rather than with `hypot`, which
the GPU compiler lowers to a library call (`__nv_hypot`) that Reactant cannot raise. Neither branch of its `ifelse`
divides zero by zero or infinity by infinity, so its derivative is finite wherever it is defined, and zero at
``a = b = 0``.

```jldoctest
using Breeze.Utils: hypotenuse
(hypotenuse(3.0, 4.0), hypotenuse(1e300, 1e300) ≈ sqrt(2) * 1e300, hypotenuse(0.0, 0.0), hypotenuse(Inf, Inf))

# output
(5.0, true, 0.0, Inf)
```
"""
@inline function hypotenuse(a, b)
    a⁺ = abs(a)
    b⁺ = abs(b)
    m = max(a⁺, b⁺)
    regular = (m > 0) & (m < Inf)
    r = ifelse(regular, min(a⁺, b⁺), zero(m)) / ifelse(regular, m, one(m))
    return m * sqrt(1 + r * r)
end

#####
##### Chebyshev–Gauss quadrature
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Compute Chebyshev–Gauss quadrature nodes and weights for `n` points.

Returns `(nodes, weights)` for approximating

```math
∫_{-1}^{1} f(x) dx ≈ ∑ᵢ wᵢ f(xᵢ)
```

The nodes cluster near the boundaries, which helps capture rapidly-varying
contributions of size-distribution integrands.

```jldoctest
using Breeze.Utils: chebyshev_gauss_nodes_weights
nodes, weights = chebyshev_gauss_nodes_weights(Float64, 4)
round(sum(weights), digits=4)

# output
2.0523
```
"""
function chebyshev_gauss_nodes_weights(FT::DataType, n::Int)
    nodes = zeros(FT, n)
    weights = zeros(FT, n)

    for i in 1:n
        x = cos(FT((2i - 1) * FT(π) / (2n)))
        nodes[i] = x
        # Chebyshev–Gauss type 1 computes ∫ f(x)/√(1-x²) dx with weight π/n.
        # For regular integrals ∫ f(x) dx, multiply by √(1-x²).
        weights[i] = FT(π) / n * sqrt(1 - x^2)
    end

    return nodes, weights
end

chebyshev_gauss_nodes_weights(n::Int) =
    chebyshev_gauss_nodes_weights(Oceananigans.defaults.FloatType, n)

#####
##### Domain transform from x ∈ [-1, 1] (Chebyshev–Gauss nodes) to D ∈ [0, ∞)
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Map a Chebyshev–Gauss node `x ∈ [-1, 1]` to a particle diameter `D ∈ [0, ∞)`
using `D = (scale/λ) (1+x)/(1-x+ε)`. The default `scale = 10` covers more than
99.99% of an exponential tail with decay length 1/λ.
"""
@inline function transform_to_diameter(x, λ; scale=10)
    FT = typeof(x)
    return FT(scale) / λ * (1 + x) / (1 - x + eps(FT))
end

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Jacobian `dD/dx` of the diameter transform used by [`transform_to_diameter`](@ref).
"""
@inline function jacobian_diameter_transform(x, λ; scale=10)
    FT = typeof(x)
    return FT(scale) / λ * (2 + eps(FT)) / (1 - x + eps(FT))^2
end

#####
##### TEMPORARY: two additions to Oceananigans
#####
##### Remove this section when Oceananigans PR #6928 (https://github.com/CliMA/Oceananigans.jl/pull/6928) and
##### PR #6929 (https://github.com/CliMA/Oceananigans.jl/pull/6929) are released.
#####

# PR #6928: `launch!(arch, grid, workspec, kernel!, args...; workgroup)`
launch_with_workgroup!(::Nothing, arch, grid, workspec, kernel!::K, args::Vararg{Any, N}) where {K, N} =
    launch!(arch, grid, workspec, kernel!, args...)

function launch_with_workgroup!(workgroup, arch, grid, workspec, kernel!::K, args::Vararg{Any, N}) where {K, N}
    grid isa AbstractUnderlyingGrid || return launch!(arch, grid, workspec, kernel!, args...) # it may map active cells
    _, worksize = configure_kernel(arch, grid, workspec, kernel!)
    loop! = kernel!(device(arch), StaticSize(workgroup), worksize)
    length(worksize) > 0 && loop!(convert_to_device(arch, args)...)
    return nothing
end

# PR #6929: `Oceananigans.Advection.WholeStencils`, for kernels launched only where every node of the stencil has data
struct WholeStencils end

const WholeStencilScheme = Union{Centered{<:Any, <:Any, <:Any, WholeStencils},
                                 UpwindBiased{<:Any, <:Any, <:Any, WholeStencils},
                                 WENO{<:Any, <:Any, <:Any, <:Any, <:Any, WholeStencils}}

@inline Advection.every_node_has_data(i, j, k, grid::AbstractUnderlyingGrid, ::WholeStencilScheme, dir, ℓ) = true

#####
##### Launches of the kernels that reconstruct advective fluxes
#####

# These kernels hold many registers, and a GPU then keeps more threads of them at work in blocks of 128 along x
# than in the 16 x 16 blocks that Oceananigans launches.
# `nothing` is Oceananigans' choice.
# TODO: this belongs in Oceananigans' `workgroup_layout`, which does not know the kernel.
advection_workgroup(grid, shape=(128, 1)) = advection_workgroup(child_architecture(architecture(grid)), size(grid), shape)
advection_workgroup(arch, N, shape) = nothing
advection_workgroup(::GPU, N, shape) = N[2] > 1 && all(d -> N[d] ≥ shape[d], eachindex(shape)) ? shape : nothing

# Every stencil of an advection scheme carries the code that extrapolates it beyond a wall, which only the few cells
# next to a wall need. `launch_advection_kernel!` launches `kernel!(a, grid, args...)` over the cells whose stencils
# reach no wall with schemes that take their stencils as they are, and over the shell of other cells as it is.

struct InteriorStencils end

Adapt.adapt_structure(::InteriorStencils, ::Union{MinmodExtrapolation, LinearExtrapolation,
                                                  ContinuedExtrapolation, BottomExtrapolation}) = WholeStencils()

const Walls = TwoSided{<:Union{Closed, Open}, <:Union{Closed, Open}}

# The indices of `range` at which a stencil of buffer B about the nodes at ℓ of N cells reaches no wall. At a cell
# centre the stencils of its two faces span the cells i - B to i + B. At a face they span the faces i - B to i + B,
# and the faces 1 and N + 1 on the walls have data. Other topologies have no interior.
interior_range(::Type{<:Union{Periodic, Flat}}, ℓ, range, N, B) = range
interior_range(::Type{<:Walls}, ::Center, range, N, B) = max(first(range), B + 1):min(last(range), N - B)
interior_range(::Type{<:Walls}, ::Face, range, N, B) = max(first(range), B + 1):min(last(range), N - B + 1)
interior_range(topology, ℓ, range, N, B) = 1:0

launch_ranges(grid, ::Symbol) = map(N -> 1:N, size(grid))
launch_ranges(grid, ::KernelParameters{sizes, offsets}) where {sizes, offsets} = map((N, o) -> o+1:o+N, sizes, offsets)

# The ranges of the launch and those of its interior, or `nothing` without an interior or where the launch is not
# over a box of indices: immersed, distributed and traced grids
interior_ranges(grid, workspec, ℓ, advection) = nothing

function interior_ranges(grid::AbstractUnderlyingGrid, workspec, ℓ, ::AbstractAdvectionScheme{B}) where B
    architecture(grid) isa Union{CPU, GPU} || return nothing
    ranges = launch_ranges(grid, workspec)
    interior = map((T, ℓ, range, N) -> interior_range(T, ℓ, range, N, B), topology(grid), ℓ, ranges, size(grid))
    return any(isempty, interior) || interior == ranges ? nothing : (ranges, interior)
end

# The indices of a box that are not in the box `interior`, as an index map to launch over: the levels below and
# above, then the rows to the south and north, then the cells to the west and east. It holds no array.
struct Shell <: AbstractVector{NTuple{3, Int}}
    firsts :: NTuple{6, NTuple{3, Int32}}
    sizes :: NTuple{6, NTuple{3, Int32}}
    ends :: NTuple{6, Int32}
end

function Shell((x, y, z), (xᵢ, yᵢ, zᵢ))
    boxes = ((x, y, first(z):first(zᵢ)-1), (x, y, last(zᵢ)+1:last(z)),
             (x, first(y):first(yᵢ)-1, zᵢ), (x, last(yᵢ)+1:last(y), zᵢ),
             (first(x):first(xᵢ)-1, yᵢ, zᵢ), (last(xᵢ)+1:last(x), yᵢ, zᵢ))
    sizes = map(box -> map(Int32 ∘ length, box), boxes)
    return Shell(map(box -> map(Int32 ∘ first, box), boxes), sizes, cumsum(map(prod, sizes)))
end

Base.size(shell::Shell) = (Int(last(shell.ends)),)

@inline function Base.getindex(shell::Shell, n::Int)
    n = n % Int32
    ends = shell.ends
    box = 1 + (n > ends[1]) + (n > ends[2]) + (n > ends[3]) + (n > ends[4]) + (n > ends[5])
    @inbounds begin
        m = n - 1 - ifelse(box == 1, zero(n), ends[max(box - 1, 1)])
        (i, j, k), (Nx, Ny, _) = shell.firsts[box], shell.sizes[box]
    end
    row, column = m ÷ max(Nx, one(n)), m % max(Nx, one(n))
    return (Int(i + column), Int(j + row % max(Ny, one(n))), Int(k + row ÷ max(Ny, one(n))))
end

function launch_advection_kernel!(arch, grid, workspec, ℓ, advection, kernel!, a, args...;
                                  workgroup = advection_workgroup(grid))
    split = interior_ranges(grid, workspec, ℓ, advection)
    isnothing(split) && return launch_with_workgroup!(workgroup, arch, grid, workspec, kernel!, a, grid, args...)
    ranges, interior = split
    launch_with_workgroup!(workgroup, arch, grid, KernelParameters(interior), kernel!, a, grid, Adapt.adapt(InteriorStencils(), args)...)
    launch!(arch, grid, Shell(ranges, interior), kernel!, a, grid, args...)
    return nothing
end

#####
##### Architecture transfer for container structs
#####

"""
    @adapt_architecture T

Generate `Adapt.adapt_structure` and `Oceananigans.Architectures.on_architecture`
methods for `T` that walk every field of `T` and reconstruct via the positional
constructor. `T` must already be defined when the macro is expanded.

A field-by-field walk leaves scalars untouched, because both `Adapt.adapt` and
`on_architecture` fall back to the identity for types without specific methods
(`adapt_storage(to, x) = x`, `on_architecture(arch, a) = a`), so only the array
fields are actually transferred.

The invoking module must have `Adapt` and `Oceananigans` in scope.
"""
macro adapt_architecture(T)
    fields = fieldnames(getfield(__module__, T))
    adapt_args = [:(Adapt.adapt(to, x.$f)) for f in fields]
    on_arch_args = [:(on_architecture(arch, x.$f)) for f in fields]
    return esc(quote
        Adapt.adapt_structure(to, x::$T) = $T($(adapt_args...))
        Oceananigans.Architectures.on_architecture(arch, x::$T) = $T($(on_arch_args...))
    end)
end

#####
##### Loops whose index is known at compile time
#####
##### A loop over the names of the prognostic fields, or over the stages of a time stepper, whose body
##### looks up a `NamedTuple` of fields by the name or sizes a tuple by the stage, cannot be inferred
##### when the index is a run-time value: each lookup costs a dynamic dispatch, which copies the
##### structs it is passed to the heap. These helpers pass the index to the body as the type parameter
##### of a `Val` instead, so the body is compiled for each value and its lookups are static. They
##### recurse over tuples of `Val`s, which inference follows whatever their length.
#####

# The value a `Val` carries.
@inline unval(::Val{x}) where x = x

# The names in the tuple `names` for which `predicate` holds, in order. Unlike `filter`, the result
# is known at compile time wherever `names` is and `predicate` is for each name.
@inline select_names(predicate, ::Tuple{}) = ()

@inline function select_names(predicate, names::Tuple)
    rest = select_names(predicate, Base.tail(names))
    return predicate(first(names)) ? (first(names), rest...) : rest
end

# The position of `name` in the tuple `names`, or `nothing`; known at compile time wherever both are.
@inline name_position(name, names::Tuple) = name_position(name, names, 1)
@inline name_position(name, ::Tuple{}, n) = nothing
@inline name_position(name, names::Tuple, n) = first(names) === name ? n : name_position(name, Base.tail(names), n + 1)

# Call `f(Val(name), args...)` for each name in the tuple `names`, which must be known at compile time.
@inline foreach_name(f, names::Tuple, args...) = foreach_val(f, map(Val, names), args...)

# Call `f(Val(i), args...)` with the value `i` of `1:n`.
@inline with_index(f, i, ::Val{n}, args...) where n = with_val(f, i, ntuple(Val, Val(n)), args...)

@inline foreach_val(f, ::Tuple{}, args...) = nothing

@inline function foreach_val(f, vals::Tuple, args...)
    f(first(vals), args...)
    return foreach_val(f, Base.tail(vals), args...)
end

@inline with_val(f, i, ::Tuple{}, args...) = throw(ArgumentError("$i is not one of the values given"))

@inline function with_val(f, i, vals::Tuple, args...)
    i == unval(first(vals)) && return f(first(vals), args...)
    return with_val(f, i, Base.tail(vals), args...)
end

#####
##### Regional access for container structs on multi-region grids
#####

# TODO: this macro belongs in Oceananigans.Utils, which writes these methods by hand for each of its containers.
"""
    @regional T

Generate `Oceananigans.Utils.getregion` and `_getregion` methods for `T` that rebuild it from the
regionalized fields, so that a `T` holding fields on a `MultiRegionGrid` can be passed to
`@apply_regionally`. `T` must be defined when the macro is expanded, and its type parameters must
be deducible from the arguments of its positional constructor.
"""
macro regional(T)
    fields = fieldnames(getfield(__module__, T))

    # The two methods alternate as in Oceananigans, to keep the recursion through nested containers inferable
    outer_args = [:(_getregion(getfield(x, $(QuoteNode(f))), r)) for f in fields]
    inner_args = [:(getregion(getfield(x, $(QuoteNode(f))), r)) for f in fields]
    T = esc(T)
    return quote
        @inline Oceananigans.Utils.getregion(x::$T, r) = $T($(outer_args...))
        @inline Oceananigans.Utils._getregion(x::$T, r) = $T($(inner_args...))
    end
end


#####
##### Kernel launch with a register limit
#####

# Launch the KernelAbstractions kernel `loop!` with `args`, asking the backend's compiler to use at most
# `maximum_registers` registers per thread, or without a limit (`nothing`). KernelAbstractions has no
# register option; backends that support one extend this in an extension (`BreezeCUDAExt`), and
# elsewhere the kernel is launched as usual.
launch_with_register_limit!(backend, loop!, args, maximum_registers) = loop!(args...)

end # module Utils
