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
       chebyshev_gauss_nodes_weights,
       transform_to_diameter,
       jacobian_diameter_transform,
       @adapt_architecture,
       @regional,
       field_restart_state,
       restore_field_restart_state!,
       restart_field_container

using Adapt: Adapt
using DocStringExtensions: DocStringExtensions
using Oceananigans: Oceananigans
using Oceananigans.Architectures: on_architecture
using Oceananigans.Utils: getregion, _getregion
using Oceananigans.Fields: Field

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
##### Guarded arithmetic
#####

"""
$(TYPEDSIGNATURES_WITH_DEFAULTS)

Return `a / b`, or `default` where `b` is exactly zero. Branch-free, so it is
safe inside GPU kernels.

```jldoctest
using Breeze.Utils: safe_divide
safe_divide(1.0, 0.0, -1.0)

# output
-1.0
```
"""
@inline safe_divide(a, b, default) = ifelse(iszero(b), default, a / b)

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
##### Restart state of diagnosed fields that are state across steps
#####

# A container of closure fields whose every `Field` must survive a restart extends
# `restart_field_container(::T) = true`; `field_restart_state` then walks its properties (and those of any
# `NamedTuple`/`Tuple` or other such container inside it) and saves each distinct `Field` once, halos
# included, under the path of its first occurrence. Aliased fields (a `NamedTuple` that points at fields
# saved elsewhere) are saved once and restored once. Anything that is not a `Field` or a container is skipped.
restart_field_container(x) = false

function restart_fields(x)
    found = Pair{Symbol, Any}[]
    collect_restart_fields!(found, IdDict{Any, Nothing}(), x, "")
    return found
end

collect_restart_fields!(found, seen, x, path) = restart_field_container(x) ? collect_restart_container!(found, seen, x, path) : found

function collect_restart_fields!(found, seen, field::Field, path)
    if !haskey(seen, field)
        seen[field] = nothing
        push!(found, Symbol(path) => field)
    end
    return found
end

function collect_restart_fields!(found, seen, t::Union{NamedTuple, Tuple}, path)
    for (name, value) in pairs(t)
        collect_restart_fields!(found, seen, value, child_path(path, name))
    end
    return found
end

function collect_restart_container!(found, seen, x, path)
    for name in propertynames(x)
        collect_restart_fields!(found, seen, getproperty(x, name), child_path(path, name))
    end
    return found
end

child_path(path, name) = isempty(path) ? string(name) : string(path, ".", name)

"""
    field_restart_state(container)

The restart state of every distinct `Field` in `container` (see `restart_field_container`), as a
`NamedTuple` keyed by the path of each field, such as `Symbol("closure_fields.Kᵘ")`.
"""
function field_restart_state(x)
    found = restart_fields(x)
    names = Tuple(first(p) for p in found)
    return NamedTuple{names}(Tuple(Oceananigans.prognostic_state(last(p)) for p in found))
end

"""
    restore_field_restart_state!(container, from)

Restore the fields of `container` from `from = field_restart_state(...)`. A field of the container
that `from` lacks is left as it is.
"""
function restore_field_restart_state!(x, from)
    for (name, field) in restart_fields(x)
        haskey(from, name) && Oceananigans.restore_prognostic_state!(field, getproperty(from, name))
    end
    return x
end

end # module Utils
