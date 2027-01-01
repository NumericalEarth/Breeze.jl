#####
##### Arrays that share one linear index inside a kernel
#####
##### Every array argument of a kernel carries its own size and offsets, so the compiler has to compute
##### the linear index of (i, j, k) for each array, in 64-bit arithmetic, and keep the results in
##### registers. Fields at one location of one grid have the same horizontal size and offsets. Read
##### through `SharedLayoutArray`s that hold the *same* layout values, their indices are one expression,
##### computed once in 32-bit arithmetic, and only the base addresses differ.
#####

struct IndexLayout
    stride_y :: Int32
    stride_z :: Int32
    shift :: Int32
end

@inline function index_layout(Sx, Sy, ox, oy, oz)
    stride_y = Sx % Int32
    stride_z = (Sx * Sy) % Int32
    shift = (-ox % Int32) - stride_y * ((oy + 1) % Int32) - stride_z * ((oz + 1) % Int32)
    return IndexLayout(stride_y, stride_z, shift)
end

# The offsets come from the axes, since field data and solver scratch are of different array types.
@inline index_layout(a::AbstractArray{<:Any, 3}) =
    index_layout(size(a, 1), size(a, 2), first(axes(a, 1)) - 1, first(axes(a, 2)) - 1, first(axes(a, 3)) - 1)
@inline index_layout(a::AbstractField) = index_layout(a.data)

struct SharedLayoutArray{T, A} <: AbstractArray{T, 3}
    data :: A
    layout :: IndexLayout
end

@inline Base.size(a::SharedLayoutArray) = size(a.data)

@inline linear_index(i, j, k, l::IndexLayout) =
    (i % Int32) + l.stride_y * (j % Int32) + l.stride_z * (k % Int32) + l.shift

# No bounds checks: only for kernels, whose accesses are `@inbounds`.
@inline Base.getindex(a::SharedLayoutArray, i::Integer, j::Integer, k::Integer) =
    @inbounds a.data[linear_index(i, j, k, a.layout)]

@inline Base.setindex!(a::SharedLayoutArray, value, i::Integer, j::Integer, k::Integer) =
    @inbounds a.data[linear_index(i, j, k, a.layout)] = value

@inline share_layout(layout, ::Nothing) = nothing
@inline share_layout(layout::IndexLayout, a::AbstractArray{T, 3}) where T =
    SharedLayoutArray{T, typeof(parent(a))}(parent(a), layout)
@inline share_layout(layout::IndexLayout, a::AbstractField) = share_layout(layout, a.data)

# Whether arrays can share a layout, to be asked on the host before a kernel shares it: the same
# horizontal size and offsets, and a parent that holds the elements contiguously and nothing else, in a
# number that a 32-bit index reaches
horizontal_layout(a::AbstractField) = horizontal_layout(a.data)
horizontal_layout(a::AbstractArray{<:Any, 3}) = (size(a, 1), size(a, 2), map(first, axes(a))...)

has_shareable_storage(::Nothing) = true
has_shareable_storage(a::AbstractField) = has_shareable_storage(a.data)
has_shareable_storage(a::AbstractArray{<:Any, 3}) =
    size(parent(a)) == size(a) && parent(a) isa DenseArray && length(a) ≤ typemax(Int32)

have_same_layout(a, others...) =
    all(has_shareable_storage, (a, others...)) &&
    all(b -> isnothing(b) || horizontal_layout(b) == horizontal_layout(a), others)
